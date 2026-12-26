// Copyright (c) Nex-AGI. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Fixed-shape DSpark control, context commit and confidence head. All state is
// GPU owned; no acceptance count or random counter is read by the launch code.
#include "attention_helpers.cuh"
#include "rmsnorm.cuh"

namespace nexrt::dsv4_flash {
// int64[16], shared by every target/draft attention position pointer.
enum Control {
  Position,
  Anchor,
  Generated,
  Budget,
  Done,
  Error,
  Count,
  RoundIndex,
  Eos,
  IgnoreEos,
  MaxPosition,
  TokenStride,
  TokenOffset
};

// Ordinary batches have contiguous rows. A captured subbatch can address
// nonuniform physical rows relative to its first survivor's token pointer.
__device__ __forceinline__ int64_t token_offset(const int64_t *c, int request) {
  if constexpr (kBatchSize == 1) return 0;
  return c[TokenOffset] ? c[TokenOffset] : request * c[TokenStride];
}

__global__ void BeginRound(int64_t *control, int64_t *draft, int64_t *verify) {
  constexpr int Stride = kBatchSize == 1 ? 8 : kRows;
  const int request = blockIdx.x, row = threadIdx.x;
  control += request * 16;
  draft += request * Stride;
  verify += request * Stride;
  if constexpr (kBatchSize > 1 && (kBatchSize * kRows) % 8 != 0) {
    if (request == 0 && row >= kBatchSize * kRows && row < (kBatchSize * kRows + 7) / 8 * 8) {
      draft[row] = control[Anchor];
      verify[row] = control[Anchor];
    }
  }
  if (row < Stride) {
    draft[row] = row == 0 || row >= kDraftRows ? control[Anchor] : 128799;
    verify[row] = row == 0 || row >= kRows ? control[Anchor] : -1;
  }
  if (row == 0) {
    control[Count] = 0;
    if (!control[Done] && control[Position] + kRows > control[MaxPosition]) {
      control[Error] |= 16;
      control[Done] = 1;
    }
  }
}

__global__ void DecideRound(int64_t *c, const int *count,
                            const int64_t *sampled, const int *status,
                            int64_t *tokens) {
  const int request = blockIdx.x;
  c += request * 16;
  count += request;
  sampled += request * kRows;
  // Shared failures abort live requests before publishing state.
  tokens += token_offset(c, request);
  if (threadIdx.x || c[Done])
    return;
  if (*status || *count < 1 || *count > kRows) {
    c[Error] |= *status ? *status : 32;
    c[Done] = 1;
    c[Count] = 0;
    return;
  }
  int n = min(int(*count), int(c[Budget] - c[Generated]));
  for (int i = 0; i < n; ++i) {
    if (sampled[i] < 0 || sampled[i] >= 129280) {
      c[Error] |= 32;
      c[Done] = 1;
      c[Count] = 0;
      return;
    }
    if (!c[IgnoreEos] && sampled[i] == c[Eos]) {
      n = i + 1;
      break;
    }
  }
  c[Count] = n;
  for (int i = 0; i < n; ++i)
    tokens[c[Generated] + i] = sampled[i];
}

__global__ void AdvanceRound(int64_t *c, const int64_t *tokens) {
  const int request = blockIdx.x;
  c += request * 16;
  tokens += token_offset(c, request);
  if (threadIdx.x || c[Count] == 0)
    return;
  c[Position] += c[Count];
  c[Generated] += c[Count];
  c[Anchor] = tokens[c[Generated] - 1];
  c[RoundIndex] += 1;
  c[Done] = c[Generated] == c[Budget] || (!c[IgnoreEos] && c[Anchor] == c[Eos]);
}

#include "target_cache.cuh"

__global__ void TargetTaps(const BF *a, const BF *b, const BF *c, BF *out) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= kBatchSize * kRows * 12288)
    return;
  const int row = i / 12288, tap = (i % 12288) / 4096, col = i % 4096;
  const BF *x = (tap == 0 ? a : tap == 1 ? b : c) + row * 16384 + col;
  float sum = 0.f;
  for (int h = 0; h < 4; ++h)
    sum += __bfloat162float(x[h * 4096]);
  out[i] = __float2bfloat16_rn(sum * 0.25f);
}

__global__ void CommitDraft(const int64_t *c, const uintptr_t *table) {
  c += blockIdx.z * 16;
  table += blockIdx.z * 3 * 4;
  const int stage = blockIdx.x, row = blockIdx.y, base = threadIdx.x * 2;
  if (row >= c[Count])
    return;
  const auto *p = table + stage * 4;
  auto *ring = reinterpret_cast<BF *>(p[0]);
  const auto *kv = reinterpret_cast<const BF *>(p[1]);
  const auto *gamma = reinterpret_cast<const BF *>(p[2]);
  const auto *freq = reinterpret_cast<const float2 *>(p[3]);
  float v[2], ss = 0.f;
  for (int i = 0; i < 2; ++i) {
    v[i] = __bfloat162float(kv[row * 512 + base + i]);
    ss += v[i] * v[i];
  }
  const float inv = rsqrtf(BlockSum<256>(ss) / 512 + 1e-6f);
  for (int i = 0; i < 2; ++i)
    v[i] = v[i] * inv * __bfloat162float(gamma[base + i]);
  const int pos = int(c[Position]) + row;
  Rope(v, base, 512, freq + pos * 32);
  if (base < 448)
    FP8QDQ(v, 32);
  for (int i = 0; i < 2; ++i)
    ring[(pos % 128) * 512 + base + i] = __float2bfloat16_rn(v[i]);
}

#if NEXRT_ROWS == 8
__global__ void CommitDraftTree(const int64_t *c, const uintptr_t *table,
                                const int *tree_meta) {
  c += blockIdx.z * 16;
  table += blockIdx.z * 3 * 4;
  tree_meta += blockIdx.z * 4;
  const int stage = blockIdx.x, row = blockIdx.y, base = threadIdx.x * 2;
  if (row >= c[Count])
    return;
  const int row_map = tree_meta[2];
  const int src_row = row_map ? ((row_map >> (4 * row)) & 0xf) : row;
  const auto *p = table + stage * 4;
  auto *ring = reinterpret_cast<BF *>(p[0]);
  const auto *kv = reinterpret_cast<const BF *>(p[1]);
  const auto *gamma = reinterpret_cast<const BF *>(p[2]);
  const auto *freq = reinterpret_cast<const float2 *>(p[3]);
  float v[2], ss = 0.f;
  for (int i = 0; i < 2; ++i) {
    v[i] = __bfloat162float(kv[src_row * 512 + base + i]);
    ss += v[i] * v[i];
  }
  const float inv = rsqrtf(BlockSum<256>(ss) / 512 + 1e-6f);
  for (int i = 0; i < 2; ++i)
    v[i] = v[i] * inv * __bfloat162float(gamma[base + i]);
  const int pos = int(c[Position]) + row;
  Rope(v, base, 512, freq + pos * 32);
  if (base < 448)
    FP8QDQ(v, 32);
  for (int i = 0; i < 2; ++i)
    ring[(pos % 128) * 512 + base + i] = __float2bfloat16_rn(v[i]);
}
#endif

__global__ void Confidence(const BF *features, const BF *w1,
                           const float *weight, const int64_t *ids, float *raw,
                           float *probability) {
  const int request = blockIdx.y;
  features += request * kRows * 4096;
  ids += request * kRows;
  raw += request * kDraftRows;
  probability += request * kDraftRows;
  const int row = blockIdx.x, t = threadIdx.x;
  float sum = 0.f;
  for (int k = t; k < 4352; k += 256) {
    const float x =
        k < 4096
            ? __bfloat162float(features[row * 4096 + k])
            : __bfloat162float(
                  w1[(ids[row] >= 0 && ids[row] < 129280 ? ids[row] : 0) * 256 +
                     k - 4096]);
    sum = fmaf(x, weight[k], sum);
  }
  sum = BlockSum<256>(sum);
  if (t == 0) {
    raw[row] = sum;
    probability[row] = 1.f / (1.f + expf(-sum));
  }
}
} // namespace nexrt::dsv4_flash

using namespace nexrt::dsv4_flash;
extern "C" int DsparkBegin(int64_t *c, int64_t *draft, int64_t *verify,
                           cudaStream_t s) {
  BeginRound<<<kBatchSize, 32, 0, s>>>(c, draft, verify);
  return cudaGetLastError();
}
extern "C" int DsparkDecide(int64_t *c, const int *n, const int64_t *sampled,
                            const int *status, int64_t *out, cudaStream_t s) {
  DecideRound<<<kBatchSize, 32, 0, s>>>(c, n, sampled, status, out);
  return cudaGetLastError();
}
extern "C" int DsparkAdvance(int64_t *c, const int64_t *out, cudaStream_t s) {
  AdvanceRound<<<kBatchSize, 32, 0, s>>>(c, out);
  return cudaGetLastError();
}
extern "C" int DsparkCommitTarget(const int64_t *c, const uintptr_t *table,
                                  cudaStream_t s) {
  CommitTarget<<<dim3(43, kRows, kBatchSize), 256, 0, s>>>(c, table);
  return cudaGetLastError();
}
extern "C" int DsparkTaps(const BF *a, const BF *b, const BF *c, BF *out,
                          cudaStream_t s) {
  TargetTaps<<<kBatchSize * kRows * 48, 256, 0, s>>>(a, b, c, out);
  return cudaGetLastError();
}
extern "C" int DsparkNorm(const BF *x, const BF *gamma, BF *out,
                          cudaStream_t s) {
  Rms4096<<<kBatchSize * kRows, 256, 0, s>>>(x, gamma, out);
  return cudaGetLastError();
}
extern "C" int DsparkCommitDraft(const int64_t *c, const uintptr_t *table,
                                 cudaStream_t s) {
  CommitDraft<<<dim3(3, kRows, kBatchSize), 256, 0, s>>>(c, table);
  return cudaGetLastError();
}
extern "C" int DsparkConfidence(const BF *features, const BF *w1,
                                const float *weight, const int64_t *ids,
                                float *raw, float *p, cudaStream_t s) {
  Confidence<<<dim3(kDraftRows, kBatchSize), 256, 0, s>>>(features, w1, weight, ids, raw, p);
  return cudaGetLastError();
}

#if NEXRT_ROWS == 8
extern "C" int DsparkCommitTargetTree(const int64_t *c, const uintptr_t *table,
                                      const int *tree_meta, cudaStream_t s) {
  CommitTargetTree<<<dim3(43, kRows, kBatchSize), 256, 0, s>>>(c, table, tree_meta);
  return cudaGetLastError();
}
extern "C" int DsparkCommitDraftTree(const int64_t *c, const uintptr_t *table,
                                     const int *tree_meta, cudaStream_t s) {
  CommitDraftTree<<<dim3(3, kRows, kBatchSize), 256, 0, s>>>(c, table, tree_meta);
  return cudaGetLastError();
}
#endif

#if NEXRT_BATCH_SIZE == 2 && NEXRT_ROWS == 4
#include "kv_bridge.cuh"
#endif
