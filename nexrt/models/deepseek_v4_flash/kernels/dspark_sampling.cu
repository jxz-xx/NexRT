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

// Whole-vocabulary temperature, joint top-p/top-k and min-p sampling. The
// probability contract is followed by exact chain rejection and a residual
// draw max(p-q,0); accepted draft probabilities are never discarded.
#include "attention_helpers.cuh"
#include "dspark_rng.cuh"
#include <climits>
#include <cub/cub.cuh>

namespace nexrt::dsv4_flash {
constexpr int Vocab = 129280, Tiles = (Vocab + 1023) / 1024;
constexpr int TotalRows = kBatchSize * kRows, DraftRows = kBatchSize * kDraftRows;

__global__ void SampleIds(int *ids, int *offsets) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < TotalRows * Vocab)
    ids[i] = i % Vocab;
  if (i <= TotalRows)
    offsets[i] = i * Vocab;
}

// Per sorted tile, store the local inclusive CDF and its total. All 1016 CTAs
// run independently; the small global prefix is resolved in the next launch.
__global__ void SortedCdf(const float *logits, const float *params, float *cdf,
                          float *totals, int *status) {
  const int row = blockIdx.y, tile = blockIdx.x, t = threadIdx.x;
  if constexpr (kBatchSize > 1) params += row / kRows * 5;
  const float hi = logits[row * Vocab], temperature = params[0];
  if ((!isfinite(hi) || !(temperature > 0)) && t == 0)
    atomicOr(status, 2);
  float values[4];
  for (int j = 0; j < 4; ++j) {
    const int col = tile * 1024 + t * 4 + j;
    const float x = col < Vocab ? logits[row * Vocab + col] : -CUDART_INF_F;
    if (isnan(x) && t == 0)
      atomicOr(status, 2);
    values[j] = col < Vocab ? expf((x - hi) / temperature) : 0.f;
  }
  using Scan = cub::BlockScan<float, 256>;
  __shared__ Scan::TempStorage storage;
  float total;
  Scan(storage).InclusiveSum(values, values, total);
  for (int j = 0; j < 4; ++j) {
    const int col = tile * 1024 + t * 4 + j;
    if (col < Vocab)
      cdf[row * Vocab + col] = values[j];
  }
  if (t == 0)
    totals[row * Tiles + tile] = total;
}

__global__ void SampleTilePrefix(float *totals, float *sums) {
  const int row = blockIdx.x, t = threadIdx.x;
  using Scan = cub::BlockScan<float, 128>;
  __shared__ Scan::TempStorage storage;
  float x = t < Tiles ? totals[row * Tiles + t] : 0.f, y, sum;
  Scan(storage).ExclusiveSum(x, y, sum);
  if (t < Tiles)
    totals[row * Tiles + t] = y;
  if (t == 0)
    sums[row] = sum;
}

__global__ void FilterWeights(const float *sorted, const int *ids,
                              const float *params, const float *cdf,
                              const float *prefix, const float *sums,
                              float *weights, float *totals) {
  const int row = blockIdx.y, tile = blockIdx.x, t = threadIdx.x;
  if constexpr (kBatchSize > 1) params += row / kRows * 5;
  const float hi = sorted[row * Vocab], inv_temp = 1.f / params[0];
  const int top_k = int(params[2]);
  float total = 0.f;
  for (int j = 0; j < 4; ++j) {
    const int col = tile * 1024 + t + j * 256;
    if (col < Vocab) {
      const float w = expf((sorted[row * Vocab + col] - hi) * inv_temp);
      const float before = col % 1024 == 0 ? 0.f : cdf[row * Vocab + col - 1];
      const bool keep =
          col < top_k &&
          (params[1] >= 1.f ||
           prefix[row * Tiles + tile] + before < params[1] * sums[row]) &&
          w >= params[3];
      const float filtered = keep ? w : 0.f;
      weights[row * Vocab + ids[row * Vocab + col]] = filtered;
      total += filtered;
    }
  }
  total = BlockSum<256>(total);
  if (t == 0)
    totals[row * Tiles + tile] = total;
}

__global__ void NormalizeFiltered(float *weights, const float *totals,
                                  int *status) {
  const int row = blockIdx.y, col = blockIdx.x * 256 + threadIdx.x;
  float sum = threadIdx.x < Tiles ? totals[row * Tiles + threadIdx.x] : 0.f;
  sum = BlockSum<256>(sum);
  if (!(sum > 0.f) && threadIdx.x == 0)
    atomicOr(status, 2);
  if (col < Vocab)
    weights[row * Vocab + col] /= sum;
}

__global__ void DraftStats(const float *shards, const float *params,
                           float2 *stats) {
  const int row = blockIdx.y, tile = blockIdx.x, t = threadIdx.x;
  if constexpr (kBatchSize > 1) params += row / kDraftRows * 5;
  float v[4], hi = -CUDART_INF_F;
  for (int j = 0; j < 4; ++j) {
    const int col = tile * 1024 + t + j * 256;
    // all_gather packs [TP, 7, 16160]; no full logits transpose is needed.
    v[j] = col < Vocab ? shards[(col / 16160 * DraftRows + row) * 16160 + col % 16160]
                       : -CUDART_INF_F;
    hi = fmaxf(hi, v[j]);
  }
  __shared__ float warp_max[8];
  hi = Max(hi);
  if (t % 32 == 0)
    warp_max[t / 32] = hi;
  __syncthreads();
  hi = Max(t % 32 < 8 ? warp_max[t % 32] : -CUDART_INF_F);
  float sum = 0.f;
  for (int j = 0; j < 4; ++j)
    sum += isfinite(hi) ? expf((v[j] - hi) / params[4]) : 0.f;
  sum = BlockSum<256>(sum);
  if (t == 0)
    stats[row * Tiles + tile] = make_float2(hi, sum);
}

__global__ void DraftLse(const float2 *stats, const float *params,
                         float2 *lse) {
  const int row = blockIdx.x, t = threadIdx.x;
  if constexpr (kBatchSize > 1) params += row / kDraftRows * 5;
  const float2 v =
      t < Tiles ? stats[row * Tiles + t] : make_float2(-CUDART_INF_F, 0.f);
  __shared__ float maximum[4];
  float hi = Max(v.x);
  if (t % 32 == 0)
    maximum[t / 32] = hi;
  __syncthreads();
  hi = Max(t % 32 < 4 ? maximum[t % 32] : -CUDART_INF_F);
  const float sum = BlockSum<128>(v.y * expf((v.x - hi) / params[4]));
  if (t == 0)
    lse[row] = make_float2(hi, 1.f / sum);
}

__device__ float2 SampleBest(float2 a, float2 b) {
  return b.x > a.x || (b.x == a.x && b.y < a.y) ? b : a;
}
__global__ void ResidualCandidates(const float *target, const float *draft,
                                   const float2 *lse, const float *params,
                                   const int64_t *seed, const int64_t *control,
                                   float4 *partial) {
  const int row = blockIdx.y, t = threadIdx.x;
  const int request = row / kRows, local_row = row % kRows;
  const int draft_row = request * kDraftRows + local_row;
  params += request * 5;
  seed += request;
  control += request * 16;
  float2 best = make_float2(-CUDART_INF_F, float(INT_MAX));
  float2 fallback = best;
  for (int j = 0; j < 4; ++j) {
    const int col = blockIdx.x * 1024 + t + j * 256;
    if (col < Vocab) {
      const float q =
          local_row < kDraftRows ? expf((draft[(col / 16160 * DraftRows + draft_row) * 16160 + col % 16160] -
                          lse[draft_row].x) /
                         params[4]) *
                        lse[draft_row].y
                  : 0.f;
      const float p = target[row * Vocab + col];
      const float residual = fmaxf(p - q, 0.f);
      const float noise =
          DsparkNoise(*seed, 0x5b1e3c7a9d2f4e61ull, col, local_row + 8, control[7]);
      const float score =
          residual > 0.f ? logf(residual) + noise : -CUDART_INF_F;
      best = SampleBest(best, make_float2(score, float(col)));
      fallback = SampleBest(
          fallback,
          make_float2(p > 0.f ? logf(p) + noise : -CUDART_INF_F, float(col)));
    }
  }
  for (int d = 16; d; d /= 2) {
    best =
        SampleBest(best, make_float2(__shfl_xor_sync(0xffffffff, best.x, d),
                                     __shfl_xor_sync(0xffffffff, best.y, d)));
    fallback = SampleBest(
        fallback, make_float2(__shfl_xor_sync(0xffffffff, fallback.x, d),
                              __shfl_xor_sync(0xffffffff, fallback.y, d)));
  }
  __shared__ float4 s[8];
  if (t % 32 == 0)
    s[t / 32] = make_float4(best.x, best.y, fallback.x, fallback.y);
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < 8; ++i) {
      best = SampleBest(best, make_float2(s[i].x, s[i].y));
      fallback = SampleBest(fallback, make_float2(s[i].z, s[i].w));
    }
    partial[row * Tiles + blockIdx.x] =
        make_float4(best.x, best.y, fallback.x, fallback.y);
  }
}

__global__ void SamplingAccept(const float *target, const float *draft,
                               const float2 *lse, const float *params,
                               const int64_t *seed, const int64_t *c,
                               const int64_t *ids, const float4 *partial,
                               int64_t *sampled, int *count, int *status) {
  if (threadIdx.x)
    return;
  const int request = blockIdx.x;
  target += request * kRows * Vocab;
  draft += request * kDraftRows * 16160;
  lse += request * kDraftRows;
  params += request * 5;
  seed += request;
  c += request * 16;
  ids += request * kRows;
  partial += request * kRows * Tiles;
  sampled += request * kRows;
  count += request;
  // Greedy rows in a mixed/stochastic pool were decided by PrefixDecision before this launch.
  if (int(params[2]) == 1) return;
  int accepted = 0;
  for (; accepted < kDraftRows; ++accepted) {
    const int token = int(ids[accepted + 1]);
    if (token < 0 || token >= Vocab) {
      atomicOr(status, 32);
      *count = 0;
      return;
    }
    const float p = target[accepted * Vocab + token];
    const float q =
        expf((draft[(token / 16160 * DraftRows + accepted) * 16160 + token % 16160] -
              lse[accepted].x) /
             params[4]) *
        lse[accepted].y;
    const float u =
        fminf(DsparkUniform(*seed, 0x5b1e3c7a9d2f4e61ull, accepted, 0, c[7]),
              0x1.fffffep-1f);
    if (!(u * q < p))
      break;
    sampled[accepted] = token;
  }
  const auto first = partial[accepted * Tiles];
  float2 best = make_float2(first.x, first.y),
         fallback = make_float2(first.z, first.w);
  for (int i = 1; i < Tiles; ++i) {
    const auto p = partial[accepted * Tiles + i];
    best = SampleBest(best, make_float2(p.x, p.y));
    fallback = SampleBest(fallback, make_float2(p.z, p.w));
  }
  // SGLang's rejection reference falls back to p if rounding erases the
  // residual mass. Never emit an invalid token for this numerical boundary.
  if (!isfinite(best.x))
    best = fallback;
  if (!isfinite(best.x)) {
    atomicOr(status, 2);
    *count = 0;
    return;
  }
  sampled[accepted] = int(best.y);
  for (int i = accepted + 1; i < (kBatchSize == 1 ? 8 : kRows); ++i)
    sampled[i] = -1;
  *count = accepted + 1;
}
// CUB's default alternate segmented radix pass spills at 384 threads on SM90.
// Keep its primary pass, radix widths and stable ordering. A 256-thread
// alternate tile leaves enough registers for all keys and values.
struct SamplingRadixPolicy : cub::ChainedPolicy<900, SamplingRadixPolicy, SamplingRadixPolicy> {
  using MaxPolicy = SamplingRadixPolicy;
  using SegmentedPolicy = cub::detail::radix::policy_hub<float, int, int>::Policy900::SegmentedPolicy;
  using AltSegmentedPolicy = cub::AgentRadixSortDownsweepPolicy<
      256, 11, float, cub::BLOCK_LOAD_TRANSPOSE, cub::LOAD_DEFAULT,
      cub::RADIX_RANK_MEMOIZE, cub::BLOCK_SCAN_WARP_SCANS, 5>;
};

static cudaError_t SortLogits(void *workspace, size_t &bytes, const float *logits,
                              float *sorted, const int *ids, int *sorted_ids,
                              const int *offsets, const int *ends, cudaStream_t stream) {
  cub::DoubleBuffer<float> keys(const_cast<float *>(logits), sorted);
  cub::DoubleBuffer<int> values(const_cast<int *>(ids), sorted_ids);
  using Sort = cub::DispatchSegmentedRadixSort<cub::SortOrder::Descending, float, int,
                                               const int *, const int *, int, SamplingRadixPolicy>;
  return Sort::Dispatch(workspace, bytes, keys, values, TotalRows * Vocab, TotalRows,
                        offsets, ends, 0, 32, false, stream);
}

} // namespace nexrt::dsv4_flash

using namespace nexrt::dsv4_flash;
extern "C" size_t DsparkSortBytes() {
  size_t bytes = 0;
  const float *in = nullptr;
  float *out = nullptr;
  const int *ids = nullptr, *offsets = nullptr;
  int *out_ids = nullptr;
  const auto rc = SortLogits(nullptr, bytes, in, out, ids, out_ids, offsets, offsets, nullptr);
  return rc == cudaSuccess ? bytes : 0;
}
extern "C" int DsparkSampleInit(int *ids, int *offsets, cudaStream_t s) {
  SampleIds<<<(TotalRows * Vocab + 255) / 256, 256, 0, s>>>(ids, offsets);
  return cudaGetLastError();
}
extern "C" int DsparkProbabilities(const float *logits, const float *params,
                                   const int *ids, const int *offsets,
                                   float *sorted, int *sorted_ids, float *cdf,
                                   float *prefix, float *sums, float *weights,
                                   float *totals, int *status, void *workspace,
                                   size_t bytes, cudaStream_t s) {
  const auto rc = SortLogits(workspace, bytes, logits, sorted, ids, sorted_ids, offsets, offsets + 1, s);
  if (rc != cudaSuccess)
    return rc;
  SortedCdf<<<dim3(Tiles, TotalRows), 256, 0, s>>>(sorted, params, cdf, prefix, status);
  SampleTilePrefix<<<TotalRows, 128, 0, s>>>(prefix, sums);
  FilterWeights<<<dim3(Tiles, TotalRows), 256, 0, s>>>(sorted, sorted_ids, params, cdf,
                                               prefix, sums, weights, totals);
  NormalizeFiltered<<<dim3((Vocab + 255) / 256, TotalRows), 256, 0, s>>>(
      weights, totals, status);
  return cudaGetLastError();
}
extern "C" int DsparkSampleAccept(const float *target, const float *draft,
                                  const float *params, const int64_t *seed,
                                  const int64_t *control, const int64_t *ids,
                                  float2 *stats, float2 *lse, float4 *partial,
                                  int64_t *sampled, int *count, int *status,
                                  cudaStream_t s) {
  if constexpr (kDraftRows > 0) {
    DraftStats<<<dim3(Tiles, DraftRows), 256, 0, s>>>(draft, params, stats);
    DraftLse<<<DraftRows, 128, 0, s>>>(stats, params, lse);
  }
  ResidualCandidates<<<dim3(Tiles, TotalRows), 256, 0, s>>>(target, draft, lse, params,
                                                    seed, control, partial);
  SamplingAccept<<<kBatchSize, 32, 0, s>>>(target, draft, lse, params, seed, control,
                                  ids, partial, sampled, count, status);
  return cudaGetLastError();
}
