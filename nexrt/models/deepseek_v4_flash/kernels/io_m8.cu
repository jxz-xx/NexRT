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

#include "pdl.cuh"
// Greedy target sampling and prefix decision. All inputs/outputs stay on GPU.
#include <climits>
#include <cstdint>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace nexrt::dsv4_flash {
constexpr int Vocab = 129280, Tiles = 64, Tile = 2048;
struct Choice {
  float value;
  int id;
};
__device__ Choice Better(Choice a, Choice b) {
  return b.value > a.value || (b.value == a.value && b.id < a.id) ? b : a;
}
template <int Threads> __device__ Choice Best(Choice value) {
  __shared__ Choice warps[Threads / 32];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
  for (int d = 16; d; d /= 2)
    value = Better(value, {__shfl_down_sync(0xffffffff, value.value, d),
                           __shfl_down_sync(0xffffffff, value.id, d)});
  if (lane == 0)
    warps[warp] = value;
  __syncthreads();
  value = lane < Threads / 32 ? warps[lane] : Choice{-CUDART_INF_F, INT_MAX};
#pragma unroll
  for (int d = 16; d; d /= 2)
    value = Better(value, {__shfl_down_sync(0xffffffff, value.value, d),
                           __shfl_down_sync(0xffffffff, value.id, d)});
  return value;
}
template <bool ValidateIds>
__global__ void GreedyPartial(const float *logits, float *values, int *indices,
                              int *status, const int64_t *ids) {
  NEXRT_PDL_ENTER();
  const int row = blockIdx.x, tile = blockIdx.y;
  if constexpr (ValidateIds) {
    if (tile == 0 && threadIdx.x == 0 && (ids[row] < 0 || ids[row] >= Vocab))
      atomicOr(status, 4);
  }
  Choice value{-CUDART_INF_F, INT_MAX};
  bool bad = false;
#pragma unroll
  for (int i = threadIdx.x; i < Tile; i += 256) {
    const int id = tile * Tile + i;
    if (id < Vocab) {
      const float x = logits[row * Vocab + id];
      bad |= !isfinite(x);
      value = Better(value, {x, id});
    }
  }
  if (__any_sync(0xffffffff, bad) && threadIdx.x % 32 == 0)
    atomicOr(status, 2);
  value = Best<256>(value);
  if (threadIdx.x == 0) {
    values[row * Tiles + tile] = value.value;
    indices[row * Tiles + tile] = value.id;
  }
}
__global__ void GreedyFinish(const float *values, const int *indices,
                             int64_t *sampled, const uintptr_t *statuses,
                             int count, int *status) {
  NEXRT_PDL_ENTER();
  const int row = blockIdx.x, t = threadIdx.x;
  Choice value = t < Tiles
                     ? Choice{values[row * Tiles + t], indices[row * Tiles + t]}
                     : Choice{-CUDART_INF_F, INT_MAX};
  value = Best<128>(value);
  if (t == 0)
    sampled[row] = value.id;
  if (row == 0)
    for (int i = t; i < count; i += 128)
      if (*reinterpret_cast<const int *>(statuses[i]))
        atomicOr(status, 8);
}
__global__ void PrefixDecision(const int64_t *ids, const int64_t *sampled,
                               int *status, int *count, int64_t *bonus,
                               int64_t *emitted) {
  NEXRT_PDL_ENTER();
  if (threadIdx.x)
    return;
  ids += blockIdx.x * kRows;
  sampled += blockIdx.x * kRows;
  count += blockIdx.x;
  bonus += blockIdx.x;
  emitted += blockIdx.x * kRows;
  bool bad = false;
  int accepted = kRows;
  for (int j = 0; j < kRows; ++j) {
    bad |=
        ids[j] < 0 || ids[j] >= Vocab || sampled[j] < 0 || sampled[j] >= Vocab;
    if (j < kDraftRows && sampled[j] != ids[j + 1])
      accepted = min(accepted, j + 1);
  }
  if (bad)
    atomicOr(status, 4);
  const bool valid = *status == 0;
  *count = valid ? accepted : 0;
  *bonus = valid ? sampled[accepted - 1] : -1;
  for (int j = 0; j < (kBatchSize == 1 ? 8 : kRows); ++j)
    emitted[j] = valid && j < accepted ? sampled[j] : -1;
}

#if NEXRT_ROWS == 8
__global__ void TreePrefixDecision(const int64_t *ids, int64_t *sampled,
                                   int *status, int *count, int64_t *bonus,
                                   int64_t *emitted, int *tree_meta) {
  NEXRT_PDL_ENTER();
  if (threadIdx.x)
    return;
  const int req = blockIdx.x;
  ids += req * kRows;
  sampled += req * kRows;
  count += req;
  bonus += req;
  emitted += req * kRows;
  tree_meta += req * 4;
  bool bad = false;
  for (int j = 0; j < kRows; ++j)
    bad |=
        ids[j] < 0 || ids[j] >= Vocab || sampled[j] < 0 || sampled[j] >= Vocab;
  const int b6 = tree_meta[0], p7 = tree_meta[1];
  int accepted = 0;
  int row_map = 0;
  if (b6 < 0) {
    // High-confidence linear M=8 chain (up to 8 emitted tokens).
    accepted = kRows;
    for (int j = 0; j < kDraftRows; ++j) {
      if (sampled[j] != ids[j + 1]) {
        accepted = j + 1;
        break;
      }
    }
  } else {
    // Primary chain rows 0..5 (up to 6 emitted tokens) + side branch rows 6..7.
    accepted = 6;
    for (int j = 0; j < 5; ++j) {
      if (sampled[j] != ids[j + 1]) {
        accepted = j + 1;
        break;
      }
    }
    if (accepted <= 5) {
      const int miss = accepted - 1;
      if (miss == b6 && b6 < 5 && sampled[b6] == ids[6]) {
        int packed = 0;
        for (int k = 0; k <= b6; ++k)
          packed |= (k << (4 * k));
        packed |= (6 << (4 * (b6 + 1)));
        sampled[b6 + 1] = sampled[6];
        accepted = b6 + 2;
        if (p7 == 6 && sampled[6] == ids[7]) {
          packed |= (7 << (4 * (b6 + 2)));
          sampled[b6 + 2] = sampled[7];
          accepted = b6 + 3;
        }
        row_map = packed;
      } else if (p7 >= 0 && p7 < 5 && miss == p7 && sampled[p7] == ids[7]) {
        int packed = 0;
        for (int k = 0; k <= p7; ++k)
          packed |= (k << (4 * k));
        packed |= (7 << (4 * (p7 + 1)));
        sampled[p7 + 1] = sampled[7];
        accepted = p7 + 2;
        row_map = packed;
      }
    }
  }
  tree_meta[2] = row_map;
  if (bad)
    atomicOr(status, 4);
  const bool valid = *status == 0;
  *count = valid ? accepted : 0;
  *bonus = valid ? sampled[accepted - 1] : -1;
  for (int j = 0; j < 8; ++j)
    emitted[j] = valid && j < accepted ? sampled[j] : -1;
}
#endif
} // namespace nexrt::dsv4_flash

extern "C" int Greedy(const float *logits, float *values, int *indices,
                      int64_t *sampled, const uintptr_t *statuses, int *status,
                      int count, cudaStream_t stream) {
  using namespace nexrt::dsv4_flash;
  NEXRT_LAUNCH_PDL((GreedyPartial<false>), (dim3(kBatchSize * kRows, Tiles)), (256), (0), (stream), logits, values, indices,
                                                    status, nullptr);
  NEXRT_LAUNCH_PDL((GreedyFinish), (kBatchSize * kRows), (128), (0), (stream), values, indices, sampled, statuses, count,
                                      status);
  return cudaGetLastError();
}
extern "C" int Prefix(const int64_t *ids, const int64_t *sampled, int *status,
                      int *count, int64_t *bonus, int64_t *emitted,
                      cudaStream_t stream) {
  NEXRT_LAUNCH_PDL((nexrt::dsv4_flash::PrefixDecision), (nexrt::dsv4_flash::kBatchSize), (32), (0), (stream), ids, sampled, status, count, bonus, emitted);
  return cudaGetLastError();
}

#if NEXRT_ROWS == 8
extern "C" int TreePrefix(const int64_t *ids, int64_t *sampled, int *status,
                          int *count, int64_t *bonus, int64_t *emitted,
                          int *tree_meta, cudaStream_t stream) {
  NEXRT_LAUNCH_PDL((nexrt::dsv4_flash::TreePrefixDecision),
                     (nexrt::dsv4_flash::kBatchSize), (32), (0), (stream),
                     ids, sampled, status, count, bonus, emitted, tree_meta);
  return cudaGetLastError();
}
#endif

extern "C" int GreedyBatch(const float *logits, float *values, int *indices,
                           int64_t *sampled, const uintptr_t *statuses, int *status,
                           const int64_t *ids, int count, cudaStream_t stream) {
  using namespace nexrt::dsv4_flash;
  if constexpr (kBatchSize == 1) return cudaErrorNotSupported;
  NEXRT_LAUNCH_PDL((GreedyPartial<true>), (dim3(kBatchSize * kRows, Tiles)),
      (256), (0), (stream), logits, values, indices, status, ids);
  NEXRT_LAUNCH_PDL((GreedyFinish), (kBatchSize * kRows), (128), (0), (stream),
      values, indices, sampled, statuses, count, status);
  return cudaGetLastError();
}
