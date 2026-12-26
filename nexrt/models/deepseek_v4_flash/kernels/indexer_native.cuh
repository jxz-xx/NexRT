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
// SM90 native FP8 score path, matching DeepGEMM's one-row/64-head reduction.
// Included inside nexrt::dsv4_flash after Args.
__device__ uint64_t IndexDescriptor(const void *p) {
  return ((__cvta_generic_to_shared(p) >> 4) & 0x3fffull) | (1ull << 16) |
         (64ull << 32) | (1ull << 62);
}
__global__ __launch_bounds__(128) void IndexScore(AttentionLaunchArgs launch) {
  Args a = RequestArgs(launch);
  constexpr bool Prefetch = kRows == 4 || kRows == 6 || kRows == 8;
  if constexpr (Prefetch) NEXRT_PDL_TRIGGER();
  else NEXRT_PDL_ENTER();
  const int row = blockIdx.y, tile = blockIdx.x, t = threadIdx.x, lane = t % 32,
            warp = t / 32;
  const int position = int(*a.position);
#if NEXRT_ROWS == 8
  const int visible = (position + RowOffset(a, row) + 1) / 4;
#else
  const int visible = (position + row + 1) / 4;
#endif
  __shared__ __align__(1024) uint8_t key[64 * 128], query[64 * 128];
  const bool committed = (tile + 1) * 64 <= position / 4;
  auto load_keys = [&](bool whole) {
#pragma unroll
    for (int vec = t; vec < 512; vec += 128) {
      const int r = vec / 8, idx = tile * 64 + r;
      auto *dst = reinterpret_cast<uint4 *>(key) + (vec ^ (r & 7));
      if (whole || idx < visible) {
#if NEXRT_ROWS == 8
        const uint8_t *k_src = (!whole && a.tree_meta && row >= 6 && idx == a.tree_meta[3])
                                   ? a.br_ik_payload
                                   : (a.ik_payload + idx * 128);
        AttentionCopy16(dst, k_src + (vec % 8) * 16);
#else
        AttentionCopy16(dst, a.ik_payload + idx * 128 + (vec % 8) * 16);
#endif
      } else
        *dst = make_uint4(0, 0, 0, 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  if constexpr (Prefetch) {
    // Pool can update index keys from floor(position/4) onwards.
    if (committed && (!kBypassCompleteCsa || position > kLastCompleteCsaPosition)) load_keys(true);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("" : "+l"(a.iq_payload), "+l"(a.ik_payload),
                      "+l"(a.index_effective_weights), "+l"(a.ik_scale) :: "memory");
  }
  if (tile == 0 && t == 0)
    a.index_lengths[row] = visible;
  if constexpr (kBypassCompleteCsa) {
    if (position <= kLastCompleteCsaPosition)
      return;
  }
  if constexpr (Prefetch) {
    if (!committed) load_keys(false);
#pragma unroll
    for (int vec = t; vec < 512; vec += 128)
      AttentionCopy16(reinterpret_cast<uint4 *>(query) + (vec ^ ((vec / 8) & 7)),
                      a.iq_payload + row * 8192 + vec * 16);
    asm volatile("cp.async.wait_all;" ::: "memory");
  } else {
    for (int vec = t; vec < 512; vec += 128) {
      const int r = vec / 8, c = vec % 8;
      reinterpret_cast<uint4 *>(key)[vec ^ (r & 7)] =
          tile * 64 + r < visible
              ? *reinterpret_cast<const uint4 *>(a.ik_payload +
                                                 (tile * 64 + r) * 128 + c * 16)
              : make_uint4(0, 0, 0, 0);
      reinterpret_cast<uint4 *>(query)[vec ^ (r & 7)] =
          *reinterpret_cast<const uint4 *>(a.iq_payload + (row * 64 + r) * 128 +
                                           c * 16);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  float acc[32] = {};
  const uint64_t ad = IndexDescriptor(key), bd = IndexDescriptor(query);
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
  for (int k = 0; k < 4; ++k) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%"
                 "17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
                 "%32, %33, 1, 1, 1;"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]),
                   "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]),
                   "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]),
                   "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]),
                   "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]),
                   "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]),
                   "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]),
                   "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31])
                 : "l"(ad + k * 2), "l"(bd + k * 2)
                 : "memory");
  }
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  float sum[4];
  for (int j = 0; j < 4; ++j) {
    // DeepGEMM/NVCC rounds group 1 first, then contracts group 0 into it.
    sum[j] = fmaxf(acc[4 + j], 0.f) *
             a.index_effective_weights[row * 64 + 8 + (lane % 4) * 2 + (j & 1)];
    sum[j] = fmaf(
        fmaxf(acc[j], 0.f),
        a.index_effective_weights[row * 64 + (lane % 4) * 2 + (j & 1)], sum[j]);
    for (int g = 2; g < 8; ++g)
      sum[j] = fmaf(fmaxf(acc[g * 4 + j], 0.f),
                    a.index_effective_weights[row * 64 + g * 8 +
                                              (lane % 4) * 2 + (j & 1)],
                    sum[j]);
  }
  for (int i = 0; i < 2; ++i) {
    const int idx = tile * 64 + warp * 16 + lane / 4 + i * 8;
#if NEXRT_ROWS == 8
    float sc = idx < visible ? a.ik_scale[idx] : 0.f;
    if (a.tree_meta && row >= 6 && idx == a.tree_meta[3])
      sc = idx < visible ? a.br_ik_scale[0] : 0.f;
    float v = (sum[i * 2] + sum[i * 2 + 1]) * sc;
#else
    float v =
        (sum[i * 2] + sum[i * 2 + 1]) * (idx < visible ? a.ik_scale[idx] : 0.f);
#endif
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    if ((lane % 4) == 0 && idx < a.score_stride)
      a.scores[row * a.score_stride + idx] = idx < visible ? v : -CUDART_INF_F;
  }
}
// FlashInfer deterministic mode orders the exact selected set by raw index.
// A set of 512 distinct indices below 32 * words is ordered by its bitmap: an
// index's rank is the number of selected indices below it (c012's order,
// widened to every capacity by kr_dsv4flash_h100_longctx c001). Returns false,
// writing nothing, when the 512 slots do not hold 512 distinct indices below
// that bound (filler emission); the caller then sorts the multiset with the
// received bitonic network. One 1024-thread block; kPer bitmap words a thread.
template <int kPer>
__device__ __forceinline__ bool OrderByBitmap(const int32_t *selected,
                                              int32_t *out, uint32_t words,
                                              uint32_t *bits, uint32_t *prefix,
                                              uint32_t *warp_total) {
  const uint32_t t = threadIdx.x, lane = t % 32, warp = t / 32;
#pragma unroll
  for (int i = 0; i < kPer; ++i)
    if (t * kPer + i < words)
      bits[t * kPer + i] = 0;
  __syncthreads();
  if (t < 512) {
    const uint32_t v = uint32_t(selected[t]);
    if (v < words * 32u)
      atomicOr(&bits[v >> 5], 1u << (v & 31));
  }
  __syncthreads();
  uint32_t count[kPer], sum = 0;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    count[i] = t * kPer + i < words ? __popc(bits[t * kPer + i]) : 0u;
    sum += count[i];
  }
  uint32_t inclusive = sum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t below = __shfl_up_sync(0xffffffffu, inclusive, d);
    if (lane >= d)
      inclusive += below;
  }
  if (lane == 31)
    warp_total[warp] = inclusive;
  __syncthreads();
  uint32_t before = 0, all = 0;
#pragma unroll
  for (uint32_t w = 0; w < 32; ++w) {
    const uint32_t x = warp_total[w];
    before += w < warp ? x : 0u;
    all += x;
  }
  uint32_t running = before + inclusive - sum;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    if (t * kPer + i < words)
      prefix[t * kPer + i] = running;
    running += count[i];
  }
  __syncthreads();
  if (all != 512)
    return false;
  if (t < 512) {
    const uint32_t v = uint32_t(selected[t]), w = v >> 5;
    out[prefix[w] + __popc(bits[w] & ((1u << (v & 31)) - 1u))] = int32_t(v);
  }
  return true;
}
// The received bitonic network over the 512 selected slots (ascending).
__device__ __forceinline__ void BitonicAscending(int32_t *selected) {
  const int t = threadIdx.x;
  for (int span = 2; span <= 512; span *= 2) {
    for (int distance = span / 2; distance; distance /= 2) {
      if (t < 256) {
        const int i = (t / distance) * (distance * 2) + t % distance;
        const int x = selected[i], y = selected[i + distance];
        selected[i] = (i & span) ? max(x, y) : min(x, y);
        selected[i + distance] = (i & span) ? min(x, y) : max(x, y);
      }
      __syncthreads();
    }
  }
}
// One warp's prefix counts over kPer bitmap words a lane (top-1's Select ordering).
template <int kPer>
__device__ __forceinline__ void SelectWarpPrefix(const uint32_t *bits, uint32_t *prefix,
                                                 uint32_t *set_bits, int t) {
  uint32_t count[kPer], sum = 0;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    count[i] = __popc(bits[t * kPer + i]);
    sum += count[i];
  }
  uint32_t inclusive = sum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t below = __shfl_up_sync(0xffffffffu, inclusive, d);
    if (t >= d)
      inclusive += below;
  }
  uint32_t running = inclusive - sum;
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    prefix[t * kPer + i] = running;
    running += count[i];
  }
  if (t == 31)
    *set_bits = inclusive;
}
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8
#include "packet_select.cuh"
#endif
// The register top-k (capacity <= 8192 rows) with top-1's ordering: the bitmap
// is cleared before the top-k (hidden behind its barriers) and one warp forms
// the prefix counts, kWords / 32 words a lane. kWords = 128 (capacity <= 4096
// rows) is top-1's kernel as submitted; kWords = 256 covers every index of the
// register path's 8192 (kr_dsv4flash_h100_longctx c017: c001's block-wide
// OrderByBitmap<1> cost ~18 us a step at 8192 context).
template <int kWords>
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8
__global__ __launch_bounds__(1024, 1)
#else
__global__ __launch_bounds__(1024, 2)
#endif
void Select(AttentionLaunchArgs launch) {
#if (NEXRT_BATCH_SIZE >= 2 && (NEXRT_ROWS == 4 || NEXRT_ROWS == 6)) || NEXRT_ROWS == 8
  NEXRT_PDL_TRIGGER();
  const int row = blockIdx.x, t = threadIdx.x;
  using Impl = sglang::device::topk::TopKRegister<2>;
  __shared__ typename Impl::Smem smem;
  __shared__ int32_t selected[2048];
  __shared__ uint32_t bits[kWords], prefix[kWords];
  __shared__ uint32_t set_bits;
  if constexpr (kWords == 128)
    PacketSelect::Init(&smem, t);
  if (t < kWords)
    bits[t] = 0;
  if constexpr (kWords == 128)
    __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const Args a = RequestArgs(launch);
#if NEXRT_ROWS == 8
  const uint32_t visible = (int(*a.position) + RowOffset(a, row) + 1) / 4;
#else
  const uint32_t visible = (int(*a.position) + row + 1) / 4;
#endif
  if (visible <= 512) {
    if (t < 512)
      a.selected[row * 512 + t] = t < visible ? t : -1;
    return;
  }
  sglang::device::topk::TopKProblem problem{a.scores + row * a.score_stride,
                                            selected, 512, visible};
  if constexpr (kWords == 128) {
    if (PacketSelect::Run(problem, a.selected + row * 512, &smem, prefix, true))
      return;
    __syncthreads();
  }
#else
  const Args a = RequestArgs(launch);
  NEXRT_PDL_ENTER();
  const int row = blockIdx.x, t = threadIdx.x;
#if NEXRT_ROWS == 8
  const uint32_t visible = (int(*a.position) + RowOffset(a, row) + 1) / 4;
#else
  const uint32_t visible = (int(*a.position) + row + 1) / 4;
#endif
  if (visible <= 512) {
    if (t < 512)
      a.selected[row * 512 + t] = t < visible ? t : -1;
    return;
  }
  using Impl = sglang::device::topk::TopKRegister<2>;
  __shared__ typename Impl::Smem smem;
  __shared__ int32_t selected[2048];
  // Bitmap of the selected raw indices (< 32 * kWords) and per-word prefix counts.
  __shared__ uint32_t bits[kWords], prefix[kWords];
  __shared__ uint32_t set_bits;
  if (t < kWords)
    bits[t] = 0;
  sglang::device::topk::TopKProblem problem{a.scores + row * a.score_stride,
                                            selected, 512, visible};
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6
  if constexpr (kWords == 128) {
    if (PacketSelect::Run(problem, a.selected + row * 512, &smem, prefix))
      return;
    __syncthreads();
  }
#endif
#endif
  Impl::forward<false>(problem, &smem);
  __syncthreads();
  // FlashInfer deterministic mode orders the exact selected set by raw index.
  // A set of 512 distinct indices is ordered by its bitmap: an index's rank is
  // the number of selected indices below it. If two slots hold the same index
  // (filler emission), the received bitonic sort orders the multiset instead.
  if (t < 512 && uint32_t(selected[t]) < kWords * 32u)
    atomicOr(&bits[uint32_t(selected[t]) >> 5], 1u << (selected[t] & 31));
  __syncthreads();
  if (t < 32) {
    // kWords / 32 words a lane, or 4 (top-1's 128 words) when every selected index of the
    // row is below 4096 (visible <= 4096: contexts up to ~16K in a graph of 8192 rows).
    if (kWords == 256 && visible > 4096u)
      SelectWarpPrefix<kWords / 32>(bits, prefix, &set_bits, t);
    else
      SelectWarpPrefix<4>(bits, prefix, &set_bits, t);
  }
  __syncthreads();
  if (set_bits == 512) {
    if (t < 512) {
      const uint32_t v = uint32_t(selected[t]), w = v >> 5;
      const uint32_t rank = prefix[w] + __popc(bits[w] & ((1u << (v & 31)) - 1u));
      a.selected[row * 512 + rank] = int32_t(v);
    }
    return;
  }
  // Mode 2 above picks the smallest raw indices at a boundary tie.
  BitonicAscending(selected);
  if (t < 512)
    a.selected[row * 512 + t] = selected[t];
}
