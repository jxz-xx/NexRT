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

#pragma once
#include "pdl.cuh"
#if NEXRT_ROWS >= 12
#include <cuda/atomic>
#endif

__device__ __forceinline__ void StoreExpertPlanCounts(ExpertPlan *plan, int count,
                                                      int capacity, int t) {
  const int l1 = count * kL1Tiles + 32, bundle = count >= 16 ? 4 : 2;
  const int l2 = (count + 1) * (64 / bundle);
  if (t == 0) plan->experts = count;
  if (t == 1) plan->l1_tasks = l1;
  if (t == 2) plan->activation_tasks = kRows;
  if (t == 3) plan->l2_bundle = bundle;
  if (t == 4) plan->l2_tasks = l2;
  if (t == 5) plan->workers = min(capacity, max(l1, l2 / 2));
  if (t == 6) plan->next = min(capacity, max(l1, l2 / 2));
  if (t == 7) plan->ready_count = 0;
}

#if NEXRT_ROWS >= 16
template <bool PreCleared = false, int BlockThreads = 128>
#else
template <bool PreCleared = false>
#endif
__device__ __forceinline__ void BuildExpertPlan(const int *indices, int *experts,
                                                int *slots, ExpertPlan *plan,
                                                int capacity) {
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
#if NEXRT_ROWS >= 16
  constexpr int kMaskWords = (kMaxRouted + 31) / 32;
  __shared__ int ids[kMaxRouted], first[256];
  __shared__ unsigned masks[kMaskWords];
#pragma unroll
  for (int i = t; i < kMaxRouted; i += BlockThreads) {
    ids[i] = i < kRows * 6
                 ? cuda::atomic_ref<const int, cuda::thread_scope_device>(indices[i])
                       .load(cuda::memory_order_relaxed)
                 : 0;
    if constexpr (!PreCleared)
      experts[i] = -1;
  }
#pragma unroll
  for (int i = t; i < 256; i += BlockThreads) first[i] = kMaxRouted;
  if constexpr (!PreCleared) {
    if (reinterpret_cast<uintptr_t>(slots) % 16 == 0) {
      for (int i = t; i < kMaxRouted * kTileRows / 4; i += BlockThreads)
        reinterpret_cast<int4 *>(slots)[i] = make_int4(-1, -1, -1, -1);
    } else {
      for (int i = t; i < kMaxRouted * kTileRows; i += BlockThreads) slots[i] = -1;
    }
    for (int i = t; i < kMaxRouted + 1; i += BlockThreads) {
      plan->produced[i] = 0; plan->activated[i] = 0; plan->ready[i] = -1;
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = t; i < kRows * 6; i += BlockThreads)
    atomicMin(first + ids[i], i);
  __syncthreads();
#pragma unroll
  for (int base = 0; base < kMaxRouted; base += BlockThreads) {
    const int i = base + t, w_idx = i / 32;
    if (w_idx < kMaskWords) {
      const bool active = i < kRows * 6 && first[ids[i]] == i;
      const unsigned mask = __ballot_sync(0xffffffffu, active);
      if (lane == 0) masks[w_idx] = mask;
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = t; i < kRows * 6; i += BlockThreads) {
    const int e = ids[i], leader = first[e], owner = leader / 32;
    int d = __popc(masks[owner] & ((1u << (leader % 32)) - 1));
#pragma unroll
    for (int w = 0; w < kMaskWords; ++w)
      if (w < owner) d += __popc(masks[w]);
    if (leader == i) experts[d] = e;
    const int row = i / 6, slot = i % 6;
    bool row_first = true;
#pragma unroll
    for (int s = 0; s < 5; ++s)
      if (s < slot && ids[row * 6 + s] == e) row_first = false;
    if (row_first) slots[d * kTileRows + row] = slot;
  }
  if (warp == 0) {
    int count = 0;
#pragma unroll
    for (int w = 0; w < kMaskWords; ++w) count += __popc(masks[w]);
    StoreExpertPlanCounts(plan, count, capacity, t);
  }
#else
  const int block_threads = blockDim.x;
  __shared__ int ids[kMaxRouted], first[256];
  __shared__ unsigned masks[(kMaxRouted + 31) / 32];
#if NEXRT_ROWS == 12
  if (t < kMaxRouted) {
    ids[t] = t < kRows * 6
                 ? cuda::atomic_ref<const int, cuda::thread_scope_device>(indices[t])
                       .load(cuda::memory_order_relaxed)
                 : 0;
    if constexpr (!PreCleared)
      experts[t] = -1;
  }
#else
  if (t < kMaxRouted) {
    ids[t] = t < kRows * 6 ? indices[t] : 0;
    if constexpr (!PreCleared)
      experts[t] = -1;
  }
#endif
  for (int i = t; i < 256; i += block_threads) first[i] = kMaxRouted;
  if constexpr (!PreCleared) {
    if (reinterpret_cast<uintptr_t>(slots) % 16 == 0) {
      for (int i = t; i < kMaxRouted * kTileRows / 4; i += block_threads)
        reinterpret_cast<int4 *>(slots)[i] = make_int4(-1, -1, -1, -1);
    } else {
      for (int i = t; i < kMaxRouted * kTileRows; i += block_threads) slots[i] = -1;
    }
    if (t < kMaxRouted + 1) {
      plan->produced[t] = 0; plan->activated[t] = 0; plan->ready[t] = -1;
    }
  }
  __syncthreads();
  if (t < kRows * 6) atomicMin(first + ids[t], t);
  __syncthreads();
  const bool active = t < kRows * 6 && first[ids[t]] == t;
  const unsigned mask = __ballot_sync(0xffffffffu, active);
  if (warp < (kMaxRouted + 31) / 32 && lane == 0) masks[warp] = mask;
  __syncthreads();
  if (t < kRows * 6) {
    const int e = ids[t], leader = first[e], owner = leader / 32;
    int d = __popc(masks[owner] & ((1u << (leader % 32)) - 1));
#pragma unroll
    for (int w = 0; w < (kMaxRouted + 31) / 32; ++w)
      if (w < owner) d += __popc(masks[w]);
    if (active) experts[d] = e;
    const int row = t / 6, slot = t % 6;
    bool row_first = true;
#pragma unroll
    for (int s = 0; s < 5; ++s)
      if (s < slot && ids[row * 6 + s] == e) row_first = false;
    if (row_first) slots[d * kTileRows + row] = slot;
  }
  if (warp == 0) {
    int count = 0;
#pragma unroll
    for (int w = 0; w < (kMaxRouted + 31) / 32; ++w) count += __popc(masks[w]);
    StoreExpertPlanCounts(plan, count, capacity, t);
  }
#endif
}


#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6
// A descriptor belongs to the first occurrence of its expert in row-major
// order. One warp handles the first 32 slots, a second handles M6's last four.
__device__ __forceinline__ void BuildSmallExpertPlan(const int *ids, int *experts,
    int *slots, ExpertPlan *plan, int capacity, int *lower_desc) {
  constexpr int n = kRows * 6;
  const int t = threadIdx.x, lane = t % 32;
  __shared__ int lower_count;
  if (t >= (n <= 32 ? 32 : 64))
    return;
  auto describe = [&](int earlier, int offset) {
    const int id = t < n ? ids[t] : 256;
    const unsigned matches = __match_any_sync(0xffffffffu, id);
    const int first = __ffs(matches) - 1;
    const unsigned leaders = __ballot_sync(0xffffffffu, t < n && lane == first && earlier < 0);
    const int d = earlier >= 0 ? earlier : offset + __popc(leaders & ((1u << first) - 1));
    if (t < n) {
      if (lane == first && earlier < 0) {
        experts[d] = id;
        if constexpr (n > 32)
          if (t < 32) lower_desc[id] = d;
      }
      bool row_first = true;
#pragma unroll
      for (int s = 0; s < 5; ++s)
        if (s < t % 6 && ids[(t / 6) * 6 + s] == id) row_first = false;
      if (row_first)
        slots[d * kTileRows + t / 6] = t % 6;
    }
    return offset + __popc(leaders);
  };
  int count = 0;
  if (t < 32) {
    count = describe(-1, 0);
    if constexpr (n > 32)
      if (t == 0) lower_count = count;
  }
  if constexpr (n > 32) {
    asm volatile("bar.sync 1, 64;" ::: "memory");
    if (t < 32)
      return;
    count = describe(t < n ? lower_desc[ids[t]] : -1, lower_count);
  }
  StoreExpertPlanCounts(plan, count, capacity, lane);
}
#endif

// Up to eight rows, cluster 0 publishes all IDs before CTA0 plans. Twelve
// rows use the following batch-plan launch, so these CTAs are independent.
#if NEXRT_ROWS >= 16
template <bool Hash, bool PreReleasedX = false>
#else
template <bool Hash>
#endif
__global__
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6
    __launch_bounds__(128 * kRows)
#elif NEXRT_ROWS >= 16
    __launch_bounds__(256)
#else
    __launch_bounds__(128)
#if NEXRT_ROWS <= 8
    __cluster_dims__(8, 1, 1)
#endif
#endif
    void Dsv4M8MoeFrontKernel(
        const __nv_bfloat16 *x, const float *logits, const float *bias,
        const int *table, const int64_t *tokens, int *indices, float *weights,
        float *scores, int *status, int *experts, int *slots, ExpertPlan *plan,
        uint8_t *xq, uint8_t *xs, uint8_t *rxq, float *rxs, int capacity) {
  NEXRT_PDL_TRIGGER();
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6
  const int t = threadIdx.x;
  if (blockIdx.x == 0) {
    const int row = t / 128, tid = t % 128, lane = tid % 32, warp = tid / 32;
    const int bar_id = row + 1;
    __shared__ float values[kRows][256], warp_values[kRows][4][6];
    __shared__ int warp_ids[kRows][4][6], selected[kRows * 6];
    __shared__ int lower_desc[256];
    float b_pre[2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
      b_pre[i] = Hash ? 0.f : bias[tid + 128 * i];
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("" : "+l"(logits), "+l"(status) :: "memory");
    if (t < kMaxRouted)
      experts[t] = -1;
    if (t < kMaxRouted * kTileRows)
      slots[t] = -1;
    if (t <= kMaxRouted) {
      plan->produced[t] = 0;
      plan->activated[t] = 0;
      plan->ready[t] = -1;
    }
    if constexpr (kRows == 6)
      if (t < 256) lower_desc[t] = -1;
    float choose[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int e = tid + 128 * i;
      const float lv = logits[row * 256 + e];
      const float s = Hash ? sqrtf(fmaxf(lv, 0.f) + log1pf(expf(-fabsf(lv))))
                           : sglang::moe::route_warp::sqrtsoftplus(lv);
      values[row][e] = scores[row * 256 + e] = s;
      choose[i] = s + b_pre[i];
    }
    asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");
    if constexpr (Hash) {
      if (tid == 0) {
        const int64_t token = tokens[row];
        const bool good = token >= 0 && token < 129280;
        if (!good)
          atomicOr(status, 1);
        for (int s = 0; s < 6; ++s)
          selected[row * 6 + s] = good ? table[token * 6 + s] : 0;
      }
    } else {
      for (int s = 0; s < 6; ++s) {
        float best = WarpMax(fmaxf(choose[0], choose[1]));
        int winner = 256;
        for (int i = 0; i < 2; ++i)
          if (choose[i] == best)
            winner = min(winner, tid + 128 * i);
        winner = __reduce_min_sync(0xffffffffu, winner);
        if (lane == 0) {
          warp_values[row][warp][s] = best;
          warp_ids[row][warp][s] = winner;
        }
        for (int i = 0; i < 2; ++i)
          if (tid + 128 * i == winner)
            choose[i] = -CUDART_INF_F;
      }
      asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");
      if (warp == 0) {
        int pos = 0;
        for (int s = 0; s < 6; ++s) {
          const float score = lane < 4 ? warp_values[row][lane][pos] : -CUDART_INF_F;
          const float best = WarpMax(score);
          const int id = lane < 4 ? warp_ids[row][lane][pos] : 256;
          const int winner = __reduce_min_sync(0xffffffffu, score == best ? id : 256);
          if (lane == 0)
            selected[row * 6 + s] = winner;
          if (id == winner)
            ++pos;
        }
      }
    }
    asm volatile("bar.sync %0, 128;" :: "r"(bar_id) : "memory");
    if (tid < 32) {
      const float value = tid < 6 ? values[row][selected[row * 6 + tid]] : 0.f;
      float total = value;
      for (int d = Hash ? 16 : 4; d; d >>= 1)
        total += __shfl_xor_sync(0xffffffff, total, d);
      if (tid < 6) {
        indices[row * 6 + tid] = selected[row * 6 + tid];
        if constexpr (Hash)
          weights[row * 6 + tid] = (value / (total + 1.e-20f)) * 1.5f;
        else
          weights[row * 6 + tid] = sglang::moe::route_warp::ptx::div_full(
                                        value, total > 0.f ? total : 1.f) *
                                    1.5f;
      }
    }
    __syncthreads();
    BuildSmallExpertPlan(selected, experts, slots, plan, capacity, lower_desc);
    return;
  }
  constexpr int GroupsPerCta = (kRows == 4) ? 4 : 6;
  if (xq && blockIdx.x < 1 + 32) {
    const int job = (blockIdx.x - 1) * GroupsPerCta + (t / 128);
    const int row = job / 32, group = job % 32;
    const int lane = t % 32, warp = t / 32;
    const int offset = row * 4096 + group * 128 + t % 128;
    const float value = __bfloat162float(x[offset]);
    float amax = WarpMax(fabsf(value));
    __shared__ float maxima[24];
    if (lane == 0)
      maxima[warp] = amax;
    __syncthreads();
    const int w = (t / 128) * 4;
    amax = fmaxf(1.e-4f, fmaxf(fmaxf(maxima[w], maxima[w + 1]),
                               fmaxf(maxima[w + 2], maxima[w + 3])));
    const int exponent = static_cast<int>(ceilf(log2f(amax / 448.f)));
    xq[offset] = __nv_cvt_float_to_fp8(ldexpf(value, -exponent), __NV_SATFINITE,
                                       __NV_E4M3);
    if (t % 128 < 4)
      xs[row * 128 + group * 4 + t % 128] = exponent + 127;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }
  const int row = blockIdx.x - (xq ? (1 + 32) : 1);
  if (row >= kRows) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }
  constexpr int Threads = (kRows == 4) ? 512 : 512;
  if (t >= Threads) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }
  const int lane = t % 32, warp = t / 32;
  float values[4096 / Threads], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4096 / Threads; ++i) {
    values[i] = __bfloat162float(x[row * 4096 + t + i * Threads]);
    amax = fmaxf(amax, fabsf(values[i]));
  }
  __shared__ float maxima[Threads / 32];
  amax = WarpMax(amax);
  if (lane == 0)
    maxima[warp] = amax;
  asm volatile("bar.sync 1, %0;" :: "n"(Threads) : "memory");
#pragma unroll
  for (int i = 0; i < Threads / 32; ++i)
    amax = fmaxf(amax, maxima[i]);
  const float quant =
      amax > 0.f ? __fdividef(448.f, fmaxf(amax, 448.f / 0x1.fffffep127f))
                 : 1.f;
  const int output_lane = (t & ~15) + 2 * (t & 7) + ((t >> 3) & 1);
  if (t == 0)
    rxs[row] = __fdividef(1.f, quant);
#pragma unroll
  for (int i = 0; i < 4096 / Threads; ++i)
    rxq[row * 4096 + output_lane + i * Threads] =
        __nv_cvt_float_to_fp8(values[i] * quant, __NV_SATFINITE, __NV_E4M3);
  asm volatile("griddepcontrol.wait;" ::: "memory");
#elif NEXRT_ROWS >= 16
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  if (blockIdx.x < kRows) {
    float b_pre = !Hash ? bias[t] : 0.f;
    if (blockIdx.x == 0) {
      if (t < kMaxRouted)
        experts[t] = -1;
      if (t <= kMaxRouted)
        plan->produced[t] = 0;
      if (reinterpret_cast<uintptr_t>(slots) % 16 == 0) {
        for (int i = t; i < kMaxRouted * kTileRows / 4; i += 256)
          reinterpret_cast<int4 *>(slots)[i] = make_int4(-1, -1, -1, -1);
      } else {
        for (int i = t; i < kMaxRouted * kTileRows; i += 256)
          slots[i] = -1;
      }
      __threadfence_block();
    }
    asm volatile("griddepcontrol.wait;" : "+l"(logits), "+l"(status)
                 : "f"(b_pre) : "memory");
    const int row = blockIdx.x;
    __shared__ float values[256], warp_values[8][6];
    __shared__ int warp_ids[8][6], selected[6];
    const float lv = logits[row * 256 + t];
    const float s = Hash ? sqrtf(fmaxf(lv, 0.f) + log1pf(expf(-fabsf(lv))))
                         : sglang::moe::route_warp::sqrtsoftplus(lv);
    values[t] = scores[row * 256 + t] = s;
    float choose = s + b_pre;
    __syncthreads();
    if constexpr (Hash) {
      if (t == 0) {
        const int64_t token = tokens[row];
        const bool good = token >= 0 && token < 129280;
        if (!good)
          atomicOr(status, 1);
        for (int step = 0; step < 6; ++step)
          selected[step] = good ? table[token * 6 + step] : 0;
      }
    } else {
      for (int step = 0; step < 6; ++step) {
        const float best = WarpMax(choose);
        const int winner = __reduce_min_sync(0xffffffffu, choose == best ? t : 256);
        if (lane == 0) {
          warp_values[warp][step] = best;
          warp_ids[warp][step] = winner;
        }
        if (t == winner)
          choose = -CUDART_INF_F;
      }
      __syncthreads();
      if (warp == 0) {
        int pos = 0;
        for (int step = 0; step < 6; ++step) {
          const float score = lane < 8 ? warp_values[lane][pos] : -CUDART_INF_F;
          const float best = WarpMax(score);
          const int id = lane < 8 ? warp_ids[lane][pos] : 256;
          const int winner = __reduce_min_sync(0xffffffffu, score == best ? id : 256);
          if (lane == 0)
            selected[step] = winner;
          if (id == winner)
            ++pos;
        }
      }
    }
    __syncthreads();
    if (t < 32) {
      const float value = t < 6 ? values[selected[t]] : 0.f;
      float total = value;
      for (int d = Hash ? 16 : 4; d; d >>= 1)
        total += __shfl_xor_sync(0xffffffff, total, d);
      if (t < 6) {
        cuda::atomic_ref<int, cuda::thread_scope_device>(indices[row * 6 + t])
            .store(selected[t], cuda::memory_order_relaxed);
        if constexpr (Hash)
          weights[row * 6 + t] = (value / (total + 1.e-20f)) * 1.5f;
        else
          weights[row * 6 + t] = sglang::moe::route_warp::ptx::div_full(
                                     value, total > 0.f ? total : 1.f) *
                                 1.5f;
      }
    }
    __syncthreads();
    __shared__ int arrived_last;
    if (t == 0) {
      const int prior = cuda::atomic_ref<int, cuda::thread_scope_device>(plan->front_arrived)
                            .fetch_add(1, cuda::memory_order_acq_rel);
      if (prior == kRows - 1) {
        cuda::atomic_ref<int, cuda::thread_scope_device>(plan->front_arrived)
            .store(0, cuda::memory_order_relaxed);
        arrived_last = 1;
      } else {
        arrived_last = 0;
      }
    }
    __syncthreads();
    if (arrived_last)
      BuildExpertPlan<true, 256>(indices, experts, slots, plan, capacity);
    return;
  }
  if constexpr (!PreReleasedX)
    asm volatile("griddepcontrol.wait;" : "+l"(x) :: "memory");
  if (xq && blockIdx.x < 17 * kRows) {
    const int job = (blockIdx.x - kRows) * 2 + (t / 128);
    const int row = job / 32, group = job % 32;
    const int offset = row * 4096 + group * 128 + t % 128;
    const float value = __bfloat162float(x[offset]);
    float amax = WarpMax(fabsf(value));
    __shared__ float maxima[8];
    if (lane == 0)
      maxima[warp] = amax;
    __syncthreads();
    const int w = (t / 128) * 4;
    amax = fmaxf(1.e-4f, fmaxf(fmaxf(maxima[w], maxima[w + 1]),
                               fmaxf(maxima[w + 2], maxima[w + 3])));
    const int exponent = static_cast<int>(ceilf(log2f(amax / 448.f)));
    xq[offset] = __nv_cvt_float_to_fp8(ldexpf(value, -exponent), __NV_SATFINITE,
                                       __NV_E4M3);
    if (t % 128 < 4)
      xs[row * 128 + group * 4 + t % 128] = exponent + 127;
    if constexpr (PreReleasedX)
      asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }
  const int row = blockIdx.x - (xq ? 17 * kRows : kRows);
  if (row >= kRows) {
    if constexpr (PreReleasedX)
      asm volatile("griddepcontrol.wait;" ::: "memory");
    return;
  }
  __nv_bfloat16 values[16];
  float amax = 0.f;
  const int k = row * 4096 + t * 16;
  const uint4 lo = RouterLoad8<false>(x + k), hi = RouterLoad8<false>(x + k + 8);
  memcpy(values, &lo, sizeof(lo));
  memcpy(values + 8, &hi, sizeof(hi));
#pragma unroll
  for (int j = 0; j < 16; ++j)
    amax = fmaxf(amax, fabsf(__bfloat162float(values[j])));
  __shared__ float maxima[8];
  amax = WarpMax(amax);
  if (lane == 0) maxima[warp] = amax;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmaxf(amax, maxima[i]);
  const float quant =
      amax > 0.f ? __fdividef(448.f, fmaxf(amax, 448.f / 0x1.fffffep127f)) : 1.f;
  if (t == 0) rxs[row] = __fdividef(1.f, quant);
  uint16_t pairs[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    pairs[j] = __nv_cvt_float2_to_fp8x2(
        make_float2(__bfloat162float(values[j]) * quant,
                    __bfloat162float(values[8 + j]) * quant),
        __NV_SATFINITE, __NV_E4M3);
  }
  uint4 packed;
  memcpy(&packed, pairs, sizeof(packed));
  uint8_t *dst = rxq + row * 4096 + t * 16;
  if (reinterpret_cast<uintptr_t>(dst) % 16 == 0)
    *reinterpret_cast<uint4 *>(dst) = packed;
  else
    memcpy(dst, pairs, sizeof(pairs));
  if constexpr (PreReleasedX)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#else
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  constexpr int kFrontRouteCtas = (kRows == 12) ? kRows : kTileRows;
  if (blockIdx.x < kFrontRouteCtas) {
    float b_pre[2] = {};
    if (blockIdx.x < kRows && !Hash) {
      b_pre[0] = bias[t];
      b_pre[1] = bias[t + 128];
    }
#if NEXRT_ROWS == 8 || NEXRT_ROWS == 12
    if (blockIdx.x == 0) {
      if (t < kMaxRouted)
        experts[t] = -1;
      if (t <= kMaxRouted)
        plan->produced[t] = 0;
      if (reinterpret_cast<uintptr_t>(slots) % 16 == 0) {
        for (int i = t; i < kMaxRouted * kTileRows / 4; i += 128)
          reinterpret_cast<int4 *>(slots)[i] = make_int4(-1, -1, -1, -1);
      } else {
        for (int i = t; i < kMaxRouted * kTileRows; i += 128)
          slots[i] = -1;
      }
#if NEXRT_ROWS == 12
      __threadfence_block();
#endif
    }
#endif
    asm volatile("griddepcontrol.wait;" : "+l"(logits), "+l"(status)
                 : "f"(b_pre[0]), "f"(b_pre[1]) : "memory");
    if (blockIdx.x < kRows) {
      const int row = blockIdx.x, tid = threadIdx.x;
      __shared__ float values[256], warp_values[4][6];
      __shared__ int warp_ids[4][6], selected[6];
      float choose[2];
      for (int i = 0; i < 2; ++i) {
        const int e = tid + 128 * i;
        const float x = logits[row * 256 + e];
        const float s = Hash ? sqrtf(fmaxf(x, 0.f) + log1pf(expf(-fabsf(x))))
                             : sglang::moe::route_warp::sqrtsoftplus(x);
        values[e] = scores[row * 256 + e] = s;
        choose[i] = s + b_pre[i];
      }
      __syncthreads();
      if constexpr (Hash) {
        if (tid == 0) {
          const int64_t token = tokens[row];
          const bool good = token >= 0 && token < 129280;
          if (!good)
            atomicOr(status, 1);
          for (int s = 0; s < 6; ++s)
            selected[s] = good ? table[token * 6 + s] : 0;
        }
      } else {
        // A global top-6 member must be in its own warp's top-6. Select those
        // lists without CTA barriers, then merge four heads in the first warp.
        for (int s = 0; s < 6; ++s) {
          float best = WarpMax(fmaxf(choose[0], choose[1]));
          int winner = 256;
          for (int i = 0; i < 2; ++i)
            if (choose[i] == best)
              winner = min(winner, tid + 128 * i);
          winner = __reduce_min_sync(0xffffffffu, winner);
          if (lane == 0) {
            warp_values[warp][s] = best;
            warp_ids[warp][s] = winner;
          }
          for (int i = 0; i < 2; ++i)
            if (tid + 128 * i == winner)
              choose[i] = -CUDART_INF_F;
        }
        __syncthreads();
        if (warp == 0) {
          int pos = 0;
          for (int s = 0; s < 6; ++s) {
            const float score =
                lane < 4 ? warp_values[lane][pos] : -CUDART_INF_F;
            const float best = WarpMax(score);
            const int id = lane < 4 ? warp_ids[lane][pos] : 256;
            const int winner =
                __reduce_min_sync(0xffffffffu, score == best ? id : 256);
            if (lane == 0)
              selected[s] = winner;
            if (id == winner)
              ++pos;
          }
        }
      }
      __syncthreads();
      if (tid < 32) {
        const float value = tid < 6 ? values[selected[tid]] : 0.f;
        float total = value;
        for (int d = Hash ? 16 : 4; d; d >>= 1)
          total += __shfl_xor_sync(0xffffffff, total, d);
        if (tid < 6) {
#if NEXRT_ROWS == 12
          cuda::atomic_ref<int, cuda::thread_scope_device>(indices[row * 6 + tid])
              .store(selected[tid], cuda::memory_order_relaxed);
#else
          indices[row * 6 + tid] = selected[tid];
#endif
          if constexpr (Hash)
            weights[row * 6 + tid] = (value / (total + 1.e-20f)) * 1.5f;
          else
            weights[row * 6 + tid] = sglang::moe::route_warp::ptx::div_full(
                                         value, total > 0.f ? total : 1.f) *
                                     1.5f;
        }
      }
    }
    if constexpr (kRows <= 8) {
      cooperative_groups::this_cluster().sync();
      if (blockIdx.x == 0) BuildExpertPlan<kRows == 8>(indices, experts, slots, plan, capacity);
    }
#if NEXRT_ROWS == 12
    __syncthreads();
    __shared__ int arrived_last;
    if (t == 0) {
      const int prior = cuda::atomic_ref<int, cuda::thread_scope_device>(plan->front_arrived)
                            .fetch_add(1, cuda::memory_order_acq_rel);
      if (prior == kRows - 1) {
        cuda::atomic_ref<int, cuda::thread_scope_device>(plan->front_arrived)
            .store(0, cuda::memory_order_relaxed);
        arrived_last = 1;
      } else {
        arrived_last = 0;
      }
    }
    __syncthreads();
    if (arrived_last)
      BuildExpertPlan<true>(indices, experts, slots, plan, capacity);
#endif
    return;
  }
// Quantization consumes the caller's activation, including when the front is
  // launched directly after a PDL producer rather than the fused router.
  asm volatile("griddepcontrol.wait;" : "+l"(x) :: "memory");
  if (xq && blockIdx.x < kFrontRouteCtas + 32 * kRows) {
    const int job = blockIdx.x - kFrontRouteCtas;
    const int row = job / 32, group = job % 32;
    const int offset = row * 4096 + group * 128 + t % 128;
    const float value = __bfloat162float(x[offset]);
    float amax = WarpMax(fabsf(value));
    __shared__ float maxima[8];
    if (lane == 0)
      maxima[warp] = amax;
    __syncthreads();
    const int w = (t / 128) * 4;
    amax = fmaxf(1.e-4f, fmaxf(fmaxf(maxima[w], maxima[w + 1]),
                               fmaxf(maxima[w + 2], maxima[w + 3])));
    const int exponent = static_cast<int>(ceilf(log2f(amax / 448.f)));
    xq[offset] = __nv_cvt_float_to_fp8(ldexpf(value, -exponent), __NV_SATFINITE,
                                       __NV_E4M3);
    if (t % 128 < 4)
      xs[row * 128 + group * 4 + t % 128] = exponent + 127;
    return;
  }
  const int row = blockIdx.x - (xq ? (kFrontRouteCtas + 32 * kRows) : kFrontRouteCtas);
  if (row >= kRows) {
    return;
  }
  // A lane owns two aligned K16 atoms and writes each in Humming order.
  __nv_bfloat16 values[2][16];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int k = row * 4096 + (t + i * 128) * 16;
    const uint4 lo = RouterLoad8<false>(x + k), hi = RouterLoad8<false>(x + k + 8);
    memcpy(values[i], &lo, sizeof(lo));
    memcpy(values[i] + 8, &hi, sizeof(hi));
#pragma unroll
    for (int j = 0; j < 16; ++j)
      amax = fmaxf(amax, fabsf(__bfloat162float(values[i][j])));
  }
  __shared__ float maxima[4];
  amax = WarpMax(amax);
  if (lane == 0) maxima[warp] = amax;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) amax = fmaxf(amax, maxima[i]);
  const float quant =
      amax > 0.f ? __fdividef(448.f, fmaxf(amax, 448.f / 0x1.fffffep127f)) : 1.f;
  if (t == 0) rxs[row] = __fdividef(1.f, quant);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    uint16_t pairs[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      pairs[j] = __nv_cvt_float2_to_fp8x2(
          make_float2(__bfloat162float(values[i][j]) * quant,
                      __bfloat162float(values[i][8 + j]) * quant),
          __NV_SATFINITE, __NV_E4M3);
    }
    uint4 packed;
    memcpy(&packed, pairs, sizeof(packed));
    uint8_t *dst = rxq + row * 4096 + (t + i * 128) * 16;
    if (reinterpret_cast<uintptr_t>(dst) % 16 == 0)
      *reinterpret_cast<uint4 *>(dst) = packed;
    else
      memcpy(dst, pairs, sizeof(pairs));
  }
#endif
}

__global__ void Dsv4BatchPlan(const int *indices, int *experts, int *slots,
                             ExpertPlan *plan, int capacity) {
  NEXRT_PDL_ENTER();
#if NEXRT_ROWS >= 16
  BuildExpertPlan<false, (kMaxRouted >= 128 ? 256 : 128)>(indices, experts, slots, plan, capacity);
#else
  BuildExpertPlan(indices, experts, slots, plan, capacity);
#endif
}
