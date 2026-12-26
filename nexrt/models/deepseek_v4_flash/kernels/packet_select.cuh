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

// For an 8K prompt each lane owns one four-score packet. In the common case
// the coarse threshold bin fits in one warp. Select exact ties there, then
// scan packet populations to emit the selected indices directly in raw order.
// Larger tie bins continue through the full deterministic SGLang selector.
struct PacketSelect : sglang::device::topk::TopKRadixBase<12> {
  __device__ static void Init(Smem *s, int t) {
    init_histogram(s->histogram, t);
    if (t == 0) s->count_gt = s->count_eq = 0;
  }
  template <bool GlobalOut = true, int MaxTies = (NEXRT_BATCH_SIZE >= 2 ? 128 : 32)>
  __device__ static bool Run(const sglang::device::topk::TopKProblem &p, int *out,
                             Smem *s, uint32_t *warp_offsets, bool initialized = false) {
    using namespace sglang::device::topk;
    constexpr int kMaxTies = MaxTies;
    const int t = threadIdx.x, lane = t % 32, begin = t * 4;
    if (!initialized) {
      Init(s, t);
      __syncthreads();
    }
    vec_t vals;
    if (begin < p.seq_len) {
#if NEXRT_BATCH_SIZE >= 2
      vals.load(assume_global(p.in), t);
#else
      vals.load(p.in, t);
#endif
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (begin + i < p.seq_len)
          atomicAdd(s->histogram + extract_coarse_bin<12>(vals[i]), 1);
    }
    __syncthreads();
    find_threshold(512, p.seq_len, s, [&](uint32_t bin) {
      const auto edges = coarse_bin_bounds<12>(bin);
      s->v_lo = edges.x;
      s->v_hi = edges.y;
    });
    // Keep the vendor's handling of infinities, signed zero and padding.
    const float lo = s->v_lo, hi = s->v_hi;
    if (!isfinite(lo) || !isfinite(hi) || lo * hi <= 0.f) return false;
    unsigned above = 0, ties = 0;
    if (begin < p.seq_len) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (begin + i < p.seq_len) {
          const float v = vals[i];
          if (v >= hi) above |= 1u << i;
          else if (v >= lo) {
            ties |= 1u << i;
            const int slot = atomicAdd(&s->count_eq, 1);
            if (slot < kMaxTies) s->tie_values[slot] = {v, unsigned(begin + i)};
          }
        }
      }
    }
    unsigned n = __popc(above);
    asm("redux.sync.add.u32 %0, %1, 0xffffffff;" : "=r"(n) : "r"(n));
    if (!lane) atomicAdd(&s->count_gt, n);
    __syncthreads();
    const int count = s->count_eq, need = 512 - int(s->count_gt);
    if (count > kMaxTies || need < 0 || need > count) return false;
    if (need == count) {
      above |= ties;
    } else if (need) {
      __shared__ unsigned long long cutoff;
      if (count <= 32) {
        if (t < 32) {
          unsigned long long key = 0;
          if (lane < count) {
            const auto entry = s->tie_values[lane];
            key = (uint64_t(extract_tie_key(entry.value)) << 32) | ~entry.idx;
          }
          int higher = 0;
#pragma unroll
          for (int i = 0; i < 32; ++i)
            higher += __shfl_sync(0xffffffff, key, i) > key;
          if (lane < count && higher == need - 1) cutoff = key;
        }
      } else if constexpr (kMaxTies > 32) {
        if (t < count) {
          const auto entry = s->tie_values[t];
          const unsigned long long key =
              (uint64_t(extract_tie_key(entry.value)) << 32) | ~entry.idx;
          int higher = 0;
          for (int i = 0; i < count; ++i) {
            const auto other = s->tie_values[i];
            const unsigned long long okey =
                (uint64_t(extract_tie_key(other.value)) << 32) | ~other.idx;
            higher += okey > key;
          }
          if (higher == need - 1) cutoff = key;
        }
      }
      __syncthreads();
      if (ties) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
          if ((ties & (1u << i)) &&
              ((uint64_t(extract_tie_key(vals[i])) << 32) | ~unsigned(begin + i)) >= cutoff)
            above |= 1u << i;
      }
    }
    const unsigned pop = __popc(above);
    const unsigned inclusive = sglang::device::warp::inclusive_sum(pop, unsigned(lane));
    if (lane == 31) warp_offsets[t / 32] = inclusive;
    __syncthreads();
    if (t < 32) {
      const unsigned w = warp_offsets[lane];
      warp_offsets[lane] = sglang::device::warp::inclusive_sum(w, unsigned(lane)) - w;
    }
    __syncthreads();
#if NEXRT_BATCH_SIZE >= 2
    if constexpr (GlobalOut)
      __builtin_assume(__isGlobal(out));
#endif
    unsigned idx = warp_offsets[t / 32] + inclusive - pop;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (above & (1u << i)) out[idx++] = begin + i;
    return true;
  }
};
