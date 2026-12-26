// Derived from SGLang 3fa242f27c5e6caca28ccd2538f2043eec654740, Apache-2.0 (LICENSE).
// Modified: standalone compatibility header, mode 2, cluster paths removed;
// signed-zero tie keys match FlashInfer's FP32 ordered-key convention.
/// \file topk_impl.cuh
/// \brief DeepSeek-V4 (DSA indexer) top-k implementation classes.
///
/// This header holds ONLY the device-side implementation classes + helpers; the
/// `__global__` kernels and the host dispatcher live in csrc/deepseek_v4/topk_v2.cuh.
///
/// Design notes:
///  - top-k (`topk`) is a *runtime* value (<= kMaxTopK = 2048), never a
///    compile-time constant.
///  - the dispatcher optionally transforms selected raw indices through a page
///    table after the device implementation writes them.
///  - each block reads its own `seq_len` (per-batch ragged lengths) -- the host
///    launches one universal kernel and dispatches per block.
///  - the dispatcher selects cluster size 8 or 16 from the probed occupancy.
///
/// Algorithm: fp16 coarse histogram -> threshold bin -> fp32-boundary collect ->
/// exact radix tie-break, plus (exact modes) an exact-key refinement when the
/// threshold bin overflows the staging buffer (refine_ties).

#pragma once

#include "topk_compat.cuh"
#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <limits>
#define SGL_TOPK_MODE 2

// The exactness contract, chosen once per process (SGLANG_TOPK_V2_MODE -> -DSGL_TOPK_MODE).
#ifdef SGL_TYPE_CHECKING
#define SGL_TOPK_MODE 0
#endif

#ifndef SGL_TOPK_MODE
#error "SGL_TOPK_MODE must be defined: 0 fast, 1 exact, 2 deterministic"
#endif
static_assert(SGL_TOPK_MODE >= 0 && SGL_TOPK_MODE <= 2, "SGL_TOPK_MODE must be 0, 1 or 2");
// Each mode's symbols live in their own inline namespace, so modules built with
// different modes can be loaded into one process without colliding.
#define SGL_TOPK_CONCAT_IMPL(a, b) a##b
#define SGL_TOPK_CONCAT(a, b) SGL_TOPK_CONCAT_IMPL(a, b)
#define SGL_TOPK_MODE_NAMESPACE SGL_TOPK_CONCAT(topk_mode_, SGL_TOPK_MODE)

namespace sglang {

namespace device::topk {

inline namespace SGL_TOPK_MODE_NAMESPACE {

/// What the selection guarantees beyond the above-threshold set.
/// - FAST: a threshold bin with more than kMaxNumTie members keeps an arbitrary subset of them.
/// - EXACT: the selected values equal torch.topk's multiset; ties at the k-th value are arbitrary.
/// - DETERMINISTIC: EXACT, and the selected set is the same on every run.
enum class Exactness : uint32_t { FAST = 0, EXACT = 1, DETERMINISTIC = 2 };
inline constexpr Exactness kExactness = static_cast<Exactness>(SGL_TOPK_MODE);
inline constexpr bool kExact = kExactness != Exactness::FAST;
inline constexpr bool kDeterministic = kExactness == Exactness::DETERMINISTIC;
/// Mode 2's cluster tie keys order equal values by a 20-bit row index; longer rows are rejected.
inline constexpr uint32_t kDeterministicIdxBits = 20;

/// Hints that `value` is warp-uniform so it can live in a uniform register. The
/// caller must already guarantee that: on ROCm this is the identity, since the
/// 32-bit mask below covers only half of a 64-lane wavefront and there is no
/// uniform register file to hint at.
template <typename T>
SGL_DEVICE T broadcast(T value, uint32_t src = 0) {
#if defined(USE_ROCM)
  static_cast<void>(src);
  return value;
#else
  return __shfl_sync(0xFFFFFFFF, value, src);
#endif
}

template <typename... Smems>
struct MaxSmem {
  static constexpr size_t kSize = std::max({sizeof(Smems)...});
  static constexpr size_t kAlign = std::max({alignof(Smems)...});
  alignas(kAlign) uint8_t storage[kSize];
};

// ---------------------------------------------------------------------------
// Order-preserving float -> integer key extraction
// ---------------------------------------------------------------------------

SGL_DEVICE uint32_t extract_exact_bin(float x) {
  uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

/// Tie resolution retains signed-zero ordering to match FlashInfer.
SGL_DEVICE uint32_t extract_tie_key(float x) {
  return extract_exact_bin(x);
}

constexpr float padding_value() {
  return std::numeric_limits<float>::quiet_NaN();
}

constexpr float infinity_value() {
  return std::numeric_limits<float>::infinity();
}

template <uint32_t kBits>
SGL_DEVICE uint32_t extract_coarse_bin(float x) {
  static_assert(0 < kBits && kBits < 15);
  const auto bits = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(x))) << 16;
  const auto sign = static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31);
  return (bits ^ (sign | 0x80000000u)) >> (32 - kBits);
}

/// fp32 bounds {lo, hi} of coarse bin `bin`: "above" iff v >= hi, "tie" iff v >= lo and
/// not above, agreeing with extract_coarse_bin<kBits> on every non-NaN score. A zero hi
/// moves to the smallest subnormal, since fp32 compares cannot put -0.0 below +0.0. The
/// inf bin holds +inf, so its hi is a NaN (nothing is above it; write the tie test as
/// !(v >= hi)); bins above it hold only NaN and get NaN edges (nothing collected).
template <uint32_t kBits>
SGL_DEVICE float2 coarse_bin_bounds(uint32_t bin) {
  constexpr uint32_t kShift = 16 - kBits;
  static_assert(kShift >= 1, "edge keys must be even for the rounding rule below");
  constexpr uint32_t kNegInfBin = 0x03FFu >> kShift;  // bin holding the -inf key
  constexpr uint32_t kInfBin = 0xFC00u >> kShift;     // bin holding the +inf key
  // ordered16 edge keys, {lo, hi} packed in the {low, high} halves.
  const uint32_t keys = (bin << kShift) | ((bin + 1) << (kShift + 16));
  // ordered16 -> fp16 bits per half: ~key below 0x8000 (negative), key ^ 0x8000 above.
  const auto to_fp32 = [](uint32_t k) {
    const uint32_t bits = k ^ 0x80008000u ^ ((~k >> 15) & 0x00010001u) * 0x7FFFu;
    return cast<fp32x2_t>(*reinterpret_cast<const fp16x2_t*>(&bits));
  };
  const auto [v_lo, v_hi] = to_fp32(keys);
  const auto [u_lo, u_hi] = to_fp32(keys - 0x00010001u);
  // Exact midpoints of adjacent fp16 values; the clamp puts one against inf on the
  // +/-65520 overflow point.
  const auto midpoint = [](float a, float b) { return fminf(fmaxf(0.5f * (a + b), -65520.0f), 65520.0f); };
  const int32_t lo = __float_as_int(midpoint(v_lo, u_lo));
  const int32_t hi = __float_as_int(midpoint(v_hi, u_hi));
  // Ties round to even and edge keys are even, so negative edges sit one ulp above
  // the midpoint. A zero hi steps past +0.
  const float lo_edge = __int_as_float(lo + (lo >> 31));
  const float hi_edge = __int_as_float(hi + (hi >> 31) + (hi == 0));
  const float nan = __int_as_float(0x7F800001);
  return {bin <= kNegInfBin ? -infinity_value() : bin > kInfBin ? nan : lo_edge, bin >= kInfBin ? nan : hi_edge};
}

/// The score pointer, asserted global. Loads through a pointer that crossed an asm
/// memory clobber (the PDL wait) or a call otherwise lose the global address space
/// and become generic LD.E; call this on a local copy after the clobber.
SGL_DEVICE const float* assume_global(const float* ptr) {
#if !defined(USE_ROCM)
  __builtin_assume(__isGlobal(ptr));
#endif
  return ptr;
}

SGL_DEVICE uint32_t warp_sum_bool(bool pred, uint32_t mask = 0xFFFFFFFF) {
#ifdef USE_ROCM
  // The ballot covers the whole hardware wave, which on wave64 holds two of
  // these 32-lane logical warps, so a plain __popc would report the wave's
  // lower half to both of them. Shift the caller's mask onto this warp's half
  // and count all 64 bits. __lane_id() / kWarpSize is 0 on wave32.
  const uint32_t half = __lane_id() / kWarpSize;
  return __popcll(__ballot(pred) & (static_cast<uint64_t>(mask) << (kWarpSize * half)));
#else
  return __popc(__ballot_sync(mask, pred));
#endif
}

struct alignas(8) TieValue {
  float value;
  uint32_t idx;
  inline static constexpr TieValue invalid() {
    return TieValue{padding_value(), 0xFFFFFFFFu};
  }
};

// ---------------------------------------------------------------------------
// Per-batch problem description + page-table transform sink
// ---------------------------------------------------------------------------

struct TopKProblem {
  const float* __restrict__ in;
  int32_t* __restrict__ out;  // page_indices [topk]
  uint32_t topk;
  uint32_t seq_len;
  int32_t bias = 0;
  uint32_t input_start = 0;  // needed by ragged mode

  SGL_DEVICE void emit(uint32_t pos, uint32_t raw_idx) const {
    out[pos] = static_cast<int32_t>(raw_idx) + bias;
  }
};

// ---------------------------------------------------------------------------
// Shared configuration + tie handling (exact radix select on the threshold bin)
// ---------------------------------------------------------------------------

struct TopKConfig {
  static constexpr uint32_t kMaxTopK = 2048;
  static constexpr uint32_t kBlockSize = 1024;
  static constexpr uint32_t kOccupancy = 2;
  static constexpr uint32_t kNumWarps = kBlockSize / kWarpSize;
  // kMaxNumTie must be >= kMaxTopK: the collect pass keeps at most kMaxNumTie
  // threshold-bin candidates, and up to `topk` output slots may have to be
  // filled from them (above_count can be 0, e.g. heavily tied or all-inf
  // scores). A smaller cap leaves slots that handle_tie can only pad, and
  // padded slots inside the first min(seq_len, topk) entries are dereferenced
  // by downstream sparse attention.
  static constexpr uint32_t kMaxNumTie = 2048;
  static constexpr uint32_t kRadixSize = 1 << 8;
  // Radix width of the threshold-bin refinement (refine_ties). Wider
  // than kRadixSize so that ceil(32 / kRefineBits) == 3 rounds cover the whole
  // key: the histogram overlays the tie staging buffer, which that path
  // re-derives anyway, so the extra bins are free. 12 is the widest that fits.
  static constexpr uint32_t kRefineBits = 12;
  static constexpr uint32_t kRefineSize = 1 << kRefineBits;
  static constexpr uint32_t kRefineItems = kRefineSize / kBlockSize;
  static_assert(
      kRefineSize * sizeof(uint32_t) <= kMaxNumTie * sizeof(TieValue),
      "the refinement histogram must fit the tie staging buffer it overlays");
  static_assert(kRefineSize % kBlockSize == 0);
  static constexpr uint32_t kTopKItems = (kMaxTopK + kBlockSize - 1) / kBlockSize;
  // tie candidates owned per thread in the strided handle_tie loops
  static constexpr uint32_t kTieItems = kMaxNumTie / kBlockSize;
  static_assert(kMaxNumTie >= kMaxTopK && kMaxNumTie % kBlockSize == 0 && kBlockSize % kNumWarps == 0);

  struct TieHandleSmem {
    struct MatchBin {
      uint32_t bin;
      uint32_t above_count;
      uint32_t equal_count;
    };
    uint32_t counter;
    uint32_t counter_final;
    MatchBin match;
    uint32_t warp_sum[kNumWarps];
    uint32_t histogram[2][kRadixSize];
  };

  /// Resolve the threshold bin's ties exactly. `base` is the number of strictly
  /// "above" elements already emitted (final output starts at slot `base`);
  /// `topk` here is the number of remaining slots to fill (== global_topk - base).
  SGL_DEVICE static void handle_tie(  //
      const TieValue* tie_buffer,
      const TopKProblem& problem,
      const uint32_t base,
      const uint32_t num_ties,
      const uint32_t topk,
      TieHandleSmem* smem) {
    constexpr auto is_greater = [](const TieValue& a, const TieValue& b) {
      return !isnan(a.value) && (isnan(b.value) ||
             (extract_tie_key(a.value) > extract_tie_key(b.value)) ||
             (extract_tie_key(a.value) == extract_tie_key(b.value) && a.idx < b.idx));
    };
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = broadcast(tx / kWarpSize);
    static_assert(kNumWarps == kWarpSize);

    if (num_ties <= topk) {
      for (uint32_t t = tx; t < num_ties; t += kBlockSize) {
        problem.emit(base + t, tie_buffer[t].idx);
      }
      for (uint32_t t = num_ties + tx; t < topk; t += kBlockSize) {
        problem.emit(base + t, base + t);
      }
    } else if (num_ties <= kWarpSize) {
      if (lane_id >= num_ties || warp_id >= num_ties) return;  // some threads are idle
      /// NOTE: use long long to avoid mask overflow when num_tie == 32
      const uint32_t mask = (1ull << num_ties) - 1u;
      const auto tie = tie_buffer[lane_id];
      const auto target = tie_buffer[warp_id];
      const auto rank = warp_sum_bool(is_greater(tie, target), mask);
      if (lane_id == 0 && rank < topk) problem.emit(base + rank, target.idx);
    } else if (num_ties <= kWarpSize * 2) {
      // 64 x 64 topk implementation: each thread takes 2 elements
      const auto warp_id_1 = warp_id + kWarpSize;
      const auto lane_id_1 = lane_id + kWarpSize;
      const auto invalid = TieValue::invalid();
      const auto tie_0 = tie_buffer[lane_id];
      const auto tie_1 = lane_id_1 < num_ties ? tie_buffer[lane_id_1] : invalid;
      const auto target_0 = tie_buffer[warp_id];
      const auto target_1 = tie_buffer[warp_id_1];
      {  // warp_id < kNumWarps < num_ties: always a valid target
        const auto rank_0 = warp_sum_bool(is_greater(tie_0, target_0));
        const auto rank_1 = warp_sum_bool(is_greater(tie_1, target_0));
        const auto rank = rank_0 + rank_1;
        if (lane_id == 0 && rank < topk) problem.emit(base + rank, target_0.idx);
      }
      if (warp_id_1 < num_ties) {
        const auto rank_0 = warp_sum_bool(is_greater(tie_0, target_1));
        const auto rank_1 = warp_sum_bool(is_greater(tie_1, target_1));
        const auto rank = rank_0 + rank_1;
        if (lane_id == 0 && rank < topk) problem.emit(base + rank, target_1.idx);
      }
    } else if (num_ties <= kWarpSize * 4) {
      // 128 x 128 topk implementation: each thread takes 4 elements and does local sort + merge
      const auto invalid = TieValue::invalid();
      const TieValue tie[] = {
          tie_buffer[lane_id + 0 * kWarpSize],
          tie_buffer[lane_id + 1 * kWarpSize],
          lane_id + 2 * kWarpSize < num_ties ? tie_buffer[lane_id + 2 * kWarpSize] : invalid,
          lane_id + 3 * kWarpSize < num_ties ? tie_buffer[lane_id + 3 * kWarpSize] : invalid,
      };
      const TieValue target[] = {
          tie_buffer[warp_id + 0 * kWarpSize],
          tie_buffer[warp_id + 1 * kWarpSize],
          tie_buffer[warp_id + 2 * kWarpSize],
          tie_buffer[warp_id + 3 * kWarpSize],
      };
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i >= 2 && warp_id + i * kWarpSize >= num_ties) break;
        uint32_t rank = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          rank += warp_sum_bool(is_greater(tie[j], target[i]));
        }
        if (lane_id == 0 && rank < topk) problem.emit(base + rank, target[i].idx);
      }
    } else if (num_ties <= kBlockSize) {
      // Common case: one candidate per thread.
      return radix_tie_select<1>(tie_buffer, problem, base, num_ties, topk, smem);
    } else {
      // Rare overflow case.
      static_assert(kTieItems == 2);
      return radix_tie_select<2>(tie_buffer, problem, base, num_ties, topk, smem);
    }
  }

  /// Threshold-digit search over the kRefineSize-bin refinement histogram in
  /// `hist`, by the same rule radix_tie_select uses. One thread owns kRefineItems
  /// contiguous bins. Publishes the result in `smem->match`. Block-wide; ends
  /// with a barrier.
  SGL_DEVICE static void refine_find_threshold(  //
      const uint32_t* hist,
      const uint32_t total_active,
      const uint32_t topk_remain,
      TieHandleSmem* smem) {
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = broadcast(tx / kWarpSize);

    uint32_t counts[kRefineItems];
    uint32_t local_sum = 0;
#pragma unroll
    for (uint32_t i = 0; i < kRefineItems; ++i) {
      counts[i] = hist[tx * kRefineItems + i];
      local_sum += counts[i];
    }
    const auto warp_inc = warp::inclusive_sum(local_sum, lane_id);
    if (lane_id == kWarpSize - 1) smem->warp_sum[warp_id] = warp_inc;
    __syncthreads();

    // Inclusive prefix over all bins below this thread's first one.
    uint32_t prefix = warp::reduce_sum(lane_id < warp_id ? smem->warp_sum[lane_id] : 0);
    prefix += warp_inc - local_sum;
#pragma unroll
    for (uint32_t i = 0; i < kRefineItems; ++i) {
      prefix += counts[i];
      const auto above = total_active - prefix;  // active elements in bins ABOVE this one
      if (above < topk_remain && above + counts[i] >= topk_remain) {
        smem->match = {tx * kRefineItems + i, above, counts[i]};
      }
    }
    __syncthreads();
  }

  /// Emits the `need` smallest of the `count` distinct indices in `list` at slots
  /// [pos, pos + need), in no particular order. Deterministic-mode tie break among
  /// equal values; rare, so out of line. Block-wide.
  __device__ __noinline__ static void select_smallest_indices(
      const uint32_t* list,
      const uint32_t count,
      uint32_t need,
      const TopKProblem problem,
      const uint32_t pos,
      TieHandleSmem* smem) {
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = broadcast(tx / kWarpSize);
    // Radix select of the largest `top - idx`, 8 bits a round.
    const auto top = problem.seq_len - 1;
    uint32_t ikey[kTieItems];
    bool active[kTieItems];
#pragma unroll
    for (uint32_t i = 0; i < kTieItems; ++i) {
      const auto t = tx + i * kBlockSize;
      active[i] = t < count;
      ikey[i] = active[i] ? top - list[t] : 0u;
    }
    if (tx < kRadixSize) smem->histogram[0][tx] = 0;
    if (tx == kRadixSize) smem->counter = 0;
    __syncthreads();
    uint32_t total = count;
    uint32_t parity = 0;
    const uint32_t bits = top == 0 ? 1u : 32u - __clz(top);
#pragma unroll 1
    for (int shift = (bits - 1) / 8 * 8; shift >= 0; shift -= 8) {
      const auto histogram = smem->histogram[parity];
#pragma unroll
      for (uint32_t i = 0; i < kTieItems; ++i) {
        if (active[i]) atomicAdd(&histogram[(ikey[i] >> shift) & 0xFFu], 1);
      }
      if (tx < kRadixSize) smem->histogram[parity ^ 1][tx] = 0;
      parity ^= 1;
      __syncthreads();
      uint32_t hist_val = 0;
      uint32_t warp_inc = 0;
      if (tx < kRadixSize) {
        hist_val = histogram[tx];
        warp_inc = warp::inclusive_sum(hist_val, lane_id);
        if (lane_id == kWarpSize - 1) smem->warp_sum[warp_id] = warp_inc;
      }
      __syncthreads();
      if (tx < kRadixSize) {
        const auto inter = warp::reduce_sum(lane_id < warp_id ? smem->warp_sum[lane_id] : 0);
        const auto above = total - (inter + warp_inc);
        if (above < need && above + hist_val >= need) smem->match = {tx, above, hist_val};
      }
      __syncthreads();
      const auto [threshold_bin, above_count, equal_count] = smem->match;
      total = equal_count;
      need -= above_count;
      // Indices are distinct, so the last digit leaves a group of exactly `need`.
#pragma unroll
      for (uint32_t i = 0; i < kTieItems; ++i) {
        if (!active[i]) continue;
        const uint32_t bin = (ikey[i] >> shift) & 0xFFu;
        if (bin > threshold_bin || (bin == threshold_bin && shift == 0)) {
          problem.emit(pos + atomicAdd(&smem->counter, 1), top - ikey[i]);
          active[i] = false;
        } else if (bin < threshold_bin) {
          active[i] = false;
        }
      }
      if (need == 0 || (equal_count == need)) {
        // the whole remaining group fits
#pragma unroll
        for (uint32_t i = 0; i < kTieItems; ++i) {
          if (active[i]) problem.emit(pos + atomicAdd(&smem->counter, 1), top - ikey[i]);
        }
        return;
      }
    }
  }

  /// Exact radix select over the tie candidates: each thread owns kItems
  /// strided elements (inactive beyond num_ties). Requires
  /// num_ties <= kItems * kBlockSize. In the deterministic mode, an exact-equal
  /// group straddling the last slot is cut by smallest index (extra radix rounds
  /// over the index, only on such rows).
  template <uint32_t kItems>
  SGL_DEVICE static void radix_tie_select(  //
      const TieValue* tie_buffer,
      const TopKProblem& problem,
      const uint32_t base,
      const uint32_t num_ties,
      const uint32_t topk,
      TieHandleSmem* smem) {
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = broadcast(tx / kWarpSize);

    bool active[kItems];
    uint32_t key[kItems];
    uint32_t idx[kItems];
    uint32_t write_pos[kItems];
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      const auto t = tx + i * kBlockSize;
      active[i] = t < num_ties;
      const auto tie = active[i] ? tie_buffer[t] : TieValue::invalid();
      key[i] = extract_tie_key(tie.value);
      idx[i] = tie.idx;
      write_pos[i] = topk;
    }
    uint32_t topk_remain = topk;
    if (tx < kRadixSize) smem->histogram[0][tx] = 0;
    if (tx == kRadixSize) smem->counter = smem->counter_final = 0;
    __syncthreads();
    uint32_t total_active = num_ties;
    // Deterministic mode: an exact-equal group straddling the last slot is listed here
    // (every thread has read its candidates, so tie_buffer is free) and cut by index.
    const auto list = reinterpret_cast<uint32_t*>(const_cast<TieValue*>(tie_buffer));
    bool straddle = false;

#pragma unroll
    for (int round = 0; round < 4; round++) {
      const uint32_t shift = 24 - round * 8;
      const auto hist_idx = round % 2;
      const auto histogram = smem->histogram[hist_idx];

#pragma unroll
      for (uint32_t i = 0; i < kItems; ++i) {
        if (active[i]) atomicAdd(&histogram[(key[i] >> shift) & 0xFFu], 1);
      }
      if (round < 3 && tx < kRadixSize) {
        smem->histogram[hist_idx ^ 1][tx] = 0;
      }
      __syncthreads();

      uint32_t hist_val = 0;
      uint32_t warp_inc = 0;
      if (tx < kRadixSize) {
        hist_val = histogram[tx];
        warp_inc = warp::inclusive_sum(hist_val, lane_id);
        if (lane_id == kWarpSize - 1) smem->warp_sum[warp_id] = warp_inc;
      }
      __syncthreads();
      if (tx < kRadixSize) {
        const auto inter = warp::reduce_sum(lane_id < warp_id ? smem->warp_sum[lane_id] : 0);
        const auto prefix = inter + warp_inc;      // inclusive prefix through this bin
        const auto above = total_active - prefix;  // elements in bins ABOVE this one
        if (above < topk_remain && above + hist_val >= topk_remain) {
          smem->match = {tx, above, hist_val};
        }
      }
      __syncthreads();

      const auto [threshold_bin, above_count, equal_count] = smem->match;
      total_active = equal_count;
      topk_remain -= above_count;
      if (round == 3 && kDeterministic) straddle = equal_count > topk_remain;

#pragma unroll
      for (uint32_t i = 0; i < kItems; ++i) {
        if (!active[i]) continue;
        const uint32_t bin = (key[i] >> shift) & 0xFFu;
        if (bin > threshold_bin) {
          write_pos[i] = atomicAdd(&smem->counter, 1);
          active[i] = false;
        } else if (bin < threshold_bin) {
          active[i] = false;
        } else if (round == 3) {
          const auto slot = atomicAdd(&smem->counter_final, 1);
          if (straddle) {
            list[slot] = idx[i];
          } else {
            write_pos[i] = topk - topk_remain + slot;
          }
        }
        // bin == threshold_bin before the last round: stays active
      }

      if (round == 3 || topk_remain == 0) break;
    }

#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      if (write_pos[i] < topk) problem.emit(base + write_pos[i], idx[i]);
    }
    if constexpr (kDeterministic) {
      if (straddle) [[unlikely]] {
        __syncthreads();
        const auto pos = base + topk - topk_remain;
        if (total_active <= kWarpSize) {
          // Real rows tie a handful of elements: rank them all-to-all in one warp.
          if (warp_id == 0 && lane_id < total_active) {
            const auto mine = list[lane_id];
            uint32_t rank = 0;
            for (uint32_t j = 0; j < total_active; ++j) {
              rank += list[j] < mine ? 1u : 0u;
            }
            if (rank < topk_remain) problem.emit(pos + rank, mine);
          }
        } else {
          select_smallest_indices(list, total_active, topk_remain, problem, pos, smem);
        }
      }
    }
  }
};

// ---------------------------------------------------------------------------
// Radix base: histogram storage + input iteration + threshold-bin search
// ---------------------------------------------------------------------------

template <uint32_t kHistBits_>
struct TopKRadixBase : TopKConfig {
  static constexpr uint32_t kVecSize = 4;
  static constexpr uint32_t kHistBits = kHistBits_;
  static constexpr uint32_t kHistSize = 1 << kHistBits;
  using vec_t = AlignedVector<float, kVecSize>;

  struct Smem {
    uint32_t count_eq;
    uint32_t count_gt;
    float v_hi;
    float v_lo;
    uint32_t thr_count;  // coarse-histogram population of the threshold bin
    union {
      uint32_t warp_sum[kNumWarps];
      uint32_t tie_nonzero;
    };
    // The coarse histogram is dead once find_threshold() has published its
    // boundaries, and the tie machinery only comes alive after that, so the two
    // phases overlay. tie_handle and tie_values are live TOGETHER, so they sit
    // side by side inside the overlay, not in a union with each other.
    union {
      alignas(16) uint32_t histogram[kHistSize];
      struct {
        // refine_ties re-derives the candidates instead of trusting
        // what the collect pass staged, so the buffer is free to carry that
        // path's radix histogram until its staging pass writes values back.
        union {
          TieValue tie_values[kMaxNumTie];
          uint32_t refine_hist[kRefineSize];
        };
        TieHandleSmem tie_handle;
      };
    };
  };

 protected:
  /// True when a threshold bin starting at `lower` may skip refine_ties once its
  /// members are proven all +0, since any subset of them is then exact (ROCm only).
  /// The deterministic mode still orders those ties by index, so it never may.
  SGL_DEVICE static bool zero_bin_shortcut([[maybe_unused]] float lower) {
#ifdef USE_ROCM
    return !kDeterministic && __float_as_uint(lower) == 0u;
#else
    return false;
#endif
  }

  template <uint32_t N = 1, typename F>
  SGL_DEVICE static void for_each_input(const float* __restrict__ in_, uint32_t seq_len, F&& fn) {
    // Only the one-block paths: the cluster scan measured slower with LDG than LD.E.
    const auto in = N == 1 ? assume_global(in_) : in_;
    constexpr auto kStride = N * kBlockSize;
    const auto tx = threadIdx.x;
    const auto num_full = seq_len / kVecSize;  // fully-in-bounds vectors
    const auto kChunk = 128u;
    // lane | rank | warp
    auto vi = N == 1 ? tx : (tx % kChunk) + blockIdx.y * kChunk + (tx / kChunk) * (N * kChunk);
    if (vi < num_full) {
      vec_t next_vec;
      next_vec.load(in, vi);
#pragma unroll 1
      do {
        const auto cur = next_vec;
        vi += kStride;
        if (vi < num_full) next_vec.load(in, vi);
        const auto base = (vi - kStride) * kVecSize;
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          fn(cur[j], base + j);
        }
      } while (vi < num_full);
    }

    if (vi == num_full) {
      const auto base = vi * kVecSize;
      if (base == seq_len) return;
      vec_t cur;
      cur.load(in, vi);
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        if (base + j < seq_len) fn(cur[j], base + j);
      }
    }
  }

  SGL_DEVICE static void init_histogram(uint32_t (&histogram)[kHistSize], uint32_t tx) {
    constexpr uint32_t kItems = kHistSize / kBlockSize;
    AlignedVector<uint32_t, kItems> vec;
    vec.fill(0);
    vec.store(histogram, tx);
  }

  /// Fills the slots after the count_gt "above" ones from the staged ties.
  template <typename Smem>
  SGL_DEVICE static void handle_staged_ties(const TopKProblem& problem, Smem* smem) {
    const auto topk = problem.topk;
    const auto count_gt = smem->count_gt;
    const auto remain_topk = count_gt < topk ? topk - count_gt : 0;
    const auto tie_count = min(smem->count_eq, kMaxNumTie);
    handle_tie(smem->tie_values, problem, count_gt, tie_count, remain_topk, &smem->tie_handle);
  }

  /// Finds the coarse bin holding the topk-th largest of `seq_len` scores in
  /// smem->histogram and calls fn(bin) on the one thread that owns it. Block-wide.
  template <typename Smem, typename Fn>
  SGL_DEVICE static void find_threshold(const uint32_t topk, const uint32_t seq_len, Smem* smem, Fn fn) {
    const auto tx = threadIdx.x;
    constexpr uint32_t kItems = kHistSize / kBlockSize;
    uint32_t local_exc_sum[kItems + 1];
    AlignedVector<uint32_t, kItems> hist_vec;
    hist_vec.load(smem->histogram, tx);

    local_exc_sum[0] = 0;
#pragma unroll
    for (uint32_t i = 0; i < kItems; ++i) {
      local_exc_sum[i + 1] = hist_vec[i] + local_exc_sum[i];
    }

    const auto local_sum = local_exc_sum[kItems];
    const auto lane_id = tx % kWarpSize;
    const auto warp_id = broadcast(tx / kWarpSize);
    const auto warp_inc_sum = warp::inclusive_sum(local_sum, lane_id);
    const auto warp_exc_sum = warp_inc_sum - local_sum;
    if (lane_id == kWarpSize - 1) smem->warp_sum[warp_id] = warp_inc_sum;

    __syncthreads();

    const auto lane_warp_sum = smem->warp_sum[lane_id];
    const auto warp_prefix_sum = warp::reduce_sum(lane_id < warp_id ? lane_warp_sum : 0);
    const auto exc_sum = static_cast<int32_t>(warp_prefix_sum + warp_exc_sum);
    const auto remained = static_cast<int32_t>(seq_len - topk - exc_sum);
    // only 1 lane will execute this
    if (remained >= 0 && remained < static_cast<int32_t>(local_sum)) [[unlikely]] {
      uint32_t target = 0;
#pragma unroll
      for (uint32_t i = 0; i < kItems; ++i) {
        const auto prev = static_cast<int32_t>(local_exc_sum[i + 0]);
        const auto next = static_cast<int32_t>(local_exc_sum[i + 1]);
        if (remained >= prev && remained < next) target = tx * kItems + i;
      }
      fn(target);
    }

    __syncthreads();
  }

  /// Digits of refine_ties are taken from the key relative to the bin's lower edge:
  /// members of one coarse bin share their top key bits, so absolute digits would
  /// waste a round on them. A +0 edge also admits -0, whose key sits just below
  /// key(+0). Returns {relative key origin, bits of the largest relative key}.
  SGL_DEVICE static uint2 refine_key_range(const float v_lo, const float v_hi) {
    const auto key_lo = extract_exact_bin(v_lo == 0.0f ? -0.0f : v_lo);
    const auto span = extract_exact_bin(v_hi) - key_lo;  // relative keys are < span
    return {key_lo, span <= 1u ? 1u : 32u - __clz(span - 1u)};
  }

  /// Shift of refine_ties' first digit.
  SGL_DEVICE static uint32_t refine_first_shift(const uint32_t key_bits) {
    return key_bits > kRefineBits ? key_bits - kRefineBits : 0u;
  }

  /// Re-stages the tie buffer exactly when the threshold bin overflows it: radix
  /// rounds narrow the bin to one bucket, then a final scan emits what lies above
  /// it and stages the bucket for the caller's handle_tie. In the deterministic mode,
  /// an exact-equal group that still overflows is narrowed by index, smallest first.
  /// `first_round_done`: the caller has already built the first round's histogram
  /// (digit refine_first_shift of the relative tie key) in refine_hist.
  SGL_DEVICE static void refine_ties(  //
      const TopKProblem problem,
      Smem* smem,
      const float v_lo,
      const float v_hi,
      const uint32_t count_eq,
      const bool first_round_done = false) {
    constexpr uint32_t kRefineRounds = (32 + kRefineBits - 1) / kRefineBits;
    const auto topk = problem.topk;
    if (smem->count_gt >= topk) [[unlikely]]
      return;
    const auto tx = threadIdx.x;
    const auto handle = &smem->tie_handle;
    const auto hist = smem->refine_hist;
    // for_each_input's elements with one copy of `fn` and reversed lanes, so this
    // cold scan shares no load address (hence no registers) with the fast path.
    const auto in = assume_global(problem.in);
    const auto scan = [&](auto&& fn) {
      const auto seq_len = problem.seq_len;
      const auto num_vec = (seq_len + kVecSize - 1) / kVecSize;
      uint32_t vi = kBlockSize - 1 - tx;
      vec_t cur;
      if (vi < num_vec) cur.load(in, vi);
#pragma unroll 1
      while (vi < num_vec) {
        const auto next_vi = vi + kBlockSize;
        vec_t next;
        if (next_vi < num_vec) next.load(in, next_vi);
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          if (vi * kVecSize + j < seq_len) fn(cur[j], vi * kVecSize + j);
        }
        cur = next;
        vi = next_vi;
      }
    };

    // refine_find_threshold needs 0 < remain <= active; its match rule keeps it.
    uint32_t remain = topk - smem->count_gt;
    uint32_t active = count_eq;
    const auto [key_lo, key_bits] = refine_key_range(v_lo, v_hi);
    // Candidates are [bucket_lo, bucket_lo + bucket_mask] (relative); round 0 takes the whole bin.
    uint32_t bucket_lo = 0;
    uint32_t bucket_mask = ~0u;

#pragma unroll
    for (uint32_t round = 0; round < kRefineRounds; ++round) {
      const uint32_t used = (round + 1) * kRefineBits;
      const uint32_t lo = key_bits > used ? key_bits - used : 0u;
      if (round > 0 || !first_round_done) {
#pragma unroll
        for (uint32_t i = 0; i < kRefineItems; ++i) {
          hist[tx * kRefineItems + i] = 0;
        }
        __syncthreads();
        // bucket_lo is aligned to the previous digit, so (key - bucket_lo) >> lo is this digit.
        scan([&](float val, uint32_t) {
          if (!(val >= v_lo && !(val >= v_hi))) return;
          const auto d = extract_tie_key(val) - key_lo - bucket_lo;
          if (d <= bucket_mask) atomicAdd(&hist[d >> lo], 1);
        });
        __syncthreads();
      }
      refine_find_threshold(hist, active, remain, handle);
      const auto match = handle->match;
      bucket_lo |= match.bin << lo;
      bucket_mask = (1u << lo) - 1u;
      remain -= match.above_count;
      active = match.equal_count;
      if (lo == 0 || active <= kMaxNumTie) break;
    }

    // Deterministic mode, more than kMaxNumTie members of one exact key: narrow them
    // by index too, and stage there.
    if constexpr (kDeterministic) {
      if (active > kMaxNumTie) [[unlikely]] {
        return refine_by_index(problem, smem, v_lo, v_hi, key_lo, bucket_lo, active, remain);
      }
    }

    // Relative keys are < span, so bucket_hi cannot wrap.
    // Staging overwrites the histogram, which refine_find_threshold has consumed.
    const auto bucket_hi = bucket_lo + bucket_mask + 1u;
    if (tx == 0) smem->count_eq = 0;
    __syncthreads();
    scan([&](float val, uint32_t idx) {
      if (!(val >= v_lo && !(val >= v_hi))) return;
      const auto d = extract_tie_key(val) - key_lo;
      if (d >= bucket_hi) {
        const auto pos = atomicAdd(&smem->count_gt, 1);
        if (pos < topk) [[likely]]
          problem.emit(pos, idx);
      } else if (d >= bucket_lo) {
        const auto slot = atomicAdd(&smem->count_eq, 1);
        if (slot < kMaxNumTie) smem->tie_values[slot] = {val, idx};
      }
    });
    __syncthreads();
  }

  /// Deterministic-mode tail of refine_ties, once its value rounds leave more than
  /// kMaxNumTie scores of one tie key (key_lo + bucket): radix rounds over top - idx
  /// (larger = smaller index) among them, then refine_ties' staging scan with the
  /// equal-key members ordered by index. Rare, so out of line.
  __device__ __noinline__ static void refine_by_index(
      const TopKProblem problem,
      Smem* smem,
      const float v_lo,
      const float v_hi,
      const uint32_t key_lo,
      const uint32_t bucket,
      uint32_t active,
      uint32_t remain) {
    const auto key = key_lo + bucket;
    const auto tx = threadIdx.x;
    const auto hist = smem->refine_hist;
    const auto in = assume_global(problem.in);
    const auto top = problem.seq_len - 1;
    const uint32_t idx_bits = top == 0 ? 1u : 32u - __clz(top);
    const auto num_vec = (problem.seq_len + kVecSize - 1) / kVecSize;
    uint32_t ibucket_lo = 0;
    uint32_t imask = ~0u;
#pragma unroll 1
    for (uint32_t used = kRefineBits;; used += kRefineBits) {
      const uint32_t lo = idx_bits > used ? idx_bits - used : 0u;
#pragma unroll
      for (uint32_t i = 0; i < kRefineItems; ++i) {
        hist[tx * kRefineItems + i] = 0;
      }
      __syncthreads();
#pragma unroll 1
      for (uint32_t vi = kBlockSize - 1 - tx; vi < num_vec; vi += kBlockSize) {
        vec_t cur;
        cur.load(in, vi);
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          const auto idx = vi * kVecSize + j;
          const auto val = cur[j];
          if (idx >= problem.seq_len || !(val >= v_lo && !(val >= v_hi)) || extract_tie_key(val) != key) continue;
          const auto e = top - idx - ibucket_lo;
          if (e <= imask) atomicAdd(&hist[e >> lo], 1);
        }
      }
      __syncthreads();
      refine_find_threshold(hist, active, remain, &smem->tie_handle);
      const auto match = smem->tie_handle.match;
      ibucket_lo |= match.bin << lo;
      imask = (1u << lo) - 1u;
      remain -= match.above_count;
      active = match.equal_count;
      if (lo == 0 || active <= kMaxNumTie) break;
    }
    const auto ibucket_hi = ibucket_lo + imask + 1u;
    if (tx == 0) smem->count_eq = 0;
    __syncthreads();
#pragma unroll 1
    for (uint32_t vi = kBlockSize - 1 - tx; vi < num_vec; vi += kBlockSize) {
      vec_t cur;
      cur.load(in, vi);
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const auto idx = vi * kVecSize + j;
        const auto val = cur[j];
        if (idx >= problem.seq_len || !(val >= v_lo && !(val >= v_hi))) continue;
        const auto d = extract_tie_key(val) - key_lo;
        const auto ikey = top - idx;
        // Equal-key members with a smaller index than the index bucket count as above it.
        if (d > bucket || (d == bucket && ikey >= ibucket_hi)) {
          const auto pos = atomicAdd(&smem->count_gt, 1);
          if (pos < problem.topk) [[likely]] {
            problem.emit(pos, idx);
          }
        } else if (d == bucket && ikey >= ibucket_lo) {
          const auto slot = atomicAdd(&smem->count_eq, 1);
          if (slot < kMaxNumTie) smem->tie_values[slot] = {val, idx};
        }
      }
    }
    __syncthreads();
  }

  /// refine_ties out of line, for callers whose fast path it would otherwise crowd.
  __device__ __noinline__ static void
  refine_ties_cold(const TopKProblem problem, Smem* smem, const float v_lo, const float v_hi, const uint32_t count_eq) {
    refine_ties(problem, smem, v_lo, v_hi, count_eq);
  }
};

// ---------------------------------------------------------------------------
// Register path: scores stay resident in registers across both passes (read
// once). Templated on kLocalVecs so the caller picks the smallest covering
// kernel -- a larger kLocalVecs raises kMaxSeqLen but its fixed-unrolled loop
// wastes work on shorter sequences.
// ---------------------------------------------------------------------------

template <uint32_t kLocalVecs_>
struct TopKRegister : TopKRadixBase<12> {
  static constexpr uint32_t kLocalVecs = kLocalVecs_;
  static constexpr uint32_t kMaxSeqLen = kBlockSize * kVecSize * kLocalVecs;

  template <bool kUsePDL>
  SGL_DEVICE static void forward(const TopKProblem& problem, void* _smem) {
    const auto tx = threadIdx.x;
    const auto smem = static_cast<Smem*>(_smem);

    init_histogram(smem->histogram, tx);
    if (tx == 0) {
      smem->count_eq = 0;
      smem->count_gt = 0;
    }

    __syncthreads();
    PDLWaitPrimary<kUsePDL>();
    const auto in = assume_global(problem.in);
    const uint32_t num_full = div_ceil(problem.seq_len, kVecSize);

    // Phase 1: load full vectors + build histogram
    vec_t local_vecs[kLocalVecs];
#pragma unroll
    for (uint32_t i = 0; i < kLocalVecs; ++i) {
      const auto vi = tx + kBlockSize * i;
      if (vi < num_full) local_vecs[i].load(in, vi);
    }

    const auto tail_start = (problem.seq_len - 1) % kVecSize + 1;
#pragma unroll
    for (uint32_t i = 0; i < kLocalVecs; ++i) {
      const auto vi = tx + kBlockSize * i;
      if (vi >= num_full) break;
      if (vi == num_full - 1) {
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          if (j >= tail_start) local_vecs[i][j] = padding_value();
        }
      }
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        atomicAdd(&smem->histogram[extract_coarse_bin<kHistBits>(local_vecs[i][j])], 1);
      }
    }
    const auto num_padding = kVecSize - tail_start + problem.input_start;
    if (tx == 0 && num_padding > 0) {
      // Ask the histogram's own binning where the platform's NaN landed.
      atomicSub(&smem->histogram[extract_coarse_bin<kHistBits>(padding_value())], num_padding);
      atomicAdd(&smem->histogram[0], num_padding);
    }
    __syncthreads();

    // Phase 2: Find the threshold bin
    find_threshold(problem.topk, num_full * kVecSize, smem, [&](uint32_t threshold_bin) {
      const auto [v_lo, v_hi] = coarse_bin_bounds<kHistBits>(threshold_bin);
      smem->v_hi = v_hi;
      smem->v_lo = v_lo;
    });

    // Phase 3: collect by two fp32 boundaries
    const auto topk = problem.topk;
    const auto v_hi = smem->v_hi;
    const auto v_lo = smem->v_lo;
    const bool zero_bin = kExact && zero_bin_shortcut(v_lo);
    if (zero_bin) {
      // find_threshold has finished using the overlaid warp sums.
      if (tx == 0) smem->tie_nonzero = 0;
      __syncthreads();
    }

#pragma unroll
    for (uint32_t i = 0; i < kLocalVecs; ++i) {
      const auto vi = tx + kBlockSize * i;
      const auto base = vi * kVecSize;
      if (vi >= num_full) break;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const auto idx = base + j;
        const auto val = local_vecs[i][j];
        if (val >= v_hi) {
          const auto pos = atomicAdd(&smem->count_gt, 1);
          if (pos < topk) [[likely]] {
            problem.emit(pos, idx);
          }
        } else if (val >= v_lo) {
          const auto pos = atomicAdd(&smem->count_eq, 1);
          if (zero_bin && __float_as_uint(val) != 0u) atomicOr(&smem->tie_nonzero, 1u);
          if (pos < kMaxNumTie) [[likely]] {
            smem->tie_values[pos] = {val, idx};
          }
        }
      }
    }

    // Phase 4: Handle ties.
    __syncthreads();
    if constexpr (kExact) {
      if (smem->count_eq > kMaxNumTie && (!zero_bin || smem->tie_nonzero != 0)) [[unlikely]] {
        // Buffer holds an arrival-order subset; re-stage it on the exact key.
        refine_ties_cold(problem, smem, v_lo, v_hi, smem->count_eq);
      }
    }
    handle_staged_ties(problem, smem);
  }
};

// ---------------------------------------------------------------------------
// Streaming path: rows too long for the register path -- two vectorized passes
// over global memory
// ---------------------------------------------------------------------------

struct TopKStreaming : TopKRadixBase<12> {
  /// Collect pass of a row whose threshold bin overflows: emits what lies above the
  /// bin and histograms the bin's members by refine_ties' first digit, then lets
  /// refine_ties finish from its second round. Out of line, so the normal row's
  /// collect pass keeps its register allocation.
  __device__ __noinline__ static void
  collect_overflow(const TopKProblem problem, Smem* smem, const float v_lo, const float v_hi) {
    const auto tx = threadIdx.x;
    const auto topk = problem.topk;
    const auto hist = smem->refine_hist;
    const auto [key_lo, key_bits] = refine_key_range(v_lo, v_hi);
    const auto shift = refine_first_shift(key_bits);
#pragma unroll
    for (uint32_t i = 0; i < kRefineItems; ++i) {
      hist[tx * kRefineItems + i] = 0;
    }
    __syncthreads();
    for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
      if (val >= v_hi) {
        const auto pos = atomicAdd(&smem->count_gt, 1);
        if (pos < topk) [[likely]] {
          problem.emit(pos, idx);
        }
      } else if (val >= v_lo) {
        atomicAdd(&smem->count_eq, 1);
        atomicAdd(&hist[(extract_tie_key(val) - key_lo) >> shift], 1);
      }
    });
    __syncthreads();
    refine_ties(problem, smem, v_lo, v_hi, smem->count_eq, /*first_round_done=*/true);
    handle_staged_ties(problem, smem);
  }

  template <bool kUsePDL>
  SGL_DEVICE static void forward(TopKProblem problem, void* _smem) {
    const auto tx = threadIdx.x;
    const auto smem = static_cast<Smem*>(_smem);

    init_histogram(smem->histogram, tx);
    if (tx == 0) {
      smem->count_eq = 0;
      smem->count_gt = 0;
    }
    __syncthreads();
    PDLWaitPrimary<kUsePDL>();

    // Phase 1: Load and build histogram
    for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t) {
      const auto bin = extract_coarse_bin<kHistBits>(val);
      atomicAdd(&smem->histogram[bin], 1);
    });
    const auto num_padding = problem.input_start;
    if (tx == 0 && num_padding != 0) {
      atomicSub(&smem->histogram[extract_coarse_bin<kHistBits>(padding_value())], num_padding);
      atomicAdd(&smem->histogram[0], num_padding);
    }
    __syncthreads();

    // Phase 2: Find the threshold bin
    find_threshold(problem.topk, problem.seq_len, smem, [&](uint32_t threshold_bin) {
      const auto [v_lo, v_hi] = coarse_bin_bounds<kHistBits>(threshold_bin);
      smem->v_hi = v_hi;
      smem->v_lo = v_lo;
      if constexpr (kExact) smem->thr_count = smem->histogram[threshold_bin];
    });

    // Phase 3: collect by the bin's two fp32 edges (coarse_bin_bounds), which avoids
    // recomputing the fp16 bin of every score.
    const auto v_hi = smem->v_hi;
    const auto v_lo = smem->v_lo;
    const auto topk = problem.topk;
    const bool zero_bin = kExact && zero_bin_shortcut(v_lo);
    if constexpr (kExact) {
      if (!zero_bin && smem->thr_count > kMaxNumTie) [[unlikely]] {
        // The threshold bin overflows the staging buffer (known from the histogram):
        // the collect pass builds refine_ties' first histogram instead of staging.
        return collect_overflow(problem, smem, v_lo, v_hi);
      }
    }
    if (zero_bin) {
      if (tx == 0) smem->tie_nonzero = 0;
      __syncthreads();
    }
    for_each_input(problem.in, problem.seq_len, [&](float val, uint32_t idx) {
      if (val >= v_hi) {
        const auto pos = atomicAdd(&smem->count_gt, 1);
        if (pos < topk) [[likely]] {
          problem.emit(pos, idx);
        }
      } else if (val >= v_lo) {
        const auto pos = atomicAdd(&smem->count_eq, 1);
        if (zero_bin && __float_as_uint(val) != 0u) atomicOr(&smem->tie_nonzero, 1u);
        if (pos < kMaxNumTie) [[likely]] {
          smem->tie_values[pos] = {val, idx};
        }
      }
    });

    // Phase 4: handle ties. The output layout follows the collect counts, not the
    // histogram's, so it stays consistent with the fp32 classification above.
    __syncthreads();
    if constexpr (kExact) {
      if (smem->count_eq > kMaxNumTie && (!zero_bin || smem->tie_nonzero != 0)) [[unlikely]] {
        // See the register path.
        refine_ties(problem, smem, v_lo, v_hi, smem->count_eq);
      }
    }
    handle_staged_ties(problem, smem);
  }
};


} // inline namespace
} // namespace device::topk
} // namespace sglang
