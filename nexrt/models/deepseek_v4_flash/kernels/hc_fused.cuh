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
#include <cuda/atomic>

// Fused target/draft mHC reduce: project, merge and the corresponding RMS
// boundary in one launch of max(192, 34*kRows) CTAs of 128 threads.
// CTA j < 192 first computes project job (split j % 64, coefficient group
// j / 64); after all 192 published, j < 34*kRows computes merge job
// (row j % kRows, job j / kRows); the 32 hidden-tile jobs then wait and
// normalize the row's 128-column block job - 1. Each value is produced by the
// same thread arithmetic, in the same order, as in the three received kernels;
// only CTA ownership and the two launch boundaries change. All launch CTAs are
// co-resident (the target/draft configure queries check it), so waits can progress.

constexpr int kHcProjectWidth = kRows > 8 ? 16 : 8;
constexpr int kHcProjectGroups = (24 + kHcProjectWidth - 1) / kHcProjectWidth;
constexpr int kHcProjectCtas = HC_FFN_SPLITS * kHcProjectGroups;

__device__ __forceinline__ void HcProjectJob(int split, int group,
                                             const __nv_bfloat16 *x,
                                             const float *fn, float *parts,
                                             float *sqrsum, float *weights,
                                             float *inputs) {
  const int t = threadIdx.x, lane = t % 32, row = lane / 4, sub = lane % 4;
  const int first = group * kHcProjectWidth;
  // The received loop's four iterations (vec = t + 128 it), all in flight.
#pragma unroll
  for (int it = 0; it < kTileRows / 2; ++it) {
    const int vec = t + 128 * it;
    const int r = vec / 64, k = (vec % 64) * 4;
    const float *wp = fn + (first + r) * 16384 + split * 256 + k;
    const float4 w = kHcProjectWidth == 16 && first + r >= 24 ? make_float4(0.f, 0.f, 0.f, 0.f)
                       : reinterpret_cast<unsigned long long>(wp) % 16 == 0
                         ? *reinterpret_cast<const float4 *>(wp)
                         : make_float4(wp[0], wp[1], wp[2], wp[3]);
    const auto *xp = x + r * 16384 + split * 256 + k;
    uint2 xv;
    if (reinterpret_cast<unsigned long long>(xp) % 8 == 0)
      xv = *reinterpret_cast<const uint2 *>(xp);
    else {
      auto *dst = reinterpret_cast<__nv_bfloat16 *>(&xv);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        dst[i] = xp[i];
    }
    const auto *bf = reinterpret_cast<const __nv_bfloat16 *>(&xv);
    const float *f = reinterpret_cast<const float *>(&w);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned bits;
      asm("cvt.rn.tf32.f32 %0, %1;" : "=r"(bits) : "f"(f[j]));
      const int swizzle = (kTileRows == 8 ? r : r & 7) * 4;
      if (r < kHcProjectWidth)
        weights[(r * 256 + k + j) ^ swizzle] = __uint_as_float(bits);
      inputs[(r * 256 + k + j) ^ swizzle] = __bfloat162float(bf[j]);
    }
  }
  __syncthreads();
  if (t < kTileRows * 4) {
    const int row_group = kTileRows == 8 ? 0 : t / 32;
    float acc[4] = {}, square = 0.f;
    for (int block = 0; block < 8; ++block) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int k = (row * 256 + block * 32 + kk * 8 + sub) ^ (row * 4);
        const unsigned a0 = __float_as_uint(weights[k]);
        const unsigned a2 = __float_as_uint(weights[k ^ 4]);
        const float b0 = inputs[row_group * 2048 + k];
        const float b1 = inputs[row_group * 2048 + (k ^ 4)];
        square += b0 * b0 + b1 * b1;
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                     : "r"(a0), "r"(kHcProjectWidth == 16 ? __float_as_uint(weights[k + 2048]) : 0u),
                       "r"(a2), "r"(kHcProjectWidth == 16 ? __float_as_uint(weights[(k ^ 4) + 2048]) : 0u),
                       "r"(__float_as_uint(b0)), "r"(__float_as_uint(b1)));
      }
    }
    square += __shfl_xor_sync(0xffffffff, square, 2);
    square += __shfl_xor_sync(0xffffffff, square, 1);
#pragma unroll
    for (int j = 0; j < kHcProjectWidth / 4; ++j) {
      const int column = first + row + (j / 2) * 8;
      if (kHcProjectWidth == 8 || column < 24)
        parts[(split * kTileRows + row_group * 8 + 2 * sub + j % 2) * 24 + column] = acc[j];
    }
    if (first == 0 && sub == 0)
      sqrsum[(row_group * 8 + row) * 64 + split] = square;
  }
}

__device__ __forceinline__ void HcProjectJobPdl(int split, int group,
                                             const __nv_bfloat16 *x,
                                             const float *fn, float *parts,
                                             float *sqrsum, float *weights,
                                             float *inputs) {
  const int t = threadIdx.x, lane = t % 32, row = lane / 4, sub = lane % 4;
  const int first = group * kHcProjectWidth;
  // The received loop's four iterations (vec = t + 128 it), all in flight.
  // PDL: the coefficient weights are immutable; request them before waiting
  // for the exchange that writes x. Values and smem positions are unchanged.
  float4 wv[kTileRows / 2];
#pragma unroll
  for (int it = 0; it < kTileRows / 2; ++it) {
    const int vec = t + 128 * it;
    const int r = vec / 64, k = (vec % 64) * 4;
    const float *wp = fn + (first + r) * 16384 + split * 256 + k;
    wv[it] = kHcProjectWidth == 16 && first + r >= 24 ? make_float4(0.f, 0.f, 0.f, 0.f)
               : reinterpret_cast<unsigned long long>(wp) % 16 == 0
                 ? *reinterpret_cast<const float4 *>(wp)
                 : make_float4(wp[0], wp[1], wp[2], wp[3]);
    if constexpr ((kRows == 4 || kRows == 6)) {
      if (it >= kRows / 2) {
        const int swizzle = r * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          inputs[(r * 256 + k + j) ^ swizzle] = 0.f;
      }
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (kRows == 4 || kRows == 6)
    asm volatile("" : "+l"(x) :: "memory");
#pragma unroll
  for (int it = 0; it < kTileRows / 2; ++it) {
    const int vec = t + 128 * it;
    const int r = vec / 64, k = (vec % 64) * 4;
    const float4 w = wv[it];
    const float *f = reinterpret_cast<const float *>(&w);
    const int swizzle = (kTileRows == 8 ? r : r & 7) * 4;
    if ((kRows != 4 && kRows != 6) || it < kRows / 2) {
      const auto *xp = x + r * 16384 + split * 256 + k;
      uint2 xv;
      if (reinterpret_cast<unsigned long long>(xp) % 8 == 0)
        xv = *reinterpret_cast<const uint2 *>(xp);
      else {
        auto *dst = reinterpret_cast<__nv_bfloat16 *>(&xv);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          dst[i] = xp[i];
      }
      const auto *bf = reinterpret_cast<const __nv_bfloat16 *>(&xv);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        inputs[(r * 256 + k + j) ^ swizzle] = __bfloat162float(bf[j]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      unsigned bits;
      asm("cvt.rn.tf32.f32 %0, %1;" : "=r"(bits) : "f"(f[j]));
      if (r < kHcProjectWidth)
        weights[(r * 256 + k + j) ^ swizzle] = __uint_as_float(bits);
    }
  }
  __syncthreads();
  if (t < kTileRows * 4) {
    const int row_group = kTileRows == 8 ? 0 : t / 32;
    float acc[4] = {}, square = 0.f;
    for (int block = 0; block < 8; ++block) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int k = (row * 256 + block * 32 + kk * 8 + sub) ^ (row * 4);
        const unsigned a0 = __float_as_uint(weights[k]);
        const unsigned a2 = __float_as_uint(weights[k ^ 4]);
        const float b0 = inputs[row_group * 2048 + k];
        const float b1 = inputs[row_group * 2048 + (k ^ 4)];
        square += b0 * b0 + b1 * b1;
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                     : "r"(a0), "r"(kHcProjectWidth == 16 ? __float_as_uint(weights[k + 2048]) : 0u),
                       "r"(a2), "r"(kHcProjectWidth == 16 ? __float_as_uint(weights[(k ^ 4) + 2048]) : 0u),
                       "r"(__float_as_uint(b0)), "r"(__float_as_uint(b1)));
      }
    }
    square += __shfl_xor_sync(0xffffffff, square, 2);
    square += __shfl_xor_sync(0xffffffff, square, 1);
#pragma unroll
    for (int j = 0; j < kHcProjectWidth / 4; ++j) {
      const int column = first + row + (j / 2) * 8;
      if (kHcProjectWidth == 8 || column < 24)
        parts[(split * kTileRows + row_group * 8 + 2 * sub + j % 2) * 24 + column] = acc[j];
    }
    if (first == 0 && sub == 0)
      sqrsum[(row_group * 8 + row) * 64 + split] = square;
  }
}

// The residual slice a hidden-tile merge job reads (thread t < 32: four
// streams x four BF16 at the received column k) does not depend on the
// project phase; it is loaded at kernel entry, before the first wait.
__device__ __forceinline__ void HcHiddenLoad(int row, int job,
                                             const __nv_bfloat16 *x,
                                             uint2 (&xv)[4]) {
  constexpr int kHiddenTiles = 32, kVector = 4,
                kVariancePartitions = 64 / kHiddenTiles,
                kTileElements = kVariancePartitions * 64;
  const int tid = threadIdx.x;
  if (job < 1 || job > kHiddenTiles || tid * kVector >= kTileElements)
    return;
  const int u = tid * kVector;
  const int orig = (job - 1) * kVariancePartitions + u / 64;
  const int k = (u % 64 / 8) * 512 + orig * 8 + u % 8;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const __nv_bfloat16 *ptr = x + (row * 4 + s) * 4096 + k;
    if ((reinterpret_cast<unsigned long long>(ptr) & 7) == 0) {
      xv[s] = *reinterpret_cast<const uint2 *>(ptr);
    } else {
      auto *dst = reinterpret_cast<__nv_bfloat16 *>(&xv[s]);
      for (int i = 0; i < kVector; ++i)
        dst[i] = ptr[i];
    }
  }
}

struct HcMergeSmem {
  float coefficient_parts[64 * 24], input_squares[64], pre_values[4],
      hidden[128], maxima[4];
};

template <bool Draft, int Iterations = 20>
__device__ __forceinline__ void
HcMergeJob(int row, int job, const float *parts, const float *input_sqrsum,
           const float *scale, const float *base, const uint2 (&xv)[4],
           float *pre, float *post, float *comb, float *mixes, float *inv,
           __nv_bfloat16 *raw, float *output_sqrsum, HcMergeSmem &s) {
  constexpr int kHiddenTiles = 32, kVector = 4;
  const int tid = threadIdx.x, lane = tid % 32;
  constexpr int kVariancePartitions = 64 / kHiddenTiles,
                kTileElements = kVariancePartitions * 64;
  float *coefficient_parts = s.coefficient_parts,
        *input_squares = s.input_squares, *pre_values = s.pre_values,
        *hidden = s.hidden;
  if (job == 0) {
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int i = tid + 128 * it;
      const int s = i / 16, c = i % 16 + 8;
      coefficient_parts[s * 24 + c] = parts[(s * kTileRows + row) * 24 + c];
    }
  } else {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int i = tid + 128 * it;
      const int s = i / 4, c = i % 4 + (job == kHiddenTiles + 1 ? 4 : 0);
      coefficient_parts[s * 24 + c] = parts[(s * kTileRows + row) * 24 + c];
    }
  }
  if (tid < 64)
    input_squares[tid] = input_sqrsum[row * 64 + tid];
  __syncthreads();
  float square = 0.f, folded = 0.f;
  const bool owns_coefficient = (job == 0 ? tid >= 8 && tid < 24
                                 : job == kHiddenTiles + 1 ? tid >= 4 && tid < 8
                                                           : tid < 4);
#pragma unroll 8
  for (int s = 0; s < 64; ++s) {
    square += input_squares[s];
    if (owns_coefficient)
      folded += coefficient_parts[s * 24 + tid];
  }
  const float rms = rsqrtf(square / 16384.f + 1.e-6f);
  if (job == 0) {
    float val = folded;
    if (tid < 32) {
      if (lane == 0)
        inv[row] = rms;
      if (lane >= 8 && lane < 24) {
        val *= rms;
        mixes[row * 24 + lane] = val;
        val = fmaf(val, scale[2], base[lane]);
      }
      float c = __shfl_sync(0xffffffff, val, (lane & 15) + 8);
      float maximum = fmaxf(c, __shfl_xor_sync(0xffffffff, c, 1));
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 2));
      c = expf(c - maximum);
      auto row_sum = [](float a) {
        a += __shfl_xor_sync(0xffffffff, a, 2);
        return a + __shfl_xor_sync(0xffffffff, a, 1);
      };
      auto col_sum = [](float a) {
        a += __shfl_xor_sync(0xffffffff, a, 8);
        return a + __shfl_xor_sync(0xffffffff, a, 4);
      };
      c = c / row_sum(c) + 1.e-6f;
      c /= col_sum(c) + 1.e-6f;
      for (int i = 1; i < Iterations; ++i) {
        c /= row_sum(c) + 1.e-6f;
        c /= col_sum(c) + 1.e-6f;
      }
      if (lane < 16)
        comb[row * 16 + lane] = c;
    }
  } else if (job == kHiddenTiles + 1) {
    float mixed = folded;
    if (tid >= 4 && tid < 8) {
      mixed *= rms;
      mixes[row * 24 + tid] = mixed;
      const float v = fmaf(mixed, scale[1], base[tid]);
      post[row * 4 + tid - 4] = 2.f / (1.f + expf(-v));
    }
  } else {
    if (tid < 4) {
      float mixed = folded;
      mixed *= rms;
      const float v = fmaf(mixed, scale[0], base[tid]);
      const float p = 1.f / (1.f + expf(-v)) + 1.e-6f;
      pre_values[tid] = p;
      if (job == 1) {
        pre[row * 4 + tid] = p;
        mixes[row * 24 + tid] = mixed;
      }
    }
    __syncthreads();
    // One vector per thread t < 32 (the received loop's only iteration);
    // its residual values were loaded at entry (HcHiddenLoad).
    static_assert(kTileElements <= 128 * kVector, "one pass per thread");
    if (tid * kVector < kTileElements) {
      const int u = tid * kVector;
      const int orig = (job - 1) * kVariancePartitions + u / 64;
      const int k = (u % 64 / 8) * 512 + orig * 8 + u % 8;
      float values[kVector] = {};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        alignas(8) __nv_bfloat16 xx[kVector];
        *reinterpret_cast<uint2 *>(xx) = xv[s];
#pragma unroll
        for (int j = 0; j < kVector; ++j)
          values[j] = fmaf(pre_values[s], __bfloat162float(xx[j]), values[j]);
      }
      alignas(8) __nv_bfloat16 rr[kVector];
#pragma unroll
      for (int j = 0; j < kVector; ++j) {
        rr[j] = __float2bfloat16_rn(values[j]);
        hidden[u + j] = Draft ? __bfloat162float(rr[j]) : values[j];
      }
      *reinterpret_cast<uint2 *>(raw + row * 4096 + k) =
          *reinterpret_cast<uint2 *>(rr);
    }
    __syncthreads();
    // Draft RMS starts at the BF16 boundary and keeps its ordered lane sum.
    if constexpr (Draft) {
      if (tid < kVariancePartitions) {
        float sq = 0.f;
#pragma unroll
        for (int i = 0; i < 64; ++i) {
          const float v = hidden[tid * 64 + i];
          sq = __fadd_rn(sq, __fmul_rn(v, v));
        }
        output_sqrsum[row * 64 + (job - 1) * kVariancePartitions + tid] = sq;
      }
    } else if (tid < kVariancePartitions * 16) {
      // Target keeps four ordered FP32 FMAs and its sixteen-term fold.
      const int orig = tid / 16, i = tid % 16;
      float sq = 0.f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        float v = hidden[orig * 64 + (2 * b + i / 8) * 8 + i % 8];
        sq = fmaf(v, v, sq);
      }
      float total = 0.f;
#pragma unroll
      for (int rv = 0; rv < 16; ++rv)
        total += __shfl_sync(0xffffffff, sq, (rv & 1) * 8 + rv / 2, 16);
      if (i == 0)
        output_sqrsum[row * 64 + (job - 1) * kVariancePartitions + orig] =
            total;
    }
  }
}

// Dsv4M8HcNormKernel<Quantize, Draft> for one 128-column block: the received
// CTA covered two such blocks with 256 threads; each block's values, maximum
// and scale bytes are computed by the same per-thread operations.
template <bool Quantize, bool Draft>
__device__ __forceinline__ void
HcNormBlock(int row, int block, const __nv_bfloat16 *raw, const float *sqrsum,
            const __nv_bfloat16 *norm, __nv_bfloat16 *out, uint8_t *q,
            uint8_t *scales, float *maxima) {
  const int k = block * 128 + threadIdx.x;
  const int lane = threadIdx.x & 31;
  float total;
  if constexpr (Draft) {
    float a = sqrsum[row * 64 + lane];
    float b = sqrsum[row * 64 + lane + 32];
    for (int d = 1; d < 32; d *= 2) {
      a += __shfl_xor_sync(0xffffffff, a, d);
      b += __shfl_xor_sync(0xffffffff, b, d);
    }
    total = a + b;
  } else {
    total = WarpSum(sqrsum[row * 64 + lane] + sqrsum[row * 64 + lane + 32]);
  }
  const float inv = rsqrtf(total / 4096.f + 1.e-6f);
  const auto rounded = __float2bfloat16_rn(
      __fmul_rn(__fmul_rn(__bfloat162float(raw[row * 4096 + k]), inv),
                __bfloat162float(norm[k])));
  out[row * 4096 + k] = rounded;
  if constexpr (Quantize) {
    float maximum = WarpMax(fabsf(__bfloat162float(rounded)));
    if (lane == 0)
      maxima[threadIdx.x / 32] = maximum;
    __syncthreads();
    maximum = fmaxf(1.e-4f, fmaxf(fmaxf(maxima[0], maxima[1]),
                                  fmaxf(maxima[2], maxima[3])));
    const int exponent = static_cast<int>(ceilf(log2f(maximum / 448.f)));
    q[row * 4096 + k] =
        __nv_cvt_float_to_fp8(ldexpf(__bfloat162float(rounded), -exponent),
                              __NV_SATFINITE, __NV_E4M3);
    if (threadIdx.x < 4)
      scales[row * 128 + block * 4 + threadIdx.x] = exponent + 127;
  }
}

// One device-scope release per CTA publishes the projection partials. A
// waiter acquires the counter and broadcasts completion to the rest of its CTA.
template <bool Packed = false>
__device__ __forceinline__ void HcArrive(int *counter) {
  // The CTA barrier orders each packed project store before the publishing
  // lane's device-scope release. Acquiring the release sequence sees all splits.
  if constexpr (!Packed)
    __threadfence();
  __syncthreads();
  if (threadIdx.x == 0)
    cuda::atomic_ref<int, cuda::thread_scope_device>(*counter).fetch_add(
        1, cuda::memory_order_release);
}
__device__ __forceinline__ void HcWait(int *counter, int expected) {
  if (threadIdx.x == 0)
    while (cuda::atomic_ref<int, cuda::thread_scope_device>(*counter).load(
               cuda::memory_order_acquire) < expected)
      __nanosleep(20);
  __syncthreads();
}

#if NEXRT_ROWS >= 12 || NEXRT_ROWS == 8 || NEXRT_ROWS == 6 || NEXRT_ROWS == 4
// Brief v42: barrier B through row clusters (see the kernel's comment).
__device__ __forceinline__ void HcHiddenLoadLane(int row, int job, int lane,
                                                 const __nv_bfloat16 *x,
                                                 uint2 (&xv)[4]) {
  // HcHiddenLoad's thread `lane` of hidden job `job`.
  constexpr int kHiddenTiles = 32, kVector = 4,
                kVariancePartitions = 64 / kHiddenTiles;
  const int u = lane * kVector;
  const int orig = (job - 1) * kVariancePartitions + u / 64;
  const int k = (u % 64 / 8) * 512 + orig * 8 + u % 8;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const __nv_bfloat16 *ptr = x + (row * 4 + s) * 4096 + k;
    if ((reinterpret_cast<unsigned long long>(ptr) & 7) == 0) {
      xv[s] = *reinterpret_cast<const uint2 *>(ptr);
    } else {
      auto *dst = reinterpret_cast<__nv_bfloat16 *>(&xv[s]);
      for (int i = 0; i < kVector; ++i)
        dst[i] = ptr[i];
    }
  }
}

struct HcClusterSmem {
  alignas(8) unsigned long long received;
  alignas(16) float coefficient_parts[5 * 64];
  float input_squares[64], pre_values[4], hidden[4][128], maxima[4];
  float row_sqrsum[64];         // the row's 64 variance partials (from the cluster)
  alignas(8) __nv_bfloat16 seg_raw[512];   // raw values of this CTA's 512-column segment
};

__device__ __forceinline__ unsigned HcClusterAddress(const void *ptr, int rank) {
  unsigned address;
  asm("mapa.shared::cluster.u32 %0, %1, %2;"
      : "=r"(address) : "r"(unsigned(__cvta_generic_to_shared(ptr))), "r"(rank));
  return address;
}

__device__ __forceinline__ void HcStoreCounted(unsigned dst, unsigned value, unsigned barrier) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
               :: "r"(dst), "r"(value), "r"(barrier) : "memory");
}

__device__ __forceinline__ void HcShareVariance(HcClusterSmem &s, int peer, int partial, float v) {
  HcStoreCounted(HcClusterAddress(s.row_sqrsum + partial, peer), __float_as_uint(v),
                 HcClusterAddress(&s.received, peer));
}

// The received HcMergeJob for hidden jobs 1+4q..4+4q of `row`, one warp a job.
template <bool Draft>
__device__ __forceinline__ void
HcMergeHidden4(int row, int q, const float *parts, const float *input_sqrsum,
               float pre_scale, float pre_bias, const uint2 (&xv)[4],
               float *pre, float *mixes, __nv_bfloat16 *raw,
               float *output_sqrsum, HcClusterSmem &s) {
  constexpr int kVector = 4, kVariancePartitions = 2;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int job = 1 + 4 * q + warp;
  // Four projection columns and the squared norm share the same ordered
  // 64-split fold. Consecutive split values form a 128-bit shared load.
#if NEXRT_ROWS >= 8
  if (tid < 64) {
    const float *src = parts + (tid * kTileRows + row) * 24;
    const float4 c = (reinterpret_cast<uintptr_t>(src) & 15) == 0
                         ? *reinterpret_cast<const float4 *>(src)
                         : make_float4(src[0], src[1], src[2], src[3]);
    s.coefficient_parts[0 * 64 + tid] = c.x;
    s.coefficient_parts[1 * 64 + tid] = c.y;
    s.coefficient_parts[2 * 64 + tid] = c.z;
    s.coefficient_parts[3 * 64 + tid] = c.w;
  } else {
    s.coefficient_parts[4 * 64 + (tid - 64)] = input_sqrsum[row * 64 + (tid - 64)];
  }
#else
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int i = tid + 128 * it, sp = i / 4, col = i % 4;
    s.coefficient_parts[col * 64 + sp] = parts[(sp * kTileRows + row) * 24 + col];
  }
  if (tid < 64)
    s.coefficient_parts[4 * 64 + tid] = input_sqrsum[row * 64 + tid];
#endif
  __syncthreads();
  float square = 0.f, folded = 0.f;
  if (tid < 5) {
    const float4 *values = reinterpret_cast<const float4 *>(s.coefficient_parts + 64 * tid);
#pragma unroll 4
    for (int sp = 0; sp < 16; ++sp) {
      const float4 v = values[sp];
      folded += v.x;
      folded += v.y;
      folded += v.z;
      folded += v.w;
    }
    square = __shfl_sync(0x1f, folded, 4);
  }
  const float rms = rsqrtf(square / 16384.f + 1.e-6f);
  if (tid < 4) {
    float mixed = folded;
    mixed *= rms;
    const float v = fmaf(mixed, pre_scale, pre_bias);
    const float p = 1.f / (1.f + expf(-v)) + 1.e-6f;
    s.pre_values[tid] = p;
    if (q == 0) {  // the received job 1
      pre[row * 4 + tid] = p;
      mixes[row * 24 + tid] = mixed;
    }
  }
  __syncthreads();
  {
    const int u = lane * kVector;
    const int orig = (job - 1) * kVariancePartitions + u / 64;
    const int k = (u % 64 / 8) * 512 + orig * 8 + u % 8;
    float values[kVector] = {};
#pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
      alignas(8) __nv_bfloat16 xx[kVector];
      *reinterpret_cast<uint2 *>(xx) = xv[sp];
#pragma unroll
      for (int j = 0; j < kVector; ++j)
        values[j] = fmaf(s.pre_values[sp], __bfloat162float(xx[j]), values[j]);
    }
    alignas(8) __nv_bfloat16 rr[kVector];
#pragma unroll
    for (int j = 0; j < kVector; ++j) {
      rr[j] = __float2bfloat16_rn(values[j]);
      s.hidden[warp][u + j] = Draft ? __bfloat162float(rr[j]) : values[j];
    }
    *reinterpret_cast<uint2 *>(raw + row * 4096 + k) =
        *reinterpret_cast<uint2 *>(rr);
    // The owner of column k's 512-segment normalizes it.
    const uint2 pair = *reinterpret_cast<const uint2 *>(rr);
    const unsigned dest = HcClusterAddress(s.seg_raw + k % 512, k / 512);
    const unsigned barrier = HcClusterAddress(&s.received, k / 512);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1,%2}, [%3];"
                 :: "r"(dest), "r"(pair.x), "r"(pair.y), "r"(barrier) : "memory");
  }
  // Each warp consumes only its own 128 hidden values below.
  __syncwarp();
  if constexpr (Draft) {
    if (lane < 2) {
      float sq = 0.f;
#pragma unroll
      for (int i = 0; i < 64; ++i) {
        const float v = s.hidden[warp][lane * 64 + i];
        sq = __fadd_rn(sq, __fmul_rn(v, v));
      }
      const int partial = (job - 1) * kVariancePartitions + lane;
      output_sqrsum[row * 64 + partial] = sq;
#pragma unroll
      for (int peer = 0; peer < 8; ++peer)
        HcShareVariance(s, peer, partial, sq);
    }
  } else {
    const int orig = lane / 16, i = lane % 16;
    float sq = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      float v = s.hidden[warp][orig * 64 + (2 * b + i / 8) * 8 + i % 8];
      sq = fmaf(v, v, sq);
    }
    float total = 0.f;
#pragma unroll
    for (int rv = 0; rv < 16; ++rv)
      total += __shfl_sync(0xffffffff, sq, (rv & 1) * 8 + rv / 2, 16);
    const int partial = (job - 1) * kVariancePartitions + orig;
    if (i == 0)
      output_sqrsum[row * 64 + partial] = total;
    // Each half-warp holds the same ordered sum. Its first eight lanes
    // each send one counted word to a different CTA in the row cluster.
    if (i < 8)
      HcShareVariance(s, i, partial, total);
  }
}

// Four adjacent BF16 values form an aligned word pair in graph storage.
// External callers may pass an offset view.
__device__ __forceinline__ uint2 HcLoadFour(const __nv_bfloat16 *ptr) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 7) == 0)
    return *reinterpret_cast<const uint2 *>(ptr);
  alignas(8) __nv_bfloat16 values[4] = {ptr[0], ptr[1], ptr[2], ptr[3]};
  return *reinterpret_cast<const uint2 *>(values);
}

// Brief v44: norm block 4q + w by warp w alone (see apply_v44.py's note).
template <bool Quantize, bool Draft = false>
__device__ __forceinline__ void
HcNormBlockWarp(int row, int block, const HcClusterSmem &s,
                const __nv_bfloat16 (&weights)[4], __nv_bfloat16 *out,
                uint8_t *q, uint8_t *scales) {
  const int lane = threadIdx.x & 31;
  float total;
  if constexpr (Draft) {
    float a = s.row_sqrsum[lane], b = s.row_sqrsum[lane + 32];
    for (int d = 1; d < 32; d *= 2) {
      a += __shfl_xor_sync(0xffffffff, a, d);
      b += __shfl_xor_sync(0xffffffff, b, d);
    }
    total = a + b;
  } else {
    total = WarpSum(s.row_sqrsum[lane] + s.row_sqrsum[lane + 32]);
  }
  const float inv = rsqrtf(total / 4096.f + 1.e-6f);
  const int first = block * 128 + 4 * lane;
  alignas(8) __nv_bfloat16 rounded[4];
  const uint2 raw = *reinterpret_cast<const uint2 *>(s.seg_raw + first % 512);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const auto r = reinterpret_cast<const __nv_bfloat16 *>(&raw)[j];
    rounded[j] = __float2bfloat16_rn(
        __fmul_rn(__fmul_rn(__bfloat162float(r), inv), __bfloat162float(weights[j])));
  }
  auto *dest = out + row * 4096 + first;
  if ((reinterpret_cast<uintptr_t>(dest) & 7) == 0)
    *reinterpret_cast<uint2 *>(dest) = *reinterpret_cast<const uint2 *>(rounded);
  else {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      dest[j] = rounded[j];
  }
  if constexpr (Quantize) {
    float lane_max = 1.e-4f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      lane_max = fmaxf(lane_max, fabsf(__bfloat162float(rounded[j])));
    const float maximum = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(lane_max)));
    // The floor and every finite BF16 maximum are normal FP32 values.
    // 448 = 1.75 * 2^8, with equality staying in the lower exponent.
    const bool finite = Quantize && isfinite(maximum);
    const unsigned bits = __float_as_uint(maximum);
    const int exponent = finite ? int(bits >> 23) - 135 + ((bits & 0x7fffff) > 0x600000)
                                : static_cast<int>(ceilf(log2f(maximum / 448.f)));
    const float inv_scale = __uint_as_float((127u - unsigned(exponent)) << 23);
    alignas(4) uint8_t bytes[4];
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      float2 values = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(rounded)[pair]);
      values.x = finite ? values.x * inv_scale : ldexpf(values.x, -exponent);
      values.y = finite ? values.y * inv_scale : ldexpf(values.y, -exponent);
      reinterpret_cast<uint16_t *>(bytes)[pair] =
          __nv_cvt_float2_to_fp8x2(values, __NV_SATFINITE, __NV_E4M3);
    }
    uint8_t *q_dest = q + row * 4096 + first;
    if ((reinterpret_cast<uintptr_t>(q_dest) & 3) == 0)
      *reinterpret_cast<uint32_t *>(q_dest) = *reinterpret_cast<const uint32_t *>(bytes);
    else {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        q_dest[j] = bytes[j];
    }
    uint8_t *scale_block = scales + row * 128 + block * 4;
    if ((reinterpret_cast<uintptr_t>(scale_block) & 3) == 0) {
      if (lane == 0)
        *reinterpret_cast<uint32_t *>(scale_block) = uint8_t(unsigned(exponent) + 127u) * 0x01010101u;
    } else if (lane < 4) {
      scale_block[lane] = uint8_t(unsigned(exponent) + 127u);
    }
  }
}

// All graph widths share this [64 splits, 3 groups, 512 uint4] weight layout.
__global__ void HcPackProjectWeights(const float *fn, uint4 *packed) {
  const int split = blockIdx.x, group = blockIdx.y, lane = threadIdx.x % 32;
  for (int i = threadIdx.x; i < 16 * 32; i += blockDim.x) {
    const float *src = fn + (group * 8 + lane / 4) * 16384
                       + split * 256 + i / 32 * 16 + lane % 4;
    auto tf32 = [](float value) {
      unsigned bits;
      asm("cvt.rn.tf32.f32 %0, %1;" : "=r"(bits) : "f"(value));
      return bits;
    };
    packed[(split * 3 + group) * 512 + i] =
        make_uint4(tf32(src[0]), tf32(src[4]), tf32(src[8]), tf32(src[12]));
  }
}

// One CTA owns a split for one eight-row tile. Three warps project the
// coefficient groups with the same weights, and the fourth folds input squares.
__device__ __forceinline__ void HcProjectPacked(
    int job, const __nv_bfloat16 *x, const uint4 *fn, float *parts,
    float *sqrsum, float *inputs) {
#if NEXRT_ROWS == 12
  const int split = job;
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  const int row = lane / 4, sub = lane % 4;
  uint4 weights[16];
  if (warp < 3) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const auto *ptr = fn + (split * 3 + warp) * 512 + i * 32 + lane;
      asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
          : "=r"(weights[i].x), "=r"(weights[i].y), "=r"(weights[i].z), "=r"(weights[i].w)
          : "l"(ptr));
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (t == 0)
    NEXRT_PDL_TRIGGER();
  asm volatile("" : "+l"(x) :: "memory");
  uint2 xv0[4] = {}, xv1[4] = {};
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r = (t + it * 128) / 64, k = (t % 64) * 4;
    const auto *xp0 = x + r * 16384 + split * 256 + k;
    const auto *xp1 = x + (8 + r) * 16384 + split * 256 + k;
    if (reinterpret_cast<uintptr_t>(xp0) % 8 == 0) {
      xv0[it] = *reinterpret_cast<const uint2 *>(xp0);
      xv1[it] = *reinterpret_cast<const uint2 *>(xp1);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        reinterpret_cast<__nv_bfloat16 *>(&xv0[it])[j] = xp0[j];
        reinterpret_cast<__nv_bfloat16 *>(&xv1[it])[j] = xp1[j];
      }
    }
  }
#pragma unroll
  for (int tile = 0; tile < 2; ++tile) {
    if (tile > 0)
      __syncthreads();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = (t + it * 128) / 64, k = (t % 64) * 4;
      const uint2 xv = tile == 0 ? xv0[it] : xv1[it];
      float4 v;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        reinterpret_cast<float *>(&v)[j] =
            __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(&xv)[j]);
      *reinterpret_cast<float4 *>(inputs + (r * 256 + (k ^ (r * 4)))) = v;
    }
    __syncthreads();
    if (warp < 3) {
      float acc[4] = {};
#pragma unroll
      for (int i = 0; i < 16; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int k = row * 256 + ((16 * i + 8 * j + sub) ^ (row * 4));
          asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
              "{%0,%1,%2,%3}, {%4,0,%5,0}, {%6,%7}, {%0,%1,%2,%3};"
              : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
              : "r"(j ? weights[i].z : weights[i].x), "r"(j ? weights[i].w : weights[i].y),
                "r"(__float_as_uint(inputs[k])), "r"(__float_as_uint(inputs[k ^ 4])));
        }
      }
#pragma unroll
      for (int j = 0; j < 2; ++j)
        parts[(split * kTileRows + tile * 8 + 2 * sub + j) * 24 + warp * 8 + row] = acc[j];
    } else {
      float square = 0.f;
#pragma unroll 4
      for (int i = 0; i < 32; ++i) {
        const int k = row * 256 + ((8 * i + sub) ^ (row * 4));
        const float a = inputs[k], b = inputs[k ^ 4];
        square += a * a + b * b;
      }
      square += __shfl_xor_sync(0xffffffff, square, 2);
      square += __shfl_xor_sync(0xffffffff, square, 1);
      if (sub == 0)
        sqrsum[(tile * 8 + row) * 64 + split] = square;
    }
  }
#else
  const int split = kTileRows == 8 ? job : (job % HC_FFN_SPLITS);
  const int tile = kTileRows == 8 ? 0 : (job / HC_FFN_SPLITS);
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  const int row = lane / 4, sub = lane % 4;
  uint4 weights[16];
  if (warp < 3) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const auto *ptr = fn + (split * 3 + warp) * 512 + i * 32 + lane;
      asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
          : "=r"(weights[i].x), "=r"(weights[i].y), "=r"(weights[i].z), "=r"(weights[i].w)
          : "l"(ptr));
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (kRows >= 8) {
    if (t == 0)
      NEXRT_PDL_TRIGGER();
  }
  asm volatile("" : "+l"(x) :: "memory");
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int r = (t + it * 128) / 64, k = (t % 64) * 4;
    const int global_row = tile * 8 + r;
    const auto *xp = x + global_row * 16384 + split * 256 + k;
    uint2 xv = {};
    // Each iteration spans exactly two rows. Preserve the compact BS=1
    // unroll predicate so the compiler eliminates padded-row loads statically.
    if (kRows >= 8 || it < kRows / 2) {
      if (reinterpret_cast<uintptr_t>(xp) % 8 == 0)
        xv = *reinterpret_cast<const uint2 *>(xp);
      else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          reinterpret_cast<__nv_bfloat16 *>(&xv)[j] = xp[j];
      }
    }
    float4 v;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      reinterpret_cast<float *>(&v)[j] = __bfloat162float(reinterpret_cast<__nv_bfloat16 *>(&xv)[j]);
    *reinterpret_cast<float4 *>(inputs + (r * 256 + (k ^ (r * 4)))) = v;
  }
  __syncthreads();
  if (warp < 3) {
    float acc[4] = {};
#pragma unroll
    for (int i = 0; i < 16; ++i) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int k = row * 256 + ((16 * i + 8 * j + sub) ^ (row * 4));
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
            "{%0,%1,%2,%3}, {%4,0,%5,0}, {%6,%7}, {%0,%1,%2,%3};"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(j ? weights[i].z : weights[i].x), "r"(j ? weights[i].w : weights[i].y),
              "r"(__float_as_uint(inputs[k])), "r"(__float_as_uint(inputs[k ^ 4])));
      }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
      parts[(split * kTileRows + tile * 8 + 2 * sub + j) * 24 + warp * 8 + row] = acc[j];
  } else {
    float square = 0.f;
#pragma unroll 4
    for (int i = 0; i < 32; ++i) {
      const int k = row * 256 + ((8 * i + sub) ^ (row * 4));
      const float a = inputs[k], b = inputs[k ^ 4];
      square += a * a + b * b;
    }
    square += __shfl_xor_sync(0xffffffff, square, 2);
    square += __shfl_xor_sync(0xffffffff, square, 1);
    if (sub == 0) sqrsum[(tile * 8 + row) * 64 + split] = square;
  }
#endif
}

constexpr int kHcPackedProjectCtas =
    HC_FFN_SPLITS * (kRows == 12 ? 1 : (kTileRows / 8));
constexpr int kHcReduceCtas = kHcProjectCtas + 8 * kRows;
// The first packed or unpacked project clusters project the residual. Each
// following cluster owns one row of hidden and normalization jobs.
// Configure checks residency for the grid-wide projection barrier.
template <bool Quantize, bool Draft = false, bool Packed = false>
__global__ __launch_bounds__(128) __cluster_dims__(8, 1, 1) void Dsv4M8HcReduceKernel(
    const __nv_bfloat16 *x, const float *fn, float *parts, float *input_sqrsum,
    const float *scale, const float *base, float *pre, float *post,
    float *comb, float *mixes, float *inv, __nv_bfloat16 *raw,
    float *output_sqrsum, const __nv_bfloat16 *norm, __nv_bfloat16 *out,
    uint8_t *q, uint8_t *scales, int *sync) {
  // Plain launch (its predecessor completes first). Its successor, the
  // attention front projection, may be scheduled as soon as every CTA here
  // has started, to request its immutable weights while this kernel runs.
  if constexpr (!(Packed && kRows >= 8))
    NEXRT_PDL_TRIGGER();
  __shared__ union {
    struct {
      float weights[Packed && kRows >= 8 ? 4 : kHcProjectWidth * 256];
      alignas(16) float inputs[(Packed ? 8 : kTileRows) * 256];
    } project;
    HcMergeSmem merge;
    HcClusterSmem cluster;
  } smem;
  constexpr int projects = Packed ? kHcPackedProjectCtas : kHcProjectCtas;
  const int j = blockIdx.x, cluster_id = j / 8, rank = j % 8;
  int consumed = -1;
  // Once every reader has acquired the project counter, it can be reset
  // independently of the output stores. Issue the atomic early and test its
  // result after the hidden/normalization work.
  const int readers = (comb ? 2 * kRows : 0) + 8 * kRows;
  if (cluster_id < projects / 8) {
    if constexpr (Packed)
      HcProjectPacked(j, x, reinterpret_cast<const uint4 *>(fn), parts,
                      input_sqrsum, smem.project.inputs);
    else
      HcProjectJobPdl(j % HC_FFN_SPLITS, j / HC_FFN_SPLITS, x, fn, parts,
                      input_sqrsum, smem.project.weights, smem.project.inputs);
    HcArrive<Packed>(&sync[0]);
    if constexpr (Packed) {
      // Keep the split in sync with InboxHcPost in tp_ll_inbox.cu.
      constexpr int staged_iterations = 1;
      // Every row and staging CTA waits for all project arrivals. After
      // releasing its partials a project-only CTA can leave the reset to them.
      if (!comb || j >= 2 * kRows)
        return;
      HcWait(&sync[0], projects);
      if (threadIdx.x == 0)
        consumed = atomicAdd(&sync[9], 1);
      const uint2 unused[4] = {};
      HcMergeJob<Draft, staged_iterations>(j % kRows, j < kRows ? 0 : 33,
          parts, input_sqrsum, scale, base, unused, pre, post, comb, mixes, inv,
          raw, output_sqrsum, smem.merge);
    }
  } else {
    const int row = cluster_id - projects / 8;
    // The packed sublayer owns immutable parameters. Each of the first four
    // lanes needs one pre-mix bias and the same scale after the project barrier.
    float pre_scale = 0.f, pre_bias = 0.f;
    if constexpr (Packed) {
      if (threadIdx.x < 4) {
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(pre_scale) : "l"(scale));
        asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(pre_bias) : "l"(base + threadIdx.x));
      }
    }
    alignas(8) __nv_bfloat16 weights[4];
    const int block = 4 * rank + threadIdx.x / 32;
    *reinterpret_cast<uint2 *>(weights) = HcLoadFour(norm + block * 128 + 4 * (threadIdx.x & 31));
    const unsigned arrived = unsigned(__cvta_generic_to_shared(&smem.cluster.received));
    if (threadIdx.x == 0) {
      // This CTA owns 512 BF16 raw values and all 64 FP32 variance partials.
      constexpr unsigned bytes = sizeof(smem.cluster.seg_raw) + sizeof(smem.cluster.row_sqrsum);
      static_assert(bytes == 1280);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(arrived) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                   :: "r"(arrived), "r"(bytes) : "memory");
    }
    // Every cluster CTA must have started before any distributed write.
    cooperative_groups::this_cluster().sync();
    // PDL: x is written by the preceding TP exchange.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if constexpr (Packed && kRows >= 8) {
      if (threadIdx.x == 0)
        NEXRT_PDL_TRIGGER();
    }
    if constexpr (Packed && kRows >= 8)
      asm volatile("" : "+l"(x) :: "memory");
    uint2 xv[4];
    HcHiddenLoadLane(row, 1 + 4 * rank + threadIdx.x / 32, threadIdx.x % 32, x, xv);
    HcWait(&sync[0], projects);
    if constexpr (Packed)
      if (threadIdx.x == 0)
        consumed = atomicAdd(&sync[9], 1);
    if constexpr (!Packed) {
      if (threadIdx.x < 4) {
        pre_scale = scale[0];
        pre_bias = base[threadIdx.x];
      }
    }
    HcMergeHidden4<Draft>(row, rank, parts, input_sqrsum, pre_scale, pre_bias, xv, pre,
                   mixes, raw, output_sqrsum, smem.cluster);
    // All accesses to this CTA's distributed output regions complete their
    // transactions on its barrier. No peer can still write here after the wait.
    asm volatile("{ .reg .pred ready; WAIT_HC: "
                 "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 ready, [%0], 0; "
                 "@!ready bra.uni WAIT_HC; }" :: "r"(arrived) : "memory");
    // Brief v44: warp w normalizes block 4 * rank + w; no CTA barrier.
    HcNormBlockWarp<Quantize, Draft>(row, 4 * rank + threadIdx.x / 32, smem.cluster,
                              weights, out, q, scales);
  }
  if constexpr (!Packed) {
    __syncthreads();
    if (threadIdx.x == 0)
      consumed = atomicAdd(&sync[9], 1);
  }
  if (consumed == (Packed ? readers : projects + 8 * kRows) - 1) {
#pragma unroll
    for (int i = 0; i < 10; ++i)
      sync[i] = 0;
  }
}

#if NEXRT_ROWS >= 8
// The narrow-width entry points live in m8_ops.cu. Export the same ABI
// for batched libraries, using the identical split/group/lane weight layout.
extern "C" int HcPackWeights(const float *fn, uint4 *packed, cudaStream_t stream) {
  HcPackProjectWeights<<<dim3(HC_FFN_SPLITS, 3), 128, 0, stream>>>(fn, packed);
  return cudaGetLastError();
}

constexpr int kHcPackedCtas = kHcPackedProjectCtas + 8 * kRows;
extern "C" int HcPackedConfigure(int *ok, cudaStream_t) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(kHcPackedCtas);
  config.blockDim = dim3(128);
  *ok = 1;
  for (auto kernel : {Dsv4M8HcReduceKernel<true, true, true>,
                      Dsv4M8HcReduceKernel<false, true, true>,
                      Dsv4M8HcReduceKernel<true, false, true>,
                      Dsv4M8HcReduceKernel<false, false, true>}) {
    int active = 0;
    const auto rc = cudaOccupancyMaxActiveClusters(&active, kernel, &config);
    if (rc) return rc;
    if (active < kHcPackedCtas / 8) *ok = 0;
  }
  return cudaSuccess;
}

extern "C" int HcPackedReduce(
    const __nv_bfloat16 *x, const float *fn, float *parts, float *input_sqrsum,
    const float *scale, const float *base, float *pre, float *post,
    float *comb, float *mixes, float *inv, __nv_bfloat16 *raw,
    float *output_sqrsum, const __nv_bfloat16 *norm, __nv_bfloat16 *out,
    uint8_t *q, uint8_t *scales, int *sync, int flags, cudaStream_t stream) {
  const auto kernel = flags & 4
      ? (flags & 1 ? Dsv4M8HcReduceKernel<true, true, true> : Dsv4M8HcReduceKernel<false, true, true>)
      : (flags & 1 ? Dsv4M8HcReduceKernel<true, false, true> : Dsv4M8HcReduceKernel<false, false, true>);
  if constexpr (kRows >= 8) {
    return NEXRT_LAUNCH_PDL((kernel), (kHcPackedCtas), (128), (0), (stream),
        x, fn, parts, input_sqrsum, scale, base, pre, post, (flags & 2) ? comb : nullptr,
        mixes, inv, raw, output_sqrsum, norm, out, q, scales, sync);
  }
  kernel<<<kHcPackedCtas, 128, 0, stream>>>(
      x, fn, parts, input_sqrsum, scale, base, pre, post, (flags & 2) ? comb : nullptr,
      mixes, inv, raw, output_sqrsum, norm, out, q, scales, sync);
  return cudaGetLastError();
}
#endif

// Brief v45: merge jobs 0 (comb and its Sinkhorn) and 33 (post) of every row, off the fused
// reduce: the received HcMergeJob, one CTA a (row, job). A plain launch on a second stream
// inside the same capture, after the reduce has completed; the readers of comb and post (the TP
// exchanges that apply the post, HcPost) wait for it.
__global__ __launch_bounds__(128) void Dsv4M8HcCombPostKernel(
    const float *parts, const float *input_sqrsum, const float *scale,
    const float *base, float *pre, float *post, float *comb, float *mixes,
    float *inv, __nv_bfloat16 *raw, float *output_sqrsum) {
  __shared__ HcMergeSmem smem;
  const int row = blockIdx.x % kRows, job = blockIdx.x < kRows ? 0 : 33;
  const uint2 xv[4] = {};  // read by the hidden jobs only
  HcMergeJob<false>(row, job, parts, input_sqrsum, scale, base, xv, pre, post, comb,
             mixes, inv, raw, output_sqrsum, smem);
}

#else
constexpr int kHcReduceCtas = kRows * 34;
template <bool Quantize, bool Draft = false>
__global__ __launch_bounds__(128) void Dsv4M8HcReduceKernel(
    const __nv_bfloat16 *x, const float *fn, float *parts, float *input_sqrsum,
    const float *scale, const float *base, float *pre, float *post,
    float *comb, float *mixes, float *inv, __nv_bfloat16 *raw,
    float *output_sqrsum, const __nv_bfloat16 *norm, __nv_bfloat16 *out,
    uint8_t *q, uint8_t *scales, int *sync) {
  // Plain launch (its predecessor completes first). Its successor, the
  // attention front projection, may be scheduled as soon as every CTA here
  // has started, to request its immutable weights while this kernel runs.
  NEXRT_PDL_TRIGGER();
  __shared__ union {
    struct {
      float weights[kHcProjectWidth * 256], inputs[kTileRows * 256];
    } project;
    HcMergeSmem merge;
  } smem;
  const int j = blockIdx.x;
  const int row = j % kRows, job = j / kRows;
  uint2 xv[4];
  HcHiddenLoad(row, job, x, xv);
  if (j < HC_FFN_SPLITS * 3) {
    HcProjectJob(j % HC_FFN_SPLITS, j / HC_FFN_SPLITS, x, fn, parts,
                 input_sqrsum, smem.project.weights, smem.project.inputs);
    HcArrive(&sync[0]);
  }
  HcWait(&sync[0], kHcProjectCtas);
  HcMergeJob<Draft>(row, job, parts, input_sqrsum, scale, base, xv, pre, post, comb,
             mixes, inv, raw, output_sqrsum, smem.merge);
  if (job >= 1 && job <= 32) {
    HcArrive(&sync[1 + row]);
    HcWait(&sync[1 + row], 32);
    HcNormBlock<Quantize, Draft>(row, job - 1, raw, output_sqrsum, norm, out, q,
                          scales, smem.merge.maxima);
  }
  // The last CTA past its waits resets the counters for the next launch;
  // the next launch of this instance is ordered after this one completes.
  __syncthreads();
  if (threadIdx.x == 0 &&
      atomicAdd(&sync[9], 1) == kHcReduceCtas - 1) {
#pragma unroll
    for (int i = 0; i < 10; ++i)
      sync[i] = 0;
  }
}

#endif
