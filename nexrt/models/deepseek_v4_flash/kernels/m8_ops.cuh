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
#include <cooperative_groups.h>
#include "pdl.cuh"

#include "expert_plan.cuh"
#include "vendor/sglang/route_math.cuh"
#include <cuda/std/cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <math_constants.h>

namespace nexrt::dsv4_flash {
using cuda::std::int64_t;
using cuda::std::uint8_t;

__device__ __forceinline__ float WarpSum(float x) {
  for (int d = 16; d; d >>= 1)
    x += __shfl_xor_sync(0xffffffff, x, d);
  return x;
}

__device__ __forceinline__ float WarpMax(float x) {
  for (int d = 16; d; d >>= 1)
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, d));
  return x;
}

template <int Threads> __device__ float BlockSum(float x, float *scratch) {
  x = WarpSum(x);
  if ((threadIdx.x & 31) == 0)
    scratch[threadIdx.x / 32] = x;
  __syncthreads();
  float total = 0.f;
  for (int i = 0; i < Threads / 32; ++i)
    total += scratch[i];
  __syncthreads();
  return total;
}

__global__ void Dsv4M8ResetKernel(int *status) { *status = 0; }

#include "router.cuh"
#include "moe_front.cuh"

template <int K>
__global__ void Dsv4M8QuantizeKernel(const __nv_bfloat16 *x, uint8_t *q,
                                     uint8_t *scales) {
  const int row = blockIdx.x, block = blockIdx.y, t = threadIdx.x;
  const int offset = row * K + block * 128 + t;
  const float value = __bfloat162float(x[offset]);
  float amax = WarpMax(fabsf(value));
  __shared__ float maxima[4];
  if ((t & 31) == 0)
    maxima[t / 32] = amax;
  __syncthreads();
  amax = fmaxf(1.e-4f,
               fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3])));
  const int exponent = static_cast<int>(ceilf(log2f(amax / 448.f)));
  q[offset] = __nv_cvt_float_to_fp8(ldexpf(value, -exponent), __NV_SATFINITE,
                                    __NV_E4M3);
  if (t < 4)
    scales[row * (K / 32) + block * 4 + t] = exponent + 127;
}

template <int N, int Chunk, bool Squares>
__global__ void Dsv4M8HcProjectKernel(const __nv_bfloat16 *x, const float *fn,
                                      float *parts, float *sqrsum) {
  static_assert(!Squares,
                "mHC pre uses HcNativeProject; only head remains here");
  const int row = threadIdx.x / 32, lane = threadIdx.x & 31;
  const int first = blockIdx.x * 4, split = blockIdx.y;
  float sums[4] = {};
  for (int i = lane; i < Chunk; i += 32) {
    const int k = split * Chunk + i;
    const float xv = __bfloat162float(x[row * 16384 + k]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float w = fn[(first + j) * 16384 + k];
      sums[j] = fmaf(xv, w, sums[j]);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sums[j] = WarpSum(sums[j]);
    if (lane == 0)
      parts[(split * kTileRows + row) * N + first + j] = sums[j];
  }
}

__global__ void Dsv4M8HcScaleKernel(const __nv_bfloat16 *x, float *inv) {
  float sum = 0.f;
  for (int k = threadIdx.x; k < 16384; k += 256) {
    const float v = __bfloat162float(x[blockIdx.x * 16384 + k]);
    sum = __fadd_rn(sum, __fmul_rn(v, v));
  }
  __shared__ float scratch[8];
  sum = BlockSum<256>(sum, scratch);
  if (threadIdx.x == 0)
    inv[blockIdx.x] = rsqrtf(sum / 16384.f + 1.e-6f);
}

__global__ void Dsv4M8HcHeadMixKernel(const float *parts, const float *inv,
                                      const float *scale, const float *base,
                                      float *pre) {
  const int lane = threadIdx.x, row = blockIdx.x;
  float val = 0.f;
  if (lane < 4) {
    for (int s = 0; s < 8; ++s)
      val += parts[(s * kTileRows + row) * 4 + lane];
    val *= inv[row];
    val = __fadd_rn(__fmul_rn(val, scale[0]), base[lane]);
    pre[row * 4 + lane] = 1.f / (1.f + expf(-val)) + 1.e-6f;
  }
}

constexpr int HC_FFN_SPLITS = 64;

#include "hc_native.cuh"

#include "hc_merge.cuh"

#include "hc_fused.cuh"

template <bool Quantize, bool Draft = false>
__global__ void
Dsv4M8HcNormKernel(const __nv_bfloat16 *raw, const float *sqrsum,
                   const __nv_bfloat16 *norm, __nv_bfloat16 *out, uint8_t *q,
                   uint8_t *scales) {
  const int row = blockIdx.x, k = blockIdx.y * 256 + threadIdx.x;
  const int lane = threadIdx.x & 31;
  // Each warp folds the same 64 scalars; no final-statistics kernel or CTA
  // barrier is needed. The target and draft keep their distinct RMS trees.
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
    __shared__ float maxima[8];
    if (lane == 0)
      maxima[threadIdx.x / 32] = maximum;
    __syncthreads();
    const int group = threadIdx.x / 128, first = group * 4;
    maximum = fmaxf(1.e-4f, fmaxf(fmaxf(maxima[first], maxima[first + 1]),
                                  fmaxf(maxima[first + 2], maxima[first + 3])));
    const int exponent = static_cast<int>(ceilf(log2f(maximum / 448.f)));
    q[row * 4096 + k] =
        __nv_cvt_float_to_fp8(ldexpf(__bfloat162float(rounded), -exponent),
                              __NV_SATFINITE, __NV_E4M3);
    if (threadIdx.x % 128 < 4)
      scales[row * 128 + blockIdx.y * 8 + group * 4 + threadIdx.x % 128] =
          exponent + 127;
  }
}

// HCA normalization and quantization share a launch, with independent CTA
// roles. y<16: BF16 output, 256 values/CTA. y>=16: FP8 output, 512 values/CTA.
// Each quantization warp owns a complete K128 block, avoiding a CTA barrier.
// Both roles consume completed raw/square buffers and preserve BF16 rounding.
__global__ void Dsv4M8HcHeadNormKernel(const __nv_bfloat16 *x, const float *pre,
                                       const __nv_bfloat16 *norm,
                                       __nv_bfloat16 *raw, __nv_bfloat16 *out) {
  const int row = blockIdx.x, tid = threadIdx.x;
  float values[16], sum = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int k = tid + i * 256;
    float value = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s)
      value = __fadd_rn(
          value, __fmul_rn(pre[row * 4 + s],
                           __bfloat162float(x[(row * 4 + s) * 4096 + k])));
    const auto rounded = __float2bfloat16_rn(value);
    raw[row * 4096 + k] = rounded;
    values[i] = __bfloat162float(rounded);
    sum = __fadd_rn(sum, __fmul_rn(values[i], values[i]));
  }
  __shared__ float scratch[8];
  const float inv = rsqrtf(BlockSum<256>(sum, scratch) / 4096.f + 1.e-6f);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int k = tid + i * 256;
    out[row * 4096 + k] = __float2bfloat16_rn(
        __fmul_rn(__fmul_rn(values[i], inv), __bfloat162float(norm[k])));
  }
}

__global__ void Dsv4M8HcPostKernel(const __nv_bfloat16 *out,
                                   const __nv_bfloat16 *residual,
                                   const float *post, const float *comb,
                                   __nv_bfloat16 *result) {
  NEXRT_PDL_ENTER();
  const int row = blockIdx.x, stream = blockIdx.y;
  const int k = blockIdx.z * 256 + threadIdx.x;
  // Match TileLang/NVCC contraction: round the first residual product,
  // then fuse the post product into it. Reversing these terms changes ties.
  float value =
      fmaf(post[row * 4 + stream], __bfloat162float(out[row * 4096 + k]),
           __fmul_rn(comb[row * 16 + stream],
                     __bfloat162float(residual[row * 4 * 4096 + k])));
#pragma unroll
  for (int i = 1; i < 4; ++i)
    value = fmaf(comb[row * 16 + i * 4 + stream],
                 __bfloat162float(residual[(row * 4 + i) * 4096 + k]), value);
  result[(row * 4 + stream) * 4096 + k] = __float2bfloat16_rn(value);
}

__global__ void Dsv4M8EmbedKernel(const __nv_bfloat16 *const *shards,
                                  const int64_t *ids, __nv_bfloat16 *out,
                                  int *status) {
  const int row = blockIdx.x, k = blockIdx.y * 256 + threadIdx.x;
  int64_t token = ids[row];
  const bool valid = token >= 0 && token < 129280;
  const auto value =
      valid ? shards[token / 16160][(token % 16160) * 4096 + k] : __float2bfloat16_rn(0.f);
  for (int s = 0; s < 4; ++s)
    out[(row * 4 + s) * 4096 + k] = value;
  if (!valid && blockIdx.y == 0 && threadIdx.x == 0)
    atomicOr(status, 1);
}

template <bool RoundBf16>
__global__ void Dsv4M8GatherLogitsKernel(const float *local, float *out) {
  static_assert(RoundBf16, "Only SGLang-compatible BF16 logits remain");
  const int rank = blockIdx.x, row = blockIdx.y,
            n = blockIdx.z * 256 + threadIdx.x;
  if (n < 16160) {
    float value = local[(rank * kRows + row) * 16160 + n];
    // SGLang's default BF16 LM head rounds before promoting logits to FP32.
    if constexpr (RoundBf16)
      value = __bfloat162float(__float2bfloat16_rn(value));
    out[row * 129280 + rank * 16160 + n] = value;
  }
}

} // namespace nexrt::dsv4_flash
