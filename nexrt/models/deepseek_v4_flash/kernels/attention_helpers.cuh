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

// Portable preparation helpers retained from B300 commit 3ee4600.
#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
namespace nexrt::dsv4_flash {
using BF = __nv_bfloat16;
__device__ __forceinline__ float Round(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}
__device__ __forceinline__ float Sum(float v, int width = 32) {
  for (int d = width / 2; d; d /= 2)
    v += __shfl_xor_sync(__activemask(), v, d, width);
  return v;
}
__device__ __forceinline__ float Max(float v, int width = 32) {
  for (int d = width / 2; d; d /= 2)
    v = fmaxf(v, __shfl_xor_sync(__activemask(), v, d, width));
  return v;
}
template <int T> __device__ float BlockSum(float v) {
  __shared__ float sums[T / 32];
  v = Sum(v);
  if (threadIdx.x % 32 == 0)
    sums[threadIdx.x / 32] = v;
  __syncthreads();
  return Sum(threadIdx.x % 32 < T / 32 ? sums[threadIdx.x % 32] : 0.f);
}
__device__ __forceinline__ float Inv(const float *p, int n, int dim) {
  const int lane = threadIdx.x % 32;
  float v = 0;
  for (int i = lane; i < n; i += 32)
    v += p[i];
  return rsqrtf(Sum(v) / dim + 1e-6f);
}
template <bool Rounding = true, int V>
__device__ void Rope(float (&v)[V], int first, int dim, const float2 *f) {
#pragma unroll
  for (int i = 0; i < V; i += 2) {
    if (first + i >= dim - 64) {
      const float2 z = f[(first + i - (dim - 64)) / 2];
      const float a = v[i], b = v[i + 1];
      v[i] = fmaf(a, z.x, -__fmul_rn(b, z.y));
      v[i + 1] = fmaf(a, z.y, __fmul_rn(b, z.x));
      if constexpr (Rounding) {
        v[i] = Round(v[i]);
        v[i + 1] = Round(v[i + 1]);
      }
    }
  }
}
template <int V> __device__ void FP8QDQ(float (&v)[V], int group_lanes) {
  float a = 1e-4f;
#pragma unroll
  for (int i = 0; i < V; ++i)
    a = fmaxf(a, fabsf(v[i]));
  const float e = ceilf(log2f(Max(a, group_lanes) / 448.f));
#pragma unroll
  for (int i = 0; i < V; ++i)
    v[i] = Round(float(__nv_fp8_e4m3(v[i] * exp2f(-e))) * exp2f(e));
}
// SM90 indexer uses one continuous FP32 scale for each 128-element row.
__device__ void HadamardFP8(float (&v)[4], uint8_t *payload, float *out_scale) {
  float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = (a + b) + (c + d);
  v[1] = (a - b) + (c - d);
  v[2] = (a + b) - (c + d);
  v[3] = (a - b) - (c - d);
  for (int s = 1; s < 32; s *= 2)
    for (int i = 0; i < 4; ++i) {
      float other = __shfl_xor_sync(0xffffffff, v[i], s);
      v[i] = (threadIdx.x & s) ? other - v[i] : v[i] + other;
    }
  float amax = 1e-4f;
  for (int i = 0; i < 4; ++i) {
    v[i] *= 0.08838834764831845f;
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float scale = Max(amax) / 448.f, inv_scale = 1.f / scale;
  if (threadIdx.x == 0)
    *out_scale = scale;
  for (int i = 0; i < 4; ++i) {
    const __nv_fp8_e4m3 q(v[i] * inv_scale);
    payload[threadIdx.x * 4 + i] = q.__x;
    v[i] = float(q) * scale;
  }
}

} // namespace nexrt::dsv4_flash
