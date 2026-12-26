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

// 8 token rows x (32 hidden tiles + Sinkhorn + post) = 272 CTAs.
// Each hidden CTA vector-loads 128 columns and owns two original
// variance partitions. Preserve the arithmetic trees while changing thread
// ownership.
template <bool Draft>
__global__ void
Dsv4M8HcMergeKernel(const float *parts, const float *input_sqrsum,
                    const float *scale, const float *base,
                    const __nv_bfloat16 *x, float *pre, float *post,
                    float *comb, float *mixes, float *inv, __nv_bfloat16 *raw,
                    float *output_sqrsum) {
  constexpr int kHiddenTiles = 32, kVector = 4;
  const int row = blockIdx.x, job = blockIdx.y, tid = threadIdx.x,
            lane = tid % 32;
  constexpr int kVariancePartitions = 64 / kHiddenTiles,
                kTileElements = kVariancePartitions * 64;
  __shared__ float coefficient_parts[64 * 24], input_squares[64], pre_values[4],
      hidden[kTileElements];
  if (job == 0) {
    for (int i = tid; i < 1024; i += blockDim.x) {
      const int s = i / 16, c = i % 16 + 8;
      coefficient_parts[s * 24 + c] = parts[(s * 8 + row) * 24 + c];
    }
  } else {
    for (int i = tid; i < 256; i += blockDim.x) {
      const int s = i / 4, c = i % 4 + (job == kHiddenTiles + 1 ? 4 : 0);
      coefficient_parts[s * 24 + c] = parts[(s * 8 + row) * 24 + c];
    }
  }
  if (tid < 64)
    input_squares[tid] = input_sqrsum[row * 64 + tid];
  __syncthreads();
  // The two serial folds are independent. Interleave their loads/adds without
  // changing either split order or the multiply after the complete fold.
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
    if (tid >= 32)
      return;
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
    for (int i = 0; i < 19; ++i) {
      c /= row_sum(c) + 1.e-6f;
      c /= col_sum(c) + 1.e-6f;
    }
    if (lane < 16)
      comb[row * 16 + lane] = c;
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
    for (int u = tid * kVector; u < kTileElements; u += blockDim.x * kVector) {
      const int orig = (job - 1) * kVariancePartitions + u / 64;
      const int k = (u % 64 / 8) * 512 + orig * 8 + u % 8;
      float values[kVector] = {};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const __nv_bfloat16 *ptr = x + (row * 4 + s) * 4096 + k;
        alignas(8) __nv_bfloat16 xx[kVector];
        if ((reinterpret_cast<unsigned long long>(ptr) & 7) == 0)
          *reinterpret_cast<uint2 *>(xx) =
              *reinterpret_cast<const uint2 *>(ptr);
        else
          for (int j = 0; j < kVector; ++j)
            xx[j] = ptr[j];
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
    // Draft variance crosses BF16 first and retains the CuTe lane order.
    // Target keeps four ordered FP32 FMAs followed by its sixteen-term fold.
    if constexpr (Draft) {
      if (tid < kVariancePartitions) {
        float sq = 0.f;
#pragma unroll
        for (int i = 0; i < 64; ++i) {
          float v = hidden[tid * 64 + i];
          sq = __fadd_rn(sq, __fmul_rn(v, v));
        }
        output_sqrsum[row * 64 + (job - 1) * kVariancePartitions + tid] = sq;
      }
    } else {
      if (tid >= kVariancePartitions * 16)
        return;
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
