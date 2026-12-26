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
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace nexrt::dsv4_flash {
// One row per CTA. Keep the CuTe D4096 variance order in the first 64
// lanes, then distribute independent normalization over 256.
// The input has already crossed the required BF16 boundary.
__global__ void Rms4096(const __nv_bfloat16 *raw, const __nv_bfloat16 *norm,
                        __nv_bfloat16 *out) {
  const int t = threadIdx.x, row = blockIdx.x;
  __shared__ float sums[2];
  if (t < 64) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      const int k = i / 8 * 512 + t * 8 + i % 8;
      const float value = __bfloat162float(raw[row * 4096 + k]);
      ss = __fadd_rn(ss, __fmul_rn(value, value));
    }
    for (int d = 1; d < 32; d *= 2)
      ss += __shfl_xor_sync(0xffffffff, ss, d);
    if (t % 32 == 0)
      sums[t / 32] = ss;
  }
  __syncthreads();
  const float inv = rsqrtf((sums[0] + sums[1]) / 4096.f + 1.e-6f);
#pragma unroll
  for (int group = 0; group < 2; ++group) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int k = group * 2048 + t * 8 + j;
      const float value = __bfloat162float(raw[row * 4096 + k]);
      const auto rounded = __float2bfloat16_rn(
          __fmul_rn(__fmul_rn(value, inv), __bfloat162float(norm[k])));
      out[row * 4096 + k] = rounded;
    }
  }
}
} // namespace nexrt::dsv4_flash
