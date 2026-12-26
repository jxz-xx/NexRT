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
// K256 split, eight coefficients x eight rows per warp. TF32 conversion and
// the ordered K8 MMA sequence match the previous WGMMA producer.
__global__ void HcNativeProject(const __nv_bfloat16 *x, const float *fn,
                                float *parts, float *sqrsum) {
  const int t = threadIdx.x, lane = t % 32, row = lane / 4, sub = lane % 4;
  const int split = blockIdx.x, first = blockIdx.y * 8;
  __shared__ float weights[8 * 256], inputs[8 * 256];
  for (int vec = t; vec < 512; vec += 128) {
    const int r = vec / 64, k = (vec % 64) * 4;
    const float *wp = fn + (first + r) * 16384 + split * 256 + k;
    const float4 w = reinterpret_cast<unsigned long long>(wp) % 16 == 0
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
      weights[(r * 256 + k + j) ^ (r * 4)] = __uint_as_float(bits);
      inputs[(r * 256 + k + j) ^ (r * 4)] = __bfloat162float(bf[j]);
    }
  }
  __syncthreads();
  if (t >= 32)
    return;
  float acc[4] = {}, square = 0.f;
  for (int block = 0; block < 8; ++block) {
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int k = (row * 256 + block * 32 + kk * 8 + sub) ^ (row * 4);
      const unsigned a0 = __float_as_uint(weights[k]);
      const unsigned a2 = __float_as_uint(weights[k ^ 4]);
      const float b0 = inputs[k];
      const float b1 = inputs[k ^ 4];
      square += b0 * b0 + b1 * b1;
      asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                   : "r"(a0), "r"(0), "r"(a2), "r"(0), "r"(__float_as_uint(b0)),
                     "r"(__float_as_uint(b1)));
    }
  }
  square += __shfl_xor_sync(0xffffffff, square, 2);
  square += __shfl_xor_sync(0xffffffff, square, 1);
  parts[(split * 8 + 2 * sub) * 24 + first + row] = acc[0];
  parts[(split * 8 + 2 * sub + 1) * 24 + first + row] = acc[1];
  if (first == 0 && sub == 0)
    sqrsum[row * 64 + split] = square;
}
