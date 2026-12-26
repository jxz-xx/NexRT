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
#include <cstdint>
#include <cuda_runtime.h>

namespace nexrt::dsv4_flash {
// Philox4x32-10, with the same counter layout as SGLang MarkovSampleStep:
// (global token / 4, request row, Markov step, device round offset).
__device__ inline uint4 DsparkPhilox(uint64_t key, uint4 c) {
  uint32_t k0 = uint32_t(key), k1 = uint32_t(key >> 32);
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    const uint32_t lo0 = 0xd2511f53u * c.x, hi0 = __umulhi(0xd2511f53u, c.x);
    const uint32_t lo1 = 0xcd9e8d57u * c.z, hi1 = __umulhi(0xcd9e8d57u, c.z);
    c = make_uint4(hi1 ^ c.y ^ k0, lo1, hi0 ^ c.w ^ k1, lo0);
    k0 += 0x9e3779b9u;
    k1 += 0xbb67ae85u;
  }
  return c;
}
__device__ inline float DsparkUniform(uint64_t seed, uint64_t domain, int token,
                                      int step, uint64_t round) {
  const uint4 c = DsparkPhilox((seed ^ domain) & 0x7fffffffffffffffull,
                               make_uint4(token / 4, 0, step, uint32_t(round)));
  const unsigned word = token % 4 == 0   ? c.x
                        : token % 4 == 1 ? c.y
                        : token % 4 == 2 ? c.z
                                         : c.w;
  // The largest uint32 values round to 2^32 in FP32. Keep the Gumbel transform
  // inside its open interval, including singleton target distributions.
  return fminf((__uint2float_rn(word) + .5f) * 0x1p-32f, 0x1.fffffep-1f);
}
__device__ inline float DsparkNoise(uint64_t seed, uint64_t domain, int token,
                                    int step, uint64_t round) {
  return -logf(-log1pf(-DsparkUniform(seed, domain, token, step, round)));
}
} // namespace nexrt::dsv4_flash
