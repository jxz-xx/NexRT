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

#include "../kernels/wo_a_fp8.cuh"

__global__ void Expand(const unsigned short *w, const unsigned char *scales,
                       unsigned *out, int cols, bool edges) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int scale = edges ? i / (cols / 2) : (i / (cols / 2) / 128) * (cols / 128)
                                                + (i % (cols / 2)) / 64;
  const auto packed = w[i];
  const auto raw = scales[scale];
  const auto factors = nexrt::dsv4_flash::WoAScale(raw);
  const bool finite = (packed & 127) != 127 && ((packed >> 8) & 127) != 127;
  out[i] = finite && raw <= 142 ? nexrt::dsv4_flash::WoAFinitePair(packed, factors.lo)
                                : nexrt::dsv4_flash::WoAExpandPair(packed, factors);
}

extern "C" int CheckExpand(const unsigned short *w, const unsigned char *scales,
                           unsigned *out, int rows, int cols, bool edges, cudaStream_t stream) {
  Expand<<<rows * cols / 512, 256, 0, stream>>>(w, scales, out, cols, edges);
  return cudaGetLastError();
}
