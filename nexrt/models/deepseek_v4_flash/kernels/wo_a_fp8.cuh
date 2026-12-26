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
#include <cuda_fp8.h>

namespace nexrt::dsv4_flash {

struct WoAFactors { unsigned lo, hi; };

__device__ __forceinline__ WoAFactors WoAScale(unsigned char raw) {
  // The E4M3-to-FP16 converter normalizes even the smallest FP8 subnormal.
  // Reinterpreting the sign, biased FP16 exponent and top 7 fraction bits as
  // BF16 scales the number by 2^-112. Compensate with one packed multiply for
  // ordinary checkpoint scales. Two exact factors cover the upper E8M0 range.
  const unsigned bits = __nv_cvt_e8m0_to_bf16raw(raw).x;
  const unsigned lo = raw <= 142 ? (unsigned(raw) + 112) << 7 : (127 + 112) << 7;
  const unsigned hi = raw <= 142 ? 127 << 7 : bits;
  return {lo * 0x10001u, hi * 0x10001u};
}

// Valid for finite E4M3 and raw E8M0 <= 142, including signed zero and
// subnormal E4M3. Setup verifies this property of the immutable weight.
__device__ __forceinline__ unsigned WoAFinitePair(unsigned short bytes, unsigned scale) {
  unsigned halves, out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(bytes));
  const unsigned tiny = (halves & 0x80008000) | ((halves >> 3) & 0x0fff0fff);
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(tiny), "r"(scale));
  return out;
}

__device__ __forceinline__ unsigned WoAExpandPair(unsigned short bytes, WoAFactors scale) {
  unsigned halves, nan_mask, out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(bytes));
  asm("set.nan.u32.f16x2 %0, %1, %1;" : "=r"(nan_mask) : "r"(halves));
  const unsigned tiny = (halves & 0x80008000) | ((halves >> 3) & 0x0fff0fff) | nan_mask;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(tiny), "r"(scale.lo));
  if (scale.hi != 0x3f803f80u)
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(out), "r"(scale.hi));
  return out;
}
}  // namespace nexrt::dsv4_flash
