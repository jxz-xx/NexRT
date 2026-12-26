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
#include "row_mma.cuh"
// Shared SM90 tile arithmetic, included inside nexrt::dsv4_flash.
__device__ float scale_value(uint8_t s) {
  return __uint_as_float(s == 0 ? 0x00400000u : unsigned(s) << 23);
}

// Native Hopper FP8 accumulation. Dense block-scaled projections promote
// each K128 independently; packed routed projections accumulate whole K.
// FP16-lowered mma.sync is numerically distinct.
__device__ uint64_t NativeDescriptor(const void *p) {
  return ((__cvta_generic_to_shared(p) >> 4) & 0x3fffull) | (1ull << 16) |
         (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void Copy16(void *dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
                   unsigned(__cvta_generic_to_shared(dst))),
               "l"(src)
               : "memory");
}
// c054: prmt.b32 in the generic mode (selector bits 15:0, msb of a selector
// nibble = replicate the selected byte's bit 7).
__device__ __forceinline__ unsigned Prmt(unsigned a, unsigned b, unsigned c) {
  unsigned d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
// 0x80 in byte k where nibble k of half H of w has its sign bit (bit 3) set:
// the same bytes as ExpandFp4Pair's sign term for w >> 16 * H.
template <int H> __device__ __forceinline__ unsigned Fp4Signs(unsigned w) {
  unsigned d;
  asm("prmt.b32 %0, %1, %2, %3;"
      : "=r"(d)
      : "r"(w), "r"(w << 4), "n"(H ? 0xBFAE : 0x9D8C));
  return d;
}

// Humming W13 stages, indexed by K128 slice.
struct alignas(1024) HummingUpMemory {
  static constexpr int Stages = kRows > 8 ? 4 : 8;
  alignas(1024) uint8_t b[Stages][kTileRows * 128];
  uint8_t raw[Stages][64 * 64];
  uint8_t group_stage[Stages][64 * 4];
#if NEXRT_ROWS == 24
  // Routed W13 and shared W1 are disjoint CTA roles. Store routed TMA
  // barriers inside its smaller union member to preserve five-resident L1.
  unsigned long long ready[Stages];
  int publish_count;
#endif
};
