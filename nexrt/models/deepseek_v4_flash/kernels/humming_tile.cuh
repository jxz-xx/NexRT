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

// A SGLang Humming weight is [expert, K16, N*2] uint32. An N64 slice of
// one plane is 512 bytes. Group scales are [expert, K32, N] bytes.
// The tensor maps refer to the original SGLang allocations.
struct alignas(64) HummingTileMaps {
  CUtensorMap weight, groups, input, input8;
#if NEXRT_ROWS == 12 || NEXRT_ROWS == 16 || NEXRT_ROWS == 18
  CUtensorMap weight_pair, groups_pair;
#endif
};
struct HummingMaps {
  HummingTileMaps up, down;
};
struct ExpertKernelArgs : ExpertArgs {
  HummingTileMaps maps;
};
constexpr int kHummingDownTiles = 2;

// A single arrival publishes the expected transaction count for each stage.
__device__ __forceinline__ void InitCopies(unsigned long long *barriers, int count) {
  if (threadIdx.x < count) {
    const unsigned address = __cvta_generic_to_shared(barriers + threadIdx.x);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(address) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
}
__device__ __forceinline__ void MappedCopy(void *destination, const CUtensorMap *map,
                                         int x, int y, unsigned barrier) {
  const unsigned dst = __cvta_generic_to_shared(destination);
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
               "[%0], [%1, {%2,%3}], [%4];"
               :: "r"(dst), "l"(map), "r"(x), "r"(y), "r"(barrier) : "memory");
}
__device__ __forceinline__ void WaitCopy(unsigned long long *barrier, int parity) {
  const unsigned address = __cvta_generic_to_shared(barrier);
  unsigned done;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; "
                 "selp.u32 %0,1,0,p; }" : "=r"(done) : "r"(address), "r"(parity) : "memory");
  } while (!done);
}

// A warp votes once per expert. N8 is sufficient if all its tokens reside
// in one aligned 8-row band; other experts retain the full row tile.
__device__ __forceinline__ unsigned HummingActiveRows(const ExpertArgs &a, int desc, int lane) {
  return __ballot_sync(0xffffffffu,
      lane < kRows && a.slots[desc * kTileRows + lane] >= 0);
}

__device__ __forceinline__ int HummingActiveBand(unsigned mask) {
  if (!mask)
    return -1;
  const int first = min(__ffs(mask) - 1, kRows - 8);
  return (mask & ~(0xffu << first)) ? -1 : first;
}

template<bool Narrow, class Ring>
__device__ __forceinline__ void LoadHummingUpSingle(const ExpertKernelArgs &a, Ring &s,
    int stage, int expert, int tile, int block, unsigned long long *ready, int first_row) {
  const unsigned bar = __cvta_generic_to_shared(ready + stage);
  constexpr int bytes = 4096 + 256 + (Narrow ? 8 : kTileRows) * 128;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :: "r"(bar), "r"(bytes) : "memory");
  MappedCopy(s.raw[stage], &a.maps.weight, tile * 128, expert * 256 + block * 8, bar);
  MappedCopy(s.group_stage[stage], &a.maps.groups, tile * 16, expert * 128 + block * 4, bar);
  MappedCopy(s.b[stage], Narrow ? &a.maps.input8 : &a.maps.input,
             block * 32, first_row, bar);
}

template<bool Narrow, class Ring>
__device__ __forceinline__ void LoadHummingUp(const ExpertKernelArgs &a, Ring &s,
    int stage, int expert, int tile, int block, unsigned long long *ready, int first_row) {
  if (threadIdx.x == 0)
    LoadHummingUpSingle<Narrow>(a, s, stage, expert, tile, block, ready, first_row);
}

// Each warp reads consecutive Humming words. Reassigning output channels
// across the four warps keeps the M64 atom and avoids a shared-memory transpose.
__device__ __forceinline__ int HummingWordIndex() {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int row = warp * 2 + lane / 16, quadrant = (lane / 4) % 4;
  return (row * 4 + lane % 4) * 4 + quadrant;
}
__device__ __forceinline__ unsigned HummingWord(const uint8_t *strip) {
  const unsigned word = reinterpret_cast<const unsigned *>(strip)[HummingWordIndex()];
  return __byte_perm(word, word, 0x3120);
}
