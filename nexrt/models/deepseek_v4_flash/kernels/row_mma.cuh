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
// Weight-as-A FP8 atoms. N is the physical activation row tile.
// Both widths preserve the same K32 accumulation order per output.
template <int Count> __device__ __forceinline__ void RowMmaSS(float (&v)[Count], uint64_t a, uint64_t b) {
  static_assert(Count == 4 || Count == 8 || Count == 12);
  if constexpr (Count == 4)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
                 "{%0,%1,%2,%3}, %4, %5, 1, 1, 1;"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                 : "l"(a), "l"(b) : "memory");
  else if constexpr (Count == 8)
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1;"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
                 : "l"(a), "l"(b) : "memory");
  else if constexpr (Count == 12)
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k32.f32.e4m3.e4m3 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 1, 1, 1;"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]),
                   "+f"(v[8]), "+f"(v[9]), "+f"(v[10]), "+f"(v[11])
                 : "l"(a), "l"(b) : "memory");
}
template <int Count> __device__ __forceinline__ void RowMmaRS(float (&v)[Count], unsigned a0, unsigned a1, unsigned a2, unsigned a3, uint64_t b) {
  static_assert(Count == 4 || Count == 8 || Count == 12);
  if constexpr (Count == 4)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b) : "memory");
  else if constexpr (Count == 8)
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1;"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b) : "memory");
  else if constexpr (Count == 12)
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k32.f32.e4m3.e4m3 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1;"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]),
                   "+f"(v[8]), "+f"(v[9]), "+f"(v[10]), "+f"(v[11])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b) : "memory");
}
template <int Count> __device__ __forceinline__ void RowFence(float (&v)[Count]) {
  static_assert(Count == 4 || Count == 8 || Count == 12);
  if constexpr (Count == 4)
    asm volatile("wgmma.fence.sync.aligned;"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]) :: "memory");
  else if constexpr (Count == 8)
    asm volatile("wgmma.fence.sync.aligned;"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]) :: "memory");
  else if constexpr (Count == 12)
    asm volatile("wgmma.fence.sync.aligned;"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]),
                   "+f"(v[8]), "+f"(v[9]), "+f"(v[10]), "+f"(v[11]) :: "memory");
}
template <int Count> __device__ __forceinline__ void RowWait(float (&v)[Count]) {
  static_assert(Count == 4 || Count == 8 || Count == 12);
  if constexpr (Count == 4)
    asm volatile("wgmma.wait_group.sync.aligned 0;"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]) :: "memory");
  else if constexpr (Count == 8)
    asm volatile("wgmma.wait_group.sync.aligned 0;"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]) :: "memory");
  else if constexpr (Count == 12)
    asm volatile("wgmma.wait_group.sync.aligned 0;"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]), "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]),
                   "+f"(v[8]), "+f"(v[9]), "+f"(v[10]), "+f"(v[11]) :: "memory");
}
__device__ __forceinline__ int AccRow(int lane, int j) {
  return 2 * (lane % 4) + j % 2 + (j / 4) * 8;
}
__device__ __forceinline__ int AccColumn(int lane, int warp, int j) {
  return warp * 16 + lane / 4 + ((j % 4) / 2) * 8;
}
