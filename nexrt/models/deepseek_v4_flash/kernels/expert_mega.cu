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

#include "pdl.cuh"
#include <cuda.h>
#include <dlfcn.h>
#include "expert_arithmetic.cuh"
#include <cuda/std/type_traits>
#include <cuda/std/utility>

namespace nexrt::dsv4_flash {
#include "humming_tile.cuh"

__device__ __forceinline__ int RoutedColumn(int warp, int lane) {
  return ((lane / 4) % 4) * 16 + warp * 2 + lane / 16;
}

__device__ __forceinline__ uint2 RoutedWords(const uint8_t *raw, int kk, int t) {
  return make_uint2(HummingWord(raw + kk * 1024), HummingWord(raw + kk * 1024 + 512));
}

__device__ __forceinline__ int GroupLane(int r) {
  return (r % 8) * 8 + r / 8;
}
// Routed L1 for one (descriptor, 64-row tile) over K4096 (brief v1): the
// received NativeTile<true, false, true> arithmetic, weight image, ring (8
// stages, six K128 blocks ahead) and stage ownership, with a pipelined
// schedule. Received: each paired K128 step ran copy wait, barrier, expansion,
// eight WGMMAs, wait_group 0, barrier, then the next copies, so expansion,
// tensor work and copy issue never overlapped. Here a step is one K128 block:
// wait for it, one barrier, expand it into the free A-fragment set while the
// previous block's WGMMAs still run, issue its four WGMMAs, retire the previous
// group (wait_group 1), then refill a stage freed one step earlier. Every
// output element still receives the same 128 WGMMA k32 steps in K order into
// one accumulator, and the same scale and BF16 rounding.
// v48: the caller passes the descriptor's expert id, read with the plan.
template<bool Narrow, bool Paired = false, class UpRing>
__device__ __forceinline__ void RoutedTileBody(const ExpertKernelArgs &a, int desc,
                                           int tile, int expert,
                                           UpRing &s, int first_row, unsigned active_rows,
                                           bool invalidate_ready = false) {
  constexpr int Rows = Narrow ? 8 : kTileRows;
  constexpr int Stages = UpRing::Stages, Prefetch = Stages - 2,
                Blocks = 32, N = 512;
  constexpr int Width = Paired ? 2 : 1, Ring = Stages / Width, Units = Blocks / Width;
  static_assert(Prefetch + 2 <= Stages, "a refilled stage must be retired");
  if (expert < 0)
    return;
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
#if NEXRT_ROWS == 24
  static_assert(!Paired);
  auto *ready = s.ready;
#else
  (void)invalidate_ready;
  __shared__ unsigned long long ready[Ring];
#endif
  auto copy_paired = [&](int st, int b) {
    const unsigned bar = __cvta_generic_to_shared(ready + st);
    constexpr int bytes = 2 * (4096 + 256 + Rows * 128);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(bytes) : "memory");
#if NEXRT_ROWS == 12 || NEXRT_ROWS == 16 || NEXRT_ROWS == 18
    const CUtensorMap *wmap = &a.maps.weight_pair, *gmap = &a.maps.groups_pair;
#else
    const CUtensorMap *wmap = &a.maps.weight, *gmap = &a.maps.groups;
#endif
    const CUtensorMap *imap = Narrow ? &a.maps.input8 : &a.maps.input;
    MappedCopy(s.raw[2 * st], wmap, tile * 128, expert * 256 + b * 16, bar);
    MappedCopy(s.group_stage[2 * st], gmap, tile * 16, expert * 128 + b * 8, bar);
    MappedCopy(s.b[2 * st], imap, b * 64, first_row, bar);
    MappedCopy(s.b[2 * st + 1], imap, b * 64 + 32, first_row, bar);
  };
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8 || NEXRT_ROWS == 12 || NEXRT_ROWS == 16 || NEXRT_ROWS == 18
  __shared__ unsigned long long consumed[Ring];
  if (t < Ring) {
    const unsigned r_addr = __cvta_generic_to_shared(ready + t);
    const unsigned c_addr = __cvta_generic_to_shared(consumed + t);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(r_addr) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;" :: "r"(c_addr) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (t >= 128) {
    if (t == 128) {
      auto load = [&](int st, int b) {
        if constexpr (Paired) {
          copy_paired(st, b);
        } else {
          LoadHummingUpSingle<Narrow>(a, s, st, expert, tile, b, ready, first_row);
        }
      };
#pragma unroll
      for (int b = 0; b < Ring; ++b) load(b, b);
      for (int b = Ring; b < Units; ++b) {
        const int st = b % Ring;
        WaitCopy(consumed + st, ((b / Ring) - 1) & 1);
        load(st, b);
      }
    }
    return;
  }
#else
  // Refill the stage used two iterations ago. All consumers retired that
  // WGMMA at the previous wait_group and crossed this iteration's barrier.
  constexpr int ahead = Ring - 2;
  InitCopies(ready, Ring);
  auto load = [&](int block, int stage) {
    if constexpr (Paired) {
      if (t == 0) copy_paired(stage, block);
    } else {
      LoadHummingUp<Narrow>(a, s, stage, expert, tile, block, ready, first_row);
    }
  };
#pragma unroll
  for (int block = 0; block < ahead; ++block)
    load(block, block);
#endif
  // The expert scale is first needed by the first expansion. v48: the two row
  // scales the epilogue needs are loaded with it, not after the last WGMMA.
  const float ws = reinterpret_cast<const float *>(a.w1s)[expert];
  const int row0 = first_row + 2 * (lane % 4);
  float rs[Rows / 4];
#pragma unroll
  for (int r = 0; r < Rows / 4; ++r)
    rs[r] = a.rxs[row0 + r % 2 + (r / 2) * 8];
  if constexpr (kExpertWarpSpec && kRows <= 8) {
    active_rows = HummingActiveRows(a, desc, lane);
    asm volatile("" :: "r"(active_rows) : "memory");
  }
  const int min_exponent = int(__float_as_uint(ws) >> 23) - 5;
  // c053: per-tile bases of the expansion tables; modulo 2^32 identical to
  // (0x14100800 + (g - min) * 0x08080808) & ~0xff and 0x24201c18 + (g - min) *
  // 0x08080808.
  const unsigned lo_base = 0x14100800u - unsigned(min_exponent) * 0x08080808u;
  const unsigned hi_base = 0x24201c18u - unsigned(min_exponent) * 0x08080808u;
  float acc[Rows / 2] = {};
  unsigned fragments[2][Width * 4][4];
  // Set is a compile-time index so both fragment sets stay in registers.
  auto step = [&](auto set_constant, auto stage_constant, int block) {
    constexpr int set = decltype(set_constant)::value;
    constexpr int stage = decltype(stage_constant)::value;
    // Blocks block..block+5 are the outstanding groups; the tail waits all.
    WaitCopy(ready + stage, (block / Ring) & 1);
    ExpertSync128();
#if NEXRT_ROWS == 24
    // The previous step retired block - 2. All warps just crossed the CTA
    // barrier, so its slot can fetch the next K128 during this expansion.
    if (block + ahead < Units)
      load(block + ahead, (stage + ahead) % Ring);
#endif
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
    for (int kk = 0; kk < Width * 4; ++kk) {
      const uint2 raw = RoutedWords(s.raw[stage * Width + kk / 4], kk % 4, t);
      // Fragment j expands half j % 2 of word j / 2 (ExpandFp4Pair's
      // operands); one magnitude mask a word, signs by sign replication.
      const unsigned words[2] = {raw.x, raw.y};
      const unsigned masks[2] = {raw.x & 0x77777777u, raw.y & 0x77777777u};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int r = RoutedColumn(warp, lane) + (j % 2) * 8;
        const unsigned e =
            unsigned(s.group_stage[stage * Width + kk / 4][(kk % 4) * 64 + GroupLane(r)]) * 0x08080808u;
        const unsigned magnitude =
            Prmt((lo_base + e) & 0xffffff00u, hi_base + e,
                 j % 2 ? masks[j / 2] >> 16 : masks[j / 2]);
        const unsigned sign = j % 2 ? Fp4Signs<1>(words[j / 2])
                                    : Fp4Signs<0>(words[j / 2]);
        fragments[set][kk][j] = magnitude | (sign & 0x80808080u);
      }
    }
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int kk = 0; kk < Width * 4; ++kk)
      RowMmaRS(acc, fragments[set][kk][0], fragments[set][kk][1], fragments[set][kk][2], fragments[set][kk][3], NativeDescriptor(s.b[stage * Width + kk / 4]) + (kk % 4) * 2);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    // Retire block - 1's group: its fragment set becomes free for block + 1.
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8 || NEXRT_ROWS == 12 || NEXRT_ROWS == 16 || NEXRT_ROWS == 18
    if (block >= 1 && block <= Units - Ring) {
      const unsigned cbar = __cvta_generic_to_shared(consumed + ((stage + Ring - 1) % Ring));
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(cbar) : "memory");
    }
#endif
  };
  static_assert(Stages % 2 == 0);
  if constexpr (Units % Ring == 0) {
    for (int base = 0; base < Units; base += Ring) {
      [&]<int... I>(cuda::std::integer_sequence<int, I...>) {
        (step(cuda::std::integral_constant<int, I % 2>{},
              cuda::std::integral_constant<int, I>{}, base + I),
         ...);
      }(cuda::std::make_integer_sequence<int, Ring>{});
    }
  } else {
    static_assert(((Units / Ring) * Ring) % 2 == 0);
    for (int base = 0; base + Ring <= Units; base += Ring) {
      [&]<int... I>(cuda::std::integer_sequence<int, I...>) {
        (step(cuda::std::integral_constant<int, I % 2>{},
              cuda::std::integral_constant<int, I>{}, base + I),
         ...);
      }(cuda::std::make_integer_sequence<int, Ring>{});
    }
    [&]<int... I>(cuda::std::integer_sequence<int, I...>) {
      (step(cuda::std::integral_constant<int, I % 2>{},
            cuda::std::integral_constant<int, I>{}, (Units / Ring) * Ring + I),
       ...);
    }(cuda::std::make_integer_sequence<int, Units % Ring>{});
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#if NEXRT_ROWS == 24
  if (invalidate_ready) {
    __syncthreads();
    if (t < Ring) {
      const unsigned bar = __cvta_generic_to_shared(ready + t);
      asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
    }
  }
#endif
  const int col0 = tile * 64 + RoutedColumn(warp, lane);
#pragma unroll
  for (int j = 0; j < Rows / 2; ++j) {
    const int row = first_row + AccRow(lane, j), col = col0 + ((j % 4) / 2) * 8;
    const float value = acc[j] * (rs[j % 2 + (j / 4) * 2] * ws);
    if ((active_rows >> row) & 1u)
      a.gu[(size_t(desc) * kTileRows + row) * N + col] = __float2bfloat16_rn(value);
  }
}

template<bool Paired = false, class UpMem>
__device__ __forceinline__ void RoutedTile(const ExpertKernelArgs &a, int desc,
                                           int tile, int expert,
                                           UpMem &s, bool invalidate_ready = false) {
  unsigned active_rows = 0;
  if constexpr (!kExpertWarpSpec || kRows > 8) {
    active_rows = HummingActiveRows(a, desc, threadIdx.x % 32);
    asm volatile("" :: "r"(active_rows) : "memory");
  }
  if constexpr (kRows == 12 || kRows == 16 || kRows == 18) {
    const int first = HummingActiveBand(active_rows);
    if (first >= 0) {
      RoutedTileBody<true, true>(a, desc, tile, expert, s.narrow, first, active_rows);
      return;
    }
    RoutedTileBody<false, false>(a, desc, tile, expert, s.wide, 0, active_rows);
    return;
  } else if constexpr (kRows == 24) {
    const int first = HummingActiveBand(active_rows);
    if (first >= 0) {
      RoutedTileBody<true, false>(a, desc, tile, expert, s.narrow, first, active_rows, invalidate_ready);
      return;
    }
    RoutedTileBody<false, false>(a, desc, tile, expert, s.wide, 0, active_rows, invalidate_ready);
    return;
  } else {
    RoutedTileBody<false, Paired>(a, desc, tile, expert, s, 0, active_rows);
  }
}


__device__ __forceinline__ void CopySharedW1(const ExpertArgs &a, int tile,
                                             int block, uint8_t *stage) {
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    const int vec = threadIdx.x + v * 128, r = vec / 8, c = vec % 8;
    Copy16(reinterpret_cast<uint4 *>(stage) + (vec ^ (r & 7)),
           a.sw1 + size_t(tile * 64 + r) * 4096 + block * 128 + c * 16);
  }
}

// Shared L1 producer (brief v38): NativeTile<false, true>'s arithmetic for one
// 64-row tile of the shared expert's FP8 gate/up rows over K128 blocks first ..
// first + 7 (the same swizzled shared-memory image and descriptors, a zeroed
// accumulator, four k32 WGMMAs a block, each block's raw product stored to
// sparts for ActivateShared's ordered fold), fed by a 4-stage cp.async ring
// instead of one synchronous load a block: four blocks in flight.
__device__ __forceinline__ void SharedTile(const ExpertArgs &a, const uint8_t *x,
                                           int tile, int first, SharedRing &s) {
  constexpr int Stages = SharedRing::Stages, Blocks = 8, N = 512, K = 4096;
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  auto load = [&](int i) {
    const int stage = i % Stages, block = first + i;
    if (i >= Stages)
      CopySharedW1(a, tile, block, s.a[stage]);
    for (int v = t; v < kTileRows * 8; v += 128) {
      const int r = v / 8, c = v % 8;
      Copy16(reinterpret_cast<uint4 *>(s.b[stage]) + (v ^ (r & 7)),
             x + r * K + block * 128 + c * 16);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#pragma unroll
  for (int i = 0; i < Stages; ++i)
    load(i);
  const int col0 = tile * 64 + warp * 16 + lane / 4, row0 = 2 * (lane % 4);
  auto step = [&](auto index) {
    constexpr int i = decltype(index)::value;
    // Blocks i + 1 .. min(i + Stages - 1, Blocks - 1) may still be in flight.
    constexpr int pending =
        Blocks - 1 - i < Stages - 1 ? Blocks - 1 - i : Stages - 1;
    asm volatile("cp.async.wait_group %0;" ::"n"(pending) : "memory");
    ExpertSync128();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    float acc[kTileAcc] = {};
    const uint64_t ad = NativeDescriptor(s.a[i % Stages]),
                   bd = NativeDescriptor(s.b[i % Stages]);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      RowMmaSS(acc, ad + kk * 2, bd + kk * 2);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    // Every warp has retired block i (wgmma synchronizes only its warp): its
    // stage takes block i + Stages.
    ExpertSync128();
    if constexpr (i + Stages < Blocks)
      load(i + Stages);
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j), col = col0 + ((j % 4) / 2) * 8;
      a.sparts[(size_t(first + i) * kTileRows + row) * N + col] = acc[j];
    }
  };
  [&]<int... I>(cuda::std::integer_sequence<int, I...>) {
    (step(cuda::std::integral_constant<int, I>{}), ...);
  }(cuda::std::make_integer_sequence<int, Blocks>{});
}

// L1 and L2 have independent grids and workspaces. The capture-time occupancy
// check bounds the L1 grid. Shared activation waits only for its 32 producers;
// no producer waits for L2. The module name is retained for Python ABI stability.
__device__ __forceinline__ void PrefetchExpertW2(const uint8_t *p, unsigned bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}

template<bool Paired = false>
#if NEXRT_ROWS == 24
__global__ __launch_bounds__(128, 5)
#else
__global__ __launch_bounds__(kExpertL1Threads, kExpertWarpSpec ? 3 : 4)
#endif
void ExpertL1(const __grid_constant__ ExpertKernelArgs a) {
  __shared__ ExpertWorkspace s;
  const uint8_t *x = a.x;
  ExpertPlan *plan = a.plan;
  const int *expert_ids = a.experts;
  if (blockIdx.x < 32 && threadIdx.x < 128) {
    const int first = (blockIdx.x / 8) * 8;
#pragma unroll
    for (int i = 0; i < SharedRing::Stages; ++i)
      CopySharedW1(a, blockIdx.x % 8, first + i, s.shared.a[i]);
    // SharedTile's first wait_group 3 retires this weight group and the
    // first of its four post-acquire activation groups.
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  asm volatile("griddepcontrol.wait;" : "+l"(x), "+l"(plan), "+l"(expert_ids) :: "memory");
  // Relay the acquired MoE front plan to L2 before it reads expert IDs.
  asm volatile("fence.release.gpu;" ::: "memory");
  NEXRT_PDL_TRIGGER();
#if NEXRT_ROWS == 24
  {
    const int physical = blockIdx.x, experts = plan->experts;
    const int routed_total = experts * kL1Tiles;
    const int max_routed_workers = int(gridDim.x) - 32 - 2 * kRows;
    const int routed_workers = min(routed_total, max_routed_workers);
    if (physical >= 32 + routed_workers + 2 * kRows)
      return;
    if (physical < 32) {
      SharedTile(a, x, physical % 8, (physical / 8) * 8, s.shared);
      if (threadIdx.x == 0)
        PrefetchExpertW2(a.sw2 + size_t(physical) * 32768, 4096);
      Publish<true>(a.plan->produced + experts);
    } else if (physical < 32 + routed_workers) {
      const int first_task = physical - 32;
      for (int task = first_task; task < routed_total; task += routed_workers) {
        const int desc = task / kL1Tiles, tile = task % kL1Tiles, exp = expert_ids[desc];
        const bool more = task + routed_workers < routed_total;
        RoutedTile(a, desc, tile, exp, s.up, more);
        if (threadIdx.x == 0 && exp >= 0) {
          PrefetchExpertW2(a.w2 + size_t(exp) * 524288 + size_t(tile) * 65536, 4096);
          PrefetchExpertW2(a.g2 + size_t(exp) * 32768 + size_t(tile) * 4096, 256);
        }
        if (Publish(a.plan->produced + desc, kL1Tiles, &s.up.publish_count))
          ActivateRouted(a, desc);
        if (more)
          __syncthreads();
      }
    } else {
      Await(a.plan->produced + experts, 32);
      const int group_job = physical - (32 + routed_workers);
      ActivateShared<true>(a, group_job / 2, s, group_job % 2);
    }
  }
#elif NEXRT_ROWS == 12 || NEXRT_ROWS == 16 || NEXRT_ROWS == 18
  const int e = plan->experts, l1 = plan->l1_tasks, job = blockIdx.x;
  const int expert = expert_ids[min(max(job - 32, 0) / kL1Tiles, kMaxRouted - 1)];
  if ((job >= l1 + 2 * kRows) | ((job >= 32) & (job < l1) & (expert < 0)))
    return;
  if (job < 32) {
    if (threadIdx.x >= 128)
      return;
    SharedTile(a, x, job % 8, (job / 8) * 8, s.shared);
    if (threadIdx.x == 0)
      PrefetchExpertW2(a.sw2 + size_t(job) * 32768, 4096);
#if NEXRT_ROWS == 18
    Publish<true>(a.plan->produced + e);
#else
    Publish(a.plan->produced + e);
#endif
  } else if (job < l1) {
    const int d = (job - 32) / kL1Tiles, tile = (job - 32) % kL1Tiles;
    RoutedTile(a, d, tile, expert, s.up);
    if (threadIdx.x >= 128)
      return;
    if (threadIdx.x == 0) {
      PrefetchExpertW2(a.w2 + size_t(expert) * 524288 + size_t(tile) * 65536, 4096);
      PrefetchExpertW2(a.g2 + size_t(expert) * 32768 + size_t(tile) * 4096, 256);
    }
    if (Publish(a.plan->produced + d, kL1Tiles))
      ActivateRouted(a, d);
  } else {
    if (threadIdx.x >= 128)
      return;
    Await(a.plan->produced + e, 32);
    const int group_job = job - l1;
    ActivateShared<true>(a, group_job / 2, s, group_job % 2);
  }
#else
  const int e = plan->experts, l1 = plan->l1_tasks, job = blockIdx.x;
  // v48: a routed job's expert id in the same round as the plan (descriptor
  // clamped into bounds for every job; only routed jobs use it). The exit test
  // reads it, so ptxas cannot sink its load below the role branch: a routed
  // descriptor without an expert (none exists below E; the MoE front gives
  // every one an id) exits, leaving only activations no kernel reads unwritten
  // (ExpertL2 returns for such a descriptor before reading them).
  const int expert = expert_ids[min(max(job - 32, 0) / kL1Tiles, kMaxRouted - 1)];
  if ((job >= l1 + kRows) | ((job >= 32) & (job < l1) & (expert < 0)))
    return;
  if (job < 32) {
    if (kExpertWarpSpec && threadIdx.x >= 128)
      return;
    const int tile = job % 8, first = (job / 8) * 8;
    SharedTile(a, x, tile, first, s.shared);
    if constexpr (kExpertWarpSpec)
      if (threadIdx.x == 0) PrefetchExpertW2(a.sw2 + size_t(job) * 32768, 4096);
    Publish(a.plan->produced + e);
  } else if (job < l1) {
    const int d = (job - 32) / kL1Tiles, tile = (job - 32) % kL1Tiles;
    RoutedTile<Paired>(a, d, tile, expert, s.up);
    if (kExpertWarpSpec && threadIdx.x >= 128)
      return;
    if constexpr (kExpertWarpSpec)
      if (threadIdx.x == 0) {
        PrefetchExpertW2(a.w2 + size_t(expert) * 524288 + size_t(tile) * 65536, 4096);
        PrefetchExpertW2(a.g2 + size_t(expert) * 32768 + size_t(tile) * 4096, 256);
      }
    if (Publish(a.plan->produced + d, kL1Tiles)) {
      ActivateRouted(a, d);
    }
  } else {
    if (kExpertWarpSpec && threadIdx.x >= 128)
      return;
    Await(a.plan->produced + e, 32);
    ActivateShared(a, job - l1, s);
  }
#endif
}

// The shared expert's L2 tile with both K128 blocks in flight (brief v47).
struct alignas(1024) SharedDownMemory {
  uint8_t a[2][64 * 128];
  uint8_t b[2][kTileRows * 128];
};
__device__ __forceinline__ void SharedDown(const ExpertArgs &a, int tile,
                                           SharedDownMemory &s) {
  constexpr int N = 4096, K = 256, Blocks = K / 128;
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int row0 = 2 * (lane % 4), col0 = tile * 64 + warp * 16 + lane / 4;
  auto copy_weight = [&](int block) {
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int vec = t + v * 128, r = vec / 8, c = vec % 8;
      Copy16(reinterpret_cast<uint4 *>(s.a[block]) + (vec ^ (r & 7)),
             a.sw2 + size_t(tile * 64 + r) * K + block * 128 + c * 16);
    }
  };
  const uint8_t *shq = a.shq, *shs = a.shs;
  float weight_scale[Blocks];
#pragma unroll
  for (int block = 0; block < Blocks; ++block) {
    copy_weight(block);
    weight_scale[block] = scale_value(a.sw2s[(col0 / 128) * Blocks + block]);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("griddepcontrol.wait;" : "+l"(shq), "+l"(shs)
               : "f"(weight_scale[0]), "f"(weight_scale[1]) : "memory");
#pragma unroll
  for (int block = 0; block < Blocks; ++block) {
    for (int v = t; v < kTileRows * 8; v += 128) {
      const int r = v / 8, c = v % 8;
      Copy16(reinterpret_cast<uint4 *>(s.b[block]) + (v ^ (r & 7)),
             shq + r * K + block * 128 + c * 16);
    }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  float scale[Blocks][kTileRows / 4];
#pragma unroll
  for (int block = 0; block < Blocks; ++block)
#pragma unroll
    for (int h = 0; h < kTileRows / 4; ++h)
      scale[block][h] = weight_scale[block] *
                        scale_value(shs[(row0 + h % 2 + (h / 2) * 8) * (K / 32) + block * 4]);
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  float acc[Blocks][kTileAcc] = {};
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
  for (int block = 0; block < Blocks; ++block) {
    const uint64_t ad = NativeDescriptor(s.a[block]),
                   bd = NativeDescriptor(s.b[block]);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      RowMmaSS(acc[block], ad + kk * 2, bd + kk * 2);
  }
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
  for (int j = 0; j < kTileAcc; ++j) {
    const int row = AccRow(lane, j), col = col0 + ((j % 4) / 2) * 8;
    float total = 0.f;
#pragma unroll
    for (int block = 0; block < Blocks; ++block)
      total = fmaf(acc[block][j], scale[block][j % 2 + (j / 4) * 2], total);
    a.partial[(row * 7 + 6) * N + col] = total;
  }
}

#include "humming_down.cuh"
} // namespace nexrt::dsv4_flash

extern "C" int ExpertConfigure(int *info) {
  using namespace nexrt::dsv4_flash;
  int dev = 0, sm = 0, occupancy = 0;
  auto rc = cudaGetDevice(&dev);
  if (rc)
    return rc;
  rc = cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
  if (rc)
    return rc;
  rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy, ExpertL1<false>, kExpertL1Threads, 0);
  if (rc)
    return rc;
#if NEXRT_ROWS <= 8
  int paired = 0;
  rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&paired, ExpertL1<true>, kExpertL1Threads, 0);
  if (rc) return rc;
  occupancy = min(occupancy, paired);
#endif
  const int resident = sm * occupancy;
  const int blocks = kRows > 8 ? min(resident, kExpertL1Ctas) : kExpertL1Ctas;
  const int min_resident = kRows == 8 ? (32 + kRows) : blocks;
  if (resident < min_resident || blocks <= 32 + (kRows > 8 ? 2 : 1) * kRows)
    return cudaErrorInvalidConfiguration;
  cudaFuncAttributes attrs{};
  rc = cudaFuncGetAttributes(&attrs, ExpertL1<false>);
  if (rc)
    return rc;
  // Only the shared activation CTAs wait (two per live row). Extra routed
  // tiles can be scheduled as soon as an SM frees a slot.
  info[0] = kRows > 8 ? min(8 * sm, kExpertL1Ctas + kRows) : blocks;
  info[1] = attrs.numRegs;
  info[2] = attrs.sharedSizeBytes;
  info[3] = sizeof(ExpertPlan) / sizeof(int);
  return cudaSuccess;
}

#include "humming_maps.cuh"
template<bool Paired>
static int LaunchExpert(const nexrt::dsv4_flash::ExpertArgs *args,
                            int blocks, cudaStream_t stream,
                            const nexrt::dsv4_flash::HummingMaps *maps) {
  using namespace nexrt::dsv4_flash;
  const ExpertKernelArgs up{*args, maps->up}, down{*args, maps->down};
  // ExpertConfigure sets this grid size once before capture.
  NEXRT_LAUNCH_PDL((ExpertL1<Paired>), (kRows > 8 ? blocks : kExpertL1Ctas), (kExpertL1Threads), (0), (stream), up);
  auto rc = cudaGetLastError();
  if (rc)
    return rc;
  cudaLaunchConfig_t config{};
  constexpr int workers = kRows == 12 ? 1188 : kRows == 16 ? 1320 :
                          kRows == 18 ? 1584 : kRows > 8 ? 1452 :
                          kRows == 8 ? 1056 : (2 * kRows + 1) * 64;
  config.gridDim = dim3(workers);
  config.blockDim = dim3(128);
  config.stream = stream;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, ExpertL2, down);
}

extern "C" int ExpertLaunch(const nexrt::dsv4_flash::ExpertArgs *args, int blocks,
                            cudaStream_t stream, const nexrt::dsv4_flash::HummingMaps *maps) {
  return LaunchExpert<false>(args, blocks, stream, maps);
}
#if NEXRT_ROWS <= 8
extern "C" int ExpertPreparePairedMaps(const nexrt::dsv4_flash::ExpertArgs *a,
                                       nexrt::dsv4_flash::HummingMaps *maps) {
  using namespace nexrt::dsv4_flash;
  int rc = ExpertPrepareMaps(a, maps);
  if (!rc) rc = EncodeHummingMap(&maps->up.weight, a->w1, CU_TENSOR_MAP_DATA_TYPE_UINT32,
                                 1024, 256 * 256, 4096, 128, 16, CU_TENSOR_MAP_SWIZZLE_NONE);
  if (!rc) rc = EncodeHummingMap(&maps->up.groups, a->g1, CU_TENSOR_MAP_DATA_TYPE_UINT32,
                                 128, 256 * 128, 512, 16, 8, CU_TENSOR_MAP_SWIZZLE_NONE);
  return rc;
}
extern "C" int ExpertLaunchPaired(const nexrt::dsv4_flash::ExpertArgs *args, int blocks,
                                  cudaStream_t stream, const nexrt::dsv4_flash::HummingMaps *maps) {
  return LaunchExpert<true>(args, blocks, stream, maps);
}
#endif
