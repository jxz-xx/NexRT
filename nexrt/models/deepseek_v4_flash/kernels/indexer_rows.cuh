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
#include "wgmma_e4m3.cuh"
// Index score of kRows verify rows (2 or 4) for 64-key tiles: one warpgroup a CTA,
// persistent over the tiles of the visible range (kr_dsv4flash_h100_longctx brief v1,
// decision 2). Included inside nexrt::dsv4_flash after indexer_native.cuh.
//
// Arithmetic per (row, key): exactly IndexScore's. The K128 product of the FP8 key and
// the row's 64 FP8 head queries is accumulated by WGMMA in four k32 steps into zeroed
// FP32 registers (scale-d 1); N = 64 x kRows puts kRows rows' heads side by side, each
// row's 64 columns in the accumulator positions IndexScore's m64n64 tile uses. Then
// DeepGEMM's head order (group 1 first, group 0 contracted into it, groups 2..7),
// (even + odd) x key scale, the two lane butterflies; -inf past the row's visible keys.
// Keys are loaded once for all kRows rows (zero past the last row's visible key); the
// query and the effective weights once a CTA. Grid (tile CTAs, 8 / kRows).
namespace indexer_rows {
constexpr int kTileKeys = 64, kTileBytes = kTileKeys * 128;
// First tile of part q of `parts` over the visible tiles (row 7's keys): the parts of a
// row and the CP ranks' slices both follow it.
__device__ __forceinline__ int PartTile(int q, int parts, int tiles) {
  return q * tiles / parts;
}
template <int kRows, int kStages> constexpr int SmemBytes() {
  return 1024 /*alignment slack*/ + kRows * 64 * 128 + kStages * kTileBytes +
         kStages * kTileKeys * 4 + kRows * 64 * 4;
}
__device__ __forceinline__ uint32_t SmemAddress(const void *p) {
  return uint32_t(__cvta_generic_to_shared(p));
}
// 16 bytes global -> shared, bypassing L1; src_bytes 0 writes zeros.
__device__ __forceinline__ void Copy16(void *dst, const void *src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(SmemAddress(dst)),
               "l"(src), "r"(src_bytes)
               : "memory");
}
__device__ __forceinline__ void Commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int kPending> __device__ __forceinline__ void WaitPending() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kPending) : "memory");
}
} // namespace indexer_rows

// Exact top-512 of long rows by parts (kr_dsv4flash_h100_longctx brief v1, decisions 3, 4).
// Grid (select_parts, 8 rows), 1024 threads. The row's parts are the PartTile ranges of
// P = cp_size x select_parts parts over its visible tiles; this rank's CTA (i, row) takes
// global part q = (cp_rank mod cp_size) x select_parts + i, keys [64 lo_q, 64 hi_q) cut
// at the row's visible keys. It selects the part's exact top 512 with TopKRegister<3>
// (<= 12288 scores, mode 2: ties to the smaller key), orders them by the part's bitmap and
// stages (score, key) in the row's candidate slots [q x 512, q x 512 + 512) (a part of
// <= 512 keys stages them all, then -inf / -1). CP-1: straight to the candidate list.
// CP > 1: as tagged words into every rank's inbox (one multimem store a word), slot
// rank x 8 + i of plane (use & 1). The row's last arriving local CTA (device-scope acq_rel
// counter) gathers the group's P parts (CP > 1: polls its own inbox until every word has
// the use's tag; past the bound the sticky status is set and the row's ids are -1),
// selects the exact top 512 of the P x 512 candidates (TopKRegister<2>): the candidates
// sit in ascending key order and the empty ones hold -inf, below every visible score, so
// the merge's smaller-position tie rule is the smaller-key rule and its set is the row's
// exact top 512. Its selected positions ordered by their bitmap give the keys in
// ascending order. It resets the arrival counter and advances the row's use counter.
namespace indexer_cp {
constexpr int kSlotsPerRank = 8, kSources = 8 * kSlotsPerRank, kTagBits = 14;
constexpr uint64_t kEmptyKey = (1u << 18) - 1;
constexpr long long kSpinBound = 1ll << 22;
__device__ __forceinline__ uint64_t Tag(uint32_t use) {
  return uint64_t(use % ((1u << kTagBits) - 1u)) + 1u;
}
__device__ __forceinline__ uint64_t Word(float score, int key, uint64_t tag) {
  const uint64_t k = key >= 0 ? uint64_t(key) : kEmptyKey;
  return (uint64_t(__float_as_uint(score)) << 32) | (k << kTagBits) | tag;
}
__device__ __forceinline__ size_t Offset(int plane, int source, int row, int slot) {
  return ((size_t(plane) * kSources + source) * 8 + row) * 512 + slot;
}
__device__ __forceinline__ uint64_t LoadWord(const uint64_t *address) {
  uint64_t value;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(address) : "memory");
  return value;
}
__device__ __forceinline__ void StoreAll(uint64_t multicast_address, uint64_t value) {
  asm volatile("multimem.st.relaxed.sys.global.u64 [%0], %1;" ::"l"(multicast_address), "l"(value)
               : "memory");
}
} // namespace indexer_cp

__global__ __launch_bounds__(1024, 1) void SelectParts(AttentionLaunchArgs launch) {
  const Args a = RequestArgs(launch);
  NEXRT_PDL_ENTER();
  constexpr int kMaxParts = 16;
  const int local = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
  const int per_rank = int(gridDim.x), cp = a.cp_size;
  const int parts = cp * per_rank, member = a.cp_rank % cp;
  const int q = member * per_rank + local;
  const int position = int(*a.position);
#if NEXRT_ROWS == 8
  const int visible = (position + RowOffset(a, row) + 1) / 4;
#else
  const int visible = (position + row + 1) / 4;
#endif
  if (visible <= 512) {
    if (local == 0 && t < 512)
      a.selected[row * 512 + t] = t < visible ? t : -1;
    return;
  }
  const int last = (position + ::nexrt::dsv4_flash::kRows) / 4, tiles = (last + 63) / 64;
  const int lo = 64 * indexer_rows::PartTile(q, parts, tiles);
  const int hi = min(64 * indexer_rows::PartTile(q + 1, parts, tiles), visible);
  const int n = max(hi - lo, 0);
  float *cand = a.candidates + row * (kMaxParts * 512);
  int *cand_keys = a.candidate_keys + row * (kMaxParts * 512);
  using Part = sglang::device::topk::TopKRegister<3>;
  using Merge = sglang::device::topk::TopKRegister<2>;
  static_assert(sizeof(typename Part::Smem) == sizeof(typename Merge::Smem));
  __shared__ typename Part::Smem smem;
  __shared__ int32_t selected[2048], ordered[512];
  __shared__ uint32_t bits[384], prefix[384], warp_total[32];
  __shared__ int last_arrival, failed_flag;
  volatile int &failed = failed_flag; // set by any waiting thread, read by all
  const float *scores = a.scores + row * a.score_stride;
  // CP > 1: the row's use (the same on every rank: each rank runs the same uses).
  const uint32_t use = cp > 1 ? a.cp_uses[row] : 0u;
  float my_score = -CUDART_INF_F;
  int my_key = -1;
  if (n > 512) {
    bool fast_part = false;
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8
    if (n <= 4096) {
      sglang::device::topk::TopKProblem fast_prob{scores + lo, ordered, 512, uint32_t(n)};
      fast_part = PacketSelect::Run<false, 128>(fast_prob, ordered, &smem, prefix, false);
      __syncthreads();
    }
#endif
    if (!fast_part) {
      sglang::device::topk::TopKProblem problem{scores + lo, selected, 512, uint32_t(n)};
      Part::forward<false>(problem, &smem);
      __syncthreads();
      if (!OrderByBitmap<1>(selected, ordered, uint32_t(n + 31) / 32, bits, prefix,
                            warp_total)) {
        BitonicAscending(selected);
        if (t < 512)
          ordered[t] = selected[t];
      }
      __syncthreads();
    }
    if (t < 512) {
      my_key = lo + ordered[t];
      my_score = scores[my_key];
    }
  } else if (t < n) {
    my_key = lo + t;
    my_score = scores[my_key];
  }
  if (cp == 1) {
    if (t < 512) {
      cand[q * 512 + t] = my_score;
      cand_keys[q * 512 + t] = my_key;
    }
  } else if (t < 512) {
    using namespace indexer_cp;
    const int source = a.cp_rank * kSlotsPerRank + local;
    StoreAll(a.cp_multicast + 8 * Offset(use & 1, source, row, t),
             Word(my_score, my_key, Tag(use)));
  }
  // Multicast publication and unicast polling alias the same allocation.
  // Order those proxies before the local last-arrival handoff.
  if (cp > 1)
    asm volatile("fence.proxy.alias;" ::: "memory");
  // Arrival (the fused mHC reduce's pattern), detect this rank's last part CTA of the row.
  if (per_rank > 1) {
    __threadfence();
    __syncthreads();
    if (t == 0)
      last_arrival = cuda::atomic_ref<int, cuda::thread_scope_device>(a.select_counters[row])
                         .fetch_add(1, cuda::memory_order_acq_rel) == per_rank - 1;
    __syncthreads();
    if (!last_arrival)
      return;
  }
  if (cp > 1) {
    using namespace indexer_cp;
    // Gather the group's parts in ascending part order: member m's part i is part
    // m x per_rank + i, slot (group first rank + m) x 8 + i.
    if (t == 0)
      failed = *a.cp_status != 0;
    __syncthreads();
    const int first = a.cp_rank - member;
    const uint64_t tag = Tag(use);
    for (int w = t; w < parts * 512; w += 1024) {
      const int qq = w / 512, slot = w % 512;
      const int source = (first + qq / per_rank) * kSlotsPerRank + qq % per_rank;
      const uint64_t *address = a.cp_inbox + Offset(use & 1, source, row, slot);
      uint64_t word = LoadWord(address);
      long long spins = 0;
      while ((word & ((1u << kTagBits) - 1)) != tag && !failed) {
        if (++spins == kSpinBound) {
          atomicCAS(a.cp_status, 0, 1);
          failed = 1;
          break;
        }
        __nanosleep(64);
        word = LoadWord(address);
      }
      const uint64_t key = (word >> kTagBits) & kEmptyKey;
      cand[w] = key == kEmptyKey ? -CUDART_INF_F : __uint_as_float(uint32_t(word >> 32));
      cand_keys[w] = key == kEmptyKey ? -1 : int(key);
    }
    __syncthreads();
    if (failed) {
      if (t < 512)
        a.selected[row * 512 + t] = -1;
      if (t == 0) {
        if (per_rank > 1)
          a.select_counters[row] = 0;
        a.cp_uses[row] = use + 1u;
      }
      return;
    }
  } else {
    __syncthreads();
  }
  bool fast_merge = false;
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8
  if (parts * 512 <= 4096) {
    sglang::device::topk::TopKProblem merge_fast{cand, ordered, 512, uint32_t(parts * 512)};
    fast_merge = PacketSelect::Run<false, 128>(merge_fast, ordered, &smem, prefix, false);
    __syncthreads();
  }
#endif
  if (!fast_merge) {
    sglang::device::topk::TopKProblem merge{cand, selected, 512, uint32_t(parts * 512)};
    Merge::forward<false>(merge, &smem);
    __syncthreads();
    if (!OrderByBitmap<1>(selected, ordered, uint32_t(parts * 512) / 32, bits, prefix,
                          warp_total)) {
      BitonicAscending(selected);
      if (t < 512)
        ordered[t] = selected[t];
    }
    __syncthreads();
  }
  if (t < 512)
    a.selected[row * 512 + t] = cand_keys[ordered[t]];
  if (t == 0) {
    if (per_rank > 1)
      a.select_counters[row] = 0;
    if (cp > 1)
      a.cp_uses[row] = use + 1u;
  }
}

// Two-query score tiles with fewer instructions a tile (ncu at 256K: issue/latency
// bound, ~372 instructions a thread a tile, barrier and scoreboard stalls): the weights in
// registers for the CTA's life, per-thread cp.async addresses computed once, unmasked loads
// and epilogue for tiles below every row's visible keys, the key scales read once a tile,
// and the quad reduction transposed (three shuffles for the four (row, half) sums, each
// lane storing one: the same ((p0 + p1) + (p2 + p3)) as the two butterflies, fadd being
// commutative). Arithmetic per (row, key) unchanged.
template <int kStages>
__global__ __launch_bounds__(128, (::nexrt::dsv4_flash::kRows == 4 ? 2 : 4))
void IndexScoreLean(AttentionLaunchArgs launch) {
  const Args a = RequestArgs(launch);
  using namespace indexer_rows;
  constexpr int kRows = 2, kN = 128, kAcc = 64;
  NEXRT_PDL_ENTER();
  extern __shared__ uint8_t dynamic_smem[];
  uint8_t *query = reinterpret_cast<uint8_t *>(
      (reinterpret_cast<uintptr_t>(dynamic_smem) + 1023) & ~uintptr_t(1023));
  uint8_t *keys = query + kN * 128;
  float *scales = reinterpret_cast<float *>(keys + kStages * kTileBytes);
  float *weights = scales + kStages * kTileKeys;
  const int t = threadIdx.x, lane = t % 32, warp = t / 32, quad = lane % 4;
  const int row0 = blockIdx.y * kRows;
  const int position = int(*a.position);
#if NEXRT_ROWS == 8
  const int off0 = RowOffset(a, row0), off1 = RowOffset(a, row0 + 1);
  const int last = (position + ::nexrt::dsv4_flash::kRows) / 4;
  const int first = (position + min(off0, off1) + 1) / 4;
  const int tiles = (last + kTileKeys - 1) / kTileKeys;
  if (blockIdx.x == 0 && t < kRows)
    a.index_lengths[row0 + t] = (position + (t == 0 ? off0 : off1) + 1) / 4;
#else
  const int last = (position + ::nexrt::dsv4_flash::kRows) / 4, first = (position + 1) / 4; // rows 7 and 0
  const int tiles = (last + kTileKeys - 1) / kTileKeys;
  if (blockIdx.x == 0 && t < kRows)
    a.index_lengths[row0 + t] = (position + row0 + t + 1) / 4;
#endif
  if constexpr (kBypassCompleteCsa) {
    if (position <= kLastCompleteCsaPosition)
      return;
  }
  int tile_lo = 0, tile_hi = tiles;
  if (a.cp_size > 1) {
    const int parts = a.cp_size * a.select_parts;
    const int q0 = (a.cp_rank % a.cp_size) * a.select_parts;
    tile_lo = PartTile(q0, parts, tiles);
    tile_hi = PartTile(q0 + a.select_parts, parts, tiles);
  }
  const int span = tile_hi - tile_lo;
  const int mine = int(blockIdx.x) < span
                       ? (span - int(blockIdx.x) + int(gridDim.x) - 1) / int(gridDim.x)
                       : 0;
  if (mine == 0)
    return;
  for (int v = t; v < kN * 8; v += 128) {
    const int r = v / 8, c = v % 8;
    Copy16(query + (r * 8 + (c ^ (r & 7))) * 16,
           a.iq_payload + (row0 * 64 + r) * 128 + c * 16, 16);
  }
  if (t < kRows * 16)
    Copy16(weights + t * 4, a.index_effective_weights + row0 * 64 + t * 4, 16);
  Commit();
  // This thread's four 16-byte chunks of a key tile: swizzled smem offsets, base global offset.
  uint32_t so[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int v = t + j * 128, r = v / 8, c = v % 8;
    so[j] = uint32_t((r * 8 + (c ^ (r & 7))) * 16);
  }
  const uint32_t go0 = uint32_t(t * 16);
  const int stride = int(gridDim.x);
  auto load_tile = [&](int i) {
    const int tile = tile_lo + int(blockIdx.x) + i * stride, stage = i % kStages;
    uint8_t *k = keys + stage * kTileBytes;
    const uint8_t *src = a.ik_payload + size_t(tile) * kTileBytes + go0;
#if NEXRT_ROWS == 8
    const int j_br = (a.tree_meta && row0 == 6) ? a.tree_meta[3] : -1;
    const bool has_br = j_br >= tile * kTileKeys && j_br < (tile + 1) * kTileKeys;
    if (!has_br && (tile + 1) * kTileKeys <= last) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        Copy16(k + so[j], src + j * 2048, 16);
      if (t < 16)
        Copy16(scales + stage * kTileKeys + t * 4, a.ik_scale + tile * kTileKeys + t * 4, 16);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int key = tile * kTileKeys + t / 8 + j * 16;
        const uint8_t *k_ptr = (has_br && key == j_br) ? (a.br_ik_payload + (t % 8) * 16) : (src + j * 2048);
        Copy16(k + so[j], key < last ? k_ptr : a.ik_payload, key < last ? 16 : 0);
      }
      if (t < 16) {
        const int key = tile * kTileKeys + t * 4, valid = min(max(last - key, 0), 4);
        Copy16(scales + stage * kTileKeys + t * 4, a.ik_scale + (valid ? key : 0), valid * 4);
      }
    }
#else
    if ((tile + 1) * kTileKeys <= last) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        Copy16(k + so[j], src + j * 2048, 16);
      if (t < 16)
        Copy16(scales + stage * kTileKeys + t * 4, a.ik_scale + tile * kTileKeys + t * 4, 16);
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int key = tile * kTileKeys + t / 8 + j * 16;
        Copy16(k + so[j], key < last ? src + j * 2048 : a.ik_payload, key < last ? 16 : 0);
      }
      if (t < 16) {
        const int key = tile * kTileKeys + t * 4, valid = min(max(last - key, 0), 4);
        Copy16(scales + stage * kTileKeys + t * 4, a.ik_scale + (valid ? key : 0), valid * 4);
      }
    }
#endif
  };
#pragma unroll
  for (int i = 0; i < kStages - 1; ++i) {
    if (i < mine)
      load_tile(i);
    Commit();
  }
  // The query and weights (group 0) before the loop: the weights to registers once.
  WaitPending<kStages - 1>();
  __syncthreads();
  float w[kRows][16];
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr)
#pragma unroll
    for (int g = 0; g < 8; ++g)
#pragma unroll
      for (int e = 0; e < 2; ++e)
        w[rr][g * 2 + e] = weights[rr * 64 + g * 8 + quad * 2 + e];
#if NEXRT_ROWS == 8
  const int vis0 = (position + off0 + 1) / 4, vis1 = (position + off1 + 1) / 4;
#else
  const int vis0 = (position + row0 + 1) / 4, vis1 = (position + row0 + 2) / 4;
#endif
  const uint64_t qd = IndexDescriptor(query);
  for (int i = 0; i < mine; ++i) {
    WaitPending<kStages - 2>();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (i + kStages - 1 < mine)
      load_tile(i + kStages - 1);
    Commit();
    const int tile = tile_lo + int(blockIdx.x) + i * stride, stage = i % kStages;
    float acc[kAcc];
#pragma unroll
    for (int j = 0; j < kAcc; ++j)
      acc[j] = 0.f;
    const uint64_t kd = IndexDescriptor(keys + stage * kTileBytes);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; ++k)
      WgmmaM64N128K32E4M3(acc, kd + k * 2, qd + k * 2);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    const int local0 = warp * 16 + lane / 4; // keys local0 and local0 + 8 of the tile
    const float *scale = scales + stage * kTileKeys;
    float s0 = scale[local0], s1 = scale[local0 + 8];
#if NEXRT_ROWS == 8
    if (a.tree_meta && row0 == 6) {
      const int j_br = a.tree_meta[3];
      if (tile * kTileKeys + local0 == j_br)
        s0 = a.br_ik_scale[0];
      if (tile * kTileKeys + local0 + 8 == j_br)
        s1 = a.br_ik_scale[0];
    }
#endif
    const bool full = (tile + 1) * kTileKeys <= first; // every row sees every key
    float p[4]; // (row rr, half h) partials, index rr * 2 + h
#pragma unroll
    for (int rr = 0; rr < kRows; ++rr) {
      float sum[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        sum[j] = fmaxf(acc[rr * 32 + 4 + j], 0.f) * w[rr][2 + (j & 1)];
        sum[j] = fmaf(fmaxf(acc[rr * 32 + j], 0.f), w[rr][j & 1], sum[j]);
#pragma unroll
        for (int g = 2; g < 8; ++g)
          sum[j] = fmaf(fmaxf(acc[rr * 32 + g * 4 + j], 0.f), w[rr][g * 2 + (j & 1)], sum[j]);
      }
      const int visible = rr == 0 ? vis0 : vis1;
      const int idx0 = tile * kTileKeys + local0;
      p[rr * 2] = (sum[0] + sum[1]) * (full || idx0 < visible ? s0 : 0.f);
      p[rr * 2 + 1] = (sum[2] + sum[3]) * (full || idx0 + 8 < visible ? s1 : 0.f);
    }
    // Transposed quad reduction: lane q ends with value q's ((p0 + p1) + (p2 + p3)).
    // Selects, not indexing (no local memory): lo/hi = this lane's pair by bit 1 of q.
    const bool odd = quad & 1, high = quad & 2;
    const float m0 = high ? p[2] : p[0], m1 = high ? p[3] : p[1]; // values q&~1, q|1
    const float n0 = high ? p[0] : p[2], n1 = high ? p[1] : p[3]; // values (q^2)&~1, (q^2)|1
    const float own = odd ? m1 : m0, own2 = odd ? n1 : n0;         // k = q, k = q^2
    // Step 1 (xor 1): send the two values the partner keeps (k = q^1 and q^3).
    const float send_a = odd ? m0 : m1, send_b = odd ? n0 : n1;
    const float got_a = __shfl_xor_sync(0xffffffffu, send_a, 1); // partner's value k = q
    const float got_b = __shfl_xor_sync(0xffffffffu, send_b, 1); // partner's value k = q^2
    const float pair_q = own + got_a, pair_q2 = own2 + got_b;
    // Step 2 (xor 2): send the pair sum of k = q^2, receive the partner's of k = q.
    const float got = __shfl_xor_sync(0xffffffffu, pair_q2, 2);
    const float v = pair_q + got;
    const int rr = quad / 2, h = quad % 2, row = row0 + rr;
    const int idx = tile * kTileKeys + local0 + h * 8;
    const int visible = rr == 0 ? vis0 : vis1;
    if (full || idx < a.score_stride)
      a.scores[row * a.score_stride + idx] = full || idx < visible ? v : -CUDART_INF_F;
  }
}


// Vendored top-k helpers (TopKRadixBase<12>'s protected statics) for the selections below.
namespace indexer_cluster {
using Base = sglang::device::topk::TopKRadixBase<12>;
struct Helper : Base {
  using Base::find_threshold;
  using Base::for_each_input;
  using Base::handle_tie;
  using Base::kBlockSize;
  using Base::kHistSize;
  using Base::kMaxNumTie;
  using Base::kVecSize;
  using vec = Base::vec_t;
};
} // namespace indexer_cluster

// Exact top-512 of a long row (> 8192 keys) from a sampled threshold, one CTA a row
// (kr_dsv4flash_h100_longctx brief v1, decision 3). 4096 samples of the row (one a
// stretch of n / 4096 keys, at a hashed offset in it) give, through the vendored coarse
// histogram, the lower edge t of the bin holding the m-th largest sample, m = 2 x the
// expected samples in the top 512 + 16. One pass over the row collects every key >= t
// (FP32 compare) as candidates. When there are at least 512 candidates, every key of the
// row's exact top 512 is among them (a top-512 key below t would rank under >= 512 keys
// >= t), so the exact selection of the candidates (handle_tie: ordered FP32 key, then the
// smaller index; <= 2048 candidates) is the row's; with fewer than 512 or more than 2048
// candidates the CTA selects the whole row with the streaming path instead (exact). The
// 512 are ordered by their bitmap over the row.
// Selection by a row's visible keys in a graph of any capacity above 8192 rows without
// indexer CP (kr_dsv4flash_h100_longctx c021): the register path up to 8192 keys (Select's
// top-k and top-1's ordering, 256 words), the streaming path up to 16448 (SelectLong's, its
// bitmap over the visible words), the sampled threshold above (SelectSampled's). These are
// the algorithms the matched-capacity graphs run at that position, all exact with the
// same tie rule and order, so a short request in a graph built for 256K selects what and
// as fast as in its own graph. One shared buffer holds the state of the row's path.
namespace select_rows {
using Reg = sglang::device::topk::TopKRegister<2>;
using Stream = sglang::device::topk::TopKStreaming;
using H = indexer_cluster::Helper;
struct RegSmem {
  typename Reg::Smem smem;
  int32_t selected[2048];
  uint32_t bits[256], prefix[256], set_bits;
};
struct StreamSmem {
  typename Stream::Smem smem;
  int32_t selected[2048];
};
struct SampledSmem {
  typename H::Smem smem;
  int32_t sel[512], ordered[512];
  uint32_t warp_total[32], count;
};
constexpr size_t Max(size_t x, size_t y) { return x > y ? x : y; }
constexpr size_t kBytes = Max(sizeof(RegSmem), Max(sizeof(StreamSmem), sizeof(SampledSmem)));

__device__ __forceinline__ void RegisterRow(const Args &a, int row, uint32_t n, RegSmem &s) {
  const int t = threadIdx.x;
  if (t < 256)
    s.bits[t] = 0;
  sglang::device::topk::TopKProblem problem{a.scores + row * a.score_stride, s.selected, 512, n};
  Reg::forward<false>(problem, &s.smem);
  __syncthreads();
  if (t < 512 && uint32_t(s.selected[t]) < 8192u)
    atomicOr(&s.bits[uint32_t(s.selected[t]) >> 5], 1u << (s.selected[t] & 31));
  __syncthreads();
  if (t < 32) {
    uint32_t count[8], sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      count[i] = __popc(s.bits[t * 8 + i]);
      sum += count[i];
    }
    uint32_t inclusive = sum;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const uint32_t below = __shfl_up_sync(0xffffffffu, inclusive, d);
      if (t >= d)
        inclusive += below;
    }
    uint32_t running = inclusive - sum;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s.prefix[t * 8 + i] = running;
      running += count[i];
    }
    if (t == 31)
      s.set_bits = inclusive;
  }
  __syncthreads();
  if (s.set_bits == 512) {
    if (t < 512) {
      const uint32_t v = uint32_t(s.selected[t]), w = v >> 5;
      a.selected[row * 512 + s.prefix[w] + __popc(s.bits[w] & ((1u << (v & 31)) - 1u))] =
          int32_t(v);
    }
    return;
  }
  BitonicAscending(s.selected);
  if (t < 512)
    a.selected[row * 512 + t] = s.selected[t];
}

__device__ __forceinline__ void StreamingRow(const Args &a, int row, uint32_t n, StreamSmem &s) {
  const int t = threadIdx.x;
  sglang::device::topk::TopKProblem problem{a.scores + row * a.score_stride, s.selected, 512, n};
  Stream::forward<false>(problem, &s.smem);
  __syncthreads();
  static_assert(sizeof(s.smem) >= 2 * 2050 * sizeof(uint32_t) + 32 * sizeof(uint32_t));
  uint32_t *bits = reinterpret_cast<uint32_t *>(&s.smem);
  if (OrderByBitmap<3>(s.selected, a.selected + row * 512, (n + 31u) / 32u, bits, bits + 2050,
                       bits + 2 * 2050))
    return;
  BitonicAscending(s.selected);
  if (t < 512)
    a.selected[row * 512 + t] = s.selected[t];
}

__device__ __forceinline__ void SampledRow(const Args &a, int row, uint32_t n, SampledSmem &s) {
  namespace topk = sglang::device::topk;
  const int t = threadIdx.x;
  const float *in = a.scores + row * a.score_stride;
  const uint32_t stretch = n / 4096;
  const uint32_t m = min(4096u, 2u * ((512u * 4096u + n - 1) / n) + 16u);
  for (int i = t; i < int(H::kHistSize); i += 1024)
    s.smem.histogram[i] = 0;
  if (t == 0)
    s.count = 0;
  __syncthreads();
  const bool sampled = stretch >= 1;
  if (sampled) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t j = uint32_t(t + 1024 * k);
      const uint32_t hash = (j * 2654435761u) ^ (j >> 7) * 40503u;
      const uint32_t idx = uint32_t((uint64_t(j) * n) / 4096u) + hash % stretch;
      atomicAdd(&s.smem.histogram[topk::extract_coarse_bin<12>(in[idx])], 1u);
    }
  }
  __syncthreads();
  if (sampled)
    H::find_threshold(m, 4096u, &s.smem, [&](uint32_t bin) {
      s.smem.v_lo = topk::coarse_bin_bounds<12>(bin).x;
    });
  __syncthreads();
  const float v_lo = s.smem.v_lo;
  if (sampled)
    H::for_each_input(in, n, [&](float val, uint32_t idx) {
      if (val >= v_lo) {
        const uint32_t slot = atomicAdd(&s.count, 1u);
        if (slot < H::kMaxNumTie)
          s.smem.tie_values[slot] = topk::TieValue{val, idx};
      }
    });
  __syncthreads();
  const uint32_t candidates = s.count;
  topk::TopKProblem problem{in, s.sel, 512, n};
  if (sampled && candidates >= 512 && candidates <= H::kMaxNumTie)
    H::handle_tie(s.smem.tie_values, problem, 0, candidates, 512, &s.smem.tie_handle);
  else
    topk::TopKStreaming::forward<false>(problem, &s.smem);
  __syncthreads();
  static_assert(sizeof(s.smem) >= 2 * 2050 * sizeof(uint32_t));
  uint32_t *bits = reinterpret_cast<uint32_t *>(&s.smem);
  if (!OrderByBitmap<3>(s.sel, s.ordered, (n + 31) / 32, bits, bits + 2050, s.warp_total)) {
    BitonicAscending(s.sel);
    if (t < 512)
      s.ordered[t] = s.sel[t];
  }
  __syncthreads();
  if (t < 512)
    a.selected[row * 512 + t] = s.ordered[t];
}
} // namespace select_rows

__global__ __launch_bounds__(1024, 1) void SelectRows(AttentionLaunchArgs launch) {
  const Args a = RequestArgs(launch);
  NEXRT_PDL_ENTER();
  const int row = blockIdx.x, t = threadIdx.x;
#if NEXRT_ROWS == 8
  const uint32_t n = uint32_t(int(*a.position) + RowOffset(a, row) + 1) / 4;
#else
  const uint32_t n = uint32_t(int(*a.position) + row + 1) / 4;
#endif
  if (n <= 512) {
    if (t < 512)
      a.selected[row * 512 + t] = t < int(n) ? t : -1;
    return;
  }
  __shared__ __align__(128) unsigned char raw[select_rows::kBytes];
  if (n <= 8192)
    select_rows::RegisterRow(a, row, n, *reinterpret_cast<select_rows::RegSmem *>(raw));
  else if (n <= 16448)
    select_rows::StreamingRow(a, row, n, *reinterpret_cast<select_rows::StreamSmem *>(raw));
  else
    select_rows::SampledRow(a, row, n, *reinterpret_cast<select_rows::SampledSmem *>(raw));
}
