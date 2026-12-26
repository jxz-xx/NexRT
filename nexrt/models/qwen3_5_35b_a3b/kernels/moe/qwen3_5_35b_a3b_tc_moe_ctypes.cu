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

// The MoE of a decode step of bM rows (bs requests x M tokens each -- plain decode, an MTP or a DFlash
// verify unit: the MoE does not tell them apart; bM = 1..4, 8, 16 or 32, never above kTcMaxBm = 32:
// small batches, low latency) on one rank of TP = 2, 4 or 8, assembled from the template components
// in tc/ (tc_shape, tc_route, tc_l1, tc_l2, tc_wire: the arithmetic, the same at every bM; tc_bulk:
// bulk copies and BulkRing).
//
// The schedules by bM regime (measured, NOTES.md; TcParams below is the only per-scenario code):
//   bM 1       TcRouter, TcL1SmemItem, TcL2 with every tile in shared memory (register staging does
//              not share the SMs with the 1-row graph's neighbours)
//   bM 2..3    TcRouter, TcL1Item, TcL2 with a register ring (few tiles)
//   bM 4..8    TcRouter, TcL1Tma, TcL2Row (a TMA ring keeps items in flight per SM)
//   bM 16..32  TcRouterRg, TcL1Lm, TcL2Row with h in shared memory while it fits (the TMA ring would
//              leave the L1 cache no room for xn)
// The sweet point per TP (MoeFacts below: where SGLang's MoE overtakes this one) is recorded, not
// enforced.
//
//   TcRouter     a warp per (router row, row of the step): xn = bf16(x rms (1 + w)) (the WarpRow
//                split, the row in registers), logit = bf16(router row . xn) for the E routed rows
//                and the shared-expert gate row; logits [bM][kLogitStride], xn [bM][H] (the L1's
//                input). TP-free (the router is replicated).
//   TcRouterRg   the router for 16 / 32 rows: a CTA per (8 router rows, 8 rows of the step), each
//                warp one row's rms and xn, then every warp's router row with the CTA's 8 xn rows.
//   TcL1SmemItem L1 at bM = 1, a CTA per L1SmemItem (bulk copies into shared memory).
//   TcL1Item     L1 at bM = 2 / 3, a CTA per L1Item: grid (kGroups, 1 + bM K), y = 0 the shared
//                expert, then row m's experts that no earlier row chose (row m's want-th: y = 1 + K m +
//                want); every CTA ranks the bM rows itself (TopKWarp), the shared expert's weights
//                load before the PDL wait.
//   TcL1Tma      L1 at bM = 4 / 8: a CTA per SM builds the RoutePlan once and streams its items (c,
//                c + G, ...: the shared expert's, then U's) through a BulkRing (a producer warp);
//                each warp copies its L1Item row to registers and frees the slot, then dots it with
//                the rows of the item's row mask.
//   TcL1Lm       L1 at bM = 16 / 32: persistent register items (two buffers) over row masks, xn in
//                shared memory or (32 rows) from global.
//   TcL2         L2 at bM = 1 (every tile in shared memory) and bM = 2 / 3 (an S-tile register ring per
//                lane), a CTA per 16 down rows: the RoutePlan in the PDL prologue (the logits are two
//                launches back), L2Tile accumulate in tile order, then the LlWire reduce over the TP
//                ranks and the residual add.
//   TcL2Row      L2 at bM >= 4: the same CTA, plan and tile order, the tiles through a BulkRing (a
//                producer warp); 8 warps in a grid of row groups x down-row groups, each warp
//                reading a tile only for its rows that routed it: (bM / 8) x 9 (tile, row) pairs per
//                warp at bM >= 8 whatever |U| is.
//
// Per row the arithmetic is the 1-row MoE's at every bM (router, L1: bitwise; L2: bitwise for a row
// whose experts no earlier row chose); the per-scenario choices (the schedules, the staging) are
// TcParams below.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY tc
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "../common/pdl.cuh"
#include "../common/sgl_step.cuh"
#include "tc/tc_l1.cuh"
#include "tc/tc_l2.cuh"
#include "tc/tc_route.cuh"
#include "tc/tc_shape.cuh"
#include "tc/tc_wire.cuh"

namespace nexrt::sm90::moe_tc {
// The sweet point of this assembly per TP (MoeFacts; informational, the query function below reports
// it): bM where SGLang's MoE layer / ours = 1, log-interpolated between the measured bM 4 / 8 / 16 /
// 32. Ours: moe_chain_bench.py (the MoE-only chain: router + L1 + L2 + LL reduce, cold L2, TP-rank
// max) at NexRT ccbd293, recorded routes (bs4 x w windows of real generations, rf1_routing.pt) and
// uniform-random routes; SGLang: its decode graph under nsys (the MoE window incl. its all-reduce,
// rank max, bs=4 configuration). H100 SXM, 2026-10-25. Below it this MoE wins by 1.3-2.9x, above
// it SGLang's grouped GEMM wins.
template <>
struct MoeFacts<Qwen35A3bMoe<2>> {
    static constexpr bool kMeasured = true;
    static constexpr float kSweetBmRecorded = 12.6f;  // R 1.59 / 1.35 / 0.85 / 0.68 at bM 4..32
    static constexpr float kSweetBmUniform = 9.4f;    // R 1.54 / 1.12 / 0.70 / 0.56
};
template <>
struct MoeFacts<Qwen35A3bMoe<4>> {
    static constexpr bool kMeasured = true;
    static constexpr float kSweetBmRecorded = 19.0f;  // R 1.91 / 1.68 / 1.07 / 0.83
    static constexpr float kSweetBmUniform = 14.4f;   // R 1.89 / 1.51 / 0.93 / 0.73
};
template <>
struct MoeFacts<Qwen35A3bMoe<8>> {
    static constexpr bool kMeasured = true;
    static constexpr float kSweetBmRecorded = 24.1f;  // R 2.42 / 1.93 / 1.20 / 0.88
    static constexpr float kSweetBmUniform = 19.3f;   // R 2.43 / 1.81 / 1.08 / 0.81
};
}  // namespace nexrt::sm90::moe_tc

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
using namespace nexrt::sm90::moe_tc;

constexpr int kTcMaxBm = 32;  // the only hard limit: small batches, low latency

// Per-scenario parameters (the L1 / L2 schedule and staging; the chain numbers are moe_chain_bench's
// MoE-only graph, cold, per layer, TP = 2 / 4 / 8, against 1980272's table).
//   kL1Smem        the L1 at bM = 1: shared-memory items (L1SmemItem, a CTA per item). bs = 1, TP = 2:
//                  the register forms were +131..+171 us per step (two waves of 576 items, or one of
//                  288 at 80 registers, or persistent) -- 64 registers per thread do not share the SMs
//                  with the 128-register router and o_proj around the L1; the release 1-row L1 stages
//                  in shared memory.
//   kL1Rows        weight rows per warp of a register item (R) at bM = 2 / 3 (a CTA per item); R = 2
//                  (one wave at bM = 1) spills.
//   kL1Tma         the L1 at bM = 4 / 8: the TMA ring (TcL1TmaKernel, kL1TmaSlots 32 KB items; bM 8 -12 /
//                  -19 / -13 %, bM 4 -3..-5 % against the 1980272 persistent register L1, bs = 4's -127 us
//                  per step against the per-item form carried over).
//   kL1Lm          the L1 at bM = 16 / 32: persistent register items over row masks (TcL1LmKernel,
//                  kL1PerSm CTAs per SM, xn from global at kL1XnGlobal); the TMA ring there +0..+10 %.
//   kRouterRg      the router at bM = 16 / 32: a CTA per 8 router rows x 8 rows (bM CTAs per router row
//                  below).
//   kL2Smem        the L2 at bM = 1: every tile bulk-copied into shared memory in the prologue (9 tiles:
//                  72 KB at TP = 2). bs = 1: the register ring's L2 was +45 us per step against the
//                  release 1-row L2 (bulk copies, 34 registers), whose next kernel, a 140 KB ring
//                  projection, co-resides.
//   kL2Stages      the register ring at bM = 2 / 3: tiles per lane, 64 KB of weights in flight per CTA (8
//                  KB tiles at TP = 2: 8 stages; bs = 4: 6 / 10 / 12 were +87 / +25 / +42 us), at most the
//                  tiles.
//   kL2Row         the L2 at bM >= 4: the row-owner TMA ring (TcL2RowKernel, kL2Slots tiles; bM 4 -0.8 /
//                  -9.6 / -13 %, bM 8 -4 / -17 / -25 %, bM 32 -40 / -38 / -48 % against the TMA ring that
//                  walks every row per warp; at bM 2 / 3, TP 4 / 8 the register ring is 7..24 % faster).
//                  h stays in shared memory while h and at least 4 tiles fit 200 KB (TP 2 bM 16, TP 4 bM 32:
//                  -24 / -34 % against h from global), the ring taking the rest up to 64 KB.
template <int TP, int bM>
struct TcParams {
    static constexpr bool kL1Smem = bM == 1;
    static constexpr int kL1Rows = 1;
    static constexpr bool kL1Tma = bM >= 4 && bM <= 8;
    static constexpr int kL1TmaSlots = 4;
    static constexpr bool kL1Lm = bM >= 16;
    static constexpr int kL1PerSm = 2;
    static constexpr bool kL1XnGlobal = bM * Qwen35A3bMoe<TP>::kDim * 2 > 65536;
    static constexpr bool kRouterRg = bM >= 16;
    static constexpr bool kL2Smem = bM == 1;
    static constexpr bool kL2Row = bM >= 4;
    static constexpr int kTileBytes = L2Tile<Qwen35A3bMoe<TP>, bM>::kTileBytes;
    static constexpr int kL2HBytes = L2Tile<Qwen35A3bMoe<TP>, bM>::kHFloats * 4;
    static constexpr bool kL2HGlobal = kL2HBytes + 4 * kTileBytes > 200 * 1024;
    static constexpr int kL2RingBytes =
        kL2HGlobal || 200 * 1024 - kL2HBytes > 65536 ? 65536 : 200 * 1024 - kL2HBytes;
    static constexpr int kL2Slots = kL2RingBytes / kTileBytes;
    static constexpr int kL2Budget = 65536 / kTileBytes;
    static constexpr int kL2MaxTiles = bM * Qwen35A3bMoe<TP>::kTopK + 1;
    static constexpr int kL2Stages = kL2MaxTiles < kL2Budget ? kL2MaxTiles : kL2Budget;
};

// ---------------------------------------------------------------- router
template <class Sh>
struct RouterGeom {
    static constexpr int kWarpRows = 8;  // router rows per CTA
    static constexpr int kCtas = (Sh::kGateRows + kWarpRows - 1) / kWarpRows;
};

// Grid (kCtas, bM); warp w of CTA (b, n) owns router row 8 b + w of row n.
template <class Sh>
__global__ __launch_bounds__(256) void TcRouterKernel(
    const bf16* x, const bf16* __restrict__ norm_w, const bf16* __restrict__ gate_w,
    const bf16* __restrict__ shared_gate_w, bf16* __restrict__ logits, bf16* __restrict__ xn_out,
    float eps, const char* __restrict__ pf_base, long long pf_bytes) {
    constexpr int H = Sh::kDim, C = Sh::kChunks;
    __shared__ __align__(16) float g_s[H];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n = blockIdx.y;
    const int row = blockIdx.x * RouterGeom<Sh>::kWarpRows + warp;
    const bool live = row < Sh::kGateRows;
    const bool write_xn = blockIdx.x == 0 && warp == 0;
    const bf16* wrow = row < Sh::kExperts ? gate_w + static_cast<size_t>(row) * H : shared_gate_w;
    uint4 w[C];
#pragma unroll
    for (int j = 0; j < C; ++j) {
        w[j] = live ? *reinterpret_cast<const uint4*>(wrow + j * 256 + lane * 8)
                    : make_uint4(0, 0, 0, 0);
    }
    for (int i = threadIdx.x; i < H / 8; i += 256) {
        float nw[8];
        bf16x8_to_f32(reinterpret_cast<const uint4*>(norm_w)[i], nw);
#pragma unroll
        for (int e = 0; e < 8; ++e) g_s[i * 8 + e] = 1.0f + nw[e];
    }
    __syncthreads();
    NEXRT_PDL_WAIT_AFTER(w[0].x ^ w[C - 1].w);
    NEXRT_PDL_TRIGGER();
    float xf[C][8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < C; ++j) {
        bf16x8_to_f32(*reinterpret_cast<const uint4*>(x + n * H + j * 256 + lane * 8), xf[j]);
#pragma unroll
        for (int e = 0; e < 8; ++e) ss = fmaf(xf[j][e], xf[j][e], ss);
    }
    const float rms = rsqrtf(warp_sum_xor(ss) * (1.0f / H) + eps);
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < C; ++j) {
        float xn[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            xn[e] =
                __bfloat162float(__float2bfloat16(xf[j][e] * rms * g_s[j * 256 + lane * 8 + e]));
        }
        if (write_xn) {
            __align__(16) bf16 o[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e] = __float2bfloat16(xn[e]);
            *reinterpret_cast<uint4*>(xn_out + n * H + j * 256 + lane * 8) =
                *reinterpret_cast<const uint4*>(o);
        }
        acc += dot8(xn, w[j]);
    }
    acc = warp_sum_xor(acc);
    if (live && lane == 0) logits[n * Sh::kLogitStride + row] = __float2bfloat16(acc);
    if (pf_bytes > 0 && n == 0) {  // L2-warm the shared expert's gate|up rows (fire-and-forget)
        const long long lines = pf_bytes >> 7;
        const long long gtid = static_cast<long long>(blockIdx.x) * 256 + threadIdx.x;
        constexpr long long kStride = static_cast<long long>(RouterGeom<Sh>::kCtas) * 256;
        for (long long line = gtid; line < lines; line += kStride) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(pf_base + (line << 7)));
        }
    }
}

// ---------------------------------------------------------------- L1
// The R3 record of the step's rows: row n's K ids at routed[(base + n) * n_stride], base = the step
// record's emitted count (the 1-row burst; rows of a done step are skipped) or 0 (no record).
struct R3Sink {
    int* routed;
    int n_stride;
    const int* step;
    int rows;
};

template <class Sh, int bM>
__device__ __forceinline__ void r3_write(const R3Sink& sink, const int (&ranked)[bM][Sh::kTopK]) {
    const int t = threadIdx.x;
    if (sink.routed == nullptr) return;
    int base = 0;
    if (sink.step != nullptr) {  // the step record (an earlier launch's sampler wrote it)
        base = sink.step[kStepEmitted];
        if (sink.step[kStepDone] || base < 0) return;
    }
    for (int i = t; i < bM * Sh::kTopK; i += 256) {
        const int n = i / Sh::kTopK, k = i % Sh::kTopK;
        if (sink.step == nullptr || base + n < sink.rows)
            sink.routed[static_cast<long long>(base + n) * sink.n_stride + k] = ranked[n][k];
    }
}

// xn of the step's rows (the router's, the immediate predecessor) into shared memory: coherent loads
// after the wait.
template <class Sh, int bM>
__device__ __forceinline__ void l1_stage_xn(const bf16* xn, bf16 (*xn_s)[Sh::kDim]) {
    constexpr int kVec = bM * Sh::kDim / 8;
    for (int i = threadIdx.x; i < kVec; i += 256)
        reinterpret_cast<uint4*>(&xn_s[0][0])[i] = reinterpret_cast<const uint4*>(xn)[i];
}

// A CTA per item. The warps that rank a row load its logits themselves and rank at once, while the
// other warps stage xn: the expert's weight loads wait for one logit round trip only.
template <class Sh, int bM, int R>
__global__ __launch_bounds__(256, R == 1 ? 4 : 3) void TcL1ItemKernel(
    const bf16* logits, const bf16* xn, const bf16* __restrict__ w13,
    const bf16* __restrict__ shared_w13, float* __restrict__ h, R3Sink sink) {
    using It = L1Item<Sh, bM, R>;
    constexpr int K = Sh::kTopK;
    constexpr int kRankWarps = bM < 8 ? bM : 8;
    __shared__ __align__(16) bf16 xn_s[bM][Sh::kDim];
    __shared__ __align__(16) bf16 lg_s[bM * Sh::kLogitStride];
    __shared__ int ranked_s[bM][K];
    __shared__ float part_s[8 * R][bM];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int v = blockIdx.y, x = blockIdx.x;
    const bool r3 = x == 0 && v == 1;
    typename It::Weights w;
    unsigned dep = 0u;
    if (v == 0) {  // the shared expert's rows: weights only, before the wait
        It::load(shared_w13, x, warp, lane, w);
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int s = 0; s < Sh::kChunks; ++s) dep ^= w[r][s].x ^ w[r][s].w;
    }
    NEXRT_PDL_WAIT_AFTER(dep);
    NEXRT_PDL_TRIGGER();
    // The logits and xn: the router's (the immediate predecessor), coherent loads after the wait.
    for (int n = warp; n < bM; n += 8) {
        constexpr int kVec = Sh::kLogitStride / 8;
        for (int i = lane; i < kVec; i += 32)
            reinterpret_cast<uint4*>(lg_s + n * Sh::kLogitStride)[i] =
                reinterpret_cast<const uint4*>(logits + n * Sh::kLogitStride)[i];
        __syncwarp();
        const int id = TopKWarp<Sh::kExperts, K>(lg_s + n * Sh::kLogitStride, lane);
        if (lane < K) ranked_s[n][lane] = id;
    }
    {
        constexpr int kVec = bM * Sh::kDim / 8;
        constexpr int kStagers = bM < 8 ? 256 - 32 * kRankWarps : 256;
        const int s0 = bM < 8 ? t - 32 * kRankWarps : t;
        if (s0 >= 0) {
            for (int i = s0; i < kVec; i += kStagers)
                reinterpret_cast<uint4*>(&xn_s[0][0])[i] = reinterpret_cast<const uint4*>(xn)[i];
        }
    }
    __syncthreads();
    // This CTA's expert and the slot it fills in each row (-1: not served).
    int slot[bM];
#pragma unroll
    for (int n = 0; n < bM; ++n) slot[n] = v == 0 ? K : -1;
    if (v != 0) {
        const int first = (v - 1) / K, want = (v - 1) % K;  // uniform across the CTA
        const int k = first == 0 ? want : new_slot<bM, K>(ranked_s, first, want);
        if (k < 0) return;  // row `first` has fewer new experts than this CTA's index
        const int e = ranked_s[first][k];
#pragma unroll
        for (int n = 0; n < bM; ++n)
#pragma unroll
            for (int q = 0; q < K; ++q) slot[n] = n >= first && ranked_s[n][q] == e ? q : slot[n];
        It::load(w13 + static_cast<size_t>(e) * 2 * Sh::kInter * Sh::kDim, x, warp, lane, w);
    }
    if (r3) r3_write<Sh, bM>(sink, ranked_s);
    It::run(
        w, xn_s, [&](int n) { return slot[n]; },
        [&](int n) {
            return v == 0 ? shared_gate(lg_s[n * Sh::kLogitStride + Sh::kExperts]) : 1.0f;
        },
        x, part_s, h);
}

// A CTA per L1SmemItem (8 h rows x one expert, bulk-copied): the item kernel's mapping and ranking;
// thread 0 issues the shared expert's copies before the PDL wait, a routed expert's as soon as the
// ranking warps are done (straight from the router's logits; xn stages meanwhile).
template <class Sh, int bM>
__global__ __launch_bounds__(256) void TcL1SmemItemKernel(const bf16* logits, const bf16* xn,
                                                          const bf16* __restrict__ w13,
                                                          const bf16* __restrict__ shared_w13,
                                                          float* __restrict__ h, R3Sink sink) {
    using It = L1SmemItem<Sh, bM>;
    constexpr int K = Sh::kTopK;
    constexpr int kRankWarps = bM < 8 ? bM : 8;
    extern __shared__ __align__(128) unsigned char l1_smem[];
    bf16* gate_s = reinterpret_cast<bf16*>(l1_smem);
    bf16* up_s = reinterpret_cast<bf16*>(l1_smem + It::kTileBytes);
    __shared__ __align__(16) bf16 xn_s[bM][Sh::kDim];
    __shared__ bf16 sg_s[bM];  // the shared-expert gate logits
    __shared__ int ranked_s[bM][K];
    __shared__ __align__(8) uint64_t bar[2];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int v = blockIdx.y, x = blockIdx.x;
    if (t == 0) {
        bulk_bar_init(&bar[0]);
        bulk_bar_init(&bar[1]);
        if (v == 0) It::issue(shared_w13, x, gate_s, up_s, bar);  // weights only, before the wait
    }
    NEXRT_PDL_WAIT();
    NEXRT_PDL_TRIGGER();
    // The CTA's expert: (row first, its want-th expert that no earlier row chose); -1: none.
    auto expert = [&](int& k) {
        const int first = (v - 1) / K, want = (v - 1) % K;
        k = first == 0 ? want : new_slot<bM, K>(ranked_s, first, want);
        return k < 0 ? -1 : ranked_s[first][k];
    };
    if (warp < kRankWarps) {  // the router's logits (the immediate predecessor): coherent loads
        for (int n = warp; n < bM; n += 8) {
            const int id = TopKWarp<Sh::kExperts, K>(logits + n * Sh::kLogitStride, lane);
            if (lane < K) ranked_s[n][lane] = id;
        }
        if constexpr (kRankWarps > 1) {
            asm volatile("bar.sync 1, %0;" ::"r"(32 * kRankWarps) : "memory");
        } else {
            __syncwarp();
        }
        if (t == 0 && v != 0) {
            int k;
            const int e = expert(k);
            if (e >= 0)
                It::issue(w13 + static_cast<size_t>(e) * 2 * Sh::kInter * Sh::kDim, x, gate_s, up_s,
                          bar);
        }
    } else {
        constexpr int kVec = bM * Sh::kDim / 8;
        constexpr int kStagers = 256 - 32 * kRankWarps;
        const int s0 = t - 32 * kRankWarps;
        if (s0 < bM) sg_s[s0] = logits[s0 * Sh::kLogitStride + Sh::kExperts];
        for (int i = s0; i < kVec; i += kStagers)
            reinterpret_cast<uint4*>(&xn_s[0][0])[i] = reinterpret_cast<const uint4*>(xn)[i];
    }
    if constexpr (kRankWarps == 8) {  // no spare warp: everyone stages after the ranking
        constexpr int kVec = bM * Sh::kDim / 8;
        if (t < bM) sg_s[t] = logits[t * Sh::kLogitStride + Sh::kExperts];
        for (int i = t; i < kVec; i += 256)
            reinterpret_cast<uint4*>(&xn_s[0][0])[i] = reinterpret_cast<const uint4*>(xn)[i];
    }
    __syncthreads();
    int slot[bM];
#pragma unroll
    for (int n = 0; n < bM; ++n) slot[n] = v == 0 ? K : -1;
    if (v != 0) {
        int k;
        const int e = expert(k);  // uniform across the CTA
        if (e < 0) return;        // row `first` has fewer new experts than this CTA's index
        const int first = (v - 1) / K;
#pragma unroll
        for (int n = 0; n < bM; ++n)
#pragma unroll
            for (int q = 0; q < K; ++q) slot[n] = n >= first && ranked_s[n][q] == e ? q : slot[n];
    }
    if (x == 0 && v == 1) r3_write<Sh, bM>(sink, ranked_s);
    It::run(
        gate_s, up_s, bar, xn_s, [&](int n) { return slot[n]; },
        [&](int n) { return v == 0 ? shared_gate(sg_s[n]) : 1.0f; }, x, h);
}

// The L1 for many rows (bM up to 32): persistent CTAs (PerSm per SM) build the plan once with
// build_plan_fast and walk items c, c + G, ... with two register buffers (the next item's weights load
// during the current item's dots); an item's dots run over the rows in its expert's row mask (all rows
// for the shared expert); xn from shared memory, or straight from the router's output (kXnGlobal: bM
// rows of xn do not fit beside the L1 cache's share). Per row the dots and h of L1Item.
template <class Sh, int bM, int PerSm, bool kXnGlobal>
__global__ __launch_bounds__(256, PerSm) void TcL1LmKernel(const bf16* logits, const bf16* xn,
                                                           const bf16* __restrict__ w13,
                                                           const bf16* __restrict__ shared_w13,
                                                           float* __restrict__ h, R3Sink sink) {
    using It = L1Item<Sh, bM, 1>;
    constexpr int K = Sh::kTopK, kGroups = It::kGroups;
    extern __shared__ __align__(128) unsigned char l1lm_smem[];
    bf16* xn_s = reinterpret_cast<bf16*>(l1lm_smem);  // !kXnGlobal: [bM][H]
    __shared__ bf16 sg_s[bM];                         // the shared-expert gate logits
    __shared__ RoutePlan<Sh, bM, true> plan;
    __shared__ int scratch[2 * Sh::kExperts];
    __shared__ float part_s[8][bM];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int G = gridDim.x, c = blockIdx.x;
    constexpr unsigned kAll = bM == 32 ? ~0u : (1u << bM) - 1u;
    auto load = [&](int it, typename It::Weights& w) {
        const int y = it / kGroups;
        const bf16* w13e =
            y == 0 ? shared_w13
                   : w13 + static_cast<size_t>(plan.uni[y - 1]) * 2 * Sh::kInter * Sh::kDim;
        It::load(w13e, it % kGroups, warp, lane, w);
    };
    auto xs = [&](int n) { return kXnGlobal ? xn + n * Sh::kDim : xn_s + n * Sh::kDim; };
    auto item = [&](int it, const typename It::Weights& w) {
        const int y = it / kGroups;
        l1_item_rows<Sh, bM>(
            w, xs, y == 0 ? kAll : plan.rowmask[y - 1],
            [&](int n) { return y == 0 ? K : static_cast<int>(plan.slot_of[y - 1][n]); },
            [&](int n) { return y == 0 ? shared_gate(sg_s[n]) : 1.0f; }, it % kGroups, part_s, h);
    };

    typename It::Weights wa, wb;
    unsigned dep = 0u;
    const bool pre = c < kGroups;  // a shared-expert first item: its weights before the wait
    if (pre) {
        load(c, wa);
#pragma unroll
        for (int s = 0; s < Sh::kChunks; ++s) dep ^= wa[0][s].x ^ wa[0][s].w;
    }
    NEXRT_PDL_WAIT_AFTER(dep);
    NEXRT_PDL_TRIGGER();
    // The plan straight from the router's logits (the immediate predecessor: coherent loads).
    if (t >= 224 && t - 224 < bM)
        sg_s[t - 224] = logits[(t - 224) * Sh::kLogitStride + Sh::kExperts];
    build_plan_fast<Sh, bM, 256, true>(logits, plan, scratch);  // its barriers publish sg_s too
    if (c == 0) r3_write<Sh, bM>(sink, plan.ranked);
    const int total = kGroups * (1 + plan.nu);
    if (!pre && c < total) load(c, wa);
    if constexpr (!kXnGlobal) {
        l1_stage_xn<Sh, bM>(xn, reinterpret_cast<bf16(*)[Sh::kDim]>(xn_s));  // behind the loads
    }
    __syncthreads();
    for (int it = c; it < total; it += 2 * G) {  // uniform per CTA
        const int it1 = it + G;
        if (it1 < total) load(it1, wb);
        item(it, wa);
        if (it + 2 * G < total) load(it + 2 * G, wa);
        if (it1 < total) item(it1, wb);
    }
}

// The router for many rows: a CTA per (8 router rows, 8 rows of the step), grid (kCtas, ceil(bM / 8)):
// warp w computes the rms and xn of row 8 c + w once (the WarpRow split), every warp dots its router
// row with the CTA's 8 xn rows. Per row the router's rms, xn and logits.
template <class Sh>
__global__ __launch_bounds__(256) void TcRouterRgKernel(
    const bf16* x, const bf16* __restrict__ norm_w, const bf16* __restrict__ gate_w,
    const bf16* __restrict__ shared_gate_w, bf16* __restrict__ logits, bf16* __restrict__ xn_out,
    float eps, const char* __restrict__ pf_base, long long pf_bytes, int bm) {
    constexpr int H = Sh::kDim, C = Sh::kChunks;
    __shared__ __align__(16) float g_s[H];
    __shared__ __align__(16) bf16 xn_s[8][H];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = blockIdx.x * RouterGeom<Sh>::kWarpRows + warp;
    const bool live = row < Sh::kGateRows;
    const int n0 = blockIdx.y * 8;
    const bf16* wrow = row < Sh::kExperts ? gate_w + static_cast<size_t>(row) * H : shared_gate_w;
    uint4 w[C];
#pragma unroll
    for (int j = 0; j < C; ++j) {
        w[j] = live ? *reinterpret_cast<const uint4*>(wrow + j * 256 + lane * 8)
                    : make_uint4(0, 0, 0, 0);
    }
    for (int i = threadIdx.x; i < H / 8; i += 256) {
        float nw[8];
        bf16x8_to_f32(reinterpret_cast<const uint4*>(norm_w)[i], nw);
#pragma unroll
        for (int e = 0; e < 8; ++e) g_s[i * 8 + e] = 1.0f + nw[e];
    }
    __syncthreads();
    NEXRT_PDL_WAIT_AFTER(w[0].x ^ w[C - 1].w);
    NEXRT_PDL_TRIGGER();
    const int n = n0 + warp;
    if (n < bm) {  // warp w: row n's rms and xn
        float xf[C][8];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < C; ++j) {
            bf16x8_to_f32(*reinterpret_cast<const uint4*>(x + n * H + j * 256 + lane * 8), xf[j]);
#pragma unroll
            for (int e = 0; e < 8; ++e) ss = fmaf(xf[j][e], xf[j][e], ss);
        }
        const float rms = rsqrtf(warp_sum_xor(ss) * (1.0f / H) + eps);
#pragma unroll
        for (int j = 0; j < C; ++j) {
            __align__(16) bf16 o[8];
#pragma unroll
            for (int e = 0; e < 8; ++e)
                o[e] = __float2bfloat16(xf[j][e] * rms * g_s[j * 256 + lane * 8 + e]);
            *reinterpret_cast<uint4*>(&xn_s[warp][j * 256 + lane * 8]) =
                *reinterpret_cast<const uint4*>(o);
            if (blockIdx.x == 0)
                *reinterpret_cast<uint4*>(xn_out + n * H + j * 256 + lane * 8) =
                    *reinterpret_cast<const uint4*>(o);
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int j = 0; j < 8 && n0 + j < bm; ++j) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < C; ++s) {
            float xnf[8];
            bf16x8_to_f32(*reinterpret_cast<const uint4*>(&xn_s[j][s * 256 + lane * 8]), xnf);
            acc += dot8(xnf, w[s]);
        }
        acc = warp_sum_xor(acc);
        if (live && lane == 0) logits[(n0 + j) * Sh::kLogitStride + row] = __float2bfloat16(acc);
    }
    if (pf_bytes > 0 && blockIdx.y == 0) {  // L2-warm the shared expert's gate|up rows
        const long long lines = pf_bytes >> 7;
        const long long gtid = static_cast<long long>(blockIdx.x) * 256 + threadIdx.x;
        constexpr long long kStride = static_cast<long long>(RouterGeom<Sh>::kCtas) * 256;
        for (long long line = gtid; line < lines; line += kStride)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(pf_base + (line << 7)));
    }
}

// ---------------------------------------------------------------- L2
// kSmem: every tile bulk-copied into shared memory in the prologue (S unused), else an S-tile
// register ring per lane.
template <class Sh, int bM, int S, bool kSmem>
__global__ __launch_bounds__(256, 1) void TcL2Kernel(
    const bf16* __restrict__ logits, const float* h, const bf16* __restrict__ w2,
    const bf16* __restrict__ shared_w2, const unsigned long long* __restrict__ ll_inbox,
    int* __restrict__ status, unsigned* __restrict__ it_ctr, int rank, int num_ranks,
    bf16* __restrict__ x_resid) {
    using Tile = L2Tile<Sh, bM>;
    using Wire = LlWire<Sh::kRanks, bM, Tile::kRows, Tile::kCtas>;
    constexpr int kRows = Tile::kRows;
    constexpr int kMaxTiles = bM * Sh::kTopK + 1;
    extern __shared__ __align__(128) unsigned char l2_smem[];
    float* h_s = reinterpret_cast<float*>(l2_smem);  // [n][slot][kInter]
    bf16* tiles_s =
        reinterpret_cast<bf16*>(l2_smem + Tile::kHFloats * 4);  // kSmem: [tile][16][kInter]
    __shared__ __align__(8) uint64_t bar;
    __shared__ RoutePlan<Sh, bM> plan;
    __shared__ int flags[Sh::kExperts];
    __shared__ float y_s[kRows][bM];
    __shared__ float res_s[kRows][bM];
    __shared__ uint32_t cta_epoch;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r0 = blockIdx.x * kRows;

    // PDL prologue: the plan from the router's logits (two launches back), then the first tiles.
    build_plan<Sh, bM>(logits, plan, flags);
    const int nu = plan.nu;
    const int ntiles = nu + 1;  // tile nu = the shared expert
    auto load = [&](int i, typename Tile::Lane& u) {
        const bf16* w2e =
            i < nu ? w2 + static_cast<size_t>(plan.uni[i]) * Sh::kDim * Sh::kInter : shared_w2;
        Tile::load(w2e, r0, warp, lane, u);
    };
    typename Tile::Lane ring[kSmem ? 1 : S];
    unsigned dep = 0u;
    if constexpr (kSmem) {
        if (warp == 0) {  // lane i < ntiles: tile i, one copy of 16 kInter contiguous bf16
            if (lane == 0) {
                bulk_bar_init(&bar);
                bulk_bar_expect(&bar, ntiles * Tile::kTileBytes);
            }
            __syncwarp();
            if (lane < ntiles) {
                const bf16* w2e =
                    lane < nu ? w2 + static_cast<size_t>(plan.uni[lane]) * Sh::kDim * Sh::kInter
                              : shared_w2;
                bulk_g2s(tiles_s + lane * (Tile::kTileBytes / 2),
                         w2e + static_cast<size_t>(r0) * Sh::kInter, Tile::kTileBytes, &bar);
            }
        }
        dep = static_cast<unsigned>(nu);
    } else {
#pragma unroll
        for (int s = 0; s < S; ++s)
            if (s < ntiles) load(s, ring[s]);
        dep = reinterpret_cast<const unsigned&>(ring[0].u[0]) ^
              reinterpret_cast<const unsigned&>(ring[0].u[Tile::kWords - 1]);
    }
    for (int i = t; i < kRows * bM; i += 256)  // the tail's residuals (three launches back)
        res_s[i / bM][i % bM] = __bfloat162float(x_resid[(i % bM) * Sh::kDim + r0 + i / bM]);
    const unsigned long long peer_box = ll_inbox[t % Sh::kRanks];
    const unsigned long long own_box = ll_inbox[rank];
    NEXRT_PDL_WAIT_AFTER(dep);
    if (kSmem || ntiles <= S) NEXRT_PDL_TRIGGER();  // no refill
    if (t == 0) cta_epoch = it_ctr[blockIdx.x];
    {  // h (the L1, the immediate predecessor): a chunk's loads all issue before its stores
        constexpr int kVec = Tile::kHFloats / 4;
        constexpr int kIters = (kVec + 255) / 256;
        constexpr int kChunk = kIters < 4 ? kIters : 4;
#pragma unroll
        for (int c0 = 0; c0 < kIters; c0 += kChunk) {
            float4 v[kChunk];
#pragma unroll
            for (int j = 0; j < kChunk; ++j) {
                const int i = t + (c0 + j) * 256;
                if (c0 + j < kIters && i < kVec) v[j] = reinterpret_cast<const float4*>(h)[i];
            }
#pragma unroll
            for (int j = 0; j < kChunk; ++j) {
                const int i = t + (c0 + j) * 256;
                if (c0 + j < kIters && i < kVec) reinterpret_cast<float4*>(h_s)[i] = v[j];
            }
        }
    }
    __syncthreads();
    float acc[bM][2];
#pragma unroll
    for (int n = 0; n < bM; ++n) acc[n][0] = acc[n][1] = 0.0f;
    if constexpr (kSmem) {
        bulk_bar_wait(&bar, 0);
        for (int i = 0; i < ntiles; ++i) {
            typename Tile::Lane u;
            Tile::load_smem(tiles_s + i * (Tile::kTileBytes / 2), warp, lane, u);
            float wa[2][Tile::kVpl];
            Tile::widen(u, wa);
            Tile::accumulate(plan, h_s, i, lane, wa, acc);
        }
    }
    for (int i0 = 0; !kSmem && i0 < ntiles; i0 += S) {
#pragma unroll
        for (int s = 0; s < S; ++s) {  // tile i0 + s sits in stage s
            const int i = i0 + s;
            if (i >= ntiles) break;  // uniform per CTA
            float wa[2][Tile::kVpl];
            Tile::widen(ring[s], wa);
            if (i + S < ntiles) load(i + S, ring[s]);  // S >= 1 here
            if (i + S == ntiles - 1) {  // the last refill is issued (uniform per CTA)
                __syncthreads();
                NEXRT_PDL_TRIGGER();
            }
            Tile::accumulate(plan, h_s, i, lane, wa, acc);
        }
    }
#pragma unroll
    for (int n = 0; n < bM; ++n)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const float v = warp_sum_xor(acc[n][half]);
            if (lane == 0) y_s[2 * warp + half][n] = v;
        }
    __syncthreads();
    Wire::template reduce<Sh::kDim>(y_s, res_s, cta_epoch, r0, rank, num_ranks, peer_box, own_box,
                                    status, x_resid);
    if (t == 0) it_ctr[blockIdx.x] = cta_epoch + 1u;
}

// ---------------------------------------------------------------- L2, row owners
// The L2 with the CTA's outputs split by rows of the step: 8 consumer warps in a grid of kWn row
// groups x kWd down-row groups -- warp (gn, gd) owns rows gn + kWn q (q < kNq) and down rows
// kDd gd .. kDd gd + kDd - 1 -- plus a producer warp. Tiles stream through the TMA ring of St slots
// (each with a full and an empty barrier: the producer refills a slot once every consumer warp has
// arrived on it); a consumer reads a tile's words only for its rows that routed the tile's expert, so
// each warp does (bM / kWn) x 9 (tile, row) pairs whatever |U| is. Per (down row, row, lane) the same
// columns, expressions and tile order as L2Tile: the same sums as the register ring. At bM = 1 the
// grid is L2Tile's split (8 warps x 2 down rows).
template <int bM>
struct L2RowGrid {
    static constexpr int kWn = bM >= 8 ? 8 : bM >= 4 ? 4 : bM >= 2 ? 2 : 1;  // row groups
    static constexpr int kWd = 8 / kWn;                                      // down-row groups
    static constexpr int kNq = (bM + kWn - 1) / kWn;                         // rows per warp
    static constexpr int kDd = 16 / kWd;                                     // down rows per warp
};

template <class Sh, int bM, int St, bool kHGlobal>
__global__ __launch_bounds__(288, 1) void TcL2RowKernel(
    const bf16* __restrict__ logits, const float* h, const bf16* __restrict__ w2,
    const bf16* __restrict__ shared_w2, const unsigned long long* __restrict__ ll_inbox,
    int* __restrict__ status, unsigned* __restrict__ it_ctr, int rank, int num_ranks,
    bf16* __restrict__ x_resid) {
    using Tile = L2Tile<Sh, bM>;  // its per-row words, widen, load_h and dot
    using G = L2RowGrid<bM>;
    constexpr int kW = 8, kT = 32 * (kW + 1), kRows = 16, kVpl = Tile::kVpl;
    using Wire = LlWire<Sh::kRanks, bM, kRows, Tile::kCtas>;
    constexpr int kTileElems = Tile::kTileBytes / 2;
    extern __shared__ __align__(128) unsigned char l2_smem[];
    bf16* ring_s = reinterpret_cast<bf16*>(l2_smem);                         // [St][16][kInter]
    float* h_s = reinterpret_cast<float*>(l2_smem + St * Tile::kTileBytes);  // !kHGlobal
    __shared__ __align__(8) uint64_t full[St];
    __shared__ __align__(8) uint64_t empty[St];
    BulkRing<St> ring{full, empty};
    __shared__ RoutePlan<Sh, bM> plan;
    __shared__ int plan_scratch[(bM >= 16 ? 2 : 1) * Sh::kExperts];
    __shared__ float y_s[kRows][bM];
    __shared__ float res_s[kRows][bM];
    __shared__ uint32_t cta_epoch;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r0 = blockIdx.x * kRows;

    // PDL prologue: the plan from the router's logits (two launches back), the first St tiles.
    if constexpr (bM >= 16) {
        build_plan_fast<Sh, bM, kT, false>(logits, plan, plan_scratch);
    } else {
        build_plan<Sh, bM, false, kT>(logits, plan, plan_scratch);
    }
    const int nu = plan.nu;
    const int ntiles = nu + 1;  // tile nu = the shared expert
    auto src = [&](int i) {
        const bf16* w2e =
            i < nu ? w2 + static_cast<size_t>(plan.uni[i]) * Sh::kDim * Sh::kInter : shared_w2;
        return w2e + static_cast<size_t>(r0) * Sh::kInter;
    };
    ring.init(t, kT, kW);
    __syncthreads();
    if (warp == kW) {
        for (int i = lane; i < St && i < ntiles; i += 32) {
            bulk_bar_expect(&ring.full[i], Tile::kTileBytes);
            bulk_g2s(ring_s + i * kTileElems, src(i), Tile::kTileBytes, &ring.full[i]);
        }
    }
    for (int i = t; i < kRows * bM; i += kT)  // the tail's residuals (three launches back)
        res_s[i / bM][i % bM] = __bfloat162float(x_resid[(i % bM) * Sh::kDim + r0 + i / bM]);
    const unsigned long long peer_box = ll_inbox[t % Sh::kRanks];
    const unsigned long long own_box = ll_inbox[rank];
    NEXRT_PDL_WAIT_AFTER(static_cast<unsigned>(nu));
    NEXRT_PDL_TRIGGER();
    if (t == 0) cta_epoch = it_ctr[blockIdx.x];
    if constexpr (!kHGlobal) {  // h (the L1, the immediate predecessor): a chunk's loads first
        constexpr int kVec = Tile::kHFloats / 4;
        constexpr int kIters = (kVec + kT - 1) / kT;
        constexpr int kChunk = kIters < 4 ? kIters : 4;
#pragma unroll
        for (int c0 = 0; c0 < kIters; c0 += kChunk) {
            float4 v[kChunk];
#pragma unroll
            for (int j = 0; j < kChunk; ++j) {
                const int i = t + (c0 + j) * kT;
                if (c0 + j < kIters && i < kVec) v[j] = reinterpret_cast<const float4*>(h)[i];
            }
#pragma unroll
            for (int j = 0; j < kChunk; ++j) {
                const int i = t + (c0 + j) * kT;
                if (c0 + j < kIters && i < kVec) reinterpret_cast<float4*>(h_s)[i] = v[j];
            }
        }
    }
    __syncthreads();
    const float* hp = kHGlobal ? h : h_s;
    if (warp == kW) {  // the producer: slot i % St again once its round's consumers arrived
        if (lane == 0) {
            for (int i = St; i < ntiles; ++i) {
                const int sl = i % St;
                ring.acquire(sl, i);
                bulk_bar_expect(&ring.full[sl], Tile::kTileBytes);
                bulk_g2s(ring_s + sl * kTileElems, src(i), Tile::kTileBytes, &ring.full[sl]);
            }
        }
    } else {
        const int gn = warp % G::kWn, gd = warp / G::kWn;
        float acc[G::kNq][G::kDd];
#pragma unroll
        for (int q = 0; q < G::kNq; ++q)
#pragma unroll
            for (int j = 0; j < G::kDd; ++j) acc[q][j] = 0.0f;
#pragma unroll 1
        for (int i = 0; i < ntiles; ++i) {
            const int sl = i % St;
            ring.wait(sl, i);
            const bf16* tile = ring_s + sl * kTileElems;
            const bool shared_tile = i == nu;
#pragma unroll
            for (int q = 0; q < G::kNq; ++q) {
                const int n = gn + G::kWn * q;
                if (n >= bM) continue;  // uniform across the warp
                const int k = shared_tile ? Sh::kTopK : plan.slot_of[i][n];
                if (k < 0) continue;  // uniform across the warp
                const float w = shared_tile ? 1.0f : plan.tw[n][k];
                float hv[kVpl];
                Tile::load_h(hp + (n * Sh::kSlots + k) * Sh::kInter, lane, hv);
#pragma unroll
                for (int j = 0; j < G::kDd; ++j) {
                    typename Tile::Word u[Tile::kWordsPerRow];
                    Tile::load_row_smem(tile, G::kDd * gd + j, lane, u);
                    float wv[kVpl];
                    Tile::widen_row(u, wv);
                    acc[q][j] = fmaf(w, Tile::dot(hv, wv), acc[q][j]);
                }
            }
            ring.release(sl, lane);  // this warp is done with the slot
        }
#pragma unroll
        for (int q = 0; q < G::kNq; ++q) {
            const int n = gn + G::kWn * q;
#pragma unroll
            for (int j = 0; j < G::kDd; ++j) {
                const float v = warp_sum_xor(acc[q][j]);
                if (lane == 0 && n < bM) y_s[G::kDd * gd + j][n] = v;
            }
        }
    }
    __syncthreads();
    if (warp < kW) {
        Wire::template reduce2<Sh::kDim, 32 * kW>(y_s, res_s, cta_epoch, r0, rank, num_ranks,
                                                  peer_box, own_box, status, x_resid, blockIdx.x);
    }
    if (t == 0) it_ctr[blockIdx.x] = cta_epoch + 1u;
}

// ---------------------------------------------------------------- L1, TMA ring
// The persistent L1 fed by a TMA ring: a CTA per SM, 8 consumer warps and a producer warp. The CTA's
// items (4 h rows of one expert: 4 gate rows | 4 up rows, two 16 KB bulk copies) stream through St
// shared-memory slots (full / empty barriers per slot); each warp copies its L1Item weight row from
// the slot into registers and releases the slot at once, then dots it with the rows of the item's
// row mask (xn in shared memory). The same items, order, dots and h expression as TcL1LmKernel
// (L1Item's): h bitwise the 1-row L1's. Consumers sync on a named barrier so the producer never holds
// them. 4-8 rows: 1980272's persistent L1 kept one 32 KB item in flight per CTA (registers); the ring
// keeps St - 1 per SM (chain, TP 2 / 4 / 8: bM 8 -12 / -19 / -13 %, bM 4 -3..-5 %; at bM 16 / 32 its
// ring and xn no longer leave the L1 cache room and TcL1LmKernel is as fast or faster).
template <class Sh, int bM, int St>
__global__ __launch_bounds__(288, 1) void TcL1TmaKernel(const bf16* logits, const bf16* xn,
                                                        const bf16* __restrict__ w13,
                                                        const bf16* __restrict__ shared_w13,
                                                        float* __restrict__ h, R3Sink sink) {
    using It = L1Item<Sh, bM, 1>;
    using Row = WarpRow<Sh::kDim>;
    constexpr int K = Sh::kTopK, kGroups = It::kGroups, kW = 8, kT = 32 * (kW + 1);
    constexpr uint32_t kHalf = It::kRows * Sh::kDim * 2;  // 4 weight rows
    constexpr uint32_t kItemBytes = 2 * kHalf;
    constexpr unsigned kAll = bM == 32 ? ~0u : (1u << bM) - 1u;
    extern __shared__ __align__(128) unsigned char l1t_smem[];
    bf16* ring_s = reinterpret_cast<bf16*>(l1t_smem);                  // [St][gate 4 | up 4][H]
    bf16* xn_s = reinterpret_cast<bf16*>(l1t_smem + St * kItemBytes);  // [bM][H]
    __shared__ __align__(8) uint64_t full[St];
    __shared__ __align__(8) uint64_t empty[St];
    BulkRing<St> ring{full, empty};
    __shared__ bf16 sg_s[bM];  // the shared-expert gate logits
    __shared__ RoutePlan<Sh, bM, true> plan;
    __shared__ int scratch[2 * Sh::kExperts];
    __shared__ float part_s[8][bM];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int G = gridDim.x, c = blockIdx.x;
    auto issue = [&](int j) {  // the CTA's item j (slot j % St): item c + j G
        const int it = c + j * G, y = it / kGroups, x = it % kGroups, sl = j % St;
        const bf16* w13e =
            y == 0 ? shared_w13
                   : w13 + static_cast<size_t>(plan.uni[y - 1]) * 2 * Sh::kInter * Sh::kDim;
        const bf16* g = w13e + static_cast<size_t>(x * It::kRows) * Sh::kDim;
        bf16* dst = ring_s + sl * (kItemBytes / 2);
        bulk_bar_expect(&ring.full[sl], kItemBytes);
        bulk_g2s(dst, g, kHalf, &ring.full[sl]);
        bulk_g2s(dst + kHalf / 2, g + static_cast<size_t>(Sh::kInter) * Sh::kDim, kHalf,
                 &ring.full[sl]);
    };
    auto consumer_sync = [] { asm volatile("bar.sync 1, 256;" ::: "memory"); };

    ring.init(t, kT, kW);
    __syncthreads();
    // PDL prologue: a shared-expert first item (c < kGroups <= G) needs no plan: issued before the wait
    const int pre = c < kGroups ? 1 : 0;
    if (warp == kW && lane == 0 && pre) issue(0);
    NEXRT_PDL_WAIT();
    NEXRT_PDL_TRIGGER();
    // The plan straight from the router's logits (the immediate predecessor: coherent loads).
    if (t >= 224 && t - 224 < bM)
        sg_s[t - 224] = logits[(t - 224) * Sh::kLogitStride + Sh::kExperts];
    if constexpr (bM >= 16) {
        build_plan_fast<Sh, bM, kT, true>(logits, plan, scratch);  // its barriers publish sg_s too
    } else {
        build_plan<Sh, bM, true, kT>(logits, plan, scratch);
    }
    if (c == 0) r3_write<Sh, bM>(sink, plan.ranked);
    const int total = kGroups * (1 + plan.nu);
    const int mine = c < total ? (total - c + G - 1) / G : 0;  // the CTA's items
    if (warp == kW) {                                          // the producer
        if (lane == 0) {
            for (int j = pre; j < mine; ++j) {
                if (j >= St) ring.acquire(j % St, j);
                issue(j);
            }
        }
        return;  // no CTA-wide barrier follows
    }
    {  // xn, behind the first weight copies
        constexpr int kVec = bM * Sh::kDim / 8;
        for (int i = t; i < kVec; i += 256)
            reinterpret_cast<uint4*>(xn_s)[i] = reinterpret_cast<const uint4*>(xn)[i];
        consumer_sync();
    }
    auto xs = [&](int n) { return xn_s + n * Sh::kDim; };
    const int q = warp;  // L1Item's split: gate (q even) or up (q odd) row of h row q >> 1
    const int srow = (q & 1) * It::kRows + (q >> 1);
#pragma unroll 1
    for (int j = 0; j < mine; ++j) {
        const int it = c + j * G, y = it / kGroups, x = it % kGroups, sl = j % St;
        ring.wait(sl, j);
        typename It::Weights w;
        Row::load(ring_s + sl * (kItemBytes / 2) + srow * Sh::kDim, lane, w[0]);
        ring.release(sl, lane);  // the row is in registers
        const unsigned mask = y == 0 ? kAll : plan.rowmask[y - 1];
#pragma unroll 1
        for (unsigned m = mask; m != 0u; m &= m - 1u) {
            const int n = __ffs(m) - 1;
            const float d = warp_sum_xor(Row::dot(xs(n), w[0], lane));
            if (lane == 0) part_s[warp][n] = d;
        }
        consumer_sync();
        for (int i = t; i < It::kRows * bM; i += 256) {  // (h row hr, row n)
            const int hr = i / bM, n = i % bM;
            if ((mask >> n) & 1u) {
                const int slot = y == 0 ? K : static_cast<int>(plan.slot_of[y - 1][n]);
                const float sc = y == 0 ? shared_gate(sg_s[n]) : 1.0f;
                h[(n * Sh::kSlots + slot) * Sh::kInter + x * It::kRows + hr] =
                    silu(part_s[2 * hr][n]) * part_s[2 * hr + 1][n] * sc;
            }
        }
        consumer_sync();  // part_s is read before the next item writes it
    }
}

// ---------------------------------------------------------------- launchers
template <int TP, int bM>
cudaError_t launch_l1(const void* logits, const void* xn, const void* w13, const void* shared_w13,
                      void* h, R3Sink sink, bool pdl, cudaStream_t stream) {
    using Sh = Qwen35A3bMoe<TP>;
    using P = TcParams<TP, bM>;
    const auto* lg = static_cast<const bf16*>(logits);
    const auto* xr = static_cast<const bf16*>(xn);
    const auto* w = static_cast<const bf16*>(w13);
    const auto* sw = static_cast<const bf16*>(shared_w13);
    auto* hp = static_cast<float*>(h);
    if constexpr (P::kL1Tma) {
        constexpr int St = P::kL1TmaSlots;
        constexpr int kBytes = St * 2 * L1Item<Sh, bM, 1>::kRows * Sh::kDim * 2 + bM * Sh::kDim * 2;
        static_assert(kBytes <= 200 * 1024, "the ring and xn in shared memory");
        auto kernel = TcL1TmaKernel<Sh, bM, St>;
        static int ctas = 0;
        if (ctas == 0) {
            int device = 0, sms = 0;
            cudaError_t e = cudaGetDevice(&device);
            if (e == cudaSuccess)
                e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
            if (e == cudaSuccess)
                e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         kBytes);
            if (e != cudaSuccess) return e;
            ctas = sms;
        }
        return NexrtLaunchKernel(pdl, dim3(ctas), dim3(288), kBytes, stream, kernel, lg, xr, w, sw,
                                 hp, sink);
    } else if constexpr (P::kL1Lm) {
        constexpr int kBytes = P::kL1XnGlobal ? 0 : bM * Sh::kDim * 2;
        auto kernel = TcL1LmKernel<Sh, bM, P::kL1PerSm, P::kL1XnGlobal>;
        static int ctas = 0;
        if (ctas == 0) {
            int device = 0, sms = 0;
            cudaError_t e = cudaGetDevice(&device);
            if (e == cudaSuccess)
                e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
            if (e == cudaSuccess && kBytes > 48 * 1024)
                e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         kBytes);
            if (e != cudaSuccess) return e;
            ctas = P::kL1PerSm * sms;
        }
        return NexrtLaunchKernel(pdl, dim3(ctas), dim3(256), kBytes, stream, kernel, lg, xr, w, sw,
                                 hp, sink);
    } else if constexpr (P::kL1Smem) {
        using It = L1SmemItem<Sh, bM>;
        auto kernel = TcL1SmemItemKernel<Sh, bM>;
        static bool init = false;
        if (!init) {
            const cudaError_t e = cudaFuncSetAttribute(
                kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, It::kSmem);
            if (e != cudaSuccess) return e;
            init = true;
        }
        return NexrtLaunchKernel(pdl, dim3(It::kGroups, 1 + bM * Sh::kTopK), dim3(256), It::kSmem,
                                 stream, kernel, lg, xr, w, sw, hp, sink);
    } else {
        constexpr int R = P::kL1Rows;
        return NexrtLaunchKernel(pdl, dim3(L1Item<Sh, bM, R>::kGroups, 1 + bM * Sh::kTopK),
                                 dim3(256), 0, stream, TcL1ItemKernel<Sh, bM, R>, lg, xr, w, sw, hp,
                                 sink);
    }
}

template <int TP, int bM>
cudaError_t launch_l2(const void* logits, const void* h, const void* w2, const void* shared_w2,
                      const void* ll_inbox, int* status, unsigned* it_ctr, int rank, int num_ranks,
                      void* x_resid, bool pdl, cudaStream_t stream) {
    using Sh = Qwen35A3bMoe<TP>;
    using P = TcParams<TP, bM>;
    using Tile = L2Tile<Sh, bM>;
    if constexpr (P::kL2Row && !P::kL2Smem) {
        constexpr int St = P::kL2Slots;
        constexpr int kBytes = St * Tile::kTileBytes + (P::kL2HGlobal ? 0 : Tile::kHFloats * 4);
        auto kernel = TcL2RowKernel<Sh, bM, St, P::kL2HGlobal>;
        static bool init = false;
        if (!init) {
            cudaError_t e =
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes);
            if (e == cudaSuccess) {
                e = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared);
            }
            if (e != cudaSuccess) return e;
            init = true;
        }
        return NexrtLaunchKernel(pdl, dim3(Tile::kCtas), dim3(288), kBytes, stream, kernel,
                                 static_cast<const bf16*>(logits), static_cast<const float*>(h),
                                 static_cast<const bf16*>(w2), static_cast<const bf16*>(shared_w2),
                                 static_cast<const unsigned long long*>(ll_inbox), status, it_ctr,
                                 rank, num_ranks, static_cast<bf16*>(x_resid));
    } else {
        constexpr int S = P::kL2Stages;
        constexpr int kSmem =
            Tile::kHFloats * 4 + (P::kL2Smem ? (bM * Sh::kTopK + 1) * Tile::kTileBytes : 0);
        auto kernel = TcL2Kernel<Sh, bM, S, P::kL2Smem>;
        static bool init = false;
        if (!init) {
            cudaError_t e =
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
            if (e == cudaSuccess) {  // max shared: co-resident with the next ring projection
                e = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared);
            }
            if (e != cudaSuccess) return e;
            init = true;
        }
        return NexrtLaunchKernel(pdl, dim3(Tile::kCtas), dim3(256), kSmem, stream, kernel,
                                 static_cast<const bf16*>(logits), static_cast<const float*>(h),
                                 static_cast<const bf16*>(w2), static_cast<const bf16*>(shared_w2),
                                 static_cast<const unsigned long long*>(ll_inbox), status, it_ctr,
                                 rank, num_ranks, static_cast<bf16*>(x_resid));
    }
}

template <int TP, int bM>
long long inbox_bytes() {
    using Tile = L2Tile<Qwen35A3bMoe<TP>, bM>;
    return static_cast<long long>(LlWire<TP, bM, Tile::kRows, Tile::kCtas>::kInboxBytes);
}

// f(std::integral_constant<int, TP>, std::integral_constant<int, bM>) for a runtime (tp, bm).
template <class F>
cudaError_t dispatch(int tp, int bm, F&& f) {
    auto per_m = [&](auto tpc) -> cudaError_t {
        switch (bm) {
            case 1:
                return f(tpc, std::integral_constant<int, 1>{});
            case 2:
                return f(tpc, std::integral_constant<int, 2>{});
            case 3:
                return f(tpc, std::integral_constant<int, 3>{});
            case 4:
                return f(tpc, std::integral_constant<int, 4>{});
            case 8:
                return f(tpc, std::integral_constant<int, 8>{});
            case 16:
                return f(tpc, std::integral_constant<int, 16>{});
            case 32:
                return f(tpc, std::integral_constant<int, 32>{});
            default:
                return cudaErrorInvalidValue;
        }
    };
    switch (tp) {
        case 2:
            return per_m(std::integral_constant<int, 2>{});
        case 4:
            return per_m(std::integral_constant<int, 4>{});
        case 8:
            return per_m(std::integral_constant<int, 8>{});
        default:
            return cudaErrorInvalidValue;
    }
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

extern "C" {

// bm rows (1..32). x bf16 [bm][2048]; norm_w bf16 [2048] (post_attention_layernorm); gate_w bf16 [256][2048];
// shared_gate_w bf16 [1][2048]; logits bf16 [bm][264]; xn_out bf16 [bm][2048]. pf_base / pf_bytes:
// weights to L2-warm (the shared expert's gate|up rows) or null.
int Qwen35A3bTcRouterLaunch(int bm, const void* x, const void* norm_w, const void* gate_w,
                            const void* shared_gate_w, void* logits, void* xn_out, float eps,
                            const void* pf_base, long long pf_bytes, int pdl, void* stream) {
    using Sh = Qwen35A3bMoe<2>;  // the router is TP-free
    if (bm < 1 || bm > kTcMaxBm) return static_cast<int>(cudaErrorInvalidValue);
    if (TcParams<2, 16>::kRouterRg && bm >= 16) {
        return static_cast<int>(NexrtLaunchKernel(
            pdl != 0, dim3(RouterGeom<Sh>::kCtas, (bm + 7) / 8), dim3(256), 0,
            static_cast<cudaStream_t>(stream), TcRouterRgKernel<Sh>, static_cast<const bf16*>(x),
            static_cast<const bf16*>(norm_w), static_cast<const bf16*>(gate_w),
            static_cast<const bf16*>(shared_gate_w), static_cast<bf16*>(logits),
            static_cast<bf16*>(xn_out), eps, static_cast<const char*>(pf_base), pf_bytes, bm));
    }
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(RouterGeom<Sh>::kCtas, bm), dim3(256), 0, static_cast<cudaStream_t>(stream),
        TcRouterKernel<Sh>, static_cast<const bf16*>(x), static_cast<const bf16*>(norm_w),
        static_cast<const bf16*>(gate_w), static_cast<const bf16*>(shared_gate_w),
        static_cast<bf16*>(logits), static_cast<bf16*>(xn_out), eps,
        static_cast<const char*>(pf_base), pf_bytes));
}

// TP rank's L1. logits bf16 [bm][264]; xn bf16 [bm][2048]; w13 bf16 [256][2 I][2048] and shared_w13
// bf16 [2 I][2048] (gate rows, then up rows; I = 512 / tp); h fp32 [bm][9][I]. R3: row n's 8 ids at
// routed[(base + n) * routed_n_stride] (routed null: none), base = step[kStepEmitted] with step a
// step record (rows >= routed_rows and done steps skipped) or 0 with step null.
int Qwen35A3bTcMoeL1Launch(int bm, int tp, const void* logits, const void* xn, const void* w13,
                           const void* shared_w13, void* h, void* routed, int routed_n_stride,
                           const void* step, int routed_rows, int pdl, void* stream) {
    const R3Sink sink{static_cast<int*>(routed), routed_n_stride, static_cast<const int*>(step),
                      routed_rows};
    return static_cast<int>(dispatch(tp, bm, [&](auto tpc, auto mc) {
        return launch_l1<decltype(tpc)::value, decltype(mc)::value>(
            logits, xn, w13, shared_w13, h, sink, pdl != 0, static_cast<cudaStream_t>(stream));
    }));
}

// TP rank's L2 + LL reduce + residual add. logits bf16 [bm][264]; h fp32 [bm][9][I]; w2 bf16
// [256][2048][I]; shared_w2 bf16 [2048][I]; ll_inbox int64 [tp] (Qwen35A3bTcMoeInboxBytes per
// rank); status int32; it_ctr uint32 [128] (zeroed once); x_resid bf16 [bm][2048] += out.
int Qwen35A3bTcMoeL2Launch(int bm, int tp, const void* logits, const void* h, const void* w2,
                           const void* shared_w2, const void* ll_inbox, int* status,
                           unsigned* it_ctr, int rank, int num_ranks, void* x_resid, int pdl,
                           void* stream) {
    if (num_ranks < 1 || num_ranks > tp || rank < 0 || rank >= num_ranks)
        return static_cast<int>(cudaErrorInvalidValue);
    return static_cast<int>(dispatch(tp, bm, [&](auto tpc, auto mc) {
        return launch_l2<decltype(tpc)::value, decltype(mc)::value>(
            logits, h, w2, shared_w2, ll_inbox, status, it_ctr, rank, num_ranks, x_resid, pdl != 0,
            static_cast<cudaStream_t>(stream));
    }));
}

long long Qwen35A3bTcMoeInboxBytes(int bm, int tp) {
    long long bytes = -1;
    dispatch(tp, bm, [&](auto tpc, auto mc) {
        bytes = inbox_bytes<decltype(tpc)::value, decltype(mc)::value>();
        return cudaSuccess;
    });
    return bytes;
}

// The L1 schedule and grid and the L2 staging of a scenario (for reports): [L1 schedule (0 register
// item, 2 shared-memory item, 3 many-row persistent, 4 TMA-ring persistent), L1 CTAs (0: persistent),
// L2 staging (0: shared memory, S: an S-stage register ring, -S: the S-slot row-owner TMA ring)].
int Qwen35A3bTcMoeParams(int bm, int tp, int* out) {
    return static_cast<int>(dispatch(tp, bm, [&](auto tpc, auto mc) {
        using P = TcParams<decltype(tpc)::value, decltype(mc)::value>;
        using Sh = Qwen35A3bMoe<decltype(tpc)::value>;
        constexpr int kBm = decltype(mc)::value;
        out[0] = P::kL1Tma ? 4 : P::kL1Lm ? 3 : P::kL1Smem ? 2 : 0;
        out[1] = P::kL1Tma || P::kL1Lm ? 0
                 : P::kL1Smem          ? L1SmemItem<Sh, kBm>::kGroups * (1 + kBm * 8)
                                       : L1Item<Sh, kBm, P::kL1Rows>::kGroups * (1 + kBm * 8);
        out[2] = P::kL2Smem ? 0 : P::kL2Row ? -P::kL2Slots : P::kL2Stages;
        return cudaSuccess;
    }));
}

// The sweet point of this MoE at tp (MoeFacts): the largest bM at which it beats SGLang's MoE layer,
// on recorded (uniform_routes = 0) or uniform-random routing; 0 for a TP without a measurement.
float Qwen35A3bTcMoeSweetPoint(int tp, int uniform_routes) {
    auto pick = [&](auto f) {
        return uniform_routes ? decltype(f)::kSweetBmUniform : decltype(f)::kSweetBmRecorded;
    };
    switch (tp) {
        case 2:
            return pick(MoeFacts<Qwen35A3bMoe<2>>{});
        case 4:
            return pick(MoeFacts<Qwen35A3bMoe<4>>{});
        case 8:
            return pick(MoeFacts<Qwen35A3bMoe<8>>{});
    }
    return 0.0f;
}

const char* Qwen35A3bTcMoeErrorString(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}

}  // extern "C"
