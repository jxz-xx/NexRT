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

// MoE of the bs=3 step on SGLang's tensors (rows n = 0, 1, 2 are three requests,
// common/sgl_b3.cuh):
//
//   SglB3RouterGate  the 1-row router gate (sgl_moe's SglRouterGateKernel: one warp per router row,
//                    the row in registers from the PDL prologue) for the three requests, grid (33,
//                    3): a warp per (router row, request): logits [3][264] (per request bitwise the
//                    1-row gate's) and the normed rows xn [4][2048] (rows 0..2; the L1's input). No
//                    route plan here: the L1 ranks the rows itself, the L2 builds its plan from the
//                    logits.
//   SglB3MoeL1       grid (64, 25) of small CTAs, weights loaded straight into registers: x = a
//                    group of 4 h rows, y = the shared expert / request 0's slots / request 1's
//                    experts that request 0 did not choose / request 2's experts that neither
//                    chose; every CTA ranks the three rows itself (top 8, descending score, ties to
//                    the lower id) and streams its 32 KB of gate|up rows; h[n][slot][j] =
//                    silu(gate) up for each request that chose the expert, per request bitwise the
//                    1-row L1's (the shared expert times its gate). CTA (0, 1) records R3.
//   SglB3MoeL2       the M=4-geometry L2 on the route plan of the three rows (each row's top 8 and
//                    softmax weights, the union U in request order: request 0's experts in its rank
//                    order, then request 1's new ones, then request 2's; each row's slot per
//                    expert), built in its PDL prologue (the logits are two launches back, so its
//                    first weight tiles still stream before the wait): 128 CTAs x 16 down rows over
//                    U and the shared expert, each lane's weights through its own register ring,
//                    route-weighted sums per row in U order, then the LL reduce + residual add on
//                    the wire of common/sgl_m4_oproj.cuh with two packets per row [bf16 request 0 |
//                    bf16 request 1], [bf16 request 2 | 0]. A request whose experts no earlier
//                    request chose sums them in its rank order, the shared expert last -- the 1-row
//                    L2's order and arithmetic, so its output is bitwise the 1-row L2's (always
//                    request 0; requests 1, 2 unless they share an expert with an earlier request).
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY b3
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/sgl_b3.cuh"
#include "../common/sgl_m4_gemv.cuh"
#include "../common/sgl_m4_oproj.cuh"
#include "qwen3_5_35b_a3b_router_top8.cuh"

#ifndef NEXRT_B3_L2_REGS
#define NEXRT_B3_L2_REGS 8
#endif

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
using bf16 = __nv_bfloat16;
constexpr int kDim = 2048;
constexpr int kTopK = 8;
constexpr int kSlots = kTopK + 1;
constexpr int kInter = 256;  // moe_intermediate (512) / TP (2)
constexpr int kLogitStride = 264;
constexpr int kGateRows = kRouterExperts + 1;
constexpr int kMaxUnion = kB3 * kTopK;  // 24
// The L1's grid (see the L1 section): x = a group of 4 h rows, y = the shared expert, request 0's
// slots, request 1's experts that request 0 did not choose, request 2's experts that neither chose.
constexpr int kL1Rows = 4;                   // h rows per CTA
constexpr int kL1Groups = kInter / kL1Rows;  // 64
constexpr int kL1Virtual = 1 + kB3 * kTopK;  // 25
constexpr int kL1Threads = 256;

__device__ __forceinline__ float silu(float v) { return v / (1.0f + __expf(-v)); }

__device__ __forceinline__ float warp_sum_xor(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ void bf16x8_to_f32(const uint4 raw, float (&f)[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float2 v = __bfloat1622float2(p[e]);
        f[2 * e] = v.x;
        f[2 * e + 1] = v.y;
    }
}

__device__ __forceinline__ float dot8(const float (&x)[8], const uint4 wraw) {
    float w[8];
    bf16x8_to_f32(wraw, w);
    float acc = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) acc = fmaf(x[e], w[e], acc);
    return acc;
}

// ---------------------------------------------------------------- router gate (257 rows)
constexpr int kGateWarpRows = 8;
constexpr int kGateWarpCtas = (kGateRows + kGateWarpRows - 1) / kGateWarpRows;  // 33

// Grid (33, 3); warp w of CTA (b, n) owns router row 8 b + w of request n.
__global__ __launch_bounds__(256) void SglB3RouterGateKernel(
    const bf16* x, const bf16* __restrict__ norm_w, const bf16* __restrict__ gate_w,
    const bf16* __restrict__ shared_gate_w, bf16* __restrict__ logits, bf16* __restrict__ xn_out,
    float eps, const char* __restrict__ pf_base, long long pf_bytes) {
    __shared__ __align__(16) float g_s[kDim];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n = blockIdx.y;
    const int row = blockIdx.x * kGateWarpRows + warp;
    const bool live = row < kGateRows;
    const bool write_xn = blockIdx.x == 0 && warp == 0;
    const bf16* wrow =
        row < kRouterExperts ? gate_w + static_cast<size_t>(row) * kDim : shared_gate_w;
    uint4 w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        w[j] = live ? *reinterpret_cast<const uint4*>(wrow + j * 256 + lane * 8)
                    : make_uint4(0, 0, 0, 0);
    }
    {
        float nw[8];
        bf16x8_to_f32(reinterpret_cast<const uint4*>(norm_w)[threadIdx.x], nw);
#pragma unroll
        for (int e = 0; e < 8; ++e) g_s[threadIdx.x * 8 + e] = 1.0f + nw[e];
    }
    __syncthreads();
    NEXRT_PDL_WAIT_AFTER(w[0].x ^ w[7].w);
    NEXRT_PDL_TRIGGER();
    float xf[8][8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        bf16x8_to_f32(*reinterpret_cast<const uint4*>(x + n * kDim + j * 256 + lane * 8), xf[j]);
#pragma unroll
        for (int e = 0; e < 8; ++e) ss = fmaf(xf[j][e], xf[j][e], ss);
    }
    const float rms = rsqrtf(warp_sum_xor(ss) * (1.0f / kDim) + eps);
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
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
            *reinterpret_cast<uint4*>(xn_out + n * kDim + j * 256 + lane * 8) =
                *reinterpret_cast<const uint4*>(o);
        }
        acc += dot8(xn, w[j]);
    }
    acc = warp_sum_xor(acc);
    if (live && lane == 0) logits[n * kLogitStride + row] = __float2bfloat16(acc);
    if (pf_bytes > 0 && n == 0) {  // L2-warm the shared expert's gate|up rows (fire-and-forget)
        const long long lines = pf_bytes >> 7;
        const long long gtid = static_cast<long long>(blockIdx.x) * 256 + threadIdx.x;
        constexpr long long kStride = static_cast<long long>(kGateWarpCtas) * 256;
        for (long long line = gtid; line < lines; line += kStride) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(pf_base + (line << 7)));
        }
    }
}

// ---------------------------------------------------------------- route plan of the three rows
struct B3Plan {
    int nu;                               // |U|
    int uni[kMaxUnion];                   // U in request order (see SglB3MoeL2)
    int ranked[kB3][kTopK];               // per row the top 8, descending score
    float tw[kB3][kTopK];                 // their route weights
    signed char slot_of[kMaxUnion][kB3];  // the row's slot of U[u] (-1: not routed)
};

// The plan from the three rows' logits (the L2's, from global memory), into shared memory; all 256
// threads; ends with a barrier.
__device__ __forceinline__ void b3_build_plan(const bf16* logits, B3Plan& p, int* flags) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (t < kMaxUnion * kB3) p.slot_of[t / kB3][t % kB3] = -1;
    __syncthreads();
    if (warp < kB3) {
        const bf16* lg = logits + warp * kLogitStride;
        const int id = RouterTop8Warp(lg, lane);
        const float w = RouterWeightWarp(lg, lane < kTopK ? id : 0, 1.0f, lane);
        if (lane < kTopK) {
            p.ranked[warp][lane] = id;
            p.tw[warp][lane] = w;
        }
    }
    __syncthreads();
    if (warp == 0) {  // lane (n, k) = 8 n + k: U = the (n, k) whose expert no earlier request chose
        const int n = lane >> 3, k = lane & 7;
        const bool live = lane < kB3 * kTopK;
        const int e = live ? p.ranked[n][k] : 0;
        bool fresh = live;
#pragma unroll
        for (int m = 0; m < kB3 - 1; ++m)
#pragma unroll
            for (int q = 0; q < kTopK; ++q) fresh &= !(m < n && p.ranked[m][q] == e);
        const unsigned ballot = __ballot_sync(0xffffffffu, fresh);
        if (fresh) {
            const int idx = __popc(ballot & ((1u << lane) - 1u));
            p.uni[idx] = e;
            flags[e] = idx + 1;
        }
        if (lane == 0) p.nu = __popc(ballot);
        __syncwarp();
        if (live) p.slot_of[flags[e] - 1][n] = static_cast<signed char>(k);
    }
    __syncthreads();
}

// ---------------------------------------------------------------- L1
// The small-M GEMV form: many small CTAs with a fixed share of the work, weights loaded straight
// into registers, each CTA's reduction complete. Grid (64, 25): x = a group of 4 h rows; y = 0 the
// shared expert, 1..8 request 0's slots 0..7, 9..16 request 1's experts that request 0 did not
// choose, 17..24 request 2's experts that neither request 0 nor request 1 chose (each in the
// request's rank order: the order of the L2's union U; the CTAs past them exit). A CTA also serves
// every later request that chose its expert, so every expert's rows stream once, and the hardware
// hands the CTAs to SMs as slots free. Each CTA ranks the three rows itself (no union, no slot
// table) and issues its loads right after; the shared expert's rows load before the PDL wait. Warp
// w: h row 4 x + (w >> 1), its gate (w even) or up (w odd) row; lane l: columns 256 s + 8 l .. + 7,
// s < 8 -- the 1-row L1's split and arithmetic, so each request's h is bitwise the 1-row L1's on
// the same xn.

// Request m's experts that no earlier request chose, in request m's rank order: the slot of the
// want-th of them (-1: there are fewer).
__device__ __forceinline__ int b3_new_slot(const int (&ranked)[kB3][kTopK], int m, int want) {
    int slot = -1, c = 0;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        bool dup = false;
#pragma unroll
        for (int i = 0; i < kB3 - 1; ++i)
#pragma unroll
            for (int q = 0; q < kTopK; ++q) dup |= i < m && ranked[i][q] == ranked[m][k];
        if (!dup) {
            slot = c == want ? k : slot;
            ++c;
        }
    }
    return slot;
}

__global__ __launch_bounds__(kL1Threads, 4) void SglB3MoeL1Kernel(
    const bf16* logits, const bf16* xn, const bf16* __restrict__ w13,
    const bf16* __restrict__ shared_w13, float* __restrict__ h, int* __restrict__ routed,
    int routed_n_stride) {
    __shared__ __align__(16) bf16 xn_s[kB3][kDim];
    __shared__ __align__(16) bf16 lg_s[kB3 * kLogitStride];
    __shared__ int ranked_s[kB3][kTopK];
    __shared__ float part_s[kL1Threads / 32][kB3];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int v = blockIdx.y;
    const int j = blockIdx.x * kL1Rows + (warp >> 1);  // this warp's h row
    const int half = warp & 1;                         // 0: gate row, 1: up row
    uint4 w[8];
    unsigned dep = 0u;
    if (v == 0) {  // the shared expert's rows: weights only, before the wait
        const bf16* row = shared_w13 + static_cast<size_t>(half * kInter + j) * kDim + lane * 8;
#pragma unroll
        for (int s = 0; s < 8; ++s) w[s] = *reinterpret_cast<const uint4*>(row + s * 256);
#pragma unroll
        for (int s = 0; s < 8; ++s) dep ^= w[s].x ^ w[s].w;
    }
    NEXRT_PDL_WAIT_AFTER(dep);
    NEXRT_PDL_TRIGGER();
    // The logits and xn (the router, the immediate predecessor): coherent loads after the wait.
    if (warp < kB3) {
        for (int i = lane; i < kLogitStride / 8; i += 32) {
            reinterpret_cast<uint4*>(lg_s + warp * kLogitStride)[i] =
                reinterpret_cast<const uint4*>(logits + warp * kLogitStride)[i];
        }
    }
#pragma unroll
    for (int n = 0; n < kB3; ++n) {
        reinterpret_cast<uint4*>(xn_s[n])[t] = reinterpret_cast<const uint4*>(xn + n * kDim)[t];
    }
    if (warp < kB3) {
        __syncwarp();
        const int id = RouterTop8Warp(lg_s + warp * kLogitStride, lane);
        if (lane < kTopK) ranked_s[warp][lane] = id;
    }
    __syncthreads();
    // This CTA's expert and the slot it fills in each request (-1: not served).
    int e = -1, first = 0;  // the first request served (uniform across the CTA)
    int slot[kB3] = {-1, -1, -1};
    if (v == 0) {
#pragma unroll
        for (int n = 0; n < kB3; ++n) slot[n] = kTopK;
    } else {
        first = v <= kTopK ? 0 : v <= 2 * kTopK ? 1 : 2;
        const int k = first == 0 ? v - 1 : b3_new_slot(ranked_s, first, v - 1 - first * kTopK);
        if (k < 0) return;  // the request has fewer new experts than this CTA's index (uniform)
        e = ranked_s[first][k];
#pragma unroll
        for (int n = 0; n < kB3; ++n)
#pragma unroll
            for (int q = 0; q < kTopK; ++q)
                slot[n] = n >= first && ranked_s[n][q] == e ? q : slot[n];
    }
    if (blockIdx.x == 0 && v == 1 && routed != nullptr && t < kB3 * kTopK) {
        routed[(t >> 3) * routed_n_stride + (t & 7)] = ranked_s[t >> 3][t & 7];
    }
    if (v != 0) {
        const bf16* row =
            w13 + (static_cast<size_t>(e) * 2 * kInter + half * kInter + j) * kDim + lane * 8;
#pragma unroll
        for (int s = 0; s < 8; ++s) w[s] = *reinterpret_cast<const uint4*>(row + s * 256);
    }
    float acc[kB3];
#pragma unroll
    for (int n = 0; n < kB3; ++n) {
        acc[n] = 0.0f;
        if (slot[n] < 0) continue;  // uniform across the CTA
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float xf[8];
            bf16x8_to_f32(*reinterpret_cast<const uint4*>(&xn_s[n][s * 256 + lane * 8]), xf);
            acc[n] += dot8(xf, w[s]);
        }
        acc[n] = warp_sum_xor(acc[n]);
    }
    if (lane == 0) {
#pragma unroll
        for (int n = 0; n < kB3; ++n) part_s[warp][n] = acc[n];
    }
    __syncthreads();
    if (t < kL1Rows * kB3) {  // (h row r, request n)
        const int r = t / kB3, n = t % kB3;
        int sl = slot[0];
#pragma unroll
        for (int m = 1; m < kB3; ++m) sl = n == m ? slot[m] : sl;
        if (sl >= 0) {
            float rw = 1.0f;
            if (v == 0)
                rw = 1.0f /
                     (1.0f + __expf(-__bfloat162float(lg_s[n * kLogitStride + kRouterExperts])));
            h[(n * kSlots + sl) * kInter + blockIdx.x * kL1Rows + r] =
                silu(part_s[2 * r][n]) * part_s[2 * r + 1][n] * rw;
        }
    }
}

// ---------------------------------------------------------------- L2
constexpr int kL2Rows = 16;                        // down rows per CTA
constexpr int kL2Ctas = kDim / kL2Rows;            // 128
constexpr int kL2HFloats = kB3 * kSlots * kInter;  // 6912
constexpr int kL2Stages = NEXRT_B3_L2_REGS;        // register ring: tiles in flight per lane
constexpr int kL2Smem = kL2HFloats * 4;            // h only (27 KB)

// Warp w: rows 2 w, 2 w + 1; lane l: columns 4 l .. 4 l + 3 and 128 + 4 l .. 131 + 4 l. The four
// 8-byte words of a tile a lane reads: u[2 half + part] = row 2 w + half, columns part * 128 + 4 l.
__device__ __forceinline__ void b3_l2_widen(const uint2 (&u)[4], float (&wa)[2][8]) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint2 ua = u[2 * half], ub = u[2 * half + 1];
        const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ua.x));
        const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ua.y));
        const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub.x));
        const float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ub.y));
        wa[half][0] = a01.x;
        wa[half][1] = a01.y;
        wa[half][2] = a23.x;
        wa[half][3] = a23.y;
        wa[half][4] = b01.x;
        wa[half][5] = b01.y;
        wa[half][6] = b23.x;
        wa[half][7] = b23.y;
    }
}

// Direct-load L2: each lane loads exactly the four words of each tile it consumes into a register
// ring of kL2Stages tiles (the first ones in the PDL prologue) and refills a stage as soon as it
// has widened it, so every warp streams the CTA's tiles at its own pace -- no shared-memory ring,
// no cross-warp refill barrier. Same lanes, columns and arithmetic as the smem-ring form it
// replaced (bitwise its result). Shared memory: h only. The next kernel launches once the last
// refill is issued, so its prologue loads queue behind this kernel's last tiles.
__global__ __launch_bounds__(kM4Threads, 1) void SglB3MoeL2Kernel(
    const bf16* __restrict__ logits, const float* h, const bf16* __restrict__ w2,
    const bf16* __restrict__ shared_w2, const unsigned long long* __restrict__ ll_inbox,
    int* __restrict__ status, unsigned* __restrict__ it_ctr, int rank, int num_ranks,
    bf16* __restrict__ x_resid) {
    constexpr int S = kL2Stages;
    extern __shared__ __align__(128) unsigned char l2_smem[];
    float* h_s = reinterpret_cast<float*>(l2_smem);  // [n][slot][256]
    __shared__ B3Plan plan;
    __shared__ int flags[kRouterExperts];
    __shared__ float y_s[kL2Rows][kB3];
    __shared__ float res_s[kL2Rows][kB3];  // the residuals of the tail's rows
    __shared__ uint32_t cta_epoch;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r0 = blockIdx.x * kL2Rows;

    // PDL prologue: the plan from the router's logits (two launches back), then the first tiles.
    b3_build_plan(logits, plan, flags);
    const int nu = plan.nu;
    const int ntiles = nu + 1;  // tile nu = the shared expert
    auto load = [&](int i, uint2(&u)[4]) {
        const bf16* base = (i < nu ? w2 + (static_cast<size_t>(plan.uni[i]) * kDim + r0) * kInter
                                   : shared_w2 + static_cast<size_t>(r0) * kInter) +
                           (2 * warp) * kInter + lane * 4;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            u[q] = __ldg(reinterpret_cast<const uint2*>(base + (q >> 1) * kInter + (q & 1) * 128));
    };
    uint2 ring[S][4];
#pragma unroll
    for (int s = 0; s < S; ++s)
        if (s < ntiles) load(s, ring[s]);
    // The tail's residuals (the o_proj's, three launches back), parked in shared memory: loaded in
    // the tail, their conversion would be scheduled above the LL publish and stall it on a global
    // load.
    if (t < kL2Rows * kB3)
        res_s[t / kB3][t % kB3] = __bfloat162float(x_resid[(t % kB3) * kDim + r0 + t / kB3]);
    const unsigned long long peer_box = ll_inbox[rank ^ 1];
    const unsigned long long own_box = ll_inbox[rank];
    NEXRT_PDL_WAIT_AFTER(ring[0][0].x ^ ring[0][3].y);
    if (ntiles <= S) NEXRT_PDL_TRIGGER();  // no refill
    // The epoch after the wait: the previous launch on this wire may be the immediate predecessor.
    if (t == 0) cta_epoch = it_ctr[blockIdx.x];
    {  // h (the L1, the immediate predecessor)
        constexpr int kVec = kL2HFloats / 4;
        for (int i = t; i < kVec; i += kM4Threads) {
            reinterpret_cast<float4*>(h_s)[i] = reinterpret_cast<const float4*>(h)[i];
        }
    }
    __syncthreads();
    float acc[kB3][2];
#pragma unroll
    for (int n = 0; n < kB3; ++n) acc[n][0] = acc[n][1] = 0.0f;
    for (int i0 = 0; i0 < ntiles; i0 += S) {
#pragma unroll
        for (int s = 0; s < S; ++s) {  // tile i0 + s sits in stage s
            const int i = i0 + s;
            if (i >= ntiles) break;  // uniform per CTA
            float wa[2][8];
            b3_l2_widen(ring[s], wa);
            if (i + S < ntiles) load(i + S, ring[s]);
            if (i + S == ntiles - 1) {  // the last refill is issued (uniform per CTA)
                __syncthreads();
                NEXRT_PDL_TRIGGER();
            }
            const bool shared_tile = i == nu;
#pragma unroll
            for (int n = 0; n < kB3; ++n) {
                const int k = shared_tile ? kTopK : plan.slot_of[i][n];
                if (k < 0) continue;  // uniform across the warp
                const float w = shared_tile ? 1.0f : plan.tw[n][k];
                const float* hr = h_s + (n * kSlots + k) * kInter;
                const float4 ha = *reinterpret_cast<const float4*>(hr + lane * 4);
                const float4 hb = *reinterpret_cast<const float4*>(hr + 128 + lane * 4);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const float* v = wa[half];
                    const float d = ha.x * v[0] + ha.y * v[1] + ha.z * v[2] + ha.w * v[3] +
                                    hb.x * v[4] + hb.y * v[5] + hb.z * v[6] + hb.w * v[7];
                    acc[n][half] = fmaf(w, d, acc[n][half]);
                }
            }
        }
    }
#pragma unroll
    for (int n = 0; n < kB3; ++n)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float v = acc[n][half];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) y_s[2 * warp + half][n] = v;
        }
    __syncthreads();
    // Thread t < 32: row r = t >> 1, packet p = t & 1 ([request 0 | request 1] or [request 2 | 0]).
    if (t < 2 * kL2Rows) {
        const int r = t >> 1, p = t & 1, row = r0 + r;
        const __nv_bfloat162 own = p == 0 ? __floats2bfloat162_rn(y_s[r][0], y_s[r][1])
                                          : __floats2bfloat162_rn(y_s[r][2], 0.0f);
        const unsigned own_bits = *reinterpret_cast<const unsigned*>(&own);
        const uint32_t epoch = cta_epoch;
        const unsigned tag = epoch + 1u, parity = epoch & 1u;
        const float res0 = res_s[r][p == 0 ? 0 : 2];
        const float res1 = res_s[r][1];
        unsigned peer_bits = 0u;
        if (num_ranks > 1) {
            m4o_store(m4o_slot(peer_box, parity, rank, row, p), own_bits, tag);
            const unsigned long long slot = m4o_slot(own_box, parity, rank ^ 1, row, p);
            unsigned long long pk = m4o_load(slot);
            int spins = 0;
            while (static_cast<unsigned>(pk >> 32) != tag) {
                if (++spins > kM4OMaxSpins) {
                    if (status) atomicCAS(status, 0, 1);
                    break;
                }
                pk = m4o_load(slot);
            }
            peer_bits = static_cast<unsigned>(pk & 0xffffffffull);
        }
        const float2 mine = __bfloat1622float2(own);
        const float2 peer =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&peer_bits));
        const float2 lo = rank == 0 ? mine : peer, hi = rank == 0 ? peer : mine;
        const float s0 = num_ranks > 1 ? lo.x + hi.x : mine.x;
        const float s1 = num_ranks > 1 ? lo.y + hi.y : mine.y;
        if (p == 0) {
            x_resid[row] = __float2bfloat16(res0 + m4o_round_bf16(s0));
            x_resid[kDim + row] = __float2bfloat16(res1 + m4o_round_bf16(s1));
        } else {
            x_resid[2 * kDim + row] = __float2bfloat16(res0 + m4o_round_bf16(s0));
        }
    }
    if (t == 0) it_ctr[blockIdx.x] = cta_epoch + 1u;
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

extern "C" {

// x bf16 [4][2048] (rows 0..2); norm_w bf16 [2048] (post_attention_layernorm); gate_w bf16 [256,
// 2048]; shared_gate_w bf16 [1, 2048]; logits bf16 [3][264]; xn_out bf16 [4][2048] (rows 0..2
// written). pf_base / pf_bytes: weights to L2-warm (the shared expert's gate|up rows) or null.
int Qwen35A3bSglB3RouterGateLaunch(const void* x, const void* norm_w, const void* gate_w,
                                   const void* shared_gate_w, void* logits, void* xn_out, float eps,
                                   const void* pf_base, long long pf_bytes, int pdl, void* stream) {
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(kGateWarpCtas, kB3), dim3(256), 0, static_cast<cudaStream_t>(stream),
        SglB3RouterGateKernel, static_cast<const bf16*>(x), static_cast<const bf16*>(norm_w),
        static_cast<const bf16*>(gate_w), static_cast<const bf16*>(shared_gate_w),
        static_cast<bf16*>(logits), static_cast<bf16*>(xn_out), eps,
        static_cast<const char*>(pf_base), pf_bytes));
}

// logits bf16 [3][264] (the router gate's); xn bf16 [4][2048]; w13 bf16 [256][512][2048];
// shared_w13 bf16 [512][2048]; h fp32 [3][9][256]; routed int32 (R3: row n's 8 ids at
// routed[n * routed_n_stride], null: none).
int Qwen35A3bSglB3MoeL1Launch(const void* logits, const void* xn, const void* w13,
                              const void* shared_w13, void* h, void* routed, int routed_n_stride,
                              int pdl, void* stream) {
    return static_cast<int>(
        NexrtLaunchKernel(pdl != 0, dim3(kL1Groups, kL1Virtual), dim3(kL1Threads), 0,
                          static_cast<cudaStream_t>(stream), SglB3MoeL1Kernel,
                          static_cast<const bf16*>(logits), static_cast<const bf16*>(xn),
                          static_cast<const bf16*>(w13), static_cast<const bf16*>(shared_w13),
                          static_cast<float*>(h), static_cast<int*>(routed), routed_n_stride));
}

// logits bf16 [3][264]; h fp32 [3][9][256]; w2 bf16 [256][2048][256]; shared_w2 bf16 [2048][256];
// ll_inbox int64 [ranks] (Qwen35A3bSglB3MoeInboxBytes per rank); status int32; it_ctr uint32 [128]
// (zeroed once); x_resid bf16 [4][2048] += out (rows 0..2).
int Qwen35A3bSglB3MoeL2Launch(const void* logits, const void* h, const void* w2,
                              const void* shared_w2, const void* ll_inbox, int* status,
                              unsigned* it_ctr, int rank, int num_ranks, void* x_resid, int pdl,
                              void* stream) {
    if (num_ranks < 1 || num_ranks > 2) return static_cast<int>(cudaErrorInvalidValue);
    static bool init = false;
    if (!init) {
        cudaError_t e = cudaFuncSetAttribute(SglB3MoeL2Kernel,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, kL2Smem);
        if (e == cudaSuccess) {  // max shared: co-resident with the next ring projection
            e = cudaFuncSetAttribute(SglB3MoeL2Kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
        }
        if (e != cudaSuccess) return static_cast<int>(e);
        init = true;
    }
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(kL2Ctas), dim3(kM4Threads), kL2Smem, static_cast<cudaStream_t>(stream),
        SglB3MoeL2Kernel, static_cast<const bf16*>(logits), static_cast<const float*>(h),
        static_cast<const bf16*>(w2), static_cast<const bf16*>(shared_w2),
        static_cast<const unsigned long long*>(ll_inbox), status, it_ctr, rank, num_ranks,
        static_cast<bf16*>(x_resid)));
}

long long Qwen35A3bSglB3MoeInboxBytes() { return static_cast<long long>(kM4OInboxBytes); }

}  // extern "C"
