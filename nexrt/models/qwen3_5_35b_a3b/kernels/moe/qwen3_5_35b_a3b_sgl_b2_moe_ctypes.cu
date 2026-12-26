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

// MoE of the bs=2 step on SGLang's tensors (rows n = 0, 1 are two requests, common/sgl_b2.cuh):
//
//   SglB2RouterGate  the 1-row router gate (sgl_moe's SglRouterGateKernel: one warp per router
//                    row, the row in registers from the PDL prologue) for both requests, grid (33, 2):
//                    a warp per (router row, request): logits [2][264] (per request bitwise the 1-row
//                    gate's) and the normed rows xn [4][2048] (rows 0, 1; the L1's input). No route
//                    plan here: the L1 and L2 build it themselves from the logits.
//   SglB2MoeL1       the M=4 L1 (sgl_m4_moe) on the route plan of the two rows, built in every CTA
//                    from the logits after the wait (each row's top 8, descending score, ties to the
//                    lower id, and softmax weights; the union U of the two rows' experts, ascending;
//                    each row's slot per expert): gate|up tiles of U plus the shared expert on the
//                    chunked tensor-core ring, h[n][slot][j] = silu(gate) up for the rows that route
//                    to the expert (the shared expert times its gate). CTA 0 records R3.
//   SglB2MoeL2       the M=4 L2 with the same plan, built in its PDL prologue (the logits are two
//                    launches back, so its first weight tiles still stream before the wait): 128
//                    CTAs x 16 down rows over U and the shared expert, route-weighted sums per row
//                    in U order, then the LL reduce + residual add of common/sgl_m4_oproj.cuh's wire
//                    with one packet per row [bf16 request 0 | bf16 request 1].
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY b2
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/sgl_b2.cuh"
#include "../common/sgl_m4_gemv.cuh"
#include "../common/sgl_m4_oproj.cuh"
#include "qwen3_5_35b_a3b_router_top8.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
using bf16 = __nv_bfloat16;
constexpr int kDim = 2048;
constexpr int kTopK = 8;
constexpr int kSlots = kTopK + 1;
constexpr int kInter = 256;  // moe_intermediate (512) / TP (2)
constexpr int kLogitStride = 264;
constexpr int kGateRows = kRouterExperts + 1;
constexpr int kMaxUnion = kB2 * kTopK;  // 16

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

// Grid (33, 2); warp w of CTA (b, n) owns router row 8 b + w of request n.
__global__ __launch_bounds__(256) void SglB2RouterGateKernel(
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

// ---------------------------------------------------------------- route plan of the two rows
struct B2Plan {
    int nu;                               // |U|
    int uni[kMaxUnion];                   // U, ascending
    int ranked[kB2][kTopK];               // per row the top 8, descending score
    float tw[kB2][kTopK];                 // their route weights
    float rw_shared[kB2];                 // sigmoid of the shared-expert gate logit
    signed char slot_of[kMaxUnion][kB2];  // the row's slot of U[u] (-1: not routed)
};

// The plan from the two rows' logits (shared memory or global, see the callers), into shared
// memory; all 256 threads; ends with a barrier.
__device__ __forceinline__ void b2_build_plan(const bf16* logits, B2Plan& p, int* flags) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    flags[t] = 0;  // 256 threads, 256 experts
    __syncthreads();
    if (warp < kB2) {
        const bf16* lg = logits + warp * kLogitStride;
        const int id = RouterTop8Warp(lg, lane);
        const float w = RouterWeightWarp(lg, lane < kTopK ? id : 0, 1.0f, lane);
        if (lane < kTopK) {
            p.ranked[warp][lane] = id;
            p.tw[warp][lane] = w;
            flags[id] = 1;
        }
        if (lane == 0)
            p.rw_shared[warp] = 1.0f / (1.0f + __expf(-__bfloat162float(lg[kRouterExperts])));
    }
    __syncthreads();
    if (warp == 0) {
        int base = 0;
#pragma unroll
        for (int c = 0; c < kRouterExperts / 32; ++c) {
            const int e = c * 32 + lane;
            const bool m = flags[e] != 0;
            const unsigned ballot = __ballot_sync(0xffffffffu, m);
            const int idx = base + __popc(ballot & ((1u << lane) - 1u));
            if (m) {
                p.uni[idx] = e;
                flags[e] = idx + 1;
            }
            base += __popc(ballot);
        }
        if (lane == 0) p.nu = base;
        p.slot_of[lane >> 1][lane & 1] = -1;  // 32 lanes = 16 x 2 entries
    }
    __syncthreads();
    if (t < kB2 * kTopK) {
        const int n = t >> 3, k = t & 7;
        p.slot_of[flags[p.ranked[n][k]] - 1][n] = static_cast<signed char>(k);
    }
    __syncthreads();
}

// ---------------------------------------------------------------- L1
constexpr int kL1SharedTiles = kInter / 8;  // 32 tiles of 8 gate + 8 up rows

// The tile list (the M=4 L1's): global tile g < 32 = the shared expert's rows 8 g .. (gate, then
// up), g >= 32 = routed tile g - 32 of U (expert U[(g - 32) >> 5], rows 8 ((g - 32) & 31)); CTA c
// owns [c G / grid, (c + 1) G / grid) of G = 32 (|U| + 1).
using L1R = M4Ring<kDim, 3, kDim>;
__global__ __launch_bounds__(kM4Threads, L1R::kMinBlocks) void SglB2MoeL1Kernel(
    const bf16* logits, const bf16* xn, const bf16* __restrict__ w13,
    const bf16* __restrict__ shared_w13, float* __restrict__ h, int* __restrict__ routed,
    int routed_n_stride) {
    constexpr int S = L1R::kStages;
    extern __shared__ __align__(128) unsigned char l1_smem[];
    unsigned char* ring = l1_smem;
    bf16* xn_s = reinterpret_cast<bf16*>(l1_smem + S * L1R::kStageBytes);
    float* part_s = reinterpret_cast<float*>(l1_smem + S * L1R::kStageBytes + L1R::kXnBytes);
    __shared__ __align__(8) uint64_t bar[S];
    __shared__ B2Plan plan;
    __shared__ int flags[kRouterExperts];
    __shared__ __align__(16) bf16 lg_s[kB2 * kLogitStride];
    __shared__ int g_s[2];
    const int t = threadIdx.x, warp = t >> 5;

    auto row_of = [&](int i, int q) -> const bf16* {
        const int g = g_s[0] + i;
        const int half = q < 8 ? 0 : kInter;
        if (g < kL1SharedTiles) {
            return shared_w13 + static_cast<size_t>(half + g * 8 + (q & 7)) * kDim;
        }
        const int tile = g - kL1SharedTiles;
        return w13 + (static_cast<size_t>(plan.uni[tile >> 5]) * 2 * kInter + half +
                      (tile & 31) * 8 + (q & 7)) *
                         kDim;
    };
    auto rows_of = [](int) { return kM4Tile; };

    if (t == 0) {
        for (int s = 0; s < S; ++s) {
            asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(smem_u32(&bar[s])) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    NEXRT_PDL_WAIT();
    NEXRT_PDL_TRIGGER();
    // The logits (the router, the immediate predecessor): coherent loads after the wait, then the
    // plan from the shared copy.
    if (t < kB2 * kLogitStride / 8) {
        reinterpret_cast<uint4*>(lg_s)[t] = reinterpret_cast<const uint4*>(logits)[t];
    }
    __syncthreads();
    b2_build_plan(lg_s, plan, flags);
    if (blockIdx.x == 0 && routed != nullptr && t < kB2 * kTopK) {
        routed[(t >> 3) * routed_n_stride + (t & 7)] = plan.ranked[t >> 3][t & 7];
    }
    if (t == 0) {
        const int G = kL1SharedTiles * (plan.nu + 1);
        g_s[0] = static_cast<int>(static_cast<long long>(blockIdx.x) * G / gridDim.x);
        g_s[1] = static_cast<int>(static_cast<long long>(blockIdx.x + 1) * G / gridDim.x);
    }
    __syncthreads();
    const int ntiles = g_s[1] - g_s[0];
    if (warp == 0) {
        for (int c = 0; c < S && c < ntiles * L1R::kChunks; ++c) {
            m4_issue_chunk<L1R>(ring, bar, c, row_of, rows_of);
        }
    }
#pragma unroll
    for (int n = 0; n < kM4; ++n) {  // rows 2, 3 of xn are zero (never written)
        *reinterpret_cast<uint4*>(xn_s + n * kDim + t * 8) =
            *reinterpret_cast<const uint4*>(xn + n * kDim + t * 8);
    }
    __syncthreads();
    uint32_t bf[L1R::kFrags][2];
    m4_load_frags<L1R>(xn_s, bf);
    m4_stream_tiles<L1R>(
        ring, bar, part_s, ntiles, bf, row_of, rows_of, [&](int i, const float* p) {
            if (t < 8 * kB2) {  // (row pair q, request n)
                const int q = t >> 1, n = t & 1;
                float gsum = 0.0f, usum = 0.0f;
#pragma unroll
                for (int w = 0; w < kM4Warps; ++w) {
                    gsum += p[w * (kM4Tile * kM4) + q * kM4 + n];
                    usum += p[w * (kM4Tile * kM4) + (q + 8) * kM4 + n];
                }
                const int g = g_s[0] + i;
                if (g < kL1SharedTiles) {
                    h[(n * kSlots + kTopK) * kInter + g * 8 + q] =
                        silu(gsum) * usum * plan.rw_shared[n];
                } else {
                    const int tile = g - kL1SharedTiles;
                    const int k = plan.slot_of[tile >> 5][n];
                    if (k >= 0)
                        h[(n * kSlots + k) * kInter + (tile & 31) * 8 + q] = silu(gsum) * usum;
                }
            }
        });
}

// ---------------------------------------------------------------- L2
constexpr int kL2Rows = 16;                              // down rows per CTA
constexpr int kL2Ctas = kDim / kL2Rows;                  // 128
constexpr uint32_t kL2TileBytes = kL2Rows * kInter * 2;  // 8 KiB
constexpr int kL2HFloats = kB2 * kSlots * kInter;        // 4608
constexpr int kL2Stages = 6;
constexpr int kL2Smem = kL2Stages * kL2TileBytes + kL2HFloats * 4;  // 66 KB

// A 6-stage ring (small enough that the next layer's ring projection co-resides and streams its
// first rows during this kernel). The next kernel launches once the last ring refill is issued, so its
// prologue copies queue behind this kernel's last tiles.
__global__ __launch_bounds__(kM4Threads, 2) void SglB2MoeL2Kernel(
    const bf16* __restrict__ logits, const float* h, const bf16* __restrict__ w2,
    const bf16* __restrict__ shared_w2, const unsigned long long* __restrict__ ll_inbox,
    int* __restrict__ status, unsigned* __restrict__ it_ctr, int rank, int num_ranks,
    bf16* __restrict__ x_resid) {
    constexpr int S = kL2Stages;
    extern __shared__ __align__(128) unsigned char l2_smem[];
    bf16* w_s = reinterpret_cast<bf16*>(l2_smem);                       // [stage][16][256]
    float* h_s = reinterpret_cast<float*>(l2_smem + S * kL2TileBytes);  // [n][slot][256]
    __shared__ __align__(8) uint64_t full[S], empty[S];
    __shared__ B2Plan plan;
    __shared__ int flags[kRouterExperts];
    __shared__ float y_s[kL2Rows][kB2];
    __shared__ uint32_t cta_epoch;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r0 = blockIdx.x * kL2Rows;

    if (t == 0) {
        for (int s = 0; s < S; ++s) {
            asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(smem_u32(&full[s])) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(&empty[s])),
                         "r"(kM4Warps)
                         : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    // PDL prologue: the plan from the router's logits (two launches back), then the first tiles.
    b2_build_plan(logits, plan, flags);
    const int nu = plan.nu;
    const int ntiles = nu + 1;  // tile nu = the shared expert
    auto issue = [&](int i) {
        const int stage = i % S;
        const bf16* src = i < nu ? w2 + (static_cast<size_t>(plan.uni[i]) * kDim + r0) * kInter
                                 : shared_w2 + static_cast<size_t>(r0) * kInter;
        bulk_bar_expect(&full[stage], kL2TileBytes);
        bulk_g2s(w_s + stage * (kL2Rows * kInter), src, kL2TileBytes, &full[stage]);
    };
    if (t == 0) {
        for (int i = 0; i < S && i < ntiles; ++i) issue(i);
    }
    const unsigned long long peer_box = ll_inbox[rank ^ 1];
    const unsigned long long own_box = ll_inbox[rank];
    NEXRT_PDL_WAIT();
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
    // Warp w: rows 2 w, 2 w + 1; lane l: columns 4 l .. 4 l + 3 and 128 + 4 l .. 131 + 4 l.
    float acc[kB2][2];
#pragma unroll
    for (int n = 0; n < kB2; ++n) acc[n][0] = acc[n][1] = 0.0f;
    for (int i = 0; i < ntiles; ++i) {
        const int stage = i % S;
        bulk_bar_wait(&full[stage], static_cast<uint32_t>((i / S) & 1));
        const bool shared_tile = i == nu;
        const bf16* wbase = w_s + stage * (kL2Rows * kInter) + (2 * warp) * kInter;
        float wa[2][8];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint2 ua = *reinterpret_cast<const uint2*>(wbase + half * kInter + lane * 4);
            const uint2 ub =
                *reinterpret_cast<const uint2*>(wbase + half * kInter + 128 + lane * 4);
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
        __syncwarp();
        if (lane == 0) {  // this warp is done with the stage
            asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_u32(&empty[stage]))
                         : "memory");
        }
#pragma unroll
        for (int n = 0; n < kB2; ++n) {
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
        if (t == 0 && i + S < ntiles) {  // refill once all 8 warps released the stage
            bulk_bar_wait(&empty[stage], static_cast<uint32_t>((i / S) & 1));
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + S);
        }
        if (i + S == ntiles - 1) {  // the last refill is issued (uniform per CTA)
            __syncthreads();
            NEXRT_PDL_TRIGGER();
        }
    }
#pragma unroll
    for (int n = 0; n < kB2; ++n)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float v = acc[n][half];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) y_s[2 * warp + half][n] = v;
        }
    __syncthreads();
    if (t < kL2Rows) {  // row r = t: one packet [bf16 request 0 | bf16 request 1]
        const int r = t, row = r0 + r;
        const __nv_bfloat162 own = __floats2bfloat162_rn(y_s[r][0], y_s[r][1]);
        const unsigned own_bits = *reinterpret_cast<const unsigned*>(&own);
        const uint32_t epoch = cta_epoch;
        const unsigned tag = epoch + 1u, parity = epoch & 1u;
        const float res0 = __bfloat162float(x_resid[row]);
        const float res1 = __bfloat162float(x_resid[kDim + row]);
        unsigned peer_bits = 0u;
        if (num_ranks > 1) {
            m4o_store(m4o_slot(peer_box, parity, rank, row, 0), own_bits, tag);
            const unsigned long long slot = m4o_slot(own_box, parity, rank ^ 1, row, 0);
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
        x_resid[row] = __float2bfloat16(res0 + m4o_round_bf16(s0));
        x_resid[kDim + row] = __float2bfloat16(res1 + m4o_round_bf16(s1));
    }
    if (t == 0) it_ctr[blockIdx.x] = cta_epoch + 1u;
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

extern "C" {

// x bf16 [4][2048] (rows 0, 1); norm_w bf16 [2048] (post_attention_layernorm); gate_w bf16
// [256, 2048]; shared_gate_w bf16 [1, 2048]; logits bf16 [2][264]; xn_out bf16 [4][2048] (rows 0,
// 1 written). pf_base / pf_bytes: weights to L2-warm (the shared expert's gate|up rows) or null.
int Qwen35A3bSglB2RouterGateLaunch(const void* x, const void* norm_w, const void* gate_w,
                                   const void* shared_gate_w, void* logits, void* xn_out, float eps,
                                   const void* pf_base, long long pf_bytes, int pdl, void* stream) {
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(kGateWarpCtas, kB2), dim3(256), 0, static_cast<cudaStream_t>(stream),
        SglB2RouterGateKernel, static_cast<const bf16*>(x), static_cast<const bf16*>(norm_w),
        static_cast<const bf16*>(gate_w), static_cast<const bf16*>(shared_gate_w),
        static_cast<bf16*>(logits), static_cast<bf16*>(xn_out), eps,
        static_cast<const char*>(pf_base), pf_bytes));
}

// logits bf16 [2][264] (the router gate's); xn bf16 [4][2048]; w13 bf16 [256][512][2048];
// shared_w13 bf16 [512][2048]; h fp32 [2][9][256]; routed int32 (R3: row n's 8 ids at
// routed[n * routed_n_stride], null: none).
int Qwen35A3bSglB2MoeL1Launch(const void* logits, const void* xn, const void* w13,
                              const void* shared_w13, void* h, void* routed, int routed_n_stride,
                              int pdl, void* stream) {
    static bool init = false;
    static int ctas = 0;
    if (!init) {
        cudaError_t e = cudaFuncSetAttribute(
            SglB2MoeL1Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, L1R::kSmem);
        if (e == cudaSuccess) {  // max shared: the L2 joins each SM as this kernel's CTA leaves
            e = cudaFuncSetAttribute(SglB2MoeL1Kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
        }
        if (e != cudaSuccess) return static_cast<int>(e);
        int device = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&ctas, cudaDevAttrMultiProcessorCount, device);
        if (ctas < kL1SharedTiles) ctas = kL1SharedTiles;
        init = true;
    }
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(ctas), dim3(kM4Threads), L1R::kSmem, static_cast<cudaStream_t>(stream),
        SglB2MoeL1Kernel, static_cast<const bf16*>(logits), static_cast<const bf16*>(xn),
        static_cast<const bf16*>(w13), static_cast<const bf16*>(shared_w13), static_cast<float*>(h),
        static_cast<int*>(routed), routed_n_stride));
}

// logits bf16 [2][264]; h fp32 [2][9][256]; w2 bf16 [256][2048][256]; shared_w2 bf16 [2048][256];
// ll_inbox int64 [ranks] (Qwen35A3bSglB2MoeInboxBytes per rank); status int32; it_ctr uint32 [128]
// (zeroed once); x_resid bf16 [4][2048] += out (rows 0, 1).
int Qwen35A3bSglB2MoeL2Launch(const void* logits, const void* h, const void* w2,
                              const void* shared_w2, const void* ll_inbox, int* status,
                              unsigned* it_ctr, int rank, int num_ranks, void* x_resid, int pdl,
                              void* stream) {
    if (num_ranks < 1 || num_ranks > 2) return static_cast<int>(cudaErrorInvalidValue);
    static bool init = false;
    if (!init) {
        cudaError_t e = cudaFuncSetAttribute(SglB2MoeL2Kernel,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, kL2Smem);
        if (e == cudaSuccess) {  // max shared: co-resident with the next ring projection
            e = cudaFuncSetAttribute(SglB2MoeL2Kernel,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
        }
        if (e != cudaSuccess) return static_cast<int>(e);
        init = true;
    }
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(kL2Ctas), dim3(kM4Threads), kL2Smem, static_cast<cudaStream_t>(stream),
        SglB2MoeL2Kernel, static_cast<const bf16*>(logits), static_cast<const float*>(h),
        static_cast<const bf16*>(w2), static_cast<const bf16*>(shared_w2),
        static_cast<const unsigned long long*>(ll_inbox), status, it_ctr, rank, num_ranks,
        static_cast<bf16*>(x_resid)));
}

long long Qwen35A3bSglB2MoeInboxBytes() { return static_cast<long long>(kM4OInboxBytes); }

}  // extern "C"
