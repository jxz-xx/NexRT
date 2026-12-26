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

// MoE of the M=4 verify unit on SGLang's tensors (four rows of one sequence; also the MTP draft
// layer's four-row extension):
//
//   SglM4Router   the 257 router rows (mlp.gate, then mlp.shared_expert_gate) of the four
//                 post-attention-normed rows on the tensor-core four-row projection: bf16 logits
//                 [4][264] and the normed rows xn [4][2048] (the L1's input). Its last CTA turns the
//                 logits into the route plan: per row the top 8 (descending score, ties to the lower
//                 id) and their softmax weights, the shared expert's sigmoid gate, the union U of the
//                 four rows' experts (ascending) with each row's slot per expert; and the R3 record.
//   SglM4MoeL1    gate|up of U plus the shared expert: tiles of 8 gate rows + their 8 up rows of one
//                 expert on the chunked tensor-core ring against all four xn rows; h[n][slot][j] =
//                 silu(gate) up for the rows n that route to the expert (the shared expert at slot 8,
//                 times its gate). The 32 (|U| + 1) tiles spread evenly over the CTAs.
//   SglM4MoeL2    128 CTAs x 16 down rows: every expert of U (and the shared one) streams its 16 x
//                 256 rows through an 8-deep ring (issued before the wait: the plan is two launches
//                 back), each warp dots its two rows with h[n][slot] of the rows that use the
//                 expert, route-weighted, summed over the experts in U order (the shared one last),
//                 then the LL reduce + residual add of common/sgl_m4_oproj.cuh's wire.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY m4
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/sgl_m4_gemv.cuh"
#include "../common/sgl_m4_oproj.cuh"
#include "qwen3_5_35b_a3b_router_top8.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
using bf16 = __nv_bfloat16;
constexpr int kDim = 2048;
constexpr int kTopK = 8;
constexpr int kSlots = kTopK + 1;
constexpr int kInter = 256;      // moe_intermediate (512) / TP (2)
constexpr int kLogitStride = 264;
constexpr int kMaxUnion = kM4 * kTopK;  // 32

__device__ __forceinline__ float silu(float v) { return v / (1.0f + __expf(-v)); }

// ---------------------------------------------------------------- route plan
struct M4MoePlan {
    int nu;                               // |U|
    int uni[kMaxUnion];                   // U, ascending
    int ranked[kM4][kTopK];               // per row the top 8, descending score
    float tw[kM4][kTopK];                 // their route weights
    float rw_shared[kM4];                 // sigmoid of the shared-expert gate logit
    signed char slot_of[kMaxUnion][kM4];  // the row's slot of U[u] (-1: not routed)
};

// The plan from the four rows' logits (all 256 threads of one CTA).
__device__ __forceinline__ void m4_make_plan(const bf16* logits, M4MoePlan* plan, int* routed,
                                             int routed_n_stride) {
    __shared__ int flags[kRouterExperts];
    __shared__ int ranked_s[kM4][kTopK];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (t < kRouterExperts) flags[t] = 0;
    __syncthreads();
    if (warp < kM4) {
        const bf16* lg = logits + warp * kLogitStride;
        const int id = RouterTop8Warp(lg, lane);
        const float w = RouterWeightWarp(lg, lane < kTopK ? id : 0, 1.0f, lane);
        if (lane < kTopK) {
            ranked_s[warp][lane] = id;
            plan->ranked[warp][lane] = id;
            plan->tw[warp][lane] = w;
            flags[id] = 1;
            if (routed != nullptr) routed[warp * routed_n_stride + lane] = id;
        }
        if (lane == 0) {
            plan->rw_shared[warp] = 1.0f / (1.0f + __expf(-__bfloat162float(lg[kRouterExperts])));
        }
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
                plan->uni[idx] = e;
                flags[e] = idx + 1;
            }
            base += __popc(ballot);
        }
        if (lane == 0) plan->nu = base;
    }
    __syncthreads();
    if (t < kMaxUnion * kM4) plan->slot_of[t >> 2][t & 3] = -1;
    __syncthreads();
    if (t < kM4 * kTopK) {
        const int n = t >> 3, k = t & 7;
        plan->slot_of[flags[ranked_s[n][k]] - 1][n] = static_cast<signed char>(k);
    }
}

// ---------------------------------------------------------------- router
struct SglM4Router {
    static constexpr int kRows = kRouterExperts + 1;
    static constexpr int kK = kDim;
    static constexpr bool kLast = true;
    struct Args {
        const bf16* x;  // [4][2048]
        const bf16* norm_w;
        const bf16* gate_w;         // [256, 2048]
        const bf16* shared_gate_w;  // [1, 2048]
        bf16* logits;               // [4][264]
        bf16* xn_out;               // [4][2048]
        M4MoePlan* plan;
        unsigned* arrive;  // zeroed once; the last CTA resets it
        int* routed;       // R3: row n's 8 ids at routed[n * routed_n_stride] (or null)
        int routed_n_stride;
        float eps;
    };
    static __device__ __forceinline__ const bf16* row(const Args& a, int r) {
        return r < kRouterExperts ? a.gate_w + static_cast<size_t>(r) * kK : a.shared_gate_w;
    }
    static __device__ __forceinline__ void load_xn(const Args& a, bf16* xn_s, float* red_s) {
        m4_rms_norm_rows(a.x, kK, a.norm_w, a.eps, xn_s, red_s);
        if (blockIdx.x == 0) {
            const int t = threadIdx.x;
#pragma unroll
            for (int n = 0; n < kM4; ++n) {
                *reinterpret_cast<uint4*>(a.xn_out + n * kK + t * 8) =
                    *reinterpret_cast<const uint4*>(xn_s + n * kK + t * 8);
            }
        }
    }
    static __device__ __forceinline__ void finish(const Args& a, int r, const float (&y)[4]) {
#pragma unroll
        for (int n = 0; n < kM4; ++n) a.logits[n * kLogitStride + r] = __float2bfloat16(y[n]);
    }
    static __device__ __forceinline__ void last(const Args& a) {
        if (threadIdx.x == 0) a.arrive[0] = 0u;
        m4_make_plan(a.logits, a.plan, a.routed, a.routed_n_stride);
    }
};

// ---------------------------------------------------------------- L1
using L1R = M4Ring<kDim, 3, kDim>;
constexpr int kL1Stages = L1R::kStages;
constexpr int kL1SharedTiles = kInter / 8;  // 32 tiles of 8 gate + 8 up rows
constexpr int kL1Smem = L1R::kSmem;

// The tile list: global tile g < 32 = the shared expert's rows 8 g .. (gate, then up), g >= 32 =
// routed tile g - 32 of U (expert U[(g - 32) >> 5], rows 8 ((g - 32) & 31)); CTA c owns
// [c G / grid, (c + 1) G / grid) of G = 32 (|U| + 1), so every CTA streams the same number of tiles
// within one (the list depends on the plan, so nothing streams before the PDL wait).
__global__ __launch_bounds__(kM4Threads, L1R::kMinBlocks) void SglM4MoeL1Kernel(
    const M4MoePlan* plan, const bf16* xn, const bf16* __restrict__ w13,
    const bf16* __restrict__ shared_w13, float* __restrict__ h) {
    constexpr int S = kL1Stages;
    extern __shared__ __align__(128) unsigned char l1_smem[];
    unsigned char* ring = l1_smem;
    bf16* xn_s = reinterpret_cast<bf16*>(l1_smem + S * L1R::kStageBytes);
    float* part_s = reinterpret_cast<float*>(l1_smem + S * L1R::kStageBytes + L1R::kXnBytes);
    __shared__ __align__(8) uint64_t bar[S];
    __shared__ int uni_s[kMaxUnion];
    __shared__ signed char slot_s[kMaxUnion][kM4];
    __shared__ float rw_s[kM4];
    __shared__ int g_s[2];
    const int t = threadIdx.x, warp = t >> 5;

    auto row_of = [&](int i, int q) -> const bf16* {
        const int g = g_s[0] + i;
        const int half = q < 8 ? 0 : kInter;
        if (g < kL1SharedTiles) {
            return shared_w13 + static_cast<size_t>(half + g * 8 + (q & 7)) * kDim;
        }
        const int tile = g - kL1SharedTiles;
        return w13 + (static_cast<size_t>(uni_s[tile >> 5]) * 2 * kInter + half +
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
    // The plan (the router, the immediate predecessor).
    if (t < kMaxUnion) uni_s[t] = plan->uni[t];
    if (t < kMaxUnion * kM4) slot_s[t >> 2][t & 3] = plan->slot_of[t >> 2][t & 3];
    if (t < kM4) rw_s[t] = plan->rw_shared[t];
    if (t == 0) {
        const int G = kL1SharedTiles * (plan->nu + 1);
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
    for (int n = 0; n < kM4; ++n) {
        *reinterpret_cast<uint4*>(xn_s + n * kDim + t * 8) =
            *reinterpret_cast<const uint4*>(xn + n * kDim + t * 8);
    }
    __syncthreads();
    uint32_t bf[L1R::kFrags][2];
    m4_load_frags<L1R>(xn_s, bf);
    m4_stream_tiles<L1R>(ring, bar, part_s, ntiles, bf, row_of, rows_of,
                             [&](int i, const float* p) {
                                 if (t < 8 * kM4) {  // (row pair q, input row n)
                                     const int q = t >> 2, n = t & 3;
                                     float gsum = 0.0f, usum = 0.0f;
#pragma unroll
                                     for (int w = 0; w < kM4Warps; ++w) {
                                         gsum += p[w * (kM4Tile * kM4) + q * kM4 + n];
                                         usum += p[w * (kM4Tile * kM4) + (q + 8) * kM4 + n];
                                     }
                                     const int g = g_s[0] + i;
                                     if (g < kL1SharedTiles) {
                                         h[(n * kSlots + kTopK) * kInter + g * 8 + q] =
                                             silu(gsum) * usum * rw_s[n];
                                     } else {
                                         const int tile = g - kL1SharedTiles;
                                         const int k = slot_s[tile >> 5][n];
                                         if (k >= 0) {
                                             h[(n * kSlots + k) * kInter + (tile & 31) * 8 + q] =
                                                 silu(gsum) * usum;
                                         }
                                     }
                                 }
                             });
}

// ---------------------------------------------------------------- L2
constexpr int kL2Rows = 16;              // down rows per CTA
constexpr int kL2Ctas = kDim / kL2Rows;  // 128
constexpr int kL2Stages = 8;
constexpr uint32_t kL2TileBytes = kL2Rows * kInter * 2;  // 8 KiB
constexpr int kL2HFloats = kM4 * kSlots * kInter;         // 9216
constexpr int kL2Smem = kL2Stages * kL2TileBytes + kL2HFloats * 4;

// No CTA-wide barrier in the loop: a stage is refilled once its 8 warps arrived on its empty
// barrier. Lane l keeps, per input row n and own row, the route-weighted sum of its 8 partial
// products over the experts in U order (the shared expert last, weight 1); the 32 lanes reduce once
// at the end.
__global__ __launch_bounds__(kM4Threads, 2) void SglM4MoeL2Kernel(
    const M4MoePlan* __restrict__ plan, const float* h, const bf16* __restrict__ w2,
    const bf16* __restrict__ shared_w2, const unsigned long long* __restrict__ ll_inbox,
    int* __restrict__ status, unsigned* __restrict__ it_ctr, int rank, int num_ranks,
    bf16* __restrict__ x_resid) {
    constexpr int S = kL2Stages;
    extern __shared__ __align__(128) unsigned char l2_smem[];
    bf16* w_s = reinterpret_cast<bf16*>(l2_smem);                       // [stage][16][256]
    float* h_s = reinterpret_cast<float*>(l2_smem + S * kL2TileBytes);  // [n][slot][256]
    __shared__ __align__(8) uint64_t full[S], empty[S];
    __shared__ int uni_s[kMaxUnion + 1];
    __shared__ signed char slot_s[kMaxUnion][kM4];
    __shared__ float tw[kM4][kTopK];
    __shared__ float y_s[kL2Rows][kM4];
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
    // The plan (the router ran two launches back): union, slots, weights.
    if (t < kMaxUnion) uni_s[t] = plan->uni[t];
    if (t == 0) uni_s[kMaxUnion] = plan->nu;
    if (t < kMaxUnion * kM4) slot_s[t >> 2][t & 3] = plan->slot_of[t >> 2][t & 3];
    if (t < kM4 * kTopK) tw[t >> 3][t & 7] = plan->tw[t >> 3][t & 7];
    __syncthreads();
    const int nu = uni_s[kMaxUnion];
    const int ntiles = nu + 1;  // tile nu = the shared expert
    auto issue = [&](int i) {
        const int stage = i % S;
        const bf16* src = i < nu ? w2 + (static_cast<size_t>(uni_s[i]) * kDim + r0) * kInter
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
    NEXRT_PDL_TRIGGER();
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
    float acc[kM4][2];
#pragma unroll
    for (int n = 0; n < kM4; ++n) acc[n][0] = acc[n][1] = 0.0f;
    for (int i = 0; i < ntiles; ++i) {
        const int stage = i % S;
        bulk_bar_wait(&full[stage], static_cast<uint32_t>((i / S) & 1));
        const bool shared_tile = i == nu;
        const bf16* wbase = w_s + stage * (kL2Rows * kInter) + (2 * warp) * kInter;
        float wa[2][8];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint2 ua = *reinterpret_cast<const uint2*>(wbase + half * kInter + lane * 4);
            const uint2 ub = *reinterpret_cast<const uint2*>(wbase + half * kInter + 128 + lane * 4);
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
        for (int n = 0; n < kM4; ++n) {
            const int k = shared_tile ? kTopK : slot_s[i][n];
            if (k < 0) continue;  // uniform across the warp
            const float w = shared_tile ? 1.0f : tw[n][k];
            const float* hr = h_s + (n * kSlots + k) * kInter;
            const float4 ha = *reinterpret_cast<const float4*>(hr + lane * 4);
            const float4 hb = *reinterpret_cast<const float4*>(hr + 128 + lane * 4);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float* v = wa[half];
                const float d = ha.x * v[0] + ha.y * v[1] + ha.z * v[2] + ha.w * v[3] + hb.x * v[4] +
                                hb.y * v[5] + hb.z * v[6] + hb.w * v[7];
                acc[n][half] = fmaf(w, d, acc[n][half]);
            }
        }
        if (t == 0 && i + S < ntiles) {  // refill once all 8 warps released the stage
            bulk_bar_wait(&empty[stage], static_cast<uint32_t>((i / S) & 1));
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + S);
        }
    }
#pragma unroll
    for (int n = 0; n < kM4; ++n)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float v = acc[n][half];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) y_s[2 * warp + half][n] = v;
        }
    __syncthreads();
    if (t < 2 * kL2Rows) {  // (row r = t >> 1, positions 2 pr, 2 pr + 1)
        const int r = t >> 1, pr = t & 1, row = r0 + r;
        const __nv_bfloat162 own = __floats2bfloat162_rn(y_s[r][2 * pr], y_s[r][2 * pr + 1]);
        const unsigned own_bits = *reinterpret_cast<const unsigned*>(&own);
        const uint32_t epoch = cta_epoch;
        const unsigned tag = epoch + 1u, parity = epoch & 1u;
        const float res0 = __bfloat162float(x_resid[(2 * pr) * kDim + row]);
        const float res1 = __bfloat162float(x_resid[(2 * pr + 1) * kDim + row]);
        unsigned peer_bits = 0u;
        if (num_ranks > 1) {
            m4o_store(m4o_slot(peer_box, parity, rank, row, pr), own_bits, tag);
            const unsigned long long slot = m4o_slot(own_box, parity, rank ^ 1, row, pr);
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
        x_resid[(2 * pr) * kDim + row] = __float2bfloat16(res0 + m4o_round_bf16(s0));
        x_resid[(2 * pr + 1) * kDim + row] = __float2bfloat16(res1 + m4o_round_bf16(s1));
    }
    if (t == 0) it_ctr[blockIdx.x] = cta_epoch + 1u;
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

extern "C" {

int Qwen35A3bSglM4MoePlanBytes() { return static_cast<int>(sizeof(M4MoePlan)); }

// x bf16 [4][2048]; norm_w bf16 [2048] (post_attention_layernorm); gate_w bf16 [256, 2048];
// shared_gate_w bf16 [1, 2048]; logits bf16 [4][264]; xn_out bf16 [4][2048]; plan
// [Qwen35A3bSglM4MoePlanBytes()]; arrive uint32 [1] (zeroed once); routed int32 (R3: row n's 8 ids
// at routed[n * routed_n_stride], null: none).
int Qwen35A3bSglM4RouterLaunch(const void* x, const void* norm_w, const void* gate_w,
                               const void* shared_gate_w, void* logits, void* xn_out, void* plan,
                               void* arrive, void* routed, int routed_n_stride, float eps, int pdl,
                               void* stream) {
    const SglM4Router::Args a{static_cast<const bf16*>(x),
                              static_cast<const bf16*>(norm_w),
                              static_cast<const bf16*>(gate_w),
                              static_cast<const bf16*>(shared_gate_w),
                              static_cast<bf16*>(logits),
                              static_cast<bf16*>(xn_out),
                              static_cast<M4MoePlan*>(plan),
                              static_cast<unsigned*>(arrive),
                              static_cast<int*>(routed),
                              routed_n_stride,
                              eps};
    return static_cast<int>(sgl_m4_gemv_launch<SglM4Router>(a, pdl, stream));
}

// plan (the router's); xn bf16 [4][2048]; w13 bf16 [256][512][2048]; shared_w13 bf16
// [512][2048]; h fp32 [4][9][256].
int Qwen35A3bSglM4MoeL1Launch(const void* plan, const void* xn, const void* w13,
                              const void* shared_w13, void* h, int pdl, void* stream) {
    static bool init = false;
    static int ctas = 0;
    if (!init) {
        const cudaError_t e = cudaFuncSetAttribute(
            SglM4MoeL1Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kL1Smem);
        if (e != cudaSuccess) return static_cast<int>(e);
        int device = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&ctas, cudaDevAttrMultiProcessorCount, device);
        if (ctas < kL1SharedTiles) ctas = kL1SharedTiles;
        init = true;
    }
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(ctas), dim3(kM4Threads), kL1Smem, static_cast<cudaStream_t>(stream),
        SglM4MoeL1Kernel, static_cast<const M4MoePlan*>(plan), static_cast<const bf16*>(xn),
        static_cast<const bf16*>(w13), static_cast<const bf16*>(shared_w13),
        static_cast<float*>(h)));
}

// plan; h fp32 [4][9][256]; w2 bf16 [256][2048][256]; shared_w2 bf16 [2048][256]; the wire as the
// o_proj (Qwen35A3bSglM4MoeInboxBytes per rank); x_resid bf16 [4][2048] += out.
int Qwen35A3bSglM4MoeL2Launch(const void* plan, const void* h, const void* w2,
                              const void* shared_w2, const void* ll_inbox, int* status,
                              unsigned* it_ctr, int rank, int num_ranks, void* x_resid, int pdl,
                              void* stream) {
    static bool init = false;
    if (!init) {
        const cudaError_t e = cudaFuncSetAttribute(
            SglM4MoeL2Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kL2Smem);
        if (e != cudaSuccess) return static_cast<int>(e);
        init = true;
    }
    if (num_ranks < 1 || num_ranks > 2) return static_cast<int>(cudaErrorInvalidValue);
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(kL2Ctas), dim3(kM4Threads), kL2Smem, static_cast<cudaStream_t>(stream),
        SglM4MoeL2Kernel, static_cast<const M4MoePlan*>(plan), static_cast<const float*>(h),
        static_cast<const bf16*>(w2), static_cast<const bf16*>(shared_w2),
        static_cast<const unsigned long long*>(ll_inbox), status, it_ctr, rank, num_ranks,
        static_cast<bf16*>(x_resid)));
}

long long Qwen35A3bSglM4MoeInboxBytes() { return static_cast<long long>(kM4OInboxBytes); }

}  // extern "C"
