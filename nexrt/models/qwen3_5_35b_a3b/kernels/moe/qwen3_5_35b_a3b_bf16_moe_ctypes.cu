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

// 1-batch MoE of one qwen3_5_35b_a3b TP=2 rank with BF16 checkpoint weights (no fold, no scales):
//
//   RouterGateBf16Kernel   one warp per router row (256 routed experts + the shared-expert gate):
//                          xn = bf16(x * rms * gamma) with gamma = 1 + post_attention_layernorm,
//                          logit = bf16(row . xn). Row 0's warp publishes rms for the L1.
//   MoeL1Bf16Kernel        288 CTAs x 8 warps: slot (8 routed + shared) x 32 groups of 8 expert rows.
//                          Two 32 KiB bulk copies (the 8 gate rows and their 8 up rows) per CTA,
//                          issued before the PDL wait for the shared expert and right after the route
//                          for the routed slots; h = silu(gate) * up (* the shared sigmoid gate).
//   MoeL2LlBf16Kernel      128 CTAs: 16 down rows each (8 at row_base, 8 at row_base + 1024) over the
//                          9 slots -- 18 tiles of 8 rows x 256 columns (4 KiB) bulk-copied in the
//                          prologue -- then the LL peer-inbox reduce and the fused residual add.
//
// The router top-8 runs inside the L1 and L2 (qwen3_5_35b_a3b_router_top8.cuh) on the normalized
// logits, so the route weights take scale 1.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/bulk_copy.cuh"
#include "../common/pdl.cuh"
#include "qwen3_5_35b_a3b_router_top8.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
constexpr int kDim = 2048;
constexpr int kTopK = 8;
constexpr int kSlots = kTopK + 1;  // routed slots, then the shared expert
constexpr int kRankInter = 256;    // moe_intermediate(512) / TP(2)
constexpr int kGateRows = 257;     // routed experts + the shared-expert gate row
constexpr int kMaxRanks = 8;
constexpr int kMaxSpins = 1 << 30;

__device__ __forceinline__ float warp_sum_xor(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float silu(float v) { return v / (1.0f + __expf(-v)); }

// 8 bf16 values of a 16-byte word as floats.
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
// One warp per router row, 8 rows per 256-thread CTA (33 CTAs). Each lane owns 64 values of K
// (eight 16-byte vectors 512 bytes apart), so rms and the dot product reduce within the warp only --
// no block reductions on the critical path. gamma is staged in shared memory in the prologue.
constexpr int kGateWarpRows = 8;
constexpr int kGateWarpCtas = (kGateRows + kGateWarpRows - 1) / kGateWarpRows;  // 33

__global__ __launch_bounds__(256) void RouterGateBf16Kernel(
    const __nv_bfloat16* x, const float* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ gate_w, __nv_bfloat16* __restrict__ logits,
    float* __restrict__ rms_out, float eps, const char* __restrict__ pf_base, long long pf_bytes) {
    __shared__ __align__(16) float g_s[kDim];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = blockIdx.x * kGateWarpRows + warp;
    const bool live = row < kGateRows;
    // PDL prologue: this warp's router row (8 x 16 B per lane) and gamma.
    uint4 w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        w[j] = live ? *reinterpret_cast<const uint4*>(gate_w + static_cast<size_t>(row) * kDim +
                                                      j * 256 + lane * 8)
                    : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        reinterpret_cast<float4*>(g_s)[threadIdx.x + j * 256] =
            reinterpret_cast<const float4*>(gamma)[threadIdx.x + j * 256];
    }
    __syncthreads();
    NEXRT_PDL_WAIT_AFTER(w[0].x ^ w[7].w);
    NEXRT_PDL_TRIGGER();

    float xf[8][8];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        bf16x8_to_f32(*reinterpret_cast<const uint4*>(x + j * 256 + lane * 8), xf[j]);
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
        acc += dot8(xn, w[j]);
    }
    acc = warp_sum_xor(acc);
    if (live && lane == 0) {
        logits[row] = __float2bfloat16(acc);
        if (row == 0) rms_out[0] = rms;
    }
    if (pf_bytes > 0) {  // L2-warm the shared expert's gate|up rows (fire-and-forget)
        const long long lines = pf_bytes >> 7;
        const long long gtid = static_cast<long long>(blockIdx.x) * 256 + threadIdx.x;
        constexpr long long kStride = static_cast<long long>(kGateWarpCtas) * 256;
        for (long long line = gtid; line < lines; line += kStride) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(pf_base + (line << 7)));
        }
    }
}

// ---------------------------------------------------------------- L1 (gate|up, SwiGLU)
constexpr int kL1Rows = 8;                             // expert rows per CTA
constexpr int kL1CtasPerSlot = kRankInter / kL1Rows;   // 32
constexpr int kL1Ctas = kSlots * kL1CtasPerSlot;       // 288
constexpr uint32_t kL1TileBytes = kL1Rows * kDim * 2;  // 32 KiB
constexpr int kL1Smem = 2 * kL1TileBytes + kDim * 2;   // gate tile, up tile, xn

// One expert row per warp (8 warps); the gate and up tiles land on separate barriers, so the gate
// dot products run while the up tile is still arriving.
constexpr int kL1WThreads = 256;

__global__ __launch_bounds__(kL1WThreads) void MoeL1Bf16Kernel(
    const __nv_bfloat16* logits, const float* rms_in, const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ gamma, const __nv_bfloat16* __restrict__ w13,
    const __nv_bfloat16* __restrict__ shared_w13, float* __restrict__ h) {
    extern __shared__ __align__(128) unsigned char l1_smem[];
    __nv_bfloat16* w_gate = reinterpret_cast<__nv_bfloat16*>(l1_smem);
    __nv_bfloat16* w_up = reinterpret_cast<__nv_bfloat16*>(l1_smem + kL1TileBytes);
    __nv_bfloat16* xn_s = reinterpret_cast<__nv_bfloat16*>(l1_smem + 2 * kL1TileBytes);
    __shared__ __align__(8) uint64_t bar[2];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int slot = blockIdx.x / kL1CtasPerSlot;
    const int row0 = (blockIdx.x % kL1CtasPerSlot) * kL1Rows;
    const bool shared_unit = slot == kTopK;
    constexpr size_t kUpOffset = static_cast<size_t>(kRankInter) * kDim;

    if (threadIdx.x == 0) {
        bulk_bar_init(&bar[0]);
        bulk_bar_init(&bar[1]);
        if (shared_unit) {
            const __nv_bfloat16* base = shared_w13 + static_cast<size_t>(row0) * kDim;
            bulk_bar_expect(&bar[0], kL1TileBytes);
            bulk_g2s(w_gate, base, kL1TileBytes, &bar[0]);
            bulk_bar_expect(&bar[1], kL1TileBytes);
            bulk_g2s(w_up, base + kUpOffset, kL1TileBytes, &bar[1]);
        }
    }
    constexpr int kPerThread = kDim / kL1WThreads;  // 8
    const int k0 = threadIdx.x * kPerThread;
    const uint4 xr = *reinterpret_cast<const uint4*>(x + k0);
    const float4 ga = *reinterpret_cast<const float4*>(gamma + k0);
    const float4 gb = *reinterpret_cast<const float4*>(gamma + k0 + 4);
    NEXRT_PDL_WAIT_AFTER(xr.x ^ xr.w ^ __float_as_uint(ga.x) ^ __float_as_uint(gb.w));
    NEXRT_PDL_TRIGGER();

    if (!shared_unit && warp == 0) {
        const int ranked = RouterTop8Warp(logits, lane, slot);
        const int expert = __shfl_sync(0xffffffffu, ranked, slot);
        if (lane == 0) {
            const __nv_bfloat16* base =
                w13 + (static_cast<size_t>(expert) * 2 * kRankInter + row0) * kDim;
            bulk_bar_expect(&bar[0], kL1TileBytes);
            bulk_g2s(w_gate, base, kL1TileBytes, &bar[0]);
            bulk_bar_expect(&bar[1], kL1TileBytes);
            bulk_g2s(w_up, base + kUpOffset, kL1TileBytes, &bar[1]);
        }
    }
    {
        const float rms = rms_in[0];
        float xf[8];
        bf16x8_to_f32(xr, xf);
        const float gs[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
        __align__(16) __nv_bfloat16 xn[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) xn[e] = __float2bfloat16(xf[e] * rms * gs[e]);
        *reinterpret_cast<uint4*>(xn_s + k0) = *reinterpret_cast<const uint4*>(xn);
    }
    __syncthreads();
    // Warp w: row w. Lane l takes 8 values per 256-value step, steps in K order.
    float g = 0.0f, u = 0.0f;
    bulk_bar_wait(&bar[0], 0);
#pragma unroll
    for (int t = 0; t < kDim / 256; ++t) {
        const int k = t * 256 + lane * 8;
        float xf[8];
        bf16x8_to_f32(*reinterpret_cast<const uint4*>(xn_s + k), xf);
        g += dot8(xf, *reinterpret_cast<const uint4*>(w_gate + warp * kDim + k));
    }
    bulk_bar_wait(&bar[1], 0);
#pragma unroll
    for (int t = 0; t < kDim / 256; ++t) {
        const int k = t * 256 + lane * 8;
        float xf[8];
        bf16x8_to_f32(*reinterpret_cast<const uint4*>(xn_s + k), xf);
        u += dot8(xf, *reinterpret_cast<const uint4*>(w_up + warp * kDim + k));
    }
    float rw = 1.0f;
    if (shared_unit) rw = 1.0f / (1.0f + __expf(-__bfloat162float(logits[kRouterExperts])));
    const float gate_sum = warp_sum_xor(g);
    const float up_sum = warp_sum_xor(u);
    if (lane == 0) h[slot * kRankInter + row0 + warp] = silu(gate_sum) * up_sum * rw;
}

// ---------------------------------------------------------------- L2 (down) + LL reduce
constexpr int kL2Ctas = 128;
constexpr int kL2Threads = 256;
constexpr int kL2Warps = kL2Threads / 32;
constexpr uint32_t kL2TileBytes = kL2Warps * kRankInter * 2;  // 8 rows x 256 cols: 4 KiB
constexpr uint32_t kL2WBytes = kSlots * 2 * kL2TileBytes;     // 72 KiB
constexpr int kL2HElems = kSlots * kRankInter;                // 2304 floats
constexpr int kL2Smem = kL2WBytes + kL2HElems * 4;
static_assert(kL2Ctas * kL2Warps == kDim / 2, "128 CTAs x 8 row pairs");

// LL peer-inbox wire: one 8-byte word [bf16x2 row-pair partial | 32-bit tag]; an 8-byte access is
// single-copy atomic, so the tag certifies the payload. Inbox per rank:
// [2 parities][kMaxRanks sources][kDim/2 pairs].
constexpr unsigned long long kL2LlInboxBytes = 2ull * kMaxRanks * (kDim / 2) * 8ull;

__device__ __forceinline__ void ll_store(unsigned long long address, unsigned payload,
                                         unsigned tag) {
    const unsigned long long v = (static_cast<unsigned long long>(tag) << 32) | payload;
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(address), "l"(v) : "memory");
}

__device__ __forceinline__ unsigned long long ll_load(unsigned long long address) {
    unsigned long long v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(address) : "memory");
    return v;
}

__device__ __forceinline__ unsigned long long ll_slot(unsigned long long box, unsigned parity,
                                                      int src, int pair) {
    return box +
           ((static_cast<unsigned long long>(parity) * kMaxRanks + src) * (kDim / 2) + pair) * 8ull;
}

__global__ __launch_bounds__(kL2Threads) void MoeL2LlBf16Kernel(
    const __nv_bfloat16* __restrict__ logits, const float* h, const __nv_bfloat16* __restrict__ w2,
    const __nv_bfloat16* __restrict__ shared_w2, const unsigned long long* __restrict__ ll_inbox,
    int* __restrict__ status, unsigned* __restrict__ it_ctr, int rank, int num_ranks,
    __nv_bfloat16* __restrict__ x_resid) {
    constexpr int kPairsPerHalf = kL2Warps / 2;
    constexpr int kPublishers = 2 * kPairsPerHalf;
    extern __shared__ __align__(128) unsigned char l2_smem[];
    __nv_bfloat16* w_s = reinterpret_cast<__nv_bfloat16*>(l2_smem);  // [slot][half][8][256]
    float* h_s = reinterpret_cast<float*>(l2_smem + kL2WBytes);      // [slot][256]
    __shared__ __align__(8) uint64_t bar;
    __shared__ float s_tw[kSlots];
    __shared__ __align__(16) float block_partials[2 * kL2Warps];
    __shared__ uint32_t cta_epoch;

    const int local_warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = blockIdx.x * kL2Warps;

    // PDL prologue (warp 0): epoch, barrier, route (the gate GEMV ran two launches back), the 18
    // down-row tiles.
    unsigned dep = 0u;
    if (local_warp == 0) {
        if (lane == 0) {
            cta_epoch = it_ctr[blockIdx.x];
            bulk_bar_init(&bar);
        }
        const int ranked = RouterTop8Warp(logits, lane);
        const float route = RouterWeightWarp(logits, ranked, 1.0f, lane);
        __syncwarp();
        if (lane == 0) bulk_bar_expect(&bar, kL2WBytes);
        __syncwarp();
        if (lane < kSlots) {
            const bool routed = lane < kTopK;
            const __nv_bfloat16* base =
                routed ? w2 + static_cast<size_t>(ranked) * kDim * kRankInter : shared_w2;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = row_base + half * (kDim / 2);
                bulk_g2s(w_s + (lane * 2 + half) * (kL2TileBytes / 2),
                         base + static_cast<size_t>(row) * kRankInter, kL2TileBytes, &bar);
            }
            s_tw[lane] = routed ? route : 1.0f;
            dep ^= __float_as_uint(route);
        }
    }
    const unsigned long long peer_box = ll_inbox[threadIdx.x & 7];
    const unsigned long long own_box = ll_inbox[rank];
    NEXRT_PDL_WAIT_AFTER(dep);
    NEXRT_PDL_TRIGGER();

    {  // h = the L1 output (the immediate predecessor): every load issues before any store
        constexpr int kVec = kL2HElems / 4;
        constexpr int kIters = (kVec + kL2Threads - 1) / kL2Threads;
        float4 staged[kIters];
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int i = threadIdx.x + it * kL2Threads;
            if (i < kVec) staged[it] = reinterpret_cast<const float4*>(h)[i];
        }
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
            const int i = threadIdx.x + it * kL2Threads;
            if (i < kVec) reinterpret_cast<float4*>(h_s)[i] = staged[it];
        }
    }
    __syncthreads();
    bulk_bar_wait(&bar, 0);

    // Lane l takes columns 4l..4l+3 and 128+4l..131+4l of every slot for both of the warp's rows.
    {
        float acc[2] = {0.0f, 0.0f};
#pragma unroll
        for (int slot = 0; slot < kSlots; ++slot) {
            const float4 ha = *reinterpret_cast<const float4*>(h_s + slot * kRankInter + lane * 4);
            const float4 hb =
                *reinterpret_cast<const float4*>(h_s + slot * kRankInter + 128 + lane * 4);
            const float tw = s_tw[slot];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const __nv_bfloat16* wrow =
                    w_s + (slot * 2 + half) * (kL2TileBytes / 2) + local_warp * kRankInter;
                const uint2 wa = *reinterpret_cast<const uint2*>(wrow + lane * 4);
                const uint2 wb = *reinterpret_cast<const uint2*>(wrow + 128 + lane * 4);
                const float2 a01 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa.x));
                const float2 a23 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa.y));
                const float2 b01 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.x));
                const float2 b23 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb.y));
                const float d = ha.x * a01.x + ha.y * a01.y + ha.z * a23.x + ha.w * a23.y +
                                hb.x * b01.x + hb.y * b01.y + hb.z * b23.x + hb.w * b23.y;
                acc[half] = fmaf(tw, d, acc[half]);
            }
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const float v = warp_sum_xor(acc[half]);
            if (lane == 0) block_partials[half * kL2Warps + local_warp] = v;
        }
    }
    __syncthreads();  // publishes block_partials and cta_epoch

    const uint32_t epoch = cta_epoch;
    const unsigned tag = epoch + 1u;
    const unsigned parity = epoch & 1u;
    // Threads 0..63: row pair p = t >> 3 of this CTA, rank d = t & 7. Each publishes its pair to
    // rank d, then polls rank d's packet for the same pair; lane (t & 7) == 0 folds r0..r7 in order.
    const int t = threadIdx.x;
    unsigned own_bits = 0;
    int prow = 0;
    float resid0 = 0.0f, resid1 = 0.0f;
    if (t < kPublishers * 8) {
        const int p = t >> 3;
        const int d = t & 7;
        const bool hi = p >= kPairsPerHalf;
        const int k2 = (p % kPairsPerHalf) * 2;
        const int sm_base = (hi ? kL2Warps : 0) + k2;
        prow = row_base + (hi ? (kDim / 2) : 0) + k2;
        if (d == 0 && x_resid) {  // read before the poll: no dependent load after the wait
            resid0 = __bfloat162float(x_resid[prow]);
            resid1 = __bfloat162float(x_resid[prow + 1]);
        }
        const __nv_bfloat162 pk =
            __floats2bfloat162_rn(block_partials[sm_base], block_partials[sm_base + 1]);
        own_bits = *reinterpret_cast<const unsigned*>(&pk);
        if (d < num_ranks && d != rank)
            ll_store(ll_slot(peer_box, parity, rank, prow >> 1), own_bits, tag);
    }
    if (t < kPublishers * 8) {
        const int d = t & 7;
        unsigned bits = 0;
        if (d < num_ranks) {
            if (d == rank) {
                bits = own_bits;
            } else {
                const unsigned long long slot = ll_slot(own_box, parity, d, prow >> 1);
                unsigned long long pk = ll_load(slot);
                int spins = 0;
                while (static_cast<unsigned>(pk >> 32) != tag) {
                    if (++spins > kMaxSpins) {
                        if (status) atomicCAS(status, 0, 1);
                        break;
                    }
                    pk = ll_load(slot);
                }
                bits = static_cast<unsigned>(pk & 0xffffffffull);
            }
        }
        const int lane_base = (t & 31) & ~7;
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const unsigned b = __shfl_sync(0xffffffffu, bits, lane_base + rr);
            if (rr < num_ranks) {
                const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
                acc0 += v.x;
                acc1 += v.y;
            }
        }
        if (d == 0 && x_resid) {
            // The reduced MoE output is a bf16 tensor before the residual add.
            const float o0 = __bfloat162float(__float2bfloat16(acc0));
            const float o1 = __bfloat162float(__float2bfloat16(acc1));
            x_resid[prow] = __float2bfloat16(resid0 + o0);
            x_resid[prow + 1] = __float2bfloat16(resid1 + o1);
        }
    }
    if (threadIdx.x == 0) it_ctr[blockIdx.x] = epoch + 1u;
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

extern "C" long long Qwen35A3bBf16MoeL2LlInboxBytes() {
    return static_cast<long long>(kL2LlInboxBytes);
}

// gamma: fp32 [2048] = 1 + post_attention_layernorm. gate_w: bf16 [257, 2048] (routed rows, then the
// shared-expert gate row). logits: bf16 [264] (normalized). rms_out: fp32 [1].
extern "C" int Qwen35A3bBf16RouterGateLaunch(const void* x, const float* gamma, const void* gate_w,
                                             void* logits, float* rms_out, float eps,
                                             const void* pf_base, long long pf_bytes, int pdl,
                                             void* stream) {
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(kGateWarpCtas), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream),
        RouterGateBf16Kernel, reinterpret_cast<const __nv_bfloat16*>(x), gamma,
        reinterpret_cast<const __nv_bfloat16*>(gate_w), reinterpret_cast<__nv_bfloat16*>(logits),
        rms_out, eps, reinterpret_cast<const char*>(pf_base), pf_bytes));
}

// w13: bf16 [256 experts][256 gate rows | 256 up rows][2048] (this rank's rows); shared_w13: bf16
// [256 gate | 256 up][2048]. h: fp32 [9][256].
extern "C" int Qwen35A3bBf16MoeL1Launch(const void* logits, const float* rms_in, const void* x,
                                        const float* gamma, const void* w13, const void* shared_w13,
                                        float* h, int pdl, void* stream) {
    static bool configured = false;
    if (!configured) {
        const cudaError_t e = cudaFuncSetAttribute(
            MoeL1Bf16Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kL1Smem);
        if (e != cudaSuccess) return static_cast<int>(e);
        configured = true;
    }
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(kL1Ctas), dim3(kL1WThreads), kL1Smem, reinterpret_cast<cudaStream_t>(stream),
        MoeL1Bf16Kernel, reinterpret_cast<const __nv_bfloat16*>(logits), rms_in,
        reinterpret_cast<const __nv_bfloat16*>(x), gamma,
        reinterpret_cast<const __nv_bfloat16*>(w13),
        reinterpret_cast<const __nv_bfloat16*>(shared_w13), h));
}

// w2: bf16 [256 experts][2048][256 columns of this rank]; shared_w2: bf16 [2048][256].
// x_resid += the reduced MoE output (bf16, in place).
extern "C" int Qwen35A3bBf16MoeL2LlLaunch(const void* logits, const float* h, const void* w2,
                                          const void* shared_w2, const void* ll_inbox, int* status,
                                          unsigned* it_ctr, int rank, int num_ranks, void* x_resid,
                                          int pdl, void* stream) {
    static bool configured = false;
    if (!configured) {
        const cudaError_t e = cudaFuncSetAttribute(
            MoeL2LlBf16Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kL2Smem);
        if (e != cudaSuccess) return static_cast<int>(e);
        configured = true;
    }
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(kL2Ctas), dim3(kL2Threads), kL2Smem, reinterpret_cast<cudaStream_t>(stream),
        MoeL2LlBf16Kernel, reinterpret_cast<const __nv_bfloat16*>(logits), h,
        reinterpret_cast<const __nv_bfloat16*>(w2),
        reinterpret_cast<const __nv_bfloat16*>(shared_w2),
        reinterpret_cast<const unsigned long long*>(ll_inbox), status, it_ctr, rank, num_ranks,
        reinterpret_cast<__nv_bfloat16*>(x_resid)));
}

extern "C" const char* qwen3_5_35b_a3b_bf16_moe_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
