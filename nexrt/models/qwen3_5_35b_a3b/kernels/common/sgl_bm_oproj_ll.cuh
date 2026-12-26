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

// Output projection of the M-row step (M = 2..4, common/sgl_bm.cuh), reduced across the TP=2 ranks
// through LL peer inboxes, residual add fused: the 1-row o_proj (bf16_oproj_ll.cuh) with the M
// requests' rows side by side. 128 CTAs x 8 warps; warp w of CTA c owns output rows r0 = 8c + w and
// r1 = r0 + 1024 and keeps their weights in registers (loaded in the PDL prologue, as the 1-row
// kernel); after the wait the CTA stages the M requests' inputs (the Staging policy), every warp
// dots its two rows with all M, and the rank partials -- bf16 values, as in the 1-row kernel --
// cross the wire as M packets per warp, two bf16 each (SglBmWire): per row the requests in pairs
// [r: request 2k | request 2k + 1], then for odd M the last request of both rows [request M - 1:
// r0 | r1]. M = 2: [r0: 0 | 1], [r1: 0 | 1] (the 1-row kernel's packet count and inbox layout); M =
// 3: + [2: r0 | r1]; M = 4: [r0: 0 | 1], [r0: 2 | 3], [r1: 0 | 1], [r1: 2 | 3]. Each row and request
// sums the ranks in the 1-row kernel's shuffle-tree order: per request the result is bitwise the
// 1-row o_proj's on the same input. Inbox per rank: [2 parities][kMaxRanks sources][M packets][1024
// warps] packets.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bm
#endif

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "oproj_common.cuh"
#include "pdl.cuh"
#include "sgl_bm.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
constexpr int kBmOProjTiles = kLocal / 128;  // 16 column tiles of 128
constexpr int kBmRowStride = 2048;           // x_resid / staging inputs: [4][2048]

// The wire of one warp's two rows x M requests: M packets of two bf16.
template <int M>
struct SglBmWire {
    static constexpr int kPkts = M;           // packets per warp
    static constexpr int kPairs = M / 2;      // packets per row holding a pair of requests
    static constexpr bool kOdd = M % 2 != 0;  // + one packet with the last request of both rows
    static constexpr int kRowPkts = kPairs + (kOdd ? 1 : 0);  // packets a row's combine reads
    // Packet k (< kRowPkts) of row hi: its pairs, then the shared odd packet.
    __device__ static constexpr int row_pkt(bool hi, int k) {
        return k < kPairs ? (hi ? kPairs : 0) + k : 2 * kPairs;
    }
    static constexpr unsigned long long kInboxBytes = 2ull * kMaxRanks * kPkts * (kDim / 2) * 8ull;
};

__device__ __forceinline__ float bm_dot_x4_wbf16x4(float4 x, uint2 w) {
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    return x.x * a.x + x.y * a.y + x.z * b.x + x.w * b.y;
}

__device__ __forceinline__ float bm_round_bf16(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

// Packet p (< M) of warp row0 (< 1024) from rank src. M = 2: the 1-row ll_slot of row r_p.
template <int M>
__device__ __forceinline__ unsigned long long bm_ll_slot(unsigned long long box, unsigned parity,
                                                         int src, int p, int row0) {
    return box +
           (((static_cast<unsigned long long>(parity) * kMaxRanks + src) * M + p) * (kDim / 2) +
            row0) *
               8ull;
}

// LL publish + combine of one warp's two rows for the M requests. v[r][n]: row r (0: row0, 1:
// row1), request n. Publish: lanes 8 p .. 8 p + 7 send packet p to rank lane & 7 (no self packet).
// Combine: lanes 0..7 (row0) and 16..23 (row1) each take one source rank (the row's packets), then
// fold each request with the 1-row kernel's fixed shuffle tree.
template <int M>
__device__ __forceinline__ void bm_ll_oproj_reduce(const float (&v)[2][M], int row0, int row1,
                                                   int lane, int rank, int num_ranks, unsigned tag,
                                                   unsigned parity, unsigned long long peer_box,
                                                   unsigned long long own_box,
                                                   __nv_bfloat16* __restrict__ x_resid,
                                                   int* __restrict__ status) {
    using W = SglBmWire<M>;
    __nv_bfloat162 own[W::kPkts];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int k = 0; k < W::kPairs; ++k)
            own[r * W::kPairs + k] = __floats2bfloat162_rn(v[r][2 * k], v[r][2 * k + 1]);
    if constexpr (W::kOdd) own[2 * W::kPairs] = __floats2bfloat162_rn(v[0][M - 1], v[1][M - 1]);
    if (lane < 8 * W::kPkts) {
        const int dst = lane & 7, p = lane >> 3;
        if (dst < num_ranks && dst != rank) {
            ll_store_pkt(bm_ll_slot<M>(peer_box, parity, rank, p, row0),
                         *reinterpret_cast<const unsigned*>(&own[p]), tag);
        }
    }
    const int r = lane & 15;
    if (r < 8) {
        const bool hi = lane >= 16;
        const int row = hi ? row1 : row0;
        float resid[M] = {};  // before the poll
        if (r == 0) {
#pragma unroll
            for (int n = 0; n < M; ++n)
                resid[n] = __bfloat162float(x_resid[n * kBmRowStride + row]);
        }
        float s[M] = {};
        if (r < num_ranks) {
            unsigned bits[W::kRowPkts];  // the row's packets
            if (r == rank) {
#pragma unroll
                for (int k = 0; k < W::kRowPkts; ++k)
                    bits[k] = *reinterpret_cast<const unsigned*>(&own[W::row_pkt(hi, k)]);
            } else {
#pragma unroll
                for (int k = 0; k < W::kRowPkts; ++k) {
                    const unsigned long long slot =
                        bm_ll_slot<M>(own_box, parity, r, W::row_pkt(hi, k), row0);
                    unsigned long long pk = ll_load_pkt(slot);
                    int spins = 0;
                    while (static_cast<unsigned>(pk >> 32) != tag) {
                        if (++spins > kMaxSpins) {
                            if (status) atomicCAS(status, 0, 1);
                            break;
                        }
                        pk = ll_load_pkt(slot);
                    }
                    bits[k] = static_cast<unsigned>(pk & 0xffffffffull);
                }
            }
#pragma unroll
            for (int k = 0; k < W::kPairs; ++k) {
                const float2 f =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits[k]));
                s[2 * k] = f.x;
                s[2 * k + 1] = f.y;
            }
            if constexpr (W::kOdd) {
                const float2 f =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits[W::kPairs]));
                s[M - 1] = hi ? f.y : f.x;
            }
        }
#pragma unroll
        for (int delta = 4; delta > 0; delta >>= 1) {
#pragma unroll
            for (int n = 0; n < M; ++n) s[n] += __shfl_down_sync(0x00ff00ffu, s[n], delta);
        }
        if (r == 0) {
#pragma unroll
            for (int n = 0; n < M; ++n)
                x_resid[n * kBmRowStride + row] = __float2bfloat16(resid[n] + bm_round_bf16(s[n]));
        }
    }
}

// Staging policy contract: Staging::Prologue p(args, tid) loads everything that is not the
// immediate predecessor's output; p.stage(args, x_eff, tid, warp, lane) fills x_eff[M][kLocal]
// (the M requests) after the wait.
template <int M, class Staging, bool kWaitPf>
__device__ __forceinline__ void bm_oproj_ll_body(const typename Staging::Args& args,
                                                 const __nv_bfloat16* __restrict__ W,
                                                 const unsigned long long* __restrict__ ll_inbox,
                                                 int* __restrict__ status,
                                                 unsigned* __restrict__ it_ctr, int rank,
                                                 int num_ranks, __nv_bfloat16* __restrict__ x_resid,
                                                 const char* __restrict__ pf_base, long pf_bytes) {
    constexpr int kNumThreads = 256;
    __shared__ __align__(16) float x_eff[M * kLocal];
    __shared__ uint32_t cta_epoch;
    const int local_warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 8 + local_warp;
    const int row1 = row0 + kDim / 2;
    if (threadIdx.x == 0) cta_epoch = it_ctr[blockIdx.x];

    typename Staging::Prologue pro(args, threadIdx.x);
    const __nv_bfloat16* w0 = W + static_cast<size_t>(row0) * kLocal;
    const __nv_bfloat16* w1 = W + static_cast<size_t>(row1) * kLocal;
    uint2 wreg0[kBmOProjTiles], wreg1[kBmOProjTiles];
#pragma unroll
    for (int tile = 0; tile < kBmOProjTiles; ++tile) {
        const int k = tile * 128 + lane * 4;
        wreg0[tile] = *reinterpret_cast<const uint2*>(w0 + k);
        wreg1[tile] = *reinterpret_cast<const uint2*>(w1 + k);
    }
    const unsigned long long peer_box = ll_inbox[lane & 7];
    const unsigned long long own_box = ll_inbox[rank];
    NEXRT_PDL_WAIT_AFTER(wreg0[0].x ^ wreg1[kBmOProjTiles - 1].y ^ pro.dep());
    NEXRT_PDL_TRIGGER();

    pro.stage(args, x_eff, threadIdx.x, local_warp, lane);
    __syncthreads();  // publishes x_eff and cta_epoch

    float acc[2][M];  // [row][request]
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int n = 0; n < M; ++n) acc[r][n] = 0.0f;
#pragma unroll
    for (int tile = 0; tile < kBmOProjTiles; ++tile) {
#pragma unroll
        for (int n = 0; n < M; ++n) {
            const float4 xa =
                *reinterpret_cast<const float4*>(x_eff + n * kLocal + tile * 128 + lane * 4);
            acc[0][n] += bm_dot_x4_wbf16x4(xa, wreg0[tile]);
            acc[1][n] += bm_dot_x4_wbf16x4(xa, wreg1[tile]);
        }
    }
    float v[2][M];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int n = 0; n < M; ++n) v[r][n] = __shfl_sync(0xffffffffu, warp_sum(acc[r][n]), 0);
    const uint32_t epoch = cta_epoch;
    if constexpr (kWaitPf) {  // L2-warm the consumer's weights under the peer wait
        if (pf_base != nullptr) {
            const long lines = pf_bytes >> 7;
            for (long l = blockIdx.x * static_cast<long>(kNumThreads) + threadIdx.x; l < lines;
                 l += 128L * kNumThreads) {
                asm volatile("prefetch.global.L2 [%0];" ::"l"(pf_base + (l << 7)));
            }
        }
    }
    bm_ll_oproj_reduce<M>(v, row0, row1, lane, rank, num_ranks, epoch + 1u, epoch & 1u, peer_box,
                          own_box, x_resid, status);
    if (threadIdx.x == 0) it_ctr[blockIdx.x] = epoch + 1u;
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
