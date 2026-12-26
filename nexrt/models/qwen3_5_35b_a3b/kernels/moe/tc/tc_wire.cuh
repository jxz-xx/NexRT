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

// MoE template components: the LL reduce of a CTA's rows over TP ranks, then the residual add.
//
// A CTA's kRows x bM partial sums (value v = r bM + n: row r0 + r of request n) travel as kRows bM / 2
// payloads [bf16 value 2 p | bf16 value 2 p + 1]; a payload rides one 8-byte word [payload | 32-bit
// tag] (8-byte accesses are single-copy atomic, so the tag certifies the payload). Payload p is
// handled by TP consecutive lanes, lane d publishing it to rank d and polling rank d's; the TP
// values then fold in rank order (rank 0's first), and the lane of rank 0 writes
// bf16(residual + bf16(sum)) for both values -- the 1-row wire's arithmetic for any TP <= 8 and bM.
// Inbox per rank: [2 parities][TP sources][kCtas kPayloads payloads]; a CTA's epoch (it_ctr, one
// word per CTA, advanced once per launch) gives the tag and the parity.
#pragma once

#include "tc_shape.cuh"

namespace nexrt::sm90::moe_tc {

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

template <int TP, int bM, int kRows, int kCtas>
struct LlWire {
    static constexpr int kPayloads = kRows * bM / 2;  // per CTA
    static constexpr int kPerSource = kCtas * kPayloads;
    static constexpr unsigned long long kInboxBytes = 2ull * TP * kPerSource * 8ull;
    static constexpr int kLanes = kPayloads * TP;  // (payload, rank) lanes
    static constexpr int kMaxSpins = 1 << 30;
    static_assert(TP == 1 || TP == 2 || TP == 4 || TP == 8, "TP lanes per payload within a warp");
    static_assert((kRows * bM) % 2 == 0, "whole payloads");

    __device__ static __forceinline__ unsigned long long slot(unsigned long long box,
                                                              unsigned parity, int src, int g) {
        return box + ((static_cast<unsigned long long>(parity) * TP + src) * kPerSource + g) * 8ull;
    }

    // All threads call after a barrier that published y_s (the CTA's sums) and res_s (its
    // residuals). peer_box: the inbox of rank threadIdx.x % TP, own_box: this rank's (both loaded
    // in the prologue); x_resid: bf16 [bM][kDim], rows r0 ...
    template <int kDim>
    __device__ static __forceinline__ void reduce(
        const float (&y_s)[kRows][bM], const float (&res_s)[kRows][bM], uint32_t epoch, int r0,
        int rank, int num_ranks, unsigned long long peer_box, unsigned long long own_box,
        int* __restrict__ status, bf16* __restrict__ x_resid) {
        const int t = threadIdx.x;
        const unsigned tag = epoch + 1u, parity = epoch & 1u;
        for (int q0 = 0; q0 < kLanes; q0 += blockDim.x) {
            if (q0 + (t & ~31) >= kLanes) break;  // warp-uniform
            const int q = q0 + t;
            const bool live = q < kLanes;
            const int p = live ? q / TP : 0, d = q % TP;  // d == t % TP: 256 % TP == 0
            const int v0 = 2 * p, v1 = 2 * p + 1;
            const int ra = v0 / bM, na = v0 % bM, rb = v1 / bM, nb = v1 % bM;
            const __nv_bfloat162 own = __floats2bfloat162_rn(y_s[ra][na], y_s[rb][nb]);
            const unsigned own_bits = *reinterpret_cast<const unsigned*>(&own);
            const int g = blockIdx.x * kPayloads + p;
            unsigned bits = own_bits;
            if (live && d < num_ranks && d != rank) {
                ll_store(slot(peer_box, parity, rank, g), own_bits, tag);
                const unsigned long long s = slot(own_box, parity, d, g);
                unsigned long long pk = ll_load(s);
                int spins = 0;
                while (static_cast<unsigned>(pk >> 32) != tag) {
                    if (++spins > kMaxSpins) {
                        if (status) atomicCAS(status, 0, 1);
                        break;
                    }
                    pk = ll_load(s);
                }
                bits = static_cast<unsigned>(pk & 0xffffffffull);
            }
            const int lane_base = (t & 31) & ~(TP - 1);
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int rr = 0; rr < TP; ++rr) {
                const unsigned b = __shfl_sync(0xffffffffu, bits, lane_base + rr);
                if (rr < num_ranks) {
                    const float2 f =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
                    s0 = rr == 0 ? f.x : s0 + f.x;
                    s1 = rr == 0 ? f.y : s1 + f.y;
                }
            }
            if (live && d == 0) {
                x_resid[na * kDim + r0 + ra] = __float2bfloat16(res_s[ra][na] + round_bf16(s0));
                x_resid[nb * kDim + r0 + rb] = __float2bfloat16(res_s[rb][nb] + round_bf16(s1));
            }
        }
    }

    // reduce in two passes for kThreads threads: every (payload, rank) lane publishes first, then
    // every lane polls -- one wire round trip however many lanes each thread holds (reduce takes one
    // per pass of the block over the lanes). The same sums and stores.
    template <int kDim, int kThreads>
    __device__ static __forceinline__ void reduce2(
        const float (&y_s)[kRows][bM], const float (&res_s)[kRows][bM], uint32_t epoch, int r0,
        int rank, int num_ranks, unsigned long long peer_box, unsigned long long own_box,
        int* __restrict__ status, bf16* __restrict__ x_resid, int blk) {
        constexpr int kIt = (kLanes + kThreads - 1) / kThreads;
        static_assert(kThreads % TP == 0, "a thread's rank lane is threadIdx.x % TP");
        const int t = threadIdx.x;
        const unsigned tag = epoch + 1u, parity = epoch & 1u;
        const int d = t % TP;
        unsigned own_bits[kIt];
#pragma unroll
        for (int it = 0; it < kIt; ++it) {
            const int q = it * kThreads + t;
            const int p = q < kLanes ? q / TP : 0;
            const int v0 = 2 * p, v1 = 2 * p + 1;
            const __nv_bfloat162 own =
                __floats2bfloat162_rn(y_s[v0 / bM][v0 % bM], y_s[v1 / bM][v1 % bM]);
            own_bits[it] = *reinterpret_cast<const unsigned*>(&own);
            if (q < kLanes && d < num_ranks && d != rank)
                ll_store(slot(peer_box, parity, rank, blk * kPayloads + p), own_bits[it], tag);
        }
#pragma unroll
        for (int it = 0; it < kIt; ++it) {
            if (it * kThreads + (t & ~31) >= kLanes) break;  // warp-uniform
            const int q = it * kThreads + t;
            const bool live = q < kLanes;
            const int p = live ? q / TP : 0;
            unsigned bits = own_bits[it];
            if (live && d < num_ranks && d != rank) {
                const unsigned long long s = slot(own_box, parity, d, blk * kPayloads + p);
                unsigned long long pk = ll_load(s);
                int spins = 0;
                while (static_cast<unsigned>(pk >> 32) != tag) {
                    if (++spins > kMaxSpins) {
                        if (status) atomicCAS(status, 0, 1);
                        break;
                    }
                    pk = ll_load(s);
                }
                bits = static_cast<unsigned>(pk & 0xffffffffull);
            }
            const int lane_base = (t & 31) & ~(TP - 1);
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int rr = 0; rr < TP; ++rr) {
                const unsigned b = __shfl_sync(0xffffffffu, bits, lane_base + rr);
                if (rr < num_ranks) {
                    const float2 f =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
                    s0 = rr == 0 ? f.x : s0 + f.x;
                    s1 = rr == 0 ? f.y : s1 + f.y;
                }
            }
            if (live && d == 0) {
                const int v0 = 2 * p, v1 = 2 * p + 1;
                const int ra = v0 / bM, na = v0 % bM, rb = v1 / bM, nb = v1 % bM;
                x_resid[na * kDim + r0 + ra] = __float2bfloat16(res_s[ra][na] + round_bf16(s0));
                x_resid[nb * kDim + r0 + rb] = __float2bfloat16(res_s[rb][nb] + round_bf16(s1));
            }
        }
    }
};

}  // namespace nexrt::sm90::moe_tc
