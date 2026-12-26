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

// 1-batch output projection of one qwen3_5_35b_a3b TP=2 rank with BF16 weights, reduced across the
// ranks through the LL peer inboxes (oproj_common.cuh), residual add fused.
//
// 128 CTAs x 8 warps; warp w of CTA c owns output rows r0 = 8c + w and r1 = r0 + 1024. Each lane
// keeps its 4-column slice of all 16 128-column tiles of both rows in registers (two 8-byte loads
// per tile), loaded in the PDL prologue. After the wait the CTA stages its kLocal inputs (the
// Staging policy: GDN gated RMSNorm or attention sigmoid gate), then every warp reduces its two
// rows. The rank partials cross the wire as bf16 values (the projection's bf16 output) and the
// reduced sum is a bf16 tensor before the residual add.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "oproj_common.cuh"
#include "pdl.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
constexpr int kOProjTiles = kLocal / 128;  // 16 column tiles of 128

__device__ __forceinline__ float dot_x4_wbf16x4(float4 x, uint2 w) {
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    return x.x * a.x + x.y * a.y + x.z * b.x + x.w * b.y;
}

__device__ __forceinline__ float round_bf16(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

// LL publish + combine of one warp's two rows, with bf16 wire values and a bf16 reduced sum.
// Publish as in ll_oproj_publish; combine: lanes 0..7 (row0) and 16..23 (row1) each take one source
// rank, then fold with a fixed shuffle tree, so the sums are bit-identical on every rank.
__device__ __forceinline__ void ll_bf16_oproj_reduce(
    float v0, float v1, int row0, int row1, int lane, int rank, int num_ranks, unsigned tag,
    unsigned parity, unsigned long long peer_box, unsigned long long own_box,
    __nv_bfloat16* __restrict__ x_resid, int* __restrict__ status) {
    v0 = round_bf16(v0);
    v1 = round_bf16(v1);
    ll_oproj_publish(v0, v1, row0, row1, lane, rank, num_ranks, tag, parity, peer_box);
    const int r = lane & 15;
    if (r < 8) {
        const bool hi = lane >= 16;
        const int row = hi ? row1 : row0;
        const float resid = (r == 0) ? __bfloat162float(x_resid[row]) : 0.0f;  // before the poll
        float v = 0.0f;
        if (r < num_ranks) {
            if (r == rank) {
                v = hi ? v1 : v0;
            } else {
                const unsigned long long slot = ll_slot(own_box, parity, r, row);
                unsigned long long pk = ll_load_pkt(slot);
                int spins = 0;
                while (static_cast<unsigned>(pk >> 32) != tag) {
                    if (++spins > kMaxSpins) {
                        if (status) atomicCAS(status, 0, 1);
                        break;
                    }
                    pk = ll_load_pkt(slot);
                }
                v = __uint_as_float(static_cast<unsigned>(pk & 0xffffffffull));
            }
        }
#pragma unroll
        for (int delta = 4; delta > 0; delta >>= 1) v += __shfl_down_sync(0x00ff00ffu, v, delta);
        if (r == 0) x_resid[row] = __float2bfloat16(resid + round_bf16(v));
    }
}

// Staging policy contract: Staging::Prologue p(args, tid) loads everything that is not the
// immediate predecessor's output; p.stage(x_eff, tid) fills x_eff[kLocal] after the wait.
template <class Staging, bool kWaitPf>
__device__ __forceinline__ void oproj_ll_bf16_body(
    const typename Staging::Args& args, const __nv_bfloat16* __restrict__ W,
    const unsigned long long* __restrict__ ll_inbox, int* __restrict__ status,
    unsigned* __restrict__ it_ctr, int rank, int num_ranks, __nv_bfloat16* __restrict__ x_resid,
    const char* __restrict__ pf_base, long pf_bytes) {
    constexpr int kNumThreads = 256;
    __shared__ __align__(16) float x_eff[kLocal];
    __shared__ uint32_t cta_epoch;
    const int local_warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 8 + local_warp;
    const int row1 = row0 + kDim / 2;
    if (threadIdx.x == 0) cta_epoch = it_ctr[blockIdx.x];

    typename Staging::Prologue pro(args, threadIdx.x);
    const __nv_bfloat16* w0 = W + static_cast<size_t>(row0) * kLocal;
    const __nv_bfloat16* w1 = W + static_cast<size_t>(row1) * kLocal;
    uint2 wreg0[kOProjTiles], wreg1[kOProjTiles];
#pragma unroll
    for (int tile = 0; tile < kOProjTiles; ++tile) {
        const int k = tile * 128 + lane * 4;
        wreg0[tile] = *reinterpret_cast<const uint2*>(w0 + k);
        wreg1[tile] = *reinterpret_cast<const uint2*>(w1 + k);
    }
    const unsigned long long peer_box = ll_inbox[lane & 7];
    const unsigned long long own_box = ll_inbox[rank];
    NEXRT_PDL_WAIT_AFTER(wreg0[0].x ^ wreg1[kOProjTiles - 1].y ^ pro.dep());
    NEXRT_PDL_TRIGGER();

    pro.stage(args, x_eff, threadIdx.x, local_warp, lane);
    __syncthreads();  // publishes x_eff and cta_epoch

    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
    for (int tile = 0; tile < kOProjTiles; ++tile) {
        const float4 x4 = *reinterpret_cast<const float4*>(x_eff + tile * 128 + lane * 4);
        acc0 += dot_x4_wbf16x4(x4, wreg0[tile]);
        acc1 += dot_x4_wbf16x4(x4, wreg1[tile]);
    }
    const float v0 = __shfl_sync(0xffffffffu, warp_sum(acc0), 0);
    const float v1 = __shfl_sync(0xffffffffu, warp_sum(acc1), 0);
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
    ll_bf16_oproj_reduce(v0, v1, row0, row1, lane, rank, num_ranks, epoch + 1u, epoch & 1u,
                         peer_box, own_box, x_resid, status);
    if (threadIdx.x == 0) it_ctr[blockIdx.x] = epoch + 1u;
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
