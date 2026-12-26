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

// Four-row output projection of one TP=2 rank (the M=4 verify unit), reduced across the ranks
// through LL peer inboxes, residual add fused: x[n] += bf16(sum_ranks bf16(W x_eff[n])), n < 4.
//
// 128 CTAs: CTA c owns output rows [16 c, 16 c + 16) -- one 16-row tile of the [2048, 2048] weight
// (64 KiB), bulk-copied into a padded shared-memory tile in the PDL prologue. After the wait the
// Staging policy writes the four bf16 input rows x_eff[n] (GDN gated RMSNorm, or attention output x
// sigmoid(gate)), each warp runs its 256-column K slice on the tensor cores (sgl_m4_gemv.cuh), the
// slices sum in warp order, and the 64 (row, position) values round to bf16. Threads 0..31 then own
// (row r = t >> 1, positions 2 (t & 1), 2 (t & 1) + 1): one 8-byte LL packet [bf16x2 | tag] to the
// peer, a poll of the peer's packet for the same pair, the sum in rank order (rank 0 + rank 1, the
// same on both ranks) rounded to bf16, and the residual add (the residual read before the poll).
// Inbox per rank: [2 parities][kMaxRanks sources][2048 rows][2 pairs] packets.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY m4
#endif

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "sgl_m4_gemv.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

constexpr int kM4ODim = 2048;    // output rows
constexpr int kM4OLocal = 2048;  // this rank's input columns
constexpr int kM4OCtas = kM4ODim / kM4Tile;  // 128
constexpr int kM4OMaxRanks = 8;
constexpr int kM4OMaxSpins = 1 << 30;
constexpr unsigned long long kM4OInboxBytes = 2ull * kM4OMaxRanks * kM4ODim * 2 * 8ull;

using M4OGeom = M4Geom<kM4OLocal>;
constexpr int kM4OSmem = M4OGeom::kStageBytes + M4OGeom::kXnBytes + M4OGeom::kPartBytes;

__device__ __forceinline__ float m4o_round_bf16(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

__device__ __forceinline__ unsigned long long m4o_slot(unsigned long long box, unsigned parity,
                                                       int src, int row, int pair) {
    return box +
           (((static_cast<unsigned long long>(parity) * kM4OMaxRanks + src) * kM4ODim + row) * 2 +
            pair) *
               8ull;
}

__device__ __forceinline__ void m4o_store(unsigned long long address, unsigned payload,
                                          unsigned tag) {
    const unsigned long long v = (static_cast<unsigned long long>(tag) << 32) | payload;
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(address), "l"(v) : "memory");
}

__device__ __forceinline__ unsigned long long m4o_load(unsigned long long address) {
    unsigned long long v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(address) : "memory");
    return v;
}

// Staging contract: Staging::Args; static void stage(const Args&, __nv_bfloat16* xs) writes the
// four bf16 input rows xs[n][2048] (all 256 threads, after the PDL wait; ends with no barrier).
template <class Staging>
__global__ __launch_bounds__(kM4Threads, 2) void SglM4OProjKernel(
    const typename Staging::Args args, const __nv_bfloat16* __restrict__ W,
    const unsigned long long* __restrict__ ll_inbox, int* __restrict__ status,
    unsigned* __restrict__ it_ctr, int rank, int num_ranks, __nv_bfloat16* __restrict__ x_resid) {
    using G = M4OGeom;
    extern __shared__ __align__(128) unsigned char o_smem[];
    unsigned char* tile_s = o_smem;
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(o_smem + G::kStageBytes);
    float* part_s = reinterpret_cast<float*>(o_smem + G::kStageBytes + G::kXnBytes);
    __shared__ __align__(8) uint64_t bar;
    __shared__ uint32_t cta_epoch;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r0 = blockIdx.x * kM4Tile;

    if (t == 0) bulk_bar_init(&bar);
    __syncthreads();
    if (warp == 0) {  // PDL prologue: the CTA's 16 weight rows
        if (lane == 0) bulk_bar_expect(&bar, kM4Tile * G::kRowBytes);
        __syncwarp();
        if (lane < kM4Tile) {
            bulk_g2s(tile_s + lane * G::kRowStride, W + static_cast<size_t>(r0 + lane) * kM4OLocal,
                     G::kRowBytes, &bar);
        }
    }
    const unsigned long long peer_box = ll_inbox[rank ^ 1];
    const unsigned long long own_box = ll_inbox[rank];
    NEXRT_PDL_WAIT();
    NEXRT_PDL_TRIGGER();
    // The epoch after the wait: the previous launch on this wire may be the immediate predecessor.
    if (t == 0) cta_epoch = it_ctr[blockIdx.x];
    Staging::stage(args, xs);
    __syncthreads();

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const int g = lane >> 2, tq = lane & 3;
        const uint32_t base = smem_u32(tile_s) + static_cast<uint32_t>(lane & 15) * G::kRowStride +
                              static_cast<uint32_t>(lane >> 4) * 16u +
                              static_cast<uint32_t>(warp * (kM4OLocal / kM4Warps)) * 2u;
        bulk_bar_wait(&bar, 0);
#pragma unroll
        for (int s = 0; s < G::kSteps; ++s) {
            const int k0 = warp * (kM4OLocal / kM4Warps) + s * 16 + 2 * tq;
            uint32_t b0 = 0u, b1 = 0u;
            if (g < kM4) {
                b0 = *reinterpret_cast<const uint32_t*>(xs + g * kM4OLocal + k0);
                b1 = *reinterpret_cast<const uint32_t*>(xs + g * kM4OLocal + k0 + 8);
            }
            uint32_t a0, a1, a2, a3;
            m4_ldmatrix_x4(base + s * 32u, a0, a1, a2, a3);
            m4_mma(c, a0, a1, a2, a3, b0, b1);
        }
        float* part = part_s + warp * (kM4Tile * kM4);
        if (tq < 2) {
            *reinterpret_cast<float2*>(part + g * kM4 + 2 * tq) = make_float2(c[0], c[1]);
            *reinterpret_cast<float2*>(part + (g + 8) * kM4 + 2 * tq) = make_float2(c[2], c[3]);
        }
    }
    __syncthreads();
    if (t < 2 * kM4Tile) {
        const int r = t >> 1, pr = t & 1, row = r0 + r;
        float y0 = 0.0f, y1 = 0.0f;
#pragma unroll
        for (int w = 0; w < kM4Warps; ++w) {
            const float2 v =
                *reinterpret_cast<const float2*>(part_s + w * (kM4Tile * kM4) + r * kM4 + 2 * pr);
            y0 += v.x;
            y1 += v.y;
        }
        const __nv_bfloat162 own = __floats2bfloat162_rn(y0, y1);
        const unsigned own_bits = *reinterpret_cast<const unsigned*>(&own);
        const uint32_t epoch = cta_epoch;
        const unsigned tag = epoch + 1u, parity = epoch & 1u;
        // residual first: no dependent load after the poll
        const float res0 = __bfloat162float(x_resid[(2 * pr) * kM4ODim + row]);
        const float res1 = __bfloat162float(x_resid[(2 * pr + 1) * kM4ODim + row]);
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
        const float2 peer = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&peer_bits));
        const float2 lo = rank == 0 ? mine : peer, hi = rank == 0 ? peer : mine;
        const float s0 = num_ranks > 1 ? lo.x + hi.x : mine.x;
        const float s1 = num_ranks > 1 ? lo.y + hi.y : mine.y;
        x_resid[(2 * pr) * kM4ODim + row] = __float2bfloat16(res0 + m4o_round_bf16(s0));
        x_resid[(2 * pr + 1) * kM4ODim + row] = __float2bfloat16(res1 + m4o_round_bf16(s1));
    }
    if (t == 0) it_ctr[blockIdx.x] = cta_epoch + 1u;
}

template <class Staging>
inline cudaError_t sgl_m4_oproj_launch(const typename Staging::Args& args, const void* W,
                                       const void* ll_inbox, int* status, unsigned* it_ctr,
                                       int rank, int num_ranks, void* x_resid, int pdl,
                                       void* stream) {
    static bool init = false;
    if (!init) {
        const cudaError_t e = cudaFuncSetAttribute(
            SglM4OProjKernel<Staging>, cudaFuncAttributeMaxDynamicSharedMemorySize, kM4OSmem);
        if (e != cudaSuccess) return e;
        init = true;
    }
    if (num_ranks < 1 || num_ranks > 2) return cudaErrorInvalidValue;
    return NexrtLaunchKernel(pdl != 0, dim3(kM4OCtas), dim3(kM4Threads), kM4OSmem,
                             static_cast<cudaStream_t>(stream), SglM4OProjKernel<Staging>, args,
                             static_cast<const __nv_bfloat16*>(W),
                             static_cast<const unsigned long long*>(ll_inbox), status, it_ctr,
                             rank, num_ranks, static_cast<__nv_bfloat16*>(x_resid));
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
