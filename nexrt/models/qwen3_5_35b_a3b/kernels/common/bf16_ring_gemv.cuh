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

// Ring-streamed 1-batch projection of a qwen3_5_35b_a3b TP=2 rank with BF16 weights and the RMS norm
// applied to the activation in-kernel: y_r = W_r . xn, xn = bf16(x * rsqrt(mean(x^2) + eps) * gamma),
// over 2048-wide rows. The layer's first projection (GDN in_proj, attention QKV) follows the MoE L2,
// whose CTA leaves room for one of these per SM, so the rows stream while the L2 still runs.
//
// One CTA per SM; CTA c owns rows [c R / n, (c + 1) R / n). The rows are bulk-copied into a
// shared-memory ring: the first kRingPrologueRows in the PDL prologue (deeper prologues slow the
// L2's LL exchange more than they gain), the rest of the ring right after the wait, one copy per
// thread. The CTA normalizes x once (staged in shared memory); warp w takes rows w, w + 8, ...:
// lane l dots the 64 values j * 256 + 8 l + e (j, e < 8) in a fixed fmaf order and a butterfly sum
// finishes the row; a consumed slot is refilled with the CTA's next row. Every fill has its own
// mbarrier, each completing exactly once: a refill on the slot's first barrier would be waited on
// with parity 1, which try_wait reports complete while the slot's first fill is still in flight.
// Lane j of warp w then runs the policy's epilogue for row w + 8 j with inputs it loaded in the
// prologue.
//
// Policy contract:
//   static constexpr int kRows;
//   struct Args { const __nv_bfloat16* x; const float* gamma; float eps; ... };
//   static const __nv_bfloat16* row(const Args&, int r);               // weight row r
//   struct Lane { Lane(const Args&, int r, bool live); unsigned dep() const; };  // epilogue inputs
//   static void finish(const Args&, int r, float y, const Lane&);      // epilogue of row r
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "bulk_copy.cuh"
#include "pdl.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

constexpr int kRingHidden = 2048;
constexpr int kRingStages = 34;
constexpr int kRingPrologueRows = 24;
constexpr int kRingThreads = 256;
constexpr int kRingWarps = kRingThreads / 32;
constexpr int kRingRowsPerWarp = 6;
constexpr uint32_t kRingRowBytes = kRingHidden * 2;
constexpr int kRingSmem = kRingStages * kRingRowBytes + kRingHidden * 2;  // ring + xn
static_assert(kRingWarps * kRingRowsPerWarp <= 2 * kRingStages,
              "a ring slot holds at most two rows");
static_assert(kRingHidden == kRingThreads * 8, "one 16-byte x vector per thread");

__device__ __forceinline__ float ring_warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ void ring_unpack8(uint4 raw, float* out) {
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 v = __bfloat1622float2(pairs[i]);
        out[2 * i] = v.x;
        out[2 * i + 1] = v.y;
    }
}

__device__ __forceinline__ void ring_issue(unsigned char* ring, uint64_t* bar, int slot,
                                           const __nv_bfloat16* src) {
    bulk_bar_expect(&bar[slot], kRingRowBytes);
    bulk_g2s(ring + slot * kRingRowBytes, src, kRingRowBytes, &bar[slot]);
}

template <class Policy>
__global__ __launch_bounds__(kRingThreads,
                             1) void RingGemvBf16Kernel(const typename Policy::Args a) {
    extern __shared__ __align__(128) unsigned char ring_smem[];
    __nv_bfloat16* xn_s = reinterpret_cast<__nv_bfloat16*>(ring_smem + kRingStages * kRingRowBytes);
    __shared__ __align__(8) uint64_t bar[2 * kRingStages];  // [first fill | refill][slot]
    __shared__ float ss_part[kRingWarps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r_begin =
        static_cast<int>(static_cast<long long>(blockIdx.x) * Policy::kRows / gridDim.x);
    const int rows =
        static_cast<int>(static_cast<long long>(blockIdx.x + 1) * Policy::kRows / gridDim.x) -
        r_begin;
    const int ring_rows = rows < kRingStages ? rows : kRingStages;

    // PDL prologue: barriers, gamma, the epilogue inputs of lane j's row, the first ring rows.
    if (threadIdx.x == 0) {
        for (int s = 0; s < 2 * kRingStages; ++s) {
            asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(smem_u32(&bar[s])) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    const float4 ga = reinterpret_cast<const float4*>(a.gamma)[threadIdx.x * 2];
    const float4 gb = reinterpret_cast<const float4*>(a.gamma)[threadIdx.x * 2 + 1];
    const int my_local = warp + kRingWarps * lane;
    const bool my_live = lane < kRingRowsPerWarp && my_local < rows;
    const typename Policy::Lane my(a, r_begin + my_local, my_live);
    __syncthreads();  // the barriers are initialized
    if (threadIdx.x < ring_rows && threadIdx.x < kRingPrologueRows) {
        ring_issue(ring_smem, bar, threadIdx.x, Policy::row(a, r_begin + threadIdx.x));
    }
    NEXRT_PDL_WAIT_AFTER(__float_as_uint(ga.x) ^ __float_as_uint(gb.w) ^ my.dep());
    NEXRT_PDL_TRIGGER();
    // x first, so it does not queue behind the ring's post-wait copies.
    const uint4 x_raw = *reinterpret_cast<const uint4*>(a.x + threadIdx.x * 8);
    if (kRingPrologueRows + static_cast<int>(threadIdx.x) < ring_rows) {
        const int i = kRingPrologueRows + threadIdx.x;
        ring_issue(ring_smem, bar, i, Policy::row(a, r_begin + i));
    }

    {  // xn = bf16(x * rms * gamma); thread t owns x[8 t, 8 t + 8)
        float xf[8];
        ring_unpack8(x_raw, xf);
        float ss = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) ss = fmaf(xf[e], xf[e], ss);
        ss = ring_warp_sum(ss);
        if (lane == 0) ss_part[warp] = ss;
        __syncthreads();
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kRingWarps; ++w) total += ss_part[w];  // fixed order
        const float rms = rsqrtf(total * (1.0f / kRingHidden) + a.eps);
        const float gs[8] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
        __align__(16) __nv_bfloat16 xn[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) xn[e] = __float2bfloat16(xf[e] * rms * gs[e]);
        *reinterpret_cast<uint4*>(xn_s + threadIdx.x * 8) = *reinterpret_cast<const uint4*>(xn);
    }
    __syncthreads();
    float xv[64];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        ring_unpack8(*reinterpret_cast<const uint4*>(xn_s + j * 256 + lane * 8), xv + 8 * j);
    }

    float acc[kRingRowsPerWarp];
#pragma unroll
    for (int jj = 0; jj < kRingRowsPerWarp; ++jj) {
        const int i = warp + kRingWarps * jj;
        acc[jj] = 0.0f;
        if (i < rows) {
            const int slot = i < kRingStages ? i : i - kRingStages;
            bulk_bar_wait(&bar[i], 0u);  // bar[kRingStages + slot] for a refilled row
            const __nv_bfloat16* wrow =
                reinterpret_cast<const __nv_bfloat16*>(ring_smem + slot * kRingRowBytes);
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float wf[8];
                ring_unpack8(*reinterpret_cast<const uint4*>(wrow + j * 256 + lane * 8), wf);
#pragma unroll
                for (int e = 0; e < 8; ++e) d = fmaf(xv[8 * j + e], wf[e], d);
            }
            acc[jj] = ring_warp_sum(d);
            if (i + kRingStages < rows) {  // refill the slot with the CTA's next row
                __syncwarp();
                if (lane == 0) {
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    ring_issue(ring_smem, bar + kRingStages, slot,
                               Policy::row(a, r_begin + i + kRingStages));
                }
            }
        }
    }
    float y = 0.0f;
#pragma unroll
    for (int jj = 0; jj < kRingRowsPerWarp; ++jj) {
        if (lane == jj) y = acc[jj];
    }
    if (my_live) Policy::finish(a, r_begin + my_local, y, my);
}

// One CTA per SM (at least enough CTAs for kRingRowsPerWarp rows per warp).
template <class Policy>
inline cudaError_t ring_gemv_launch(const typename Policy::Args& a, int pdl, void* stream) {
    static int num_ctas = 0;
    if (num_ctas == 0) {
        constexpr int kMinCtas =
            (Policy::kRows + kRingWarps * kRingRowsPerWarp - 1) / (kRingWarps * kRingRowsPerWarp);
        int device = 0, sms = 0;
        cudaError_t e = cudaGetDevice(&device);
        if (e == cudaSuccess)
            e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        if (e == cudaSuccess) {
            e = cudaFuncSetAttribute(RingGemvBf16Kernel<Policy>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, kRingSmem);
        }
        if (e == cudaSuccess) {  // keep the SM split at max shared: co-residency with the MoE L2
            e = cudaFuncSetAttribute(RingGemvBf16Kernel<Policy>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
        }
        if (e != cudaSuccess) return e;
        num_ctas = sms < kMinCtas ? kMinCtas : sms;
    }
    return NexrtLaunchKernel(pdl != 0, dim3(num_ctas), dim3(kRingThreads), kRingSmem,
                             reinterpret_cast<cudaStream_t>(stream), RingGemvBf16Kernel<Policy>, a);
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
