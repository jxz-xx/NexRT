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

// Ring-streamed 1-batch projection on SGLang's own tensors: bf16_ring_gemv.cuh with the RMS norm
// weight read as stored by SGLang (bf16 w, the norm scales by 1 + w), so a weight update needs no
// derived copy. 1 + w is formed in fp32 exactly as the fp32 gamma = 1 + w of bf16_ring_gemv.cuh,
// so both projections are bit-identical on the same inputs.
//
// y_r = W_r . xn, xn = bf16(x * rsqrt(mean(x^2) + eps) * (1 + w)), over 2048-wide rows. One CTA per
// SM; CTA c owns rows [c R / n, (c + 1) R / n), bulk-copied into a shared-memory ring (the first
// kSglRingPrologueRows in the PDL prologue). Warp w takes rows w, w + 8, ...: lane l dots the 64
// values j * 256 + 8 l + e (j, e < 8) in a fixed fmaf order and a butterfly sum finishes the row; a
// consumed slot is refilled with the CTA's next row, every fill on its own mbarrier. Lane j of warp
// w then runs the policy's epilogue for row w + 8 j with inputs it loaded in the prologue.
//
// Policy contract:
//   static constexpr int kRows;
//   struct Args { const __nv_bfloat16* x; const __nv_bfloat16* norm_w; float eps; ... };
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

constexpr int kSglRingHidden = 2048;
constexpr int kSglRingStages = 34;
constexpr int kSglRingPrologueRows = 24;
constexpr int kSglRingThreads = 256;
constexpr int kSglRingWarps = kSglRingThreads / 32;
constexpr int kSglRingRowsPerWarp = 6;
constexpr uint32_t kSglRingRowBytes = kSglRingHidden * 2;
constexpr int kSglRingSmem = kSglRingStages * kSglRingRowBytes + kSglRingHidden * 2;  // ring + xn
static_assert(kSglRingWarps * kSglRingRowsPerWarp <= 2 * kSglRingStages,
              "a ring slot holds at most two rows");
static_assert(kSglRingHidden == kSglRingThreads * 8, "one 16-byte x vector per thread");

__device__ __forceinline__ float sgl_ring_warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ void sgl_ring_unpack8(uint4 raw, float* out) {
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 v = __bfloat1622float2(pairs[i]);
        out[2 * i] = v.x;
        out[2 * i + 1] = v.y;
    }
}

__device__ __forceinline__ void sgl_ring_issue(unsigned char* ring, uint64_t* bar, int slot,
                                               const __nv_bfloat16* src) {
    bulk_bar_expect(&bar[slot], kSglRingRowBytes);
    bulk_g2s(ring + slot * kSglRingRowBytes, src, kSglRingRowBytes, &bar[slot]);
}

template <class Policy>
__global__ __launch_bounds__(kSglRingThreads,
                             1) void SglRingGemvKernel(const typename Policy::Args a) {
    extern __shared__ __align__(128) unsigned char ring_smem[];
    __nv_bfloat16* xn_s =
        reinterpret_cast<__nv_bfloat16*>(ring_smem + kSglRingStages * kSglRingRowBytes);
    __shared__ __align__(8) uint64_t bar[2 * kSglRingStages];  // [first fill | refill][slot]
    __shared__ float ss_part[kSglRingWarps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r_begin =
        static_cast<int>(static_cast<long long>(blockIdx.x) * Policy::kRows / gridDim.x);
    const int rows =
        static_cast<int>(static_cast<long long>(blockIdx.x + 1) * Policy::kRows / gridDim.x) -
        r_begin;
    const int ring_rows = rows < kSglRingStages ? rows : kSglRingStages;

    // PDL prologue: barriers, the norm weight, the epilogue inputs of lane j's row, the first ring rows.
    if (threadIdx.x == 0) {
        for (int s = 0; s < 2 * kSglRingStages; ++s) {
            asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(smem_u32(&bar[s])) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    const uint4 graw = reinterpret_cast<const uint4*>(a.norm_w)[threadIdx.x];
    const int my_local = warp + kSglRingWarps * lane;
    const bool my_live = lane < kSglRingRowsPerWarp && my_local < rows;
    const typename Policy::Lane my(a, r_begin + my_local, my_live);
    __syncthreads();  // the barriers are initialized
    if (threadIdx.x < ring_rows && threadIdx.x < kSglRingPrologueRows) {
        sgl_ring_issue(ring_smem, bar, threadIdx.x, Policy::row(a, r_begin + threadIdx.x));
    }
    NEXRT_PDL_WAIT_AFTER(graw.x ^ graw.w ^ my.dep());
    NEXRT_PDL_TRIGGER();
    // x first, so it does not queue behind the ring's post-wait copies.
    const uint4 x_raw = *reinterpret_cast<const uint4*>(a.x + threadIdx.x * 8);
    if (kSglRingPrologueRows + static_cast<int>(threadIdx.x) < ring_rows) {
        const int i = kSglRingPrologueRows + threadIdx.x;
        sgl_ring_issue(ring_smem, bar, i, Policy::row(a, r_begin + i));
    }

    {  // xn = bf16(x * rms * (1 + w)); thread t owns x[8 t, 8 t + 8)
        float xf[8];
        sgl_ring_unpack8(x_raw, xf);
        float ss = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) ss = fmaf(xf[e], xf[e], ss);
        ss = sgl_ring_warp_sum(ss);
        if (lane == 0) ss_part[warp] = ss;
        __syncthreads();
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kSglRingWarps; ++w) total += ss_part[w];  // fixed order
        const float rms = rsqrtf(total * (1.0f / kSglRingHidden) + a.eps);
        float gs[8];
        sgl_ring_unpack8(graw, gs);
#pragma unroll
        for (int e = 0; e < 8; ++e) gs[e] = 1.0f + gs[e];  // == the fp32 gamma = 1 + w
        __align__(16) __nv_bfloat16 xn[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) xn[e] = __float2bfloat16(xf[e] * rms * gs[e]);
        *reinterpret_cast<uint4*>(xn_s + threadIdx.x * 8) = *reinterpret_cast<const uint4*>(xn);
    }
    __syncthreads();
    float xv[64];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sgl_ring_unpack8(*reinterpret_cast<const uint4*>(xn_s + j * 256 + lane * 8), xv + 8 * j);
    }

    float acc[kSglRingRowsPerWarp];
#pragma unroll
    for (int jj = 0; jj < kSglRingRowsPerWarp; ++jj) {
        const int i = warp + kSglRingWarps * jj;
        acc[jj] = 0.0f;
        if (i < rows) {
            const int slot = i < kSglRingStages ? i : i - kSglRingStages;
            bulk_bar_wait(&bar[i], 0u);  // bar[kSglRingStages + slot] for a refilled row
            const __nv_bfloat16* wrow =
                reinterpret_cast<const __nv_bfloat16*>(ring_smem + slot * kSglRingRowBytes);
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float wf[8];
                sgl_ring_unpack8(*reinterpret_cast<const uint4*>(wrow + j * 256 + lane * 8), wf);
#pragma unroll
                for (int e = 0; e < 8; ++e) d = fmaf(xv[8 * j + e], wf[e], d);
            }
            acc[jj] = sgl_ring_warp_sum(d);
            if (i + kSglRingStages < rows) {  // refill the slot with the CTA's next row
                __syncwarp();
                if (lane == 0) {
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    sgl_ring_issue(ring_smem, bar + kSglRingStages, slot,
                                   Policy::row(a, r_begin + i + kSglRingStages));
                }
            }
        }
    }
    float y = 0.0f;
#pragma unroll
    for (int jj = 0; jj < kSglRingRowsPerWarp; ++jj) {
        if (lane == jj) y = acc[jj];
    }
    if (my_live) Policy::finish(a, r_begin + my_local, y, my);
}

// One CTA per SM (at least enough CTAs for kSglRingRowsPerWarp rows per warp).
template <class Policy>
inline cudaError_t sgl_ring_gemv_launch(const typename Policy::Args& a, int pdl, void* stream) {
    static int num_ctas = 0;
    if (num_ctas == 0) {
        constexpr int kMinCtas = (Policy::kRows + kSglRingWarps * kSglRingRowsPerWarp - 1) /
                                 (kSglRingWarps * kSglRingRowsPerWarp);
        int device = 0, sms = 0;
        cudaError_t e = cudaGetDevice(&device);
        if (e == cudaSuccess)
            e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        if (e == cudaSuccess) {
            e = cudaFuncSetAttribute(SglRingGemvKernel<Policy>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, kSglRingSmem);
        }
        if (e == cudaSuccess) {  // keep the SM split at max shared: co-residency with the MoE L2
            e = cudaFuncSetAttribute(SglRingGemvKernel<Policy>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
        }
        if (e != cudaSuccess) return e;
        num_ctas = sms < kMinCtas ? kMinCtas : sms;
    }
    return NexrtLaunchKernel(pdl != 0, dim3(num_ctas), dim3(kSglRingThreads), kSglRingSmem,
                             reinterpret_cast<cudaStream_t>(stream), SglRingGemvKernel<Policy>, a);
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
