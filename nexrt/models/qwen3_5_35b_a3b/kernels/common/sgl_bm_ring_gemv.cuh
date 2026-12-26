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

// Ring-streamed M-row projection of the M-row step (M = 2..4, common/sgl_bm.cuh): sgl_ring_gemv.cuh
// with the M requests' rows side by side -- every weight row is streamed once and dotted with all M
// rows' normed inputs, so the weight bytes are the 1-row projection's. Per row the 1-row kernel's
// arithmetic (xn = bf16(x * rms * (1 + w)), the fixed fmaf order, the butterfly), so each row's
// result is bitwise the 1-row projection's on the same input.
//
// y_{n,r} = W_r . xn_n, n < M, over 2048-wide rows. One CTA per SM; CTA c owns rows [c R / n, (c +
// 1) R / n), bulk-copied into a shared-memory ring (the first kSglBmRingPrologueRows in the PDL
// prologue). Warp w takes rows w, w + 8, ...: lane l dots the 64 values j * 256 + 8 l + e (j, e < 8)
// of the M rows; a consumed slot is refilled with the CTA's next row. Lane j of warp w then runs the
// policy's epilogue for row w + 8 j with inputs it loaded in the prologue. The rows are normed as in
// the 1-row kernel (thread t owns x[8 t ..]) into shared memory.
//
// Per M (SglBmRingForm, measured in the step graphs) where the normed inputs live during the dots
// and how many weight rows a pass takes:
//   M = 2  fp32 registers (2 x 64), one weight row per pass;
//   M = 3  packed bf16 registers (3 x 64 values = 96 registers; fp32 would need 192), widened per
//          use, the rows in pairs ((w, w + 8), (w + 16, w + 24), ...: each xn value widened once
//          for the two), the pair loop rolled and xn laundered per pair so the widening is not
//          hoisted out of it;
//   M = 4  shared memory, read per use, 16 bytes per lane (a warp reads 512 consecutive bytes: no
//          bank conflict) -- four rows in registers would take 128 packed-bf16 registers next to the
//          pair's weights; the rows in pairs. Three weight rows per pass instead of two: +38 us.
//
// Policy contract:
//   static constexpr int kRows;
//   struct Args { const __nv_bfloat16* x; const __nv_bfloat16* norm_w; float eps; ... };  // x rows
//       n < M at x + n * 2048
//   static const __nv_bfloat16* row(const Args&, int r);                     // weight row r
//   struct Lane { Lane(const Args&, int r, bool live); unsigned dep() const; };  // epilogue inputs
//   static void finish(const Args&, int r, const float (&y)[M], const Lane&);  // epilogue of row r
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bm
#endif

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "bulk_copy.cuh"
#include "pdl.cuh"
#include "sgl_bm.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

constexpr int kSglBmRingHidden = 2048;
// 34 ring rows (136 KB + up to 16 KB xn) beside the MoE L2 before it. Measured in the bs=4 step
// graph: 38 rows +7 us.
constexpr int kSglBmRingStages = 34;
constexpr int kSglBmRingPrologueRows = 24;
constexpr int kSglBmRingThreads = 256;
constexpr int kSglBmRingWarps = kSglBmRingThreads / 32;
constexpr int kSglBmRingRowsPerWarp = 6;
constexpr uint32_t kSglBmRingRowBytes = kSglBmRingHidden * 2;
template <int M>
constexpr int kSglBmRingSmem =
    kSglBmRingStages * kSglBmRingRowBytes + M * kSglBmRingHidden * 2;  // ring + xn of the rows
static_assert(kSglBmRingWarps * kSglBmRingRowsPerWarp <= 2 * kSglBmRingStages,
              "a ring slot holds at most two rows");
static_assert(kSglBmRingPrologueRows <= kSglBmRingStages, "the prologue fills ring slots");
static_assert(kSglBmRingHidden == kSglBmRingThreads * 8, "one 16-byte x vector per thread");

enum class SglBmXn { kF32Regs, kBf16Regs, kSmem };  // where the normed inputs live during the dots

template <int M>
struct SglBmRingForm;
template <>
struct SglBmRingForm<2> {
    static constexpr SglBmXn kXn = SglBmXn::kF32Regs;
    static constexpr bool kPairs = false;
};
template <>
struct SglBmRingForm<3> {
    static constexpr SglBmXn kXn = SglBmXn::kBf16Regs;
    static constexpr bool kPairs = true;
};
template <>
struct SglBmRingForm<4> {
    static constexpr SglBmXn kXn = SglBmXn::kSmem;
    static constexpr bool kPairs = true;
};

__device__ __forceinline__ float sgl_bm_ring_warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ void sgl_bm_ring_unpack8(uint4 raw, float* out) {
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 v = __bfloat1622float2(pairs[i]);
        out[2 * i] = v.x;
        out[2 * i + 1] = v.y;
    }
}

__device__ __forceinline__ void sgl_bm_ring_issue(unsigned char* ring, uint64_t* bar, int slot,
                                                  const __nv_bfloat16* src) {
    bulk_bar_expect(&bar[slot], kSglBmRingRowBytes);
    bulk_g2s(ring + slot * kSglBmRingRowBytes, src, kSglBmRingRowBytes, &bar[slot]);
}

template <int M, class Policy>
__global__ __launch_bounds__(kSglBmRingThreads,
                             1) void SglBmRingGemvKernel(const typename Policy::Args a) {
    using Form = SglBmRingForm<M>;
    constexpr int H = kSglBmRingHidden;
    extern __shared__ __align__(128) unsigned char ring_smem[];
    __nv_bfloat16* xn_s =
        reinterpret_cast<__nv_bfloat16*>(ring_smem + kSglBmRingStages * kSglBmRingRowBytes);
    __shared__ __align__(8) uint64_t bar[2 * kSglBmRingStages];  // [first fill | refill][slot]
    __shared__ float ss_part[M][kSglBmRingWarps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r_begin =
        static_cast<int>(static_cast<long long>(blockIdx.x) * Policy::kRows / gridDim.x);
    const int rows =
        static_cast<int>(static_cast<long long>(blockIdx.x + 1) * Policy::kRows / gridDim.x) -
        r_begin;
    const int ring_rows = rows < kSglBmRingStages ? rows : kSglBmRingStages;

    // PDL prologue: barriers, the norm weight, the epilogue inputs of lane j's row, the first ring
    // rows.
    if (threadIdx.x == 0) {
        for (int s = 0; s < 2 * kSglBmRingStages; ++s) {
            asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(smem_u32(&bar[s])) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    const uint4 graw = reinterpret_cast<const uint4*>(a.norm_w)[threadIdx.x];
    const int my_local = warp + kSglBmRingWarps * lane;
    const bool my_live = lane < kSglBmRingRowsPerWarp && my_local < rows;
    const typename Policy::Lane my(a, r_begin + my_local, my_live);
    __syncthreads();  // the barriers are initialized
    if (threadIdx.x < ring_rows && threadIdx.x < kSglBmRingPrologueRows) {
        sgl_bm_ring_issue(ring_smem, bar, threadIdx.x, Policy::row(a, r_begin + threadIdx.x));
    }
    NEXRT_PDL_WAIT_AFTER(graw.x ^ graw.w ^ my.dep());
    NEXRT_PDL_TRIGGER();
    // x first, so it does not queue behind the ring's post-wait copies.
    uint4 x_raw[M];
#pragma unroll
    for (int n = 0; n < M; ++n)
        x_raw[n] = *reinterpret_cast<const uint4*>(a.x + n * H + threadIdx.x * 8);
    if (kSglBmRingPrologueRows + static_cast<int>(threadIdx.x) < ring_rows) {
        const int i = kSglBmRingPrologueRows + threadIdx.x;
        sgl_bm_ring_issue(ring_smem, bar, i, Policy::row(a, r_begin + i));
    }

    if constexpr (!Form::kPairs) {  // the bs=2 kernel's two-row body: rows interleaved
        static_assert(M == 2 && Form::kXn == SglBmXn::kF32Regs, "the one-row form is two rows");
        {  // xn_n = bf16(x_n * rms_n * (1 + w)); thread t owns x[8 t, 8 t + 8) of both rows
            float xf0[8], xf1[8];
            sgl_bm_ring_unpack8(x_raw[0], xf0);
            sgl_bm_ring_unpack8(x_raw[1], xf1);
            float ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) ss0 = fmaf(xf0[e], xf0[e], ss0);
#pragma unroll
            for (int e = 0; e < 8; ++e) ss1 = fmaf(xf1[e], xf1[e], ss1);
            ss0 = sgl_bm_ring_warp_sum(ss0);
            ss1 = sgl_bm_ring_warp_sum(ss1);
            if (lane == 0) {
                ss_part[0][warp] = ss0;
                ss_part[1][warp] = ss1;
            }
            __syncthreads();
            float t0 = 0.0f, t1 = 0.0f;
#pragma unroll
            for (int w = 0; w < kSglBmRingWarps; ++w) t0 += ss_part[0][w];  // fixed order
#pragma unroll
            for (int w = 0; w < kSglBmRingWarps; ++w) t1 += ss_part[1][w];
            const float rms0 = rsqrtf(t0 * (1.0f / H) + a.eps);
            const float rms1 = rsqrtf(t1 * (1.0f / H) + a.eps);
            float gs[8];
            sgl_bm_ring_unpack8(graw, gs);
#pragma unroll
            for (int e = 0; e < 8; ++e) gs[e] = 1.0f + gs[e];  // == the fp32 gamma = 1 + w
            __align__(16) __nv_bfloat16 xn0[8], xn1[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                xn0[e] = __float2bfloat16(xf0[e] * rms0 * gs[e]);
                xn1[e] = __float2bfloat16(xf1[e] * rms1 * gs[e]);
            }
            *reinterpret_cast<uint4*>(xn_s + threadIdx.x * 8) =
                *reinterpret_cast<const uint4*>(xn0);
            *reinterpret_cast<uint4*>(xn_s + H + threadIdx.x * 8) =
                *reinterpret_cast<const uint4*>(xn1);
        }
        __syncthreads();
        float xv0[64], xv1[64];  // one weight row per pass, xn in fp32 registers
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sgl_bm_ring_unpack8(*reinterpret_cast<const uint4*>(xn_s + j * 256 + lane * 8),
                                xv0 + 8 * j);
            sgl_bm_ring_unpack8(*reinterpret_cast<const uint4*>(xn_s + H + j * 256 + lane * 8),
                                xv1 + 8 * j);
        }

        float acc0[kSglBmRingRowsPerWarp], acc1[kSglBmRingRowsPerWarp];
#pragma unroll
        for (int jj = 0; jj < kSglBmRingRowsPerWarp; ++jj) {
            const int i = warp + kSglBmRingWarps * jj;
            acc0[jj] = acc1[jj] = 0.0f;
            if (i < rows) {
                const int slot = i < kSglBmRingStages ? i : i - kSglBmRingStages;
                bulk_bar_wait(&bar[i], 0u);  // bar[kSglBmRingStages + slot] for a refilled row
                const __nv_bfloat16* wrow =
                    reinterpret_cast<const __nv_bfloat16*>(ring_smem + slot * kSglBmRingRowBytes);
                float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float wf[8];
                    sgl_bm_ring_unpack8(*reinterpret_cast<const uint4*>(wrow + j * 256 + lane * 8),
                                        wf);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        d0 = fmaf(xv0[8 * j + e], wf[e], d0);
                        d1 = fmaf(xv1[8 * j + e], wf[e], d1);
                    }
                }
                acc0[jj] = sgl_bm_ring_warp_sum(d0);
                acc1[jj] = sgl_bm_ring_warp_sum(d1);
                if (i + kSglBmRingStages < rows) {  // refill the slot with the CTA's next row
                    __syncwarp();
                    if (lane == 0) {
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        sgl_bm_ring_issue(ring_smem, bar + kSglBmRingStages, slot,
                                          Policy::row(a, r_begin + i + kSglBmRingStages));
                    }
                }
            }
        }
        float y[M] = {0.0f, 0.0f};  // lane jj keeps row jj's sums (its epilogue row)
#pragma unroll
        for (int jj = 0; jj < kSglBmRingRowsPerWarp; ++jj) {
            if (lane == jj) {
                y[0] = acc0[jj];
                y[1] = acc1[jj];
            }
        }
        if (my_live) Policy::finish(a, r_begin + my_local, y, my);
    } else {  // the warp's rows in pairs (jj, jj + 1): each xn value widened once for both rows
        constexpr bool kRegs = Form::kXn == SglBmXn::kBf16Regs;
        static_assert(kRegs || Form::kXn == SglBmXn::kSmem, "pairs keep xn packed or shared");
        {  // xn_n = bf16(x_n * rms_n * (1 + w)); thread t owns x[8 t, 8 t + 8) of the M rows
            float xf[M][8];
#pragma unroll
            for (int n = 0; n < M; ++n) {
                sgl_bm_ring_unpack8(x_raw[n], xf[n]);
                float ss = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) ss = fmaf(xf[n][e], xf[n][e], ss);
                ss = sgl_bm_ring_warp_sum(ss);
                if (lane == 0) ss_part[n][warp] = ss;
            }
            __syncthreads();
            float gs[8];
            sgl_bm_ring_unpack8(graw, gs);
#pragma unroll
            for (int e = 0; e < 8; ++e) gs[e] = 1.0f + gs[e];  // == the fp32 gamma = 1 + w
#pragma unroll
            for (int n = 0; n < M; ++n) {
                float total = 0.0f;
#pragma unroll
                for (int w = 0; w < kSglBmRingWarps; ++w) total += ss_part[n][w];  // fixed order
                const float rms = rsqrtf(total * (1.0f / H) + a.eps);
                __align__(16) __nv_bfloat16 xn[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) xn[e] = __float2bfloat16(xf[n][e] * rms * gs[e]);
                *reinterpret_cast<uint4*>(xn_s + n * H + threadIdx.x * 8) =
                    *reinterpret_cast<const uint4*>(xn);
            }
        }
        __syncthreads();
        uint4 xq[kRegs ? M : 1][8];  // kBf16Regs: xn of this lane's 64 positions, packed bf16
        if constexpr (kRegs) {
#pragma unroll
            for (int n = 0; n < M; ++n)
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    xq[n][j] = *reinterpret_cast<const uint4*>(xn_s + n * H + j * 256 + lane * 8);
        }
        const __nv_bfloat16* xl = xn_s + lane * 8;  // kSmem: this lane's 64 positions
        float y[M] = {};  // lane jj keeps row jj's sums (its epilogue row)
#pragma unroll 1
        for (int jj = 0; jj < kSglBmRingRowsPerWarp; jj += 2) {
            if constexpr (kRegs) {  // launder xn per pair: the widening stays in the loop
#pragma unroll
                for (int n = 0; n < M; ++n)
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        asm volatile(""
                                     : "+r"(xq[n][j].x), "+r"(xq[n][j].y), "+r"(xq[n][j].z),
                                       "+r"(xq[n][j].w));
            }
            const int i0 = warp + kSglBmRingWarps * jj, i1 = i0 + kSglBmRingWarps;
            if (i0 >= rows) break;
            const bool two = i1 < rows;  // uniform across the warp
            const int s0 = i0 < kSglBmRingStages ? i0 : i0 - kSglBmRingStages;
            const int s1 = i1 < kSglBmRingStages ? i1 : i1 - kSglBmRingStages;
            bulk_bar_wait(&bar[i0], 0u);  // bar[kSglBmRingStages + slot] for a refilled row
            if (two) bulk_bar_wait(&bar[i1], 0u);
            const __nv_bfloat16* w0 =
                reinterpret_cast<const __nv_bfloat16*>(ring_smem + s0 * kSglBmRingRowBytes);
            const __nv_bfloat16* w1 = reinterpret_cast<const __nv_bfloat16*>(
                ring_smem + (two ? s1 : s0) * kSglBmRingRowBytes);
            float d0[M] = {}, d1[M] = {};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float wf0[8], wf1[8];
                sgl_bm_ring_unpack8(*reinterpret_cast<const uint4*>(w0 + j * 256 + lane * 8), wf0);
                sgl_bm_ring_unpack8(*reinterpret_cast<const uint4*>(w1 + j * 256 + lane * 8), wf1);
#pragma unroll
                for (int n = 0; n < M; ++n) {
                    float xf[8];
                    if constexpr (kRegs)
                        sgl_bm_ring_unpack8(xq[n][j], xf);
                    else
                        sgl_bm_ring_unpack8(*reinterpret_cast<const uint4*>(xl + n * H + j * 256),
                                            xf);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        d0[n] = fmaf(xf[e], wf0[e], d0[n]);
                        d1[n] = fmaf(xf[e], wf1[e], d1[n]);
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < M; ++n) {
                const float a0 = sgl_bm_ring_warp_sum(d0[n]);
                const float a1 = sgl_bm_ring_warp_sum(d1[n]);
                if (lane == jj) y[n] = a0;
                if (lane == jj + 1 && two) y[n] = a1;
            }
            __syncwarp();
            if (lane == 0) {  // refill the slots with the CTA's next rows
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                if (i0 + kSglBmRingStages < rows)
                    sgl_bm_ring_issue(ring_smem, bar + kSglBmRingStages, s0,
                                      Policy::row(a, r_begin + i0 + kSglBmRingStages));
                if (two && i1 + kSglBmRingStages < rows)
                    sgl_bm_ring_issue(ring_smem, bar + kSglBmRingStages, s1,
                                      Policy::row(a, r_begin + i1 + kSglBmRingStages));
            }
        }
        if (my_live) Policy::finish(a, r_begin + my_local, y, my);
    }
}

// One CTA per SM (at least enough CTAs for kSglBmRingRowsPerWarp rows per warp).
template <int M, class Policy>
inline cudaError_t sgl_bm_ring_gemv_launch(const typename Policy::Args& a, int pdl, void* stream) {
    static int num_ctas = 0;
    if (num_ctas == 0) {
        constexpr int kMinCtas = (Policy::kRows + kSglBmRingWarps * kSglBmRingRowsPerWarp - 1) /
                                 (kSglBmRingWarps * kSglBmRingRowsPerWarp);
        int device = 0, sms = 0;
        cudaError_t e = cudaGetDevice(&device);
        if (e == cudaSuccess)
            e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        if (e == cudaSuccess) {
            e = cudaFuncSetAttribute(SglBmRingGemvKernel<M, Policy>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     kSglBmRingSmem<M>);
        }
        if (e == cudaSuccess) {  // keep the SM split at max shared: co-residency with the MoE L2
            e = cudaFuncSetAttribute(SglBmRingGemvKernel<M, Policy>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared);
        }
        if (e != cudaSuccess) return e;
        num_ctas = sms < kMinCtas ? kMinCtas : sms;
    }
    return NexrtLaunchKernel(pdl != 0, dim3(num_ctas), dim3(kSglBmRingThreads), kSglBmRingSmem<M>,
                             reinterpret_cast<cudaStream_t>(stream), SglBmRingGemvKernel<M, Policy>,
                             a);
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
