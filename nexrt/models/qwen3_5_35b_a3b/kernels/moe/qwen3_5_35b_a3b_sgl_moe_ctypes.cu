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

// Router gate and MoE L1 on SGLang's tensors (the SGLang-weight forms of the two kernels of
// qwen3_5_35b_a3b_bf16_moe_ctypes.cu; that file's L2 serves both, its weights already being
// SGLang's w2 / shared down_proj as stored):
//
//   SglRouterGateKernel   one warp per router row: the 256 rows of SGLang's mlp.gate and the one
//                         row of mlp.shared_expert_gate, read through two pointers;
//                         xn = bf16(x * rms * (1 + w)) with w = SGLang's bf16
//                         post_attention_layernorm, logit = bf16(row . xn). Row 0's warp
//                         publishes rms for the L1.
//   SglMoeL1Kernel        the BF16 L1 with 1 + w formed in-kernel from the bf16 norm weight. The
//                         CTA that ranks all 8 experts (slot 7, rows 0..7) also records them,
//                         descending score, at routed[emitted][0..7] (the step record's emitted
//                         count = the step's index in the burst): SGLang's routed-expert capture
//                         (R3) of the token this step consumes.
//
// 1 + w is formed in fp32 exactly as the fp32 gamma = 1 + w the BF16 kernels read, so both pairs
// are bit-identical on the same inputs.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/bulk_copy.cuh"
#include "../common/pdl.cuh"
#include "../common/sgl_step.cuh"
#include "qwen3_5_35b_a3b_router_top8.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
constexpr int kDim = 2048;
constexpr int kTopK = 8;
constexpr int kSlots = kTopK + 1;  // routed slots, then the shared expert
constexpr int kRankInter = 256;    // moe_intermediate(512) / TP(2)
constexpr int kGateRows = 257;     // routed experts + the shared-expert gate row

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
// no block reductions on the critical path. 1 + w is staged in shared memory in the prologue.
constexpr int kGateWarpRows = 8;
constexpr int kGateWarpCtas = (kGateRows + kGateWarpRows - 1) / kGateWarpRows;  // 33

__global__ __launch_bounds__(256) void SglRouterGateKernel(
    const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ gate_w, const __nv_bfloat16* __restrict__ shared_gate_w,
    __nv_bfloat16* __restrict__ logits, float* __restrict__ rms_out, float eps,
    const char* __restrict__ pf_base, long long pf_bytes) {
    __shared__ __align__(16) float g_s[kDim];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = blockIdx.x * kGateWarpRows + warp;
    const bool live = row < kGateRows;
    const __nv_bfloat16* wrow = row < kRouterExperts
                                    ? gate_w + static_cast<size_t>(row) * kDim
                                    : shared_gate_w;  // row 256: the shared-expert gate
    // PDL prologue: this warp's router row (8 x 16 B per lane) and 1 + w.
    uint4 w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        w[j] = live ? *reinterpret_cast<const uint4*>(wrow + j * 256 + lane * 8)
                    : make_uint4(0, 0, 0, 0);
    }
    {  // thread t: 1 + w of columns 8 t .. 8 t + 7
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

__global__ __launch_bounds__(kL1WThreads) void SglMoeL1Kernel(
    const __nv_bfloat16* logits, const float* rms_in, const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w, const __nv_bfloat16* __restrict__ w13,
    const __nv_bfloat16* __restrict__ shared_w13, float* __restrict__ h, const int* step,
    int* __restrict__ routed, int routed_rows, int routed_row_stride) {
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
    const uint4 nr = *reinterpret_cast<const uint4*>(norm_w + k0);
    // The step record's words (the sampler of an earlier launch wrote them), in the prologue.
    const int rec_n = step[kStepEmitted];
    const int rec_done = step[kStepDone];
    NEXRT_PDL_WAIT_AFTER(xr.x ^ xr.w ^ nr.x ^ nr.w ^ static_cast<unsigned>(rec_n ^ rec_done));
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
        // The full ranking (slot 7) is recorded after the weight copies are under way.
        if (slot == kTopK - 1 && row0 == 0 && lane < kTopK && !rec_done && rec_n >= 0 &&
            rec_n < routed_rows) {
            routed[static_cast<long long>(rec_n) * routed_row_stride + lane] = ranked;
        }
    }
    {
        const float rms = rms_in[0];
        float xf[8];
        bf16x8_to_f32(xr, xf);
        float gs[8];
        bf16x8_to_f32(nr, gs);
#pragma unroll
        for (int e = 0; e < 8; ++e) gs[e] = 1.0f + gs[e];  // == the fp32 gamma = 1 + w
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

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

// norm_w: bf16 [2048] (post_attention_layernorm). gate_w: bf16 [256, 2048] (mlp.gate);
// shared_gate_w: bf16 [1, 2048] (mlp.shared_expert_gate). logits: bf16 [264] (normalized).
// rms_out: fp32 [1].
extern "C" int Qwen35A3bSglRouterGateLaunch(const void* x, const void* norm_w, const void* gate_w,
                                            const void* shared_gate_w, void* logits, float* rms_out,
                                            float eps, const void* pf_base, long long pf_bytes,
                                            int pdl, void* stream) {
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(kGateWarpCtas), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream),
        SglRouterGateKernel, reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(norm_w),
        reinterpret_cast<const __nv_bfloat16*>(gate_w),
        reinterpret_cast<const __nv_bfloat16*>(shared_gate_w),
        reinterpret_cast<__nv_bfloat16*>(logits), rms_out, eps,
        reinterpret_cast<const char*>(pf_base), pf_bytes));
}

// w13: bf16 [256 experts][256 gate rows | 256 up rows][2048] (SGLang w13_weight of this rank);
// shared_w13: bf16 [256 gate | 256 up][2048] (shared_expert.gate_up_proj). norm_w: bf16 [2048].
// h: fp32 [9][256]. step: int32 [32] (common/sgl_step.cuh). routed: int32, this layer's 8 ids of
// step n at routed[n * routed_row_stride + 0..7], n < routed_rows (rows are skipped when done).
extern "C" int Qwen35A3bSglMoeL1Launch(const void* logits, const float* rms_in, const void* x,
                                       const void* norm_w, const void* w13, const void* shared_w13,
                                       float* h, const void* step, void* routed, int routed_rows,
                                       int routed_row_stride, int pdl, void* stream) {
    static bool configured = false;
    if (!configured) {
        const cudaError_t e = cudaFuncSetAttribute(
            SglMoeL1Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kL1Smem);
        if (e != cudaSuccess) return static_cast<int>(e);
        configured = true;
    }
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(kL1Ctas), dim3(kL1WThreads), kL1Smem, reinterpret_cast<cudaStream_t>(stream),
        SglMoeL1Kernel, reinterpret_cast<const __nv_bfloat16*>(logits), rms_in,
        reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(norm_w),
        reinterpret_cast<const __nv_bfloat16*>(w13),
        reinterpret_cast<const __nv_bfloat16*>(shared_w13), h, static_cast<const int*>(step),
        static_cast<int*>(routed), routed_rows, routed_row_stride));
}

extern "C" const char* qwen3_5_35b_a3b_sgl_moe_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
