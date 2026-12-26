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

// Gated DeltaNet of the M-row step (M = 2..4) on SGLang's tensors: rows n < M are M DIFFERENT
// requests (step records rec[n], common/sgl_bm.cuh), each one token at its own position, GDN states
// in its own mamba slot.
//
//   SglBmGdnFrontRing  the 6176-row front projection (16 b, 16 a, 4096 qkv, 2048 z rows of SGLang's
//                      in_proj_b / in_proj_a / in_proj_qkv / in_proj_z) on the M-row ring
//                      (common/sgl_bm_ring_gemv.cuh: the weights streamed once for all M
//                      requests), with the 1-row front's epilogues per request: beta, g, the causal
//                      conv over the request's own three previous inputs (its slot of SGLang's conv
//                      pool, loaded in the PDL prologue) + SiLU, the conv-state shift in place, z.
//                      Per request bitwise the 1-row front (sgl_linear_front).
//   SglBmGdnCoreWide   the 1-row recurrence (sgl_linear_recurrent's arithmetic) of the M requests,
//                      each on its own slot of SGLang's temporal pool -- equal work per request
//                      whatever the context lengths; per request bitwise the 1-row core. CTA =
//                      (head, request, column group), a warp per kBmCoreCols value columns of one
//                      request: the q / k norms once per warp, the state rows (4 floats per lane
//                      and column) in the PDL prologue, few registers so it co-resides with the
//                      front and its loads overlap it.
// The output projection: sgl_bN_linear_o_proj (the 1-row o_proj with M rows).
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bm
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <utility>

#include "../common/sgl_bm.cuh"
#include "../common/sgl_bm_ring_gemv.cuh"
#include "qwen3_5_35b_a3b_linear_front_common.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

// ---------------------------------------------------------------- front
template <int M>
struct SglBmGdnFrontRing {
    static constexpr int kGateRows = kBRows + kARows;
    static constexpr int kRows = kGateRows + kQkvRows + kZRows;  // 6176
    static constexpr int kConvTaps = 3;  // SGLang conv state: the previous three inputs
    struct Args {
        const __nv_bfloat16* x;  // [4][2048] residual rows (the immediate predecessor's output)
        const __nv_bfloat16* norm_w;
        float eps;
        const __nv_bfloat16* qkv_w;    // [4096, 2048]: in_proj_qkv of this rank (q | k | v)
        const __nv_bfloat16* z_w;      // [2048, 2048]: in_proj_z
        const __nv_bfloat16* b_w;      // [16, 2048]
        const __nv_bfloat16* a_w;      // [16, 2048]
        const float* a_log;            // [16] fp32
        const __nv_bfloat16* dt_bias;  // [16] bf16
        const __nv_bfloat16* conv_w;   // [4096, 1, 4]
        __nv_bfloat16* conv_state;     // this layer's SGLang conv pool [slots, 4096, 3]
        const int* rec;                // the step records (common/sgl_bm.cuh)
        __nv_bfloat16* qkv_out;        // [M][4096]
        __nv_bfloat16* z_out;          // [4][2048] (rows 0..M-1)
        float* beta_out;               // [M][16]
        float* g_out;                  // [M][16]
    };

    __device__ static const __nv_bfloat16* row(const Args& a, int r) {
        return r < kBRows      ? a.b_w + static_cast<size_t>(r) * kHid
               : r < kGateRows ? a.a_w + static_cast<size_t>(r - kBRows) * kHid
               : r < kGateRows + kQkvRows
                   ? a.qkv_w + static_cast<size_t>(r - kGateRows) * kHid
                   : a.z_w + static_cast<size_t>(r - kGateRows - kQkvRows) * kHid;
    }

    // Epilogue inputs, loaded in the PDL prologue: the conv taps and the M requests' conv states
    // (written one step earlier, or by SGLang), or A_log and dt_bias.
    struct Lane {
        uint2 tap_w = make_uint2(0u, 0u);
        __nv_bfloat16 st[M][kConvTaps];
        __nv_bfloat16* state[M] = {};  // null: no conv-state write
        float a_log = 0.0f, dt_bias = 0.0f;
        __device__ Lane(const Args& a, int r, bool live) {
#pragma unroll
            for (int n = 0; n < M; ++n)
#pragma unroll
                for (int i = 0; i < kConvTaps; ++i) st[n][i] = __float2bfloat16(0.0f);
            if (live && r >= kGateRows && r < kGateRows + kQkvRows) {
                const size_t q = static_cast<size_t>(r - kGateRows);
                tap_w = *reinterpret_cast<const uint2*>(a.conv_w + q * 4);
#pragma unroll
                for (int n = 0; n < M; ++n) {
                    const int* rec = a.rec + n * kStepWords;
                    __nv_bfloat16* cs =
                        a.conv_state +
                        (static_cast<size_t>(rec[kStepMambaSlot]) * kQkvRows + q) * kConvTaps;
#pragma unroll
                    for (int i = 0; i < kConvTaps; ++i) st[n][i] = cs[i];
                    if (!rec[kStepDone]) state[n] = cs;
                }
            } else if (live && r >= kBRows && r < kGateRows) {
                a_log = a.a_log[r - kBRows];
                dt_bias = __bfloat162float(a.dt_bias[r - kBRows]);
            }
        }
        // A loaded tap of every request (the taps the per-M kernels were measured with).
        __device__ unsigned dep() const { return dep_of(std::make_integer_sequence<int, M>{}); }
        __device__ static constexpr int dep_tap(int n) { return M == 2 ? 2 * n : n % kConvTaps; }
        template <int... N>
        __device__ unsigned dep_of(std::integer_sequence<int, N...>) const {
            return (tap_w.x ^ ... ^
                    static_cast<unsigned>(__bfloat16_as_ushort(st[N][dep_tap(N)]))) ^
                   __float_as_uint(a_log) ^ __float_as_uint(dt_bias);
        }
    };

    __device__ static void finish(const Args& a, int r, const float (&y)[M], const Lane& l) {
        if (r < kBRows) {
#pragma unroll
            for (int n = 0; n < M; ++n) {
                a.beta_out[n * kBRows + r] = sigmoid_f32(__bfloat162float(__float2bfloat16(y[n])));
            }
        } else if (r < kGateRows) {
#pragma unroll
            for (int n = 0; n < M; ++n) {
                a.g_out[n * kARows + r - kBRows] =
                    -expf(l.a_log) *
                    softplus_f32(__bfloat162float(__float2bfloat16(y[n])) + l.dt_bias);
            }
        } else if (r < kGateRows + kQkvRows) {
            // Per request: ((s0 w0 + s2 w2) + (s1 w1 + m w3)), then the state shift (s1, s2, m).
            const int q = r - kGateRows;
            const __nv_bfloat16* tw = reinterpret_cast<const __nv_bfloat16*>(&l.tap_w);
#pragma unroll
            for (int n = 0; n < M; ++n) {
                const __nv_bfloat16 mixed = __float2bfloat16(y[n]);
                const float p0 = __bfloat162float(l.st[n][0]) * __bfloat162float(tw[0]);
                const float p1 = __bfloat162float(l.st[n][1]) * __bfloat162float(tw[1]);
                const float p2 = __bfloat162float(l.st[n][2]) * __bfloat162float(tw[2]);
                const float p3 = __bfloat162float(mixed) * __bfloat162float(tw[3]);
                a.qkv_out[n * kQkvRows + q] = __float2bfloat16(silu_f32((p0 + p2) + (p1 + p3)));
                if (l.state[n]) {
                    l.state[n][0] = l.st[n][1];
                    l.state[n][1] = l.st[n][2];
                    l.state[n][2] = mixed;
                }
            }
        } else {
#pragma unroll
            for (int n = 0; n < M; ++n)
                a.z_out[n * kZRows + r - kGateRows - kQkvRows] = __float2bfloat16(y[n]);
        }
    }
};

// ---------------------------------------------------------------- core
constexpr int kHeads = 16;
constexpr int kQKHeads = 8;
constexpr int kGqaLocal = 2;
constexpr int kDim = 128;
constexpr int kQOff = 0;
constexpr int kKOff = kQKHeads * kDim;
constexpr int kVOff = 2 * kQKHeads * kDim;
constexpr float kEps = 1.0e-6f;
constexpr float kScale = 0.08838834764831845f;  // 1/sqrt(128)
constexpr size_t kStateFloats = static_cast<size_t>(kHeads) * kDim * kDim;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ float warp_sum_broadcast(float v) {
    return __shfl_sync(0xffffffffu, warp_sum(v), 0);
}

// CTA b = (head b % 16, request (b / 16) % M, column group b / (16 M)); warp w owns value columns
// group * 8 C + C w + j (j < C) of (head, request).
template <int M, int C>
struct BmCoreGeom {
    static constexpr int kCols = C;
    static constexpr int kGroups = kDim / (8 * C);
    static constexpr int kCtas = kHeads * M * kGroups;
};
constexpr int kBmCoreCols =
    4;  // 64 M CTAs (bs=3: 4 columns beat 8 in 96 CTAs by 40 us in the step graph)

template <int M, int C>
__global__ __launch_bounds__(256) void SglBmGdnCoreWideKernel(const __nv_bfloat16* qkv,
                                                              const float* beta, const float* g,
                                                              float* __restrict__ temporal,
                                                              const int* __restrict__ rec,
                                                              __nv_bfloat16* __restrict__ out) {
    const int head = blockIdx.x % kHeads;
    const int n = (blockIdx.x / kHeads) % M;
    const int group = blockIdx.x / (kHeads * M);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col0 = group * 8 * C + warp * C;
    const int qk_head = head / kGqaLocal;
    const int* r = rec + n * kStepWords;
    const int done = r[kStepDone];
    float* s_base = temporal + static_cast<size_t>(r[kStepMambaSlot]) * kStateFloats +
                    static_cast<size_t>(head) * kDim * kDim + static_cast<size_t>(col0) * kDim;
    float s_old[C][4];
#pragma unroll
    for (int j = 0; j < C; ++j)
#pragma unroll
        for (int t = 0; t < 4; ++t) s_old[j][t] = s_base[j * kDim + lane + t * 32];
    NEXRT_PDL_WAIT();
    NEXRT_PDL_TRIGGER();

    const __nv_bfloat16* row = qkv + n * (kVOff + kHeads * kDim);
    float q_raw[4], k_raw[4], value[C];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        q_raw[t] = __bfloat162float(row[kQOff + qk_head * kDim + lane + t * 32]);
        k_raw[t] = __bfloat162float(row[kKOff + qk_head * kDim + lane + t * 32]);
    }
#pragma unroll
    for (int j = 0; j < C; ++j) value[j] = __bfloat162float(row[kVOff + head * kDim + col0 + j]);
    const float beta_h = beta[n * kHeads + head];
    const float g_h = g[n * kHeads + head];
    float q_sq = 0.0f, k_sq = 0.0f, qk_raw = 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        q_sq += q_raw[t] * q_raw[t];
        k_sq += k_raw[t] * k_raw[t];
        qk_raw += q_raw[t] * k_raw[t];
    }
    q_sq = warp_sum(q_sq);
    k_sq = warp_sum(k_sq);
    qk_raw = warp_sum(qk_raw);
    const float qn0 = rsqrtf(q_sq + kEps) * kScale;
    const float kn0 = rsqrtf(k_sq + kEps);
    const float q_norm = __shfl_sync(0xffffffffu, qn0, 0);
    const float k_norm = __shfl_sync(0xffffffffu, kn0, 0);
    const float qk_dot = __shfl_sync(0xffffffffu, qk_raw * qn0 * kn0, 0);
    const float decay = expf(g_h);
    float qv[4], kv[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        qv[t] = __fmul_rn(q_raw[t], q_norm);
        kv[t] = __fmul_rn(k_raw[t], k_norm);
    }
    float kv_sum[C], q_sum[C];
#pragma unroll
    for (int j = 0; j < C; ++j) {
        float kv_mem = 0.0f, q_mem = 0.0f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            kv_mem = __fmaf_rn(kv[t], s_old[j][t], kv_mem);
            q_mem = __fmaf_rn(qv[t], s_old[j][t], q_mem);
        }
        kv_sum[j] = kv_mem;
        q_sum[j] = q_mem;
    }
#pragma unroll
    for (int j = 0; j < C; ++j) {
        kv_sum[j] = warp_sum_broadcast(kv_sum[j]);
        q_sum[j] = warp_sum_broadcast(q_sum[j]);
    }
#pragma unroll
    for (int j = 0; j < C; ++j) {
        const float delta = __fmul_rn(__fmaf_rn(-decay, kv_sum[j], value[j]), beta_h);
        const float out_f = __fmaf_rn(decay, q_sum[j], __fmul_rn(delta, qk_dot));
        if (!done) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                s_base[j * kDim + lane + t * 32] =
                    __fmaf_rn(decay, s_old[j][t], __fmul_rn(kv[t], delta));
            }
        }
        if (lane == 0) out[n * kHeads * kDim + head * kDim + col0 + j] = __float2bfloat16(out_f);
    }
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

extern "C" {

// m = 2, 3 or 4 rows. x bf16 [4][2048]; the weights as the 1-row front (sgl_linear_front);
// conv_state bf16 [slots, 4096, 3] (updated in place per request); rec int32 [4][32]; qkv_out bf16
// [m][4096]; z_out bf16 [4][2048]; beta_out, g_out fp32 [m][16].
int Qwen35A3bSglBmGdnFrontLaunch(int m, const void* x, const void* norm_w, const void* qkv_w,
                                 const void* z_w, const void* b_w, const void* a_w,
                                 const void* a_log, const void* dt_bias, const void* conv_w,
                                 void* conv_state, const void* rec, void* qkv_out, void* z_out,
                                 void* beta_out, void* g_out, float eps, int pdl, void* stream) {
    using B = __nv_bfloat16;
    return static_cast<int>(bm_dispatch(m, [&](auto mc) {
        constexpr int M = decltype(mc)::value;
        const typename SglBmGdnFrontRing<M>::Args a{static_cast<const B*>(x),
                                                    static_cast<const B*>(norm_w),
                                                    eps,
                                                    static_cast<const B*>(qkv_w),
                                                    static_cast<const B*>(z_w),
                                                    static_cast<const B*>(b_w),
                                                    static_cast<const B*>(a_w),
                                                    static_cast<const float*>(a_log),
                                                    static_cast<const B*>(dt_bias),
                                                    static_cast<const B*>(conv_w),
                                                    static_cast<B*>(conv_state),
                                                    static_cast<const int*>(rec),
                                                    static_cast<B*>(qkv_out),
                                                    static_cast<B*>(z_out),
                                                    static_cast<float*>(beta_out),
                                                    static_cast<float*>(g_out)};
        return sgl_bm_ring_gemv_launch<M, SglBmGdnFrontRing<M>>(a, pdl, stream);
    }));
}

// m = 2, 3 or 4 rows. qkv bf16 [m][4096]; beta, g fp32 [m][16]; temporal fp32 [slots, 16, 128, 128]
// (this layer's SGLang pool, updated in place per request); rec int32 [4][32]; out bf16 [m][16][128].
int Qwen35A3bSglBmGdnCoreLaunch(int m, const void* qkv, const void* beta, const void* g,
                                void* temporal, const void* rec, void* out, int pdl, void* stream) {
    return static_cast<int>(bm_dispatch(m, [&](auto mc) {
        using Core = BmCoreGeom<decltype(mc)::value, kBmCoreCols>;
        return NexrtLaunchKernel(
            pdl != 0, dim3(Core::kCtas), dim3(256), 0, static_cast<cudaStream_t>(stream),
            SglBmGdnCoreWideKernel<decltype(mc)::value, Core::kCols>,
            static_cast<const __nv_bfloat16*>(qkv), static_cast<const float*>(beta),
            static_cast<const float*>(g), static_cast<float*>(temporal),
            static_cast<const int*>(rec), static_cast<__nv_bfloat16*>(out));
    }));
}

}  // extern "C"
