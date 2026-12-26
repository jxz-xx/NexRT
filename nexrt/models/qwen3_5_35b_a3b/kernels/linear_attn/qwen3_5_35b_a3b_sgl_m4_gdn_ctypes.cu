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

// Gated DeltaNet of the M=4 verify unit on SGLang's tensors (four positions L .. L + 3 of one
// sequence, common/sgl_m4_round.cuh):
//
//   SglM4GdnFront   the 6176-row front projection (16 b, 16 a, 4096 qkv, 2048 z rows of SGLang's
//                   in_proj_b / in_proj_a / in_proj_qkv / in_proj_z) of the four input-normed rows
//                   on the tensor-core four-row projection (common/sgl_m4_gemv.cuh), with the 1-row
//                   front's epilogues per position: beta = sigmoid(b), g = -exp(A_log) softplus(a +
//                   dt_bias), the causal conv over the slot's three previous inputs then positions
//                   0..3 in order + SiLU, z. The slot's conv state is read, not written: the raw
//                   conv inputs of the four positions go to conv_in for the commit.
//   SglM4GdnCore    the recurrence over the four positions from the slot's state (the 1-row core's
//                   arithmetic per position, in order); the state after position t goes to ring[t]
//                   (the slot is not written: the commit copies ring[A - 1] once A is known).
//   SglM4GdnOProj   the gated RMSNorm of the four recurrent outputs (per head, norm weight,
//                   silu(z)) with the 1-row o_proj's bf16 round trips, then out_proj and the LL
//                   reduce + residual add of common/sgl_m4_oproj.cuh.
//   SglM4GdnCommit  once the verify sampler set A (and the track row), for every GDN layer: the
//                   slot's recurrent state = ring[A - 1], its conv state = the last three of (the
//                   slot's three previous inputs, conv_in[0 .. A - 1]); on a track round the same
//                   for the track row into SGLang's track slot.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY m4
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/sgl_m4_gemv.cuh"
#include "../common/sgl_m4_oproj.cuh"
#include "../common/sgl_m4_round.cuh"
#include "qwen3_5_35b_a3b_linear_front_common.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

// ---------------------------------------------------------------- front
struct SglM4GdnFront {
    static constexpr int kGateRows = kBRows + kARows;
    static constexpr int kRows = kGateRows + kQkvRows + kZRows;  // 6176
    static constexpr int kK = kHid;
    static constexpr int kConvTaps = 3;
    struct Args {
        const __nv_bfloat16* x;  // [4][2048] residual rows
        const __nv_bfloat16* norm_w;
        const __nv_bfloat16* qkv_w;
        const __nv_bfloat16* z_w;
        const __nv_bfloat16* b_w;
        const __nv_bfloat16* a_w;
        const float* a_log;
        const __nv_bfloat16* dt_bias;
        const __nv_bfloat16* conv_w;      // [4096, 1, 4]
        const __nv_bfloat16* conv_state;  // this layer's SGLang conv pool [slots, 4096, 3]
        const int* round;                 // common/sgl_m4_round.cuh
        __nv_bfloat16* qkv_out;           // [4][4096]
        __nv_bfloat16* z_out;             // [4][2048]
        float* beta_out;                  // [4][16]
        float* g_out;                     // [4][16]
        __nv_bfloat16* conv_in;           // [4][4096] raw conv inputs (bf16 projection)
        float eps;
    };
    static __device__ __forceinline__ const __nv_bfloat16* row(const Args& a, int r) {
        return r < kBRows      ? a.b_w + static_cast<size_t>(r) * kHid
               : r < kGateRows ? a.a_w + static_cast<size_t>(r - kBRows) * kHid
               : r < kGateRows + kQkvRows
                   ? a.qkv_w + static_cast<size_t>(r - kGateRows) * kHid
                   : a.z_w + static_cast<size_t>(r - kGateRows - kQkvRows) * kHid;
    }
    static __device__ __forceinline__ void load_xn(const Args& a, __nv_bfloat16* xn_s,
                                                   float* red_s) {
        m4_rms_norm_rows(a.x, kHid, a.norm_w, a.eps, xn_s, red_s);
    }
    static __device__ __forceinline__ void finish(const Args& a, int r, const float (&y)[4]) {
        if (r < kBRows) {
#pragma unroll
            for (int n = 0; n < kM4; ++n) {
                a.beta_out[n * kBRows + r] = sigmoid_f32(__bfloat162float(__float2bfloat16(y[n])));
            }
        } else if (r < kGateRows) {
            const int h = r - kBRows;
            const float a_log = a.a_log[h];
            const float dt = __bfloat162float(a.dt_bias[h]);
#pragma unroll
            for (int n = 0; n < kM4; ++n) {
                a.g_out[n * kARows + h] =
                    -expf(a_log) * softplus_f32(__bfloat162float(__float2bfloat16(y[n])) + dt);
            }
        } else if (r < kGateRows + kQkvRows) {
            // Causal conv over (s0, s1, s2, m0, m1, m2, m3): position n reads seq[n .. n + 3] as
            // ((s0 w0 + s2 w2) + (s1 w1 + m w3)) of the 1-row front.
            const int q = r - kGateRows;
            const int slot = a.round[kRMambaSlot];
            const __nv_bfloat16* cs =
                a.conv_state + (static_cast<size_t>(slot) * kQkvRows + q) * kConvTaps;
            const uint2 tap = *reinterpret_cast<const uint2*>(a.conv_w + static_cast<size_t>(q) * 4);
            const __nv_bfloat16* tw = reinterpret_cast<const __nv_bfloat16*>(&tap);
            float seq[kConvTaps + kM4];
#pragma unroll
            for (int i = 0; i < kConvTaps; ++i) seq[i] = __bfloat162float(cs[i]);
#pragma unroll
            for (int n = 0; n < kM4; ++n) {
                const __nv_bfloat16 m = __float2bfloat16(y[n]);
                seq[kConvTaps + n] = __bfloat162float(m);
                a.conv_in[n * kQkvRows + q] = m;
            }
            const float w0 = __bfloat162float(tw[0]), w1 = __bfloat162float(tw[1]);
            const float w2 = __bfloat162float(tw[2]), w3 = __bfloat162float(tw[3]);
#pragma unroll
            for (int n = 0; n < kM4; ++n) {
                const float p0 = seq[n] * w0;
                const float p1 = seq[n + 1] * w1;
                const float p2 = seq[n + 2] * w2;
                const float p3 = seq[n + 3] * w3;
                a.qkv_out[n * kQkvRows + q] = __float2bfloat16(silu_f32((p0 + p2) + (p1 + p3)));
            }
        } else {
            const int z = r - kGateRows - kQkvRows;
#pragma unroll
            for (int n = 0; n < kM4; ++n) a.z_out[n * kZRows + z] = __float2bfloat16(y[n]);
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

__device__ __forceinline__ float warp_sum_down(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ float warp_sum_bcast(float v) {
    return __shfl_sync(0xffffffffu, warp_sum_down(v), 0);
}

// grid (16 heads, 128 / kTileV); warp w of CTA (h, c) owns value column c kTileV + w of head h and
// keeps its 128-wide state row in registers (4 values per lane) through the four positions.
template <int kTileV>
__global__ __launch_bounds__(kTileV * 32) void SglM4GdnCoreKernel(
    const __nv_bfloat16* qkv, const float* beta, const float* g, const float* __restrict__ temporal,
    const int* __restrict__ round, float* __restrict__ ring, __nv_bfloat16* __restrict__ out) {
    const int head = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int value_col = blockIdx.y * kTileV + warp;
    const int qk_head = head / kGqaLocal;
    const size_t row_off =
        static_cast<size_t>(head) * kDim * kDim + static_cast<size_t>(value_col) * kDim;

    // PDL prologue: the slot's state row (written by the previous round's commit or by SGLang).
    const int slot = round[kRMambaSlot];
    const float* s_vec = temporal + static_cast<size_t>(slot) * kStateFloats + row_off;
    float s[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) s[t] = s_vec[lane + t * 32];
    NEXRT_PDL_WAIT();
    NEXRT_PDL_TRIGGER();

    // Every position's inputs in one load wave.
    float q_raw[kM4][4], k_raw[kM4][4], value[kM4], beta_h[kM4], g_h[kM4];
#pragma unroll
    for (int n = 0; n < kM4; ++n) {
        const __nv_bfloat16* row = qkv + n * (kVOff + kHeads * kDim);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            q_raw[n][t] = __bfloat162float(row[kQOff + qk_head * kDim + lane + t * 32]);
            k_raw[n][t] = __bfloat162float(row[kKOff + qk_head * kDim + lane + t * 32]);
        }
        value[n] = __bfloat162float(row[kVOff + head * kDim + value_col]);
        beta_h[n] = beta[n * kHeads + head];
        g_h[n] = g[n * kHeads + head];
    }

#pragma unroll
    for (int n = 0; n < kM4; ++n) {
        float q_sq = 0.0f, k_sq = 0.0f, qk_raw = 0.0f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            q_sq += q_raw[n][t] * q_raw[n][t];
            k_sq += k_raw[n][t] * k_raw[n][t];
            qk_raw += q_raw[n][t] * k_raw[n][t];
        }
        q_sq = warp_sum_down(q_sq);
        k_sq = warp_sum_down(k_sq);
        qk_raw = warp_sum_down(qk_raw);
        const float qn0 = rsqrtf(q_sq + kEps) * kScale;
        const float kn0 = rsqrtf(k_sq + kEps);
        const float q_norm = __shfl_sync(0xffffffffu, qn0, 0);
        const float k_norm = __shfl_sync(0xffffffffu, kn0, 0);
        const float qk_dot = __shfl_sync(0xffffffffu, qk_raw * qn0 * kn0, 0);
        const float decay = expf(g_h[n]);

        float kv_mem = 0.0f, q_mem = 0.0f, k_normed[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float qv = __fmul_rn(q_raw[n][t], q_norm);
            const float kv = __fmul_rn(k_raw[n][t], k_norm);
            kv_mem = __fmaf_rn(kv, s[t], kv_mem);
            q_mem = __fmaf_rn(qv, s[t], q_mem);
            k_normed[t] = kv;
        }
        const float kv_sum = warp_sum_bcast(kv_mem);
        const float q_sum = warp_sum_bcast(q_mem);
        const float delta = __fmul_rn(__fmaf_rn(-decay, kv_sum, value[n]), beta_h[n]);
        const float out_f = __fmaf_rn(decay, q_sum, __fmul_rn(delta, qk_dot));
        float* r_vec = ring + static_cast<size_t>(n) * kStateFloats + row_off;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            s[t] = __fmaf_rn(decay, s[t], __fmul_rn(k_normed[t], delta));
            r_vec[lane + t * 32] = s[t];
        }
        if (lane == 0) out[n * kHeads * kDim + head * kDim + value_col] = __float2bfloat16(out_f);
    }
}

// ---------------------------------------------------------------- output projection
// Thread t stages k = 8 t .. 8 t + 7 of each position; head t >> 4 spans 16 consecutive lanes,
// which reduce its rms (the 1-row GatedNormStaging, per position).
struct M4GatedNormStaging {
    struct Args {
        const __nv_bfloat16* rec;     // [4][16][128] the core's outputs
        const __nv_bfloat16* z;       // [4][2048]
        const __nv_bfloat16* norm_w;  // [128]
    };
    static __device__ __forceinline__ void stage(const Args& a, __nv_bfloat16* xs) {
        const int t = threadIdx.x;
        float nw[8];
        {
            const uint4 raw = *reinterpret_cast<const uint4*>(a.norm_w + ((t * 8) & (kDim - 1)));
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 v = __bfloat1622float2(p[e]);
                nw[2 * e] = v.x;
                nw[2 * e + 1] = v.y;
            }
        }
#pragma unroll
        for (int n = 0; n < kM4; ++n) {
            float o[8], zf[8];
            const uint4 oraw = *reinterpret_cast<const uint4*>(a.rec + n * kM4OLocal + t * 8);
            const uint4 zraw = *reinterpret_cast<const uint4*>(a.z + n * kM4OLocal + t * 8);
            const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&oraw);
            const __nv_bfloat162* zp = reinterpret_cast<const __nv_bfloat162*>(&zraw);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 v = __bfloat1622float2(op[e]);
                const float2 w = __bfloat1622float2(zp[e]);
                o[2 * e] = v.x;
                o[2 * e + 1] = v.y;
                zf[2 * e] = w.x;
                zf[2 * e + 1] = w.y;
            }
            float ss = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) ss = fmaf(o[e], o[e], ss);
#pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1)
                ss += __shfl_xor_sync(0xffffffffu, ss, offset);
            const float rms = rsqrtf(ss * (1.0f / static_cast<float>(kDim)) + kEps);
            __align__(16) __nv_bfloat16 xe[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float normed = m4o_round_bf16(o[e] * rms);
                const float weighted = m4o_round_bf16(nw[e] * normed);
                xe[e] = __float2bfloat16(weighted * silu_f32(zf[e]));
            }
            *reinterpret_cast<uint4*>(xs + n * kM4OLocal + t * 8) =
                *reinterpret_cast<const uint4*>(xe);
        }
    }
};

// ---------------------------------------------------------------- commit
// grid (layers, kCommitStateCtas + kCommitConvCtas): CTAs 0..31 copy 32 KiB of the layer's 1 MiB
// state each (8 16-byte vectors per thread, all loads in flight before the stores), CTAs 32..39 the
// conv channels (512 each).
constexpr int kCommitStateCtas = 32;
constexpr int kCommitConvCtas = 8;

__global__ __launch_bounds__(256) void SglM4GdnCommitKernel(
    const long long* __restrict__ temporal_layers, const long long* __restrict__ conv_layers,
    const long long* __restrict__ ring_layers, const long long* __restrict__ conv_in_layers,
    const int* __restrict__ round) {
    NEXRT_PDL_WAIT();
    NEXRT_PDL_TRIGGER();
    const int A = round[kRAccept];
    const int ts = round[kRTrackStep];
    const long long slot = round[kRMambaSlot];
    const long long tslot = round[kRTrackSlot];
    if (A < 1 || A > kM4 || round[kRStatus] != 0) return;  // nothing trustworthy to commit
    const int l = blockIdx.x;
    if (blockIdx.y < kCommitStateCtas) {
        constexpr int kVec = static_cast<int>(kStateFloats / 4 / kCommitStateCtas);  // 2048
        constexpr int kPer = kVec / 256;                                             // 8
        const float* ring = reinterpret_cast<const float*>(ring_layers[l]);
        float* temporal = reinterpret_cast<float*>(temporal_layers[l]);
        const int v0 = blockIdx.y * kVec + threadIdx.x;
        const float4* src = reinterpret_cast<const float4*>(ring + (A - 1) * kStateFloats) + v0;
        float4* dst = reinterpret_cast<float4*>(temporal + slot * kStateFloats) + v0;
        float4 buf[kPer];
#pragma unroll
        for (int i = 0; i < kPer; ++i) buf[i] = src[i * 256];
#pragma unroll
        for (int i = 0; i < kPer; ++i) dst[i * 256] = buf[i];
        if (ts >= 0) {
            const float4* tsrc = reinterpret_cast<const float4*>(ring + ts * kStateFloats) + v0;
            float4* tdst = reinterpret_cast<float4*>(temporal + tslot * kStateFloats) + v0;
#pragma unroll
            for (int i = 0; i < kPer; ++i) buf[i] = tsrc[i * 256];
#pragma unroll
            for (int i = 0; i < kPer; ++i) tdst[i * 256] = buf[i];
        }
    } else {
        __nv_bfloat16* conv = reinterpret_cast<__nv_bfloat16*>(conv_layers[l]);
        const __nv_bfloat16* in = reinterpret_cast<const __nv_bfloat16*>(conv_in_layers[l]);
        constexpr int kPerCta = kQkvRows / kCommitConvCtas;  // 512
        const int q0 = (blockIdx.y - kCommitStateCtas) * kPerCta;
        for (int q = q0 + threadIdx.x; q < q0 + kPerCta; q += blockDim.x) {
            __nv_bfloat16 seq[3 + kM4];
            __nv_bfloat16* cs = conv + (slot * kQkvRows + q) * 3;
#pragma unroll
            for (int i = 0; i < 3; ++i) seq[i] = cs[i];
#pragma unroll
            for (int n = 0; n < kM4; ++n) seq[3 + n] = in[n * kQkvRows + q];
            if (ts >= 0) {
                __nv_bfloat16* ct = conv + (tslot * kQkvRows + q) * 3;
#pragma unroll
                for (int i = 0; i < 3; ++i) ct[i] = seq[ts + 1 + i];
            }
#pragma unroll
            for (int i = 0; i < 3; ++i) cs[i] = seq[A + i];
        }
    }
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

extern "C" {

// x bf16 [4][2048]; the weights as the 1-row front (sgl_linear_front); conv_state bf16 [slots,
// 4096, 3] (read only); round int32[64]; qkv_out bf16 [4][4096]; z_out bf16 [4][2048]; beta_out,
// g_out fp32 [4][16]; conv_in bf16 [4][4096].
int Qwen35A3bSglM4GdnFrontLaunch(const void* x, const void* norm_w, const void* qkv_w,
                                 const void* z_w, const void* b_w, const void* a_w,
                                 const void* a_log, const void* dt_bias, const void* conv_w,
                                 const void* conv_state, const void* round, void* qkv_out,
                                 void* z_out, void* beta_out, void* g_out, void* conv_in, float eps,
                                 int pdl, void* stream) {
    using B = __nv_bfloat16;
    const SglM4GdnFront::Args a{static_cast<const B*>(x),
                                static_cast<const B*>(norm_w),
                                static_cast<const B*>(qkv_w),
                                static_cast<const B*>(z_w),
                                static_cast<const B*>(b_w),
                                static_cast<const B*>(a_w),
                                static_cast<const float*>(a_log),
                                static_cast<const B*>(dt_bias),
                                static_cast<const B*>(conv_w),
                                static_cast<const B*>(conv_state),
                                static_cast<const int*>(round),
                                static_cast<B*>(qkv_out),
                                static_cast<B*>(z_out),
                                static_cast<float*>(beta_out),
                                static_cast<float*>(g_out),
                                static_cast<B*>(conv_in),
                                eps};
    return static_cast<int>(sgl_m4_gemv_launch<SglM4GdnFront>(a, pdl, stream));
}

// qkv bf16 [4][4096]; beta, g fp32 [4][16]; temporal fp32 [slots, 16, 128, 128] (this layer's
// SGLang pool, read only); round int32[64]; ring fp32 [4][16][128][128]; out bf16 [4][16][128].
int Qwen35A3bSglM4GdnCoreLaunch(const void* qkv, const void* beta, const void* g,
                                const void* temporal, const void* round, void* ring, void* out,
                                int pdl, void* stream) {
    constexpr int kTileV = 4;
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(kHeads, kDim / kTileV), dim3(kTileV * 32), 0,
        static_cast<cudaStream_t>(stream), SglM4GdnCoreKernel<kTileV>,
        static_cast<const __nv_bfloat16*>(qkv), static_cast<const float*>(beta),
        static_cast<const float*>(g), static_cast<const float*>(temporal),
        static_cast<const int*>(round), static_cast<float*>(ring),
        static_cast<__nv_bfloat16*>(out)));
}

// temporal_layers / conv_layers / ring_layers / conv_in_layers: int64 [layers] base addresses of
// each GDN layer's SGLang temporal pool [slots][16][128][128] fp32, conv pool [slots][4096][3] bf16,
// ring [4][16][128][128] fp32 and conv inputs [4][4096] bf16; round int32[64].
int Qwen35A3bSglM4GdnCommitLaunch(const void* temporal_layers, const void* conv_layers,
                                  const void* ring_layers, const void* conv_in_layers,
                                  const void* round, int layers, int pdl, void* stream) {
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(layers, kCommitStateCtas + kCommitConvCtas), dim3(256), 0,
        static_cast<cudaStream_t>(stream), SglM4GdnCommitKernel,
        static_cast<const long long*>(temporal_layers), static_cast<const long long*>(conv_layers),
        static_cast<const long long*>(ring_layers), static_cast<const long long*>(conv_in_layers),
        static_cast<const int*>(round)));
}

long long Qwen35A3bSglM4OProjInboxBytes() { return static_cast<long long>(kM4OInboxBytes); }

// rec bf16 [4][16][128]; z bf16 [4][2048]; norm_w bf16 [128]; W bf16 [2048, 2048] (out_proj);
// ll_inbox int64 [ranks] peer inbox addresses (Qwen35A3bSglM4OProjInboxBytes() each); status
// int32; it_ctr uint32 [128] (zeroed once); x_resid bf16 [4][2048] += the reduced projection.
int Qwen35A3bSglM4GdnOProjLaunch(const void* rec, const void* z, const void* norm_w, const void* W,
                                 const void* ll_inbox, int* status, unsigned* it_ctr, int rank,
                                 int num_ranks, void* x_resid, int pdl, void* stream) {
    const M4GatedNormStaging::Args a{static_cast<const __nv_bfloat16*>(rec),
                                     static_cast<const __nv_bfloat16*>(z),
                                     static_cast<const __nv_bfloat16*>(norm_w)};
    return static_cast<int>(sgl_m4_oproj_launch<M4GatedNormStaging>(
        a, W, ll_inbox, status, it_ctr, rank, num_ranks, x_resid, pdl, stream));
}

}  // extern "C"
