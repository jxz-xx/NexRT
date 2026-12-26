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

// Gated DeltaNet recurrent core on SGLang's mamba pool (the SGLang-pool form of
// qwen3_5_35b_a3b_linear_recurrent_core_ctypes.cu, same arithmetic, bit-identical on the same
// inputs). The recurrent state is the request's slot of this layer's SGLang temporal pool,
// [slots, 16, 128 (V), 128 (K)] fp32, at the step record's mamba slot (common/sgl_step.cuh); once
// the step record is done the state is not written.
//
// Inputs:
//   qkv_out[4096] bf16 = query[1024] | key[1024] | value[2048], after qkv conv+SiLU
//   beta[16] fp32
//   g[16] fp32
//   temporal[slots, 16, 128, 128] fp32, the request's slot updated in place
//
// Output:
//   out[16,128] bf16
//
// No repeat_interleave is materialized. Local v-head h maps to q/k head h >> 1.

#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/pdl.cuh"
#include "../common/sgl_step.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
constexpr int kHeads = 16;
constexpr int kQKHeads = 8;
constexpr int kGqaLocal = 2;
constexpr int kDim = 128;
constexpr int kQOff = 0;
constexpr int kKOff = kQKHeads * kDim;      // 256
constexpr int kVOff = 2 * kQKHeads * kDim;  // 512
constexpr float kEps = 1.0e-6f;
constexpr float kScale = 0.08838834764831845f;  // 1/sqrt(128)

static_assert(kHeads == kQKHeads * kGqaLocal, "local GQA geometry mismatch");

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_sum_broadcast(float v) {
    return __shfl_sync(0xffffffffu, warp_sum(v), 0);
}

template <int kTileV>
__global__ __launch_bounds__(kTileV * 32) void SglRecurrentCoreKernel(
    const __nv_bfloat16* qkv_out, const float* beta, const float* g, float* __restrict__ temporal,
    const int* __restrict__ step, __nv_bfloat16* __restrict__ out) {
    static_assert(kDim % kTileV == 0, "value tile must divide 128");

    const int head = blockIdx.x;
    const int value_base = blockIdx.y * kTileV;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int value_col = value_base + warp;
    const int qk_head = head / kGqaLocal;
    const __nv_bfloat16* q_ptr = qkv_out + kQOff + qk_head * kDim;
    const __nv_bfloat16* k_ptr = qkv_out + kKOff + qk_head * kDim;

    // PDL prologue: the step record and this warp's state row of the request's slot, last written
    // by this kernel one step earlier (or by SGLang).
    const StepView sv = load_step(step);
    const bool active = head < kHeads && value_col < kDim;
    float* state_t = temporal + static_cast<size_t>(sv.mamba_slot) * kHeads * kDim * kDim;
    float* s_vec =
        state_t + (static_cast<size_t>(head) * kDim * kDim) + static_cast<size_t>(value_col) * kDim;
    float s_old[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        s_old[t] = active ? s_vec[lane + t * 32] : 0.0f;
    }
    NEXRT_PDL_WAIT();
    NEXRT_PDL_TRIGGER();
    if (!active) {
        return;
    }

    // One load wave: q, k, this warp's v value, beta and g are all independent loads. Every
    // warp then forms the q/k norms itself from the same lane partials and warp_sum tree the
    // single norm warp used, so no CTA barrier sits between the loads and the update.
    const __nv_bfloat16* v_ptr = qkv_out + kVOff + head * kDim;
    float q_raw[4], k_raw[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        q_raw[t] = __bfloat162float(q_ptr[lane + t * 32]);
        k_raw[t] = __bfloat162float(k_ptr[lane + t * 32]);
    }
    const float value = __bfloat162float(v_ptr[value_col]);
    const float beta_h = beta[head];
    const float g_h = g[head];
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    float qk_raw = 0.0f;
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

    float kv_mem = 0.0f;
    float q_mem = 0.0f;
    float k_normed[4];

    // Every fused multiply-add below is explicit: the contraction choice is part of the output
    // bits (decay * q_sum is the fused product of the output; delta * qk_dot is rounded first).
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float qv = __fmul_rn(q_raw[t], q_norm);
        const float kv = __fmul_rn(k_raw[t], k_norm);
        const float sv = s_old[t];
        kv_mem = __fmaf_rn(kv, sv, kv_mem);
        q_mem = __fmaf_rn(qv, sv, q_mem);
        k_normed[t] = kv;
    }

    const float kv_sum = warp_sum_broadcast(kv_mem);
    const float q_sum = warp_sum_broadcast(q_mem);

    const float delta = __fmul_rn(__fmaf_rn(-decay, kv_sum, value), beta_h);
    const float out_f = __fmaf_rn(decay, q_sum, __fmul_rn(delta, qk_dot));

    if (!sv.done) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int i = lane + t * 32;
            s_vec[i] = __fmaf_rn(decay, s_old[t], __fmul_rn(k_normed[t], delta));
        }
    }

    if (lane == 0) {
        out[head * kDim + value_col] = __float2bfloat16(out_f);
    }
}

template <int kTileV>
int launch_sgl_recurrent_core(const void* qkv_out, const float* beta, const float* g,
                              float* temporal, const void* step, void* out, void* stream,
                              bool pdl) {
    return static_cast<int>(NexrtLaunchKernel(
        pdl, dim3(kHeads, kDim / kTileV), dim3(kTileV * 32), 0,
        reinterpret_cast<cudaStream_t>(stream), SglRecurrentCoreKernel<kTileV>,
        reinterpret_cast<const __nv_bfloat16*>(qkv_out), beta, g, temporal,
        reinterpret_cast<const int*>(step), reinterpret_cast<__nv_bfloat16*>(out)));
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

// temporal: fp32 [slots, 16, 128, 128] (this layer's SGLang pool); step int32[32].
extern "C" int Qwen35A3bSglLinearRecurrentLaunch(const void* qkv_out, const float* beta,
                                                 const float* g, float* temporal, const void* step,
                                                 void* out, void* stream) {
    return launch_sgl_recurrent_core<4>(qkv_out, beta, g, temporal, step, out, stream, false);
}

// PDL form for the 1-batch step graph (see ../common/pdl.cuh for the prologue contract).
extern "C" int Qwen35A3bSglLinearRecurrentPdlLaunch(const void* qkv_out, const float* beta,
                                                    const float* g, float* temporal,
                                                    const void* step, void* out, void* stream) {
    return launch_sgl_recurrent_core<4>(qkv_out, beta, g, temporal, step, out, stream, true);
}

extern "C" const char* qwen3_5_35b_a3b_sgl_linear_recurrent_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
