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

// q/k RMSNorm + partial RoPE on SGLang's KV pool (the SGLang-pool form of
// qwen3_5_35b_a3b_norm_rope_ctypes.cu): 8 query heads (q_out) and the rank's KV head, normalized in
// place at the step's KV row k_buffer[req_to_token[req, S]] (common/sgl_step.cuh). The RoPE angle
// is the position S (+ the record's RoPE shift word: 1 for MTP draft steps); the row is wherever
// SGLang allocated it. Once the step record is done, the key
// is neither read back nor written.
// rms_norm(x, w) = x * rsqrt(mean(x^2) + eps) * (1 + w), then RoPE on the first 64 dims, with the
// arithmetic of the qwen3_5_35b_a3b_norm_rope_ctypes.cu kernel (bit-identical on the same inputs).
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/pdl.cuh"
#include "../common/sgl_step.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
constexpr int kHeadDim = 256;
constexpr int kRot = 64;
constexpr int kNqHeads = 8;
constexpr int kNheads = 9;  // 8 q + 1 k
constexpr float kEps = 1e-6f;

__device__ __forceinline__ float butterfly(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Load VPT contiguous bf16 from g -> float regs r[], and copy (vectorized) to shared sh[].
template <int VPT>
__device__ __forceinline__ void load_chunk(const __nv_bfloat16* __restrict__ g,
                                           float* __restrict__ r, __nv_bfloat16* __restrict__ sh) {
    static_assert(VPT == 2 || VPT == 4 || VPT == 8, "VPT in {2,4,8}");
    if constexpr (VPT == 8) {
        const int4 v = *reinterpret_cast<const int4*>(g);
        *reinterpret_cast<int4*>(sh) = v;
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(b[i]);
            r[2 * i] = f.x;
            r[2 * i + 1] = f.y;
        }
    } else if constexpr (VPT == 4) {
        const int2 v = *reinterpret_cast<const int2*>(g);
        *reinterpret_cast<int2*>(sh) = v;
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float2 f = __bfloat1622float2(b[i]);
            r[2 * i] = f.x;
            r[2 * i + 1] = f.y;
        }
    } else {
        const int v = *reinterpret_cast<const int*>(g);
        *reinterpret_cast<int*>(sh) = v;
        const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f = __bfloat1622float2(b);
        r[0] = f.x;
        r[1] = f.y;
    }
}

template <int T>
__global__ __launch_bounds__(T) void SglNormRopeQkKernel(
    const __nv_bfloat16* q_raw, __nv_bfloat16* k_buffer, const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn, const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab, __nv_bfloat16* __restrict__ q_out,
    const int* __restrict__ step, const int* __restrict__ req_to_token, long long rt_stride) {
    // Trigger before the wait: the attention after this kernel L2-warms history keys while the
    // qkv projection still runs; its own wait still orders it after this kernel.
    NEXRT_PDL_TRIGGER();
    constexpr int VPT = kHeadDim / T, W = T / 32;
    const int cta = blockIdx.x, tid = threadIdx.x;
    const StepView sv = load_step(step);  // written by the previous step's sampler
    const int pos = sv.pos;
    const int rope_pos = pos + step[kStepRopeShift];
    if (cta >= kNqHeads && sv.done) return;  // the burst is over: leave the KV row alone
    // CTA = head: 0..7 query heads, 8 the KV head.
    // explicit 16B alignment: load_chunk stores int4 into &x_sh[d0]; without it the
    // alignment is layout luck that any extra __shared__ declared above would break
    __shared__ __align__(16) __nv_bfloat16 x_sh[kHeadDim], w_sh[kHeadDim];
    __shared__ float red[W > 1 ? W : 1];
    const __nv_bfloat16* src;
    const __nv_bfloat16* wt;
    __nv_bfloat16* dst;
    if (cta < kNqHeads) {
        src = q_raw + cta * kHeadDim;
        wt = qn;
        dst = q_out + cta * kHeadDim;
    } else {
        const int row = kv_row(req_to_token, rt_stride, sv.req, pos);
        __nv_bfloat16* kp = k_buffer + static_cast<size_t>(row) * kHeadDim;
        src = kp;
        wt = kn;
        dst = kp;
    }
    const int d0 = tid * VPT;
    float xr[VPT], wr[VPT];
    // PDL prologue: the norm weight is static; q/k are the predecessor's output.
    load_chunk<VPT>(wt + d0, wr, &w_sh[d0]);
    NEXRT_PDL_WAIT();
    load_chunk<VPT>(src + d0, xr, &x_sh[d0]);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < VPT; ++e) ss += xr[e] * xr[e];
    ss = butterfly(ss);
    if constexpr (W > 1) {
        const int warp = tid >> 5, lane = tid & 31;
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        ss = 0.f;
#pragma unroll
        for (int w = 0; w < W; ++w) ss += red[w];
    } else
        __syncthreads();
    const float rms = rsqrtf(ss * (1.0f / kHeadDim) + kEps);
    const float* cosv = cos_tab + static_cast<size_t>(rope_pos) * (kRot / 2);
    const float* sinv = sin_tab + static_cast<size_t>(rope_pos) * (kRot / 2);
#pragma unroll
    for (int e = 0; e < VPT; ++e) {
        const int d = d0 + e;
        const float nd = xr[e] * rms * (1.0f + wr[e]);
        if (d < kRot) {
            const int p = d ^ 32;
            const float np = __bfloat162float(x_sh[p]) * rms * (1.0f + __bfloat162float(w_sh[p]));
            const int ang = d & 31;
            const float c = cosv[ang], s = sinv[ang];
            dst[d] = __float2bfloat16((d < 32) ? (nd * c - np * s) : (nd * c + np * s));
        } else
            dst[d] = __float2bfloat16(nd);
    }
}

template <int T>
int launch_sgl_norm_rope_qk(const void* q_raw, void* k_buffer, const void* qn, const void* kn,
                            const float* cos_tab, const float* sin_tab, void* q_out,
                            const void* step, const void* req_to_token, long long rt_stride,
                            void* stream, bool pdl) {
    return static_cast<int>(NexrtLaunchKernel(
        pdl, dim3(kNheads), dim3(T), 0, reinterpret_cast<cudaStream_t>(stream),
        SglNormRopeQkKernel<T>, reinterpret_cast<const __nv_bfloat16*>(q_raw),
        reinterpret_cast<__nv_bfloat16*>(k_buffer), reinterpret_cast<const __nv_bfloat16*>(qn),
        reinterpret_cast<const __nv_bfloat16*>(kn), cos_tab, sin_tab,
        reinterpret_cast<__nv_bfloat16*>(q_out), reinterpret_cast<const int*>(step),
        reinterpret_cast<const int*>(req_to_token), rt_stride));
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

// q_raw bf16 [8, 256]; k_buffer bf16 [rows, 256] (SGLang's pool of this layer); qn / kn bf16 [256];
// cos_tab / sin_tab fp32 [positions, 32]; q_out bf16 [8, 256]; step int32[32];
// req_to_token int32 [reqs, rt_stride].
extern "C" int Qwen35A3bSglNormRopeQkLaunch(const void* q_raw, void* k_buffer, const void* qn,
                                            const void* kn, const float* cos_tab,
                                            const float* sin_tab, void* q_out, const void* step,
                                            const void* req_to_token, long long rt_stride,
                                            void* stream) {
    return launch_sgl_norm_rope_qk<128>(q_raw, k_buffer, qn, kn, cos_tab, sin_tab, q_out, step,
                                        req_to_token, rt_stride, stream, false);
}

// PDL form for the 1-batch step graph (see ../common/pdl.cuh for the prologue contract).
extern "C" int Qwen35A3bSglNormRopeQkPdlLaunch(const void* q_raw, void* k_buffer, const void* qn,
                                               const void* kn, const float* cos_tab,
                                               const float* sin_tab, void* q_out, const void* step,
                                               const void* req_to_token, long long rt_stride,
                                               void* stream) {
    return launch_sgl_norm_rope_qk<128>(q_raw, k_buffer, qn, kn, cos_tab, sin_tab, q_out, step,
                                        req_to_token, rt_stride, stream, true);
}

extern "C" const char* qwen3_5_35b_a3b_sgl_norm_rope_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
