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

// GDN front projection of one qwen3_5_35b_a3b TP=2 rank, single-token decode, BF16 weights, as one
// ring-streamed projection (common/bf16_ring_gemv.cuh) over 6176 rows:
//   16 b rows, 16 a rows                              -> beta_out, g_out
//   4096 qkv rows (q 1024 | k 1024 | v 2048)          -> conv (4 taps) + SiLU -> qkv_out, conv state
//   2048 z rows                                       -> z_out
// of the input RMSNorm output xn = bf16(x * rms * gamma), gamma = 1 + input_layernorm. The conv, SiLU
// and gate epilogues are in qwen3_5_35b_a3b_linear_front_common.cuh.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/bf16_ring_gemv.cuh"
#include "qwen3_5_35b_a3b_linear_front_common.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

struct GdnFrontRing {
    static constexpr int kGateRows = kBRows + kARows;
    static constexpr int kRows = kGateRows + kQkvRows + kZRows;  // 6176
    struct Args {
        const __nv_bfloat16* x;  // the immediate predecessor's output
        const float* gamma;
        float eps;
        const __nv_bfloat16* qkvz_w;  // [6144, 2048]: q | k | v | z of this rank
        const __nv_bfloat16* b_w;     // [16, 2048]
        const __nv_bfloat16* a_w;     // [16, 2048]
        const float* a_log_dt;        // [32]: A_log | dt_bias
        const __nv_bfloat16* conv_w;  // [4096, 4]
        __nv_bfloat16* conv_state4;   // [4096, 4]: three history taps, updated in place
        __nv_bfloat16* qkv_out;
        __nv_bfloat16* z_out;
        float* beta_out;
        float* g_out;
    };

    __device__ static const __nv_bfloat16* row(const Args& a, int r) {
        return r < kBRows      ? a.b_w + static_cast<size_t>(r) * kHid
               : r < kGateRows ? a.a_w + static_cast<size_t>(r - kBRows) * kHid
                               : a.qkvz_w + static_cast<size_t>(r - kGateRows) * kHid;
    }

    // Epilogue inputs, loaded in the PDL prologue: the conv taps and the conv state (written by this
    // kernel one step earlier), or A_log and dt_bias.
    struct Lane {
        uint2 tap_w = make_uint2(0u, 0u), tap_st = make_uint2(0u, 0u);
        float a_log = 0.0f, dt_bias = 0.0f;
        __device__ Lane(const Args& a, int r, bool live) {
            if (live && r >= kGateRows && r < kGateRows + kQkvRows) {
                const size_t q = static_cast<size_t>(r - kGateRows);
                tap_w = *reinterpret_cast<const uint2*>(a.conv_w + q * 4);
                tap_st = *reinterpret_cast<const uint2*>(a.conv_state4 + q * 4);
            } else if (live && r >= kBRows && r < kGateRows) {
                a_log = a.a_log_dt[r - kBRows];
                dt_bias = a.a_log_dt[kARows + r - kBRows];
            }
        }
        __device__ unsigned dep() const {
            return tap_w.x ^ tap_st.y ^ __float_as_uint(a_log) ^ __float_as_uint(dt_bias);
        }
    };

    __device__ static void finish(const Args& a, int r, float y, const Lane& l) {
        if (r < kBRows) {
            a.beta_out[r] = sigmoid_f32(__bfloat162float(__float2bfloat16(y)));
        } else if (r < kGateRows) {
            a.g_out[r - kBRows] =
                -expf(l.a_log) * softplus_f32(__bfloat162float(__float2bfloat16(y)) + l.dt_bias);
        } else if (r < kGateRows + kQkvRows) {
            // Causal conv ((s0 w0 + s2 w2) + (s1 w1 + m w3)), then the state shift (s1, s2, m).
            const int q = r - kGateRows;
            const __nv_bfloat16* tw = reinterpret_cast<const __nv_bfloat16*>(&l.tap_w);
            const __nv_bfloat16* ts = reinterpret_cast<const __nv_bfloat16*>(&l.tap_st);
            const __nv_bfloat16 mixed = __float2bfloat16(y);
            const float p0 = __bfloat162float(ts[0]) * __bfloat162float(tw[0]);
            const float p1 = __bfloat162float(ts[1]) * __bfloat162float(tw[1]);
            const float p2 = __bfloat162float(ts[2]) * __bfloat162float(tw[2]);
            const float p3 = __bfloat162float(mixed) * __bfloat162float(tw[3]);
            a.qkv_out[q] = __float2bfloat16(silu_f32((p0 + p2) + (p1 + p3)));
            __align__(8) const __nv_bfloat16 next[4] = {ts[1], ts[2], mixed, ts[3]};
            *reinterpret_cast<uint2*>(a.conv_state4 + static_cast<size_t>(q) * 4) =
                *reinterpret_cast<const uint2*>(next);
        } else {
            z_epilogue(r - kGateRows, y, a.z_out);
        }
    }
};

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

// x bf16 [2048]; gamma fp32 [2048] (1 + input_layernorm); qkvz_w bf16 [6144, 2048] (q | k | v | z of
// this rank); b_w, a_w bf16 [16, 2048]; a_log_dt fp32 [32] (A_log | dt_bias); conv_w bf16 [4096, 4];
// conv_state4 bf16 [4096, 4] (three history taps, updated in place).
extern "C" int Qwen35A3bBf16LinearFrontLaunch(const void* x, const float* gamma, const void* qkvz_w,
                                              const void* b_w, const void* a_w,
                                              const float* a_log_dt, const void* conv_w,
                                              void* conv_state4, void* qkv_out, void* z_out,
                                              float* beta_out, float* g_out, int pdl,
                                              void* stream) {
    const GdnFrontRing::Args a{reinterpret_cast<const __nv_bfloat16*>(x),
                               gamma,
                               1e-6f,
                               reinterpret_cast<const __nv_bfloat16*>(qkvz_w),
                               reinterpret_cast<const __nv_bfloat16*>(b_w),
                               reinterpret_cast<const __nv_bfloat16*>(a_w),
                               a_log_dt,
                               reinterpret_cast<const __nv_bfloat16*>(conv_w),
                               reinterpret_cast<__nv_bfloat16*>(conv_state4),
                               reinterpret_cast<__nv_bfloat16*>(qkv_out),
                               reinterpret_cast<__nv_bfloat16*>(z_out),
                               beta_out,
                               g_out};
    return static_cast<int>(ring_gemv_launch<GdnFrontRing>(a, pdl, stream));
}

extern "C" const char* qwen3_5_35b_a3b_bf16_linear_front_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
