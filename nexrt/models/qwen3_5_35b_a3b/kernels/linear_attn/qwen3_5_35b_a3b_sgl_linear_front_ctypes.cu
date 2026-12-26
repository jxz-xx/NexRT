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

// GDN front projection on SGLang's tensors (the SGLang-pool form of
// qwen3_5_35b_a3b_bf16_linear_front_ctypes.cu), one ring-streamed projection
// (common/sgl_ring_gemv.cuh) over 6176 rows:
//   16 b rows (in_proj_b), 16 a rows (in_proj_a)      -> beta_out, g_out
//   4096 qkv rows (in_proj_qkv: q 1024 | k 1024 | v 2048) -> conv (4 taps) + SiLU -> qkv_out, conv state
//   2048 z rows (in_proj_z)                           -> z_out
// of the input RMSNorm output xn = bf16(x * rms * (1 + w)), w = SGLang's bf16 input_layernorm. The
// weights are SGLang's parameters as stored (A_log fp32, dt_bias bf16, conv1d [4096, 1, 4]); the
// conv state is the request's slot of SGLang's mamba pool, [4096][3] bf16 per slot (the three
// previous inputs, oldest first), at the step record's mamba slot (common/sgl_step.cuh). The
// arithmetic is that of the BF16 front, so both are bit-identical on the same inputs. Once the
// step record is done, the conv state is not written.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/sgl_ring_gemv.cuh"
#include "../common/sgl_step.cuh"
#include "qwen3_5_35b_a3b_linear_front_common.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

struct SglGdnFrontRing {
    static constexpr int kGateRows = kBRows + kARows;
    static constexpr int kRows = kGateRows + kQkvRows + kZRows;  // 6176
    static constexpr int kConvTaps = 3;  // SGLang conv state: the previous three inputs
    struct Args {
        const __nv_bfloat16* x;  // the immediate predecessor's output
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
        const int* step;               // common/sgl_step.cuh
        __nv_bfloat16* qkv_out;
        __nv_bfloat16* z_out;
        float* beta_out;
        float* g_out;
    };

    __device__ static const __nv_bfloat16* row(const Args& a, int r) {
        return r < kBRows      ? a.b_w + static_cast<size_t>(r) * kHid
               : r < kGateRows ? a.a_w + static_cast<size_t>(r - kBRows) * kHid
               : r < kGateRows + kQkvRows
                   ? a.qkv_w + static_cast<size_t>(r - kGateRows) * kHid
                   : a.z_w + static_cast<size_t>(r - kGateRows - kQkvRows) * kHid;
    }

    // Epilogue inputs, loaded in the PDL prologue: the conv taps and the request's conv state
    // (written one step earlier, or by SGLang), or A_log and dt_bias.
    struct Lane {
        uint2 tap_w = make_uint2(0u, 0u);
        __nv_bfloat16 st[kConvTaps];
        __nv_bfloat16* state = nullptr;  // null: no conv-state write (not a conv row, or done)
        float a_log = 0.0f, dt_bias = 0.0f;
        __device__ Lane(const Args& a, int r, bool live) {
#pragma unroll
            for (int i = 0; i < kConvTaps; ++i) st[i] = __float2bfloat16(0.0f);
            if (live && r >= kGateRows && r < kGateRows + kQkvRows) {
                const size_t q = static_cast<size_t>(r - kGateRows);
                const StepView s = load_step(a.step);
                __nv_bfloat16* cs =
                    a.conv_state + (static_cast<size_t>(s.mamba_slot) * kQkvRows + q) * kConvTaps;
                tap_w = *reinterpret_cast<const uint2*>(a.conv_w + q * 4);
#pragma unroll
                for (int i = 0; i < kConvTaps; ++i) st[i] = cs[i];
                if (!s.done) state = cs;
            } else if (live && r >= kBRows && r < kGateRows) {
                a_log = a.a_log[r - kBRows];
                dt_bias = __bfloat162float(a.dt_bias[r - kBRows]);
            }
        }
        __device__ unsigned dep() const {
            return tap_w.x ^ static_cast<unsigned>(__bfloat16_as_ushort(st[0])) ^
                   static_cast<unsigned>(__bfloat16_as_ushort(st[2])) ^ __float_as_uint(a_log) ^
                   __float_as_uint(dt_bias);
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
            const __nv_bfloat16 mixed = __float2bfloat16(y);
            const float p0 = __bfloat162float(l.st[0]) * __bfloat162float(tw[0]);
            const float p1 = __bfloat162float(l.st[1]) * __bfloat162float(tw[1]);
            const float p2 = __bfloat162float(l.st[2]) * __bfloat162float(tw[2]);
            const float p3 = __bfloat162float(mixed) * __bfloat162float(tw[3]);
            a.qkv_out[q] = __float2bfloat16(silu_f32((p0 + p2) + (p1 + p3)));
            if (l.state) {
                l.state[0] = l.st[1];
                l.state[1] = l.st[2];
                l.state[2] = mixed;
            }
        } else {
            z_epilogue(r - kGateRows, y, a.z_out);
        }
    }
};

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

// x bf16 [2048]; norm_w bf16 [2048] (input_layernorm); qkv_w bf16 [4096, 2048]; z_w bf16
// [2048, 2048]; b_w, a_w bf16 [16, 2048]; a_log fp32 [16]; dt_bias bf16 [16]; conv_w bf16
// [4096, 1, 4]; conv_state bf16 [slots, 4096, 3] (this layer's SGLang pool); step int32[32].
extern "C" int Qwen35A3bSglLinearFrontLaunch(const void* x, const void* norm_w, const void* qkv_w,
                                             const void* z_w, const void* b_w, const void* a_w,
                                             const void* a_log, const void* dt_bias,
                                             const void* conv_w, void* conv_state, const void* step,
                                             void* qkv_out, void* z_out, void* beta_out,
                                             void* g_out, int pdl, void* stream) {
    const SglGdnFrontRing::Args a{reinterpret_cast<const __nv_bfloat16*>(x),
                                  reinterpret_cast<const __nv_bfloat16*>(norm_w),
                                  1e-6f,
                                  reinterpret_cast<const __nv_bfloat16*>(qkv_w),
                                  reinterpret_cast<const __nv_bfloat16*>(z_w),
                                  reinterpret_cast<const __nv_bfloat16*>(b_w),
                                  reinterpret_cast<const __nv_bfloat16*>(a_w),
                                  reinterpret_cast<const float*>(a_log),
                                  reinterpret_cast<const __nv_bfloat16*>(dt_bias),
                                  reinterpret_cast<const __nv_bfloat16*>(conv_w),
                                  reinterpret_cast<__nv_bfloat16*>(conv_state),
                                  reinterpret_cast<const int*>(step),
                                  reinterpret_cast<__nv_bfloat16*>(qkv_out),
                                  reinterpret_cast<__nv_bfloat16*>(z_out),
                                  reinterpret_cast<float*>(beta_out),
                                  reinterpret_cast<float*>(g_out)};
    return static_cast<int>(sgl_ring_gemv_launch<SglGdnFrontRing>(a, pdl, stream));
}

extern "C" const char* qwen3_5_35b_a3b_sgl_linear_front_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
