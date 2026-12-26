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

// Full-attention QKV projection on SGLang's tensors (the SGLang-pool form of
// qwen3_5_35b_a3b_bf16_qkv_ctypes.cu): the weight is SGLang's qkv_proj shard [4608, 2048] (8 heads x
// [256 q | 256 gate], then the rank's 256 k and 256 v rows), the input norm weight is SGLang's bf16
// input_layernorm (scaled by 1 + w in-kernel), and k / v land in SGLang's KV pool at the row of the
// step's position: k_buffer[req_to_token[req, S]] (common/sgl_step.cuh). q and the gate go to
// scratch buffers. Once the step record is done, k and v are not written.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/sgl_ring_gemv.cuh"
#include "../common/sgl_step.cuh"
#include "qwen3_5_35b_a3b_qkv_common.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

struct SglAttnQkvRing {
    static constexpr int kRows = kTotalRows;  // 4608
    struct Args {
        const __nv_bfloat16* x;  // the immediate predecessor's output
        const __nv_bfloat16* norm_w;
        float eps;
        const __nv_bfloat16* W;
        __nv_bfloat16* q_out;
        __nv_bfloat16* gate_out;
        __nv_bfloat16* k_buffer;  // SGLang KV pool of this layer: [rows, 256]
        __nv_bfloat16* v_buffer;
        const int* step;          // common/sgl_step.cuh
        const int* req_to_token;  // SGLang req_to_token [reqs, rt_stride]
        long long rt_stride;
    };
    __device__ static const __nv_bfloat16* row(const Args& a, int r) {
        return a.W + static_cast<size_t>(r) * kHid;
    }
    struct Lane {
        int kv = 0;         // KV row of the step's position
        bool write = true;  // false once the step record is done
        __device__ Lane(const Args& a, int r, bool live) {
            if (live && r >= kQEnd) {
                const StepView s = load_step(a.step);
                write = s.done == 0;
                kv = kv_row(a.req_to_token, a.rt_stride, s.req, s.pos);
            }
        }
        __device__ unsigned dep() const { return static_cast<unsigned>(kv); }
    };
    __device__ static void finish(const Args& a, int r, float y, const Lane& l) {
        if (r >= kQEnd && !l.write) return;
        scatter_row(r, y, a.q_out, a.gate_out, a.k_buffer, a.v_buffer, l.kv);
    }
};

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

// x bf16 [2048] (the residual stream); norm_w bf16 [2048] (input_layernorm); W bf16 [4608, 2048];
// k_buffer / v_buffer bf16 [rows, 256] (SGLang's pool of this layer); step int32[32];
// req_to_token int32 [reqs, rt_stride].
extern "C" int Qwen35A3bSglQkvLaunch(const void* x, const void* norm_w, const void* W, void* q_out,
                                     void* gate_out, void* k_buffer, void* v_buffer,
                                     const void* step, const void* req_to_token,
                                     long long rt_stride, float eps, int pdl, void* stream) {
    const SglAttnQkvRing::Args a{reinterpret_cast<const __nv_bfloat16*>(x),
                                 reinterpret_cast<const __nv_bfloat16*>(norm_w),
                                 eps,
                                 reinterpret_cast<const __nv_bfloat16*>(W),
                                 reinterpret_cast<__nv_bfloat16*>(q_out),
                                 reinterpret_cast<__nv_bfloat16*>(gate_out),
                                 reinterpret_cast<__nv_bfloat16*>(k_buffer),
                                 reinterpret_cast<__nv_bfloat16*>(v_buffer),
                                 reinterpret_cast<const int*>(step),
                                 reinterpret_cast<const int*>(req_to_token),
                                 rt_stride};
    return static_cast<int>(sgl_ring_gemv_launch<SglAttnQkvRing>(a, pdl, stream));
}

extern "C" const char* qwen3_5_35b_a3b_sgl_qkv_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
