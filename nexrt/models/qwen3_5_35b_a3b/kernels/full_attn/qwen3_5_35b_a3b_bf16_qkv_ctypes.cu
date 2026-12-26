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

// Full-attention QKV projection of one qwen3_5_35b_a3b TP=2 rank, single-token decode, BF16 weights:
// 4608 rows (8 heads x [256 q | 256 gate], one KV head's 256 k and 256 v rows) of the input RMSNorm
// output xn = bf16(x * rms * gamma), gamma = 1 + input_layernorm, as one ring-streamed projection
// (common/bf16_ring_gemv.cuh). q and the gate go to their buffers, k and v to the caches at the
// decode position (slot[1]).
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/bf16_ring_gemv.cuh"
#include "qwen3_5_35b_a3b_qkv_common.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

struct AttnQkvRing {
    static constexpr int kRows = kTotalRows;  // 4608
    struct Args {
        const __nv_bfloat16* x;  // the immediate predecessor's output
        const float* gamma;
        float eps;
        const __nv_bfloat16* W;
        __nv_bfloat16* q_out;
        __nv_bfloat16* gate_out;
        __nv_bfloat16* k_cache;
        __nv_bfloat16* v_cache;
        const unsigned int* slot;  // [token, S]: written by the previous step
    };
    __device__ static const __nv_bfloat16* row(const Args& a, int r) {
        return a.W + static_cast<size_t>(r) * kHid;
    }
    struct Lane {
        int pos = 0;
        __device__ Lane(const Args& a, int, bool live) {
            if (live) pos = static_cast<int>(a.slot[1]);
        }
        __device__ unsigned dep() const { return static_cast<unsigned>(pos); }
    };
    __device__ static void finish(const Args& a, int r, float y, const Lane& l) {
        scatter_row(r, y, a.q_out, a.gate_out, a.k_cache, a.v_cache, l.pos);
    }
};

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

// x bf16 [2048] (the residual stream); gamma fp32 [2048]; W bf16 [4608, 2048] (q|gate interleaved
// per head, then k, then v); slot int32 [token, S] (k and v land at position S).
extern "C" int Qwen35A3bBf16QkvLaunch(const void* x, const float* gamma, const void* W, void* q_out,
                                      void* gate_out, void* k_cache, void* v_cache,
                                      const void* slot, float eps, int pdl, void* stream) {
    const AttnQkvRing::Args a{reinterpret_cast<const __nv_bfloat16*>(x),
                              gamma,
                              eps,
                              reinterpret_cast<const __nv_bfloat16*>(W),
                              reinterpret_cast<__nv_bfloat16*>(q_out),
                              reinterpret_cast<__nv_bfloat16*>(gate_out),
                              reinterpret_cast<__nv_bfloat16*>(k_cache),
                              reinterpret_cast<__nv_bfloat16*>(v_cache),
                              reinterpret_cast<const unsigned int*>(slot)};
    return static_cast<int>(ring_gemv_launch<AttnQkvRing>(a, pdl, stream));
}

extern "C" const char* qwen3_5_35b_a3b_bf16_qkv_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
