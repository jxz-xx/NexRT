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

// Full-attention output projection of one qwen3_5_35b_a3b TP=2 rank with BF16 weights: the attention
// output (8 heads x 256) times sigmoid(gate), o_proj [2048, 2048], LL reduce across the ranks,
// residual add (common/bf16_oproj_ll.cuh).
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#include "../common/bf16_oproj_ll.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

// Thread t stages the 8 consecutive inputs k = 8t .. 8t + 7 (one 16-byte load each of ctx and gate).
struct SigmoidGateStaging {
    static_assert(kLocal == 256 * 8, "8 values per thread");
    struct Args {
        const __nv_bfloat16* attn;               // the immediate predecessor's output
        const __nv_bfloat16* __restrict__ gate;  // the q projection's gate half, two launches back
    };
    struct Prologue {
        uint4 g8;
        __device__ __forceinline__ Prologue(const Args& a, int tid)
            : g8(*reinterpret_cast<const uint4*>(a.gate + tid * 8)) {}
        __device__ __forceinline__ unsigned dep() const { return g8.x ^ g8.w; }
        // attn * sigmoid(gate) as bf16 tensor ops: sigmoid rounds to bf16, so does the product.
        __device__ __forceinline__ void stage(const Args& a, float* x_eff, int tid, int, int) {
            const uint4 c8 = *reinterpret_cast<const uint4*>(a.attn + tid * 8);
            const __nv_bfloat162* c = reinterpret_cast<const __nv_bfloat162*>(&c8);
            const __nv_bfloat162* g = reinterpret_cast<const __nv_bfloat162*>(&g8);
            float xe[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 cv = __bfloat1622float2(c[i]);
                const float2 gv = __bfloat1622float2(g[i]);
                xe[2 * i] = round_bf16(cv.x * round_bf16(sigmoid_f32(gv.x)));
                xe[2 * i + 1] = round_bf16(cv.y * round_bf16(sigmoid_f32(gv.y)));
            }
            reinterpret_cast<float4*>(x_eff + tid * 8)[0] = make_float4(xe[0], xe[1], xe[2], xe[3]);
            reinterpret_cast<float4*>(x_eff + tid * 8)[1] = make_float4(xe[4], xe[5], xe[6], xe[7]);
        }
    };
};

template <bool kWaitPf>
__global__ __launch_bounds__(256, 1) void AttnOProjLlBf16Kernel(
    SigmoidGateStaging::Args args, const __nv_bfloat16* __restrict__ W,
    const unsigned long long* __restrict__ ll_inbox, int* __restrict__ status,
    unsigned* __restrict__ it_ctr, int rank, int num_ranks, __nv_bfloat16* __restrict__ x_resid,
    const char* __restrict__ pf_base, long pf_bytes) {
    oproj_ll_bf16_body<SigmoidGateStaging, kWaitPf>(args, W, ll_inbox, status, it_ctr, rank,
                                                    num_ranks, x_resid, pf_base, pf_bytes);
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

extern "C" long long Qwen35A3bBf16AttnOProjLlInboxBytes() {
    return static_cast<long long>(kLlInboxBytes);
}

// attn bf16 [8 x 256]; gate bf16 [2048]; W bf16 [2048, 2048] (o_proj rows, this rank's 2048 input
// columns). x_resid += the reduced projection (bf16, in place).
extern "C" int Qwen35A3bBf16AttnOProjLlLaunch(const void* attn, const void* gate, const void* W,
                                              const void* ll_inbox, int* status, unsigned* it_ctr,
                                              int rank, int num_ranks, void* x_resid,
                                              const void* pf_base, long long pf_bytes, int pdl,
                                              void* stream) {
    const SigmoidGateStaging::Args args{reinterpret_cast<const __nv_bfloat16*>(attn),
                                        reinterpret_cast<const __nv_bfloat16*>(gate)};
    const bool wait_pf = pf_base != nullptr && pf_bytes > 0;
    auto kernel = wait_pf ? AttnOProjLlBf16Kernel<true> : AttnOProjLlBf16Kernel<false>;
    return static_cast<int>(
        NexrtLaunchKernel(pdl != 0, dim3(128), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream),
                          kernel, args, reinterpret_cast<const __nv_bfloat16*>(W),
                          reinterpret_cast<const unsigned long long*>(ll_inbox), status, it_ctr,
                          rank, num_ranks, reinterpret_cast<__nv_bfloat16*>(x_resid),
                          reinterpret_cast<const char*>(pf_base), static_cast<long>(pf_bytes)));
}

extern "C" const char* qwen3_5_35b_a3b_bf16_attn_o_proj_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
