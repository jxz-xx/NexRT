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

// Full-attention output projection of the M-row step (M = 2..4, common/sgl_bm.cuh): the M
// requests' attention outputs (8 heads x 256) times sigmoid(gate) with the 1-row kernel's bf16 round
// trips, o_proj [2048, 2048], LL reduce across the ranks, residual add (common/sgl_bm_oproj_ll.cuh).
// Per request bitwise the 1-row attention o_proj (bf16_attn_o_proj).
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bm
#endif

#include <utility>

#include "../common/sgl_bm_oproj_ll.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

// Thread t stages the 8 consecutive inputs k = 8t .. 8t + 7 of the M requests (the 1-row
// SigmoidGateStaging, per request).
template <int M>
struct BmSigmoidGateStaging {
    static_assert(kLocal == 256 * 8, "8 values per thread");
    struct Args {
        const __nv_bfloat16* attn;               // [4][2048] the immediate predecessor's output
        const __nv_bfloat16* __restrict__ gate;  // [4][2048] the q projection's gate half
    };
    struct Prologue {
        uint4 g8[M];
        __device__ __forceinline__ Prologue(const Args& a, int tid) {
#pragma unroll
            for (int n = 0; n < M; ++n)
                g8[n] = *reinterpret_cast<const uint4*>(a.gate + n * kBmRowStride + tid * 8);
        }
        __device__ __forceinline__ unsigned dep() const {  // a word of every request: x, w, y, z
            return dep_of(std::make_integer_sequence<int, M>{});
        }
        template <int... N>
        __device__ __forceinline__ unsigned dep_of(std::integer_sequence<int, N...>) const {
            return (... ^ word(g8[N], N));
        }
        __device__ __forceinline__ static unsigned word(const uint4& v, int n) {
            return n == 0 ? v.x : n == 1 ? v.w : n == 2 ? v.y : v.z;
        }
        __device__ __forceinline__ void stage(const Args& a, float* x_eff, int tid, int, int) {
#pragma unroll
            for (int n = 0; n < M; ++n) {
                const uint4 c8 =
                    *reinterpret_cast<const uint4*>(a.attn + n * kBmRowStride + tid * 8);
                const __nv_bfloat162* c = reinterpret_cast<const __nv_bfloat162*>(&c8);
                const __nv_bfloat162* g = reinterpret_cast<const __nv_bfloat162*>(&g8[n]);
                float xe[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 cv = __bfloat1622float2(c[i]);
                    const float2 gv = __bfloat1622float2(g[i]);
                    xe[2 * i] = bm_round_bf16(cv.x * bm_round_bf16(sigmoid_f32(gv.x)));
                    xe[2 * i + 1] = bm_round_bf16(cv.y * bm_round_bf16(sigmoid_f32(gv.y)));
                }
                float* dst = x_eff + n * kLocal + tid * 8;
                reinterpret_cast<float4*>(dst)[0] = make_float4(xe[0], xe[1], xe[2], xe[3]);
                reinterpret_cast<float4*>(dst)[1] = make_float4(xe[4], xe[5], xe[6], xe[7]);
            }
        }
    };
};

template <int M, bool kWaitPf>
__global__ __launch_bounds__(256, 1) void SglBmAttnOProjLlKernel(
    typename BmSigmoidGateStaging<M>::Args args, const __nv_bfloat16* __restrict__ W,
    const unsigned long long* __restrict__ ll_inbox, int* __restrict__ status,
    unsigned* __restrict__ it_ctr, int rank, int num_ranks, __nv_bfloat16* __restrict__ x_resid,
    const char* __restrict__ pf_base, long pf_bytes) {
    bm_oproj_ll_body<M, BmSigmoidGateStaging<M>, kWaitPf>(args, W, ll_inbox, status, it_ctr, rank,
                                                          num_ranks, x_resid, pf_base, pf_bytes);
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

// m = 2, 3 or 4 rows. attn bf16 [4][2048] (rows 0..m-1: 8 heads x 256); gate bf16 [4][2048]; W
// bf16 [2048, 2048] (o_proj rows, this rank's 2048 input columns); the wire as sgl_bm_linear_o_proj;
// x_resid bf16 [4][2048] += the reduced projection (rows 0..m-1).
extern "C" int Qwen35A3bSglBmAttnOProjLaunch(int m, const void* attn, const void* gate,
                                             const void* W, const void* ll_inbox, int* status,
                                             unsigned* it_ctr, int rank, int num_ranks,
                                             void* x_resid, const void* pf_base, long long pf_bytes,
                                             int pdl, void* stream) {
    return static_cast<int>(bm_dispatch(m, [&](auto mc) {
        constexpr int M = decltype(mc)::value;
        const typename BmSigmoidGateStaging<M>::Args args{
            reinterpret_cast<const __nv_bfloat16*>(attn),
            reinterpret_cast<const __nv_bfloat16*>(gate)};
        const bool wait_pf = pf_base != nullptr && pf_bytes > 0;
        auto kernel = wait_pf ? SglBmAttnOProjLlKernel<M, true> : SglBmAttnOProjLlKernel<M, false>;
        return NexrtLaunchKernel(
            pdl != 0, dim3(128), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream), kernel, args,
            reinterpret_cast<const __nv_bfloat16*>(W),
            reinterpret_cast<const unsigned long long*>(ll_inbox), status, it_ctr, rank, num_ranks,
            reinterpret_cast<__nv_bfloat16*>(x_resid), reinterpret_cast<const char*>(pf_base),
            static_cast<long>(pf_bytes));
    }));
}
