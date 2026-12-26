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

// GDN output projection of one qwen3_5_35b_a3b TP=2 rank with BF16 weights: gated RMSNorm of the
// recurrent output (16 heads x 128, per-head rms, norm weight, silu(z)), out_proj [2048, 2048],
// LL reduce across the ranks, residual add (common/bf16_oproj_ll.cuh).
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#include "../common/bf16_oproj_ll.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

__device__ __forceinline__ void unpack_bf16x8_f32(uint4 raw, float* out) {
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 v = __bfloat1622float2(pairs[i]);
        out[2 * i] = v.x;
        out[2 * i + 1] = v.y;
    }
}

// Thread t stages the 8 consecutive inputs k = 8t .. 8t + 7 with one 16-byte load each of the
// recurrent output, z and norm_w; head t >> 4 spans 16 consecutive lanes, which reduce its rms.
struct GatedNormStaging {
    static_assert(kLocal == 256 * 8 && kHeadDim == 16 * 8,
                  "8 values per thread, 16 threads per head");
    struct Args {
        const __nv_bfloat16* recurrent_out;        // the immediate predecessor's output
        const __nv_bfloat16* __restrict__ z;       // the front's output, two launches back
        const __nv_bfloat16* __restrict__ norm_w;  // [128]
    };
    struct Prologue {
        uint4 z8, nw8;
        __device__ __forceinline__ Prologue(const Args& a, int tid)
            : z8(*reinterpret_cast<const uint4*>(a.z + tid * 8)),
              nw8(*reinterpret_cast<const uint4*>(a.norm_w + ((tid * 8) & (kHeadDim - 1)))) {}
        __device__ __forceinline__ unsigned dep() const { return z8.x ^ nw8.w; }
        __device__ __forceinline__ void stage(const Args& a, float* x_eff, int tid, int, int) {
            float o[8], zf[8], nw[8];
            unpack_bf16x8_f32(*reinterpret_cast<const uint4*>(a.recurrent_out + tid * 8), o);
            float ss = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) ss = fmaf(o[e], o[e], ss);
#pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1)
                ss += __shfl_xor_sync(0xffffffffu, ss, offset);
            const float rms = rsqrtf(ss * (1.0f / static_cast<float>(kHeadDim)) + kRmsEps);
            unpack_bf16x8_f32(z8, zf);
            unpack_bf16x8_f32(nw8, nw);
            // bf16 round trips of (norm_w * normed) * silu(z), as the reference module stores them.
            float xe[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float normed = round_bf16(o[e] * rms);
                const float weighted = round_bf16(nw[e] * normed);
                xe[e] = round_bf16(weighted * silu_f32(zf[e]));
            }
            reinterpret_cast<float4*>(x_eff + tid * 8)[0] = make_float4(xe[0], xe[1], xe[2], xe[3]);
            reinterpret_cast<float4*>(x_eff + tid * 8)[1] = make_float4(xe[4], xe[5], xe[6], xe[7]);
        }
    };
};

template <bool kWaitPf>
__global__ __launch_bounds__(256, 1) void LinearOProjLlBf16Kernel(
    GatedNormStaging::Args args, const __nv_bfloat16* __restrict__ W,
    const unsigned long long* __restrict__ ll_inbox, int* __restrict__ status,
    unsigned* __restrict__ it_ctr, int rank, int num_ranks, __nv_bfloat16* __restrict__ x_resid,
    const char* __restrict__ pf_base, long pf_bytes) {
    oproj_ll_bf16_body<GatedNormStaging, kWaitPf>(args, W, ll_inbox, status, it_ctr, rank,
                                                  num_ranks, x_resid, pf_base, pf_bytes);
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

extern "C" long long Qwen35A3bBf16OProjLlInboxBytes() {
    return static_cast<long long>(kLlInboxBytes);
}

// recurrent_out bf16 [16 x 128]; z bf16 [2048]; norm_w bf16 [128]; W bf16 [2048, 2048] (out_proj rows,
// this rank's 2048 input columns). x_resid += the reduced projection (bf16, in place).
extern "C" int Qwen35A3bBf16LinearOProjLlLaunch(const void* recurrent_out, const void* z,
                                                const void* norm_w, const void* W,
                                                const void* ll_inbox, int* status, unsigned* it_ctr,
                                                int rank, int num_ranks, void* x_resid,
                                                const void* pf_base, long long pf_bytes, int pdl,
                                                void* stream) {
    const GatedNormStaging::Args args{reinterpret_cast<const __nv_bfloat16*>(recurrent_out),
                                      reinterpret_cast<const __nv_bfloat16*>(z),
                                      reinterpret_cast<const __nv_bfloat16*>(norm_w)};
    const bool wait_pf = pf_base != nullptr && pf_bytes > 0;
    auto kernel = wait_pf ? LinearOProjLlBf16Kernel<true> : LinearOProjLlBf16Kernel<false>;
    return static_cast<int>(
        NexrtLaunchKernel(pdl != 0, dim3(128), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream),
                          kernel, args, reinterpret_cast<const __nv_bfloat16*>(W),
                          reinterpret_cast<const unsigned long long*>(ll_inbox), status, it_ctr,
                          rank, num_ranks, reinterpret_cast<__nv_bfloat16*>(x_resid),
                          reinterpret_cast<const char*>(pf_base), static_cast<long>(pf_bytes)));
}

extern "C" const char* qwen3_5_35b_a3b_bf16_linear_o_proj_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
