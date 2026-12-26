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

// 1-batch lm_head of one qwen3_5_35b_a3b TP=2 rank with the raw BF16 head shard [124160, 2048]:
//   FinalNormBf16Kernel     one CTA: xn = bf16(x * rms * (1 + norm.weight)); inv_rms = 1 for the
//                           downstream top-k reducer (the logits are already normalized).
//   LmHeadXnGemvBf16Kernel  one CTA per vocabulary row: logit = bf16(row . xn), stored as fp32 --
//                           every logit of the shard, for sampling and log-probabilities.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cub/block/block_reduce.cuh>

#include "../common/pdl.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
constexpr int kHeadDim = 2048;
constexpr int kHeadRows = 248320 / 2;  // this rank's vocabulary rows
constexpr int kHeadThreads = 256;

__global__ __launch_bounds__(kHeadThreads) void FinalNormBf16Kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ xn, float* __restrict__ inv_rms, float eps) {
    const int k = threadIdx.x * 8;
    const uint4 wraw = *reinterpret_cast<const uint4*>(norm_w + k);  // static: before the wait
    NEXRT_PDL_WAIT_AFTER(wraw.x ^ wraw.w);
    NEXRT_PDL_TRIGGER();
    const uint4 xraw = *reinterpret_cast<const uint4*>(x + k);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xraw);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    float xf[8], wf[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float2 a = __bfloat1622float2(xp[e]);
        const float2 b = __bfloat1622float2(wp[e]);
        xf[2 * e] = a.x;
        xf[2 * e + 1] = a.y;
        wf[2 * e] = b.x;
        wf[2 * e + 1] = b.y;
    }
    float ss = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss = fmaf(xf[e], xf[e], ss);
    __shared__ typename cub::BlockReduce<float, kHeadThreads>::TempStorage tmp;
    __shared__ float s_rms;
    const float total = cub::BlockReduce<float, kHeadThreads>(tmp).Sum(ss);
    if (threadIdx.x == 0) {
        s_rms = rsqrtf(total * (1.0f / kHeadDim) + eps);
        inv_rms[0] = 1.0f;
    }
    __syncthreads();
    const float rms = s_rms;
    __align__(16) __nv_bfloat16 out[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) out[e] = __float2bfloat16(xf[e] * rms * (1.0f + wf[e]));
    *reinterpret_cast<uint4*>(xn + k) = *reinterpret_cast<const uint4*>(out);
}

__global__ __launch_bounds__(kHeadThreads) void LmHeadXnGemvBf16Kernel(
    const __nv_bfloat16* xn, const __nv_bfloat16* __restrict__ W, float* __restrict__ logits) {
    const int row = blockIdx.x;
    const int k = threadIdx.x * 8;
    const uint4 wraw = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * kHeadDim + k);
    NEXRT_PDL_WAIT_AFTER(wraw.x ^ wraw.w);
    NEXRT_PDL_TRIGGER();
    const uint4 xraw = *reinterpret_cast<const uint4*>(xn + k);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xraw);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    float acc = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float2 a = __bfloat1622float2(xp[e]);
        const float2 b = __bfloat1622float2(wp[e]);
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
    }
    __shared__ typename cub::BlockReduce<float, kHeadThreads>::TempStorage tmp;
    const float sum = cub::BlockReduce<float, kHeadThreads>(tmp).Sum(acc);
    if (threadIdx.x == 0) logits[row] = __bfloat162float(__float2bfloat16(sum));
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

// x bf16 [2048]; norm_w bf16 [2048] (model.norm.weight); xn bf16 [2048] out; inv_rms fp32 [1] out.
extern "C" int Qwen35A3bBf16FinalNormLaunch(const void* x, const void* norm_w, void* xn,
                                            float* inv_rms, float eps, int pdl, void* stream) {
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(1), dim3(kHeadThreads), 0, reinterpret_cast<cudaStream_t>(stream),
        FinalNormBf16Kernel, reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(norm_w), reinterpret_cast<__nv_bfloat16*>(xn),
        inv_rms, eps));
}

// xn bf16 [2048]; W bf16 [124160, 2048] (this rank's lm_head rows); logits fp32 [124160] out.
extern "C" int Qwen35A3bBf16LmHeadGemvLaunch(const void* xn, const void* W, float* logits, int pdl,
                                             void* stream) {
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(kHeadRows), dim3(kHeadThreads), 0, reinterpret_cast<cudaStream_t>(stream),
        LmHeadXnGemvBf16Kernel, reinterpret_cast<const __nv_bfloat16*>(xn),
        reinterpret_cast<const __nv_bfloat16*>(W), logits));
}

extern "C" const char* qwen3_5_35b_a3b_bf16_lmhead_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
