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

// Four-row final norm + lm_head shard on SGLang's tensors (the M=4 verify head):
//   xn[n] = bf16(x[n] * rms(x[n]) * (1 + final_norm)), n < 4 (also stored: the target hidden states
//           the draft extension reads)
//   logits[n][v] = float(bf16(lm_head[v] . xn[n])), v < 124160 (this rank's vocabulary shard)
// on the tensor-core four-row projection (common/sgl_m4_gemv.cuh).
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY m4
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/sgl_m4_gemv.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

constexpr int kHeadRows = 124160;

struct M4HeadPolicy {
    static constexpr int kRows = kHeadRows;
    static constexpr int kK = 2048;
    struct Args {
        const __nv_bfloat16* x;       // [4][2048] residual rows
        const __nv_bfloat16* norm_w;  // [2048] SGLang's final norm (bf16, scale 1 + w)
        const __nv_bfloat16* w;       // [124160][2048] lm_head shard
        float* logits;                // [4][124160]
        __nv_bfloat16* xn_out;        // [4][2048] (may be null)
        float eps;
    };
    static __device__ __forceinline__ const __nv_bfloat16* row(const Args& a, int r) {
        return a.w + static_cast<size_t>(r) * kK;
    }
    static __device__ __forceinline__ void load_xn(const Args& a, __nv_bfloat16* xn_s,
                                                   float* red_s) {
        m4_rms_norm_rows(a.x, kK, a.norm_w, a.eps, xn_s, red_s);
        if (blockIdx.x == 0 && a.xn_out != nullptr) {
            const int t = threadIdx.x;
#pragma unroll
            for (int n = 0; n < kM4; ++n) {
                *reinterpret_cast<uint4*>(a.xn_out + n * kK + t * 8) =
                    *reinterpret_cast<const uint4*>(xn_s + n * kK + t * 8);
            }
        }
    }
    static __device__ __forceinline__ void finish(const Args& a, int r, const float (&y)[4]) {
#pragma unroll
        for (int n = 0; n < kM4; ++n) {
            a.logits[static_cast<size_t>(n) * kRows + r] =
                __bfloat162float(__float2bfloat16(y[n]));
        }
    }
};

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

extern "C" {

// x bf16 [4][2048]; norm_w bf16 [2048]; w bf16 [124160][2048]; logits fp32 [4][124160];
// xn_out bf16 [4][2048] or null.
int Qwen35A3bSglM4HeadLaunch(const void* x, const void* norm_w, const void* w, void* logits,
                             void* xn_out, float eps, int pdl, void* stream) {
    M4HeadPolicy::Args a{reinterpret_cast<const __nv_bfloat16*>(x),
                         reinterpret_cast<const __nv_bfloat16*>(norm_w),
                         reinterpret_cast<const __nv_bfloat16*>(w), static_cast<float*>(logits),
                         reinterpret_cast<__nv_bfloat16*>(xn_out), eps};
    return static_cast<int>(sgl_m4_gemv_launch<M4HeadPolicy>(a, pdl, stream));
}

}  // extern "C"
