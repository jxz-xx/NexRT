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

#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#pragma once

#include <cuda_bf16.h>

#include <cstddef>

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
constexpr int kHid = 2048;
// One TP=2 rank: 8 q/k heads and 16 value heads of 128 (q 1024 | k 1024 | v 2048).
constexpr int kQkvRows = 4096;
constexpr int kZRows = 2048;
constexpr int kBRows = 16;
constexpr int kARows = 16;
constexpr float kSoftplusThreshold = 20.0f;

__device__ __forceinline__ float sigmoid_f32(float value) { return 1.0f / (1.0f + __expf(-value)); }

__device__ __forceinline__ float silu_f32(float value) { return value * sigmoid_f32(value); }

__device__ __forceinline__ float softplus_f32(float value) {
    return value > kSoftplusThreshold ? value : log1pf(expf(value));
}

__device__ __forceinline__ void z_epilogue(int row, float accumulator,
                                           __nv_bfloat16* __restrict__ output) {
    output[row - kQkvRows] = __float2bfloat16(accumulator);
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY