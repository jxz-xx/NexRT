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
constexpr int kHeadDim = 256;
constexpr int kNHeadsLocal = 8;  // a TP=2 rank's query heads (one KV head)
constexpr int kQGate = 2;
constexpr int kQRows = kNHeadsLocal * kHeadDim * kQGate;
constexpr int kKRows = kHeadDim;
constexpr int kVRows = kHeadDim;
constexpr int kTotalRows = kQRows + kKRows + kVRows;
constexpr int kQEnd = kQRows;
constexpr int kKEnd = kQRows + kKRows;

__device__ __forceinline__ void scatter_row(int row, float accumulator,
                                            __nv_bfloat16* __restrict__ query_output,
                                            __nv_bfloat16* __restrict__ gate_output,
                                            __nv_bfloat16* __restrict__ key_cache,
                                            __nv_bfloat16* __restrict__ value_cache, int position) {
    const __nv_bfloat16 value = __float2bfloat16(accumulator);
    if (row < kQEnd) {
        const int head = row >> 9;
        const int within_head = row & 511;
        if (within_head < kHeadDim) {
            query_output[head * kHeadDim + within_head] = value;
        } else {
            gate_output[head * kHeadDim + within_head - kHeadDim] = value;
        }
    } else if (row < kKEnd) {
        key_cache[static_cast<size_t>(position) * kHeadDim + row - kQEnd] = value;
    } else {
        value_cache[static_cast<size_t>(position) * kHeadDim + row - kKEnd] = value;
    }
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY