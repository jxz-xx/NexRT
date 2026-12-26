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

// Warp-local router top-8 for the 1-batch MoE. The L1 and L2 kernels each run this selection
// on the gate GEMV's 256 routed logits instead of reading a separate top-k kernel's output, so
// the 1-batch chain has no top-k launch. Every warp computes the same ordered list.
//
// A key packs the BF16 score with the inverse expert id (unique keys, ties to the lower id), so
// any exact top-8 yields the same ordered ids; the route weights use fixed softmax expressions and
// an xor-butterfly sum, whose result is identical in every lane.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#pragma once

#include <cuda_bf16.h>

#include <cstdint>

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
constexpr int kRouterExperts = 256;
constexpr int kRouterTopK = 8;
constexpr int kRouterPerLane = kRouterExperts / 32;
static_assert(kRouterPerLane == 8, "one 16-byte logit load per lane");

__device__ __forceinline__ uint32_t RouterKey(float score, int id) {
    const uint32_t bits = __float_as_uint(score);
    const uint32_t ordered = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
    return (ordered & 0xffff0000u) | (0xffffu - static_cast<uint32_t>(id));
}

__device__ __forceinline__ uint32_t RouterWarpMax(uint32_t x) {
    uint32_t out;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(out) : "r"(x));
    return out;
}

// All 32 lanes call. Lane j < 8 returns the id of the j-th ranked expert (descending score);
// the selection stops after rank `last` (pass 7 for the whole list).
__device__ __forceinline__ int RouterTop8Warp(const __nv_bfloat16* __restrict__ logits, int lane,
                                              int last = kRouterTopK - 1) {
    const uint4 raw = *reinterpret_cast<const uint4*>(logits + lane * kRouterPerLane);
    const __nv_bfloat16* score = reinterpret_cast<const __nv_bfloat16*>(&raw);
    uint32_t keys[kRouterPerLane];
#pragma unroll
    for (int j = 0; j < kRouterPerLane; ++j) {
        keys[j] = RouterKey(__bfloat162float(score[j]), lane * kRouterPerLane + j);
    }
    int my_id = 0;
#pragma unroll
    for (int rank = 0; rank < kRouterTopK; ++rank) {
        if (rank > last) break;
        uint32_t local = keys[0];
#pragma unroll
        for (int j = 1; j < kRouterPerLane; ++j) local = max(local, keys[j]);
        const uint32_t best = RouterWarpMax(local);  // live keys are never 0
        if (lane == rank) my_id = static_cast<int>(0xffffu - (best & 0xffffu));
#pragma unroll
        for (int j = 0; j < kRouterPerLane; ++j) keys[j] = keys[j] == best ? 0u : keys[j];
    }
    return my_id;
}

// Softmax route weight of the lane's expert (lanes 0..7, after RouterTop8Warp); `scale` is the
// gate GEMV's rms scale. Lanes >= 8 return 0.
__device__ __forceinline__ float RouterWeightWarp(const __nv_bfloat16* __restrict__ logits,
                                                  int my_id, float scale, int lane) {
    const float selected =
        lane < kRouterTopK ? __bfloat162float(logits[my_id]) * scale : -3.4028234663852886e38f;
    const float max_logit = __shfl_sync(0xffffffffu, selected, 0);
    const float weight = lane < kRouterTopK ? __expf(selected - max_logit) : 0.0f;
    float sum = weight;
#pragma unroll
    for (int offset = kRouterTopK / 2; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset, kRouterTopK);
    }
    return lane < kRouterTopK ? weight / sum : 0.0f;
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
