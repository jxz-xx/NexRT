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

// MoE template components: the shape of one MoE layer on one TP rank, and the warp row split.
//
// The components (tc_route.cuh, tc_l1.cuh, tc_l2.cuh, tc_wire.cuh) are device code templated on a
// MoeShape and on bM, the rows of the step: bs requests x M tokens each (plain decode, an MTP or a
// DFlash verify unit) -- the MoE does not tell them apart; bM <= 32 (small batches, low latency).
// The kernels that assemble them are in ../qwen3_5_35b_a3b_tc_moe_ctypes.cu. Every component keeps the 1-row
// arithmetic per row, so an assembly at any bM is per row bitwise the bM = 1 assembly of the same
// shape (the L2 except a row sharing an expert with an earlier row: it sums in union order).
//
// The warp row split (WarpRow): a row of H values over one warp, lane l owning values
// 256 s + 8 l .. 256 s + 8 l + 7 for s < H / 256 -- the router's and the L1's dot products, both
// summed `acc += dot8(x, w)` in s order, then the xor butterfly.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace nexrt::sm90::moe_tc {
using bf16 = __nv_bfloat16;

// One MoE layer on one rank of a TP group that splits every expert's intermediate dimension
// (SGLang's moe-TP): H hidden, E routed experts, top K, I intermediate per expert (the shared
// expert's too), TP ranks.
template <int H, int E, int K, int I, int TP>
struct MoeShape {
    static constexpr int kDim = H;
    static constexpr int kExperts = E;
    static constexpr int kTopK = K;
    static constexpr int kSlots = K + 1;   // routed slots, then the shared expert
    static constexpr int kInter = I / TP;  // this rank's rows of every expert's intermediate
    static constexpr int kRanks = TP;
    static constexpr int kGateRows = E + 1;  // router rows: the experts, then the shared gate
    static constexpr int kLogitStride = (kGateRows + 7) / 8 * 8;
    static constexpr int kChunks = H / 256;  // WarpRow chunks (8 values per lane each)
    static_assert(H % 256 == 0, "WarpRow: 8 values per lane per 256-value chunk");
    static_assert(I % TP == 0 && kInter % 64 == 0 && kInter <= 256,
                  "L2 lane split: 2, 4 or 8 columns per lane");
    static_assert(E % 256 == 0, "top-k: 8 keys per lane per 256 experts");
    static_assert(K <= 16, "top-k lanes");
};

// Measured facts of an assembly at a shape -- informational: no template checks them, nothing is
// limited by them; an assembly specializes it for the shapes it measured. kSweetBm*: the sweet point,
// the largest bM at which the assembly's MoE layer still beats the reference engine's (SGLang's) on
// recorded / uniform-random routing (0: not measured).
template <class Sh>
struct MoeFacts {
    static constexpr bool kMeasured = false;
    static constexpr float kSweetBmRecorded = 0.0f;
    static constexpr float kSweetBmUniform = 0.0f;
};

// Qwen3.5-35B-A3B: 2048 hidden, 256 experts, top 8, 512 intermediate (+ a 512 shared expert).
template <int TP>
using Qwen35A3bMoe = MoeShape<2048, 256, 8, 512, TP>;

__device__ __forceinline__ float silu(float v) { return v / (1.0f + __expf(-v)); }

__device__ __forceinline__ float warp_sum_xor(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ float round_bf16(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

__device__ __forceinline__ void bf16x8_to_f32(const uint4 raw, float (&f)[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float2 v = __bfloat1622float2(p[e]);
        f[2 * e] = v.x;
        f[2 * e + 1] = v.y;
    }
}

__device__ __forceinline__ float dot8(const float (&x)[8], const uint4 wraw) {
    float w[8];
    bf16x8_to_f32(wraw, w);
    float acc = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) acc = fmaf(x[e], w[e], acc);
    return acc;
}

// The warp row split of an H-value row.
template <int H>
struct WarpRow {
    static constexpr int kChunks = H / 256;

    // The lane's 16-byte vectors of a bf16 row (global memory: the read-only path).
    __device__ static __forceinline__ void load(const bf16* __restrict__ row, int lane,
                                                uint4 (&w)[kChunks]) {
#pragma unroll
        for (int s = 0; s < kChunks; ++s)
            w[s] = *reinterpret_cast<const uint4*>(row + s * 256 + lane * 8);
    }

    // The lane's partial dot of a bf16 row (shared memory) with the lane's weights; the caller
    // reduces it with warp_sum_xor.
    __device__ static __forceinline__ float dot(const bf16* xs, const uint4 (&w)[kChunks],
                                                int lane) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < kChunks; ++s) {
            float xf[8];
            bf16x8_to_f32(*reinterpret_cast<const uint4*>(xs + s * 256 + lane * 8), xf);
            acc += dot8(xf, w[s]);
        }
        return acc;
    }

    // The same with the weight row in shared memory too (the shared-memory staging).
    __device__ static __forceinline__ float dot_ss(const bf16* xs, const bf16* ws, int lane) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < kChunks; ++s) {
            float xf[8];
            bf16x8_to_f32(*reinterpret_cast<const uint4*>(xs + s * 256 + lane * 8), xf);
            acc += dot8(xf, *reinterpret_cast<const uint4*>(ws + s * 256 + lane * 8));
        }
        return acc;
    }
};

}  // namespace nexrt::sm90::moe_tc
