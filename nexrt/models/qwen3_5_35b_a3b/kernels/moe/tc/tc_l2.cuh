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

// MoE template components: the L2 tile (down projection, route-weighted).
//
// A CTA owns 16 down rows; a tile is those rows of one expert (16 x kInter bf16: 8 / 4 / 2 KB at
// TP = 2 / 4 / 8). Warp w: rows 2 w, 2 w + 1; lane l: kVpl = kInter / 32 columns of each --
//   kVpl 8 (kInter 256): 4 l .. 4 l + 3 and 128 + 4 l .. 131 + 4 l (two 8-byte words per row)
//   kVpl 4 (kInter 128): 4 l .. 4 l + 3 (one 8-byte word)
//   kVpl 2 (kInter  64): 2 l, 2 l + 1 (one 4-byte word)
// Two stagings: each lane loads exactly the words it consumes (load), so a register ring of S tiles
// per lane (the assembly's) streams the CTA's tiles without shared memory or cross-warp barriers; or
// whole tiles (16 kInter contiguous bf16 of the expert's [H][kInter]) are bulk-copied into shared
// memory and each lane reads the same words there (load_smem). The accumulate is the 1-row L2's: per
// row n of the step that routed the expert, d = the lane's columns of h[n][slot] dotted with the
// weights (one fixed expression), acc = fmaf(w, d, acc) in tile order (U, then the shared expert
// with weight 1).
#pragma once

#include <type_traits>

#include "tc_bulk.cuh"
#include "tc_route.cuh"

namespace nexrt::sm90::moe_tc {

template <class Sh, int bM>
struct L2Tile {
    static constexpr int kRows = 16;  // down rows per CTA
    static constexpr int kCtas = Sh::kDim / kRows;
    static constexpr int kThreads = 256;
    static constexpr int kVpl = Sh::kInter / 32;  // columns per lane per row
    static constexpr int kWordsPerRow = kVpl == 8 ? 2 : 1;
    static constexpr int kWords = 2 * kWordsPerRow;  // per lane per tile
    static constexpr int kPartStride = Sh::kInter / kWordsPerRow;
    static constexpr int kTileBytes = kRows * Sh::kInter * 2;
    static constexpr int kHFloats = bM * Sh::kSlots * Sh::kInter;
    static_assert(kVpl == 8 || kVpl == 4 || kVpl == 2, "lane split");
    // A lane's words of one tile: word 2 half + part (kVpl 8) or half (kVpl 4, 2).
    using Word = typename std::conditional<kVpl == 2, uint32_t, uint2>::type;
    struct Lane {
        Word u[kWords];
    };

    // The lane's words of the tile of rows r0 .. r0 + 15 of an expert's [H][kInter] down rows.
    __device__ static __forceinline__ void load(const bf16* __restrict__ w2e, int r0, int warp,
                                                int lane, Lane& t) {
        const bf16* base =
            w2e + static_cast<size_t>(r0 + 2 * warp) * Sh::kInter + lane * (kVpl == 2 ? 2 : 4);
#pragma unroll
        for (int q = 0; q < kWords; ++q) {
            const int half = q / kWordsPerRow, part = q % kWordsPerRow;
            t.u[q] =
                __ldg(reinterpret_cast<const Word*>(base + half * Sh::kInter + part * kPartStride));
        }
    }

    // The same words from a tile staged in shared memory (16 rows x kInter, the tile's global layout).
    __device__ static __forceinline__ void load_smem(const bf16* tile_s, int warp, int lane,
                                                     Lane& t) {
        const bf16* base = tile_s + (2 * warp) * Sh::kInter + lane * (kVpl == 2 ? 2 : 4);
#pragma unroll
        for (int q = 0; q < kWords; ++q) {
            const int half = q / kWordsPerRow, part = q % kWordsPerRow;
            t.u[q] = *reinterpret_cast<const Word*>(base + half * Sh::kInter + part * kPartStride);
        }
    }

    // The lane's words of one down row of a tile in shared memory (the row-owner L2: one row at a
    // time), and as fp32 in column order: load_smem / widen's words and conversion for that row.
    __device__ static __forceinline__ void load_row_smem(const bf16* tile_s, int row, int lane,
                                                         Word (&u)[kWordsPerRow]) {
        const bf16* base = tile_s + row * Sh::kInter + lane * (kVpl == 2 ? 2 : 4);
#pragma unroll
        for (int part = 0; part < kWordsPerRow; ++part)
            u[part] = *reinterpret_cast<const Word*>(base + part * kPartStride);
    }

    __device__ static __forceinline__ void widen_row(const Word (&u)[kWordsPerRow],
                                                     float (&wa)[kVpl]) {
#pragma unroll
        for (int part = 0; part < kWordsPerRow; ++part) {
            if constexpr (kVpl == 2) {
                const float2 a =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[part]));
                wa[0] = a.x;
                wa[1] = a.y;
            } else {
                const float2 a01 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[part].x));
                const float2 a23 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[part].y));
                wa[4 * part + 0] = a01.x;
                wa[4 * part + 1] = a01.y;
                wa[4 * part + 2] = a23.x;
                wa[4 * part + 3] = a23.y;
            }
        }
    }

    // The lane's weights of the warp's two rows as fp32, in column order.
    __device__ static __forceinline__ void widen(const Lane& t, float (&wa)[2][kVpl]) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int part = 0; part < kWordsPerRow; ++part) {
                const Word u = t.u[half * kWordsPerRow + part];
                if constexpr (kVpl == 2) {
                    const float2 a =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
                    wa[half][0] = a.x;
                    wa[half][1] = a.y;
                } else {
                    const float2 a01 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                    const float2 a23 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                    wa[half][4 * part + 0] = a01.x;
                    wa[half][4 * part + 1] = a01.y;
                    wa[half][4 * part + 2] = a23.x;
                    wa[half][4 * part + 3] = a23.y;
                }
            }
        }
    }

    // The lane's columns of one h row (shared memory), in column order.
    __device__ static __forceinline__ void load_h(const float* hr, int lane, float (&hv)[kVpl]) {
        if constexpr (kVpl == 2) {
            const float2 a = *reinterpret_cast<const float2*>(hr + lane * 2);
            hv[0] = a.x;
            hv[1] = a.y;
        } else {
#pragma unroll
            for (int part = 0; part < kWordsPerRow; ++part) {
                const float4 a =
                    *reinterpret_cast<const float4*>(hr + part * kPartStride + lane * 4);
                hv[4 * part + 0] = a.x;
                hv[4 * part + 1] = a.y;
                hv[4 * part + 2] = a.z;
                hv[4 * part + 3] = a.w;
            }
        }
    }

    // One fixed expression per split (kVpl 8: the 1-row L2's).
    __device__ static __forceinline__ float dot(const float (&hv)[kVpl], const float (&v)[kVpl]) {
        if constexpr (kVpl == 8) {
            return hv[0] * v[0] + hv[1] * v[1] + hv[2] * v[2] + hv[3] * v[3] + hv[4] * v[4] +
                   hv[5] * v[5] + hv[6] * v[6] + hv[7] * v[7];
        } else if constexpr (kVpl == 4) {
            return hv[0] * v[0] + hv[1] * v[1] + hv[2] * v[2] + hv[3] * v[3];
        } else {
            return hv[0] * v[0] + hv[1] * v[1];
        }
    }

    // Tile i (U[i], or the shared expert at i == nu) into acc[n][half] for each row n that routed
    // it. h_s: shared [bM][kSlots][kInter].
    __device__ static __forceinline__ void accumulate(const RoutePlan<Sh, bM>& plan,
                                                      const float* h_s, int i, int lane,
                                                      const float (&wa)[2][kVpl],
                                                      float (&acc)[bM][2]) {
        const bool shared_tile = i == plan.nu;
#pragma unroll
        for (int n = 0; n < bM; ++n) {
            const int k = shared_tile ? Sh::kTopK : plan.slot_of[i][n];
            if (k < 0) continue;  // uniform across the warp
            const float w = shared_tile ? 1.0f : plan.tw[n][k];
            float hv[kVpl];
            load_h(h_s + (n * Sh::kSlots + k) * Sh::kInter, lane, hv);
#pragma unroll
            for (int half = 0; half < 2; ++half)
                acc[n][half] = fmaf(w, dot(hv, wa[half]), acc[n][half]);
        }
    }
};

}  // namespace nexrt::sm90::moe_tc
