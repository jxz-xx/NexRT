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

// MoE template components: the L1 item (gate|up + SwiGLU).
//
// An item is (group x of 4 R h rows, one expert): 8 R weight rows -- the gate and up rows of h rows
// 4 R x .. 4 R x + 4 R - 1 -- 8 R H bf16 (32 R KB at H = 2048) for every row of the step that chose
// the expert. Warp w owns weight rows q = w + 8 r (r < R): the gate (q even) or up (q odd) row of h
// row 4 R x + (q >> 1), straight in registers (the WarpRow split); for each row n that routes to the
// expert, the warp's dots with xn[n], then h[n][slot][j] = silu(gate) up (times the shared expert's
// sigmoid gate for the shared expert): the 1-row L1's split, order and expression, so each row's h is
// bitwise the 1-row L1's for any R. R = 2 halves the items (one wave of 3 CTAs per SM where R = 1
// needs two).
//
// Two stagings of the same item: L1Item (weights straight into registers) and L1SmemItem (bulk copies
// into shared memory). The schedules that walk items (a CTA per item, or persistent CTAs with
// alternating register buffers) are in the assembly.
#pragma once

#include "tc_bulk.cuh"
#include "tc_shape.cuh"

namespace nexrt::sm90::moe_tc {

template <class Sh, int bM, int R = 1>
struct L1Item {
    static constexpr int kRows = 4 * R;  // h rows per item
    static constexpr int kGroups = Sh::kInter / kRows;
    static constexpr int kThreads = 256;
    using Row = WarpRow<Sh::kDim>;
    using Weights = uint4[R][Sh::kChunks];
    static_assert(Sh::kInter % kRows == 0, "whole items");

    // The warp's weight rows of item (x, expert); w13e: the expert's [2 kInter][H] rows (gate rows,
    // then up rows) on this rank.
    __device__ static __forceinline__ void load(const bf16* __restrict__ w13e, int x, int warp,
                                                int lane, Weights& w) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int q = warp + 8 * r;
            const int j = x * kRows + (q >> 1);
            Row::load(w13e + static_cast<size_t>((q & 1) * Sh::kInter + j) * Sh::kDim, lane, w[r]);
        }
    }

    // The item's dots and h. slot(n) (n compile-time): row n's slot of the expert, -1 if row n did
    // not choose it (uniform across the CTA); scale(n): 1 for a routed expert, the shared gate for
    // the shared one. part_s: shared float [8 R][bM]. All threads call; two barriers.
    template <class Slot, class Scale>
    __device__ static __forceinline__ void run(const Weights& w, const bf16 (*xn_s)[Sh::kDim],
                                               Slot slot, Scale scale, int x, float (*part_s)[bM],
                                               float* h) {
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float acc[bM];
#pragma unroll
            for (int n = 0; n < bM; ++n) {
                acc[n] = 0.0f;
                if (slot(n) < 0) continue;
                acc[n] = warp_sum_xor(Row::dot(xn_s[n], w[r], lane));
            }
            if (lane == 0) {
#pragma unroll
                for (int n = 0; n < bM; ++n) part_s[warp + 8 * r][n] = acc[n];
            }
        }
        __syncthreads();
        if (t < kRows * bM) {  // (h row hr, row n)
            const int hr = t / bM, n = t % bM;
            int sl = -1;
            float rw = 1.0f;
#pragma unroll
            for (int m = 0; m < bM; ++m) {
                if (n == m) {
                    sl = slot(m);
                    rw = scale(m);
                }
            }
            if (sl >= 0) {
                h[(n * Sh::kSlots + sl) * Sh::kInter + x * kRows + hr] =
                    silu(part_s[2 * hr][n]) * part_s[2 * hr + 1][n] * rw;
            }
        }
        __syncthreads();  // part_s is read before the next item writes it
    }
};

// The item's dots and h for many rows: the rows that chose the expert from a bit mask (rolled loop,
// any bM <= 32), xs(n) the row's xn (shared or global memory); part_s: shared float [8 R][bM]. The same
// dot and h expression per row as run(). All threads call; two barriers.
template <class Sh, int bM, class Xs, class Slot, class Scale>
__device__ __forceinline__ void l1_item_rows(const typename L1Item<Sh, bM, 1>::Weights& w, Xs xs,
                                             unsigned mask, Slot slot, Scale scale, int x,
                                             float (*part_s)[bM], float* h) {
    using It = L1Item<Sh, bM, 1>;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
#pragma unroll 1
    for (unsigned m = mask; m != 0u; m &= m - 1u) {
        const int n = __ffs(m) - 1;
        const float d = warp_sum_xor(It::Row::dot(xs(n), w[0], lane));
        if (lane == 0) part_s[warp][n] = d;
    }
    __syncthreads();
    for (int i = t; i < It::kRows * bM; i += 256) {  // (h row hr, row n)
        const int hr = i / bM, n = i % bM;
        if ((mask >> n) & 1u) {
            h[(n * Sh::kSlots + slot(n)) * Sh::kInter + x * It::kRows + hr] =
                silu(part_s[2 * hr][n]) * part_s[2 * hr + 1][n] * scale(n);
        }
    }
    __syncthreads();  // part_s is read before the next item writes it
}

// The shared-memory staging of an item: (group x of 8 h rows, one expert), its 8 gate rows and its 8
// up rows (contiguous in the expert's [2 kInter][H]) as two bulk copies of 8 H bf16 (32 KB at H =
// 2048) into shared memory, each on its own barrier, so the gate dots run while the up tile still
// arrives. Warp w: h row 8 x + w, its gate dot then its up dot with each row n that chose the expert;
// the same split, order and expression as L1Item (the 1-row L1's), so h is bitwise L1Item's. The
// staging costs no registers (about 40 per thread against L1Item's 64 R): where the L1 shares the
// SMs with large-register neighbours (the 1-row router and o_proj) it keeps three CTAs per SM.
template <class Sh, int bM>
struct L1SmemItem {
    static constexpr int kRows = 8;  // h rows per item
    static constexpr int kGroups = Sh::kInter / kRows;
    static constexpr uint32_t kTileBytes = kRows * Sh::kDim * 2;
    static constexpr int kSmem = 2 * kTileBytes;  // gate tile, up tile
    using Row = WarpRow<Sh::kDim>;
    static_assert(Sh::kInter % kRows == 0, "whole items");

    // One thread: both copies of item (x, expert) on bar[0] (gate) and bar[1] (up), initialized.
    __device__ static __forceinline__ void issue(const bf16* __restrict__ w13e, int x, bf16* gate_s,
                                                 bf16* up_s, uint64_t* bar) {
        const bf16* g = w13e + static_cast<size_t>(x * kRows) * Sh::kDim;
        bulk_bar_expect(&bar[0], kTileBytes);
        bulk_g2s(gate_s, g, kTileBytes, &bar[0]);
        bulk_bar_expect(&bar[1], kTileBytes);
        bulk_g2s(up_s, g + static_cast<size_t>(Sh::kInter) * Sh::kDim, kTileBytes, &bar[1]);
    }

    // The item's dots and h (slot / scale as L1Item::run); waits for both tiles (phase 0).
    template <class Slot, class Scale>
    __device__ static __forceinline__ void run(const bf16* gate_s, const bf16* up_s, uint64_t* bar,
                                               const bf16 (*xn_s)[Sh::kDim], Slot slot, Scale scale,
                                               int x, float* h) {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        float g[bM], u[bM];
        bulk_bar_wait(&bar[0], 0);
#pragma unroll
        for (int n = 0; n < bM; ++n) {
            g[n] = 0.0f;
            if (slot(n) < 0) continue;
            g[n] = warp_sum_xor(Row::dot_ss(xn_s[n], gate_s + warp * Sh::kDim, lane));
        }
        bulk_bar_wait(&bar[1], 0);
#pragma unroll
        for (int n = 0; n < bM; ++n) {
            u[n] = 0.0f;
            if (slot(n) < 0) continue;
            u[n] = warp_sum_xor(Row::dot_ss(xn_s[n], up_s + warp * Sh::kDim, lane));
        }
        if (lane == 0) {
#pragma unroll
            for (int n = 0; n < bM; ++n) {
                const int sl = slot(n);
                if (sl >= 0)
                    h[(n * Sh::kSlots + sl) * Sh::kInter + x * kRows + warp] =
                        silu(g[n]) * u[n] * scale(n);
            }
        }
    }
};

// The shared expert's sigmoid gate of a row from its bf16 gate logit.
__device__ __forceinline__ float shared_gate(bf16 logit) {
    return 1.0f / (1.0f + __expf(-__bfloat162float(logit)));
}

}  // namespace nexrt::sm90::moe_tc
