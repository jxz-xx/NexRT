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

// MoE template components: routing.
//
//   TopKWarp / TopKWeightWarp  one warp ranks one row's E routed logits (bf16, normalized: scale
//                              1): lane j < K gets the j-th expert (descending score, ties to the
//                              lower id) and its softmax route weight. A key packs the bf16 score
//                              with the inverse id, so the selection is exact and every warp that
//                              ranks a row gets the same list (router_top8.cuh at E = 256, K = 8).
//   RoutePlan / build_plan     the route plan of bM rows: each row's top K and weights; the union U
//                              in request order (row 0's experts in its rank order, then row 1's
//                              that row 0 did not choose, ...); each row's slot of every U entry.
//                              Every expert of U streams once for all rows that chose it, and a
//                              row whose experts no earlier row chose meets them in its rank order
//                              (the 1-row order).
//   new_slot                   without a plan: the slot of row m's want-th expert that no earlier
//                              row chose (a CTA of the per-item L1 finds its expert this way).
#pragma once

#include "tc_shape.cuh"

namespace nexrt::sm90::moe_tc {

__device__ __forceinline__ uint32_t topk_key(float score, int id) {
    const uint32_t bits = __float_as_uint(score);
    const uint32_t ordered = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
    return (ordered & 0xffff0000u) | (0xffffu - static_cast<uint32_t>(id));
}

__device__ __forceinline__ uint32_t warp_max_u32(uint32_t x) {
    uint32_t out;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(out) : "r"(x));
    return out;
}

// All 32 lanes call; lane j < K returns the id of the j-th ranked expert. Lane l holds experts
// (E / 256) * 8 l ..: E / 32 keys, read as 16-byte vectors.
template <int E, int K>
__device__ __forceinline__ int TopKWarp(const bf16* logits, int lane) {
    constexpr int kPerLane = E / 32;
    uint32_t keys[kPerLane];
#pragma unroll
    for (int v = 0; v < kPerLane / 8; ++v) {
        const uint4 raw = *reinterpret_cast<const uint4*>(logits + lane * kPerLane + v * 8);
        const bf16* score = reinterpret_cast<const bf16*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            keys[v * 8 + j] = topk_key(__bfloat162float(score[j]), lane * kPerLane + v * 8 + j);
    }
    int my_id = 0;
#pragma unroll
    for (int rank = 0; rank < K; ++rank) {
        uint32_t local = keys[0];
#pragma unroll
        for (int j = 1; j < kPerLane; ++j) local = max(local, keys[j]);
        const uint32_t best = warp_max_u32(local);  // live keys are never 0
        if (lane == rank) my_id = static_cast<int>(0xffffu - (best & 0xffffu));
#pragma unroll
        for (int j = 0; j < kPerLane; ++j) keys[j] = keys[j] == best ? 0u : keys[j];
    }
    return my_id;
}

// The softmax route weight of lane j < K's expert (after TopKWarp); other lanes return 0.
template <int K>
__device__ __forceinline__ float TopKWeightWarp(const bf16* logits, int my_id, int lane) {
    constexpr int kWidth = K <= 8 ? 8 : 16;
    const float selected = lane < K ? __bfloat162float(logits[my_id]) : -3.4028234663852886e38f;
    const float max_logit = __shfl_sync(0xffffffffu, selected, 0);
    const float weight = lane < K ? __expf(selected - max_logit) : 0.0f;
    float sum = weight;
#pragma unroll
    for (int offset = kWidth / 2; offset > 0; offset >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, offset, kWidth);
    return lane < K ? weight / sum : 0.0f;
}

// kRowMask: also each U entry's mask of the rows that routed it (L2Tile's masked walk); without it the
// plan's layout is the base-free one (an empty base takes no bytes).
template <int N, bool kOn>
struct PlanRowMask {
    unsigned rowmask[N];  // bit n: row n routed U[u]
};
template <int N>
struct PlanRowMask<N, false> {};

template <class Sh, int bM, bool kRowMask = false>
struct RoutePlan : PlanRowMask<bM * Sh::kTopK, kRowMask> {
    static constexpr int kMaxUnion = bM * Sh::kTopK;
    int nu;                              // |U|
    int uni[kMaxUnion];                  // U in request order
    int ranked[bM][Sh::kTopK];           // per row the top K, descending score
    float tw[bM][Sh::kTopK];             // their route weights
    signed char slot_of[kMaxUnion][bM];  // the row's slot of U[u] (-1: not routed)
    static_assert(!kRowMask || bM <= 32, "row masks");
};

// The plan of bM rows from their logits (row n at logits + n * Sh::kLogitStride: global or shared
// memory), into shared memory. All kThreads threads of the CTA call; flags: int [E] of shared
// scratch; ends with a barrier.
template <class Sh, int bM, bool kRowMask = false, int kThreads = 256>
__device__ __forceinline__ void build_plan(const bf16* logits, RoutePlan<Sh, bM, kRowMask>& p,
                                           int* flags) {
    constexpr int K = Sh::kTopK;
    constexpr int kPairs = bM * K;
    constexpr int kWarps = kThreads / 32;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int n = warp; n < bM; n += kWarps) {  // first: the ranking is the plan's critical path
        const bf16* lg = logits + n * Sh::kLogitStride;
        const int id = TopKWarp<Sh::kExperts, K>(lg, lane);
        const float w = TopKWeightWarp<K>(lg, lane < K ? id : 0, lane);
        if (lane < K) {
            p.ranked[n][lane] = id;
            p.tw[n][lane] = w;
        }
    }
    for (int i = t; i < kPairs * bM; i += kThreads) p.slot_of[i / bM][i % bM] = -1;
    if constexpr (kRowMask) {
        for (int i = t; i < kPairs; i += kThreads) p.rowmask[i] = 0u;
    }
    __syncthreads();
    if (warp == 0) {  // pair q = K n + k: in U if no earlier row chose its expert
        int base = 0;
#pragma unroll
        for (int q0 = 0; q0 < kPairs; q0 += 32) {
            const int q = q0 + lane;
            const bool live = q < kPairs;
            const int n = live ? q / K : 0, k = live ? q % K : 0;
            const int e = live ? p.ranked[n][k] : 0;
            bool fresh = live;
#pragma unroll
            for (int m = 0; m < bM - 1; ++m)
#pragma unroll
                for (int j = 0; j < K; ++j) fresh &= !(m < n && p.ranked[m][j] == e);
            const unsigned ballot = __ballot_sync(0xffffffffu, fresh);
            if (fresh) {
                const int idx = base + __popc(ballot & ((1u << lane) - 1u));
                p.uni[idx] = e;
                flags[e] = idx + 1;
            }
            base += __popc(ballot);
            __syncwarp();
            if (live) {
                p.slot_of[flags[e] - 1][n] = static_cast<signed char>(k);
                if constexpr (kRowMask) atomicOr(&p.rowmask[flags[e] - 1], 1u << n);
            }
            __syncwarp();
        }
        if (lane == 0) p.nu = base;
    }
    __syncthreads();
}

// build_plan for many rows: the same plan (U in request order, the slots, the row masks) in O(1)
// block steps -- each expert's first pair q = K n + k by a shared atomicMin, then a block-wide count
// of the first pairs in q order. All kThreads >= bM K threads call (thread t: pair t); scratch: int
// [2 E] of shared memory; ends with a barrier.
template <class Sh, int bM, int kThreads, bool kRowMask>
__device__ __forceinline__ void build_plan_fast(const bf16* logits, RoutePlan<Sh, bM, kRowMask>& p,
                                                int* scratch) {
    constexpr int K = Sh::kTopK, E = Sh::kExperts;
    constexpr int kPairs = bM * K;
    constexpr int kWarps = kThreads / 32;
    static_assert(kPairs <= kThreads, "a pair per thread");
    __shared__ int warp_fresh[kWarps];
    int* first = scratch;      // [E]: an expert's first pair
    int* index = scratch + E;  // [E]: its U index
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int n = warp; n < bM; n += kWarps) {
        const bf16* lg = logits + n * Sh::kLogitStride;
        const int id = TopKWarp<E, K>(lg, lane);
        const float w = TopKWeightWarp<K>(lg, lane < K ? id : 0, lane);
        if (lane < K) {
            p.ranked[n][lane] = id;
            p.tw[n][lane] = w;
        }
    }
    for (int i = t; i < kPairs * bM; i += kThreads) p.slot_of[i / bM][i % bM] = -1;
    if constexpr (kRowMask) {
        for (int i = t; i < kPairs; i += kThreads) p.rowmask[i] = 0u;
    }
    for (int i = t; i < E; i += kThreads) first[i] = 0x7fffffff;
    __syncthreads();
    const bool live = t < kPairs;
    const int n = live ? t / K : 0, k = live ? t % K : 0;
    const int e = live ? p.ranked[n][k] : 0;
    if (live) atomicMin(&first[e], t);
    __syncthreads();
    const bool fresh = live && first[e] == t;
    const unsigned ballot = __ballot_sync(0xffffffffu, fresh);
    if (lane == 0) warp_fresh[warp] = __popc(ballot);
    __syncthreads();
    int base = 0, total = 0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        base += w < warp ? warp_fresh[w] : 0;
        total += warp_fresh[w];
    }
    if (fresh) {
        const int idx = base + __popc(ballot & ((1u << lane) - 1u));
        p.uni[idx] = e;
        index[e] = idx;
    }
    if (t == 0) p.nu = total;
    __syncthreads();
    if (live) {
        const int u = index[e];
        p.slot_of[u][n] = static_cast<signed char>(k);
        if constexpr (kRowMask) atomicOr(&p.rowmask[u], 1u << n);
    }
    __syncthreads();
}

// Row m's experts that no earlier row chose, in row m's rank order: the slot of the want-th of
// them (-1: there are fewer).
template <int bM, int K>
__device__ __forceinline__ int new_slot(const int (&ranked)[bM][K], int m, int want) {
    int slot = -1, c = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        bool dup = false;
#pragma unroll
        for (int i = 0; i < bM - 1; ++i)
#pragma unroll
            for (int q = 0; q < K; ++q) dup |= i < m && ranked[i][q] == ranked[m][k];
        if (!dup) {
            slot = c == want ? k : slot;
            ++c;
        }
    }
    return slot;
}

}  // namespace nexrt::sm90::moe_tc
