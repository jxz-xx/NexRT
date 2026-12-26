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

// Four-row projection on SGLang's row-major BF16 weights (the M=4 verify unit: four positions of
// ONE sequence): y[n][r] = W_r . xn[n] for n < 4, on the tensor cores.
//
// The weights stay as SGLang stores them (a weight update is seen by the next replay): CTA c owns
// whole 16-row tiles [c T / grid, (c + 1) T / grid) of the R rows (T = ceil(R / 16)) and streams
// each tile in chunks of C columns (one ring stage = 16 rows x C columns, one bulk copy per row into
// a row slot padded by 16 bytes so that the ldmatrix rows hit distinct banks) through an S-deep
// ring (default: whole 2048-column rows, 3 stages = 192 KiB in flight per SM; measured faster than
// 6 stages of 1024 columns, and than a shallow ring that lets the next kernel's CTA co-reside).
// Warp w owns columns [w C / 8, (w + 1) C / 8) of every chunk: its xn fragments (mma B operand, x
// row n as column n, columns 4..7 zero) are loaded once and stay in registers; per chunk it runs
// C / 128 mma.m16n8k16 (bf16 in, fp32 accumulate) on ldmatrix.x4 fragments. After a tile's last chunk the eight warp partials meet in shared memory and sum in
// warp order (fixed: the result does not depend on timing); threads 0..15 run the policy epilogue
// of the tile's rows, 4 values each.
//
// Rounding: xn is bf16 (as the 1-row kernels form it); products are exact, sums fp32 in the mma's
// order and then in warp order -- close to, not bitwise equal to, the 1-row kernels' fmaf order.
//
// Policy contract:
//   static constexpr int kRows;                                   // R
//   static constexpr int kK;                                      // a multiple of 128
//   using Ring = M4Ring<kK, S, C>;                                // optional ring geometry
//   struct Args;                                                  // kernel arguments
//   static const __nv_bfloat16* row(const Args&, int r);          // weight row r (16 B aligned)
//   static void load_xn(const Args&, __nv_bfloat16* xn_s, float* red_s);  // xn [4][kK] into smem,
//       by all kM4Threads threads after the PDL wait (red_s: 64 floats of scratch); ends with no
//       barrier (the kernel syncs)
//   static void finish(const Args&, int r, const float (&y)[4]);  // epilogue of row r (< kRows)
//   static void last(const Args&);  // optional (kLast = true): run by the last CTA to finish, with
//       every CTA's epilogue writes visible
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "bulk_copy.cuh"
#include "pdl.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

constexpr int kM4 = 4;            // activation rows (positions of the verify unit)
constexpr int kM4Tile = 16;       // weight rows per tile (mma M)
constexpr int kM4Threads = 256;   // 8 warps
constexpr int kM4Warps = kM4Threads / 32;
constexpr int kM4SmemCap = 227 * 1024;

template <int K>
struct M4Geom {
    static_assert(K % (kM4Warps * 16) == 0, "K must split into 8 warp slices of whole k16 steps");
    static constexpr uint32_t kRowBytes = K * 2;
    static constexpr uint32_t kRowStride = K * 2 + 16;  // padded: conflict-free ldmatrix
    static constexpr uint32_t kStageBytes = kM4Tile * kRowStride;
    static constexpr int kSteps = K / (kM4Warps * 16);  // k16 steps per warp per tile
    static constexpr int kXnBytes = kM4 * K * 2;
    static constexpr int kPartBytes = 2 * kM4Warps * kM4Tile * kM4 * 4;  // double-buffered
    static constexpr int kFixed = kXnBytes + kPartBytes + 64 * 4;
    static constexpr int kStages =
        (kM4SmemCap - kFixed) / static_cast<int>(kStageBytes) >= 3
            ? 3
            : (kM4SmemCap - kFixed) / static_cast<int>(kStageBytes);
    static_assert(kStages >= 1, "one ring stage must fit");
    static constexpr int kSmem = kStages * kStageBytes + kFixed;
};

__device__ __forceinline__ void m4_ldmatrix_x4(uint32_t addr, uint32_t& a0, uint32_t& a1,
                                               uint32_t& a2, uint32_t& a3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(addr));
}

__device__ __forceinline__ void m4_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                       uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// xn[n] = bf16(x[n] * rsqrt(mean(x[n]^2) + eps) * (1 + w)), n < 4, rows of 2048 (SGLang's Gemma
// RMS norm with the bf16 weight as stored; 1 + w in fp32, as the 1-row kernels). All 256 threads;
// thread t owns columns [8 t, 8 t + 8) of every row; the four sums meet in red_s in warp order
// (red_s is reused: a caller normalizing twice syncs in between). Row n lands at xn_s + n xn_stride.
__device__ __forceinline__ void m4_rms_norm_rows(const __nv_bfloat16* x, long long x_stride,
                                                 const __nv_bfloat16* norm_w, float eps,
                                                 __nv_bfloat16* xn_s, float* red_s,
                                                 int xn_stride = 2048) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float xf[kM4][8];
    float ss[kM4];
#pragma unroll
    for (int n = 0; n < kM4; ++n) {
        const uint4 raw = *reinterpret_cast<const uint4*>(x + n * x_stride + t * 8);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
        ss[n] = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 v = __bfloat1622float2(p[e]);
            xf[n][2 * e] = v.x;
            xf[n][2 * e + 1] = v.y;
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) ss[n] = fmaf(xf[n][e], xf[n][e], ss[n]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss[n] += __shfl_xor_sync(0xffffffffu, ss[n], o);
    }
    if (lane == 0) {
#pragma unroll
        for (int n = 0; n < kM4; ++n) red_s[n * kM4Warps + warp] = ss[n];
    }
    __syncthreads();
    float gs[8];
    {
        const uint4 graw = *reinterpret_cast<const uint4*>(norm_w + t * 8);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&graw);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 v = __bfloat1622float2(p[e]);
            gs[2 * e] = 1.0f + v.x;
            gs[2 * e + 1] = 1.0f + v.y;
        }
    }
#pragma unroll
    for (int n = 0; n < kM4; ++n) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kM4Warps; ++w) total += red_s[n * kM4Warps + w];  // fixed order
        const float rms = rsqrtf(total * (1.0f / 2048.0f) + eps);
        __align__(16) __nv_bfloat16 o[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = __float2bfloat16(xf[n][e] * rms * gs[e]);
        *reinterpret_cast<uint4*>(xn_s + n * xn_stride + t * 8) = *reinterpret_cast<const uint4*>(o);
    }
}

// ---------------------------------------------------------------- chunked ring
constexpr int kM4PartFloats = kM4Warps * kM4Tile * kM4;  // 512

// Ring geometry: K columns per row, S stages, C columns per stage (a tile streams in K / C chunks of
// 16 rows x C columns; C = K: one stage per tile).
template <int K, int S = 3, int C = 2048>
struct M4Ring {
    static_assert(K % C == 0 && C % (kM4Warps * 16) == 0, "chunk geometry");
    static constexpr int kK = K;
    static constexpr int kStages = S;
    static constexpr int kChunk = C;
    static constexpr int kChunks = K / C;                 // chunks per tile
    static constexpr int kSteps = C / (kM4Warps * 16);    // k16 steps per warp per chunk
    static constexpr int kFrags = K / (kM4Warps * 16);    // k16 steps per warp per tile
    static constexpr uint32_t kRowBytes = C * 2;
    static constexpr uint32_t kRowStride = C * 2 + 16;    // padded: conflict-free ldmatrix
    static constexpr uint32_t kStageBytes = kM4Tile * kRowStride;
    static constexpr int kXnBytes = kM4 * K * 2;
    static constexpr int kSmem = S * kStageBytes + kXnBytes + kM4PartFloats * 4 + 64 * 4;
    static_assert(kSmem <= 227 * 1024, "ring + xn must fit in shared memory");
    static constexpr int kMinBlocks = kSmem <= 112 * 1024 ? 2 : 1;
};

// This warp's xn fragments: chunk h, step s -> columns h C + (C / 8) warp + 16 s + 2 tq (+ 8),
// x row n = lane >> 2 (rows 4..7 zero).
template <class G>
__device__ __forceinline__ void m4_load_frags(const __nv_bfloat16* xn_s,
                                              uint32_t (&bf)[G::kFrags][2]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int h = 0; h < G::kChunks; ++h)
#pragma unroll
        for (int s = 0; s < G::kSteps; ++s) {
            const int k0 = h * G::kChunk + warp * (G::kChunk / kM4Warps) + s * 16 + 2 * tq;
            const int f = h * G::kSteps + s;
            if (g < kM4) {
                bf[f][0] = *reinterpret_cast<const uint32_t*>(xn_s + g * G::kK + k0);
                bf[f][1] = *reinterpret_cast<const uint32_t*>(xn_s + g * G::kK + k0 + 8);
            } else {
                bf[f][0] = bf[f][1] = 0u;
            }
        }
}

// Fill chunk c (CTA-local: tile c / kChunks, part c % kChunks) into ring slot c % S; warp 0, lane
// l < rows(tile) copies row l. RowFn(tile, q) -> weight row q of the CTA-local tile.
template <class G, class RowFn, class CountFn>
__device__ __forceinline__ void m4_issue_chunk(unsigned char* ring, uint64_t* bar, int c,
                                               RowFn row_of, CountFn rows_of) {
    const int lane = threadIdx.x & 31;
    const int slot = c % G::kStages;
    const int tile = c / G::kChunks, part = c % G::kChunks;
    const int nrows = rows_of(tile);
    if (lane == 0) bulk_bar_expect(&bar[slot], nrows * G::kRowBytes);
    __syncwarp();
    if (lane < nrows) {
        bulk_g2s(ring + slot * G::kStageBytes + lane * G::kRowStride,
                 row_of(tile, lane) + part * G::kChunk, G::kRowBytes, &bar[slot]);
    }
}

// The main loop over ntiles tiles (the first S chunks already issued). Epilogue(tile, part_s)
// runs after the tile's partials are in part_s ([warp][16 rows][4]), on all threads (the callee
// picks its threads); it must not write part_s.
template <class G, class RowFn, class CountFn, class Epilogue>
__device__ __forceinline__ void m4_stream_tiles(unsigned char* ring, uint64_t* bar, float* part_s,
                                                int ntiles, const uint32_t (&bf)[G::kFrags][2],
                                                RowFn row_of, CountFn rows_of, Epilogue epilogue) {
    constexpr int S = G::kStages, kChunks = G::kChunks;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nchunks = ntiles * kChunks;
    const uint32_t lane_off = static_cast<uint32_t>(lane & 15) * G::kRowStride +
                              static_cast<uint32_t>(lane >> 4) * 16u +
                              static_cast<uint32_t>(warp * (G::kChunk / kM4Warps)) * 2u;
    float c4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = 0; c < nchunks; ++c) {
        const int slot = c % S, part = c % kChunks;
        bulk_bar_wait(&bar[slot], static_cast<uint32_t>((c / S) & 1));
        if (part == 0) c4[0] = c4[1] = c4[2] = c4[3] = 0.0f;
        const uint32_t base = smem_u32(ring) + slot * G::kStageBytes + lane_off;
#pragma unroll
        for (int s = 0; s < G::kSteps; ++s) {
            uint32_t a0, a1, a2, a3;
            m4_ldmatrix_x4(base + s * 32u, a0, a1, a2, a3);
            const int f = part * G::kSteps + s;
            m4_mma(c4, a0, a1, a2, a3, bf[f][0], bf[f][1]);
        }
        const bool tile_done = part == kChunks - 1;
        if (tile_done) {
            const int g = lane >> 2, tq = lane & 3;
            float* p = part_s + warp * (kM4Tile * kM4);
            if (tq < 2) {
                *reinterpret_cast<float2*>(p + g * kM4 + 2 * tq) = make_float2(c4[0], c4[1]);
                *reinterpret_cast<float2*>(p + (g + 8) * kM4 + 2 * tq) = make_float2(c4[2], c4[3]);
            }
        }
        __syncthreads();  // the slot is consumed (and a finished tile's partials are in place)
        if (warp == 0 && c + S < nchunks) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            m4_issue_chunk<G>(ring, bar, c + S, row_of, rows_of);
        }
        if (tile_done) {
            epilogue(c / kChunks, part_s);
            __syncthreads();  // part_s is read before the next tile's partials land
        }
    }
}

template <class Policy, class = void>
struct M4HasLast {
    static constexpr bool value = false;
};
template <class Policy>
struct M4HasLast<Policy, decltype(void(Policy::kLast))> {
    static constexpr bool value = Policy::kLast;
};

// The policy's ring geometry: Policy::Ring if it names one, else whole rows in 3 stages.
template <class Policy, class = void>
struct M4RingOf {
    using type = M4Ring<Policy::kK, 3, Policy::kK <= 2048 ? Policy::kK : 2048>;
};
template <class Policy>
struct M4RingOf<Policy, std::void_t<typename Policy::Ring>> {
    using type = typename Policy::Ring;
};

template <class Policy>
__global__ __launch_bounds__(kM4Threads, M4RingOf<Policy>::type::kMinBlocks) void SglM4GemvKernel(
    const typename Policy::Args a) {
    using G = typename M4RingOf<Policy>::type;
    constexpr int S = G::kStages;
    constexpr int kK = Policy::kK;
    constexpr int kTiles = (Policy::kRows + kM4Tile - 1) / kM4Tile;
    extern __shared__ __align__(128) unsigned char m4_smem[];
    unsigned char* ring = m4_smem;
    __nv_bfloat16* xn_s = reinterpret_cast<__nv_bfloat16*>(m4_smem + S * G::kStageBytes);
    float* part_s = reinterpret_cast<float*>(m4_smem + S * G::kStageBytes + G::kXnBytes);
    float* red_s = part_s + kM4PartFloats;
    __shared__ __align__(8) uint64_t bar[S];

    const int t = threadIdx.x, warp = t >> 5;
    const int tile0 = static_cast<int>(static_cast<long long>(blockIdx.x) * kTiles / gridDim.x);
    const int tile1 =
        static_cast<int>(static_cast<long long>(blockIdx.x + 1) * kTiles / gridDim.x);
    const int ntiles = tile1 - tile0;
    auto row_of = [&](int tile, int q) { return Policy::row(a, (tile0 + tile) * kM4Tile + q); };
    auto rows_of = [&](int tile) {
        const int r0 = (tile0 + tile) * kM4Tile;
        return Policy::kRows - r0 < kM4Tile ? Policy::kRows - r0 : kM4Tile;
    };

    // PDL prologue: the barriers and the first ring fills (weights only).
    if (t == 0) {
        for (int s = 0; s < S; ++s) {
            asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(smem_u32(&bar[s])) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 0) {
        for (int c = 0; c < S && c < ntiles * G::kChunks; ++c) {
            m4_issue_chunk<G>(ring, bar, c, row_of, rows_of);
        }
    }
    NEXRT_PDL_WAIT();
    NEXRT_PDL_TRIGGER();
    Policy::load_xn(a, xn_s, red_s);
    __syncthreads();
    uint32_t bf[G::kFrags][2];
    m4_load_frags<G>(xn_s, bf);

    m4_stream_tiles<G>(ring, bar, part_s, ntiles, bf, row_of, rows_of,
                        [&](int tile, const float* p) {
                            if (t < kM4Tile) {
                                const int r = (tile0 + tile) * kM4Tile + t;
                                if (r < Policy::kRows) {
                                    float y[kM4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                                    for (int w = 0; w < kM4Warps; ++w) {
                                        const float4 v = *reinterpret_cast<const float4*>(
                                            p + w * (kM4Tile * kM4) + t * kM4);
                                        y[0] += v.x;
                                        y[1] += v.y;
                                        y[2] += v.z;
                                        y[3] += v.w;
                                    }
                                    Policy::finish(a, r, y);
                                }
                            }
                        });
    if constexpr (M4HasLast<Policy>::value) {
        __shared__ bool is_last;
        __syncthreads();
        if (t == 0) {
            __threadfence();
            is_last = atomicAdd(a.arrive, 1u) == gridDim.x - 1;
        }
        __syncthreads();
        if (is_last) {
            __threadfence();
            Policy::last(a);
        }
    }
}

// One CTA per SM, at most one per tile.
template <class Policy>
inline cudaError_t sgl_m4_gemv_launch(const typename Policy::Args& a, int pdl, void* stream) {
    using G = typename M4RingOf<Policy>::type;
    static int num_ctas = 0;
    if (num_ctas == 0) {
        constexpr int kTiles = (Policy::kRows + kM4Tile - 1) / kM4Tile;
        int device = 0, sms = 0;
        cudaError_t e = cudaGetDevice(&device);
        if (e == cudaSuccess)
            e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        if (e == cudaSuccess) {
            e = cudaFuncSetAttribute(SglM4GemvKernel<Policy>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, G::kSmem);
        }
        if (e != cudaSuccess) return e;
        num_ctas = sms < kTiles ? sms : kTiles;
    }
    return NexrtLaunchKernel(pdl != 0, dim3(num_ctas), dim3(kM4Threads), G::kSmem,
                             reinterpret_cast<cudaStream_t>(stream), SglM4GemvKernel<Policy>, a);
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
