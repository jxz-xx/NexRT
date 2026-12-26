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

// Eight-head WGMMA attention partial and combine over SGLang's KV pool (the SGLang-pool form of
// qwen3_5_35b_a3b_attn_fd2_wgmma_ctypes.cu). Key p of the request lives at row
// req_to_token[req, p] of k_buffer / v_buffer [rows, 256] (common/sgl_step.cuh); rows are
// arbitrary, so any SGLang page size works (page 1 scatters every key).
//
// One split CTA per SM (132), whole 64-key tiles per split, the same partial arithmetic and combine
// as the contiguous kernel. Warpgroup 0 consumes (QK^T, online softmax, PV with WGMMA m64n8k16:
// the 64 keys are M, the 8 heads N); warpgroup 1, idle in the contiguous kernel, produces. The
// producers first stage every KV row index of the split from req_to_token into shared memory; then
// producer warp w gathers rows 16 w .. 16 w + 15 of each tile with cp.async, one 512-byte row per
// instruction (lane l: 16-byte chunk l, so every request is a whole 128-byte line), straight into the
// 128-byte-swizzled tile layout the TMA path builds (chunk c of row r lands at chunk c ^ (r & 7)),
// so the WGMMA descriptors are unchanged. Rows past the split's last key are zero-filled. A stage
// completes on a full barrier (128 cp.async.mbarrier.arrive.noinc arrivals) and is recycled on an
// empty barrier the consumer arrives on after its PV WGMMA. Tiles that end below the newest key are
// history and are gathered in the PDL prologue; the newest key's tile and q load after the wait.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "../common/pdl.cuh"
#include "../common/sgl_step.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
using bf16 = __nv_bfloat16;
constexpr int HD = 256;
constexpr int NH = 8;
constexpr int TNH = 8;
constexpr int TILE = 64;
constexpr int kGatherStages = 2;  // 3 stages measured slower (the successor loses co-residency)
constexpr int kCombineDT = 16;
constexpr int kCombineCtas = NH * HD / kCombineDT;  // 128
constexpr int kMaxSplits = 256;
constexpr int kSplits = 132;  // one split CTA per SM
// Row indices of a split's keys, staged in shared memory before the PDL wait: the longest SGLang
// context (256K + 1K positions, as CACHE_LEN) spread over kSplits splits.
constexpr int kMaxKeys = 256 * 1024 + 1024;
constexpr int kMaxSplitTiles = ((kMaxKeys + TILE - 1) / TILE + kSplits - 1) / kSplits;  // 32
constexpr int kProducers = 128;
constexpr int kRowBytes = HD * 2;  // 512: one key row of one KV head = 32 lanes x 16 bytes
constexpr int kRowsPerWarp = TILE / (kProducers / 32);  // 16 rows of a tile per producer warp

__device__ __forceinline__ uint32_t cvta(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint64_t make_desc(const void* p, uint32_t lbo, uint32_t sbo,
                                              uint32_t swizzle) {
    const uint64_t a = (static_cast<uint64_t>(cvta(p)) >> 4) & 0x3fffull;
    return a | (static_cast<uint64_t>(lbo & 0x3fff) << 16) |
           (static_cast<uint64_t>(sbo & 0x3fff) << 32) | (static_cast<uint64_t>(swizzle & 3) << 62);
}
__device__ __forceinline__ void wg_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wg_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(cvta(b)), "r"(count));
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" ::"r"(cvta(b)), "r"(bytes));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" ::"r"(cvta(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, int phase) {
    asm volatile(
        "{\n.reg .pred p;\nL%=:\n"
        "mbarrier.try_wait.parity.shared.b64 p,[%0],%1;\n"
        "@!p bra L%=;\n}\n" ::"r"(cvta(b)),
        "r"(phase)
        : "memory");
}
__device__ __forceinline__ void tma_load(const CUtensorMap* map, uint64_t* bar, void* dst, int c0,
                                         int c1) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile."
        "mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(cvta(dst)),
        "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(cvta(bar))
        : "memory");
}
__device__ __forceinline__ void prefetch_map(const CUtensorMap* map) {
    asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(map)));
}
// 16 bytes global -> shared through L2 only; src_bytes = 0 zero-fills the destination.
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src, uint32_t src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
                 "r"(src_bytes)
                 : "memory");
}
// One arrival on `bar` once every cp.async this thread issued so far has landed.
__device__ __forceinline__ void cp_async_arrive(uint64_t* bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(cvta(bar))
                 : "memory");
}
__device__ __forceinline__ void partial_sync_128() {
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
}
__device__ __forceinline__ void grid_bar_sync_modern(uint32_t* counter, int num_blocks) {
    constexpr uint32_t TAG = 0x80000000u;
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t increment =
            blockIdx.x == 0 ? TAG - static_cast<uint32_t>(num_blocks - 1) : 1u;
        uint32_t old;
        asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;\n"
                     : "=r"(old)
                     : "l"(counter), "r"(increment)
                     : "memory");
        uint32_t current;
        do {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n"
                         : "=r"(current)
                         : "l"(counter)
                         : "memory");
        } while (((current ^ old) & TAG) == 0u);
    }
    __syncthreads();
}

// This split's keys [base0, end): whole 64-key tiles, tiles shared out evenly over the splits.
struct SplitRange {
    int base0, end;
};
__device__ __forceinline__ SplitRange split_range(int S, int split, int ns) {
    const int nt = (S + TILE - 1) / TILE;
    const int t0 = static_cast<int>((static_cast<long long>(nt) * split) / ns);
    const int t1 = static_cast<int>((static_cast<long long>(nt) * (split + 1)) / ns);
    return {t0 * TILE, min(t1 * TILE, S)};
}

// Shared-memory map of the partial (dynamic, 1024-byte aligned): q [TNH][HD] (swizzle 128), then
// K [STAGES][TILE][HD], V [STAGES][TILE][HD] (each tile four 64-column swizzle-128 sub-tiles of
// 8 KiB, as one TMA box per sub-tile would land them), then P [TILE][TNH].
constexpr int KVB = TILE * HD;

// Gather tile `t` of the split (K and V) and arrive on the stage's full barrier. Producer warp w
// copies rows 16 w .. 16 w + 15; one instruction moves one whole 512-byte row (lane l: its 16-byte
// chunk l), so every request is a full, aligned 128-byte line. rows: the split's KV rows staged in
// shared memory, -1 past the split's keys (zero-filled).
template <int STAGES>
__device__ __forceinline__ void gather_tile(const bf16* k_buffer, const bf16* v_buffer, char* smem,
                                            uint64_t* full, const int* rows, int warp, int lane,
                                            int t) {
    const int stage = t % STAGES;
    const uint32_t kst = cvta(smem) + (TNH * HD + stage * KVB) * 2;
    const uint32_t vst = kst + STAGES * KVB * 2;
    const char* kbase = reinterpret_cast<const char*>(k_buffer) + lane * 16;
    const char* vbase = reinterpret_cast<const char*>(v_buffer) + lane * 16;
    const uint32_t sub = (lane >> 3) * 8192;  // the 64-column swizzle-128 sub-tile of the chunk
#pragma unroll
    for (int j = 0; j < kRowsPerWarp; ++j) {
        const int r = warp * kRowsPerWarp + j;
        const int idx = rows[t * TILE + r];
        const long long row = idx >= 0 ? static_cast<long long>(idx) : 0ll;
        const uint32_t off = sub + r * 128 + (((lane & 7) ^ (r & 7)) << 4);
        const uint32_t bytes = idx >= 0 ? 16u : 0u;
        cp_async_16(kst + off, kbase + row * kRowBytes, bytes);
        cp_async_16(vst + off, vbase + row * kRowBytes, bytes);
    }
    cp_async_arrive(&full[stage]);
}

template <int STAGES>
__device__ __forceinline__ void gather_partial_consumer(
    const CUtensorMap& Qmap, float* __restrict__ ws_m, float* __restrict__ ws_l,
    bf16* __restrict__ ws_acc, const SplitRange& range, int ns, float scaling, char* smem,
    uint64_t& bq, uint64_t* full, uint64_t* empty) {
    const int split = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const int warp = tid >> 5, gid = lane >> 2, tg = lane & 3;
    const float scale2 = scaling * 1.4426950408889634f;
    const int base0 = range.base0;
    const int kv_per = max(range.end - base0, 0);
    const int ntiles = (kv_per + TILE - 1) / TILE;

    // A fixed Graph may keep the split count larger than very short live S.
    // Empty split CTAs publish the exact flash-combine identity element.
    if (kv_per == 0) {
        if (tid < NH) {
            ws_m[split * NH + tid] = -1.0e30f;
            ws_l[split * NH + tid] = 0.0f;
        }
        for (int i = tid; i < NH * HD; i += 128)
            ws_acc[(static_cast<size_t>(split) * NH * HD) + i] = __float2bfloat16(0.0f);
        return;
    }

    bf16* Qsh = reinterpret_cast<bf16*>(smem);  // [TNH][HD], swizzle128
    bf16* Ksh = Qsh + TNH * HD;                 // [STAGES][TILE][HD]
    bf16* Vsh = Ksh + STAGES * KVB;
    bf16* Psh = Vsh + STAGES * KVB;  // [TILE][TNH]
    __shared__ float max_part[4][TNH], sum_part[4][TNH];

    if (tid == 0) {  // q: the norm/RoPE output (the predecessor)
        mbar_expect(&bq, TNH * HD * static_cast<int>(sizeof(bf16)));
#pragma unroll
        for (int j = 0; j < 4; ++j) tma_load(&Qmap, &bq, Qsh + j * TNH * 64, j * 64, 0);
    }
    mbar_wait(&bq, 0);

    float out_frag[16];
#pragma unroll
    for (float& x : out_frag) x = 0.0f;
    float m_i[2] = {-1.0e30f, -1.0e30f};
    float l_i[2] = {0.0f, 0.0f};

    for (int tile = 0; tile < ntiles; ++tile) {
        const int stage = tile % STAGES;
        mbar_wait(&full[stage], (tile / STAGES) & 1);
        // The tile was written by cp.async (generic proxy); WGMMA reads it through the async proxy.
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        bf16* Kb = Ksh + stage * KVB;
        bf16* Vb = Vsh + stage * KVB;

        float score[4] = {0, 0, 0, 0};
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        const uint64_t kd = make_desc(Kb, 1, 64, 1);
        const uint64_t qd = make_desc(Qsh, 1, 64, 1);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint64_t ko = (((k >> 2) * 8192 + (k & 3) * 32) >> 4);
            const uint64_t qo = (((k >> 2) * 1024 + (k & 3) * 32) >> 4);
            asm volatile(
                "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
                "{%0,%1,%2,%3}, %4, %5, 1,1,1,0,0;\n"
                : "+f"(score[0]), "+f"(score[1]), "+f"(score[2]), "+f"(score[3])
                : "l"(kd + ko), "l"(qd + qo));
        }
        wg_commit();
        wg_wait<0>();

        const int valid = min(TILE, kv_per - tile * TILE);
        const int k0 = warp * 16 + gid, k1 = k0 + 8;
        if (k0 >= valid) {
            score[0] = -1.0e30f;
            score[1] = -1.0e30f;
        }
        if (k1 >= valid) {
            score[2] = -1.0e30f;
            score[3] = -1.0e30f;
        }
        float lm0 = fmaxf(score[0], score[2]);
        float lm1 = fmaxf(score[1], score[3]);
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) {
            lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, o));
            lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, o));
        }
        if (gid == 0) {
            max_part[warp][tg * 2] = lm0;
            max_part[warp][tg * 2 + 1] = lm1;
        }
        partial_sync_128();
        float tm0 = -1.0e30f, tm1 = -1.0e30f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            tm0 = fmaxf(tm0, max_part[w][tg * 2]);
            tm1 = fmaxf(tm1, max_part[w][tg * 2 + 1]);
        }
        const float mn0 = fmaxf(m_i[0], tm0), mn1 = fmaxf(m_i[1], tm1);
        const float c0 = exp2f((m_i[0] - mn0) * scale2);
        const float c1 = exp2f((m_i[1] - mn1) * scale2);
        score[0] = k0 < valid ? exp2f((score[0] - mn0) * scale2) : 0.0f;
        score[1] = k0 < valid ? exp2f((score[1] - mn1) * scale2) : 0.0f;
        score[2] = k1 < valid ? exp2f((score[2] - mn0) * scale2) : 0.0f;
        score[3] = k1 < valid ? exp2f((score[3] - mn1) * scale2) : 0.0f;
        float s0 = score[0] + score[2], s1 = score[1] + score[3];
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        if (gid == 0) {
            sum_part[warp][tg * 2] = s0;
            sum_part[warp][tg * 2 + 1] = s1;
        }
        partial_sync_128();
        float ts0 = 0.0f, ts1 = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            ts0 += sum_part[w][tg * 2];
            ts1 += sum_part[w][tg * 2 + 1];
        }
        l_i[0] = l_i[0] * c0 + ts0;
        l_i[1] = l_i[1] * c1 + ts1;
        m_i[0] = mn0;
        m_i[1] = mn1;

        Psh[(k0 >> 3) * 64 + (tg * 2) * 8 + (k0 & 7)] = static_cast<bf16>(score[0]);
        Psh[(k0 >> 3) * 64 + (tg * 2 + 1) * 8 + (k0 & 7)] = static_cast<bf16>(score[1]);
        Psh[(k1 >> 3) * 64 + (tg * 2) * 8 + (k1 & 7)] = static_cast<bf16>(score[2]);
        Psh[(k1 >> 3) * 64 + (tg * 2 + 1) * 8 + (k1 & 7)] = static_cast<bf16>(score[3]);
#pragma unroll
        for (int i = 0; i < 16; ++i) out_frag[i] *= (i & 1) ? c1 : c0;
        partial_sync_128();

        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        const uint64_t vd = make_desc(Vb, 256, 64, 1);
        const uint64_t pd = make_desc(Psh, 8, 256, 0);
#pragma unroll
        for (int i8 = 0; i8 < 4; ++i8) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const uint64_t vo = ((i8 * 8192 + kk * 2048) >> 4);
                const uint64_t po = ((kk * 2) * 64 * 2 >> 4);
                asm volatile(
                    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
                    "{%0,%1,%2,%3}, %4,%5, 1,1,1,1,0;\n"
                    : "+f"(out_frag[i8 * 4]), "+f"(out_frag[i8 * 4 + 1]),
                      "+f"(out_frag[i8 * 4 + 2]), "+f"(out_frag[i8 * 4 + 3])
                    : "l"(vd + vo), "l"(pd + po));
            }
        }
        wg_commit();
        wg_wait<0>();
        partial_sync_128();
        if (tid == 0) mbar_arrive(&empty[stage]);  // the stage's K/V reads are complete
    }

    const int h0 = tg * 2, h1 = h0 + 1;
    const float inv_l0 = 1.0f / l_i[0], inv_l1 = 1.0f / l_i[1];
#pragma unroll
    for (int i = 0; i < 16; ++i) out_frag[i] *= (i & 1) ? inv_l1 : inv_l0;
    if (gid == 0) {
        if (h0 < NH) {
            ws_m[split * NH + h0] = m_i[0];
            ws_l[split * NH + h0] = l_i[0];
        }
        if (h1 < NH) {
            ws_m[split * NH + h1] = m_i[1];
            ws_l[split * NH + h1] = l_i[1];
        }
    }
#pragma unroll
    for (int i8 = 0; i8 < 4; ++i8) {
        const int d0 = i8 * 64 + warp * 16 + gid, d1 = d0 + 8;
        if (h0 < NH) {
            ws_acc[(static_cast<size_t>(split) * NH + h0) * HD + d0] =
                static_cast<bf16>(out_frag[i8 * 4]);
            ws_acc[(static_cast<size_t>(split) * NH + h0) * HD + d1] =
                static_cast<bf16>(out_frag[i8 * 4 + 2]);
        }
        if (h1 < NH) {
            ws_acc[(static_cast<size_t>(split) * NH + h1) * HD + d0] =
                static_cast<bf16>(out_frag[i8 * 4 + 1]);
            ws_acc[(static_cast<size_t>(split) * NH + h1) * HD + d1] =
                static_cast<bf16>(out_frag[i8 * 4 + 3]);
        }
    }
}

// Combine: CTA b owns kCombineDT consecutive outputs of one head (the contiguous kernel's combine).
template <int DT, int BLK>
__device__ __forceinline__ void gather_combine_body(const float* __restrict__ ws_m,
                                                    const float* __restrict__ ws_l,
                                                    const bf16* __restrict__ ws_acc,
                                                    bf16* __restrict__ out, int ns, float scaling) {
    static_assert(DT == 16 && BLK == 256, "two 16 B vectors per split, one m/l per thread");
    const int o0 = blockIdx.x * DT, h = o0 / HD, d0 = o0 % HD, tid = threadIdx.x;
    const float scale2 = scaling * 1.4426950408889634f;
    __shared__ __align__(16) bf16 acc_s[kMaxSplits * DT];
    __shared__ float m_s[kMaxSplits], l_s[kMaxSplits];
    __shared__ float warp_max[BLK / 32];
    __shared__ float red[BLK], den_red[BLK];
    uint4 v[2];
    float m = -1.0e30f, l = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int job = tid + i * BLK;  // (split, half)
        v[i] =
            job < 2 * ns
                ? *reinterpret_cast<const uint4*>(
                      ws_acc + (static_cast<size_t>(job >> 1) * NH + h) * HD + d0 + (job & 1) * 8)
                : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < ns) {
        m = ws_m[tid * NH + h];
        l = ws_l[tid * NH + h];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int job = tid + i * BLK;
        if (job < 2 * ns) *reinterpret_cast<uint4*>(acc_s + job * 8) = v[i];
    }
    if (tid < ns) {
        m_s[tid] = m;
        l_s[tid] = l;
    }
    float lm = m;
#pragma unroll
    for (int o = 16; o; o >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, o));
    if ((tid & 31) == 0) warp_max[tid >> 5] = lm;
    __syncthreads();
    float gm = -1.0e30f;
#pragma unroll
    for (int i = 0; i < BLK / 32; ++i) gm = fmaxf(gm, warp_max[i]);
    constexpr int GROUPS = BLK / DT;
    const int d = tid % DT, group = tid / DT;
    float num = 0.0f, den = 0.0f;
    for (int sp = group; sp < ns; sp += GROUPS) {
        const float w = exp2f((m_s[sp] - gm) * scale2) * l_s[sp];
        num += w * static_cast<float>(acc_s[sp * DT + d]);
        den += w;
    }
    red[tid] = num;
    den_red[tid] = den;
    __syncthreads();
    if (tid < DT) {
        float n = 0.0f, z = 0.0f;
#pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            n += red[g * DT + tid];
            z += den_red[g * DT + tid];
        }
        out[o0 + tid] = static_cast<bf16>(n / (z + 1.0e-20f));
    }
}

template <int STAGES>
__global__ __launch_bounds__(256) void SglAttnGatherKernel(
    const __grid_constant__ CUtensorMap Qmap, const bf16* k_buffer, const bf16* v_buffer,
    const int* __restrict__ step, const int* __restrict__ req_to_token, long long rt_stride,
    float* __restrict__ ws_m, float* __restrict__ ws_l, bf16* __restrict__ ws_acc,
    bf16* __restrict__ out, int ns, float scaling, uint32_t* barrier_counter) {
    // PDL: the step record (written by the previous step's sampler) and req_to_token (written by the
    // host before the burst) are the only pre-wait reads besides history K/V rows; q and the newest
    // K/V row (key S) are the predecessors' output.
    const StepView sv = load_step(step);
    const int S = sv.pos + 1;  // keys 0..pos
    extern __shared__ __align__(1024) char smem[];
    __shared__ __align__(8) uint64_t bq, full[STAGES], empty[STAGES];
    const SplitRange range = split_range(S, blockIdx.x, ns);
    if (threadIdx.x == 0) {
        mbar_init(&bq, 1);
#pragma unroll
        for (int t = 0; t < STAGES; ++t) {
            mbar_init(&full[t], kProducers);
            mbar_init(&empty[t], 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        prefetch_map(&Qmap);
    }
    __syncthreads();  // barrier init before any arrival or wait on it

    const int ntiles = min((max(range.end - range.base0, 0) + TILE - 1) / TILE, kMaxSplitTiles);
    __shared__ int rows_s[kMaxSplitTiles * TILE];
    if (threadIdx.x >= 128) {  // producer warpgroup
        const int p = threadIdx.x - 128;
        // Every row index of the split up front (coalesced), so no tile waits on a table load.
        const int* rt = req_to_token + static_cast<long long>(sv.req) * rt_stride;
        for (int i = p; i < ntiles * TILE; i += kProducers) {
            const int key = range.base0 + i;
            rows_s[i] = key < range.end ? rt[key] : -1;
        }
        asm volatile("bar.sync 2, 128;\n" ::: "memory");  // the producers' indices are staged
        const int pw = p >> 5, pl = p & 31;
        int t = 0;
        // History: tiles whose last key is below the newest key (pos), up to the stage count.
        for (; t < min(STAGES, ntiles); ++t) {
            if (range.base0 + t * TILE + TILE > sv.pos) break;
            gather_tile<STAGES>(k_buffer, v_buffer, smem, full, rows_s, pw, pl, t);
        }
        NEXRT_PDL_WAIT();
        NEXRT_PDL_TRIGGER();
        for (; t < ntiles; ++t) {
            if (t >= STAGES) mbar_wait(&empty[t % STAGES], ((t / STAGES) - 1) & 1);
            gather_tile<STAGES>(k_buffer, v_buffer, smem, full, rows_s, pw, pl, t);
        }
    } else {
        NEXRT_PDL_WAIT();
        NEXRT_PDL_TRIGGER();
        gather_partial_consumer<STAGES>(Qmap, ws_m, ws_l, ws_acc, range, ns, scaling, smem, bq,
                                        full, empty);
    }
    __syncthreads();
    grid_bar_sync_modern(barrier_counter, ns);
    if (blockIdx.x < kCombineCtas)
        gather_combine_body<kCombineDT, 256>(ws_m, ws_l, ws_acc, out, ns, scaling);
}

static CUtensorMap encode_q_map(void* ptr) {
    CUtensorMap map{};
    uint64_t dims[2] = {static_cast<uint64_t>(HD), static_cast<uint64_t>(NH)};
    uint64_t strides[1] = {static_cast<uint64_t>(HD) * sizeof(bf16)};
    uint32_t box[2] = {64u, static_cast<uint32_t>(TNH)};
    uint32_t elem[2] = {1, 1};
    cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, elem,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return map;
}

template <int STAGES>
static int launch_sgl_attn_gather(const void* Q, const void* K, const void* V, const void* step,
                                  const void* req_to_token, long long rt_stride, int ns,
                                  float scaling, void* wm, void* wl, void* wa, void* ctx,
                                  void* barrier_counter, void* stream, bool pdl) {
    constexpr int smem =
        (TNH * HD + 2 * STAGES * TILE * HD + TILE * TNH) * static_cast<int>(sizeof(bf16)) + 1024;
    static bool initialized = false;
    static int cooperative_capacity = 0;
    if (!initialized) {
        cudaError_t e = cudaFuncSetAttribute(SglAttnGatherKernel<STAGES>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) return static_cast<int>(e);
        int active_per_sm = 0, sm_count = 0, device = 0;
        cudaGetDevice(&device);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_per_sm, SglAttnGatherKernel<STAGES>,
                                                      256, smem);
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
        cooperative_capacity = active_per_sm * sm_count;
        initialized = true;
    }
    if (!ctx || !barrier_counter || !step || !req_to_token)
        return static_cast<int>(cudaErrorInvalidDevicePointer);
    if (ns < kCombineCtas || ns > kMaxSplits || ns > cooperative_capacity)
        return static_cast<int>(cudaErrorInvalidConfiguration);
    CUtensorMap Qmap = encode_q_map(const_cast<void*>(Q));
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(ns);
    config.blockDim = dim3(256);
    config.dynamicSmemBytes = smem;
    config.stream = reinterpret_cast<cudaStream_t>(stream);
    cudaLaunchAttribute attributes[2];
    attributes[0].id = cudaLaunchAttributeCooperative;  // co-residency for the grid barrier
    attributes[0].val.cooperative = 1;
    attributes[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[1].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attributes;
    config.numAttrs = pdl ? 2 : 1;
    return static_cast<int>(cudaLaunchKernelEx(
        &config, SglAttnGatherKernel<STAGES>, Qmap, static_cast<const bf16*>(K),
        static_cast<const bf16*>(V), static_cast<const int*>(step),
        static_cast<const int*>(req_to_token), rt_stride, static_cast<float*>(wm),
        static_cast<float*>(wl), static_cast<bf16*>(wa), static_cast<bf16*>(ctx), ns, scaling,
        static_cast<uint32_t*>(barrier_counter)));
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

// Q bf16 [8, 256] (normed + RoPE'd queries); K / V bf16 [rows, 256] (SGLang's pool of this layer);
// step int32[32]; req_to_token int32 [reqs, rt_stride]; wm / wl fp32 [132 * 8]; wa bf16
// [132 * 8 * 256]; ctx bf16 [8, 256] out; barrier_counter uint32 [1] (zeroed once, never reset).
extern "C" int Qwen35A3bSglAttnGatherLaunch(const void* Q, const void* K, const void* V,
                                            const void* step, const void* req_to_token,
                                            long long rt_stride, void* wm, void* wl, void* wa,
                                            void* ctx, void* barrier_counter, void* stream) {
    return launch_sgl_attn_gather<kGatherStages>(Q, K, V, step, req_to_token, rt_stride, kSplits,
                                                 0.0625f, wm, wl, wa, ctx, barrier_counter, stream,
                                                 false);
}

// PDL form for the 1-batch step graph (see ../common/pdl.cuh for the prologue contract).
extern "C" int Qwen35A3bSglAttnGatherPdlLaunch(const void* Q, const void* K, const void* V,
                                               const void* step, const void* req_to_token,
                                               long long rt_stride, void* wm, void* wl, void* wa,
                                               void* ctx, void* barrier_counter, void* stream) {
    return launch_sgl_attn_gather<kGatherStages>(Q, K, V, step, req_to_token, rt_stride, kSplits,
                                                 0.0625f, wm, wl, wa, ctx, barrier_counter, stream,
                                                 true);
}

extern "C" const char* qwen3_5_35b_a3b_sgl_attn_gather_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
