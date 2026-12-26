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

// Full attention of the M=4 verify unit on SGLang's tensors (positions L .. L + 3 of one sequence,
// common/sgl_m4_round.cuh); the same kernels serve the MTP draft layer's four-row extension.
//
//   SglM4AttnQkv     SGLang's qkv_proj shard [4608, 2048] (8 heads x [256 q | 256 gate], k, v) of
//                    the four input-normed rows on the tensor-core four-row projection; q / gate
//                    rows to scratch, k / v of position L + n to k_buffer / v_buffer row
//                    req_to_token[req, L + n].
//   SglM4NormRope    q / k RMSNorm + partial RoPE (angle L + n), the 1-row kernel's arithmetic per
//                    row: 32 query rows (position n, head h -> row 8 n + h) and the four new keys in
//                    place in the pool.
//   SglM4Attn        the 1-row gather attention (sgl_attn_gather) with 32 query columns: one
//                    WGMMA pass over each 64-key tile serves the 4 positions x 8 heads
//                    (m64n32k16); query column n = 8 j + h sees keys 0 .. L + j. 132 split CTAs over
//                    the S = L + 4 keys, then a grid barrier and the flash combine.
//   SglM4AttnOProj   ctx x sigmoid(gate) (bf16 round trips of the 1-row kernel), o_proj and the LL
//                    reduce + residual add of common/sgl_m4_oproj.cuh.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY m4
#endif

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/sgl_m4_gemv.cuh"
#include "../common/sgl_m4_oproj.cuh"
#include "../common/sgl_m4_round.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
using bf16 = __nv_bfloat16;
constexpr int HD = 256;  // head dim
constexpr int NH = 8;    // query heads of the rank (one KV head)
constexpr int QN = kM4 * NH;  // 32 query columns
constexpr int kQRows = NH * HD * 2;  // 4096 q | gate rows
constexpr int kAttnRows = kQRows + 2 * HD;  // 4608

__device__ __forceinline__ int m4_kv_row(const int* req_to_token, long long rt_stride, int req,
                                         int p) {
    return req_to_token[static_cast<long long>(req) * rt_stride + p];
}

// ---------------------------------------------------------------- QKV projection
struct SglM4AttnQkv {
    static constexpr int kRows = kAttnRows;
    static constexpr int kK = 2048;
    struct Args {
        const bf16* x;  // [4][2048]
        const bf16* norm_w;
        const bf16* W;  // [4608, 2048]
        bf16* q_out;     // [4][2048] (head h at 256 h)
        bf16* gate_out;  // [4][2048]
        bf16* k_buffer;  // [rows, 256]
        bf16* v_buffer;
        const int* round;
        const int* req_to_token;
        long long rt_stride;
        float eps;
    };
    static __device__ __forceinline__ const bf16* row(const Args& a, int r) {
        return a.W + static_cast<size_t>(r) * kK;
    }
    static __device__ __forceinline__ void load_xn(const Args& a, bf16* xn_s, float* red_s) {
        m4_rms_norm_rows(a.x, kK, a.norm_w, a.eps, xn_s, red_s);
    }
    static __device__ __forceinline__ void finish(const Args& a, int r, const float (&y)[4]) {
        if (r < kQRows) {
            const int head = r >> 9, w = r & 511;
            bf16* dst = w < HD ? a.q_out + head * HD + w : a.gate_out + head * HD + (w - HD);
#pragma unroll
            for (int n = 0; n < kM4; ++n) dst[n * (NH * HD)] = __float2bfloat16(y[n]);
        } else {
            const bool is_k = r < kQRows + HD;
            bf16* pool = is_k ? a.k_buffer : a.v_buffer;
            const int d = r - kQRows - (is_k ? 0 : HD);
            const int req = a.round[kRReq], base = a.round[kRBase];
#pragma unroll
            for (int n = 0; n < kM4; ++n) {
                const int kv = m4_kv_row(a.req_to_token, a.rt_stride, req, base + n);
                pool[static_cast<size_t>(kv) * HD + d] = __float2bfloat16(y[n]);
            }
        }
    }
};

// ---------------------------------------------------------------- q / k norm + RoPE
constexpr int kRot = 64;
constexpr float kNormEps = 1e-6f;

__device__ __forceinline__ float butterfly(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// grid 36: CTA c < 32 = query row c (position c >> 3, head c & 7), CTA 32 + n = the key of
// position n; 128 threads x 2 values (the 1-row kernel's T = 128 shape and arithmetic).
__global__ __launch_bounds__(128) void SglM4NormRopeKernel(
    const bf16* q_raw, bf16* k_buffer, const bf16* __restrict__ qn, const bf16* __restrict__ kn,
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab, bf16* __restrict__ q_out,
    const int* __restrict__ round, const int* __restrict__ req_to_token, long long rt_stride) {
    NEXRT_PDL_TRIGGER();
    constexpr int T = 128, VPT = HD / T, W = T / 32;
    const int cta = blockIdx.x, tid = threadIdx.x;
    const int n = cta < QN ? cta >> 3 : cta - QN;
    const int pos = round[kRBase] + n;
    __shared__ __align__(16) bf16 x_sh[HD], w_sh[HD];
    __shared__ float red[W];
    const bf16* src;
    const bf16* wt;
    bf16* dst;
    if (cta < QN) {
        src = q_raw + n * (NH * HD) + (cta & 7) * HD;
        wt = qn;
        dst = q_out + cta * HD;
    } else {
        const int row = m4_kv_row(req_to_token, rt_stride, round[kRReq], pos);
        bf16* kp = k_buffer + static_cast<size_t>(row) * HD;
        src = kp;
        wt = kn;
        dst = kp;
    }
    const int d0 = tid * VPT;
    float xr[VPT], wr[VPT];
    {
        const int v = *reinterpret_cast<const int*>(wt + d0);
        *reinterpret_cast<int*>(&w_sh[d0]) = v;
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
        wr[0] = f.x;
        wr[1] = f.y;
    }
    NEXRT_PDL_WAIT();
    {
        const int v = *reinterpret_cast<const int*>(src + d0);
        *reinterpret_cast<int*>(&x_sh[d0]) = v;
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
        xr[0] = f.x;
        xr[1] = f.y;
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < VPT; ++e) ss += xr[e] * xr[e];
    ss = butterfly(ss);
    {
        const int warp = tid >> 5, lane = tid & 31;
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        ss = 0.f;
#pragma unroll
        for (int w = 0; w < W; ++w) ss += red[w];
    }
    const float rms = rsqrtf(ss * (1.0f / HD) + kNormEps);
    const float* cosv = cos_tab + static_cast<size_t>(pos) * (kRot / 2);
    const float* sinv = sin_tab + static_cast<size_t>(pos) * (kRot / 2);
#pragma unroll
    for (int e = 0; e < VPT; ++e) {
        const int d = d0 + e;
        const float nd = xr[e] * rms * (1.0f + wr[e]);
        if (d < kRot) {
            const int p = d ^ 32;
            const float np = __bfloat162float(x_sh[p]) * rms * (1.0f + __bfloat162float(w_sh[p]));
            const int ang = d & 31;
            const float c = cosv[ang], s = sinv[ang];
            dst[d] = __float2bfloat16((d < 32) ? (nd * c - np * s) : (nd * c + np * s));
        } else {
            dst[d] = __float2bfloat16(nd);
        }
    }
}

// ---------------------------------------------------------------- attention
constexpr int TILE = 64;
constexpr int kStages = 2;
constexpr int kSplits = 132;
constexpr int kMaxSplits = 256;
constexpr int kMaxKeys = 256 * 1024 + 1024 + kM4;
constexpr int kMaxSplitTiles = ((kMaxKeys + TILE - 1) / TILE + kSplits - 1) / kSplits;
constexpr int kProducers = 128;
constexpr int kRowBytes = HD * 2;
constexpr int kRowsPerWarp = TILE / (kProducers / 32);
constexpr int KVB = TILE * HD;
constexpr int kCombineDT = 16;
constexpr int kCombineJobs = QN * HD / kCombineDT;  // 512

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
__device__ __forceinline__ void wg_wait0() {
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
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
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src, uint32_t src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
                 "r"(src_bytes)
                 : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint64_t* bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(cvta(bar))
                 : "memory");
}
__device__ __forceinline__ void partial_sync_128() {
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
}
__device__ __forceinline__ void grid_bar_sync(uint32_t* counter, int num_blocks) {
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

struct SplitRange {
    int base0, end;
};
__device__ __forceinline__ SplitRange split_range(int S, int split, int ns) {
    const int nt = (S + TILE - 1) / TILE;
    const int t0 = static_cast<int>((static_cast<long long>(nt) * split) / ns);
    const int t1 = static_cast<int>((static_cast<long long>(nt) * (split + 1)) / ns);
    return {t0 * TILE, min(t1 * TILE, S)};
}

// Shared memory (1024-byte aligned): q [32][256] (four 64-column swizzle-128 sub-tiles of
// [32][64]), K [kStages][64][256] and V [kStages][64][256] (four swizzle-128 sub-tiles of 8 KiB
// each, as in the 1-row kernel), P [64 keys][32 columns] in the non-swizzled K-major core-matrix
// layout of the PV B operand: element (k, n) at (k >> 3) * 256 + n * 8 + (k & 7).
__device__ __forceinline__ void gather_tile(const bf16* k_buffer, const bf16* v_buffer, char* smem,
                                            uint64_t* full, const int* rows, int warp, int lane,
                                            int t) {
    const int stage = t % kStages;
    const uint32_t kst = cvta(smem) + (QN * HD + stage * KVB) * 2;
    const uint32_t vst = kst + kStages * KVB * 2;
    const char* kbase = reinterpret_cast<const char*>(k_buffer) + lane * 16;
    const char* vbase = reinterpret_cast<const char*>(v_buffer) + lane * 16;
    const uint32_t sub = (lane >> 3) * 8192;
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

#define M4_WGMMA_N32(acc, da, db, tnsp_a)                                                        \
    asm volatile(                                                                                \
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "                                 \
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, 1,1,1," #tnsp_a ",0;\n" \
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]),     \
          "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]),  \
          "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15])                             \
        : "l"(da), "l"(db))

// Accumulator element i of a thread (m64n32): row 16 warp + gid + 8 ((i >> 1) & 1), column
// 8 (i >> 2) + 2 tg + (i & 1).
__device__ __forceinline__ void m4_attn_consumer(const CUtensorMap& Qmap, float* __restrict__ ws_m,
                                                 float* __restrict__ ws_l, bf16* __restrict__ ws_acc,
                                                 const SplitRange& range, int L, float scaling,
                                                 char* smem, uint64_t& bq, uint64_t* full,
                                                 uint64_t* empty) {
    const int split = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const int warp = tid >> 5, gid = lane >> 2, tg = lane & 3;
    const float scale2 = scaling * 1.4426950408889634f;
    const int base0 = range.base0;
    const int kv_per = max(range.end - base0, 0);
    const int ntiles = (kv_per + TILE - 1) / TILE;
    if (kv_per == 0) {  // the flash-combine identity
        if (tid < QN) {
            ws_m[split * QN + tid] = -1.0e30f;
            ws_l[split * QN + tid] = 0.0f;
        }
        for (int i = tid; i < QN * HD; i += 128)
            ws_acc[static_cast<size_t>(split) * QN * HD + i] = __float2bfloat16(0.0f);
        return;
    }
    bf16* Qsh = reinterpret_cast<bf16*>(smem);
    bf16* Ksh = Qsh + QN * HD;
    bf16* Vsh = Ksh + kStages * KVB;
    bf16* Psh = Vsh + kStages * KVB;
    __shared__ float max_part[4][QN], sum_part[4][QN];

    if (tid == 0) {
        mbar_expect(&bq, QN * HD * static_cast<int>(sizeof(bf16)));
#pragma unroll
        for (int j = 0; j < 4; ++j) tma_load(&Qmap, &bq, Qsh + j * QN * 64, j * 64, 0);
    }
    mbar_wait(&bq, 0);

    float out[4][16];
#pragma unroll
    for (int i8 = 0; i8 < 4; ++i8)
#pragma unroll
        for (int i = 0; i < 16; ++i) out[i8][i] = 0.0f;
    float m_i[8], l_i[8];  // per column 8 c + 2 tg + b at index 2 c + b
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_i[i] = -1.0e30f;
        l_i[i] = 0.0f;
    }

    for (int tile = 0; tile < ntiles; ++tile) {
        const int stage = tile % kStages;
        mbar_wait(&full[stage], (tile / kStages) & 1);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        bf16* Kb = Ksh + stage * KVB;
        bf16* Vb = Vsh + stage * KVB;

        float score[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) score[i] = 0.0f;
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        const uint64_t kd = make_desc(Kb, 1, 64, 1);
        const uint64_t qd = make_desc(Qsh, 1, 64, 1);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint64_t ko = (((k >> 2) * 8192 + (k & 3) * 32) >> 4);
            const uint64_t qo = (((k >> 2) * (QN * 128) + (k & 3) * 32) >> 4);
            M4_WGMMA_N32(score, kd + ko, qd + qo, 0);
        }
        wg_commit();
        wg_wait0();

        // Causal mask: column n (position n >> 3) sees keys < L + 1 + (n >> 3); and keys < end.
        const int key0 = base0 + tile * TILE + warp * 16 + gid, key1 = key0 + 8;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int col = 8 * (i >> 2) + 2 * tg + (i & 1);
            const int lim = min(range.end, L + 1 + (col >> 3));
            const int key = (i & 2) ? key1 : key0;
            if (key >= lim) score[i] = -1.0e30f;
        }
        float lm[8];
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                float v = fmaxf(score[4 * c + b], score[4 * c + 2 + b]);
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
                lm[2 * c + b] = v;
            }
        if (gid == 0) {
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int b = 0; b < 2; ++b) max_part[warp][8 * c + 2 * tg + b] = lm[2 * c + b];
        }
        partial_sync_128();
        float mn[8], cs[8];
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int col = 8 * c + 2 * tg + b;
                float tm = -1.0e30f;
#pragma unroll
                for (int w = 0; w < 4; ++w) tm = fmaxf(tm, max_part[w][col]);
                const int j = 2 * c + b;
                mn[j] = fmaxf(m_i[j], tm);
                cs[j] = exp2f((m_i[j] - mn[j]) * scale2);
            }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int j = 2 * (i >> 2) + (i & 1);
            score[i] = score[i] <= -1.0e29f ? 0.0f : exp2f((score[i] - mn[j]) * scale2);
        }
        float sp[8];
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                float v = score[4 * c + b] + score[4 * c + 2 + b];
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                sp[2 * c + b] = v;
            }
        if (gid == 0) {
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int b = 0; b < 2; ++b) sum_part[warp][8 * c + 2 * tg + b] = sp[2 * c + b];
        }
        partial_sync_128();
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int col = 8 * c + 2 * tg + b, j = 2 * c + b;
                float ts = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) ts += sum_part[w][col];
                l_i[j] = l_i[j] * cs[j] + ts;
                m_i[j] = mn[j];
            }
        const int k0 = warp * 16 + gid, k1 = k0 + 8;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int col = 8 * (i >> 2) + 2 * tg + (i & 1);
            const int k = (i & 2) ? k1 : k0;
            Psh[(k >> 3) * (QN * 8) + col * 8 + (k & 7)] = static_cast<bf16>(score[i]);
        }
#pragma unroll
        for (int i8 = 0; i8 < 4; ++i8)
#pragma unroll
            for (int i = 0; i < 16; ++i) out[i8][i] *= cs[2 * (i >> 2) + (i & 1)];
        partial_sync_128();

        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        const uint64_t vd = make_desc(Vb, 256, 64, 1);
        const uint64_t pd = make_desc(Psh, QN * 8 * 2 / 16, 8, 0);
#pragma unroll
        for (int i8 = 0; i8 < 4; ++i8) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const uint64_t vo = ((i8 * 8192 + kk * 2048) >> 4);
                const uint64_t po = ((kk * 2) * (QN * 8) * 2) >> 4;
                M4_WGMMA_N32(out[i8], vd + vo, pd + po, 1);
            }
        }
        wg_commit();
        wg_wait0();
        partial_sync_128();
        if (tid == 0) mbar_arrive(&empty[stage]);
    }

    float inv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) inv[j] = l_i[j] > 0.0f ? 1.0f / l_i[j] : 0.0f;
    if (gid == 0) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int col = 8 * c + 2 * tg + b;
                ws_m[split * QN + col] = m_i[2 * c + b];
                ws_l[split * QN + col] = l_i[2 * c + b];
            }
    }
#pragma unroll
    for (int i8 = 0; i8 < 4; ++i8) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int col = 8 * (i >> 2) + 2 * tg + (i & 1);
            const int d = i8 * 64 + warp * 16 + gid + 8 * ((i >> 1) & 1);
            ws_acc[(static_cast<size_t>(split) * QN + col) * HD + d] =
                static_cast<bf16>(out[i8][i] * inv[2 * (i >> 2) + (i & 1)]);
        }
    }
}

// Combine job j: column j >> 4 (query row), dims [16 (j & 15), + 16) -- the 1-row combine per job.
__device__ __forceinline__ void m4_combine_job(int job, const float* __restrict__ ws_m,
                                               const float* __restrict__ ws_l,
                                               const bf16* __restrict__ ws_acc,
                                               bf16* __restrict__ out, int ns, float scaling) {
    constexpr int DT = kCombineDT, BLK = 256;
    const int col = job >> 4, d0 = (job & 15) * DT, tid = threadIdx.x;
    const float scale2 = scaling * 1.4426950408889634f;
    __shared__ __align__(16) bf16 acc_s[kMaxSplits * DT];
    __shared__ float m_s[kMaxSplits], l_s[kMaxSplits];
    __shared__ float warp_max[BLK / 32];
    __shared__ float red[BLK], den_red[BLK];
    __syncthreads();  // the previous job's reads of the shared arrays are complete
    uint4 v[2];
    float m = -1.0e30f, l = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int jb = tid + i * BLK;  // (split, half)
        v[i] = jb < 2 * ns ? *reinterpret_cast<const uint4*>(
                                 ws_acc + (static_cast<size_t>(jb >> 1) * QN + col) * HD + d0 +
                                 (jb & 1) * 8)
                           : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < ns) {
        m = ws_m[tid * QN + col];
        l = ws_l[tid * QN + col];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int jb = tid + i * BLK;
        if (jb < 2 * ns) *reinterpret_cast<uint4*>(acc_s + jb * 8) = v[i];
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
        float nm = 0.0f, z = 0.0f;
#pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            nm += red[g * DT + tid];
            z += den_red[g * DT + tid];
        }
        out[col * HD + d0 + tid] = static_cast<bf16>(nm / (z + 1.0e-20f));
    }
}

__global__ __launch_bounds__(256) void SglM4AttnKernel(
    const __grid_constant__ CUtensorMap Qmap, const bf16* k_buffer, const bf16* v_buffer,
    const int* __restrict__ round, const int* __restrict__ req_to_token, long long rt_stride,
    float* __restrict__ ws_m, float* __restrict__ ws_l, bf16* __restrict__ ws_acc,
    bf16* __restrict__ out, int ns, float scaling, uint32_t* barrier_counter) {
    const int L = round[kRBase];
    const int req = round[kRReq];
    const int S = L + kM4;  // keys 0 .. L + 3
    extern __shared__ __align__(1024) char smem[];
    __shared__ __align__(8) uint64_t bq, full[kStages], empty[kStages];
    const SplitRange range = split_range(S, blockIdx.x, ns);
    if (threadIdx.x == 0) {
        mbar_init(&bq, 1);
#pragma unroll
        for (int t = 0; t < kStages; ++t) {
            mbar_init(&full[t], kProducers);
            mbar_init(&empty[t], 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&Qmap)));
    }
    __syncthreads();
    const int ntiles = min((max(range.end - range.base0, 0) + TILE - 1) / TILE, kMaxSplitTiles);
    __shared__ int rows_s[kMaxSplitTiles * TILE];
    if (threadIdx.x >= 128) {  // producers
        const int p = threadIdx.x - 128;
        const int* rt = req_to_token + static_cast<long long>(req) * rt_stride;
        for (int i = p; i < ntiles * TILE; i += kProducers) {
            const int key = range.base0 + i;
            rows_s[i] = key < range.end ? rt[key] : -1;
        }
        asm volatile("bar.sync 2, 128;\n" ::: "memory");
        const int pw = p >> 5, pl = p & 31;
        int t = 0;
        // History: tiles wholly below the round's first key L (not written by this layer).
        for (; t < min(kStages, ntiles); ++t) {
            if (range.base0 + t * TILE + TILE > L) break;
            gather_tile(k_buffer, v_buffer, smem, full, rows_s, pw, pl, t);
        }
        NEXRT_PDL_WAIT();
        NEXRT_PDL_TRIGGER();
        for (; t < ntiles; ++t) {
            if (t >= kStages) mbar_wait(&empty[t % kStages], ((t / kStages) - 1) & 1);
            gather_tile(k_buffer, v_buffer, smem, full, rows_s, pw, pl, t);
        }
    } else {
        NEXRT_PDL_WAIT();
        NEXRT_PDL_TRIGGER();
        m4_attn_consumer(Qmap, ws_m, ws_l, ws_acc, range, L, scaling, smem, bq, full, empty);
    }
    __syncthreads();
    grid_bar_sync(barrier_counter, ns);
    for (int job = blockIdx.x; job < kCombineJobs; job += ns)
        m4_combine_job(job, ws_m, ws_l, ws_acc, out, ns, scaling);
}

static CUtensorMap encode_q_map(void* ptr) {
    CUtensorMap map{};
    uint64_t dims[2] = {static_cast<uint64_t>(HD), static_cast<uint64_t>(QN)};
    uint64_t strides[1] = {static_cast<uint64_t>(HD) * sizeof(bf16)};
    uint32_t box[2] = {64u, static_cast<uint32_t>(QN)};
    uint32_t elem[2] = {1, 1};
    cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, elem,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return map;
}

constexpr int kAttnSmem =
    (QN * HD + 2 * kStages * TILE * HD + TILE * QN) * static_cast<int>(sizeof(bf16)) + 1024;

// ---------------------------------------------------------------- output projection
struct M4SigmoidGateStaging {
    struct Args {
        const bf16* ctx;   // [4][2048] attention outputs (query row 8 n + h at n * 2048 + 256 h)
        const bf16* gate;  // [4][2048]
    };
    static __device__ __forceinline__ void stage(const Args& a, bf16* xs) {
        const int t = threadIdx.x;
#pragma unroll
        for (int n = 0; n < kM4; ++n) {
            const uint4 c8 = *reinterpret_cast<const uint4*>(a.ctx + n * kM4OLocal + t * 8);
            const uint4 g8 = *reinterpret_cast<const uint4*>(a.gate + n * kM4OLocal + t * 8);
            const __nv_bfloat162* c = reinterpret_cast<const __nv_bfloat162*>(&c8);
            const __nv_bfloat162* g = reinterpret_cast<const __nv_bfloat162*>(&g8);
            __align__(16) bf16 xe[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 cv = __bfloat1622float2(c[i]);
                const float2 gv = __bfloat1622float2(g[i]);
                xe[2 * i] = __float2bfloat16(
                    cv.x * m4o_round_bf16(1.0f / (1.0f + __expf(-gv.x))));
                xe[2 * i + 1] = __float2bfloat16(
                    cv.y * m4o_round_bf16(1.0f / (1.0f + __expf(-gv.y))));
            }
            *reinterpret_cast<uint4*>(xs + n * kM4OLocal + t * 8) =
                *reinterpret_cast<const uint4*>(xe);
        }
    }
};

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

extern "C" {

// x bf16 [4][2048]; norm_w bf16 [2048]; W bf16 [4608, 2048]; q_out / gate_out bf16 [4][2048];
// k_buffer / v_buffer bf16 [rows, 256]; round int32[64]; req_to_token int32 [reqs, rt_stride].
int Qwen35A3bSglM4AttnQkvLaunch(const void* x, const void* norm_w, const void* W, void* q_out,
                                void* gate_out, void* k_buffer, void* v_buffer, const void* round,
                                const void* req_to_token, long long rt_stride, float eps, int pdl,
                                void* stream) {
    const SglM4AttnQkv::Args a{static_cast<const bf16*>(x),     static_cast<const bf16*>(norm_w),
                               static_cast<const bf16*>(W),     static_cast<bf16*>(q_out),
                               static_cast<bf16*>(gate_out),    static_cast<bf16*>(k_buffer),
                               static_cast<bf16*>(v_buffer),    static_cast<const int*>(round),
                               static_cast<const int*>(req_to_token), rt_stride,
                               eps};
    return static_cast<int>(sgl_m4_gemv_launch<SglM4AttnQkv>(a, pdl, stream));
}

// q_raw bf16 [4][2048]; k_buffer bf16 [rows, 256]; qn / kn bf16 [256]; cos / sin fp32
// [positions, 32]; q_out bf16 [32][256] (row 8 n + h).
int Qwen35A3bSglM4NormRopeLaunch(const void* q_raw, void* k_buffer, const void* qn, const void* kn,
                                 const void* cos_tab, const void* sin_tab, void* q_out,
                                 const void* round, const void* req_to_token, long long rt_stride,
                                 int pdl, void* stream) {
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(QN + kM4), dim3(128), 0, static_cast<cudaStream_t>(stream),
        SglM4NormRopeKernel, static_cast<const bf16*>(q_raw), static_cast<bf16*>(k_buffer),
        static_cast<const bf16*>(qn), static_cast<const bf16*>(kn),
        static_cast<const float*>(cos_tab), static_cast<const float*>(sin_tab),
        static_cast<bf16*>(q_out), static_cast<const int*>(round),
        static_cast<const int*>(req_to_token), rt_stride));
}

int Qwen35A3bSglM4AttnSplits() { return kSplits; }

// Q bf16 [32][256]; K / V bf16 [rows, 256]; wm / wl fp32 [132 * 32]; wa bf16 [132 * 32 * 256];
// ctx bf16 [32][256] (= [4][2048]); barrier_counter uint32 [1] (zeroed once, never reset).
int Qwen35A3bSglM4AttnLaunch(const void* Q, const void* K, const void* V, const void* round,
                             const void* req_to_token, long long rt_stride, void* wm, void* wl,
                             void* wa, void* ctx, void* barrier_counter, int pdl, void* stream) {
    static bool initialized = false;
    static int capacity = 0;
    if (!initialized) {
        cudaError_t e = cudaFuncSetAttribute(SglM4AttnKernel,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSmem);
        if (e != cudaSuccess) return static_cast<int>(e);
        int active = 0, sms = 0, device = 0;
        cudaGetDevice(&device);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, SglM4AttnKernel, 256, kAttnSmem);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        capacity = active * sms;
        initialized = true;
    }
    if (kSplits > capacity) return static_cast<int>(cudaErrorInvalidConfiguration);
    CUtensorMap Qmap = encode_q_map(const_cast<void*>(Q));
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(kSplits);
    config.blockDim = dim3(256);
    config.dynamicSmemBytes = kAttnSmem;
    config.stream = static_cast<cudaStream_t>(stream);
    cudaLaunchAttribute attributes[2];
    attributes[0].id = cudaLaunchAttributeCooperative;
    attributes[0].val.cooperative = 1;
    attributes[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[1].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attributes;
    config.numAttrs = pdl ? 2 : 1;
    return static_cast<int>(cudaLaunchKernelEx(
        &config, SglM4AttnKernel, Qmap, static_cast<const bf16*>(K), static_cast<const bf16*>(V),
        static_cast<const int*>(round), static_cast<const int*>(req_to_token), rt_stride,
        static_cast<float*>(wm), static_cast<float*>(wl), static_cast<bf16*>(wa),
        static_cast<bf16*>(ctx), kSplits, 0.0625f, static_cast<uint32_t*>(barrier_counter)));
}

// ctx / gate bf16 [4][2048]; W bf16 [2048, 2048] (o_proj); see the GDN o_proj for the wire.
int Qwen35A3bSglM4AttnOProjLaunch(const void* ctx, const void* gate, const void* W,
                                  const void* ll_inbox, int* status, unsigned* it_ctr, int rank,
                                  int num_ranks, void* x_resid, int pdl, void* stream) {
    const M4SigmoidGateStaging::Args a{static_cast<const bf16*>(ctx),
                                       static_cast<const bf16*>(gate)};
    return static_cast<int>(sgl_m4_oproj_launch<M4SigmoidGateStaging>(
        a, W, ll_inbox, status, it_ctr, rank, num_ranks, x_resid, pdl, stream));
}

}  // extern "C"
