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

// Full attention of the M-row step (M = 2..4) on SGLang's tensors: rows n < M are M different
// requests (step records rec[n], common/sgl_bm.cuh), one query token each, each over its own KV.
//
//   SglBmAttnQkvRing  SGLang's qkv_proj shard [4608, 2048] (8 heads x [256 q | 256 gate], k, v) of
//                   the M requests' input-normed rows on the M-row ring
//                   (common/sgl_bm_ring_gemv.cuh: the weights streamed once): q / gate rows of the
//                   requests to scratch, request n's k / v to its KV row req_to_token[req_n, pos_n]
//                   (loaded in the PDL prologue). Per request bitwise the 1-row QKV (sgl_qkv).
//   SglBmNormRope   q / k RMSNorm + partial RoPE (angle pos_n + the record's RoPE shift), the 1-row
//                   kernel's arithmetic per row: 8 M query rows (row n, head h -> 8 n + h) and the
//                   M new keys in place in the pool.
//   SglBmAttn       packed split attention: the 64-key tiles of ALL M requests, (S0 + .. + S_M-1)
//                   keys in all, shared out over the 132 split CTAs in proportion to each request's
//                   tiles (every split holds whole tiles of one request), so a 2K request next to a
//                   256K one costs (2K + 256K) keys of bytes on the whole GPU, not 256K on a part
//                   of it. Each split is the 1-row gather attention (sgl_attn_gather: producers
//                   gather KV rows by cp.async, the consumer runs WGMMA m64n8k16 over 64 keys x the
//                   request's 8 heads); then a grid barrier and the flash combine of each request
//                   over its own splits, written to ctx row n.
// The output projection: sgl_bN_attn_o_proj (the 1-row o_proj with M rows).
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bm
#endif

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <utility>

#include "../common/sgl_bm.cuh"
#include "../common/sgl_bm_ring_gemv.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
using bf16 = __nv_bfloat16;
constexpr int HD = 256;  // head dim
constexpr int NH = 8;    // query heads of the rank (one KV head)
constexpr int TNH = 8;
template <int M>
constexpr int QN = M * NH;                  // 8 M query rows
constexpr int kQRows = NH * HD * 2;         // 4096 q | gate rows
constexpr int kAttnRows = kQRows + 2 * HD;  // 4608
constexpr int kRowStride = 2048;            // q / gate / ctx row stride ([4][2048])

__device__ __forceinline__ int bm_kv_row(const int* req_to_token, long long rt_stride, int req,
                                         int p) {
    return req_to_token[static_cast<long long>(req) * rt_stride + p];
}

// ---------------------------------------------------------------- QKV projection
template <int M>
struct SglBmAttnQkvRing {
    static constexpr int kRows = kAttnRows;  // 4608
    struct Args {
        const bf16* x;  // [4][2048] (the immediate predecessor's output)
        const bf16* norm_w;
        float eps;
        const bf16* W;   // [4608, 2048]
        bf16* q_out;     // [4][2048] (head h at 256 h; rows 0..M-1 written)
        bf16* gate_out;  // [4][2048]
        bf16* k_buffer;  // [rows, 256]
        bf16* v_buffer;
        const int* rec;
        const int* req_to_token;
        long long rt_stride;
    };
    __device__ static const bf16* row(const Args& a, int r) {
        return a.W + static_cast<size_t>(r) * 2048;
    }
    struct Lane {
        int kv[M] = {};  // KV rows of the requests' positions
        bool write[M];   // false once a record is done
        __device__ Lane(const Args& a, int r, bool live)
            : Lane(a, r, live, std::make_integer_sequence<int, M>{}) {}
        template <int... N>
        __device__ Lane(const Args& a, int r, bool live, std::integer_sequence<int, N...>)
            : write{(static_cast<void>(N), true)...} {
            if (live && r >= kQRows) {
#pragma unroll
                for (int n = 0; n < M; ++n) {
                    const int* rec = a.rec + n * kStepWords;
                    write[n] = rec[kStepDone] == 0;
                    kv[n] = bm_kv_row(a.req_to_token, a.rt_stride, rec[kStepReq], rec[kStepPos]);
                }
            }
        }
        __device__ unsigned dep() const { return dep_of(std::make_integer_sequence<int, M>{}); }
        template <int... N>
        __device__ unsigned dep_of(std::integer_sequence<int, N...>) const {
            return static_cast<unsigned>((... ^ kv[N]));
        }
    };
    __device__ static void finish(const Args& a, int r, const float (&y)[M], const Lane& l) {
        if (r < kQRows) {
            const int head = r >> 9, w = r & 511;
            bf16* dst = w < HD ? a.q_out + head * HD + w : a.gate_out + head * HD + (w - HD);
#pragma unroll
            for (int n = 0; n < M; ++n) dst[n * kRowStride] = __float2bfloat16(y[n]);
        } else {
            const bool is_k = r < kQRows + HD;
            bf16* pool = is_k ? a.k_buffer : a.v_buffer;
            const int d = r - kQRows - (is_k ? 0 : HD);
#pragma unroll
            for (int n = 0; n < M; ++n) {
                if (l.write[n])
                    pool[static_cast<size_t>(l.kv[n]) * HD + d] = __float2bfloat16(y[n]);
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

// grid 9 M: CTA c < 8 M = query row c (request c >> 3, head c & 7), CTA 8 M + n = the key of request
// n; 128 threads x 2 values (the 1-row kernel's T = 128 shape and arithmetic).
template <int M>
__global__ __launch_bounds__(128) void SglBmNormRopeKernel(
    const bf16* q_raw, bf16* k_buffer, const bf16* __restrict__ qn, const bf16* __restrict__ kn,
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab, bf16* __restrict__ q_out,
    const int* __restrict__ rec, const int* __restrict__ req_to_token, long long rt_stride) {
    // Trigger before the wait (as the 1-row kernel): the attention after this kernel gathers
    // history keys while the qkv projection still runs.
    NEXRT_PDL_TRIGGER();
    constexpr int T = 128, VPT = HD / T, W = T / 32;
    const int cta = blockIdx.x, tid = threadIdx.x;
    const int n = cta < QN<M> ? cta >> 3 : cta - QN<M>;
    const int* r = rec + n * kStepWords;
    const int pos = r[kStepPos];
    const int rope_pos = pos + r[kStepRopeShift];
    if (cta >= QN<M> && r[kStepDone]) return;  // leave the KV row alone
    __shared__ __align__(16) bf16 x_sh[HD], w_sh[HD];
    __shared__ float red[W];
    const bf16* src;
    const bf16* wt;
    bf16* dst;
    if (cta < QN<M>) {
        src = q_raw + n * kRowStride + (cta & 7) * HD;
        wt = qn;
        dst = q_out + cta * HD;
    } else {
        const int row = bm_kv_row(req_to_token, rt_stride, r[kStepReq], pos);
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
    const float* cosv = cos_tab + static_cast<size_t>(rope_pos) * (kRot / 2);
    const float* sinv = sin_tab + static_cast<size_t>(rope_pos) * (kRot / 2);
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

// ---------------------------------------------------------------- packed split attention
constexpr int TILE = 64;
constexpr int kGatherStages = 2;
constexpr int kSplits = 132;  // one split CTA per SM
constexpr int kMaxSplits = 256;
constexpr int kCombineDT = 16;
template <int M>
constexpr int kCombineJobs = QN<M> * HD / kCombineDT;  // 128 M: (request, head, 16 dims)
// Whole tiles per split: 32 M. Each request gets at least ceil(T_n / 32 M) splits, so its splits
// never hold more than 32 M tiles; with M 257K contexts (4113 tiles each) that is 4 x 33 = 132 <=
// 132 splits at M = 4 (3 x 43 = 129, 2 x 65 = 130).
template <int M>
constexpr int kMaxSplitTiles = 32 * M;
constexpr int kMaxKeys = 256 * 1024 + 1024;
constexpr int kProducers = 128;
constexpr int kRowBytes = HD * 2;
constexpr int kRowsPerWarp = TILE / (kProducers / 32);
constexpr int KVB = TILE * HD;
template <int M>
constexpr bool kFitsSplits =
    M * (((kMaxKeys + TILE - 1) / TILE + kMaxSplitTiles<M> - 1) / kMaxSplitTiles<M>) <= kSplits;
static_assert(kFitsSplits<2> && kFitsSplits<3> && kFitsSplits<4>,
              "the M longest contexts must fit the split budget");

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

// The M requests' split counts: request n's splits end at the rounded proportional share of the
// tiles up to it, each request gets at least ceil(T_n / kMaxSplitTiles) splits (so the later ones
// keep theirs), request M - 1 the rest.
template <int M>
struct BmSplits {
    int ns[M];
};
template <int M>
__device__ __forceinline__ BmSplits<M> bm_splits(const int (&nt)[M], int ns) {
    constexpr int kTiles = kMaxSplitTiles<M>;
    int lo[M];
#pragma unroll
    for (int n = 0; n < M; ++n) lo[n] = max(1, (nt[n] + kTiles - 1) / kTiles);
    long long T = nt[0];
    int rest = lo[0];
#pragma unroll
    for (int n = 1; n < M; ++n) {
        T += nt[n];
        rest += lo[n];
    }
    BmSplits<M> r;
    int begin = 0, tiles = 0;
#pragma unroll
    for (int n = 0; n < M - 1; ++n) {
        tiles += nt[n];
        rest -= lo[n];  // the minimum of the requests after n
        const int end = static_cast<int>((2ll * ns * tiles + T) / (2ll * T));
        r.ns[n] = min(max(end - begin, lo[n]), ns - begin - rest);
        begin += r.ns[n];
    }
    r.ns[M - 1] = ns - begin;
    return r;
}

// The split's keys [base0, end) of its request: whole tiles, the request's tiles shared out evenly
// over its splits.
struct SplitRange {
    int base0, end;
};
__device__ __forceinline__ SplitRange split_range(int S, int split, int ns) {
    const int nt = (S + TILE - 1) / TILE;
    const int t0 = static_cast<int>((static_cast<long long>(nt) * split) / ns);
    const int t1 = static_cast<int>((static_cast<long long>(nt) * (split + 1)) / ns);
    return {t0 * TILE, min(t1 * TILE, S)};
}

// Gather tile `t` of the split (K and V) and arrive on the stage's full barrier (the 1-row kernel's
// gather: producer warp w copies rows 16 w .. 16 w + 15, one 512-byte row per instruction).
__device__ __forceinline__ void gather_tile(const bf16* k_buffer, const bf16* v_buffer, char* smem,
                                            uint64_t* full, const int* rows, int warp, int lane,
                                            int t) {
    const int stage = t % kGatherStages;
    const uint32_t kst = cvta(smem) + (TNH * HD + stage * KVB) * 2;
    const uint32_t vst = kst + kGatherStages * KVB * 2;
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

// The 1-row consumer (sgl_attn_gather), with the split's request: q rows 8 n .. 8 n + 7, partials
// at the global split index.
__device__ __forceinline__ void bm_partial_consumer(
    const CUtensorMap& Qmap, int n, int split, float* __restrict__ ws_m, float* __restrict__ ws_l,
    bf16* __restrict__ ws_acc, const SplitRange& range, float scaling, char* smem, uint64_t& bq,
    uint64_t* full, uint64_t* empty) {
    const int tid = threadIdx.x, lane = tid & 31;
    const int warp = tid >> 5, gid = lane >> 2, tg = lane & 3;
    const float scale2 = scaling * 1.4426950408889634f;
    const int kv_per = max(range.end - range.base0, 0);
    const int ntiles = (kv_per + TILE - 1) / TILE;

    if (kv_per == 0) {  // an empty split publishes the flash-combine identity
        if (tid < NH) {
            ws_m[split * NH + tid] = -1.0e30f;
            ws_l[split * NH + tid] = 0.0f;
        }
        for (int i = tid; i < NH * HD; i += 128)
            ws_acc[(static_cast<size_t>(split) * NH * HD) + i] = __float2bfloat16(0.0f);
        return;
    }

    bf16* Qsh = reinterpret_cast<bf16*>(smem);  // [TNH][HD], swizzle128
    bf16* Ksh = Qsh + TNH * HD;
    bf16* Vsh = Ksh + kGatherStages * KVB;
    bf16* Psh = Vsh + kGatherStages * KVB;  // [TILE][TNH]
    __shared__ float max_part[4][TNH], sum_part[4][TNH];

    if (tid == 0) {  // q: the norm/RoPE output (the predecessor)
        mbar_expect(&bq, TNH * HD * static_cast<int>(sizeof(bf16)));
#pragma unroll
        for (int j = 0; j < 4; ++j) tma_load(&Qmap, &bq, Qsh + j * TNH * 64, j * 64, n * NH);
    }
    mbar_wait(&bq, 0);

    float out_frag[16];
#pragma unroll
    for (float& x : out_frag) x = 0.0f;
    float m_i[2] = {-1.0e30f, -1.0e30f};
    float l_i[2] = {0.0f, 0.0f};

    for (int tile = 0; tile < ntiles; ++tile) {
        const int stage = tile % kGatherStages;
        mbar_wait(&full[stage], (tile / kGatherStages) & 1);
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
        wg_wait0();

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
        wg_wait0();
        partial_sync_128();
        if (tid == 0) mbar_arrive(&empty[stage]);
    }

    const int h0 = tg * 2, h1 = h0 + 1;
    const float inv_l0 = 1.0f / l_i[0], inv_l1 = 1.0f / l_i[1];
#pragma unroll
    for (int i = 0; i < 16; ++i) out_frag[i] *= (i & 1) ? inv_l1 : inv_l0;
    if (gid == 0) {
        ws_m[split * NH + h0] = m_i[0];
        ws_l[split * NH + h0] = l_i[0];
        ws_m[split * NH + h1] = m_i[1];
        ws_l[split * NH + h1] = l_i[1];
    }
#pragma unroll
    for (int i8 = 0; i8 < 4; ++i8) {
        const int d0 = i8 * 64 + warp * 16 + gid, d1 = d0 + 8;
        ws_acc[(static_cast<size_t>(split) * NH + h0) * HD + d0] =
            static_cast<bf16>(out_frag[i8 * 4]);
        ws_acc[(static_cast<size_t>(split) * NH + h0) * HD + d1] =
            static_cast<bf16>(out_frag[i8 * 4 + 2]);
        ws_acc[(static_cast<size_t>(split) * NH + h1) * HD + d0] =
            static_cast<bf16>(out_frag[i8 * 4 + 1]);
        ws_acc[(static_cast<size_t>(split) * NH + h1) * HD + d1] =
            static_cast<bf16>(out_frag[i8 * 4 + 3]);
    }
}

// Combine job (request n, head h, dims d0 .. d0 + 15) over the request's splits [sb, sb + ns), the
// 1-row combine's arithmetic.
template <int M>
__device__ __forceinline__ void bm_combine_job(int job, const BmSplits<M>& sp,
                                               const float* __restrict__ ws_m,
                                               const float* __restrict__ ws_l,
                                               const bf16* __restrict__ ws_acc,
                                               bf16* __restrict__ out, float scaling) {
    constexpr int DT = kCombineDT, BLK = 256;
    const int n = job >> 7, h = (job >> 4) & 7, d0 = (job & 15) * DT, tid = threadIdx.x;
    int sb = 0;
#pragma unroll
    for (int i = 0; i < M - 1; ++i) sb += i < n ? sp.ns[i] : 0;
    int ns = sp.ns[0];  // sp.ns[n] by selects: no dynamically indexed array
#pragma unroll
    for (int i = 1; i < M; ++i) ns = n == i ? sp.ns[i] : ns;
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
                                 ws_acc + (static_cast<size_t>(sb + (jb >> 1)) * NH + h) * HD + d0 +
                                 (jb & 1) * 8)
                           : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < ns) {
        m = ws_m[(sb + tid) * NH + h];
        l = ws_l[(sb + tid) * NH + h];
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
        out[n * kRowStride + h * HD + d0 + tid] = static_cast<bf16>(nm / (z + 1.0e-20f));
    }
}

template <int M>
__global__ __launch_bounds__(256) void SglBmAttnKernel(
    const __grid_constant__ CUtensorMap Qmap, const bf16* k_buffer, const bf16* v_buffer,
    const int* __restrict__ rec, const int* __restrict__ req_to_token, long long rt_stride,
    float* __restrict__ ws_m, float* __restrict__ ws_l, bf16* __restrict__ ws_acc,
    bf16* __restrict__ out, int ns, float scaling, uint32_t* barrier_counter,
    int* __restrict__ status) {
    // PDL prologue: the records (written before the graph) and req_to_token (SGLang's, before the
    // step) besides history K/V rows; q and the M newest K/V rows are the predecessors' output.
    int nt[M];
#pragma unroll
    for (int m = 0; m < M; ++m) nt[m] = (rec[m * kStepWords + kStepPos] + 1 + TILE - 1) / TILE;
    const BmSplits<M> sp = bm_splits<M>(nt, ns);
    const int b = static_cast<int>(blockIdx.x);
    int n = 0, sb = 0, nsn = sp.ns[0];  // the split's request, its first split, its split count
#pragma unroll
    for (int i = 0; i < M - 1; ++i) {
        if (n == i && b >= sb + sp.ns[i]) {
            sb += sp.ns[i];
            n = i + 1;
            nsn = sp.ns[i + 1];
        }
    }
    const int local = b - sb;
    const int pos = rec[n * kStepWords + kStepPos];
    const int req = rec[n * kStepWords + kStepReq];
    const SplitRange range = split_range(pos + 1, local, nsn);

    extern __shared__ __align__(1024) char smem[];
    __shared__ __align__(8) uint64_t bq, full[kGatherStages], empty[kGatherStages];
    if (threadIdx.x == 0) {
        mbar_init(&bq, 1);
#pragma unroll
        for (int t = 0; t < kGatherStages; ++t) {
            mbar_init(&full[t], kProducers);
            mbar_init(&empty[t], 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(&Qmap)));
    }
    __syncthreads();

    const int want = (max(range.end - range.base0, 0) + TILE - 1) / TILE;
    const int ntiles = min(want, kMaxSplitTiles<M>);
    if (want > kMaxSplitTiles<M> && threadIdx.x == 0) atomicCAS(status, 0, 1);  // never: see above
    __shared__ int rows_s[kMaxSplitTiles<M> * TILE];
    if (threadIdx.x >= 128) {  // producer warpgroup
        const int p = threadIdx.x - 128;
        const int* rt = req_to_token + static_cast<long long>(req) * rt_stride;
        for (int i = p; i < ntiles * TILE; i += kProducers) {
            const int key = range.base0 + i;
            rows_s[i] = key < range.end ? rt[key] : -1;
        }
        asm volatile("bar.sync 2, 128;\n" ::: "memory");
        const int pw = p >> 5, pl = p & 31;
        int t = 0;
        // History: tiles wholly below the request's newest key (pos).
        for (; t < min(kGatherStages, ntiles); ++t) {
            if (range.base0 + t * TILE + TILE > pos) break;
            gather_tile(k_buffer, v_buffer, smem, full, rows_s, pw, pl, t);
        }
        NEXRT_PDL_WAIT();
        NEXRT_PDL_TRIGGER();
        for (; t < ntiles; ++t) {
            if (t >= kGatherStages)
                mbar_wait(&empty[t % kGatherStages], ((t / kGatherStages) - 1) & 1);
            gather_tile(k_buffer, v_buffer, smem, full, rows_s, pw, pl, t);
        }
    } else {
        NEXRT_PDL_WAIT();
        NEXRT_PDL_TRIGGER();
        const SplitRange r = {range.base0,
                              range.base0 + min(range.end - range.base0, ntiles * TILE)};
        bm_partial_consumer(Qmap, n, blockIdx.x, ws_m, ws_l, ws_acc, r, scaling, smem, bq, full,
                            empty);
    }
    __syncthreads();
    grid_bar_sync(barrier_counter, ns);
    for (int job = blockIdx.x; job < kCombineJobs<M>; job += ns)
        bm_combine_job<M>(job, sp, ws_m, ws_l, ws_acc, out, scaling);
}

template <int M>
static CUtensorMap encode_q_map(void* ptr) {
    CUtensorMap map{};
    uint64_t dims[2] = {static_cast<uint64_t>(HD), static_cast<uint64_t>(QN<M>)};
    uint64_t strides[1] = {static_cast<uint64_t>(HD) * sizeof(bf16)};
    uint32_t box[2] = {64u, static_cast<uint32_t>(TNH)};
    uint32_t elem[2] = {1, 1};
    cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, elem,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                           CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return map;
}

constexpr int kAttnSmem =
    (TNH * HD + 2 * kGatherStages * TILE * HD + TILE * TNH) * static_cast<int>(sizeof(bf16)) + 1024;

template <int M>
cudaError_t attn_launch(const void* Q, const void* K, const void* V, const void* rec,
                        const void* req_to_token, long long rt_stride, void* wm, void* wl, void* wa,
                        void* ctx, void* barrier_counter, void* status, int pdl, void* stream) {
    static bool initialized = false;
    static int capacity = 0;
    if (!initialized) {
        cudaError_t e = cudaFuncSetAttribute(
            SglBmAttnKernel<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSmem);
        if (e != cudaSuccess) return e;
        int active = 0, sms = 0, device = 0;
        cudaGetDevice(&device);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, SglBmAttnKernel<M>, 256, kAttnSmem);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        capacity = active * sms;
        initialized = true;
    }
    if (kSplits > capacity) return cudaErrorInvalidConfiguration;
    CUtensorMap Qmap = encode_q_map<M>(const_cast<void*>(Q));
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(kSplits);
    config.blockDim = dim3(256);
    config.dynamicSmemBytes = kAttnSmem;
    config.stream = static_cast<cudaStream_t>(stream);
    cudaLaunchAttribute attributes[2];
    attributes[0].id = cudaLaunchAttributeCooperative;  // co-residency for the grid barrier
    attributes[0].val.cooperative = 1;
    attributes[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[1].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attributes;
    config.numAttrs = pdl ? 2 : 1;
    return cudaLaunchKernelEx(&config, SglBmAttnKernel<M>, Qmap, static_cast<const bf16*>(K),
                              static_cast<const bf16*>(V), static_cast<const int*>(rec),
                              static_cast<const int*>(req_to_token), rt_stride,
                              static_cast<float*>(wm), static_cast<float*>(wl),
                              static_cast<bf16*>(wa), static_cast<bf16*>(ctx), kSplits, 0.0625f,
                              static_cast<uint32_t*>(barrier_counter), static_cast<int*>(status));
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

extern "C" {

// m = 2, 3 or 4 rows. x bf16 [4][2048]; norm_w bf16 [2048]; W bf16 [4608, 2048]; q_out / gate_out
// bf16 [4][2048] k_buffer / v_buffer bf16 [rows, 256]; rec int32 [4][32]; req_to_token int32
// [reqs, rt_stride].
int Qwen35A3bSglBmAttnQkvLaunch(int m, const void* x, const void* norm_w, const void* W,
                                void* q_out, void* gate_out, void* k_buffer, void* v_buffer,
                                const void* rec, const void* req_to_token, long long rt_stride,
                                float eps, int pdl, void* stream) {
    return static_cast<int>(bm_dispatch(m, [&](auto mc) {
        constexpr int M = decltype(mc)::value;
        const typename SglBmAttnQkvRing<M>::Args a{static_cast<const bf16*>(x),
                                                   static_cast<const bf16*>(norm_w),
                                                   eps,
                                                   static_cast<const bf16*>(W),
                                                   static_cast<bf16*>(q_out),
                                                   static_cast<bf16*>(gate_out),
                                                   static_cast<bf16*>(k_buffer),
                                                   static_cast<bf16*>(v_buffer),
                                                   static_cast<const int*>(rec),
                                                   static_cast<const int*>(req_to_token),
                                                   rt_stride};
        return sgl_bm_ring_gemv_launch<M, SglBmAttnQkvRing<M>>(a, pdl, stream);
    }));
}

// m = 2, 3 or 4 rows. q_raw bf16 [4][2048]; k_buffer bf16 [rows, 256]; qn / kn bf16 [256]; cos /
// sin fp32 [positions, 32]; q_out bf16 [8 m][256] (row 8 n + h); rec int32 [4][32].
int Qwen35A3bSglBmNormRopeLaunch(int m, const void* q_raw, void* k_buffer, const void* qn,
                                 const void* kn, const void* cos_tab, const void* sin_tab,
                                 void* q_out, const void* rec, const void* req_to_token,
                                 long long rt_stride, int pdl, void* stream) {
    return static_cast<int>(bm_dispatch(m, [&](auto mc) {
        constexpr int M = decltype(mc)::value;
        return NexrtLaunchKernel(
            pdl != 0, dim3(QN<M> + M), dim3(128), 0, static_cast<cudaStream_t>(stream),
            SglBmNormRopeKernel<M>, static_cast<const bf16*>(q_raw), static_cast<bf16*>(k_buffer),
            static_cast<const bf16*>(qn), static_cast<const bf16*>(kn),
            static_cast<const float*>(cos_tab), static_cast<const float*>(sin_tab),
            static_cast<bf16*>(q_out), static_cast<const int*>(rec),
            static_cast<const int*>(req_to_token), rt_stride);
    }));
}

int Qwen35A3bSglBmAttnSplits() { return kSplits; }

// m = 2, 3 or 4 rows. Q bf16 [8 m][256]; K / V bf16 [rows, 256]; rec int32 [4][32]; wm / wl fp32
// [132 * 8]; wa bf16 [132 * 8 * 256]; ctx bf16 [4][2048]; barrier_counter uint32 [1] (zeroed once,
// never reset); status int32 [1] (sticky).
int Qwen35A3bSglBmAttnLaunch(int m, const void* Q, const void* K, const void* V, const void* rec,
                             const void* req_to_token, long long rt_stride, void* wm, void* wl,
                             void* wa, void* ctx, void* barrier_counter, void* status, int pdl,
                             void* stream) {
    return static_cast<int>(bm_dispatch(m, [&](auto mc) {
        return attn_launch<decltype(mc)::value>(Q, K, V, rec, req_to_token, rt_stride, wm, wl, wa,
                                                ctx, barrier_counter, status, pdl, stream);
    }));
}

}  // extern "C"
