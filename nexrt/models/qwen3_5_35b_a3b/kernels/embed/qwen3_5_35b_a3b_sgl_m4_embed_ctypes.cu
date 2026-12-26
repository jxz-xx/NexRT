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

// MTP round helpers on SGLang's tensors (common/sgl_m4_round.cuh):
//
//   SglM4Embed     four tokens -> x[4][2048] on every rank from SGLang's vocabulary-parallel
//                  embed_tokens shard (the 1-row sgl_embed per row: the owner copies the row and
//                  pushes it to the other rank's LL inbox, the other rank polls). CTA n = row n,
//                  token tokens[n * token_stride] (stride 0: one token in every row).
//   SglMtpFc       the MTP block's input projection fc [2048, 4096] (replicated in SGLang) of
//                  cat(pre_fc_norm_embedding(e[n]), pre_fc_norm_hidden(h[n])) for four rows on the
//                  tensor-core four-row projection (K = 4096); h rows at h + n * h_stride (stride 0:
//                  one hidden row for every row, the 1-row draft step).
//   SglM4RowSelect x1 = x[A - 1] (A = the round's acceptance): the draft extension's last row.
//   SglM4RoundAdvance  the next round's request words from this round's results (base L + A,
//                  verify rows [bonus, next d1], the draft-step record), so rounds can follow one
//                  another on the device; SGLang's border kernels overwrite them per request anyway.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY m4
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/sgl_m4_gemv.cuh"
#include "../common/sgl_m4_round.cuh"
#include "../common/sgl_step.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
using bf16 = __nv_bfloat16;
constexpr int kHid = 2048;
constexpr int kPairs = kHid / 2;
constexpr int kEmbedThreads = 256;
constexpr int kMaxSpins = 1 << 30;
constexpr unsigned long long kEmbedInboxBytes = 2ull * kM4 * kPairs * 8ull;

__device__ __forceinline__ void ll_store(unsigned long long address, unsigned payload,
                                         unsigned tag) {
    const unsigned long long v = (static_cast<unsigned long long>(tag) << 32) | payload;
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(address), "l"(v) : "memory");
}

__device__ __forceinline__ unsigned long long ll_load(unsigned long long address) {
    unsigned long long v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(address) : "memory");
    return v;
}

__global__ __launch_bounds__(kEmbedThreads) void SglM4EmbedKernel(
    const bf16* __restrict__ embed_shard, const int* tokens, int token_stride, bf16* __restrict__ x,
    const unsigned long long* __restrict__ ll_inbox, unsigned* __restrict__ it_ctr,
    int* __restrict__ status, int rank, int rows_per_rank) {
    NEXRT_PDL_WAIT();
    NEXRT_PDL_TRIGGER();
    const int n = blockIdx.x;
    const int token = min(max(tokens[n * token_stride], 0), 2 * rows_per_rank - 1);
    const int owner = min(token / rows_per_rank, 1);
    const unsigned epoch = it_ctr[n];
    const unsigned tag = epoch + 1u, parity = epoch & 1u;
    const int t = threadIdx.x;
    bf16* x_out = x + n * kHid;
    const unsigned long long off = (parity * kM4 + n) * (kPairs * 8ull);
    if (owner == rank) {
        const uint4 v = reinterpret_cast<const uint4*>(
            embed_shard + static_cast<size_t>(token - owner * rows_per_rank) * kHid)[t];
        reinterpret_cast<uint4*>(x_out)[t] = v;
        const unsigned long long peer = ll_inbox[1 - rank] + off;
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) ll_store(peer + (t * 4 + i) * 8ull, w[i], tag);
    } else {
        const unsigned long long own = ll_inbox[rank] + off;
        unsigned w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned long long pk = ll_load(own + (t * 4 + i) * 8ull);
            int spins = 0;
            while (static_cast<unsigned>(pk >> 32) != tag) {
                if (++spins > kMaxSpins) {
                    if (status) atomicCAS(status, 0, 1);
                    break;
                }
                pk = ll_load(own + (t * 4 + i) * 8ull);
            }
            w[i] = static_cast<unsigned>(pk & 0xffffffffull);
        }
        reinterpret_cast<uint4*>(x_out)[t] = make_uint4(w[0], w[1], w[2], w[3]);
    }
    __syncthreads();
    if (t == 0) it_ctr[n] = tag;
}

struct SglMtpFc {
    static constexpr int kRows = kHid;
    static constexpr int kK = 2 * kHid;
    using Ring = M4Ring<kK, 2, 2048>;  // 2 x 64 KiB stages + 32 KiB of xn
    struct Args {
        const bf16* e;       // [4][2048] token embeddings
        const bf16* h;       // hidden rows at h + n * h_stride
        long long h_stride;
        const bf16* norm_e;  // pre_fc_norm_embedding [2048]
        const bf16* norm_h;  // pre_fc_norm_hidden [2048]
        const bf16* fc;      // [2048, 4096]
        bf16* out;           // [4][2048]
        float eps;
    };
    static __device__ __forceinline__ const bf16* row(const Args& a, int r) {
        return a.fc + static_cast<size_t>(r) * kK;
    }
    static __device__ __forceinline__ void load_xn(const Args& a, bf16* xn_s, float* red_s) {
        m4_rms_norm_rows(a.e, kHid, a.norm_e, a.eps, xn_s, red_s, kK);
        __syncthreads();  // red_s reuse
        m4_rms_norm_rows(a.h, a.h_stride, a.norm_h, a.eps, xn_s + kHid, red_s, kK);
    }
    static __device__ __forceinline__ void finish(const Args& a, int r, const float (&y)[4]) {
#pragma unroll
        for (int n = 0; n < kM4; ++n) a.out[n * kHid + r] = __float2bfloat16(y[n]);
    }
};

__global__ __launch_bounds__(256) void SglM4RowSelectKernel(const bf16* x, const int* round,
                                                            bf16* __restrict__ x1) {
    NEXRT_PDL_WAIT();
    NEXRT_PDL_TRIGGER();
    const int A = min(max(round[kRAccept], 1), kM4);
    reinterpret_cast<uint4*>(x1)[threadIdx.x] =
        reinterpret_cast<const uint4*>(x + (A - 1) * kHid)[threadIdx.x];
}

__global__ void SglM4RoundAdvanceKernel(int* round, int* draft_rec, int* ext_rec, int* rows) {
    NEXRT_PDL_WAIT();
    NEXRT_PDL_TRIGGER();
    const int A = min(max(round[kRAccept], 1), kM4);
    const int L = round[kRBase] + A;
    // the next round's verify-row records (32 threads: word t of each row)
    const int req = round[kRReq], ext = round[kRExtended], temp = round[kRTemperature];
    const int slo = round[kRSeedLo], shi = round[kRSeedHi];
    for (int j = 0; j < kRRows; ++j) {
        rows[j * kStepWords + threadIdx.x] =
            m4_row_record_word(j, threadIdx.x, L, req, ext, temp, slo, shi);
    }
    __syncwarp();  // every thread has read round[kRBase] before thread 0 advances it
    if (threadIdx.x != 0) return;
    const int bonus = round[kRPredict + A - 1];
    const int d1 = round[kRNextD1];
    round[kRBase] = L;
    round[kRVerify] = bonus;
    round[kRVerify + 1] = d1;
    draft_rec[kStepToken] = d1;
    draft_rec[kStepPos] = L;
    draft_rec[kStepDone] = 0;
    draft_rec[kStepBudget] = 2;
    draft_rec[kStepEmitted] = 0;
    ext_rec[kStepPos] = L;
    ext_rec[kStepDone] = 0;
    ext_rec[kStepBudget] = 1;
    ext_rec[kStepEmitted] = 0;
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

extern "C" {

long long Qwen35A3bSglM4EmbedInboxBytes() { return static_cast<long long>(kEmbedInboxBytes); }

// embed_shard bf16 [rows_per_rank, 2048]; tokens int32 (row n's token at tokens[n * token_stride]);
// x bf16 [4][2048]; ll_inbox int64 [2]; it_ctr uint32 [4] (zeroed once); status int32 [1].
int Qwen35A3bSglM4EmbedLaunch(const void* embed_shard, const void* tokens, int token_stride,
                              void* x, const void* ll_inbox, void* it_ctr, void* status, int rank,
                              int rows_per_rank, int pdl, void* stream) {
    if (rank < 0 || rank > 1 || rows_per_rank <= 0) return static_cast<int>(cudaErrorInvalidValue);
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(kM4), dim3(kEmbedThreads), 0, static_cast<cudaStream_t>(stream),
        SglM4EmbedKernel, static_cast<const bf16*>(embed_shard), static_cast<const int*>(tokens),
        token_stride, static_cast<bf16*>(x), static_cast<const unsigned long long*>(ll_inbox),
        static_cast<unsigned*>(it_ctr), static_cast<int*>(status), rank, rows_per_rank));
}

// e bf16 [4][2048]; h bf16 rows at h + n * h_stride; norm_e / norm_h bf16 [2048]; fc bf16
// [2048, 4096]; out bf16 [4][2048].
int Qwen35A3bSglMtpFcLaunch(const void* e, const void* h, long long h_stride, const void* norm_e,
                            const void* norm_h, const void* fc, void* out, float eps, int pdl,
                            void* stream) {
    const SglMtpFc::Args a{static_cast<const bf16*>(e),      static_cast<const bf16*>(h), h_stride,
                           static_cast<const bf16*>(norm_e), static_cast<const bf16*>(norm_h),
                           static_cast<const bf16*>(fc),     static_cast<bf16*>(out),
                           eps};
    return static_cast<int>(sgl_m4_gemv_launch<SglMtpFc>(a, pdl, stream));
}

int Qwen35A3bSglM4RowSelectLaunch(const void* x, const void* round, void* x1, int pdl,
                                  void* stream) {
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(1), dim3(256), 0, static_cast<cudaStream_t>(stream), SglM4RowSelectKernel,
        static_cast<const bf16*>(x), static_cast<const int*>(round), static_cast<bf16*>(x1)));
}

int Qwen35A3bSglM4RoundAdvanceLaunch(void* round, void* draft_rec, void* ext_rec, void* rows,
                                     int pdl, void* stream) {
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(1), dim3(32), 0, static_cast<cudaStream_t>(stream), SglM4RoundAdvanceKernel,
        static_cast<int*>(round), static_cast<int*>(draft_rec), static_cast<int*>(ext_rec),
        static_cast<int*>(rows)));
}

}  // extern "C"
