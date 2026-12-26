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

// qwen3_5_35b_a3b decode embedding on SGLang's vocabulary-parallel embed_tokens shard (the
// SGLang-weight form of qwen3_5_35b_a3b_embed_gather_ctypes.cu): token -> x[2048] on every rank,
// with no replicated table. Rank r holds rows [r V/2, (r + 1) V/2). The owner of the step's token
// (common/sgl_step.cuh word 0) copies the row into its x and pushes it to the other rank's LL inbox;
// the other rank polls its inbox and copies the row into its x.
//
// LL wire: one 8-byte word [bf16x2 | 32-bit tag] per row pair; an 8-byte access is single-copy
// atomic, so the tag certifies the payload. Inbox per rank: [2 parities][1024 pairs]. The tag and
// parity come from a per-rank launch counter that every replay advances once on both ranks.
// One CTA of 256 threads: thread t owns columns 8 t .. 8 t + 7 (four pairs).
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "../common/pdl.cuh"
#include "../common/sgl_step.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
constexpr int kHid = 2048;
constexpr int kPairs = kHid / 2;
constexpr int kThreads = 256;
constexpr int kMaxSpins = 1 << 30;
constexpr unsigned long long kEmbedInboxBytes = 2ull * kPairs * 8ull;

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

__global__ __launch_bounds__(kThreads) void SglEmbedKernel(
    const __nv_bfloat16* __restrict__ embed_shard, const int* __restrict__ step,
    __nv_bfloat16* __restrict__ x_out, const unsigned long long* __restrict__ ll_inbox,
    unsigned* __restrict__ it_ctr, int* __restrict__ status, int rank, int rows_per_rank) {
    // The first node of the step graph: let the first mixer kernel stage its weights now.
    NEXRT_PDL_TRIGGER();
    // A replay queued behind a sampler error still runs; keep it in bounds.
    const int token = max(step[kStepToken], 0);
    const int owner = min(token / rows_per_rank, 1);
    const unsigned epoch = it_ctr[0];
    const unsigned tag = epoch + 1u;
    const unsigned parity = epoch & 1u;
    const int t = threadIdx.x;
    if (owner == rank) {
        const uint4 v = reinterpret_cast<const uint4*>(
            embed_shard + static_cast<size_t>(token - owner * rows_per_rank) * kHid)[t];
        reinterpret_cast<uint4*>(x_out)[t] = v;
        const unsigned long long peer = ll_inbox[1 - rank] + parity * (kPairs * 8ull);
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) ll_store(peer + (t * 4 + i) * 8ull, w[i], tag);
    } else {
        const unsigned long long own = ll_inbox[rank] + parity * (kPairs * 8ull);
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
    if (t == 0) it_ctr[0] = tag;
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;
extern "C" {
long long Qwen35A3bSglEmbedInboxBytes() { return static_cast<long long>(kEmbedInboxBytes); }

// embed_shard bf16 [rows_per_rank, 2048] (SGLang embed_tokens shard of this rank); step int32[32];
// x_out bf16 [2048]; ll_inbox uint64 [2] (both ranks' inbox addresses); it_ctr uint32 [1] (zeroed
// once, never reset); status int32 [1] (sticky: 1 = the peer's row never arrived).
int Qwen35A3bSglEmbedLaunch(const void* embed_shard, const void* step, void* x_out,
                            const void* ll_inbox, void* it_ctr, void* status, int rank,
                            int rows_per_rank, void* stream) {
    if (rank < 0 || rank > 1 || rows_per_rank <= 0) return static_cast<int>(cudaErrorInvalidValue);
    SglEmbedKernel<<<1, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(embed_shard), static_cast<const int*>(step),
        static_cast<__nv_bfloat16*>(x_out), static_cast<const unsigned long long*>(ll_inbox),
        static_cast<unsigned*>(it_ctr), static_cast<int*>(status), rank, rows_per_rank);
    return static_cast<int>(cudaGetLastError());
}
const char* Qwen35A3bSglEmbedCudaErrorString(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
}
