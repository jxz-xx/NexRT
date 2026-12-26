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

#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
constexpr int kDim = 2048;
constexpr int kLocal = 2048;  // a TP=2 rank's o_proj input: 16 GDN heads x 128 | 8 attention x 256
constexpr int kHeads = 16;
constexpr int kHeadDim = 128;
constexpr int kMaxRanks = 8;
constexpr int kMaxSpins = 1 << 30;
constexpr float kRmsEps = 1.0e-6f;

static_assert(kLocal == kHeads * kHeadDim, "linear-attention local geometry is 16 x 128");

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float sigmoid_f32(float value) { return 1.0f / (1.0f + __expf(-value)); }

__device__ __forceinline__ float silu_f32(float value) { return value * sigmoid_f32(value); }

// ---- LL peer-inbox reduce (1-batch o_proj) ----
// A packet is one naturally aligned 8-byte word [fp32 partial | 32-bit tag]: an 8-byte access is
// single-copy atomic, so a reader that sees the current tag also sees its payload. Readiness
// rides inside the packet, so the publish needs no fence, arrival counter, or barrier.
// Inbox layout per rank: [2 parities][kMaxRanks sources][kDim rows] packets (256 KiB).
constexpr unsigned long long kLlInboxBytes = 2ull * kMaxRanks * kDim * 8ull;

__device__ __forceinline__ void ll_store_pkt(unsigned long long address, unsigned payload,
                                             unsigned tag) {
    const unsigned long long v = (static_cast<unsigned long long>(tag) << 32) | payload;
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(address), "l"(v) : "memory");
}

__device__ __forceinline__ unsigned long long ll_load_pkt(unsigned long long address) {
    unsigned long long v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(address) : "memory");
    return v;
}

__device__ __forceinline__ unsigned long long ll_slot(unsigned long long box, unsigned parity,
                                                      int src, int row) {
    return box + ((static_cast<unsigned long long>(parity) * kMaxRanks + src) * kDim + row) * 8ull;
}

// One warp's two o_proj rows (row0, row1 = row0 + kDim/2), reduced across ranks through the LL
// inboxes in two steps so the caller can slot other work between them. v0/v1 are the warp's
// row sums in every lane; peer_box is the inbox base of rank (lane & 7).
// Publish: lanes 0..7 send row0 to rank lane, lanes 8..15 send row1 (no self packet).
__device__ __forceinline__ void ll_oproj_publish(float v0, float v1, int row0, int row1, int lane,
                                                 int rank, int num_ranks, unsigned tag,
                                                 unsigned parity, unsigned long long peer_box) {
    if (lane < 16) {
        const int dst = lane & 7;
        const bool hi = lane >= 8;
        if (dst < num_ranks && dst != rank) {
            ll_store_pkt(ll_slot(peer_box, parity, rank, hi ? row1 : row0),
                         __float_as_uint(hi ? v1 : v0), tag);
        }
    }
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
