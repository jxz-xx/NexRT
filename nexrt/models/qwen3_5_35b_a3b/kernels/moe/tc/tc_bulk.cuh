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

// MoE template components: bulk copies (TMA, cp.async.bulk) into shared memory on an mbarrier, for
// the shared-memory staging of weights (common/bulk_copy.cuh's helpers in the component namespace),
// and BulkRing, the slot ring of a producer thread and consumer warps (the TMA-ring L1 and L2).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace nexrt::sm90::moe_tc {

__device__ __forceinline__ uint32_t smem_u32(const void* pointer) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ void bulk_bar_init(uint64_t* bar) {
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(smem_u32(bar)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

// A barrier that completes when count threads arrived (no transaction bytes): a ring's empty slot.
__device__ __forceinline__ void bar_init_count(uint64_t* bar, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void bar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void bulk_bar_expect(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(smem_u32(bar)),
                 "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes,
                                         uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
            "r"(smem_u32(dst)),
        "l"(src), "r"(bytes), "r"(smem_u32(bar))
        : "memory");
}

__device__ __forceinline__ void bulk_bar_wait(uint64_t* bar, uint32_t phase) {
    asm volatile(
        "{\n\t.reg .pred p;\n"
        "BULK_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n\t"
        "@!p bra BULK_WAIT_%=;\n\t}" ::"r"(smem_u32(bar)),
        "r"(phase)
        : "memory");
}

// A ring of St shared-memory slots between one producer thread (bulk copies) and the consumer warps:
// item i lives in slot sl = i % St, its round's parity is (i / St) & 1; full[sl] completes when the
// item's bytes landed, empty[sl] when every consumer warp released the slot, after which the
// producer refills it with item i + St. The caller owns the slots' memory and the copies (full[sl]
// is their barrier).
template <int St>
struct BulkRing {  // a view of the kernel's two __shared__ barrier arrays [St]
    uint64_t* full;
    uint64_t* empty;
    // Threads t = 0, threads, ... initialize the barriers (a __syncthreads must follow).
    __device__ __forceinline__ void init(int t, int threads, unsigned consumers) {
        for (int i = t; i < St; i += threads) {
            bulk_bar_init(&full[i]);
            bar_init_count(&empty[i], consumers);
        }
    }
    // The producer, before refilling slot sl with item i >= St: wait until item i - St released it.
    __device__ __forceinline__ void acquire(int sl, int i) {
        bulk_bar_wait(&empty[sl], static_cast<uint32_t>((i / St - 1) & 1));
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    // A consumer warp: wait until item i landed in slot sl; release the slot (every lane, after its
    // reads of the slot).
    __device__ __forceinline__ void wait(int sl, int i) {
        bulk_bar_wait(&full[sl], static_cast<uint32_t>((i / St) & 1));
    }
    __device__ __forceinline__ void release(int sl, int lane) {
        __syncwarp();
        if (lane == 0) bar_arrive(&empty[sl]);
    }
};

}  // namespace nexrt::sm90::moe_tc
