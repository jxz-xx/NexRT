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

// Programmatic Dependent Launch (PDL) support for SM90 kernels.
//
// A participating kernel calls NEXRT_PDL_ENTRY_SYNC() before consuming its
// predecessor's output. The matching host launcher uses
// cudaLaunchAttributeProgrammaticStreamSerialization, allowing CUDA to admit
// the successor grid while the predecessor drains without changing the
// same-stream memory dependency.
//
// The 1-batch chain uses the split form with a prologue:
//
//   [prologue]  NEXRT_PDL_WAIT();  NEXRT_PDL_TRIGGER();  [body]
//
// NEXRT_PDL_TRIGGER() after the wait lets the next kernel launch only once this
// kernel's own predecessor has completed, so the next kernel's prologue overlaps
// this kernel's body and nothing older. A prologue may therefore read anything
// written by kernels two or more launches back (weights, the previous step's
// recurrent or KV state, the router output two kernels upstream), but never the
// immediate predecessor's output, and it must not write global memory. Without
// the launch attribute both instructions are no-ops and the kernel runs with
// ordinary stream ordering.
//
// Two code-generation rules keep loads on the intended side of the wait:
//
//  * A pointer to the immediate predecessor's output is never `const __restrict__`.
//    Such loads compile to ld.global.nc, which promises the data is read-only for the
//    whole kernel; ptxas then schedules them freely and can hoist them above
//    griddepcontrol.wait (observed when no launch_dependents follows the wait). Plain
//    pointers give coherent loads that stay below it. The same holds for buffers that
//    peers write while the kernel runs (LL inboxes, multicast landing buffers).
//  * ptxas may also sink prologue loads below the wait. NEXRT_PDL_WAIT_AFTER(dep) makes
//    the wait depend on a fold of the prologue's loaded values, pinning them above it.
#pragma once

#include <cuda_runtime.h>

#if defined(__CUDACC__)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define NEXRT_PDL_ENTRY_SYNC() cudaGridDependencySynchronize()
#define NEXRT_PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define NEXRT_PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define NEXRT_PDL_ENTRY_SYNC() \
    do {                       \
    } while (0)
#define NEXRT_PDL_WAIT() \
    do {                 \
    } while (0)
#define NEXRT_PDL_TRIGGER() \
    do {                    \
    } while (0)
#endif
#endif

// NEXRT_PDL_WAIT_AFTER(dep): griddepcontrol.wait predicated on `dep`, a 32-bit fold of the
// prologue's loaded values. Both predicate arms wait, so the semantics are those of
// NEXRT_PDL_WAIT(); the data dependency stops ptxas from sinking the prologue loads below the
// wait (it otherwise schedules non-coherent loads freely across it).
#if defined(__CUDACC__)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define NEXRT_PDL_WAIT_AFTER(dep)                                                    \
    asm volatile(                                                                    \
        "{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %0, 0;\n\t@p griddepcontrol.wait;\n\t" \
        "@!p griddepcontrol.wait;\n\t}" ::"r"(static_cast<unsigned>(dep))            \
        : "memory")
#else
#define NEXRT_PDL_WAIT_AFTER(dep) \
    do {                          \
        (void)(dep);              \
    } while (0)
#endif
#endif

// Launch `kernel` on `stream`, with the programmatic-serialization attribute when `pdl`.
template <typename... Expected, typename... Actual>
static inline cudaError_t NexrtLaunchKernel(bool pdl, dim3 grid, dim3 block, size_t dynamic_smem,
                                            cudaStream_t stream, void (*kernel)(Expected...),
                                            Actual... args) {
    static_assert(sizeof...(Expected) == sizeof...(Actual),
                  "NexrtLaunchKernel argument count mismatch");
    cudaLaunchConfig_t config = {};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = dynamic_smem;
    config.stream = stream;
    cudaLaunchAttribute attributes[1];
    attributes[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attributes;
    config.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&config, kernel, static_cast<Expected>(args)...);
}

template <typename... Expected, typename... Actual>
static inline cudaError_t NexrtPdlLaunchKernel(dim3 grid, dim3 block, size_t dynamic_smem,
                                               cudaStream_t stream, void (*kernel)(Expected...),
                                               Actual... args) {
    return NexrtLaunchKernel(true, grid, block, dynamic_smem, stream, kernel, args...);
}
