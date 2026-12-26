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

#pragma once
// Programmatic dependent launch for the target graph's kernel chain. A kernel
// launched with NEXRT_LAUNCH_PDL may be scheduled once every CTA of its
// predecessor has started; NEXRT_PDL_ENTER() at its top lets its own
// successor do the same, then waits for the predecessor to complete and its
// memory to be visible before anything else runs: the stream-order dependency,
// with the successor's launch latency overlapped with the predecessor's tail.
#include <cuda_runtime.h>
#define NEXRT_PDL_TRIGGER() \
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#define NEXRT_PDL_ENTER()                                     \
  do {                                                          \
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); \
    asm volatile("griddepcontrol.wait;" ::: "memory");          \
  } while (0)
#define NEXRT_LAUNCH_PDL(PDL_KERNEL, PDL_GRID, PDL_BLOCK, PDL_SMEM, PDL_STREAM, ...) \
  ([&]() {                                                                \
    cudaLaunchConfig_t nexrt_config{};                                  \
    nexrt_config.gridDim = (PDL_GRID);                                  \
    nexrt_config.blockDim = (PDL_BLOCK);                                \
    nexrt_config.dynamicSmemBytes = (PDL_SMEM);                         \
    nexrt_config.stream = (PDL_STREAM);                                 \
    cudaLaunchAttribute nexrt_attribute{};                              \
    nexrt_attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization; \
    nexrt_attribute.val.programmaticStreamSerializationAllowed = 1;     \
    nexrt_config.attrs = &nexrt_attribute;                            \
    nexrt_config.numAttrs = 1;                                          \
    return cudaLaunchKernelEx(&nexrt_config, PDL_KERNEL, __VA_ARGS__);  \
  }())
// Kernels compiled with __cluster_dims__(8, 1, 1) (router, MoE front) keep
// their compile-time cluster shape under NEXRT_LAUNCH_PDL; no cluster
// attribute is needed (complete-graph runs of the c11 PDL bisection).
