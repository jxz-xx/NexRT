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

// The M-row step of the SGLang-pool decode (sgl_b2.py / sgl_b3.py / sgl_b4.py): M = 2..4 requests
// of an SGLang decode batch in one step graph, one token each, side by side; the sites templated on M
// (one source, instantiated per M) take M as a template argument and the step's row count at run time.
//
// Row n (0..M-1) is request n of the batch; its step record is rec[n] of the int32 [4][32] record
// block (common/sgl_step.cuh words: token, position, req_pool_idx, mamba slot, done, ...). Records
// M..3 are dead rows (done, token 0) that keep the M=4 four-row inputs (embed, head) defined. The
// rows' state lives where SGLang keeps it: KV row req_to_token[req_n, p], GDN states at mamba slot
// n -- two different requests never share a slot or a KV row.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bm
#endif

#pragma once

#include <cuda_runtime.h>

#include <type_traits>

#include "sgl_step.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

constexpr int kBmRecords = 4;  // record block rows (M live + 4 - M dead)

// f(std::integral_constant<int, M>) for the step's row count m (2, 3 or 4).
template <class F>
cudaError_t bm_dispatch(int m, F&& f) {
    switch (m) {
        case 2:
            return f(std::integral_constant<int, 2>{});
        case 3:
            return f(std::integral_constant<int, 3>{});
        case 4:
            return f(std::integral_constant<int, 4>{});
    }
    return cudaErrorInvalidValue;
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
