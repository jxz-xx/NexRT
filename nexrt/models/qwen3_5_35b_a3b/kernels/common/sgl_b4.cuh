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

// The bs=4 step of the SGLang-pool decode (sgl_b4.py): four requests of an SGLang decode batch in
// one step graph, one token each, side by side.
//
// Row n (0..3) is request n of the batch; its step record is rec[n] of the int32 [4][32] record
// block (common/sgl_step.cuh words: token, position, req_pool_idx, mamba slot, done, ...). Every
// row is live, so the M=4 four-row kernels (embed, head) see four requests. The rows' state lives
// where SGLang keeps it: KV row req_to_token[req_n, p], GDN states at mamba slot n -- two
// different requests never share a slot or a KV row.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY b4
#endif

#pragma once

#include "sgl_step.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

constexpr int kB4 = 4;         // live rows (requests)
constexpr int kB4Records = 4;  // record block rows (all live)

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
