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

// The step record of the SGLang-pool decode graph: one int32[32] device block that names the
// request a replay decodes and carries the in-graph feedback loop, so one captured graph serves
// every request and every position.
//
// The host writes the request words before a burst of replays; the sampler (the last compute
// kernel of a step) advances the loop words. Every kernel reads its words in its PDL prologue: the
// sampler that wrote them ran at least one launch earlier.
//
// The state lives in SGLang's pools and is addressed through the request:
//   KV row of position p      req_to_token[req * rt_stride + p]   (any page size)
//   GDN conv / recurrent      pool[layer][mamba_slot]
// Once `done` is set, the remaining replays of the burst write no persistent state (no KV row, no
// conv or recurrent state, no step-record advance): SGLang's pools then hold exactly the tokens the
// burst emitted, whatever the host queued.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#pragma once

#include <cstdint>

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

// Word indices of the step record.
constexpr int kStepToken = 0;        // the token this step consumes (the sampler writes the next)
constexpr int kStepPos = 1;          // its position S: KV row req_to_token[req, S], RoPE angle S
constexpr int kStepReq = 2;          // SGLang req_pool_idx (row of req_to_token)
constexpr int kStepMambaSlot = 3;    // SGLang mamba pool slot of the request
constexpr int kStepDone = 4;         // 1: write nothing persistent (stop token or budget reached)
constexpr int kStepBudget = 5;       // tokens the burst may still emit
constexpr int kStepEmitted = 6;      // tokens emitted so far (index into the output arrays)
constexpr int kStepStatus = 7;       // sticky error code (0 = ok)
constexpr int kStepTemperature = 8;  // float32 bits; 0 = greedy
constexpr int kStepSeedLo = 9;       // sampling seed, low / high 32 bits
constexpr int kStepSeedHi = 10;
constexpr int kStepNumStop = 11;  // number of stop token ids that follow
constexpr int kStepStopIds = 12;  // up to kStepMaxStop stop token ids
constexpr int kStepMaxStop = 15;
// SGLang's min_new_tokens (sampling/penaltylib/min_new_tokens.py): while the request has emitted
// fewer tokens than its minimum, its eos / stop / additional-stop ids get -inf logits for the draw
// and both log-probabilities. Low 16 bits: the tokens still owed (the sampler counts them down per
// emitted token); bit kMinNewMaskShift + j: stop-id slot j is one of the masked ids.
constexpr int kStepMinNew = 27;
constexpr int kMinNewCountMask = 0xffff;
constexpr int kMinNewMaskShift = 16;
static_assert(kStepStopIds + kStepMaxStop <= kStepMinNew && kMinNewMaskShift + kStepMaxStop <= 31,
              "step record layout");
constexpr int kStepLastLogprob = 28;  // float bits of the last emitted token's log-probability
// float bits of the same token's log softmax(logits)[token], before the temperature (SGLang's
// SGLANG_RETURN_ORIGINAL_LOGPROB variant; equal to kStepLastLogprob for greedy)
constexpr int kStepLastOrigLogprob = 29;
// 1: the sampler could not settle this step's filtered draw (a top-k / top-p / min-p front past its
// capacity); the step consumed its token, emitted nothing and set done; the host draws the token
// from the step's logits (the sampler's fallback copy) by the same rule.
constexpr int kStepNeedHost = 30;
// Added to the RoPE angle (position): 0 for steps of the sequence; 1 for MTP draft steps, which rotate the
// pair at KV row p by p + 1 as SGLang's draft decode does (sgl_mtp.py).
constexpr int kStepRopeShift = 31;
constexpr int kStepWords = 32;

struct StepView {
    int pos, req, mamba_slot, done;
};

// The request words a state-writing kernel needs; one coalesced read per thread.
__device__ __forceinline__ StepView load_step(const int* step) {
    StepView v;
    v.pos = step[kStepPos];
    v.req = step[kStepReq];
    v.mamba_slot = step[kStepMambaSlot];
    v.done = step[kStepDone];
    return v;
}

// The min_new_tokens mask of one sampler CTA (min_new = the step's kStepMinNew word, owing tokens):
// thread j sets the logit of masked stop-id slot j to -inf if its row (id - row_base) lies in this
// CTA's rows [row0, row1). Only the owning CTA reads a row before its arrival, so a __syncthreads()
// before the CTA's first read is the only ordering needed.
__device__ __forceinline__ void mask_min_new_rows(float* logits, const int* step, int min_new,
                                                  int row_base, int row0, int row1) {
    const int j = threadIdx.x;
    const int num_stop = step[kStepNumStop] < kStepMaxStop ? step[kStepNumStop] : kStepMaxStop;
    if (j >= num_stop || !((min_new >> (kMinNewMaskShift + j)) & 1)) return;
    const int r = step[kStepStopIds + j] - row_base;
    if (r >= row0 && r < row1) logits[r] = __int_as_float(0xff800000);  // -inf
}

// At an emission: one owed token less (the mask bits stay).
__device__ __forceinline__ void min_new_count_down(int* step) {
    const int w = step[kStepMinNew];
    if (w & kMinNewCountMask) step[kStepMinNew] = w - 1;
}

// KV row of position p of the step's request (SGLang req_to_token is int32).
__device__ __forceinline__ int kv_row(const int* req_to_token, long long rt_stride, int req,
                                      int p) {
    return req_to_token[static_cast<long long>(req) * rt_stride + p];
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
