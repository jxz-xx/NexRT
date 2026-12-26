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

// The round record of the M=4 MTP round on SGLang's pools: one int32[64] device block that names
// the request a round replay serves and carries the round's results, so one captured round graph
// serves every request and position (the M=4 counterpart of common/sgl_step.cuh).
//
// A round over verify rows j = 0..3 = [v, d1, d2, d3] at positions L + j (L = tokens cached before
// the round; v = the previous round's bonus token, not cached yet):
//   KV row of position p         req_to_token[req * rt_stride + p]   (target and draft pools)
//   GDN conv / recurrent state   pool[layer][mamba_slot] (the state after the committed rows)
// The verify sampler sets accept = A (1..4: rows 0..A-1 are committed, predict[A - 1] is the bonus)
// and predict / log-probabilities; the commit moves the GDN states after row A - 1 into the slot.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY m4
#endif

#pragma once

#include "sgl_step.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

constexpr int kRReq = 0;           // SGLang req_pool_idx
constexpr int kRMambaSlot = 1;     // the request's mamba slot (the live GDN states)
constexpr int kRBase = 2;          // L
constexpr int kRStatus = 3;        // sticky error code (0 = ok)
constexpr int kRVerify = 4;        // [4] verify tokens v, d1, d2, d3
constexpr int kRAccept = 8;        // A, set by the verify sampler
constexpr int kRTrackSlot = 9;     // SGLang mamba track slot of the round (-1: none)
constexpr int kRTrackStep = 10;    // the row whose GDN state goes to the track slot (-1: none)
constexpr int kRForceAccept = 11;  // >= 0: accept exactly this many drafts (fixed-AL benchmark)
constexpr int kRPredict = 12;      // [4] the target's token after row j (rows >= A: 0)
constexpr int kRTemperature = 16;  // float bits; 0 = greedy
constexpr int kRSeedLo = 17;
constexpr int kRSeedHi = 18;
constexpr int kRTrackInterval = 19;  // SGLang mamba_track_interval
constexpr int kRLogprob = 20;      // [4] float bits: log softmax(logits / T)[predict[j]]
constexpr int kROrigLogprob = 24;  // [4] float bits: log softmax(logits)[predict[j]]
// The draft extension's results: the next round's d1 (the draft's argmax after the bonus token)
// and its log-probability (float bits; SGLang's topk_p = exp of it).
constexpr int kRNextD1 = 28;
constexpr int kRNextD1Logprob = 29;
// 1: an extended round -- the verify rows are drawn by the 1-row extended sampler (top-k / top-p /
// min-p, top-N and token-id log-probabilities; head/qwen3_5_35b_a3b_sgl_m4_verify_ctypes.cu).
constexpr int kRExtended = 30;
constexpr int kRWords = 64;
constexpr int kRRows = 4;

// Word w of verify row j's step record (extended rounds; head/qwen3_5_35b_a3b_sgl_m4_verify_ctypes.cu):
// a 1-row step at position L + j (the plain path's keys) with the request's temperature and seed,
// budget 1; done -- a no-op for the row's sampler launch -- unless the round is extended. Written
// before the round graph (round-in, round advance, or the host), never by the round's own kernels:
// the samplers read their records in the PDL prologue.
__device__ __forceinline__ int m4_row_record_word(int j, int w, int L, int req, int extended,
                                                  int temperature_bits, int seed_lo, int seed_hi) {
    switch (w) {
        case kStepPos: return L + j;
        case kStepReq: return req;
        case kStepDone: return extended ? 0 : 1;
        case kStepBudget: return 1;
        case kStepTemperature: return temperature_bits;
        case kStepSeedLo: return seed_lo;
        case kStepSeedHi: return seed_hi;
        default: return 0;
    }
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
