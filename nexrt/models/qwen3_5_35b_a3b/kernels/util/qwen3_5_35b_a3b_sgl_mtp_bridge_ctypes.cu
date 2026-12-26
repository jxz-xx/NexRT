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

// The border between SGLang's speculative-decoding (spec v2) decode round and the MTP M=4 round
// graph (sgl_mtp.SglMtpEngine.step_batch), one round per request of an SGLang decode batch, without
// the host waiting for the device:
//
//   SglMtpRoundInKernel   request i's round record, draft-step and extension records and draft
//                         hidden from SGLang's round inputs on the device: L = seq_lens[i] (the
//                         committed length), the verified token v = verified_id[i] (int32 or
//                         int64), d1 = topk_index[i], the draft hidden row, the mamba slot (from
//                         req_index_to_mamba_index_mapping) and the track slot (track_slots[i]);
//                         the extended flag and the verify rows' sampling block (filters, top-N,
//                         token ids: the 1-row sampler's block, from the arguments).
//   SglMtpRoundOutKernel  the round's results into SGLang's round outputs: predict row i (the
//                         target token after each verify row, 0 past A), accept_lens[i] = A,
//                         new_seq_lens[i] = L + A, verified_id[i] = the bonus token, topk_index /
//                         topk_p (the next round's d1 and its probability), the draft hidden row,
//                         the four log-probabilities, the committed rows' routed experts (R3) into
//                         SGLang's pinned host table at their KV slots (a zero-copy write), the
//                         four verify rows' top / token-id log-probability rows (extended rounds),
//                         and a failed round into a pinned host error word.
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY m4

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#include "../common/sgl_m4_round.cuh"
#include "../common/sgl_step.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::m4 {

constexpr int kHid = 2048;
constexpr int kRoutedWords = 40 * 8;
constexpr int kSampWords = 40;      // the 1-row sampler's sampling block (Qwen35A3bSglSampleSampWords)
constexpr int kOutExtWords = 160;   // its per-token extended outputs (Qwen35A3bSglSampleOutExtWords)

struct RoundInArgs {
    const void* verified_id;      // [bs] int32 or int64
    const long long* topk_index;  // [bs] (top-k 1) int64
    const __nv_bfloat16* hidden;  // [bs][2048]
    const long long* seq_lens;    // [bs] int64
    const int* mamba_map;         // req_index_to_mamba_index_mapping (int32)
    const long long* track_slots; // [bs] int64, or null
    long long seed;
    int index, req, verified_is_64, temperature_bits, force_accept, track_interval;
    int extended;          // round word kRExtended
    int samp[kSampWords];  // the verify rows' sampling block (extended rounds)
};

__global__ void SglMtpRoundInKernel(int* __restrict__ round, int* __restrict__ draft_rec,
                                    int* __restrict__ ext_rec, __nv_bfloat16* __restrict__ draft_hidden,
                                    int* __restrict__ vsamp, int* __restrict__ vrows,
                                    const RoundInArgs a) {
    const int t = threadIdx.x, i = a.index;
    reinterpret_cast<uint4*>(draft_hidden)[t] =
        reinterpret_cast<const uint4*>(a.hidden + static_cast<size_t>(i) * kHid)[t];
    const int L = static_cast<int>(a.seq_lens[i]);
    if (a.extended && t < kSampWords) vsamp[t] = a.samp[t];
    if (t < kRRows * kStepWords) {
        vrows[t] = m4_row_record_word(t / kStepWords, t % kStepWords, L, a.req, a.extended,
                                      a.temperature_bits, static_cast<int>(a.seed & 0xffffffffll),
                                      static_cast<int>((a.seed >> 32) & 0xffffffffll));
    }
    if (t >= kRWords) return;
    const int v = a.verified_is_64 ? static_cast<int>(static_cast<const long long*>(a.verified_id)[i])
                                   : static_cast<const int*>(a.verified_id)[i];
    const int d1 = static_cast<int>(a.topk_index[i]);
    int w = 0;
    switch (t) {
        case kRReq: w = a.req; break;
        case kRMambaSlot: w = a.mamba_map[a.req]; break;
        case kRBase: w = L; break;
        case kRVerify: w = v; break;
        case kRVerify + 1: w = d1; break;
        case kRTrackSlot: w = a.track_slots != nullptr ? static_cast<int>(a.track_slots[i]) : -1; break;
        case kRTrackStep: w = -1; break;
        case kRForceAccept: w = a.force_accept; break;
        case kRTemperature: w = a.temperature_bits; break;
        case kRSeedLo: w = static_cast<int>(a.seed & 0xffffffffll); break;
        case kRSeedHi: w = static_cast<int>((a.seed >> 32) & 0xffffffffll); break;
        case kRTrackInterval: w = a.track_interval; break;
        case kRExtended: w = a.extended; break;
        default: break;
    }
    round[t] = w;
    if (t < kStepWords) {
        int d = 0, e = 0;
        if (t == kStepToken) d = d1;
        if (t == kStepPos) d = e = L;
        if (t == kStepReq) d = e = a.req;
        if (t == kStepBudget) {
            d = 2;
            e = 1;
        }
        if (t == kStepRopeShift) d = 1;  // draft steps: RoPE at KV row + 1 (SGLang's draft decode)
        draft_rec[t] = d;
        ext_rec[t] = e;
    }
}

struct RoundOutArgs {
    int* predict;               // [bs * 4] int32
    int* accept_lens;           // [bs] int32
    long long* new_seq_lens;    // [bs] int64
    void* verified_id;          // [bs] int32 or int64
    long long* topk_index;      // [bs] int64
    float* topk_p;              // [bs] fp32
    __nv_bfloat16* hidden;      // [bs][2048]
    float* logprobs;            // [bs * 4] fp32 or null
    const int* routed4;         // [4][40][8] the verify rows' routed experts (R3)
    int* r3_host;               // SGLang's pinned [slots][40][8] int32, or null
    const int* req_to_token;    // [reqs, rt_stride] int32
    int* err_host;              // pinned int32
    const int* vout_ext;        // [4][kOutExtWords] the verify rows' extended outputs
    int* ext_out;               // [bs * 4][kOutExtWords], or null
    long long rt_stride;
    int index, verified_is_64, use_orig;
};

__global__ void SglMtpRoundOutKernel(const int* __restrict__ round,
                                     const __nv_bfloat16* __restrict__ draft_hidden,
                                     const RoundOutArgs a) {
    const int t = threadIdx.x, i = a.index;
    reinterpret_cast<uint4*>(a.hidden + static_cast<size_t>(i) * kHid)[t] =
        reinterpret_cast<const uint4*>(draft_hidden)[t];
    // The round graph's last node advanced the request words: L = base - A.
    const int A = round[kRAccept];
    const int status = round[kRStatus];
    const bool ok = status == 0 && A >= 1 && A <= kRRows;
    const int Ac = ok ? A : 1;
    const int L = round[kRBase] - Ac;
    if (t < kRRows) {
        a.predict[i * kRRows + t] = ok && t < A ? round[kRPredict + t] : 0;
        if (a.logprobs != nullptr) {
            a.logprobs[i * kRRows + t] =
                __int_as_float(round[(a.use_orig ? kROrigLogprob : kRLogprob) + t]);
        }
    }
    if (t == 0) {
        a.accept_lens[i] = Ac;
        a.new_seq_lens[i] = L + Ac;
        const int bonus = ok ? round[kRPredict + A - 1] : 0;
        if (a.verified_is_64) {
            static_cast<long long*>(a.verified_id)[i] = bonus;
        } else {
            static_cast<int*>(a.verified_id)[i] = bonus;
        }
        a.topk_index[i] = round[kRNextD1];
        a.topk_p[i] = expf(__int_as_float(round[kRNextD1Logprob]));
        if (!ok) {
            atomicOr(a.err_host, status != 0 ? status : 8);
            __threadfence_system();
        }
    }
    if (a.ext_out != nullptr) {
        for (int w = t; w < kRRows * kOutExtWords; w += blockDim.x) {
            a.ext_out[static_cast<size_t>(i) * kRRows * kOutExtWords + w] = a.vout_ext[w];
        }
    }
    if (ok && a.r3_host != nullptr) {
        const int req = round[kRReq];
        for (int j = 0; j < A; ++j) {
            const long long slot = a.req_to_token[req * a.rt_stride + L + j];
            for (int w = t; w < kRoutedWords; w += blockDim.x) {
                a.r3_host[slot * kRoutedWords + w] = a.routed4[j * kRoutedWords + w];
            }
        }
    }
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::m4
using namespace nexrt::sm90::qwen3_5_35b_a3b::m4;

extern "C" {

int Qwen35A3bSglMtpRoundInArgsBytes() { return static_cast<int>(sizeof(RoundInArgs)); }
int Qwen35A3bSglMtpRoundOutArgsBytes() { return static_cast<int>(sizeof(RoundOutArgs)); }

int Qwen35A3bSglMtpRoundInLaunch(void* round, void* draft_rec, void* ext_rec, void* draft_hidden,
                                 void* vsamp, void* vrows, const void* args, void* stream) {
    RoundInArgs a;
    memcpy(&a, args, sizeof(a));
    SglMtpRoundInKernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<int*>(round), static_cast<int*>(draft_rec), static_cast<int*>(ext_rec),
        static_cast<__nv_bfloat16*>(draft_hidden), static_cast<int*>(vsamp),
        static_cast<int*>(vrows), a);
    return static_cast<int>(cudaGetLastError());
}

int Qwen35A3bSglMtpRoundOutLaunch(const void* round, const void* draft_hidden, const void* args,
                                  void* stream) {
    RoundOutArgs a;
    memcpy(&a, args, sizeof(a));
    SglMtpRoundOutKernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int*>(round), static_cast<const __nv_bfloat16*>(draft_hidden), a);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
