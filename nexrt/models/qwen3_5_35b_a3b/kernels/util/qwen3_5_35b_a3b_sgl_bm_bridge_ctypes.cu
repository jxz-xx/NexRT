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

// The border between SGLang's decode step and the M-row step graph (M = 2..4; sgl_bM.SglBMEngine
// .step_batch): the host never waits for the device (SGLang's overlap scheduler).
//
//   SglBmStepInKernel   before the replay: the M live records (common/sgl_bm.cuh) from the launch
//                       arguments, each token from SGLang's input_ids[index_n] (the previous step's
//                       sample, resolved on the device), each mamba slot from SGLang's
//                       req_index_to_mamba_index_mapping[req_n].
//   SglBmStepOutKernel  after the replay: per request the token (int64) and log-probability into
//                       SGLang's output tensors, the routed experts (R3) into SGLang's pinned host
//                       rows at the step's KV slot (a zero-copy write), and any failure into the
//                       pinned host error word (the 1-row bridge's bits).
// The mamba track copy is the 1-row bridge's SglTrackCopyKernel, per request.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bm

#include "../common/sgl_bm.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::bm {

constexpr int kRoutedWords = 40 * 8;  // R3 row: 40 layers x top-8
constexpr int kErrStatus = 1;
constexpr int kErrNotEmitted = 4;
constexpr int kErrReduce = 8;

template <int M>
struct BmStepInArgs {
    int words[M][kStepWords];    // the records; token and mamba slot are filled on the device
    const long long* input_ids;  // SGLang's [bs] int64 (resolved)
    const int* mamba_map;        // SGLang's req_index_to_mamba_index_mapping (int32)
    int index[M];                // the requests' rows in the batch
    int req[M];                  // their req_pool_idx
};

template <int M>
__global__ void SglBmStepInKernel(int* __restrict__ rec, const BmStepInArgs<M> a) {
    const int t = threadIdx.x, n = t / kStepWords, w = t % kStepWords;
    if (n >= M) return;
    int v = a.words[n][w];
    if (w == kStepToken) v = static_cast<int>(a.input_ids[a.index[n]]);
    if (w == kStepMambaSlot) v = a.mamba_map[a.req[n]];
    rec[n * kStepWords + w] = v;
}

struct BmStepOutArgs {  // the same for every M
    const int* rec;
    const int* out_token;            // [M] (row n emits at n)
    const float* out_logprob;        // [M]
    const int* routed;               // [M][40][8] (may be null: no R3)
    const int* status;               // the engine's sticky status words
    long long* next_ids;             // SGLang [M] int64
    float* logprobs;                 // SGLang [M] float (may be null)
    const long long* out_cache_loc;  // SGLang [M] int64: the step's KV slots (R3 host rows)
    int* r3_host;                    // SGLang's pinned [slots][40][8] int32 (null: no R3)
    int* err_host;                   // pinned int32, OR of the error bits
    int use_orig;
    int status_words;
};

template <int M>
__global__ void SglBmStepOutKernel(const BmStepOutArgs a) {
    __shared__ int err;
    const int t = threadIdx.x;
    if (t == 0) {
        int e = 0;
        for (int w = 0; w < a.status_words; ++w) e |= a.status[w] != 0 ? kErrReduce : 0;
        err = e;
    }
    __syncthreads();
    if (t < M) {
        const int* r = a.rec + t * kStepWords;
        int e = 0;
        if (r[kStepStatus] != 0) e |= kErrStatus;
        if (r[kStepEmitted] != t + 1) e |= kErrNotEmitted;
        a.next_ids[t] = e ? 0 : static_cast<long long>(a.out_token[t]);
        if (a.logprobs != nullptr) {
            a.logprobs[t] = a.use_orig ? __int_as_float(r[kStepLastOrigLogprob]) : a.out_logprob[t];
        }
        if (e) atomicOr(&err, e);
    }
    if (a.r3_host != nullptr) {
        for (int i = 0; i < M; ++i) {
            const long long slot = a.out_cache_loc[i];
            for (int w = t; w < kRoutedWords; w += blockDim.x) {
                a.r3_host[slot * kRoutedWords + w] = a.routed[i * kRoutedWords + w];
            }
        }
    }
    __syncthreads();
    if (t == 0 && err != 0) {
        atomicOr(a.err_host, err);
        __threadfence_system();
    }
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::bm
using namespace nexrt::sm90::qwen3_5_35b_a3b::bm;

extern "C" {

// The step's row count m: 2, 3 or 4 (-1 / cudaErrorInvalidValue otherwise).
int Qwen35A3bSglBmStepInArgsBytes(int m) {
    int bytes = -1;
    bm_dispatch(m, [&](auto mc) {
        bytes = static_cast<int>(sizeof(BmStepInArgs<decltype(mc)::value>));
        return cudaSuccess;
    });
    return bytes;
}

int Qwen35A3bSglBmStepOutArgsBytes() { return static_cast<int>(sizeof(BmStepOutArgs)); }

int Qwen35A3bSglBmStepInLaunch(int m, void* rec, const void* args, void* stream) {
    return static_cast<int>(bm_dispatch(m, [&](auto mc) {
        constexpr int M = decltype(mc)::value;
        BmStepInArgs<M> a;
        memcpy(&a, args, sizeof(a));
        SglBmStepInKernel<M><<<1, M * kStepWords, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<int*>(rec), a);
        return cudaGetLastError();
    }));
}

int Qwen35A3bSglBmStepOutLaunch(int m, const void* args, void* stream) {
    return static_cast<int>(bm_dispatch(m, [&](auto mc) {
        BmStepOutArgs a;
        memcpy(&a, args, sizeof(a));
        SglBmStepOutKernel<decltype(mc)::value>
            <<<1, 320, 0, static_cast<cudaStream_t>(stream)>>>(a);
        return cudaGetLastError();
    }));
}

}  // extern "C"
