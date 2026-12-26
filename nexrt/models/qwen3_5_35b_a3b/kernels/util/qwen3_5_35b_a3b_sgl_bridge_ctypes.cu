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

// The border between SGLang's decode step and the SGLang-pool step graph, one step per SGLang
// scheduler iteration (sgl_engine.SglDecodeEngine.step_batch). Everything the step needs from
// SGLang is read on the device and everything it hands back is written on the device, so the host
// never waits for the GPU (SGLang's overlap scheduler prepares the next iteration meanwhile).
//
//   SglStepInKernel     before request i's replay: the step record and the sampling block from the
//                       launch arguments, the token from SGLang's input_ids[i] (the previous step's
//                       sample, resolved on the device) and the mamba slot from SGLang's
//                       req_index_to_mamba_index_mapping[req]; first it saves the result words of
//                       the previous request's record (row save_row).
//   SglStepOutKernel    after the last replay: saves the last record's result words, then per
//                       request the token (int64) and log-probability into SGLang's output tensors,
//                       the routed experts (R3) into SGLang's pinned host rows at the step's KV slot
//                       (a zero-copy write), and any failure into a pinned host error word.
//   SglTrackCopyKernel  SGLang's mamba prefix-cache track (extra_buffer): the request's conv and
//                       recurrent states of every GDN layer, after this step, copied from its live
//                       slot to its track slot; launched only for a step whose length is a multiple
//                       of the track interval.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>

#include "../common/sgl_step.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::bs1 {

constexpr int kSampWords = 40;  // the sampler's sampling block (qwen3_5_35b_a3b_sgl_sampler_ctypes)
constexpr int kResWords = 4;    // per request: status, need-host, original log-prob bits, emitted
constexpr int kRoutedWords = 40 * 8;  // R3 row: 40 layers x top-8

// Error-word bits (SglStepOutKernel).
constexpr int kErrStatus = 1;      // the step record carries a sampler / embed error
constexpr int kErrNeedHost = 2;    // the sampler declined a filtered draw (no host fallback here)
constexpr int kErrNotEmitted = 4;  // the step emitted no token
constexpr int kErrReduce = 8;      // a cross-rank exchange failed (sticky status words)

struct StepInArgs {
    int words[kStepWords];   // the record; token and mamba slot are filled on the device
    int samp[kSampWords];    // the sampling block
    const long long* input_ids;  // SGLang's [bs] int64 (resolved)
    const int* mamba_map;        // SGLang's req_index_to_mamba_index_mapping (int32)
    int index;                   // the request's row in the batch
    int req;                     // its req_pool_idx
    int save_row;                // the previous request's row (-1: none)
};

__device__ __forceinline__ void save_result(const int* step, int* res, int row) {
    int* r = res + row * kResWords;
    r[0] = step[kStepStatus];
    r[1] = step[kStepNeedHost];
    r[2] = step[kStepLastOrigLogprob];
    r[3] = step[kStepEmitted];
}

__global__ void SglStepInKernel(int* __restrict__ step, int* __restrict__ samp,
                                int* __restrict__ res, const StepInArgs a) {
    const int t = threadIdx.x;
    if (t == 0 && a.save_row >= 0) save_result(step, res, a.save_row);
    __syncthreads();  // the previous record is read before any word is overwritten
    if (t < kStepWords) {
        int v = a.words[t];
        if (t == kStepToken) v = static_cast<int>(a.input_ids[a.index]);
        if (t == kStepMambaSlot) v = a.mamba_map[a.req];
        step[t] = v;
    }
    if (t < kSampWords) samp[t] = a.samp[t];
}

struct StepOutArgs {
    const int* step;
    int* res;
    const int* out_token;       // [n] (the sampler's rows; row i = request i)
    const float* out_logprob;   // [n] log softmax(logits / T)[token]
    const int* routed;          // [rows][40][8], row i = request i (may be null: no R3)
    const int* status;          // the engine's sticky reduce status words
    long long* next_ids;        // SGLang [n] int64
    float* logprobs;            // SGLang [n] float (may be null)
    const long long* out_cache_loc;  // SGLang [n] int64: the step's KV slot (R3 host row)
    int* r3_host;               // SGLang's pinned [slots][40][8] int32 (null: no R3)
    int* err_host;              // pinned int32, OR of the error bits
    int n;
    int use_orig;               // 1: the original log-probability (before the temperature)
    int status_words;
};

__global__ void SglStepOutKernel(const StepOutArgs a) {
    __shared__ int err;
    const int t = threadIdx.x;
    if (t == 0) {
        save_result(a.step, a.res, a.n - 1);
        int e = 0;
        for (int w = 0; w < a.status_words; ++w) e |= a.status[w] != 0 ? kErrReduce : 0;
        err = e;
    }
    __syncthreads();
    if (t < a.n) {
        const int* r = a.res + t * kResWords;
        int e = 0;
        if (r[0] != 0) e |= kErrStatus;
        if (r[1] != 0) e |= kErrNeedHost;
        if (r[3] != t + 1) e |= kErrNotEmitted;
        const int token = a.out_token[t];
        a.next_ids[t] = e ? 0 : static_cast<long long>(token);
        if (a.logprobs != nullptr) {
            a.logprobs[t] = a.use_orig ? __int_as_float(r[2]) : a.out_logprob[t];
        }
        if (e) atomicOr(&err, e);
    }
    if (a.r3_host != nullptr) {
        for (int i = 0; i < a.n; ++i) {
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

// grid (layers, kCopyCtas): CTA (l, c) copies its share of layer l's conv and recurrent rows.
constexpr int kCopyCtas = 32;
constexpr int kCopyThreads = 256;

__global__ __launch_bounds__(kCopyThreads) void SglTrackCopyKernel(
    const long long* __restrict__ conv_layers, long long conv_slot_bytes,
    const long long* __restrict__ temporal_layers, long long temporal_slot_bytes,
    const int* __restrict__ mamba_map, int req, const long long* __restrict__ track_idx,
    int index) {
    const long long src = mamba_map[req];
    const long long dst = track_idx[index];
    const int l = blockIdx.x;
    const long long parts[2][2] = {{conv_layers[l], conv_slot_bytes},
                                   {temporal_layers[l], temporal_slot_bytes}};
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        char* base = reinterpret_cast<char*>(parts[k][0]);
        const long long bytes = parts[k][1];
        const uint4* s = reinterpret_cast<const uint4*>(base + src * bytes);
        uint4* d = reinterpret_cast<uint4*>(base + dst * bytes);
        const long long vecs = bytes / 16;
        for (long long v = blockIdx.y * kCopyThreads + threadIdx.x; v < vecs;
             v += static_cast<long long>(gridDim.y) * kCopyThreads) {
            d[v] = s[v];
        }
    }
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::bs1
using namespace nexrt::sm90::qwen3_5_35b_a3b::bs1;

extern "C" {

int Qwen35A3bSglBridgeSampWords() { return kSampWords; }
int Qwen35A3bSglBridgeResWords() { return kResWords; }
int Qwen35A3bSglBridgeStepInArgsBytes() { return static_cast<int>(sizeof(StepInArgs)); }
int Qwen35A3bSglBridgeStepOutArgsBytes() { return static_cast<int>(sizeof(StepOutArgs)); }

// args: a StepInArgs image (Qwen35A3bSglBridgeStepInArgsBytes() bytes).
int Qwen35A3bSglStepInLaunch(void* step, void* samp, void* res, const void* args, void* stream) {
    StepInArgs a;
    memcpy(&a, args, sizeof(a));
    SglStepInKernel<<<1, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<int*>(step), static_cast<int*>(samp), static_cast<int*>(res), a);
    return static_cast<int>(cudaGetLastError());
}

// args: a StepOutArgs image (Qwen35A3bSglBridgeStepOutArgsBytes() bytes); n in [1, 64].
int Qwen35A3bSglStepOutLaunch(const void* args, void* stream) {
    StepOutArgs a;
    memcpy(&a, args, sizeof(a));
    if (a.n < 1 || a.n > 64) return static_cast<int>(cudaErrorInvalidValue);
    SglStepOutKernel<<<1, 320, 0, static_cast<cudaStream_t>(stream)>>>(a);
    return static_cast<int>(cudaGetLastError());
}

// conv_layers / temporal_layers: device int64 [layers] base addresses of each GDN layer's pool
// ([slots, ...] contiguous, slot strides in bytes, multiples of 16).
int Qwen35A3bSglTrackCopyLaunch(const void* conv_layers, long long conv_slot_bytes,
                                const void* temporal_layers, long long temporal_slot_bytes,
                                int layers, const void* mamba_map, int req, const void* track_idx,
                                int index, void* stream) {
    if (layers < 1 || conv_slot_bytes % 16 || temporal_slot_bytes % 16) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    SglTrackCopyKernel<<<dim3(layers, kCopyCtas), kCopyThreads, 0,
                         static_cast<cudaStream_t>(stream)>>>(
        static_cast<const long long*>(conv_layers), conv_slot_bytes,
        static_cast<const long long*>(temporal_layers), temporal_slot_bytes,
        static_cast<const int*>(mamba_map), req, static_cast<const long long*>(track_idx), index);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
