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

// Full-vocabulary sampler of the M-row step (M = 2..4; rows n = 0..M-1 are M requests,
// common/sgl_bm.cuh): the 1-row sampler's plain path (sgl_sampler: greedy or the Gumbel-max draw
// from softmax(logits / T), both log-probability variants, the record update) for the M rows in
// ONE launch -- grid (128 vocabulary CTAs, M rows): row n's CTAs scan logits row n with record
// rec[n]'s temperature, seed and position, its last CTA reduces them in CTA order and trades the
// rank tuple with the other rank through row n's LL slots. The same expressions as the 1-row plain
// path, so each row's token, log-probabilities and record are bitwise those of the 1-row sampler on
// the same logits. The extended path (top-k / top-p / min-p, top-N, token-id log-probabilities) is
// not here: such batches run the 1-row step graph per request (sgl_engine.step_batch).
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bm
#endif

#include <cuda_runtime.h>

#include <cstdint>

#include "../common/pdl.cuh"
#include "../common/sgl_bm.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
constexpr int kRows = 248320 / 2;  // this rank's vocabulary rows
constexpr int kSampleCtas = 128;
constexpr int kSampleThreads = 256;
constexpr int kChunk = (kRows + kSampleCtas - 1) / kSampleCtas;  // 970
constexpr int kTupleWords = 8;                                   // m, s, key, z, id, m1, s1, l
constexpr int kMaxSpins = 1 << 30;
// LL inbox per rank: [2 parities][M rows][8 slots] packets [payload | tag].
constexpr int kRowSlots = 8;
template <int M>
constexpr unsigned long long kSampleInboxBytes = 2ull * M * kRowSlots * 8;
template <int M>
constexpr int kPartWords = M * kSampleCtas * kTupleWords;  // [row][CTA][tuple]

__device__ __forceinline__ unsigned long long splitmix64(unsigned long long z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

__device__ __forceinline__ float gumbel_key(unsigned long long base, int id, float z) {
    const unsigned long long h = splitmix64(base + static_cast<unsigned long long>(id));
    const float u = (static_cast<float>(h >> 41) + 0.5f) * (1.0f / 8388608.0f);
    return z - logf(-logf(u));
}

struct Tuple {
    float m, s, key, z;
    int id;
    float m1, s1, l;
};

__device__ __forceinline__ Tuple tuple_identity() {
    return {-INFINITY, 0.0f, -INFINITY, 0.0f, 0x7fffffff, -INFINITY, 0.0f, 0.0f};
}

__device__ __forceinline__ void lse_combine(float am, float as, float bm, float bs, float& m,
                                            float& s) {
    m = fmaxf(am, bm);
    const float ea = am == -INFINITY ? 0.0f : as * expf(am - m);
    const float eb = bm == -INFINITY ? 0.0f : bs * expf(bm - m);
    s = ea + eb;
}

__device__ __forceinline__ Tuple combine(const Tuple& a, const Tuple& b) {
    Tuple r;
    lse_combine(a.m, a.s, b.m, b.s, r.m, r.s);
    lse_combine(a.m1, a.s1, b.m1, b.s1, r.m1, r.s1);
    const bool take_b = b.key > a.key || (b.key == a.key && b.id < a.id);
    r.key = take_b ? b.key : a.key;
    r.z = take_b ? b.z : a.z;
    r.id = take_b ? b.id : a.id;
    r.l = take_b ? b.l : a.l;
    return r;
}

__device__ __forceinline__ Tuple shfl_xor(const Tuple& t, int offset) {
    Tuple o;
    o.m = __shfl_xor_sync(0xffffffffu, t.m, offset);
    o.s = __shfl_xor_sync(0xffffffffu, t.s, offset);
    o.key = __shfl_xor_sync(0xffffffffu, t.key, offset);
    o.z = __shfl_xor_sync(0xffffffffu, t.z, offset);
    o.id = __shfl_xor_sync(0xffffffffu, t.id, offset);
    o.m1 = __shfl_xor_sync(0xffffffffu, t.m1, offset);
    o.s1 = __shfl_xor_sync(0xffffffffu, t.s1, offset);
    o.l = __shfl_xor_sync(0xffffffffu, t.l, offset);
    return o;
}

__device__ __forceinline__ Tuple warp_reduce(Tuple t) {
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const Tuple o = shfl_xor(t, offset);
        t = (threadIdx.x & offset) ? combine(o, t) : combine(t, o);
    }
    return t;
}

__device__ __forceinline__ Tuple block_reduce(Tuple t, Tuple* scratch) {
    t = warp_reduce(t);
    const int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) scratch[warp] = t;
    __syncthreads();
    Tuple r = tuple_identity();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int w = 0; w < kSampleThreads / 32; ++w) r = combine(r, scratch[w]);
    }
    return r;
}

__device__ __forceinline__ void ll_store(unsigned long long address, unsigned payload,
                                         unsigned tag) {
    const unsigned long long v = (static_cast<unsigned long long>(tag) << 32) | payload;
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(address), "l"(v) : "memory");
}

__device__ __forceinline__ unsigned long long ll_load(unsigned long long address) {
    unsigned long long v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(address) : "memory");
    return v;
}

template <int M>
__global__ __launch_bounds__(kSampleThreads) void SglBmSampleKernel(
    float* logits, int* rec, int* __restrict__ out_token, float* __restrict__ out_logprob,
    int out_capacity, float* part, unsigned* __restrict__ arrive_ctr,
    const unsigned long long* __restrict__ ll_inbox, unsigned* __restrict__ it_ctr, int rank) {
    __shared__ Tuple scratch[kSampleThreads / 32];
    __shared__ bool is_last;
    const int row = blockIdx.y;
    int* step = rec + row * kStepWords;
    float* lg = logits + static_cast<size_t>(row) * kRows;
    float* prow = part + row * (kSampleCtas * kTupleWords);
    // PDL prologue: the request words (written before the graph).
    const int done = step[kStepDone];
    const int pos = step[kStepPos];
    const float temperature = __int_as_float(step[kStepTemperature]);
    const unsigned long long seed =
        (static_cast<unsigned long long>(static_cast<unsigned>(step[kStepSeedHi])) << 32) |
        static_cast<unsigned>(step[kStepSeedLo]);
    const int min_new = step[kStepMinNew];
    NEXRT_PDL_WAIT_AFTER(static_cast<unsigned>(done) ^ static_cast<unsigned>(pos) ^
                         __float_as_uint(temperature) ^ static_cast<unsigned>(min_new));
    NEXRT_PDL_TRIGGER();
    if (done) return;
    if (min_new & kMinNewCountMask) {  // min_new_tokens owed: mask this CTA's rows before any read
        const int m0 = blockIdx.x * kChunk;
        mask_min_new_rows(lg, step, min_new, rank * kRows, m0, min(m0 + kChunk, kRows));
        __syncthreads();
    }
    const bool greedy = !(temperature > 0.0f);
    const unsigned long long base =
        splitmix64(seed ^ splitmix64(static_cast<unsigned long long>(pos + 1)));

    Tuple t = tuple_identity();
    const int row0 = blockIdx.x * kChunk;
    const int row1 = min(row0 + kChunk, kRows);
    const int r0 = row0 + threadIdx.x;
    float la = r0 < row1 ? lg[r0] : 0.0f;
    float lb = r0 + kSampleThreads < row1 ? lg[r0 + kSampleThreads] : 0.0f;
    float lc = r0 + 2 * kSampleThreads < row1 ? lg[r0 + 2 * kSampleThreads] : 0.0f;
    float ld = r0 + 3 * kSampleThreads < row1 ? lg[r0 + 3 * kSampleThreads] : 0.0f;
    for (int r = r0; r < row1; r += kSampleThreads) {
        const float l = la;
        la = lb;
        lb = lc;
        lc = ld;
        const int id = rank * kRows + r;
        const float z = greedy ? l : l / temperature;
        const float key = greedy ? z : gumbel_key(base, id, z);
        Tuple e{z, 1.0f, key, z, id, l, 1.0f, l};
        t = combine(t, e);
    }
    Tuple c = block_reduce(t, scratch);
    if (threadIdx.x == 0) {
        float* p = prow + blockIdx.x * kTupleWords;
        p[0] = c.m;
        p[1] = c.s;
        p[2] = c.key;
        p[3] = c.z;
        p[4] = __int_as_float(c.id);
        p[5] = c.m1;
        p[6] = c.s1;
        p[7] = c.l;
        __threadfence();
        is_last = atomicAdd(&arrive_ctr[row], 1u) == kSampleCtas - 1;
    }
    __syncthreads();
    if (!is_last) return;

    __threadfence();
    Tuple a = tuple_identity();
    if (threadIdx.x < kSampleCtas) {
        const volatile float* p = prow + threadIdx.x * kTupleWords;
        a = {p[0], p[1], p[2], p[3], __float_as_int(p[4]), p[5], p[6], p[7]};
    }
    __syncthreads();
    Tuple mine = block_reduce(a, scratch);
    if (threadIdx.x != 0) return;
    arrive_ctr[row] = 0u;

    const unsigned epoch = it_ctr[row];
    const unsigned tag = epoch + 1u;
    const unsigned parity = epoch & 1u;
    const unsigned w[kTupleWords] = {__float_as_uint(mine.m),        __float_as_uint(mine.s),
                                     __float_as_uint(mine.key),      __float_as_uint(mine.z),
                                     static_cast<unsigned>(mine.id), __float_as_uint(mine.m1),
                                     __float_as_uint(mine.s1),       __float_as_uint(mine.l)};
    const unsigned long long off = ((parity * M + row) * kRowSlots) * 8ull;
    const unsigned long long peer = ll_inbox[1 - rank] + off;
    const unsigned long long own = ll_inbox[rank] + off;
#pragma unroll
    for (int i = 0; i < kTupleWords; ++i) ll_store(peer + i * 8ull, w[i], tag);
    unsigned v[kTupleWords];
    int bad = 0;
#pragma unroll
    for (int i = 0; i < kTupleWords; ++i) {
        unsigned long long pk = ll_load(own + i * 8ull);
        int spins = 0;
        while (static_cast<unsigned>(pk >> 32) != tag) {
            if (++spins > kMaxSpins) {
                bad = 1;
                break;
            }
            pk = ll_load(own + i * 8ull);
        }
        v[i] = static_cast<unsigned>(pk & 0xffffffffull);
    }
    it_ctr[row] = tag;
    const Tuple other{__uint_as_float(v[0]), __uint_as_float(v[1]),  __uint_as_float(v[2]),
                      __uint_as_float(v[3]), static_cast<int>(v[4]), __uint_as_float(v[5]),
                      __uint_as_float(v[6]), __uint_as_float(v[7])};
    const Tuple g = rank == 0 ? combine(mine, other) : combine(other, mine);

    const int n = step[kStepEmitted];
    const int token = g.id;
    const float logprob = g.z - (g.m + logf(g.s));
    const float orig_logprob = greedy ? logprob : g.l - (g.m1 + logf(g.s1));
    if (bad || !isfinite(g.key) || !isfinite(logprob) || !isfinite(orig_logprob) || token < 0 ||
        token >= 2 * kRows || n >= out_capacity) {
        step[kStepStatus] = bad ? 1 : 2;
        step[kStepDone] = 1;
        return;
    }
    out_token[n] = token;
    out_logprob[n] = logprob;
    min_new_count_down(step);
    const int budget = step[kStepBudget] - 1;
    bool stop = budget <= 0;
    const int num_stop = min(step[kStepNumStop], kStepMaxStop);
    for (int j = 0; j < num_stop; ++j) stop |= token == step[kStepStopIds + j];
    step[kStepEmitted] = n + 1;
    step[kStepToken] = token;
    step[kStepPos] = pos + 1;
    step[kStepBudget] = budget;
    step[kStepLastLogprob] = __float_as_int(logprob);
    step[kStepLastOrigLogprob] = __float_as_int(orig_logprob);
    if (stop) step[kStepDone] = 1;
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

extern "C" {
// The step's row count m: 2, 3 or 4 (-1 / cudaErrorInvalidValue otherwise).
long long Qwen35A3bSglBmSampleInboxBytes(int m) {
    long long bytes = -1;
    bm_dispatch(m, [&](auto mc) {
        bytes = static_cast<long long>(kSampleInboxBytes<decltype(mc)::value>);
        return cudaSuccess;
    });
    return bytes;
}

int Qwen35A3bSglBmSamplePartWords(int m) {
    int words = -1;
    bm_dispatch(m, [&](auto mc) {
        words = kPartWords<decltype(mc)::value>;
        return cudaSuccess;
    });
    return words;
}

// logits fp32 [4][124160] (rows 0..m-1 sampled; a min_new_tokens row gets -inf at its masked ids);
// rec int32 [4][32] (rows 0..m-1 updated); out_token int32 / out_logprob fp32 [out_capacity] (row n
// emits at rec[n] emitted); part fp32 [Qwen35A3bSglBmSamplePartWords(m)]; arrive_ctr uint32 [m] and
// it_ctr uint32 [m] (zeroed once, never reset); ll_inbox uint64 [2] (both ranks' inboxes,
// Qwen35A3bSglBmSampleInboxBytes(m) each).
int Qwen35A3bSglBmSampleLaunch(int m, void* logits, void* rec, void* out_token, void* out_logprob,
                               int out_capacity, void* part, void* arrive_ctr, const void* ll_inbox,
                               void* it_ctr, int rank, int pdl, void* stream) {
    if (rank < 0 || rank > 1) return static_cast<int>(cudaErrorInvalidValue);
    return static_cast<int>(bm_dispatch(m, [&](auto mc) {
        constexpr int M = decltype(mc)::value;
        return NexrtLaunchKernel(
            pdl != 0, dim3(kSampleCtas, M), dim3(kSampleThreads), 0,
            static_cast<cudaStream_t>(stream), SglBmSampleKernel<M>, static_cast<float*>(logits),
            static_cast<int*>(rec), static_cast<int*>(out_token), static_cast<float*>(out_logprob),
            out_capacity, static_cast<float*>(part), static_cast<unsigned*>(arrive_ctr),
            static_cast<const unsigned long long*>(ll_inbox), static_cast<unsigned*>(it_ctr), rank);
    }));
}
}
