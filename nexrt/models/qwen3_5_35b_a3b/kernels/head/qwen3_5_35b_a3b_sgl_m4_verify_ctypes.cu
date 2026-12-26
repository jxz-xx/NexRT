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

// The M=4 verify sampler: the target's token after each verify row and the acceptance, on the
// four rows' logits shards (common/sgl_m4_round.cuh).
//
// Row j's token is drawn as the 1-row sampler's plain path draws the token of a step that consumes
// position L + j: z = logit / T, the Gumbel key z - log(-log(u)) with u from (seed, L + j + 1, id)
// (key = z when greedy), the best key over both ranks (ties to the lower id), with the same fixed
// reduction order (thread, warp, CTA order, rank 0 then rank 1) -- so a verify row samples exactly
// the token the 1-row step would sample from the same logits. Its log-probabilities: z - lse(z)
// and the original l - lse(l).
//
// Acceptance (thread 0 of the last CTA): with s_j the target token after row j and d_j = verify
// row j's token, A = 1 + the number of leading j with s_j == d_{j+1} (j < 3); predict[j] = s_j for
// j < A (s_j == d_{j+1} for j < A - 1; s_{A-1} is the bonus token). A fixed acceptance f >= 0
// (round word kRForceAccept, benchmarks) takes A = min(f, 3) + 1 and predict[j] = d_{j+1} for
// j < A - 1 whatever the target sampled, predict[A - 1] = s_{A-1}; the log-probabilities are those of
// the predicted tokens (the draft tokens' logits are traded with the other rank). The track row:
// the row whose GDN state reaches a multiple of the track interval (SGLang's spec-v2 rule
// L / I != (L + A) / I, row (L + A) / I * I - L - 1), else -1.
//
// Extended rounds (round word kRExtended: a request with top-k / top-p / min-p, top-N or token-id
// log-probabilities) draw each verify row with the 1-row extended sampler
// (head/qwen3_5_35b_a3b_sgl_sampler_ctypes.cu) inside the round graph: SglM4VerifyKernel leaves at
// once; the four row records (step records, common/sgl_m4_round.cuh m4_row_record_word: position
// L + j, so the keys (seed, L + j + 1, id) of the plain path; budget 1) are written before the round
// graph; the sampler runs once per row on
// logits row j with the request's sampling block (the token in kStepToken, both log-probabilities
// in kStepLastLogprob / kStepLastOrigLogprob, the top / token-id lists in its out_ext row) -- the
// exact 1-row filtered stream; SglM4ExtAcceptKernel then takes the acceptance as above. A row whose
// filtered draw declines (front past capacity: kStepNeedHost) ends the acceptance before it
// (A <= j: the committed rows stay exact); row 0 declining fails the round (status 16). In plain
// rounds the row records are done, so the sampler launches and the acceptance kernel are no-ops.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY m4
#endif

#include <cuda_runtime.h>

#include <cstdint>

#include "../common/pdl.cuh"
#include "../common/sgl_m4_round.cuh"
#include "../common/sgl_step.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {

constexpr int kRows = 248320 / 2;
constexpr int kVocab = 2 * kRows;
constexpr int kCtas = 128;
constexpr int kThreads = 256;
constexpr int kChunk = (kRows + kCtas - 1) / kCtas;  // 970
constexpr int kTupleWords = 8;
constexpr int kMaxSpins = 1 << 30;
constexpr int kWireWords = kRRows * kTupleWords + kRRows;  // 4 tuples + 3 draft logits (+1 pad)
constexpr int kInboxSlots = 64;
constexpr unsigned long long kInboxBytes = 2ull * kInboxSlots * 8ull;
constexpr unsigned kNoLogit = 0x7fc00001u;  // a NaN the owner never sends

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

// Fixed-order block reduce (valid in thread 0); scratch[8] is reused by the caller after a sync.
__device__ __forceinline__ Tuple block_reduce(Tuple t, Tuple* scratch) {
    t = warp_reduce(t);
    const int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) scratch[warp] = t;
    __syncthreads();
    Tuple r = tuple_identity();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) r = combine(r, scratch[w]);
    }
    __syncthreads();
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

__global__ __launch_bounds__(kThreads) void SglM4VerifyKernel(
    const float* logits, int* round, float* part, unsigned* __restrict__ arrive_ctr,
    const unsigned long long* __restrict__ ll_inbox, unsigned* __restrict__ it_ctr, int rank) {
    __shared__ Tuple scratch[kThreads / 32];
    __shared__ bool is_last;
    // PDL prologue: the request words (written by the round's step-in before the round).
    const int L = round[kRBase];
    const int extended = round[kRExtended];
    const float temperature = __int_as_float(round[kRTemperature]);
    const unsigned long long seed =
        (static_cast<unsigned long long>(static_cast<unsigned>(round[kRSeedHi])) << 32) |
        static_cast<unsigned>(round[kRSeedLo]);
    NEXRT_PDL_WAIT_AFTER(static_cast<unsigned>(L) ^ static_cast<unsigned>(extended) ^
                         __float_as_uint(temperature));
    NEXRT_PDL_TRIGGER();
    if (extended) return;  // the rows are drawn by the 1-row extended sampler (header)
    const bool greedy = !(temperature > 0.0f);

    Tuple t[kRRows];
    unsigned long long base[kRRows];
#pragma unroll
    for (int j = 0; j < kRRows; ++j) {
        t[j] = tuple_identity();
        base[j] = splitmix64(seed ^ splitmix64(static_cast<unsigned long long>(L + j + 1)));
    }
    const int row0 = blockIdx.x * kChunk;
    const int row1 = min(row0 + kChunk, kRows);
    for (int r = row0 + threadIdx.x; r < row1; r += kThreads) {
        float l[kRRows];
#pragma unroll
        for (int j = 0; j < kRRows; ++j) l[j] = logits[static_cast<size_t>(j) * kRows + r];
        const int id = rank * kRows + r;
#pragma unroll
        for (int j = 0; j < kRRows; ++j) {
            const float z = greedy ? l[j] : l[j] / temperature;
            const float key = greedy ? z : gumbel_key(base[j], id, z);
            t[j] = combine(t[j], Tuple{z, 1.0f, key, z, id, l[j], 1.0f, l[j]});
        }
    }
#pragma unroll
    for (int j = 0; j < kRRows; ++j) {
        const Tuple c = block_reduce(t[j], scratch);
        if (threadIdx.x == 0) {
            float* p = part + (static_cast<size_t>(j) * kCtas + blockIdx.x) * kTupleWords;
            p[0] = c.m;
            p[1] = c.s;
            p[2] = c.key;
            p[3] = c.z;
            p[4] = __int_as_float(c.id);
            p[5] = c.m1;
            p[6] = c.s1;
            p[7] = c.l;
        }
    }
    if (threadIdx.x == 0) {
        __threadfence();
        is_last = atomicAdd(arrive_ctr, 1u) == kCtas - 1;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    Tuple mine[kRRows];
#pragma unroll
    for (int j = 0; j < kRRows; ++j) {
        Tuple a = tuple_identity();
        if (threadIdx.x < kCtas) {
            const volatile float* p =
                part + (static_cast<size_t>(j) * kCtas + threadIdx.x) * kTupleWords;
            a = {p[0], p[1], p[2], p[3], __float_as_int(p[4]), p[5], p[6], p[7]};
        }
        mine[j] = block_reduce(a, scratch);
    }
    // The trade with the other rank: thread i < kWireWords sends and polls word i.
    __shared__ unsigned w_s[kWireWords], v_s[kWireWords];
    __shared__ int bad_s;
    if (threadIdx.x == 0) {
        arrive_ctr[0] = 0u;
        bad_s = 0;
#pragma unroll
        for (int j = 0; j < kRRows; ++j) {
            const Tuple& c = mine[j];
            w_s[j * 8 + 0] = __float_as_uint(c.m);
            w_s[j * 8 + 1] = __float_as_uint(c.s);
            w_s[j * 8 + 2] = __float_as_uint(c.key);
            w_s[j * 8 + 3] = __float_as_uint(c.z);
            w_s[j * 8 + 4] = static_cast<unsigned>(c.id);
            w_s[j * 8 + 5] = __float_as_uint(c.m1);
            w_s[j * 8 + 6] = __float_as_uint(c.s1);
            w_s[j * 8 + 7] = __float_as_uint(c.l);
            // the draft tokens' logits this rank owns (row j holds d_{j+1})
            unsigned dl = kNoLogit;
            if (j < kRRows - 1) {
                const int d = round[kRVerify + j + 1];
                if (d >= rank * kRows && d < (rank + 1) * kRows) {
                    dl = __float_as_uint(logits[static_cast<size_t>(j) * kRows + d - rank * kRows]);
                }
            }
            w_s[kRRows * kTupleWords + j] = dl;
        }
    }
    __syncthreads();
    const unsigned epoch = it_ctr[0];
    const unsigned tag = epoch + 1u, parity = epoch & 1u;
    if (threadIdx.x < kWireWords) {
        const int i = threadIdx.x;
        const unsigned long long peer = ll_inbox[1 - rank] + parity * (kInboxSlots * 8ull);
        const unsigned long long own = ll_inbox[rank] + parity * (kInboxSlots * 8ull);
        ll_store(peer + i * 8ull, w_s[i], tag);
        unsigned long long pk = ll_load(own + i * 8ull);
        int spins = 0;
        while (static_cast<unsigned>(pk >> 32) != tag) {
            if (++spins > kMaxSpins) {
                atomicOr(&bad_s, 1);
                break;
            }
            pk = ll_load(own + i * 8ull);
        }
        v_s[i] = static_cast<unsigned>(pk & 0xffffffffull);
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    it_ctr[0] = tag;
    int bad = bad_s;
    unsigned dl[kRRows], v[kWireWords];
#pragma unroll
    for (int i = 0; i < kWireWords; ++i) v[i] = v_s[i];
#pragma unroll
    for (int j = 0; j < kRRows; ++j) dl[j] = w_s[kRRows * kTupleWords + j];

    int s[kRRows];
    float lse[kRRows], lse1[kRRows], zs[kRRows], ls[kRRows];
#pragma unroll
    for (int j = 0; j < kRRows; ++j) {
        const Tuple o{__uint_as_float(v[j * 8 + 0]), __uint_as_float(v[j * 8 + 1]),
                      __uint_as_float(v[j * 8 + 2]), __uint_as_float(v[j * 8 + 3]),
                      static_cast<int>(v[j * 8 + 4]), __uint_as_float(v[j * 8 + 5]),
                      __uint_as_float(v[j * 8 + 6]), __uint_as_float(v[j * 8 + 7])};
        const Tuple g = rank == 0 ? combine(mine[j], o) : combine(o, mine[j]);
        s[j] = g.id;
        lse[j] = g.m + logf(g.s);
        lse1[j] = g.m1 + logf(g.s1);
        zs[j] = g.z;
        ls[j] = g.l;
        bad |= !isfinite(g.key) || g.id < 0 || g.id >= kVocab;
    }
    const int force = round[kRForceAccept];
    int A = 1;
    if (force >= 0) {
        A = min(force, kRRows - 1) + 1;
    } else {
        while (A < kRRows && s[A - 1] == round[kRVerify + A]) ++A;
    }
    int status = round[kRStatus];
    if (bad) status |= 2;
#pragma unroll
    for (int j = 0; j < kRRows; ++j) {
        int tok = 0;
        float lp = 0.0f, olp = 0.0f;
        if (j < A) {
            const bool own_draw = j == A - 1 || force < 0;
            if (own_draw) {
                tok = s[j];
                lp = zs[j] - lse[j];
                olp = greedy ? lp : ls[j] - lse1[j];
            } else {  // a forced draft token: its logit from the owner rank
                tok = round[kRVerify + j + 1];
                const unsigned bits = dl[j] != kNoLogit ? dl[j] : v[kRRows * kTupleWords + j];
                const float l = __uint_as_float(bits);
                const float z = greedy ? l : l / temperature;
                lp = z - lse[j];
                olp = greedy ? lp : l - lse1[j];
                if (bits == kNoLogit) status |= 4;
            }
            if (!isfinite(lp) || !isfinite(olp)) status |= 2;
        }
        round[kRPredict + j] = tok;
        round[kRLogprob + j] = __float_as_int(lp);
        round[kROrigLogprob + j] = __float_as_int(olp);
    }
    const int I = round[kRTrackInterval];
    int track = -1;
    if (I > 0 && round[kRTrackSlot] >= 0 && L / I != (L + A) / I) track = (L + A) / I * I - L - 1;
    round[kRAccept] = A;
    round[kRTrackStep] = track;
    round[kRStatus] = status;
}

// The acceptance of an extended round (one thread; see the header). A no-op in plain rounds.
__global__ void SglM4ExtAcceptKernel(int* round, const int* rows) {
    NEXRT_PDL_WAIT();
    NEXRT_PDL_TRIGGER();
    if (threadIdx.x != 0 || !round[kRExtended]) return;
    int s[kRRows];
    bool drawn[kRRows];
    float lp[kRRows], olp[kRRows];
    int status = round[kRStatus];
#pragma unroll
    for (int j = 0; j < kRRows; ++j) {
        const int* r = rows + j * kStepWords;
        drawn[j] = r[kStepEmitted] == 1 && r[kStepStatus] == 0 && r[kStepNeedHost] == 0;
        if (r[kStepStatus] != 0) status |= 2;  // a sampler failure (not a decline)
        s[j] = r[kStepToken];
        lp[j] = __int_as_float(r[kStepLastLogprob]);
        olp[j] = __int_as_float(r[kStepLastOrigLogprob]);
    }
    if (!drawn[0]) status |= rows[kStepNeedHost] ? 16 : 2;
    const int force = round[kRForceAccept];
    int A = 1;
    if (force >= 0) {  // benchmarks: forced draft rows carry log-probability 0
        A = min(force, kRRows - 1) + 1;
        while (A > 1 && !drawn[A - 1]) --A;
    } else {
        while (A < kRRows && drawn[A] && s[A - 1] == round[kRVerify + A]) ++A;
    }
#pragma unroll
    for (int j = 0; j < kRRows; ++j) {
        int tok = 0;
        float l = 0.0f, o = 0.0f;
        if (j < A) {
            if (j == A - 1 || force < 0) {
                tok = s[j];
                l = lp[j];
                o = olp[j];
            } else {
                tok = round[kRVerify + j + 1];
            }
        }
        round[kRPredict + j] = tok;
        round[kRLogprob + j] = __float_as_int(l);
        round[kROrigLogprob + j] = __float_as_int(o);
    }
    const int L = round[kRBase];
    const int I = round[kRTrackInterval];
    int track = -1;
    if (I > 0 && round[kRTrackSlot] >= 0 && L / I != (L + A) / I) track = (L + A) / I * I - L - 1;
    round[kRAccept] = A;
    round[kRTrackStep] = track;
    round[kRStatus] = status;
}

}  // namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
using namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY;

extern "C" {

long long Qwen35A3bSglM4VerifyInboxBytes() { return static_cast<long long>(kInboxBytes); }
int Qwen35A3bSglM4VerifyPartFloats() { return kRRows * kCtas * kTupleWords; }

// logits fp32 [4][124160]; round int32[64]; part fp32 [Qwen35A3bSglM4VerifyPartFloats()];
// arrive_ctr uint32 [1] (zeroed once); ll_inbox int64 [2]; it_ctr uint32 [1] (zeroed once).
int Qwen35A3bSglM4VerifyLaunch(const void* logits, void* round, void* part, void* arrive_ctr,
                               const void* ll_inbox, void* it_ctr, int rank, int pdl,
                               void* stream) {
    if (rank < 0 || rank > 1) return static_cast<int>(cudaErrorInvalidValue);
    return static_cast<int>(NexrtLaunchKernel(
        pdl != 0, dim3(kCtas), dim3(kThreads), 0, static_cast<cudaStream_t>(stream),
        SglM4VerifyKernel, static_cast<const float*>(logits), static_cast<int*>(round),
        static_cast<float*>(part), static_cast<unsigned*>(arrive_ctr),
        static_cast<const unsigned long long*>(ll_inbox), static_cast<unsigned*>(it_ctr), rank));
}

// The acceptance of an extended round after the four row-sampler launches (no-op otherwise).
int Qwen35A3bSglM4ExtAcceptLaunch(void* round, const void* rows, int pdl, void* stream) {
    return static_cast<int>(NexrtLaunchKernel(pdl != 0, dim3(1), dim3(32), 0,
                                              static_cast<cudaStream_t>(stream),
                                              SglM4ExtAcceptKernel, static_cast<int*>(round),
                                              static_cast<const int*>(rows)));
}

}  // extern "C"
