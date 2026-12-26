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

// Full-vocabulary sampler of the SGLang-pool decode graph (TP=2, vocabulary-parallel logits):
// greedy (temperature 0) or exact sampling from softmax(logits / T) by the Gumbel-max rule, the
// sampled token's log-probability log softmax(logits / T)[token] (log_softmax(logits) for greedy:
// SGLang's default logprob) and its log softmax(logits)[token] before the temperature (SGLang's
// SGLANG_RETURN_ORIGINAL_LOGPROB variant), and the step-record update (common/sgl_step.cuh) with
// the burst stop.
//
// One kernel, kSampleCtas CTAs over this rank's 124160 logits (fp32 values of bf16-rounded
// logits). Thread i of CTA c scans the fixed elements c * chunk + i, i + 256, ...: z = logit / T,
// online (max, sum exp) of z and of the logit, and the best key = z + G (G = -log(-log(u)), u a
// counter-based uniform of (seed, position, token id); key = z for greedy), ties to the lower token
// id. Fixed shuffle trees reduce the CTA; the last CTA to arrive reduces the CTA partials in CTA
// order, then trades its rank tuple with the other rank through an LL inbox and combines rank 0 then
// rank 1 -- the same expressions on both ranks, so the token, log-probabilities and record are
// identical.
//
// Emission (once per step, while the record is not done): out_token / out_logprob [emitted] =
// token / log-probability, token := token, S := S + 1, budget -= 1; done := (token is a stop id or
// the budget is exhausted). A done record makes the kernel a no-op.
//
// Extended path (SampleExtended), chosen by the per-burst sampling block `samp` (read in the
// prologue). Its own compact copy of the plain path's scan and reductions (the same expressions,
// so bitwise the same tuples; the scan also leaves the CTA's logits and keys in shared memory) and
// three phases: per CTA before the arrival (CtaExtended), in the last CTA (LastExtended), and a
// second round (Round2Worker, and the last CTA as collector). The plain path's code is its own, so
// a request that asks for none of this pays nothing for it.
//  * top-k / top-p / min-p with SGLang's sort-based rule. Order the tokens by z (descending, ties
//    to the lower id); token j is kept iff its rank < top_k, the probability mass of the tokens
//    ahead of it <= top_p, and p_j >= min_p * p_max. The draw is from softmax(z) restricted to the
//    kept tokens. The kept tokens are a prefix of the order, and the Gumbel-max winner over a
//    prefix is the prefix's last token on the FRONT: the tokens whose key beats (ties to the lower
//    id) the key of every token ahead of them. The front holds ~ln V tokens for flat logits, a
//    handful in practice.
//    Round 1: each CTA's front (records among its candidates: the tokens whose key beats the key of
//    its first token and that are not past its best key), the last CTA's rank front (the same over
//    the CTA fronts) and, after the rank exchange, the global front (the same on both ranks).
//    Round 2 (top-k or top-p): the last CTA broadcasts the global front in LL packets; every CTA
//    counts the tokens and sums exp(z - m) ahead of each front token into integer accumulators
//    (counts, and masses in 2^-40 fixed point: exact, so independent of the CTA order); the last
//    CTA collects them, trades the rank totals with the other rank and takes the last front token
//    with count < top_k, mass <= top_p * sum and exp(z - m) >= min_p.
//    min-p alone settles in round 1. A front past its capacity makes the step decline
//    (kStepNeedHost, done, nothing emitted); the host then draws by the same rule from the copy of
//    the logits the step leaves in `ext`.
//  * top-N log-probabilities (N <= kTopMax): the first N tokens of the z order, as 34-bit keys (the
//    bf16 code of the logit, then the id; the logits are bf16 values): a bitonic sort per warp,
//    bitonic merge trees per CTA (8 warp lists) and per rank (128 CTA lists), one merge across
//    ranks; both log-probability variants.
//  * token-id log-probabilities (<= kTidMax ids): from the owner rank's logits.
// The log-probabilities stay those of softmax(z) before the filters (SGLang returns log(probs)
// before top-k / top-p / min-p) and of softmax(logits) for the original variant.
#ifndef NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY
#define NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY bs1
#endif

#include <cuda_runtime.h>

#include <cstdint>

#include "../common/pdl.cuh"
#include "../common/sgl_step.cuh"

namespace nexrt::sm90::qwen3_5_35b_a3b::NEXRT_QWEN3_5_35B_A3B_KERNEL_FAMILY {
constexpr int kRows = 248320 / 2;  // this rank's vocabulary rows
constexpr int kVocab = 2 * kRows;
constexpr int kSampleCtas = 128;
constexpr int kSampleThreads = 256;
constexpr int kWarps = kSampleThreads / 32;
constexpr int kChunk = (kRows + kSampleCtas - 1) / kSampleCtas;             // 970
constexpr int kPerThread = (kChunk + kSampleThreads - 1) / kSampleThreads;  // 4
constexpr int kTupleWords = 8;  // m, s, key, z, id, m1, s1, l
constexpr int kMaxSpins = 1 << 30;
// LL inbox: per parity kInboxSlots packets [payload | tag]; the plain exchange uses slots 0 .. 7,
// the extended path round 1 at [0, kRWords) and round 2 at [kX2Base, kX2Base + kX2Words).
constexpr int kInboxSlots = 512;
constexpr unsigned long long kSampleInboxBytes = 2ull * kInboxSlots * 8;  // [2 parities][slots]

// Extended path capacities.
constexpr int kFrontCap = 32;    // front tokens per CTA, per rank, overall
constexpr int kCandCap = 1024;   // front candidates per CTA (never fills: 970 tokens) / rank
constexpr int kSmallFront = 64;  // up to this many candidates: pairwise front; else sort + scan
constexpr int kTopMax = 32;      // top log-probabilities per token
constexpr int kTidMax = 32;      // token-id log-probabilities per token
// The sampling block (int32 words, written by the host per burst).
constexpr int kSampTopK = 0;    // keep the top_k most probable tokens (<= 0 or >= vocabulary: off)
constexpr int kSampTopP = 1;    // float bits; keep the mass-<= top_p prefix (outside (0, 1): off)
constexpr int kSampMinP = 2;    // float bits; keep p >= min_p * p_max (<= 0: off)
constexpr int kSampTopN = 3;    // top log-probabilities per token (0 .. kTopMax)
constexpr int kSampNumTid = 4;  // token-id log-probabilities per token (0 .. kTidMax)
constexpr int kSampFrontCap = 5;  // test knob: a smaller front capacity (0: kFrontCap)
constexpr int kSampTids = 8;      // the token ids
constexpr int kSampWords = kSampTids + kTidMax;
// `part` (fp32 words): the CTA tuples (stride kTupleWords, both paths), then the extended path's
// CTA partials (stride kXpStride): the front count (> capacity: overflow), the front (z, key, id,
// logit), the top list (64-bit keys, descending; see top_key).
constexpr int kPartExt = kSampleCtas * kTupleWords;
constexpr int kXpFrontN = 0;
constexpr int kXpFront = 4;
constexpr int kXpTop = kXpFront + 4 * kFrontCap;
constexpr int kXpStride = kXpTop + 2 * kTopMax;  // 196
constexpr int kPartWords = kPartExt + kSampleCtas * kXpStride;
static_assert(kPartExt % 4 == 0 && kXpStride % 4 == 0 && kXpTop % 2 == 0, "partial layout");
// Round-1 rank exchange words: the tuple, the front count (> capacity: overflow), the front (z,
// key, id, logit), the top list (keys), the logits of the token ids (owner rank; 0 elsewhere).
constexpr int kRFrontN = 8;
constexpr int kRFront = 12;
constexpr int kRTop = kRFront + 4 * kFrontCap;
constexpr int kRTid = kRTop + 2 * kTopMax;
constexpr int kRWords = kRTid + kTidMax;  // 236
constexpr int kX2Base = 320;
constexpr int kX2Words = 3 * kFrontCap;
static_assert(kRWords <= kX2Base && kX2Base + kX2Words <= kInboxSlots, "inbox layout");
// `ext` (int32 words): the round-2 arrival counter, the round-2 broadcast (LL packets: the global
// front size (-1: no round 2), the max z, the front's z and ids), the round-2 accumulators (count
// u32 and 2^-40 fixed-point mass u64 per front token; cleared after use), the fallback copy of
// this rank's logits.
constexpr int kXArr2 = 0;
constexpr int kXBc = 2;
constexpr int kBcWords = 2 + 2 * kFrontCap;
constexpr int kXAccC = kXBc + 2 * kBcWords;
constexpr int kXAccM = 168;
constexpr int kXL = 256;
constexpr int kExtWords = kXL + kRows;
static_assert(kXAccC + kFrontCap <= kXAccM && kXAccM % 2 == 0 && kXAccM + 2 * kFrontCap <= kXL,
              "ext layout");
// Per-step extended outputs (int32 words): top ids, top log-probabilities, top original
// log-probabilities, token-id log-probabilities, token-id original log-probabilities.
constexpr int kOutTopId = 0;
constexpr int kOutTopLp = kTopMax;
constexpr int kOutTopOlp = 2 * kTopMax;
constexpr int kOutTidLp = 3 * kTopMax;
constexpr int kOutTidOlp = 3 * kTopMax + kTidMax;
constexpr int kOutExtWords = 3 * kTopMax + 2 * kTidMax;  // 160
// Shared pool of the extended path: [front candidates | record flags] or the top lists (8 warp
// lists per CTA, 128 CTA lists in the last CTA), keys.
constexpr int kPoolBytes = kSampleCtas * kTopMax * 8;  // 32 KiB
// The scan's stash of this CTA's logits and keys sits in the pool past the CTA phase's candidates
// and record flags (the last CTA's top lists overwrite it later).
constexpr int kPoolStash = kCandCap * 20;
static_assert(kPoolStash + 2 * kChunk * 4 <= kPoolBytes, "pool");

__device__ __forceinline__ unsigned long long splitmix64(unsigned long long z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// Running reduction state: (m, s) = (max z, sum exp(z - m)); (m1, s1) the same over the logits
// (temperature 1); the best (key, id) and its z and logit l.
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

// Lane-symmetric fold: every lane ends with the same value, combined in a fixed pairing.
__device__ __forceinline__ Tuple warp_reduce(Tuple t) {
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const Tuple o = shfl_xor(t, offset);
        // Order the pair by lane so both partners compute combine(lower, upper) bit-identically.
        t = (threadIdx.x & offset) ? combine(o, t) : combine(t, o);
    }
    return t;
}

// Fixed-order block reduce of one Tuple per thread (8 warps); the result is valid in thread 0.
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

// ------------------------------------------------------------------ extended path
// A token: z (logit / T), Gumbel key, id, logit.
struct Ent {
    float z, key;
    int id;
    float l;
};

__device__ __forceinline__ Ent ent_none() { return {-INFINITY, -INFINITY, 0x7fffffff, 0.0f}; }
__device__ __forceinline__ bool is_none(const Ent& e) { return e.id == 0x7fffffff; }

// z order: a ahead of b (z descending, ties to the lower id). A strict total order on tokens.
__device__ __forceinline__ bool z_ahead(const Ent& a, const Ent& b) {
    return a.z > b.z || (a.z == b.z && a.id < b.id);
}

// key order: a beats b (the Gumbel-max rule of the plain path: key, ties to the lower id).
__device__ __forceinline__ bool k_beats(const Ent& a, const Ent& b) {
    return a.key > b.key || (a.key == b.key && a.id < b.id);
}

__device__ __forceinline__ Ent ent_shfl_xor(const Ent& e, int offset) {
    Ent o;
    o.z = __shfl_xor_sync(0xffffffffu, e.z, offset);
    o.key = __shfl_xor_sync(0xffffffffu, e.key, offset);
    o.id = __shfl_xor_sync(0xffffffffu, e.id, offset);
    o.l = __shfl_xor_sync(0xffffffffu, e.l, offset);
    return o;
}

__device__ __forceinline__ Ent ent_shfl_up(const Ent& e, int offset) {
    Ent o;
    o.z = __shfl_up_sync(0xffffffffu, e.z, offset);
    o.key = __shfl_up_sync(0xffffffffu, e.key, offset);
    o.id = __shfl_up_sync(0xffffffffu, e.id, offset);
    o.l = __shfl_up_sync(0xffffffffu, e.l, offset);
    return o;
}

// The top-list key of a token: the logit's bf16 code mapped to unsigned order, then the id
// reversed, so a larger key is ahead in z order (z = logit / T keeps the logits' order; the logits
// are bf16 values). 0 = no token. Distinct tokens have distinct keys.
__device__ __forceinline__ unsigned long long top_key(float l, int id) {
    const unsigned b = __float_as_uint(l) >> 16;
    const unsigned mono = (b & 0x8000u) ? (~b & 0xffffu) : (b | 0x8000u);
    return (static_cast<unsigned long long>(mono) << 18) | static_cast<unsigned>(0x3ffff - id);
}

__device__ __forceinline__ Ent from_top_key(unsigned long long k, bool greedy, float temperature) {
    const unsigned mono = static_cast<unsigned>(k >> 18);
    const unsigned b = (mono & 0x8000u) ? (mono & 0x7fffu) : (~mono & 0xffffu);
    const float l = __uint_as_float(b << 16);
    return {greedy ? l : l / temperature, 0.0f, 0x3ffff - static_cast<int>(k & 0x3ffffull), l};
}

// One warp: lists A and B (32 keys each, descending) -> A = the 32 largest of both, descending
// (bitonic split, then a bitonic merge).
__device__ __forceinline__ void warp_merge32(unsigned long long* a, const unsigned long long* b) {
    const int lane = threadIdx.x & 31;
    unsigned long long m = a[lane];
    const unsigned long long o = b[31 - lane];
    m = o > m ? o : m;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        const unsigned long long p = __shfl_xor_sync(0xffffffffu, m, s);
        m = (lane & s) == 0 ? (p > m ? p : m) : (p < m ? p : m);
    }
    a[lane] = m;
    __syncwarp();
}

__device__ __forceinline__ void cas_desc(unsigned long long& a, unsigned long long& b, bool desc) {
    const unsigned long long hi = a > b ? a : b, lo = a > b ? b : a;
    a = desc ? hi : lo;
    b = desc ? lo : hi;
}

// One warp: sort its 128 keys (4 per lane, element 4 * lane + q) descending (bitonic).
__device__ __forceinline__ void warp_sort128_desc(unsigned long long (&k)[4]) {
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int size = 2; size <= 128; size <<= 1) {
#pragma unroll 1
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (stride >= 4) {
                const int ls = stride >> 2;
                const bool lower = (lane & ls) == 0;
                const bool desc = ((4 * lane) & size) == 0;
                const bool keep_max = lower == desc;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const unsigned long long o = __shfl_xor_sync(0xffffffffu, k[q], ls);
                    k[q] = keep_max ? (o > k[q] ? o : k[q]) : (o < k[q] ? o : k[q]);
                }
            } else if (stride == 2) {
                cas_desc(k[0], k[2], ((4 * lane) & size) == 0);
                cas_desc(k[1], k[3], ((4 * lane + 1) & size) == 0);
            } else {
                cas_desc(k[0], k[1], ((4 * lane) & size) == 0);
                cas_desc(k[2], k[3], ((4 * lane + 2) & size) == 0);
            }
        }
    }
}

// The z-order first token of the block (every thread returns it). The order is total, so the
// result does not depend on the reduction order.
__device__ __forceinline__ Ent block_zfirst(Ent e, Ent* wscr, Ent* out) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const Ent o = ent_shfl_xor(e, offset);
        if (z_ahead(o, e)) e = o;
    }
    if ((threadIdx.x & 31) == 0) wscr[threadIdx.x >> 5] = e;
    __syncthreads();
    if (threadIdx.x == 0) {
        Ent r = wscr[0];
        for (int w = 1; w < kWarps; ++w) {
            if (z_ahead(wscr[w], r)) r = wscr[w];
        }
        *out = r;
    }
    __syncthreads();
    return *out;
}

// The front among n distinct candidates (block-wide; n <= kCandCap): the candidates no candidate
// ahead of them in z order beats in key order, written to out[] in z order (the first `cap`).
// Up to kSmallFront candidates: pairwise; else a bitonic sort by z order and a prefix best key.
// Returns the number of front tokens (> cap: overflow). Clobbers cand (sorted) and rec.
__device__ __noinline__ int build_front(Ent* cand, int n, int* rec, Ent* out, int cap, int* s_cnt,
                                        Ent* wscr) {
    if (n <= kSmallFront) {
        if (threadIdx.x == 0) *s_cnt = 0;
        if (threadIdx.x < n) {
            const Ent e = cand[threadIdx.x];
            int r = 1;
            for (int j = 0; j < n; ++j) {
                const Ent o = cand[j];
                if (z_ahead(o, e) && k_beats(o, e)) {
                    r = 0;
                    break;
                }
            }
            rec[threadIdx.x] = r;
        }
        __syncthreads();
        if (threadIdx.x < n && rec[threadIdx.x]) {
            const Ent e = cand[threadIdx.x];
            int at = 0;
            for (int j = 0; j < n; ++j) at += (rec[j] && z_ahead(cand[j], e)) ? 1 : 0;
            if (at < cap) out[at] = e;
            atomicAdd(s_cnt, 1);
        }
        __syncthreads();
        const int k = *s_cnt;
        __syncthreads();
        return k;
    }
    // Bitonic sort of the padded power of two, z order first.
    int np = 1;
    while (np < n) np <<= 1;
    for (int i = n + threadIdx.x; i < np; i += kSampleThreads) cand[i] = ent_none();
    __syncthreads();
    for (int k = 2; k <= np; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < np; i += kSampleThreads) {
                const int p = i ^ j;
                if (p > i) {
                    const Ent a = cand[i], b = cand[p];
                    const bool first = (i & k) == 0;
                    if (first ? z_ahead(b, a) : z_ahead(a, b)) {
                        cand[i] = b;
                        cand[p] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    // Records: thread t owns the consecutive slots [4t, 4t + 4) (np <= 1024); the best key before
    // each slot is a block exclusive scan of "best in key order".
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    Ent best = ent_none();
    for (int q = 0; q < 4; ++q) {
        const int i = 4 * threadIdx.x + q;
        if (i < n && (is_none(best) || k_beats(cand[i], best))) best = cand[i];
    }
    Ent incl = best;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const Ent o = ent_shfl_up(incl, offset);
        if (lane >= offset && !is_none(o) && (is_none(incl) || k_beats(o, incl))) incl = o;
    }
    if (lane == 31) wscr[warp] = incl;
    Ent before = ent_shfl_up(incl, 1);
    if (lane == 0) before = ent_none();
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        const Ent o = wscr[w];
        if (!is_none(o) && (is_none(before) || k_beats(o, before))) before = o;
    }
    int my = 0;
    int flags = 0;
    for (int q = 0; q < 4; ++q) {
        const int i = 4 * threadIdx.x + q;
        if (i < n) {
            const Ent e = cand[i];
            if (is_none(before) || k_beats(e, before)) {
                flags |= 1 << q;
                ++my;
                before = e;
            }
        }
    }
    int incl_n = my;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int o = __shfl_up_sync(0xffffffffu, incl_n, offset);
        if (lane >= offset) incl_n += o;
    }
    __syncthreads();  // wscr reuse
    int* wsum = reinterpret_cast<int*>(wscr);
    if (lane == 31) wsum[warp] = incl_n;
    __syncthreads();
    int at = incl_n - my;
    int total = 0;
    for (int w = 0; w < kWarps; ++w) {
        if (w < warp) at += wsum[w];
        total += wsum[w];
    }
    for (int q = 0; q < 4; ++q) {
        if (flags & (1 << q)) {
            if (at < cap) out[at] = cand[4 * threadIdx.x + q];
            ++at;
        }
    }
    __syncthreads();
    return total;
}

// Block-wide LL exchange of nw words with the other rank (thread i handles words i, i + 256, ..).
__device__ __forceinline__ bool ll_exchange(const unsigned* out, unsigned* in, int nw,
                                            unsigned long long peer, unsigned long long own,
                                            unsigned tag) {
    for (int i = threadIdx.x; i < nw; i += kSampleThreads) ll_store(peer + i * 8ull, out[i], tag);
    int bad = 0;
    for (int i = threadIdx.x; i < nw; i += kSampleThreads) {
        unsigned long long pk = ll_load(own + i * 8ull);
        int spins = 0;
        while (static_cast<unsigned>(pk >> 32) != tag) {
            if (++spins > kMaxSpins) {
                bad = 1;
                break;
            }
            pk = ll_load(own + i * 8ull);
        }
        in[i] = static_cast<unsigned>(pk & 0xffffffffull);
    }
    return __syncthreads_or(bad) == 0;
}

__device__ __forceinline__ unsigned ld_acquire(const int* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ Ent read_ent4(const unsigned* w) {
    return {__uint_as_float(w[0]), __uint_as_float(w[1]), static_cast<int>(w[2]),
            __uint_as_float(w[3])};
}

__device__ __forceinline__ Tuple read_tuple(const unsigned* w) {
    return {__uint_as_float(w[0]), __uint_as_float(w[1]),  __uint_as_float(w[2]),
            __uint_as_float(w[3]), static_cast<int>(w[4]), __uint_as_float(w[5]),
            __uint_as_float(w[6]), __uint_as_float(w[7])};
}

__device__ __forceinline__ void write_tuple(unsigned* w, const Tuple& t) {
    w[0] = __float_as_uint(t.m);
    w[1] = __float_as_uint(t.s);
    w[2] = __float_as_uint(t.key);
    w[3] = __float_as_uint(t.z);
    w[4] = static_cast<unsigned>(t.id);
    w[5] = __float_as_uint(t.m1);
    w[6] = __float_as_uint(t.s1);
    w[7] = __float_as_uint(t.l);
}

// Emission of the extended path (the whole block, the same g and w in every thread): winner w, the
// global top list (keys, descending; thread i writes entry i) and the token-id logits (thread
// kTopMax + q writes id q); thread 0 the token and the record update (the plain path's).
__device__ __noinline__ void emit_extended(int* step, int* out_token, float* out_logprob,
                                           int* out_ext, int out_capacity, const Tuple& g,
                                           const Ent& w, bool greedy, float temperature, int pos,
                                           const unsigned long long* top, int n_top,
                                           const unsigned* tid_logit, int n_tid) {
    const int tid = threadIdx.x;
    const int n = step[kStepEmitted];
    __syncthreads();  // every thread has the emission index before thread 0 advances it
    const float lse = g.m + logf(g.s);
    const float lse1 = g.m1 + logf(g.s1);
    const float logprob = w.z - lse;
    const float orig_logprob = greedy ? logprob : w.l - lse1;
    if (!isfinite(w.key) || !isfinite(logprob) || !isfinite(orig_logprob) || w.id < 0 ||
        w.id >= kVocab || n >= out_capacity) {
        if (tid == 0) {
            step[kStepStatus] = 2;
            step[kStepDone] = 1;
        }
        return;
    }
    int* o = out_ext + static_cast<size_t>(n) * kOutExtWords;
    if (tid < n_top) {
        const Ent e = from_top_key(top[tid], greedy, temperature);
        const float lp = e.z - lse;
        o[kOutTopId + tid] = e.id;
        o[kOutTopLp + tid] = __float_as_int(lp);
        o[kOutTopOlp + tid] = __float_as_int(greedy ? lp : e.l - lse1);
    } else if (tid >= kTopMax && tid - kTopMax < n_tid) {
        const int q = tid - kTopMax;
        const float l = __uint_as_float(tid_logit[q]);
        const float z = greedy ? l : l / temperature;
        o[kOutTidLp + q] = __float_as_int(z - lse);
        o[kOutTidOlp + q] = __float_as_int(l - lse1);
    }
    if (tid != 0) return;
    out_token[n] = w.id;
    out_logprob[n] = logprob;
    min_new_count_down(step);
    const int budget = step[kStepBudget] - 1;
    bool stop = budget <= 0;
    const int num_stop = min(step[kStepNumStop], kStepMaxStop);
    for (int j = 0; j < num_stop; ++j) stop |= w.id == step[kStepStopIds + j];
    step[kStepEmitted] = n + 1;
    step[kStepToken] = w.id;
    step[kStepPos] = pos + 1;
    step[kStepBudget] = budget;
    step[kStepLastLogprob] = __float_as_int(logprob);
    step[kStepLastOrigLogprob] = __float_as_int(orig_logprob);
    if (stop) step[kStepDone] = 1;
}

// The Gumbel key of token id: z + G, G = -log(-log(u)), u a counter-based uniform of (seed,
// position, id) through `base`.
__device__ __forceinline__ float gumbel_key(unsigned long long base, int id, float z) {
    const unsigned long long h = splitmix64(base + static_cast<unsigned long long>(id));
    // u in [2^-24, 1 - 2^-24]: 23 random bits, every value exact in fp32.
    const float u = (static_cast<float>(h >> 41) + 0.5f) * (1.0f / 8388608.0f);
    return z - logf(-logf(u));
}

// Shared memory of the extended path.
struct ExtShared {
    alignas(16) unsigned char pool[kPoolBytes];  // candidates + record flags + stash, or top lists
    unsigned long long gtop[kTopMax];            // the global top list (keys, descending)
    unsigned long long hm[kFrontCap];            // round 2: fixed-point mass per first front index
    Ent b[2];                                    // broadcast: [0] z-first token, [1] best key
    Ent w[kWarps];
    Ent front[kFrontCap];   // this CTA's, then this rank's front
    Ent gfront[kFrontCap];  // the global front
    unsigned xo[kRWords];
    unsigned xi[kRWords];
    unsigned tidl[kTidMax];  // the token ids' logits
    unsigned hc[kFrontCap];  // round 2: count per first front index
    int n[4];
};

// Extended phase of every CTA, before its arrival: this CTA's front (candidates: tokens whose key
// beats the first token's, not past the best key -- never more than the CTA's 970 tokens -- and
// their records) and top list (each warp sorts its 128 keys; a merge tree over the 8 warp lists),
// published at xp; the fallback copy of the logits. c: the CTA tuple (thread 0).
__device__ __noinline__ void CtaExtended(Tuple c, const float* s_l, const float* s_key, int nrow,
                                         int id0, float* xp, float* fb, bool filt, int fcap,
                                         int top_n, float temperature, ExtShared& S) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    Ent* const cand = reinterpret_cast<Ent*>(S.pool);
    int* const rec = reinterpret_cast<int*>(S.pool + kCandCap * sizeof(Ent));
    unsigned long long* const tl = reinterpret_cast<unsigned long long*>(S.pool);
    int front_n = 0;
    if (filt) {
        if (tid == 0) {
            S.b[1] = {c.z, c.key, c.id, c.l};
            S.n[0] = 0;
        }
        Ent f = ent_none();
#pragma unroll 1
        for (int i = tid; i < nrow; i += kSampleThreads) {
            fb[i] = s_l[i];
            const Ent e = {s_l[i] / temperature, s_key[i], id0 + i, s_l[i]};
            if (z_ahead(e, f)) f = e;
        }
        const Ent f1 = block_zfirst(f, S.w, &S.b[0]);
        const Ent c0 = S.b[1];
#pragma unroll 1
        for (int i = tid; i < nrow; i += kSampleThreads) {
            const Ent e = {s_l[i] / temperature, s_key[i], id0 + i, s_l[i]};
            if (e.id == f1.id || (k_beats(e, f1) && (z_ahead(e, c0) || e.id == c0.id))) {
                cand[atomicAdd(&S.n[0], 1)] = e;
            }
        }
        __syncthreads();
        front_n = build_front(cand, S.n[0], rec, S.front, fcap, &S.n[1], S.w);
    }
    if (top_n > 0) {
        unsigned long long k[kPerThread];
#pragma unroll
        for (int q = 0; q < kPerThread; ++q) {
            const int i = tid + q * kSampleThreads;  // any order: the sort orders them
            k[q] = i < nrow ? top_key(s_l[i], id0 + i) : 0ull;
        }
        warp_sort128_desc(k);
        if (lane < 8) {
#pragma unroll
            for (int q = 0; q < 4; ++q) tl[warp * 32 + 4 * lane + q] = k[q];
        }
        __syncthreads();
#pragma unroll 1
        for (int span = 2; span <= kWarps; span <<= 1) {
            if (warp < kWarps / span)
                warp_merge32(tl + warp * span * 32, tl + (warp * span + span / 2) * 32);
            __syncthreads();
        }
    }
    if (tid == 0) xp[kXpFrontN] = __int_as_float(front_n);
    if (filt && tid < min(front_n, fcap)) {
        reinterpret_cast<float4*>(xp + kXpFront)[tid] = make_float4(
            S.front[tid].z, S.front[tid].key, __int_as_float(S.front[tid].id), S.front[tid].l);
    }
    if (tid < top_n) reinterpret_cast<unsigned long long*>(xp + kXpTop)[tid] = tl[tid];
    __threadfence();
    __syncthreads();
}

// This thread's logits of the CTA's rows lg[0, nrow) (round 2 reads them again from L2).
struct Chunk4 {
    float v[kPerThread];
};

__device__ __forceinline__ Chunk4 load_chunk(const float* lg, int nrow) {
    Chunk4 c;
#pragma unroll
    for (int q = 0; q < kPerThread; ++q) {
        const int i = threadIdx.x + q * kSampleThreads;
        c.v[q] = i < nrow ? lg[i] : 0.0f;
    }
    return c;
}

// Round 2, every CTA: the counts and masses of this CTA's tokens ahead of each global front token
// (S.gfront[0, gn): z, id) into the rank accumulators. A token is ahead of the front tokens from
// j0 on (the front is in z order): a histogram over j0, prefix sums, integer atomics.
__device__ __noinline__ void round2_count(ExtShared& S, Chunk4 lv, int nrow, int id0,
                                          float temperature, int gn, float m, int* ext) {
    const int tid = threadIdx.x;
    if (tid < kFrontCap) {
        S.hc[tid] = 0u;
        S.hm[tid] = 0ull;
    }
    __syncthreads();
    const Ent last = S.gfront[gn - 1];
#pragma unroll
    for (int q = 0; q < kPerThread; ++q) {
        const int i = tid + q * kSampleThreads;
        const Ent e = {lv.v[q] / temperature, 0.0f, id0 + i, 0.0f};
        if (i < nrow && z_ahead(e, last)) {
            int j0 = 0;
            while (!z_ahead(e, S.gfront[j0])) ++j0;
            const unsigned long long pm =
                __double2ull_rn(static_cast<double>(expf(e.z - m)) * 0x1p40);
            atomicAdd(&S.hc[j0], 1u);
            atomicAdd(&S.hm[j0], pm);
        }
    }
    __syncthreads();
    if (tid < gn) {
        unsigned cs = 0u;
        unsigned long long ms = 0ull;
        for (int j = 0; j <= tid; ++j) {
            cs += S.hc[j];
            ms += S.hm[j];
        }
        if (cs) {
            atomicAdd(reinterpret_cast<unsigned*>(ext + kXAccC) + tid, cs);
            atomicAdd(reinterpret_cast<unsigned long long*>(ext + kXAccM) + tid, ms);
        }
        __threadfence();
    }
    __syncthreads();
}

// Round 2 of a CTA other than the last: wait for the broadcast, count, arrive.
__device__ __noinline__ void Round2Worker(int* step, int* ext, ExtShared& S, const float* lg,
                                          int nrow, int id0, float temperature, unsigned tag) {
    const int tid = threadIdx.x;
    const Chunk4 lv = load_chunk(lg, nrow);  // in flight during the wait
    int bad = 0;
    if (tid < kBcWords) {
        const unsigned long long a = reinterpret_cast<unsigned long long>(ext + kXBc) + tid * 8ull;
        unsigned long long pk = ll_load(a);
        int spins = 0;
        while (static_cast<unsigned>(pk >> 32) != tag) {
            if (++spins > kMaxSpins) {
                bad = 1;
                break;
            }
            pk = ll_load(a);
        }
        S.xi[tid] = static_cast<unsigned>(pk & 0xffffffffull);
    }
    if (__syncthreads_or(bad)) {
        if (tid == 0) {
            step[kStepStatus] = 3;
            step[kStepDone] = 1;
        }
        return;
    }
    const int gn = static_cast<int>(S.xi[0]);
    if (gn <= 0 || gn > kFrontCap) return;  // declined or failed: no round 2
    if (tid < gn) {
        S.gfront[tid] = {__uint_as_float(S.xi[2 + tid]), 0.0f,
                         static_cast<int>(S.xi[2 + kFrontCap + tid]), 0.0f};
    }
    round2_count(S, lv, nrow, id0, temperature, gn, __uint_as_float(S.xi[1]), ext);
    if (tid == 0) atomicAdd(reinterpret_cast<unsigned*>(ext + kXArr2), 1u);
}

// Extended phase of the last CTA: the rank front and top list, the rank exchange, the global
// front and top list (the same on both ranks), then the draw (min-p alone or no filter) or round 2
// as its collector. mine: the rank tuple (thread 0).
__device__ __noinline__ void LastExtended(Tuple mine, const float* logits, int* step,
                                          int* out_token, float* out_logprob, int* out_ext,
                                          int out_capacity, const float* part, unsigned* arrive_ctr,
                                          const unsigned long long* ll_inbox, unsigned* it_ctr,
                                          unsigned epoch, int rank, const int* samp, int* ext,
                                          const float* lg, int nrow, int id0, int pos,
                                          float temperature, int top_k, float top_p, float min_p,
                                          int top_n, int num_tid, int fcap, ExtShared& S) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool greedy = !(temperature > 0.0f);
    const bool use_k = !greedy && top_k > 0 && top_k < kVocab;
    const bool use_p = !greedy && top_p > 0.0f && top_p < 1.0f;
    const bool use_minp = !greedy && min_p > 0.0f;
    const bool filt = use_k || use_p || use_minp;
    const bool rq = use_k || use_p;  // round 2: counts and masses ahead of the front
    const unsigned tag = epoch + 1u;
    const unsigned long long slot0 = (epoch & 1u) * (kInboxSlots * 8ull);
    const unsigned long long peer = ll_inbox[1 - rank] + slot0;
    const unsigned long long own = ll_inbox[rank] + slot0;
    Ent* const cand = reinterpret_cast<Ent*>(S.pool);
    int* const rec = reinterpret_cast<int*>(S.pool + kCandCap * sizeof(Ent));
    unsigned long long* const tl = reinterpret_cast<unsigned long long*>(S.pool);

    for (int i = tid; i < kRWords; i += kSampleThreads) S.xo[i] = 0u;
    if (tid == 0) {
        arrive_ctr[0] = 0u;  // the next step's arrivals
        S.b[1] = {mine.z, mine.key, mine.id, mine.l};
        S.n[0] = 0;
    }
    // 1. The rank front over the CTA fronts. Thread t < 128 holds CTA t's front: its count and
    // first 8 entries in one batch.
    int rfront_n = 0;
    bool rovf = false;
    if (filt) {
        int cn = 0;
        float4 v[8];
        const float* const p = part + kPartExt + tid * kXpStride;
        if (tid < kSampleCtas) {
            cn = __float_as_int(__ldcg(p + kXpFrontN));
#pragma unroll
            for (int q = 0; q < 8; ++q)
                v[q] = __ldcg(reinterpret_cast<const float4*>(p + kXpFront) + q);
        }
        const Ent head =
            cn > 0 && cn <= fcap ? Ent{v[0].x, v[0].y, __float_as_int(v[0].z), v[0].w} : ent_none();
        rovf = __syncthreads_or(cn > fcap) != 0;
        const Ent f1 = block_zfirst(head, S.w, &S.b[0]);
        const Ent c0 = S.b[1];
        if (!rovf && tid < kSampleCtas) {
            const float4* p4 = reinterpret_cast<const float4*>(p + kXpFront);
            for (int k0 = 0; k0 < cn; k0 += 8) {
                if (k0 > 0) {
#pragma unroll
                    for (int q = 0; q < 8; ++q) v[q] = __ldcg(p4 + k0 + q);
                }
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    if (k0 + q < cn) {
                        const Ent e = {v[q].x, v[q].y, __float_as_int(v[q].z), v[q].w};
                        if (e.id == f1.id ||
                            (k_beats(e, f1) && (z_ahead(e, c0) || e.id == c0.id))) {
                            const int i = atomicAdd(&S.n[0], 1);
                            if (i < kCandCap) cand[i] = e;
                        }
                    }
                }
            }
        }
        __syncthreads();
        const int nc = rovf ? 0 : S.n[0];
        rovf = rovf || nc > kCandCap;
        rfront_n = build_front(cand, rovf ? 0 : nc, rec, S.front, fcap, &S.n[1], S.w);
        rovf = rovf || rfront_n > fcap;
    }
    // 2. The rank top list: the 128 CTA lists (keys, descending; zero past each list) and a merge
    // tree.
    if (top_n > 0) {
        __syncthreads();  // the pool's candidates are dead
        {
            const int cta = tid >> 1, half = tid & 1;
            const unsigned long long* src = reinterpret_cast<const unsigned long long*>(
                part + kPartExt + cta * kXpStride + kXpTop);
            unsigned long long kv[16];
#pragma unroll
            for (int q = 0; q < 16; ++q)
                kv[q] = 16 * half + q < top_n ? __ldcg(src + 16 * half + q) : 0ull;
#pragma unroll
            for (int q = 0; q < 16; ++q) tl[cta * 32 + 16 * half + q] = kv[q];
        }
        __syncthreads();
#pragma unroll 1
        for (int span = 2; span <= kSampleCtas; span <<= 1) {
            for (int m = warp; m < kSampleCtas / span; m += kWarps) {
                warp_merge32(tl + m * span * 32, tl + (m * span + span / 2) * 32);
            }
            __syncthreads();
        }
    }

    // 3. Trade with the other rank (rank 0's words first in every combination below).
    __syncthreads();
    if (tid == 0) {
        write_tuple(S.xo, mine);
        S.xo[kRFrontN] = rovf ? kFrontCap + 1 : rfront_n;
    }
    if (filt && !rovf && tid < rfront_n) {
        unsigned* w = S.xo + kRFront + 4 * tid;
        w[0] = __float_as_uint(S.front[tid].z);
        w[1] = __float_as_uint(S.front[tid].key);
        w[2] = static_cast<unsigned>(S.front[tid].id);
        w[3] = __float_as_uint(S.front[tid].l);
    }
    if (tid < top_n) {
        S.xo[kRTop + 2 * tid] = static_cast<unsigned>(tl[tid]);
        S.xo[kRTop + 2 * tid + 1] = static_cast<unsigned>(tl[tid] >> 32);
    }
    if (tid < num_tid) {
        const int id = samp[kSampTids + tid];
        if (id >= rank * kRows && id < (rank + 1) * kRows) {
            S.xo[kRTid + tid] = __float_as_uint(logits[id - rank * kRows]);
        }
    }
    __syncthreads();
    const bool ok = ll_exchange(S.xo, S.xi, kRTid + num_tid, peer, own, tag);
    if (tid == 0) it_ctr[0] = tag;
    const unsigned* w0 = rank == 0 ? S.xo : S.xi;
    const unsigned* w1 = rank == 0 ? S.xi : S.xo;
    const Tuple g = combine(read_tuple(w0), read_tuple(w1));

    // 4. The global front and top list, the token ids' logits (owner rank's words).
    int gn = 0;
    bool gdecline = !ok;
    if (filt && ok) {
        const int n0 = static_cast<int>(w0[kRFrontN]), n1 = static_cast<int>(w1[kRFrontN]);
        gdecline = n0 > fcap || n1 > fcap;
        if (!gdecline) {
            const Ent a0 = read_ent4(w0 + kRFront), a1 = read_ent4(w1 + kRFront);
            const Ent f1 = z_ahead(a1, a0) ? a1 : a0;
            const Ent c0 = {g.z, g.key, g.id, g.l};
            if (tid == 0) S.n[0] = 0;
            __syncthreads();
            if (tid < n0 + n1) {
                const Ent e = tid < n0 ? read_ent4(w0 + kRFront + 4 * tid)
                                       : read_ent4(w1 + kRFront + 4 * (tid - n0));
                if (e.id == f1.id || (k_beats(e, f1) && (z_ahead(e, c0) || e.id == c0.id))) {
                    cand[atomicAdd(&S.n[0], 1)] = e;
                }
            }
            __syncthreads();
            gn = build_front(cand, S.n[0], rec, S.gfront, fcap, &S.n[1], S.w);
            gdecline = gn > fcap;
        }
    }
    if (top_n > 0 && ok && warp == 0) {
        unsigned long long* la = tl;  // the rank lists, keys descending, zero past top_n
        unsigned long long* lb = tl + 32;
        la[lane] = lane < top_n
                       ? (static_cast<unsigned long long>(w0[kRTop + 2 * lane + 1]) << 32) |
                             w0[kRTop + 2 * lane]
                       : 0ull;
        lb[lane] = lane < top_n
                       ? (static_cast<unsigned long long>(w1[kRTop + 2 * lane + 1]) << 32) |
                             w1[kRTop + 2 * lane]
                       : 0ull;
        __syncwarp();
        warp_merge32(la, lb);
        S.gtop[lane] = la[lane];
    }
    if (tid < num_tid)
        S.tidl[tid] = samp[kSampTids + tid] >= kRows ? w1[kRTid + tid] : w0[kRTid + tid];
    __syncthreads();

    if (!rq) {
        // min-p alone or no filter: settled here.
        if (!ok || (filt && gdecline)) {
            if (tid == 0) {
                if (!ok) {
                    step[kStepStatus] = 1;
                } else {
                    step[kStepNeedHost] = 1;
                }
                step[kStepDone] = 1;
            }
            return;
        }
        Ent w = {g.z, g.key, g.id, g.l};
        if (filt) {  // the last front token with exp(z - m) >= min_p (the kept front is a prefix)
            w = S.gfront[__syncthreads_count(tid >= 1 && tid < gn &&
                                             expf(S.gfront[tid].z - g.m) >= min_p)];
        }
        emit_extended(step, out_token, out_logprob, out_ext, out_capacity, g, w, greedy,
                      temperature, pos, S.gtop, top_n, S.tidl, num_tid);
        return;
    }

    // 5. Round 2: broadcast the global front (or -1: none), count, collect the rank totals.
    const bool go = ok && !gdecline;
    const int bn = go ? gn : 0;
    const Chunk4 lv = load_chunk(lg, nrow);
    if (tid < kBcWords) {
        unsigned v = 0u;
        if (tid == 0) {
            v = go ? static_cast<unsigned>(gn) : 0xffffffffu;
        } else if (tid == 1) {
            v = __float_as_uint(g.m);
        } else if (tid < 2 + kFrontCap) {
            if (tid - 2 < bn) v = __float_as_uint(S.gfront[tid - 2].z);
        } else if (tid - 2 - kFrontCap < bn) {
            v = static_cast<unsigned>(S.gfront[tid - 2 - kFrontCap].id);
        }
        ll_store(reinterpret_cast<unsigned long long>(ext + kXBc) + tid * 8ull, v, tag);
    }
    if (!go) {
        if (tid == 0) {
            if (!ok) {
                step[kStepStatus] = 1;
            } else {
                step[kStepNeedHost] = 1;
            }
            step[kStepDone] = 1;
        }
        return;
    }
    round2_count(S, lv, nrow, id0, temperature, gn, g.m, ext);
    if (tid == 0) {
        unsigned arrived = atomicAdd(reinterpret_cast<unsigned*>(ext + kXArr2), 1u) + 1u;
        int spins = 0;
        while (arrived < kSampleCtas && ++spins <= kMaxSpins) arrived = ld_acquire(ext + kXArr2);
        S.n[3] = arrived < kSampleCtas ? 1 : 0;
    }
    __syncthreads();
    if (S.n[3]) {
        if (tid == 0) {
            step[kStepStatus] = 3;
            step[kStepDone] = 1;
        }
        return;
    }
    if (tid < gn) {
        unsigned* const acc_c = reinterpret_cast<unsigned*>(ext + kXAccC);
        unsigned long long* const acc_m = reinterpret_cast<unsigned long long*>(ext + kXAccM);
        const unsigned cs = __ldcg(acc_c + tid);
        const unsigned long long ms = __ldcg(acc_m + tid);
        acc_c[tid] = 0u;
        acc_m[tid] = 0ull;
        S.xo[3 * tid] = cs;
        S.xo[3 * tid + 1] = static_cast<unsigned>(ms);
        S.xo[3 * tid + 2] = static_cast<unsigned>(ms >> 32);
    }
    if (tid == 0) ext[kXArr2] = 0;  // the next step's arrivals
    __syncthreads();
    const bool ok2 =
        ll_exchange(S.xo, S.xi, 3 * gn, peer + kX2Base * 8ull, own + kX2Base * 8ull, tag);
    if (!ok2) {
        if (tid == 0) {
            step[kStepStatus] = 1;
            step[kStepDone] = 1;
        }
        return;
    }
    // The winner: the last front token with count < top_k, mass <= top_p * sum, exp(z - m) >= min_p
    // (counts and masses grow and exp(z - m) falls along the front: the kept tokens are a prefix,
    // and the first is always kept).
    const double limit = static_cast<double>(top_p) * static_cast<double>(g.s) * 0x1p40;
    bool kept = false;
    if (tid < gn) {
        const unsigned cj = S.xo[3 * tid] + S.xi[3 * tid];
        const unsigned long long mj =
            ((static_cast<unsigned long long>(S.xo[3 * tid + 2]) << 32) | S.xo[3 * tid + 1]) +
            ((static_cast<unsigned long long>(S.xi[3 * tid + 2]) << 32) | S.xi[3 * tid + 1]);
        kept = (!use_k || cj < static_cast<unsigned>(top_k)) &&
               (!use_p || static_cast<double>(mj) <= limit) &&
               (!use_minp || expf(S.gfront[tid].z - g.m) >= min_p);
    }
    const int win = max(__syncthreads_count(kept) - 1, 0);
    emit_extended(step, out_token, out_logprob, out_ext, out_capacity, g, S.gfront[win], greedy,
                  temperature, pos, S.gtop, top_n, S.tidl, num_tid);
}

// The extended path's copy of block_reduce: the same fixed-order combinations (bitwise equal), as
// loops in one out-of-line copy (less code to fetch on the longer extended path).
__device__ __noinline__ Tuple block_reduce_compact(Tuple t, Tuple* scratch) {
#pragma unroll 1
    for (int offset = 1; offset < 32; offset <<= 1) {
        const Tuple o = shfl_xor(t, offset);
        t = (threadIdx.x & offset) ? combine(o, t) : combine(t, o);
    }
    const int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) scratch[warp] = t;
    __syncthreads();
    Tuple r = tuple_identity();
    if (threadIdx.x == 0) {
#pragma unroll 1
        for (int w = 0; w < kSampleThreads / 32; ++w) r = combine(r, scratch[w]);
    }
    return r;
}

// The extended path: the plain path's scan and reductions (the same expressions in compact code;
// the scan also leaves the CTA's logits and keys in the pool), the CTA phase before the arrival,
// round 2 in the other CTAs, the last CTA's phase.
__device__ __noinline__ void SampleExtended(const float* logits, int* step, int* out_token,
                                            float* out_logprob, int out_capacity, float* part,
                                            unsigned* arrive_ctr,
                                            const unsigned long long* ll_inbox, unsigned* it_ctr,
                                            int rank, const int* samp, int* ext, int* out_ext,
                                            Tuple* scratch, ExtShared& S, int pos,
                                            float temperature, unsigned long long seed, int top_k,
                                            float top_p, float min_p, int top_n, int num_tid) {
    const bool greedy = !(temperature > 0.0f);
    const bool use_k = !greedy && top_k > 0 && top_k < kVocab;
    const bool use_p = !greedy && top_p > 0.0f && top_p < 1.0f;
    const bool filt = use_k || use_p || (!greedy && min_p > 0.0f);
    const bool rq = use_k || use_p;    // round 2
    const unsigned epoch = it_ctr[0];  // the step tag (read before the last CTA advances it)
    const int cap_knob = samp[kSampFrontCap];
    const int fcap = cap_knob > 0 && cap_knob < kFrontCap ? cap_knob : kFrontCap;
    const unsigned long long base =
        splitmix64(seed ^ splitmix64(static_cast<unsigned long long>(pos + 1)));
    float* const s_l = reinterpret_cast<float*>(S.pool + kPoolStash);
    float* const s_key = s_l + kChunk;

    Tuple t = tuple_identity();
    const int row0 = blockIdx.x * kChunk;
    const int row1 = min(row0 + kChunk, kRows);
    // This thread's (<= 4) logits, all in flight before the first is used.
    static_assert(kPerThread == 4, "prefetch");
    const int r0 = row0 + threadIdx.x;
    float la = r0 < row1 ? logits[r0] : 0.0f;
    float lb = r0 + kSampleThreads < row1 ? logits[r0 + kSampleThreads] : 0.0f;
    float lc = r0 + 2 * kSampleThreads < row1 ? logits[r0 + 2 * kSampleThreads] : 0.0f;
    float ld = r0 + 3 * kSampleThreads < row1 ? logits[r0 + 3 * kSampleThreads] : 0.0f;
#pragma unroll 1
    for (int r = r0; r < row1; r += kSampleThreads) {
        const float l = la;
        la = lb;
        lb = lc;
        lc = ld;
        const int id = rank * kRows + r;
        const float z = greedy ? l : l / temperature;
        const float key = greedy ? z : gumbel_key(base, id, z);
        s_l[r - row0] = l;
        s_key[r - row0] = key;
        Tuple e{z, 1.0f, key, z, id, l, 1.0f, l};
        t = combine(t, e);
    }
    const Tuple c = block_reduce_compact(t, scratch);
    CtaExtended(c, s_l, s_key, row1 - row0, rank * kRows + row0,
                part + kPartExt + blockIdx.x * kXpStride,
                reinterpret_cast<float*>(ext + kXL) + row0, filt, fcap, top_n, temperature, S);
    if (threadIdx.x == 0) {
        float* p = part + blockIdx.x * kTupleWords;
        p[0] = c.m;
        p[1] = c.s;
        p[2] = c.key;
        p[3] = c.z;
        p[4] = __int_as_float(c.id);
        p[5] = c.m1;
        p[6] = c.s1;
        p[7] = c.l;
        __threadfence();
        S.n[2] = atomicAdd(arrive_ctr, 1u) == kSampleCtas - 1;
    }
    __syncthreads();
    if (!S.n[2]) {
        if (rq) {
            Round2Worker(step, ext, S, logits + row0, row1 - row0, rank * kRows + row0, temperature,
                         epoch + 1u);
        }
        return;
    }
    // The last CTA: the CTA partials in CTA order (every one is published before its arrival).
    __threadfence();
    Tuple a = tuple_identity();
    if (threadIdx.x < kSampleCtas) {
        const volatile float* p = part + threadIdx.x * kTupleWords;
        a = {p[0], p[1], p[2], p[3], __float_as_int(p[4]), p[5], p[6], p[7]};
    }
    __syncthreads();  // scratch reuse
    const Tuple mine = block_reduce_compact(a, scratch);
    LastExtended(mine, logits, step, out_token, out_logprob, out_ext, out_capacity, part,
                 arrive_ctr, ll_inbox, it_ctr, epoch, rank, samp, ext, logits + row0, row1 - row0,
                 rank * kRows + row0, pos, temperature, top_k, top_p, min_p, top_n, num_tid, fcap,
                 S);
}

__global__ __launch_bounds__(kSampleThreads) void SglSampleKernel(
    float* logits, int* step, int* __restrict__ out_token, float* __restrict__ out_logprob,
    int out_capacity, float* part, unsigned* __restrict__ arrive_ctr,
    const unsigned long long* __restrict__ ll_inbox, unsigned* __restrict__ it_ctr, int rank,
    const int* samp, int* ext, int* out_ext) {
    __shared__ Tuple scratch[kSampleThreads / 32];
    __shared__ bool is_last;
    __shared__ ExtShared s_x;
    // PDL prologue: the request words and the sampling block (host) and the loop words (this
    // kernel, one step earlier).
    const int done = step[kStepDone];
    const int pos = step[kStepPos];
    const float temperature = __int_as_float(step[kStepTemperature]);
    const unsigned long long seed =
        (static_cast<unsigned long long>(static_cast<unsigned>(step[kStepSeedHi])) << 32) |
        static_cast<unsigned>(step[kStepSeedLo]);
    const int top_k = samp[kSampTopK];
    const float top_p = __int_as_float(samp[kSampTopP]);
    const float min_p = __int_as_float(samp[kSampMinP]);
    const int top_n = min(samp[kSampTopN], kTopMax);
    const int num_tid = min(samp[kSampNumTid], kTidMax);
    const int min_new = step[kStepMinNew];
    NEXRT_PDL_WAIT_AFTER(static_cast<unsigned>(done) ^ static_cast<unsigned>(pos) ^
                         static_cast<unsigned>(top_k) ^ __float_as_uint(top_p) ^
                         __float_as_uint(min_p) ^ static_cast<unsigned>(top_n) ^
                         static_cast<unsigned>(num_tid) ^ static_cast<unsigned>(min_new));
    NEXRT_PDL_TRIGGER();
    if (done) return;                  // the burst is over: emit nothing, advance nothing
    if (min_new & kMinNewCountMask) {  // min_new_tokens owed: mask this CTA's rows before any read
        const int m0 = blockIdx.x * kChunk;
        mask_min_new_rows(logits, step, min_new, rank * kRows, m0, min(m0 + kChunk, kRows));
        __syncthreads();
    }
    const bool greedy = !(temperature > 0.0f);
    const bool extended = (!greedy && ((top_k > 0 && top_k < kVocab) ||
                                       (top_p > 0.0f && top_p < 1.0f) || min_p > 0.0f)) ||
                          top_n > 0 || num_tid > 0;
    if (extended) {
        SampleExtended(logits, step, out_token, out_logprob, out_capacity, part, arrive_ctr,
                       ll_inbox, it_ctr, rank, samp, ext, out_ext, scratch, s_x, pos, temperature,
                       seed, top_k, top_p, min_p, top_n, num_tid);
        return;
    }
    // The draw of the token sampled at this step depends on (seed, its position pos + 1, id).
    const unsigned long long base =
        splitmix64(seed ^ splitmix64(static_cast<unsigned long long>(pos + 1)));

    Tuple t = tuple_identity();
    const int row0 = blockIdx.x * kChunk;
    const int row1 = min(row0 + kChunk, kRows);
    // This thread's (<= 4) logits, all in flight before the first is used.
    const int r0 = row0 + threadIdx.x;
    float la = r0 < row1 ? logits[r0] : 0.0f;
    float lb = r0 + kSampleThreads < row1 ? logits[r0 + kSampleThreads] : 0.0f;
    float lc = r0 + 2 * kSampleThreads < row1 ? logits[r0 + 2 * kSampleThreads] : 0.0f;
    float ld = r0 + 3 * kSampleThreads < row1 ? logits[r0 + 3 * kSampleThreads] : 0.0f;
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
        float* p = part + blockIdx.x * kTupleWords;
        p[0] = c.m;
        p[1] = c.s;
        p[2] = c.key;
        p[3] = c.z;
        p[4] = __int_as_float(c.id);
        p[5] = c.m1;
        p[6] = c.s1;
        p[7] = c.l;
        __threadfence();
        is_last = atomicAdd(arrive_ctr, 1u) == kSampleCtas - 1;
    }
    __syncthreads();
    if (!is_last) return;

    // The last CTA: the CTA partials in CTA order (every one is published before its arrival).
    __threadfence();
    Tuple a = tuple_identity();
    if (threadIdx.x < kSampleCtas) {
        const volatile float* p = part + threadIdx.x * kTupleWords;
        a = {p[0], p[1], p[2], p[3], __float_as_int(p[4]), p[5], p[6], p[7]};
    }
    __syncthreads();  // scratch reuse
    Tuple mine = block_reduce(a, scratch);
    if (threadIdx.x != 0) return;
    arrive_ctr[0] = 0u;  // the next step's arrivals

    // Trade the rank tuples: 8 packets [payload | tag] into the other rank's inbox.
    const unsigned epoch = it_ctr[0];
    const unsigned tag = epoch + 1u;
    const unsigned parity = epoch & 1u;
    const unsigned w[kTupleWords] = {__float_as_uint(mine.m),        __float_as_uint(mine.s),
                                     __float_as_uint(mine.key),      __float_as_uint(mine.z),
                                     static_cast<unsigned>(mine.id), __float_as_uint(mine.m1),
                                     __float_as_uint(mine.s1),       __float_as_uint(mine.l)};
    const unsigned long long peer = ll_inbox[1 - rank] + parity * (kInboxSlots * 8ull);
    const unsigned long long own = ll_inbox[rank] + parity * (kInboxSlots * 8ull);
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
    it_ctr[0] = tag;
    const Tuple other{__uint_as_float(v[0]), __uint_as_float(v[1]),  __uint_as_float(v[2]),
                      __uint_as_float(v[3]), static_cast<int>(v[4]), __uint_as_float(v[5]),
                      __uint_as_float(v[6]), __uint_as_float(v[7])};
    const Tuple g = rank == 0 ? combine(mine, other) : combine(other, mine);

    // Emit.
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
long long Qwen35A3bSglSampleInboxBytes() { return static_cast<long long>(kSampleInboxBytes); }
int Qwen35A3bSglSamplePartWords() { return kPartWords; }
int Qwen35A3bSglSampleSampWords() { return kSampWords; }
int Qwen35A3bSglSampleExtWords() { return kExtWords; }
int Qwen35A3bSglSampleExtLogitsOffset() { return kXL; }
int Qwen35A3bSglSampleOutExtWords() { return kOutExtWords; }

// logits fp32 [124160] (this rank's shard; a min_new_tokens step writes -inf at its masked ids); step int32[32] (updated); out_token int32 /
// out_logprob fp32 [out_capacity]; part fp32 [Qwen35A3bSglSamplePartWords()]; arrive_ctr uint32 [1]
// and it_ctr uint32 [1] (zeroed once, never reset); ll_inbox uint64 [2] (both ranks' inboxes);
// samp int32 [Qwen35A3bSglSampleSampWords()] (the sampling block, host-written per burst; all
// zero but top_p = 1.0f asks for the plain path); ext int32 [Qwen35A3bSglSampleExtWords()] (zeroed
// once); out_ext int32 [out_capacity, Qwen35A3bSglSampleOutExtWords()].
static int launch_sgl_sample(void* logits, void* step, void* out_token, void* out_logprob,
                             int out_capacity, void* part, void* arrive_ctr, const void* ll_inbox,
                             void* it_ctr, int rank, const void* samp, void* ext, void* out_ext,
                             void* stream, bool pdl) {
    if (rank < 0 || rank > 1) return static_cast<int>(cudaErrorInvalidValue);
    return static_cast<int>(NexrtLaunchKernel(
        pdl, dim3(kSampleCtas), dim3(kSampleThreads), 0, static_cast<cudaStream_t>(stream),
        SglSampleKernel, static_cast<float*>(logits), static_cast<int*>(step),
        static_cast<int*>(out_token), static_cast<float*>(out_logprob), out_capacity,
        static_cast<float*>(part), static_cast<unsigned*>(arrive_ctr),
        static_cast<const unsigned long long*>(ll_inbox), static_cast<unsigned*>(it_ctr), rank,
        static_cast<const int*>(samp), static_cast<int*>(ext), static_cast<int*>(out_ext)));
}
int Qwen35A3bSglSampleLaunch(void* logits, void* step, void* out_token, void* out_logprob,
                             int out_capacity, void* part, void* arrive_ctr, const void* ll_inbox,
                             void* it_ctr, int rank, const void* samp, void* ext, void* out_ext,
                             void* stream) {
    return launch_sgl_sample(logits, step, out_token, out_logprob, out_capacity, part, arrive_ctr,
                             ll_inbox, it_ctr, rank, samp, ext, out_ext, stream, false);
}
// PDL form for the 1-batch step graph (see ../common/pdl.cuh for the prologue contract).
int Qwen35A3bSglSamplePdlLaunch(void* logits, void* step, void* out_token, void* out_logprob,
                                int out_capacity, void* part, void* arrive_ctr,
                                const void* ll_inbox, void* it_ctr, int rank, const void* samp,
                                void* ext, void* out_ext, void* stream) {
    return launch_sgl_sample(logits, step, out_token, out_logprob, out_capacity, part, arrive_ctr,
                             ll_inbox, it_ctr, rank, samp, ext, out_ext, stream, true);
}
const char* Qwen35A3bSglSampleCudaErrorString(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
}
