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

#include "pdl.cuh"
#include <cuda.h>
#include <cuda/atomic>
// Correctness baseline for M8 SWA / CSA4 / HCA128 on SM90.
// Portable RoPE/QDQ/Hadamard helpers are retained from the B300 source.
// Independent preparation roles share a launch. HCA completion consumes pooled
// values at the later FinishQuery boundary, including crossing chunks.
#include "attention_helpers.cuh"
#include "vendor/sglang/topk_impl.cuh"

namespace nexrt::dsv4_flash {
struct HcaPlan;
struct Args {
  BF *qa, *kv;
  const float *qa_parts, *kv_parts;
  const uint8_t *qa_scale, *kv_scale, *xs;
  const BF *qgamma, *kgamma, *cgamma, *igamma;
  const float *u, *g, *iu, *ig, *ape, *iape;
  const float *past_u, *past_g, *past_iu, *past_ig;
  const BF *ring;
  const float2 *freq;
  const int64_t *position;
  BF *qr;
  uint8_t *qrq, *qrs;
  BF *window, *cache;
  float *icache;
  uint8_t *ik_payload;
  float *ik_scale;
  const BF *qraw, *iqraw;
  BF *q;
  float *iq;
  uint8_t *iq_payload;
  float *iq_scale, *index_effective_weights;
  const float *index_weights, *sink;
  float *scores;
  int *selected;
  int *index_lengths;
  BF *output;
  float *partial_o, *partial_lse;
  float *hca_pooled;
  float *candidates;
  int *candidate_keys, *select_counters;
  // Indexer CP (cp_inbox.py): this rank's inbox, its multicast address, per-row uses, status.
  uint64_t *cp_inbox;
  uint64_t cp_multicast;
  uint32_t *cp_uses;
  int *cp_status;
  uint32_t *q_ready;
  const int64_t *done;
  int ratio, capacity, score_stride, draft_rows, select_parts, cp_size, cp_rank;
  HcaPlan *hca_plan;
#if NEXRT_ROWS == 8
  const int *tree_meta;
  BF *br_cache;
  float *br_icache;
  uint8_t *br_ik_payload;
  float *br_ik_scale;
#endif
};

__device__ __forceinline__ int RowOffset(const Args &a, int row) {
#if NEXRT_ROWS == 8
  if (a.tree_meta && !a.draft_rows && row >= 6) {
    const int b = a.tree_meta[0], p7 = a.tree_meta[1];
    if (b >= 0)
      return row == 6 ? (b + 1) : (p7 == 6 ? (b + 2) : (p7 + 1));
  }
#endif
  return row;
}

// Only attention kernels use request-indexed launches. Dense projections use
// total compute rows; attention keeps per-request M and separate cache pointers.
#if NEXRT_BATCH_SIZE > 1
struct AttentionLaunchArgs { Args requests[kBatchSize]; };
__device__ __forceinline__ Args RequestArgs(const AttentionLaunchArgs &a) {
  return a.requests[blockIdx.z % kBatchSize];
}
__device__ __forceinline__ int AttentionZ() { return blockIdx.z / kBatchSize; }
#else
using AttentionLaunchArgs = Args;
__device__ __forceinline__ Args RequestArgs(const Args &a) { return a; }
__device__ __forceinline__ int AttentionZ() { return blockIdx.z; }
#endif
inline dim3 AttentionGrid(dim3 grid) {
  grid.z *= kBatchSize;
  return grid;
}
#define NEXRT_ATTENTION_LAUNCH(K, G, B, S, STREAM, ...) \
  NEXRT_LAUNCH_PDL(K, (::nexrt::dsv4_flash::AttentionGrid(G)), B, S, STREAM, __VA_ARGS__)

// Stage the completed HCA128 chunk across 16 CTAs. Preserve SGLang c128_v2's
// 16 groups of eight rows, ordered rescaling, and fast division rounding.
// FinishQuery consumes the completed pool for norm, RoPE and the FP8 boundary.
__device__ void HcaPoolValues(Args a, int column) {
  const int start = int(*a.position), first = (start / 128) * 128;
#if NEXRT_ROWS == 8
  if (first + 128 > start + ((a.tree_meta && a.tree_meta[0] >= 0) ? 6 : kRows))
    return;
#else
  if (first + 128 > start + kRows)
    return;
#endif
  const int t = threadIdx.x;
  // Each warp owns an independent eight-row group. Parallelize these
  // groups while preserving their local arithmetic and the final ordered fold.
  __shared__ float partial_hi[16 * 32], partial_num[16 * 32],
      partial_den[16 * 32];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int group = t / 32 + half * 8, f = column + t % 32;
    float scores[8], values[8];
#pragma unroll
    for (int row = 0; row < 8; ++row) {
      const int local = group * 8 + row, p = first + local;
      if (p >= start) {
        const int off = (p - start) * 512 + f;
        scores[row] = a.g[off] + a.ape[local * 512 + f];
        values[row] = a.u[off];
      } else {
        scores[row] = a.past_g[local * 512 + f];
        values[row] = a.past_u[local * 512 + f];
      }
    }
    float local_hi = scores[0];
#pragma unroll
    for (int row = 1; row < 8; ++row)
      local_hi = fmaxf(local_hi, scores[row]);
    float local_num = 0.f, local_den = 0.f;
#pragma unroll
    for (int row = 0; row < 8; ++row) {
      const float e = __expf(scores[row] - local_hi);
      local_num = fmaf(values[row], e, local_num);
      local_den += e;
    }
    const int out = group * 32 + t % 32;
    partial_hi[out] = local_hi;
    partial_num[out] = local_num;
    partial_den[out] = local_den;
  }
  __syncthreads();
  if (t >= 32)
    return;
  float hi = -CUDART_INF_F;
#pragma unroll
  for (int group = 0; group < 16; ++group)
    hi = fmaxf(hi, partial_hi[group * 32 + t]);
  float num = 0.f, den = 0.f;
#pragma unroll
  for (int group = 0; group < 16; ++group) {
    const int i = group * 32 + t;
    const float scale = __expf(partial_hi[i] - hi);
    num = fmaf(partial_num[i], scale, num);
    den = fmaf(partial_den[i], scale, den);
  }
  a.hca_pooled[column + t] = __fdividef(num, den);
}

template <int D, int Ratio> __device__ void Pool(Args a, int row) {
  constexpr int Threads = D == 512 ? 256 : 32, V = D / Threads;
  if (threadIdx.x >= Threads)
    return;
  constexpr int ratio = Ratio;
  const int start = int(*a.position);
  const int j = start / ratio + row;
#if NEXRT_ROWS == 8
  if ((j + 1) * ratio > start + ((a.tree_meta && a.tree_meta[0] >= 0) ? 6 : kRows))
    return;
#else
  if ((j + 1) * ratio > start + kRows)
    return;
#endif
  const int width = ratio == 4 ? 2 * D : D;
  const int history = ratio == 4 ? 16 : 128;
  const float *u = D == 512 ? a.u : a.iu, *g = D == 512 ? a.g : a.ig;
  const float *pu = D == 512 ? a.past_u : a.past_iu,
              *pg = D == 512 ? a.past_g : a.past_ig;
  const float *ape = D == 512 ? a.ape : a.iape;
  const BF *gamma = D == 512 ? a.cgamma : a.igamma;
  const int first = ratio == 4 ? 4 * j - 4 : 128 * j;
  float scores[8][V], values[8][V];
  if constexpr (Ratio == 4) {
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const int p = first + t, col = threadIdx.x * V + (t >= 4 ? D : 0);
      const bool fresh = p >= start;
      const int off = (fresh ? p - start : p % history) * width + col;
      float gv[V], uv[V], av[V];
      if (p >= 0) {
        if constexpr (V == 2) {
          const float2 z =
              *reinterpret_cast<const float2 *>((fresh ? g : pg) + off);
          const float2 y =
              *reinterpret_cast<const float2 *>((fresh ? u : pu) + off);
          gv[0] = z.x;
          gv[1] = z.y;
          uv[0] = y.x;
          uv[1] = y.y;
          if (fresh) {
            const float2 a = *reinterpret_cast<const float2 *>(
                ape + (p % ratio) * width + col);
            av[0] = a.x;
            av[1] = a.y;
          }
        } else {
          const float4 z =
              *reinterpret_cast<const float4 *>((fresh ? g : pg) + off);
          const float4 y =
              *reinterpret_cast<const float4 *>((fresh ? u : pu) + off);
          gv[0] = z.x;
          gv[1] = z.y;
          gv[2] = z.z;
          gv[3] = z.w;
          uv[0] = y.x;
          uv[1] = y.y;
          uv[2] = y.z;
          uv[3] = y.w;
          if (fresh) {
            const float4 a = *reinterpret_cast<const float4 *>(
                ape + (p % ratio) * width + col);
            av[0] = a.x;
            av[1] = a.y;
            av[2] = a.z;
            av[3] = a.w;
          }
        }
      }
#pragma unroll
      for (int i = 0; i < V; ++i) {
        scores[t][i] = p < 0 ? -CUDART_INF_F : fresh ? gv[i] + av[i] : gv[i];
        values[t][i] = p < 0 ? 0.f : uv[i];
      }
    }
  }
  float v[V], ss = 0.f;
#pragma unroll
  for (int i = 0; i < V; ++i) {
    const int feature = threadIdx.x * V + i;
    if constexpr (Ratio == 128) {
      v[i] = a.hca_pooled[feature];
    } else {
      float hi = -CUDART_INF_F, num = 0.f, den = 0.f;
#pragma unroll
      for (int t = 0; t < 8; ++t)
        hi = fmaxf(hi, scores[t][i]);
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const float e = __expf(scores[t][i] - hi);
        num += e * values[t][i];
        den += e;
      }
      // SGLang C4 compression is compiled with -use_fast_math; preserve its
      // division rounding before RMSNorm and the BF16 RoPE cache write.
      v[i] = __fdividef(num, den);
    }
    ss += v[i] * v[i];
  }
  float inv;
  if constexpr (D == 512)
    inv = rsqrtf(BlockSum<256>(ss) / D + 1e-6f);
  else
    inv = rsqrtf(Sum(ss) / D + 1e-6f);
  const int base = threadIdx.x * V;
  for (int i = 0; i < V; ++i)
    v[i] = v[i] * inv * __bfloat162float(gamma[base + i]);
  Rope<false>(v, base, D, a.freq + j * ratio * 32);
  if constexpr (D == 512) {
    if (base < 448) {
      for (int i = 0; i < V; ++i)
        v[i] = Round(v[i]);
      FP8QDQ(v, 32);
    }
  } else
    HadamardFP8(v, a.ik_payload + j * 128, a.ik_scale + j);
  for (int i = 0; i < V; ++i) {
    if constexpr (D == 512)
      a.cache[j * D + base + i] = __float2bfloat16_rn(v[i]);
    else
      a.icache[j * D + base + i] = v[i];
  }
}

#if NEXRT_ROWS == 8
template <int D> __device__ void PoolBranch4(Args a) {
  constexpr int Threads = D == 512 ? 256 : 32, V = D / Threads;
  if (threadIdx.x >= Threads || !a.tree_meta)
    return;
  const int j = a.tree_meta[3];
  if (j < 0)
    return;
  const int b = a.tree_meta[0];
  const int start = int(*a.position);
  constexpr int ratio = 4, width = 2 * D, history = 16;
  const float *u = D == 512 ? a.u : a.iu, *g = D == 512 ? a.g : a.ig;
  const float *pu = D == 512 ? a.past_u : a.past_iu,
              *pg = D == 512 ? a.past_g : a.past_ig;
  const float *ape = D == 512 ? a.ape : a.iape;
  const BF *gamma = D == 512 ? a.cgamma : a.igamma;
  const int first = 4 * j - 4;
  float scores[8][V], values[8][V];
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    const int p = first + t, col = threadIdx.x * V + (t >= 4 ? D : 0);
    const bool fresh = p >= start;
    int src_r = p - start;
    if (fresh && src_r > b)
      src_r = 6 + (src_r - b - 1);
    const int off = (fresh ? src_r : p % history) * width + col;
    float gv[V] = {}, uv[V] = {}, av[V] = {};
    if (p >= 0) {
      if constexpr (V == 2) {
        const float2 z =
            *reinterpret_cast<const float2 *>((fresh ? g : pg) + off);
        const float2 y =
            *reinterpret_cast<const float2 *>((fresh ? u : pu) + off);
        gv[0] = z.x;
        gv[1] = z.y;
        uv[0] = y.x;
        uv[1] = y.y;
        if (fresh) {
          const float2 ap =
              *reinterpret_cast<const float2 *>(ape + (p % ratio) * width + col);
          av[0] = ap.x;
          av[1] = ap.y;
        }
      } else {
        const float4 z =
            *reinterpret_cast<const float4 *>((fresh ? g : pg) + off);
        const float4 y =
            *reinterpret_cast<const float4 *>((fresh ? u : pu) + off);
        gv[0] = z.x;
        gv[1] = z.y;
        gv[2] = z.z;
        gv[3] = z.w;
        uv[0] = y.x;
        uv[1] = y.y;
        uv[2] = y.z;
        uv[3] = y.w;
        if (fresh) {
          const float4 ap =
              *reinterpret_cast<const float4 *>(ape + (p % ratio) * width + col);
          av[0] = ap.x;
          av[1] = ap.y;
          av[2] = ap.z;
          av[3] = ap.w;
        }
      }
    }
#pragma unroll
    for (int i = 0; i < V; ++i) {
      scores[t][i] = p < 0 ? -CUDART_INF_F : fresh ? gv[i] + av[i] : gv[i];
      values[t][i] = p < 0 ? 0.f : uv[i];
    }
  }
  float v[V], ss = 0.f;
#pragma unroll
  for (int i = 0; i < V; ++i) {
    float hi = -CUDART_INF_F, num = 0.f, den = 0.f;
#pragma unroll
    for (int t = 0; t < 8; ++t)
      hi = fmaxf(hi, scores[t][i]);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const float e = __expf(scores[t][i] - hi);
      num += e * values[t][i];
      den += e;
    }
    v[i] = __fdividef(num, den);
    ss += v[i] * v[i];
  }
  float inv;
  if constexpr (D == 512)
    inv = rsqrtf(BlockSum<256>(ss) / D + 1e-6f);
  else
    inv = rsqrtf(Sum(ss) / D + 1e-6f);
  const int base = threadIdx.x * V;
  for (int i = 0; i < V; ++i)
    v[i] = v[i] * inv * __bfloat162float(gamma[base + i]);
  Rope<false>(v, base, D, a.freq + j * ratio * 32);
  if constexpr (D == 512) {
    if (base < 448) {
      for (int i = 0; i < V; ++i)
        v[i] = Round(v[i]);
      FP8QDQ(v, 32);
    }
    for (int i = 0; i < V; ++i)
      a.br_cache[base + i] = __float2bfloat16_rn(v[i]);
  } else {
    HadamardFP8(v, a.br_ik_payload, a.br_ik_scale);
    for (int i = 0; i < V; ++i)
      a.br_icache[base + i] = v[i];
  }
}
#endif

template <int N, bool Fold>
__device__ __forceinline__ BF FrontValue(Args a, int row, int col) {
  if constexpr (!Fold)
    return (N == 1024 ? a.qa : a.kv)[row * N + col];
  const float *parts = N == 1024 ? a.qa_parts : a.kv_parts;
  const uint8_t *ws = N == 1024 ? a.qa_scale : a.kv_scale;
  const int i = row * N + col;
  float total = 0.f;
#pragma unroll
  for (int b = 0; b < 32; ++b) {
    const unsigned we = ws[(col / 128) * 32 + b];
    const unsigned xe = a.xs[row * 128 + b * 4];
    const float scale = __uint_as_float(we == 0 ? 0x00400000u : we << 23) *
                        __uint_as_float(xe == 0 ? 0x00400000u : xe << 23);
    total = fmaf(parts[b * 8 * N + i], scale, total);
  }
  const BF value = __float2bfloat16_rn(total);
  (N == 1024 ? a.qa : a.kv)[i] = value;
  return value;
}

// A caller may supply contiguous BF16 views at a non-vector-aligned offset.
template <typename Packet>
__device__ __forceinline__ Packet PreparePacket(const BF *src) {
  if ((reinterpret_cast<uintptr_t>(src) & (alignof(Packet) - 1)) == 0)
    return *reinterpret_cast<const Packet *>(src);
  unsigned short words[sizeof(Packet) / sizeof(BF)];
#pragma unroll
  for (int i = 0; i < sizeof(Packet) / sizeof(BF); ++i)
    asm volatile("ld.volatile.global.u16 %0, [%1];"
                 : "=h"(words[i]) : "l"(src + i));
  Packet result;
  __builtin_memcpy(&result, words, sizeof(Packet));
  return result;
}

constexpr bool kPackedPrepare = kRows == 4 || kRows == 6 || kRows == 8;
template <bool Draft>
constexpr int kWindowJobs = kPackedPrepare ? 32 : (Draft ? 128 : 127);

template <bool Fold, int Ratio, bool Draft = false, bool KeysOnly = false,
          bool QReady = false>
__global__ void Prepare(AttentionLaunchArgs launch) {
  const Args a = RequestArgs(launch);
  const int job = blockIdx.x + (KeysOnly ? kRows : 0), t = threadIdx.x;
  constexpr int WindowEnd = 2 * kRows + kWindowJobs<Draft>;
  constexpr int History = Draft ? 128 : 127;
  // The position and committed history are stable through preparation. With
  // row-ready queries, publication still follows the wait for FrontFold.
  constexpr bool Preload = kPackedPrepare && !Draft;
  const int history_row = (job - 2 * kRows) * 4 + t / 64;
  auto ring_packet = [&](int position) {
    const int p = position - History + history_row;
    return p >= 0 ? PreparePacket<uint4>(a.ring + (p % 128) * 512 + (t % 64) * 8)
                  : make_uint4(0, 0, 0, 0);
  };
  if constexpr (!QReady) NEXRT_PDL_TRIGGER();
  int start;
  uint4 packet;
  uint2 gamma;
  if constexpr (Preload) {
    start = int(*a.position);
    if (job < kRows)
      gamma = PreparePacket<uint2>(a.qgamma + t * 4);
    else if (job < 2 * kRows)
      gamma.x = PreparePacket<unsigned>(a.kgamma + t * 2);
    else if (job < WindowEnd && history_row < History)
      packet = ring_packet(start);
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (QReady) {
    // The consumer can observe its epoch only after FrontFold has finished.
    __threadfence();
    NEXRT_PDL_TRIGGER();
  }
  if constexpr (!Preload) start = int(*a.position);
  if (job < kRows) {
    // The projection columns and output transforms are independent. Only
    // the variance reduction uses SGLang's one-warp arithmetic order.
    __shared__ BF folded[Fold ? 1024 : 1];
    __shared__ float inverse;
    if constexpr (Fold) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int k = t + i * 256;
        folded[k] = FrontValue<1024, true>(a, job, k);
      }
      __syncthreads();
    }
    if (t < 32) {
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const int k = i / 8 * 256 + t * 8 + i % 8;
        const float value =
            __bfloat162float(Fold ? folded[k] : a.qa[job * 1024 + k]);
        ss = __fadd_rn(ss, __fmul_rn(value, value));
      }
      for (int d = 1; d < 32; d *= 2)
        ss += __shfl_xor_sync(0xffffffff, ss, d);
      if (t == 0)
        inverse = rsqrtf(ss / 1024 + 1e-6f);
    }
    __syncthreads();
    float values[4], maximum = 1.e-4f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int k = t * 4 + i;
      const float value =
          __bfloat162float(Fold ? folded[k] : a.qa[job * 1024 + k]);
      const BF gain = Preload ? reinterpret_cast<const BF *>(&gamma)[i] : a.qgamma[k];
      const BF rounded = __float2bfloat16_rn(
          __fmul_rn(__fmul_rn(value, inverse), __bfloat162float(gain)));
      a.qr[job * 1024 + k] = rounded;
      values[i] = __bfloat162float(rounded);
      maximum = fmaxf(maximum, fabsf(values[i]));
    }
    maximum = Max(maximum);
    const bool finite = kPackedPrepare && isfinite(maximum);
    // Every input to the maximum is already rounded to BF16 (or the floor).
    // 448 equals 1.75 * 2^8. Equality needs no upward exponent adjustment.
    const unsigned bits = __float_as_uint(maximum);
    const int exponent = finite ? int(bits >> 23) - 135 + ((bits & 0x7fffff) > 0x600000)
                                : static_cast<int>(ceilf(log2f(maximum / 448.f)));
    const float inv_scale = __uint_as_float((127u - unsigned(exponent)) << 23);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float value = finite ? values[i] * inv_scale : ldexpf(values[i], -exponent);
      a.qrq[job * 1024 + t * 4 + i] = __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
    }
    if (t % 32 < 4)
      a.qrs[job * 32 + t / 32 * 4 + t % 32] = exponent + 127;
    if constexpr (QReady) {
      __syncthreads();
      if (t == 0) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> ready(a.q_ready[job]);
        ready.store(ready.load(cuda::memory_order_relaxed) + 1u,
                    cuda::memory_order_release);
      }
    }
  } else if (job < 2 * kRows) {
    const int row = job - kRows, base = t * 2;
    float v[2];
    float ss = 0.f;
    for (int i = 0; i < 2; ++i) {
      v[i] = __bfloat162float(FrontValue<512, Fold>(a, row, base + i));
      ss += v[i] * v[i];
    }
    const float inv = rsqrtf(BlockSum<256>(ss) / 512 + 1e-6f);
    for (int i = 0; i < 2; ++i) {
      const BF gain = Preload ? reinterpret_cast<const BF *>(&gamma)[i] : a.kgamma[base + i];
      v[i] = v[i] * inv * __bfloat162float(gain);
    }
#if NEXRT_ROWS == 8
    const int r_off = Draft ? (row == kDraftRows ? 0 : row) : RowOffset(a, row);
    Rope(v, base, 512, a.freq + (start + r_off) * 32);
#else
    Rope(v, base, 512, a.freq + (start + (Draft && row == kDraftRows ? 0 : row)) * 32);
#endif
    if (base < 448) {
      // Main KV uses fused_k_norm_rope_flashmla: FP32 norm directly to FP8.
      FP8QDQ(v, 32);
    }
    for (int i = 0; i < 2; ++i)
      a.window[((Draft ? 128 : 127) + row) * 512 + base + i] =
          __float2bfloat16_rn(v[i]);
  } else if (job < WindowEnd) {
    if constexpr (kPackedPrepare) {
      if (history_row < History) {
        if constexpr (!Preload) packet = ring_packet(start);
        reinterpret_cast<uint4 *>(a.window)[history_row * 64 + t % 64] = packet;
      }
    } else {
      const int row = job - 2 * kRows, p = start - History + row;
      for (int i = t; i < 512; i += 256)
        a.window[row * 512 + i] =
            p >= 0 ? a.ring[(p % 128) * 512 + i] : __float2bfloat16_rn(0.f);
    }
  } else if constexpr (Ratio == 128) {
    HcaPoolValues(a, (job - WindowEnd) * 32);
  } else if constexpr (Ratio == 4) {
    constexpr int pools = 2;
#if NEXRT_ROWS == 8
    if (job < WindowEnd + pools) {
      Pool<512, 4>(a, job - WindowEnd);
    } else if (job < WindowEnd + 2 * pools) {
      if (a.ratio == 4)
        Pool<128, 4>(a, job - WindowEnd - pools);
    } else if (job == WindowEnd + 4) {
      PoolBranch4<512>(a);
    } else if (job == WindowEnd + 5) {
      if (a.ratio == 4)
        PoolBranch4<128>(a);
    }
#else
    if (job < WindowEnd + pools) {
      Pool<512, 4>(a, job - WindowEnd);
    } else if (a.ratio == 4)
      Pool<128, 4>(a, job - WindowEnd - pools);
#endif
  }
}

__device__ __forceinline__ void FinishHead(const BF *raw, BF *out, const float2 *freq,
                                           int t = threadIdx.x) {
  float values[16], ss = 0.f;
  for (int i = 0; i < 16; ++i) {
    const int k = t * 8 + (i / 8) * 256 + i % 8;
    values[i] = __bfloat162float(raw[k]);
    ss = fmaf(values[i], values[i], ss);
  }
  const float inv = rsqrtf(Sum(ss) / 512 + 1e-6f);
  for (int chunk = 0; chunk < 2; ++chunk) {
    float v[8];
    for (int i = 0; i < 8; ++i)
      v[i] = Round(values[chunk * 8 + i] * inv);
    const int base = chunk * 256 + t * 8;
    Rope(v, base, 512, freq);
    for (int i = 0; i < 8; ++i)
      out[base + i] = __float2bfloat16_rn(v[i]);
  }
}

template <bool Draft = false, bool WarpOnly = false> __global__ void FinishQuery(AttentionLaunchArgs launch) {
  const Args a = RequestArgs(launch);
  NEXRT_PDL_ENTER();
  const int job = blockIdx.x, t = threadIdx.x, start = int(*a.position);
  if (job < kRows * 8) {
    if (t >= 32)
      return;
    const int row = job / 8;
#if NEXRT_ROWS == 8
    const int r_off = Draft ? (row == kDraftRows ? 0 : row) : RowOffset(a, row);
    FinishHead(a.qraw + job * 512, a.q + job * 512,
               a.freq + (start + r_off) * 32);
#else
    FinishHead(a.qraw + job * 512, a.q + job * 512,
               a.freq + (start + (Draft && row == kDraftRows ? 0 : row)) * 32);
#endif
  } else if (!WarpOnly && a.ratio == 128) {
    Pool<512, 128>(a, 0);
  } else {
    if constexpr (kBypassCompleteCsa) {
      if (start <= kLastCompleteCsaPosition)
        return;
    }
    if (t >= 32)
      return;
    const int h = job - kRows * 8, row = h / 64, base = t * 4;
    float v[4];
    for (int i = 0; i < 4; ++i)
      v[i] = __bfloat162float(a.iqraw[h * 128 + base + i]);
#if NEXRT_ROWS == 8
    const int r_off = Draft ? (row == kDraftRows ? 0 : row) : RowOffset(a, row);
    Rope<false>(v, base, 128,
                a.freq + (start + r_off) * 32);
#else
    Rope<false>(v, base, 128,
                a.freq + (start + (Draft && row == kDraftRows ? 0 : row)) * 32);
#endif
    HadamardFP8(v, a.iq_payload + h * 128, a.iq_scale + h);
    if (t == 0)
      a.index_effective_weights[h] =
          Round(a.index_weights[h]) * 0.011048543456039806f * a.iq_scale[h];
    for (int i = 0; i < 4; ++i)
      a.iq[h * 128 + base + i] = v[i];
  }
}

#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8
#include "projection_native.cuh"
#include "head_query.cuh"
#endif

__device__ __forceinline__ void AttentionCopy16(void *dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
                   unsigned(__cvta_generic_to_shared(dst))),
               "l"(src)
               : "memory");
}

#include "indexer_native.cuh"
#include "indexer_rows.cuh"

// The model supports CSA4 and HCA128. Expose their fixed divisors to nvcc;
// a generic integer divide in each Key lookup expands into reciprocal/correction.
__device__ __forceinline__ int CompressedLength(int position, int ratio) {
  return ratio == 4 ? position / 4 : position / 128;
}

template <bool Draft = false> __device__ const BF *Key(Args a, int row, int i) {
  if constexpr (Draft) {
    const int context = min(int(*a.position), 128);
    if (i < context)
      return a.window + (128 - context + i) * 512;
    return i < context + kDraftRows ? a.window + (128 + i - context) * 512 : nullptr;
  }
#if NEXRT_ROWS == 8
  const int r_off = RowOffset(a, row);
  const int pos = int(*a.position) + r_off;
  if (i < 128) {
    if (pos - i < 0)
      return nullptr;
    int wrow = r_off - i;
    if (a.tree_meta && row >= 6 && wrow >= 0) {
      const int b = a.tree_meta[0], p7 = a.tree_meta[1];
      if (b >= 0) {
        if (row == 6) {
          if (wrow > b)
            wrow = 6;
        } else if (p7 == 6) {
          if (wrow > b)
            wrow = 6 + (wrow - b - 1);
        } else {
          if (wrow > p7)
            wrow = 7;
        }
      }
    }
    return a.window + (127 + wrow) * 512;
  }
  if (!a.ratio)
    return nullptr;
  int j = a.ratio == 4 ? a.selected[row * 512 + i - 128] : i - 128;
  if (j < 0 || j >= CompressedLength(pos + 1, a.ratio))
    return nullptr;
  if (a.ratio == 4 && a.tree_meta && row >= 6 && j == a.tree_meta[3])
    return a.br_cache;
  return a.cache + j * 512;
#else
  const int pos = int(*a.position) + row;
  if (i < 128)
    return pos - i >= 0 ? a.window + (row + 127 - i) * 512 : nullptr;
  if (!a.ratio)
    return nullptr;
  int j = a.ratio == 4 ? a.selected[row * 512 + i - 128] : i - 128;
  return j >= 0 && j < CompressedLength(pos + 1, a.ratio) ? a.cache + j * 512 : nullptr;
#endif
}

#include "attention_native.cuh"

} // namespace nexrt::dsv4_flash

extern "C" size_t AttentionHcaPlanBytes() {
#if NEXRT_BATCH_SIZE == 4 && NEXRT_ROWS == 6
  return sizeof(nexrt::dsv4_flash::HcaPlan);
#else
  return 0;
#endif
}

#if NEXRT_BATCH_SIZE == 1 && (NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8)
extern "C" int AttentionQuery(const nexrt::dsv4_flash::Args *a, const uint4 *weights,
                              const uint8_t *scales, cudaStream_t stream) {
  using namespace nexrt::dsv4_flash;
  if (!a || a->ratio == 4 || !weights || !scales)
    return cudaErrorInvalidValue;
  return NEXRT_LAUNCH_PDL(HeadQuery, 8 * kHeadCluster, 256, kHeadStagesBytes,
                            stream, *a, weights, scales);
}
#elif NEXRT_BATCH_SIZE >= 2 && (NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || (NEXRT_BATCH_SIZE == 2 && NEXRT_ROWS == 8))
extern "C" int AttentionBatchQuery(const nexrt::dsv4_flash::Args *p, const uint4 *weights,
                                   const uint8_t *scales, cudaStream_t stream) {
  using namespace nexrt::dsv4_flash;
  if (!p || p[0].ratio == 4 || !weights || !scales)
    return cudaErrorInvalidValue;
  AttentionLaunchArgs launch{};
  launch.requests[0] = p[0];
  for (int r = 1; r < kBatchSize; ++r) {
    if (p[r].ratio != p[0].ratio || p[r].draft_rows != p[0].draft_rows ||
        p[r].qrq != p[0].qrq + r * kRows * 1024 || p[r].qrs != p[0].qrs + r * kRows * 32)
      return cudaErrorInvalidValue;
    launch.requests[r] = p[r];
  }
  return NEXRT_LAUNCH_PDL(HeadQueryBS2, 8 * kHeadBatchCluster, 256, kHeadBatchStagesBytes,
                            stream, launch, weights, scales);
}
#endif

extern "C" int AttentionConfigure() {
  using namespace nexrt::dsv4_flash;
#if NEXRT_BATCH_SIZE == 1 && (NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8)
  if constexpr (kHeadCluster == 16) {
    const auto rc = cudaFuncSetAttribute(HeadQuery, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (rc != cudaSuccess) return rc;
  }
  const auto head_rc = cudaFuncSetAttribute(HeadQuery, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            kHeadStagesBytes);
  if (head_rc != cudaSuccess) return head_rc;
#elif NEXRT_BATCH_SIZE >= 2 && (NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || (NEXRT_BATCH_SIZE == 2 && NEXRT_ROWS == 8))
  const auto head_bs2_rc = cudaFuncSetAttribute(
      HeadQueryBS2, cudaFuncAttributeMaxDynamicSharedMemorySize, kHeadBatchStagesBytes);
  if (head_bs2_rc != cudaSuccess) return head_bs2_rc;
#endif
  const auto status = cudaFuncSetAttribute(
      NativeAttention<>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
  if (status != cudaSuccess)
    return status;
  const auto draft_status =
      cudaFuncSetAttribute(NativeAttention<true>,
                           cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
  if (draft_status != cudaSuccess)
    return draft_status;
  if constexpr (kBatchSize * kDraftRows * 8 > 132) {
    const auto rc = cudaFuncSetAttribute(NativeAttention<true, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    if (rc != cudaSuccess) return rc;
  }
  const auto native2_status = cudaFuncSetAttribute(
      NativeAttention<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
  if (native2_status != cudaSuccess)
    return native2_status;
#if NEXRT_BATCH_SIZE > 1 || NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8
#if NEXRT_BATCH_SIZE == 4 && NEXRT_ROWS == 6
  const auto plan_status = cudaFuncSetAttribute(
      PlannedHcaAttention, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
  if (plan_status != cudaSuccess)
    return plan_status;
#endif
  const auto tma_status = cudaFuncSetAttribute(
      HcaAttentionTma, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
  if (tma_status != cudaSuccess)
    return tma_status;
#endif
  return cudaFuncSetAttribute(IndexScoreLean<(kRows == 4 ? 2 : 4)>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              indexer_rows::SmemBytes<2, (kRows == 4 ? 2 : 4)>());
}

// Decisions 3-4: the selection. Capacity <= 8192 rows: the register top-k (Select;
// top-1's kernel up to 4096 rows). Above, without indexer CP: SelectRows, by each row's
// visible keys (register path <= 8192, streaming <= 16448, sampled threshold above), so
// a graph built for a long context serves a short request at that request's cost (c021).
// Under indexer CP: by parts with the group's merge (SelectParts).
static void LaunchSelection(const nexrt::dsv4_flash::AttentionLaunchArgs &launch, cudaStream_t stream) {
  using namespace nexrt::dsv4_flash;
#if NEXRT_BATCH_SIZE > 1
  const Args &a = launch.requests[0];
#else
  const Args &a = launch;
#endif
  if (a.capacity <= 4096)
    NEXRT_ATTENTION_LAUNCH((Select<128>), (kRows), (1024), (0), (stream), launch);
  else if (a.capacity <= 8192)
    NEXRT_ATTENTION_LAUNCH((Select<256>), (kRows), (1024), (0), (stream), launch);
  else if (a.cp_size > 1)
    NEXRT_ATTENTION_LAUNCH((SelectParts), (dim3(a.select_parts, kRows)), (1024), (0), (stream), launch);
  else
    NEXRT_ATTENTION_LAUNCH((SelectRows), (kRows), (1024), (0), (stream), launch);
}

template <bool Draft = false, bool Grouped = false>
static void LaunchCombine(const nexrt::dsv4_flash::AttentionLaunchArgs &launch, int tiles,
                          cudaStream_t stream) {
  using namespace nexrt::dsv4_flash;
  constexpr int kCombineZ =
      (((Grouped || kBatchSize >= 2) && (kRows == 4 || kRows == 6)) || kRows == 8) ? 1 : 2;
  constexpr int kCombineThreads = kCombineZ == 1 ? 256 : 128;
  if (tiles <= 32)
    NEXRT_ATTENTION_LAUNCH((CombineAttention<Draft, Grouped, 1>), (dim3(kRows, 8, kCombineZ)),
                       (kCombineThreads), (0), (stream), launch);
  else
    NEXRT_ATTENTION_LAUNCH((CombineAttention<Draft, Grouped, 5>), (dim3(kRows, 8, kCombineZ)),
                       (kCombineThreads), (0), (stream), launch);
}

static int LaunchAttentionStage(const nexrt::dsv4_flash::Args *p, int stage, cudaStream_t stream,
                                const uint8_t *next_weight, unsigned next_bytes) {
  using namespace nexrt::dsv4_flash;
  if (!p) return cudaErrorInvalidValue;
#if NEXRT_BATCH_SIZE > 1
  AttentionLaunchArgs launch{};
  for (int r = 0; r < kBatchSize; ++r) {
    if (p[r].ratio != p[0].ratio || p[r].capacity != p[0].capacity ||
        p[r].draft_rows != p[0].draft_rows || p[r].cp_size != p[0].cp_size)
      return cudaErrorInvalidValue;
    launch.requests[r] = p[r];
  }
  for (Args &request : launch.requests) {
    if (request.cp_size < 1) request.cp_size = 1;
    if (request.select_parts < 1) {
      const int parts = (request.capacity + 8191) / 8192;
      request.select_parts = parts < 2 ? 2 : parts > 8 ? 8 : parts;
    }
  }
  Args &a = launch.requests[0];
#else
  AttentionLaunchArgs launch = *p;
  Args &a = launch;
#endif
#if NEXRT_BATCH_SIZE == 4 && NEXRT_ROWS == 6
  if (stage == 9) {
    if (!a.hca_plan || a.ratio != 128 || a.draft_rows)
      return cudaErrorInvalidValue;
    return NEXRT_LAUNCH_PDL(BuildHcaPlan, 1, 32, 0, stream, launch);
  }
#endif
  // Callers that fill only the received fields (the runtime's tests) get no indexer
  // CP and the capacity's default parts.
  if (a.cp_size < 1)
    a.cp_size = 1;
  if (a.select_parts < 1) {
    const int parts = (a.capacity + 8191) / 8192;
    a.select_parts = parts < 2 ? 2 : parts > 8 ? 8 : parts;
  }
#if NEXRT_ROWS == 8
  const int csa_pools = a.tree_meta ? 6 : 4;
#else
  constexpr int csa_pools = 4;
#endif
  if (stage == 8 && (kRows == 4 || kRows == 6 || kRows == 8) && a.ratio == 4 && a.q_ready) {
    NEXRT_ATTENTION_LAUNCH((Prepare<false, 4, false, false, true>), (2 * kRows + kWindowJobs<false> + csa_pools), (256), (0), (stream), launch);
  } else if (stage == 6 && (kRows == 4 || kRows == 6 || kRows == 8) && a.ratio == 4) {
    NEXRT_ATTENTION_LAUNCH((Prepare<false, 4>), (kRows), (256), (0), (stream), launch);
  } else if (stage == 7 && (kRows == 4 || kRows == 6 || kRows == 8) && a.ratio == 4) {
    NEXRT_ATTENTION_LAUNCH((Prepare<false, 4, false, true>), (kRows + kWindowJobs<false> + csa_pools), (256), (0), (stream), launch);
  } else if (stage == 0) {
    if (a.draft_rows)
      NEXRT_ATTENTION_LAUNCH((Prepare<false, 0, true>), (2 * kRows + kWindowJobs<true>), (256), (0), (stream), launch);
    else if (a.ratio == 4)
      // The FP8 qa/kv partials are folded by FrontFold (finish=True, its
      // per-row CTAs) with the same arithmetic as FrontValue<N, true>.
      NEXRT_ATTENTION_LAUNCH((Prepare<false, 4>), (2 * kRows + kWindowJobs<false> + csa_pools), (256), (0), (stream), launch);
    else if (a.ratio == 128)
      NEXRT_ATTENTION_LAUNCH((Prepare<false, 128>), (2 * kRows + kWindowJobs<false> + 16), (256), (0), (stream), launch);
    else
      NEXRT_ATTENTION_LAUNCH((Prepare<false, 0>), (2 * kRows + kWindowJobs<false>), (256), (0), (stream), launch);
  } else if (stage == 1) {
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8
    if (a.draft_rows)
      NEXRT_ATTENTION_LAUNCH((FinishQuery<true, true>), (kRows * 8), (32), (0), (stream), launch);
    else if (a.ratio != 128)
      NEXRT_ATTENTION_LAUNCH((FinishQuery<false, true>), (kRows * (a.ratio == 4 ? 72 : 8)),
                               (32), (0), (stream), launch);
    else
#endif
    if (a.draft_rows)
      NEXRT_ATTENTION_LAUNCH((FinishQuery<true>), (kRows * 8), (256), (0), (stream), launch);
    else
      NEXRT_ATTENTION_LAUNCH((FinishQuery<false>), (kRows * 8 + (a.ratio == 4     ? kRows * 64
                                 : a.ratio == 128 ? 1
                                                  : 0)), (256), (0), (stream), launch);
  } else if ((stage == 2 || stage == 4) && a.ratio == 4) {
    if (a.capacity <= 8192 && a.cp_size <= 1) {
      // c016: up to 8192 rows top-1's one-row, one-tile CTAs: in the graph their
      // shorter per-CTA latency wins (c012's Lean lost 13 us a step at 8192 context).
      NEXRT_ATTENTION_LAUNCH((IndexScore), (dim3((a.capacity + 63) / 64, kRows)), (128), (0),
                         (stream), launch);
    } else {
      // Two query rows per CTA, at most 132 tile CTAs per query pair. M4 uses
      // two copy stages and a two-resident launch bound, selected on H200;
      // M6/M8 retain their four-stage pipeline. Each CTA loops over the
      // 132 tile CTAs looping over the visible tiles of this rank's parts (bitwise
      // to IndexScore).
      const int tiles = ((a.capacity + 63) / 64 + a.cp_size - 1) / a.cp_size + 1;
      NEXRT_ATTENTION_LAUNCH((IndexScoreLean<(kRows == 4 ? 2 : 4)>), (dim3(tiles < 132 ? tiles : 132, (kRows + 1) / 2)), (128),
                         (indexer_rows::SmemBytes<2, (kRows == 4 ? 2 : 4)>()), (stream), launch);
    }
    LaunchSelection(launch, stream);
  } else if (stage == 5 && a.ratio == 4) {
    LaunchSelection(launch, stream);
  } else if (stage == 3) {
    const int tiles = (128 + a.draft_rows +
                       (a.ratio == 4     ? 512
                        : a.ratio == 128 ? a.capacity
                                         : 0) +
                       63) /
                      64;
    if (a.draft_rows && kBatchSize * kDraftRows * 8 > 132)
      NEXRT_ATTENTION_LAUNCH((NativeAttention<true, true>), (dim3(kRows, tiles, 1)), (kGroupedAttentionThreads), (65536), (stream), launch, next_weight, next_bytes);
    else if (a.draft_rows)
      NEXRT_ATTENTION_LAUNCH((NativeAttention<true>), (dim3(kRows, tiles, 1)), (kUngroupedAttentionThreads), (65536), (stream), launch, next_weight, next_bytes);
    else if (((kBatchSize * kRows >= 12 && a.ratio == 4) || (kBatchSize * kRows * 7 > 132 && !a.ratio)) ||
             (a.ratio == 128 && a.capacity > (132 / (kBatchSize * kRows) - 5) * 64 - 128)) {
      // FlashMLA grouping bounds every row's live parts by ceil(132 / M),
      // including short positions in a graph allocated for a long context.
      // Unequal contexts can assign most parts to one request. Bound by
      // one request's M, then let the device skip invisible parts.
      constexpr int MaxParts = (132 + kRows - 1) / kRows;
      const int parts = tiles < MaxParts ? tiles : MaxParts;
#if NEXRT_BATCH_SIZE > 1 || NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8
      if (a.ratio == 128 && a.capacity >= 2048) {
        HcaCacheMaps maps;
        const auto status = EncodeHcaCaches(launch, &maps);
        if (status != cudaSuccess)
          return status;
#if NEXRT_BATCH_SIZE == 4 && NEXRT_ROWS == 6
        if (a.hca_plan) {
          const auto rc = NEXRT_LAUNCH_PDL(PlannedHcaAttention, kHcaWorkers, kHcaTmaThreads, 65536,
                                             stream, launch, maps, next_weight, next_bytes);
          if (rc != cudaSuccess)
            return rc;
          return NEXRT_ATTENTION_LAUNCH((CombineAttention<false, true, 2, true>),
                                         (dim3(kRows, 8)), 256, 0, stream, launch);
        }
#endif
        NEXRT_ATTENTION_LAUNCH((HcaAttentionTma), (dim3(kRows, parts, 1)),
                                 (kHcaTmaThreads), (65536), (stream), launch, maps, next_weight, next_bytes);
      } else
#endif
      {
        NEXRT_ATTENTION_LAUNCH((NativeAttention<false, true>), (dim3(kRows, parts, 1)),
                           (kGroupedAttentionThreads), (65536), (stream), launch, next_weight, next_bytes);
      }
    }
    else
      NEXRT_ATTENTION_LAUNCH((NativeAttention<>), (dim3(kRows, tiles, 1)), (kUngroupedAttentionThreads), (65536), (stream), launch, next_weight, next_bytes);
    if (a.draft_rows && kBatchSize * kDraftRows * 8 > 132)
      LaunchCombine<true, true>(launch, tiles, stream);
    else if (a.draft_rows)
      LaunchCombine<true>(launch, tiles, stream);
    else if (((kBatchSize * kRows >= 12 && a.ratio == 4) || (kBatchSize * kRows * 7 > 132 && !a.ratio)) ||
             (a.ratio == 128 && a.capacity > (132 / (kBatchSize * kRows) - 5) * 64 - 128)) {
      constexpr int MaxParts = (132 + kRows - 1) / kRows;
      const int parts = tiles < MaxParts ? tiles : MaxParts;
      LaunchCombine<false, true>(launch, parts, stream);
    }
    else
      LaunchCombine<>(launch, tiles, stream);
  } else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}

extern "C" int AttentionStage(const nexrt::dsv4_flash::Args *p, int stage, cudaStream_t stream) {
  return LaunchAttentionStage(p, stage, stream, nullptr, 0);
}

#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8
extern "C" int AttentionCorePrefetch(const nexrt::dsv4_flash::Args *p, const uint8_t *weight,
                                     unsigned bytes, cudaStream_t stream) {
  if (!weight || reinterpret_cast<uintptr_t>(weight) % 16 ||
      (bytes != 4 * 1024 * 1024 && bytes != 8 * 1024 * 1024))
    return cudaErrorInvalidValue;
  return LaunchAttentionStage(p, 3, stream, weight, bytes);
}
#endif
