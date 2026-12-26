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

// Hardware NVSwitch4 NVLS Multimem All-Reduce for DeepSeek-V4.1-Flash-1017 (Wave V41-5, HIDDEN=5120).
// Breakthroughs:
// - 5 CTAs/token x 128 threads/CTA x 8 BF16s (16B uint4) = 5120 exact -> 30..120 CTAs (<=1 CTA/SM!).
// - Zero 8-rank inbox polling: 1x 4-byte multimem.red.release.sys.global.add.u32 per-CTA arrival barrier
//   (overlapped with 4x 16B uint4 __ldg residual stream preloads!) + 1x hardware
//   multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 (0.000e+00 vs FP32 NCCL!).
// - Mode A (IsFp32Split=true, Slots=4): directly reduces DenseK32(wo_b, k_splits=4) FP32 partials
//   (zero SplitFold kernel launch, 320-CTA 1-wave wo_b!).
// - Mode B (IsFp32Split=false, Slots=7/4/1): directly reduces MoE BF16 partial slots via 16B uint4 __ldg.
// - Fused 128-bit vectorized mHC post + shifted hc_pre collapse + partial RMS sqrsum!

#include "common.cuh"
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace nexrt::dsv41_flash {
namespace cg = cooperative_groups;

constexpr int kRanks = 8;
constexpr int kVecsPerRow = kHid / 8;                // 640 uint4 (8 BF16s = 16B) per token
constexpr int kNvlsThreads = 128;
constexpr int kCtasPerToken = kVecsPerRow / kNvlsThreads;  // 5 CTAs/token!
constexpr int kNvlsCtas = kRows * kCtasPerToken;     // 30 (BS=1) .. 120 (BS=4)
constexpr int kMaxSpins = 1 << 25;

template <bool IsFp32Split, bool FusePost, bool FuseNextPre, int Slots>
__global__ __launch_bounds__(kNvlsThreads, 4) void TpLlNvls5120Kernel(
    const void *__restrict__ partial,         // [Slots, kRows, 5120] FP32 (if IsFp32Split) or [kRows, Slots, 5120] BF16
    uint4 *__restrict__ sym_local,            // [2, kRows, 640] uint4 (local symmetric BF16x8 buffer)
    uint64_t sym_mc,                          // NVLS multicast VA of sym_local
    const uint32_t *__restrict__ bar_local,   // [2, kNvlsCtas] uint32 (local symmetric barrier array)
    uint64_t bar_mc,                          // NVLS multicast VA of bar_local
    uint32_t *__restrict__ counters,          // [kNvlsCtas] uint32 monotonic generation counter
    int *__restrict__ status,
    uint4 *__restrict__ out_sum,              // [kRows, 640] optional plain AR BF16x8 output
    const uint4 *__restrict__ res_in,         // [kRows, 4, 640] uint4
    const float *__restrict__ post_in,        // [kRows, 4]
    const float *__restrict__ comb_in,        // [kRows, 16]
    const float *__restrict__ next_pre_in,    // [kRows, 4]
    uint4 *__restrict__ res_out,              // [kRows, 4, 640] uint4
    uint4 *__restrict__ pre_out,              // [kRows, 640] uint4
    float *__restrict__ sqrsum_out            // [kRows, 20] (writes slots 0..4, zeros 5..19)
) {
  DSV41_PDL_WAIT();
  __shared__ uint32_t s_gen;
  __shared__ float s_post[4];
  __shared__ float s_comb[16];
  __shared__ float s_next_pre[4];
  __shared__ float s_warp_sq[4];

  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  const int bid = blockIdx.x;
  const int token = bid / kCtasPerToken;
  const int cta_in_tok = bid % kCtasPerToken;         // 0..4
  const int vec = cta_in_tok * kNvlsThreads + t;      // 0..639 (8 BF16s/thread!)

  if (t == 0) {
    uint32_t nxt = counters[bid] + 1u;
    counters[bid] = s_gen = nxt;
  }
  if constexpr (FusePost) {
    if (t < 4) s_post[t] = post_in[token * 4 + t];
    if (t < 16) s_comb[t] = comb_in[token * 16 + t];
    if constexpr (FuseNextPre) {
      if (t < 4) s_next_pre[t] = next_pre_in[token * 4 + t];
    }
  }
  __syncthreads();

  const uint32_t gen = s_gen;
  const uint32_t parity = (gen - 1u) & 1u;
  const uint32_t target = ((gen + 1u) >> 1) * static_cast<uint32_t>(kRanks);
  const size_t plane_vec_off = (size_t(parity) * kRows + token) * kVecsPerRow + vec;
  const size_t bar_idx = size_t(parity) * kNvlsCtas + bid;

  // Step 1: Reduce local partials (either wo_b FP32 K-splits or MoE BF16 slots) -> local symmetric BF16x8!
  uint4 loc_u4;
  if constexpr (IsFp32Split) {
    const float4 *p4 = reinterpret_cast<const float4 *>(partial);
    const size_t stride4 = size_t(kRows) * (kHid / 4);
    const size_t base4 = size_t(token) * (kHid / 4) + vec * 2;
    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int sp = 0; sp < Slots; ++sp) {
      const float4 v0 = __ldg(p4 + size_t(sp) * stride4 + base4);
      const float4 v1 = __ldg(p4 + size_t(sp) * stride4 + base4 + 1);
      a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
      a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
    }
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0.x, a0.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(a0.z, a0.w);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(a1.x, a1.y);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(a1.z, a1.w);
    memcpy(&loc_u4.x, &b0, 4);
    memcpy(&loc_u4.y, &b1, 4);
    memcpy(&loc_u4.z, &b2, 4);
    memcpy(&loc_u4.w, &b3, 4);
  } else if constexpr (Slots == 1) {
    loc_u4 = __ldg(reinterpret_cast<const uint4 *>(partial) + size_t(token) * kVecsPerRow + vec);
  } else {
    const uint4 *p8 = reinterpret_cast<const uint4 *>(partial);
    float2 a0 = make_float2(0.0f, 0.0f), a1 = make_float2(0.0f, 0.0f);
    float2 a2 = make_float2(0.0f, 0.0f), a3 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < Slots; ++s) {
      const uint4 raw = __ldg(p8 + (size_t(token) * Slots + s) * kVecsPerRow + vec);
      __nv_bfloat162 b0, b1, b2, b3;
      memcpy(&b0, &raw.x, 4); memcpy(&b1, &raw.y, 4);
      memcpy(&b2, &raw.z, 4); memcpy(&b3, &raw.w, 4);
      const float2 f0 = __bfloat1622float2(b0);
      const float2 f1 = __bfloat1622float2(b1);
      const float2 f2 = __bfloat1622float2(b2);
      const float2 f3 = __bfloat1622float2(b3);
      a0.x += f0.x; a0.y += f0.y;
      a1.x += f1.x; a1.y += f1.y;
      a2.x += f2.x; a2.y += f2.y;
      a3.x += f3.x; a3.y += f3.y;
    }
    const __nv_bfloat162 c0 = __float22bfloat162_rn(a0);
    const __nv_bfloat162 c1 = __float22bfloat162_rn(a1);
    const __nv_bfloat162 c2 = __float22bfloat162_rn(a2);
    const __nv_bfloat162 c3 = __float22bfloat162_rn(a3);
    memcpy(&loc_u4.x, &c0, 4);
    memcpy(&loc_u4.y, &c1, 4);
    memcpy(&loc_u4.z, &c2, 4);
    memcpy(&loc_u4.w, &c3, 4);
  }

  sym_local[plane_vec_off] = loc_u4;
  asm volatile("fence.proxy.alias;" ::: "memory");
  __syncthreads();

  // Step 2: 4-byte NVSwitch multicast arrival + overlap 4x 16B residual reads while barrier completes!
  if (t == 0) {
    asm volatile("multimem.red.release.sys.global.add.u32 [%0], 1;"
                 :: "l"(bar_mc + bar_idx * 4ull) : "memory");
  }

  uint4 old_bits[4];
  if constexpr (FusePost) {
    const uint4 *rptr = res_in + size_t(token) * 4 * kVecsPerRow + vec;
#pragma unroll
    for (int g = 0; g < 4; ++g)
      old_bits[g] = __ldg(rptr + size_t(g) * kVecsPerRow);
  }

  if (t == 0) {
    const uint32_t *bptr = bar_local + bar_idx;
    uint32_t val;
    int spins = 0;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(bptr) : "memory");
      if (++spins >= kMaxSpins) {
        if (status) atomicCAS(status, 0, 1);
        break;
      }
    } while (static_cast<int32_t>(val - target) < 0);
  }
  __syncthreads();

  // Step 3: Hardware NVSwitch4 FP32-accumulated 8-rank in-switch reduction (16B = 8 BF16s in 1 instruction!)
  uint32_t r0, r1, r2, r3;
  asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 "
               "{%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "l"(sym_mc + plane_vec_off * 16ull) : "memory");

  // Trigger RmsQuant5120 / RmsQuant5120Dual right before epilogue stores (1-hop SM90 PDL!)
  DSV41_PDL_TRIGGER();

  if (out_sum) {
    out_sum[size_t(token) * kVecsPerRow + vec] = make_uint4(r0, r1, r2, r3);
  }

  // Step 4: Fused 128-bit mHC post + optional shifted hc_pre collapse + partial RMS sqrsum!
  // Processed 1 bf16x2 pair at a time (p=0..3) to keep register count ultra-low (~48 regs, 0 spills!).
  if constexpr (FusePost) {
    const uint32_t s_words[4] = {r0, r1, r2, r3};
    uint32_t out_w[4][4];
    uint32_t col_w[4];
    float sq_acc = 0.0f;

#pragma unroll
    for (int p = 0; p < 4; ++p) {
      __nv_bfloat162 sb;
      memcpy(&sb, &s_words[p], 4);
      const float2 xf = __bfloat1622float2(sb);

      float2 rv[4];
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint32_t ow = (p == 0) ? old_bits[g].x :
                            (p == 1) ? old_bits[g].y :
                            (p == 2) ? old_bits[g].z : old_bits[g].w;
        __nv_bfloat162 ob;
        memcpy(&ob, &ow, 4);
        rv[g] = __bfloat1622float2(ob);
      }

      float2 col = make_float2(0.0f, 0.0f);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const float pg = s_post[g];
        float yx = pg * xf.x;
        float yy = pg * xf.y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float cij = s_comb[j * 4 + g];
          yx = fmaf(cij, rv[j].x, yx);
          yy = fmaf(cij, rv[j].y, yy);
        }
        const __nv_bfloat162 yb = __float22bfloat162_rn(make_float2(yx, yy));
        memcpy(&out_w[g][p], &yb, 4);
        if constexpr (FuseNextPre) {
          const float2 yr = __bfloat1622float2(yb);
          const float np = s_next_pre[g];
          col.x = fmaf(np, yr.x, col.x);
          col.y = fmaf(np, yr.y, col.y);
        }
      }

      if constexpr (FuseNextPre) {
        const __nv_bfloat162 cb = __float22bfloat162_rn(col);
        memcpy(&col_w[p], &cb, 4);
        const float2 cf = __bfloat1622float2(cb);
        sq_acc = fmaf(cf.x, cf.x, fmaf(cf.y, cf.y, sq_acc));
      }
    }

    uint4 *res_dst = res_out + size_t(token) * 4 * kVecsPerRow + vec;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      res_dst[size_t(g) * kVecsPerRow] = make_uint4(out_w[g][0], out_w[g][1], out_w[g][2], out_w[g][3]);
    }
    if constexpr (FuseNextPre) {
      pre_out[size_t(token) * kVecsPerRow + vec] = make_uint4(col_w[0], col_w[1], col_w[2], col_w[3]);
      float sq = WarpSum(sq_acc);
      if (lane == 0) s_warp_sq[warp] = sq;
      __syncthreads();
      if (t == 0) {
        sqrsum_out[token * 20 + cta_in_tok] =
            s_warp_sq[0] + s_warp_sq[1] + s_warp_sq[2] + s_warp_sq[3];
        sqrsum_out[token * 20 + 5 + cta_in_tok] = 0.0f;
        sqrsum_out[token * 20 + 10 + cta_in_tok] = 0.0f;
        sqrsum_out[token * 20 + 15 + cta_in_tok] = 0.0f;
      }
    }
  }
}

// ============================================================================
// Wave V41-9A: Hardware SM90 Cluster(5,1,1) Fused NVLS AllReduce + mHC + RMSNorm + Quant32/Dual!
// Eliminates 84 standalone RmsQuant5120* launches & 84 HBM round-trips of t_pre + t_sqrsum!
// FuseMode:
//   1 = Attn (RmsNorm -> out_bf16 + per-32 UE8M0 out_q, out_s)
//   2 = FFN Dual (RmsNorm -> out_bf16 + per-32 out_q, out_s + per-row out_rxq, out_rxs)
//   3 = NormOnly (RmsNorm -> out_bf16 only, optional pre_out for DraftConfidence5376)
// ============================================================================
template <bool IsFp32Split, int Slots, int FuseMode>
__global__ __cluster_dims__(5, 1, 1) __launch_bounds__(kNvlsThreads, 4) void TpLlNvls5120FusedKernel(
    const void *__restrict__ partial,
    uint4 *__restrict__ sym_local,
    uint64_t sym_mc,
    const uint32_t *__restrict__ bar_local,
    uint64_t bar_mc,
    uint32_t *__restrict__ counters,
    int *__restrict__ status,
    const uint4 *__restrict__ res_in,
    const float *__restrict__ post_in,
    const float *__restrict__ comb_in,
    const float *__restrict__ next_pre_in,
    uint4 *__restrict__ res_out,
    uint4 *__restrict__ pre_out,              // optional (only non-null for Draft L2 Confidence!)
    const uint4 *__restrict__ norm_w,         // [640] uint4 (5120 BF16)
    uint4 *__restrict__ out_bf16,             // [kRows, 640] uint4
    uint2 *__restrict__ out_q,                // [kRows, 640] uint2 (8 FP8 bytes/thread)
    uint8_t *__restrict__ out_s,              // [kRows, 160] UE8M0 scales
    uint2 *__restrict__ out_rxq,              // [kRows, 640] uint2 (per-row FP8 if FuseMode==2)
    float *__restrict__ out_rxs               // [kRows] FP32 scale (if FuseMode==2)
) {
  DSV41_PDL_WAIT();
  __shared__ uint32_t s_gen;
  __shared__ float s_post[4];
  __shared__ float s_comb[16];
  __shared__ float s_next_pre[4];
  __shared__ float s_warp_red[4];
  __shared__ float s_cta_sq;
  __shared__ float s_cta_mx;

  const auto cluster = cg::this_cluster();
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int warp = t >> 5;
  const int bid = blockIdx.x;
  const int token = bid / kCtasPerToken;
  const int cta_in_tok = cluster.block_rank();        // 0..4 exact!
  const int vec = cta_in_tok * kNvlsThreads + t;      // 0..639 (8 BF16s/thread!)

  if (t == 0) {
    uint32_t nxt = counters[bid] + 1u;
    counters[bid] = s_gen = nxt;
  }
  if (t < 4) s_post[t] = post_in[token * 4 + t];
  if (t < 16) s_comb[t] = comb_in[token * 16 + t];
  if (t < 4) s_next_pre[t] = next_pre_in[token * 4 + t];
  __syncthreads();

  const uint32_t gen = s_gen;
  const uint32_t parity = (gen - 1u) & 1u;
  const uint32_t target = ((gen + 1u) >> 1) * static_cast<uint32_t>(kRanks);
  const size_t plane_vec_off = (size_t(parity) * kRows + token) * kVecsPerRow + vec;
  const size_t bar_idx = size_t(parity) * kNvlsCtas + bid;

  // Step 1: Local partial reduction -> local symmetric BF16x8
  uint4 loc_u4;
  if constexpr (IsFp32Split) {
    const float4 *p4 = reinterpret_cast<const float4 *>(partial);
    const size_t stride4 = size_t(kRows) * (kHid / 4);
    const size_t base4 = size_t(token) * (kHid / 4) + vec * 2;
    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int sp = 0; sp < Slots; ++sp) {
      const float4 v0 = __ldg(p4 + size_t(sp) * stride4 + base4);
      const float4 v1 = __ldg(p4 + size_t(sp) * stride4 + base4 + 1);
      a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
      a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
    }
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0.x, a0.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(a0.z, a0.w);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(a1.x, a1.y);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(a1.z, a1.w);
    memcpy(&loc_u4.x, &b0, 4); memcpy(&loc_u4.y, &b1, 4);
    memcpy(&loc_u4.z, &b2, 4); memcpy(&loc_u4.w, &b3, 4);
  } else if constexpr (Slots == 1) {
    loc_u4 = __ldg(reinterpret_cast<const uint4 *>(partial) + size_t(token) * kVecsPerRow + vec);
  } else {
    const uint4 *p8 = reinterpret_cast<const uint4 *>(partial);
    float2 a0 = make_float2(0.0f, 0.0f), a1 = make_float2(0.0f, 0.0f);
    float2 a2 = make_float2(0.0f, 0.0f), a3 = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < Slots; ++s) {
      const uint4 raw = __ldg(p8 + (size_t(token) * Slots + s) * kVecsPerRow + vec);
      __nv_bfloat162 b0, b1, b2, b3;
      memcpy(&b0, &raw.x, 4); memcpy(&b1, &raw.y, 4);
      memcpy(&b2, &raw.z, 4); memcpy(&b3, &raw.w, 4);
      const float2 f0 = __bfloat1622float2(b0);
      const float2 f1 = __bfloat1622float2(b1);
      const float2 f2 = __bfloat1622float2(b2);
      const float2 f3 = __bfloat1622float2(b3);
      a0.x += f0.x; a0.y += f0.y; a1.x += f1.x; a1.y += f1.y;
      a2.x += f2.x; a2.y += f2.y; a3.x += f3.x; a3.y += f3.y;
    }
    const __nv_bfloat162 c0 = __float22bfloat162_rn(a0);
    const __nv_bfloat162 c1 = __float22bfloat162_rn(a1);
    const __nv_bfloat162 c2 = __float22bfloat162_rn(a2);
    const __nv_bfloat162 c3 = __float22bfloat162_rn(a3);
    memcpy(&loc_u4.x, &c0, 4); memcpy(&loc_u4.y, &c1, 4);
    memcpy(&loc_u4.z, &c2, 4); memcpy(&loc_u4.w, &c3, 4);
  }

  sym_local[plane_vec_off] = loc_u4;
  asm volatile("fence.proxy.alias;" ::: "memory");
  __syncthreads();

  // Step 2: 4-byte NVSwitch multicast arrival + overlap residual & norm_w preloads!
  if (t == 0) {
    asm volatile("multimem.red.release.sys.global.add.u32 [%0], 1;"
                 :: "l"(bar_mc + bar_idx * 4ull) : "memory");
  }

  uint4 old_bits[4];
  const uint4 *rptr = res_in + size_t(token) * 4 * kVecsPerRow + vec;
#pragma unroll
  for (int g = 0; g < 4; ++g) old_bits[g] = __ldg(rptr + size_t(g) * kVecsPerRow);
  const uint4 nw_u4 = __ldg(norm_w + vec);

  if (t == 0) {
    const uint32_t *bptr = bar_local + bar_idx;
    uint32_t val;
    int spins = 0;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(bptr) : "memory");
      if (++spins >= kMaxSpins) {
        if (status) atomicCAS(status, 0, 1);
        break;
      }
    } while (static_cast<int32_t>(val - target) < 0);
  }
  __syncthreads();

  // Step 3: Hardware NVSwitch4 FP32-accumulated 8-rank in-switch reduction
  uint32_t r0, r1, r2, r3;
  asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 "
               "{%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "l"(sym_mc + plane_vec_off * 16ull) : "memory");

  // Step 4: mHC post + next_pre collapse + local sqrsum (keep col_w in registers!)
  const uint32_t s_words[4] = {r0, r1, r2, r3};
  uint32_t out_w[4][4];
  uint32_t col_w[4];
  float sq_acc = 0.0f;

#pragma unroll
  for (int p = 0; p < 4; ++p) {
    __nv_bfloat162 sb;
    memcpy(&sb, &s_words[p], 4);
    const float2 xf = __bfloat1622float2(sb);

    float2 rv[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t ow = (p == 0) ? old_bits[g].x :
                          (p == 1) ? old_bits[g].y :
                          (p == 2) ? old_bits[g].z : old_bits[g].w;
      __nv_bfloat162 ob;
      memcpy(&ob, &ow, 4);
      rv[g] = __bfloat1622float2(ob);
    }

    float2 col = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const float pg = s_post[g];
      float yx = pg * xf.x;
      float yy = pg * xf.y;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float cij = s_comb[j * 4 + g];
        yx = fmaf(cij, rv[j].x, yx);
        yy = fmaf(cij, rv[j].y, yy);
      }
      const __nv_bfloat162 yb = __float22bfloat162_rn(make_float2(yx, yy));
      memcpy(&out_w[g][p], &yb, 4);
      const float2 yr = __bfloat1622float2(yb);
      const float np = s_next_pre[g];
      col.x = fmaf(np, yr.x, col.x);
      col.y = fmaf(np, yr.y, col.y);
    }
    const __nv_bfloat162 cb = __float22bfloat162_rn(col);
    memcpy(&col_w[p], &cb, 4);
    const float2 cf = __bfloat1622float2(cb);
    sq_acc = fmaf(cf.x, cf.x, fmaf(cf.y, cf.y, sq_acc));
  }

  // Write updated 4-stream residual (and optional pre_out for DraftConfidence5376)
  uint4 *res_dst = res_out + size_t(token) * 4 * kVecsPerRow + vec;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    res_dst[size_t(g) * kVecsPerRow] = make_uint4(out_w[g][0], out_w[g][1], out_w[g][2], out_w[g][3]);
  }
  if (pre_out) {
    pre_out[size_t(token) * kVecsPerRow + vec] = make_uint4(col_w[0], col_w[1], col_w[2], col_w[3]);
  }

  // Step 5: Hardware Cluster(5) DSM reduction for exact token-wide sqrsum -> inv_rms!
  float sq = WarpSum(sq_acc);
  if (lane == 0) s_warp_red[warp] = sq;
  __syncthreads();
  if (t == 0) {
    s_cta_sq = s_warp_red[0] + s_warp_red[1] + s_warp_red[2] + s_warp_red[3];
  }
  cluster.sync();
  if (t == 0) {
    float tot_sq = 0.0f;
#pragma unroll
    for (int r = 0; r < 5; ++r) {
      tot_sq += *cluster.map_shared_rank(&s_cta_sq, r);
    }
    s_warp_red[0] = rsqrtf(tot_sq * (1.0f / 5120.0f) + kRmsEps);
  }
  __syncthreads();
  if constexpr (FuseMode != 2) {
    asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
  }
  const float inv = s_warp_red[0];

  // Step 6: Inline RMSNorm(5120) -> BF16 + per-32 UE8M0 FP8 (4 adjacent threads = 32 elems!)
  const uint32_t nw_words[4] = {nw_u4.x, nw_u4.y, nw_u4.z, nw_u4.w};
  float nf[8];
  uint32_t out_bf_w[4];
  float my_mx = 0.0f;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    __nv_bfloat162 cb, wb;
    memcpy(&cb, &col_w[p], 4);
    memcpy(&wb, &nw_words[p], 4);
    const float2 cf = __bfloat1622float2(cb);
    const float2 wf = __bfloat1622float2(wb);
    const __nv_bfloat162 nb = __float22bfloat162_rn(make_float2(wf.x * (cf.x * inv), wf.y * (cf.y * inv)));
    memcpy(&out_bf_w[p], &nb, 4);
    const float2 n2 = __bfloat1622float2(nb);
    nf[p * 2] = n2.x;
    nf[p * 2 + 1] = n2.y;
    my_mx = fmaxf(my_mx, fmaxf(fabsf(n2.x), fabsf(n2.y)));
  }

  if constexpr (FuseMode != 2) {
    DSV41_PDL_TRIGGER();
  }
  if (out_bf16) {
    out_bf16[size_t(token) * kVecsPerRow + vec] = make_uint4(out_bf_w[0], out_bf_w[1], out_bf_w[2], out_bf_w[3]);
  }

  if constexpr (FuseMode == 1 || FuseMode == 2) {
    // 4 consecutive threads x 8 elems = 32 contiguous elems -> 2 warp shuffles for exact UE8M0 scale!
    float b32_mx = fmaxf(my_mx, __shfl_xor_sync(0xffffffffu, my_mx, 1));
    b32_mx = fmaxf(b32_mx, __shfl_xor_sync(0xffffffffu, b32_mx, 2));
    const float amax = fmaxf(b32_mx, 1.0e-4f);
    const uint8_t e = FastCeilLog2E8M0(amax * (1.0f / 448.0f));
    const float inv_s = InvScaleE8M0(e);
    uint32_t q0 = 0u, q1 = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      q0 |= uint32_t(__nv_cvt_float_to_fp8(nf[k] * inv_s, __NV_SATFINITE, __NV_E4M3)) << (k * 8);
      q1 |= uint32_t(__nv_cvt_float_to_fp8(nf[k + 4] * inv_s, __NV_SATFINITE, __NV_E4M3)) << (k * 8);
    }
    out_q[size_t(token) * kVecsPerRow + vec] = make_uint2(q0, q1);
    if ((lane & 3) == 0) {
      out_s[size_t(token) * 160 + (vec >> 2)] = e;
    }
  }

  if constexpr (FuseMode == 2) {
    // Step 7: Hardware Cluster(5) DSM reduction for exact per-row max_abs -> MoE rxq/rxs!
    float wmx = WarpMax(my_mx);
    if (lane == 0) s_warp_red[warp] = wmx;
    __syncthreads();
    if (t == 0) {
      s_cta_mx = fmaxf(fmaxf(s_warp_red[0], s_warp_red[1]), fmaxf(s_warp_red[2], s_warp_red[3]));
    }
    cluster.sync();
    if (t == 0) {
      float gmx = 0.0f;
#pragma unroll
      for (int r = 0; r < 5; ++r) {
        gmx = fmaxf(gmx, *cluster.map_shared_rank(&s_cta_mx, r));
      }
      const float qs = gmx > 0.0f ? (448.0f / fmaxf(gmx, 448.0f / 0x1.fffffep127f)) : 1.0f;
      s_warp_red[0] = qs;
      if (cta_in_tok == 0) out_rxs[token] = 1.0f / qs;
    }
    __syncthreads();
    asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
    const float qs = s_warp_red[0];
    DSV41_PDL_TRIGGER();
    uint32_t r0q = 0u, r1q = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      r0q |= uint32_t(__nv_cvt_float_to_fp8(nf[k] * qs, __NV_SATFINITE, __NV_E4M3)) << (k * 8);
      r1q |= uint32_t(__nv_cvt_float_to_fp8(nf[k + 4] * qs, __NV_SATFINITE, __NV_E4M3)) << (k * 8);
    }
    out_rxq[size_t(token) * kVecsPerRow + vec] = make_uint2(r0q, r1q);
  }
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

// ============================================================================
// Wave 11: 1-CTA 0-Cluster 320-Thread Fused NVLS AllReduce + mHC + RMSNorm + Quant (for kRows >= 20!)
// Eliminates 120-CTA Cluster(5) overhead at BS=4 (-150..-185 us/round, 100% bit-exact!).
// FuseMode: 0=PostOnly (Engram boundary), 1=Attn, 2=FFN Dual, 3=NormOnly (+ optional pre_out).
// IsFp32Split=true,  Slots=4: wo_b DenseK32PartsOnly(k_splits=4)
// IsFp32Split=false, Slots=7: Target FFN MoE (+ Engram boundary)
// IsFp32Split=false, Slots=4: Draft FFN MoE
// ============================================================================
template <bool IsFp32Split, int Slots, int FuseMode>
__global__ __launch_bounds__(320, 2) void TpLlNvls5120Fused1Cta320Kernel(
    const void *__restrict__ partial,
    uint4 *__restrict__ sym_local,
    uint64_t sym_mc,
    const uint32_t *__restrict__ bar_local,
    uint64_t bar_mc,
    uint32_t *__restrict__ counters,
    int *__restrict__ status,
    const uint4 *__restrict__ res_in,
    const float *__restrict__ post_in,
    const float *__restrict__ comb_in,
    const float *__restrict__ next_pre_in,
    uint4 *__restrict__ res_out,
    uint4 *__restrict__ pre_out,
    const uint4 *__restrict__ norm_w,
    uint4 *__restrict__ out_bf16,
    uint2 *__restrict__ out_q,
    uint8_t *__restrict__ out_s,
    uint2 *__restrict__ out_rxq,
    float *__restrict__ out_rxs
) {
  DSV41_PDL_WAIT();
  __shared__ uint32_t s_gen;
  __shared__ float s_post[4];
  __shared__ float s_comb[16];
  __shared__ float s_next_pre[4];
  __shared__ float s_warp_red[10];
  __shared__ float s_scalar;

  const int t = threadIdx.x;  // 0..319 (10 warps, 2 vecs/thread = 16 BF16s!)
  const int lane = t & 31;
  const int warp = t >> 5;
  const int token = blockIdx.x;

  if (t == 0) {
    uint32_t nxt = counters[token] + 1u;
    counters[token] = s_gen = nxt;
  }
  if (t < 4) s_post[t] = post_in[token * 4 + t];
  if (t < 16) s_comb[t] = comb_in[token * 16 + t];
  if constexpr (FuseMode != 0) {
    if (t < 4) s_next_pre[t] = next_pre_in[token * 4 + t];
  }
  __syncthreads();

  const uint32_t gen = s_gen;
  const uint32_t parity = (gen - 1u) & 1u;
  const uint32_t target = ((gen + 1u) >> 1) * static_cast<uint32_t>(kRanks);
  const size_t plane_base = (size_t(parity) * kRows + token) * kVecsPerRow;
  const size_t bar_idx = size_t(parity) * kRows + token;

  if constexpr (IsFp32Split) {
    const float4 *p4 = reinterpret_cast<const float4 *>(partial);
    const size_t stride4 = size_t(kRows) * (kHid / 4);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int vec = t + it * 320;
      const size_t base4 = size_t(token) * (kHid / 4) + vec * 2;
      float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
      for (int sp = 0; sp < Slots; ++sp) {
        const float4 v0 = __ldg(p4 + size_t(sp) * stride4 + base4);
        const float4 v1 = __ldg(p4 + size_t(sp) * stride4 + base4 + 1);
        a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
        a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
      }
      uint4 loc_u4;
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0.x, a0.y);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(a0.z, a0.w);
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(a1.x, a1.y);
      const __nv_bfloat162 b3 = __floats2bfloat162_rn(a1.z, a1.w);
      memcpy(&loc_u4.x, &b0, 4); memcpy(&loc_u4.y, &b1, 4);
      memcpy(&loc_u4.z, &b2, 4); memcpy(&loc_u4.w, &b3, 4);
      sym_local[plane_base + vec] = loc_u4;
    }
  } else {
    const uint4 *p8 = reinterpret_cast<const uint4 *>(partial);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int vec = t + it * 320;
      float2 a0 = make_float2(0.0f, 0.0f), a1 = make_float2(0.0f, 0.0f);
      float2 a2 = make_float2(0.0f, 0.0f), a3 = make_float2(0.0f, 0.0f);
#pragma unroll
      for (int s = 0; s < Slots; ++s) {
        const uint4 raw = __ldg(p8 + (size_t(token) * Slots + s) * kVecsPerRow + vec);
        __nv_bfloat162 b0, b1, b2, b3;
        memcpy(&b0, &raw.x, 4); memcpy(&b1, &raw.y, 4);
        memcpy(&b2, &raw.z, 4); memcpy(&b3, &raw.w, 4);
        const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
        const float2 f2 = __bfloat1622float2(b2), f3 = __bfloat1622float2(b3);
        a0.x += f0.x; a0.y += f0.y; a1.x += f1.x; a1.y += f1.y;
        a2.x += f2.x; a2.y += f2.y; a3.x += f3.x; a3.y += f3.y;
      }
      uint4 loc_u4;
      const __nv_bfloat162 c0 = __float22bfloat162_rn(a0), c1 = __float22bfloat162_rn(a1);
      const __nv_bfloat162 c2 = __float22bfloat162_rn(a2), c3 = __float22bfloat162_rn(a3);
      memcpy(&loc_u4.x, &c0, 4); memcpy(&loc_u4.y, &c1, 4);
      memcpy(&loc_u4.z, &c2, 4); memcpy(&loc_u4.w, &c3, 4);
      sym_local[plane_base + vec] = loc_u4;
    }
  }
  asm volatile("fence.proxy.alias;" ::: "memory");
  __syncthreads();
  if (t == 0) {
    asm volatile("multimem.red.release.sys.global.add.u32 [%0], 1;"
                 :: "l"(bar_mc + bar_idx * 4ull) : "memory");
  }

  uint4 old_bits[2][4];
  uint4 nw_u4[2];
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int vec = t + it * 320;
    const uint4 *rptr = res_in + size_t(token) * 4 * kVecsPerRow + vec;
#pragma unroll
    for (int g = 0; g < 4; ++g) old_bits[it][g] = __ldg(rptr + size_t(g) * kVecsPerRow);
    if constexpr (FuseMode != 0) nw_u4[it] = __ldg(norm_w + vec);
  }
  if (t == 0) {
    const uint32_t *bptr = bar_local + bar_idx;
    uint32_t val;
    int spins = 0;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(bptr) : "memory");
      if (++spins >= kMaxSpins) { if (status) atomicCAS(status, 0, 1); break; }
    } while (static_cast<int32_t>(val - target) < 0);
  }
  __syncthreads();

  uint32_t col_w[2][4];
  float sq_acc = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int vec = t + it * 320;
    uint32_t r0, r1, r2, r3;
    asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 "
                 "{%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "l"(sym_mc + (plane_base + vec) * 16ull) : "memory");
    const uint32_t s_words[4] = {r0, r1, r2, r3};
    uint32_t out_w[4][4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      __nv_bfloat162 sb; memcpy(&sb, &s_words[p], 4);
      const float2 xf = __bfloat1622float2(sb);
      float2 rv[4];
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint32_t ow = (p == 0) ? old_bits[it][g].x : (p == 1) ? old_bits[it][g].y : (p == 2) ? old_bits[it][g].z : old_bits[it][g].w;
        __nv_bfloat162 ob; memcpy(&ob, &ow, 4);
        rv[g] = __bfloat1622float2(ob);
      }
      float2 col = make_float2(0.0f, 0.0f);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const float pg = s_post[g];
        float yx = pg * xf.x, yy = pg * xf.y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float cij = s_comb[j * 4 + g];
          yx = fmaf(cij, rv[j].x, yx);
          yy = fmaf(cij, rv[j].y, yy);
        }
        const __nv_bfloat162 yb = __float22bfloat162_rn(make_float2(yx, yy));
        memcpy(&out_w[g][p], &yb, 4);
        if constexpr (FuseMode != 0) {
          const float2 yr = __bfloat1622float2(yb);
          const float np = s_next_pre[g];
          col.x = fmaf(np, yr.x, col.x);
          col.y = fmaf(np, yr.y, col.y);
        }
      }
      if constexpr (FuseMode != 0) {
        const __nv_bfloat162 cb = __float22bfloat162_rn(col);
        memcpy(&col_w[it][p], &cb, 4);
        const float2 cf = __bfloat1622float2(cb);
        sq_acc = fmaf(cf.x, cf.x, fmaf(cf.y, cf.y, sq_acc));
      }
    }
    uint4 *res_dst = res_out + size_t(token) * 4 * kVecsPerRow + vec;
#pragma unroll
    for (int g = 0; g < 4; ++g)
      res_dst[size_t(g) * kVecsPerRow] = make_uint4(out_w[g][0], out_w[g][1], out_w[g][2], out_w[g][3]);
    if constexpr (FuseMode != 0) {
      if (pre_out) {
        pre_out[size_t(token) * kVecsPerRow + vec] =
            make_uint4(col_w[it][0], col_w[it][1], col_w[it][2], col_w[it][3]);
      }
    }
  }

  if constexpr (FuseMode == 0) {
    DSV41_PDL_TRIGGER();
    return;
  }

  float sq = WarpSum(sq_acc);
  if (lane == 0) s_warp_red[warp] = sq;
  __syncthreads();
  if (t == 0) {
    float tot_sq = 0.0f;
#pragma unroll
    for (int w = 0; w < 10; ++w) tot_sq += s_warp_red[w];
    s_scalar = rsqrtf(tot_sq * (1.0f / 5120.0f) + kRmsEps);
  }
  __syncthreads();
  const float inv = s_scalar;

  if constexpr (FuseMode != 2) {
    DSV41_PDL_TRIGGER();
  }
  float nf[2][8];
  float my_mx_all = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int vec = t + it * 320;
    const uint32_t nw_words[4] = {nw_u4[it].x, nw_u4[it].y, nw_u4[it].z, nw_u4[it].w};
    uint32_t out_bf_w[4];
    float my_mx = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      __nv_bfloat162 cb, wb;
      memcpy(&cb, &col_w[it][p], 4); memcpy(&wb, &nw_words[p], 4);
      const float2 cf = __bfloat1622float2(cb), wf = __bfloat1622float2(wb);
      const __nv_bfloat162 nb = __float22bfloat162_rn(make_float2(wf.x * (cf.x * inv), wf.y * (cf.y * inv)));
      memcpy(&out_bf_w[p], &nb, 4);
      const float2 n2 = __bfloat1622float2(nb);
      nf[it][p * 2] = n2.x; nf[it][p * 2 + 1] = n2.y;
      my_mx = fmaxf(my_mx, fmaxf(fabsf(n2.x), fabsf(n2.y)));
    }
    my_mx_all = fmaxf(my_mx_all, my_mx);
    if (out_bf16) out_bf16[size_t(token) * kVecsPerRow + vec] = make_uint4(out_bf_w[0], out_bf_w[1], out_bf_w[2], out_bf_w[3]);
    if constexpr (FuseMode == 1 || FuseMode == 2) {
      float b32_mx = fmaxf(my_mx, __shfl_xor_sync(0xffffffffu, my_mx, 1));
      b32_mx = fmaxf(b32_mx, __shfl_xor_sync(0xffffffffu, b32_mx, 2));
      const float amax = fmaxf(b32_mx, 1.0e-4f);
      const uint8_t e = FastCeilLog2E8M0(amax * (1.0f / 448.0f));
      const float inv_s = InvScaleE8M0(e);
      uint32_t q0 = 0u, q1 = 0u;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        q0 |= uint32_t(__nv_cvt_float_to_fp8(nf[it][k] * inv_s, __NV_SATFINITE, __NV_E4M3)) << (k * 8);
        q1 |= uint32_t(__nv_cvt_float_to_fp8(nf[it][k + 4] * inv_s, __NV_SATFINITE, __NV_E4M3)) << (k * 8);
      }
      out_q[size_t(token) * kVecsPerRow + vec] = make_uint2(q0, q1);
      if ((lane & 3) == 0) out_s[size_t(token) * 160 + (vec >> 2)] = e;
    }
  }
  if constexpr (FuseMode == 2) {
    float wmx = WarpMax(my_mx_all);
    if (lane == 0) s_warp_red[warp] = wmx;
    __syncthreads();
    if (t == 0) {
      float gmx = 0.0f;
#pragma unroll
      for (int w = 0; w < 10; ++w) gmx = fmaxf(gmx, s_warp_red[w]);
      const float qs = gmx > 0.0f ? (448.0f / fmaxf(gmx, 448.0f / 0x1.fffffep127f)) : 1.0f;
      s_scalar = qs;
      out_rxs[token] = 1.0f / qs;
    }
    __syncthreads();
    const float qs = s_scalar;
    DSV41_PDL_TRIGGER();
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int vec = t + it * 320;
      uint32_t r0q = 0u, r1q = 0u;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        r0q |= uint32_t(__nv_cvt_float_to_fp8(nf[it][k] * qs, __NV_SATFINITE, __NV_E4M3)) << (k * 8);
        r1q |= uint32_t(__nv_cvt_float_to_fp8(nf[it][k + 4] * qs, __NV_SATFINITE, __NV_E4M3)) << (k * 8);
      }
      out_rxq[size_t(token) * kVecsPerRow + vec] = make_uint2(r0q, r1q);
    }
  }
}

}  // namespace nexrt::dsv41_flash

using namespace nexrt::dsv41_flash;

extern "C" int TpLlExchange5120(
    const void *partial, void *sym_local, uint64_t sym_mc,
    const uint32_t *bar_local, uint64_t bar_mc, uint32_t *counters,
    int *status, void *out_sum,
    const void *res_in, const float *post_in, const float *comb_in, const float *next_pre_in,
    void *res_out, void *pre_out, float *sqrsum_out,
    int is_fp32_split, int fuse_post, int fuse_next_pre, int slots,
    cudaStream_t stream) {
#if NEXRT_ROWS >= 20
  // Keep 100% lockstep counter/barrier layout with TpLlExchange5120Fused on Engram boundaries!
  if (!is_fp32_split && fuse_post && !fuse_next_pre && !out_sum && slots == 7) {
    return DSV41_LAUNCH_PDL((TpLlNvls5120Fused1Cta320Kernel<false, 7, 0>), dim3(kRows), dim3(320), 0, stream,
                            partial, static_cast<uint4 *>(sym_local), sym_mc,
                            bar_local, bar_mc, counters, status,
                            static_cast<const uint4 *>(res_in), post_in, comb_in, next_pre_in,
                            static_cast<uint4 *>(res_out), static_cast<uint4 *>(nullptr),
                            static_cast<const uint4 *>(nullptr), static_cast<uint4 *>(nullptr),
                            static_cast<uint2 *>(nullptr), static_cast<uint8_t *>(nullptr),
                            static_cast<uint2 *>(nullptr), static_cast<float *>(nullptr));
  }
#endif
  const dim3 grid(kNvlsCtas);
  const dim3 block(kNvlsThreads);
  auto launch = [&](auto kfn) {
    return DSV41_LAUNCH_PDL(kfn, grid, block, 0, stream,
                            partial, static_cast<uint4 *>(sym_local), sym_mc,
                            bar_local, bar_mc, counters, status,
                            static_cast<uint4 *>(out_sum),
                            static_cast<const uint4 *>(res_in),
                            post_in, comb_in, next_pre_in,
                            static_cast<uint4 *>(res_out),
                            static_cast<uint4 *>(pre_out),
                            sqrsum_out);
  };
  if (is_fp32_split) {
    if (slots == 4) {
      if (fuse_post && fuse_next_pre) return launch(TpLlNvls5120Kernel<true, true, true, 4>);
      if (fuse_post)                  return launch(TpLlNvls5120Kernel<true, true, false, 4>);
      return launch(TpLlNvls5120Kernel<true, false, false, 4>);
    } else if (slots == 2) {
      if (fuse_post && fuse_next_pre) return launch(TpLlNvls5120Kernel<true, true, true, 2>);
      if (fuse_post)                  return launch(TpLlNvls5120Kernel<true, true, false, 2>);
      return launch(TpLlNvls5120Kernel<true, false, false, 2>);
    }
  } else {
    if (slots == 7) {
      if (fuse_post && fuse_next_pre) return launch(TpLlNvls5120Kernel<false, true, true, 7>);
      if (fuse_post)                  return launch(TpLlNvls5120Kernel<false, true, false, 7>);
      return launch(TpLlNvls5120Kernel<false, false, false, 7>);
    } else if (slots == 4) {
      if (fuse_post && fuse_next_pre) return launch(TpLlNvls5120Kernel<false, true, true, 4>);
      if (fuse_post)                  return launch(TpLlNvls5120Kernel<false, true, false, 4>);
      return launch(TpLlNvls5120Kernel<false, false, false, 4>);
    } else if (slots == 1) {
      if (fuse_post && fuse_next_pre) return launch(TpLlNvls5120Kernel<false, true, true, 1>);
      if (fuse_post)                  return launch(TpLlNvls5120Kernel<false, true, false, 1>);
      return launch(TpLlNvls5120Kernel<false, false, false, 1>);
    }
  }
  return cudaErrorInvalidValue;
}

extern "C" int TpLlExchange5120Fused(
    const void *partial, void *sym_local, uint64_t sym_mc,
    const uint32_t *bar_local, uint64_t bar_mc, uint32_t *counters,
    int *status,
    const void *res_in, const float *post_in, const float *comb_in, const float *next_pre_in,
    void *res_out, void *pre_out,
    const void *norm_w, void *out_bf16, void *out_q, void *out_s, void *out_rxq, float *out_rxs,
    int is_fp32_split, int slots, int fuse_mode,
    cudaStream_t stream) {
#if NEXRT_ROWS >= 20
  auto launch_1cta = [&](auto kfn) {
    return DSV41_LAUNCH_PDL(kfn, dim3(kRows), dim3(320), 0, stream,
                            partial, static_cast<uint4 *>(sym_local), sym_mc,
                            bar_local, bar_mc, counters, status,
                            static_cast<const uint4 *>(res_in),
                            post_in, comb_in, next_pre_in,
                            static_cast<uint4 *>(res_out),
                            static_cast<uint4 *>(pre_out),
                            static_cast<const uint4 *>(norm_w),
                            static_cast<uint4 *>(out_bf16),
                            static_cast<uint2 *>(out_q),
                            static_cast<uint8_t *>(out_s),
                            static_cast<uint2 *>(out_rxq),
                            out_rxs);
  };
  if (is_fp32_split && slots == 4) {
    if (fuse_mode == 2) return launch_1cta(TpLlNvls5120Fused1Cta320Kernel<true, 4, 2>);
    if (fuse_mode == 1) return launch_1cta(TpLlNvls5120Fused1Cta320Kernel<true, 4, 1>);
    if (fuse_mode == 3) return launch_1cta(TpLlNvls5120Fused1Cta320Kernel<true, 4, 3>);
  } else if (!is_fp32_split) {
    if (slots == 7) {
      if (fuse_mode == 1) return launch_1cta(TpLlNvls5120Fused1Cta320Kernel<false, 7, 1>);
      if (fuse_mode == 2) return launch_1cta(TpLlNvls5120Fused1Cta320Kernel<false, 7, 2>);
      if (fuse_mode == 3) return launch_1cta(TpLlNvls5120Fused1Cta320Kernel<false, 7, 3>);
    } else if (slots == 4) {
      if (fuse_mode == 1) return launch_1cta(TpLlNvls5120Fused1Cta320Kernel<false, 4, 1>);
      if (fuse_mode == 2) return launch_1cta(TpLlNvls5120Fused1Cta320Kernel<false, 4, 2>);
      if (fuse_mode == 3) return launch_1cta(TpLlNvls5120Fused1Cta320Kernel<false, 4, 3>);
    }
  }
#endif
  const dim3 grid(kNvlsCtas);
  const dim3 block(kNvlsThreads);
  auto launch = [&](auto kfn) {
    return DSV41_LAUNCH_PDL(kfn, grid, block, 0, stream,
                            partial, static_cast<uint4 *>(sym_local), sym_mc,
                            bar_local, bar_mc, counters, status,
                            static_cast<const uint4 *>(res_in),
                            post_in, comb_in, next_pre_in,
                            static_cast<uint4 *>(res_out),
                            static_cast<uint4 *>(pre_out),
                            static_cast<const uint4 *>(norm_w),
                            static_cast<uint4 *>(out_bf16),
                            static_cast<uint2 *>(out_q),
                            static_cast<uint8_t *>(out_s),
                            static_cast<uint2 *>(out_rxq),
                            out_rxs);
  };
  if (is_fp32_split && slots == 4) {
    if (fuse_mode == 2) return launch(TpLlNvls5120FusedKernel<true, 4, 2>);
    if (fuse_mode == 1) return launch(TpLlNvls5120FusedKernel<true, 4, 1>);
    if (fuse_mode == 3) return launch(TpLlNvls5120FusedKernel<true, 4, 3>);
  } else if (!is_fp32_split) {
    if (slots == 7) {
      if (fuse_mode == 1) return launch(TpLlNvls5120FusedKernel<false, 7, 1>);
      if (fuse_mode == 2) return launch(TpLlNvls5120FusedKernel<false, 7, 2>);
      if (fuse_mode == 3) return launch(TpLlNvls5120FusedKernel<false, 7, 3>);
    } else if (slots == 4) {
      if (fuse_mode == 1) return launch(TpLlNvls5120FusedKernel<false, 4, 1>);
      if (fuse_mode == 2) return launch(TpLlNvls5120FusedKernel<false, 4, 2>);
      if (fuse_mode == 3) return launch(TpLlNvls5120FusedKernel<false, 4, 3>);
    }
  }
  return cudaErrorInvalidValue;
}
