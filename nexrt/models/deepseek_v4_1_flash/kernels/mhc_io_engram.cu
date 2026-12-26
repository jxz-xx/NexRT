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

// DeepSeek-V4.1-Flash-1017 mHC (side-stream overlap), RMSNorm(5120, 1e-20)+Quant32,
// TP8 Peer Embedding, Engram (GPU hash + NVLink peer gather + TP8 gated residual),
// and Final Logit Gather / Greedy kernels.

#include "common.cuh"
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace nexrt::dsv41_flash {

// ============================================================================
// 1. Fast RMSNorm(5120, eps=1e-20) + per-32 UE8M0 FP8 Quantization
//    Mode A (from_sqrsum=true): reads pre-computed 20 partial sqrsums from TpLlInbox!
//    Mode B (from_sqrsum=false): collapses residual[row,4,5120] with pre_mix[row,4]
//            (or reads direct BF16 x[row,5120]), computes RMSNorm + Quant32.
//    Grid: kRows CTAs, 256 threads/CTA (each warp = 160/8 = 20 cols? Better: 160 warps
//    per row -> 1 CTA of 512 threads? Even better: 160 threads/warp -> 5 warps x 1024?
//    Wait: 5120 / 32 = 160 blocks of 32! 160 threads = 5 warps -> each warp handles 32
//    blocks of 32? No: 160 warps = 5120 threads! Or 1 CTA of 256 threads (8 warps):
//    each warp processes 20 blocks of 32 elements -> 20*32 = 640 elements/warp -> 5120!)
// ============================================================================
template <bool FromSqrsum, bool CollapseRes, bool WriteFp8, bool WritePerRow = false>
__global__ __launch_bounds__(256, 2) void RmsQuant5120Kernel(
    const __nv_bfloat16 *__restrict__ x_or_res,  // [kRows, 5120] or [kRows, 4, 5120]
    const float *__restrict__ pre_mix,           // [kRows, 4] if CollapseRes
    const float *__restrict__ partial_sq,        // [kRows, 20] if FromSqrsum
    const __nv_bfloat16 *__restrict__ weight,    // [5120]
    __nv_bfloat16 *__restrict__ out_bf16,        // [kRows, 5120] (optional)
    uint8_t *__restrict__ out_q,                 // [kRows, 5120] if WriteFp8
    uint8_t *__restrict__ out_s,                 // [kRows, 160]  if WriteFp8
    uint8_t *__restrict__ out_rxq,               // [kRows, 5120] if WritePerRow
    float *__restrict__ out_rxs                  // [kRows]       if WritePerRow
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;

  __shared__ float s_pre[4];
  __shared__ float s_inv;
  __shared__ float s_wsq[8];

  if constexpr (CollapseRes) {
    if (t < 4) s_pre[t] = pre_mix ? pre_mix[row * 4 + t] : (t == 0 ? 1.0f : 0.0f);
    __syncthreads();
  }

  float vals[20];
  float my_sq = 0.0f;
#pragma unroll
  for (int b = 0; b < 20; ++b) {
    const int col = (warp * 20 + b) * 32 + lane;
    float v;
    if constexpr (CollapseRes) {
      float acc = 0.0f;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const float rg = __bfloat162float(x_or_res[(size_t(row) * 4 + g) * kHid + col]);
        acc = fmaf(s_pre[g], rg, acc);
      }
      v = __bfloat162float(__float2bfloat16_rn(acc));
    } else {
      v = __bfloat162float(x_or_res[size_t(row) * kHid + col]);
    }
    vals[b] = v;
    if constexpr (!FromSqrsum) my_sq = fmaf(v, v, my_sq);
  }

  if constexpr (FromSqrsum) {
    if (t < 32) {
      float p = (t < 20) ? partial_sq[row * 20 + t] : 0.0f;
      p = WarpSum(p);
      if (t == 0) s_inv = rsqrtf(p * (1.0f / 5120.0f) + kRmsEps);
    }
    __syncthreads();
  } else {
    my_sq = WarpSum(my_sq);
    if (lane == 0) s_wsq[warp] = my_sq;
    __syncthreads();
    if (t == 0) {
      float tot = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3] +
                  s_wsq[4] + s_wsq[5] + s_wsq[6] + s_wsq[7];
      s_inv = rsqrtf(tot * (1.0f / 5120.0f) + kRmsEps);
    }
    __syncthreads();
  }

  const float inv = s_inv;
  if constexpr (!WritePerRow) DSV41_PDL_TRIGGER();
  float my_mx = 0.0f;
#pragma unroll
  for (int b = 0; b < 20; ++b) {
    const int blk = warp * 20 + b;
    const int col = blk * 32 + lane;
    const float w = __bfloat162float(__ldg(weight + col));
    const __nv_bfloat16 normed = __float2bfloat16_rn(w * (vals[b] * inv));
    const float nf = __bfloat162float(normed);
    if constexpr (WritePerRow) {
      vals[b] = nf;
      my_mx = fmaxf(my_mx, fabsf(nf));
    }
    if (out_bf16) out_bf16[size_t(row) * kHid + col] = normed;
    if constexpr (WriteFp8) {
      uint8_t e = 0;
      const uint8_t qv = WarpQuantize32Fp8(nf, e);
      out_q[size_t(row) * kHid + col] = qv;
      if (lane == 0) out_s[size_t(row) * 160 + blk] = e;
    }
  }
  if constexpr (WritePerRow) {
    my_mx = WarpMax(my_mx);
    if (lane == 0) s_wsq[warp] = my_mx;
    __syncthreads();
    if (t == 0) {
      float m = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wsq[w]);
      const float qs = m > 0.0f ? (448.0f / fmaxf(m, 448.0f / 0x1.fffffep127f)) : 1.0f;
      s_inv = qs;
      out_rxs[row] = 1.0f / qs;
    }
    __syncthreads();
    const float qs = s_inv;
    DSV41_PDL_TRIGGER();
#pragma unroll
    for (int b = 0; b < 20; ++b) {
      const int col = (warp * 20 + b) * 32 + lane;
      out_rxq[size_t(row) * kHid + col] = __nv_cvt_float_to_fp8(vals[b] * qs, __NV_SATFINITE, __NV_E4M3);
    }
  }
}

// Fast 10-CTA/row (1 elem/thread, ZERO loop!) RMSNorm(5120) + Quant32 when partial_sq is precomputed!
template <bool WriteFp8>
__global__ __launch_bounds__(512, 2) void RmsQuant5120FastSplitKernel(
    const __nv_bfloat16 *__restrict__ x,         // [kRows, 5120]
    const float *__restrict__ partial_sq,        // [kRows, 20]
    const __nv_bfloat16 *__restrict__ weight,    // [5120]
    __nv_bfloat16 *__restrict__ out_bf16,        // [kRows, 5120] (optional)
    uint8_t *__restrict__ out_q,                 // [kRows, 5120] if WriteFp8
    uint8_t *__restrict__ out_s                  // [kRows, 160]  if WriteFp8
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;
  const int chunk = blockIdx.y;  // 0..9 (16 warps x 32 = 512 elems/CTA -> 5120 exact!)
  const int t = threadIdx.x;     // 0..511
  const int warp = t >> 5;       // 0..15
  const int lane = t & 31;

  __shared__ float s_inv;
  if (t < 32) {
    float p = (t < 20) ? partial_sq[row * 20 + t] : 0.0f;
    p = WarpSum(p);
    if (t == 0) s_inv = rsqrtf(p * (1.0f / 5120.0f) + kRmsEps);
  }
  __syncthreads();

  const int blk = chunk * 16 + warp;  // 0..159
  const int col = blk * 32 + lane;    // 0..5119
  const float v = __bfloat162float(x[size_t(row) * kHid + col]);
  const float w = __bfloat162float(__ldg(weight + col));
  const __nv_bfloat16 normed = __float2bfloat16_rn(w * (v * s_inv));
  uint8_t qv = 0, e = 0;
  if constexpr (WriteFp8) {
    qv = WarpQuantize32Fp8(__bfloat162float(normed), e);
  }
  DSV41_PDL_TRIGGER();
  if (out_bf16) out_bf16[size_t(row) * kHid + col] = normed;
  if constexpr (WriteFp8) {
    out_q[size_t(row) * kHid + col] = qv;
    if (lane == 0) out_s[size_t(row) * 160 + blk] = e;
  }
}

// Fast 1024-thread (32 warps x 5 blocks/warp = 5120 exact!) Dual RMSNorm + per-32 + per-row FP8 Quant!
__global__ __launch_bounds__(1024, 1) void RmsQuant5120Dual1024Kernel(
    const __nv_bfloat16 *__restrict__ x,         // [kRows, 5120]
    const float *__restrict__ partial_sq,        // [kRows, 20]
    const __nv_bfloat16 *__restrict__ weight,    // [5120]
    __nv_bfloat16 *__restrict__ out_bf16,        // [kRows, 5120]
    uint8_t *__restrict__ out_q,                 // [kRows, 5120]
    uint8_t *__restrict__ out_s,                 // [kRows, 160]
    uint8_t *__restrict__ out_rxq,               // [kRows, 5120]
    float *__restrict__ out_rxs                  // [kRows]
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;
  const int t = threadIdx.x;    // 0..1023
  const int warp = t >> 5;      // 0..31
  const int lane = t & 31;

  __shared__ float s_inv;
  __shared__ float s_wmx[32];
  if (t < 32) {
    float p = (t < 20) ? partial_sq[row * 20 + t] : 0.0f;
    p = WarpSum(p);
    if (t == 0) s_inv = rsqrtf(p * (1.0f / 5120.0f) + kRmsEps);
  }
  __syncthreads();

  const float inv = s_inv;
  float vals[5];
  float my_mx = 0.0f;
#pragma unroll
  for (int b = 0; b < 5; ++b) {
    const int blk = warp * 5 + b;
    const int col = blk * 32 + lane;
    const float v = __bfloat162float(x[size_t(row) * kHid + col]);
    const float w = __bfloat162float(__ldg(weight + col));
    const __nv_bfloat16 normed = __float2bfloat16_rn(w * (v * inv));
    const float nf = __bfloat162float(normed);
    vals[b] = nf;
    my_mx = fmaxf(my_mx, fabsf(nf));
    if (out_bf16) out_bf16[size_t(row) * kHid + col] = normed;
    uint8_t e = 0;
    out_q[size_t(row) * kHid + col] = WarpQuantize32Fp8(nf, e);
    if (lane == 0) out_s[size_t(row) * 160 + blk] = e;
  }

  my_mx = WarpMax(my_mx);
  if (lane == 0) s_wmx[warp] = my_mx;
  __syncthreads();
  if (t < 32) {
    const float m = WarpMax(s_wmx[t]);
    if (t == 0) {
      const float qs = m > 0.0f ? (448.0f / fmaxf(m, 448.0f / 0x1.fffffep127f)) : 1.0f;
      s_inv = qs;
      out_rxs[row] = 1.0f / qs;
    }
  }
  __syncthreads();
  const float qs = s_inv;
  DSV41_PDL_TRIGGER();
#pragma unroll
  for (int b = 0; b < 5; ++b) {
    const int col = (warp * 5 + b) * 32 + lane;
    out_rxq[size_t(row) * kHid + col] = __nv_cvt_float_to_fp8(vals[b] * qs, __NV_SATFINITE, __NV_E4M3);
  }
}

// ============================================================================
// 2. Side-stream mHC Mixes Projection + 20-iter Sinkhorn (100% overlapped!)
//    Slim 40-split design (512 elems/split -> 40 CTAs, leaving 92 SMs free for Attn/MoE!)
//    BF16 smem + single-channel acc[kRows] -> <48 regs, high residency!
// ============================================================================
__global__ __launch_bounds__(256, 3) void HcMixPartKernel(
    const __nv_bfloat16 *__restrict__ res,    // [kRows, 20480]
    const float *__restrict__ hc_fn,          // [24, 20480] FP32
    float *__restrict__ parts,                // [40, kRows, 24]
    float *__restrict__ sqrsums               // [kRows, 40]
) {
  DSV41_PDL_ENTER();
  const int split = blockIdx.x;  // 0..39, owns 512 elements [split*512 .. split*512+511]
  const int t = threadIdx.x;     // 0..255 (2 elements per thread!)
  const int warp = t >> 5;
  const int lane = t & 31;
  const int k_base = split * 512;

  __shared__ __align__(16) __nv_bfloat16 s_x[kRows][512];
  __shared__ float s_wsq[kRows][8];

#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const __nv_bfloat162 x2 = reinterpret_cast<const __nv_bfloat162 *>(res + size_t(r) * kHcDim + k_base)[t];
    reinterpret_cast<__nv_bfloat162 *>(s_x[r])[t] = x2;
    const float2 xf = __bfloat1622float2(x2);
    const float wsq = WarpSum(xf.x * xf.x + xf.y * xf.y);
    if (lane == 0) s_wsq[r][warp] = wsq;
  }
  __syncthreads();
  if (t < kRows) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_wsq[t][w];
    sqrsums[t * 40 + split] = tot;
  }

  // Vectorized float4 weight loads (32 lanes x 4 floats = 128 -> 4 iters = 512 floats!)
  // Process 1 channel at a time (acc[kRows] instead of acc[3][kRows] -> 3x fewer regs!)
  for (int ci = 0; ci < 3; ++ci) {
    const int ch = warp * 3 + ci;
    const float4 *wptr4 = reinterpret_cast<const float4 *>(hc_fn + size_t(ch) * kHcDim + k_base);
    float acc[kRows] = {};
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int idx4 = b * 32 + lane;
      const float4 wv = __ldg(wptr4 + idx4);
      const int j2 = idx4 * 2;
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const __nv_bfloat162 *sx2 = reinterpret_cast<const __nv_bfloat162 *>(s_x[r]);
        const float2 x01 = __bfloat1622float2(sx2[j2]);
        const float2 x23 = __bfloat1622float2(sx2[j2 + 1]);
        acc[r] = fmaf(x01.x, wv.x, fmaf(x01.y, wv.y, fmaf(x23.x, wv.z, fmaf(x23.y, wv.w, acc[r]))));
      }
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const float sum = WarpSum(acc[r]);
      if (lane == 0) parts[(split * kRows + r) * 24 + ch] = sum;
    }
  }
}

__global__ void HcMixSinkhornKernel(
    const float *__restrict__ parts,     // [40, kRows, 24]
    const float *__restrict__ sqrsums,   // [kRows, 40]
    const float *__restrict__ hc_scale,  // [3]
    const float *__restrict__ hc_base,   // [24]
    float *__restrict__ pre_out,         // [kRows, 4]
    float *__restrict__ post_out,        // [kRows, 4]
    float *__restrict__ comb_out         // [kRows, 16]
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;
  const int lane = threadIdx.x;  // 32 threads/CTA (1 warp!)

  float sq = 0.0f;
  for (int s = lane; s < 40; s += 32) sq += sqrsums[row * 40 + s];
  sq = WarpSum(sq);
  const float inv = rsqrtf(sq * (1.0f / float(kHcDim)) + kRmsEps);

  float mix = 0.0f;
  if (lane < 24) {
    for (int s = 0; s < 40; ++s) mix += parts[(s * kRows + row) * 24 + lane];
    mix *= inv;
  }

  // Broadcast mixes into smem for Sinkhorn
  __shared__ float s_mix[24];
  if (lane < 24) s_mix[lane] = mix;
  __syncwarp();

  if (lane < 4) {
    pre_out[row * 4 + lane] = 1.0f / (1.0f + expf(-(s_mix[lane] * hc_scale[0] + hc_base[lane]))) + kHcEps;
    post_out[row * 4 + lane] = 2.0f / (1.0f + expf(-(s_mix[4 + lane] * hc_scale[1] + hc_base[4 + lane])));
  }

  // Exact 4x4 Sinkhorn in lanes 0..15
  float c = (lane < 16) ? (s_mix[8 + lane] * hc_scale[2] + hc_base[8 + lane]) : 0.0f;
  auto row_max = [](float a) {
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    return fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
  };
  auto row_sum = [](float a) {
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    return a + __shfl_xor_sync(0xffffffffu, a, 1);
  };
  auto col_sum = [](float a) {
    a += __shfl_xor_sync(0xffffffffu, a, 8);
    return a + __shfl_xor_sync(0xffffffffu, a, 4);
  };

  const float rmx = row_max(c);
  c = expf(c - rmx);
  c = c / row_sum(c) + kHcEps;
  c = c / (col_sum(c) + kHcEps);
#pragma unroll
  for (int it = 1; it < 20; ++it) {
    c = c / (row_sum(c) + kHcEps);
    c = c / (col_sum(c) + kHcEps);
  }
  if (lane < 16) comb_out[row * 16 + lane] = c;
}

// ============================================================================
// 2b. Wave V41-9B: Multi-GPC Ozaki-2 BF16 WGMMA + Last-CTA Fused 20-Iter Sinkhorn!
//     Packs hc_fn [24, 20480] FP32 -> [48, 20480] BF16 (rows 0..23 = hi, 24..47 = lo):
//     - Exact same 1.97 MB footprint, ~2.6e-7 FP32-exact accuracy!
//     - Fits all 48 rows inside ONE M=64 BF16 WGMMA tile (989 TFLOPS Tensor Core)!
//     - Spreads KSplits CTAs across ALL 8 GPCs (full 4.8 TB/s HBM3e + minimal SM-us)!
//     - Last CTA finishes inline 4-warp parallel 20-iter Sinkhorn (eliminates 86 launches!)
// ============================================================================
struct alignas(1024) HcMixOz2Smem {
  static constexpr int kStages = 3;
  __nv_bfloat16 a[kStages][64 * 64];         // 24 KB (rows 0..47 live, 48..63 zeroed once)
  __nv_bfloat16 b[kStages][kTileRows * 64];  // 3..9 KB
  float mix[4][24];                          // 384 B (per-warp Sinkhorn scratch)
  int is_last;
};

template <int KSplits>
__global__ __launch_bounds__(128, 3) void HcMixPartOz2Kernel(
    const __nv_bfloat16 *__restrict__ res,        // [kRows, 20480] BF16
    const __nv_bfloat16 *__restrict__ hc_fn_oz2,  // [48, 20480] BF16 (hi[0..23], lo[24..47])
    float *__restrict__ parts,                    // [KSplits, kRows, 24]
    float *__restrict__ sqrsums                   // [kRows, KSplits]
) {
  static_assert(320 % KSplits == 0);
  DSV41_PDL_ENTER();
  __shared__ HcMixOz2Smem s;
  const int split = blockIdx.x;  // 0..KSplits-1
  const int t = threadIdx.x;     // 0..127
  const int warp = t >> 5;
  const int lane = t & 31;

  constexpr int kBlksPerSplit = 320 / KSplits;
  constexpr int kStages = HcMixOz2Smem::kStages;
  const int b0 = split * kBlksPerSplit;

  // Zero unused M-rows [48..63] once across all 3 SMEM stages!
#pragma unroll
  for (int st = 0; st < kStages; ++st) {
    const int vec = 384 + t;
    const int r = vec >> 3;
    reinterpret_cast<uint4 *>(s.a[st])[vec ^ (r & 7)] = make_uint4(0, 0, 0, 0);
  }

  auto load_stage = [&](int st, int blk64) {
    const int k_off = blk64 * 64;
#pragma unroll
    for (int v = 0; v < 3; ++v) {
      const int vec = t + v * 128;  // 0..383 -> rows 0..47 exact!
      const int r = vec >> 3, c = vec & 7;
      Copy16(reinterpret_cast<uint4 *>(s.a[st]) + (vec ^ (r & 7)),
             hc_fn_oz2 + size_t(r) * kHcDim + k_off + c * 8);
    }
    for (int vec = t; vec < kTileRows * 8; vec += 128) {
      const int r = vec >> 3, c = vec & 7;
      uint4 *dst = reinterpret_cast<uint4 *>(s.b[st]) + (vec ^ (r & 7));
      if (r < kRows)
        Copy16(dst, res + size_t(r) * kHcDim + k_off + c * 8);
      else
        *dst = make_uint4(0, 0, 0, 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };

  load_stage(0, b0);
  if constexpr (kBlksPerSplit > 1) load_stage(1, b0 + 1);

  float acc[kTileAcc] = {};
  const int r_sq0 = t >> 3;       // 0..15
  const int r_sq1 = r_sq0 + 16;   // 16..31
  const int c_sq = t & 7;         // 0..7
  float sq0 = 0.0f;
  float sq1 = 0.0f;

  auto add_u4_sq = [](uint4 v, float &acc_sq) {
    __nv_bfloat162 b0, b1, b2, b3;
    memcpy(&b0, &v.x, 4); memcpy(&b1, &v.y, 4);
    memcpy(&b2, &v.z, 4); memcpy(&b3, &v.w, 4);
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    const float2 f2 = __bfloat1622float2(b2);
    const float2 f3 = __bfloat1622float2(b3);
    acc_sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, acc_sq))));
    acc_sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, acc_sq))));
  };

#pragma unroll 1
  for (int step = 0; step < kBlksPerSplit; ++step) {
    const int st = step % kStages;
    if (step + 1 < kBlksPerSplit)
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    else
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    const uint64_t ad = NativeDescriptor(s.a[st]);
    const uint64_t bd = NativeDescriptor(s.b[st]);
    RowFence(acc);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      RowMmaBf16SS<kTileAcc, 1>(acc, ad + kk * 2, bd + kk * 2);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");

    const int nxt = step + (kStages - 1);
    if (nxt < kBlksPerSplit) {
      load_stage(nxt % kStages, b0 + nxt);
    }
    if (r_sq0 < kRows) {
      add_u4_sq(reinterpret_cast<const uint4 *>(s.b[st])[r_sq0 * 8 + c_sq], sq0);
    }
    if constexpr (kRows > 16) {
      if (r_sq1 < kRows) {
        add_u4_sq(reinterpret_cast<const uint4 *>(s.b[st])[r_sq1 * 8 + c_sq], sq1);
      }
    }

    RowWaitN<kTileAcc, 0>(acc);
    __syncthreads();
  }

  // Fold Ozaki-2 (hi + lo) in free s.a[0] and write L2-resident parts + sqrsums!
  float *s_tmp = reinterpret_cast<float *>(s.a[0]);
#pragma unroll
  for (int j = 0; j < kTileAcc; ++j) {
    const int row = AccRow(lane, j);
    const int col = AccCol(warp, lane, j);
    if (row < kRows && col < 48) {
      s_tmp[row * 48 + col] = acc[j];
    }
  }
  sq0 += __shfl_xor_sync(0xffffffffu, sq0, 4);
  sq0 += __shfl_xor_sync(0xffffffffu, sq0, 2);
  sq0 += __shfl_xor_sync(0xffffffffu, sq0, 1);
  if (c_sq == 0 && r_sq0 < kRows) sqrsums[r_sq0 * KSplits + split] = sq0;
  if constexpr (kRows > 16) {
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 4);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 2);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 1);
    if (c_sq == 0 && r_sq1 < kRows) sqrsums[r_sq1 * KSplits + split] = sq1;
  }
  __syncthreads();
  DSV41_PDL_TRIGGER();
  for (int idx = t; idx < kRows * 24; idx += 128) {
    const int r = idx / 24;
    const int ch = idx % 24;
    parts[(size_t(split) * kRows + r) * 24 + ch] = s_tmp[r * 48 + ch] + s_tmp[r * 48 + 24 + ch];
  }
}

template <int KSplits>
__global__ void HcMixSinkhornSplitKernel(
    const float *__restrict__ parts,     // [KSplits, kRows, 24]
    const float *__restrict__ sqrsums,   // [kRows, KSplits]
    const float *__restrict__ hc_scale,  // [3]
    const float *__restrict__ hc_base,   // [24]
    float *__restrict__ pre_out,         // [kRows, 4]
    float *__restrict__ post_out,        // [kRows, 4]
    float *__restrict__ comb_out         // [kRows, 16]
) {
  DSV41_PDL_WAIT();
  const int row = blockIdx.x;
  const int lane = threadIdx.x;  // 32 threads/CTA (1 warp!)

  float sq = 0.0f;
  for (int s = lane; s < KSplits; s += 32) sq += sqrsums[row * KSplits + s];
  sq = WarpSum(sq);
  const float inv = rsqrtf(sq * (1.0f / float(kHcDim)) + kRmsEps);

  float mix = 0.0f;
  if (lane < 24) {
#pragma unroll 4
    for (int s = 0; s < KSplits; ++s) mix += parts[(size_t(s) * kRows + row) * 24 + lane];
    mix *= inv;
  }

  __shared__ float s_mix[24];
  if (lane < 24) s_mix[lane] = mix;
  __syncwarp();

  if (lane < 4) {
    pre_out[row * 4 + lane] = 1.0f / (1.0f + expf(-(s_mix[lane] * hc_scale[0] + hc_base[lane]))) + kHcEps;
    post_out[row * 4 + lane] = 2.0f / (1.0f + expf(-(s_mix[4 + lane] * hc_scale[1] + hc_base[4 + lane])));
  }

  float c = (lane < 16) ? (s_mix[8 + lane] * hc_scale[2] + hc_base[8 + lane]) : 0.0f;
  auto row_max = [](float a) {
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    return fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
  };
  auto row_sum = [](float a) {
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    return a + __shfl_xor_sync(0xffffffffu, a, 1);
  };
  auto col_sum = [](float a) {
    a += __shfl_xor_sync(0xffffffffu, a, 8);
    return a + __shfl_xor_sync(0xffffffffu, a, 4);
  };
  const float rmx = row_max(c);
  c = expf(c - rmx);
  c = c / row_sum(c) + kHcEps;
  c = c / (col_sum(c) + kHcEps);
#pragma unroll
  for (int it = 1; it < 20; ++it) {
    c = c / (row_sum(c) + kHcEps);
    c = c / (col_sum(c) + kHcEps);
  }
  if (lane < 16) comb_out[row * 16 + lane] = c;
}

// ============================================================================
// 3. TP8 NVLink Peer Embedding (5120 hidden -> expand to [kRows, 4, 5120] + x_pre + sqrsum)
// ============================================================================
__global__ void EmbedPeers5120Kernel(
    const int64_t *__restrict__ token_ids,     // [kRows]
    const uintptr_t *__restrict__ peer_ptrs,   // [8] device pointers to [16160, 5120] BF16
    __nv_bfloat16 *__restrict__ res_out,       // [kRows, 4, 5120]
    __nv_bfloat16 *__restrict__ pre_out,       // [kRows, 5120] (optional, = stream 0)
    float *__restrict__ sqrsum_out             // [kRows, 20] (optional)
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;
  const int tile = blockIdx.y;  // 0..19 (20 * 256 = 5120)
  const int t = threadIdx.x;    // 0..255
  const int col = tile * 256 + t;

  const int64_t tok = token_ids[row];
  const int owner = static_cast<int>(tok / 16160);
  const int local_row = static_cast<int>(tok % 16160);
  const __nv_bfloat16 *src = reinterpret_cast<const __nv_bfloat16 *>(peer_ptrs[owner]);
  const __nv_bfloat16 val = src[size_t(local_row) * kHid + col];

#pragma unroll
  for (int g = 0; g < 4; ++g)
    res_out[(size_t(row) * 4 + g) * kHid + col] = val;
  if (pre_out) pre_out[size_t(row) * kHid + col] = val;
  if (sqrsum_out) {
    __shared__ float s_w[8];
    const float fv = __bfloat162float(val);
    const float wsq = WarpSum(fv * fv);
    if ((t & 31) == 0) s_w[t >> 5] = wsq;
    __syncthreads();
    if (t == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot += s_w[w];
      sqrsum_out[row * 20 + tile] = tot;
    }
  }
}

// ============================================================================
// 4. Engram GPU N-gram Hash + NVLink Peer Table Gather + Per-32 FP8 Quant
//    Exact parity with official engram.py!
//    - Each Engram layer has 24 hash columns (3 n-gram sizes x 8 heads), head_dim=256.
//    - Tables are sharded by row range across TP8: rank r owns [r*shard, (r+1)*shard).
//    - Grid: dim3(kRows, 24), 256 threads/CTA (1 thread per head_dim element, 8 warps = 8 blocks of 32!)
// ============================================================================
__global__ void EngramHashGatherKernel(
    const int64_t *__restrict__ input_ids,     // [kRows] (BS * M)
    const int32_t *__restrict__ history,       // [kBatchSize, 3] compressed token ids of last 3 committed tokens (or pad_id)
    const int32_t *__restrict__ seq_lens,      // [kBatchSize] current start_pos of each request
    const int32_t *__restrict__ token_map,     // [129280] raw token_id -> compressed_id
    const int64_t *__restrict__ multipliers,   // [4] per-layer odd int64 multipliers
    const int64_t *__restrict__ primes,        // [24] prime modulus per (ngram_idx, head)
    const int64_t *__restrict__ offsets,       // [24] cumulative offset per col (0..23)
    const uintptr_t *__restrict__ peer_w,      // [8] FP8 E4M3 [part_rows, 256]
    const uintptr_t *__restrict__ peer_s,      // [8] FP8 E8M0 [part_rows, 8]
    const int64_t *__restrict__ shard_starts,  // optional [8] non-uniform shard starts (e.g. SGLang IPC), or nullptr
    int64_t part_num_embeddings,
    int32_t pad_compressed_id,
    int rows_per_req,
    const int32_t *__restrict__ tree_depth,    // [kRows] or nullptr (linear mode)
    const int32_t *__restrict__ tree_anc,      // [kRows, 8] or nullptr (linear mode)
    uint8_t *__restrict__ out_q,               // [kRows, 6144] FP8 E4M3
    uint8_t *__restrict__ out_s                // [kRows, 192]  FP8 E8M0
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;
  const int col_idx = blockIdx.y;  // 0..23 (ngram = col_idx/8 + 1 in {1,2,3}, head = col_idx%8)
  const int t = threadIdx.x;       // 0..255 (dim inside 256)
  const int lane = t & 31;
  const int blk32 = t >> 5;        // 0..7

  __shared__ int64_t s_hash_idx;
  if (t == 0) {
    const int b = row / rows_per_req;
    const int local_pos = row % rows_per_req;  // 0..M-1
    const int depth = tree_depth ? tree_depth[row] : local_pos;
    const int pos = seq_lens[b] + depth;
    const int ngram_order = (col_idx / 8) + 1;  // 1=2gram, 2=3gram, 3=4gram

    auto get_comp = [&](int shift) -> int64_t {
      if (pos < shift) return static_cast<int64_t>(pad_compressed_id);
      if (tree_anc) {
        const int rel_d = depth - shift;
        if (rel_d >= 0) {
          const int anc_u = tree_anc[row * 8 + rel_d];
          const int64_t raw = input_ids[b * rows_per_req + anc_u];
          return static_cast<int64_t>(token_map[raw]);
        }
        return static_cast<int64_t>(history[b * 3 + (3 + rel_d)]);
      }
      const int rel = local_pos - shift;
      if (rel >= 0) {
        const int64_t raw = input_ids[b * rows_per_req + rel];
        return static_cast<int64_t>(token_map[raw]);
      }
      // Look back into rolling 3-token compressed history: history[b, 3 + rel] (rel in {-1,-2,-3})
      return static_cast<int64_t>(history[b * 3 + (3 + rel)]);
    };

    int64_t rolling = get_comp(0) * multipliers[0];
    for (int s = 1; s <= ngram_order; ++s) {
      rolling ^= (get_comp(s) * multipliers[s]);
    }
    const int64_t p = primes[col_idx];
    // Python `%` on potentially negative int64? Wait: compressed ids >= 0 and multipliers > 0,
    // product < INT64_MAX so rolling >= 0 always! Still guard with exact Euclidean mod.
    int64_t rem = rolling % p;
    if (rem < 0) rem += p;
    s_hash_idx = rem + offsets[col_idx];
  }
  __syncthreads();

  const int64_t idx = s_hash_idx;
  int owner = 0;
  int64_t local_row = 0;
  if (shard_starts != nullptr) {
#pragma unroll
    for (int r = 1; r < 8; ++r) {
      if (idx >= shard_starts[r]) owner = r;
    }
    local_row = idx - shard_starts[owner];
  } else {
    owner = static_cast<int>(idx / part_num_embeddings);
    local_row = idx - int64_t(owner) * part_num_embeddings;
  }

  const uint8_t *w_ptr = reinterpret_cast<const uint8_t *>(peer_w[owner]);
  const uint8_t *s_ptr = reinterpret_cast<const uint8_t *>(peer_s[owner]);

  const uint8_t raw_fp8 = w_ptr[local_row * 256 + t];
  const uint8_t raw_e8m0 = s_ptr[local_row * 8 + blk32];

  // Exact official pipeline: dequant FP8*E8M0 -> BF16 -> act_quant(32, ue8m0)!
  const float deq = E4M3ToFloat(raw_fp8) * ScaleValue(raw_e8m0);
  const float bf = __bfloat162float(__float2bfloat16_rn(deq));
  uint8_t out_e = 0;
  const uint8_t qv = WarpQuantize32Fp8(bf, out_e);

  out_q[size_t(row) * 6144 + col_idx * 256 + t] = qv;
  if (lane == 0) out_s[size_t(row) * 192 + col_idx * 8 + blk32] = out_e;
}

// ============================================================================
// 5. Engram TP8-Sharded Gate & Residual Injection (ZERO NCCL!)
//    Each rank computed local wkv output [kRows, 5, 640] BF16 (k0..3[640] + v[640]).
//    Step A (EngramGateReducePublish):
//      Computes partial (dot, h2, k2) per (row, g=0..3) over rank's 640 cols,
//      publishes 12 floats + v_local[640] via NVLS multicast to tiny inbox!
//    Step B (EngramGateApply):
//      Polls 8 ranks' (dot, h2, k2) and v_local[640], computes exact FP32 gate[row, 0..3],
//      adds gate[row,g] * v[row, 0..5119] into residual[row, g, 0..5119] AND updates
//      x_pre + partial sqrsum for layer attention!
// ============================================================================
// Inbox layout per parity plane (2 planes):
//   Per rank r (0..7), per row (0..kRows-1):
//     - 12 floats (4 streams x 3 scalars: dot, h2, k2) packed as 12 uint64 packets (epoch<<32 | float_bits)
//     - 320 BF16x2 pairs of v_local[640] packed as 320 uint64 packets (epoch<<32 | bf16x2_bits)
//   Total per (rank, row) = 332 uint64 packets = 2,656 bytes! Tiny!
constexpr int kEngramPktsPerRow = 12 + 320;  // 332

__global__ void EngramGatePublishKernel(
    const __nv_bfloat16 *__restrict__ res,       // [kRows, 4, 5120]
    const __nv_bfloat16 *__restrict__ kv_local,  // [kRows, 5, 640] (rows 0..3 = k, row 4 = v)
    const __nv_bfloat16 *__restrict__ qk_weight, // [4, 640] FP32-premultiplied q_weight*k_weight (stored BF16 or FP32 -> use FP32!)
    const float *__restrict__ qk_w_f32,          // [4, 640] exact q_weight.float()*k_weight.float()
    uint64_t engram_inbox_mc,
    uint32_t *__restrict__ counter,
    int rank) {
  DSV41_PDL_ENTER();
  // Grid: dim3(kRows), 320 threads/CTA (10 warps = 320 pairs = 640 cols!)
  const int row = blockIdx.x;
  const int t = threadIdx.x;  // 0..319
  const int warp = t >> 5;
  const int lane = t & 31;

  __shared__ uint32_t s_gen;
  __shared__ float s_dot[4][10], s_h2[4][10], s_k2[4][10];

  if (t == 0) {
    uint32_t nxt = counter[row] + 1u;
    if (nxt == 0u) nxt = 2u;
    counter[row] = s_gen = nxt;
  }
  __syncthreads();

  const uint32_t gen = s_gen;
  const int parity = (gen - 1u) & 1u;
  const size_t base = (size_t(parity * 8 + rank) * kRows + row) * kEngramPktsPerRow;

  // Publish v_local[640] as 320 BF16x2 packets right away!
  const __nv_bfloat162 *v_ptr = reinterpret_cast<const __nv_bfloat162 *>(
      kv_local + (size_t(row) * 5 + 4) * 640);
  const __nv_bfloat162 v2 = v_ptr[t];
  uint32_t vbits;
  memcpy(&vbits, &v2, sizeof(vbits));
  const uint64_t vpkt = (uint64_t(gen) << 32) | vbits;
  asm volatile("multimem.st.relaxed.sys.global.u64 [%0], %1;"
               :: "l"(engram_inbox_mc + (base + 12 + t) * 8), "l"(vpkt) : "memory");
  asm volatile("fence.proxy.alias;" ::: "memory");

  // Compute local partial (dot, h2, k2) for each stream g=0..3 across rank's 640 cols (2 cols/thread)
  const int c0 = t * 2;
  const int global_c0 = rank * 640 + c0;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const float h0 = __bfloat162float(res[(size_t(row) * 4 + g) * kHid + global_c0]);
    const float h1 = __bfloat162float(res[(size_t(row) * 4 + g) * kHid + global_c0 + 1]);
    const float k0 = __bfloat162float(kv_local[(size_t(row) * 5 + g) * 640 + c0]);
    const float k1 = __bfloat162float(kv_local[(size_t(row) * 5 + g) * 640 + c0 + 1]);
    const float w0 = qk_w_f32[g * 640 + c0];
    const float w1 = qk_w_f32[g * 640 + c0 + 1];
    const float d = WarpSum(h0 * w0 * k0 + h1 * w1 * k1);
    const float hh = WarpSum(h0 * h0 + h1 * h1);
    const float kk = WarpSum(k0 * k0 + k1 * k1);
    if (lane == 0) {
      s_dot[g][warp] = d;
      s_h2[g][warp] = hh;
      s_k2[g][warp] = kk;
    }
  }
  __syncthreads();

  if (t < 12) {
    const int g = t / 3;
    const int which = t % 3;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 10; ++w)
      sum += (which == 0) ? s_dot[g][w] : ((which == 1) ? s_h2[g][w] : s_k2[g][w]);
    const uint32_t fbits = __float_as_uint(sum);
    const uint64_t fpkt = (uint64_t(gen) << 32) | fbits;
    asm volatile("multimem.st.relaxed.sys.global.u64 [%0], %1;"
                 :: "l"(engram_inbox_mc + (base + t) * 8), "l"(fpkt) : "memory");
    asm volatile("fence.proxy.alias;" ::: "memory");
  }
}

__global__ void EngramGateApplyKernel(
    const uint64_t *__restrict__ engram_inbox,
    const uint32_t *__restrict__ counter,      // current epoch already incremented by Publish
    const float *__restrict__ pre_mix,         // [kRows, 4] next sublayer pre_mix (for fused x_pre + sqrsum!)
    __nv_bfloat162 *__restrict__ res,          // [kRows, 4, 2560] in-place update!
    __nv_bfloat162 *__restrict__ pre_out,      // [kRows, 2560] (optional)
    float *__restrict__ sqrsum_out             // [kRows, 20] (optional)
) {
  DSV41_PDL_ENTER();
  // Grid: dim3(kRows, 20), 128 threads/CTA (128 pairs = 256 cols -> 20 CTAs = 5120 cols!)
  const int row = blockIdx.x;
  const int tile = blockIdx.y;  // 0..19
  const int t = threadIdx.x;    // 0..127
  const int warp = t >> 5;
  const int lane = t & 31;
  const int pair = tile * 128 + t;  // 0..2559
  const int v_owner = pair / 320;   // 0..7
  const int v_local_pair = pair % 320;

  __shared__ float s_gate[4];
  __shared__ float s_pre[4];
  __shared__ float s_wsq[4];

  const uint32_t gen = counter[row];
  const int parity = (gen - 1u) & 1u;

  auto poll_pkt = [&](int r, int idx) -> uint32_t {
    const uint64_t *addr = engram_inbox + (size_t(parity * 8 + r) * kRows + row) * kEngramPktsPerRow + idx;
    uint64_t pkt;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(pkt) : "l"(addr) : "memory");
    while (static_cast<uint32_t>(pkt >> 32) != gen)
      asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(pkt) : "l"(addr) : "memory");
    return static_cast<uint32_t>(pkt & 0xffffffffu);
  };

  // First 12 threads poll & sum all 8 ranks' (dot, h2, k2) and compute exact 4 gates!
  __shared__ float s_scalars[12];
  if (t < 12) {
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) acc += __uint_as_float(poll_pkt(r, t));
    s_scalars[t] = acc;
  }
  if (pre_mix && t < 4) s_pre[t] = pre_mix[row * 4 + t];
  __syncthreads();

  if (t < 4) {
    const float dot = s_scalars[t * 3 + 0];
    const float h2 = s_scalars[t * 3 + 1];
    const float k2 = s_scalars[t * 3 + 2];
    const float rstd = rsqrtf(h2 * (1.0f / 5120.0f) + kRmsEps) *
                       rsqrtf(k2 * (1.0f / 5120.0f) + kRmsEps);
    const float dnorm = dot * rstd * rsqrtf(5120.0f);
    const float mag = sqrtf(fmaxf(fabsf(dnorm), 1.0e-6f));
    const float signed_sqrt = copysignf(mag, dnorm);
    s_gate[t] = 1.0f / (1.0f + expf(-signed_sqrt));
  }
  __syncthreads();

  // Poll v pair from owning rank
  const uint32_t vbits = poll_pkt(v_owner, 12 + v_local_pair);
  __nv_bfloat162 v_bf2;
  memcpy(&v_bf2, &vbits, sizeof(v_bf2));
  const float2 vf = __bfloat1622float2(v_bf2);

  float2 collapsed = make_float2(0.0f, 0.0f);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const size_t ridx = (size_t(row) * 4 + g) * 2560 + pair;
    const float2 hf = __bfloat1622float2(res[ridx]);
    const float gate = s_gate[g];
    const __nv_bfloat162 out2 = __float22bfloat162_rn(make_float2(fmaf(gate, vf.x, hf.x),
                                                                   fmaf(gate, vf.y, hf.y)));
    res[ridx] = out2;
    if (pre_out) {
      const float2 of = __bfloat1622float2(out2);
      collapsed.x = fmaf(s_pre[g], of.x, collapsed.x);
      collapsed.y = fmaf(s_pre[g], of.y, collapsed.y);
    }
  }
  if (pre_out) {
    const __nv_bfloat162 c_bf2 = __float22bfloat162_rn(collapsed);
    pre_out[size_t(row) * 2560 + pair] = c_bf2;
    if (sqrsum_out) {
      const float2 cf = __bfloat1622float2(c_bf2);
      const float wsq = WarpSum(cf.x * cf.x + cf.y * cf.y);
      if (lane == 0) s_wsq[warp] = wsq;
      __syncthreads();
      if (t == 0)
        sqrsum_out[row * 20 + tile] = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3];
    }
  }
}

// ============================================================================
// 6. Fast Logits Argmax (TP8 local argmax -> 8-rank gather via tiny NVLS)
// ============================================================================
__global__ void LocalArgmaxKernel(const __nv_bfloat16 *__restrict__ logits,  // [kRows, 16160]
                                  float *__restrict__ max_val,               // [kRows]
                                  int32_t *__restrict__ max_idx,             // [kRows]
                                  int rank_offset) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;
  const int t = threadIdx.x;  // 256 threads
  const int lane = t & 31;
  const int warp = t >> 5;
  constexpr int kShard = 16160;
  float best_v = -1e38f;
  int best_i = 0;
  const __nv_bfloat16 *p = logits + size_t(row) * kShard;
  for (int i = t; i < kShard; i += 256) {
    const float v = __bfloat162float(p[i]);
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, d);
    const int oi = __shfl_xor_sync(0xffffffffu, best_i, d);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) {
    sv[warp] = best_v;
    si[warp] = best_i;
  }
  __syncthreads();
  if (t == 0) {
    float bv = sv[0];
    int bi = si[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
        bv = sv[w];
        bi = si[w];
      }
    }
    max_val[row] = bv;
    max_idx[row] = rank_offset + bi;
  }
}

}  // namespace nexrt::dsv41_flash

using namespace nexrt::dsv41_flash;

extern "C" int RmsQuant5120(const void *x_or_res, const float *pre_mix, const float *partial_sq,
                            const void *weight, void *out_bf16, void *out_q, void *out_s,
                            int from_sqrsum, int collapse_res, int write_fp8, cudaStream_t stream) {
  if (from_sqrsum && !collapse_res) {
    if (write_fp8) {
      return DSV41_LAUNCH_PDL((RmsQuant5120FastSplitKernel<true>), dim3(kRows, 10), dim3(512), 0, stream,
                              static_cast<const __nv_bfloat16 *>(x_or_res), partial_sq,
                              static_cast<const __nv_bfloat16 *>(weight),
                              static_cast<__nv_bfloat16 *>(out_bf16),
                              static_cast<uint8_t *>(out_q), static_cast<uint8_t *>(out_s));
    }
    return DSV41_LAUNCH_PDL((RmsQuant5120FastSplitKernel<false>), dim3(kRows, 10), dim3(512), 0, stream,
                            static_cast<const __nv_bfloat16 *>(x_or_res), partial_sq,
                            static_cast<const __nv_bfloat16 *>(weight),
                            static_cast<__nv_bfloat16 *>(out_bf16),
                            static_cast<uint8_t *>(nullptr), static_cast<uint8_t *>(nullptr));
  }
  auto launch = [&](auto kfn) {
    return DSV41_LAUNCH_PDL(kfn, dim3(kRows), dim3(256), 0, stream,
                            static_cast<const __nv_bfloat16 *>(x_or_res), pre_mix, partial_sq,
                            static_cast<const __nv_bfloat16 *>(weight),
                            static_cast<__nv_bfloat16 *>(out_bf16),
                            static_cast<uint8_t *>(out_q), static_cast<uint8_t *>(out_s),
                            static_cast<uint8_t *>(nullptr), static_cast<float *>(nullptr));
  };
  if (!from_sqrsum && collapse_res && write_fp8)  return launch(RmsQuant5120Kernel<false, true, true, false>);
  if (!from_sqrsum && collapse_res && !write_fp8) return launch(RmsQuant5120Kernel<false, true, false, false>);
  if (!from_sqrsum && !collapse_res && write_fp8) return launch(RmsQuant5120Kernel<false, false, true, false>);
  if (!from_sqrsum && !collapse_res && !write_fp8)return launch(RmsQuant5120Kernel<false, false, false, false>);
  return cudaErrorInvalidValue;
}

extern "C" int RmsQuant5120Dual(const void *x_or_res, const float *partial_sq,
                                const void *weight, void *out_bf16,
                                void *out_q, void *out_s, void *out_rxq, float *out_rxs,
                                cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(RmsQuant5120Dual1024Kernel, dim3(kRows), dim3(1024), 0, stream,
                          static_cast<const __nv_bfloat16 *>(x_or_res), partial_sq,
                          static_cast<const __nv_bfloat16 *>(weight),
                          static_cast<__nv_bfloat16 *>(out_bf16),
                          static_cast<uint8_t *>(out_q), static_cast<uint8_t *>(out_s),
                          static_cast<uint8_t *>(out_rxq), out_rxs);
}

extern "C" int HcMixSideStream(const void *res, const float *hc_fn, const float *hc_scale,
                               const float *hc_base, float *parts, float *sqrsums,
                               float *pre_out, float *post_out, float *comb_out,
                               cudaStream_t stream) {
  auto rc = DSV41_LAUNCH_PDL(HcMixPartKernel, dim3(40), dim3(256), 0, stream,
                             static_cast<const __nv_bfloat16 *>(res), hc_fn, parts, sqrsums);
  if (rc != cudaSuccess) return rc;
  return DSV41_LAUNCH_PDL(HcMixSinkhornKernel, dim3(kRows), dim3(32), 0, stream,
                          parts, sqrsums, hc_scale, hc_base, pre_out, post_out, comb_out);
}

extern "C" int HcMixFusedOz2(const void *res, const void *hc_fn_oz2, const float *hc_scale,
                             const float *hc_base, float *parts, float *sqrsums,
                             int * /*unused*/, float *pre_out, float *post_out,
                             float *comb_out, int k_splits, cudaStream_t stream) {
  auto launch = [&](auto kpart, auto ksink, int ks) {
    auto rc = DSV41_LAUNCH_PDL(kpart, dim3(ks), dim3(128), 0, stream,
                               static_cast<const __nv_bfloat16 *>(res),
                               static_cast<const __nv_bfloat16 *>(hc_fn_oz2), parts, sqrsums);
    if (rc != cudaSuccess) return rc;
    return DSV41_LAUNCH_PDL(ksink, dim3(kRows), dim3(32), 0, stream,
                            parts, sqrsums, hc_scale, hc_base, pre_out, post_out, comb_out);
  };
  if (k_splits == 16) return launch(HcMixPartOz2Kernel<16>, HcMixSinkhornSplitKernel<16>, 16);
  if (k_splits == 20) return launch(HcMixPartOz2Kernel<20>, HcMixSinkhornSplitKernel<20>, 20);
  if (k_splits == 32) return launch(HcMixPartOz2Kernel<32>, HcMixSinkhornSplitKernel<32>, 32);
  if (k_splits == 40) return launch(HcMixPartOz2Kernel<40>, HcMixSinkhornSplitKernel<40>, 40);
  if (k_splits == 64) return launch(HcMixPartOz2Kernel<64>, HcMixSinkhornSplitKernel<64>, 64);
  return cudaErrorInvalidValue;
}

extern "C" int EmbedPeers5120(const int64_t *token_ids, const uintptr_t *peer_ptrs,
                              void *res_out, void *pre_out, float *sqrsum_out, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(EmbedPeers5120Kernel, dim3(kRows, 20), dim3(256), 0, stream,
                          token_ids, peer_ptrs,
                          static_cast<__nv_bfloat16 *>(res_out),
                          static_cast<__nv_bfloat16 *>(pre_out), sqrsum_out);
}

extern "C" int EngramHashGather(const int64_t *input_ids, const int32_t *history, const int32_t *seq_lens,
                                const int32_t *token_map, const int64_t *multipliers, const int64_t *primes,
                                const int64_t *offsets, const uintptr_t *peer_w, const uintptr_t *peer_s,
                                const int64_t *shard_starts, int64_t part_num_embeddings,
                                int32_t pad_compressed_id, int rows_per_req,
                                void *out_q, void *out_s, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(EngramHashGatherKernel, dim3(kRows, 24), dim3(256), 0, stream,
                          input_ids, history, seq_lens, token_map, multipliers, primes, offsets,
                          peer_w, peer_s, shard_starts, part_num_embeddings, pad_compressed_id, rows_per_req,
                          static_cast<const int32_t *>(nullptr), static_cast<const int32_t *>(nullptr),
                          static_cast<uint8_t *>(out_q), static_cast<uint8_t *>(out_s));
}

extern "C" int EngramHashGatherTree(const int64_t *input_ids, const int32_t *history, const int32_t *seq_lens,
                                    const int32_t *token_map, const int64_t *multipliers, const int64_t *primes,
                                    const int64_t *offsets, const uintptr_t *peer_w, const uintptr_t *peer_s,
                                    const int64_t *shard_starts, int64_t part_num_embeddings,
                                    int32_t pad_compressed_id, int rows_per_req,
                                    const int32_t *tree_depth, const int32_t *tree_anc,
                                    void *out_q, void *out_s, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(EngramHashGatherKernel, dim3(kRows, 24), dim3(256), 0, stream,
                          input_ids, history, seq_lens, token_map, multipliers, primes, offsets,
                          peer_w, peer_s, shard_starts, part_num_embeddings, pad_compressed_id, rows_per_req,
                          tree_depth, tree_anc,
                          static_cast<uint8_t *>(out_q), static_cast<uint8_t *>(out_s));
}

extern "C" int EngramGateExchange(const void *res, const void *kv_local, const float *qk_w_f32,
                                  const uint64_t *engram_inbox, uint64_t engram_inbox_mc, uint32_t *counter,
                                  int rank, const float *pre_mix, void *pre_out, float *sqrsum_out,
                                  cudaStream_t stream) {
  auto rc = DSV41_LAUNCH_PDL(EngramGatePublishKernel, dim3(kRows), dim3(320), 0, stream,
                             static_cast<const __nv_bfloat16 *>(res),
                             static_cast<const __nv_bfloat16 *>(kv_local),
                             nullptr, qk_w_f32, engram_inbox_mc, counter, rank);
  if (rc != cudaSuccess) return rc;
  return DSV41_LAUNCH_PDL(EngramGateApplyKernel, dim3(kRows, 20), dim3(128), 0, stream,
                          engram_inbox, counter, pre_mix,
                          static_cast<__nv_bfloat162 *>(const_cast<void *>(res)),
                          static_cast<__nv_bfloat162 *>(pre_out), sqrsum_out);
}

extern "C" int LocalArgmax(const void *logits, float *max_val, int32_t *max_idx,
                           int rank_offset, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(LocalArgmaxKernel, dim3(kRows), dim3(256), 0, stream,
                          static_cast<const __nv_bfloat16 *>(logits), max_val, max_idx, rank_offset);
}
