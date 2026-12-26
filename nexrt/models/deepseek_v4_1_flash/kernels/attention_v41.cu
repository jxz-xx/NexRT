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

// DeepSeek-V4.1-Flash-1017 SM90a Attention, Compressor, MXFP4 Indexer, and Split-64 Sparse Core.
// Native compact KV layouts on H200:
// - SWA Window Ring (134 slots): post-FP8-32-QDQ BF16 [B, 134, 512] (137 KB/layer -> L2 resident!)
// - Compressed KV (4 shared sources L2,8,14,20): 288B NVFP4/tok (256B E2M1 + 32B E4M3/16)
// - Index K (4 shared sources L2,8,14,20): 68B MXFP4/tok (64B E2M1 + 4B E8M0/32)
// - Sparse Core: 10 exact 64-key splits (2 window + 8 compressed), 8 local heads (NO 8->64 padding!),
//   mma.sync.m16n8k16 BF16 Tensor Core, on-the-fly NVFP4->BF16 register unpack,
//   fused CombineLSE + attn_sink + inv_RoPE(64) + per-32 UE8M0 FP8 quant directly for wo_a!

#include "common.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace nexrt::dsv41_flash {

// ============================================================================
// 1. Q-LoRA RMSNorm(1280, eps=1e-20) + per-32 UE8M0 FP8 Quant
//    Supports direct BF16 input OR fused 5-split FP32 fold (from FrontWqWkv5120)!
// ============================================================================
template <int KSplits>
__global__ void QNormQuant1280Kernel(
    const void *__restrict__ x_in,            // [kRows, 1280] BF16 (KSplits==0) or [KSplits, kRows, 1280] FP32
    const __nv_bfloat16 *__restrict__ weight, // [1280]
    uint8_t *__restrict__ out_q,              // [kRows, 1280]
    uint8_t *__restrict__ out_s               // [kRows, 40]
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  __shared__ float s_wsq[8];
  __shared__ float s_inv;

  float vals[5];
  float sq = 0.0f;
#pragma unroll
  for (int b = 0; b < 5; ++b) {
    const int col = (warp * 5 + b) * 32 + lane;
    float v;
    if constexpr (KSplits == 0) {
      v = __bfloat162float(static_cast<const __nv_bfloat16 *>(x_in)[size_t(row) * kQLora + col]);
    } else {
      const float *fp = static_cast<const float *>(x_in);
      float sum = 0.0f;
#pragma unroll
      for (int sp = 0; sp < KSplits; ++sp)
        sum += fp[(size_t(sp) * kRows + row) * kQLora + col];
      v = __bfloat162float(__float2bfloat16_rn(sum));
    }
    vals[b] = v;
    sq = fmaf(v, v, sq);
  }
  sq = WarpSum(sq);
  if (lane == 0) s_wsq[warp] = sq;
  __syncthreads();
  if (t == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_wsq[w];
    s_inv = rsqrtf(tot * (1.0f / float(kQLora)) + kRmsEps);
  }
  __syncthreads();
  const float inv = s_inv;
#pragma unroll
  for (int b = 0; b < 5; ++b) {
    const int blk = warp * 5 + b;
    const int col = blk * 32 + lane;
    const float w = __bfloat162float(__ldg(weight + col));
    const float normed = __bfloat162float(__float2bfloat16_rn(w * (vals[b] * inv)));
    uint8_t e = 0;
    out_q[size_t(row) * kQLora + col] = WarpQuantize32Fp8(normed, e);
    if (lane == 0) out_s[size_t(row) * 40 + blk] = e;
  }
}

// ============================================================================
// 2. Window KV Finish: kv_norm(512, 1e-20) -> RoPE(64) -> exact FP8-32 E8M0 QDQ
//    Supports direct BF16 input OR fused 5-split FP32 fold (from FrontWqWkv5120)!
// ============================================================================
template <int KSplits>
__global__ void WindowKVFinishKernel(
    const void *__restrict__ wkv_in,            // [kRows, 512] BF16 (KSplits==0) or [KSplits, kRows, 512] FP32
    const __nv_bfloat16 *__restrict__ kv_norm,  // [512]
    const float2 *__restrict__ rope_cos_sin,    // [kRows, 32]
    const int32_t *__restrict__ seq_lens,       // [kBatchSize] (unused if linear_write)
    int rows_per_req,
    int linear_write,
    __nv_bfloat16 *__restrict__ ring_cache      // [kBatchSize, 144, 512] or [kRows, 512]
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  __shared__ float s_wsq[8];
  __shared__ float s_inv;

  float vals[2];
  float sq = 0.0f;
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const int col = (warp * 2 + b) * 32 + lane;
    float v;
    if constexpr (KSplits == 0) {
      v = __bfloat162float(static_cast<const __nv_bfloat16 *>(wkv_in)[size_t(row) * kHeadDim + col]);
    } else {
      const float *fp = static_cast<const float *>(wkv_in);
      float sum = 0.0f;
#pragma unroll
      for (int sp = 0; sp < KSplits; ++sp)
        sum += fp[(size_t(sp) * kRows + row) * kHeadDim + col];
      v = __bfloat162float(__float2bfloat16_rn(sum));
    }
    vals[b] = v;
    sq = fmaf(v, v, sq);
  }
  sq = WarpSum(sq);
  if (lane == 0) s_wsq[warp] = sq;
  __syncthreads();
  if (t == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_wsq[w];
    s_inv = rsqrtf(tot * (1.0f / float(kHeadDim)) + kRmsEps);
  }
  __syncthreads();
  const float inv = s_inv;

  __nv_bfloat16 *dst;
  if (linear_write) {
    dst = ring_cache + size_t(row) * kHeadDim;
  } else {
    const int b_idx = row / rows_per_req;
    const int local_m = row % rows_per_req;
    const int abs_pos = seq_lens[b_idx] + local_m;
    const int slot = abs_pos % kSpecWindowSlots;
    dst = ring_cache + (size_t(b_idx) * kSpecWindowSlots + slot) * kHeadDim;
  }

#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const int blk = warp * 2 + b;  // 0..15 (blocks 14, 15 are RoPE cols 448..511!)
    const int col = blk * 32 + lane;
    const float w = __bfloat162float(__ldg(kv_norm + col));
    float v = __bfloat162float(__float2bfloat16_rn(w * (vals[b] * inv)));

    // Apply RoPE to cols [448..511] (blk >= 14): adjacent even/odd pairs are lane and lane^1!
    if (blk >= 14) {
      const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
      const int rope_pair = ((blk - 14) * 32 + lane) >> 1;  // 0..31
      const float2 cs = rope_cos_sin[row * 32 + rope_pair];
      const float rot = (lane & 1) ? (partner * cs.y + v * cs.x)
                                   : (v * cs.x - partner * cs.y);
      v = __bfloat162float(__float2bfloat16_rn(rot));
    }

    // Exact FP8 block-32 E8M0 QDQ on ALL 512 dims (matching model.py:708)!
    uint8_t e = 0;
    const uint8_t qv = WarpQuantize32Fp8(v, e);
    const float dq = E4M3ToFloat(qv) * ScaleValue(e);
    dst[col] = __float2bfloat16_rn(dq);
  }
}

// Fused FrontPostNormKVFromSplitsKernel: 640 threads (20 warps):
//   blockIdx.y==0 (QNormQuant1280): 20 warps x 2 blocks/warp (2.5x faster than 8 warps x 5!)
//   blockIdx.y==1 (WindowKVFinish): 16 warps x 1 block/warp (ZERO loop!)
template <int KSplits>
__global__ __launch_bounds__(640, 2) void FrontPostNormKVFromSplitsKernel(
    const float *__restrict__ wqa_parts,         // [KSplits, kRows, 1280]
    const __nv_bfloat16 *__restrict__ q_norm,    // [1280]
    uint8_t *__restrict__ qr_q,                  // [kRows, 1280]
    uint8_t *__restrict__ qr_s,                  // [kRows, 40]
    const float *__restrict__ wkv_parts,         // [KSplits, kRows, 512]
    const __nv_bfloat16 *__restrict__ kv_norm,   // [512]
    const float2 *__restrict__ rope_cos_sin,     // [kRows, 32]
    const int32_t *__restrict__ seq_lens,        // [kBatchSize]
    int rows_per_req,
    int linear_write,
    __nv_bfloat16 *__restrict__ ring_cache       // [kBatchSize, 144, 512] or [kRows, 512]
) {
  DSV41_PDL_WAIT();
  const int row = blockIdx.x;
  const int t = threadIdx.x;  // 0..639 (20 warps!)
  const int warp = t >> 5;
  const int lane = t & 31;
  __shared__ float s_wsq[20];
  __shared__ float s_inv;

  if (blockIdx.y == 0) {
    float vals[2];
    float sq = 0.0f;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const int col = (warp * 2 + b) * 32 + lane;
      float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
      for (int sp = 0; sp < KSplits; sp += 2) {
        s0 += __ldg(wqa_parts + (size_t(sp) * kRows + row) * kQLora + col);
        if (sp + 1 < KSplits) s1 += __ldg(wqa_parts + (size_t(sp + 1) * kRows + row) * kQLora + col);
      }
      const float v = __bfloat162float(__float2bfloat16_rn(s0 + s1));
      vals[b] = v;
      sq = fmaf(v, v, sq);
    }
    sq = WarpSum(sq);
    if (lane == 0) s_wsq[warp] = sq;
    __syncthreads();
    if (t < 32) {
      const float tot = WarpSum((t < 20) ? s_wsq[t] : 0.0f);
      if (t == 0) s_inv = rsqrtf(tot * (1.0f / float(kQLora)) + kRmsEps);
    }
    __syncthreads();
    DSV41_PDL_TRIGGER();
    const float inv = s_inv;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const int blk = warp * 2 + b;
      const int col = blk * 32 + lane;
      const float w = __bfloat162float(__ldg(q_norm + col));
      const float normed = __bfloat162float(__float2bfloat16_rn(w * (vals[b] * inv)));
      uint8_t e = 0;
      qr_q[size_t(row) * kQLora + col] = WarpQuantize32Fp8(normed, e);
      if (lane == 0) qr_s[size_t(row) * 40 + blk] = e;
    }
  } else {
    float v0 = 0.0f;
    if (warp < 16) {
      const int col = warp * 32 + lane;
      float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
      for (int sp = 0; sp < KSplits; sp += 2) {
        s0 += __ldg(wkv_parts + (size_t(sp) * kRows + row) * kHeadDim + col);
        if (sp + 1 < KSplits) s1 += __ldg(wkv_parts + (size_t(sp + 1) * kRows + row) * kHeadDim + col);
      }
      v0 = __bfloat162float(__float2bfloat16_rn(s0 + s1));
      const float sq = WarpSum(v0 * v0);
      if (lane == 0) s_wsq[warp] = sq;
    }
    __syncthreads();
    if (t < 32) {
      const float tot = WarpSum((t < 16) ? s_wsq[t] : 0.0f);
      if (t == 0) s_inv = rsqrtf(tot * (1.0f / float(kHeadDim)) + kRmsEps);
    }
    __syncthreads();
    DSV41_PDL_TRIGGER();
    if (warp < 16) {
      const float inv = s_inv;
      __nv_bfloat16 *dst;
      if (linear_write) {
        dst = ring_cache + size_t(row) * kHeadDim;
      } else {
        const int b_idx = row / rows_per_req;
        const int local_m = row % rows_per_req;
        const int abs_pos = seq_lens[b_idx] + local_m;
        const int slot = abs_pos % kSpecWindowSlots;
        dst = ring_cache + (size_t(b_idx) * kSpecWindowSlots + slot) * kHeadDim;
      }
      const int blk = warp;
      const int col = blk * 32 + lane;
      const float w = __bfloat162float(__ldg(kv_norm + col));
      float v = __bfloat162float(__float2bfloat16_rn(w * (v0 * inv)));
      if (blk >= 14) {
        const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
        const int rope_pair = ((blk - 14) * 32 + lane) >> 1;
        const float2 cs = rope_cos_sin[row * 32 + rope_pair];
        const float rot = (lane & 1) ? (partner * cs.y + v * cs.x) : (v * cs.x - partner * cs.y);
        v = __bfloat162float(__float2bfloat16_rn(rot));
      }
      uint8_t e = 0;
      const uint8_t qv = WarpQuantize32Fp8(v, e);
      dst[col] = __float2bfloat16_rn(E4M3ToFloat(qv) * ScaleValue(e));
    }
  }
}

// ============================================================================
// 3. Compressor + Index-K + Compressed-KV Source Kernel (ONLY 4 layers: L2,8,14,20!)
//    - ratio=2 (L2,8,14): softmax pools pairs using pending_kv/pending_score[B, 512]
//    - ratio=1 (L20): direct norm(wkv_out)
//    Emits pre-RoPE `latent[kRows, 512]` (BF16) and `latent_valid[kRows]` (int32: target slot or -1),
//    PLUS writes NVFP4 (block=16, E4M3) compressed KV directly into `ckv_data/ckv_scale`!
//    (Index K wk[128,512] then runs on `latent` -> IndexKFinish writes 68B MXFP4 index_k!)
// ============================================================================
template <int Ratio, bool TreeMode = false>
__global__ void CompressFinishKernel(
    const float *__restrict__ wkv_f32,          // [kRows, 512] FP32 (ratio=2) or BF16 cast
    const float *__restrict__ wgate_f32,        // [kRows, 512] FP32 (ratio=2 only, else nullptr)
    const float *__restrict__ pending_kv,       // [kBatchSize, 512] FP32 (uncommitted partial slot 0)
    const float *__restrict__ pending_sc,       // [kBatchSize, 512] FP32
    const __nv_bfloat16 *__restrict__ norm_w,   // [512]
    const float2 *__restrict__ comp_freqs,      // [max_pos, 32] (theta=160000 YaRN freqs)
    const int32_t *__restrict__ seq_lens,       // [kBatchSize]
    const int32_t *__restrict__ tree_parents,   // [kRows] if TreeMode else nullptr
    const int32_t *__restrict__ tree_depth,     // [kRows] if TreeMode else nullptr
    int rows_per_req,
    int max_comp_cap,
    __nv_bfloat16 *__restrict__ latent_out,     // [kRows, 512] pre-RoPE latent for wk!
    int32_t *__restrict__ emit_slot_out,        // [kRows] compressed slot written (or -1 if not emitted)
    uint8_t *__restrict__ ckv_data,             // [kBatchSize, max_comp_cap, 256] packed NVFP4
    uint8_t *__restrict__ ckv_scale             // [kBatchSize, max_comp_cap, 32]  E4M3 scales
) {
  DSV41_PDL_ENTER();
  // Grid: kRows CTAs, 256 threads/CTA (16 half-warps x 2? 256 threads = 16 half-warps of 16 -> 2 iters = 32 blocks of 16 = 512!)
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int b_idx = row / rows_per_req;
  const int local_m = row % rows_per_req;
  const int seq_len = seq_lens[b_idx];
  const int depth = TreeMode ? tree_depth[row] : local_m;
  const int abs_pos = seq_len + depth;

  // Check if this position completes a compression group
  if constexpr (Ratio == 2) {
    if (((abs_pos + 1) & 1) != 0) {
      // Odd-indexed group start (even abs_pos = 0,2,4,...): no compressed latent emitted!
      if (t == 0) emit_slot_out[row] = -1;
      return;
    }
  }

  const int true_comp_slot = (abs_pos + 1 - Ratio) / Ratio;  // exact logical group index j!
  const int rope_pos = true_comp_slot * Ratio;               // model.py:754: group j takes position j * ratio!
  const int comp_slot = TreeMode ? (seq_len / Ratio + local_m) : true_comp_slot;
  if (t == 0) emit_slot_out[row] = comp_slot;

  __shared__ float s_wsq[8];
  __shared__ float s_inv;

  float vals[2];
  float sq = 0.0f;
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const int col = (warp * 2 + b) * 32 + lane;
    float v;
    if constexpr (Ratio == 1) {
      v = __bfloat162float(__float2bfloat16_rn(wkv_f32[size_t(row) * kHeadDim + col]));
    } else {
      // Ratio == 2: pair token (abs_pos - 1) and token (abs_pos)
      float kv0, sc0;
      if (local_m == 0) {
        kv0 = pending_kv[size_t(b_idx) * kHeadDim + col];
        sc0 = pending_sc[size_t(b_idx) * kHeadDim + col];
      } else {
        const int prev_row = TreeMode ? (b_idx * rows_per_req + tree_parents[row]) : (row - 1);
        kv0 = wkv_f32[size_t(prev_row) * kHeadDim + col];
        sc0 = wgate_f32[size_t(prev_row) * kHeadDim + col];
      }
      const float kv1 = wkv_f32[size_t(row) * kHeadDim + col];
      const float sc1 = wgate_f32[size_t(row) * kHeadDim + col];
      const float mx = fmaxf(sc0, sc1);
      const float e0 = expf(sc0 - mx);
      const float e1 = expf(sc1 - mx);
      const float inv_s = 1.0f / (e0 + e1);
      const float pooled = (kv0 * e0 + kv1 * e1) * inv_s;
      v = __bfloat162float(__float2bfloat16_rn(pooled));
    }
    vals[b] = v;
    sq = fmaf(v, v, sq);
  }
  sq = WarpSum(sq);
  if (lane == 0) s_wsq[warp] = sq;
  __syncthreads();
  if (t == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_wsq[w];
    s_inv = rsqrtf(tot * (1.0f / float(kHeadDim)) + kRmsEps);
  }
  __syncthreads();
  const float inv = s_inv;

  uint8_t *dst_d = ckv_data + (size_t(b_idx) * max_comp_cap + comp_slot) * 256;
  uint8_t *dst_s = ckv_scale + (size_t(b_idx) * max_comp_cap + comp_slot) * 32;

#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const int blk32 = warp * 2 + b;
    const int col = blk32 * 32 + lane;
    const float w = __bfloat162float(__ldg(norm_w + col));
    const __nv_bfloat16 pre_rope_bf = __float2bfloat16_rn(w * (vals[b] * inv));
    // Save pre-RoPE latent for Indexer wk!
    latent_out[size_t(row) * kHeadDim + col] = pre_rope_bf;

    // Apply RoPE(64) to cols [448..511] (blk32 >= 14)
    float v = __bfloat162float(pre_rope_bf);
    if (blk32 >= 14) {
      const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
      const int rope_pair = ((blk32 - 14) * 32 + lane) >> 1;
      const float2 cs = comp_freqs[size_t(rope_pos) * 32 + rope_pair];
      const float rot = (lane & 1) ? (partner * cs.y + v * cs.x)
                                   : (v * cs.x - partner * cs.y);
      v = __bfloat162float(__float2bfloat16_rn(rot));
    }

    // NVFP4 (block=16, scale_dtype=E4M3, floor=6*2^-9) quantization!
    const float amax16 = fmaxf(HalfWarpMax(fabsf(v)), 6.0f * (1.0f / 512.0f));
    const uint8_t s_e4m3 = __nv_cvt_float_to_fp8(amax16 * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
    const float s_f = E4M3ToFloat(s_e4m3);
    const uint8_t nib = FloatToE2M1(v / s_f);
    // Pack adjacent even/odd lanes into 1 byte (lane & 1 == 0 writes low|hi<<4)
    const uint8_t hi_nib = static_cast<uint8_t>(__shfl_down_sync(0xffffffffu, unsigned(nib), 1));
    if ((lane & 1) == 0) {
      dst_d[col >> 1] = nib | (hi_nib << 4);
    }
    if ((lane & 15) == 0) {
      dst_s[col >> 4] = s_e4m3;
    }
  }
}

// Index-K Finish (runs on `wk(latent)` [kRows, 128] BF16 -> k_norm(128, 1e-20) -> RoPE(64) -> 68B MXFP4!)
template <int Ratio, bool TreeMode = false>
__global__ void IndexKFinishKernel(
    const __nv_bfloat16 *__restrict__ wk_out,     // [kRows, 128]
    const __nv_bfloat16 *__restrict__ k_norm_w,   // [128]
    const float2 *__restrict__ comp_freqs,        // [max_pos, 32]
    const int32_t *__restrict__ emit_slots,       // [kRows] (-1 if no emit)
    const int32_t *__restrict__ seq_lens,         // [kBatchSize] if TreeMode else nullptr
    const int32_t *__restrict__ tree_depth,       // [kRows] if TreeMode else nullptr
    int rows_per_req,
    int max_comp_cap,
    uint8_t *__restrict__ ik_data,                // [kBatchSize, max_comp_cap, 64] packed MXFP4
    uint8_t *__restrict__ ik_scale                // [kBatchSize, max_comp_cap, 4]  E8M0
) {
  DSV41_PDL_ENTER();
  // Grid: kRows CTAs, 128 threads/CTA (4 warps = 4 blocks of 32 = 128 exact!)
  const int row = blockIdx.x;
  const int comp_slot = emit_slots[row];
  if (comp_slot < 0) return;
  const int b_idx = row / rows_per_req;
  const int t = threadIdx.x;
  const int warp = t >> 5;  // 0..3 (warps 2, 3 are RoPE cols 64..127!)
  const int lane = t & 31;

  const float v0 = __bfloat162float(wk_out[size_t(row) * kIndexDim + t]);
  float sq = WarpSum(v0 * v0);
  __shared__ float s_wsq[4];
  if (lane == 0) s_wsq[warp] = sq;
  __syncthreads();
  const float inv = rsqrtf((s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3]) * (1.0f / 128.0f) + kRmsEps);

  float v = __bfloat162float(__float2bfloat16_rn(__bfloat162float(__ldg(k_norm_w + t)) * (v0 * inv)));
  if (warp >= 2) {
    const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
    const int rope_pair = (t - 64) >> 1;  // 0..31
    const int rope_pos = TreeMode
        ? (((seq_lens[b_idx] + tree_depth[row] + 1 - Ratio) / Ratio) * Ratio)
        : (comp_slot * Ratio);
    const float2 cs = comp_freqs[size_t(rope_pos) * 32 + rope_pair];
    const float rot = (lane & 1) ? (partner * cs.y + v * cs.x) : (v * cs.x - partner * cs.y);
    v = __bfloat162float(__float2bfloat16_rn(rot));
  }

  // MXFP4 (block=32, E8M0, floor=6*2^-126)
  constexpr float kFloor = 6.0f * 1.17549435e-38f;
  const float amax = fmaxf(WarpMax(fabsf(v)), kFloor);
  const uint8_t e = FastCeilLog2E8M0(amax * (1.0f / 6.0f));
  const uint8_t nib = FloatToE2M1(v * InvScaleE8M0(e));
  const uint8_t hi_nib = static_cast<uint8_t>(__shfl_down_sync(0xffffffffu, unsigned(nib), 1));

  if ((lane & 1) == 0)
    ik_data[(size_t(b_idx) * max_comp_cap + comp_slot) * 64 + (t >> 1)] = nib | (hi_nib << 4);
  if (lane == 0)
    ik_scale[(size_t(b_idx) * max_comp_cap + comp_slot) * 4 + warp] = e;
}

// ============================================================================
// 4. Branchless Register-Only E2M1 (4-bit FP4) -> FP32/BF16 Helpers (0 LDC replays!)
//    AND Indexer Q Prepare (RoPE(64) -> MXFP4 QDQ -> pre-unpacked BF16 [kRows, 32, 128]!)
// ============================================================================
__device__ __forceinline__ float FastE2M1ToFloat(uint32_t nib) {
  const uint32_t mag = nib & 7u;
  uint32_t hi_b, lo_b;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi_b) : "r"(0x3F3F3F00u), "r"(0x40404040u), "r"(mag));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo_b) : "r"(0xC0800000u), "r"(0xC0804000u), "r"(mag));
  const uint32_t sign = (nib & 8u) << 28;
  return __uint_as_float(sign | ((hi_b & 0xFFu) << 24) | ((lo_b & 0xFFu) << 16));
}

__device__ __forceinline__ void FastUnpack4Fp4ToBf16x2(
    uint32_t byte2, float sc, __nv_bfloat162 &out0, __nv_bfloat162 &out1) {
  const uint32_t s4 = (byte2 & 0x7u)
                    | (((byte2 >> 4) & 0x7u) << 4)
                    | (((byte2 >> 8) & 0x7u) << 8)
                    | (((byte2 >> 12) & 0x7u) << 12);
  uint32_t hi4, lo4;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi4) : "r"(0x3F3F3F00u), "r"(0x40404040u), "r"(s4));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo4) : "r"(0xC0800000u), "r"(0xC0804000u), "r"(s4));
  const float f0 = __uint_as_float(((byte2 & 0x0008u) << 28) | ((hi4 & 0x000000FFu) << 24) | ((lo4 & 0x000000FFu) << 16)) * sc;
  const float f1 = __uint_as_float(((byte2 & 0x0080u) << 24) | ((hi4 & 0x0000FF00u) << 16) | ((lo4 & 0x0000FF00u) << 8)) * sc;
  const float f2 = __uint_as_float(((byte2 & 0x0800u) << 20) | ((hi4 & 0x00FF0000u) << 8)  | ((lo4 & 0x00FF0000u))) * sc;
  const float f3 = __uint_as_float(((byte2 & 0x8000u) << 16) | ((hi4 & 0xFF000000u))       | ((lo4 & 0xFF000000u) >> 8)) * sc;
  out0 = __floats2bfloat162_rn(f0, f1);
  out1 = __floats2bfloat162_rn(f2, f3);
}

__global__ void IndexQPrepareKernel(
    const __nv_bfloat16 *__restrict__ wqb_out,    // [kRows, 32, 128]
    const float *__restrict__ wproj_out,          // [kRows, 32] FP32 from Bf16Split
    const float2 *__restrict__ rope_cos_sin,      // [kRows, 32] (comp_freqs at abs_pos!)
    uint8_t *__restrict__ iq_data,                // [kRows, 32, 64] packed MXFP4 (or nullptr if iq_bf16 only)
    uint8_t *__restrict__ iq_scale,               // [kRows, 32, 4]  E8M0 (or nullptr if iq_bf16 only)
    float *__restrict__ iweights,                 // [kRows, 32] scaled by (128^-0.5 * 32^-0.5) = 1/64
    __nv_bfloat16 *__restrict__ iq_bf16           // optional [kRows, 32, 128] pre-unpacked BF16!
) {
  DSV41_PDL_ENTER();
  // Grid: dim3(kRows, 32), 128 threads/CTA (4 warps = 4 blocks of 32!)
  const int row = blockIdx.x;
  const int h = blockIdx.y;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;

  if (t == 0) {
    // 128^-0.5 * 32^-0.5 = (4096)^-0.5 = 1/64.0f exact!
    iweights[row * kIndexHeads + h] = wproj_out[row * kIndexHeads + h] * (1.0f / 64.0f);
  }

  float v = __bfloat162float(wqb_out[(size_t(row) * kIndexHeads + h) * kIndexDim + t]);
  if (warp >= 2) {
    const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
    const int rope_pair = (t - 64) >> 1;
    const float2 cs = rope_cos_sin[row * 32 + rope_pair];
    const float rot = (lane & 1) ? (partner * cs.y + v * cs.x) : (v * cs.x - partner * cs.y);
    v = __bfloat162float(__float2bfloat16_rn(rot));
  }

  constexpr float kFloor = 6.0f * 1.17549435e-38f;
  const float amax = fmaxf(WarpMax(fabsf(v)), kFloor);
  const uint8_t e = FastCeilLog2E8M0(amax * (1.0f / 6.0f));
  const uint8_t nib = FloatToE2M1(v * InvScaleE8M0(e));
  if (iq_bf16) {
    iq_bf16[(size_t(row) * kIndexHeads + h) * kIndexDim + t] =
        __float2bfloat16_rn(FastE2M1ToFloat(nib) * ScaleValue(e));
  }
  if (iq_data && iq_scale) {
    const uint8_t hi_nib = static_cast<uint8_t>(__shfl_down_sync(0xffffffffu, unsigned(nib), 1));
    if ((lane & 1) == 0)
      iq_data[(size_t(row) * kIndexHeads + h) * 64 + (t >> 1)] = nib | (hi_nib << 4);
    if (lane == 0)
      iq_scale[(size_t(row) * kIndexHeads + h) * 4 + warp] = e;
  }
}

// Vectorized 16B (32 FP4 nibbles + 1 E8M0 scale) -> 32 BF16 branchless prmt unpack helper!
__device__ __forceinline__ void Unpack32Mxfp4ToBf16(
    const uint4 packed16, uint8_t e8m0, __nv_bfloat16 *dst32) {
  const float sc = ScaleValue(e8m0);
  const uint32_t words[4] = {packed16.x, packed16.y, packed16.z, packed16.w};
  __nv_bfloat162 *dst2 = reinterpret_cast<__nv_bfloat162 *>(dst32);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    FastUnpack4Fp4ToBf16x2(words[w] & 0xFFFFu, sc, dst2[w * 4 + 0], dst2[w * 4 + 1]);
    FastUnpack4Fp4ToBf16x2(words[w] >> 16, sc, dst2[w * 4 + 2], dst2[w * 4 + 3]);
  }
}

// Tree-Verify compressed key visibility helper: historical slots < base_comp are always visible;
// staging slots [base_comp .. base_comp + rows_per_req - 1] are visible iff ancestor AND emitted!
template <int Ratio>
__device__ __forceinline__ bool TreeCompKeyValid(
    int key_slot, int seq_len, int base_comp, int rows_per_req, int b_idx,
    uint32_t row_tree_mask, const int32_t *__restrict__ tree_depth) {
  if (key_slot < base_comp) return true;
  const int j = key_slot - base_comp;
  if (j >= rows_per_req) return false;
  if (((row_tree_mask >> j) & 1u) == 0u) return false;
  if constexpr (Ratio == 2) {
    return (((seq_len + tree_depth[b_idx * rows_per_req + j] + 1) & 1) == 0);
  }
  return true;
}

template <int Ratio>
__device__ __forceinline__ void FillShortTreeTopk(
    int t, int seq_len, int base_comp, int rows_per_req, int b_idx,
    uint32_t row_tree_mask, const int32_t *__restrict__ tree_depth,
    int32_t *__restrict__ dst) {
  if (t < kIndexTopk) {
    if (t < base_comp) {
      dst[t] = t;
    } else {
      const int want_ord = t - base_comp;
      int found = -1;
      int ord = 0;
      if (want_ord < rows_per_req) {
        for (int j = 0; j < rows_per_req; ++j) {
          if (TreeCompKeyValid<Ratio>(base_comp + j, seq_len, base_comp, rows_per_req, b_idx,
                                      row_tree_mask, tree_depth)) {
            if (ord == want_ord) {
              found = base_comp + j;
              break;
            }
            ++ord;
          }
        }
      }
      dst[t] = found;
    }
  }
}

// Wave V41-2 Ultra-Fast Multi-Query Shared-K Indexer (32 keys/CTA, zero-bank-conflict 136-padded SMEM!):
// Grid: dim3(ceil(score_cap / 32), kBatchSize), 128 threads/CTA (4 warps -> 8 keys/warp!).
// Unpacks K[32, 128] ONCE per request b (6x less HBM3e traffic!), scores ALL rows_per_req queries!
template <int Ratio, bool UseCandidates, bool TreeMode = false>
__global__ __launch_bounds__(128, 6) void IndexScoreV41Kernel(
    const uint8_t *__restrict__ iq_data,          // [kRows, 32, 64]
    const uint8_t *__restrict__ iq_scale,         // [kRows, 32, 4]
    const float *__restrict__ iweights,           // [kRows, 32]
    const uint8_t *__restrict__ ik_data,          // [kBatchSize, max_comp_cap, 64]
    const uint8_t *__restrict__ ik_scale,         // [kBatchSize, max_comp_cap, 4]
    const int32_t *__restrict__ seq_lens,         // [kBatchSize]
    const int32_t *__restrict__ cand_blocks,      // [kRows, 2048] if UseCandidates else nullptr
    const int32_t *__restrict__ tree_depth,       // [kRows] if TreeMode else nullptr
    const uint32_t *__restrict__ tree_mask,       // [kRows] if TreeMode else nullptr
    int rows_per_req,
    int max_comp_cap,
    int max_score_len,
    float *__restrict__ scores_out,               // [kRows, max_score_len]
    int32_t *__restrict__ cand_keys_out           // [kRows, max_score_len] if UseCandidates
) {
  DSV41_PDL_ENTER();
  const int b_idx = blockIdx.y;
  const int k_tile = blockIdx.x;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int seq_len = seq_lens[b_idx];
  const int base_comp = seq_len / Ratio;
  const int max_cl = TreeMode ? (base_comp + rows_per_req) : ((seq_len + rows_per_req) / Ratio);
  const int max_to_score = UseCandidates ? min(max_cl, 2048 * 8) : max_cl;
  const int k_start = k_tile * 32;
  if (k_start >= max_to_score) return;

  // Zero-bank-conflict 136-BF16 stride (272B = 68 words -> 4 mod 32 -> 0 bank conflicts on ALL MMA loads!)
  constexpr int kIdxPad = 136;
  __shared__ __align__(16) __nv_bfloat16 sq[32][kIdxPad];   // 8.7 KB
  __shared__ __align__(16) __nv_bfloat16 sk[32][kIdxPad];   // 8.7 KB
  __shared__ float sw[32];
  __shared__ float s_scores[32];
  __shared__ int32_t s_key_pos[32];

  const uint8_t *ik_d_base = ik_data + size_t(b_idx) * max_comp_cap * 64;
  const uint8_t *ik_s_base = ik_scale + size_t(b_idx) * max_comp_cap * 4;
  const int blk_row = t >> 2;   // 0..31 (head or key index!)
  const int blk32 = t & 3;      // 0..3  (which 32-dim MXFP4 block!)
  const int row_l = lane >> 2;  // 0..7
  const int col_l = (lane & 3) * 2;
  const int k_sub = warp * 8;   // 8 keys/warp -> 4 warps = 32 keys exact!

  auto score_loaded_qk = [&]() {
    float partial_key[2] = {0.0f, 0.0f};
#pragma unroll
    for (int hg = 0; hg < 2; ++hg) {
      const int h0 = hg * 16;
      float acc[4] = {};
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const int ko = kk * 16;
        const uint32_t *a0p = reinterpret_cast<const uint32_t *>(sq[h0 + row_l] + ko);
        const uint32_t *a8p = reinterpret_cast<const uint32_t *>(sq[h0 + row_l + 8] + ko);
        const uint32_t a0 = a0p[lane & 3], a1 = a8p[lane & 3];
        const uint32_t a2 = a0p[(lane & 3) + 4], a3 = a8p[(lane & 3) + 4];
        const uint32_t *bp = reinterpret_cast<const uint32_t *>(sk[k_sub + row_l] + ko);
        const uint32_t b0 = bp[lane & 3], b1 = bp[(lane & 3) + 4];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
      const float w0 = sw[h0 + row_l];
      const float w8 = sw[h0 + row_l + 8];
      partial_key[0] = fmaf(fmaxf(acc[0], 0.0f), w0, partial_key[0]);
      partial_key[0] = fmaf(fmaxf(acc[2], 0.0f), w8, partial_key[0]);
      partial_key[1] = fmaf(fmaxf(acc[1], 0.0f), w0, partial_key[1]);
      partial_key[1] = fmaf(fmaxf(acc[3], 0.0f), w8, partial_key[1]);
    }
#pragma unroll
    for (int d = 4; d <= 16; d <<= 1) {
      partial_key[0] += __shfl_xor_sync(0xffffffffu, partial_key[0], d);
      partial_key[1] += __shfl_xor_sync(0xffffffffu, partial_key[1], d);
    }
    if (row_l == 0) {
      s_scores[k_sub + col_l]     = partial_key[0];
      s_scores[k_sub + col_l + 1] = partial_key[1];
    }
  };

  const bool shared_seq_k = (!UseCandidates) || (max_cl <= 2048 * 8);

  if (shared_seq_k) {
    // Fast Shared-K Path: Unpack K[32, 128] ONCE (1 uint4 per thread!) for ALL M queries!
    const int kp = k_start + blk_row;
    if (kp < max_cl) {
      const uint4 p16 = reinterpret_cast<const uint4 *>(ik_d_base + size_t(kp) * 64)[blk32];
      const uint8_t e8 = ik_s_base[size_t(kp) * 4 + blk32];
      Unpack32Mxfp4ToBf16(p16, e8, sk[blk_row] + blk32 * 32);
    } else {
      uint4 *z = reinterpret_cast<uint4 *>(sk[blk_row] + blk32 * 32);
      z[0] = z[1] = z[2] = z[3] = make_uint4(0, 0, 0, 0);
    }

    for (int m = 0; m < rows_per_req; ++m) {
      const int row = b_idx * rows_per_req + m;
      const int cl_m = (seq_len + m + 1) / Ratio;
      if (t < 32) sw[t] = __ldg(iweights + row * 32 + t);
      if (iq_scale == nullptr) {
        const uint4 *qsrc = reinterpret_cast<const uint4 *>(
            reinterpret_cast<const __nv_bfloat16 *>(iq_data) + size_t(row) * 32 * 128);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int idx = t + i * 128;
          reinterpret_cast<uint4 *>(sq[idx >> 4])[idx & 15] = __ldg(qsrc + idx);
        }
      } else {
        const uint4 qp16 = reinterpret_cast<const uint4 *>(iq_data + (size_t(row) * 32 + blk_row) * 64)[blk32];
        const uint8_t qe8 = iq_scale[(size_t(row) * 32 + blk_row) * 4 + blk32];
        Unpack32Mxfp4ToBf16(qp16, qe8, sq[blk_row] + blk32 * 32);
      }
      __syncthreads();

      score_loaded_qk();
      __syncthreads();

      if (t < 32 && k_start + t < max_score_len) {
        bool valid;
        if constexpr (TreeMode) {
          valid = (k_start + t < max_cl) &&
                  TreeCompKeyValid<Ratio>(k_start + t, seq_len, base_comp, rows_per_req, b_idx,
                                          tree_mask[row], tree_depth);
        } else {
          valid = (k_start + t < cl_m);
        }
        scores_out[size_t(row) * max_score_len + k_start + t] = valid ? s_scores[t] : -INFINITY;
        if constexpr (UseCandidates) {
          if (cand_keys_out)
            cand_keys_out[size_t(row) * max_score_len + k_start + t] = valid ? (k_start + t) : -1;
        }
      }
      __syncthreads();
    }
  } else {
    // Long-Context (>16K) Candidate-Filtered Path (each row m may select distinct candidate blocks)
    for (int m = 0; m < rows_per_req; ++m) {
      const int row = b_idx * rows_per_req + m;
      const int cl_m = TreeMode ? max_cl : ((seq_len + m + 1) / Ratio);
      if (t < 32) {
        sw[t] = __ldg(iweights + row * 32 + t);
        int kp = -1;
        if (cl_m <= 2048 * 8) {
          const int cand_kp = k_start + t;
          if constexpr (TreeMode) {
            kp = (cand_kp < max_cl &&
                  TreeCompKeyValid<Ratio>(cand_kp, seq_len, base_comp, rows_per_req, b_idx,
                                          tree_mask[row], tree_depth))
                     ? cand_kp
                     : -1;
          } else {
            kp = (cand_kp < cl_m) ? cand_kp : -1;
          }
        } else {
          const int blk_idx = (k_start + t) >> 3;
          const int in_blk = (k_start + t) & 7;
          const int cb = cand_blocks[size_t(row) * 2048 + blk_idx];
          const int cand_kp = cb * 8 + in_blk;
          if constexpr (TreeMode) {
            kp = (cb >= 0 && cand_kp < max_cl &&
                  TreeCompKeyValid<Ratio>(cand_kp, seq_len, base_comp, rows_per_req, b_idx,
                                          tree_mask[row], tree_depth))
                     ? cand_kp
                     : -1;
          } else {
            kp = (cb >= 0 && cand_kp < cl_m) ? cand_kp : -1;
          }
        }
        s_key_pos[t] = kp;
        if (cand_keys_out && k_start + t < max_score_len)
          cand_keys_out[size_t(row) * max_score_len + k_start + t] = kp;
      }
      if (iq_scale == nullptr) {
        const uint4 *qsrc = reinterpret_cast<const uint4 *>(
            reinterpret_cast<const __nv_bfloat16 *>(iq_data) + size_t(row) * 32 * 128);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int idx = t + i * 128;
          reinterpret_cast<uint4 *>(sq[idx >> 4])[idx & 15] = __ldg(qsrc + idx);
        }
      } else {
        const uint4 qp16 = reinterpret_cast<const uint4 *>(iq_data + (size_t(row) * 32 + blk_row) * 64)[blk32];
        const uint8_t qe8 = iq_scale[(size_t(row) * 32 + blk_row) * 4 + blk32];
        Unpack32Mxfp4ToBf16(qp16, qe8, sq[blk_row] + blk32 * 32);
      }
      __syncthreads();

      const int kp = s_key_pos[blk_row];
      if (kp >= 0) {
        const uint4 p16 = reinterpret_cast<const uint4 *>(ik_d_base + size_t(kp) * 64)[blk32];
        const uint8_t e8 = ik_s_base[size_t(kp) * 4 + blk32];
        Unpack32Mxfp4ToBf16(p16, e8, sk[blk_row] + blk32 * 32);
      } else {
        uint4 *z = reinterpret_cast<uint4 *>(sk[blk_row] + blk32 * 32);
        z[0] = z[1] = z[2] = z[3] = make_uint4(0, 0, 0, 0);
      }
      __syncthreads();

      score_loaded_qk();
      __syncthreads();

      if (t < 32 && k_start + t < max_score_len) {
        const int kp_out = s_key_pos[t];
        scores_out[size_t(row) * max_score_len + k_start + t] = (kp_out >= 0) ? s_scores[t] : -INFINITY;
      }
      __syncthreads();
    }
  }
}

// ============================================================================
// 5. Wave V41-2 Ultra-Fast 1024-Thread 2-Pass 11-Bit Radix Top-K Selection!
//    - 2048-bin histogram (11+11+optional 10-bit exact!) with parallel 1024-thread prefix scan!
//    - float4 coalesced loads (4096 scores/iter -> 8K scanned in 2 iterations!)
//    - Single-pass gather (collecting >thresh & ==thresh simultaneously!)
//    - Cuts SelectTop512 from ~37.4 us -> ~5 us!
// ============================================================================
__device__ __forceinline__ uint32_t FloatToOrderedU32(float f) {
  uint32_t u = __float_as_uint(f);
  uint32_t mask = -int32_t(u >> 31) | 0x80000000u;
  return u ^ mask;
}

// Parallel 1024-thread descending 2048-bin threshold finder (NO serial thread-0 loop!)
__device__ __forceinline__ void ParallelHistThreshold2048(
    const uint32_t *s_hist, int shift, uint32_t cur_prefix,
    uint32_t *s_warp_tot, uint32_t *s_warp_off,
    uint32_t &s_prefix_val, int &s_rem_k, uint32_t &s_bin_cnt) {
  const int t = threadIdx.x;  // 0..1023
  const int warp = t >> 5;    // 0..31
  const int lane = t & 31;

  const uint32_t v0 = s_hist[2047 - 2 * t];
  const uint32_t v1 = s_hist[2047 - (2 * t + 1)];
  const uint32_t pair_sum = v0 + v1;

  uint32_t w_inc = pair_sum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t o = __shfl_up_sync(0xffffffffu, w_inc, d);
    if (lane >= d) w_inc += o;
  }
  if (lane == 31) s_warp_tot[warp] = w_inc;
  __syncthreads();

  if (t < 32) {
    const uint32_t wt = s_warp_tot[t];
    uint32_t ws = wt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const uint32_t o = __shfl_up_sync(0xffffffffu, ws, d);
      if (t >= d) ws += o;
    }
    s_warp_off[t] = ws - wt;
  }
  __syncthreads();

  const uint32_t base = s_warp_off[warp] + (w_inc - pair_sum);
  const uint32_t p0 = base + v0;
  const uint32_t p1 = p0 + v1;
  const uint32_t rk = static_cast<uint32_t>(s_rem_k);
  if (base < rk && p0 >= rk) {
    s_prefix_val = cur_prefix | (uint32_t(2047 - 2 * t) << shift);
    s_rem_k = int(rk - base);
    s_bin_cnt = v0;
  } else if (p0 < rk && p1 >= rk) {
    s_prefix_val = cur_prefix | (uint32_t(2047 - (2 * t + 1)) << shift);
    s_rem_k = int(rk - p0);
    s_bin_cnt = v1;
  } else if (t == 1023 && p1 < rk) {
    // Fewer than rk finite elements total -> accept everything!
    s_prefix_val = 0u;
    s_bin_cnt = 0u;
  }
  __syncthreads();
}

// Wave 11 Ultra-Fast 512-Thread Register-Cached Radix Top-512 + Warp-Register Bitonic Sort!
// - Caches up to 5 x 4 x 512 = 10,240 keys in registers (1 HBM read total for <=10K seq_len!)
// - Compile-time unrolled reg_u[20] -> 0 bytes local stack / 0 register spills!
// - Warp-register bitonic sort eliminates 35 of 45 __syncthreads() barriers!
template <int Ratio, bool UseCandidates, bool TreeMode = false>
__global__ __launch_bounds__(512, 2) void SelectTop512Kernel(
    const float *__restrict__ scores,         // [kRows, max_score_len]
    const int32_t *__restrict__ cand_keys,    // [kRows, max_score_len] if UseCandidates
    const int32_t *__restrict__ seq_lens,     // [kBatchSize]
    const int32_t *__restrict__ tree_depth,   // [kRows] if TreeMode else nullptr
    const uint32_t *__restrict__ tree_mask,   // [kRows] if TreeMode else nullptr
    int rows_per_req,
    int max_score_len,
    int32_t *__restrict__ topk_out            // [kRows, 512] sorted ascending real compressed key pos (or -1)
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;
  const int t = threadIdx.x;  // 512 threads (16 warps -> 2x faster __syncthreads()!)
  const int warp = t >> 5;
  const int lane = t & 31;
  const int b_idx = row / rows_per_req;
  const int local_m = row % rows_per_req;
  const int seq_len = seq_lens[b_idx];
  const int base_comp = seq_len / Ratio;
  const int comp_len = TreeMode ? (base_comp + rows_per_req) : ((seq_len + local_m + 1) / Ratio);
  const int n = UseCandidates ? min(comp_len, 2048 * 8) : comp_len;
  int32_t *dst = topk_out + size_t(row) * kIndexTopk;

  if (comp_len <= kIndexTopk) {
    if constexpr (TreeMode) {
      FillShortTreeTopk<Ratio>(t, seq_len, base_comp, rows_per_req, b_idx, tree_mask[row], tree_depth, dst);
    } else {
      dst[t] = (t < comp_len) ? t : -1;
    }
    return;
  }

  const float *row_s = scores + size_t(row) * max_score_len;
  const int32_t *row_k = UseCandidates ? (cand_keys + size_t(row) * max_score_len) : nullptr;
  const int n4 = n >> 2;
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(row_s) & 15u) == 0u);
  // Up to 5 float4 chunks/thread = 5 * 512 * 4 = 10,240 keys cached in registers (0 spills!)
  const bool cached = aligned4 && (n <= 10240);
  uint32_t reg_u[20];
  if (cached) {
    const float4 *row_s4 = reinterpret_cast<const float4 *>(row_s);
#pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int i4 = it * 512 + t;
      if (i4 < n4) {
        const float4 v = __ldg(row_s4 + i4);
        reg_u[it * 4 + 0] = isfinite(v.x) ? FloatToOrderedU32(v.x) : 0u;
        reg_u[it * 4 + 1] = isfinite(v.y) ? FloatToOrderedU32(v.y) : 0u;
        reg_u[it * 4 + 2] = isfinite(v.z) ? FloatToOrderedU32(v.z) : 0u;
        reg_u[it * 4 + 3] = isfinite(v.w) ? FloatToOrderedU32(v.w) : 0u;
      } else {
        const int base_i = i4 << 2;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int idx = base_i + j;
          if (idx < n) {
            const float sc = __ldg(row_s + idx);
            reg_u[it * 4 + j] = isfinite(sc) ? FloatToOrderedU32(sc) : 0u;
          } else {
            reg_u[it * 4 + j] = 0u;
          }
        }
      }
    }
  }

  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_warp_tot[16];
  __shared__ uint32_t s_warp_off[16];
  __shared__ uint32_t s_prefix_val;
  __shared__ int s_rem_k;
  __shared__ uint32_t s_bin_cnt;
  __shared__ int s_gt_cnt;
  __shared__ int s_eq_cnt;
  __shared__ int32_t s_selected[512];
  __shared__ int32_t s_ties[512];

  if (t == 0) {
    s_prefix_val = 0u;
    s_rem_k = kIndexTopk;
    s_bin_cnt = 0xFFFFFFFFu;
  }
  __syncthreads();

  for (int pass = 0; pass < 3; ++pass) {
    if (pass > 0 && s_bin_cnt <= static_cast<uint32_t>(s_rem_k)) break;
    const int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
    const uint32_t bmask = (pass < 2) ? 0x7FFu : 0x3FFu;
    const uint32_t pmask = (pass == 0) ? 0x00000000u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);
    const uint32_t cur_prefix = s_prefix_val;

    s_hist[t] = 0u;
    s_hist[t + 512] = 0u;
    s_hist[t + 1024] = 0u;
    s_hist[t + 1536] = 0u;
    __syncthreads();

    if (cached) {
#pragma unroll
      for (int k = 0; k < 20; ++k) {
        const uint32_t u = reg_u[k];
        if (u != 0u && (pass == 0 || (u & pmask) == cur_prefix))
          atomicAdd(&s_hist[(u >> shift) & bmask], 1u);
      }
    } else if (aligned4) {
      const float4 *row_s4 = reinterpret_cast<const float4 *>(row_s);
      auto bin_one = [&](float sc) {
        if (isfinite(sc)) {
          const uint32_t u = FloatToOrderedU32(sc);
          if (pass == 0 || (u & pmask) == cur_prefix)
            atomicAdd(&s_hist[(u >> shift) & bmask], 1u);
        }
      };
      for (int i4 = t; i4 < n4; i4 += 512) {
        const float4 v = __ldg(row_s4 + i4);
        bin_one(v.x); bin_one(v.y); bin_one(v.z); bin_one(v.w);
      }
      const int rem_i = (n4 << 2) + t;
      if (rem_i < n) bin_one(__ldg(row_s + rem_i));
    } else {
      for (int i = t; i < n; i += 512) {
        const float sc = __ldg(row_s + i);
        if (isfinite(sc)) {
          const uint32_t u = FloatToOrderedU32(sc);
          if (pass == 0 || (u & pmask) == cur_prefix)
            atomicAdd(&s_hist[(u >> shift) & bmask], 1u);
        }
      }
    }
    __syncthreads();

    // 512-thread descending 2048-bin prefix scan (4 bins/thread -> 16 warps!)
    const uint32_t v0 = s_hist[2047 - (4 * t + 0)];
    const uint32_t v1 = s_hist[2047 - (4 * t + 1)];
    const uint32_t v2 = s_hist[2047 - (4 * t + 2)];
    const uint32_t v3 = s_hist[2047 - (4 * t + 3)];
    const uint32_t qsum = v0 + v1 + v2 + v3;
    uint32_t w_inc = qsum;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const uint32_t o = __shfl_up_sync(0xffffffffu, w_inc, d);
      if (lane >= d) w_inc += o;
    }
    if (lane == 31) s_warp_tot[warp] = w_inc;
    __syncthreads();
    if (t < 16) {
      const uint32_t wt = s_warp_tot[t];
      uint32_t ws = wt;
#pragma unroll
      for (int d = 1; d < 16; d <<= 1) {
        const uint32_t o = __shfl_up_sync(0xFFFFu, ws, d);
        if (t >= d) ws += o;
      }
      s_warp_off[t] = ws - wt;
    }
    __syncthreads();
    const uint32_t base = s_warp_off[warp] + (w_inc - qsum);
    const uint32_t rk = static_cast<uint32_t>(s_rem_k);
    const uint32_t p0 = base + v0, p1 = p0 + v1, p2 = p1 + v2, p3 = p2 + v3;
    if (base < rk && p0 >= rk)      { s_prefix_val = cur_prefix | (uint32_t(2047 - (4*t+0)) << shift); s_rem_k = int(rk - base); s_bin_cnt = v0; }
    else if (p0 < rk && p1 >= rk)   { s_prefix_val = cur_prefix | (uint32_t(2047 - (4*t+1)) << shift); s_rem_k = int(rk - p0);   s_bin_cnt = v1; }
    else if (p1 < rk && p2 >= rk)   { s_prefix_val = cur_prefix | (uint32_t(2047 - (4*t+2)) << shift); s_rem_k = int(rk - p1);   s_bin_cnt = v2; }
    else if (p2 < rk && p3 >= rk)   { s_prefix_val = cur_prefix | (uint32_t(2047 - (4*t+3)) << shift); s_rem_k = int(rk - p2);   s_bin_cnt = v3; }
    else if (t == 511 && p3 < rk)   { s_prefix_val = 0u; s_bin_cnt = 0u; }
    __syncthreads();
  }

  // Single-pass gather for BOTH (> thresh) AND (== thresh)!
  const uint32_t thresh = s_prefix_val;
  if (t == 0) {
    s_gt_cnt = 0;
    s_eq_cnt = 0;
  }
  __syncthreads();

  if (cached) {
#pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int base_i = (it * 512 + t) << 2;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t u = reg_u[it * 4 + j];
        if (u > thresh) {
          const int pos = atomicAdd(&s_gt_cnt, 1);
          if (pos < kIndexTopk) s_selected[pos] = UseCandidates ? row_k[base_i + j] : (base_i + j);
        } else if (u == thresh && u != 0u) {
          const int pos = atomicAdd(&s_eq_cnt, 1);
          if (pos < kIndexTopk) s_ties[pos] = UseCandidates ? row_k[base_i + j] : (base_i + j);
        }
      }
    }
  } else {
    auto collect_one = [&](int idx, float sc) {
      if (isfinite(sc)) {
        const uint32_t u = FloatToOrderedU32(sc);
        if (u > thresh) {
          const int pos = atomicAdd(&s_gt_cnt, 1);
          if (pos < kIndexTopk) s_selected[pos] = UseCandidates ? row_k[idx] : idx;
        } else if (u == thresh) {
          const int pos = atomicAdd(&s_eq_cnt, 1);
          if (pos < kIndexTopk) s_ties[pos] = UseCandidates ? row_k[idx] : idx;
        }
      }
    };
    if (aligned4) {
      const float4 *row_s4 = reinterpret_cast<const float4 *>(row_s);
      for (int i4 = t; i4 < n4; i4 += 512) {
        const float4 v = __ldg(row_s4 + i4);
        const int base_i = i4 << 2;
        collect_one(base_i + 0, v.x);
        collect_one(base_i + 1, v.y);
        collect_one(base_i + 2, v.z);
        collect_one(base_i + 3, v.w);
      }
      const int rem_i = (n4 << 2) + t;
      if (rem_i < n) collect_one(rem_i, __ldg(row_s + rem_i));
    } else {
      for (int i = t; i < n; i += 512) collect_one(i, __ldg(row_s + i));
    }
  }
  __syncthreads();

  const int gt_cnt = min(s_gt_cnt, kIndexTopk);
  const int eq_cnt = min(s_eq_cnt, kIndexTopk);
  int32_t val = (t < gt_cnt) ? s_selected[t]
              : (((t - gt_cnt) < eq_cnt) ? s_ties[t - gt_cnt] : 0x7FFFFFFF);

  // Warp-Register Bitonic Sort (size <= 32: ZERO __syncthreads()!)
#pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool dir = ((t & size) == 0);
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const int32_t o = __shfl_xor_sync(0xffffffffu, val, stride);
      const bool take_min = (((lane & stride) == 0) == dir);
      val = take_min ? min(val, o) : max(val, o);
    }
  }
  s_selected[t] = val;
  __syncthreads();

  // Cross-warp bitonic merge (size = 64..512): SMEM for stride>=32, warp-register for stride<=16!
  for (int size = 64; size <= 512; size <<= 1) {
    for (int stride = size >> 1; stride >= 32; stride >>= 1) {
      if (t < 256) {
        const int block = t / stride;
        const int off = t % stride;
        const int idx0 = block * (stride << 1) + off;
        const int idx1 = idx0 + stride;
        const bool asc = ((idx0 & size) == 0);
        const int32_t a = s_selected[idx0];
        const int32_t b = s_selected[idx1];
        if ((asc && a > b) || (!asc && a < b)) {
          s_selected[idx0] = b;
          s_selected[idx1] = a;
        }
      }
      __syncthreads();
    }
    int32_t v = s_selected[t];
    const bool asc = ((t & size) == 0);
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
      const int32_t o = __shfl_xor_sync(0xffffffffu, v, stride);
      const bool take_min = (((lane & stride) == 0) == asc);
      v = take_min ? min(v, o) : max(v, o);
    }
    s_selected[t] = v;
    if (size < 512) __syncthreads();
  }

  const int32_t out_v = s_selected[t];
  dst[t] = (out_v == 0x7FFFFFFF) ? -1 : out_v;
}

// L20 Candidate Block Selector (1024-thread 2-pass 11-bit Radix, block_size=8, topk_blocks=2048!)
template <bool TreeMode = false>
__global__ __launch_bounds__(1024, 1) void SelectCandidateBlocksKernel(
    const float *__restrict__ scores,         // [kRows, max_score_len]
    const int32_t *__restrict__ seq_lens,     // [kBatchSize]
    int rows_per_req,
    int max_score_len,
    int32_t *__restrict__ cand_blocks_out     // [kRows, 2048]
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;
  const int t = threadIdx.x;  // 1024 threads
  const int b_idx = row / rows_per_req;
  const int local_m = row % rows_per_req;
  const int seq_len = seq_lens[b_idx];
  const int comp_len = TreeMode ? (seq_len + rows_per_req) : (seq_len + local_m + 1);
  const int num_blocks = (comp_len + 7) >> 3;
  int32_t *dst = cand_blocks_out + size_t(row) * 2048;

  if (num_blocks <= 2048) {
    dst[t] = (t < num_blocks) ? t : -1;
    dst[t + 1024] = (t + 1024 < num_blocks) ? (t + 1024) : -1;
    return;
  }

  const float *row_s = scores + size_t(row) * max_score_len;
  const int force_blk_from = TreeMode ? (seq_len >> 3) : ((comp_len - 1) >> 3);

  auto block_max = [&](int blk) -> float {
    if (blk >= force_blk_from) return 1e38f;
    const int k0 = blk * 8;
    const int k1 = min(k0 + 8, comp_len);
    float mx = -INFINITY;
    for (int k = k0; k < k1; ++k) mx = fmaxf(mx, row_s[k]);
    return mx;
  };

  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_warp_tot[32];
  __shared__ uint32_t s_warp_off[32];
  __shared__ uint32_t s_prefix_val;
  __shared__ int s_rem_k;
  __shared__ uint32_t s_bin_cnt;
  __shared__ int s_out_cnt;

  if (t == 0) {
    s_prefix_val = 0u;
    s_rem_k = 2048;
    s_bin_cnt = 0xFFFFFFFFu;
  }
  __syncthreads();

  for (int pass = 0; pass < 3; ++pass) {
    if (pass > 0 && s_bin_cnt <= static_cast<uint32_t>(s_rem_k)) break;
    const int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
    const uint32_t bmask = (pass < 2) ? 0x7FFu : 0x3FFu;
    const uint32_t pmask = (pass == 0) ? 0x00000000u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);
    const uint32_t cur_prefix = s_prefix_val;
    s_hist[t] = 0u;
    s_hist[t + 1024] = 0u;
    __syncthreads();
    for (int blk = t; blk < num_blocks; blk += 1024) {
      const float sc = block_max(blk);
      if (isfinite(sc)) {
        const uint32_t u = FloatToOrderedU32(sc);
        if (pass == 0 || (u & pmask) == cur_prefix)
          atomicAdd(&s_hist[(u >> shift) & bmask], 1u);
      }
    }
    __syncthreads();
    ParallelHistThreshold2048(s_hist, shift, cur_prefix, s_warp_tot, s_warp_off,
                              s_prefix_val, s_rem_k, s_bin_cnt);
  }

  const uint32_t thresh = s_prefix_val;
  if (t == 0) s_out_cnt = 0;
  __syncthreads();
  for (int blk = t; blk < num_blocks; blk += 1024) {
    const float sc = block_max(blk);
    if (isfinite(sc) && FloatToOrderedU32(sc) > thresh) {
      const int pos = atomicAdd(&s_out_cnt, 1);
      if (pos < 2048) dst[pos] = blk;
    }
  }
  __syncthreads();
  if (s_out_cnt < 2048) {
    for (int blk = t; blk < num_blocks; blk += 1024) {
      if (s_out_cnt >= 2048) break;
      const float sc = block_max(blk);
      if (isfinite(sc) && FloatToOrderedU32(sc) == thresh) {
        const int pos = atomicAdd(&s_out_cnt, 1);
        if (pos < 2048) dst[pos] = blk;
      }
    }
    __syncthreads();
  }
  const int cnt = min(s_out_cnt, 2048);
  // Deterministic ascending bitonic sort of 2048 block IDs (identical across TP8 + L2-friendly!)
  // Reuse s_hist[2048] as int32_t scratch!
  int32_t *s_blks = reinterpret_cast<int32_t *>(s_hist);
  s_blks[t] = (t < cnt) ? dst[t] : 0x7FFFFFFF;
  s_blks[t + 1024] = (t + 1024 < cnt) ? dst[t + 1024] : 0x7FFFFFFF;
  __syncthreads();
  for (int size = 2; size <= 2048; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const int block = t / stride;
      const int off = t % stride;
      const int idx0 = block * (stride << 1) + off;
      const int idx1 = idx0 + stride;
      const bool asc = ((idx0 & size) == 0);
      const int32_t a = s_blks[idx0];
      const int32_t b = s_blks[idx1];
      if ((asc && a > b) || (!asc && a < b)) {
        s_blks[idx0] = b;
        s_blks[idx1] = a;
      }
      __syncthreads();
    }
  }
  const int32_t v0 = s_blks[t];
  const int32_t v1 = s_blks[t + 1024];
  dst[t] = (v0 == 0x7FFFFFFF) ? -1 : v0;
  dst[t + 1024] = (v1 == 0x7FFFFFFF) ? -1 : v1;
}

// ============================================================================
// 5b. Wave V41-8 CP8 Context-Parallel Long-Context Indexer (8x less compute/HBM!)
//     - All 8 index source layers (L2,8,14,20,24,28,32,36) shard keys across TP8!
//     - Uses existing NVSwitch4 NVLS arena (multimem.st + multimem.red.release.sys)
//       to gather 8x512=4096 keys (and 8x2048=16384 blocks on L20) -> 100% exact!
// ============================================================================
constexpr int kCp8RowStride = 2560;  // [0..511]=top512 keys, [512..2559]=L20 top2048 blocks
constexpr int kCp8MaxSpins = 1 << 25;

__device__ __forceinline__ void Cp8ComputeRange(
    int max_cl, int rank, int &k_lo, int &k_hi, int &chunk_blks) {
  const int total_blks = (max_cl + 7) >> 3;
  chunk_blks = (((total_blks + 7) >> 3) + 3) & ~3;  // multiple of 4 blocks = multiple of 32 keys
  k_lo = rank * chunk_blks * 8;
  k_hi = min(max_cl, (rank + 1) * chunk_blks * 8);
}

__device__ __forceinline__ void Cp8MultimemStoreU64(uint64_t mc_addr, uint64_t val) {
  asm volatile("multimem.st.relaxed.sys.global.u64 [%0], %1;" :: "l"(mc_addr), "l"(val) : "memory");
}

__device__ __forceinline__ void Cp8WaitBarrier(
    const uint32_t *bar_local, size_t bar_idx, uint32_t target, int *status) {
  uint32_t v = 0;
  for (int spin = 0; spin < kCp8MaxSpins; ++spin) {
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(v) : "l"(bar_local + bar_idx) : "memory");
    if (v >= target) return;
    __nanosleep(32);
  }
  if (status) atomicOr(status, 2);
}

template <int Ratio, bool UseCandidates, bool TreeMode = false>
__global__ __launch_bounds__(128, 6) void IndexScoreV41Cp8Kernel(
    const uint8_t *__restrict__ iq_data,          // [kRows, 32, 64]
    const uint8_t *__restrict__ iq_scale,         // [kRows, 32, 4]
    const float *__restrict__ iweights,           // [kRows, 32]
    const uint8_t *__restrict__ ik_data,          // [kBatchSize, max_comp_cap, 64]
    const uint8_t *__restrict__ ik_scale,         // [kBatchSize, max_comp_cap, 4]
    const int32_t *__restrict__ seq_lens,         // [kBatchSize]
    const int32_t *__restrict__ cand_blocks,      // [kRows, 2048] if UseCandidates else nullptr
    const int32_t *__restrict__ tree_depth,       // [kRows] if TreeMode else nullptr
    const uint32_t *__restrict__ tree_mask,       // [kRows] if TreeMode else nullptr
    int rows_per_req,
    int max_comp_cap,
    int local_score_cap,
    int rank,
    float *__restrict__ scores_out,               // [kRows, local_score_cap]
    int32_t *__restrict__ cand_keys_out           // [kRows, 2048] if UseCandidates
) {
  DSV41_PDL_ENTER();
  const int b_idx = blockIdx.y;
  const int k_tile = blockIdx.x;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int seq_len = seq_lens[b_idx];
  const int base_comp = seq_len / Ratio;
  const int max_cl = TreeMode ? (base_comp + rows_per_req) : ((seq_len + rows_per_req) / Ratio);

  int k_lo = 0, k_hi = 0, chunk_blks = 0;
  int local_limit = 0;
  if constexpr (!UseCandidates) {
    Cp8ComputeRange(max_cl, rank, k_lo, k_hi, chunk_blks);
    local_limit = max(0, k_hi - k_lo);
  } else {
    local_limit = (max_cl <= 2048 * 8) ? max(0, min(max_cl, (rank + 1) * 2048) - rank * 2048) : 2048;
  }
  const int local_k = k_tile * 32;
  if (local_k >= local_limit) return;

  constexpr int kIdxPad = 136;
  __shared__ __align__(16) __nv_bfloat16 sq[32][kIdxPad];
  __shared__ __align__(16) __nv_bfloat16 sk[32][kIdxPad];
  __shared__ float sw[32];
  __shared__ float s_scores[32];
  __shared__ int32_t s_key_pos[32];

  const uint8_t *ik_d_base = ik_data + size_t(b_idx) * max_comp_cap * 64;
  const uint8_t *ik_s_base = ik_scale + size_t(b_idx) * max_comp_cap * 4;
  const int blk_row = t >> 2;
  const int blk32 = t & 3;
  const int row_l = lane >> 2;
  const int col_l = (lane & 3) * 2;
  const int k_sub = warp * 8;

  auto score_loaded_qk = [&]() {
    float partial_key[2] = {0.0f, 0.0f};
#pragma unroll
    for (int hg = 0; hg < 2; ++hg) {
      const int h0 = hg * 16;
      float acc[4] = {};
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const int ko = kk * 16;
        const uint32_t *a0p = reinterpret_cast<const uint32_t *>(sq[h0 + row_l] + ko);
        const uint32_t *a8p = reinterpret_cast<const uint32_t *>(sq[h0 + row_l + 8] + ko);
        const uint32_t a0 = a0p[lane & 3], a1 = a8p[lane & 3];
        const uint32_t a2 = a0p[(lane & 3) + 4], a3 = a8p[(lane & 3) + 4];
        const uint32_t *bp = reinterpret_cast<const uint32_t *>(sk[k_sub + row_l] + ko);
        const uint32_t b0 = bp[lane & 3], b1 = bp[(lane & 3) + 4];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
      const float w0 = sw[h0 + row_l];
      const float w8 = sw[h0 + row_l + 8];
      partial_key[0] = fmaf(fmaxf(acc[0], 0.0f), w0, partial_key[0]);
      partial_key[0] = fmaf(fmaxf(acc[2], 0.0f), w8, partial_key[0]);
      partial_key[1] = fmaf(fmaxf(acc[1], 0.0f), w0, partial_key[1]);
      partial_key[1] = fmaf(fmaxf(acc[3], 0.0f), w8, partial_key[1]);
    }
#pragma unroll
    for (int d = 4; d <= 16; d <<= 1) {
      partial_key[0] += __shfl_xor_sync(0xffffffffu, partial_key[0], d);
      partial_key[1] += __shfl_xor_sync(0xffffffffu, partial_key[1], d);
    }
    if (row_l == 0) {
      s_scores[k_sub + col_l] = partial_key[0];
      s_scores[k_sub + col_l + 1] = partial_key[1];
    }
  };

  const bool shared_seq_k = (!UseCandidates) || (max_cl <= 2048 * 8);
  if (shared_seq_k) {
    const int base_k = UseCandidates ? (rank * 2048) : k_lo;
    const int kp = base_k + local_k + blk_row;
    const int kp_hi = UseCandidates ? min(max_cl, (rank + 1) * 2048) : k_hi;
    if (kp < kp_hi) {
      const uint4 p16 = reinterpret_cast<const uint4 *>(ik_d_base + size_t(kp) * 64)[blk32];
      const uint8_t e8 = ik_s_base[size_t(kp) * 4 + blk32];
      Unpack32Mxfp4ToBf16(p16, e8, sk[blk_row] + blk32 * 32);
    } else {
      uint4 *z = reinterpret_cast<uint4 *>(sk[blk_row] + blk32 * 32);
      z[0] = z[1] = z[2] = z[3] = make_uint4(0, 0, 0, 0);
    }

    for (int m = 0; m < rows_per_req; ++m) {
      const int row = b_idx * rows_per_req + m;
      const int cl_m = (seq_len + m + 1) / Ratio;
      if (t < 32) sw[t] = __ldg(iweights + row * 32 + t);
      if (iq_scale == nullptr) {
        const uint4 *qsrc = reinterpret_cast<const uint4 *>(
            reinterpret_cast<const __nv_bfloat16 *>(iq_data) + size_t(row) * 32 * 128);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int idx = t + i * 128;
          reinterpret_cast<uint4 *>(sq[idx >> 4])[idx & 15] = __ldg(qsrc + idx);
        }
      } else {
        const uint4 qp16 = reinterpret_cast<const uint4 *>(iq_data + (size_t(row) * 32 + blk_row) * 64)[blk32];
        const uint8_t qe8 = iq_scale[(size_t(row) * 32 + blk_row) * 4 + blk32];
        Unpack32Mxfp4ToBf16(qp16, qe8, sq[blk_row] + blk32 * 32);
      }
      __syncthreads();

      score_loaded_qk();
      __syncthreads();

      if (t < 32 && local_k + t < local_score_cap) {
        const int real_k = base_k + local_k + t;
        bool valid;
        if constexpr (TreeMode) {
          valid = (real_k < kp_hi) &&
                  TreeCompKeyValid<Ratio>(real_k, seq_len, base_comp, rows_per_req, b_idx,
                                          tree_mask[row], tree_depth);
        } else {
          valid = (real_k < cl_m && real_k < kp_hi);
        }
        scores_out[size_t(row) * local_score_cap + local_k + t] = valid ? s_scores[t] : -INFINITY;
        if constexpr (UseCandidates) {
          if (cand_keys_out)
            cand_keys_out[size_t(row) * 2048 + local_k + t] = valid ? real_k : -1;
        }
      }
      __syncthreads();
    }
  } else {
    for (int m = 0; m < rows_per_req; ++m) {
      const int row = b_idx * rows_per_req + m;
      const int cl_m = TreeMode ? max_cl : ((seq_len + m + 1) / Ratio);
      if (t < 32) {
        sw[t] = __ldg(iweights + row * 32 + t);
        int kp = -1;
        if (cl_m <= 2048 * 8) {
          const int rk = rank * 2048 + local_k + t;
          if constexpr (TreeMode) {
            kp = (rk < max_cl &&
                  TreeCompKeyValid<Ratio>(rk, seq_len, base_comp, rows_per_req, b_idx,
                                          tree_mask[row], tree_depth))
                     ? rk
                     : -1;
          } else {
            kp = (rk < cl_m) ? rk : -1;
          }
        } else {
          const int blk_idx = rank * 256 + ((local_k + t) >> 3);
          const int in_blk = (local_k + t) & 7;
          const int cb = cand_blocks[size_t(row) * 2048 + blk_idx];
          const int rk = cb * 8 + in_blk;
          if constexpr (TreeMode) {
            kp = (cb >= 0 && rk < max_cl &&
                  TreeCompKeyValid<Ratio>(rk, seq_len, base_comp, rows_per_req, b_idx,
                                          tree_mask[row], tree_depth))
                     ? rk
                     : -1;
          } else {
            kp = (cb >= 0 && rk < cl_m) ? rk : -1;
          }
        }
        s_key_pos[t] = kp;
        if (cand_keys_out) cand_keys_out[size_t(row) * 2048 + local_k + t] = kp;
      }
      if (iq_scale == nullptr) {
        const uint4 *qsrc = reinterpret_cast<const uint4 *>(
            reinterpret_cast<const __nv_bfloat16 *>(iq_data) + size_t(row) * 32 * 128);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int idx = t + i * 128;
          reinterpret_cast<uint4 *>(sq[idx >> 4])[idx & 15] = __ldg(qsrc + idx);
        }
      } else {
        const uint4 qp16 = reinterpret_cast<const uint4 *>(iq_data + (size_t(row) * 32 + blk_row) * 64)[blk32];
        const uint8_t qe8 = iq_scale[(size_t(row) * 32 + blk_row) * 4 + blk32];
        Unpack32Mxfp4ToBf16(qp16, qe8, sq[blk_row] + blk32 * 32);
      }
      __syncthreads();

      const int kp = s_key_pos[blk_row];
      if (kp >= 0) {
        const uint4 p16 = reinterpret_cast<const uint4 *>(ik_d_base + size_t(kp) * 64)[blk32];
        const uint8_t e8 = ik_s_base[size_t(kp) * 4 + blk32];
        Unpack32Mxfp4ToBf16(p16, e8, sk[blk_row] + blk32 * 32);
      } else {
        uint4 *z = reinterpret_cast<uint4 *>(sk[blk_row] + blk32 * 32);
        z[0] = z[1] = z[2] = z[3] = make_uint4(0, 0, 0, 0);
      }
      __syncthreads();

      score_loaded_qk();
      __syncthreads();

      if (t < 32) {
        const int kp_out = s_key_pos[t];
        scores_out[size_t(row) * local_score_cap + local_k + t] = (kp_out >= 0) ? s_scores[t] : -INFINITY;
      }
      __syncthreads();
    }
  }
}

template <int Ratio, bool UseCandidates, bool TreeMode = false>
__global__ __launch_bounds__(1024, 1) void SelectLocalTop512PublishCp8Kernel(
    const float *__restrict__ scores,         // [kRows, local_score_cap]
    const int32_t *__restrict__ cand_keys,    // [kRows, 2048] if UseCandidates
    const int32_t *__restrict__ seq_lens,     // [kBatchSize]
    int rows_per_req,
    int local_score_cap,
    int rank,
    uint64_t inbox_mc,
    uint64_t bar_mc,
    const uint32_t *__restrict__ row_counters
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const int b_idx = row / rows_per_req;
  const int local_m = row % rows_per_req;
  const int seq_len = seq_lens[b_idx];
  const int base_comp = seq_len / Ratio;
  const int max_cl = TreeMode ? (base_comp + rows_per_req) : ((seq_len + rows_per_req) / Ratio);
  const int comp_len = TreeMode ? max_cl : ((seq_len + local_m + 1) / Ratio);

  int k_lo = 0, k_hi_max = 0, chunk_blks = 0;
  int local_n = 0;
  if constexpr (!UseCandidates) {
    Cp8ComputeRange(max_cl, rank, k_lo, k_hi_max, chunk_blks);
    const int k_hi_m = min(comp_len, (rank + 1) * chunk_blks * 8);
    local_n = max(0, k_hi_m - k_lo);
  } else {
    local_n = (comp_len <= 2048 * 8) ? max(0, min(comp_len, (rank + 1) * 2048) - rank * 2048) : 2048;
  }

  const uint32_t gen = row_counters[row] + 1u;
  const uint32_t parity = (gen - 1u) & 1u;
  const size_t dst_base =
      (size_t(parity) * 8 * kRows + size_t(rank) * kRows + row) * kCp8RowStride;

  const float *row_s = scores + size_t(row) * local_score_cap;
  const int32_t *row_k = UseCandidates ? (cand_keys + size_t(row) * 2048) : nullptr;

  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_warp_tot[32];
  __shared__ uint32_t s_warp_off[32];
  __shared__ uint32_t s_prefix_val;
  __shared__ int s_rem_k;
  __shared__ uint32_t s_bin_cnt;
  __shared__ int s_gt_cnt;
  __shared__ int s_eq_cnt;
  __shared__ uint64_t s_packed[512];
  __shared__ uint64_t s_ties[512];

  if (local_n <= kIndexTopk) {
    if (t < kIndexTopk) {
      uint64_t pkt = 0ULL;
      if (t < local_n) {
        const float sc = row_s[t];
        const int32_t rk = UseCandidates ? row_k[t] : (k_lo + t);
        if (isfinite(sc) && rk >= 0) {
          pkt = (uint64_t(FloatToOrderedU32(sc)) << 32) | uint32_t(rk);
        }
      }
      Cp8MultimemStoreU64(inbox_mc + (dst_base + t) * 8ull, pkt);
    }
    __syncthreads();
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    if (t == 0) {
      asm volatile("multimem.red.release.sys.global.add.u32 [%0], 1;"
                   :: "l"(bar_mc + (size_t(parity) * kRows + row) * 4ull) : "memory");
    }
    return;
  }

  if (t == 0) {
    s_prefix_val = 0u;
    s_rem_k = kIndexTopk;
    s_bin_cnt = 0xFFFFFFFFu;
  }
  __syncthreads();

  const int n4 = local_n >> 2;
  const bool aligned4 = ((reinterpret_cast<uintptr_t>(row_s) & 15u) == 0u);
  for (int pass = 0; pass < 3; ++pass) {
    if (pass > 0 && s_bin_cnt <= static_cast<uint32_t>(s_rem_k)) break;
    const int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
    const uint32_t bmask = (pass < 2) ? 0x7FFu : 0x3FFu;
    const uint32_t pmask = (pass == 0) ? 0x00000000u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);
    const uint32_t cur_prefix = s_prefix_val;

    s_hist[t] = 0u;
    s_hist[t + 1024] = 0u;
    __syncthreads();

    auto bin_one = [&](float sc) {
      if (isfinite(sc)) {
        const uint32_t u = FloatToOrderedU32(sc);
        if (pass == 0 || (u & pmask) == cur_prefix)
          atomicAdd(&s_hist[(u >> shift) & bmask], 1u);
      }
    };
    if (aligned4) {
      const float4 *row_s4 = reinterpret_cast<const float4 *>(row_s);
      for (int i4 = t; i4 < n4; i4 += 1024) {
        const float4 v = row_s4[i4];
        bin_one(v.x); bin_one(v.y); bin_one(v.z); bin_one(v.w);
      }
      const int rem_i = (n4 << 2) + t;
      if (rem_i < local_n) bin_one(row_s[rem_i]);
    } else {
      for (int i = t; i < local_n; i += 1024) bin_one(row_s[i]);
    }
    __syncthreads();
    ParallelHistThreshold2048(s_hist, shift, cur_prefix, s_warp_tot, s_warp_off,
                              s_prefix_val, s_rem_k, s_bin_cnt);
  }

  const uint32_t thresh = s_prefix_val;
  if (t == 0) { s_gt_cnt = 0; s_eq_cnt = 0; }
  __syncthreads();

  auto collect_one = [&](int idx, float sc) {
    if (isfinite(sc)) {
      const int32_t rk = UseCandidates ? row_k[idx] : (k_lo + idx);
      if (rk >= 0) {
        const uint32_t u = FloatToOrderedU32(sc);
        if (u > thresh) {
          const int pos = atomicAdd(&s_gt_cnt, 1);
          if (pos < kIndexTopk) s_packed[pos] = (uint64_t(u) << 32) | uint32_t(rk);
        } else if (u == thresh) {
          const int pos = atomicAdd(&s_eq_cnt, 1);
          if (pos < kIndexTopk) s_ties[pos] = (uint64_t(u) << 32) | uint32_t(rk);
        }
      }
    }
  };
  if (aligned4) {
    const float4 *row_s4 = reinterpret_cast<const float4 *>(row_s);
    for (int i4 = t; i4 < n4; i4 += 1024) {
      const float4 v = row_s4[i4];
      const int base_i = i4 << 2;
      collect_one(base_i + 0, v.x); collect_one(base_i + 1, v.y);
      collect_one(base_i + 2, v.z); collect_one(base_i + 3, v.w);
    }
    const int rem_i = (n4 << 2) + t;
    if (rem_i < local_n) collect_one(rem_i, row_s[rem_i]);
  } else {
    for (int i = t; i < local_n; i += 1024) collect_one(i, row_s[i]);
  }
  __syncthreads();

  const int gt_cnt = min(s_gt_cnt, kIndexTopk);
  const int eq_cnt = min(s_eq_cnt, kIndexTopk);
  if (t < kIndexTopk) {
    uint64_t pkt = 0ULL;
    if (t < gt_cnt) {
      pkt = s_packed[t];
    } else {
      const int ti = t - gt_cnt;
      if (ti < eq_cnt) pkt = s_ties[ti];
    }
    Cp8MultimemStoreU64(inbox_mc + (dst_base + t) * 8ull, pkt);
  }
  __syncthreads();
  asm volatile("fence.acq_rel.sys;" ::: "memory");
  if (t == 0) {
    asm volatile("multimem.red.release.sys.global.add.u32 [%0], 1;"
                 :: "l"(bar_mc + (size_t(parity) * kRows + row) * 4ull) : "memory");
  }
}

template <int Ratio, bool TreeMode = false>
__global__ __launch_bounds__(1024, 1) void MergeCp8Top512Kernel(
    const uint64_t *__restrict__ inbox_local,
    const uint32_t *__restrict__ bar_local,
    uint32_t *__restrict__ row_counters,
    int *__restrict__ status,
    const int32_t *__restrict__ seq_lens,
    const int32_t *__restrict__ tree_depth,
    const uint32_t *__restrict__ tree_mask,
    int rows_per_req,
    int32_t *__restrict__ topk_out
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const uint32_t gen = row_counters[row] + 1u;
  const uint32_t parity = (gen - 1u) & 1u;
  const uint32_t target = ((gen + 1u) >> 1) * 8u;
  const size_t bar_idx = size_t(parity) * kRows + row;

  if (t == 0) Cp8WaitBarrier(bar_local, bar_idx, target, status);
  __syncthreads();

  const int b_idx = row / rows_per_req;
  const int local_m = row % rows_per_req;
  const int seq_len = seq_lens[b_idx];
  const int base_comp = seq_len / Ratio;
  const int comp_len = TreeMode ? (base_comp + rows_per_req) : ((seq_len + local_m + 1) / Ratio);
  int32_t *dst = topk_out + size_t(row) * kIndexTopk;

  if (comp_len <= kIndexTopk) {
    if constexpr (TreeMode) {
      FillShortTreeTopk<Ratio>(t, seq_len, base_comp, rows_per_req, b_idx, tree_mask[row], tree_depth, dst);
    } else {
      if (t < kIndexTopk) dst[t] = (t < comp_len) ? t : -1;
    }
    if (t == 0) row_counters[row] = gen;
    return;
  }

  // Load 8 ranks x 512 = 4096 packed u64 entries -> EXACTLY 4 registers per thread!
  const size_t plane_base = size_t(parity) * 8 * kRows * kCp8RowStride;
  uint64_t mine[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int linear = j * 1024 + t;  // 0..4095
    const int r = linear >> 9;        // 0..7
    const int off = linear & 511;     // 0..511
    mine[j] = inbox_local[plane_base + (size_t(r) * kRows + row) * kCp8RowStride + off];
  }

  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_warp_tot[32];
  __shared__ uint32_t s_warp_off[32];
  __shared__ uint32_t s_prefix_val;
  __shared__ int s_rem_k;
  __shared__ uint32_t s_bin_cnt;
  __shared__ int s_gt_cnt;
  __shared__ int s_eq_cnt;
  __shared__ int32_t s_selected[512];
  __shared__ int32_t s_ties[512];

  if (t == 0) {
    s_prefix_val = 0u;
    s_rem_k = kIndexTopk;
    s_bin_cnt = 0xFFFFFFFFu;
  }
  __syncthreads();

  for (int pass = 0; pass < 3; ++pass) {
    if (pass > 0 && s_bin_cnt <= static_cast<uint32_t>(s_rem_k)) break;
    const int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
    const uint32_t bmask = (pass < 2) ? 0x7FFu : 0x3FFu;
    const uint32_t pmask = (pass == 0) ? 0x00000000u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);
    const uint32_t cur_prefix = s_prefix_val;

    s_hist[t] = 0u;
    s_hist[t + 1024] = 0u;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint64_t pkt = mine[j];
      if (pkt != 0ULL) {
        const uint32_t u = static_cast<uint32_t>(pkt >> 32);
        if (pass == 0 || (u & pmask) == cur_prefix)
          atomicAdd(&s_hist[(u >> shift) & bmask], 1u);
      }
    }
    __syncthreads();
    ParallelHistThreshold2048(s_hist, shift, cur_prefix, s_warp_tot, s_warp_off,
                              s_prefix_val, s_rem_k, s_bin_cnt);
  }

  const uint32_t thresh = s_prefix_val;
  if (t == 0) { s_gt_cnt = 0; s_eq_cnt = 0; }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint64_t pkt = mine[j];
    if (pkt != 0ULL) {
      const uint32_t u = static_cast<uint32_t>(pkt >> 32);
      const int32_t rk = static_cast<int32_t>(pkt & 0xFFFFFFFFu);
      if (u > thresh) {
        const int pos = atomicAdd(&s_gt_cnt, 1);
        if (pos < kIndexTopk) s_selected[pos] = rk;
      } else if (u == thresh) {
        const int pos = atomicAdd(&s_eq_cnt, 1);
        if (pos < kIndexTopk) s_ties[pos] = rk;
      }
    }
  }
  __syncthreads();

  const int gt_cnt = min(s_gt_cnt, kIndexTopk);
  const int eq_cnt = min(s_eq_cnt, kIndexTopk);
  if (t < kIndexTopk && t >= gt_cnt) {
    const int ti = t - gt_cnt;
    s_selected[t] = (ti < eq_cnt) ? s_ties[ti] : 0x7FFFFFFF;
  }
  __syncthreads();

  for (int size = 2; size <= 512; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      if (t < 256) {
        const int block = t / stride;
        const int off = t % stride;
        const int idx0 = block * (stride << 1) + off;
        const int idx1 = idx0 + stride;
        const bool asc = ((idx0 & size) == 0);
        const int32_t a = s_selected[idx0];
        const int32_t b = s_selected[idx1];
        if ((asc && a > b) || (!asc && a < b)) {
          s_selected[idx0] = b;
          s_selected[idx1] = a;
        }
      }
      __syncthreads();
    }
  }

  if (t < kIndexTopk) {
    const int32_t v = s_selected[t];
    dst[t] = (v == 0x7FFFFFFF) ? -1 : v;
  }
  if (t == 0) row_counters[row] = gen;
}

template <bool TreeMode = false>
__global__ __launch_bounds__(1024, 1) void SelectLocalCand2048PublishCp8Kernel(
    const float *__restrict__ scores,         // [kRows, local_score_cap]
    const int32_t *__restrict__ seq_lens,     // [kBatchSize]
    int rows_per_req,
    int local_score_cap,
    int rank,
    uint64_t inbox_mc,
    uint64_t bar_cand_mc,
    const uint32_t *__restrict__ row_cand_counters
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const int b_idx = row / rows_per_req;
  const int local_m = row % rows_per_req;
  const int seq_len = seq_lens[b_idx];
  const int max_cl = seq_len + rows_per_req;
  const int comp_len = TreeMode ? max_cl : (seq_len + local_m + 1);

  int k_lo = 0, k_hi_max = 0, chunk_blks = 0;
  Cp8ComputeRange(max_cl, rank, k_lo, k_hi_max, chunk_blks);
  const int num_blocks_m = (comp_len + 7) >> 3;
  const int b_lo = rank * chunk_blks;
  const int b_hi = min(num_blocks_m, (rank + 1) * chunk_blks);
  const int local_blks = max(0, b_hi - b_lo);
  const int force_blk_from = TreeMode ? (seq_len >> 3) : ((comp_len - 1) >> 3);
  const int local_cl = max(0, min(comp_len, (rank + 1) * chunk_blks * 8) - k_lo);

  const uint32_t gen = row_cand_counters[row] + 1u;
  const uint32_t parity = (gen - 1u) & 1u;
  const size_t dst_base =
      (size_t(parity) * 8 * kRows + size_t(rank) * kRows + row) * kCp8RowStride + 512;

  const float *row_s = scores + size_t(row) * local_score_cap;
  auto local_block_max = [&](int lb) -> float {
    const int blk = b_lo + lb;
    if (blk >= force_blk_from) return 1e38f;
    const int k0 = lb * 8;
    const int k1 = min(k0 + 8, local_cl);
    float mx = -INFINITY;
    for (int k = k0; k < k1; ++k) mx = fmaxf(mx, row_s[k]);
    return mx;
  };

  if (local_blks <= 2048) {
    for (int i = t; i < 2048; i += 1024) {
      uint64_t pkt = 0ULL;
      if (i < local_blks) {
        const float sc = local_block_max(i);
        if (isfinite(sc)) pkt = (uint64_t(FloatToOrderedU32(sc)) << 32) | uint32_t(b_lo + i);
      }
      Cp8MultimemStoreU64(inbox_mc + (dst_base + i) * 8ull, pkt);
    }
    __syncthreads();
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    if (t == 0) {
      asm volatile("multimem.red.release.sys.global.add.u32 [%0], 1;"
                   :: "l"(bar_cand_mc + (size_t(parity) * kRows + row) * 4ull) : "memory");
    }
    return;
  }

  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_warp_tot[32];
  __shared__ uint32_t s_warp_off[32];
  __shared__ uint32_t s_prefix_val;
  __shared__ int s_rem_k;
  __shared__ uint32_t s_bin_cnt;
  __shared__ int s_gt_cnt;
  __shared__ int s_eq_cnt;
  __shared__ uint64_t s_cand[2048];
  __shared__ uint64_t s_ties[2048];

  // Cache up to 5 block maxes/thread in registers (covers up to 327K context without re-reading scores!)
  float cached_bm[5];
  const bool use_cache = (local_blks <= 5120);
  if (use_cache) {
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      const int lb = j * 1024 + t;
      cached_bm[j] = (lb < local_blks) ? local_block_max(lb) : -INFINITY;
    }
  }

  if (t == 0) {
    s_prefix_val = 0u;
    s_rem_k = 2048;
    s_bin_cnt = 0xFFFFFFFFu;
  }
  __syncthreads();

  for (int pass = 0; pass < 3; ++pass) {
    if (pass > 0 && s_bin_cnt <= static_cast<uint32_t>(s_rem_k)) break;
    const int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
    const uint32_t bmask = (pass < 2) ? 0x7FFu : 0x3FFu;
    const uint32_t pmask = (pass == 0) ? 0x00000000u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);
    const uint32_t cur_prefix = s_prefix_val;
    s_hist[t] = 0u;
    s_hist[t + 1024] = 0u;
    __syncthreads();
    if (use_cache) {
#pragma unroll
      for (int j = 0; j < 5; ++j) {
        const float sc = cached_bm[j];
        if (isfinite(sc)) {
          const uint32_t u = FloatToOrderedU32(sc);
          if (pass == 0 || (u & pmask) == cur_prefix) atomicAdd(&s_hist[(u >> shift) & bmask], 1u);
        }
      }
    } else {
      for (int lb = t; lb < local_blks; lb += 1024) {
        const float sc = local_block_max(lb);
        if (isfinite(sc)) {
          const uint32_t u = FloatToOrderedU32(sc);
          if (pass == 0 || (u & pmask) == cur_prefix) atomicAdd(&s_hist[(u >> shift) & bmask], 1u);
        }
      }
    }
    __syncthreads();
    ParallelHistThreshold2048(s_hist, shift, cur_prefix, s_warp_tot, s_warp_off,
                              s_prefix_val, s_rem_k, s_bin_cnt);
  }

  const uint32_t thresh = s_prefix_val;
  if (t == 0) { s_gt_cnt = 0; s_eq_cnt = 0; }
  __syncthreads();
  auto collect_blk = [&](int lb, float sc) {
    if (isfinite(sc)) {
      const uint32_t u = FloatToOrderedU32(sc);
      if (u > thresh) {
        const int pos = atomicAdd(&s_gt_cnt, 1);
        if (pos < 2048) s_cand[pos] = (uint64_t(u) << 32) | uint32_t(b_lo + lb);
      } else if (u == thresh) {
        const int pos = atomicAdd(&s_eq_cnt, 1);
        if (pos < 2048) s_ties[pos] = (uint64_t(u) << 32) | uint32_t(b_lo + lb);
      }
    }
  };
  if (use_cache) {
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      const int lb = j * 1024 + t;
      if (lb < local_blks) collect_blk(lb, cached_bm[j]);
    }
  } else {
    for (int lb = t; lb < local_blks; lb += 1024) collect_blk(lb, local_block_max(lb));
  }
  __syncthreads();

  const int gt_cnt = min(s_gt_cnt, 2048);
  const int eq_cnt = min(s_eq_cnt, 2048);
  for (int i = t; i < 2048; i += 1024) {
    uint64_t pkt = 0ULL;
    if (i < gt_cnt) pkt = s_cand[i];
    else if (i - gt_cnt < eq_cnt) pkt = s_ties[i - gt_cnt];
    Cp8MultimemStoreU64(inbox_mc + (dst_base + i) * 8ull, pkt);
  }
  __syncthreads();
  asm volatile("fence.acq_rel.sys;" ::: "memory");
  if (t == 0) {
    asm volatile("multimem.red.release.sys.global.add.u32 [%0], 1;"
                 :: "l"(bar_cand_mc + (size_t(parity) * kRows + row) * 4ull) : "memory");
  }
}

template <bool TreeMode = false>
__global__ __launch_bounds__(1024, 1) void MergeCp8Cand2048Kernel(
    const uint64_t *__restrict__ inbox_local,
    const uint32_t *__restrict__ bar_cand_local,
    uint32_t *__restrict__ row_cand_counters,
    int *__restrict__ status,
    const int32_t *__restrict__ seq_lens,
    int rows_per_req,
    int32_t *__restrict__ cand_blocks_out
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const uint32_t gen = row_cand_counters[row] + 1u;
  const uint32_t parity = (gen - 1u) & 1u;
  const uint32_t target = ((gen + 1u) >> 1) * 8u;
  const size_t bar_idx = size_t(parity) * kRows + row;

  if (t == 0) Cp8WaitBarrier(bar_cand_local, bar_idx, target, status);
  __syncthreads();

  const int b_idx = row / rows_per_req;
  const int local_m = row % rows_per_req;
  const int seq_len = seq_lens[b_idx];
  const int comp_len = TreeMode ? (seq_len + rows_per_req) : (seq_len + local_m + 1);
  const int num_blocks = (comp_len + 7) >> 3;
  int32_t *dst = cand_blocks_out + size_t(row) * 2048;

  if (num_blocks <= 2048) {
    dst[t] = (t < num_blocks) ? t : -1;
    dst[t + 1024] = (t + 1024 < num_blocks) ? (t + 1024) : -1;
    if (t == 0) row_cand_counters[row] = gen;
    return;
  }

  const size_t plane_base = size_t(parity) * 8 * kRows * kCp8RowStride;
  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_warp_tot[32];
  __shared__ uint32_t s_warp_off[32];
  __shared__ uint32_t s_prefix_val;
  __shared__ int s_rem_k;
  __shared__ uint32_t s_bin_cnt;
  __shared__ int s_gt_cnt;
  __shared__ int s_eq_cnt;
  __shared__ int32_t s_ties[2048];

  if (t == 0) {
    s_prefix_val = 0u;
    s_rem_k = 2048;
    s_bin_cnt = 0xFFFFFFFFu;
  }
  __syncthreads();

  for (int pass = 0; pass < 3; ++pass) {
    if (pass > 0 && s_bin_cnt <= static_cast<uint32_t>(s_rem_k)) break;
    const int shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
    const uint32_t bmask = (pass < 2) ? 0x7FFu : 0x3FFu;
    const uint32_t pmask = (pass == 0) ? 0x00000000u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);
    const uint32_t cur_prefix = s_prefix_val;
    s_hist[t] = 0u;
    s_hist[t + 1024] = 0u;
    __syncthreads();
    for (int r = 0; r < 8; ++r) {
      const uint64_t *rptr = inbox_local + plane_base + (size_t(r) * kRows + row) * kCp8RowStride + 512;
      const uint64_t p0 = rptr[t];
      const uint64_t p1 = rptr[t + 1024];
      if (p0 != 0ULL) {
        const uint32_t u = static_cast<uint32_t>(p0 >> 32);
        if (pass == 0 || (u & pmask) == cur_prefix) atomicAdd(&s_hist[(u >> shift) & bmask], 1u);
      }
      if (p1 != 0ULL) {
        const uint32_t u = static_cast<uint32_t>(p1 >> 32);
        if (pass == 0 || (u & pmask) == cur_prefix) atomicAdd(&s_hist[(u >> shift) & bmask], 1u);
      }
    }
    __syncthreads();
    ParallelHistThreshold2048(s_hist, shift, cur_prefix, s_warp_tot, s_warp_off,
                              s_prefix_val, s_rem_k, s_bin_cnt);
  }

  const uint32_t thresh = s_prefix_val;
  if (t == 0) { s_gt_cnt = 0; s_eq_cnt = 0; }
  __syncthreads();
  for (int r = 0; r < 8; ++r) {
    const uint64_t *rptr = inbox_local + plane_base + (size_t(r) * kRows + row) * kCp8RowStride + 512;
    for (int j = 0; j < 2; ++j) {
      const uint64_t pkt = rptr[t + j * 1024];
      if (pkt != 0ULL) {
        const uint32_t u = static_cast<uint32_t>(pkt >> 32);
        const int32_t blk = static_cast<int32_t>(pkt & 0xFFFFFFFFu);
        if (u > thresh) {
          const int pos = atomicAdd(&s_gt_cnt, 1);
          if (pos < 2048) dst[pos] = blk;
        } else if (u == thresh) {
          const int pos = atomicAdd(&s_eq_cnt, 1);
          if (pos < 2048) s_ties[pos] = blk;
        }
      }
    }
  }
  __syncthreads();

  const int gt_cnt = min(s_gt_cnt, 2048);
  const int eq_cnt = min(s_eq_cnt, 2048);
  // Deterministic ascending bitonic sort of 2048 block IDs (identical across all 8 TP ranks!)
  // Reuse s_hist[2048] as int32_t scratch!
  int32_t *s_blks = reinterpret_cast<int32_t *>(s_hist);
  for (int i = t; i < 2048; i += 1024) {
    if (i < gt_cnt) {
      s_blks[i] = dst[i];
    } else {
      const int ti = i - gt_cnt;
      s_blks[i] = (ti < eq_cnt) ? s_ties[ti] : 0x7FFFFFFF;
    }
  }
  __syncthreads();
  for (int size = 2; size <= 2048; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const int block = t / stride;
      const int off = t % stride;
      const int idx0 = block * (stride << 1) + off;
      const int idx1 = idx0 + stride;
      const bool asc = ((idx0 & size) == 0);
      const int32_t a = s_blks[idx0];
      const int32_t b = s_blks[idx1];
      if ((asc && a > b) || (!asc && a < b)) {
        s_blks[idx0] = b;
        s_blks[idx1] = a;
      }
      __syncthreads();
    }
  }
  const int32_t v0 = s_blks[t];
  const int32_t v1 = s_blks[t + 1024];
  dst[t] = (v0 == 0x7FFFFFFF) ? -1 : v0;
  dst[t + 1024] = (v1 == 0x7FFFFFFF) ? -1 : v1;
  if (t == 0) row_cand_counters[row] = gen;
}

// ============================================================================
// 6. Zero-Bank-Conflict Split-32 Mixed-KV Sparse Attention Core!
//    - 32 keys/split: 20 splits (4 window + 16 compressed) -> 120 CTAs at BS=1 M=6!
//    - 520-BF16 padded SMEM stride eliminates ALL 32-way bank conflicts on QK^T & PV!
//    - Vectorized uint2 (16 FP4 nibbles) -> 2x uint4 (16 BF16) NVFP4 unpack!
//    - Only 42.5 KB SMEM -> __launch_bounds__(256, 2) fits up to 5 CTAs/SM on H200!
// ============================================================================
constexpr int kAttnPadDim = 520;  // 512 + 8 BF16 (16B aligned, 1040B stride -> 0 bank conflicts!)
constexpr int kAttnSplit32Smem = (8 * kAttnPadDim + 32 * kAttnPadDim + 8 * 32) * 2;  // 42,112 B

template <bool HasCompressed, bool IsDraft, bool TreeMode = false>
__global__ __launch_bounds__(256, 2) void SparseAttnSplit32Kernel(
    const __nv_bfloat16 *__restrict__ q,          // [kRows, 8, 512]
    const __nv_bfloat16 *__restrict__ ring_kv,    // [kBatchSize, 144, 512]
    const __nv_bfloat16 *__restrict__ draft_kv,   // [kRows, 512] if IsDraft else nullptr
    const uint8_t *__restrict__ ckv_data,         // [kBatchSize, max_comp_cap, 256] if HasCompressed
    const uint8_t *__restrict__ ckv_scale,        // [kBatchSize, max_comp_cap, 32]  if HasCompressed
    const int32_t *__restrict__ topk_idxs,        // [kRows, 512] if HasCompressed
    const int32_t *__restrict__ seq_lens,         // [kBatchSize]
    const int32_t *__restrict__ tree_depth,       // [kRows] if TreeMode else nullptr
    const int32_t *__restrict__ tree_anc,         // [kRows, 8] if TreeMode else nullptr
    int rows_per_req,
    int max_comp_cap,
    float softmax_scale,
    float *__restrict__ o_parts,                  // [kRows, n_splits, 8, 512]
    float *__restrict__ m_parts,                  // [kRows, n_splits, 8]
    float *__restrict__ l_parts                   // [kRows, n_splits, 8]
) {
  DSV41_PDL_ENTER();
  const int split = blockIdx.x;  // 0..3 window, 4..19 compressed (or split 4 = draft self-block)
  const int row = blockIdx.y;
  const int t = threadIdx.x;
  const int warp = t >> 5;       // 0..7
  const int lane = t & 31;
  const int b_idx = row / rows_per_req;
  const int local_m = row % rows_per_req;
  const int seq_len = seq_lens[b_idx];
  const int depth = TreeMode ? tree_depth[row] : local_m;
  const int abs_pos = seq_len + depth;
  const int n_splits = gridDim.x;

  extern __shared__ uint8_t smem_raw[];
  __nv_bfloat16 *sq = reinterpret_cast<__nv_bfloat16 *>(smem_raw);                             // [8 * 520]
  __nv_bfloat16 *skv = sq + 8 * kAttnPadDim;                                                   // [32 * 520]
  __nv_bfloat16 *sp_bf16 = skv + 32 * kAttnPadDim;                                             // [8 * 32]
  __shared__ int32_t s_valid[32];
  __shared__ int s_any;

  // Step 1: Resolve 32 key slots & check if any valid!
  if (t == 0) s_any = 0;
  if (t < 32) {
    int slot = -1;
    if constexpr (IsDraft) {
      const int win_len = min(kWindow, seq_len);
      if (split < 4) {
        const int idx = split * 32 + t;
        if (idx < win_len) slot = (seq_len - win_len + idx) % kSpecWindowSlots;
      } else {
        slot = (t < rows_per_req) ? (1000000 + b_idx * rows_per_req + t) : -1;
      }
    } else if (split < 4) {
      const int win_start = max(0, abs_pos - kWindow + 1);
      const int win_len = abs_pos - win_start + 1;
      const int idx = split * 32 + t;
      if (idx < win_len) {
        const int k_pos = win_start + idx;
        if constexpr (TreeMode) {
          if (k_pos >= seq_len) {
            const int anc_u = tree_anc[row * 8 + (k_pos - seq_len)];
            slot = (seq_len + anc_u) % kSpecWindowSlots;
          } else {
            slot = k_pos % kSpecWindowSlots;
          }
        } else {
          slot = k_pos % kSpecWindowSlots;
        }
      }
    } else if constexpr (HasCompressed) {
      slot = topk_idxs[size_t(row) * kIndexTopk + (split - 4) * 32 + t];
    }
    s_valid[t] = slot;
  }
  __syncthreads();
  if (t < 32 && s_valid[t] >= 0) atomicOr(&s_any, 1);
  __syncthreads();

  if (s_any == 0) {
    if (t < 8) {
      m_parts[(size_t(row) * n_splits + split) * 8 + t] = -1e30f;
      l_parts[(size_t(row) * n_splits + split) * 8 + t] = 0.0f;
    }
    DSV41_PDL_TRIGGER();
    return;
  }

  // Step 2: Load Q[8, 512] into padded sq[8, 520] (512 uint4 -> 2 uint4/thread!)
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int idx = t + i * 256;
    const int h = idx >> 6;
    const int v = idx & 63;
    reinterpret_cast<uint4 *>(sq + h * kAttnPadDim)[v] =
        reinterpret_cast<const uint4 *>(q + (size_t(row) * 8 + h) * kHeadDim)[v];
  }

  // Step 3: Load/Unpack 32 KV rows into padded skv[32, 520]!
  if (split < 4 || IsDraft) {
    const __nv_bfloat16 *ring_b = ring_kv + size_t(b_idx) * kSpecWindowSlots * kHeadDim;
    // 32 rows x 64 uint4 = 2048 uint4 -> 8 uint4/thread!
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int idx = t + i * 256;
      const int ki = idx >> 6;
      const int v = idx & 63;
      const int slot = s_valid[ki];
      uint4 *dst = reinterpret_cast<uint4 *>(skv + ki * kAttnPadDim) + v;
      if (slot >= 1000000) {
        *dst = __ldg(reinterpret_cast<const uint4 *>(draft_kv + size_t(slot - 1000000) * kHeadDim) + v);
      } else if (slot >= 0) {
        *dst = __ldg(reinterpret_cast<const uint4 *>(ring_b + size_t(slot) * kHeadDim) + v);
      } else {
        *dst = make_uint4(0, 0, 0, 0);
      }
    }
  } else if constexpr (HasCompressed) {
    // Vectorized NVFP4 unpack: 32 rows x 32 blocks of 16 dims = 1024 blocks -> 4 blocks/thread!
    // Branchless prmt.b32 unpack (ZERO constant-cache LDC replays!)
    const uint2 *cd_u2 = reinterpret_cast<const uint2 *>(ckv_data + size_t(b_idx) * max_comp_cap * 256);
    const uint8_t *cs_base = ckv_scale + size_t(b_idx) * max_comp_cap * 32;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = t + i * 256;  // 0..1023
      const int ki = idx >> 5;      // 0..31
      const int blk16 = idx & 31;   // 0..31
      const int slot = s_valid[ki];
      uint4 *dst = reinterpret_cast<uint4 *>(skv + ki * kAttnPadDim + blk16 * 16);
      if (slot >= 0) {
        const uint2 p8 = __ldg(cd_u2 + size_t(slot) * 32 + blk16);
        const float sc = E4M3ToFloat(__ldg(cs_base + size_t(slot) * 32 + blk16));
        __nv_bfloat162 out_lo[4], out_hi[4];
        FastUnpack4Fp4ToBf16x2(p8.x & 0xFFFFu, sc, out_lo[0], out_lo[1]);
        FastUnpack4Fp4ToBf16x2(p8.x >> 16,     sc, out_lo[2], out_lo[3]);
        FastUnpack4Fp4ToBf16x2(p8.y & 0xFFFFu, sc, out_hi[0], out_hi[1]);
        FastUnpack4Fp4ToBf16x2(p8.y >> 16,     sc, out_hi[2], out_hi[3]);
        uint4 v0, v1;
        memcpy(&v0, out_lo, 16);
        memcpy(&v1, out_hi, 16);
        dst[0] = v0;
        dst[1] = v1;
      } else {
        dst[0] = make_uint4(0, 0, 0, 0);
        dst[1] = make_uint4(0, 0, 0, 0);
      }
    }
  }
  __syncthreads();

  // Step 4: QK^T using mma.sync.m16n8k16 across all 8 warps!
  // 2 key tiles of 16 (k_tile = warp&1) x 4 K-quarters of 128 dims (k_qtr = warp>>1) = 8 warps!
  const int k_tile = warp & 1;      // 0..1 -> keys [k_tile*16 .. k_tile*16+15]
  const int k_qtr = warp >> 1;      // 0..3 -> dims [k_qtr*128 .. k_qtr*128+127]
  const int row_l = lane >> 2;      // 0..7
  const int col_l = (lane & 3) * 2; // 0,2,4,6 -> head indices 0..7

  float qk_acc[4] = {};
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {  // 8 * 16 = 128 dims per quarter!
    const int ko = k_qtr * 128 + kk * 16;
    const uint32_t *a0p = reinterpret_cast<const uint32_t *>(skv + (k_tile * 16 + row_l) * kAttnPadDim + ko);
    const uint32_t *a8p = reinterpret_cast<const uint32_t *>(skv + (k_tile * 16 + row_l + 8) * kAttnPadDim + ko);
    const uint32_t a0 = a0p[lane & 3], a1 = a8p[lane & 3];
    const uint32_t a2 = a0p[(lane & 3) + 4], a3 = a8p[(lane & 3) + 4];
    const uint32_t *bp = reinterpret_cast<const uint32_t *>(sq + row_l * kAttnPadDim + ko);
    const uint32_t b0 = bp[lane & 3], b1 = bp[(lane & 3) + 4];
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(qk_acc[0]), "+f"(qk_acc[1]), "+f"(qk_acc[2]), "+f"(qk_acc[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }

  __shared__ float s_qk_qtr[4][8][32];
  s_qk_qtr[k_qtr][col_l][k_tile * 16 + row_l]         = qk_acc[0];
  s_qk_qtr[k_qtr][col_l + 1][k_tile * 16 + row_l]     = qk_acc[1];
  s_qk_qtr[k_qtr][col_l][k_tile * 16 + row_l + 8]     = qk_acc[2];
  s_qk_qtr[k_qtr][col_l + 1][k_tile * 16 + row_l + 8] = qk_acc[3];
  __syncthreads();

  // Step 5: Softmax over 32 keys per head (8 warps = 1 warp per head, 1 lane = 1 key!)
  {
    const int h = warp;
    const float raw = s_qk_qtr[0][h][lane] + s_qk_qtr[1][h][lane] +
                      s_qk_qtr[2][h][lane] + s_qk_qtr[3][h][lane];
    const float sc = (s_valid[lane] >= 0) ? (raw * softmax_scale) : -INFINITY;
    float mx = WarpMax(sc);
    if (!isfinite(mx)) mx = -1e30f;
    const float p = (s_valid[lane] >= 0) ? expf(sc - mx) : 0.0f;
    const float lsum = WarpSum(p);
    sp_bf16[h * 32 + lane] = __float2bfloat16_rn(p);
    if (lane == 0) {
      m_parts[(size_t(row) * n_splits + split) * 8 + h] = mx;
      l_parts[(size_t(row) * n_splits + split) * 8 + h] = lsum;
    }
  }
  __syncthreads();

  // Step 6: PV = V^T[512, 32] @ P^T[32, 8] -> Contiguous o_parts[row, head, split, 512]!
  const int d_warp = warp * 64;
  const size_t row_base = size_t(row) * 8 * n_splits;
  float *o_h0 = o_parts + (row_base + size_t(col_l) * n_splits + split) * kHeadDim;
  float *o_h1 = o_parts + (row_base + size_t(col_l + 1) * n_splits + split) * kHeadDim;
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const int d0 = d_warp + dt * 16;
    float pv_acc[4] = {};
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {  // 2 * 16 = 32 keys!
      const int ko = kk * 16;
      uint32_t a0, a1, a2, a3;
      if constexpr (kRows >= 12) {
        // Wave 11: Hopper hardware ldmatrix.x4.trans (-104.6 us at BS=4, 100% bit-exact!)
        const int mat_id = lane >> 3;
        const int k_ld = ko + ((mat_id >> 1) << 3) + (lane & 7);
        const int d_ld = d0 + ((mat_id & 1) << 3);
        const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(skv + k_ld * kAttnPadDim + d_ld));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_addr));
      } else {
        const int k_even = ko + (lane & 3) * 2;
        const int k_even8 = k_even + 8;
        auto pack2 = [&](int r_d, int k_i) -> uint32_t {
          __nv_bfloat162 p = make_bfloat162(skv[k_i * kAttnPadDim + r_d],
                                            skv[(k_i + 1) * kAttnPadDim + r_d]);
          uint32_t u;
          memcpy(&u, &p, sizeof(u));
          return u;
        };
        a0 = pack2(d0 + row_l, k_even);
        a1 = pack2(d0 + row_l + 8, k_even);
        a2 = pack2(d0 + row_l, k_even8);
        a3 = pack2(d0 + row_l + 8, k_even8);
      }
      const uint32_t *bp = reinterpret_cast<const uint32_t *>(sp_bf16 + row_l * 32 + ko);
      const uint32_t b0 = bp[lane & 3];
      const uint32_t b1 = bp[(lane & 3) + 4];
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(pv_acc[0]), "+f"(pv_acc[1]), "+f"(pv_acc[2]), "+f"(pv_acc[3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
    o_h0[d0 + row_l]     = pv_acc[0];
    o_h1[d0 + row_l]     = pv_acc[1];
    o_h0[d0 + row_l + 8] = pv_acc[2];
    o_h1[d0 + row_l + 8] = pv_acc[3];
  }
  DSV41_PDL_TRIGGER();
}

// ============================================================================
// 7. Fused CombineLSE + attn_sink + inv_RoPE(64) + per-32 UE8M0 FP8 Quant!
//    Wave 11: 4 CTAs per (row, head) -> 192 CTAs at BS=1 (saturates all 132 H200 SMs!),
//    templated NSplits + 4-way register prefetch with exact in-order fmaf!
// ============================================================================
template <int NSplits>
__global__ __launch_bounds__(128, 4) void CombineAttnInvRopeQuantKernel(
    const float *__restrict__ o_parts,            // [kRows, 8, NSplits, 512] CONTIGUOUS per head!
    const float *__restrict__ m_parts,            // [kRows, NSplits, 8]
    const float *__restrict__ l_parts,            // [kRows, NSplits, 8]
    const float *__restrict__ attn_sink,          // [8]
    const float2 *__restrict__ rope_cos_sin,      // [kRows, 32]
    uint8_t *__restrict__ oq_out,                 // [kRows, 4096] FP8 E4M3
    uint8_t *__restrict__ os_out                  // [kRows, 128]  E8M0
) {
  DSV41_PDL_WAIT();
  const int row = blockIdx.x;
  const int h = blockIdx.y;
  const int sub = blockIdx.z;   // 0..3 (4 warps = 128 cols per CTA!)
  const int t = threadIdx.x;    // 0..127 (1 col per thread exact!)
  const int warp = t >> 5;
  const int lane = t & 31;

  __shared__ float s_w[32];
  __shared__ float s_inv_l;

  if (warp == 0) {
    float m = -1e30f;
    float l = 0.0f;
    if (lane < NSplits) {
      l = __ldg(l_parts + (size_t(row) * NSplits + lane) * 8 + h);
      if (l > 0.0f) m = __ldg(m_parts + (size_t(row) * NSplits + lane) * 8 + h);
    }
    const float mx = WarpMax(m);
    const float w = (lane < NSplits && l > 0.0f) ? expf(m - mx) : 0.0f;
    if (lane < NSplits) s_w[lane] = w;
    const float lsum = WarpSum(l * w);
    if (lane == 0) {
      const float ltot = lsum + expf(__ldg(attn_sink + h) - mx);
      s_inv_l = (ltot > 0.0f) ? (1.0f / ltot) : 0.0f;
    }
  }
  __syncthreads();

  const float inv_l = s_inv_l;
  const int blk32 = sub * 4 + warp;  // 0..15
  const int col = blk32 * 32 + lane; // 0..511
  const float *oh_ptr = o_parts + (size_t(row) * 8 + h) * NSplits * kHeadDim + col;

  float acc = 0.0f;
  if constexpr (NSplits == 20) {
#pragma unroll
    for (int sp = 0; sp < 20; sp += 4) {
      const float w0 = s_w[sp + 0], w1 = s_w[sp + 1], w2 = s_w[sp + 2], w3 = s_w[sp + 3];
      const float v0 = (w0 > 0.0f) ? __ldg(oh_ptr + size_t(sp + 0) * kHeadDim) : 0.0f;
      const float v1 = (w1 > 0.0f) ? __ldg(oh_ptr + size_t(sp + 1) * kHeadDim) : 0.0f;
      const float v2 = (w2 > 0.0f) ? __ldg(oh_ptr + size_t(sp + 2) * kHeadDim) : 0.0f;
      const float v3 = (w3 > 0.0f) ? __ldg(oh_ptr + size_t(sp + 3) * kHeadDim) : 0.0f;
      if (w0 > 0.0f) acc = fmaf(v0, w0, acc);
      if (w1 > 0.0f) acc = fmaf(v1, w1, acc);
      if (w2 > 0.0f) acc = fmaf(v2, w2, acc);
      if (w3 > 0.0f) acc = fmaf(v3, w3, acc);
    }
  } else {
#pragma unroll
    for (int sp = 0; sp < NSplits; ++sp) {
      const float w = s_w[sp];
      if (w > 0.0f) acc = fmaf(__ldg(oh_ptr + size_t(sp) * kHeadDim), w, acc);
    }
  }
  float v = __bfloat162float(__float2bfloat16_rn(acc * inv_l));
  if (blk32 >= 14) {
    const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
    const int rope_pair = ((blk32 - 14) * 32 + lane) >> 1;
    const float2 cs = rope_cos_sin[row * 32 + rope_pair];
    const float rot = (lane & 1) ? (-partner * cs.y + v * cs.x)
                                 : (v * cs.x + partner * cs.y);
    v = __bfloat162float(__float2bfloat16_rn(rot));
  }
  uint8_t e = 0;
  const uint8_t qv = WarpQuantize32Fp8(v, e);
  DSV41_PDL_TRIGGER();
  oq_out[(size_t(row) * 8 + h) * kHeadDim + col] = qv;
  if (lane == 0) os_out[(size_t(row) * 8 + h) * 16 + blk32] = e;
}

}  // namespace nexrt::dsv41_flash

using namespace nexrt::dsv41_flash;

extern "C" int ConfigureAttentionV41() {
  auto rc = cudaFuncSetAttribute(SparseAttnSplit32Kernel<true, false, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSplit32Smem);
  if (rc != cudaSuccess) return rc;
  rc = cudaFuncSetAttribute(SparseAttnSplit32Kernel<false, false, false>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSplit32Smem);
  if (rc != cudaSuccess) return rc;
  rc = cudaFuncSetAttribute(SparseAttnSplit32Kernel<true, false, true>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSplit32Smem);
  if (rc != cudaSuccess) return rc;
  rc = cudaFuncSetAttribute(SparseAttnSplit32Kernel<false, false, true>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSplit32Smem);
  if (rc != cudaSuccess) return rc;
  return cudaFuncSetAttribute(SparseAttnSplit32Kernel<false, true, false>,
                              cudaFuncAttributeMaxDynamicSharedMemorySize, kAttnSplit32Smem);
}

extern "C" int QNormQuant1280(const void *x, const void *weight, void *out_q, void *out_s,
                              cudaStream_t stream) {
  return DSV41_LAUNCH_PDL((QNormQuant1280Kernel<0>), dim3(kRows), dim3(256), 0, stream,
                          x, static_cast<const __nv_bfloat16 *>(weight),
                          static_cast<uint8_t *>(out_q), static_cast<uint8_t *>(out_s));
}

extern "C" int QNormQuant1280FromSplits5(const float *parts, const void *weight, void *out_q, void *out_s,
                                         cudaStream_t stream) {
  return DSV41_LAUNCH_PDL((QNormQuant1280Kernel<5>), dim3(kRows), dim3(256), 0, stream,
                          parts, static_cast<const __nv_bfloat16 *>(weight),
                          static_cast<uint8_t *>(out_q), static_cast<uint8_t *>(out_s));
}

extern "C" int WindowKVFinish(const void *wkv_out, const void *kv_norm, const void *rope_cos_sin,
                              const int32_t *seq_lens, int rows_per_req, int linear_write,
                              void *ring_cache, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL((WindowKVFinishKernel<0>), dim3(kRows), dim3(256), 0, stream,
                          wkv_out, static_cast<const __nv_bfloat16 *>(kv_norm),
                          static_cast<const float2 *>(rope_cos_sin),
                          seq_lens, rows_per_req, linear_write,
                          static_cast<__nv_bfloat16 *>(ring_cache));
}

extern "C" int WindowKVFinishFromSplits5(const float *parts, const void *kv_norm, const void *rope_cos_sin,
                                         const int32_t *seq_lens, int rows_per_req, int linear_write,
                                         void *ring_cache, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL((WindowKVFinishKernel<5>), dim3(kRows), dim3(256), 0, stream,
                          parts, static_cast<const __nv_bfloat16 *>(kv_norm),
                          static_cast<const float2 *>(rope_cos_sin),
                          seq_lens, rows_per_req, linear_write,
                          static_cast<__nv_bfloat16 *>(ring_cache));
}

extern "C" int FrontPostNormKVFromSplits5(
    const float *wqa_parts, const void *q_norm, void *qr_q, void *qr_s,
    const float *wkv_parts, const void *kv_norm, const void *rope_cos_sin,
    const int32_t *seq_lens, int rows_per_req, int linear_write,
    void *ring_cache, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL((FrontPostNormKVFromSplitsKernel<10>), dim3(kRows, 2), dim3(640), 0, stream,
                          wqa_parts, static_cast<const __nv_bfloat16 *>(q_norm),
                          static_cast<uint8_t *>(qr_q), static_cast<uint8_t *>(qr_s),
                          wkv_parts, static_cast<const __nv_bfloat16 *>(kv_norm),
                          static_cast<const float2 *>(rope_cos_sin),
                          seq_lens, rows_per_req, linear_write,
                          static_cast<__nv_bfloat16 *>(ring_cache));
}

template <bool TreeMode>
static int LaunchCompressFinish(const float *wkv_f32, const float *wgate_f32,
                                const float *pending_kv, const float *pending_sc,
                                const void *norm_w, const void *comp_freqs,
                                const int32_t *seq_lens,
                                const int32_t *tree_parents, const int32_t *tree_depth,
                                int ratio, int rows_per_req, int max_comp_cap,
                                void *latent_out, int32_t *emit_slot_out,
                                void *ckv_data, void *ckv_scale, cudaStream_t stream) {
  if (ratio == 2)
    return DSV41_LAUNCH_PDL((CompressFinishKernel<2, TreeMode>), dim3(kRows), dim3(256), 0, stream,
                            wkv_f32, wgate_f32, pending_kv, pending_sc,
                            static_cast<const __nv_bfloat16 *>(norm_w),
                            static_cast<const float2 *>(comp_freqs),
                            seq_lens, tree_parents, tree_depth, rows_per_req, max_comp_cap,
                            static_cast<__nv_bfloat16 *>(latent_out), emit_slot_out,
                            static_cast<uint8_t *>(ckv_data), static_cast<uint8_t *>(ckv_scale));
  if (ratio == 1)
    return DSV41_LAUNCH_PDL((CompressFinishKernel<1, TreeMode>), dim3(kRows), dim3(256), 0, stream,
                            wkv_f32, nullptr, nullptr, nullptr,
                            static_cast<const __nv_bfloat16 *>(norm_w),
                            static_cast<const float2 *>(comp_freqs),
                            seq_lens, tree_parents, tree_depth, rows_per_req, max_comp_cap,
                            static_cast<__nv_bfloat16 *>(latent_out), emit_slot_out,
                            static_cast<uint8_t *>(ckv_data), static_cast<uint8_t *>(ckv_scale));
  return cudaErrorInvalidValue;
}

extern "C" int CompressFinish(const float *wkv_f32, const float *wgate_f32,
                              const float *pending_kv, const float *pending_sc,
                              const void *norm_w, const void *comp_freqs,
                              const int32_t *seq_lens, int ratio, int rows_per_req, int max_comp_cap,
                              void *latent_out, int32_t *emit_slot_out,
                              void *ckv_data, void *ckv_scale, cudaStream_t stream) {
  return LaunchCompressFinish<false>(wkv_f32, wgate_f32, pending_kv, pending_sc, norm_w, comp_freqs,
                                     seq_lens, nullptr, nullptr, ratio, rows_per_req, max_comp_cap,
                                     latent_out, emit_slot_out, ckv_data, ckv_scale, stream);
}

extern "C" int CompressFinishTree(const float *wkv_f32, const float *wgate_f32,
                                  const float *pending_kv, const float *pending_sc,
                                  const void *norm_w, const void *comp_freqs,
                                  const int32_t *seq_lens,
                                  const int32_t *tree_parents, const int32_t *tree_depth,
                                  int ratio, int rows_per_req, int max_comp_cap,
                                  void *latent_out, int32_t *emit_slot_out,
                                  void *ckv_data, void *ckv_scale, cudaStream_t stream) {
  return LaunchCompressFinish<true>(wkv_f32, wgate_f32, pending_kv, pending_sc, norm_w, comp_freqs,
                                    seq_lens, tree_parents, tree_depth, ratio, rows_per_req, max_comp_cap,
                                    latent_out, emit_slot_out, ckv_data, ckv_scale, stream);
}

template <bool TreeMode>
static int LaunchIndexKFinish(const void *wk_out, const void *k_norm_w, const void *comp_freqs,
                              const int32_t *emit_slots, const int32_t *seq_lens, const int32_t *tree_depth,
                              int ratio, int rows_per_req, int max_comp_cap,
                              void *ik_data, void *ik_scale, cudaStream_t stream) {
  if (ratio == 2)
    return DSV41_LAUNCH_PDL((IndexKFinishKernel<2, TreeMode>), dim3(kRows), dim3(128), 0, stream,
                            static_cast<const __nv_bfloat16 *>(wk_out),
                            static_cast<const __nv_bfloat16 *>(k_norm_w),
                            static_cast<const float2 *>(comp_freqs),
                            emit_slots, seq_lens, tree_depth, rows_per_req, max_comp_cap,
                            static_cast<uint8_t *>(ik_data), static_cast<uint8_t *>(ik_scale));
  if (ratio == 1)
    return DSV41_LAUNCH_PDL((IndexKFinishKernel<1, TreeMode>), dim3(kRows), dim3(128), 0, stream,
                            static_cast<const __nv_bfloat16 *>(wk_out),
                            static_cast<const __nv_bfloat16 *>(k_norm_w),
                            static_cast<const float2 *>(comp_freqs),
                            emit_slots, seq_lens, tree_depth, rows_per_req, max_comp_cap,
                            static_cast<uint8_t *>(ik_data), static_cast<uint8_t *>(ik_scale));
  return cudaErrorInvalidValue;
}

extern "C" int IndexKFinish(const void *wk_out, const void *k_norm_w, const void *comp_freqs,
                            const int32_t *emit_slots, int ratio, int rows_per_req, int max_comp_cap,
                            void *ik_data, void *ik_scale, cudaStream_t stream) {
  return LaunchIndexKFinish<false>(wk_out, k_norm_w, comp_freqs, emit_slots, nullptr, nullptr,
                                   ratio, rows_per_req, max_comp_cap, ik_data, ik_scale, stream);
}

extern "C" int IndexKFinishTree(const void *wk_out, const void *k_norm_w, const void *comp_freqs,
                                const int32_t *emit_slots, const int32_t *seq_lens, const int32_t *tree_depth,
                                int ratio, int rows_per_req, int max_comp_cap,
                                void *ik_data, void *ik_scale, cudaStream_t stream) {
  return LaunchIndexKFinish<true>(wk_out, k_norm_w, comp_freqs, emit_slots, seq_lens, tree_depth,
                                  ratio, rows_per_req, max_comp_cap, ik_data, ik_scale, stream);
}

extern "C" int IndexQPrepare(const void *wqb_out, const float *wproj_out, const void *rope_cos_sin,
                             void *iq_data, void *iq_scale, float *iweights, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(IndexQPrepareKernel, dim3(kRows, kIndexHeads), dim3(128), 0, stream,
                          static_cast<const __nv_bfloat16 *>(wqb_out), wproj_out,
                          static_cast<const float2 *>(rope_cos_sin),
                          static_cast<uint8_t *>(iq_data), static_cast<uint8_t *>(iq_scale), iweights,
                          static_cast<__nv_bfloat16 *>(nullptr));
}

extern "C" int IndexQPrepareBf16(const void *wqb_out, const float *wproj_out, const void *rope_cos_sin,
                                 void *iq_bf16, float *iweights, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(IndexQPrepareKernel, dim3(kRows, kIndexHeads), dim3(128), 0, stream,
                          static_cast<const __nv_bfloat16 *>(wqb_out), wproj_out,
                          static_cast<const float2 *>(rope_cos_sin),
                          static_cast<uint8_t *>(nullptr), static_cast<uint8_t *>(nullptr), iweights,
                          static_cast<__nv_bfloat16 *>(iq_bf16));
}

template <bool TreeMode>
static int LaunchIndexScoreAndSelect(
    const void *iq_data, const void *iq_scale, const float *iweights,
    const void *ik_data, const void *ik_scale, const int32_t *seq_lens,
    const int32_t *cand_blocks_in, const int32_t *tree_depth, const uint32_t *tree_mask,
    int ratio, int use_candidates, int is_cand_source,
    int rows_per_req, int max_comp_cap, int score_cap,
    float *scores_buf, int32_t *cand_keys_buf,
    int32_t *cand_blocks_out, int32_t *topk_out, cudaStream_t stream) {
  const int n_tiles = (score_cap + 31) / 32;
  cudaError_t rc;
  if (ratio == 2) {
    rc = DSV41_LAUNCH_PDL((IndexScoreV41Kernel<2, false, TreeMode>), dim3(n_tiles, kBatchSize), dim3(128), 0, stream,
                          static_cast<const uint8_t *>(iq_data), static_cast<const uint8_t *>(iq_scale),
                          iweights, static_cast<const uint8_t *>(ik_data),
                          static_cast<const uint8_t *>(ik_scale), seq_lens, nullptr, tree_depth, tree_mask,
                          rows_per_req, max_comp_cap, score_cap, scores_buf, nullptr);
    if (rc != cudaSuccess) return rc;
    return DSV41_LAUNCH_PDL((SelectTop512Kernel<2, false, TreeMode>), dim3(kRows), dim3(512), 0, stream,
                            scores_buf, nullptr, seq_lens, tree_depth, tree_mask,
                            rows_per_req, score_cap, topk_out);
  } else if (ratio == 1) {
    if (use_candidates) {
      rc = DSV41_LAUNCH_PDL((IndexScoreV41Kernel<1, true, TreeMode>), dim3(n_tiles, kBatchSize), dim3(128), 0, stream,
                            static_cast<const uint8_t *>(iq_data), static_cast<const uint8_t *>(iq_scale),
                            iweights, static_cast<const uint8_t *>(ik_data),
                            static_cast<const uint8_t *>(ik_scale), seq_lens, cand_blocks_in, tree_depth, tree_mask,
                            rows_per_req, max_comp_cap, score_cap, scores_buf, cand_keys_buf);
      if (rc != cudaSuccess) return rc;
      return DSV41_LAUNCH_PDL((SelectTop512Kernel<1, true, TreeMode>), dim3(kRows), dim3(512), 0, stream,
                              scores_buf, cand_keys_buf, seq_lens, tree_depth, tree_mask,
                              rows_per_req, score_cap, topk_out);
    } else {
      rc = DSV41_LAUNCH_PDL((IndexScoreV41Kernel<1, false, TreeMode>), dim3(n_tiles, kBatchSize), dim3(128), 0, stream,
                            static_cast<const uint8_t *>(iq_data), static_cast<const uint8_t *>(iq_scale),
                            iweights, static_cast<const uint8_t *>(ik_data),
                            static_cast<const uint8_t *>(ik_scale), seq_lens, nullptr, tree_depth, tree_mask,
                            rows_per_req, max_comp_cap, score_cap, scores_buf, nullptr);
      if (rc != cudaSuccess) return rc;
      if (is_cand_source) {
        rc = DSV41_LAUNCH_PDL((SelectCandidateBlocksKernel<TreeMode>), dim3(kRows), dim3(1024), 0, stream,
                              scores_buf, seq_lens, rows_per_req, score_cap, cand_blocks_out);
        if (rc != cudaSuccess) return rc;
      }
      return DSV41_LAUNCH_PDL((SelectTop512Kernel<1, false, TreeMode>), dim3(kRows), dim3(512), 0, stream,
                              scores_buf, nullptr, seq_lens, tree_depth, tree_mask,
                              rows_per_req, score_cap, topk_out);
    }
  }
  return cudaErrorInvalidValue;
}

extern "C" int IndexScoreAndSelect(
    const void *iq_data, const void *iq_scale, const float *iweights,
    const void *ik_data, const void *ik_scale, const int32_t *seq_lens,
    const int32_t *cand_blocks_in, int ratio, int use_candidates, int is_cand_source,
    int rows_per_req, int max_comp_cap, int score_cap,
    float *scores_buf, int32_t *cand_keys_buf,
    int32_t *cand_blocks_out, int32_t *topk_out, cudaStream_t stream) {
  return LaunchIndexScoreAndSelect<false>(
      iq_data, iq_scale, iweights, ik_data, ik_scale, seq_lens, cand_blocks_in, nullptr, nullptr,
      ratio, use_candidates, is_cand_source, rows_per_req, max_comp_cap, score_cap,
      scores_buf, cand_keys_buf, cand_blocks_out, topk_out, stream);
}

extern "C" int IndexScoreAndSelectTree(
    const void *iq_data, const void *iq_scale, const float *iweights,
    const void *ik_data, const void *ik_scale, const int32_t *seq_lens,
    const int32_t *cand_blocks_in, const int32_t *tree_depth, const uint32_t *tree_mask,
    int ratio, int use_candidates, int is_cand_source,
    int rows_per_req, int max_comp_cap, int score_cap,
    float *scores_buf, int32_t *cand_keys_buf,
    int32_t *cand_blocks_out, int32_t *topk_out, cudaStream_t stream) {
  return LaunchIndexScoreAndSelect<true>(
      iq_data, iq_scale, iweights, ik_data, ik_scale, seq_lens, cand_blocks_in, tree_depth, tree_mask,
      ratio, use_candidates, is_cand_source, rows_per_req, max_comp_cap, score_cap,
      scores_buf, cand_keys_buf, cand_blocks_out, topk_out, stream);
}

template <bool TreeMode>
static int LaunchIndexScoreAndSelectCp8(
    const void *iq_data, const void *iq_scale, const float *iweights,
    const void *ik_data, const void *ik_scale, const int32_t *seq_lens,
    const int32_t *cand_blocks_in, const int32_t *tree_depth, const uint32_t *tree_mask,
    int ratio, int use_candidates, int is_cand_source,
    int rows_per_req, int max_comp_cap, int score_cap, int rank,
    float *scores_buf, int32_t *cand_keys_buf,
    const void *inbox_local, uint64_t inbox_mc,
    const void *bar_local, uint64_t bar_mc, uint32_t *row_counters,
    const void *bar_cand_local, uint64_t bar_cand_mc, uint32_t *row_cand_counters,
    int *status,
    int32_t *cand_blocks_out, int32_t *topk_out, cudaStream_t stream) {
  const int local_cap = use_candidates
      ? 2048
      : ((((((score_cap + 7) >> 3) + 7) >> 3) + 3) & ~3) * 8;
  const int n_tiles = (local_cap + 31) / 32;
  cudaError_t rc;
  if (ratio == 2) {
    rc = DSV41_LAUNCH_PDL((IndexScoreV41Cp8Kernel<2, false, TreeMode>), dim3(n_tiles, kBatchSize), dim3(128), 0, stream,
                          static_cast<const uint8_t *>(iq_data), static_cast<const uint8_t *>(iq_scale),
                          iweights, static_cast<const uint8_t *>(ik_data),
                          static_cast<const uint8_t *>(ik_scale), seq_lens, nullptr, tree_depth, tree_mask,
                          rows_per_req, max_comp_cap, local_cap, rank, scores_buf, nullptr);
    if (rc != cudaSuccess) return rc;
    rc = DSV41_LAUNCH_PDL((SelectLocalTop512PublishCp8Kernel<2, false, TreeMode>), dim3(kRows), dim3(1024), 0, stream,
                          scores_buf, nullptr, seq_lens, rows_per_req, local_cap, rank,
                          inbox_mc, bar_mc, row_counters);
    if (rc != cudaSuccess) return rc;
    return DSV41_LAUNCH_PDL((MergeCp8Top512Kernel<2, TreeMode>), dim3(kRows), dim3(1024), 0, stream,
                            static_cast<const uint64_t *>(inbox_local),
                            static_cast<const uint32_t *>(bar_local),
                            row_counters, status, seq_lens, tree_depth, tree_mask, rows_per_req, topk_out);
  } else if (ratio == 1) {
    if (use_candidates) {
      rc = DSV41_LAUNCH_PDL((IndexScoreV41Cp8Kernel<1, true, TreeMode>), dim3(n_tiles, kBatchSize), dim3(128), 0, stream,
                            static_cast<const uint8_t *>(iq_data), static_cast<const uint8_t *>(iq_scale),
                            iweights, static_cast<const uint8_t *>(ik_data),
                            static_cast<const uint8_t *>(ik_scale), seq_lens, cand_blocks_in, tree_depth, tree_mask,
                            rows_per_req, max_comp_cap, local_cap, rank, scores_buf, cand_keys_buf);
      if (rc != cudaSuccess) return rc;
      rc = DSV41_LAUNCH_PDL((SelectLocalTop512PublishCp8Kernel<1, true, TreeMode>), dim3(kRows), dim3(1024), 0, stream,
                            scores_buf, cand_keys_buf, seq_lens, rows_per_req, local_cap, rank,
                            inbox_mc, bar_mc, row_counters);
      if (rc != cudaSuccess) return rc;
      return DSV41_LAUNCH_PDL((MergeCp8Top512Kernel<1, TreeMode>), dim3(kRows), dim3(1024), 0, stream,
                              static_cast<const uint64_t *>(inbox_local),
                              static_cast<const uint32_t *>(bar_local),
                              row_counters, status, seq_lens, tree_depth, tree_mask, rows_per_req, topk_out);
    } else {
      rc = DSV41_LAUNCH_PDL((IndexScoreV41Cp8Kernel<1, false, TreeMode>), dim3(n_tiles, kBatchSize), dim3(128), 0, stream,
                            static_cast<const uint8_t *>(iq_data), static_cast<const uint8_t *>(iq_scale),
                            iweights, static_cast<const uint8_t *>(ik_data),
                            static_cast<const uint8_t *>(ik_scale), seq_lens, nullptr, tree_depth, tree_mask,
                            rows_per_req, max_comp_cap, local_cap, rank, scores_buf, nullptr);
      if (rc != cudaSuccess) return rc;
      if (is_cand_source) {
        rc = DSV41_LAUNCH_PDL((SelectLocalCand2048PublishCp8Kernel<TreeMode>), dim3(kRows), dim3(1024), 0, stream,
                              scores_buf, seq_lens, rows_per_req, local_cap, rank,
                              inbox_mc, bar_cand_mc, row_cand_counters);
        if (rc != cudaSuccess) return rc;
        rc = DSV41_LAUNCH_PDL((MergeCp8Cand2048Kernel<TreeMode>), dim3(kRows), dim3(1024), 0, stream,
                              static_cast<const uint64_t *>(inbox_local),
                              static_cast<const uint32_t *>(bar_cand_local),
                              row_cand_counters, status, seq_lens, rows_per_req, cand_blocks_out);
        if (rc != cudaSuccess) return rc;
      }
      rc = DSV41_LAUNCH_PDL((SelectLocalTop512PublishCp8Kernel<1, false, TreeMode>), dim3(kRows), dim3(1024), 0, stream,
                            scores_buf, nullptr, seq_lens, rows_per_req, local_cap, rank,
                            inbox_mc, bar_mc, row_counters);
      if (rc != cudaSuccess) return rc;
      return DSV41_LAUNCH_PDL((MergeCp8Top512Kernel<1, TreeMode>), dim3(kRows), dim3(1024), 0, stream,
                              static_cast<const uint64_t *>(inbox_local),
                              static_cast<const uint32_t *>(bar_local),
                              row_counters, status, seq_lens, tree_depth, tree_mask, rows_per_req, topk_out);
    }
  }
  return cudaErrorInvalidValue;
}

extern "C" int IndexScoreAndSelectCp8(
    const void *iq_data, const void *iq_scale, const float *iweights,
    const void *ik_data, const void *ik_scale, const int32_t *seq_lens,
    const int32_t *cand_blocks_in, int ratio, int use_candidates, int is_cand_source,
    int rows_per_req, int max_comp_cap, int score_cap, int rank,
    float *scores_buf, int32_t *cand_keys_buf,
    const void *inbox_local, uint64_t inbox_mc,
    const void *bar_local, uint64_t bar_mc, uint32_t *row_counters,
    const void *bar_cand_local, uint64_t bar_cand_mc, uint32_t *row_cand_counters,
    int *status,
    int32_t *cand_blocks_out, int32_t *topk_out, cudaStream_t stream) {
  return LaunchIndexScoreAndSelectCp8<false>(
      iq_data, iq_scale, iweights, ik_data, ik_scale, seq_lens, cand_blocks_in, nullptr, nullptr,
      ratio, use_candidates, is_cand_source, rows_per_req, max_comp_cap, score_cap, rank,
      scores_buf, cand_keys_buf, inbox_local, inbox_mc, bar_local, bar_mc, row_counters,
      bar_cand_local, bar_cand_mc, row_cand_counters, status, cand_blocks_out, topk_out, stream);
}

extern "C" int IndexScoreAndSelectCp8Tree(
    const void *iq_data, const void *iq_scale, const float *iweights,
    const void *ik_data, const void *ik_scale, const int32_t *seq_lens,
    const int32_t *cand_blocks_in, const int32_t *tree_depth, const uint32_t *tree_mask,
    int ratio, int use_candidates, int is_cand_source,
    int rows_per_req, int max_comp_cap, int score_cap, int rank,
    float *scores_buf, int32_t *cand_keys_buf,
    const void *inbox_local, uint64_t inbox_mc,
    const void *bar_local, uint64_t bar_mc, uint32_t *row_counters,
    const void *bar_cand_local, uint64_t bar_cand_mc, uint32_t *row_cand_counters,
    int *status,
    int32_t *cand_blocks_out, int32_t *topk_out, cudaStream_t stream) {
  return LaunchIndexScoreAndSelectCp8<true>(
      iq_data, iq_scale, iweights, ik_data, ik_scale, seq_lens, cand_blocks_in, tree_depth, tree_mask,
      ratio, use_candidates, is_cand_source, rows_per_req, max_comp_cap, score_cap, rank,
      scores_buf, cand_keys_buf, inbox_local, inbox_mc, bar_local, bar_mc, row_counters,
      bar_cand_local, bar_cand_mc, row_cand_counters, status, cand_blocks_out, topk_out, stream);
}

template <bool TreeMode>
static int LaunchSparseAttnAndQuant(
    const void *q, const void *ring_kv, const void *draft_kv,
    const void *ckv_data, const void *ckv_scale, const int32_t *topk_idxs,
    const int32_t *seq_lens, const int32_t *tree_depth, const int32_t *tree_anc,
    const float *attn_sink, const void *rope_cos_sin,
    int has_compressed, int is_draft, int rows_per_req, int max_comp_cap,
    float softmax_scale, float *o_parts, float *m_parts, float *l_parts,
    void *oq_out, void *os_out, cudaStream_t stream) {
  const int n_splits = is_draft ? 5 : (has_compressed ? 20 : 4);
  cudaError_t rc;
  if (is_draft) {
    rc = DSV41_LAUNCH_PDL((SparseAttnSplit32Kernel<false, true, false>), dim3(n_splits, kRows), dim3(256),
                          kAttnSplit32Smem, stream,
                          static_cast<const __nv_bfloat16 *>(q),
                          static_cast<const __nv_bfloat16 *>(ring_kv),
                          static_cast<const __nv_bfloat16 *>(draft_kv),
                          nullptr, nullptr, nullptr, seq_lens, nullptr, nullptr, rows_per_req, max_comp_cap,
                          softmax_scale, o_parts, m_parts, l_parts);
  } else if (has_compressed) {
    rc = DSV41_LAUNCH_PDL((SparseAttnSplit32Kernel<true, false, TreeMode>), dim3(n_splits, kRows), dim3(256),
                          kAttnSplit32Smem, stream,
                          static_cast<const __nv_bfloat16 *>(q),
                          static_cast<const __nv_bfloat16 *>(ring_kv), nullptr,
                          static_cast<const uint8_t *>(ckv_data), static_cast<const uint8_t *>(ckv_scale),
                          topk_idxs, seq_lens, tree_depth, tree_anc, rows_per_req, max_comp_cap,
                          softmax_scale, o_parts, m_parts, l_parts);
  } else {
    rc = DSV41_LAUNCH_PDL((SparseAttnSplit32Kernel<false, false, TreeMode>), dim3(n_splits, kRows), dim3(256),
                          kAttnSplit32Smem, stream,
                          static_cast<const __nv_bfloat16 *>(q),
                          static_cast<const __nv_bfloat16 *>(ring_kv), nullptr,
                          nullptr, nullptr, nullptr, seq_lens, tree_depth, tree_anc, rows_per_req, max_comp_cap,
                          softmax_scale, o_parts, m_parts, l_parts);
  }
  if (rc != cudaSuccess) return rc;
  if (n_splits == 20)
    return DSV41_LAUNCH_PDL((CombineAttnInvRopeQuantKernel<20>), dim3(kRows, kLocalHeads, 4), dim3(128), 0, stream,
                            o_parts, m_parts, l_parts, attn_sink,
                            static_cast<const float2 *>(rope_cos_sin),
                            static_cast<uint8_t *>(oq_out), static_cast<uint8_t *>(os_out));
  if (n_splits == 5)
    return DSV41_LAUNCH_PDL((CombineAttnInvRopeQuantKernel<5>), dim3(kRows, kLocalHeads, 4), dim3(128), 0, stream,
                            o_parts, m_parts, l_parts, attn_sink,
                            static_cast<const float2 *>(rope_cos_sin),
                            static_cast<uint8_t *>(oq_out), static_cast<uint8_t *>(os_out));
  return DSV41_LAUNCH_PDL((CombineAttnInvRopeQuantKernel<4>), dim3(kRows, kLocalHeads, 4), dim3(128), 0, stream,
                          o_parts, m_parts, l_parts, attn_sink,
                          static_cast<const float2 *>(rope_cos_sin),
                          static_cast<uint8_t *>(oq_out), static_cast<uint8_t *>(os_out));
}

extern "C" int SparseAttnAndQuant(
    const void *q, const void *ring_kv, const void *draft_kv,
    const void *ckv_data, const void *ckv_scale, const int32_t *topk_idxs,
    const int32_t *seq_lens, const float *attn_sink, const void *rope_cos_sin,
    int has_compressed, int is_draft, int rows_per_req, int max_comp_cap,
    float softmax_scale, float *o_parts, float *m_parts, float *l_parts,
    void *oq_out, void *os_out, cudaStream_t stream) {
  return LaunchSparseAttnAndQuant<false>(
      q, ring_kv, draft_kv, ckv_data, ckv_scale, topk_idxs, seq_lens, nullptr, nullptr,
      attn_sink, rope_cos_sin, has_compressed, is_draft, rows_per_req, max_comp_cap,
      softmax_scale, o_parts, m_parts, l_parts, oq_out, os_out, stream);
}

extern "C" int SparseAttnAndQuantTree(
    const void *q, const void *ring_kv, const void *draft_kv,
    const void *ckv_data, const void *ckv_scale, const int32_t *topk_idxs,
    const int32_t *seq_lens, const int32_t *tree_depth, const int32_t *tree_anc,
    const float *attn_sink, const void *rope_cos_sin,
    int has_compressed, int is_draft, int rows_per_req, int max_comp_cap,
    float softmax_scale, float *o_parts, float *m_parts, float *l_parts,
    void *oq_out, void *os_out, cudaStream_t stream) {
  return LaunchSparseAttnAndQuant<true>(
      q, ring_kv, draft_kv, ckv_data, ckv_scale, topk_idxs, seq_lens, tree_depth, tree_anc,
      attn_sink, rope_cos_sin, has_compressed, is_draft, rows_per_req, max_comp_cap,
      softmax_scale, o_parts, m_parts, l_parts, oq_out, os_out, stream);
}
