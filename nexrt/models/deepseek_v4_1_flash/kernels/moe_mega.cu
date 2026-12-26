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

// DeepSeek-V4.1-Flash-1017 Ultra-Fast SM90a MoE Engine (Wave V41-3)
// Covers BOTH Target (N_EXP=384, TOPK=6, SLOTS=7) and Draft (N_EXP=128, TOPK=3, SLOTS=4)!
// Wave V41-3 Upgrades:
// 1. Hopper BF16 WGMMA RouterWgmmaKernel (m64n{8,16,24}k16, 20 K-splits -> 120 CTAs, ~1.5 us vs 18-50 us scalar!!).
// 2. Fused 1-CTA 512-thread RouterTopKPlanKernel (eliminates 43 kernel launches + global round-trip!).
// 3. Zero-stack __shared__ MoeChunkDesc (112B local stack -> 0B!), dynamic L1 K-split=4 (BS=1) / 2 (BS=2..4)
//    eliminating BS=1 2-wave quantization cliff, 660-CTA L1 grid (5 CTAs/SM)!
// 4. Clean 1-hop SM90 PDL (PDL_WAIT at entry, PDL_TRIGGER ONLY at epilogue/drain -> ZERO SM flooding!).

#include "common.cuh"
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace nexrt::dsv41_flash {

constexpr int kL1Tiles = kW13Cols / 64;   // 9 (576 / 64)
constexpr int kL2Tiles = kHid / 64;       // 80 (5120 / 64)
constexpr int kRouterSplits = 20;         // 80 K64 blocks / 20 = 4 K64 blocks/split -> 120 CTAs target!
constexpr int kChunkRows = 8;
constexpr int kChunkAcc = 4;              // m64n8k32 ALWAYS!
constexpr int kMaxTargetChunks = kRows * 6;
constexpr int kMaxDraftChunks = kRows * 3;

// Pack raw safetensors MXFP4 [N, K/2] uint8 + E8M0 [N, K/32] uint8 -> WGMMA register order!
__global__ void PackMxfp4WgmmaKernel(
    const uint8_t *__restrict__ raw_w,
    const uint8_t *__restrict__ raw_s,
    uint2 *__restrict__ out_w,
    uint8_t *__restrict__ out_delta_s,
    float *__restrict__ out_row_norm,
    int n_exp, int n, int k) {
  const int exp_id = blockIdx.z;
  const int tile = blockIdx.x;
  const int blk = blockIdx.y;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int k_half = k >> 1;
  const int k32 = k >> 5;
  const int n_tiles = n >> 6;

  const int r0 = tile * 64 + warp * 16 + (lane >> 2);
  const int r1 = r0 + 8;

  auto find_row_min = [&](int r) -> uint8_t {
    const uint8_t *sp = raw_s + (size_t(exp_id) * n + r) * k32;
    uint8_t mn = 255;
    for (int b = 0; b < k32; ++b) {
      const uint8_t v = sp[b];
      if (v > 0 && v < mn) mn = v;
    }
    return (mn == 255) ? 127 : mn;
  };

  const uint8_t mn0 = find_row_min(r0);
  const uint8_t mn1 = find_row_min(r1);

  if (blk == 0 && (lane & 3) == 0) {
    out_row_norm[size_t(exp_id) * n + r0] = __uint_as_float(uint32_t(mn0 + 5) << 23);
    out_row_norm[size_t(exp_id) * n + r1] = __uint_as_float(uint32_t(mn1 + 5) << 23);
  }
  if ((lane & 3) == 0) {
    const uint8_t g0 = raw_s[(size_t(exp_id) * n + r0) * k32 + blk];
    const uint8_t g1 = raw_s[(size_t(exp_id) * n + r1) * k32 + blk];
    const uint8_t d0 = (g0 > mn0) ? (g0 - mn0) : 0;
    const uint8_t d1 = (g1 > mn1) ? (g1 - mn1) : 0;
    const size_t ds_base = ((size_t(exp_id) * n_tiles + tile) * k32 + blk) * 64;
    out_delta_s[ds_base + warp * 16 + (lane >> 2)] = d0;
    out_delta_s[ds_base + warp * 16 + (lane >> 2) + 8] = d1;
  }

  const int k0_byte = blk * 16 + (lane & 3) * 2;
  const int k1_byte = k0_byte + 8;

  auto pack_row = [&](int r) -> uint32_t {
    const uint8_t *wp = raw_w + (size_t(exp_id) * n + r) * k_half;
    const uint32_t b0 = wp[k0_byte];
    const uint32_t b1 = wp[k0_byte + 1];
    const uint32_t b2 = wp[k1_byte];
    const uint32_t b3 = wp[k1_byte + 1];
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  };

  const size_t w_idx = ((size_t(exp_id) * n_tiles + tile) * k32 + blk) * 128 + t;
  out_w[w_idx] = make_uint2(pack_row(r0), pack_row(r1));
}

__device__ __forceinline__ void Expand8Fp4ToFp8(uint32_t w32, uint8_t delta,
                                                uint32_t &out_lo, uint32_t &out_hi) {
  const uint32_t e = uint32_t(delta) * 0x08080808u;
  const uint32_t lo = (0x14100800u + e) & 0xFFFFFF00u;
  const uint32_t hi = 0x24201C18u + e;
  out_lo = Prmt(lo, hi, w32 & 0x7777u) | (Fp4Signs<0>(w32) & 0x80808080u);
  out_hi = Prmt(lo, hi, (w32 >> 16) & 0x7777u) | (Fp4Signs<1>(w32) & 0x80808080u);
}

// ============================================================================
// 1. Hopper BF16 WGMMA Router (m64n{8,16,24}k16, 20 K-splits -> 120 CTAs target!)
//    Each CTA processes ONLY 4 K64 blocks = 256 elements = 32 KB weight!
//    Preloads stage 0 weights BEFORE DSV41_PDL_WAIT() -> ~1.5 us total for ALL BS=1..4!!
// ============================================================================
struct alignas(1024) RouterWgmmaSmem {
  static constexpr int kStages = 4;
  __nv_bfloat16 a[kStages][64 * 64];         // 8 KB/stage
  __nv_bfloat16 b[kStages][kTileRows * 64];  // 1..3 KB/stage
};

__global__ __launch_bounds__(128, 3) void RouterWgmmaKernel(
    const __nv_bfloat16 *__restrict__ x,      // [kRows, 5120]
    const __nv_bfloat16 *__restrict__ w,      // [N_EXP, 5120]
    float *__restrict__ parts,                // [20, kRows, N_EXP]
    int n_exp) {
  __shared__ RouterWgmmaSmem smem;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int tile = blockIdx.x;    // 0..5 (target) or 0..1 (draft)
  const int split = blockIdx.y;   // 0..19
  const int n_base = tile * 64;
  constexpr int kBlksPerSplit = 4;  // 4 * 64 = 256; 20 * 256 = 5120 exact!
  const int b0 = split * kBlksPerSplit;

  auto load_w = [&](int st, int blk64) {
    const int k_off = blk64 * 64;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int vec = t + v * 128;
      const int r = vec >> 3, c = vec & 7;
      Copy16(reinterpret_cast<uint4 *>(smem.a[st]) + (vec ^ (r & 7)),
             w + size_t(n_base + r) * kHid + k_off + c * 8);
    }
  };
  auto load_x = [&](int st, int blk64, const __nv_bfloat16 *x_ptr) {
    const int k_off = blk64 * 64;
    for (int vec = t; vec < kTileRows * 8; vec += 128) {
      const int r = vec >> 3, c = vec & 7;
      uint4 *dst = reinterpret_cast<uint4 *>(smem.b[st]) + (vec ^ (r & 7));
      if (r < kRows)
        Copy16(dst, x_ptr + size_t(r) * kHid + k_off + c * 8);
      else
        *dst = make_uint4(0, 0, 0, 0);
    }
  };

  // Preload ALL 4 stages of static gate weights BEFORE waiting on RmsQuant5120Dual?
  // Stage 0 & 1 preload hides 100% of HBM latency while RmsQuant writes x_bf16!
  load_w(0, b0);
  load_w(1, b0 + 1);
  asm volatile("cp.async.commit_group;" ::: "memory");
  DSV41_PDL_WAIT();
  const __nv_bfloat16 *x_live = x;
  asm volatile("" : "+l"(x_live) :: "memory");

  load_x(0, b0, x_live);
  asm volatile("cp.async.commit_group;" ::: "memory");
  load_x(1, b0 + 1, x_live);
  asm volatile("cp.async.commit_group;" ::: "memory");
  load_w(2, b0 + 2);
  load_x(2, b0 + 2, x_live);
  asm volatile("cp.async.commit_group;" ::: "memory");

  float acc[kTileAcc] = {};
#pragma unroll
  for (int step = 0; step < kBlksPerSplit; ++step) {
    if (step <= 1)
      asm volatile("cp.async.wait_group 2;" ::: "memory");
    else if (step == 2)
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    else
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    const uint64_t ad = NativeDescriptor(smem.a[step]);
    const uint64_t bd = NativeDescriptor(smem.b[step]);
    RowFence(acc);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      RowMmaBf16SS<kTileAcc, 1>(acc, ad + kk * 2, bd + kk * 2);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");

    if (step == 0) {
      load_w(3, b0 + 3);
      load_x(3, b0 + 3, x_live);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    RowWaitN<kTileAcc, 0>(acc);
  }

  DSV41_PDL_TRIGGER();
  const size_t split_base = size_t(split) * kRows * n_exp;
#pragma unroll
  for (int j = 0; j < kTileAcc; ++j) {
    const int row = AccRow(lane, j);
    if (row < kRows) {
      const int col = n_base + AccCol(warp, lane, j);
      parts[split_base + size_t(row) * n_exp + col] = acc[j];
    }
  }
}

struct alignas(64) MoeChunkDesc {
  int32_t expert;
  int32_t count;
  int8_t rows[8];
  int8_t slots[8];
  float weights[8];
};  // Exact 64 bytes (1 cache line!)

struct alignas(64) MoePlan {
  int num_chunks;
  int l1_ksplits;
  int l1_routed_tasks;
  int l2_tiles_per_task;
  int l2_routed_tasks;
  int l1_next_task;
  int l2_next_task;
  int shared_produced;
  int router_done;
  int produced[kMaxTargetChunks];
};

// Parallel across ALL kRows CTAs! Each CTA reduces 20 WGMMA splits + TopK for 1 row in ~1.2 us;
// the LAST CTA to finish immediately builds the narrow 8-row MoePlan right in the same kernel (~1.0 us)!
// Total: ~2.2 us/layer for ALL BS=1..4 (vs 7.9 us BS=1 and 18.1 us BS=4 in 1-CTA version)!
template <int NExp, int TopK>
__global__ __launch_bounds__(NExp, 2) void RouterReduceTopKAndPlanKernel(
    const float *__restrict__ parts,          // [20, kRows, NExp]
    const float *__restrict__ bias,           // [NExp]
    const __nv_bfloat16 *__restrict__ x_bf16, // optional [kRows, 5120] (only if rxq != nullptr)
    int32_t *__restrict__ topk_ids,           // [kRows, TopK]
    float *__restrict__ topk_weights,         // [kRows, TopK]
    MoeChunkDesc *__restrict__ chunks,        // [kRows * TopK]
    MoePlan *__restrict__ plan,
    uint8_t *__restrict__ rxq,                // optional [kRows, 5120]
    float *__restrict__ rxs                   // optional [kRows]
) {
  DSV41_PDL_WAIT();
  const int r = blockIdx.x;
  const int t = threadIdx.x;  // 0..NExp-1 (384 target = 12 warps, 128 draft = 4 warps!)
  const int warp = t >> 5;
  const int lane = t & 31;
  constexpr int kNumWarps = NExp / 32;  // 12 or 4
  constexpr int kTotalAssign = kRows * TopK;
  constexpr int kMaskWords = (NExp + 31) / 32;

  // Optional per-row FP8 quant (only for standalone unit test; engine computes in RmsQuant5120Dual!)
  if (rxq && rxs) {
    __shared__ float s_rmax[kNumWarps];
    float mx = 0.0f;
    for (int col = t; col < kHid; col += NExp) {
      const float v = __bfloat162float(x_bf16[size_t(r) * kHid + col]);
      mx = fmaxf(mx, fabsf(v));
    }
    mx = WarpMax(mx);
    if (lane == 0) s_rmax[warp] = mx;
    __syncthreads();
    if (t == 0) {
      float m = 0.0f;
#pragma unroll
      for (int w = 0; w < kNumWarps; ++w) m = fmaxf(m, s_rmax[w]);
      s_rmax[0] = m;
    }
    __syncthreads();
    const float rmax = s_rmax[0];
    const float qscale = rmax > 0.0f ? (448.0f / fmaxf(rmax, 448.0f / 0x1.fffffep127f)) : 1.0f;
    if (t == 0) rxs[r] = 1.0f / qscale;
    for (int col = t; col < kHid; col += NExp) {
      const float v = __bfloat162float(x_bf16[size_t(r) * kHid + col]);
      rxq[size_t(r) * kHid + col] = __nv_cvt_float_to_fp8(v * qscale, __NV_SATFINITE, __NV_E4M3);
    }
  }

  // Wave V41-9C: 4-way unrolled split reduction + 12-warp parallel register TopK + 0-threadfence low-barrier planner!
  static_assert(kTotalAssign <= NExp);
  constexpr int kCand = kNumWarps * TopK;  // 72 (target) or 12 (draft)
  constexpr int kCandPerLane = (kCand + 31) / 32;  // 3 (target) or 1 (draft)

  __shared__ float s_cv[kCand];
  __shared__ float s_cr[kCand];
  __shared__ int32_t s_ce[kCand];
  __shared__ int s_is_last;
  __shared__ int32_t s_ids[kTotalAssign];
  __shared__ float s_w[kTotalAssign];
  __shared__ uint32_t s_mask[16];
  __shared__ int s_word_off[16];
  __shared__ int s_exp_to_u[NExp];
  __shared__ int s_u_exp[kTotalAssign];
  __shared__ int s_u_cnt[kTotalAssign];
  __shared__ int s_u_ch_off[kTotalAssign];
  __shared__ int s_n_uniq;
  __shared__ int s_n_chunks;

  // Pre-zero planner SMEM before the TopK __syncthreads() (0 extra barriers!)
  if (t < kMaskWords) s_mask[t] = 0u;
  if (t < kTotalAssign) s_u_cnt[t] = 0;

  constexpr int kTotalRE = kRows * NExp;
  const int off = r * NExp + t;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
  for (int sp = 0; sp < kRouterSplits; sp += 4) {
    a0 += __ldg(parts + size_t(sp + 0) * kTotalRE + off);
    a1 += __ldg(parts + size_t(sp + 1) * kTotalRE + off);
    a2 += __ldg(parts + size_t(sp + 2) * kTotalRE + off);
    a3 += __ldg(parts + size_t(sp + 3) * kTotalRE + off);
  }
  const float sum = (a0 + a1) + (a2 + a3);
  const float sp_val = (sum > 20.0f) ? sum : log1pf(expf(sum));
  const float my_raw = sqrtf(fmaxf(sp_val, 0.0f));
  float cur_b = my_raw + __ldg(bias + t);

  // All 12 (or 4) warps extract their warp-local TopK purely in registers in parallel!
#pragma unroll
  for (int k = 0; k < TopK; ++k) {
    float bv = cur_b;
    int be = t;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, d);
      const int oe = __shfl_xor_sync(0xffffffffu, be, d);
      if (ov > bv || (ov == bv && oe < be)) {
        bv = ov;
        be = oe;
      }
    }
    if (t == be) {
      s_cv[warp * TopK + k] = bv;
      s_cr[warp * TopK + k] = my_raw;
      s_ce[warp * TopK + k] = be;
      cur_b = -1e38f;
    }
  }
  __syncthreads();

  // Warp 0 reduces only kCand (72 or 12) candidates purely in registers!
  if (warp == 0) {
    float cv[kCandPerLane];
    float cr[kCandPerLane];
    int ce[kCandPerLane];
#pragma unroll
    for (int c = 0; c < kCandPerLane; ++c) {
      const int idx = c * 32 + lane;
      if (idx < kCand) {
        cv[c] = s_cv[idx];
        cr[c] = s_cr[idx];
        ce[c] = s_ce[idx];
      } else {
        cv[c] = -1e38f;
        cr[c] = 0.0f;
        ce[c] = NExp;
      }
    }
    float row_sum = 0.0f;
    int chosen[TopK];
    float chosen_raw[TopK];
#pragma unroll
    for (int k = 0; k < TopK; ++k) {
      float best_v = cv[0];
      int best_e = ce[0];
      float best_r = cr[0];
#pragma unroll
      for (int c = 1; c < kCandPerLane; ++c) {
        if (cv[c] > best_v || (cv[c] == best_v && ce[c] < best_e)) {
          best_v = cv[c];
          best_e = ce[c];
          best_r = cr[c];
        }
      }
      float gv = best_v;
      int ge = best_e;
      float gr = best_r;
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, gv, d);
        const int oe = __shfl_xor_sync(0xffffffffu, ge, d);
        const float oraw = __shfl_xor_sync(0xffffffffu, gr, d);
        if (ov > gv || (ov == gv && oe < ge)) {
          gv = ov;
          ge = oe;
          gr = oraw;
        }
      }
      chosen[k] = ge;
      chosen_raw[k] = gr;
      row_sum += gr;
#pragma unroll
      for (int c = 0; c < kCandPerLane; ++c) {
        if (ce[c] == ge) cv[c] = -1e38f;
      }
    }
    if (lane == 0) {
      const float inv = 1.5f / (row_sum + 1.0e-20f);
#pragma unroll
      for (int k = 0; k < TopK; ++k) {
        topk_ids[r * TopK + k] = chosen[k];
        topk_weights[r * TopK + k] = chosen_raw[k] * inv;
      }
      // Same thread t==0 wrote topk_ids/topk_weights -> acq_rel atomic guarantees global visibility with 0 __threadfence()!
      const int prior = cuda::atomic_ref<int, cuda::thread_scope_device>(plan->router_done)
                            .fetch_add(1, cuda::memory_order_acq_rel);
      s_is_last = (prior + 1 == kRows) ? 1 : 0;
    }
  }
  __syncthreads();
  if (!s_is_last) return;

  // LAST CTA builds the narrow 8-row MoePlan with minimal barriers & single-atomic slot assignment!
  if (t < kTotalAssign) {
    const int e = topk_ids[t];
    s_ids[t] = e;
    s_w[t] = topk_weights[t];
    atomicOr(&s_mask[e >> 5], 1u << (e & 31));
  }
  __syncthreads();

  if (t < 32) {
    const int c = (t < kMaskWords) ? __popc(s_mask[t]) : 0;
    int pref = c;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, pref, d);
      if (t >= d) pref += v;
    }
    if (t < kMaskWords) s_word_off[t] = pref - c;
    if (t == kMaskWords - 1) s_n_uniq = pref;
  }
  __syncthreads();

  {
    const uint32_t m = s_mask[t >> 5];
    const uint32_t bit = 1u << (t & 31);
    if (m & bit) {
      const int u = s_word_off[t >> 5] + __popc(m & (bit - 1u));
      s_exp_to_u[t] = u;
      s_u_exp[u] = t;
    }
  }
  __syncthreads();

  int my_u = -1;
  int my_pos = -1;
  if (t < kTotalAssign) {
    my_u = s_exp_to_u[s_ids[t]];
    my_pos = atomicAdd(&s_u_cnt[my_u], 1);
  }
  __syncthreads();

  const int n_uniq = s_n_uniq;
  int n_chunks;
  if constexpr (kRows <= 8) {
    // At BS=1 (kRows <= 8), every unique expert has cnt <= kRows <= 8 -> 1 chunk per unique expert exact!
    n_chunks = n_uniq;
  } else {
    __shared__ int s_warp_tot[kNumWarps];
    __shared__ int s_warp_off[kNumWarps];
    const int n_ch = (t < n_uniq) ? ((s_u_cnt[t] + 7) >> 3) : 0;
    int w_inc = n_ch;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int o = __shfl_up_sync(0xffffffffu, w_inc, d);
      if (lane >= d) w_inc += o;
    }
    if (lane == 31) s_warp_tot[warp] = w_inc;
    __syncthreads();
    if (t < 32) {
      const int wt = (t < kNumWarps) ? s_warp_tot[t] : 0;
      int ws = wt;
#pragma unroll
      for (int d = 1; d < 16; d <<= 1) {
        const int o = __shfl_up_sync(0xffffffffu, ws, d);
        if (t >= d) ws += o;
      }
      if (t < kNumWarps) s_warp_off[t] = ws - wt;
      if (t == kNumWarps - 1) s_n_chunks = ws;
    }
    __syncthreads();
    if (t < n_uniq) s_u_ch_off[t] = s_warp_off[warp] + (w_inc - n_ch);
    __syncthreads();
    n_chunks = s_n_chunks;
  }

  if (t == 0) {
    // Verified on H200 cold-L2 sweep (BS=1,2,4): l1_ks=4 wins across ALL batch sizes
    // (31.3 us BS=1, 45.6 vs 49.0 us BS=2, 68.6 vs 71.2 us BS=4 -> tiny 5-block tail wave!).
    // ExpertL2: tpt=2 (nc<=40), tpt=5 (41..72 -> 1 single wave at BS=2!), tpt=4 (nc>72).
    const int l1_ks = 4;
    const int l2_tpt = (n_chunks <= 40) ? 2 : ((n_chunks <= 72) ? 5 : 4);
    plan->num_chunks = n_chunks;
    plan->l1_ksplits = l1_ks;
    plan->l1_routed_tasks = n_chunks * kL1Tiles * l1_ks;
    plan->l2_tiles_per_task = l2_tpt;
    plan->l2_routed_tasks = n_chunks * (kL2Tiles / l2_tpt);
    plan->l1_next_task = 0;
    plan->l2_next_task = 0;
    plan->router_done = 0;
  }

  DSV41_PDL_TRIGGER();
  // Disjoint writes: t < n_uniq writes header + tail sentinels (i >= cnt); t < kTotalAssign writes live slots (lr < cnt)!
  if (t < n_uniq) {
    const int cnt = s_u_cnt[t];
    const int n_ch = (kRows <= 8) ? 1 : ((cnt + 7) >> 3);
    const int ch0 = (kRows <= 8) ? t : s_u_ch_off[t];
    const int exp_id = s_u_exp[t];
    for (int j = 0; j < n_ch; ++j) {
      MoeChunkDesc &cd = chunks[ch0 + j];
      const int c_j = min(8, cnt - j * 8);
      cd.expert = exp_id;
      cd.count = c_j;
      for (int i = c_j; i < 8; ++i) {
        cd.rows[i] = -1;
        cd.slots[i] = -1;
        cd.weights[i] = 0.0f;
      }
      plan->produced[ch0 + j] = 0;
    }
  }
  if (t < kTotalAssign) {
    const int ch = ((kRows <= 8) ? my_u : s_u_ch_off[my_u]) + (my_pos >> 3);
    const int lr = my_pos & 7;
    chunks[ch].rows[lr] = static_cast<int8_t>(t / TopK);
    chunks[ch].slots[lr] = static_cast<int8_t>(t % TopK);
    chunks[ch].weights[lr] = s_w[t];
  }
}

// ============================================================================
// 2. ExpertL1Kernel: Zero-Stack Narrow m64n8k32 Routed W13 (dynamic K-split=4 or 2!)
//    + Shared W13 + Atomic Work-Stealing + 1-hop PDL drain!
// ============================================================================
struct MoeKernelArgs {
  const uint2 *w13;
  const uint8_t *d13;
  const float *n13;
  const uint2 *w2;
  const uint8_t *d2;
  const float *n2;
  const uint8_t *sw13;
  const uint8_t *sw13s;
  const uint8_t *sw2;
  const uint8_t *sw2s;
  const uint8_t *rxq;
  const float *rxs;
  const uint8_t *shxq;
  const uint8_t *shxs;
  float *gu;                  // [max(kMaxChunks*2, 144), 8, 576] FP32 (indexed by chunk*l1_ks + ksp!)
  uint8_t *hq;                // [kMaxChunks, 8, 288]
  float *hs;                  // [kMaxChunks, 8]
  float *sparts;              // [5, kRows, 576]
  uint8_t *shq;               // [kRows, 288]
  uint8_t *shs;               // [kRows, 9]
  __nv_bfloat16 *partial;     // [kRows, Slots, 5120] BF16
  const MoeChunkDesc *chunks;
  MoePlan *plan;
};

struct alignas(1024) RoutedL1Smem {
  static constexpr int kStages = 3;
  uint8_t b[kStages][2][kChunkRows * 128];  // 3 * 2 KB = 6 KB (1024B aligned!)
  uint2 w[kStages][8 * 128];                // 3 * 8 KB = 24 KB (8,192 B 1D TMA stage!)
  uint8_t ds[kStages][8 * 64];              // 3 * 512 B = 1.5 KB (512 B 1D TMA stage!)
};  // 31.5 KB -> 6 CTAs/SM = 792 resident CTAs on H200 (228 KB SMEM)!

struct alignas(1024) SharedL1Smem {
  static constexpr int kStages = 3;
  uint8_t a[kStages][64 * 128];
  uint8_t b[kStages][kTileRows * 128];
};  // 27..33 KB

__device__ __forceinline__ void RunRoutedW13Tile(
    const MoeKernelArgs &a, int chunk, int tile, int ksp, int l1_ks,
    int b256_start, int n_blks256, const MoeChunkDesc &s_cd,
    RoutedL1Smem &s, uint64_t (&s_mbar)[3], uint32_t &phase_mask) {
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  constexpr int kK32 = kHid / 32;  // 160
  constexpr uint32_t kWBytes = 8u * 128u * sizeof(uint2);   // 8,192 B
  constexpr uint32_t kDBytes = 8u * 64u * sizeof(uint8_t);  // 512 B

  const int expert = s_cd.expert;
  const int r0_col = tile * 64 + warp * 16 + (lane >> 2);
  const int r1_col = r0_col + 8;
  const int d0_idx = warp * 16 + (lane >> 2);
  const int d1_idx = d0_idx + 8;

  const float wn0 = __ldg(a.n13 + size_t(expert) * kW13Cols + r0_col);
  const float wn1 = __ldg(a.n13 + size_t(expert) * kW13Cols + r1_col);

  const int lr0 = 2 * (lane & 3);
  const int src_r0 = s_cd.rows[lr0];
  const int src_r1 = s_cd.rows[lr0 + 1];
  const float rs0 = (src_r0 >= 0) ? __ldg(a.rxs + src_r0) : 0.0f;
  const float rs1 = (src_r1 >= 0) ? __ldg(a.rxs + src_r1) : 0.0f;

  // All 128 threads cooperatively fill BOTH K128 halves (1 L1-cached uint4 __ldg per thread!).
  const int b_half = t >> 6;          // 0 or 1
  const int b_local = t & 63;         // 0..63
  const int load_lr = b_local >> 3;   // 0..7
  const int load_col16 = (b_local & 7) * 16;
  const int load_sr = int(s_cd.rows[load_lr]);
  const int load_swiz = b_local ^ (load_lr & 7);

  const uint2 *w_base = a.w13 + (size_t(expert) * kL1Tiles + tile) * kK32 * 128;
  const uint8_t *ds_base = a.d13 + (size_t(expert) * kL1Tiles + tile) * kK32 * 64;

  auto issue_tma = [&](int st, int blk256) {
    if (t == 0) {
      MbarExpectTx(&s_mbar[st], kWBytes + kDBytes);
      TmaCopy1D(s.w[st], w_base + size_t(blk256) * 8 * 128, kWBytes, &s_mbar[st]);
      TmaCopy1D(s.ds[st], ds_base + size_t(blk256) * 8 * 64, kDBytes, &s_mbar[st]);
    }
  };
  auto load_act = [&](int st, int blk256) {
    uint4 *bdst = reinterpret_cast<uint4 *>(s.b[st][b_half]) + load_swiz;
    if (load_sr >= 0) {
      *bdst = __ldg(reinterpret_cast<const uint4 *>(
          a.rxq + size_t(load_sr) * kHid + blk256 * 256 + b_half * 128 + load_col16));
    } else {
      *bdst = make_uint4(0, 0, 0, 0);
    }
  };

  issue_tma(0, b256_start);
  if (n_blks256 > 1) issue_tma(1, b256_start + 1);
  load_act(0, b256_start);
  if (n_blks256 > 1) load_act(1, b256_start + 1);
  __syncthreads();

  float acc[kChunkAcc] = {};
  uint32_t a0_e, a1_e, a2_e, a3_e;
  uint32_t a0_o, a1_o, a2_o, a3_o;
  int st = 0;
  for (int i = 0; i < n_blks256; ++i) {
    MbarWait(&s_mbar[st], static_cast<int>((phase_mask >> st) & 1u));
    phase_mask ^= (1u << st);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    // 3-Stage Early TMA Prefetch: stage nst=(st+2)%3 is GUARANTEED FREE -> fire BEFORE 8 WGMMAs!
    if (i + 2 < n_blks256) {
      const int nst = (st == 0) ? 2 : (st - 1);
      issue_tma(nst, b256_start + i + 2);
      load_act(nst, b256_start + i + 2);
    }

    const uint64_t bd0 = NativeDescriptor(s.b[st][0]);
    const uint64_t bd1 = NativeDescriptor(s.b[st][1]);
    auto expand_k = [&](int kk, uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3) {
      const uint2 pw = s.w[st][kk * 128 + t];
      const uint8_t d0 = s.ds[st][kk * 64 + d0_idx];
      const uint8_t d1 = s.ds[st][kk * 64 + d1_idx];
      Expand8Fp4ToFp8(pw.x, d0, a0, a2);
      Expand8Fp4ToFp8(pw.y, d1, a1, a3);
    };

    expand_k(0, a0_e, a1_e, a2_e, a3_e);
    RowFence(acc);
    asm volatile("wgmma.fence.sync.aligned;" : "+r"(a0_e), "+r"(a1_e), "+r"(a2_e), "+r"(a3_e) :: "memory");
    RowMmaRS<kChunkAcc, 1>(acc, a0_e, a1_e, a2_e, a3_e, bd0);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");

#pragma unroll
    for (int kk = 1; kk < 8; ++kk) {
      const uint64_t bd = ((kk < 4) ? bd0 : bd1) + (kk & 3) * 2;
      if (kk & 1) {
        expand_k(kk, a0_o, a1_o, a2_o, a3_o);
        asm volatile("wgmma.fence.sync.aligned;" : "+r"(a0_o), "+r"(a1_o), "+r"(a2_o), "+r"(a3_o) :: "memory");
        RowMmaRS<kChunkAcc, 1>(acc, a0_o, a1_o, a2_o, a3_o, bd);
      } else {
        expand_k(kk, a0_e, a1_e, a2_e, a3_e);
        asm volatile("wgmma.fence.sync.aligned;" : "+r"(a0_e), "+r"(a1_e), "+r"(a2_e), "+r"(a3_e) :: "memory");
        RowMmaRS<kChunkAcc, 1>(acc, a0_e, a1_e, a2_e, a3_e, bd);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      RowWaitN<kChunkAcc, 1>(acc);
    }

    RowWaitN<kChunkAcc, 0>(acc);
    __syncthreads();
    st = (st == 2) ? 0 : (st + 1);
  }

  const size_t base_c = (size_t(chunk) * l1_ks + ksp) * kChunkRows;
  const int cnt = s_cd.count;
#pragma unroll
  for (int j = 0; j < kChunkAcc; ++j) {
    const int lr = lr0 + (j & 1);
    if (lr < cnt) {
      const bool hi_col = ((j & 2) != 0);
      const int col = hi_col ? r1_col : r0_col;
      const float wn = hi_col ? wn1 : wn0;
      const float rs_val = (j & 1) ? rs1 : rs0;
      a.gu[(base_c + lr) * kW13Cols + col] = acc[j] * (rs_val * wn);
    }
  }
}

__device__ __forceinline__ void RunActivateRouted(
    const MoeKernelArgs &a, int chunk, int l1_ks, const MoeChunkDesc &s_cd) {
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int cnt = s_cd.count;

  for (int lr = warp; lr < cnt; lr += 4) {
    const float rw = s_cd.weights[lr];
    const size_t base0 = (size_t(chunk) * l1_ks) * kChunkRows;
    float vals[9];
    float mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * 32 + lane;
      float g_raw = 0.0f, u_raw = 0.0f;
      if (l1_ks == 4) {
#pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
          const float *gp = a.gu + (base0 + size_t(sp) * kChunkRows + lr) * kW13Cols;
          g_raw += gp[c];
          u_raw += gp[kRInter + c];
        }
      } else {
        for (int sp = 0; sp < l1_ks; ++sp) {
          const float *gp = a.gu + (base0 + size_t(sp) * kChunkRows + lr) * kW13Cols;
          g_raw += gp[c];
          u_raw += gp[kRInter + c];
        }
      }
      const float g = fminf(__bfloat162float(__float2bfloat16_rn(g_raw)), kSwigluLimit);
      const float u = fminf(fmaxf(__bfloat162float(__float2bfloat16_rn(u_raw)), -kSwigluLimit), kSwigluLimit);
      const float act = __bfloat162float(__float2bfloat16_rn((g / (1.0f + expf(-g))) * u * rw));
      vals[i] = act;
      mx = fmaxf(mx, fabsf(act));
    }
    mx = WarpMax(mx);
    const float qscale = mx > 0.0f ? (448.0f / fmaxf(mx, 448.0f / 0x1.fffffep127f)) : 1.0f;
    const size_t r_idx = size_t(chunk) * kChunkRows + lr;
    if (lane == 0) a.hs[r_idx] = 1.0f / qscale;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * 32 + lane;
      a.hq[r_idx * kRInter + c] = __nv_cvt_float_to_fp8(vals[i] * qscale, __NV_SATFINITE, __NV_E4M3);
    }
  }
}

__device__ __forceinline__ void RunSharedW13Tile(
    const MoeKernelArgs &a, int tile, int split, SharedL1Smem &s) {
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  constexpr int kStages = SharedL1Smem::kStages;
  constexpr int kBlksPerSplit = 8;  // 5 splits x 8 K128 = 40 K128 = 5120 exact (45 CTAs -> fits inside RouterReduce gap!)
  const int b0 = split * kBlksPerSplit;
  const int n_base = tile * 64;
  const int ws_row = tile * 2 + (warp >> 1);
  const int row0 = 2 * (lane & 3);
  constexpr int kK32 = kHid / 32;

  auto load_stage = [&](int st, int blk128) {
    const int k_off = blk128 * 128;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int vec = t + v * 128;
      const int r = vec >> 3, c = vec & 7;
      Copy16(reinterpret_cast<uint4 *>(s.a[st]) + (vec ^ (r & 7)),
             a.sw13 + size_t(n_base + r) * kHid + k_off + c * 16);
    }
    for (int vec = t; vec < kTileRows * 8; vec += 128) {
      const int r = vec >> 3, c = vec & 7;
      uint4 *dst = reinterpret_cast<uint4 *>(s.b[st]) + (vec ^ (r & 7));
      if (r < kRows)
        Copy16(dst, a.shxq + size_t(r) * kHid + k_off + c * 16);
      else
        *dst = make_uint4(0, 0, 0, 0);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };

#pragma unroll
  for (int i = 0; i < kStages - 1; ++i) load_stage(i, b0 + i);

  float total[kTileAcc] = {};
#pragma unroll 1
  for (int i = 0; i < kBlksPerSplit; ++i) {
    const int blk128 = b0 + i;
    const int st = i % kStages;
    if (i + 1 < kBlksPerSplit)
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    else
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    const int blk32 = blk128 * 4;
    const uint32_t ws_packed = *reinterpret_cast<const uint32_t *>(a.sw13s + size_t(ws_row) * kK32 + blk32);
    uint32_t xs_packed[kTileRows / 4];
#pragma unroll
    for (int r = 0; r < kTileRows / 4; ++r) {
      const int row = row0 + (r & 1) + ((r >> 1) << 3);
      xs_packed[r] = row < kRows
          ? *reinterpret_cast<const uint32_t *>(a.shxs + size_t(row) * kK32 + blk32)
          : 0u;
    }

    const uint64_t ad = NativeDescriptor(s.a[st]);
    const uint64_t bd = NativeDescriptor(s.b[st]);
    float acc0[kTileAcc], acc1[kTileAcc];
    auto fold = [&](const float (&acc)[kTileAcc], int kk) {
      const float wsf = ScaleValue(static_cast<uint8_t>((ws_packed >> (kk * 8)) & 0xFFu));
      float rs[kTileRows / 4];
#pragma unroll
      for (int r = 0; r < kTileRows / 4; ++r)
        rs[r] = wsf * ScaleValue(static_cast<uint8_t>((xs_packed[r] >> (kk * 8)) & 0xFFu));
#pragma unroll
      for (int j = 0; j < kTileAcc; ++j)
        total[j] = fmaf(acc[j], rs[(j & 1) + ((j >> 2) << 1)], total[j]);
    };
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    RowMmaSS<kTileAcc, 0>(acc0, ad, bd);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    RowMmaSS<kTileAcc, 0>(acc1, ad + 2, bd + 2);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    RowWaitN<kTileAcc, 1>(acc0);
    fold(acc0, 0);
    RowMmaSS<kTileAcc, 0>(acc0, ad + 4, bd + 4);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    RowWaitN<kTileAcc, 1>(acc1);
    fold(acc1, 1);
    RowMmaSS<kTileAcc, 0>(acc1, ad + 6, bd + 6);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    // Prefetch next disjoint stage BEFORE draining last two WGMMAs!
    if (i + kStages - 1 < kBlksPerSplit)
      load_stage((i + kStages - 1) % kStages, b0 + i + kStages - 1);
    RowWaitN<kTileAcc, 1>(acc0);
    fold(acc0, 2);
    RowWaitN<kTileAcc, 0>(acc1);
    fold(acc1, 3);
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < kTileAcc; ++j) {
    const int row = AccRow(lane, j);
    if (row < kRows) {
      const int col = n_base + AccCol(warp, lane, j);
      a.sparts[(size_t(split) * kRows + row) * kW13Cols + col] = total[j];
    }
  }
}

__device__ __forceinline__ void RunActivateShared(const MoeKernelArgs &a) {
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  for (int row = warp; row < kRows; row += 4) {
#pragma unroll
    for (int blk = 0; blk < 9; ++blk) {
      const int col = blk * 32 + lane;
      float gs = 0.0f, us = 0.0f;
#pragma unroll
      for (int sp = 0; sp < 5; ++sp) {
        const size_t base = (size_t(sp) * kRows + row) * kW13Cols;
        gs += __ldg(a.sparts + base + col);
        us += __ldg(a.sparts + base + kRInter + col);
      }
      const float g = fminf(__bfloat162float(__float2bfloat16_rn(gs)), kSwigluLimit);
      const float u = fminf(fmaxf(__bfloat162float(__float2bfloat16_rn(us)), -kSwigluLimit), kSwigluLimit);
      const float act = __bfloat162float(__float2bfloat16_rn((g / (1.0f + expf(-g))) * u));
      uint8_t e = 0;
      a.shq[size_t(row) * kRInter + col] = WarpQuantize32Fp8(act, e);
      if (lane == 0) a.shs[size_t(row) * 9 + blk] = e;
    }
  }
}

// Dedicated Shared Expert W13 + Fused SwiGLU-Quant32 kernel (90 CTAs -> finishes in ~3.5 us inside Router gap!)
__global__ __launch_bounds__(128, 3) void SharedW13Kernel(const __grid_constant__ MoeKernelArgs a) {
  DSV41_PDL_WAIT();
  __shared__ SharedL1Smem s;
  __shared__ int s_shared_val;

  const int bid = blockIdx.x;
  const int t = threadIdx.x;
  constexpr int kSharedCtas = kL1Tiles * 5;  // 45 CTAs!
  const int tile = bid % kL1Tiles;
  const int split = bid / kL1Tiles;

  RunSharedW13Tile(a, tile, split, s);
  __syncthreads();
  if (t == 0) {
    s_shared_val = cuda::atomic_ref<int, cuda::thread_scope_device>(a.plan->shared_produced)
                       .fetch_add(1, cuda::memory_order_acq_rel);
  }
  __syncthreads();
  if (s_shared_val + 1 == kSharedCtas) {
    RunActivateShared(a);
    if (t == 0) a.plan->shared_produced = 0;  // Clean self-reset for next layer / CUDA Graph replay!
  }
  DSV41_PDL_TRIGGER();
}

// Pure Routed MXFP4 ExpertL1Kernel: 3-Stage Early-Prefetch 1D TMA (8.7 KB/stage) + 6 CTAs/SM (792 CTAs)!
__global__ __launch_bounds__(128, 6) void ExpertL1Kernel(const __grid_constant__ MoeKernelArgs a) {
  DSV41_PDL_WAIT();
  __shared__ RoutedL1Smem s;
  __shared__ MoeChunkDesc s_cd;
  __shared__ __align__(8) uint64_t s_mbar[3];
  __shared__ int s_shared_val;

  const int t = threadIdx.x;
  if (t == 0) {
    MbarInit(&s_mbar[0], 1u);
    MbarInit(&s_mbar[1], 1u);
    MbarInit(&s_mbar[2], 1u);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  uint32_t phase_mask = 0u;

  const int total_routed = a.plan->l1_routed_tasks;
  const int l1_ks = a.plan->l1_ksplits;
  const int tasks_per_chunk = kL1Tiles * l1_ks;
  const int blks256_per_split = (kHid / 256) / l1_ks;  // 5 (ks=4) or 10 (ks=2)

  while (true) {
    if (t == 0) {
      s_shared_val = cuda::atomic_ref<int, cuda::thread_scope_device>(a.plan->l1_next_task)
                         .fetch_add(1, cuda::memory_order_relaxed);
    }
    __syncthreads();
    const int task = s_shared_val;
    if (task >= total_routed) break;

    const int chunk = task / tasks_per_chunk;
    const int rem = task % tasks_per_chunk;
    const int tile = rem / l1_ks;
    const int ksp = rem % l1_ks;
    if (t < 16) {
      reinterpret_cast<int *>(&s_cd)[t] = reinterpret_cast<const int *>(a.chunks + chunk)[t];
    }
    __syncthreads();

    RunRoutedW13Tile(a, chunk, tile, ksp, l1_ks, ksp * blks256_per_split, blks256_per_split,
                     s_cd, s, s_mbar, phase_mask);
    __syncthreads();
    if (t == 0) {
      s_shared_val = cuda::atomic_ref<int, cuda::thread_scope_device>(a.plan->produced[chunk])
                         .fetch_add(1, cuda::memory_order_acq_rel);
    }
    __syncthreads();
    if (s_shared_val + 1 == tasks_per_chunk) {
      RunActivateRouted(a, chunk, l1_ks, s_cd);
    }
    __syncthreads();
  }
  // Trigger ExpertL2 ONLY as ExpertL1 CTAs finish -> ZERO SM theft!
  DSV41_PDL_TRIGGER();
}

// ============================================================================
// 3. Dedicated SharedW2Kernel (80 CTAs, runs on shared_stream) + Pure Routed
//    1D TMA ExpertL2Kernel (6 CTAs/SM = 792 CTAs, ~46 regs even at BS=4!)
// ============================================================================
struct alignas(1024) RoutedL2Smem {
  uint8_t b[3][kChunkRows * 128];  // 3 KB
  uint2 w[2][9 * 128];             // 18 KB
  uint8_t ds[2][9 * 64];           // 1,152 B
};

struct alignas(1024) SharedL2Smem {
  uint8_t a[2][64 * 128];          // 16 KB
  uint8_t b[3][kTileRows * 128];   // 3..9 KB
};

template <int Slots>
__global__ __launch_bounds__(128, 3) void SharedW2Kernel(const __grid_constant__ MoeKernelArgs a) {
  __shared__ SharedL2Smem s;
  const int tile = blockIdx.x;  // 0..79
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int row0 = 2 * (lane & 3);
  const int n_base = tile * 64;
  const int ws_row = tile * 2 + (warp >> 1);

  auto load_sw2 = [&](int st, int blk128) {
    const int k_off = blk128 * 128;
    const int rem_vecs = (blk128 < 2) ? 8 : 2;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int vec = t + v * 128;
      const int r = vec >> 3, c = vec & 7;
      uint4 *dst = reinterpret_cast<uint4 *>(s.a[st]) + (vec ^ (r & 7));
      if (c < rem_vecs)
        Copy16(dst, a.sw2 + size_t(n_base + r) * kRInter + k_off + c * 16);
      else
        *dst = make_uint4(0, 0, 0, 0);
    }
  };
  // Preload stage 0 weights BEFORE waiting on SharedW13!
  load_sw2(0, 0);
  asm volatile("cp.async.commit_group;" ::: "memory");
  DSV41_PDL_WAIT();

  for (int blk128 = 0; blk128 < 3; ++blk128) {
    const int k_off = blk128 * 128;
    const int rem_vecs = (blk128 < 2) ? 8 : 2;
    for (int vec = t; vec < kTileRows * 8; vec += 128) {
      const int r = vec >> 3, c = vec & 7;
      uint4 *dst = reinterpret_cast<uint4 *>(s.b[blk128]) + (vec ^ (r & 7));
      if (r < kRows && c < rem_vecs)
        Copy16(dst, a.shq + size_t(r) * kRInter + k_off + c * 16);
      else
        *dst = make_uint4(0, 0, 0, 0);
    }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  load_sw2(1, 1);
  asm volatile("cp.async.commit_group;" ::: "memory");

  float total[kTileAcc] = {};
  for (int blk128 = 0; blk128 < 3; ++blk128) {
    const int st = blk128 & 1;
    if (blk128 < 2)
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    else
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    const int blk32 = blk128 * 4;
    const int active_k32 = (blk128 < 2) ? 4 : 1;
    uint32_t ws_packed = 0;
    uint32_t xs_packed[kTileRows / 4];
    for (int kk = 0; kk < active_k32; ++kk)
      ws_packed |= uint32_t(a.sw2s[size_t(ws_row) * 9 + blk32 + kk]) << (kk * 8);
#pragma unroll
    for (int r = 0; r < kTileRows / 4; ++r) {
      const int row = row0 + (r & 1) + ((r >> 1) << 3);
      uint32_t v = 0;
      if (row < kRows) {
        for (int kk = 0; kk < active_k32; ++kk)
          v |= uint32_t(a.shs[size_t(row) * 9 + blk32 + kk]) << (kk * 8);
      }
      xs_packed[r] = v;
    }

    const uint64_t ad = NativeDescriptor(s.a[st]);
    const uint64_t bd = NativeDescriptor(s.b[blk128]);
    float acc0[kTileAcc], acc1[kTileAcc];
    auto fold = [&](const float (&acc)[kTileAcc], int kk) {
      const float wsf = ScaleValue(static_cast<uint8_t>((ws_packed >> (kk * 8)) & 0xFFu));
      float rs[kTileRows / 4];
#pragma unroll
      for (int r = 0; r < kTileRows / 4; ++r)
        rs[r] = wsf * ScaleValue(static_cast<uint8_t>((xs_packed[r] >> (kk * 8)) & 0xFFu));
#pragma unroll
      for (int j = 0; j < kTileAcc; ++j)
        total[j] = fmaf(acc[j], rs[(j & 1) + ((j >> 2) << 1)], total[j]);
    };
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    if (active_k32 == 4) {
      RowMmaSS<kTileAcc, 0>(acc0, ad, bd);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      RowMmaSS<kTileAcc, 0>(acc1, ad + 2, bd + 2);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      RowWaitN<kTileAcc, 1>(acc0);
      fold(acc0, 0);
      RowMmaSS<kTileAcc, 0>(acc0, ad + 4, bd + 4);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      RowWaitN<kTileAcc, 1>(acc1);
      fold(acc1, 1);
      RowMmaSS<kTileAcc, 0>(acc1, ad + 6, bd + 6);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      RowWaitN<kTileAcc, 1>(acc0);
      fold(acc0, 2);
      RowWaitN<kTileAcc, 0>(acc1);
      fold(acc1, 3);
    } else {
      RowMmaSS<kTileAcc, 0>(acc0, ad, bd);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      RowWaitN<kTileAcc, 0>(acc0);
      fold(acc0, 0);
    }
    __syncthreads();
    if (blk128 == 0) {
      load_sw2(0, 2);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  }

#pragma unroll
  for (int j = 0; j < kTileAcc; ++j) {
    const int row = AccRow(lane, j);
    if (row < kRows) {
      const int col = n_base + AccCol(warp, lane, j);
      a.partial[(size_t(row) * Slots + (Slots - 1)) * kHid + col] = __float2bfloat16_rn(total[j]);
    }
  }
}

template <int Slots>
__global__ __launch_bounds__(128, 8) void ExpertL2Kernel(const __grid_constant__ MoeKernelArgs a) {
  DSV41_PDL_WAIT();
  __shared__ RoutedL2Smem s;
  __shared__ MoeChunkDesc s_cd;  // In SMEM -> 0 bytes local stack!
  __shared__ __align__(8) uint64_t s_mbar[2];
  __shared__ int s_task;

  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;

  const int total_tasks = a.plan->l2_routed_tasks;
  const int tpt = a.plan->l2_tiles_per_task;
  const int tasks_per_chunk = kL2Tiles / tpt;
  const int d0_idx = warp * 16 + (lane >> 2);
  const int d1_idx = d0_idx + 8;
  const int lr0 = 2 * (lane & 3);

  if (t == 0) {
    MbarInit(&s_mbar[0], 1u);
    MbarInit(&s_mbar[1], 1u);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  uint32_t phase_mask = 0u;

  const uint64_t bd0 = NativeDescriptor(s.b[0]);
  const uint64_t bd1 = NativeDescriptor(s.b[1]);
  const uint64_t bd2 = NativeDescriptor(s.b[2]);
  constexpr uint32_t kW2Bytes = 9u * 128u * sizeof(uint2);   // 9,216 B
  constexpr uint32_t kD2Bytes = 9u * 64u * sizeof(uint8_t);  // 576 B

  int loaded_chunk = -1;
  float hs0 = 0.0f, hs1 = 0.0f;
  int r0_src = -1, r1_src = -1, r0_slot = -1, r1_slot = -1;

  while (true) {
    if (t == 0) {
      s_task = cuda::atomic_ref<int, cuda::thread_scope_device>(a.plan->l2_next_task)
                   .fetch_add(1, cuda::memory_order_relaxed);
    }
    __syncthreads();
    const int task = s_task;
    if (task >= total_tasks) break;

    const int chunk = task / tasks_per_chunk;
    const int tile_start = (task % tasks_per_chunk) * tpt;

    if (chunk != loaded_chunk) {
      loaded_chunk = chunk;
      if (t < 16) {
        reinterpret_cast<int *>(&s_cd)[t] = reinterpret_cast<const int *>(a.chunks + chunk)[t];
      }
      __syncthreads();
      const int cnt = s_cd.count;
#pragma unroll
      for (int blk128 = 0; blk128 < 3; ++blk128) {
        const int k_off = blk128 * 128;
        const int rem_vecs = (blk128 < 2) ? 8 : 2;
        if (t < 64) {
          const int lr = t >> 3, c = t & 7;
          uint4 *dst = reinterpret_cast<uint4 *>(s.b[blk128]) + (t ^ (lr & 7));
          if (lr < cnt && c < rem_vecs)
            *dst = __ldg(reinterpret_cast<const uint4 *>(
                a.hq + (size_t(chunk) * kChunkRows + lr) * kRInter + k_off + c * 16));
          else
            *dst = make_uint4(0, 0, 0, 0);
        }
      }
      hs0 = (lr0 < cnt) ? __ldg(a.hs + size_t(chunk) * kChunkRows + lr0) : 0.0f;
      hs1 = (lr0 + 1 < cnt) ? __ldg(a.hs + size_t(chunk) * kChunkRows + lr0 + 1) : 0.0f;
      r0_src  = (lr0 < cnt)     ? int(s_cd.rows[lr0])     : -1;
      r1_src  = (lr0 + 1 < cnt) ? int(s_cd.rows[lr0 + 1]) : -1;
      r0_slot = (lr0 < cnt)     ? int(s_cd.slots[lr0])    : -1;
      r1_slot = (lr0 + 1 < cnt) ? int(s_cd.slots[lr0 + 1]): -1;
      __syncthreads();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }

    const int expert = s_cd.expert;

    auto issue_tile_tma = [&](int st, int tile_id) {
      if (t == 0) {
        MbarExpectTx(&s_mbar[st], kW2Bytes + kD2Bytes);
        TmaCopy1D(s.w[st], a.w2 + (size_t(expert) * kL2Tiles + tile_id) * 9 * 128, kW2Bytes, &s_mbar[st]);
        TmaCopy1D(s.ds[st], a.d2 + (size_t(expert) * kL2Tiles + tile_id) * 9 * 64, kD2Bytes, &s_mbar[st]);
      }
    };

    issue_tile_tma(0, tile_start);
    if (tpt > 1) issue_tile_tma(1, tile_start + 1);

    for (int ti = 0; ti < tpt; ++ti) {
      const int tile = tile_start + ti;
      const int st = ti & 1;
      MbarWait(&s_mbar[st], static_cast<int>((phase_mask >> st) & 1u));
      phase_mask ^= (1u << st);

      const int r0_col = tile * 64 + warp * 16 + (lane >> 2);
      const int r1_col = r0_col + 8;
      const float wn0 = __ldg(a.n2 + size_t(expert) * kHid + r0_col);
      const float wn1 = __ldg(a.n2 + size_t(expert) * kHid + r1_col);

      float acc[kChunkAcc] = {};
      uint32_t a0_e, a1_e, a2_e, a3_e;
      uint32_t a0_o, a1_o, a2_o, a3_o;

      auto expand_kk = [&](int kk, uint32_t &a0, uint32_t &a1, uint32_t &a2, uint32_t &a3) {
        const uint2 pw = s.w[st][kk * 128 + t];
        const uint8_t d0 = s.ds[st][kk * 64 + d0_idx];
        const uint8_t d1 = s.ds[st][kk * 64 + d1_idx];
        Expand8Fp4ToFp8(pw.x, d0, a0, a2);
        Expand8Fp4ToFp8(pw.y, d1, a1, a3);
      };

      expand_kk(0, a0_e, a1_e, a2_e, a3_e);
      RowFence(acc);
      asm volatile("wgmma.fence.sync.aligned;" : "+r"(a0_e), "+r"(a1_e), "+r"(a2_e), "+r"(a3_e) :: "memory");
      RowMmaRS<kChunkAcc, 0>(acc, a0_e, a1_e, a2_e, a3_e, bd0);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");

#pragma unroll
      for (int kk = 1; kk < 9; ++kk) {
        const uint64_t bd = ((kk < 4) ? bd0 : ((kk < 8) ? bd1 : bd2)) + (kk & 3) * 2;
        if (kk & 1) {
          expand_kk(kk, a0_o, a1_o, a2_o, a3_o);
          asm volatile("wgmma.fence.sync.aligned;" : "+r"(a0_o), "+r"(a1_o), "+r"(a2_o), "+r"(a3_o) :: "memory");
          RowMmaRS<kChunkAcc, 1>(acc, a0_o, a1_o, a2_o, a3_o, bd);
        } else {
          expand_kk(kk, a0_e, a1_e, a2_e, a3_e);
          asm volatile("wgmma.fence.sync.aligned;" : "+r"(a0_e), "+r"(a1_e), "+r"(a2_e), "+r"(a3_e) :: "memory");
          RowMmaRS<kChunkAcc, 1>(acc, a0_e, a1_e, a2_e, a3_e, bd);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        RowWaitN<kChunkAcc, 1>(acc);
      }

      if (ti + 2 < tpt) {
        __syncthreads();
        issue_tile_tma(st, tile + 2);
      }

      RowWaitN<kChunkAcc, 0>(acc);

      if (r0_src >= 0) {
        const size_t base0 = (size_t(r0_src) * Slots + r0_slot) * kHid;
        a.partial[base0 + r0_col] = __float2bfloat16_rn(acc[0] * (hs0 * wn0));
        a.partial[base0 + r1_col] = __float2bfloat16_rn(acc[2] * (hs0 * wn1));
      }
      if (r1_src >= 0) {
        const size_t base1 = (size_t(r1_src) * Slots + r1_slot) * kHid;
        a.partial[base1 + r0_col] = __float2bfloat16_rn(acc[1] * (hs1 * wn0));
        a.partial[base1 + r1_col] = __float2bfloat16_rn(acc[3] * (hs1 * wn1));
      }
    }
    __syncthreads();
  }
  DSV41_PDL_TRIGGER();
}

}  // namespace nexrt::dsv41_flash

using namespace nexrt::dsv41_flash;

extern "C" int PackMxfp4Wgmma(const void *raw_w, const void *raw_s,
                              void *out_w, void *out_delta_s, float *out_row_norm,
                              int n_exp, int n, int k, cudaStream_t stream) {
  if (!raw_w || !raw_s || !out_w || !out_delta_s || !out_row_norm || (n % 64) != 0 || (k % 32) != 0)
    return cudaErrorInvalidValue;
  const dim3 grid(n / 64, k / 32, n_exp);
  PackMxfp4WgmmaKernel<<<grid, 128, 0, stream>>>(
      static_cast<const uint8_t *>(raw_w), static_cast<const uint8_t *>(raw_s),
      static_cast<uint2 *>(out_w), static_cast<uint8_t *>(out_delta_s), out_row_norm,
      n_exp, n, k);
  return cudaGetLastError();
}

extern "C" int MoeRouterAndPlan(const void *x_bf16, const void *gate_w, const float *gate_bias,
                                float *router_parts, int32_t *topk_ids, float *topk_weights,
                                void *chunks, void *plan, void *rxq, float *rxs,
                                int n_exp, int topk, cudaStream_t stream) {
  if ((n_exp != 384 && n_exp != 128) || (topk != 6 && topk != 3)) return cudaErrorInvalidValue;
  auto rc = DSV41_LAUNCH_PDL(RouterWgmmaKernel, dim3(n_exp / 64, kRouterSplits), dim3(128), 0, stream,
                             static_cast<const __nv_bfloat16 *>(x_bf16),
                             static_cast<const __nv_bfloat16 *>(gate_w),
                             router_parts, n_exp);
  if (rc != cudaSuccess) return rc;
  if (n_exp == 384 && topk == 6) {
    return DSV41_LAUNCH_PDL((RouterReduceTopKAndPlanKernel<384, 6>), dim3(kRows), dim3(384), 0, stream,
                            router_parts, gate_bias, static_cast<const __nv_bfloat16 *>(x_bf16),
                            topk_ids, topk_weights, static_cast<MoeChunkDesc *>(chunks),
                            static_cast<MoePlan *>(plan), static_cast<uint8_t *>(rxq), rxs);
  }
  return DSV41_LAUNCH_PDL((RouterReduceTopKAndPlanKernel<128, 3>), dim3(kRows), dim3(128), 0, stream,
                          router_parts, gate_bias, static_cast<const __nv_bfloat16 *>(x_bf16),
                          topk_ids, topk_weights, static_cast<MoeChunkDesc *>(chunks),
                          static_cast<MoePlan *>(plan), static_cast<uint8_t *>(rxq), rxs);
}

extern "C" int MoeRunShared(const MoeKernelArgs *args, int slots, cudaStream_t stream) {
  if (!args || (slots != 7 && slots != 4)) return cudaErrorInvalidValue;
  auto rc = DSV41_LAUNCH_PDL(SharedW13Kernel, dim3(kL1Tiles * 5), dim3(128), 0, stream, *args);
  if (rc != cudaSuccess) return rc;
  if (slots == 7)
    return DSV41_LAUNCH_PDL((SharedW2Kernel<7>), dim3(kL2Tiles), dim3(128), 0, stream, *args);
  return DSV41_LAUNCH_PDL((SharedW2Kernel<4>), dim3(kL2Tiles), dim3(128), 0, stream, *args);
}

extern "C" int MoeRunRouted(const MoeKernelArgs *args, int slots, cudaStream_t stream) {
  if (!args || (slots != 7 && slots != 4)) return cudaErrorInvalidValue;
  // Pure Routed: L1 = 6 CTAs/SM (792 CTAs), L2 = 8 CTAs/SM (1056 CTAs @ 43 regs!)
  auto rc = DSV41_LAUNCH_PDL(ExpertL1Kernel, dim3(792), dim3(128), 0, stream, *args);
  if (rc != cudaSuccess) return rc;
  if (slots == 7)
    return DSV41_LAUNCH_PDL((ExpertL2Kernel<7>), dim3(1056), dim3(128), 0, stream, *args);
  return DSV41_LAUNCH_PDL((ExpertL2Kernel<4>), dim3(1056), dim3(128), 0, stream, *args);
}

extern "C" int MoeRunExperts(const MoeKernelArgs *args, int slots, cudaStream_t stream) {
  auto rc = MoeRunShared(args, slots, stream);
  if (rc != cudaSuccess) return rc;
  return MoeRunRouted(args, slots, stream);
}
