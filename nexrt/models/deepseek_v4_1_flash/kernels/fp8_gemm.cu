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

// Ultra-fast SM90a [32, 32] UE8M0 FP8 WGMMA projection library for DeepSeek-V4.1-Flash-1017.
// Features:
// 1. Double-buffered K32 WGMMA (scale_d=0) overlapping FP32 E8M0 scale fold with next Tensor Core step.
// 2. Zero warp divergence on N32 weight scales (warps 0-1 -> N-block 0, warps 2-3 -> N-block 1).
// 3. Unified support for K = 288 (9*32), 1024, 1280, 4096, 5120, 6144, 15360 and arbitrary N % 64 == 0.
// 4. Optional fused epilogue RoPE(64) for wq_b (no separate Q-norm/RoPE kernel!).
// 5. Direct SMEM-coalesced NVLS multimem.st WoBPublish5120 (160 CTAs, 0 NCCL all-reduces!).
// 6. Fast BF16 Split-K projection for compressor / indexer.weights_proj / wk / head.

#include "common.cuh"
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace cg = cooperative_groups;

namespace nexrt::dsv41_flash {

// ============================================================================
// 1. Warp-level exact per-32 UE8M0 FP8 activation quantization (0 smem, 0 sync)
// ============================================================================
__global__ void Quantize32E8M0Kernel(const __nv_bfloat16 *__restrict__ x,
                                     uint8_t *__restrict__ q,
                                     uint8_t *__restrict__ s,
                                     int rows, int k) {
  DSV41_PDL_ENTER();
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int blocks_per_row = k >> 5;
  const int total_warps = rows * blocks_per_row;
  if (warp_id >= total_warps) return;
  const int row = warp_id / blocks_per_row;
  const int blk = warp_id % blocks_per_row;
  const int idx = row * k + (blk << 5) + lane;
  const float val = __bfloat162float(x[idx]);
  uint8_t e = 0;
  q[idx] = WarpQuantize32Fp8(val, e);
  if (lane == 0) s[row * blocks_per_row + blk] = e;
}

// ============================================================================
// 2. General Double-Buffered [32, 32] UE8M0 FP8 WGMMA (N % 64 == 0, K % 32 == 0)
//    Each CTA computes N_tile = 64 over a K-split [k0_blk32 .. k1_blk32).
//    - If K_splits == 1: writes BF16 directly to `out` (with optional fused RoPE!).
//    - If K_splits >  1: writes 1 already-scaled FP32 partial per split to `parts`.
// ============================================================================
struct alignas(1024) GemmK32Smem {
  static constexpr int kStages = 3;
  uint8_t a[kStages][64 * 128];
  uint8_t b[kStages][kTileRows * 128];
};

// Apply 4 K32 WGMMAs on one K128 stage with double-buffered accumulators overlapping
// Tensor Core execution (kk+1) with FP32 E8M0 scale folding (kk).
template <int ActiveK32, typename PrefetchFn>
__device__ __forceinline__ void RunK128Stage(
    float (&total)[kTileAcc],
    const uint8_t *smem_a,
    const uint8_t *smem_b,
    uint32_t ws_packed,
    const uint32_t (&xs_packed)[kTileRows / 4],
    int lane,
    PrefetchFn &&prefetch_next) {
  const uint64_t ad = NativeDescriptor(smem_a);
  const uint64_t bd = NativeDescriptor(smem_b);
  float acc0[kTileAcc], acc1[kTileAcc];

  auto fold_acc = [&](const float (&acc)[kTileAcc], int kk) {
    const float wsf = ScaleValue(static_cast<uint8_t>((ws_packed >> (kk * 8)) & 0xFFu));
    float row_scale[kTileRows / 4];
#pragma unroll
    for (int r = 0; r < kTileRows / 4; ++r) {
      const uint8_t xe = static_cast<uint8_t>((xs_packed[r] >> (kk * 8)) & 0xFFu);
      row_scale[r] = wsf * ScaleValue(xe);
    }
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int ridx = (j & 1) + ((j >> 2) << 1);
      total[j] = fmaf(acc[j], row_scale[ridx], total[j]);
    }
  };

  if constexpr (ActiveK32 == 1) {
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    RowMmaSS<kTileAcc, 0>(acc0, ad, bd);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    prefetch_next();
    RowWaitN<kTileAcc, 0>(acc0);
    fold_acc(acc0, 0);
  } else {
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    RowMmaSS<kTileAcc, 0>(acc0, ad, bd);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");

    if constexpr (ActiveK32 >= 2) {
      RowMmaSS<kTileAcc, 0>(acc1, ad + 2, bd + 2);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr (ActiveK32 == 2) prefetch_next();
      RowWaitN<kTileAcc, 1>(acc0);
      fold_acc(acc0, 0);
    }

    if constexpr (ActiveK32 >= 3) {
      RowMmaSS<kTileAcc, 0>(acc0, ad + 4, bd + 4);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      if constexpr (ActiveK32 == 3) prefetch_next();
      RowWaitN<kTileAcc, 1>(acc1);
      fold_acc(acc1, 1);
    }

    if constexpr (ActiveK32 >= 4) {
      RowMmaSS<kTileAcc, 0>(acc1, ad + 6, bd + 6);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      // Overlap next disjoint stage's HBM3e cp.async with final 2 WGMMA waits & scale folds!
      prefetch_next();
      RowWaitN<kTileAcc, 1>(acc0);
      fold_acc(acc0, 2);
      RowWaitN<kTileAcc, 0>(acc1);
      fold_acc(acc1, 3);
    } else if constexpr (ActiveK32 == 3) {
      RowWaitN<kTileAcc, 0>(acc0);
      fold_acc(acc0, 2);
    } else {
      RowWaitN<kTileAcc, 0>(acc1);
      fold_acc(acc1, 1);
    }
  }
}

template <bool DirectOut, bool ApplyRope64>
__global__ __launch_bounds__(128, 3) void DenseK32Kernel(
    const uint8_t *__restrict__ x,
    const uint8_t *__restrict__ xs,
    const uint8_t *__restrict__ w,
    const uint8_t *__restrict__ ws,
    float *__restrict__ parts,
    __nv_bfloat16 *__restrict__ out,
    const float2 *__restrict__ rope_cos_sin,  // [kRows, 32] if ApplyRope64
    int n, int k, int k_splits) {
  __shared__ GemmK32Smem smem;

  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int tile = blockIdx.x;
  const int split = blockIdx.y;

  const int k_blks32 = k >> 5;
  const int k_blks128 = (k + 127) >> 7;  // ceil(K / 128)
  const int blks_per_split = (k_blks128 + k_splits - 1) / k_splits;
  const int b_start = split * blks_per_split;
  const int b_end = min(b_start + blks_per_split, k_blks128);
  if (b_start >= b_end) {
    if constexpr (!DirectOut) {
      const size_t split_base = size_t(split) * kRows * n;
      const int n_base_z = tile * 64;
#pragma unroll
      for (int j = 0; j < kTileAcc; ++j) {
        const int row = AccRow(lane, j);
        if (row < kRows) {
          parts[split_base + size_t(row) * n + n_base_z + AccCol(warp, lane, j)] = 0.0f;
        }
      }
    }
    DSV41_PDL_TRIGGER();
    return;
  }

  const int n_base = tile * 64;
  const int ws_row = tile * 2 + (warp >> 1);  // warp-uniform N32 block!
  const int row0 = 2 * (lane & 3);

  auto load_weight = [&](int st, int blk128) {
    const int k_off = blk128 * 128;
    const bool full = (k_off + 128 <= k);
    if (full) {
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const int vec = t + v * 128;
        const int r = vec >> 3, c = vec & 7;
        Copy16(reinterpret_cast<uint4 *>(smem.a[st]) + (vec ^ (r & 7)),
               w + size_t(n_base + r) * k + k_off + c * 16);
      }
    } else {
      const int rem_vecs = (k - k_off) >> 4;
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const int vec = t + v * 128;
        const int r = vec >> 3, c = vec & 7;
        uint4 *dst = reinterpret_cast<uint4 *>(smem.a[st]) + (vec ^ (r & 7));
        if (c < rem_vecs)
          Copy16(dst, w + size_t(n_base + r) * k + k_off + c * 16);
        else
          *dst = make_uint4(0, 0, 0, 0);
      }
    }
  };

  auto load_act = [&](int st, int blk128, const uint8_t *x_ptr) {
    const int k_off = blk128 * 128;
    const bool full = (k_off + 128 <= k);
    const int rem_vecs = full ? 8 : ((k - k_off) >> 4);
    for (int vec = t; vec < kTileRows * 8; vec += 128) {
      const int r = vec >> 3, c = vec & 7;
      uint4 *dst = reinterpret_cast<uint4 *>(smem.b[st]) + (vec ^ (r & 7));
      if (r < kRows && c < rem_vecs)
        Copy16(dst, x_ptr + size_t(r) * k + k_off + c * 16);
      else
        *dst = make_uint4(0, 0, 0, 0);
    }
  };

  // Preload first stage weights BEFORE griddepcontrol.wait to overlap with predecessor!
  load_weight(0, b_start);
  asm volatile("cp.async.commit_group;" ::: "memory");
  DSV41_PDL_WAIT();
  const uint8_t *x_live = x;
  const uint8_t *xs_live = xs;
  asm volatile("" : "+l"(x_live), "+l"(xs_live) :: "memory");

  load_act(0, b_start, x_live);
  asm volatile("cp.async.commit_group;" ::: "memory");

  constexpr int kStages = GemmK32Smem::kStages;
  const int n_steps = b_end - b_start;
  for (int s = 1; s < min(kStages - 1, n_steps); ++s) {
    load_weight(s, b_start + s);
    load_act(s, b_start + s, x_live);
    asm volatile("cp.async.commit_group;" ::: "memory");
  }

  float total[kTileAcc] = {};

  for (int step = 0; step < n_steps; ++step) {
    const int blk128 = b_start + step;
    const int st = step % kStages;
    const int next_step = step + (kStages - 1);
    if (step == 0 && n_steps > 1)
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    else if (step + 1 < n_steps)
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    else
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    // Load 4 E8M0 weight scales & 4 E8M0 act scales per row for this K128 block.
    const int blk32 = blk128 * 4;
    const int active_k32 = min(4, k_blks32 - blk32);
    uint32_t ws_packed = 0;
    uint32_t xs_packed[kTileRows / 4];
    if (active_k32 == 4 && ((blk32 & 3) == 0) && ((k_blks32 & 3) == 0)) {
      ws_packed = *reinterpret_cast<const uint32_t *>(ws + size_t(ws_row) * k_blks32 + blk32);
#pragma unroll
      for (int r = 0; r < kTileRows / 4; ++r) {
        const int row = row0 + (r & 1) + ((r >> 1) << 3);
        xs_packed[r] = row < kRows
            ? *reinterpret_cast<const uint32_t *>(xs_live + size_t(row) * k_blks32 + blk32)
            : 0u;
      }
    } else {
      for (int kk = 0; kk < active_k32; ++kk)
        ws_packed |= uint32_t(ws[size_t(ws_row) * k_blks32 + blk32 + kk]) << (kk * 8);
#pragma unroll
      for (int r = 0; r < kTileRows / 4; ++r) {
        const int row = row0 + (r & 1) + ((r >> 1) << 3);
        uint32_t v = 0;
        if (row < kRows) {
          for (int kk = 0; kk < active_k32; ++kk)
            v |= uint32_t(xs_live[size_t(row) * k_blks32 + blk32 + kk]) << (kk * 8);
        }
        xs_packed[r] = v;
      }
    }

    auto prefetch_next = [&]() {
      if (next_step < n_steps) {
        const int nst = next_step % kStages;
        load_weight(nst, b_start + next_step);
        load_act(nst, b_start + next_step, x_live);
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
    if (active_k32 == 4) {
      RunK128Stage<4>(total, smem.a[st], smem.b[st], ws_packed, xs_packed, lane, prefetch_next);
    } else if (active_k32 == 1) {
      RunK128Stage<1>(total, smem.a[st], smem.b[st], ws_packed, xs_packed, lane, prefetch_next);
    } else if (active_k32 == 2) {
      RunK128Stage<2>(total, smem.a[st], smem.b[st], ws_packed, xs_packed, lane, prefetch_next);
    } else {
      RunK128Stage<3>(total, smem.a[st], smem.b[st], ws_packed, xs_packed, lane, prefetch_next);
    }
    __syncthreads();
  }

  // Trigger immediate successor ONLY at epilogue (optimal 1-hop SM90 PDL, zero SM flooding!)
  DSV41_PDL_TRIGGER();
  // Epilogue
  if constexpr (DirectOut) {
    if constexpr (ApplyRope64) {
      // wq_b [rows, 8, 512]: N_tile = 64 means tiles with (tile & 7) == 7 own cols [448..511] (RoPE tail)!
      const bool is_rope_tile = ((tile & 7) == 7);
      if (is_rope_tile) {
        // Adjacent columns (2*d, 2*d+1) are held by lane and lane^4!
        // Because col = warp*16 + lane/4 + ((j%4)/2)*8:
        // lane/4 gives 0..7; (lane^4)/4 flips bit 0 of col (even <-> odd pair)!
#pragma unroll
        for (int j = 0; j < kTileAcc; ++j) {
          const int row = AccRow(lane, j);
          const int local_c = AccCol(warp, lane, j);  // 0..63 within the 64-dim RoPE slice
          const float v0 = total[j];
          const float partner = __shfl_xor_sync(0xffffffffu, v0, 4);
          if (row < kRows) {
            const float2 cs = rope_cos_sin[row * 32 + (local_c >> 1)];
            const float res = (local_c & 1) ? (partner * cs.y + v0 * cs.x)
                                            : (v0 * cs.x - partner * cs.y);
            out[size_t(row) * n + n_base + local_c] = __float2bfloat16_rn(res);
          }
        }
        return;
      }
    }
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j);
      if (row < kRows) {
        const int col = n_base + AccCol(warp, lane, j);
        out[size_t(row) * n + col] = __float2bfloat16_rn(total[j]);
      }
    }
  } else {
    // Write 1 already-scaled FP32 partial per K-split
    const size_t split_base = size_t(split) * kRows * n;
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j);
      if (row < kRows) {
        const int col = n_base + AccCol(warp, lane, j);
        parts[split_base + size_t(row) * n + col] = total[j];
      }
    }
  }
}

// ============================================================================
// 2b. Wave V41-9C: SM90 Hardware Cluster-Fused K-Split FP8 WGMMA!
//     Eliminates ALL split-K parts HBM traffic + ALL SplitFold/Rope64/Quant32 launches!
//     - wq_b (N=4096, K=1280): KSplits=2 (128 CTAs 1-wave) or 5 (320 CTAs), inline RoPE64!
//     - wo_a (N=1024, K=4096): KSplits=8 (128 CTAs 1-wave), inline per-32 UE8M0 FP8 quant!
// ============================================================================
template <int KSplits, bool ApplyRope64, bool Quant32Out>
__global__ __cluster_dims__(KSplits, 1, 1) __launch_bounds__(128, 3) void DenseK32ClusterKernel(
    const uint8_t *__restrict__ x,
    const uint8_t *__restrict__ xs,
    const uint8_t *__restrict__ w,
    const uint8_t *__restrict__ ws,
    __nv_bfloat16 *__restrict__ out,
    uint8_t *__restrict__ out_q,
    uint8_t *__restrict__ out_s,
    const float2 *__restrict__ rope_cos_sin,
    int n, int k) {
  __shared__ GemmK32Smem smem;
  const auto cluster = cg::this_cluster();
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int tile = blockIdx.x / KSplits;
  const int split = cluster.block_rank();

  const int k_blks32 = k >> 5;
  const int k_blks128 = k >> 7;
  const int n_steps = k_blks128 / KSplits;
  const int b_start = split * n_steps;
  const int n_base = tile * 64;
  const int ws_row = tile * 2 + (warp >> 1);
  const int row0 = 2 * (lane & 3);

  auto load_weight = [&](int st, int blk128) {
    const int k_off = blk128 * 128;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int vec = t + v * 128;
      const int r = vec >> 3, c = vec & 7;
      Copy16(reinterpret_cast<uint4 *>(smem.a[st]) + (vec ^ (r & 7)),
             w + size_t(n_base + r) * k + k_off + c * 16);
    }
  };
  auto load_act = [&](int st, int blk128, const uint8_t *x_ptr) {
    const int k_off = blk128 * 128;
    for (int vec = t; vec < kTileRows * 8; vec += 128) {
      const int r = vec >> 3, c = vec & 7;
      uint4 *dst = reinterpret_cast<uint4 *>(smem.b[st]) + (vec ^ (r & 7));
      if (r < kRows)
        Copy16(dst, x_ptr + size_t(r) * k + k_off + c * 16);
      else
        *dst = make_uint4(0, 0, 0, 0);
    }
  };

  load_weight(0, b_start);
  asm volatile("cp.async.commit_group;" ::: "memory");
  DSV41_PDL_WAIT();
  const uint8_t *x_live = x;
  const uint8_t *xs_live = xs;
  asm volatile("" : "+l"(x_live), "+l"(xs_live) :: "memory");

  load_act(0, b_start, x_live);
  asm volatile("cp.async.commit_group;" ::: "memory");

  constexpr int kStages = GemmK32Smem::kStages;
  for (int s = 1; s < min(kStages - 1, n_steps); ++s) {
    load_weight(s, b_start + s);
    load_act(s, b_start + s, x_live);
    asm volatile("cp.async.commit_group;" ::: "memory");
  }

  float total[kTileAcc] = {};
#pragma unroll 1
  for (int step = 0; step < n_steps; ++step) {
    const int blk128 = b_start + step;
    const int st = step % kStages;
    const int next_step = step + (kStages - 1);
    if (step + 1 < n_steps)
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    else
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    const int blk32 = blk128 * 4;
    const uint32_t ws_packed = *reinterpret_cast<const uint32_t *>(ws + size_t(ws_row) * k_blks32 + blk32);
    uint32_t xs_packed[kTileRows / 4];
#pragma unroll
    for (int r = 0; r < kTileRows / 4; ++r) {
      const int row = row0 + (r & 1) + ((r >> 1) << 3);
      xs_packed[r] = row < kRows
          ? *reinterpret_cast<const uint32_t *>(xs_live + size_t(row) * k_blks32 + blk32)
          : 0u;
    }
    auto prefetch_next = [&]() {
      if (next_step < n_steps) {
        const int nst = next_step % kStages;
        load_weight(nst, b_start + next_step);
        load_act(nst, b_start + next_step, x_live);
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
    RunK128Stage<4>(total, smem.a[st], smem.b[st], ws_packed, xs_packed, lane, prefetch_next);
    __syncthreads();
  }

  // Stage partials into free smem.a[0] (kRows <= 32 -> <= 8 KB exact!)
  float *s_ep = reinterpret_cast<float *>(smem.a[0]);
#pragma unroll
  for (int j = 0; j < kTileAcc; ++j) {
    const int row = AccRow(lane, j);
    if (row < kRows) {
      s_ep[row * 64 + AccCol(warp, lane, j)] = total[j];
    }
  }
  cluster.sync();
  DSV41_PDL_TRIGGER();

  // 2 row-groups of 64 threads (2 warps = two 32-elem blocks!), parallel across all KSplits CTAs!
  const int grp = t >> 6;       // 0 or 1
  const int local_c = t & 63;   // 0..63 == (warp&1)*32 + lane
  const int half32 = warp & 1;
  const bool is_rope_tile = ApplyRope64 && ((tile & 7) == 7);

  for (int row = split + grp * KSplits; row < kRows; row += 2 * KSplits) {
    float val = 0.0f;
#pragma unroll
    for (int rk = 0; rk < KSplits; ++rk) {
      val += *cluster.map_shared_rank(&s_ep[row * 64 + local_c], rk);
    }
    if constexpr (Quant32Out) {
      const float bf = __bfloat162float(__float2bfloat16_rn(val));
      uint8_t e = 0;
      const uint8_t qv = WarpQuantize32Fp8(bf, e);
      out_q[size_t(row) * n + n_base + local_c] = qv;
      if (lane == 0) out_s[size_t(row) * (n >> 5) + tile * 2 + half32] = e;
    } else if (is_rope_tile) {
      const float v = __bfloat162float(__float2bfloat16_rn(val));
      const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
      const float2 cs = rope_cos_sin[row * 32 + (local_c >> 1)];
      const float res = (local_c & 1) ? (partner * cs.y + v * cs.x)
                                      : (v * cs.x - partner * cs.y);
      out[size_t(row) * n + n_base + local_c] = __float2bfloat16_rn(res);
    } else {
      out[size_t(row) * n + n_base + local_c] = __float2bfloat16_rn(val);
    }
  }
  asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

// Fast split-K reduction fold: sums `k_splits` scaled FP32 partials -> BF16 (or FP32).
template <bool OutFp32 = false>
__global__ void SplitFoldKernel(const float *__restrict__ parts,
                                void *__restrict__ out,
                                int n, int k_splits) {
  DSV41_PDL_ENTER();
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total_elems = kRows * n;
  if (idx >= total_elems) return;
  float sum = 0.0f;
  const size_t stride = size_t(total_elems);
#pragma unroll 4
  for (int s = 0; s < k_splits; ++s) {
    sum += parts[size_t(s) * stride + idx];
  }
  if constexpr (OutFp32) {
    static_cast<float *>(out)[idx] = sum;
  } else {
    static_cast<__nv_bfloat16 *>(out)[idx] = __float2bfloat16_rn(sum);
  }
}

// ============================================================================
// 3. WoBPublish5120: wo_b [5120, 1024] FP8 [32,32] -> direct NVLS multimem.st!
//    80 CTAs (N_tile = 64) OR 160 CTAs (N_tile = 32); here 80 CTAs x 2 K-splits?
//    No: 160 CTAs of N_tile=32 would waste half WGMMA unless using RS fragments,
//    OR 80 CTAs of N_tile=64 (full WGMMA, 0 wasted lanes, K=1024 = 8 K128 stages)
//    directly writing 32 BF16x2 pairs per row via multimem.st!
//    Let's benchmark 80 CTAs (full WGMMA SS) vs 160 CTAs (RS) on H200!
// ============================================================================
// Fused Split-K fold + RoPE(64) on cols 448..511 of each 512-dim head (for wq_b k_splits=2 -> 128 CTAs!)
__global__ void SplitFoldRope64Kernel(const float *__restrict__ parts,  // [k_splits, kRows, 4096]
                                      const float2 *__restrict__ rope_cos_sin,  // [kRows, 32]
                                      __nv_bfloat16 *__restrict__ out,  // [kRows, 8, 512]
                                      int k_splits) {
  DSV41_PDL_ENTER();
  // Grid: dim3(kRows, 8), 256 threads/CTA (each thread owns 1 adjacent pair: c0=2*t, c1=2*t+1!)
  const int row = blockIdx.x;
  const int h = blockIdx.y;
  const int t = threadIdx.x;
  const int c0 = t * 2;
  const size_t stride = size_t(kRows) * 4096;
  const size_t off = size_t(row) * 4096 + size_t(h) * 512 + c0;
  float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
  for (int sp = 0; sp < k_splits; ++sp) {
    const float2 v = __ldg(reinterpret_cast<const float2 *>(parts + size_t(sp) * stride + off));
    s0 += v.x;
    s1 += v.y;
  }
  if (c0 >= 448) {
    const float v0 = __bfloat162float(__float2bfloat16_rn(s0));
    const float v1 = __bfloat162float(__float2bfloat16_rn(s1));
    const float2 cs = rope_cos_sin[row * 32 + ((c0 - 448) >> 1)];
    s0 = v0 * cs.x - v1 * cs.y;
    s1 = v0 * cs.y + v1 * cs.x;
  }
  DSV41_PDL_TRIGGER();
  out[off] = __float2bfloat16_rn(s0);
  out[off + 1] = __float2bfloat16_rn(s1);
}

// Fused Split-K fold + per-32 UE8M0 FP8 quantization (for wo_a k_splits=8 -> eliminates SplitFold + Quant32!)
__global__ void SplitFoldQuant32Kernel(const float *__restrict__ parts,  // [k_splits, kRows, N]
                                       uint8_t *__restrict__ out_q,      // [kRows, N]
                                       uint8_t *__restrict__ out_s,      // [kRows, N/32]
                                       int n, int k_splits) {
  DSV41_PDL_ENTER();
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int blks = n >> 5;
  if (warp_id >= kRows * blks) return;
  const int row = warp_id / blks;
  const int blk = warp_id % blks;
  const size_t stride = size_t(kRows) * n;
  const size_t idx = size_t(row) * n + (blk << 5) + lane;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  int sp = 0;
  for (; sp + 3 < k_splits; sp += 4) {
    a0 += __ldg(parts + size_t(sp) * stride + idx);
    a1 += __ldg(parts + size_t(sp + 1) * stride + idx);
    a2 += __ldg(parts + size_t(sp + 2) * stride + idx);
    a3 += __ldg(parts + size_t(sp + 3) * stride + idx);
  }
  float sum = (a0 + a1) + (a2 + a3);
  for (; sp < k_splits; ++sp) sum += __ldg(parts + size_t(sp) * stride + idx);
  const float bf = __bfloat162float(__float2bfloat16_rn(sum));
  uint8_t e = 0;
  const uint8_t qv = WarpQuantize32Fp8(bf, e);
  DSV41_PDL_TRIGGER();
  out_q[idx] = qv;
  if (lane == 0) out_s[row * blks + blk] = e;
}

// Fused FrontWqWkv5120: runs wq_a [1280, 5120] (20 tiles) + wkv [512, 5120] (8 tiles)
// in ONE 28 x 10 = 280-CTA grid (2.1 CTAs/SM -> 2x HBM3e latency hiding!), 4 K128 blocks/split!
__global__ __launch_bounds__(128, 3) void FrontWqWkv5120Kernel(
    const uint8_t *__restrict__ x,
    const uint8_t *__restrict__ xs,
    const uint8_t *__restrict__ wqa_w,
    const uint8_t *__restrict__ wqa_s,
    const uint8_t *__restrict__ wkv_w,
    const uint8_t *__restrict__ wkv_s,
    float *__restrict__ parts_wqa,  // [10, kRows, 1280]
    float *__restrict__ parts_wkv   // [10, kRows, 512]
) {
  __shared__ GemmK32Smem smem;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int g_tile = blockIdx.x;  // 0..27 (0..19 = wq_a, 20..27 = wkv)
  const int split = blockIdx.y;   // 0..9  (4 K128 blocks/split -> 40 K128 = 5120 exact!)
  const bool is_wkv = (g_tile >= 20);
  const int tile = is_wkv ? (g_tile - 20) : g_tile;
  const uint8_t *w = is_wkv ? wkv_w : wqa_w;
  const uint8_t *ws = is_wkv ? wkv_s : wqa_s;
  const int n = is_wkv ? kHeadDim : kQLora;
  float *parts = is_wkv ? parts_wkv : parts_wqa;

  constexpr int kBlksPerSplit = 4;  // 4 * 128 = 512 -> 10 * 512 = 5120!
  constexpr int kK32 = kHid / 32;   // 160
  const int b_start = split * kBlksPerSplit;
  const int n_base = tile * 64;
  const int ws_row = tile * 2 + (warp >> 1);
  const int row0 = 2 * (lane & 3);

  auto load_weight = [&](int st, int blk128) {
    const int k_off = blk128 * 128;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int vec = t + v * 128;
      const int r = vec >> 3, c = vec & 7;
      Copy16(reinterpret_cast<uint4 *>(smem.a[st]) + (vec ^ (r & 7)),
             w + size_t(n_base + r) * kHid + k_off + c * 16);
    }
  };
  auto load_act = [&](int st, int blk128, const uint8_t *x_ptr) {
    const int k_off = blk128 * 128;
    for (int vec = t; vec < kTileRows * 8; vec += 128) {
      const int r = vec >> 3, c = vec & 7;
      uint4 *dst = reinterpret_cast<uint4 *>(smem.b[st]) + (vec ^ (r & 7));
      if (r < kRows)
        Copy16(dst, x_ptr + size_t(r) * kHid + k_off + c * 16);
      else
        *dst = make_uint4(0, 0, 0, 0);
    }
  };

  load_weight(0, b_start);
  asm volatile("cp.async.commit_group;" ::: "memory");
  DSV41_PDL_WAIT();
  const uint8_t *x_live = x;
  const uint8_t *xs_live = xs;
  asm volatile("" : "+l"(x_live), "+l"(xs_live) :: "memory");
  load_act(0, b_start, x_live);
  asm volatile("cp.async.commit_group;" ::: "memory");
  load_weight(1, b_start + 1);
  load_act(1, b_start + 1, x_live);
  asm volatile("cp.async.commit_group;" ::: "memory");

  constexpr int kStages = GemmK32Smem::kStages;
  float total[kTileAcc] = {};
#pragma unroll 1
  for (int step = 0; step < kBlksPerSplit; ++step) {
    const int blk128 = b_start + step;
    const int st = step % kStages;
    if (step + 1 < kBlksPerSplit)
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    else
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    const int blk32 = blk128 * 4;
    const uint32_t ws_packed = *reinterpret_cast<const uint32_t *>(ws + size_t(ws_row) * kK32 + blk32);
    uint32_t xs_packed[kTileRows / 4];
#pragma unroll
    for (int r = 0; r < kTileRows / 4; ++r) {
      const int row = row0 + (r & 1) + ((r >> 1) << 3);
      xs_packed[r] = row < kRows
          ? *reinterpret_cast<const uint32_t *>(xs_live + size_t(row) * kK32 + blk32)
          : 0u;
    }
    auto prefetch_next = [&]() {
      const int nxt = step + (kStages - 1);
      if (nxt < kBlksPerSplit) {
        const int nst = nxt % kStages;
        load_weight(nst, b_start + nxt);
        load_act(nst, b_start + nxt, x_live);
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
    RunK128Stage<4>(total, smem.a[st], smem.b[st], ws_packed, xs_packed, lane, prefetch_next);
    __syncthreads();
  }

  DSV41_PDL_TRIGGER();
  const size_t split_base = size_t(split) * kRows * n;
#pragma unroll
  for (int j = 0; j < kTileAcc; ++j) {
    const int row = AccRow(lane, j);
    if (row < kRows) {
      const int col = n_base + AccCol(warp, lane, j);
      parts[split_base + size_t(row) * n + col] = total[j];
    }
  }
}

__global__ __launch_bounds__(128, 3) void WoBPublish5120Kernel(
    const uint8_t *__restrict__ x,
    const uint8_t *__restrict__ xs,
    const uint8_t *__restrict__ w,
    const uint8_t *__restrict__ ws,
    __nv_bfloat162 *__restrict__ local_out,
    uint64_t multicast_base,
    uint32_t *__restrict__ published_epochs,
    int rank) {
  __shared__ GemmK32Smem smem;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int tile = blockIdx.x;  // 0..79 (80 * 64 = 5120)
  const int n_base = tile * 64;
  const int ws_row = tile * 2 + (warp >> 1);
  const int row0 = 2 * (lane & 3);
  constexpr int K = 1024;
  constexpr int kBlks32 = K / 32;  // 32
  constexpr int kBlks128 = K / 128;  // 8
  constexpr int kStages = GemmK32Smem::kStages;

  auto load_w = [&](int st, int blk128) {
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int vec = t + v * 128;
      const int r = vec >> 3, c = vec & 7;
      Copy16(reinterpret_cast<uint4 *>(smem.a[st]) + (vec ^ (r & 7)),
             w + size_t(n_base + r) * K + blk128 * 128 + c * 16);
    }
  };
  auto load_x = [&](int st, int blk128, const uint8_t *x_ptr) {
    for (int vec = t; vec < kTileRows * 8; vec += 128) {
      const int r = vec >> 3, c = vec & 7;
      uint4 *dst = reinterpret_cast<uint4 *>(smem.b[st]) + (vec ^ (r & 7));
      if (r < kRows)
        Copy16(dst, x_ptr + size_t(r) * K + blk128 * 128 + c * 16);
      else
        *dst = make_uint4(0, 0, 0, 0);
    }
  };

  load_w(0, 0);
  asm volatile("cp.async.commit_group;" ::: "memory");
  DSV41_PDL_WAIT();
  const uint8_t *x_live = x;
  const uint8_t *xs_live = xs;
  asm volatile("" : "+l"(x_live), "+l"(xs_live) :: "memory");
  load_x(0, 0, x_live);
  asm volatile("cp.async.commit_group;" ::: "memory");
  load_w(1, 1);
  load_x(1, 1, x_live);
  asm volatile("cp.async.commit_group;" ::: "memory");

  float total[kTileAcc] = {};
#pragma unroll 1
  for (int blk128 = 0; blk128 < kBlks128; ++blk128) {
    const int st = blk128 % kStages;
    if (blk128 + 1 < kBlks128)
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    else
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    const int blk32 = blk128 * 4;
    const uint32_t ws_packed = *reinterpret_cast<const uint32_t *>(ws + size_t(ws_row) * kBlks32 + blk32);
    uint32_t xs_packed[kTileRows / 4];
#pragma unroll
    for (int r = 0; r < kTileRows / 4; ++r) {
      const int row = row0 + (r & 1) + ((r >> 1) << 3);
      xs_packed[r] = row < kRows
          ? *reinterpret_cast<const uint32_t *>(xs_live + size_t(row) * kBlks32 + blk32)
          : 0u;
    }

    auto prefetch_next = [&]() {
      const int nxt = blk128 + (kStages - 1);
      if (nxt < kBlks128) {
        const int nst = nxt % kStages;
        load_w(nst, nxt);
        load_x(nst, nxt, x_live);
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    };
    RunK128Stage<4>(total, smem.a[st], smem.b[st], ws_packed, xs_packed, lane, prefetch_next);
    __syncthreads();
  }

  // Stage kRows x 32 BF16x2 pairs into free smem.a[0] for 100% coalesced 128-bit multimem.st.v4.f32 bursts!
  // CRITICAL: Fire DSV41_PDL_TRIGGER() AFTER fence.proxy.alias so TpLlInbox does NOT spin-thrash NVLink during publish!
  __shared__ uint32_t s_pub;
  if (t == 0) {
    uint32_t &saved = published_epochs[tile];
    uint32_t pub = saved + 1u;
    if (pub == 0u) pub = 2u;
    saved = s_pub = pub;
  }
  __nv_bfloat162 *s_out = reinterpret_cast<__nv_bfloat162 *>(smem.a[0]);
#pragma unroll
  for (int j = 0; j < kTileAcc; ++j) {
    const int row = AccRow(lane, j);
    const int local_c = AccCol(warp, lane, j);  // 0..63
    const float next_val = __shfl_down_sync(0xffffffffu, total[j], 4);
    if (row < kRows && ((local_c & 1) == 0)) {
      s_out[row * 32 + (local_c >> 1)] = __floats2bfloat162_rn(total[j], next_val);
    }
  }
  __syncthreads();

  const uint32_t pub = s_pub;
  constexpr int kPairs = kHid / 2;  // 2560
  const size_t plane_rank_off = size_t((((pub - 1u) & 1u) * 8 + rank) * kRows) * kPairs;
  const int base_pair = tile * 32;
  const int total_quads = kRows * 16;  // 16 quads (= 32 BF16x2 pairs) per row!
  const uint2 *s_out2 = reinterpret_cast<const uint2 *>(s_out);
  for (int qidx = t; qidx < total_quads; qidx += 128) {
    const int r = qidx >> 4;
    const int lq = qidx & 15;
    const uint2 u2 = s_out2[qidx];
    const size_t pair_idx = size_t(r) * kPairs + base_pair + (lq << 1);
    if (local_out) {
      reinterpret_cast<uint2 *>(local_out)[pair_idx >> 1] = u2;
    }
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(multicast_base + (plane_rank_off + pair_idx) * 8),
                    "r"(u2.x), "r"(pub), "r"(u2.y), "r"(pub) : "memory");
  }
  asm volatile("fence.proxy.alias;" ::: "memory");
  DSV41_PDL_TRIGGER();
}

// ============================================================================
// 4. Hopper BF16 WGMMA Split-K GEMM (m64n{8,16,24}k16, 4-stage 128B swizzle!)
//    Drives lm_head [16160, 5120] at ~4+ TB/s (~40 us vs 200 us scalar mma.sync!),
//    plus compressor wkv/wgate [512, 5120], indexer.weights_proj [32, 5120], wk [128, 512]!
// ============================================================================
struct alignas(1024) Bf16WgmmaSmem {
  static constexpr int kStages = 4;
  __nv_bfloat16 a[kStages][64 * 64];         // 64 rows x 64 BF16 = 128B/row = 8 KB/stage
  __nv_bfloat16 b[kStages][kTileRows * 64];  // kTileRows x 64 BF16 = 1..3 KB/stage
};

template <bool DirectOut, bool OutFp32>
__global__ __launch_bounds__(128, 3) void Bf16SplitKernel(
    const __nv_bfloat16 *__restrict__ x,
    const __nv_bfloat16 *__restrict__ w,
    float *__restrict__ parts,
    void *__restrict__ out,
    int n, int k, int k_splits) {
  __shared__ Bf16WgmmaSmem smem;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int tile = blockIdx.x;
  const int split = blockIdx.y;
  const int n_base = tile * 64;

  const int k_blks64 = k >> 6;  // K / 64 (always exact for K=512, 5120!)
  const int blks_per_split = (k_blks64 + k_splits - 1) / k_splits;
  const int b0 = split * blks_per_split;
  const int b1 = min(b0 + blks_per_split, k_blks64);
  if (b0 >= b1) {
    if constexpr (!DirectOut) {
      const size_t split_base = size_t(split) * kRows * n;
#pragma unroll
      for (int j = 0; j < kTileAcc; ++j) {
        const int row = AccRow(lane, j);
        const int col = n_base + AccCol(warp, lane, j);
        if (row < kRows && col < n) parts[split_base + size_t(row) * n + col] = 0.0f;
      }
    }
    DSV41_PDL_TRIGGER();
    return;
  }

  auto load_w = [&](int st, int blk64) {
    const int k_off = blk64 * 64;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int vec = t + v * 128;  // 0..511 (64 rows x 8 uint4 = 512 uint4!)
      const int r = vec >> 3, c = vec & 7;
      uint4 *dst = reinterpret_cast<uint4 *>(smem.a[st]) + (vec ^ (r & 7));
      if (n_base + r < n)
        Copy16(dst, w + size_t(n_base + r) * k + k_off + c * 8);
      else
        *dst = make_uint4(0, 0, 0, 0);
    }
  };

  auto load_x = [&](int st, int blk64, const __nv_bfloat16 *x_ptr) {
    const int k_off = blk64 * 64;
    for (int vec = t; vec < kTileRows * 8; vec += 128) {
      const int r = vec >> 3, c = vec & 7;
      uint4 *dst = reinterpret_cast<uint4 *>(smem.b[st]) + (vec ^ (r & 7));
      if (r < kRows)
        Copy16(dst, x_ptr + size_t(r) * k + k_off + c * 8);
      else
        *dst = make_uint4(0, 0, 0, 0);
    }
  };

  // Preload first weight stage before PDL wait!
  load_w(0, b0);
  asm volatile("cp.async.commit_group;" ::: "memory");
  DSV41_PDL_WAIT();
  const __nv_bfloat16 *x_live = x;
  asm volatile("" : "+l"(x_live) :: "memory");
  load_x(0, b0, x_live);
  asm volatile("cp.async.commit_group;" ::: "memory");

  constexpr int kStages = Bf16WgmmaSmem::kStages;
  const int n_steps = b1 - b0;
  for (int s = 1; s < min(kStages - 1, n_steps); ++s) {
    load_w(s, b0 + s);
    load_x(s, b0 + s, x_live);
    asm volatile("cp.async.commit_group;" ::: "memory");
  }

  float acc[kTileAcc] = {};
  for (int step = 0; step < n_steps; ++step) {
    const int st = step % kStages;
    const int rem_prefetched = min(kStages - 1, n_steps - step) - 1;
    if (rem_prefetched >= 2)
      asm volatile("cp.async.wait_group 2;" ::: "memory");
    else if (rem_prefetched == 1)
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    else
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

    const uint64_t ad = NativeDescriptor(smem.a[st]);
    const uint64_t bd = NativeDescriptor(smem.b[st]);
    RowFence(acc);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      RowMmaBf16SS<kTileAcc, 1>(acc, ad + kk * 2, bd + kk * 2);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");

    // Issue next stage load BEFORE waiting on current WGMMA (st_next != st)!
    const int nxt = step + (kStages - 1);
    if (nxt < n_steps) {
      const int nst = nxt % kStages;
      load_w(nst, b0 + nxt);
      load_x(nst, b0 + nxt, x_live);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }

    RowWaitN<kTileAcc, 0>(acc);
    __syncthreads();
  }

  DSV41_PDL_TRIGGER();
  const size_t split_base = DirectOut ? 0 : (size_t(split) * kRows * n);
#pragma unroll
  for (int j = 0; j < kTileAcc; ++j) {
    const int row = AccRow(lane, j);
    const int col = n_base + AccCol(warp, lane, j);
    if (row < kRows && col < n) {
      const size_t idx = size_t(row) * n + col;
      if constexpr (DirectOut) {
        if constexpr (OutFp32)
          static_cast<float *>(out)[idx] = acc[j];
        else
          static_cast<__nv_bfloat16 *>(out)[idx] = __float2bfloat16_rn(acc[j]);
      } else {
        parts[split_base + idx] = acc[j];
      }
    }
  }
}

}  // namespace nexrt::dsv41_flash

using namespace nexrt::dsv41_flash;

extern "C" int Quantize32E8M0(const void *x, void *q, void *s, int rows, int k, cudaStream_t stream) {
  if (!x || !q || !s || rows <= 0 || k <= 0 || (k & 31)) return cudaErrorInvalidValue;
  const int warps = rows * (k >> 5);
  const int threads = 256;
  const int grid = (warps * 32 + threads - 1) / threads;
  return DSV41_LAUNCH_PDL(Quantize32E8M0Kernel, dim3(grid), dim3(threads), 0, stream,
                          static_cast<const __nv_bfloat16 *>(x),
                          static_cast<uint8_t *>(q),
                          static_cast<uint8_t *>(s), rows, k);
}

extern "C" int DenseK32(const void *x, const void *xs, const void *w, const void *ws,
                        float *parts, void *out, const void *rope_cos_sin,
                        int n, int k, int k_splits, int out_fp32, cudaStream_t stream) {
  if (!x || !xs || !w || !ws || !out || n <= 0 || (n % 64) != 0 || k <= 0 || (k % 32) != 0 || k_splits < 1)
    return cudaErrorInvalidValue;
  const dim3 grid(n / 64, k_splits);
  if (k_splits == 1 && !out_fp32) {
    if (rope_cos_sin) {
      return DSV41_LAUNCH_PDL((DenseK32Kernel<true, true>), grid, dim3(128), 0, stream,
                              static_cast<const uint8_t *>(x), static_cast<const uint8_t *>(xs),
                              static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(ws),
                              nullptr, static_cast<__nv_bfloat16 *>(out),
                              static_cast<const float2 *>(rope_cos_sin), n, k, 1);
    }
    return DSV41_LAUNCH_PDL((DenseK32Kernel<true, false>), grid, dim3(128), 0, stream,
                            static_cast<const uint8_t *>(x), static_cast<const uint8_t *>(xs),
                            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(ws),
                            nullptr, static_cast<__nv_bfloat16 *>(out), nullptr, n, k, 1);
  }
  if (!parts) return cudaErrorInvalidValue;
  // Wave V41-9C: SM90 Hardware Cluster(5) fused K-split (wq_b + RoPE64, idx_wqb -> 0 parts HBM, 0 fold launch!)
  if (!out_fp32 && k_splits == 5 && (k % 640) == 0 && kRows <= 32) {
    if (rope_cos_sin && n == 4096) {
      return DSV41_LAUNCH_PDL((DenseK32ClusterKernel<5, true, false>), dim3((n / 64) * 5), dim3(128), 0, stream,
                              static_cast<const uint8_t *>(x), static_cast<const uint8_t *>(xs),
                              static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(ws),
                              static_cast<__nv_bfloat16 *>(out), nullptr, nullptr,
                              static_cast<const float2 *>(rope_cos_sin), n, k);
    }
    if (!rope_cos_sin) {
      return DSV41_LAUNCH_PDL((DenseK32ClusterKernel<5, false, false>), dim3((n / 64) * 5), dim3(128), 0, stream,
                              static_cast<const uint8_t *>(x), static_cast<const uint8_t *>(xs),
                              static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(ws),
                              static_cast<__nv_bfloat16 *>(out), nullptr, nullptr, nullptr, n, k);
    }
  }
  auto rc = DSV41_LAUNCH_PDL((DenseK32Kernel<false, false>), grid, dim3(128), 0, stream,
                             static_cast<const uint8_t *>(x), static_cast<const uint8_t *>(xs),
                             static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(ws),
                             parts, nullptr, nullptr, n, k, k_splits);
  if (rc != cudaSuccess) return rc;
  if (rope_cos_sin && n == 4096 && !out_fp32) {
    return DSV41_LAUNCH_PDL(SplitFoldRope64Kernel, dim3(kRows, 8), dim3(256), 0, stream,
                            parts, static_cast<const float2 *>(rope_cos_sin),
                            static_cast<__nv_bfloat16 *>(out), k_splits);
  }
  const int fold_grid = (kRows * n + 255) / 256;
  if (out_fp32)
    return DSV41_LAUNCH_PDL((SplitFoldKernel<true>), dim3(fold_grid), dim3(256), 0, stream, parts, out, n, k_splits);
  return DSV41_LAUNCH_PDL((SplitFoldKernel<false>), dim3(fold_grid), dim3(256), 0, stream, parts, out, n, k_splits);
}

extern "C" int DenseK32Cluster(const void *x, const void *xs, const void *w, const void *ws,
                               void *out, void *out_q, void *out_s, const void *rope_cos_sin,
                               int n, int k, int k_splits, int quant32_out, cudaStream_t stream) {
  if (!x || !xs || !w || !ws || (n % 64) != 0 || (k % (128 * k_splits)) != 0)
    return cudaErrorInvalidValue;
  const dim3 grid((n / 64) * k_splits);
  auto launch = [&](auto kfn) {
    return DSV41_LAUNCH_PDL(kfn, grid, dim3(128), 0, stream,
                            static_cast<const uint8_t *>(x), static_cast<const uint8_t *>(xs),
                            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(ws),
                            static_cast<__nv_bfloat16 *>(out),
                            static_cast<uint8_t *>(out_q), static_cast<uint8_t *>(out_s),
                            static_cast<const float2 *>(rope_cos_sin), n, k);
  };
  if (quant32_out) {
    if (k_splits == 4) return launch(DenseK32ClusterKernel<4, false, true>);
    if (k_splits == 8) return launch(DenseK32ClusterKernel<8, false, true>);
    return cudaErrorInvalidValue;
  }
  if (rope_cos_sin) {
    if (k_splits == 2) return launch(DenseK32ClusterKernel<2, true, false>);
    if (k_splits == 5) return launch(DenseK32ClusterKernel<5, true, false>);
    return cudaErrorInvalidValue;
  }
  if (k_splits == 2) return launch(DenseK32ClusterKernel<2, false, false>);
  if (k_splits == 4) return launch(DenseK32ClusterKernel<4, false, false>);
  if (k_splits == 5) return launch(DenseK32ClusterKernel<5, false, false>);
  return cudaErrorInvalidValue;
}

extern "C" int FrontWqWkv5120(const void *x, const void *xs,
                              const void *wqa_w, const void *wqa_s,
                              const void *wkv_w, const void *wkv_s,
                              float *parts_wqa, float *parts_wkv, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(FrontWqWkv5120Kernel, dim3(28, 10), dim3(128), 0, stream,
                          static_cast<const uint8_t *>(x), static_cast<const uint8_t *>(xs),
                          static_cast<const uint8_t *>(wqa_w), static_cast<const uint8_t *>(wqa_s),
                          static_cast<const uint8_t *>(wkv_w), static_cast<const uint8_t *>(wkv_s),
                          parts_wqa, parts_wkv);
}

extern "C" int DenseK32Quant32(const void *x, const void *xs, const void *w, const void *ws,
                               float *parts, void *out_q, void *out_s,
                               int n, int k, int k_splits, cudaStream_t stream) {
  // Wave V41-9C: SM90 Hardware Cluster(8) fused K-split + per-32 UE8M0 FP8 quant (wo_a -> 128 CTAs 1-wave!)
  if (k_splits == 16 && (k % 1024) == 0 && (n % 64) == 0 && kRows <= 32) {
    return DSV41_LAUNCH_PDL((DenseK32ClusterKernel<8, false, true>), dim3((n / 64) * 8), dim3(128), 0, stream,
                            static_cast<const uint8_t *>(x), static_cast<const uint8_t *>(xs),
                            static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(ws),
                            nullptr, static_cast<uint8_t *>(out_q), static_cast<uint8_t *>(out_s),
                            nullptr, n, k);
  }
  const dim3 grid(n / 64, k_splits);
  auto rc = DSV41_LAUNCH_PDL((DenseK32Kernel<false, false>), grid, dim3(128), 0, stream,
                             static_cast<const uint8_t *>(x), static_cast<const uint8_t *>(xs),
                             static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(ws),
                             parts, nullptr, nullptr, n, k, k_splits);
  if (rc != cudaSuccess) return rc;
  const int warps = kRows * (n >> 5);
  const int fold_grid = (warps * 32 + 255) / 256;
  return DSV41_LAUNCH_PDL(SplitFoldQuant32Kernel, dim3(fold_grid), dim3(256), 0, stream,
                          parts, static_cast<uint8_t *>(out_q), static_cast<uint8_t *>(out_s),
                          n, k_splits);
}

extern "C" int DenseK32PartsOnly(const void *x, const void *xs, const void *w, const void *ws,
                                 float *parts, int n, int k, int k_splits, cudaStream_t stream) {
  if (!x || !xs || !w || !ws || !parts || n <= 0 || (n % 64) != 0 || k <= 0 || (k % 32) != 0 || k_splits < 1)
    return cudaErrorInvalidValue;
  const dim3 grid(n / 64, k_splits);
  return DSV41_LAUNCH_PDL((DenseK32Kernel<false, false>), grid, dim3(128), 0, stream,
                          static_cast<const uint8_t *>(x), static_cast<const uint8_t *>(xs),
                          static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(ws),
                          parts, nullptr, nullptr, n, k, k_splits);
}

extern "C" int WoBPublish5120(const void *x, const void *xs, const void *w, const void *ws,
                              void *local_out, uint64_t multicast_base, uint32_t *published_epochs,
                              int rank, cudaStream_t stream) {
  if (!x || !xs || !w || !ws || !multicast_base || !published_epochs || rank < 0 || rank >= 8)
    return cudaErrorInvalidValue;
  return DSV41_LAUNCH_PDL(WoBPublish5120Kernel, dim3(80), dim3(128), 0, stream,
                          static_cast<const uint8_t *>(x), static_cast<const uint8_t *>(xs),
                          static_cast<const uint8_t *>(w), static_cast<const uint8_t *>(ws),
                          static_cast<__nv_bfloat162 *>(local_out), multicast_base, published_epochs, rank);
}

extern "C" int Bf16Split(const void *x, const void *w, float *parts, void *out,
                         int n, int k, int k_splits, int out_fp32, cudaStream_t stream) {
  if (!x || !w || !out || n <= 0 || (n % 16) != 0 || k <= 0 || (k % 16) != 0 || k_splits < 1)
    return cudaErrorInvalidValue;
  const dim3 grid((n + 63) / 64, k_splits);
  if (k_splits == 1) {
    if (out_fp32)
      return DSV41_LAUNCH_PDL((Bf16SplitKernel<true, true>), grid, dim3(128), 0, stream,
                              static_cast<const __nv_bfloat16 *>(x), static_cast<const __nv_bfloat16 *>(w),
                              nullptr, out, n, k, 1);
    return DSV41_LAUNCH_PDL((Bf16SplitKernel<true, false>), grid, dim3(128), 0, stream,
                            static_cast<const __nv_bfloat16 *>(x), static_cast<const __nv_bfloat16 *>(w),
                            nullptr, out, n, k, 1);
  }
  if (!parts) return cudaErrorInvalidValue;
  auto rc = DSV41_LAUNCH_PDL((Bf16SplitKernel<false, false>), grid, dim3(128), 0, stream,
                             static_cast<const __nv_bfloat16 *>(x), static_cast<const __nv_bfloat16 *>(w),
                             parts, nullptr, n, k, k_splits);
  if (rc != cudaSuccess) return rc;
  const int fold_grid = (kRows * n + 255) / 256;
  if (out_fp32)
    return DSV41_LAUNCH_PDL((SplitFoldKernel<true>), dim3(fold_grid), dim3(256), 0, stream, parts, out, n, k_splits);
  return DSV41_LAUNCH_PDL((SplitFoldKernel<false>), dim3(fold_grid), dim3(256), 0, stream, parts, out, n, k_splits);
}
