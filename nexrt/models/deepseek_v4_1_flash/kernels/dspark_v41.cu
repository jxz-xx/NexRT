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

// DeepSeek-V4.1-Flash-1017 0-Host-Node DSpark Control, Verify, Commit, Target Taps,
// Persistent TP8 Markov Proposer, and Confidence Head (SM90a).
//
// Compile with -DNEXRT_ROWS=<BS*M> -DNEXRT_BATCH_SIZE=<BS>.
// Supports M in {1, 4, 6, 8} and BS in {1, 2, 3, 4} with zero host synchronization.

#include "common.cuh"
#include <climits>
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace nexrt::dsv41_flash {

constexpr int kM = kRows / kBatchSize;
#ifdef NEXRT_DRAFT_M
constexpr int kDraftM = NEXRT_DRAFT_M;
#else
constexpr int kDraftM = kM > 1 ? (kM - 1) : 0;
#endif
constexpr int kDraftRows = kBatchSize * kDraftM;
constexpr int kVocab = 129280;
constexpr int kVocabShard = 16160;  // 129280 / 8
constexpr int kMarkovRank = 256;
constexpr int kNoiseToken = 128799;
constexpr int kDsparkMaxSpins = 1 << 25;

// Control word indices per request: int32_t ctrl[kBatchSize * 16]
enum CtrlField : int {
  kCtrlSeqLen = 0,       // current start_pos (committed length)
  kCtrlAnchor = 1,       // anchor token at start_pos
  kCtrlGenerated = 2,    // total new tokens emitted so far
  kCtrlBudget = 3,       // max new tokens to generate
  kCtrlDone = 4,         // 0=active, 1=done
  kCtrlAcceptLen = 5,    // accepted count A in current round (1..kM)
  kCtrlRoundIdx = 6,     // round counter
  kCtrlFixedAL = 7,      // 0=natural greedy verify; >0=forced acceptance length for AL=4 benchmark
  kCtrlEosId = 8,        // EOS token id (1)
  kCtrlIgnoreEos = 9,    // 1=ignore EOS
  kCtrlMaxSeqLen = 10,   // max sequence length
  kCtrlBonusTok = 11,    // bonus/next anchor token computed by Verify
  kCtrlOutStride = 12,   // stride in output_tokens buffer per request
  kCtrlError = 13,       // error bitmask
  kCtrlOldSeqLen = 14,   // snapshot of seq_len before AdvanceAndPrepareDraft (for overlapped commits)
};

__device__ __forceinline__ uint64_t SysLoadU64(const uint64_t *p) {
  uint64_t v;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void NvlsStoreU64(uint64_t mc_addr, uint32_t payload, uint32_t epoch) {
  const uint64_t pkt = (uint64_t(epoch) << 32) | payload;
  asm volatile("multimem.st.relaxed.sys.global.u64 [%0], %1;" :: "l"(mc_addr), "l"(pkt) : "memory");
}

__device__ __forceinline__ uint32_t NvlsWaitU32(const uint64_t *p, uint32_t epoch, int *status) {
  for (int i = 0; i < kDsparkMaxSpins; ++i) {
    const uint64_t v = SysLoadU64(p);
    if (static_cast<uint32_t>(v >> 32) == epoch) return static_cast<uint32_t>(v & 0xffffffffu);
    __nanosleep(32);
  }
  if (status) atomicOr(status, 1);
  return 0u;
}

// ============================================================================
// 1. Prepare Target RoPE tables & compact seq_lens[kBatchSize] at start of round
// ============================================================================
__global__ void PrepareTargetRoundKernel(
    const int32_t *__restrict__ ctrl,       // [kBatchSize, 16]
    const float2 *__restrict__ win_freqs,   // [max_pos, 32]
    const float2 *__restrict__ comp_freqs,  // [max_pos, 32]
    const int32_t *__restrict__ tree_depth, // [kRows] or nullptr (linear mode)
    int32_t *__restrict__ seq_lens_out,     // [kBatchSize]
    float2 *__restrict__ target_win_rope,   // [kRows, 32]
    float2 *__restrict__ target_comp_rope   // [kRows, 32]
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;  // 0..kRows-1
  const int lane = threadIdx.x;  // 0..31
  const int b = row / kM;
  const int m = row % kM;
  const int pos = ctrl[b * 16 + kCtrlSeqLen];
  if (m == 0 && lane == 0) seq_lens_out[b] = pos;
  const int depth = tree_depth ? tree_depth[row] : m;
  const int abs_pos = pos + depth;
  target_win_rope[row * 32 + lane] = win_freqs[size_t(abs_pos) * 32 + lane];
  target_comp_rope[row * 32 + lane] = comp_freqs[size_t(abs_pos) * 32 + lane];
}

// ============================================================================
// 2. Local FP32 Logit Argmax + TP8 NVLS Verify + Engram History Update + Draft Seed
//    Stage A: LocalArgmaxF32Kernel -> [kRows] local (max_val, global_idx)
//    Stage B: NvlsVerifyKernel -> 1 CTA (32 threads): exchanges kRows pairs over NVLS,
//             runs greedy verification (or FixedAL), records accepted tokens, updates
//             Engram 3-token history, seeds draft_input_ids & next verify_ids[b, 0]!
// ============================================================================
__global__ void LocalArgmaxF32Kernel(
    const float *__restrict__ logits,  // [kRows, 16160] FP32
    float *__restrict__ max_val,       // [kRows]
    int32_t *__restrict__ max_idx,     // [kRows]
    int rank_offset                    // rank * 16160
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;
  const int t = threadIdx.x;  // 256 threads
  const int lane = t & 31;
  const int warp = t >> 5;
  float bv = -1e38f;
  int bi = 0;
  const float *p = logits + size_t(row) * kVocabShard;
  for (int i = t; i < kVocabShard; i += 256) {
    const float v = p[i];
    if (v > bv) {
      bv = v;
      bi = i;
    }
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, d);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, d);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) {
    sv[warp] = bv;
    si[warp] = bi;
  }
  __syncthreads();
  if (t == 0) {
    float v0 = sv[0];
    int i0 = si[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (sv[w] > v0 || (sv[w] == v0 && si[w] < i0)) {
        v0 = sv[w];
        i0 = si[w];
      }
    }
    max_val[row] = v0;
    max_idx[row] = rank_offset + i0;
  }
}

// Tiny NVLS inbox layout for Verify: [2 planes, 8 ranks, kRows, 2 uint64] (val_bits, idx)
template <bool TreeMode = false>
__global__ void NvlsVerifyKernel(
    const float *__restrict__ local_val,      // [kRows]
    const int32_t *__restrict__ local_idx,    // [kRows]
    const uint64_t *__restrict__ inbox,       // [2 * 8 * kRows * 2]
    uint64_t inbox_mc,
    uint32_t *__restrict__ epoch_ptr,         // [1]
    int rank,
    int *__restrict__ status,
    int32_t *__restrict__ ctrl,               // [kBatchSize, 16]
    const int64_t *__restrict__ verify_ids,   // [kRows] (this round's verified input ids)
    const int32_t *__restrict__ tree_parents, // [kRows] if TreeMode else nullptr
    int32_t *__restrict__ win_path_out,       // [kBatchSize, 8] if TreeMode else nullptr
    const int32_t *__restrict__ token_map,    // [129280] for Engram history update
    int32_t *__restrict__ engram_history,     // [kBatchSize, 3]
    int64_t *__restrict__ output_tokens,      // [kBatchSize, out_stride]
    int64_t *__restrict__ target_pred_out,    // [kRows] global argmax tokens
    int64_t *__restrict__ draft_input_ids,    // [kDraftRows] seeded [bonus, NOISE, ...] (if kDraftM > 0)
    int64_t *__restrict__ next_verify_ids     // [kRows] sets slot 0 = bonus (may alias verify_ids!)
) {
  DSV41_PDL_ENTER();
  const int lane = threadIdx.x;  // 32 threads (1 warp)
  uint32_t ep = 0;
  if (lane == 0) {
    ep = *epoch_ptr + 1u;
    if (ep == 0u) ep = 2u;
    *epoch_ptr = ep;
  }
  ep = __shfl_sync(0xffffffffu, ep, 0);
  const size_t plane = size_t((ep - 1u) & 1u) * 8 * kRows * 2;

  // Publish all kRows pairs (val, idx)
  if (lane < kRows) {
    const size_t base = plane + (size_t(rank) * kRows + lane) * 2;
    NvlsStoreU64(inbox_mc + base * 8, __float_as_uint(local_val[lane]), ep);
    NvlsStoreU64(inbox_mc + (base + 1) * 8, static_cast<uint32_t>(local_idx[lane]), ep);
  }
  asm volatile("fence.proxy.alias;" ::: "memory");
  __syncwarp();

  // Reduce across 8 ranks per row
  __shared__ int64_t s_pred[kRows];
  if (lane < kRows) {
    float bv = local_val[lane];
    int bi = local_idx[lane];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r == rank) continue;
      const size_t base = plane + (size_t(r) * kRows + lane) * 2;
      const float rv = __uint_as_float(NvlsWaitU32(inbox + base, ep, status));
      const int ri = static_cast<int>(NvlsWaitU32(inbox + base + 1, ep, status));
      if (rv > bv || (rv == bv && ri < bi)) {
        bv = rv;
        bi = ri;
      }
    }
    s_pred[lane] = static_cast<int64_t>(bi);
    if (target_pred_out) target_pred_out[lane] = static_cast<int64_t>(bi);
  }
  __syncwarp();

  // Per-request verification & state commit (1 thread per request b = 0..kBatchSize-1)
  __shared__ int s_wpath[kBatchSize][8];
  __shared__ int64_t s_emitted[kBatchSize][8];
  if (lane < kBatchSize) {
    const int b = lane;
    int32_t *c = ctrl + b * 16;
    const int64_t *vid = verify_ids + b * kM;
    const int64_t *pred = s_pred + b * kM;

    if (c[kCtrlDone]) {
      c[kCtrlOldSeqLen] = c[kCtrlSeqLen];
      c[kCtrlAcceptLen] = 0;
      return;
    }
    c[kCtrlOldSeqLen] = c[kCtrlSeqLen];

    int accept = 1;
    const int fixed_al = c[kCtrlFixedAL];
    if constexpr (TreeMode) {
      const int32_t *t_par = tree_parents + b * kM;
      int *wpath = s_wpath[b];
      int64_t *emitted_toks = s_emitted[b];
      wpath[0] = 0;
      emitted_toks[0] = pred[0];

      if (fixed_al > 0) {
        // Walk first available child chain up to fixed_al (guarantees valid ancestor chain!)
        int cur = 0;
        const int max_acc = min(fixed_al, min(kM, kDraftM + 1));
        while (accept < max_acc) {
          int nxt = -1;
          for (int ch = cur + 1; ch < kM; ++ch) {
            if (t_par[ch] == cur) {
              nxt = ch;
              break;
            }
          }
          if (nxt < 0) break;
          wpath[accept] = nxt;
          cur = nxt;
          accept += 1;
        }
        for (int i = 0; i < accept; ++i) {
          emitted_toks[i] = (i + 1 < accept) ? vid[wpath[i + 1]] : pred[wpath[i]];
        }
      } else {
        int cur = 0;
        const int max_acc = min(kM, kDraftM + 1);
        while (accept < max_acc) {
          const int64_t want = pred[cur];
          int match_ch = -1;
          for (int ch = cur + 1; ch < kM; ++ch) {
            if (t_par[ch] == cur && vid[ch] == want) {
              match_ch = ch;
              break;
            }
          }
          if (match_ch < 0) break;
          wpath[accept] = match_ch;
          emitted_toks[accept] = pred[match_ch];
          cur = match_ch;
          accept += 1;
        }
      }

      const int rem = max(0, c[kCtrlBudget] - c[kCtrlGenerated]);
      accept = min(accept, rem);
      const int eos = c[kCtrlEosId];
      const int ignore_eos = c[kCtrlIgnoreEos];
      if (!ignore_eos) {
        for (int i = 0; i < accept; ++i) {
          if (emitted_toks[i] == eos) {
            accept = i + 1;
            break;
          }
        }
      }

      int64_t *out_b = output_tokens + size_t(b) * c[kCtrlOutStride];
      const int gen0 = c[kCtrlGenerated];
      int64_t bonus = vid[0];
      for (int i = 0; i < accept; ++i) {
        const int64_t tok = emitted_toks[i];
        if (out_b) out_b[gen0 + i] = tok;
        if (target_pred_out) target_pred_out[b * kM + i] = tok;
        if (win_path_out) win_path_out[b * 8 + i] = wpath[i];
        bonus = tok;
      }

      c[kCtrlAcceptLen] = accept;
      c[kCtrlBonusTok] = static_cast<int32_t>(bonus);

      if (engram_history && token_map && accept > 0) {
        int32_t *hist = engram_history + b * 3;
        int32_t h[3] = {hist[0], hist[1], hist[2]};
        for (int i = 0; i < accept; ++i) {
          h[0] = h[1];
          h[1] = h[2];
          h[2] = token_map[vid[wpath[i]]];
        }
        hist[0] = h[0];
        hist[1] = h[1];
        hist[2] = h[2];
      }

      if constexpr (kDraftM > 0) {
        if (draft_input_ids) {
          draft_input_ids[b * kDraftM + 0] = bonus;
          for (int i = 1; i < kDraftM; ++i) draft_input_ids[b * kDraftM + i] = kNoiseToken;
        }
      }
      if (next_verify_ids) {
        next_verify_ids[b * kM + 0] = bonus;
      }
    } else {
      if (fixed_al > 0) {
        accept = min(fixed_al, kM);
      } else {
        for (int i = 0; i < kM - 1; ++i) {
          if (pred[i] == vid[i + 1]) {
            accept = i + 2;
          } else {
            break;
          }
        }
      }

      // Clamp to remaining budget & check EOS
      const int rem = max(0, c[kCtrlBudget] - c[kCtrlGenerated]);
      accept = min(accept, rem);
      const int eos = c[kCtrlEosId];
      const int ignore_eos = c[kCtrlIgnoreEos];
      if (!ignore_eos) {
        for (int i = 0; i < accept; ++i) {
          const int64_t emitted = (fixed_al > 0 && i + 1 < accept) ? vid[i + 1] : pred[i];
          if (emitted == eos) {
            accept = i + 1;
            break;
          }
        }
      }

      // Record emitted tokens (positions start_pos+1 .. start_pos+accept)
      int64_t *out_b = output_tokens + size_t(b) * c[kCtrlOutStride];
      const int gen0 = c[kCtrlGenerated];
      int64_t bonus = vid[0];
      for (int i = 0; i < accept; ++i) {
        // In natural mode, pred[i] == vid[i+1] for i < accept-1 and bonus = pred[accept-1].
        // In fixed_al mode (real-draft-token), match SGLang: emit real draft tokens + final pred!
        const int64_t tok = (fixed_al > 0 && i + 1 < accept) ? vid[i + 1] : pred[i];
        if (out_b) out_b[gen0 + i] = tok;
        if (target_pred_out) target_pred_out[b * kM + i] = tok;
        bonus = tok;
      }

      c[kCtrlAcceptLen] = accept;
      c[kCtrlBonusTok] = static_cast<int32_t>(bonus);

      // Update Engram rolling 3-token compressed history with the `accept` committed tokens vid[0..accept-1]
      if (engram_history && token_map && accept > 0) {
        int32_t *hist = engram_history + b * 3;
        int32_t h[3] = {hist[0], hist[1], hist[2]};
        for (int i = 0; i < accept; ++i) {
          h[0] = h[1];
          h[1] = h[2];
          h[2] = token_map[vid[i]];
        }
        hist[0] = h[0];
        hist[1] = h[1];
        hist[2] = h[2];
      }

      // Seed draft input ids & next verify slot 0
      if constexpr (kDraftM > 0) {
        if (draft_input_ids) {
          draft_input_ids[b * kDraftM + 0] = bonus;
          for (int i = 1; i < kDraftM; ++i) draft_input_ids[b * kDraftM + i] = kNoiseToken;
        }
      }
      if (next_verify_ids) {
        next_verify_ids[b * kM + 0] = bonus;
      }
    }
  }
}

// ============================================================================
// 3. Commit Ratio-2 Pending State (L2, L8, L14) for accepted prefix
// ============================================================================
__global__ void CommitRatio2PendingKernel(
    const int32_t *__restrict__ ctrl,      // [kBatchSize, 16]
    const int32_t *__restrict__ win_path,  // [kBatchSize, 8] or nullptr (linear mode)
    const float *__restrict__ wkv_f32,     // [3, kRows, 512]
    const float *__restrict__ wgate_f32,   // [3, kRows, 512]
    float *__restrict__ pending_kv,        // [3, kBatchSize, 512]
    float *__restrict__ pending_sc         // [3, kBatchSize, 512]
) {
  DSV41_PDL_ENTER();
  // Grid: dim3(3, kBatchSize), 256 threads/CTA (2 dims/thread = 512)
  const int src = blockIdx.x;
  const int b = blockIdx.y;
  const int t = threadIdx.x;
  const int32_t *c = ctrl + b * 16;
  const int accept = c[kCtrlAcceptLen];
  if (accept <= 0) return;
  const int new_pos = c[kCtrlOldSeqLen] + accept;
  // If new_pos is odd, the last committed token (at new_pos - 1, even!) is now pending!
  if ((new_pos & 1) == 1) {
    const int win_m = win_path ? win_path[b * 8 + (accept - 1)] : (accept - 1);
    const int src_row = b * kM + win_m;
    const size_t s_off = (size_t(src) * kRows + src_row) * kHeadDim;
    const size_t d_off = (size_t(src) * kBatchSize + b) * kHeadDim;
    pending_kv[d_off + t] = wkv_f32[s_off + t];
    pending_kv[d_off + t + 256] = wkv_f32[s_off + t + 256];
    pending_sc[d_off + t] = wgate_f32[s_off + t];
    pending_sc[d_off + t + 256] = wgate_f32[s_off + t + 256];
  }
}

// ============================================================================
// 3b. In-Place Forward Compaction of Target SWA Rings (40 layers) & Compressed KV/IK (4 sources)
//     Exploits topological invariant: win_path[d] >= d ALWAYS => forward copy NEVER overwrites unread source!
// ============================================================================
__global__ void CompactTreeSwaRingsKernel(
    const int32_t *__restrict__ ctrl,         // [kBatchSize, 16]
    const int32_t *__restrict__ win_path,     // [kBatchSize, 8]
    int kv_bs_stride,                         // shared_kv max_bs (>= kBatchSize)
    __nv_bfloat16 *__restrict__ target_rings  // [40, kv_bs_stride, 144, 512]
) {
  DSV41_PDL_ENTER();
  // Grid: dim3(40, kBatchSize), 64 threads/CTA (64 uint4 = 1024B = 512 BF16 exact!)
  const int layer = blockIdx.x;
  const int b = blockIdx.y;
  const int t = threadIdx.x;
  const int32_t *c = ctrl + b * 16;
  const int accept = c[kCtrlAcceptLen];
  if (accept <= 1) return;  // d=0 always has win_path[0] == 0!
  const int old_seq = c[kCtrlOldSeqLen];
  __nv_bfloat16 *ring = target_rings + (size_t(layer) * kv_bs_stride + b) * kSpecWindowSlots * kHeadDim;

  for (int d = 1; d < accept; ++d) {
    const int u = win_path[b * 8 + d];
    if (u != d) {
      const int src_slot = (old_seq + u) % kSpecWindowSlots;
      const int dst_slot = (old_seq + d) % kSpecWindowSlots;
      const uint4 v = reinterpret_cast<const uint4 *>(ring + size_t(src_slot) * kHeadDim)[t];
      reinterpret_cast<uint4 *>(ring + size_t(dst_slot) * kHeadDim)[t] = v;
    }
    __syncthreads();
  }
}

__global__ void CompactTreeCompKvKernel(
    const int32_t *__restrict__ ctrl,      // [kBatchSize, 16]
    const int32_t *__restrict__ win_path,  // [kBatchSize, 8]
    int kv_bs_stride,                      // shared_kv max_bs (>= kBatchSize)
    int max_comp_cap,
    uint8_t *__restrict__ ckv_data,        // [4, kv_bs_stride, max_comp_cap, 256]
    uint8_t *__restrict__ ckv_scale,       // [4, kv_bs_stride, max_comp_cap, 32]
    uint8_t *__restrict__ ik_data,         // [4, kv_bs_stride, max_comp_cap, 64]
    uint8_t *__restrict__ ik_scale         // [4, kv_bs_stride, max_comp_cap, 4]
) {
  DSV41_PDL_ENTER();
  // Grid: dim3(4, kBatchSize), 64 threads/CTA
  const int src_idx = blockIdx.x;  // 0..2: Ratio=2 (L2,8,14), 3: Ratio=1 (L20)
  const int b = blockIdx.y;
  const int t = threadIdx.x;
  const int32_t *c = ctrl + b * 16;
  const int accept = c[kCtrlAcceptLen];
  if (accept <= 0) return;
  const int old_seq = c[kCtrlOldSeqLen];
  const int ratio = (src_idx < 3) ? 2 : 1;
  const int base_comp = old_seq / ratio;

  const size_t sb = size_t(src_idx) * kv_bs_stride + b;
  uint8_t *cd = ckv_data + sb * max_comp_cap * 256;
  uint8_t *cs = ckv_scale + sb * max_comp_cap * 32;
  uint8_t *id = ik_data + sb * max_comp_cap * 64;
  uint8_t *is = ik_scale + sb * max_comp_cap * 4;

  for (int d = 0; d < accept; ++d) {
    const int abs_pos = old_seq + d;
    if (ratio == 2 && ((abs_pos + 1) & 1) != 0) continue;
    const int u = win_path[b * 8 + d];
    const int src_slot = base_comp + u;
    const int dst_slot = (abs_pos + 1 - ratio) / ratio;
    if (src_slot != dst_slot) {
      if (t < 16) {
        reinterpret_cast<uint4 *>(cd + size_t(dst_slot) * 256)[t] =
            reinterpret_cast<const uint4 *>(cd + size_t(src_slot) * 256)[t];
      }
      if (t < 8) {
        reinterpret_cast<uint32_t *>(cs + size_t(dst_slot) * 32)[t] =
            reinterpret_cast<const uint32_t *>(cs + size_t(src_slot) * 32)[t];
      }
      if (t < 4) {
        reinterpret_cast<uint4 *>(id + size_t(dst_slot) * 64)[t] =
            reinterpret_cast<const uint4 *>(id + size_t(src_slot) * 64)[t];
      }
      if (t == 0) {
        reinterpret_cast<uint32_t *>(is + size_t(dst_slot) * 4)[0] =
            reinterpret_cast<const uint32_t *>(is + size_t(src_slot) * 4)[0];
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// 4. Target Taps Mean + Per-32 UE8M0 FP8 Quantization ([kRows, 15360])
//    Reads L37, L38, L39 attention inputs [kRows, 4, 5120] -> mean(dim=2) -> FP8 [kRows, 15360]
// ============================================================================
__global__ void TargetTapsQuant15360Kernel(
    const __nv_bfloat16 *__restrict__ tap0,  // [kRows, 4, 5120] (L37)
    const __nv_bfloat16 *__restrict__ tap1,  // [kRows, 4, 5120] (L38)
    const __nv_bfloat16 *__restrict__ tap2,  // [kRows, 4, 5120] (L39)
    uint8_t *__restrict__ out_q,             // [kRows, 15360] FP8 E4M3
    uint8_t *__restrict__ out_s              // [kRows, 480]   FP8 E8M0
) {
  DSV41_PDL_ENTER();
  // Grid: dim3(kRows, 60), 256 threads/CTA (8 warps x 32 = 256 cols -> 60 * 256 = 15360 exact!)
  const int row = blockIdx.x;
  const int chunk = blockIdx.y;  // 0..59 (0..19 -> tap0, 20..39 -> tap1, 40..59 -> tap2)
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;

  const int tap_id = chunk / 20;
  const int col = (chunk % 20) * 256 + t;  // 0..5119
  const __nv_bfloat16 *src = (tap_id == 0) ? tap0 : ((tap_id == 1) ? tap1 : tap2);
  const size_t base = size_t(row) * 4 * kHid + col;

  float sum = 0.0f;
#pragma unroll
  for (int g = 0; g < 4; ++g)
    sum += __bfloat162float(src[base + size_t(g) * kHid]);
  const float mean_bf = __bfloat162float(__float2bfloat16_rn(sum * 0.25f));

  uint8_t e = 0;
  const uint8_t qv = WarpQuantize32Fp8(mean_bf, e);
  const int out_col = chunk * 256 + t;
  out_q[size_t(row) * (3 * kHid) + out_col] = qv;
  if (lane == 0) out_s[size_t(row) * 480 + chunk * 8 + warp] = e;
}

// ============================================================================
// 5. Commit Draft Window KV Rings (3 stages x A accepted positions)
// ============================================================================
__global__ void CommitDraftKVKernel(
    const int32_t *__restrict__ ctrl,           // [kBatchSize, 16]
    const int32_t *__restrict__ win_path,       // [kBatchSize, 8] or nullptr (linear mode)
    const __nv_bfloat16 *__restrict__ wkv_out,  // [3, kRows, 512]
    const __nv_bfloat16 *__restrict__ kv_norm,  // [3, 512]
    const float2 *__restrict__ win_freqs,       // [max_pos, 32]
    __nv_bfloat16 *__restrict__ draft_rings     // [3, kBatchSize, 144, 512]
) {
  DSV41_PDL_ENTER();
  // Grid: dim3(3, kM, kBatchSize), 256 threads/CTA (8 warps x 2 blocks of 32 = 512!)
  const int stage = blockIdx.x;
  const int m = blockIdx.y;
  const int b = blockIdx.z;
  const int32_t *c = ctrl + b * 16;
  if (m >= c[kCtrlAcceptLen]) return;

  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int win_m = win_path ? win_path[b * 8 + m] : m;
  const int row = b * kM + win_m;
  const __nv_bfloat16 *src = wkv_out + (size_t(stage) * kRows + row) * kHeadDim;
  const __nv_bfloat16 *nw = kv_norm + size_t(stage) * kHeadDim;

  __shared__ float s_wsq[8];
  __shared__ float s_inv;
  float vals[2];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int col = (warp * 2 + i) * 32 + lane;
    const float v = __bfloat162float(src[col]);
    vals[i] = v;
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

  const int abs_pos = c[kCtrlOldSeqLen] + m;
  const int slot = abs_pos % kSpecWindowSlots;
  __nv_bfloat16 *dst =
      draft_rings + ((size_t(stage) * kBatchSize + b) * kSpecWindowSlots + slot) * kHeadDim;

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int blk = warp * 2 + i;
    const int col = blk * 32 + lane;
    float v = __bfloat162float(__float2bfloat16_rn(__bfloat162float(nw[col]) * (vals[i] * inv)));
    if (blk >= 14) {
      const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
      const int rope_pair = (col - 448) >> 1;
      const float2 cs = win_freqs[size_t(abs_pos) * 32 + rope_pair];
      const float rot = (lane & 1) ? (partner * cs.y + v * cs.x) : (v * cs.x - partner * cs.y);
      v = __bfloat162float(__float2bfloat16_rn(rot));
    }
    // Exact FP8-32 E8M0 QDQ on all 512 dims
    uint8_t e = 0;
    const uint8_t qv = WarpQuantize32Fp8(v, e);
    dst[col] = __float2bfloat16_rn(E4M3ToFloat(qv) * ScaleValue(e));
  }
}

// ============================================================================
// 6. Advance SeqLens/Ctrl & Prepare Draft RoPE for new_seq_len + 0..kDraftM-1
// ============================================================================
__global__ void AdvanceAndPrepareDraftKernel(
    int32_t *__restrict__ ctrl,             // [kBatchSize, 16]
    const float2 *__restrict__ win_freqs,   // [max_pos, 32]
    int32_t *__restrict__ seq_lens_out,     // [kBatchSize]
    float2 *__restrict__ draft_win_rope     // [kDraftRows, 32] (if kDraftM > 0)
) {
  DSV41_PDL_ENTER();
  // Grid: dim3(kBatchSize), 32 threads/CTA
  const int b = blockIdx.x;
  const int lane = threadIdx.x;
  int32_t *c = ctrl + b * 16;

  __shared__ int s_new_pos;
  if (lane == 0) {
    const int accept = c[kCtrlAcceptLen];
    int pos = c[kCtrlSeqLen];
    if (accept > 0) {
      pos += accept;
      c[kCtrlSeqLen] = pos;
      c[kCtrlGenerated] += accept;
      c[kCtrlAnchor] = c[kCtrlBonusTok];
      c[kCtrlRoundIdx] += 1;
      const bool hit_eos = (!c[kCtrlIgnoreEos] && c[kCtrlAnchor] == c[kCtrlEosId]);
      const bool hit_budget = (c[kCtrlGenerated] >= c[kCtrlBudget]);
      const bool hit_max = (pos + kM > c[kCtrlMaxSeqLen]);
      if (hit_eos || hit_budget || hit_max) c[kCtrlDone] = 1;
    }
    seq_lens_out[b] = pos;
    s_new_pos = pos;
  }
  __syncwarp();
  const int new_pos = s_new_pos;
  if constexpr (kDraftM > 0) {
    if (draft_win_rope) {
#pragma unroll
      for (int d = 0; d < kDraftM; ++d) {
        draft_win_rope[(b * kDraftM + d) * 32 + lane] = win_freqs[size_t(new_pos + d) * 32 + lane];
      }
    }
  }
}

// ============================================================================
// 7. Persistent TP8 Markov Autoregressive Head (ALL kDraftM=5 steps in ONE launch!)
//    - 128 resident CTAs on H200 (<= 1 CTA/SM, 128 threads/CTA = 4 warps).
//    - Per step i = 0..kDraftM-1:
//      1. Loads markov_embed[b, 256] directly via NVLink peer pointer for verify_ids[b, i]!
//      2. Streams local markov_head[16160, 256] BF16 ONCE across all BS requests,
//         adds base_logits[b, i, v] (FP32), computes local CTA argmax per b.
//      3. Grid barrier -> CTA 0 reduces 128 CTAs -> NVLS exchange across 8 ranks ->
//         writes winning token to verify_ids[b, i + 1] and advances barrier epoch!
//    - Zero NCCL, zero host sync, ~15 us total for all 5 steps!
// ============================================================================
#if NEXRT_ROWS > NEXRT_BATCH_SIZE
constexpr int kMarkovCtas = 256;  // 2 CTAs/SM across 132 SMs (guaranteed resident: 2*256T=512T, 12KB smem!)

__global__ __launch_bounds__(256, 2) void DraftMarkovPersistentKernel(
    const float *__restrict__ base_logits,      // [kBatchSize, kDraftM, 16160] FP32
    const uintptr_t *__restrict__ embed_peers,  // [8] device ptrs to [16160, 256] BF16
    const __nv_bfloat16 *__restrict__ head_w,   // [16160, 256] BF16 (local shard)
    int64_t *__restrict__ verify_ids,           // [kBatchSize, kM] (reads slot i, writes slot i+1!)
    __nv_bfloat16 *__restrict__ markov_embeds,  // [kBatchSize, kDraftM, 256] BF16 (for ConfidenceHead)
    float *__restrict__ cta_best_v,             // [kMarkovCtas, kBatchSize]
    int32_t *__restrict__ cta_best_i,           // [kMarkovCtas, kBatchSize]
    uint32_t *__restrict__ grid_bar,            // [2]: [0]=arrive_cnt, [1]=release_gen
    const uint64_t *__restrict__ nvls_inbox,    // [2, 8, kBatchSize, 2] uint64
    uint64_t nvls_inbox_mc,
    uint32_t *__restrict__ nvls_epoch,          // [1]
    int rank,
    int *__restrict__ status
) {
  DSV41_PDL_WAIT();
  const int cta = blockIdx.x;  // 0..255
  const int t = threadIdx.x;   // 0..255 (8 warps!)
  const int warp = t >> 5;
  const int lane = t & 31;
  const int rank_offset = rank * kVocabShard;

  const int v_start = (cta * kVocabShard) / kMarkovCtas;
  const int v_end = ((cta + 1) * kVocabShard) / kMarkovCtas;
  const int v_len = v_end - v_start;  // 63 or 64 rows per CTA!

  __shared__ __align__(16) __nv_bfloat16 s_emb[8][kMarkovRank];  // 4 KB (padded to 8 for m16n8k16 B!)
  __shared__ float s_base[kBatchSize][64];  // Coalesced preloaded base_logits!
  __shared__ float s_dot[64][kBatchSize];   // K-half combine scratch (<= 1 KB!)

  for (int b = kBatchSize; b < 8; ++b) s_emb[b][t] = __float2bfloat16(0.0f);

  const int row_tile = warp & 3;            // 0..3 -> rows [row_tile*16 .. row_tile*16+15]
  const int k_half = warp >> 2;             // 0 (dims 0..127) or 1 (dims 128..255)
  const int row_l = lane >> 2;              // 0..7
  const int col_l = (lane & 3) * 2;         // 0, 2, 4, 6
  const int lv0 = row_tile * 16 + row_l;
  const int lv1 = lv0 + 8;
  const bool v0_ok = (lv0 < v_len);
  const bool v1_ok = (lv1 < v_len);
  const uint32_t *w0_u32 = reinterpret_cast<const uint32_t *>(head_w + size_t(v_start + (v0_ok ? lv0 : 0)) * kMarkovRank);
  const uint32_t *w1_u32 = reinterpret_cast<const uint32_t *>(head_w + size_t(v_start + (v1_ok ? lv1 : 0)) * kMarkovRank);
  const uint32_t *e_u32 = reinterpret_cast<const uint32_t *>(s_emb[row_l]);

  uint32_t local_gen = grid_bar[1];

  for (int step = 0; step < kDraftM; ++step) {
    if (step == 0) {
      for (int b = 0; b < kBatchSize; ++b) {
        const int64_t tok = verify_ids[b * kM + 0];
        const int owner = static_cast<int>(tok / kVocabShard);
        const int local_r = static_cast<int>(tok % kVocabShard);
        const __nv_bfloat16 *ep = reinterpret_cast<const __nv_bfloat16 *>(embed_peers[owner]) +
                                  size_t(local_r) * kMarkovRank;
        const __nv_bfloat16 ev = ep[t];
        s_emb[b][t] = ev;
        if (cta == 0 && markov_embeds) {
          markov_embeds[(size_t(b) * kDraftM + 0) * kMarkovRank + t] = ev;
        }
      }
    } else {
      for (int b = 0; b < kBatchSize; ++b) {
        // Coherent load (NOT __ldg!) because CTA 0 wrote markov_embeds in this same kernel launch!
        s_emb[b][t] = markov_embeds[(size_t(b) * kDraftM + step) * kMarkovRank + t];
      }
    }
    // 100% coalesced preload of this CTA's 63-64 base_logits for ALL BS requests (t < 64*kBatchSize <= 256!)
    if (t < kBatchSize * 64) {
      const int b = t >> 6;
      const int lv = t & 63;
      if (lv < v_len)
        s_base[b][lv] = __ldg(base_logits + (size_t(b) * kDraftM + step) * kVocabShard + v_start + lv);
    }
    __syncthreads();

    // Wave V41-9D: Hopper BF16 Tensor Core mma.sync.m16n8k16 (ALL BS=1..4 computed simultaneously in 8 MMAs!)
    float acc[4] = {};
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const int ko_u32 = (k_half * 128 + kk * 16) >> 1;
      const uint32_t a0 = v0_ok ? __ldg(w0_u32 + ko_u32 + (lane & 3)) : 0u;
      const uint32_t a1 = v1_ok ? __ldg(w1_u32 + ko_u32 + (lane & 3)) : 0u;
      const uint32_t a2 = v0_ok ? __ldg(w0_u32 + ko_u32 + (lane & 3) + 4) : 0u;
      const uint32_t a3 = v1_ok ? __ldg(w1_u32 + ko_u32 + (lane & 3) + 4) : 0u;
      const uint32_t b0 = e_u32[ko_u32 + (lane & 3)];
      const uint32_t b1 = e_u32[ko_u32 + (lane & 3) + 4];
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    if (k_half == 0) {
      if (col_l < kBatchSize) {
        s_dot[lv0][col_l] = acc[0];
        s_dot[lv1][col_l] = acc[2];
      }
      if (col_l + 1 < kBatchSize) {
        s_dot[lv0][col_l + 1] = acc[1];
        s_dot[lv1][col_l + 1] = acc[3];
      }
    }
    __syncthreads();
    if (k_half == 1) {
      if (col_l < kBatchSize) {
        s_dot[lv0][col_l] += acc[0];
        s_dot[lv1][col_l] += acc[2];
      }
      if (col_l + 1 < kBatchSize) {
        s_dot[lv0][col_l + 1] += acc[1];
        s_dot[lv1][col_l + 1] += acc[3];
      }
    }
    __syncthreads();

    // Warp-parallel argmax across all 64 rows (1 warp per batch item, 0 extra barriers!)
    if (warp < kBatchSize) {
      const int b = warp;
      float mv = -1e38f;
      int mi = v_start;
      if (lane < v_len) {
        mv = s_base[b][lane] + s_dot[lane][b];
        mi = v_start + lane;
      }
      if (lane + 32 < v_len) {
        const float v2 = s_base[b][lane + 32] + s_dot[lane + 32][b];
        if (v2 > mv) {
          mv = v2;
          mi = v_start + lane + 32;
        }
      }
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mv, d);
        const int oi = __shfl_xor_sync(0xffffffffu, mi, d);
        if (ov > mv || (ov == mv && oi < mi)) {
          mv = ov;
          mi = oi;
        }
      }
      if (lane == 0) {
        cta_best_v[cta * kBatchSize + b] = mv;
        cta_best_i[cta * kBatchSize + b] = rank_offset + mi;
      }
    }
    __syncthreads();

    const uint32_t next_gen = local_gen + 1u;
    if (t == 0) {
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device> arr(grid_bar[0]);
      arr.fetch_add(1u, cuda::memory_order_release);
    }

    if (cta == 0) {
      if (t == 0) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> arr(grid_bar[0]);
        const uint32_t target = next_gen * kMarkovCtas;
        while (arr.load(cuda::memory_order_acquire) < target) {}
      }
      __syncthreads();

      __shared__ float s_rv[8];
      __shared__ int s_ri[8];
      float my_best_v[kBatchSize];
      int my_best_i[kBatchSize];
      for (int b = 0; b < kBatchSize; ++b) {
        float lv = cta_best_v[t * kBatchSize + b];
        int li = cta_best_i[t * kBatchSize + b];
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, lv, d);
          const int oi = __shfl_xor_sync(0xffffffffu, li, d);
          if (ov > lv || (ov == lv && oi < li)) {
            lv = ov;
            li = oi;
          }
        }
        if (lane == 0) {
          s_rv[warp] = lv;
          s_ri[warp] = li;
        }
        __syncthreads();
        if (t == 0) {
          float bv0 = s_rv[0];
          int bi0 = s_ri[0];
#pragma unroll
          for (int w = 1; w < 8; ++w) {
            if (s_rv[w] > bv0 || (s_rv[w] == bv0 && s_ri[w] < bi0)) {
              bv0 = s_rv[w];
              bi0 = s_ri[w];
            }
          }
          my_best_v[b] = bv0;
          my_best_i[b] = bi0;
        }
        __syncthreads();
      }

      if (warp == 0) {
        uint32_t ep = 0;
        if (lane == 0) {
          ep = *nvls_epoch + 1u;
          if (ep == 0u) ep = 2u;
          *nvls_epoch = ep;
        }
        ep = __shfl_sync(0xffffffffu, ep, 0);
        const size_t plane = size_t((ep - 1u) & 1u) * 8 * kBatchSize * 2;
        __shared__ float s_loc_v[kBatchSize];
        __shared__ int s_loc_i[kBatchSize];
        if (lane == 0) {
          for (int b = 0; b < kBatchSize; ++b) {
            s_loc_v[b] = my_best_v[b];
            s_loc_i[b] = my_best_i[b];
          }
        }
        __syncwarp();
        if (lane < kBatchSize) {
          const size_t base = plane + (size_t(rank) * kBatchSize + lane) * 2;
          NvlsStoreU64(nvls_inbox_mc + base * 8, __float_as_uint(s_loc_v[lane]), ep);
          NvlsStoreU64(nvls_inbox_mc + (base + 1) * 8, static_cast<uint32_t>(s_loc_i[lane]), ep);
        }
        asm volatile("fence.proxy.alias;" ::: "memory");
        __syncwarp();
        if (lane < kBatchSize) {
          float bv0 = s_loc_v[lane];
          int bi0 = s_loc_i[lane];
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            if (r == rank) continue;
            const size_t base = plane + (size_t(r) * kBatchSize + lane) * 2;
            const float rv = __uint_as_float(NvlsWaitU32(nvls_inbox + base, ep, status));
            const int ri = static_cast<int>(NvlsWaitU32(nvls_inbox + base + 1, ep, status));
            if (rv > bv0 || (rv == bv0 && ri < bi0)) {
              bv0 = rv;
              bi0 = ri;
            }
          }
          verify_ids[lane * kM + step + 1] = static_cast<int64_t>(bi0);
        }
        __syncwarp();
      }
      __syncthreads();
      // CTA 0 fetches markov_embeds[b, step+1] ONCE over NVLink into local L2 BEFORE releasing grid_bar[1]!
      if (step + 1 < kDraftM && markov_embeds) {
        for (int b = 0; b < kBatchSize; ++b) {
          const int64_t tok = verify_ids[b * kM + step + 1];
          const int owner = static_cast<int>(tok / kVocabShard);
          const int local_r = static_cast<int>(tok % kVocabShard);
          const __nv_bfloat16 *ep = reinterpret_cast<const __nv_bfloat16 *>(embed_peers[owner]) +
                                    size_t(local_r) * kMarkovRank;
          markov_embeds[(size_t(b) * kDraftM + step + 1) * kMarkovRank + t] = ep[t];
        }
        __syncthreads();
      }
      if (t == 0) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> rel(grid_bar[1]);
        rel.store(next_gen, cuda::memory_order_release);
      }
      __syncthreads();
    } else {
      if (t == 0) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> rel(grid_bar[1]);
        while (rel.load(cuda::memory_order_acquire) < next_gen) {}
      }
      __syncthreads();
    }
    local_gen = next_gen;
  }
}

// ============================================================================
// 7b. Exact Full-Vocab (129,280) Beam Best-First Markov Tree Kernel (V2 Ultra-Fast)!
//     - Single-pass multi-batch packing into all 8 columns of mma.sync.m16n8k16:
//       BS=1 -> 8 parents/req (100% exact for N<=8); BS=2 -> 4 parents/req (100% exact for N=6)!
//     - Exact combinatorial bounds: P_max(s) <= N-1-s, K(s) <= N-1-s (cuts N=6 parent-steps 2.6x!).
//     - Zero-bank-conflict s_dot[64][9] + 8-CTA PARALLEL Warp-First 256-CTA Reduce & NVLS Exchange
//       (ONLY 2 __syncthreads() per step instead of 112 sequential barriers in CTA 0!).
// ============================================================================
constexpr int kTreeNvlsStride = 18;  // per column: [m, s, 8x (val, idx)]

__global__ __launch_bounds__(256, 2) void DraftMarkovBeamTreeKernel(
    const float *__restrict__ base_logits,      // [kBatchSize, kDraftM, 16160] FP32
    const uintptr_t *__restrict__ embed_peers,  // [8] device ptrs to [16160, 256] BF16
    const __nv_bfloat16 *__restrict__ head_w,   // [16160, 256] BF16 (local shard)
    int64_t *__restrict__ verify_ids,           // [kBatchSize, kM] (reads slot 0, writes 1..kM-1!)
    int32_t *__restrict__ tree_parents,         // [kBatchSize, kM]
    int32_t *__restrict__ tree_depth,           // [kBatchSize, kM]
    int32_t *__restrict__ tree_anc,             // [kBatchSize, kM, 8]
    uint32_t *__restrict__ tree_mask,           // [kBatchSize, kM]
    __nv_bfloat16 *__restrict__ markov_embeds,  // [kBatchSize, kDraftM, 256] BF16 (optional)
    float *__restrict__ cta_m,                  // [kMarkovCtas, 8]
    float *__restrict__ cta_s,                  // [kMarkovCtas, 8]
    float *__restrict__ cta_top_v,              // [kMarkovCtas, 8, 8]
    int32_t *__restrict__ cta_top_i,            // [kMarkovCtas, 8, 8]
    int32_t *__restrict__ g_edge_tok,           // [kBatchSize, kDraftM, 8, 8] L2 staging
    float *__restrict__ g_edge_lp,              // [kBatchSize, kDraftM, 8, 8] L2 staging
    __nv_bfloat16 *__restrict__ p_emb_buf,      // [8, 256] BF16 (coherent L2 broadcast)
    int32_t *__restrict__ p_cnt_buf,            // [kBatchSize] active parent count per req
    uint32_t *__restrict__ grid_bar,            // [4]: [0]=arrive_cnt, [1]=release_gen, [2]=col_done_cnt
    const uint64_t *__restrict__ nvls_inbox,    // [2, 8, 8, 18] uint64
    uint64_t nvls_inbox_mc,
    uint32_t *__restrict__ nvls_epoch,          // [1] (unused; uses monotonic grid_bar gen!)
    int rank,
    int *__restrict__ status
) {
  DSV41_PDL_WAIT();
  const int cta = blockIdx.x;  // 0..255
  const int t = threadIdx.x;   // 0..255 (8 warps!)
  const int warp = t >> 5;
  const int lane = t & 31;
  const int rank_offset = rank * kVocabShard;

  const int v_start = (cta * kVocabShard) / kMarkovCtas;
  const int v_end = ((cta + 1) * kVocabShard) / kMarkovCtas;
  const int v_len = v_end - v_start;  // 63 or 64 rows per CTA

  constexpr int kMaxD = (kDraftM > 0) ? kDraftM : 1;
  constexpr int kSlotsPerReq = 8 / kBatchSize;  // 8 (BS=1), 4 (BS=2), 2 (BS=3,4)
  constexpr int kWPad = 264;                    // 256 + 8 BF16 -> 528B stride -> 0 bank conflicts!

  // Wave 11: Persistent SMEM head_w (33.8 KB/CTA -> loaded ONCE with coalesced uint4, 0 global head_w reads on steps 1..4!)
  __shared__ __align__(16) __nv_bfloat16 s_w[64][kWPad];         // 33,792 B
  __shared__ __align__(16) __nv_bfloat16 s_emb[8][kMarkovRank];  // 4,096 B
  __shared__ float s_base[kBatchSize][64];                       // <= 1,024 B
  __shared__ float s_dot[64][9];                                 // 2,304 B
  __shared__ float s_red_v[8];
  __shared__ float s_wv[8][8];
  __shared__ int32_t s_wi[8][8];
  __shared__ float s_rank_tv[8];
  __shared__ int32_t s_rank_ti[8];
  __shared__ float s_m_rank;
  __shared__ float s_s_rank;
  __shared__ int32_t s_p_cnt[kBatchSize];

  // Phase C per-request scratch (parallelized across warps 0..kBatchSize-1 in CTA 0!)
  __shared__ int32_t s_beam_tok[kBatchSize][kMaxD][kSlotsPerReq];
  __shared__ int32_t s_beam_cnt[kBatchSize][kMaxD];
  __shared__ float s_beam_sc[kBatchSize][kSlotsPerReq];
  __shared__ float s_cand_sc[kBatchSize][64];
  __shared__ int32_t s_cand_dep[kBatchSize][64];
  __shared__ int32_t s_cand_par[kBatchSize][64];
  __shared__ int32_t s_cand_tok[kBatchSize][64];
  __shared__ int32_t s_t_anc[kBatchSize][kM][8];
  __shared__ uint32_t s_t_mask[kBatchSize][kM];

  // ONE-TIME 100% coalesced uint4 load of head_w[v_start..v_end, 0..255] into persistent SMEM!
  const uint4 *w_g4 = reinterpret_cast<const uint4 *>(head_w + size_t(v_start) * kMarkovRank);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = i * 256 + t;
    const int r = idx >> 5;
    const int c4 = idx & 31;
    reinterpret_cast<uint4 *>(s_w[r])[c4] =
        (r < v_len) ? __ldg(w_g4 + size_t(r) * 32 + c4) : make_uint4(0, 0, 0, 0);
  }

  const int row_tile = warp & 3;
  const int k_half = warp >> 2;
  const int row_l = lane >> 2;
  const int col_l = (lane & 3) * 2;
  const int lv0 = row_tile * 16 + row_l;
  const int lv1 = lv0 + 8;
  const uint32_t *w0_s32 = reinterpret_cast<const uint32_t *>(s_w[lv0]);
  const uint32_t *w1_s32 = reinterpret_cast<const uint32_t *>(s_w[lv1]);
  const uint32_t *e_u32 = reinterpret_cast<const uint32_t *>(s_emb[row_l]);

  uint32_t local_gen = grid_bar[1];
  (void)nvls_epoch;

  if (cta == 0 && t < kBatchSize) {
    s_beam_cnt[t][0] = 1;
    s_beam_tok[t][0][0] = static_cast<int32_t>(verify_ids[t * kM + 0]);
    s_beam_sc[t][0] = 0.0f;
  }
  __syncthreads();

  for (int step = 0; step < kDraftM; ++step) {
    // Exact combinatorial top-K needed for a tree of size kM:
    //   step==0: at most min(7, kM-1) root children; step>=1: at most min(4, kM-1-step) children!
    const int rem_slots = max(1, kM - 1 - step);
    const int K = (step == 0) ? min(7, rem_slots) : min(4, rem_slots);

    // Step 1: Load active parent embeddings into s_emb[0..7][256] (8-warp vectorized uint4!) & preload s_base!
    if (step == 0) {
      if (t < kBatchSize) s_p_cnt[t] = 1;
      const int c = warp;
      const int b = c / kSlotsPerReq;
      const int lp = c % kSlotsPerReq;
      if (b < kBatchSize && lp == 0) {
        const int64_t tok = verify_ids[b * kM + 0];
        const int owner = static_cast<int>(tok / kVocabShard);
        const int local_r = static_cast<int>(tok % kVocabShard);
        const uint4 *ep4 = reinterpret_cast<const uint4 *>(
            reinterpret_cast<const __nv_bfloat16 *>(embed_peers[owner]) + size_t(local_r) * kMarkovRank);
        const uint4 ev4 = ep4[lane];
        reinterpret_cast<uint4 *>(s_emb[c])[lane] = ev4;
        if (cta == 0 && markov_embeds) {
          reinterpret_cast<uint4 *>(markov_embeds + (size_t(b) * kDraftM + 0) * kMarkovRank)[lane] = ev4;
        }
      } else {
        reinterpret_cast<uint4 *>(s_emb[c])[lane] = make_uint4(0, 0, 0, 0);
      }
    } else {
      if (t < kBatchSize) s_p_cnt[t] = p_cnt_buf[t];
      __syncthreads();
      const int c = warp;
      const int b = c / kSlotsPerReq;
      const int lp = c % kSlotsPerReq;
      reinterpret_cast<uint4 *>(s_emb[c])[lane] = (b < kBatchSize && lp < s_p_cnt[b])
          ? reinterpret_cast<const uint4 *>(p_emb_buf + size_t(c) * kMarkovRank)[lane]
          : make_uint4(0, 0, 0, 0);
    }
    if (t < kBatchSize * 64) {
      const int b = t >> 6;
      const int lv = t & 63;
      if (lv < v_len) {
        s_base[b][lv] = __ldg(base_logits + (size_t(b) * kDraftM + step) * kVocabShard + v_start + lv);
      }
    }
    __syncthreads();

    // Step 2: Single-pass Hopper BF16 Tensor Core MMA from persistent SMEM (0 global head_w reads!)
    float acc[4] = {};
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const int ko_u32 = (k_half * 128 + kk * 16) >> 1;
      const uint32_t a0 = w0_s32[ko_u32 + (lane & 3)];
      const uint32_t a1 = w1_s32[ko_u32 + (lane & 3)];
      const uint32_t a2 = w0_s32[ko_u32 + (lane & 3) + 4];
      const uint32_t a3 = w1_s32[ko_u32 + (lane & 3) + 4];
      const uint32_t b0 = e_u32[ko_u32 + (lane & 3)];
      const uint32_t b1 = e_u32[ko_u32 + (lane & 3) + 4];
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    if (k_half == 0) {
      s_dot[lv0][col_l] = acc[0];
      s_dot[lv1][col_l] = acc[2];
      s_dot[lv0][col_l + 1] = acc[1];
      s_dot[lv1][col_l + 1] = acc[3];
    }
    __syncthreads();
    if (k_half == 1) {
      s_dot[lv0][col_l] += acc[0];
      s_dot[lv1][col_l] += acc[2];
      s_dot[lv0][col_l + 1] += acc[1];
      s_dot[lv1][col_l + 1] += acc[3];
    }
    __syncthreads();

    // Step 3: Warp-parallel Online LSE + Exact Top-K -> COALESCED [c, cta] & [c, k, cta] buffers!
    {
      const int c = warp;
      const int b = c / kSlotsPerReq;
      const int lp = c % kSlotsPerReq;
      if (b < kBatchSize && lp < s_p_cnt[b]) {
        float v0 = (lane < v_len) ? (s_base[b][lane] + s_dot[lane][c]) : -1e38f;
        float v1 = (lane + 32 < v_len) ? (s_base[b][lane + 32] + s_dot[lane + 32][c]) : -1e38f;
        const int i0 = v_start + lane;
        const int i1 = v_start + lane + 32;

        const float m_loc = WarpMax(fmaxf(v0, v1));
        const float s_loc = WarpSum(
            ((lane < v_len) ? expf(v0 - m_loc) : 0.0f) +
            ((lane + 32 < v_len) ? expf(v1 - m_loc) : 0.0f));
        if (lane == 0) {
          cta_m[c * kMarkovCtas + cta] = m_loc;
          cta_s[c * kMarkovCtas + cta] = s_loc;
        }

        for (int k = 0; k < K; ++k) {
          float mv = v0;
          int mi = i0;
          if (v1 > mv) {
            mv = v1;
            mi = i1;
          }
#pragma unroll
          for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, d);
            const int oi = __shfl_xor_sync(0xffffffffu, mi, d);
            if (ov > mv || (ov == mv && oi < mi)) {
              mv = ov;
              mi = oi;
            }
          }
          if (lane == 0) {
            cta_top_v[(c * 8 + k) * kMarkovCtas + cta] = mv;
            cta_top_i[(c * 8 + k) * kMarkovCtas + cta] = rank_offset + mi;
          }
          if (mi == i0) v0 = -1e38f;
          else if (mi == i1) v1 = -1e38f;
        }
      }
    }
    __syncthreads();

    const uint32_t next_gen = local_gen + 1u;
    if (t == 0) {
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device> arr(grid_bar[0]);
      arr.fetch_add(1u, cuda::memory_order_release);
    }

    // Step 4: 8-CTA PARALLEL Warp-First 256-CTA Reduce (100% COALESCED!) + NVLS Exchange!
    if (cta < 8) {
      const int c = cta;
      const int b = c / kSlotsPerReq;
      const int lp = c % kSlotsPerReq;
      const bool col_active = (b < kBatchSize) && (lp < s_p_cnt[b]);

      if (t == 0) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> arr(grid_bar[0]);
        const uint32_t target = next_gen * kMarkovCtas;
        while (arr.load(cuda::memory_order_acquire) < target) {}
      }
      __syncthreads();

      if (col_active) {
        const float lm = cta_m[c * kMarkovCtas + t];
        const float ls = cta_s[c * kMarkovCtas + t];
        const float wm = WarpMax(lm);
        if (lane == 0) s_red_v[warp] = wm;
        __syncthreads();
        if (t == 0) {
          float mx = s_red_v[0];
#pragma unroll
          for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red_v[w]);
          s_m_rank = mx;
        }
        __syncthreads();
        const float m_rank = s_m_rank;

        const float ws = WarpSum(ls * expf(lm - m_rank));
        if (lane == 0) s_red_v[warp] = ws;

        int ptr = 0;
        float cv = cta_top_v[(c * 8 + 0) * kMarkovCtas + t];
        int ci = cta_top_i[(c * 8 + 0) * kMarkovCtas + t];
        for (int k = 0; k < K; ++k) {
          float bv = cv;
          int bi = ci;
          int bl = lane;
#pragma unroll
          for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, d);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, d);
            const int ol = __shfl_xor_sync(0xffffffffu, bl, d);
            if (ov > bv || (ov == bv && oi < bi)) {
              bv = ov;
              bi = oi;
              bl = ol;
            }
          }
          if (lane == 0) {
            s_wv[warp][k] = bv;
            s_wi[warp][k] = bi;
          }
          if (lane == bl) {
            ptr += 1;
            if (ptr < K) {
              cv = cta_top_v[(c * 8 + ptr) * kMarkovCtas + t];
              ci = cta_top_i[(c * 8 + ptr) * kMarkovCtas + t];
            } else {
              cv = -1e38f;
              ci = 0x7FFFFFFF;
            }
          }
        }
        __syncthreads();

        if (warp == 0) {
          if (lane == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_red_v[w];
            s_s_rank = tot;
          }
          auto load_w = [&](int idx, float &vo, int &io) {
            if (idx < 8 * K) {
              vo = s_wv[idx / K][idx % K];
              io = s_wi[idx / K][idx % K];
            } else {
              vo = -1e38f;
              io = 0x7FFFFFFF;
            }
          };
          float lv0, lv1;
          int li0, li1;
          load_w(lane, lv0, li0);
          load_w(lane + 32, lv1, li1);
          for (int k = 0; k < K; ++k) {
            float bv = lv0;
            int bi = li0;
            if (lv1 > bv || (lv1 == bv && li1 < bi)) {
              bv = lv1;
              bi = li1;
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
              const float ov = __shfl_xor_sync(0xffffffffu, bv, d);
              const int oi = __shfl_xor_sync(0xffffffffu, bi, d);
              if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
              }
            }
            if (lane == 0) {
              s_rank_tv[k] = bv;
              s_rank_ti[k] = bi;
            }
            if (bi == li0) lv0 = -1e38f;
            else if (bi == li1) lv1 = -1e38f;
          }
          __syncwarp();

          const uint32_t ep = (next_gen == 0u) ? 1u : next_gen;
          const size_t plane = size_t((ep - 1u) & 1u) * 8 * 8 * kTreeNvlsStride;
          if (lane < 2 + 2 * K) {
            uint32_t payload = 0u;
            if (lane == 0) payload = __float_as_uint(m_rank);
            else if (lane == 1) payload = __float_as_uint(s_s_rank);
            else {
              const int kk = (lane - 2) >> 1;
              payload = ((lane & 1) == 0)
                  ? __float_as_uint(s_rank_tv[kk])
                  : static_cast<uint32_t>(s_rank_ti[kk]);
            }
            const size_t idx = plane + (size_t(rank) * 8 + c) * kTreeNvlsStride + lane;
            NvlsStoreU64(nvls_inbox_mc + idx * 8, payload, ep);
          }
          asm volatile("fence.proxy.alias;" ::: "memory");
          __syncwarp();

          float mr = -1e38f;
          float sr = 0.0f;
          if (lane < 8) {
            if (lane == rank) {
              mr = m_rank;
              sr = s_s_rank;
            } else {
              const size_t base = plane + (size_t(lane) * 8 + c) * kTreeNvlsStride;
              mr = __uint_as_float(NvlsWaitU32(nvls_inbox + base, ep, status));
              sr = __uint_as_float(NvlsWaitU32(nvls_inbox + base + 1, ep, status));
            }
          }
          const float mg = WarpMax(mr);
          const float sg = WarpSum((lane < 8) ? (sr * expf(mr - mg)) : 0.0f);
          const float lse = __shfl_sync(0xffffffffu, mg + logf(sg), 0);

          auto load_cand = [&](int idx, float &vo, int &io) {
            if (idx < 8 * K) {
              const int r = idx / K;
              const int kk = idx % K;
              if (r == rank) {
                vo = s_rank_tv[kk];
                io = s_rank_ti[kk];
              } else {
                const size_t base = plane + (size_t(r) * 8 + c) * kTreeNvlsStride + 2 + 2 * kk;
                vo = __uint_as_float(NvlsWaitU32(nvls_inbox + base, ep, status));
                io = static_cast<int>(NvlsWaitU32(nvls_inbox + base + 1, ep, status));
              }
            } else {
              vo = -1e38f;
              io = 0x7FFFFFFF;
            }
          };
          float rv0, rv1;
          int ri0, ri1;
          load_cand(lane, rv0, ri0);
          load_cand(lane + 32, rv1, ri1);

          const size_t e_base = ((size_t(b) * kDraftM + step) * 8 + lp) * 8;
          for (int k = 0; k < K; ++k) {
            float bv = rv0;
            int bi = ri0;
            if (rv1 > bv || (rv1 == bv && ri1 < bi)) {
              bv = rv1;
              bi = ri1;
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
              const float ov = __shfl_xor_sync(0xffffffffu, bv, d);
              const int oi = __shfl_xor_sync(0xffffffffu, bi, d);
              if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
              }
            }
            if (lane == 0) {
              g_edge_tok[e_base + k] = bi;
              g_edge_lp[e_base + k] = bv - lse;
            }
            if (bi == ri0) rv0 = -1e38f;
            else if (bi == ri1) rv1 = -1e38f;
          }
        }
      }
      __syncthreads();

      if (t == 0) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> cd(grid_bar[2]);
        cd.fetch_add(1u, cuda::memory_order_release);
      }
    }

    // Step 5: CTA 0 waits for all 8 column reducers -> PARALLEL kBatchSize-warp Phase C & 8-warp NVLink fetch!
    if (cta == 0) {
      if (t == 0) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> cd(grid_bar[2]);
        const uint32_t ctarget = next_gen * 8u;
        while (cd.load(cuda::memory_order_acquire) < ctarget) {}
      }
      __syncthreads();

      if (step + 1 < kDraftM) {
        const int next_p_cap = min(kSlotsPerReq, max(1, kM - 1 - (step + 1)));
        if (warp < kBatchSize && lane == 0) {
          const int b = warp;
          const int P = s_beam_cnt[b][step];
          int n_uniq = 0;
          for (int lp = 0; lp < P; ++lp) {
            const float psc = s_beam_sc[b][lp];
            const size_t e_base = ((size_t(b) * kDraftM + step) * 8 + lp) * 8;
            for (int k = 0; k < K; ++k) {
              const int32_t tok = g_edge_tok[e_base + k];
              const float sc = psc + g_edge_lp[e_base + k];
              int found = -1;
              for (int u = 0; u < n_uniq; ++u) {
                if (s_cand_tok[b][u] == tok) {
                  found = u;
                  break;
                }
              }
              if (found >= 0) {
                if (sc > s_cand_sc[b][found]) s_cand_sc[b][found] = sc;
              } else if (n_uniq < 64) {
                s_cand_tok[b][n_uniq] = tok;
                s_cand_sc[b][n_uniq] = sc;
                n_uniq += 1;
              }
            }
          }
          const int P_next = min(next_p_cap, n_uniq);
          float nxt_sc[kSlotsPerReq];
          for (int q = 0; q < P_next; ++q) {
            int best_u = -1;
            float best_sc = -1e38f;
            int32_t best_tok = 0x7FFFFFFF;
            for (int u = 0; u < n_uniq; ++u) {
              const float sc = s_cand_sc[b][u];
              const int32_t tk = s_cand_tok[b][u];
              if (sc > best_sc || (sc == best_sc && tk < best_tok)) {
                best_sc = sc;
                best_tok = tk;
                best_u = u;
              }
            }
            s_beam_tok[b][step + 1][q] = best_tok;
            nxt_sc[q] = best_sc;
            if (best_u >= 0) s_cand_sc[b][best_u] = -1e38f;
          }
          for (int q = 0; q < P_next; ++q) s_beam_sc[b][q] = nxt_sc[q];
          s_beam_cnt[b][step + 1] = P_next;
          p_cnt_buf[b] = P_next;
        }
        __syncthreads();

        // 8-warp PARALLEL uint4 NVLink embedding fetch (all 8 beam slots in ONE burst!)
        {
          const int c = warp;
          const int b = c / kSlotsPerReq;
          const int q = c % kSlotsPerReq;
          if (b < kBatchSize && q < s_beam_cnt[b][step + 1]) {
            const int64_t tok = s_beam_tok[b][step + 1][q];
            const int owner = static_cast<int>(tok / kVocabShard);
            const int local_r = static_cast<int>(tok % kVocabShard);
            const uint4 *ep4 = reinterpret_cast<const uint4 *>(
                reinterpret_cast<const __nv_bfloat16 *>(embed_peers[owner]) + size_t(local_r) * kMarkovRank);
            const uint4 ev4 = ep4[lane];
            reinterpret_cast<uint4 *>(p_emb_buf + size_t(c) * kMarkovRank)[lane] = ev4;
            if (q == 0 && markov_embeds) {
              reinterpret_cast<uint4 *>(markov_embeds + (size_t(b) * kDraftM + step + 1) * kMarkovRank)[lane] = ev4;
            }
          }
        }
        __syncthreads();
      } else {
        // Final Best-First Tree Builder: 1 warp per request b IN PARALLEL!
        if (warp < kBatchSize && lane == 0) {
          const int b = warp;
          const int K0 = min(7, max(1, kM - 1));
          const int base_row = b * kM;
          s_t_anc[b][0][0] = 0;
          s_t_mask[b][0] = 1u;
          tree_parents[base_row + 0] = -1;
          tree_depth[base_row + 0] = 0;
          tree_mask[base_row + 0] = 1u;
          tree_anc[base_row * 8 + 0] = 0;
          for (int d = 1; d < 8; ++d) tree_anc[base_row * 8 + d] = -1;

          int n_cand = 0;
          const size_t e0_base = ((size_t(b) * kDraftM + 0) * 8 + 0) * 8;
          for (int k = 0; k < K0; ++k) {
            s_cand_sc[b][n_cand] = g_edge_lp[e0_base + k];
            s_cand_dep[b][n_cand] = 1;
            s_cand_par[b][n_cand] = 0;
            s_cand_tok[b][n_cand] = g_edge_tok[e0_base + k];
            n_cand += 1;
          }

          for (int ni = 1; ni < kM; ++ni) {
            int best_c = -1;
            float best_sc = -1e38f;
            int best_dep = 99;
            int best_par = 99;
            int32_t best_tok = 0x7FFFFFFF;
            for (int c = 0; c < n_cand; ++c) {
              const float sc = s_cand_sc[b][c];
              if (sc <= -1e37f) continue;
              const int dep = s_cand_dep[b][c];
              const int par = s_cand_par[b][c];
              const int32_t tk = s_cand_tok[b][c];
              const bool better = (sc > best_sc) ||
                                  (sc == best_sc && (dep < best_dep ||
                                   (dep == best_dep && (par < best_par ||
                                    (par == best_par && tk < best_tok)))));
              if (better) {
                best_sc = sc;
                best_dep = dep;
                best_par = par;
                best_tok = tk;
                best_c = c;
              }
            }
            if (best_c >= 0) s_cand_sc[b][best_c] = -1e38f;
            const int par = (best_c >= 0) ? best_par : 0;
            const int dep = (best_c >= 0) ? best_dep : 1;
            const int32_t tok = (best_c >= 0) ? best_tok : 0;

            for (int d = 0; d < dep; ++d) s_t_anc[b][ni][d] = s_t_anc[b][par][d];
            s_t_anc[b][ni][dep] = ni;
            s_t_mask[b][ni] = s_t_mask[b][par] | (1u << ni);

            verify_ids[base_row + ni] = static_cast<int64_t>(tok);
            tree_parents[base_row + ni] = par;
            tree_depth[base_row + ni] = dep;
            tree_mask[base_row + ni] = s_t_mask[b][ni];
            for (int d = 0; d < 8; ++d) {
              tree_anc[(base_row + ni) * 8 + d] = (d <= dep) ? s_t_anc[b][ni][d] : -1;
            }

            if (dep < kDraftM && best_c >= 0) {
              int p_match = -1;
              const int cnt = s_beam_cnt[b][dep];
              for (int lp = 0; lp < cnt; ++lp) {
                if (s_beam_tok[b][dep][lp] == tok) {
                  p_match = lp;
                  break;
                }
              }
              if (p_match >= 0) {
                const int Kd = min(4, max(1, kM - 1 - dep));
                const size_t ed_base = ((size_t(b) * kDraftM + dep) * 8 + p_match) * 8;
                for (int k = 0; k < Kd; ++k) {
                  if (n_cand < 64) {
                    s_cand_sc[b][n_cand] = best_sc + g_edge_lp[ed_base + k];
                    s_cand_dep[b][n_cand] = dep + 1;
                    s_cand_par[b][n_cand] = ni;
                    s_cand_tok[b][n_cand] = g_edge_tok[ed_base + k];
                    n_cand += 1;
                  }
                }
              }
            }
          }
        }
        __syncthreads();
      }

      if (t == 0) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> rel(grid_bar[1]);
        rel.store(next_gen, cuda::memory_order_release);
      }
      __syncthreads();
    } else if (step + 1 < kDraftM) {
      if (t == 0) {
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> rel(grid_bar[1]);
        while (rel.load(cuda::memory_order_acquire) < next_gen) {}
      }
      __syncthreads();
    }
    local_gen = next_gen;
  }
}

// ============================================================================
// 8. DSpark Confidence Head (5376 = 5120 hidden + 256 markov_embed -> FP32 score & prob)
// ============================================================================
__global__ void Confidence5376Kernel(
    const __nv_bfloat16 *__restrict__ x_pre,          // [kDraftRows, 5120] BF16 (pre-norm mtp.2 output!)
    const __nv_bfloat16 *__restrict__ markov_embeds,  // [kDraftRows, 256] BF16
    const float *__restrict__ proj_w,                 // [5376] FP32
    float *__restrict__ raw_out,                      // [kDraftRows]
    float *__restrict__ prob_out                      // [kDraftRows]
) {
  DSV41_PDL_ENTER();
  const int row = blockIdx.x;  // 0..kDraftRows-1
  const int t = threadIdx.x;   // 256 threads
  const int warp = t >> 5;
  const int lane = t & 31;
  float sum = 0.0f;
  for (int k = t; k < kHid + kMarkovRank; k += 256) {
    const float xv = (k < kHid)
        ? __bfloat162float(x_pre[size_t(row) * kHid + k])
        : __bfloat162float(markov_embeds[size_t(row) * kMarkovRank + (k - kHid)]);
    sum = fmaf(xv, proj_w[k], sum);
  }
  sum = WarpSum(sum);
  __shared__ float sw[8];
  if (lane == 0) sw[warp] = sum;
  __syncthreads();
  if (t == 0) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sw[w];
    if (raw_out) raw_out[row] = tot;
    if (prob_out) prob_out[row] = 1.0f / (1.0f + expf(-tot));
  }
}
#endif

}  // namespace nexrt::dsv41_flash

using namespace nexrt::dsv41_flash;

extern "C" int PrepareTargetRound(const int32_t *ctrl, const void *win_freqs, const void *comp_freqs,
                                  int32_t *seq_lens_out, void *target_win_rope, void *target_comp_rope,
                                  cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(PrepareTargetRoundKernel, dim3(kRows), dim3(32), 0, stream,
                          ctrl, static_cast<const float2 *>(win_freqs),
                          static_cast<const float2 *>(comp_freqs),
                          static_cast<const int32_t *>(nullptr),
                          seq_lens_out, static_cast<float2 *>(target_win_rope),
                          static_cast<float2 *>(target_comp_rope));
}

extern "C" int PrepareTargetRoundTree(const int32_t *ctrl, const void *win_freqs, const void *comp_freqs,
                                      const int32_t *tree_depth, int32_t *seq_lens_out,
                                      void *target_win_rope, void *target_comp_rope,
                                      cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(PrepareTargetRoundKernel, dim3(kRows), dim3(32), 0, stream,
                          ctrl, static_cast<const float2 *>(win_freqs),
                          static_cast<const float2 *>(comp_freqs),
                          tree_depth, seq_lens_out,
                          static_cast<float2 *>(target_win_rope),
                          static_cast<float2 *>(target_comp_rope));
}

extern "C" int VerifyTargetNVLS(const float *logits_f32, float *local_val, int32_t *local_idx,
                                const uint64_t *inbox, uint64_t inbox_mc, uint32_t *epoch_ptr,
                                int rank, int *status, int32_t *ctrl,
                                const int64_t *verify_ids, const int32_t *token_map,
                                int32_t *engram_history, int64_t *output_tokens,
                                int64_t *target_pred_out, int64_t *draft_input_ids,
                                int64_t *next_verify_ids, cudaStream_t stream) {
  auto rc = DSV41_LAUNCH_PDL(LocalArgmaxF32Kernel, dim3(kRows), dim3(256), 0, stream,
                             logits_f32, local_val, local_idx, rank * kVocabShard);
  if (rc != cudaSuccess) return rc;
  return DSV41_LAUNCH_PDL((NvlsVerifyKernel<false>), dim3(1), dim3(32), 0, stream,
                          local_val, local_idx, inbox, inbox_mc, epoch_ptr, rank, status, ctrl,
                          verify_ids, static_cast<const int32_t *>(nullptr), static_cast<int32_t *>(nullptr),
                          token_map, engram_history, output_tokens, target_pred_out,
                          draft_input_ids, next_verify_ids);
}

extern "C" int VerifyTargetTreeNVLS(const float *logits_f32, float *local_val, int32_t *local_idx,
                                    const uint64_t *inbox, uint64_t inbox_mc, uint32_t *epoch_ptr,
                                    int rank, int *status, int32_t *ctrl,
                                    const int64_t *verify_ids, const int32_t *tree_parents,
                                    int32_t *win_path_out, const int32_t *token_map,
                                    int32_t *engram_history, int64_t *output_tokens,
                                    int64_t *target_pred_out, int64_t *draft_input_ids,
                                    int64_t *next_verify_ids, cudaStream_t stream) {
  auto rc = DSV41_LAUNCH_PDL(LocalArgmaxF32Kernel, dim3(kRows), dim3(256), 0, stream,
                             logits_f32, local_val, local_idx, rank * kVocabShard);
  if (rc != cudaSuccess) return rc;
  return DSV41_LAUNCH_PDL((NvlsVerifyKernel<true>), dim3(1), dim3(32), 0, stream,
                          local_val, local_idx, inbox, inbox_mc, epoch_ptr, rank, status, ctrl,
                          verify_ids, tree_parents, win_path_out, token_map, engram_history,
                          output_tokens, target_pred_out, draft_input_ids, next_verify_ids);
}

extern "C" int CommitRatio2Pending(const int32_t *ctrl, const float *wkv_f32, const float *wgate_f32,
                                   float *pending_kv, float *pending_sc, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(CommitRatio2PendingKernel, dim3(3, kBatchSize), dim3(256), 0, stream,
                          ctrl, static_cast<const int32_t *>(nullptr),
                          wkv_f32, wgate_f32, pending_kv, pending_sc);
}

extern "C" int CommitRatio2PendingTree(const int32_t *ctrl, const int32_t *win_path,
                                       const float *wkv_f32, const float *wgate_f32,
                                       float *pending_kv, float *pending_sc, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(CommitRatio2PendingKernel, dim3(3, kBatchSize), dim3(256), 0, stream,
                          ctrl, win_path, wkv_f32, wgate_f32, pending_kv, pending_sc);
}

extern "C" int CompactTreeKv(const int32_t *ctrl, const int32_t *win_path, int kv_bs_stride, int max_comp_cap,
                             void *target_rings, void *ckv_data, void *ckv_scale,
                             void *ik_data, void *ik_scale, cudaStream_t stream) {
  auto rc = DSV41_LAUNCH_PDL(CompactTreeSwaRingsKernel, dim3(40, kBatchSize), dim3(64), 0, stream,
                             ctrl, win_path, kv_bs_stride, static_cast<__nv_bfloat16 *>(target_rings));
  if (rc != cudaSuccess) return rc;
  return DSV41_LAUNCH_PDL(CompactTreeCompKvKernel, dim3(4, kBatchSize), dim3(64), 0, stream,
                          ctrl, win_path, kv_bs_stride, max_comp_cap,
                          static_cast<uint8_t *>(ckv_data), static_cast<uint8_t *>(ckv_scale),
                          static_cast<uint8_t *>(ik_data), static_cast<uint8_t *>(ik_scale));
}

extern "C" int TargetTapsQuant15360(const void *tap0, const void *tap1, const void *tap2,
                                    void *out_q, void *out_s, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(TargetTapsQuant15360Kernel, dim3(kRows, 60), dim3(256), 0, stream,
                          static_cast<const __nv_bfloat16 *>(tap0),
                          static_cast<const __nv_bfloat16 *>(tap1),
                          static_cast<const __nv_bfloat16 *>(tap2),
                          static_cast<uint8_t *>(out_q), static_cast<uint8_t *>(out_s));
}

extern "C" int CommitDraftKV(const int32_t *ctrl, const void *wkv_out, const void *kv_norm,
                             const void *win_freqs, void *draft_rings, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(CommitDraftKVKernel, dim3(3, kM, kBatchSize), dim3(256), 0, stream,
                          ctrl, static_cast<const int32_t *>(nullptr),
                          static_cast<const __nv_bfloat16 *>(wkv_out),
                          static_cast<const __nv_bfloat16 *>(kv_norm),
                          static_cast<const float2 *>(win_freqs),
                          static_cast<__nv_bfloat16 *>(draft_rings));
}

extern "C" int CommitDraftKVTree(const int32_t *ctrl, const int32_t *win_path,
                                 const void *wkv_out, const void *kv_norm,
                                 const void *win_freqs, void *draft_rings, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(CommitDraftKVKernel, dim3(3, kM, kBatchSize), dim3(256), 0, stream,
                          ctrl, win_path,
                          static_cast<const __nv_bfloat16 *>(wkv_out),
                          static_cast<const __nv_bfloat16 *>(kv_norm),
                          static_cast<const float2 *>(win_freqs),
                          static_cast<__nv_bfloat16 *>(draft_rings));
}

extern "C" int AdvanceAndPrepareDraft(int32_t *ctrl, const void *win_freqs,
                                      int32_t *seq_lens_out, void *draft_win_rope,
                                      cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(AdvanceAndPrepareDraftKernel, dim3(kBatchSize), dim3(32), 0, stream,
                          ctrl, static_cast<const float2 *>(win_freqs),
                          seq_lens_out, static_cast<float2 *>(draft_win_rope));
}

#if NEXRT_ROWS > NEXRT_BATCH_SIZE
extern "C" int DraftMarkovPersistent(
    const float *base_logits, const uintptr_t *embed_peers, const void *head_w,
    int64_t *verify_ids, void *markov_embeds, float *cta_best_v, int32_t *cta_best_i,
    uint32_t *grid_bar, const uint64_t *nvls_inbox, uint64_t nvls_inbox_mc,
    uint32_t *nvls_epoch, int rank, int *status, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(DraftMarkovPersistentKernel, dim3(kMarkovCtas), dim3(256), 0, stream,
                          base_logits, embed_peers, static_cast<const __nv_bfloat16 *>(head_w),
                          verify_ids, static_cast<__nv_bfloat16 *>(markov_embeds),
                          cta_best_v, cta_best_i, grid_bar, nvls_inbox, nvls_inbox_mc,
                          nvls_epoch, rank, status);
}

extern "C" int DraftMarkovBeamTree(
    const float *base_logits, const uintptr_t *embed_peers, const void *head_w,
    int64_t *verify_ids, int32_t *tree_parents, int32_t *tree_depth, int32_t *tree_anc,
    uint32_t *tree_mask, void *markov_embeds, float *cta_m, float *cta_s,
    float *cta_top_v, int32_t *cta_top_i, int32_t *g_edge_tok, float *g_edge_lp,
    void *p_emb_buf, int32_t *p_cnt_buf,
    uint32_t *grid_bar, const uint64_t *nvls_inbox, uint64_t nvls_inbox_mc,
    uint32_t *nvls_epoch, int rank, int *status, cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(DraftMarkovBeamTreeKernel, dim3(kMarkovCtas), dim3(256), 0, stream,
                          base_logits, embed_peers, static_cast<const __nv_bfloat16 *>(head_w),
                          verify_ids, tree_parents, tree_depth, tree_anc, tree_mask,
                          static_cast<__nv_bfloat16 *>(markov_embeds),
                          cta_m, cta_s, cta_top_v, cta_top_i, g_edge_tok, g_edge_lp,
                          static_cast<__nv_bfloat16 *>(p_emb_buf), p_cnt_buf,
                          grid_bar, nvls_inbox, nvls_inbox_mc, nvls_epoch, rank, status);
}

extern "C" int DraftConfidence5376(const void *x_pre, const void *markov_embeds,
                                   const float *proj_w, float *raw_out, float *prob_out,
                                   cudaStream_t stream) {
  return DSV41_LAUNCH_PDL(Confidence5376Kernel, dim3(kDraftRows), dim3(256), 0, stream,
                          static_cast<const __nv_bfloat16 *>(x_pre),
                          static_cast<const __nv_bfloat16 *>(markov_embeds),
                          proj_w, raw_out, prob_out);
}
#endif
