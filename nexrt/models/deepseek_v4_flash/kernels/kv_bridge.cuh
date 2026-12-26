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

#pragma once
// Wave 8: On-GPU SGLang V4 paged KV/compressor/draft-ring -> NexRT slot bridge
// and fused single-CTA subbatch control/sampling pack & finish kernels.
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace nexrt::dsv4_flash {

struct BridgeTargetSourceDesc {
  const uint8_t *swa_buf;
  int64_t swa_page_bytes;
  int swa_page_size;
  int ratio;
  const uint8_t *extra_buf;
  int64_t extra_page_bytes;
  int extra_page_size;
  int pad0;
  const uint8_t *index_buf;
  int64_t index_page_bytes;
  int index_page_size;
  int pad1;
  const void *attn_cs_buf;
  int64_t attn_cs_rows;
  int attn_cs_bf16;
  int attn_cs_req_scoped;
  int attn_cs_ring_size;
  int attn_cs_swa_page_size;
  const void *idx_cs_buf;
  int64_t idx_cs_rows;
  int idx_cs_bf16;
  int idx_cs_req_scoped;
  int idx_cs_ring_size;
  int idx_cs_swa_page_size;
};

struct BridgeDraftSourceDesc {
  const uint8_t *swa_buf;
  int64_t swa_page_bytes;
  int swa_page_size;
  int pad0;
};

struct BridgeTargetDestDesc {
  BF *ring;
  BF *cache;
  float *past_u;
  float *past_g;
  const float *ape;
  float *past_iu;
  float *past_ig;
  const float *iape;
  float *icache;
  uint8_t *ik_payload;
  float *ik_scale;
  int dest_capacity;
  int pad0;
};

struct BridgeLaunchArgs {
  const BridgeTargetSourceDesc *target_src; // [43]
  const BridgeDraftSourceDesc *draft_src;   // [3]
  const BridgeTargetDestDesc *target_dst;   // [43]
  BF *const *draft_dst;                     // [3]
  const void *req_to_token;                 // int32 or int64
  int64_t req_stride;
  int req_is_int64;
  int req_pool_idx;
  const void *full_to_swa; // optional int32 or int64
  int swa_map_is_int64;
  int pad0;
  const void *draft_req_to_token; // optional int32 or int64
  int64_t draft_req_stride;
  int draft_req_is_int64;
  int draft_req_pool_idx;
  const void *draft_full_to_swa; // optional int32 or int64
  int draft_swa_map_is_int64;
  int draft_swa_req_ring_size; // >0 if per-request SWA ring
  const int64_t *target_tail_swa_loc; // optional [128] explicit target tail swa_loc (indexed by pos & 127)
  const int64_t *draft_tail_swa_loc;  // optional [128] explicit draft tail swa_loc (indexed by pos & 127)
  int context;
  int clear_tail;
  int max_dest_capacity;
  int pad1;
  // Optional in-kernel slot metadata setup (if control_slot != nullptr):
  int64_t *control_slot;
  int64_t *tokens_slot;
  int64_t anchor;
  int64_t budget;
  int64_t eos_token_id;
  int64_t ignore_eos;
  int64_t max_position;
  int64_t token_stride;
  float *sampling_params_slot; // optional [5]
  int64_t *sampling_seed_slot; // optional [1]
  float p0, p1, p2, p3, p4, pad_p;
  int64_t seed_val;
};

static_assert(sizeof(BridgeTargetSourceDesc) == 136, "BridgeTargetSourceDesc ABI mismatch");
static_assert(sizeof(BridgeDraftSourceDesc) == 24, "BridgeDraftSourceDesc ABI mismatch");
static_assert(sizeof(BridgeTargetDestDesc) == 96, "BridgeTargetDestDesc ABI mismatch");
static_assert(sizeof(BridgeLaunchArgs) == 256, "BridgeLaunchArgs ABI mismatch");

__device__ __forceinline__ int64_t BridgeReadIdx(const void *ptr, int is_i64,
                                                 int64_t idx) {
  return is_i64 ? reinterpret_cast<const int64_t *>(ptr)[idx]
                : int64_t(reinterpret_cast<const int32_t *>(ptr)[idx]);
}

__device__ __forceinline__ float BridgeFp8ToFloat(uint8_t bits) {
  __nv_fp8_storage_t s = bits;
  return __half2float(__nv_cvt_fp8_to_halfraw(s, __NV_E4M3));
}

__device__ __forceinline__ float BridgeUe8m0ToScale(uint8_t u) {
  return u == 0 ? 0.0f : exp2f(float(int(u) - 127));
}

// Dequantize one 512-dim V4 row across 256 threads (2 cols per thread).
__device__ __forceinline__ void
BridgeDequantRow256(const uint8_t *buf, int64_t page_bytes, int page_size,
                    int64_t loc, BF *dst_row) {
  const int t = threadIdx.x;
  const int col0 = t * 2;
  if (loc < 0) {
    *reinterpret_cast<__nv_bfloat162 *>(dst_row + col0) =
        __float2bfloat162_rn(0.0f);
    return;
  }
  const int64_t page_idx = loc / page_size;
  const int64_t in_page = loc % page_size;
  const int64_t page_base = page_idx * page_bytes;
  const int64_t data_base = page_base + in_page * 576;
  const int64_t scale_base = page_base + int64_t(page_size) * 576 + in_page * 8;
  if (col0 < 448) {
    const uint16_t raw2 =
        *reinterpret_cast<const uint16_t *>(buf + data_base + col0);
    const float s = BridgeUe8m0ToScale(buf[scale_base + (col0 >> 6)]);
    const float v0 = BridgeFp8ToFloat(uint8_t(raw2 & 0xffu)) * s;
    const float v1 = BridgeFp8ToFloat(uint8_t(raw2 >> 8)) * s;
    *reinterpret_cast<__nv_bfloat162 *>(dst_row + col0) =
        __floats2bfloat162_rn(v0, v1);
  } else {
    *reinterpret_cast<uint32_t *>(dst_row + col0) =
        *reinterpret_cast<const uint32_t *>(buf + data_base + 448 +
                                            (col0 - 448) * 2);
  }
}

// Warp-coalesced (32 threads = 16 cols/lane) V4 row dequantization.
__device__ __forceinline__ void
BridgeDequantRowWarp(const uint8_t *buf, int64_t page_bytes, int page_size,
                     int64_t loc, BF *dst_row, int lane) {
  if (loc < 0) {
    uint4 z = make_uint4(0, 0, 0, 0);
    uint4 *d = reinterpret_cast<uint4 *>(dst_row + lane * 16);
    d[0] = z;
    d[1] = z;
    return;
  }
  const int64_t page_idx = loc / page_size;
  const int64_t in_page = loc % page_size;
  const int64_t page_base = page_idx * page_bytes;
  const int64_t data_base = page_base + in_page * 576;
  const int64_t scale_base = page_base + int64_t(page_size) * 576 + in_page * 8;
  uint4 *dst_v = reinterpret_cast<uint4 *>(dst_row + lane * 16);
  if (lane < 28) {
    const uint4 q16 =
        *reinterpret_cast<const uint4 *>(buf + data_base + lane * 16);
    const float sc = BridgeUe8m0ToScale(buf[scale_base + (lane >> 2)]);
    const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
    uint32_t out_words[8];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t pk = words[w];
      const float f0 = BridgeFp8ToFloat(uint8_t(pk & 0xffu)) * sc;
      const float f1 = BridgeFp8ToFloat(uint8_t((pk >> 8) & 0xffu)) * sc;
      const float f2 = BridgeFp8ToFloat(uint8_t((pk >> 16) & 0xffu)) * sc;
      const float f3 = BridgeFp8ToFloat(uint8_t(pk >> 24)) * sc;
      const __nv_bfloat162 b01 = __floats2bfloat162_rn(f0, f1);
      const __nv_bfloat162 b23 = __floats2bfloat162_rn(f2, f3);
      out_words[w * 2 + 0] = *reinterpret_cast<const uint32_t *>(&b01);
      out_words[w * 2 + 1] = *reinterpret_cast<const uint32_t *>(&b23);
    }
    dst_v[0] =
        make_uint4(out_words[0], out_words[1], out_words[2], out_words[3]);
    dst_v[1] =
        make_uint4(out_words[4], out_words[5], out_words[6], out_words[7]);
  } else {
    const uint4 *src_v = reinterpret_cast<const uint4 *>(
        buf + data_base + 448 + (lane - 28) * 32);
    dst_v[0] = src_v[0];
    dst_v[1] = src_v[1];
  }
}

__global__ __launch_bounds__(256) void BridgeRingsAndStateKernel(
    BridgeLaunchArgs args) {
  const int blk = blockIdx.x;
  const int t = threadIdx.x;
  const int ctx = args.context;
  const int64_t req_base = int64_t(args.req_pool_idx) * args.req_stride;

  // CTA 0 also writes control, anchor/tokens, and optional stochastic params.
  if (blk == 0 && args.control_slot != nullptr) {
    if (args.tokens_slot != nullptr) {
      const int64_t clr = args.clear_tail ? args.token_stride : 1;
      for (int64_t i = t; i < clr; i += 256) {
        args.tokens_slot[i] = (i == 0) ? args.anchor : -1;
      }
      if (t == 0) {
        args.tokens_slot[0] = args.anchor;
      }
    }
    if (t == 0) {
      const int64_t done =
          (args.budget == 1 ||
           (args.anchor == args.eos_token_id && !args.ignore_eos))
              ? 1
              : 0;
      int64_t *c = args.control_slot;
      c[0] = ctx;
      c[1] = args.anchor;
      c[2] = 1;
      c[3] = args.budget;
      c[4] = done;
      c[5] = 0;
      c[6] = 0;
      c[7] = 0;
      c[8] = args.eos_token_id;
      c[9] = args.ignore_eos;
      c[10] = args.max_position;
      c[11] = args.token_stride;
      c[12] = 0;
      c[13] = 0;
      c[14] = 0;
      c[15] = 0;
      if (args.sampling_params_slot != nullptr) {
        args.sampling_params_slot[0] = args.p0;
        args.sampling_params_slot[1] = args.p1;
        args.sampling_params_slot[2] = args.p2;
        args.sampling_params_slot[3] = args.p3;
        args.sampling_params_slot[4] = args.p4;
      }
      if (args.sampling_seed_slot != nullptr) {
        args.sampling_seed_slot[0] = args.seed_val;
      }
    }
  }

  if (blk < 43) {
    const BridgeTargetSourceDesc src = args.target_src[blk];
    const BridgeTargetDestDesc dst = args.target_dst[blk];
    const int tail_len = ctx < 128 ? ctx : 128;
    const int tail_start = ctx - tail_len;
    for (int k = 0; k < tail_len; ++k) {
      const int pos = tail_start + k;
      int64_t s_loc = -1;
      if (args.target_tail_swa_loc != nullptr) {
        s_loc = args.target_tail_swa_loc[pos & 127];
      } else {
        const int64_t full_loc =
            BridgeReadIdx(args.req_to_token, args.req_is_int64, req_base + pos);
        s_loc = args.full_to_swa
                    ? BridgeReadIdx(args.full_to_swa, args.swa_map_is_int64,
                                    full_loc)
                    : full_loc;
      }
      BridgeDequantRow256(src.swa_buf, src.swa_page_bytes, src.swa_page_size,
                          s_loc, dst.ring + (pos & 127) * 512);
    }
    for (int r = tail_len; r < 128; ++r) {
      *reinterpret_cast<__nv_bfloat162 *>(dst.ring + r * 512 + t * 2) =
          __float2bfloat162_rn(0.0f);
    }

    if (src.ratio > 0) {
      const int ratio = src.ratio;
      const int history = (ratio == 4) ? 16 : 128;
      for (int which = 0; which < (ratio == 4 ? 2 : 1); ++which) {
        const int width = which ? 256 : (ratio == 4 ? 1024 : 512);
        float *pu = which ? dst.past_iu : dst.past_u;
        float *pg = which ? dst.past_ig : dst.past_g;
        const float *ape = which ? dst.iape : dst.ape;
        const void *cs_buf = which ? src.idx_cs_buf : src.attn_cs_buf;
        const int64_t cs_rows = which ? src.idx_cs_rows : src.attn_cs_rows;
        const int cs_bf16 = which ? src.idx_cs_bf16 : src.attn_cs_bf16;
        const int req_scoped =
            which ? src.idx_cs_req_scoped : src.attn_cs_req_scoped;
        const int ring_size =
            which ? src.idx_cs_ring_size : src.attn_cs_ring_size;
        const int cs_swa_ps =
            which ? src.idx_cs_swa_page_size : src.attn_cs_swa_page_size;

        const int total_elems = history * width;
        for (int i = t; i < total_elems; i += 256) {
          pu[i] = 0.0f;
          pg[i] = -CUDART_INF_F;
        }
        __syncthreads();

        const int count = (ctx % ratio) + (ratio == 4 ? 4 : 0);
        const int p0 = (ctx > count) ? (ctx - count) : 0;
        for (int pos = p0; pos < ctx; ++pos) {
          int64_t state_loc = -1;
          if (req_scoped) {
            state_loc =
                int64_t(args.req_pool_idx) * ring_size + (pos % ring_size);
          } else {
            int64_t s_loc = -1;
            if (args.target_tail_swa_loc != nullptr) {
              s_loc = args.target_tail_swa_loc[pos & 127];
            } else {
              const int64_t full_loc = BridgeReadIdx(
                  args.req_to_token, args.req_is_int64, req_base + pos);
              s_loc = args.full_to_swa
                          ? BridgeReadIdx(args.full_to_swa,
                                          args.swa_map_is_int64, full_loc)
                          : full_loc;
            }
            if (s_loc >= 0) {
              state_loc = int64_t(s_loc / cs_swa_ps) * ring_size +
                          (s_loc % ring_size);
            }
          }
          if (state_loc < 0)
            state_loc = cs_rows - 1;
          const int64_t row_off = state_loc * (2 * width);
          const int h_row = (pos % history) * width;
          const int a_row = (pos % ratio) * width;
          if (cs_bf16) {
            const BF *cs = reinterpret_cast<const BF *>(cs_buf) + row_off;
            for (int f = t; f < width; f += 256) {
              pu[h_row + f] = __bfloat162float(cs[f]);
              pg[h_row + f] = __bfloat162float(cs[width + f]) + ape[a_row + f];
            }
          } else {
            const float *cs = reinterpret_cast<const float *>(cs_buf) + row_off;
            for (int f = t; f < width; f += 256) {
              pu[h_row + f] = cs[f];
              pg[h_row + f] = cs[width + f] + ape[a_row + f];
            }
          }
        }
        __syncthreads();
      }
    }
  } else {
    const int stg = blk - 43;
    const BridgeDraftSourceDesc src = args.draft_src[stg];
    BF *ring = args.draft_dst[stg];
    const int tail_len = ctx < 128 ? ctx : 128;
    const int tail_start = ctx - tail_len;
    const int64_t d_req_base =
        int64_t(args.draft_req_pool_idx) * args.draft_req_stride;
    for (int k = 0; k < tail_len; ++k) {
      const int pos = tail_start + k;
      int64_t s_loc = -1;
      if (args.draft_tail_swa_loc != nullptr) {
        s_loc = args.draft_tail_swa_loc[pos & 127];
      } else if (args.draft_swa_req_ring_size > 0) {
        s_loc = int64_t(args.draft_req_pool_idx) * args.draft_swa_req_ring_size +
                (pos % args.draft_swa_req_ring_size);
      } else {
        const int64_t d_full =
            args.draft_req_to_token
                ? BridgeReadIdx(args.draft_req_to_token, args.draft_req_is_int64,
                                d_req_base + pos)
                : BridgeReadIdx(args.req_to_token, args.req_is_int64,
                                req_base + pos);
        s_loc = args.draft_full_to_swa
                    ? BridgeReadIdx(args.draft_full_to_swa,
                                    args.draft_swa_map_is_int64, d_full)
                    : d_full;
      }
      BridgeDequantRow256(src.swa_buf, src.swa_page_bytes, src.swa_page_size,
                          s_loc, ring + (pos & 127) * 512);
    }
    for (int r = tail_len; r < 128; ++r) {
      *reinterpret_cast<__nv_bfloat162 *>(ring + r * 512 + t * 2) =
          __float2bfloat162_rn(0.0f);
    }
  }
}

__global__ __launch_bounds__(256) void BridgeCompressedKernel(
    BridgeLaunchArgs args) {
  const int layer = int(blockIdx.y) + 2; // 2..42 (41 compressed layers)
  const BridgeTargetSourceDesc src = args.target_src[layer];
  const BridgeTargetDestDesc dst = args.target_dst[layer];
  const int ratio = src.ratio;
  const int n_blocks = args.context / ratio;
  const int limit = args.clear_tail ? dst.dest_capacity : n_blocks;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t req_base = int64_t(args.req_pool_idx) * args.req_stride;

  const int total_warps = int(gridDim.x) * 8;
  for (int b = int(blockIdx.x) * 8 + warp; b < limit; b += total_warps) {
    if (b < n_blocks) {
      const int64_t full_loc = BridgeReadIdx(
          args.req_to_token, args.req_is_int64, req_base + b * ratio + (ratio - 1));
      const int64_t slot = full_loc / ratio;
      BridgeDequantRowWarp(src.extra_buf, src.extra_page_bytes,
                           src.extra_page_size, slot, dst.cache + int64_t(b) * 512,
                           lane);
      if (ratio == 4) {
        const int64_t p = src.index_page_size;
        const int64_t page = slot / p;
        const int64_t off = slot % p;
        const uint8_t *page_ptr = src.index_buf + page * src.index_page_bytes;
        const uint32_t p4 = reinterpret_cast<const uint32_t *>(
            page_ptr + off * 128)[lane];
        float scale = 0.0f;
        if (lane == 0) {
          scale = *reinterpret_cast<const float *>(page_ptr + p * 128 + off * 4);
          dst.ik_scale[b] = scale;
        }
        scale = __shfl_sync(0xffffffff, scale, 0);
        reinterpret_cast<uint32_t *>(dst.ik_payload + int64_t(b) * 128)[lane] =
            p4;
        float4 f4;
        f4.x = BridgeFp8ToFloat(uint8_t(p4 & 0xffu)) * scale;
        f4.y = BridgeFp8ToFloat(uint8_t((p4 >> 8) & 0xffu)) * scale;
        f4.z = BridgeFp8ToFloat(uint8_t((p4 >> 16) & 0xffu)) * scale;
        f4.w = BridgeFp8ToFloat(uint8_t(p4 >> 24)) * scale;
        reinterpret_cast<float4 *>(dst.icache + int64_t(b) * 128)[lane] = f4;
      }
    } else {
      uint4 z = make_uint4(0, 0, 0, 0);
      uint4 *d = reinterpret_cast<uint4 *>(dst.cache + int64_t(b) * 512 + lane * 16);
      d[0] = z;
      d[1] = z;
      if (ratio == 4) {
        reinterpret_cast<uint32_t *>(dst.ik_payload + int64_t(b) * 128)[lane] = 0u;
        reinterpret_cast<float4 *>(dst.icache + int64_t(b) * 128)[lane] =
            make_float4(0.f, 0.f, 0.f, 0.f);
        if (lane == 0) {
          dst.ik_scale[b] = 1.0f;
        }
      }
    }
  }
}

// Single-CTA subbatch control + sampling pack & finish (replaces 9+ PyTorch copy/fill nodes with 2).
__global__ void PackSubbatchKernel(int64_t *sub_ctl, const int64_t *full_ctl,
                                   float *sub_params, const float *full_params,
                                   int64_t *sub_seed, const int64_t *full_seed,
                                   int mask, int full_bs,
                                   int64_t token_stride) {
  const int t = threadIdx.x;
  int slots[4] = {0, 0, 0, 0};
  int width = 0;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    if (s < full_bs && ((mask >> s) & 1)) {
      slots[width++] = s;
    }
  }
  for (int i = 0; i < width; ++i) {
    const int s = slots[i];
    if (t < 11) {
      sub_ctl[i * 16 + t] = full_ctl[s * 16 + t];
    } else if (t == 11) {
      sub_ctl[i * 16 + 11] = token_stride;
    } else if (t == 12) {
      sub_ctl[i * 16 + 12] = (i == 0) ? 0 : int64_t(s - slots[0]) * token_stride;
    }
    if (sub_params != nullptr && full_params != nullptr && t < 5) {
      sub_params[i * 5 + t] = full_params[s * 5 + t];
    }
    if (sub_seed != nullptr && full_seed != nullptr && t == 0) {
      sub_seed[i] = full_seed[s];
    }
  }
}

__global__ void FinishSubbatchKernel(int64_t *full_ctl, const int64_t *sub_ctl,
                                     int mask, int full_bs) {
  const int t = threadIdx.x;
  if (t < full_bs) {
    full_ctl[t * 16 + 6] = 0;
  }
  __syncwarp();
  int width = 0;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    if (s < full_bs && ((mask >> s) & 1)) {
      if (t < 11) {
        full_ctl[s * 16 + t] = sub_ctl[width * 16 + t];
      }
      ++width;
    }
  }
}

__global__ void AdaptiveUpdateKernel(const int64_t *control,
                                     const float *confidence, float *state_f,
                                     int *state_i, int *pinned_out,
                                     int batch_size, int cur_m,
                                     int is_tree_m8) {
  if (threadIdx.x != 0)
    return;
  int live_mask = 0, active_reqs = 0, sum_al = 0, all_saturated = 1;
  float sum_conf = 0.f;
  int n_conf = 0;
  const int draft_rows = cur_m - 1;
  const int sat_cap = (cur_m == 8 && is_tree_m8 == 1) ? 6 : cur_m;
  const int conf_cap = (cur_m == 8 && is_tree_m8 == 1) ? 5 : draft_rows;
  for (int r = 0; r < batch_size; ++r) {
    const int64_t *c = control + r * 16;
    if (!c[4])
      live_mask |= (1 << r);
    const int cnt = int(c[6]);
    if (cnt > 0) {
      ++active_reqs;
      sum_al += cnt;
      if (cnt < sat_cap)
        all_saturated = 0;
      const int steps = cnt < conf_cap ? cnt : conf_cap;
      for (int s = 0; s < steps; ++s) {
        sum_conf += confidence[r * draft_rows + s];
        ++n_conf;
      }
    }
  }

  float ema_al = state_f[0];
  float ema_conf = state_f[1];
  const float cost_m4 = state_f[2], cost_m6 = state_f[3];
  const float up_conf_m6 = state_f[5], up_conf_m8 = state_f[6],
              down_al_m4 = state_f[7];

  const int allowed = state_i[0];
  int streak_full = state_i[2];
  int streak_low = state_i[3];

  if (cur_m == 4)
    state_i[4] += 1;
  else if (cur_m == 6)
    state_i[5] += 1;
  else if (cur_m == 8)
    state_i[6] += 1;
  state_i[7] += sum_al;

  if (active_reqs > 0) {
    const float mean_al = float(sum_al) / float(active_reqs);
    const float mean_conf = n_conf > 0 ? (sum_conf / float(n_conf)) : ema_conf;
    ema_al = 0.55f * ema_al + 0.45f * mean_al;
    ema_conf = 0.55f * ema_conf + 0.45f * mean_conf;
    streak_full = all_saturated ? (streak_full + 1) : 0;
    streak_low = (mean_al <= down_al_m4) ? (streak_low + 1) : 0;

    const bool has4 = (allowed & 1) != 0;
    const bool has6 = (allowed & 2) != 0;
    const bool has8 = (allowed & 4) != 0;
    const float ratio_6_4 = cost_m4 > 0.f ? (cost_m6 / cost_m4) : 1.05f;

    int next_w = cur_m;
    if (cur_m == 4) {
      if (has8 && is_tree_m8 > 0 && streak_full >= 1 && mean_conf >= up_conf_m8)
        next_w = 8;
      else if (has6 && (all_saturated || ema_al >= 3.1f || mean_conf >= up_conf_m6))
        next_w = 6;
      else if (!has4)
        next_w = has6 ? 6 : 8;
    } else if (cur_m == 6) {
      if (has4 && ((ratio_6_4 > 1.12f && ema_al < down_al_m4 && mean_conf < up_conf_m6) ||
                   (streak_low >= 2 && ema_conf < 0.56f))) {
        next_w = 4;
      } else if (has8) {
        if (is_tree_m8 > 0) {
          // Promote to Tree M8 on sustained full M6 saturation or very high confidence burst.
          if (streak_full >= 2 || (streak_full >= 1 && mean_conf >= 0.80f) || ema_al >= 4.3f)
            next_w = 8;
        } else {
          // Linear M8: promote only on sustained high-confidence saturated bursts.
          if ((streak_full >= 2 && mean_conf >= up_conf_m8) || (streak_full >= 1 && mean_conf >= 0.82f))
            next_w = 8;
        }
      }
    } else { // cur_m == 8
      if (is_tree_m8 > 0) {
        if (has4 && streak_low >= 2 && ema_conf < 0.54f)
          next_w = 4;
        else if (has6 && ratio_6_4 > 1.12f && ema_al < down_al_m4 + 0.3f && mean_conf < 0.58f)
          next_w = has4 ? 4 : 6;
        else if (has6 && streak_full == 0 && mean_al < 4.0f && ema_al < 3.85f)
          next_w = 6;
      } else {
        // Linear M8: drop back to M6 immediately when AL falls below break-even.
        if (mean_al < 4.5f && ema_al < 4.6f)
          next_w = has6 ? 6 : (has4 ? 4 : 8);
      }
    }
    state_f[0] = ema_al;
    state_f[1] = ema_conf;
    state_i[1] = next_w;
    state_i[2] = streak_full;
    state_i[3] = streak_low;
  }
  const int chosen = state_i[1];
  __threadfence_system();
  asm volatile("st.volatile.global.s32 [%0], %1;" ::"l"(pinned_out), "r"(chosen) : "memory");
  asm volatile("st.volatile.global.s32 [%0], %1;" ::"l"(pinned_out + 1), "r"(live_mask) : "memory");
}

} // namespace nexrt::dsv4_flash

extern "C" int DsparkBridgeImport(
    const nexrt::dsv4_flash::BridgeLaunchArgs *host_args,
    cudaStream_t stream) {
  using namespace nexrt::dsv4_flash;
  if (!host_args || host_args->context < 0)
    return cudaErrorInvalidValue;
  BridgeLaunchArgs args = *host_args;
  BridgeRingsAndStateKernel<<<46, 256, 0, stream>>>(args);
  const int csa_blocks =
      args.clear_tail ? args.max_dest_capacity : (args.context / 4);
  if (csa_blocks > 0) {
    int grid_x = (csa_blocks + 7) / 8;
    if (grid_x < 1)
      grid_x = 1;
    if (grid_x > 256)
      grid_x = 256;
    BridgeCompressedKernel<<<dim3(grid_x, 41), 256, 0, stream>>>(args);
  }
  return cudaGetLastError();
}

extern "C" int DsparkPackSubbatch(int64_t *sub_ctl, const int64_t *full_ctl,
                                  float *sub_params, const float *full_params,
                                  int64_t *sub_seed, const int64_t *full_seed,
                                  int mask, int full_bs, int64_t token_stride,
                                  cudaStream_t stream) {
  nexrt::dsv4_flash::PackSubbatchKernel<<<1, 32, 0, stream>>>(
      sub_ctl, full_ctl, sub_params, full_params, sub_seed, full_seed, mask,
      full_bs, token_stride);
  return cudaGetLastError();
}

extern "C" int DsparkFinishSubbatch(int64_t *full_ctl, const int64_t *sub_ctl,
                                    int mask, int full_bs,
                                    cudaStream_t stream) {
  nexrt::dsv4_flash::FinishSubbatchKernel<<<1, 32, 0, stream>>>(
      full_ctl, sub_ctl, mask, full_bs);
  return cudaGetLastError();
}

extern "C" int DsparkAdaptiveUpdate(const int64_t *control,
                                    const float *confidence, float *state_f,
                                    int *state_i, int *pinned_out,
                                    int batch_size, int cur_m, int is_tree_m8,
                                    cudaStream_t stream) {
  nexrt::dsv4_flash::AdaptiveUpdateKernel<<<1, 32, 0, stream>>>(
      control, confidence, state_f, state_i, pinned_out, batch_size, cur_m,
      is_tree_m8);
  return cudaGetLastError();
}
