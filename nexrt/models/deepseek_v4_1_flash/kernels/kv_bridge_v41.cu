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

// DeepSeek-V4.1-Flash-1017 SGLang Prefill -> dsv41_flash Decode State Bridge
// & NVSwitch4 Multimem Rail-Striped Broadcast Kernels (SM90a).
//
// Supports BOTH deployment modes with 100% unmodified SGLang H200 Prefill:
//   1. Co-located: direct GPU-to-GPU ingest from SGLang's live KVLayout.V4
//      (584 B/tok: 448 FP8 nope + 64 BF16 rope + 7 UE8M0 scales) + MXFP4 Indexer K
//      (68 B/tok) + Ratio-2 CompressStatePool into dsv41_flash's native BF16 SWA rings
//      + compact NVFP4 (288 B/tok) compressed KV pools.
//   2. Multi-P -> 1-D PD Disaggregation: rail-striped 1/8 RDMA landing -> local V4->NVFP4
//      2.03x compression -> hardware NVSwitch4 `multimem.st` AllGather across TP=8!

#include "common.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace nexrt::dsv41_flash {

constexpr int kV4NopeDim = 448;
constexpr int kV4RopeDim = 64;
constexpr int kV4DataRowBytes = 576;   // 448 B FP8 nope + 128 B BF16 rope
constexpr int kV4ScaleRowBytes = 8;    // 7 B UE8M0 scales (1 per 64 nope) + 1 B pad
constexpr int kNvlsBcastMaxSpins = 1 << 26;

// Decode one element col in [0..511] from an SGLang KVLayout.V4 page buffer.
__device__ __forceinline__ float LoadSglangV4Elem(
    const uint8_t *__restrict__ buf, int page_size, int page_bytes, int loc, int col) {
  const int page = loc / page_size;
  const int off = loc - page * page_size;
  const size_t page_base = size_t(page) * size_t(page_bytes);
  const size_t data_base = page_base + size_t(off) * kV4DataRowBytes;
  if (col < kV4NopeDim) {
    const uint8_t q = buf[data_base + col];
    const size_t scale_base =
        page_base + size_t(page_size) * kV4DataRowBytes + size_t(off) * kV4ScaleRowBytes;
    const uint8_t e8 = buf[scale_base + (col >> 6)];
    return E4M3ToFloat(q) * ScaleValue(e8);
  } else {
    const int r = col - kV4NopeDim;
    const __nv_bfloat16 *rp = reinterpret_cast<const __nv_bfloat16 *>(buf + data_base + kV4NopeDim);
    return __bfloat162float(rp[r]);
  }
}

// ============================================================================
// 1. Ingest SGLang KVLayout.V4 SWA KV (40 target layers or 3 draft layers)
//    -> dsv41_flash BF16 ring [num_layers, dst_bs, 144, 512]
//    Grid: dim3(num_layers, n_win), 256 threads/CTA (2 dims/thread = 512 exact).
// ============================================================================
__global__ void IngestSglangV4SwaToRingKernel(
    const uint64_t *__restrict__ layer_buf_ptrs,  // [num_layers] device pointers to uint8[num_pages, page_bytes]
    int num_layers,
    int page_size,
    int page_bytes,
    const int32_t *__restrict__ loc_table,        // optional [seq_len] SWA loc; nullptr -> ring formula
    int req_pool_idx,
    int ring_stride,
    int start_pos,                                // max(0, seq_len - 128)
    int n_win,                                    // min(seq_len, 128)
    int dst_slot,
    int dst_bs,
    __nv_bfloat16 *__restrict__ dst_rings         // [num_layers, dst_bs, 144, 512]
) {
  const int l = blockIdx.x;
  const int wi = blockIdx.y;
  if (l >= num_layers || wi >= n_win) return;
  const int pos = start_pos + wi;
  const int loc = loc_table ? loc_table[pos] : (req_pool_idx * ring_stride + (pos % ring_stride));
  const uint8_t *buf = reinterpret_cast<const uint8_t *>(layer_buf_ptrs[l]);

  const int t = threadIdx.x;  // 0..255
  const int ring_slot = pos % kSpecWindowSlots;
  __nv_bfloat16 *dst = dst_rings + ((size_t(l) * dst_bs + dst_slot) * kSpecWindowSlots + ring_slot) * kHeadDim;

  const int c0 = t;
  const int c1 = t + 256;
  dst[c0] = __float2bfloat16_rn(LoadSglangV4Elem(buf, page_size, page_bytes, loc, c0));
  dst[c1] = __float2bfloat16_rn(LoadSglangV4Elem(buf, page_size, page_bytes, loc, c1));
}

// ============================================================================
// 2. Ingest SGLang KVLayout.V4 Compressed KV (584 B/slot) -> dsv41_flash Native NVFP4 (288 B/slot)!
//    Matches CompressFinishKernel bit-for-bit: block=16, scale=E4M3, floor=6*2^-9.
//    Grid: dim3(num_comp_slots), 256 threads/CTA (8 warps x 2 blocks of 32 = 512 dims).
// ============================================================================
__global__ void IngestSglangV4CompToNvfp4Kernel(
    const uint8_t *__restrict__ src_buf,          // SGLang KVLayout.V4 compressed pool [num_pages, page_bytes]
    int page_size,
    int page_bytes,
    const int32_t *__restrict__ comp_loc_table,   // optional [num_comp_slots]; nullptr -> contiguous 0..N-1
    int start_comp_slot,                          // destination offset in [0..max_comp_cap)
    int num_comp_slots,
    int dst_slot,
    int dst_bs,
    int max_comp_cap,
    uint8_t *__restrict__ ckv_data_src,           // [dst_bs, max_comp_cap, 256]
    uint8_t *__restrict__ ckv_scale_src           // [dst_bs, max_comp_cap, 32]
) {
  const int j = blockIdx.x;
  if (j >= num_comp_slots) return;
  const int loc = comp_loc_table ? comp_loc_table[j] : j;
  const int comp_slot = start_comp_slot + j;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;

  uint8_t *dst_d = ckv_data_src + (size_t(dst_slot) * max_comp_cap + comp_slot) * 256;
  uint8_t *dst_s = ckv_scale_src + (size_t(dst_slot) * max_comp_cap + comp_slot) * 32;

#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const int blk32 = warp * 2 + b;
    const int col = blk32 * 32 + lane;
    const float v = LoadSglangV4Elem(src_buf, page_size, page_bytes, loc, col);

    // Exact NVFP4 (block=16, E4M3 scale, floor=6*2^-9) matching CompressFinishKernel
    const float amax16 = fmaxf(HalfWarpMax(fabsf(v)), 6.0f * (1.0f / 512.0f));
    const uint8_t s_e4m3 = __nv_cvt_float_to_fp8(amax16 * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
    const float s_f = E4M3ToFloat(s_e4m3);
    const uint8_t nib = FloatToE2M1(v / s_f);
    const uint8_t hi_nib = static_cast<uint8_t>(__shfl_down_sync(0xffffffffu, unsigned(nib), 1));
    if ((lane & 1) == 0) dst_d[col >> 1] = nib | (hi_nib << 4);
    if ((lane & 15) == 0) dst_s[col >> 4] = s_e4m3;
  }
}

// ============================================================================
// 3. Ingest SGLang MXFP4 Indexer K (68 B/slot: [page_size*64 | page_size*4])
//    -> dsv41_flash ik_data [dst_bs, max_comp_cap, 64] & ik_scale [dst_bs, max_comp_cap, 4]
//    ZERO requantization — exact bit-identical vectorized copy!
//    Grid: dim3(ceil_div(num_comp_slots, 4)), 256 threads/CTA (64 threads per slot).
// ============================================================================
__global__ void IngestSglangV4IndexerKKernel(
    const uint8_t *__restrict__ src_buf,          // [num_pages, page_size * 68]
    int page_size,
    const int32_t *__restrict__ comp_loc_table,   // optional [num_comp_slots]; nullptr -> contiguous 0..N-1
    int start_comp_slot,
    int num_comp_slots,
    int dst_slot,
    int max_comp_cap,
    uint8_t *__restrict__ ik_data_src,            // [dst_bs, max_comp_cap, 64]
    uint8_t *__restrict__ ik_scale_src            // [dst_bs, max_comp_cap, 4]
) {
  const int sub = threadIdx.x >> 6;   // 0..3 (4 slots per CTA)
  const int byte_i = threadIdx.x & 63;
  const int j = blockIdx.x * 4 + sub;
  if (j >= num_comp_slots) return;

  const int loc = comp_loc_table ? comp_loc_table[j] : j;
  const int page = loc / page_size;
  const int off = loc - page * page_size;
  const size_t page_stride = size_t(page_size) * 68;
  const size_t page_base = size_t(page) * page_stride;

  const int comp_slot = start_comp_slot + j;
  ik_data_src[(size_t(dst_slot) * max_comp_cap + comp_slot) * 64 + byte_i] =
      src_buf[page_base + size_t(off) * 64 + byte_i];
  if (byte_i < 4) {
    ik_scale_src[(size_t(dst_slot) * max_comp_cap + comp_slot) * 4 + byte_i] =
        src_buf[page_base + size_t(page_size) * 64 + size_t(off) * 4 + byte_i];
  }
}

// ============================================================================
// 4. Ingest SGLang Ratio-2 Pending Compressor State (3 layers x [kv[512], score[512]] FP32)
//    Grid: dim3(3), 256 threads/CTA (2 dims/thread = 512 exact).
// ============================================================================
__global__ void IngestSglangRatio2PendingKernel(
    const uint64_t *__restrict__ state_buf_ptrs,  // [3] device pointers to float32[size, 1024]
    int state_loc,                                // < 0 if seq_len % 2 == 0 (resets to 0 / -inf)
    int dst_slot,
    int dst_bs,
    float *__restrict__ pending_kv,               // [3, dst_bs, 512]
    float *__restrict__ pending_sc                // [3, dst_bs, 512]
) {
  const int src = blockIdx.x;
  const int t = threadIdx.x;
  const size_t d_off = (size_t(src) * dst_bs + dst_slot) * kHeadDim;
  if (state_loc < 0) {
    pending_kv[d_off + t] = 0.0f;
    pending_kv[d_off + t + 256] = 0.0f;
    pending_sc[d_off + t] = -INFINITY;
    pending_sc[d_off + t + 256] = -INFINITY;
    return;
  }
  const float *s_row =
      reinterpret_cast<const float *>(state_buf_ptrs[src]) + size_t(state_loc) * (2 * kHeadDim);
  pending_kv[d_off + t] = s_row[t];
  pending_kv[d_off + t + 256] = s_row[t + 256];
  pending_sc[d_off + t] = s_row[kHeadDim + t];
  pending_sc[d_off + t + 256] = s_row[kHeadDim + t + 256];
}

// ============================================================================
// 5. Hardware NVSwitch4 `multimem.st` Rail-Striped AllGather for PD Disaggregation!
//    Each rank r in 0..7 holds its 1/8 stripe of `dst_buf` (bytes [stripe_off, stripe_off + stripe_bytes)),
//    already converted to compact NVFP4/BF16!
//    Streams in `slab_bytes` (e.g., 16 MB) waves over our NVLS symmetric slab:
//      Step A: Each rank writes its 1/8 chunk of the current wave via 16B `multimem.st.v4.u32`
//              directly into ALL 8 GPUs' symmetric slab simultaneously!
//      Step B: 1 single 4-byte `multimem.red.release.sys.global.add.u32` + `ld.acquire.sys` barrier.
//      Step C: Each rank copies the other 7 ranks' stripes from local slab -> `dst_buf`!
//    Grid: dim3(128), 256 threads/CTA (128 CTAs saturate H200 NVSwitch4 + HBM3e!).
// ============================================================================
__global__ void NvlsMultimemPublishStripeKernel(
    const uint4 *__restrict__ src_stripe,  // local 1/8 stripe [n_vec16] (16B aligned)
    uint64_t slab_mc_dst,                  // multicast VA of destination offset in slab
    size_t n_vec16,
    uint64_t bar_mc,                       // multicast VA of uint32 barrier word
    uint32_t *__restrict__ local_cta_cnt,  // [1] device CTA completion counter (zeroed by last CTA)
    int n_ctas
) {
  const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < n_vec16; i += stride) {
    const uint4 v = src_stripe[i];
    const uint64_t lo = (uint64_t(v.y) << 32) | uint64_t(v.x);
    const uint64_t hi = (uint64_t(v.w) << 32) | uint64_t(v.z);
    asm volatile("multimem.st.relaxed.sys.global.u64 [%0], %1;"
                 :: "l"(slab_mc_dst + i * 16ull), "l"(lo) : "memory");
    asm volatile("multimem.st.relaxed.sys.global.u64 [%0], %1;"
                 :: "l"(slab_mc_dst + i * 16ull + 8ull), "l"(hi) : "memory");
  }
  __syncthreads();
  __threadfence_system();
  if (threadIdx.x == 0) {
    const uint32_t done = atomicAdd(local_cta_cnt, 1u) + 1u;
    if (done == static_cast<uint32_t>(n_ctas)) {
      *local_cta_cnt = 0u;
      asm volatile("multimem.red.release.sys.global.add.u32 [%0], 1;"
                   :: "l"(bar_mc) : "memory");
    }
  }
}

__global__ void NvlsMultimemWaitAndCopyKernel(
    const uint4 *__restrict__ slab_local,  // local symmetric slab [8 * chunk_vec16]
    uint4 *__restrict__ dst_buf,           // destination buffer [8 * stripe_total_vec16]
    size_t chunk_vec16,
    size_t stripe_total_vec16,
    size_t off_vec16,
    const uint32_t *__restrict__ bar_local,
    uint32_t target,
    const uint32_t *__restrict__ bar_done_local,
    uint64_t bar_done_mc,
    uint32_t *__restrict__ local_cta_cnt,
    int n_ctas,
    int *__restrict__ status
) {
  if (threadIdx.x == 0) {
    uint32_t v = 0;
    for (int spin = 0; spin < kNvlsBcastMaxSpins; ++spin) {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                   : "=r"(v) : "l"(bar_local) : "memory");
      if (v >= target) break;
      __nanosleep(32);
    }
    if (v < target && status) atomicOr(status, 4);
  }
  __syncthreads();

  const size_t total_vec16 = chunk_vec16 * 8;
  const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < total_vec16; i += stride) {
    const size_t r = i / chunk_vec16;
    const size_t in_r = i - r * chunk_vec16;
    dst_buf[r * stripe_total_vec16 + off_vec16 + in_r] = slab_local[i];
  }
  // Ensure all 8 ranks finished reading slab_local before the next wave can reuse it!
  __syncthreads();
  __threadfence_system();
  if (threadIdx.x == 0 && bar_done_mc != 0ull) {
    const uint32_t done = atomicAdd(local_cta_cnt, 1u) + 1u;
    if (done == static_cast<uint32_t>(n_ctas)) {
      *local_cta_cnt = 0u;
      asm volatile("multimem.red.release.sys.global.add.u32 [%0], 1;"
                   :: "l"(bar_done_mc) : "memory");
      uint32_t v = 0;
      for (int spin = 0; spin < kNvlsBcastMaxSpins; ++spin) {
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                     : "=r"(v) : "l"(bar_done_local) : "memory");
        if (v >= target) break;
        __nanosleep(32);
      }
      if (v < target && status) atomicOr(status, 8);
    }
  }
}

}  // namespace nexrt::dsv41_flash

using namespace nexrt::dsv41_flash;

extern "C" int IngestSglangV4SwaToRing(
    const uint64_t *layer_buf_ptrs, int num_layers, int page_size, int page_bytes,
    const int32_t *loc_table, int req_pool_idx, int ring_stride, int seq_len,
    int dst_slot, int dst_bs, void *dst_rings, cudaStream_t stream) {
  if (seq_len <= 0 || num_layers <= 0) return cudaSuccess;
  const int n_win = seq_len < 128 ? seq_len : 128;
  const int start_pos = seq_len - n_win;
  IngestSglangV4SwaToRingKernel<<<dim3(num_layers, n_win), dim3(256), 0, stream>>>(
      layer_buf_ptrs, num_layers, page_size, page_bytes, loc_table, req_pool_idx,
      ring_stride, start_pos, n_win, dst_slot, dst_bs, static_cast<__nv_bfloat16 *>(dst_rings));
  return cudaGetLastError();
}

extern "C" int IngestSglangV4CompToNvfp4(
    const void *src_buf, int page_size, int page_bytes, const int32_t *comp_loc_table,
    int start_comp_slot, int num_comp_slots, int dst_slot, int dst_bs, int max_comp_cap,
    void *ckv_data_src, void *ckv_scale_src, cudaStream_t stream) {
  if (num_comp_slots <= 0) return cudaSuccess;
  IngestSglangV4CompToNvfp4Kernel<<<dim3(num_comp_slots), dim3(256), 0, stream>>>(
      static_cast<const uint8_t *>(src_buf), page_size, page_bytes, comp_loc_table,
      start_comp_slot, num_comp_slots, dst_slot, dst_bs, max_comp_cap,
      static_cast<uint8_t *>(ckv_data_src), static_cast<uint8_t *>(ckv_scale_src));
  return cudaGetLastError();
}

extern "C" int IngestSglangV4IndexerK(
    const void *src_buf, int page_size, const int32_t *comp_loc_table,
    int start_comp_slot, int num_comp_slots, int dst_slot, int max_comp_cap,
    void *ik_data_src, void *ik_scale_src, cudaStream_t stream) {
  if (num_comp_slots <= 0) return cudaSuccess;
  const int n_ctas = (num_comp_slots + 3) / 4;
  IngestSglangV4IndexerKKernel<<<dim3(n_ctas), dim3(256), 0, stream>>>(
      static_cast<const uint8_t *>(src_buf), page_size, comp_loc_table,
      start_comp_slot, num_comp_slots, dst_slot, max_comp_cap,
      static_cast<uint8_t *>(ik_data_src), static_cast<uint8_t *>(ik_scale_src));
  return cudaGetLastError();
}

extern "C" int IngestSglangRatio2Pending(
    const uint64_t *state_buf_ptrs, int state_loc, int dst_slot, int dst_bs,
    float *pending_kv, float *pending_sc, cudaStream_t stream) {
  IngestSglangRatio2PendingKernel<<<dim3(3), dim3(256), 0, stream>>>(
      state_buf_ptrs, state_loc, dst_slot, dst_bs, pending_kv, pending_sc);
  return cudaGetLastError();
}

extern "C" int NvlsAllGatherStripeWave(
    const void *src_stripe, uint64_t slab_mc_dst, size_t chunk_bytes,
    const void *slab_local, void *dst_buf, size_t stripe_total_bytes, size_t off_bytes,
    const void *bar_local, uint64_t bar_mc,
    const void *bar_done_local, uint64_t bar_done_mc,
    uint32_t target, uint32_t *local_cta_cnt, int *status, cudaStream_t stream) {
  constexpr int kCtas = 128;
  const size_t chunk_vec16 = chunk_bytes / 16;
  const size_t stripe_total_vec16 = stripe_total_bytes / 16;
  const size_t off_vec16 = off_bytes / 16;
  NvlsMultimemPublishStripeKernel<<<dim3(kCtas), dim3(256), 0, stream>>>(
      static_cast<const uint4 *>(src_stripe), slab_mc_dst, chunk_vec16,
      bar_mc, local_cta_cnt, kCtas);
  cudaError_t rc = cudaGetLastError();
  if (rc != cudaSuccess) return rc;
  NvlsMultimemWaitAndCopyKernel<<<dim3(kCtas), dim3(256), 0, stream>>>(
      static_cast<const uint4 *>(slab_local), static_cast<uint4 *>(dst_buf),
      chunk_vec16, stripe_total_vec16, off_vec16,
      static_cast<const uint32_t *>(bar_local), target,
      static_cast<const uint32_t *>(bar_done_local), bar_done_mc,
      local_cta_cnt, kCtas, status);
  return cudaGetLastError();
}
