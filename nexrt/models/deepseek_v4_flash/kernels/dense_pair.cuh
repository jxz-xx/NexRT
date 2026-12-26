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
#include "pdl.cuh"
// Weight-as-A FP8 WGMMA: the eight decode rows are MMA's N dimension.
// Adjacent independent K128 blocks share a CTA and async-copy pipeline.
// Their scaled FP32 fold remains ordered exactly as before.
struct DensePairArgs {
  const uint8_t *x, *xs, *w[2], *ws[2];
  float *parts[2];
  void *out[2];
  int n[2], k, mode[2];
  const int64_t *index_position;
  uint32_t *q_ready, *q_consumed;
};

template <int Chunk> struct DensePairMemory {
  __align__(1024) uint8_t sa[Chunk][64 * 128];
  __align__(1024) uint8_t sb[Chunk][kTileRows * 128];
};
// PrefetchWeights: the caller has not waited for its predecessor; the
// immutable weight tiles are requested first, then griddepcontrol.wait, then
// the activations (the same bytes into the same stages).
template <int Chunk, bool PrefetchWeights = false>
__device__ void DensePairProductBody(const DensePairArgs &a, int tile_id,
                                     int split,
                                     DensePairMemory<Chunk> &memory) {
  auto &sa = memory.sa;
  auto &sb = memory.sb;
  const int which = tile_id >= a.n[0] / 64;
  const int tile = tile_id - (which ? a.n[0] / 64 : 0);
  const int n = a.n[which], blocks = a.k / 128;
  const int first = split * Chunk, t = threadIdx.x;
  auto load_weight = [&](int s) {
    const int block = min(first + s, blocks - 1);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int vec = t + v * 128, r = vec / 8, c = vec % 8;
      Copy16(reinterpret_cast<uint4 *>(sa[s]) + (vec ^ (r & 7)),
             a.w[which] + (tile * 64 + r) * a.k + block * 128 + c * 16);
    }
  };
  auto *activation = a.x;
  auto load_activation = [&](int s) {
    const int block = min(first + s, blocks - 1);
    for (int v = t; v < kTileRows * 8; v += 128)
      Copy16(reinterpret_cast<uint4 *>(sb[s]) + (v ^ ((v / 8) & 7)),
             activation + (v / 8) * a.k + block * 128 + (v % 8) * 16);
  };
  if constexpr (PrefetchWeights) {
#pragma unroll
    for (int s = 0; s < Chunk; ++s)
      load_weight(s);
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("" : "+l"(activation) :: "memory");
#pragma unroll
    for (int s = 0; s < Chunk; ++s) {
      load_activation(s);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  } else {
#pragma unroll
    for (int s = 0; s < Chunk; ++s) {
      load_weight(s);
      load_activation(s);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  }
#pragma unroll
  for (int s = 0; s < Chunk; ++s) {
    // Two stages are enough to overlap the following K128 transfer with MMA.
    if (s == 0 && Chunk == 2)
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    else
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    const uint64_t ad = NativeDescriptor(sa[s]), bd = NativeDescriptor(sb[s]);
    float acc[kTileAcc] = {};
    RowFence(acc);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      RowMmaSS(acc, ad + kk * 2, bd + kk * 2);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    RowWait(acc);
    if (first + s < blocks) {
#pragma unroll
      for (int j = 0; j < kTileAcc; ++j) {
        const int row = AccRow(t % 32, j);
        const int col = tile * 64 + (t / 32) * 16 + (t % 32) / 4 + ((j % 4) / 2) * 8;
        a.parts[which][((first + s) * kTileRows + row) * n + col] = acc[j];
      }
    }
  }
}

template <int Chunk>
__global__ void DensePairProduct(const __grid_constant__ DensePairArgs a) {
  __shared__ DensePairMemory<Chunk> memory;
  NEXRT_PDL_TRIGGER();
  DensePairProductBody<Chunk, true>(a, blockIdx.x, blockIdx.y, memory);
}

template <int Blocks, int Threads>
__global__ void DensePairFold(const __grid_constant__ DensePairArgs a) {
  NEXRT_PDL_ENTER();
  const int global = blockIdx.x * Threads + threadIdx.x;
  const int which = global >= kRows * a.n[0];
  const int i = global - (which ? kRows * a.n[0] : 0), n = a.n[which];
  if (i >= kRows * n)
    return;
  const int row = i / n, col = i % n;
  float total = 0.f;
#pragma unroll
  for (int b = 0; b < Blocks; ++b) {
    const float scale = scale_value(a.ws[which][(col / 128) * Blocks + b]) *
                        scale_value(a.xs[row * (a.k / 32) + b * 4]);
    total = fmaf(a.parts[which][b * kTileRows * n + i], scale, total);
  }
  const int offset = a.mode[which] == 3 ? (row * 7 + 6) * n + col : i;
  if (a.mode[which] == 3 || a.mode[which] == 4)
    static_cast<float *>(a.out[which])[offset] = total;
  else
    static_cast<__nv_bfloat16 *>(a.out[which])[offset] =
        __float2bfloat16_rn(total);
}

// Full K1024 per CTA, 32 useful output features in the native m64n8 atom.
// Like DeepGEMM's small-M SM90 path, the upper 32 MMA rows are padding.
// Weight-as-A register fragments avoid loading those padded rows from HBM.
struct WoBMailbox {
  uint64_t multicast;
  uint32_t *published;
  int rank;
};
__device__ __forceinline__ void DenseStreamWaitBarrier(unsigned long long *bar, int parity) {
  const unsigned addr = __cvta_generic_to_shared(bar);
  unsigned done;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; "
                 "selp.u32 %0,1,0,p; }"
                 : "=r"(done) : "r"(addr), "r"(parity) : "memory");
  } while (!done);
}
__device__ __forceinline__ void DenseStreamArriveCpAsync(unsigned long long *bar) {
  const unsigned addr = __cvta_generic_to_shared(bar);
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
               :: "r"(addr) : "memory");
}
template <bool Pdl, bool IndexBypass, bool QReady, bool Publish>
__device__ __forceinline__ void DensePairStreamBody(const DensePairArgs &a, WoBMailbox mailbox) {
#if NEXRT_ROWS >= 8
  static_assert(!Publish);
  NEXRT_PDL_TRIGGER();
  if constexpr (!Pdl)
    asm volatile("griddepcontrol.wait;" ::: "memory");
  constexpr int Stages = 5, PreloadW = 4;
  __shared__ __align__(1024) uint8_t xb[Stages][kTileRows * 128];
  __shared__ __align__(16) uint4 wa[Stages][4 * 64];
  __shared__ unsigned long long mbar_w[8], mbar_x[8], consumed[3];
  __shared__ uint32_t expected;
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  if (t < 8) {
    const unsigned mw = __cvta_generic_to_shared(mbar_w + t);
    const unsigned mx = __cvta_generic_to_shared(mbar_x + t);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" :: "r"(mw) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" :: "r"(mx) : "memory");
  }
  if (t >= 8 && t < 11) {
    const unsigned mc = __cvta_generic_to_shared(consumed + (t - 8));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;" :: "r"(mc) : "memory");
  }
  __syncthreads();
  const int which = blockIdx.x >= a.n[0] / 32;
  const int tile = blockIdx.x - (which ? a.n[0] / 32 : 0), n = a.n[which];
  const auto *weight = reinterpret_cast<const uint4 *>(a.w[which]);
  auto *activation = a.x;
  auto *scales = a.xs;
  auto load_weight_warp = [&](int block) {
    const int stage = block % Stages;
#pragma unroll
    for (int v = 0; v < 8; ++v)
      Copy16(wa[stage] + lane + v * 32,
             weight + (tile * 8 + block) * 256 + lane + v * 32);
  };
  auto load_activation_warp = [&](int block) {
    const int stage = block % Stages;
#pragma unroll
    for (int v = 0; v < kTileRows / 4; ++v) {
      const int idx = lane + v * 32;
      Copy16(reinterpret_cast<uint4 *>(xb[stage]) + (idx ^ ((idx / 8) & 7)),
             activation + (idx / 8) * 1024 + block * 128 + (idx % 8) * 16);
    }
  };
  if constexpr (Pdl) {
    if (t >= 128) {
#pragma unroll
      for (int s = 0; s < PreloadW; ++s) {
        load_weight_warp(s);
        DenseStreamArriveCpAsync(mbar_w + s);
      }
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("" : "+l"(activation), "+l"(scales) :: "memory");
  }
  if constexpr (QReady) {
    if (t == 0)
      expected = a.q_consumed[blockIdx.x] + 1u;
    __syncthreads();
    if (t < kRows) {
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device> ready(a.q_ready[t]);
      while (ready.load(cuda::memory_order_acquire) != expected) {}
    }
    __syncthreads();
  }
  if (t >= 128) {
#pragma unroll
    for (int block = 0; block < 8; ++block) {
      if (block >= Stages)
        DenseStreamWaitBarrier(consumed + (block - Stages), 0);
      if (!Pdl || block >= PreloadW) {
        load_weight_warp(block);
        DenseStreamArriveCpAsync(mbar_w + block);
      }
      load_activation_warp(block);
      DenseStreamArriveCpAsync(mbar_x + block);
    }
    return;
  }
  const int row0 = 2 * (lane % 4);
  const uint8_t ws0 = a.ws[which][(tile / 4) * 8];
  uint8_t xs0[kTileRows / 4];
#pragma unroll
  for (int r = 0; r < kTileRows / 4; ++r)
    xs0[r] = scales[(row0 + r % 2 + (r / 2) * 8) * 32];
  float total[kTileAcc] = {};
#pragma unroll
  for (int block = 0; block < 8; ++block) {
    DenseStreamWaitBarrier(mbar_w + block, 0);
    DenseStreamWaitBarrier(mbar_x + block, 0);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    uint4 fragments[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      fragments[kk] =
          t < 64 ? wa[block % Stages][kk * 64 + t] : make_uint4(0, 0, 0, 0);
    float acc[kTileAcc] = {};
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    RowFence(acc);
    const uint64_t bd = NativeDescriptor(xb[block % Stages]);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      RowMmaRS(acc, fragments[kk].x, fragments[kk].y, fragments[kk].z,
               fragments[kk].w, bd + kk * 2);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    RowWait(acc);
    if (block < 3) {
      const unsigned mc = __cvta_generic_to_shared(consumed + block);
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(mc) : "memory");
    }
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j);
      const float scale =
          block == 0 ? scale_value(ws0) * scale_value(xs0[j % 2 + (j / 4) * 2])
                     : scale_value(a.ws[which][(tile / 4) * 8 + block]) *
                           scale_value(scales[row * 32 + block * 4]);
      total[j] = fmaf(acc[j], scale, total[j]);
    }
  }
  if (warp < 2) {
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j);
      const int col = tile * 32 + warp * 16 + lane / 4 + ((j % 4) / 2) * 8;
      const int offset =
          a.mode[which] == 3 ? (row * 7 + 6) * n + col : row * n + col;
      if (a.mode[which] == 3 || a.mode[which] == 4)
        static_cast<float *>(a.out[which])[offset] = total[j];
      else
        static_cast<__nv_bfloat16 *>(a.out[which])[offset] =
            __float2bfloat16_rn(total[j]);
    }
  }
  if constexpr (QReady) {
    if (t == 0)
      a.q_consumed[blockIdx.x] = expected;
  }
#else
  NEXRT_PDL_TRIGGER();
  if constexpr (!Pdl)
    asm volatile("griddepcontrol.wait;" ::: "memory");
  constexpr int Stages = 5, Prefetch = 4;
  __shared__ __align__(1024) uint8_t xb[Stages][kTileRows * 128];
  __shared__ __align__(16) uint4 wa[Stages][4 * 64];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int which = blockIdx.x >= a.n[0] / 32;
  if constexpr (kBypassCompleteCsa && IndexBypass && !Pdl) {
    // Preserve the ordinary query's early complete-set exit before setup.
    if (which == 1 && int(*a.index_position) <= kLastCompleteCsaPosition)
      return;
  }
  const int tile = blockIdx.x - (which ? a.n[0] / 32 : 0), n = a.n[which];
  const auto *weight = reinterpret_cast<const uint4 *>(a.w[which]);
  auto *activation = a.x;
  auto *scales = a.xs;
  auto load_weight = [&](int block) {
    const int stage = block % Stages;
#pragma unroll
    for (int v = 0; v < 2; ++v)
      Copy16(wa[stage] + t + v * 128,
             weight + (tile * 8 + block) * 256 + t + v * 128);
  };
  auto load_activation = [&](int block) {
    const int stage = block % Stages;
    for (int v = t; v < kTileRows * 8; v += 128)
      Copy16(reinterpret_cast<uint4 *>(xb[stage]) + (v ^ ((v / 8) & 7)),
             activation + (v / 8) * 1024 + block * 128 + (v % 8) * 16);
  };
  if constexpr (Pdl) {
    // Wait for Prepare before reading its current-round activations.
    // Only the immutable weight tile can overlap the predecessor here.
    load_weight(0);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("" : "+l"(activation), "+l"(scales)::"memory");
  }
  __shared__ uint32_t expected;
  if constexpr (QReady) {
    // Prepare triggers only after FrontFold completed. Previous invocations
    // of this owner have therefore finished before we read consumed epochs.
    if (t == 0)
      expected = a.q_consumed[blockIdx.x] + 1u;
    __syncthreads();
    if (t < kRows) {
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device> ready(a.q_ready[t]);
      while (ready.load(cuda::memory_order_acquire) != expected) {}
    }
    __syncthreads();
  }
  auto finish_dependency = [&]() {
    if constexpr (QReady) {
      if (t == 0)
        a.q_consumed[blockIdx.x] = expected;
    }
  };
  if constexpr (kBypassCompleteCsa && IndexBypass && Pdl) {
    // Retire the outstanding preload and acknowledge the Q epoch even on a bypass.
    if (which == 1 && int(*a.index_position) <= kLastCompleteCsaPosition) {
      if constexpr (Pdl)
        asm volatile("cp.async.wait_all;" ::: "memory");
      finish_dependency();
      return;
    }
  }
#pragma unroll
  for (int block = 0; block < Prefetch; ++block) {
    if (!Pdl || block >= 1)
      load_weight(block);
    load_activation(block);
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  // v49: block 0's three scale bytes (the weight block scale and the thread's
  // two rows' activation scales) with the copies, so their L2 round overlaps
  // the first block's HBM data instead of following its MMA; later blocks'
  // bytes share these lines and are issued before their MMA as before.
  const int row0 = 2 * (lane % 4);
  const uint8_t ws0 = a.ws[which][(tile / 4) * 8];
  uint8_t xs0[kTileRows / 4];
#pragma unroll
  for (int r = 0; r < kTileRows / 4; ++r)
    xs0[r] = scales[(row0 + r % 2 + (r / 2) * 8) * 32];
  float total[kTileAcc] = {};
#pragma unroll
  for (int block = 0; block < 8; ++block) {
    if (block + Prefetch <= 8)
      asm volatile("cp.async.wait_group 3;" ::: "memory");
    else
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (block + Prefetch < 8) {
      load_weight(block + Prefetch);
      load_activation(block + Prefetch);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    uint4 fragments[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      fragments[kk] =
          t < 64 ? wa[block % Stages][kk * 64 + t] : make_uint4(0, 0, 0, 0);
    float acc[kTileAcc] = {};
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    RowFence(acc);
    const uint64_t bd = NativeDescriptor(xb[block % Stages]);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      RowMmaRS(acc, fragments[kk].x, fragments[kk].y, fragments[kk].z,
               fragments[kk].w, bd + kk * 2);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    RowWait(acc);
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j);
      const float scale =
          block == 0 ? scale_value(ws0) * scale_value(xs0[j % 2 + (j / 4) * 2])
                     : scale_value(a.ws[which][(tile / 4) * 8 + block]) *
                           scale_value(scales[row * 32 + block * 4]);
      total[j] = fmaf(acc[j], scale, total[j]);
    }
  }
  if (warp < 2) {
    uint32_t publication = 0;
    if constexpr (Publish) {
      if (lane == 0) {
        // Sender and receiver both skip epoch zero and preserve plane parity at wrap.
        unsigned &saved = mailbox.published[tile * 2 + warp];
        publication = saved + 1u;
        if (publication == 0)
          publication = 2;
        saved = publication;
      }
      publication = __shfl_sync(0xffffffffu, publication, 0);
    }
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j);
      const int col = tile * 32 + warp * 16 + lane / 4 + ((j % 4) / 2) * 8;
      const int offset =
          a.mode[which] == 3 ? (row * 7 + 6) * n + col : row * n + col;
      if constexpr (Publish) {
        const float next = __shfl_down_sync(0xffffffff, total[j], 4);
        if (row < kRows && (col & 1) == 0) {
          const __nv_bfloat162 pair = __floats2bfloat162_rn(total[j], next);
          static_cast<__nv_bfloat162 *>(a.out[0])[row * 2048 + col / 2] = pair;
          uint32_t bits;
          memcpy(&bits, &pair, sizeof(bits));
          const uint64_t packet = (uint64_t(publication) << 32) | bits;
          const int slot = (((publication - 1) & 1) * 8 + mailbox.rank) * kRows * 2048
                         + row * 2048 + col / 2;
          asm volatile("multimem.st.relaxed.sys.global.u64 [%0], %1;"
                       :: "l"(mailbox.multicast + uint64_t(slot) * 8), "l"(packet) : "memory");
        }
      } else if (a.mode[which] == 3 || a.mode[which] == 4)
        static_cast<float *>(a.out[which])[offset] = total[j];
      else
        static_cast<__nv_bfloat16 *>(a.out[which])[offset] =
            __float2bfloat16_rn(total[j]);
    }
  }
  finish_dependency();
#endif
}
constexpr int kDenseStreamThreads = kRows >= 8 ? 160 : 128;
#if NEXRT_ROWS == 8 || NEXRT_ROWS == 12 || NEXRT_ROWS == 16
__global__ void DensePairStreamBulk(const __grid_constant__ DensePairArgs a) {
  NEXRT_PDL_TRIGGER();
  constexpr int Stages = 8, XbStages = kRows == 8 ? 8 : 7;
  __shared__ __align__(1024) uint8_t xb[XbStages][kTileRows * 128];
  __shared__ __align__(128) uint4 wa[Stages][4 * 64];
  __shared__ unsigned long long mbar_w, mbar_x[Stages], mbar_x_free;
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  if (t < Stages) {
    const unsigned mx = __cvta_generic_to_shared(mbar_x + t);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" :: "r"(mx) : "memory");
  }
  if constexpr (XbStages < Stages) {
    if (t == Stages) {
      const unsigned mf = __cvta_generic_to_shared(&mbar_x_free);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;" :: "r"(mf) : "memory");
    }
  }
  const int tile = blockIdx.x, n = a.n[0];
  const auto *weight = reinterpret_cast<const uint4 *>(a.w[0]);
  auto *activation = a.x;
  auto *scales = a.xs;
  if (t == 128) {
    const unsigned bar = __cvta_generic_to_shared(&mbar_w);
    const unsigned addr = __cvta_generic_to_shared(wa);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 32768;" :: "r"(bar) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1], 32768, [%2];"
                 :: "r"(addr), "l"(weight + tile * 2048), "r"(bar) : "memory");
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("" : "+l"(activation), "+l"(scales) :: "memory");
  if (t >= 128) {
#pragma unroll
    for (int block = 0; block < Stages; ++block) {
      if constexpr (XbStages < Stages) {
        if (block >= XbStages)
          DenseStreamWaitBarrier(&mbar_x_free, 0);
      }
      const int xstage = block % XbStages;
#pragma unroll
      for (int v = 0; v < kTileRows / 4; ++v) {
        const int idx = lane + v * 32;
        Copy16(reinterpret_cast<uint4 *>(xb[xstage]) + (idx ^ ((idx / 8) & 7)),
               activation + (idx / 8) * 1024 + block * 128 + (idx % 8) * 16);
      }
      DenseStreamArriveCpAsync(mbar_x + block);
    }
    return;
  }
  const int row0 = 2 * (lane % 4);
  const uint8_t ws0 = a.ws[0][(tile / 4) * 8];
  uint8_t xs0[kTileRows / 4];
#pragma unroll
  for (int r = 0; r < kTileRows / 4; ++r)
    xs0[r] = scales[(row0 + r % 2 + (r / 2) * 8) * 32];
  float total[kTileAcc] = {};
  DenseStreamWaitBarrier(&mbar_w, 0);
#pragma unroll
  for (int block = 0; block < Stages; ++block) {
    DenseStreamWaitBarrier(mbar_x + block, 0);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    uint4 fragments[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      fragments[kk] = t < 64 ? wa[block][kk * 64 + t] : make_uint4(0, 0, 0, 0);
    float acc[kTileAcc] = {};
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    RowFence(acc);
    const uint64_t bd = NativeDescriptor(xb[block % XbStages]);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      RowMmaRS(acc, fragments[kk].x, fragments[kk].y, fragments[kk].z,
               fragments[kk].w, bd + kk * 2);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    RowWait(acc);
    if constexpr (XbStages < Stages) {
      if (block == 0) {
        const unsigned mf = __cvta_generic_to_shared(&mbar_x_free);
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(mf) : "memory");
      }
    }
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j);
      const float scale =
          block == 0 ? scale_value(ws0) * scale_value(xs0[j % 2 + (j / 4) * 2])
                     : scale_value(a.ws[0][(tile / 4) * 8 + block]) *
                           scale_value(scales[row * 32 + block * 4]);
      total[j] = fmaf(acc[j], scale, total[j]);
    }
  }
  if (warp < 2) {
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j);
      const int col = tile * 32 + warp * 16 + lane / 4 + ((j % 4) / 2) * 8;
      const int offset = a.mode[0] == 3 ? (row * 7 + 6) * n + col : row * n + col;
      if (a.mode[0] == 3 || a.mode[0] == 4)
        static_cast<float *>(a.out[0])[offset] = total[j];
      else
        static_cast<__nv_bfloat16 *>(a.out[0])[offset] = __float2bfloat16_rn(total[j]);
    }
  }
}
#elif NEXRT_ROWS == 18 || NEXRT_ROWS == 24
__global__ void DensePairStreamBulk(const __grid_constant__ DensePairArgs a) {
  NEXRT_PDL_TRIGGER();
  constexpr int Stages = 8, XbStages = 5, FreeStages = Stages - XbStages;
  __shared__ __align__(1024) uint8_t xb[XbStages][kTileRows * 128];
  __shared__ __align__(128) uint4 wa[Stages][4 * 64];
  __shared__ unsigned long long mbar_w, mbar_x[Stages], mbar_x_free[FreeStages];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  if (t < Stages) {
    const unsigned mx = __cvta_generic_to_shared(mbar_x + t);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" :: "r"(mx) : "memory");
  }
  if (t >= Stages && t < Stages + FreeStages) {
    const unsigned mf = __cvta_generic_to_shared(mbar_x_free + (t - Stages));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;" :: "r"(mf) : "memory");
  }
  const int tile = blockIdx.x, n = a.n[0];
  const auto *weight = reinterpret_cast<const uint4 *>(a.w[0]);
  auto *activation = a.x;
  auto *scales = a.xs;
  if (t == 128) {
    const unsigned bar = __cvta_generic_to_shared(&mbar_w);
    const unsigned addr = __cvta_generic_to_shared(wa);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 32768;" :: "r"(bar) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1], 32768, [%2];"
                 :: "r"(addr), "l"(weight + tile * 2048), "r"(bar) : "memory");
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("" : "+l"(activation), "+l"(scales) :: "memory");
  if (t >= 128) {
#pragma unroll
    for (int block = 0; block < Stages; ++block) {
      if (block >= XbStages)
        DenseStreamWaitBarrier(mbar_x_free + (block - XbStages), 0);
      const int xstage = block % XbStages;
#pragma unroll
      for (int v = 0; v < kTileRows / 4; ++v) {
        const int idx = lane + v * 32;
        Copy16(reinterpret_cast<uint4 *>(xb[xstage]) + (idx ^ ((idx / 8) & 7)),
               activation + (idx / 8) * 1024 + block * 128 + (idx % 8) * 16);
      }
      DenseStreamArriveCpAsync(mbar_x + block);
    }
    return;
  }
  const int row0 = 2 * (lane % 4);
  const uint8_t ws0 = a.ws[0][(tile / 4) * 8];
  uint8_t xs0[kTileRows / 4];
#pragma unroll
  for (int r = 0; r < kTileRows / 4; ++r)
    xs0[r] = scales[(row0 + r % 2 + (r / 2) * 8) * 32];
  float total[kTileAcc] = {};
  DenseStreamWaitBarrier(&mbar_w, 0);
#pragma unroll
  for (int block = 0; block < Stages; ++block) {
    DenseStreamWaitBarrier(mbar_x + block, 0);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    uint4 fragments[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      fragments[kk] = t < 64 ? wa[block][kk * 64 + t] : make_uint4(0, 0, 0, 0);
    float acc[kTileAcc] = {};
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    RowFence(acc);
    const uint64_t bd = NativeDescriptor(xb[block % XbStages]);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      RowMmaRS(acc, fragments[kk].x, fragments[kk].y, fragments[kk].z,
               fragments[kk].w, bd + kk * 2);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    RowWait(acc);
    if (block < FreeStages) {
      const unsigned mf = __cvta_generic_to_shared(mbar_x_free + block);
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(mf) : "memory");
    }
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j);
      const float scale =
          block == 0 ? scale_value(ws0) * scale_value(xs0[j % 2 + (j / 4) * 2])
                     : scale_value(a.ws[0][(tile / 4) * 8 + block]) *
                           scale_value(scales[row * 32 + block * 4]);
      total[j] = fmaf(acc[j], scale, total[j]);
    }
  }
  if (warp < 2) {
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j);
      const int col = tile * 32 + warp * 16 + lane / 4 + ((j % 4) / 2) * 8;
      const int offset = a.mode[0] == 3 ? (row * 7 + 6) * n + col : row * n + col;
      if (a.mode[0] == 3 || a.mode[0] == 4)
        static_cast<float *>(a.out[0])[offset] = total[j];
      else
        static_cast<__nv_bfloat16 *>(a.out[0])[offset] = __float2bfloat16_rn(total[j]);
    }
  }
}
#endif
template <bool Pdl, bool IndexBypass = false, bool QReady = false>
__global__ void DensePairStream(const __grid_constant__ DensePairArgs a) {
  DensePairStreamBody<Pdl, IndexBypass, QReady, false>(a, {});
}
constexpr int kWoBPublishThreads = 160;
__device__ __forceinline__ void WoBWaitBarrier(unsigned long long *bar, int parity) {
  const unsigned addr = __cvta_generic_to_shared(bar);
  unsigned done;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; "
                 "selp.u32 %0,1,0,p; }"
                 : "=r"(done) : "r"(addr), "r"(parity) : "memory");
  } while (!done);
}
__device__ __forceinline__ void WoBArriveCpAsync(unsigned long long *bar) {
  const unsigned addr = __cvta_generic_to_shared(bar);
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
               :: "r"(addr) : "memory");
}
__global__ void WoBPublish(const __grid_constant__ DensePairArgs a, WoBMailbox mailbox) {
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6
  NEXRT_PDL_TRIGGER();
  constexpr int Stages = 8, PreloadW = 2;
#if NEXRT_BATCH_SIZE == 1 && NEXRT_ROWS == 6
  constexpr bool bulk_weight = true;
#else
  constexpr bool bulk_weight = false;
#endif
  __shared__ __align__(1024) uint8_t xb[Stages][kTileRows * 128];
  __shared__ __align__(16) uint4 wa[Stages][4 * 64];
  __shared__ unsigned long long mbar_w[bulk_weight ? 1 : Stages], mbar_x[Stages];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  if (t < Stages) {
    if constexpr (!bulk_weight) {
      const unsigned mw = __cvta_generic_to_shared(mbar_w + t);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" :: "r"(mw) : "memory");
    }
    const unsigned mx = __cvta_generic_to_shared(mbar_x + t);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" :: "r"(mx) : "memory");
  }
  if constexpr (!bulk_weight) __syncthreads();
  const int tile = blockIdx.x;
  const auto *weight = reinterpret_cast<const uint4 *>(a.w[0]);
  auto *activation = a.x;
  auto *scales = a.xs;
  auto load_weight_warp = [&](int block) {
#pragma unroll
    for (int v = 0; v < 8; ++v)
      Copy16(wa[block] + lane + v * 32,
             weight + (tile * 8 + block) * 256 + lane + v * 32);
  };
  auto load_activation_warp = [&](int block) {
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int idx = lane + v * 32;
      Copy16(reinterpret_cast<uint4 *>(xb[block]) + (idx ^ ((idx / 8) & 7)),
             activation + (idx / 8) * 1024 + block * 128 + (idx % 8) * 16);
    }
  };
  if constexpr (bulk_weight) {
    // Packing makes all eight K128 blocks contiguous for one output tile.
    if (t == 128) {
      const unsigned bar = __cvta_generic_to_shared(mbar_w);
      const unsigned addr = __cvta_generic_to_shared(wa);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 32768;" :: "r"(bar) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                   "[%0], [%1], 32768, [%2];" :: "r"(addr), "l"(weight + tile * 2048), "r"(bar) : "memory");
    }
    // Publish the initializing thread's barrier before other warps can wait on it.
    __syncthreads();
  } else if (t >= 128) {
#pragma unroll
    for (int s = 0; s < PreloadW; ++s) {
      load_weight_warp(s);
      WoBArriveCpAsync(mbar_w + s);
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("" : "+l"(activation), "+l"(scales) :: "memory");
  if (t >= 128) {
#pragma unroll
    for (int block = 0; block < 8; ++block) {
      if (!bulk_weight && block >= PreloadW) {
        load_weight_warp(block);
        WoBArriveCpAsync(mbar_w + block);
      }
      load_activation_warp(block);
      WoBArriveCpAsync(mbar_x + block);
    }
    return;
  }
  const int row0 = 2 * (lane % 4);
  const uint8_t ws0 = a.ws[0][(tile / 4) * 8];
  uint8_t xs0[kTileRows / 4];
#pragma unroll
  for (int r = 0; r < kTileRows / 4; ++r)
    xs0[r] = scales[(row0 + r % 2 + (r / 2) * 8) * 32];
  float total[kTileAcc] = {};
  if constexpr (bulk_weight) WoBWaitBarrier(mbar_w, 0);
#pragma unroll
  for (int block = 0; block < 8; ++block) {
    if constexpr (!bulk_weight) WoBWaitBarrier(mbar_w + block, 0);
    WoBWaitBarrier(mbar_x + block, 0);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    uint4 fragments[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      fragments[kk] = t < 64 ? wa[block][kk * 64 + t] : make_uint4(0, 0, 0, 0);
    float acc[kTileAcc] = {};
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    RowFence(acc);
    const uint64_t bd = NativeDescriptor(xb[block]);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      RowMmaRS(acc, fragments[kk].x, fragments[kk].y, fragments[kk].z,
               fragments[kk].w, bd + kk * 2);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    RowWait(acc);
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j);
      const float scale =
          block == 0 ? scale_value(ws0) * scale_value(xs0[j % 2 + (j / 4) * 2])
                     : scale_value(a.ws[0][(tile / 4) * 8 + block]) *
                           scale_value(scales[row * 32 + block * 4]);
      total[j] = fmaf(acc[j], scale, total[j]);
    }
  }
  if (warp < 2) {
    uint32_t publication = 0;
    if (lane == 0) {
      unsigned &saved = mailbox.published[tile * 2 + warp];
      publication = saved + 1u;
      if (publication == 0)
        publication = 2;
      saved = publication;
    }
    publication = __shfl_sync(0xffffffffu, publication, 0);
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j);
      const int col = tile * 32 + warp * 16 + lane / 4 + ((j % 4) / 2) * 8;
      const float next = __shfl_down_sync(0xffffffff, total[j], 4);
      if (row < kRows && (col & 1) == 0) {
        const __nv_bfloat162 pair = __floats2bfloat162_rn(total[j], next);
        static_cast<__nv_bfloat162 *>(a.out[0])[row * 2048 + col / 2] = pair;
        uint32_t bits;
        memcpy(&bits, &pair, sizeof(bits));
        const uint64_t packet = (uint64_t(publication) << 32) | bits;
        const int slot = (((publication - 1) & 1) * 8 + mailbox.rank) * kRows * 2048
                       + row * 2048 + col / 2;
        asm volatile("multimem.st.relaxed.sys.global.u64 [%0], %1;"
                     :: "l"(mailbox.multicast + uint64_t(slot) * 8), "l"(packet) : "memory");
      }
    }
  }
#elif NEXRT_ROWS == 8 || NEXRT_ROWS == 12
  NEXRT_PDL_TRIGGER();
  constexpr int Stages = 8, XbStages = kRows == 8 ? 8 : 7;
  __shared__ __align__(1024) uint8_t xb[XbStages][kTileRows * 128];
  __shared__ __align__(128) uint4 wa[Stages][4 * 64];
  __shared__ unsigned long long mbar_w, mbar_x[Stages], mbar_x_free;
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  if (t < Stages) {
    const unsigned mx = __cvta_generic_to_shared(mbar_x + t);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" :: "r"(mx) : "memory");
  }
  if constexpr (XbStages < Stages) {
    if (t == Stages) {
      const unsigned mf = __cvta_generic_to_shared(&mbar_x_free);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;" :: "r"(mf) : "memory");
    }
  }
  const int tile = blockIdx.x;
  const auto *weight = reinterpret_cast<const uint4 *>(a.w[0]);
  auto *activation = a.x;
  auto *scales = a.xs;
  if (t == 128) {
    const unsigned bar = __cvta_generic_to_shared(&mbar_w);
    const unsigned addr = __cvta_generic_to_shared(wa);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 32768;" :: "r"(bar) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1], 32768, [%2];"
                 :: "r"(addr), "l"(weight + tile * 2048), "r"(bar) : "memory");
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("" : "+l"(activation), "+l"(scales) :: "memory");
  if (t >= 128) {
#pragma unroll
    for (int block = 0; block < Stages; ++block) {
      if constexpr (XbStages < Stages) {
        if (block >= XbStages)
          WoBWaitBarrier(&mbar_x_free, 0);
      }
      const int xstage = block % XbStages;
#pragma unroll
      for (int v = 0; v < kTileRows / 4; ++v) {
        const int idx = lane + v * 32;
        Copy16(reinterpret_cast<uint4 *>(xb[xstage]) + (idx ^ ((idx / 8) & 7)),
               activation + (idx / 8) * 1024 + block * 128 + (idx % 8) * 16);
      }
      WoBArriveCpAsync(mbar_x + block);
    }
    return;
  }
  const int row0 = 2 * (lane % 4);
  const uint8_t ws0 = a.ws[0][(tile / 4) * 8];
  uint8_t xs0[kTileRows / 4];
#pragma unroll
  for (int r = 0; r < kTileRows / 4; ++r)
    xs0[r] = scales[(row0 + r % 2 + (r / 2) * 8) * 32];
  float total[kTileAcc] = {};
  WoBWaitBarrier(&mbar_w, 0);
#pragma unroll
  for (int block = 0; block < Stages; ++block) {
    WoBWaitBarrier(mbar_x + block, 0);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    uint4 fragments[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      fragments[kk] = t < 64 ? wa[block][kk * 64 + t] : make_uint4(0, 0, 0, 0);
    float acc[kTileAcc] = {};
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    RowFence(acc);
    const uint64_t bd = NativeDescriptor(xb[block % XbStages]);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      RowMmaRS(acc, fragments[kk].x, fragments[kk].y, fragments[kk].z,
               fragments[kk].w, bd + kk * 2);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    RowWait(acc);
    if constexpr (XbStages < Stages) {
      if (block == 0) {
        const unsigned mf = __cvta_generic_to_shared(&mbar_x_free);
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(mf) : "memory");
      }
    }
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j);
      const float scale =
          block == 0 ? scale_value(ws0) * scale_value(xs0[j % 2 + (j / 4) * 2])
                     : scale_value(a.ws[0][(tile / 4) * 8 + block]) *
                           scale_value(scales[row * 32 + block * 4]);
      total[j] = fmaf(acc[j], scale, total[j]);
    }
  }
  if (warp < 2) {
    uint32_t publication = 0;
    if (lane == 0) {
      unsigned &saved = mailbox.published[tile * 2 + warp];
      publication = saved + 1u;
      if (publication == 0)
        publication = 2;
      saved = publication;
    }
    publication = __shfl_sync(0xffffffffu, publication, 0);
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j);
      const int col = tile * 32 + warp * 16 + lane / 4 + ((j % 4) / 2) * 8;
      const float next = __shfl_down_sync(0xffffffff, total[j], 4);
      if (row < kRows && (col & 1) == 0) {
        const __nv_bfloat162 pair = __floats2bfloat162_rn(total[j], next);
        static_cast<__nv_bfloat162 *>(a.out[0])[row * 2048 + col / 2] = pair;
        uint32_t bits;
        memcpy(&bits, &pair, sizeof(bits));
        const uint64_t packet = (uint64_t(publication) << 32) | bits;
        const int slot = (((publication - 1) & 1) * 8 + mailbox.rank) * kRows * 2048
                       + row * 2048 + col / 2;
        asm volatile("multimem.st.relaxed.sys.global.u64 [%0], %1;"
                     :: "l"(mailbox.multicast + uint64_t(slot) * 8), "l"(packet) : "memory");
      }
    }
  }
#else
  NEXRT_PDL_TRIGGER();
  constexpr int Stages = 8, XbStages = kTileRows == 16 ? 7 : 5;
  constexpr int FreeStages = Stages - XbStages;
  __shared__ __align__(1024) uint8_t xb[XbStages][kTileRows * 128];
  __shared__ __align__(128) uint4 wa[Stages][4 * 64];
  __shared__ unsigned long long mbar_w, mbar_x[Stages], mbar_x_free[FreeStages];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  if (t < Stages) {
    const unsigned mx = __cvta_generic_to_shared(mbar_x + t);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" :: "r"(mx) : "memory");
  }
  if (t >= Stages && t < Stages + FreeStages) {
    const unsigned mf = __cvta_generic_to_shared(mbar_x_free + (t - Stages));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;" :: "r"(mf) : "memory");
  }
  const int tile = blockIdx.x;
  const auto *weight = reinterpret_cast<const uint4 *>(a.w[0]);
  auto *activation = a.x;
  auto *scales = a.xs;
  if (t == 128) {
    const unsigned bar = __cvta_generic_to_shared(&mbar_w);
    const unsigned addr = __cvta_generic_to_shared(wa);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 32768;" :: "r"(bar) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1], 32768, [%2];"
                 :: "r"(addr), "l"(weight + tile * 2048), "r"(bar) : "memory");
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("" : "+l"(activation), "+l"(scales) :: "memory");
  if (t >= 128) {
#pragma unroll
    for (int block = 0; block < Stages; ++block) {
      if (block >= XbStages)
        WoBWaitBarrier(mbar_x_free + (block - XbStages), 0);
      const int xstage = block % XbStages;
#pragma unroll
      for (int v = 0; v < kTileRows / 4; ++v) {
        const int idx = lane + v * 32;
        Copy16(reinterpret_cast<uint4 *>(xb[xstage]) + (idx ^ ((idx / 8) & 7)),
               activation + (idx / 8) * 1024 + block * 128 + (idx % 8) * 16);
      }
      WoBArriveCpAsync(mbar_x + block);
    }
    return;
  }
  const int row0 = 2 * (lane % 4);
  const uint8_t ws0 = a.ws[0][(tile / 4) * 8];
  uint8_t xs0[kTileRows / 4];
#pragma unroll
  for (int r = 0; r < kTileRows / 4; ++r)
    xs0[r] = scales[(row0 + r % 2 + (r / 2) * 8) * 32];
  float total[kTileAcc] = {};
  WoBWaitBarrier(&mbar_w, 0);
#pragma unroll
  for (int block = 0; block < Stages; ++block) {
    WoBWaitBarrier(mbar_x + block, 0);
    asm volatile("bar.sync 1, 128;" ::: "memory");
    uint4 fragments[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      fragments[kk] = t < 64 ? wa[block][kk * 64 + t] : make_uint4(0, 0, 0, 0);
    float acc[kTileAcc] = {};
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    RowFence(acc);
    const uint64_t bd = NativeDescriptor(xb[block % XbStages]);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
      RowMmaRS(acc, fragments[kk].x, fragments[kk].y, fragments[kk].z,
               fragments[kk].w, bd + kk * 2);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    RowWait(acc);
    if (block < FreeStages) {
      const unsigned mf = __cvta_generic_to_shared(mbar_x_free + block);
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(mf) : "memory");
    }
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j);
      const float scale =
          block == 0 ? scale_value(ws0) * scale_value(xs0[j % 2 + (j / 4) * 2])
                     : scale_value(a.ws[0][(tile / 4) * 8 + block]) *
                           scale_value(scales[row * 32 + block * 4]);
      total[j] = fmaf(acc[j], scale, total[j]);
    }
  }
  uint32_t *out_smem = reinterpret_cast<uint32_t *>(wa);
  asm volatile("bar.sync 1, 128;" ::: "memory");
  if (t == 0) {
    unsigned &saved = mailbox.published[tile * 2];
    uint32_t pub = saved + 1u;
    if (pub == 0)
      pub = 2;
    saved = pub;
    out_smem[kTileRows * 20] = pub;
  }
  if (warp < 2) {
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j);
      const int local_col = warp * 16 + lane / 4 + ((j % 4) / 2) * 8;
      const float next = __shfl_down_sync(0xffffffff, total[j], 4);
      if ((local_col & 1) == 0) {
        const __nv_bfloat162 pair = __floats2bfloat162_rn(total[j], next);
        uint32_t bits;
        memcpy(&bits, &pair, sizeof(bits));
        out_smem[row * 20 + local_col / 2] = bits;
      }
    }
  }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  const uint32_t publication = out_smem[kTileRows * 20];
  const int hw = t / 16, c = t % 16;
  const int base_slot = (((publication - 1) & 1) * 8 + mailbox.rank) * kRows * 2048 + tile * 16 + c;
#pragma unroll
  for (int r0 = 0; r0 < kTileRows; r0 += 8) {
    const int row = r0 + hw;
    if (row < kRows) {
      const uint32_t bits = out_smem[row * 20 + c];
      reinterpret_cast<uint32_t *>(a.out[0])[row * 2048 + tile * 16 + c] = bits;
      const uint64_t packet = (uint64_t(publication) << 32) | bits;
      const int slot = base_slot + row * 2048;
      asm volatile("multimem.st.relaxed.sys.global.u64 [%0], %1;"
                   :: "l"(mailbox.multicast + uint64_t(slot) * 8), "l"(packet) : "memory");
    }
  }
#endif
}
inline int LaunchDensePair(DensePairArgs a, cudaStream_t stream,
                           bool finish = true) {
  const int n = a.n[0] + a.n[1];
  if (a.k == 1024) {
    // Mode8 is wo_b with BF16 output and a PDL dependency. Query stays mode0.
#if NEXRT_ROWS >= 8
    if (a.n[0] == 4096 && a.n[1] == 0 && !a.q_ready &&
        (reinterpret_cast<uintptr_t>(a.w[0]) % 32768) == 0) {
      NEXRT_LAUNCH_PDL((DensePairStreamBulk), (128), (160), (0), (stream), a);
      return cudaGetLastError();
    }
#endif
    if (a.mode[0] != 8 || a.n[1] != 0) {
      if ((kRows == 4 || kRows == 6 || kRows == 8 || kRows == 12 || kRows == 16 || kRows == 18 || kRows == 24) && a.q_ready)
        NEXRT_LAUNCH_PDL((DensePairStream<true, true, true>), (n / 32), (kDenseStreamThreads), (0), (stream), a);
      else if (kBypassCompleteCsa && a.index_position)
        NEXRT_LAUNCH_PDL((DensePairStream<false, true>), (n / 32), (128), (0), (stream), a);
      else if constexpr (kRows >= 8)
        NEXRT_LAUNCH_PDL((DensePairStream<true>), (n / 32), (kDenseStreamThreads), (0), (stream), a);
      else
        NEXRT_LAUNCH_PDL((DensePairStream<false>), (n / 32), (128), (0), (stream), a);
      return cudaGetLastError();
    }
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(n / 32);
    config.blockDim = dim3(kDenseStreamThreads);
    config.stream = stream;
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attribute;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, DensePairStream<true>, a);
  }
  NEXRT_LAUNCH_PDL((DensePairProduct<2>), (dim3(n / 64, a.k / 256)), (128), (0), (stream), a);
  if (!finish)
    return cudaGetLastError();
  NEXRT_LAUNCH_PDL((DensePairFold<32, 32>), (kRows * n / 32), (32), (0), (stream), a);
  return cudaGetLastError();
}
