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
// SM90 native FP8 WGMMA with separate block-scaled and Humming row-scaled
// accumulation contracts. Dense BF16 head projections retain warp MMA.
#include <cstdint>
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "wo_a_fp8.cuh"

namespace nexrt::dsv4_flash {
#include "projection_native.cuh"

// One CTA produces one independent K128 partial for a dense FP8 projection.
__global__ void DenseK128(const uint8_t *x, const uint8_t *weight,
                          float *out, int n, int k) {
  NEXRT_PDL_ENTER();
  __shared__ struct alignas(1024) {
    uint8_t a[64 * 128], b[kTileRows * 128];
  } storage;
  const int t = threadIdx.x, lane = t % 32, tile = blockIdx.x, block = blockIdx.y;
  for (int vec = t; vec < 64 * 8; vec += 128) {
    const int r = vec / 8, c = vec % 8;
    reinterpret_cast<uint4 *>(storage.a)[vec ^ (r & 7)] =
        *reinterpret_cast<const uint4 *>(weight + size_t(tile * 64 + r) * k + block * 128 + c * 16);
  }
  for (int vec = t; vec < kTileRows * 8; vec += 128) {
    const int r = vec / 8, c = vec % 8;
    reinterpret_cast<uint4 *>(storage.b)[vec ^ (r & 7)] =
        *reinterpret_cast<const uint4 *>(x + r * k + block * 128 + c * 16);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  float acc[kTileAcc] = {};
  const uint64_t ad = NativeDescriptor(storage.a), bd = NativeDescriptor(storage.b);
  RowFence(acc);
  for (int kk = 0; kk < 4; ++kk)
    RowMmaSS(acc, ad + kk * 2, bd + kk * 2);
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  RowWait(acc);
  __syncthreads();
  const int col0 = tile * 64 + (t / 32) * 16 + lane / 4;
  for (int j = 0; j < kTileAcc; ++j) {
    const int row = AccRow(lane, j), col = col0 + ((j % 4) / 2) * 8;
    out[(block * kTileRows + row) * n + col] = acc[j];
  }
}

// K128 is already an independent accumulator in the block-scaled contract.
// Parallelize those blocks and preserve the original sequential FP32 FMA fold.
template <int Threads, int FixedBlocks = 0>
__global__ void DenseFold(const float *parts, const uint8_t *xs,
                          const uint8_t *ws, void *out, int n, int k,
                          int mode) {
  NEXRT_PDL_ENTER();
  const int i = blockIdx.x * Threads + threadIdx.x;
  if (i >= kRows * n)
    return;
  const int row = i / n, col = i % n;
  const int blocks = FixedBlocks ? FixedBlocks : k / 128;
  float total = 0.f;
#pragma unroll
  for (int b = 0; b < blocks; ++b) {
    const float scale = scale_value(ws[(col / 128) * blocks + b]) *
                        scale_value(xs[row * (k / 32) + b * 4]);
    total = fmaf(parts[b * kTileRows * n + i], scale, total);
  }
  if (mode == 3)
    static_cast<float *>(out)[(row * 7 + 6) * n + col] = total;
  else if (mode == 4)
    static_cast<float *>(out)[i] = total;
  else
    static_cast<__nv_bfloat16 *>(out)[i] = __float2bfloat16_rn(total);
}

#include "dense_pair.cuh"
#include "wo_a.cuh"

// All roles consume the same already-normalized input and are independent.
// The union prevents unrelated roles from adding their SMEM footprints.
constexpr int kFrontWeightStages =
    (kRows == 4 || kRows == 6 || kRows == 8) ? 7 : (kRows > 16 ? 4 : 5);
union FrontMemory {
  DensePairMemory<2> fp8;
  WoAMemory<16, kFrontWeightStages> bf16;
};
__global__ void FrontProduct(const __grid_constant__ DensePairArgs a,
                             const __grid_constant__ Bf16GroupArgs b) {
  // The weights are immutable: each body requests its weight tiles, then
  // waits for the predecessor, then requests the activations.
  NEXRT_PDL_TRIGGER();
  __shared__ FrontMemory memory;
  const int tiles = (a.n[0] + a.n[1]) / 64;
  int task = blockIdx.x;
  // The long BF16 K-splits launch first. Short FP8 jobs fill the last wave.
  const int fp8_tasks = tiles * 16;
  const int bf16_tasks = gridDim.x - fp8_tasks;
  task = task < bf16_tasks ? task + fp8_tasks : task - bf16_tasks;
  if (task < tiles * 16) {
    DensePairProductBody<2, true>(a, task % tiles, task / tiles, memory.fp8);
  } else {
    task -= tiles * 16;
    int which = 0;
    while (task >= 3 * b.n[which] / 16) {
      task -= 3 * b.n[which] / 16;
      ++which;
    }
    const int ntiles = b.n[which] / 16;
    WoATileBody<16, true, false, kFrontWeightStages>(
        b.x, b.w[which], b.parts[which], b.n[which], task % ntiles, task / ntiles, memory.bf16);
  }
}
constexpr int kFrontFoldColumns = kRows >= 8 ? 128 : 32;
constexpr int kFrontFoldThreads = kRows >= 8 ? 128 : 256;

__global__ void FrontFold(const __grid_constant__ DensePairArgs a,
                          const __grid_constant__ Bf16GroupArgs b,
                          int fp8_tasks) {
#if NEXRT_ROWS >= 8
  asm volatile("griddepcontrol.wait;" ::: "memory");
  NEXRT_PDL_TRIGGER();
#else
  NEXRT_PDL_ENTER();
#endif
  const int t = threadIdx.x;
  if (blockIdx.x < fp8_tasks) {
    if (t >= kFrontFoldColumns)
      return;
    const int global = blockIdx.x * kFrontFoldColumns + t;
    const int which = global >= kRows * a.n[0];
    const int i = global - (which ? kRows * a.n[0] : 0), n = a.n[which];
    const int row = i / n, col = i % n;
    float total = 0.f;
    // One warp folds 32 adjacent columns from a single scale group.
    const int lane = t % 32;
    const float lane_scale = scale_value(a.ws[which][col / 128 * 32 + lane]) *
                             scale_value(a.xs[row * 128 + lane * 4]);
#pragma unroll
    for (int k = 0; k < 32; ++k) {
      const float scale = __shfl_sync(0xffffffffu, lane_scale, k);
      total = fmaf(a.parts[which][k * kTileRows * n + i], scale, total);
    }
    static_cast<__nv_bfloat16 *>(a.out[which])[i] = __float2bfloat16_rn(total);
  } else {
    int i = (blockIdx.x - fp8_tasks) * kFrontFoldThreads + t, which = 0;
    while (i >= kRows * b.n[which]) {
      i -= kRows * b.n[which];
      if (++which == b.count) return;
    }
    float total = 0.f;
#pragma unroll
    for (int k = 0; k < 3; ++k)
      total += b.parts[which][k * kTileRows * b.n[which] + i];
    b.out[which][i] = total;
  }
}
extern "C" int MixedFront(const DensePairArgs *a, const Bf16GroupArgs *b,
                          int finish, cudaStream_t stream) {
  if (!a || !b || a->k != 4096 || !a->x || !a->xs || !b->x ||
      (b->count != 2 && b->count != 4 && b->count != 5))
    return cudaErrorInvalidValue;
  for (int i = 0; i < 2; ++i)
    if (a->n[i] <= 0 || a->n[i] % 128 || a->mode[i] != 0 || !a->w[i] ||
        !a->ws[i] || !a->parts[i] || !a->out[i])
      return cudaErrorInvalidValue;
  int bn = 0;
  for (int i = 0; i < b->count; ++i) {
    if (!b->w[i] || !b->parts[i] || !b->out[i] ||
        (b->n[i] != 64 && b->n[i] != 256 && b->n[i] != 512 && b->n[i] != 1024))
      return cudaErrorInvalidValue;
    bn += b->n[i];
  }
  const int fp8_tasks = finish ? kRows * (a->n[0] + a->n[1]) / kFrontFoldColumns : 0;
  NEXRT_LAUNCH_PDL((FrontProduct), ((a->n[0] + a->n[1]) / 64 * 16 + bn / 16 * 3), (128), (0), (stream), *a, *b);
  NEXRT_LAUNCH_PDL((FrontFold), (fp8_tasks + (kRows * bn + kFrontFoldThreads - 1) / kFrontFoldThreads), (kFrontFoldThreads), (0), (stream), *a, *b, fp8_tasks);
  return cudaGetLastError();
}

// Each warp owns independent output columns and preserves one FP32
// accumulator through the entire K dimension. No cross-warp K reduction.
__global__ void Projection(const uint8_t *x, const uint8_t *,
                           const uint4 *weight, const uint8_t *, void *output,
                           const int *, const int *, int n, int k, int) {
  NEXRT_PDL_ENTER();
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int row = lane / 4, sub = lane % 4, blocks = k / 128;
  float acc[4] = {};
  constexpr int Stages=4, Prefetch=3;
  const int column_warp=kTileRows == 8 ? warp : warp % 2;
  const int row_group=kTileRows == 8 ? 0 : warp / 2;
  const int tile=blockIdx.x*2+column_warp;
  const bool active=tile<n/16;
  __shared__ uint4 weights[Stages][2][8][32];
  __shared__ uint4 inputs[Stages][kTileRows * 16];
  auto load = [&](int block) {
    const int stage=block%Stages;
    if (active && (kTileRows == 8 || warp < 2)) {
#pragma unroll
      for (int kk=0;kk<8;++kk) {
        auto *dst = &weights[stage][warp][kk][lane];
        Copy16(dst, weight+((tile*blocks+block)*8+kk)*32+lane);
      }
    }
#pragma unroll
    for (int i=threadIdx.x;i<kTileRows*16;i+=kTileRows*8) {
      auto *dst = &inputs[stage][i^((i/16)&7)];
      const auto *src = x+(i/16)*k*2+block*256+(i%16)*16;
      if ((reinterpret_cast<uintptr_t>(x) & 15) == 0) {
        Copy16(dst, src);
      } else {
        // Ordinary BF16 Projection accepts 4-byte aligned contiguous input.
        // Keep the same copy group and fragment layout for offset views.
        const unsigned address = __cvta_generic_to_shared(dst);
#pragma unroll
        for (int j=0;j<4;++j)
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                       :: "r"(address+j*4), "l"(src+j*4) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  for (int b=0;b<min(Prefetch,blocks);++b) load(b);
  for (int block=0;block<blocks;++block) {
    if (block+Prefetch<=blocks)
      asm volatile("cp.async.wait_group 2;" ::: "memory");
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (block+Prefetch<blocks) load(block+Prefetch);
    if (active) {
#pragma unroll
      for (int kk=0;kk<8;++kk) {
        const uint4 a = weights[block%Stages][column_warp][kk][lane];
        const auto *p=reinterpret_cast<const unsigned *>(inputs[block%Stages]) + row_group * 512;
        const int off=(row*64+kk*8+sub)^(row*4);
        const unsigned b0=p[off],b1=p[off^4];
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                   : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
      }
    }
  }
  if (!active) return;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int m = row_group * 8 + sub * 2 + j % 2, col = tile * 16 + row + (j / 2) * 8;
    static_cast<float *>(output)[m * n + col] = acc[j];
  }
}

} // namespace nexrt::dsv4_flash

extern "C" int Project(const void *x, const void *xs, const void *w,
                       const void *ws, float *parts, void *out, int n,
                       int k, int mode, int bf16, cudaStream_t stream) {
  if (!x || !w || !out || n % (bf16 ? 16 : 128) || k % 128 || n <= 0 ||
      k <= 0 ||
      (mode != 0 && mode != 3 && mode != 4 && mode != 8) ||
      (bf16 && mode != 0) || (!bf16 && (!xs || !ws)) ||
      (mode == 8 && (k != 1024 || n != 4096)))
    return cudaErrorInvalidValue;
  const dim3 grid(bf16 ? (n / 16 + 1) / 2 : n / 16, 1);
  using namespace nexrt::dsv4_flash;
  if (bf16)
    NEXRT_LAUNCH_PDL((Projection), (grid), (kTileRows * 8), (0), (stream), static_cast<const uint8_t *>(x), nullptr, static_cast<const uint4 *>(w),
        nullptr, out, nullptr, nullptr, n, k, mode);
  else if (k == 1024 || k == 4096) {
    if (!parts)
      return cudaErrorInvalidValue;
    DensePairArgs a{};
    a.x = static_cast<const uint8_t *>(x);
    a.xs = static_cast<const uint8_t *>(xs);
    a.w[0] = static_cast<const uint8_t *>(w);
    a.ws[0] = static_cast<const uint8_t *>(ws);
    a.parts[0] = parts;
    a.out[0] = out;
    a.n[0] = n;
    a.k = k;
    a.mode[0] = mode;
    return LaunchDensePair(a, stream);
  } else {
    if (!parts)
      return cudaErrorInvalidValue;
    NEXRT_LAUNCH_PDL((DenseK128), (dim3(n / 64, k / 128)), (128), (0), (stream),
        static_cast<const uint8_t *>(x), static_cast<const uint8_t *>(w), parts, n, k);
    NEXRT_LAUNCH_PDL((DenseFold<256>), ((kRows * n + 255) / 256), (256), (0), (stream), parts, static_cast<const uint8_t *>(xs),
        static_cast<const uint8_t *>(ws), out, n, k, mode);
  }
  return cudaGetLastError();
}

static cudaError_t LaunchWoAFold(const float *parts, __nv_bfloat16 *out, uint8_t *q,
                                 uint8_t *scales, cudaStream_t stream) {
  using namespace nexrt::dsv4_flash;
  if (!q)
    return NEXRT_LAUNCH_PDL((WoAFold<true>), kRows * 4, 256, 0, stream, parts, out, 1024);
  if (reinterpret_cast<uintptr_t>(parts) % 16 == 0 && reinterpret_cast<uintptr_t>(out) % 8 == 0 &&
      reinterpret_cast<uintptr_t>(q) % 4 == 0 && reinterpret_cast<uintptr_t>(scales) % 4 == 0)
    return NEXRT_LAUNCH_PDL(WoAWarpFoldQuantize, dim3(kRows, 8), 32, 0, stream, parts, out, q, scales);
  return NEXRT_LAUNCH_PDL(WoAFoldQuantize, dim3(kRows, 8), 128, 0, stream, parts, out, q, scales);
}

extern "C" int WoAFragments(const __nv_bfloat16 *x, const __nv_bfloat16 *w, float *parts,
                   __nv_bfloat16 *out, uint8_t *q, uint8_t *scales,
                   cudaStream_t stream) {
  using namespace nexrt::dsv4_flash;
  if (!x || !w || !parts || !out || bool(q) != bool(scales) ||
      reinterpret_cast<uintptr_t>(x) % 16 ||
      reinterpret_cast<uintptr_t>(w) % 16)
    return cudaErrorInvalidValue;
  constexpr int width = 16;
  const auto rc = NEXRT_LAUNCH_PDL((WoAPart<width>), dim3(1024 / width, 3), 128, 0, stream, x, w, parts, 1024);
  if (rc != cudaSuccess) return rc;
  return LaunchWoAFold(parts, out, q, scales, stream);
}

extern "C" int ConfigureWoAFp8() {
  using namespace nexrt::dsv4_flash;
  auto rc = cudaFuncSetAttribute(WoAFp8Part<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kWoAFp8DynamicBytes);
  if (rc != cudaSuccess) return rc;
  return cudaFuncSetAttribute(WoAFp8Part<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kWoAFp8DynamicBytes);
}
extern "C" int WoAFp8Fragments(const __nv_bfloat16 *x, const uint8_t *w,
                              const uint8_t *ws, float *parts, __nv_bfloat16 *out,
                              uint8_t *q, uint8_t *scales, int finite, cudaStream_t stream) {
  using namespace nexrt::dsv4_flash;
  if (!x || !w || !ws || !parts || !out || bool(q) != bool(scales) ||
      reinterpret_cast<uintptr_t>(x) % 16 || reinterpret_cast<uintptr_t>(w) % 16)
    return cudaErrorInvalidValue;
  const auto kernel = finite ? WoAFp8Part<true> : WoAFp8Part<false>;
  const auto rc = NEXRT_LAUNCH_PDL(kernel, dim3(64, 3), kWoAFp8Threads, kWoAFp8DynamicBytes, stream, x, w, ws, parts);
  if (rc != cudaSuccess) return rc;
  return LaunchWoAFold(parts, out, q, scales, stream);
}

extern "C" int Bf16Split(const __nv_bfloat16 *x, const __nv_bfloat16 *w,
                         float *parts, float *out, int n, cudaStream_t stream) {
  using namespace nexrt::dsv4_flash;
  if ((n != 64 && n != 256 && n != 512 && n != 1024) ||
      !x || !w || !parts || !out || reinterpret_cast<uintptr_t>(x) % 16 ||
      reinterpret_cast<uintptr_t>(w) % 16)
    return cudaErrorInvalidValue;
  NEXRT_LAUNCH_PDL((WoAPart<16>), (dim3(n / 16, 3)), (128), (0), (stream), x, w, parts, n);
  NEXRT_LAUNCH_PDL((WoAFold<false>), ((kRows * n + 255) / 256), (256), (0), (stream), parts, out, n);
  return cudaGetLastError();
}

extern "C" int ProjectPair(const nexrt::dsv4_flash::DensePairArgs *a,
                           int finish, cudaStream_t stream) {
  if (!a || (a->k != 1024 && a->k != 4096) || !a->x || !a->xs)
    return cudaErrorInvalidValue;
  for (int i = 0; i < 2; ++i)
    if (a->n[i] <= 0 || a->n[i] % 128 || a->mode[i] != 0 || !a->w[i] ||
        !a->ws[i] || !a->parts[i] || !a->out[i])
      return cudaErrorInvalidValue;
  return nexrt::dsv4_flash::LaunchDensePair(*a, stream, finish != 0);
}

extern "C" int Bf16Group(const nexrt::dsv4_flash::Bf16GroupArgs *a,
                         cudaStream_t stream) {
  using namespace nexrt::dsv4_flash;
  if (!a || !a->x || (a->count != 2 && a->count != 4 && a->count != 5))
    return cudaErrorInvalidValue;
  int n = 0;
  for (int i = 0; i < a->count; ++i) {
    if (!a->w[i] || !a->parts[i] || !a->out[i] ||
        (a->n[i] != 64 && a->n[i] != 256 && a->n[i] != 512 && a->n[i] != 1024))
      return cudaErrorInvalidValue;
    n += a->n[i];
  }
  NEXRT_LAUNCH_PDL((Bf16GroupProduct), (3 * n / 16), (128), (0), (stream), *a);
  NEXRT_LAUNCH_PDL((Bf16GroupFold), ((kRows * n + 255) / 256), (256), (0), (stream), *a);
  return cudaGetLastError();
}

extern "C" int ProjectWoBPublish(const uint8_t *x, const uint8_t *xs, const uint8_t *w,
                                 const uint8_t *ws, void *out, uint64_t multicast, uint32_t *published,
                                 int rank, cudaStream_t stream) {
  using namespace nexrt::dsv4_flash;
  DensePairArgs a{};
  if (!x || !xs || !w || !ws || !out || !multicast || !published || rank < 0 || rank >= 8)
    return cudaErrorInvalidValue;
  a.x = x;
  a.xs = xs;
  a.w[0] = w;
  a.ws[0] = ws;
  a.out[0] = out;
  a.n[0] = 4096;
  a.k = 1024;
  a.mode[0] = 8;
  WoBMailbox mailbox{multicast, published, rank};
  NEXRT_LAUNCH_PDL(WoBPublish, 128, kWoBPublishThreads, 0, stream, a, mailbox);
  return cudaGetLastError();
}
