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
#include "expert_plan.cuh"
#include <cstdint>
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace nexrt::dsv4_flash {
#include "projection_native.cuh"
struct ExpertArgs {
  const uint8_t *w1, *w1s, *g1, *w2, *w2s, *g2;
  const uint8_t *sw1, *sw1s, *sw2, *sw2s;
  const uint8_t *x, *xs, *rx;
  const float *rxs;
  __nv_bfloat16 *gu, *sgu, *shidden;
  uint8_t *hq, *shq, *shs;
  float *hs, *sparts, *partial;
  const int *experts, *slots;
  ExpertPlan *plan;
};
// The shared producer's ring (brief v38): four K128 blocks of 64 FP8 weight rows
// and of the 8 activation rows, each stage 1024-byte aligned for the 128B
// swizzle, inside the routed ring's footprint.
struct alignas(1024) SharedRing {
  static constexpr int Stages = 4;
  uint8_t a[Stages][64 * 128];
  uint8_t b[Stages][kTileRows * 128];
};
#if NEXRT_ROWS == 12 || NEXRT_ROWS == 16 || NEXRT_ROWS == 18
template <int S, int R>
struct alignas(1024) HummingUpRing {
  static constexpr int Stages = S;
  alignas(1024) uint8_t b[Stages][R * 128];
  uint8_t raw[Stages][64 * 64];
  uint8_t group_stage[Stages][64 * 4];
};
union alignas(1024) HummingUpMemory12 {
  HummingUpRing<8, 8> narrow;
  HummingUpRing<4, kTileRows> wide;
};
#elif NEXRT_ROWS == 24
template <int S, int R>
struct alignas(1024) HummingUpRing24 {
  static constexpr int Stages = S;
  alignas(1024) uint8_t b[Stages][R * 128];
  uint8_t raw[Stages][64 * 64];
  uint8_t group_stage[Stages][64 * 4];
  unsigned long long ready[Stages];
};
struct alignas(1024) HummingUpMemory24 {
  union {
    HummingUpRing24<8, 8> narrow;
    HummingUpRing24<4, 24> wide;
  };
  int publish_count;
};
static_assert(sizeof(HummingUpMemory24) == 45056);
#endif
union alignas(1024) ExpertWorkspace {
#if NEXRT_ROWS == 12 || NEXRT_ROWS == 16 || NEXRT_ROWS == 18
  HummingUpMemory12 up;
#elif NEXRT_ROWS == 24
  HummingUpMemory24 up;
#else
  HummingUpMemory up;
#endif
  SharedRing shared;
  float maxima[4][2];
};
static_assert(kRows > 8 || sizeof(SharedRing) <= sizeof(HummingUpMemory));
#if NEXRT_ROWS == 24
static_assert(sizeof(ExpertWorkspace) == 45056);
#endif

constexpr bool kExpertWarpSpec = (kRows == 4 || kRows == 6 || kRows == 8 || kRows == 12 || kRows == 16 || kRows == 18);
constexpr int kExpertL1Threads = kExpertWarpSpec ? 160 : 128;
__device__ __forceinline__ void ExpertSync128() {
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8 || NEXRT_ROWS == 12 || NEXRT_ROWS == 16 || NEXRT_ROWS == 18
  asm volatile("bar.sync 1, 128;" ::: "memory");
#else
  __syncthreads();
#endif
}

template <bool SignalOnly = false>
__device__ __forceinline__ bool Publish(int *counter, int target = 0, int *placed = nullptr) {
#if NEXRT_ROWS == 24
  int *previous = placed;
#else
  __shared__ int scalar;
  int *previous = &scalar;
#endif
  if constexpr (kTileRows != 24) {
    __threadfence();
    asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  // gu and sparts use ordinary global stores and loads. The CTA barrier
  // carries the producers' stores to the thread publishing on their behalf.
  // The last acq_rel increment joins all eight tile producers' releases.
  ExpertSync128();
  if (threadIdx.x == 0) {
    int prior = cuda::atomic_ref<int, cuda::thread_scope_device>(*counter)
                    .fetch_add(1, cuda::memory_order_acq_rel);
    if constexpr (!SignalOnly)
      *previous = prior;
  }
  if constexpr (SignalOnly)
    return false;
  ExpertSync128();
  return *previous + 1 == target;
}
__device__ __forceinline__ void Await(int *counter, int expected) {
  if (threadIdx.x == 0)
    while (cuda::atomic_ref<int, cuda::thread_scope_device>(*counter).load(
               cuda::memory_order_acquire) != expected)
      __nanosleep(32);
  ExpertSync128();
}
__device__ __forceinline__ float WarpMax(float v) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
  return v;
}

// Shared FP8 uses an independent K128 MMA accumulator and an ordered FP32
// scale/FMA fold, then BF16 SwiGLU and block128 E8M0 activation quantization.
template <bool OneGroup = false>
__device__ __forceinline__ void ActivateShared(const ExpertArgs &a, int row,
                                               ExpertWorkspace &s, int group = 0) {
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  constexpr int groups = OneGroup ? 1 : 2;
  float gate_scale = 0.f, up_scale = 0.f;
  if constexpr (OneGroup) {
    // One warp lane loads the scale pair for one K128 step. All warp lanes
    // use that pair when folding that step into their own output channels.
    const float xs = scale_value(a.xs[row * 128 + lane * 4]);
    gate_scale = scale_value(a.sw1s[group * 32 + lane]) * xs;
    up_scale = scale_value(a.sw1s[(group + 2) * 32 + lane]) * xs;
  }
  float values[groups];
  for (int i = 0; i < groups; ++i) {
    const int j = OneGroup ? group : i;
    const int k = t + j * 128;
    float sums[2] = {};
#pragma unroll
    for (int b = 0; b < 32; ++b) {
      for (int side = 0; side < 2; ++side) {
        const int col = k + side * 256;
        float scale;
        if constexpr (OneGroup) {
          scale = __shfl_sync(0xffffffffu, side ? up_scale : gate_scale, b);
        } else {
          scale = scale_value(a.sw1s[(col / 128) * 32 + b]) *
                  scale_value(a.xs[row * 128 + b * 4]);
        }
        sums[side] =
            fmaf(a.sparts[(b * kTileRows + row) * 512 + col], scale, sums[side]);
      }
    }
    const auto gb = __float2bfloat16_rn(sums[0]),
               ub = __float2bfloat16_rn(sums[1]);
    a.sgu[row * 512 + k] = gb;
    a.sgu[row * 512 + 256 + k] = ub;
    const float g = fminf(__bfloat162float(gb), 10.f);
    const float u = fminf(fmaxf(__bfloat162float(ub), -10.f), 10.f);
    const auto bf = __float2bfloat16_rn((g / (1.f + expf(-g))) * u);
    a.shidden[row * 256 + k] = bf;
    values[i] = __bfloat162float(bf);
    const float mx = WarpMax(fabsf(values[i]));
    if (lane == 0)
      s.maxima[warp][j] = mx;
  }
  ExpertSync128();
  for (int i = 0; i < groups; ++i) {
    const int j = OneGroup ? group : i;
    const float mx =
        fmaxf(1.e-4f, fmaxf(fmaxf(s.maxima[0][j], s.maxima[1][j]),
                            fmaxf(s.maxima[2][j], s.maxima[3][j])));
    const int exponent = int(ceilf(log2f(mx / 448.f)));
    a.shq[row * 256 + t + j * 128] = __nv_cvt_float_to_fp8(
        ldexpf(values[i], -exponent), __NV_SATFINITE, __NV_E4M3);
    if (t < 4)
      a.shs[row * 8 + j * 4 + t] = exponent + 127;
  }
}

// The last L1 producer handles each eight-row band. A half warp reduces one full
// K256 row, preserving the continuous scale while overlapping other experts.
__device__ __forceinline__ void ActivateRouted(const ExpertArgs &a, int desc) {
#pragma unroll
  for (int group = 0; group < kTileRows / 8; ++group) {
    const int row = group * 8 + threadIdx.x / 16, lane = threadIdx.x % 16;
    const int r = desc * kTileRows + row;
    // Each half warp can independently skip a missing row, including padding.
    if (a.slots[r] < 0) {
      reinterpret_cast<uint4 *>(a.hq + r * 256)[lane] = make_uint4(0, 0, 0, 0);
      if (lane == 0) a.hs[r] = 1.f;
      continue;
    }
    float values[16], mx = 0.f;
    const auto *gu = reinterpret_cast<const uint4 *>(a.gu + r * 512 + lane * 16);
    uint4 packed_g[2] = {gu[0], gu[1]};
    uint4 packed_u[2] = {gu[32], gu[33]};
    __nv_bfloat16 gate[16], up[16];
    memcpy(gate, packed_g, sizeof(gate));
    memcpy(up, packed_u, sizeof(up));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float g = fminf(__bfloat162float(gate[i]), 10.f);
      const float u = fminf(fmaxf(__bfloat162float(up[i]), -10.f), 10.f);
      values[i] = (g * __fdividef(1.f, 1.f + __expf(-g))) * u;
      mx = fmaxf(mx, fabsf(values[i]));
    }
    const unsigned mask = 0xffffu << (threadIdx.x & 16);
#pragma unroll
    for (int d = 8; d; d >>= 1)
      mx = fmaxf(mx, __shfl_xor_sync(mask, mx, d, 16));
    const float q =
        mx > 0.f ? __fdividef(448.f, fmaxf(mx, 448.f / 0x1.fffffep127f)) : 1.f;
    if (lane == 0)
      a.hs[r] = __fdividef(1.f, q);
    uint4 encoded;
    if constexpr (kRows >= 8) {
      uint16_t pairs[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        pairs[i] = __nv_cvt_float2_to_fp8x2(make_float2(values[i] * q, values[i + 8] * q),
                                             __NV_SATFINITE, __NV_E4M3);
      memcpy(&encoded, pairs, sizeof(encoded));
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i)
        reinterpret_cast<uint8_t *>(&encoded)[i] =
            __nv_cvt_float_to_fp8(values[i] * q, __NV_SATFINITE, __NV_E4M3);
      encoded = make_uint4(__byte_perm(encoded.x, encoded.z, 0x5140), __byte_perm(encoded.x, encoded.z, 0x7362),
                           __byte_perm(encoded.y, encoded.w, 0x5140), __byte_perm(encoded.y, encoded.w, 0x7362));
    }
    reinterpret_cast<uint4 *>(a.hq + r * 256)[lane] = encoded;
  }
}

} // namespace nexrt::dsv4_flash
