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
// One warp per N8/N16 output tile; preserve SGLang's continuous FP32
// accumulation in each of its three K partitions (1408/1408/1280).
template <int Width, int Stages = 5> struct WoAMemory {
  __align__(16) __nv_bfloat16 a[Stages][Width * 128];
  __align__(16) __nv_bfloat16 b[Stages][kTileRows * 128];
  unsigned long long mbar_w[Stages];
  unsigned long long mbar_x[Stages];
  unsigned long long consumed[Stages];
};

__device__ __forceinline__ void WoAWaitBarrier(unsigned long long *bar, int parity) {
  const unsigned addr = __cvta_generic_to_shared(bar);
  unsigned done;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p,[%1],%2; "
                 "selp.u32 %0,1,0,p; }"
                 : "=r"(done) : "r"(addr), "r"(parity) : "memory");
  } while (!done);
}
__device__ __forceinline__ void WoAArriveCpAsync(unsigned long long *bar) {
  const unsigned addr = __cvta_generic_to_shared(bar);
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
               :: "r"(addr) : "memory");
}

// One MMA warp per eight activation rows, one activation loader, and four
// weight-expansion warps shared by all row groups.
constexpr int kWoAComputeThreads = 32 * (kTileRows / 8);
constexpr int kWoAFp8Threads = kWoAComputeThreads + 32 + 128;
constexpr int kWoAFp8DynamicBytes = 11 * (4096 + (kTileRows > 8 ? kTileRows * 256 : 0));
template <bool Finite>
__global__ void WoAFp8Part(const __nv_bfloat16 *x, const uint8_t *weights,
                           const uint8_t *scales, float *parts) {
  constexpr int Stages = 11;
  extern __shared__ __align__(16) uint4 expanded[];
  using ActivationStage = __nv_bfloat16[kTileRows * 128];
  __shared__ __align__(16) ActivationStage b[kTileRows == 8 ? Stages : 1];
  auto *activation = kTileRows == 8 ? b : reinterpret_cast<ActivationStage *>(expanded + Stages * 256);
  __shared__ unsigned long long weights_ready[Stages], activation_ready[Stages];
  __shared__ WoAFactors factors[Stages];
  const int t = threadIdx.x, lane = t % 32;
  const int tile = blockIdx.x, split = blockIdx.y, first = split * Stages;
  const int count = min(Stages, 32 - first);
  if (t < count) {
    const auto raw = scales[(tile / 8) * 32 + first + t];
    if constexpr (Finite) factors[t].lo = ((unsigned(raw) + 112u) << 7) * 0x10001u;
    else factors[t] = WoAScale(raw);
    const unsigned wb = __cvta_generic_to_shared(weights_ready + t);
    const unsigned ab = __cvta_generic_to_shared(activation_ready + t);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;" :: "r"(wb) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" :: "r"(ab) : "memory");
  }
  __syncthreads();
  if (t >= kWoAComputeThreads + 32) {
    const int p = t - kWoAComputeThreads - 32;
    uint4 packed[Stages];
    const auto *src = reinterpret_cast<const uint4 *>(weights + (tile * 32 + first) * 2048);
#pragma unroll
    for (int s = 0; s < Stages; ++s) {
      if (s < count)
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(packed[s].x), "=r"(packed[s].y), "=r"(packed[s].z), "=r"(packed[s].w)
                     : "l"(src + s * 128 + p) : "memory");
    }
    asm volatile("bar.sync 2, 128;" ::: "memory");
    if (p == 0) NEXRT_PDL_TRIGGER();
#pragma unroll
    for (int s = 0; s < Stages; ++s) {
      if (s < count) {
        const auto factor = factors[s];
        const auto expand = [&](unsigned short pair) {
          if constexpr (Finite) return WoAFinitePair(pair, factor.lo);
          else return WoAExpandPair(pair, factor);
        };
        const uint4 raw = packed[s];
        expanded[s * 256 + p * 2] =
            make_uint4(expand(raw.x), expand(raw.x >> 16),
                       expand(raw.y), expand(raw.y >> 16));
        expanded[s * 256 + p * 2 + 1] =
            make_uint4(expand(raw.z), expand(raw.z >> 16),
                       expand(raw.w), expand(raw.w >> 16));
        const unsigned wb = __cvta_generic_to_shared(weights_ready + s);
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(wb) : "memory");
      }
    }
    return;
  }
  if (t >= kWoAComputeThreads) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("" : "+l"(x) :: "memory");
    for (int s = 0; s < count; ++s) {
#pragma unroll
      for (int i = lane; i < kTileRows * 16; i += 32)
        Copy16(reinterpret_cast<uint4 *>(activation[s]) + (i ^ ((i / 16) & 7)),
               x + (i / 16) * 4096 + (first + s) * 128 + (i % 16) * 8);
      WoAArriveCpAsync(activation_ready + s);
    }
    return;
  }
  float v[4] = {};
  const int group = kTileRows > 8 ? t / 32 : 0;
  const int row = lane / 4, sub = lane % 4;
  for (int s = 0; s < count; ++s) {
    WoAWaitBarrier(activation_ready + s, 0);
    const unsigned *bp = reinterpret_cast<const unsigned *>(activation[s]) + group * 512;
    WoAWaitBarrier(weights_ready + s, 0);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const uint4 weight = expanded[s * 256 + kk * 32 + lane];
      const int off = (row * 64 + kk * 8 + sub) ^ (row * 4);
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                   : "r"(weight.x), "r"(weight.y), "r"(weight.z), "r"(weight.w),
                     "r"(bp[off]), "r"(bp[off ^ 4]));
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j)
    parts[(split * kTileRows + group * 8 + 2 * sub + j % 2) * 1024 + tile * 16 + row + (j / 2) * 8] = v[j];
}

// PrefetchWeights: the caller has not waited for its predecessor; the first
// Prefetch stages' weight copies are committed before griddepcontrol.wait and
// their activation copies after it.
template <int Width, bool PrefetchWeights = false, bool TriggerAfterPrefetch = false, int Stages = 5>
__device__ __forceinline__ void
WoATileBody(const __nv_bfloat16 *x, const __nv_bfloat16 *w, float *out, int n,
            int tile, int split, WoAMemory<Width, Stages> &memory) {
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8
  const int t = threadIdx.x, lane = t % 32;
  auto &a = memory.a;
  auto &b = memory.b;
  const int first = split * 11, last = min(32, first + 11), count = last - first;
  if (t < Stages) {
    const unsigned mw = __cvta_generic_to_shared(memory.mbar_w + t);
    const unsigned mx = __cvta_generic_to_shared(memory.mbar_x + t);
    const unsigned mc = __cvta_generic_to_shared(memory.consumed + t);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 96;" :: "r"(mw) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 96;" :: "r"(mx) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" :: "r"(mc) : "memory");
  }
  __syncthreads();
  if (t >= 32) {
    const int tid = t - 32;
    auto load_weight = [&](int stage, int k) {
      for (int i = tid; i < Width * 16; i += 96)
        Copy16(reinterpret_cast<uint4 *>(a[stage]) + i,
               w + (tile * 32 + k) * (Width * 128) + i * 8);
    };
    auto load_activation = [&](int stage, int k) {
      for (int i = tid; i < kTileRows * 16; i += 96)
        Copy16(reinterpret_cast<uint4 *>(b[stage]) + (i ^ ((i / 16) & 7)),
               x + (i / 16) * 4096 + k * 128 + (i % 16) * 8);
    };
    if constexpr (PrefetchWeights) {
#pragma unroll
      for (int s = 0; s < Stages; ++s) {
        load_weight(s, first + s);
        WoAArriveCpAsync(memory.mbar_w + s);
      }
      if constexpr (TriggerAfterPrefetch) {
        if (tid == 0)
          NEXRT_PDL_TRIGGER();
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      asm volatile("" : "+l"(x) :: "memory");
      for (int s = 0; s < count; ++s) {
        const int st = s % Stages;
        if (s >= Stages) {
          WoAWaitBarrier(memory.consumed + st, ((s / Stages) - 1) & 1);
          load_weight(st, first + s);
          WoAArriveCpAsync(memory.mbar_w + st);
        }
        load_activation(st, first + s);
        WoAArriveCpAsync(memory.mbar_x + st);
      }
    } else {
      for (int s = 0; s < count; ++s) {
        const int st = s % Stages;
        if (s >= Stages)
          WoAWaitBarrier(memory.consumed + st, ((s / Stages) - 1) & 1);
        load_weight(st, first + s);
        WoAArriveCpAsync(memory.mbar_w + st);
        load_activation(st, first + s);
        WoAArriveCpAsync(memory.mbar_x + st);
      }
    }
    return;
  }
  const int row = lane / 4, sub = lane % 4;
  float v[4] = {};
  for (int s = 0; s < count; ++s) {
    const int st = s % Stages;
    const int ph = (s / Stages) & 1;
    WoAWaitBarrier(memory.mbar_w + st, ph);
    WoAWaitBarrier(memory.mbar_x + st, ph);
    const auto *bp = reinterpret_cast<const unsigned *>(b[st]);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const int off = (row * 64 + kk * 8 + sub) ^ ((row & 7) * 4);
      const uint4 weight = reinterpret_cast<const uint4 *>(a[st])[kk * 32 + lane];
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                   : "r"(weight.x), "r"(weight.y), "r"(weight.z), "r"(weight.w),
                     "r"(bp[off]), "r"(bp[off ^ 4]));
    }
    if (s + Stages < count) {
      const unsigned cbar = __cvta_generic_to_shared(memory.consumed + st);
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(cbar) : "memory");
    }
  }
#pragma unroll
  for (int j = 0; j < Width / 4; ++j)
    out[(split * kTileRows + 2 * sub + j % 2) * n + tile * Width + row + (j / 2) * 8] =
        v[j];
#elif NEXRT_ROWS == 12 || NEXRT_ROWS == 16
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  auto &a = memory.a;
  auto &b = memory.b;
  const int first = split * 11, last = min(32, first + 11), count = last - first;
  if (t < Stages) {
    const unsigned mw = __cvta_generic_to_shared(memory.mbar_w + t);
    const unsigned mx = __cvta_generic_to_shared(memory.mbar_x + t);
    const unsigned mc = __cvta_generic_to_shared(memory.consumed + t);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 64;" :: "r"(mw) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 64;" :: "r"(mx) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 64;" :: "r"(mc) : "memory");
  }
  __syncthreads();
  if (t >= 64) {
    const int tid = t - 64;
    auto load_weight = [&](int stage, int k) {
#pragma unroll
      for (int u = 0; u < Width / 4; ++u) {
        const int i = tid + u * 64;
        Copy16(reinterpret_cast<uint4 *>(a[stage]) + i,
               w + (tile * 32 + k) * (Width * 128) + i * 8);
      }
    };
    auto load_activation = [&](int stage, int k) {
#if NEXRT_ROWS == 12
#pragma unroll
      for (int u = 0; u < 3; ++u) {
#else
#pragma unroll
      for (int u = 0; u < 4; ++u) {
#endif
        const int i = tid + u * 64;
        Copy16(reinterpret_cast<uint4 *>(b[stage]) + (i ^ ((i / 16) & 7)),
               x + (i / 16) * 4096 + k * 128 + (i % 16) * 8);
      }
    };
    if constexpr (PrefetchWeights) {
#pragma unroll
      for (int s = 0; s < Stages; ++s) {
        load_weight(s, first + s);
        WoAArriveCpAsync(memory.mbar_w + s);
      }
      if constexpr (TriggerAfterPrefetch) {
        if (tid == 0)
          NEXRT_PDL_TRIGGER();
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      asm volatile("" : "+l"(x) :: "memory");
      for (int s = 0; s < count; ++s) {
        const int st = s % Stages;
        if (s >= Stages) {
          WoAWaitBarrier(memory.consumed + st, ((s / Stages) - 1) & 1);
          load_weight(st, first + s);
          WoAArriveCpAsync(memory.mbar_w + st);
        }
        load_activation(st, first + s);
        WoAArriveCpAsync(memory.mbar_x + st);
      }
    } else {
      for (int s = 0; s < count; ++s) {
        const int st = s % Stages;
        if (s >= Stages)
          WoAWaitBarrier(memory.consumed + st, ((s / Stages) - 1) & 1);
        load_weight(st, first + s);
        WoAArriveCpAsync(memory.mbar_w + st);
        load_activation(st, first + s);
        WoAArriveCpAsync(memory.mbar_x + st);
      }
    }
    return;
  }
#if NEXRT_ROWS == 12
#pragma unroll
  for (int st = 0; st < Stages; ++st)
    reinterpret_cast<uint4 *>(b[st])[192 + t] = make_uint4(0, 0, 0, 0);
#endif
  const int row = lane / 4, sub = lane % 4;
  float v[4] = {};
  for (int s = 0; s < count; ++s) {
    const int st = s % Stages;
    const int ph = (s / Stages) & 1;
    WoAWaitBarrier(memory.mbar_w + st, ph);
    WoAWaitBarrier(memory.mbar_x + st, ph);
    const auto *bp = reinterpret_cast<const unsigned *>(b[st]) + warp * 512;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const int off = (row * 64 + kk * 8 + sub) ^ ((row & 7) * 4);
      const uint4 weight = reinterpret_cast<const uint4 *>(a[st])[kk * 32 + lane];
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                   : "r"(weight.x), "r"(weight.y), "r"(weight.z), "r"(weight.w),
                     "r"(bp[off]), "r"(bp[off ^ 4]));
    }
    if (s + Stages < count) {
      const unsigned cbar = __cvta_generic_to_shared(memory.consumed + st);
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(cbar) : "memory");
    }
  }
#pragma unroll
  for (int j = 0; j < Width / 4; ++j)
    out[(split * kTileRows + warp * 8 + 2 * sub + j % 2) * n + tile * Width + row + (j / 2) * 8] =
        v[j];
#elif NEXRT_ROWS == 18 || NEXRT_ROWS == 24
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  auto &a = memory.a;
  auto &b = memory.b;
  const int first = split * 11, last = min(32, first + 11), count = last - first;
  if (t < Stages) {
    const unsigned mw = __cvta_generic_to_shared(memory.mbar_w + t);
    const unsigned mx = __cvta_generic_to_shared(memory.mbar_x + t);
    const unsigned mc = __cvta_generic_to_shared(memory.consumed + t);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" :: "r"(mw) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;" :: "r"(mx) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 96;" :: "r"(mc) : "memory");
  }
  __syncthreads();
  if (t >= 96) {
    auto load_weight = [&](int stage, int k) {
#pragma unroll
      for (int u = 0; u < Width / 2; ++u) {
        const int i = lane + u * 32;
        Copy16(reinterpret_cast<uint4 *>(a[stage]) + i,
               w + (tile * 32 + k) * (Width * 128) + i * 8);
      }
    };
    auto load_activation = [&](int stage, int k) {
#pragma unroll
      for (int u = 0; u < kRows / 2; ++u) {
        const int i = lane + u * 32;
        Copy16(reinterpret_cast<uint4 *>(b[stage]) + (i ^ ((i / 16) & 7)),
               x + (i / 16) * 4096 + k * 128 + (i % 16) * 8);
      }
    };
    if constexpr (PrefetchWeights) {
#pragma unroll
      for (int s = 0; s < Stages; ++s) {
        load_weight(s, first + s);
        WoAArriveCpAsync(memory.mbar_w + s);
      }
      if constexpr (TriggerAfterPrefetch) {
        if (lane == 0)
          NEXRT_PDL_TRIGGER();
      }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      asm volatile("" : "+l"(x) :: "memory");
      for (int s = 0; s < count; ++s) {
        const int st = s % Stages;
        if (s >= Stages) {
          WoAWaitBarrier(memory.consumed + st, ((s / Stages) - 1) & 1);
          load_weight(st, first + s);
          WoAArriveCpAsync(memory.mbar_w + st);
        }
        load_activation(st, first + s);
        WoAArriveCpAsync(memory.mbar_x + st);
      }
    } else {
      for (int s = 0; s < count; ++s) {
        const int st = s % Stages;
        if (s >= Stages)
          WoAWaitBarrier(memory.consumed + st, ((s / Stages) - 1) & 1);
        load_weight(st, first + s);
        WoAArriveCpAsync(memory.mbar_w + st);
        load_activation(st, first + s);
        WoAArriveCpAsync(memory.mbar_x + st);
      }
    }
    return;
  }
#if NEXRT_ROWS == 18
#pragma unroll
  for (int st = 0; st < Stages; ++st)
    reinterpret_cast<uint4 *>(b[st])[288 + t] = make_uint4(0, 0, 0, 0);
#endif
  const int row = lane / 4, sub = lane % 4;
  float v[4] = {};
  for (int s = 0; s < count; ++s) {
    const int st = s % Stages;
    const int ph = (s / Stages) & 1;
    WoAWaitBarrier(memory.mbar_w + st, ph);
    WoAWaitBarrier(memory.mbar_x + st, ph);
    const auto *bp = reinterpret_cast<const unsigned *>(b[st]) + warp * 512;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const int off = (row * 64 + kk * 8 + sub) ^ ((row & 7) * 4);
      const uint4 weight = reinterpret_cast<const uint4 *>(a[st])[kk * 32 + lane];
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                   : "r"(weight.x), "r"(weight.y), "r"(weight.z), "r"(weight.w),
                     "r"(bp[off]), "r"(bp[off ^ 4]));
    }
    if (s + Stages < count) {
      const unsigned cbar = __cvta_generic_to_shared(memory.consumed + st);
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(cbar) : "memory");
    }
  }
#pragma unroll
  for (int j = 0; j < Width / 4; ++j)
    out[(split * kTileRows + warp * 8 + 2 * sub + j % 2) * n + tile * Width + row + (j / 2) * 8] =
        v[j];
#else
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int row = lane / 4, sub = lane % 4;
  constexpr int Prefetch = Stages - 1;
  auto &a = memory.a;
  auto &b = memory.b;
  float v[4] = {};
  const int first = split * 11, last = min(32, first + 11);
  auto load_weight = [&](int k) {
    const int stage = (k - first) % Stages;
    for (int i = t; i < Width * 16; i += 128)
      Copy16(reinterpret_cast<uint4 *>(a[stage]) + i,
             w + (tile * 32 + k) * (Width * 128) + i * 8);
  };
  auto load_activation = [&](int k) {
    const int stage = (k - first) % Stages;
    for (int i = t; i < kTileRows * 16; i += 128)
      Copy16(reinterpret_cast<uint4 *>(b[stage]) + (i ^ ((i / 16) & 7)),
             x + (i / 16) * 4096 + k * 128 + (i % 16) * 8);
  };
  auto load = [&](int k) {
    load_weight(k);
    load_activation(k);
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  if constexpr (PrefetchWeights) {
    for (int s = 0; s < Prefetch; ++s) {
      load_weight(first + s);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int s = 0; s < Prefetch; ++s) {
      load_activation(first + s);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  } else {
    for (int s = 0; s < Prefetch; ++s)
      load(first + s);
  }
  for (int k = first; k < last; ++k) {
    if (k + Prefetch <= last)
      asm volatile("cp.async.wait_group 3;" ::: "memory");
    else
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (k + Prefetch < last)
      load(k + Prefetch);
    const int stage = (k - first) % Stages;
    if (warp < kTileRows / 8) {
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const int off = (row * 64 + kk * 8 + sub) ^ ((row & 7) * 4);
        constexpr bool wide_rows = kTileRows > 8;
        const auto *bp = reinterpret_cast<const unsigned *>(b[stage]) + (wide_rows ? warp * 512 : 0);
        const uint4 weight = reinterpret_cast<const uint4 *>(a[stage])[kk * 32 + lane];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                     : "r"(weight.x), "r"(weight.y), "r"(weight.z), "r"(weight.w),
                       "r"(bp[off]), "r"(bp[off ^ 4]));
      }
    }
  }
  if (warp >= kTileRows / 8)
    return;
  for (int j = 0; j < Width / 4; ++j)
    out[(split * kTileRows + (kTileRows > 8 ? warp * 8 : 0) + 2 * sub + j % 2) * n + tile * Width + row + (j / 2) * 8] =
        v[j];
#endif
}

template <int Width>
__device__ __forceinline__ void WoATile(const __nv_bfloat16 *x,
                                        const __nv_bfloat16 *w, float *out,
                                        int n, int tile, int split) {
  __shared__ WoAMemory<Width> memory;
  WoATileBody<Width, false>(x, w, out, n, tile, split, memory);
}

template <bool Bf16>
__global__ void WoAFold(const float *parts, void *out, int n) {
  NEXRT_PDL_ENTER();
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= kRows * n) return;
  float value = 0.f;
  for (int s = 0; s < 3; ++s)
    value += parts[s * kTileRows * n + i];
  if constexpr (Bf16)
    static_cast<__nv_bfloat16 *>(out)[i] = __float2bfloat16_rn(value);
  else
    static_cast<float *>(out)[i] = value;
}

template <int Width>
__global__ void WoAPart(const __nv_bfloat16 *x, const __nv_bfloat16 *w,
                        float *out, int n) {
#if (NEXRT_BATCH_SIZE == 1 && NEXRT_ROWS == 4) || NEXRT_ROWS == 12 || NEXRT_ROWS == 16
  constexpr int stages = 5;
#elif NEXRT_ROWS == 18 || NEXRT_ROWS == 24
  constexpr int stages = 4;
#else
  constexpr int stages = 7;
#endif
  __shared__ WoAMemory<Width, stages> memory;
  WoATileBody<Width, true, true, stages>(x, w, out, n, blockIdx.x, blockIdx.y, memory);
}
struct Bf16GroupArgs {
  const __nv_bfloat16 *x, *w[5];
  float *parts[5], *out[5];
  int n[5], count;
};
__global__ void Bf16GroupProduct(const __grid_constant__ Bf16GroupArgs a) {
  int task = blockIdx.x, which = 0;
  while (task >= 3 * a.n[which] / 16) {
    task -= 3 * a.n[which] / 16;
    ++which;
  }
  const int tiles = a.n[which] / 16;
#if NEXRT_ROWS <= 12
  constexpr int stages = NEXRT_ROWS == 12 ? 5 : 7;
#elif NEXRT_ROWS == 16
  constexpr int stages = 5;
#else
  constexpr int stages = 4;
#endif
  __shared__ WoAMemory<16, stages> memory;
  WoATileBody<16, true, true, stages>(a.x, a.w[which], a.parts[which], a.n[which],
                                      task % tiles, task / tiles, memory);
}
__global__ void Bf16GroupFold(const __grid_constant__ Bf16GroupArgs a) {
  NEXRT_PDL_ENTER();
  int i = blockIdx.x * 256 + threadIdx.x, which = 0;
  while (i >= kRows * a.n[which]) {
    i -= kRows * a.n[which];
    if (++which == a.count) return;
  }
  float value = 0.f;
#pragma unroll
  for (int s = 0; s < 3; ++s)
    value += a.parts[which][s * kTileRows * a.n[which] + i];
  a.out[which][i] = value;
}

// Keep the BF16 rounding boundary before deriving the original E8M0 scale.
__global__ void WoAFoldQuantize(const float *parts, __nv_bfloat16 *out,
                                uint8_t *q, uint8_t *scales) {
#if NEXRT_ROWS == 8 || NEXRT_ROWS == 12 || NEXRT_ROWS == 18 || NEXRT_ROWS == 24
  asm volatile("griddepcontrol.wait;" : "+l"(parts) :: "memory");
#else
  NEXRT_PDL_ENTER();
#endif
  // wo_b may stage its weights, but waits before consuming q/scales.
  cudaTriggerProgrammaticLaunchCompletion();
  const int row = blockIdx.x, block = blockIdx.y, t = threadIdx.x;
  const int i = row * 1024 + block * 128 + t;
  float total = 0.f;
#pragma unroll
  for (int s = 0; s < 3; ++s)
    total += parts[s * kTileRows * 1024 + i];
  const __nv_bfloat16 rounded = __float2bfloat16_rn(total);
  out[i] = rounded;
  const float value = __bfloat162float(rounded);
  float maximum = fabsf(value);
#pragma unroll
  for (int delta = 16; delta; delta /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
  __shared__ float maxima[4];
  if (t % 32 == 0)
    maxima[t / 32] = maximum;
  __syncthreads();
  maximum = fmaxf(
      1.e-4f, fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3])));
  const int exponent = static_cast<int>(ceilf(log2f(maximum / 448.f)));
  q[i] = __nv_cvt_float_to_fp8(ldexpf(value, -exponent), __NV_SATFINITE,
                               __NV_E4M3);
  if (t < 4)
    scales[row * 32 + block * 4 + t] = exponent + 127;
}

__global__ void WoAWarpFoldQuantize(const float *parts, __nv_bfloat16 *out,
                                uint8_t *q, uint8_t *scales) {
#if NEXRT_ROWS == 8 || NEXRT_ROWS == 12 || NEXRT_ROWS == 18 || NEXRT_ROWS == 24
  asm volatile("griddepcontrol.wait;" : "+l"(parts) :: "memory");
#else
  NEXRT_PDL_ENTER();
#endif
  // wo_b may stage its weights, but waits before consuming q/scales.
  cudaTriggerProgrammaticLaunchCompletion();
  const int row = blockIdx.x, block = blockIdx.y, lane = threadIdx.x;
  const int i = row * 1024 + block * 128 + lane * 4;
  float values[4], maximum = 1.e-4f;
  float4 total = {};
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    const float4 part = *reinterpret_cast<const float4 *>(parts + s * kTileRows * 1024 + i);
    total.x += part.x;
    total.y += part.y;
    total.z += part.z;
    total.w += part.w;
  }
  const __nv_bfloat162 lo = __floats2bfloat162_rn(total.x, total.y);
  const __nv_bfloat162 hi = __floats2bfloat162_rn(total.z, total.w);
  uint2 middle;
  memcpy(&middle.x, &lo, sizeof(lo));
  memcpy(&middle.y, &hi, sizeof(hi));
  *reinterpret_cast<uint2 *>(out + i) = middle;
  const float2 a = __bfloat1622float2(lo), b = __bfloat1622float2(hi);
  values[0] = a.x; values[1] = a.y; values[2] = b.x; values[3] = b.y;
#pragma unroll
  for (float v : values) maximum = fmaxf(maximum, fabsf(v));
#pragma unroll
  for (int delta = 16; delta; delta /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
  // 448 = 1.75 * 2^8. BF16 maxima include the exact threshold; the next
  // BF16 number is many FP32 ULPs away on either side.
  const unsigned bits = __float_as_uint(maximum);
  const int exponent = isfinite(maximum) ? int(bits >> 23) - 135 + ((bits & 0x7fffff) > 0x600000)
                                         : static_cast<int>(ceilf(log2f(maximum / 448.f)));
  const float factor = __uint_as_float((127u - unsigned(exponent)) << 23);
  unsigned packed = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float value = isfinite(maximum) ? values[j] * factor : ldexpf(values[j], -exponent);
    packed |= unsigned(__nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3)) << (8 * j);
  }
  *reinterpret_cast<unsigned *>(q + i) = packed;
  if (lane == 0)
    *reinterpret_cast<unsigned *>(scales + row * 32 + block * 4) =
        (unsigned(exponent + 127) & 255u) * 0x01010101u;
}
