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
// DeepSeek-V4.1-Flash-1017 SM90a common geometry, PDL, WGMMA, and microscaling helpers.

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#ifndef NEXRT_ROWS
#define NEXRT_ROWS 6
#endif
#ifndef NEXRT_BATCH_SIZE
#define NEXRT_BATCH_SIZE 1
#endif

// Programmatic Dependent Launch (SM90)
// CRITICAL SM90 RULE: NEVER call launch_dependents before wait!
// DSV41_PDL_ENTER() ONLY waits for predecessor; call DSV41_PDL_TRIGGER() right before epilogue stores
// for optimal 1-hop overlap with ZERO multi-kernel SM flooding!
#define DSV41_PDL_TRIGGER() \
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#define DSV41_PDL_WAIT() \
  asm volatile("griddepcontrol.wait;" ::: "memory")
#define DSV41_PDL_ENTER() DSV41_PDL_WAIT()

#define DSV41_LAUNCH_PDL(KERNEL, GRID, BLOCK, SMEM, STREAM, ...) \
  ([&]() { \
    cudaLaunchConfig_t _cfg{}; \
    _cfg.gridDim = (GRID); \
    _cfg.blockDim = (BLOCK); \
    _cfg.dynamicSmemBytes = (SMEM); \
    _cfg.stream = (STREAM); \
    cudaLaunchAttribute _attr{}; \
    _attr.id = cudaLaunchAttributeProgrammaticStreamSerialization; \
    _attr.val.programmaticStreamSerializationAllowed = 1; \
    _cfg.attrs = &_attr; \
    _cfg.numAttrs = 1; \
    return cudaLaunchKernelEx(&_cfg, KERNEL, __VA_ARGS__); \
  }())

namespace nexrt::dsv41_flash {

constexpr int kBatchSize = NEXRT_BATCH_SIZE;
constexpr int kRows = NEXRT_ROWS;
constexpr int kTileRows = ((kRows + 7) / 8) * 8;
constexpr int kTileAcc = kTileRows / 2;  // 4 (rows<=8), 8 (rows<=16), 12 (rows<=24)
constexpr int kHid = 5120;
constexpr int kHcMult = 4;
constexpr int kHcDim = kHid * kHcMult;  // 20480
constexpr int kRInter = 288;
constexpr int kW13Cols = kRInter * 2;   // 576
constexpr int kQLora = 1280;
constexpr int kOLora = 1024;
constexpr int kHeadDim = 512;
constexpr int kRopeDim = 64;
constexpr int kLocalHeads = 8;
constexpr int kWindow = 128;
constexpr int kSpecWindowSlots = 144;  // >= 128 + max_M (supports up to M=16 with zero overwrite!)
constexpr int kIndexHeads = 32;
constexpr int kIndexDim = 128;
constexpr int kIndexTopk = 512;
constexpr float kRmsEps = 1.0e-20f;
constexpr float kHcEps = 1.0e-6f;
constexpr float kSwigluLimit = 10.0f;

static_assert(kRows >= 1 && kRows <= 24);

// Exact F8_E8M0 -> FP32 decode (handles e==0 as 2^-127).
__device__ __forceinline__ float ScaleValue(uint8_t s) {
  return __uint_as_float(s == 0 ? 0x00400000u : (unsigned(s) << 23));
}

// Exact F8_E4M3 -> FP32 decode via native PTX.
__device__ __forceinline__ float E4M3ToFloat(uint8_t v) {
  __nv_fp8_e4m3 x;
  x.__x = v;
  return float(x);
}

// Exact IEEE-754 ceil(log2(v)) + 127 (bijective biased E8M0 exponent), matching official kernel.py.
__device__ __forceinline__ uint8_t FastCeilLog2E8M0(float v) {
  const uint32_t bits = __float_as_uint(v);
  const uint32_t exp_raw = (bits >> 23) & 0xFFu;
  const uint32_t man = bits & 0x7FFFFFu;
  const uint32_t e = exp_raw + (man != 0u ? 1u : 0u);
  return static_cast<uint8_t>(e > 254u ? 254u : e);
}

// Exact power-of-2 reciprocal for normal E8M0 scale e in [1..254].
__device__ __forceinline__ float InvScaleE8M0(uint8_t e) {
  return __uint_as_float(uint32_t(254u - e) << 23);
}

// Warp-level reductions (32 threads).
__device__ __forceinline__ float WarpMax(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
  return v;
}

__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, d);
  return v;
}

__device__ __forceinline__ float HalfWarpMax(float v) {
#pragma unroll
  for (int d = 8; d > 0; d >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d, 16));
  return v;
}

// Quantize 32 FP32 values (one per lane of a warp) into FP8 E4M3 + 1 E8M0 scale.
// Exact parity with official act_quant(x, block_size=32, scale_fmt="ue8m0").
__device__ __forceinline__ uint8_t WarpQuantize32Fp8(float val, uint8_t &out_scale) {
  const float amax = fmaxf(WarpMax(fabsf(val)), 1.0e-4f);
  const uint8_t e = FastCeilLog2E8M0(amax * (1.0f / 448.0f));
  out_scale = e;
  const float scaled = val * InvScaleE8M0(e);
  return __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3);
}

// Exact FP32 -> E2M1 (4-bit FP4, ties-to-even, clamped to [-6, 6]), preserving sign of zero.
__device__ __forceinline__ uint8_t FloatToE2M1(float x) {
  const uint32_t bits = __float_as_uint(x);
  const uint8_t sign = static_cast<uint8_t>((bits >> 28) & 8u);
  const float a = fabsf(x);
  uint8_t mag;
  // Midpoints between E2M1 levels {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
  // ties-to-even: 0.25->0, 0.75->1.0(2), 1.25->1.0(2), 1.75->2.0(4), 2.5->2.0(4), 3.5->4.0(6), 5.0->4.0(6)
  if (a <= 0.25f)       mag = 0u;
  else if (a < 0.75f)   mag = 1u;
  else if (a <= 1.25f)  mag = 2u;
  else if (a < 1.75f)   mag = 3u;
  else if (a <= 2.5f)   mag = 4u;
  else if (a < 3.5f)    mag = 5u;
  else if (a <= 5.0f)   mag = 6u;
  else                  mag = 7u;
  return sign | mag;
}

__device__ __forceinline__ float E2M1ToFloat(uint8_t nibble) {
  static constexpr float kLut[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const float v = kLut[nibble & 7u];
  return (nibble & 8u) ? -v : v;
}

// SM90 128B-swizzle shared memory descriptor for WGMMA (m64nNk32, K=128B row stride).
__device__ __forceinline__ uint64_t NativeDescriptor(const void *p) {
  return ((__cvta_generic_to_shared(p) >> 4) & 0x3fffull) | (1ull << 16) |
         (64ull << 32) | (1ull << 62);
}

__device__ __forceinline__ void Copy16(void *dst, const void *src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
               "r"(unsigned(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
}

// SM90a 1D TMA (cp.async.bulk) + mbarrier helpers (zero CUtensorMap required; 16B aligned!).
__device__ __forceinline__ void MbarInit(uint64_t *mbar, uint32_t arrive_cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::
               "r"(unsigned(__cvta_generic_to_shared(mbar))), "r"(arrive_cnt) : "memory");
}

__device__ __forceinline__ void MbarExpectTx(uint64_t *mbar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::
               "r"(unsigned(__cvta_generic_to_shared(mbar))), "r"(bytes) : "memory");
}

__device__ __forceinline__ void MbarWait(uint64_t *mbar, int phase) {
  const unsigned addr = unsigned(__cvta_generic_to_shared(mbar));
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
      "@!P1 bra.uni LAB_WAIT_%=;\n"
      "}\n"
      :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void TmaCopy1D(void *smem_dst, const void *gmem_src,
                                          uint32_t bytes, uint64_t *mbar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1], %2, [%3];"
      :: "r"(unsigned(__cvta_generic_to_shared(smem_dst))),
         "l"(gmem_src),
         "r"(bytes),
         "r"(unsigned(__cvta_generic_to_shared(mbar)))
      : "memory");
}

__device__ __forceinline__ unsigned Prmt(unsigned a, unsigned b, unsigned c) {
  unsigned d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

template <int H>
__device__ __forceinline__ unsigned Fp4Signs(unsigned w) {
  unsigned d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(w), "r"(w << 4), "n"(H ? 0xBFAE : 0x9D8C));
  return d;
}

// WGMMA FP8 m64n{8,16,24}k32 with configurable scale-d (0 = overwrite/zero-init, 1 = accumulate).
template <int Count, int ScaleD = 1>
__device__ __forceinline__ void RowMmaSS(float (&v)[Count], uint64_t a, uint64_t b) {
  static_assert(Count == 4 || Count == 8 || Count == 12);
  static_assert(ScaleD == 0 || ScaleD == 1);
  if constexpr (Count == 4) {
    if constexpr (ScaleD == 1)
      asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
                   "{%0,%1,%2,%3}, %4, %5, 1, 1, 1;"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]) : "l"(a), "l"(b) : "memory");
    else
      asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
                   "{%0,%1,%2,%3}, %4, %5, 0, 1, 1;"
                   : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]) : "l"(a), "l"(b) : "memory");
  } else if constexpr (Count == 8) {
    if constexpr (ScaleD == 1)
      asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1;"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]),
                     "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]) : "l"(a), "l"(b) : "memory");
    else
      asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 0, 1, 1;"
                   : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
                     "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]) : "l"(a), "l"(b) : "memory");
  } else if constexpr (Count == 12) {
    if constexpr (ScaleD == 1)
      asm volatile("wgmma.mma_async.sync.aligned.m64n24k32.f32.e4m3.e4m3 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 1, 1, 1;"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]),
                     "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]),
                     "+f"(v[8]), "+f"(v[9]), "+f"(v[10]), "+f"(v[11]) : "l"(a), "l"(b) : "memory");
    else
      asm volatile("wgmma.mma_async.sync.aligned.m64n24k32.f32.e4m3.e4m3 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 0, 1, 1;"
                   : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
                     "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]),
                     "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]) : "l"(a), "l"(b) : "memory");
  }
}

template <int Count, int ScaleD = 1>
__device__ __forceinline__ void RowMmaRS(float (&v)[Count], unsigned a0, unsigned a1,
                                         unsigned a2, unsigned a3, uint64_t b) {
  static_assert(Count == 4 || Count == 8 || Count == 12);
  static_assert(ScaleD == 0 || ScaleD == 1);
  if constexpr (Count == 4) {
    if constexpr (ScaleD == 1)
      asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b) : "memory");
    else
      asm volatile("wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 0, 1, 1;"
                   : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b) : "memory");
  } else if constexpr (Count == 8) {
    if constexpr (ScaleD == 1)
      asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1;"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]),
                     "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b) : "memory");
    else
      asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 0, 1, 1;"
                   : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
                     "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b) : "memory");
  } else if constexpr (Count == 12) {
    if constexpr (ScaleD == 1)
      asm volatile("wgmma.mma_async.sync.aligned.m64n24k32.f32.e4m3.e4m3 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 1, 1, 1;"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]),
                     "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]),
                     "+f"(v[8]), "+f"(v[9]), "+f"(v[10]), "+f"(v[11])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b) : "memory");
    else
      asm volatile("wgmma.mma_async.sync.aligned.m64n24k32.f32.e4m3.e4m3 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, 0, 1, 1;"
                   : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
                     "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]),
                     "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11])
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b) : "memory");
  }
}

// Hopper BF16 WGMMA (m64n{8,16,24}k16.f32.bf16.bf16, K-major SMEM A & B: tnspA=0, tnspB=0)
template <int Count, int ScaleD = 1>
__device__ __forceinline__ void RowMmaBf16SS(float (&v)[Count], uint64_t a, uint64_t b) {
  static_assert(Count == 4 || Count == 8 || Count == 12);
  if constexpr (Count == 4) {
    if constexpr (ScaleD == 1)
      asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
                   "{%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                   : "l"(a), "l"(b) : "memory");
    else
      asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
                   "{%0,%1,%2,%3}, %4, %5, 0, 1, 1, 0, 0;"
                   : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3])
                   : "l"(a), "l"(b) : "memory");
  } else if constexpr (Count == 8) {
    if constexpr (ScaleD == 1)
      asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1, 0, 0;"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]),
                     "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
                   : "l"(a), "l"(b) : "memory");
    else
      asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 0, 1, 1, 0, 0;"
                   : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
                     "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
                   : "l"(a), "l"(b) : "memory");
  } else if constexpr (Count == 12) {
    if constexpr (ScaleD == 1)
      asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 1, 1, 1, 0, 0;"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]),
                     "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]),
                     "+f"(v[8]), "+f"(v[9]), "+f"(v[10]), "+f"(v[11])
                   : "l"(a), "l"(b) : "memory");
    else
      asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
                   "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, 0, 1, 1, 0, 0;"
                   : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
                     "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]),
                     "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11])
                   : "l"(a), "l"(b) : "memory");
  }
}

template <int Count>
__device__ __forceinline__ void RowFence(float (&v)[Count]) {
  static_assert(Count == 4 || Count == 8 || Count == 12);
  if constexpr (Count == 4)
    asm volatile("wgmma.fence.sync.aligned;" : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]) :: "memory");
  else if constexpr (Count == 8)
    asm volatile("wgmma.fence.sync.aligned;"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]),
                   "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]) :: "memory");
  else
    asm volatile("wgmma.fence.sync.aligned;"
                 : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]),
                   "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]),
                   "+f"(v[8]), "+f"(v[9]), "+f"(v[10]), "+f"(v[11]) :: "memory");
}

template <int Count, int WaitN = 0>
__device__ __forceinline__ void RowWaitN(float (&v)[Count]) {
  static_assert(Count == 4 || Count == 8 || Count == 12);
  static_assert(WaitN == 0 || WaitN == 1);
  if constexpr (Count == 4) {
    if constexpr (WaitN == 0)
      asm volatile("wgmma.wait_group.sync.aligned 0;" : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]) :: "memory");
    else
      asm volatile("wgmma.wait_group.sync.aligned 1;" : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]) :: "memory");
  } else if constexpr (Count == 8) {
    if constexpr (WaitN == 0)
      asm volatile("wgmma.wait_group.sync.aligned 0;"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]),
                     "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]) :: "memory");
    else
      asm volatile("wgmma.wait_group.sync.aligned 1;"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]),
                     "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]) :: "memory");
  } else {
    if constexpr (WaitN == 0)
      asm volatile("wgmma.wait_group.sync.aligned 0;"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]),
                     "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]),
                     "+f"(v[8]), "+f"(v[9]), "+f"(v[10]), "+f"(v[11]) :: "memory");
    else
      asm volatile("wgmma.wait_group.sync.aligned 1;"
                   : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]),
                     "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7]),
                     "+f"(v[8]), "+f"(v[9]), "+f"(v[10]), "+f"(v[11]) :: "memory");
  }
}

__device__ __forceinline__ int AccRow(int lane, int j) {
  return 2 * (lane % 4) + (j % 2) + (j / 4) * 8;
}

__device__ __forceinline__ int AccCol(int warp, int lane, int j) {
  return warp * 16 + (lane / 4) + ((j % 4) / 2) * 8;
}

}  // namespace nexrt::dsv41_flash
