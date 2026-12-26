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
// DSV4 adaptation of Qwen M8MoeL2TailLlKernel: fold locally, BF16x2 LL packets,
// fixed-rank FP32 reduction, and optionally the four-stream mHC post operation.
// Each packet is one aligned u64 containing both its payload and its epoch.
#include <cstdint>
#include <algorithm>
#include <array>
#include <utility>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace nexrt::dsv4_flash {
constexpr int RANKS = 8, SLOTS = 7, HIDDEN = 4096;
constexpr int PAIRS_PER_TOKEN = HIDDEN / 2, PACKETS = kRows * PAIRS_PER_TOKEN;
constexpr int THREADS = 128, CTAS = PACKETS / THREADS;
constexpr int MAX_SPINS = 1 << 24, WARM_REGIONS = 8;

// Immutable bytes (weights) that the kernels after this exchange read first.
// After publishing, each CTA asks its 1/CTAS share of every region
// into L2 (cp.async.bulk.prefetch.L2): the copies run while the exchange waits
// on NVLink, when the HBM is otherwise idle. A cache hint: no value changes.
struct WarmRegions {
  const uint8_t *p[WARM_REGIONS];
  uint32_t n[WARM_REGIONS];
};

__device__ __forceinline__ uint64_t load_packet(const uint64_t *address) {
  uint64_t value;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
               : "=l"(value)
               : "l"(address)
               : "memory");
  return value;
}

// Available only to the sublayer entry after its mHC projection completed.
__device__ __forceinline__ void InboxHcPost(int token, const float *stage, float *comb,
                                           float *shared_comb) {
  const int lane = threadIdx.x % 32;
  float c = stage[token * 16 + (lane & 15)];
  auto row_sum = [](float a) {
    a += __shfl_xor_sync(0xffffffff, a, 2);
    return a + __shfl_xor_sync(0xffffffff, a, 1);
  };
  auto col_sum = [](float a) {
    a += __shfl_xor_sync(0xffffffff, a, 8);
    return a + __shfl_xor_sync(0xffffffff, a, 4);
  };
  // Keep the split in sync with Dsv4M8HcReduceKernel in hc_fused.cuh.
  constexpr int staged_iterations = 1;
  for (int i = staged_iterations; i < 20; ++i) {
    c /= row_sum(c) + 1.e-6f;
    c /= col_sum(c) + 1.e-6f;
  }
  if (lane < 16) {
    shared_comb[lane] = c;
    if (blockIdx.x % (PAIRS_PER_TOKEN / THREADS) == 0)
      comb[token * 16 + lane] = c;
  }
}

template <bool POST, int FIXED_RANK, bool ATTENTION = false, bool Published = false,
          bool Staged = false>
__global__ __launch_bounds__(Staged ? THREADS + 32 : THREADS, (kRows > 16 ? 3 : 2)) void Dsv4M8TpLlInboxKernel(
    const void *__restrict__ partial, const uint64_t *__restrict__ inbox,
    uint64_t inbox_mc, uint32_t *counters, int runtime_rank, int *status,
    int *moe_status, __nv_bfloat162 *__restrict__ output,
    const __nv_bfloat162 *__restrict__ residual, const float *__restrict__ post,
    const float *__restrict__ comb, __nv_bfloat162 *__restrict__ residual_out,
    const float *__restrict__ route, const __grid_constant__ WarmRegions warm, const float *stage) {
  constexpr int rank = FIXED_RANK;
  __shared__ uint32_t epoch;
  __shared__ int valid;
  const unsigned gid = blockIdx.x * THREADS + threadIdx.x;
  const unsigned token = blockIdx.x / (PAIRS_PER_TOKEN / THREADS);
  const unsigned pair = gid % PAIRS_PER_TOKEN;

  __shared__ float shared_comb[16];
  uint32_t old_bits[4];
  float p[4], c[4][4];
  constexpr bool DeferStagedPost = Staged && !Published && kRows >= 8;
  auto load_staged_post = [&] {
    const auto *first = residual + token * (4 * PAIRS_PER_TOKEN) + pair;
    constexpr int stride = PAIRS_PER_TOKEN * sizeof(*first);
    asm volatile("ld.global.nc.u32 %0, [%4];\n"
                 "ld.global.nc.u32 %1, [%4+%5];\n"
                 "ld.global.nc.u32 %2, [%4+%6];\n"
                 "ld.global.nc.u32 %3, [%4+%7];"
                 : "=r"(old_bits[0]), "=r"(old_bits[1]), "=r"(old_bits[2]), "=r"(old_bits[3])
                 : "l"(first), "n"(stride), "n"(2 * stride), "n"(3 * stride));
    // HCM8 owns the contiguous, aligned FP32 post matrix.
    asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(p[0]), "=f"(p[1]), "=f"(p[2]), "=f"(p[3]) : "l"(post + token * 4));
  };
  if constexpr (kRows <= 6 || Staged) {
    // These per-round mHC tensors can be published by another PDL grid.
    // Bind their addresses to the acquire before either role starts reading.
    if constexpr (kRows <= 6)
      asm volatile("griddepcontrol.wait;" : "+l"(residual), "+l"(post), "+l"(stage) :: "memory");
    else
      asm volatile("griddepcontrol.wait;"
                   : "+l"(partial), "+l"(residual), "+l"(post), "+l"(comb), "+l"(stage),
                     "+l"(route), "+l"(status), "+l"(moe_status) :: "memory");
    if constexpr (Staged) {
      if (threadIdx.x >= THREADS) {
        InboxHcPost(token, stage, const_cast<float *>(comb), shared_comb);
      } else if constexpr (!DeferStagedPost) {
        load_staged_post();
      }
    }
    if constexpr (Staged) {
      if (threadIdx.x >= THREADS) {
        // Publish the matrix. The four payload warps join after polling.
        asm volatile("bar.arrive 2, %0;" :: "n"(THREADS + 32) : "memory");
        return;
      }
    }
    if constexpr (!DeferStagedPost)
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    asm volatile("" : "+l"(partial), "+l"(route), "+l"(status), "+l"(moe_status) :: "memory");
    asm volatile("" : "+l"(residual), "+l"(post), "+l"(comb) :: "memory");
  } else {
    NEXRT_PDL_TRIGGER();
    // The public exchange accepts inputs from its immediate predecessor at
    // every row count. Keep these addresses dependent on the acquire.
    asm volatile("griddepcontrol.wait;"
                 : "+l"(partial), "+l"(residual), "+l"(post), "+l"(comb),
                   "+l"(route), "+l"(status), "+l"(moe_status) :: "memory");
  }
  auto load_post = [&] {
    // Standalone callers can supply residual, post and comb from the
    // immediate predecessor. Keep all three loads behind its acquire.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      old_bits[i] = reinterpret_cast<const uint32_t *>(residual)[(token * 4 + i) * PAIRS_PER_TOKEN + pair];
      p[i] = post[token * 4 + i];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        c[i][j] = comb[token * 16 + i * 4 + j];
    }
  };
  if constexpr (POST && !Staged && kRows != 24) load_post();
  __nv_bfloat162 payload = __floats2bfloat162_rn(0.f, 0.f);
  float2 value[ATTENTION ? 1 : SLOTS];
  float w[6];
  if constexpr (ATTENTION) {
    payload = static_cast<const __nv_bfloat162 *>(partial)[gid];
  } else {
#pragma unroll
    for (int s = 0; s < SLOTS; ++s)
      value[s] = static_cast<const float2 *>(
          partial)[(token * SLOTS + s) * PAIRS_PER_TOKEN + pair];
    if (route) {
      const float *rp = route + token * 6;
      if constexpr (kRows >= 8) {
        if ((reinterpret_cast<uintptr_t>(rp) & 7) == 0) {
#pragma unroll
          for (int s = 0; s < 3; ++s) {
            const float2 rv = reinterpret_cast<const float2 *>(rp)[s];
            w[2 * s] = rv.x;
            w[2 * s + 1] = rv.y;
          }
        } else {
#pragma unroll
          for (int s = 0; s < 6; ++s)
            w[s] = rp[s];
        }
      } else {
#pragma unroll
        for (int s = 0; s < 6; ++s)
          w[s] = rp[s];
      }
    }
  }
  if (threadIdx.x == 0) {
    // v51: the three reads issued together; valid is the same predicate (with
    // a prior failure it is false either way; without one this thread writes
    // nothing to moe_status in between).
    const uint32_t previous = counters[blockIdx.x];
    const int prior_failure = *status;
    const int moe_prior = *moe_status;
    uint32_t next = previous + 1u;
    if (next == 0u)
      next = 2u; // skip epoch zero, preserve parity at wrap
    counters[blockIdx.x] = epoch = next;
    if (prior_failure != 0)
      atomicCAS(moe_status, 0, prior_failure);
    valid = moe_prior == 0 && prior_failure == 0;
  }
  // The matrix warp does not participate in the payload epoch broadcast.
  if constexpr (Staged)
    asm volatile("bar.sync 1, %0;" :: "n"(THREADS) : "memory");
  else
    __syncthreads();
  const uint32_t gen = epoch;
  const int parity = (gen - 1u) & 1u;

  float2 folded_moe = make_float2(0.f, 0.f);
  if constexpr (!ATTENTION) {
    if (route) {
      // Dsv4MoeFinalize folded in, element by element in its order: six
      // route-weighted BF16-rounded routed slots, BF16 rounding, plus the
      // BF16-rounded shared slot, BF16 rounding.
      auto bf = [](float v) { return __bfloat162float(__float2bfloat16_rn(v)); };
      float2 routed = make_float2(0.f, 0.f);
#pragma unroll
      for (int s = 0; s < 6; ++s) {
        routed.x = fmaf(bf(value[s].x), w[s], routed.x);
        routed.y = fmaf(bf(value[s].y), w[s], routed.y);
      }
      folded_moe =
          make_float2(bf(__fadd_rn(bf(routed.x), bf(value[6].x))),
                      bf(__fadd_rn(bf(routed.y), bf(value[6].y))));
      if constexpr (kRows <= 6 || Staged) {
        payload = __float22bfloat162_rn(
            make_float2(__fadd_rn(folded_moe.x, 0.f), __fadd_rn(folded_moe.y, 0.f)));
      } else {
        auto *slots = static_cast<float2 *>(const_cast<void *>(partial));
        slots[(token * SLOTS) * PAIRS_PER_TOKEN + pair] = folded_moe;
        value[0] = folded_moe;
#pragma unroll
        for (int s = 1; s < SLOTS; ++s) {
          slots[(token * SLOTS + s) * PAIRS_PER_TOKEN + pair] = make_float2(0.f, 0.f);
          value[s] = make_float2(0.f, 0.f);
        }
      }
    }
    if constexpr (kRows <= 6 || Staged) {
      if (!route) {
        float2 local = make_float2(0.f, 0.f);
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
          local.x = __fadd_rn(local.x, value[s].x);
          local.y = __fadd_rn(local.y, value[s].y);
        }
        payload = __float22bfloat162_rn(local);
      }
    } else {
      float2 local = make_float2(0.f, 0.f);
#pragma unroll
      for (int s = 0; s < SLOTS; ++s) {
        local.x = __fadd_rn(local.x, value[s].x);
        local.y = __fadd_rn(local.y, value[s].y);
      }
      payload = __float22bfloat162_rn(local);
    }
  }
  const uint32_t bits = *reinterpret_cast<const uint32_t *>(&payload);
  const uint64_t packet = (static_cast<uint64_t>(gen) << 32) | bits;
  const size_t plane = static_cast<size_t>(parity) * RANKS * PACKETS;
  const uint64_t publish = inbox_mc + (plane + rank * PACKETS + gid) * 8;
  // wo_b publishes the local BF16 pair and this epoch in its projection epilogue.
  if constexpr (!Published)
    asm volatile("multimem.st.relaxed.sys.global.u64 [%0], %1;"
               :
               : "l"(publish), "l"(packet)
               : "memory");
  if constexpr (DeferStagedPost) {
    if (threadIdx.x == 0)
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    load_staged_post();
  }
  if constexpr (!ATTENTION && (kRows <= 6 || Staged)) {
    if (route) {
      auto *slots = static_cast<float2 *>(const_cast<void *>(partial));
      // The next staged MoE projection writes the first routed slot and
      // the shared expert unconditionally. Duplicate routes can skip 1..5.
      if constexpr (!Staged)
        slots[(token * SLOTS) * PAIRS_PER_TOKEN + pair] = folded_moe;
#pragma unroll
      for (int s = 1; s < (Staged ? SLOTS - 1 : SLOTS); ++s)
        slots[(token * SLOTS + s) * PAIRS_PER_TOKEN + pair] = make_float2(0.f, 0.f);
    }
  }
  if constexpr (POST && !Staged && kRows == 24) load_post();
  auto prefetch = [&](int r) {
    const uint32_t n = warm.n[r];
    const uint32_t chunk = ((n + CTAS - 1) / CTAS + 15u) & ~15u;
    const uint32_t begin = blockIdx.x * chunk;
    if (begin < n)
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                   :: "l"(warm.p[r] + begin), "r"(min(chunk, n - begin)) : "memory");
  };
  if constexpr (Staged) {
    if (threadIdx.x < WARM_REGIONS)
      prefetch(threadIdx.x);
  } else if (threadIdx.x == 0) {
#pragma unroll
    for (int r = 0; r < WARM_REGIONS; ++r)
      prefetch(r);
  }

  // Joint polling: issue all seven independent loads before testing epochs.
  // Retain self in registers; every other payload is read from the local inbox.
  const uint64_t *mybox = inbox + plane;
  uint64_t peers[RANKS];
  const unsigned required = 255u & ~(1u << rank);
  unsigned ready = 0u;
  int spins = 0;
  while (true) {
    ready = 0u;
#pragma unroll
    for (int r = 0; r < RANKS; ++r) {
      if (r != rank) {
        peers[r] = load_packet(mybox + r * PACKETS + gid);
      }
    }
#pragma unroll
    for (int r = 0; r < RANKS; ++r) {
      if ((r != rank) && static_cast<uint32_t>(peers[r] >> 32) == gen)
        ready |= 1u << r;
    }
    if (ready == required)
      break;
    if (++spins == MAX_SPINS) {
      atomicCAS(status, 0, 1);
      atomicCAS(moe_status, 0, 1);
      if constexpr (Staged)
        break;
      else
        return; // no unmatched payload may become an output
    }
    __nanosleep(64);
  }
  if constexpr (Staged) {
    // Every payload lane reaches the barrier, including lanes that timed out.
    asm volatile("bar.sync 2, %0;" :: "n"(THREADS + 32) : "memory");
    if (ready != required)
      return;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        c[i][j] = shared_comb[i * 4 + j];
  }
  float2 sum = make_float2(0.f, 0.f);
#pragma unroll
  for (int r = 0; r < RANKS; ++r) {
    const uint32_t b = r == rank ? bits : static_cast<uint32_t>(peers[r]);
    const auto bf = *reinterpret_cast<const __nv_bfloat162 *>(&b);
    sum.x = __fadd_rn(sum.x, __bfloat162float(bf.x));
    sum.y = __fadd_rn(sum.y, __bfloat162float(bf.y));
  }
  const __nv_bfloat162 rounded =
      __float22bfloat162_rn(valid ? sum : make_float2(0.f, 0.f));
  output[gid] = rounded;
  if constexpr (POST) {
    float2 old[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      old[i] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&old_bits[i]));
    const float2 out = __bfloat1622float2(rounded);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 v = make_float2(fmaf(p[j], out.x, __fmul_rn(c[0][j], old[0].x)),
                             fmaf(p[j], out.y, __fmul_rn(c[0][j], old[0].y)));
#pragma unroll
      for (int i = 1; i < 4; ++i) {
        v.x = fmaf(c[i][j], old[i].x, v.x);
        v.y = fmaf(c[i][j], old[i].y, v.y);
      }
      residual_out[(token * 4 + j) * PAIRS_PER_TOKEN + pair] =
          __float22bfloat162_rn(v);
    }
  }
}
// Host dispatch fixes the source rank before launch. The peer loads and
// fixed-order reduction then compile without per-thread rank selection.
using InboxKernel = decltype(&Dsv4M8TpLlInboxKernel<false, 0>);
template <bool Attention, bool Published = false>
const InboxKernel kernels[2][RANKS] = {
    {Dsv4M8TpLlInboxKernel<false, 0, Attention, Published>,
     Dsv4M8TpLlInboxKernel<false, 1, Attention, Published>,
     Dsv4M8TpLlInboxKernel<false, 2, Attention, Published>,
     Dsv4M8TpLlInboxKernel<false, 3, Attention, Published>,
     Dsv4M8TpLlInboxKernel<false, 4, Attention, Published>,
     Dsv4M8TpLlInboxKernel<false, 5, Attention, Published>,
     Dsv4M8TpLlInboxKernel<false, 6, Attention, Published>,
     Dsv4M8TpLlInboxKernel<false, 7, Attention, Published>},
    {Dsv4M8TpLlInboxKernel<true, 0, Attention, Published>,
     Dsv4M8TpLlInboxKernel<true, 1, Attention, Published>,
     Dsv4M8TpLlInboxKernel<true, 2, Attention, Published>,
     Dsv4M8TpLlInboxKernel<true, 3, Attention, Published>,
     Dsv4M8TpLlInboxKernel<true, 4, Attention, Published>,
     Dsv4M8TpLlInboxKernel<true, 5, Attention, Published>,
     Dsv4M8TpLlInboxKernel<true, 6, Attention, Published>,
     Dsv4M8TpLlInboxKernel<true, 7, Attention, Published>},
};
template <bool Attention, bool Published, int... R>
constexpr auto SublayerKernels(std::integer_sequence<int, R...>) {
  return std::array<InboxKernel, sizeof...(R)>{
      Dsv4M8TpLlInboxKernel<true, R, Attention, Published, true>...};
}
template <bool Attention, bool Published = (Attention && kRows <= 6)>
constexpr auto sublayer_kernels =
    SublayerKernels<Attention, Published>(std::make_integer_sequence<int, RANKS>{});
} // namespace nexrt::dsv4_flash

template <bool Attention, bool Published = false>
int InboxLaunch(const void *partial, const void *inbox, uint64_t inbox_mc,
                void *counters, int rank, void *status, void *moe_status,
                void *output, const void *residual, const void *post,
                const void *comb, void *residual_out, void *stream,
                const void *route, const uint64_t *warm, int warm_count,
                const float *stage = nullptr) {
  using namespace nexrt::dsv4_flash;
  if (!partial || !inbox || !inbox_mc || !counters || !status || !moe_status ||
      !output || rank < 0 || rank >= RANKS || (Attention && route))
    return cudaErrorInvalidValue;
  // warm: warm_count (address, bytes) pairs, both multiples of 16.
  WarmRegions regions{};
  if (warm_count < 0 || warm_count > WARM_REGIONS || (warm_count && !warm))
    return cudaErrorInvalidValue;
  for (int r = 0; r < warm_count; ++r) {
    if (!warm[2 * r] || warm[2 * r] % 16 || warm[2 * r + 1] % 16 ||
        warm[2 * r + 1] > 0xfffffff0ull)
      return cudaErrorInvalidValue;
    regions.p[r] = reinterpret_cast<const uint8_t *>(warm[2 * r]);
    regions.n[r] = static_cast<uint32_t>(warm[2 * r + 1]);
  }
  if (residual_out && (!residual || !post || !comb || residual == residual_out))
    return cudaErrorInvalidValue;
  auto kernel = kernels<Attention, Published>[residual_out != nullptr][rank];
  int threads = THREADS;
  if (stage) {
    if constexpr (!Attention || kRows >= 8 || Published == (kRows <= 6))
      kernel = sublayer_kernels<Attention, Attention && Published>[rank];
    threads += 32;
  }
  NEXRT_LAUNCH_PDL((kernel), (CTAS), (threads), (0), (static_cast<cudaStream_t>(stream)), static_cast<const float2 *>(partial),
      static_cast<const uint64_t *>(inbox), inbox_mc,
      static_cast<uint32_t *>(counters), rank, static_cast<int *>(status),
      static_cast<int *>(moe_status), static_cast<__nv_bfloat162 *>(output),
      static_cast<const __nv_bfloat162 *>(residual),
      static_cast<const float *>(post), static_cast<const float *>(comb),
      static_cast<__nv_bfloat162 *>(residual_out),
      static_cast<const float *>(route), regions, stage);
  return cudaGetLastError();
}
template <bool Attention, bool Published = false> int InboxBlocksPerSm(int post) {
  using namespace nexrt::dsv4_flash;
  int minimum = 32;
  for (int rank = 0; rank < RANKS; ++rank) {
    int blocks = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, kernels<Attention, Published>[post != 0][rank], THREADS, 0) !=
        cudaSuccess)
      return 0;
    minimum = std::min(minimum, blocks);
    if constexpr (!Attention || Published == (kRows <= 6) ||
                  (Published && kRows >= 8)) {
      if (post) {
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks, sublayer_kernels<Attention, Attention && Published>[rank],
                THREADS + 32, 0) != cudaSuccess)
          return 0;
        minimum = std::min(minimum, blocks);
      }
    }
  }
  return minimum;
}
extern "C" {
#if NEXRT_ROWS >= 8
int Dsv4M8PublishedSublayerInboxLaunch(
    const void *partial, const void *inbox, uint64_t inbox_mc, void *counters,
    int rank, void *status, void *moe_status, void *output,
    const void *residual, void *post, void *comb, void *residual_out,
    const void *route, void *stream, const uint64_t *warm, int warm_count,
    const float *stage) {
  if (!stage || !residual_out || route)
    return cudaErrorInvalidValue;
  return InboxLaunch<true, true>(
      partial, inbox, inbox_mc, counters, rank, status, moe_status, output,
      residual, post, comb, residual_out, stream, nullptr, warm, warm_count,
      stage);
}
#endif
int Dsv4M8SublayerInboxLaunch(const void *partial, const void *inbox,
                             uint64_t inbox_mc, void *counters, int rank,
                             void *status, void *moe_status, void *output,
                             const void *residual, void *post, void *comb,
                             void *residual_out, const void *route, void *stream,
                             const uint64_t *warm, int warm_count,
                             const float *stage) {
  if (!stage || !residual_out)
    return cudaErrorInvalidValue;
  if (route)
    return InboxLaunch<false>(partial, inbox, inbox_mc, counters, rank, status,
        moe_status, output, residual, post, comb, residual_out, stream, route, warm,
        warm_count, stage);
  return InboxLaunch<true, (nexrt::dsv4_flash::kRows <= 6)>(partial, inbox, inbox_mc, counters, rank, status,
      moe_status, output, residual, post, comb, residual_out, stream, nullptr, warm,
      warm_count, stage);
}

int Dsv4M8TpLlInboxLaunch(const void *partial, const void *inbox,
                          uint64_t inbox_mc, void *counters, int rank,
                          void *status, void *moe_status, void *output,
                          const void *residual, const void *post,
                          const void *comb, void *residual_out, void *stream,
                          const void *warm, int warm_count) {
  return InboxLaunch<false>(partial, inbox, inbox_mc, counters, rank, status,
                            moe_status, output, residual, post, comb,
                            residual_out, stream, nullptr,
                            static_cast<const uint64_t *>(warm), warm_count);
}
// The MoE exchange with Dsv4MoeFinalize folded in (route: [8, 6] weights).
int Dsv4M8TpLlInboxFinalizeLaunch(const void *partial, const void *inbox,
                                  uint64_t inbox_mc, void *counters, int rank,
                                  void *status, void *moe_status, void *output,
                                  const void *residual, const void *post,
                                  const void *comb, void *residual_out,
                                  const void *route, void *stream,
                                  const void *warm, int warm_count) {
  if (!route)
    return cudaErrorInvalidValue;
  return InboxLaunch<false>(partial, inbox, inbox_mc, counters, rank, status,
                            moe_status, output, residual, post, comb,
                            residual_out, stream, route,
                            static_cast<const uint64_t *>(warm), warm_count);
}
int Dsv4M8AttentionTpLlInboxLaunch(const void *partial, const void *inbox,
                                   uint64_t inbox_mc, void *counters, int rank,
                                   void *status, void *moe_status, void *output,
                                   const void *residual, const void *post,
                                   const void *comb, void *residual_out,
                                   void *stream, const void *warm,
                                   int warm_count) {
  return InboxLaunch<true>(partial, inbox, inbox_mc, counters, rank, status,
                           moe_status, output, residual, post, comb,
                           residual_out, stream, nullptr,
                           static_cast<const uint64_t *>(warm), warm_count);
}
int Dsv4M8PublishedTpLlInboxLaunch(const void *partial, const void *inbox,
                                   uint64_t inbox_mc, void *counters, int rank,
                                   void *status, void *moe_status, void *output,
                                   const void *residual, const void *post,
                                   const void *comb, void *residual_out,
                                   void *stream, const void *warm,
                                   int warm_count) {
  return InboxLaunch<true, true>(partial, inbox, inbox_mc, counters, rank, status,
                           moe_status, output, residual, post, comb,
                           residual_out, stream, nullptr,
                           static_cast<const uint64_t *>(warm), warm_count);
}
int Dsv4M8PublishedTpLlInboxBlocksPerSm(int post) { return InboxBlocksPerSm<true,true>(post); }
int Dsv4M8TpLlInboxBlocksPerSm(int post) {
  return InboxBlocksPerSm<false>(post);
}
int Dsv4M8AttentionTpLlInboxBlocksPerSm(int post) {
  return InboxBlocksPerSm<true>(post);
}
int Dsv4M8TpLlInboxCtas() { return nexrt::dsv4_flash::CTAS; }
int Dsv4M8TpLlInboxThreads() { return nexrt::dsv4_flash::THREADS; }
}
