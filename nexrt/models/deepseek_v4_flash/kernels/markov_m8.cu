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

// DSpark M8: TP8 BF16 Markov projection, seven steps in one resident grid.
#include "attention_helpers.cuh"
#include "dspark_rng.cuh"
#include <climits>
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

using namespace nexrt::dsv4_flash;
constexpr int Grid = 132, Threads = 256, Shard = 16160, Vocab = 129280;
constexpr int SpinLimit = 1 << 24;

__device__ double2 better(double2 a, double2 b) {
  return b.x > a.x || (b.x == a.x && b.y < a.y) ? b : a;
}
__device__ double2 empty_best() { return make_double2(-CUDART_INF, INT_MAX); }
__device__ unsigned acquire(unsigned *p) {
  return cuda::atomic_ref<unsigned, cuda::thread_scope_device>(*p).load(
      cuda::memory_order_acquire);
}
__device__ void release(unsigned *p, unsigned v) {
  cuda::atomic_ref<unsigned, cuda::thread_scope_device>(*p).store(
      v, cuda::memory_order_release);
}
__device__ bool wait(unsigned *p, unsigned epoch, int *status) {
  for (int i = 0; i < SpinLimit; ++i) {
    if (acquire(p) == epoch)
      return true;
    __nanosleep(32);
  }
  atomicOr(status, 64);
  return false;
}
__device__ uint64_t packet_load(const uint64_t *p) {
  uint64_t v;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
               : "=l"(v)
               : "l"(p)
               : "memory");
  return v;
}
__device__ void packet_store(uint64_t address, unsigned bits, unsigned epoch) {
  uint64_t v = (uint64_t(epoch) << 32) | bits;
  asm volatile("multimem.st.relaxed.sys.global.u64 [%0], %1;" ::"l"(address),
               "l"(v)
               : "memory");
  asm volatile("fence.proxy.alias;" ::: "memory");
}
__device__ unsigned packet_wait(const uint64_t *p, unsigned epoch,
                                int *status) {
  for (int i = 0; i < SpinLimit; ++i) {
    uint64_t v = packet_load(p);
    if (unsigned(v >> 32) == epoch)
      return unsigned(v);
    __nanosleep(32);
  }
  atomicOr(status, 128);
  return 0;
}
__device__ __forceinline__ double2 exchange(double2 v, int rank, int group,
                                            unsigned epoch,
                                            const uint64_t *inbox,
                                            uint64_t multicast, int *status) {
  const int lane = threadIdx.x % 32, slot = (epoch & 1) * 24;
  v.x = __shfl_sync(0xffffffff, v.x, 0);
  v.y = __shfl_sync(0xffffffff, v.y, 0);
  const auto bits = __double_as_longlong(v.x);
  if (lane < 3) {
    unsigned word = lane == 0   ? unsigned(bits)
                    : lane == 1 ? unsigned(bits >> 32)
                                : unsigned(v.y);
    packet_store(multicast + (slot + rank * 3 + lane) * 8, word, epoch);
  }
  __syncwarp();
  unsigned word = 0;
  if (lane < group * 3) {
    const int peer = rank / group * group + lane / 3, component = lane % 3;
    word = peer == rank ? (component == 0   ? unsigned(bits)
                           : component == 1 ? unsigned(bits >> 32)
                                            : unsigned(v.y))
                        : packet_wait(inbox + slot + peer * 3 + component,
                                      epoch, status);
  }
  const int src = lane % group * 3;
  uint64_t lo = __shfl_sync(0xffffffff, word, src);
  uint64_t hi = __shfl_sync(0xffffffff, word, src + 1);
  unsigned id = __shfl_sync(0xffffffff, word, src + 2);
  v = lane < group ? make_double2(__longlong_as_double(lo | (hi << 32)), id)
                   : empty_best();
  for (int d = 16; d; d /= 2)
    v = better(v, make_double2(__shfl_xor_sync(0xffffffff, v.x, d),
                               __shfl_xor_sync(0xffffffff, v.y, d)));
  return v;
}

#if NEXRT_ROWS == 8
struct Top2 {
  float s1;
  int id1;
  float s2;
  int id2;
};
__device__ __forceinline__ Top2 empty_top2() {
  return {-CUDART_INF_F, INT_MAX, -CUDART_INF_F, INT_MAX};
}
__device__ __forceinline__ bool better_f(float sb, int idb, float sa, int ida) {
  return sb > sa || (sb == sa && idb < ida);
}
__device__ __forceinline__ Top2 push_top2(Top2 a, float s, int id) {
  if (id == a.id1)
    return a;
  if (better_f(s, id, a.s1, a.id1)) {
    a.s2 = a.s1;
    a.id2 = a.id1;
    a.s1 = s;
    a.id1 = id;
  } else if (id != a.id2 && better_f(s, id, a.s2, a.id2)) {
    a.s2 = s;
    a.id2 = id;
  }
  return a;
}
__device__ __forceinline__ Top2 merge_top2(Top2 a, Top2 b) {
  a = push_top2(a, b.s1, b.id1);
  a = push_top2(a, b.s2, b.id2);
  return a;
}
__device__ __forceinline__ Top2 warp_reduce_top2(Top2 v) {
#pragma unroll
  for (int d = 16; d; d /= 2) {
    Top2 other{
        __shfl_xor_sync(0xffffffff, v.s1, d),
        __shfl_xor_sync(0xffffffff, v.id1, d),
        __shfl_xor_sync(0xffffffff, v.s2, d),
        __shfl_xor_sync(0xffffffff, v.id2, d),
    };
    v = merge_top2(v, other);
  }
  return v;
}
__device__ __forceinline__ Top2 exchange_top2(Top2 v, int rank, unsigned ep,
                                              const uint64_t *inbox,
                                              uint64_t multicast, int *status) {
  const int lane = threadIdx.x % 32, slot = (ep & 1) * 32;
  v.s1 = __shfl_sync(0xffffffff, v.s1, 0);
  v.id1 = __shfl_sync(0xffffffff, v.id1, 0);
  v.s2 = __shfl_sync(0xffffffff, v.s2, 0);
  v.id2 = __shfl_sync(0xffffffff, v.id2, 0);
  if (lane < 4) {
    unsigned word = lane == 0   ? __float_as_uint(v.s1)
                    : lane == 1 ? unsigned(v.id1)
                    : lane == 2 ? __float_as_uint(v.s2)
                                : unsigned(v.id2);
    packet_store(multicast + (slot + rank * 4 + lane) * 8, word, ep);
  }
  __syncwarp();
  const int peer = lane / 4, comp = lane % 4;
  const unsigned local_word = comp == 0   ? __float_as_uint(v.s1)
                              : comp == 1 ? unsigned(v.id1)
                              : comp == 2 ? __float_as_uint(v.s2)
                                          : unsigned(v.id2);
  const unsigned word =
      peer == rank ? local_word
                   : packet_wait(inbox + slot + peer * 4 + comp, ep, status);
  const int src = (lane & 7) * 4;
  const float ps1 = __uint_as_float(__shfl_sync(0xffffffff, word, src + 0));
  const int pid1 = int(__shfl_sync(0xffffffff, word, src + 1));
  const float ps2 = __uint_as_float(__shfl_sync(0xffffffff, word, src + 2));
  const int pid2 = int(__shfl_sync(0xffffffff, word, src + 3));
  Top2 cur = lane < 8 ? Top2{ps1, pid1, ps2, pid2} : empty_top2();
#pragma unroll
  for (int d = 4; d; d /= 2) {
    Top2 other{
        __shfl_xor_sync(0xffffffff, cur.s1, d),
        __shfl_xor_sync(0xffffffff, cur.id1, d),
        __shfl_xor_sync(0xffffffff, cur.s2, d),
        __shfl_xor_sync(0xffffffff, cur.id2, d),
    };
    cur = merge_top2(cur, other);
  }
  return cur;
}
#endif

__device__ __forceinline__ uint4 mma_weights(const BF *w, int first, int k,
                                             int width) {
  const int lane = threadIdx.x % 32, row = first + lane / 4,
            col = k * 16 + (lane % 4) * 2;
  return make_uint4(
      row < width ? *reinterpret_cast<const unsigned *>(w + row * 256 + col)
                  : 0,
      row + 8 < width
          ? *reinterpret_cast<const unsigned *>(w + (row + 8) * 256 + col)
          : 0,
      row < width ? *reinterpret_cast<const unsigned *>(w + row * 256 + col + 8)
                  : 0,
      row + 8 < width
          ? *reinterpret_cast<const unsigned *>(w + (row + 8) * 256 + col + 8)
          : 0);
}
template <bool Sampling>
__device__ __forceinline__ double2 mma_candidate(float dot, int local, int step,
                                                 int rank, const float *base,
                                                 float *corrected, int *status,
                                                 const float *params,
                                                 const int64_t *seed,
                                                 const int64_t *control) {
  if (local >= Shard)
    return empty_best();
  const int global = rank * Shard + local;
  const float original = Round(base[step * Shard + local]);
  const float value = original + Round(dot);
  corrected[step * Shard + local] = value;
  if (!isfinite(value))
    atomicOr(status, 2);
  double score = value;
  if constexpr (Sampling)
    score += double(int(params[2]) == 1 ? 0.f : params[4]) * DsparkNoise(*seed, 0x2d2a9c317e44b1f3ull,
                                             global, step, control[7]);
  return make_double2(score, global);
}
template <bool Sampling>
__global__ __launch_bounds__(Threads, 1) void MarkovPersistent(
    const BF *w1, const BF *w2, const float *base, int64_t *ids,
    float *corrected, double2 *partial, unsigned *flags, unsigned *ready,
    unsigned *epochs, const uint64_t *inbox, uint64_t multicast, int *failure,
    int *status, int rank, const float *params, const int64_t *seed,
    const int64_t *control) {
  // 132 resident CTAs. Interleave vocab tiles across SMs: each CTA owns
  // seven or eight complete 16-token tiles, not a set of idle tail CTAs.
  extern __shared__ uint4 shared_weights[];
  __shared__ double2 warp_best[kBatchSize][8];
  __shared__ unsigned epoch;
  __shared__ int next_token[kBatchSize];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int first = (warp * Grid + blockIdx.x) * 16;
  if (t == 0) {
    epoch = ++epochs[blockIdx.x];
#pragma unroll
    for (int request = 0; request < kBatchSize; ++request)
      next_token[request] = int(ids[request * kRows]);
  }
  // One W2 load for both chains. Each request occupies one valid MMA column.
  for (int k = 0; k < 16; ++k)
    shared_weights[k * Threads + t] = mma_weights(w2, first, k, Shard);
  __syncthreads();
  for (int step = 0; step < kDraftRows; ++step) {
    // Token identity is invariant across the sixteen K16 microdots. Keep its
    // shared load, validity check and error publication outside that loop.
    const int request_column = kBatchSize == 1 ? 0 : (lane / 4) % kBatchSize;
    const int previous = next_token[request_column];
    const bool valid = previous >= 0 && previous < Vocab;
    if (!valid && t < 4 * kBatchSize && lane % 4 == 0)
      atomicOr(status, 32);
    float acc[4] = {};
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const uint4 a = shared_weights[k * Threads + t];
      unsigned b0 = 0, b1 = 0;
      if (lane < 4 * kBatchSize && valid) {
        const BF *e = w1 + previous * 256 + k * 16 + (lane % 4) * 2;
        b0 = *reinterpret_cast<const unsigned *>(e);
        b1 = *reinterpret_cast<const unsigned *>(e + 8);
      }
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                   : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    }
    double2 best[kBatchSize];
#pragma unroll
    for (int request = 0; request < kBatchSize; ++request) {
      best[request] = empty_best();
      if (lane % 4 == request / 2) {
        const float *request_params = params ? params + request * 5 : nullptr;
        const int64_t *request_seed = seed ? seed + request : nullptr;
        const int64_t *request_control = control ? control + request * 16 : nullptr;
        const float *request_base = base + request * kRows * Shard;
        float *request_corrected = corrected + request * kDraftRows * Shard;
        best[request] = better(best[request], mma_candidate<Sampling>(
            acc[request % 2], first + lane / 4, step, rank, request_base,
            request_corrected, status, request_params, request_seed, request_control));
        best[request] = better(best[request], mma_candidate<Sampling>(
            acc[request % 2 + 2], first + lane / 4 + 8, step, rank, request_base,
            request_corrected, status, request_params, request_seed, request_control));
      }
      for (int d = 16; d; d /= 2)
        best[request] = better(best[request], make_double2(
            __shfl_xor_sync(0xffffffff, best[request].x, d),
            __shfl_xor_sync(0xffffffff, best[request].y, d)));
      if (lane == 0) warp_best[request][warp] = best[request];
    }
    __syncthreads();
    if (t == 0) {
#pragma unroll
      for (int request = 0; request < kBatchSize; ++request) {
        for (int i = 1; i < 8; ++i)
          best[request] = better(best[request], warp_best[request][i]);
        partial[(request * kDraftRows + step) * Grid + blockIdx.x] = best[request];
      }
      release(flags + step * Grid + blockIdx.x, epoch);
    }
    __syncthreads();
    if (blockIdx.x == 0) {
      const bool valid = t < Grid && wait(flags + step * Grid + t, epoch, failure);
#pragma unroll
      for (int request = 0; request < kBatchSize; ++request) {
        best[request] = valid ? partial[(request * kDraftRows + step) * Grid + t]
                              : empty_best();
        for (int d = 16; d; d /= 2)
          best[request] = better(best[request], make_double2(
              __shfl_xor_sync(0xffffffff, best[request].x, d),
              __shfl_xor_sync(0xffffffff, best[request].y, d)));
        if (lane == 0) warp_best[request][warp] = best[request];
      }
      __syncthreads();
      if (warp == 0) {
#pragma unroll
        for (int request = 0; request < kBatchSize; ++request) {
          if (lane == 0)
            for (int i = 1; i < 8; ++i)
              best[request] = better(best[request], warp_best[request][i]);
          best[request] = exchange(best[request], rank, 8,
              epoch * kDraftRows + step + 1, inbox + request * 48,
              multicast + request * 48 * 8, failure);
          if (lane == 0) ids[request * kRows + step + 1] = int(best[request].y);
        }
        if (lane == 0) release(ready + step, epoch);
      }
    }
    if (t == 0) {
      const bool valid = wait(ready + step, epoch, failure);
#pragma unroll
      for (int request = 0; request < kBatchSize; ++request)
        next_token[request] = valid ? int(ids[request * kRows + step + 1]) : 0;
    }
    __syncthreads();
  }
}

constexpr int DynamicSmem = 128 * 1024;
// Reserve enough shared memory for exactly one CTA/SM, and use cooperative
// launch for atomic admission of the complete grid. Only 64 KiB holds weights.
extern "C" int Dsv4MarkovInfo(int sampling, int *data) {
  auto kernel = sampling ? MarkovPersistent<true> : MarkovPersistent<false>;
  auto rc = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DynamicSmem);
  if (rc != cudaSuccess)
    return rc;
  cudaFuncAttributes a;
  rc = cudaFuncGetAttributes(&a, kernel);
  if (rc != cudaSuccess)
    return rc;
  int blocks = 0, device = 0, cooperative = 0;
  rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, Threads,
                                                     DynamicSmem);
  if (rc != cudaSuccess)
    return rc;
  cudaGetDevice(&device);
  cudaDeviceProp prop;
  rc = cudaGetDeviceProperties(&prop, device);
  if (rc != cudaSuccess)
    return rc;
  rc = cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch,
                              device);
  if (rc != cudaSuccess)
    return rc;
  data[0] = a.numRegs;
  data[1] = a.localSizeBytes;
  data[2] = DynamicSmem + a.sharedSizeBytes;
  data[3] = blocks;
  data[4] = prop.multiProcessorCount;
  data[5] = cooperative;
  data[6] = prop.major * 10 + prop.minor;
  return cudaSuccess;
}
extern "C" int Dsv4MarkovLaunch(const BF *w1, const BF *w2, const float *base,
                                int64_t *ids, float *corrected,
                                double2 *partial, unsigned *flags,
                                unsigned *ready, unsigned *epochs,
                                const uint64_t *inbox, uint64_t multicast,
                                int *failure, int *status, int rank,
                                const float *params, const int64_t *seed,
                                const int64_t *control, cudaStream_t stream) {
  if (rank < 0 || rank >= 8 || (params && (!seed || !control)))
    return cudaErrorInvalidValue;
  auto kernel = params ? MarkovPersistent<true> : MarkovPersistent<false>;
  void *args[] = {&w1,     &w2,    &base,   &ids,   &corrected, &partial,
                  &flags,  &ready, &epochs, &inbox, &multicast, &failure,
                  &status, &rank,  &params, &seed,  &control};
  return cudaLaunchCooperativeKernel((const void *)kernel, dim3(Grid),
                                     dim3(Threads), args, DynamicSmem, stream);
}

#if NEXRT_ROWS == 8
__device__ __forceinline__ Top2 mma_candidate_f(Top2 cur, float dot, int local,
                                                int base_row, int rank,
                                                const float *base,
                                                int *status) {
  if (local >= Shard)
    return cur;
  const int global = rank * Shard + local;
  const float value = Round(base[base_row * Shard + local]) + Round(dot);
  if (!isfinite(value))
    atomicOr(status, 2);
  return push_top2(cur, value, global);
}

__global__ __launch_bounds__(Threads, 1) void MarkovTreePersistent(
    const BF *w1, const BF *w2, const float *base, int64_t *ids,
    double2 *partial, unsigned *flags, unsigned *ready, unsigned *epochs,
    const uint64_t *inbox, uint64_t multicast, int *failure, int *status,
    int rank, const BF *features, const float *conf_weight,
    const int64_t *control, int *tree_meta, int tree_mode,
    float linear_thresh) {
  extern __shared__ uint4 shared_weights[];
  __shared__ Top2 warp_top[kBatchSize][8];
  __shared__ float step_conf_s[kBatchSize][5];
  __shared__ int saved_id2_s[kBatchSize][5];
  __shared__ float saved_margin_s[kBatchSize][5];
  __shared__ int b6_s[kBatchSize];
  __shared__ int p7_s[kBatchSize];
  __shared__ int max_steps_s;
  __shared__ unsigned epoch;
  __shared__ int next_token[kBatchSize];
  __shared__ int base_row_s[kBatchSize];

  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int first = (warp * Grid + blockIdx.x) * 16;
  auto *partial_top2 = reinterpret_cast<Top2 *>(partial);

  if (t == 0) {
    epoch = ++epochs[blockIdx.x];
    max_steps_s = 6;
#pragma unroll
    for (int request = 0; request < kBatchSize; ++request) {
      next_token[request] = int(ids[request * kRows]);
      base_row_s[request] = 0;
      b6_s[request] = 0;
      p7_s[request] = 6;
    }
  }
  for (int k = 0; k < 16; ++k)
    shared_weights[k * Threads + t] = mma_weights(w2, first, k, Shard);
  __syncthreads();

  for (int step = 0; step < 7; ++step) {
    if (step >= max_steps_s)
      break;
    const int request_column = kBatchSize == 1 ? 0 : (lane / 4) % kBatchSize;
    const int previous = next_token[request_column];
    const bool valid_prev = previous >= 0 && previous < Vocab;
    if (!valid_prev && t < 4 * kBatchSize && lane % 4 == 0)
      atomicOr(status, 32);
    float acc[4] = {};
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const uint4 a = shared_weights[k * Threads + t];
      unsigned b0 = 0, b1 = 0;
      if (lane < 4 * kBatchSize && valid_prev) {
        const BF *e = w1 + previous * 256 + k * 16 + (lane % 4) * 2;
        b0 = *reinterpret_cast<const unsigned *>(e);
        b1 = *reinterpret_cast<const unsigned *>(e + 8);
      }
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                   "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                   : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    }
    Top2 top[kBatchSize];
#pragma unroll
    for (int request = 0; request < kBatchSize; ++request) {
      top[request] = empty_top2();
      if (lane % 4 == request / 2) {
        const float *request_base = base + request * kRows * Shard;
        const int brow = step < 5 ? step : base_row_s[request];
        top[request] = mma_candidate_f(top[request], acc[request % 2],
                                       first + lane / 4, brow, rank,
                                       request_base, status);
        top[request] = mma_candidate_f(top[request], acc[request % 2 + 2],
                                       first + lane / 4 + 8, brow, rank,
                                       request_base, status);
      }
      top[request] = warp_reduce_top2(top[request]);
      if (lane == 0)
        warp_top[request][warp] = top[request];
    }
    __syncthreads();
    if (t == 0) {
#pragma unroll
      for (int request = 0; request < kBatchSize; ++request) {
        for (int i = 1; i < 8; ++i)
          top[request] = merge_top2(top[request], warp_top[request][i]);
        partial_top2[(request * kDraftRows + step) * Grid + blockIdx.x] =
            top[request];
      }
      release(flags + step * Grid + blockIdx.x, epoch);
    }
    __syncthreads();

    if (blockIdx.x == 0) {
      if (step < 5) {
#pragma unroll
        for (int request = 0; request < kBatchSize; ++request) {
          const BF *feat = features + (request * kRows + step) * 4096;
          const int prev_id = next_token[request];
          const BF *emb =
              w1 + (prev_id >= 0 && prev_id < Vocab ? prev_id : 0) * 256;
          float csum = 0.f;
          for (int k = t; k < 4352; k += 256) {
            const float x = k < 4096 ? __bfloat162float(feat[k])
                                     : __bfloat162float(emb[k - 4096]);
            csum = fmaf(x, conf_weight[k], csum);
          }
          csum = BlockSum<256>(csum);
          if (t == 0)
            step_conf_s[request][step] = 1.f / (1.f + expf(-csum));
        }
      }
      const bool valid = t < Grid && wait(flags + step * Grid + t, epoch, failure);
#pragma unroll
      for (int request = 0; request < kBatchSize; ++request) {
        top[request] =
            valid ? partial_top2[(request * kDraftRows + step) * Grid + t]
                  : empty_top2();
        top[request] = warp_reduce_top2(top[request]);
        if (lane == 0)
          warp_top[request][warp] = top[request];
      }
      __syncthreads();
      if (warp == 0) {
        unsigned comm_ep = 0;
        if (lane == 0)
          comm_ep = ++epochs[Grid];
        comm_ep = __shfl_sync(0xffffffff, comm_ep, 0);
#pragma unroll
        for (int request = 0; request < kBatchSize; ++request) {
          if (lane == 0)
            for (int i = 1; i < 8; ++i)
              top[request] = merge_top2(top[request], warp_top[request][i]);
          top[request] = exchange_top2(
              top[request], rank, comm_ep,
              inbox + request * 64, multicast + request * 64 * 8, failure);
          if (lane == 0) {
            if (step < 5) {
              ids[request * kRows + step + 1] = top[request].id1;
              saved_id2_s[request][step] = top[request].id2;
              saved_margin_s[request][step] = top[request].s1 - top[request].s2;
            } else if (step == 5) {
              if (b6_s[request] < 0)
                ids[request * kRows + 6] = top[request].id1;
              else if (p7_s[request] == 6)
                ids[request * kRows + 7] = top[request].id1;
            } else if (step == 6) {
              if (b6_s[request] < 0)
                ids[request * kRows + 7] = top[request].id1;
            }
          }
        }
        if (lane == 0 && step == 4) {
#pragma unroll
          for (int request = 0; request < kBatchSize; ++request) {
            const int start = int(control[request * 16 + 0]);
            float reach = 1.f;
            int best_b = 0, second_b = -1;
            float best_u = -1.f, second_u = -1.f;
            for (int s = 0; s < 5; ++s) {
              const float c = step_conf_s[request][s];
              const float r2 =
                  1.f / (1.f + expf(fminf(saved_margin_s[request][s], 40.f)));
              float u = reach * (1.f - c) * r2;
              const int p1 = (start + s + 1) & 127, p2 = (start + s + 2) & 127;
              const int id2 = saved_id2_s[request][s];
              if (p1 == 127 || p2 == 127 || id2 < 0 || id2 >= Vocab)
                u = -1.f;
              if (u > best_u) {
                second_u = best_u;
                second_b = best_b;
                best_u = u;
                best_b = s;
              } else if (u > second_u) {
                second_u = u;
                second_b = s;
              }
              reach *= c;
            }
            int b6 = best_b, p7 = 6, j_br = -1;
            if (tree_mode == 3 && reach >= linear_thresh) {
              // High-confidence burst: extend primary chain linearly to M=8.
              b6 = -1;
              p7 = 6;
            } else if (tree_mode >= 2 && second_b >= 0 &&
                       ((start + best_b + 1) & 3) != 3 &&
                       ((start + second_b + 1) & 3) != 3 &&
                       second_u > 0.65f * best_u) {
              // Dual primary top-2 branches (6 + 1 + 1) in 5 steps.
              b6 = best_b;
              p7 = second_b;
              ids[request * kRows + 6] = saved_id2_s[request][best_b];
              ids[request * kRows + 7] = saved_id2_s[request][second_b];
            } else {
              // Default 6 + 2 depth-2 branch at best_b.
              b6 = best_b;
              p7 = 6;
              ids[request * kRows + 6] = saved_id2_s[request][best_b];
              const int pos6 = start + best_b + 1, pos7 = start + best_b + 2;
              if ((pos6 & 3) == 3)
                j_br = pos6 / 4;
              else if ((pos7 & 3) == 3)
                j_br = pos7 / 4;
            }
            tree_meta[request * 4 + 0] = b6;
            tree_meta[request * 4 + 1] = p7;
            tree_meta[request * 4 + 2] = 0;
            tree_meta[request * 4 + 3] = j_br;
          }
        }
        if (lane == 0)
          release(ready + step, epoch);
      }
    }
    if (t == 0) {
      const bool valid = wait(ready + step, epoch, failure);
      if (step < 4) {
#pragma unroll
        for (int request = 0; request < kBatchSize; ++request)
          next_token[request] = valid ? int(ids[request * kRows + step + 1]) : 0;
      } else if (step == 4) {
        int needed = 5;
#pragma unroll
        for (int request = 0; request < kBatchSize; ++request) {
          const int b6 = valid ? tree_meta[request * 4 + 0] : 0;
          const int p7 = valid ? tree_meta[request * 4 + 1] : 6;
          b6_s[request] = b6;
          p7_s[request] = p7;
          if (b6 < 0) {
            needed = 7;
            next_token[request] = valid ? int(ids[request * kRows + 5]) : 0;
            base_row_s[request] = 5;
          } else if (p7 == 6) {
            if (needed < 6)
              needed = 6;
            next_token[request] = valid ? int(ids[request * kRows + 6]) : 0;
            base_row_s[request] = b6 + 1;
          } else {
            next_token[request] = valid ? int(ids[request * kRows + 0]) : 0;
            base_row_s[request] = 0;
          }
        }
        max_steps_s = needed;
      } else if (step == 5 && max_steps_s > 6) {
#pragma unroll
        for (int request = 0; request < kBatchSize; ++request) {
          if (b6_s[request] < 0) {
            next_token[request] = valid ? int(ids[request * kRows + 6]) : 0;
            base_row_s[request] = 6;
          }
        }
      }
    }
    __syncthreads();
  }
}

extern "C" int Dsv4MarkovTreeInfo(int *data) {
  auto kernel = MarkovTreePersistent;
  auto rc = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DynamicSmem);
  if (rc != cudaSuccess)
    return rc;
  cudaFuncAttributes a;
  rc = cudaFuncGetAttributes(&a, kernel);
  if (rc != cudaSuccess)
    return rc;
  int blocks = 0, device = 0, cooperative = 0;
  rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, Threads,
                                                     DynamicSmem);
  if (rc != cudaSuccess)
    return rc;
  cudaGetDevice(&device);
  cudaDeviceProp prop;
  rc = cudaGetDeviceProperties(&prop, device);
  if (rc != cudaSuccess)
    return rc;
  rc = cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch,
                              device);
  if (rc != cudaSuccess)
    return rc;
  data[0] = a.numRegs;
  data[1] = a.localSizeBytes;
  data[2] = DynamicSmem + a.sharedSizeBytes;
  data[3] = blocks;
  data[4] = prop.multiProcessorCount;
  data[5] = cooperative;
  data[6] = prop.major * 10 + prop.minor;
  return cudaSuccess;
}

extern "C" int Dsv4MarkovTreeLaunch(
    const BF *w1, const BF *w2, const float *base, int64_t *ids,
    double2 *partial, unsigned *flags, unsigned *ready, unsigned *epochs,
    const uint64_t *inbox, uint64_t multicast, int *failure, int *status,
    int rank, const BF *features, const float *conf_weight,
    const int64_t *control, int *tree_meta, int tree_mode, float linear_thresh,
    cudaStream_t stream) {
  if (rank < 0 || rank >= 8 || !features || !conf_weight || !control ||
      !tree_meta || tree_mode < 1 || tree_mode > 3)
    return cudaErrorInvalidValue;
  void *args[] = {&w1,        &w2,        &base,          &ids,
                  &partial,   &flags,     &ready,         &epochs,
                  &inbox,     &multicast, &failure,       &status,
                  &rank,      &features,  &conf_weight,   &control,
                  &tree_meta, &tree_mode, &linear_thresh};
  return cudaLaunchCooperativeKernel((const void *)MarkovTreePersistent,
                                     dim3(Grid), dim3(Threads), args,
                                     DynamicSmem, stream);
}
#endif
