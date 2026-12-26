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
// SGLang tiny_gemm M7/M8 BF16 numerical contract on H200: 8-CTA clusters,
// 4 warps/CTA, two K64 chunks/warp. Each chunk restarts the MMA accumulator;
// fold chunks, warps, then cluster ranks in that order (all FP32).
// Adapted from SGLang 3fa242f27c5e6caca28ccd2538f2043eec654740, Apache-2.0,
// python/sglang/kernels/jit/csrc/gemm/tiny_gemm/mma.cuh.
template<bool Aligned>
__device__ __forceinline__ uint4 RouterLoad8(const __nv_bfloat16 *p) {
  if (Aligned || reinterpret_cast<uintptr_t>(p) % 16 == 0)
    return *reinterpret_cast<const uint4 *>(p);
  uint4 value;
  auto *dst = reinterpret_cast<__nv_bfloat16 *>(&value);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    dst[i] = p[i];
  return value;
}

// All eight CTAs publish the local barrier before a peer can push a packet.
template<int Bytes>
__device__ __forceinline__ void RouterReceive(unsigned bar) {
  if (threadIdx.x == 0)
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; "
                 "fence.mbarrier_init.release.cluster; "
                 "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "n"(Bytes) : "memory");
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

__device__ __forceinline__ void RouterPush(float *inbox, unsigned bar,
                                           unsigned peer, uint4 packet) {
  const unsigned local = __cvta_generic_to_shared(inbox);
  unsigned dest, remote_bar;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dest) : "r"(local), "r"(peer));
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote_bar) : "r"(bar), "r"(peer));
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
               "[%0], {%1,%2,%3,%4}, [%5];"
               :: "r"(dest), "r"(packet.x), "r"(packet.y), "r"(packet.z),
                  "r"(packet.w), "r"(remote_bar) : "memory");
}

__device__ __forceinline__ void RouterWait(unsigned bar) {
  asm volatile("{ .reg .pred p; WAIT_ROUTER: "
               "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; "
               "@!p bra.uni WAIT_ROUTER; }" :: "r"(bar) : "memory");
}

// SGLang switches its BF16 router at 17 live tokens. On SM90 its cuBLAS
// 64x8 tactic splits K4096 into 22, 22 and 20 K64 tiles, then adds the three
// FP32 partials in order. Preserve this boundary even when owners finish.
template<bool Aligned>
__device__ __forceinline__ void WideRouter(const __nv_bfloat16 *x,
    const __nv_bfloat16 *weight, float *out) {
  const int t = threadIdx.x, warp = t / 32, lane = t % 32;
  const int rank = blockIdx.x % 8, tile = blockIdx.x / 8;
  const int split = rank % 3, col = tile * 16 + lane / 4;
  __shared__ __align__(16) float inbox[3][3][16];
  __shared__ unsigned long long received;
  const unsigned bar = __cvta_generic_to_shared(&received);
  RouterReceive<sizeof(inbox)>(bar);
  float v[4] = {};
  const int token_tile = warp == 0 ? rank / 3 : 2;
  // Nine (8-token tile, K split) jobs per cluster. Rank 2's second warp
  // computes the ninth job alongside its first, sharing the same weights.
  if (warp == 0 || (rank == 2 && warp == 1)) {
    const int row = token_tile * 8 + lane / 4;
    const int begin = split * 1408, end = min(begin + 1408, 4096);
    const int offset = 2 * (lane % 4);
    for (int k64 = begin; k64 < end; k64 += 64) {
#pragma unroll
      for (int step = 0; step < 4; ++step) {
        const int k = k64 + 16 * step + offset;
        auto pair = [](const __nv_bfloat16 *p) {
          if (Aligned || reinterpret_cast<uintptr_t>(p) % 4 == 0)
            return *reinterpret_cast<const uint32_t *>(p);
          return unsigned(__bfloat16_as_ushort(p[0])) | (unsigned(__bfloat16_as_ushort(p[1])) << 16);
        };
        const auto *w = weight + col * 4096 + k;
        const auto *a = x + row * 4096 + k;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                     : "r"(pair(w)), "r"(pair(w + 8 * 4096)), "r"(pair(w + 8)),
                       "r"(pair(w + 8 * 4096 + 8)), "r"(pair(a)), "r"(pair(a + 8)));
      }
    }
  }
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (warp == 0 || (rank == 2 && warp == 1)) {
    RouterPush(&inbox[token_tile][split][4 * (lane % 4)], bar, lane / 4,
               make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]),
                          __float_as_uint(v[2]), __float_as_uint(v[3])));
  }
  if (t < 3 * 16) {
    RouterWait(bar);
    const int rg = t / 16, item = t % 16, o = rank * 16 + item;
    const float sum = __fadd_rn(__fadd_rn(inbox[rg][0][item], inbox[rg][1][item]),
                                inbox[rg][2][item]);
    const int l = o / 4, j = o % 4;
    out[(rg * 8 + 2 * (l % 4) + j % 2) * 256 + tile * 16 + l / 4 + 8 * (j / 2)] = sum;
  }
}
template<bool Aligned>
__global__ __launch_bounds__(128, 2)
    __cluster_dims__(8, 1,
                     1) void Dsv4M8RouterKernel(const __nv_bfloat16 *x,
                                                const __nv_bfloat16 *weight,
                                                float *out, int *status,
                                                const int64_t *control = nullptr,
                                                int live_per_request = 6) {
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int rank = blockIdx.x % 8, tile = blockIdx.x / 8;
  const int g = lane / 4, sub = lane % 4;
  const int begin = (rank * 4 + warp) * 128;
  constexpr int RowTiles = kTileRows / 8;
  __shared__ __align__(16) float inbox[RowTiles][8][16];
  __shared__ unsigned long long received;
  const unsigned bar = __cvta_generic_to_shared(&received);
  if constexpr (kRows <= 16)
    RouterReceive<sizeof(inbox)>(bar);
  uint4 wr_pre[2][2][2];
  if constexpr (kRows <= 16) {
#pragma unroll
    for (int chunk = 0; chunk < 2; ++chunk)
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const int k = begin + chunk * 64 + sub * 8 + v * 32;
#pragma unroll
        for (int h = 0; h < 2; ++h)
          wr_pre[chunk][h][v] = RouterLoad8<Aligned>(weight + (tile * 16 + g + h * 8) * 4096 + k);
      }
  }
  // Publish the acquired mHC output before the front quantizes x.
  asm volatile("griddepcontrol.wait;" : "+l"(x) :: "memory");
  asm volatile("fence.release.gpu;" ::: "memory");
  NEXRT_PDL_TRIGGER();
  if (blockIdx.x == 0 && threadIdx.x == 0 && status)
    *status = 0;
  if constexpr (kRows == 18 || kRows == 24) {
    int live = 0;
#pragma unroll
    for (int r = 0; r < kRows / 6; ++r)
      live += !control || !control[r * 16 + 4] ? live_per_request : 0;
    if (live > 16) {
      WideRouter<Aligned>(x, weight, out);
      return;
    }
    RouterReceive<sizeof(inbox)>(bar);
  }
  float acc[RowTiles][4] = {};
#pragma unroll
  for (int chunk = 0; chunk < 2; ++chunk) {
    uint4 wr[2][2], xr[RowTiles][2];
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const int k = begin + chunk * 64 + sub * 8 + v * 32;
      #pragma unroll
      for (int rg = 0; rg < RowTiles; ++rg)
        xr[rg][v] = RouterLoad8<Aligned>(x + (rg * 8 + g) * 4096 + k);
#pragma unroll
      for (int h = 0; h < 2; ++h)
        wr[h][v] = (kRows <= 16) ? wr_pre[chunk][h][v]
                                : RouterLoad8<Aligned>(weight + (tile * 16 + g + h * 8) * 4096 + k);
    }
    float part[RowTiles][4] = {};
    const auto *a0 = reinterpret_cast<const unsigned *>(wr[0]);
    const auto *a1 = reinterpret_cast<const unsigned *>(wr[1]);
#pragma unroll
    for (int step = 0; step < 4; ++step) {
#pragma unroll
      for (int rg = 0; rg < RowTiles; ++rg) {
        const auto *b = reinterpret_cast<const unsigned *>(xr[rg]);
        auto &v = part[rg];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
                     : "r"(a0[2*step]), "r"(a1[2*step]), "r"(a0[2*step+1]),
                       "r"(a1[2*step+1]), "r"(b[2*step]), "r"(b[2*step+1]));
      }
    }
#pragma unroll
    for (int rg = 0; rg < RowTiles; ++rg)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        acc[rg][i] = chunk == 0 ? part[rg][i] : acc[rg][i] + part[rg][i];
  }
  __shared__ float parts[RowTiles][4][128];
  __shared__ __align__(16) float cta[RowTiles][128];
#pragma unroll
  for (int rg = 0; rg < RowTiles; ++rg)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      parts[rg][warp][lane*4+i] = acc[rg][i];
  __syncthreads();
#pragma unroll
  for (int rg = 0; rg < RowTiles; ++rg) {
    float sum = parts[rg][0][t];
#pragma unroll
    for (int w = 1; w < 4; ++w) sum += parts[rg][w][t];
    cta[rg][t] = sum;
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (t < 32 * RowTiles) {
    const unsigned peer = RowTiles == 1 ? t / 4 : lane / 4;
    const unsigned packet = t % 4;
    const uint4 value = reinterpret_cast<const uint4 *>(cta)[t];
    RouterPush(&inbox[RowTiles == 1 ? 0 : warp][rank][4 * packet], bar, peer, value);
  }
  if (t < RowTiles * 16) {
    RouterWait(bar);
    const int rg = RowTiles == 1 ? 0 : t / 16, item = RowTiles == 1 ? t : t % 16;
    float total = inbox[rg][0][item];
#pragma unroll
    for (int peer = 1; peer < 8; ++peer)
      total += inbox[rg][peer][item];
    const int o = rank * 16 + item, l = o / 4, r = o % 4;
    out[(rg * 8 + l % 4 * 2 + r % 2) * 256 + tile * 16 + l / 4 + r / 2 * 8] = total;
  }
}
