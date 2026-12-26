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

// One cluster computes a single 512-column head. Each active query row has
// one destination CTA. Its arrival count covers every 16-byte BF16 packet.
#include "projection_native.cuh"
constexpr int kHeadCluster = 8;
constexpr int kHeadCols = 512 / kHeadCluster;
#if NEXRT_BATCH_SIZE == 1
constexpr bool kHeadRegisterWeights = kRows == 6 || kRows == 8;
constexpr int kHeadStagesBytes = 8 * 128 * (kTileRows + (kHeadRegisterWeights ? 0 : kHeadCols));

__global__ void __cluster_dims__(kHeadCluster, 1, 1)
HeadQuery(const __grid_constant__ Args a, const uint4 *weights, const uint8_t *scales) {
  NEXRT_PDL_TRIGGER();
  const int t = threadIdx.x, lane = t % 32;
  const int rank = blockIdx.x % kHeadCluster, head = blockIdx.x / kHeadCluster;
  extern __shared__ __align__(1024) uint8_t stages[];
  auto *wa = reinterpret_cast<uint4 *>(stages);
  auto *xb = stages + (kHeadRegisterWeights ? 0 : kHeadCols * 1024);
  __shared__ __align__(16) BF tile[kRows][kHeadCols], raw[512];
  __shared__ unsigned long long received;
  const unsigned bar = __cvta_generic_to_shared(&received);
  if (rank < kRows && t == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; "
                 "fence.mbarrier_init.release.cluster; "
                 "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 1024;"
                 :: "r"(bar) : "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  // Each compute lane owns the same four packed register fragments at every
  // K128 step. Keep immutable weights out of the activation staging buffer.
  uint4 fragments[8][4];
  if constexpr (kHeadRegisterWeights) {
    if (t < 2 * kHeadCols) {
      const auto *src = weights + (blockIdx.x * (kHeadCols / 32) + t / 64) * 2048 + t % 64;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          auto &f = fragments[b][kk];
          asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(f.x), "=r"(f.y), "=r"(f.z), "=r"(f.w)
                       : "l"(src + (b * 4 + kk) * 64) : "memory");
        }
      }
    }
  } else {
#pragma unroll
    for (int half = 0; half < kHeadCols / 32; ++half) {
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const int off = (half * 8 + b) * 256 + t;
        Copy16(wa + off, weights + blockIdx.x * (kHeadCols * 64) + off);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // Activations, HCA pooled values and the replay position follow Prepare.
  for (int v = t; v < kTileRows * 64; v += 256) {
    const int b = v / (kTileRows * 8), idx = v % (kTileRows * 8);
    Copy16(reinterpret_cast<uint4 *>(xb) + b * kTileRows * 8 + (idx ^ ((idx / 8) & 7)),
           a.qrq + (idx / 8) * 1024 + b * 128 + (idx % 8) * 16);
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  if (t < 128) {
    float total[kTileAcc] = {};
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const uint64_t bd = NativeDescriptor(xb + b * kTileRows * 128);
      float acc[kTileAcc] = {};
      RowFence(acc);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        uint4 f = make_uint4(0, 0, 0, 0);
        if (t < 2 * kHeadCols) {
          if constexpr (kHeadRegisterWeights) f = fragments[b][kk];
          else f = wa[((t / 64) * 8 + b) * 256 + kk * 64 + t % 64];
        }
        RowMmaRS(acc, f.x, f.y, f.z, f.w, bd + kk * 2);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      RowWait(acc);
      const float ws = scale_value(scales[(blockIdx.x * kHeadCols / 128) * 8 + b]);
#pragma unroll
      for (int j = 0; j < kTileAcc; ++j) {
        const float scale = ws * scale_value(a.qrs[AccRow(lane, j) * 32 + b * 4]);
        total[j] = fmaf(acc[j], scale, total[j]);
      }
    }
#pragma unroll
    for (int j = 0; j < kTileAcc; ++j) {
      const int row = AccRow(lane, j), col = AccColumn(lane, t / 32, j);
      if (row < kRows && col < kHeadCols)
        tile[row][col] = __float2bfloat16_rn(total[j]);
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (t < kRows * (kHeadCols / 8)) {
    const int row = t / (kHeadCols / 8), col = (t % (kHeadCols / 8)) * 8;
    const uint4 packet = *reinterpret_cast<const uint4 *>(&tile[row][col]);
    unsigned dest, barrier;
    asm("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(dest)
        : "r"(unsigned(__cvta_generic_to_shared(raw + rank * kHeadCols + col))), "r"(row));
    asm("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(barrier) : "r"(bar), "r"(row));
    asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
                 "[%0], {%1,%2,%3,%4}, [%5];"
                 :: "r"(dest), "r"(packet.x), "r"(packet.y), "r"(packet.z), "r"(packet.w),
                    "r"(barrier) : "memory");
  }
  if (rank < kRows && t < 32) {
    asm volatile("{ .reg .pred p; WAIT_ROW: "
                 "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; "
                 "@!p bra.uni WAIT_ROW; }" :: "r"(bar) : "memory");
#if NEXRT_ROWS == 8
    const int r_off = a.draft_rows ? (rank == kDraftRows ? 0 : rank) : RowOffset(a, rank);
    const int pos = int(*a.position) + r_off;
#else
    const int pos = int(*a.position) + (a.draft_rows && rank == kDraftRows ? 0 : rank);
#endif
    FinishHead(raw, a.q + (rank * 8 + head) * 512, a.freq + pos * 32);
  }
  if (head == 0 && rank == (kRows < kHeadCluster ? kRows : kHeadCluster - 1) && a.ratio == 128)
    Pool<512, 128>(a, 0);
}
#elif NEXRT_BATCH_SIZE >= 2
constexpr int kHeadBatchCluster = 8;
constexpr int kHeadBatchCols = 512 / kHeadBatchCluster;
constexpr int kBatchQueryRows = kBatchSize * kRows;
constexpr int kBatchTileRows = ((kBatchQueryRows + 7) / 8) * 8;
constexpr int kBatchTileAcc = kBatchTileRows / 2;
constexpr int kHeadRowsPerCta = (kBatchQueryRows + kHeadBatchCluster - 1) / kHeadBatchCluster;
constexpr int kHeadPoolRank = kHeadBatchCluster - 1;
constexpr int kHeadBatchStagesBytes = 8 * 128 * (kBatchTileRows + kHeadBatchCols);

__global__ void __cluster_dims__(kHeadBatchCluster, 1, 1)
HeadQueryBS2(const __grid_constant__ AttentionLaunchArgs launch, const uint4 *weights,
             const uint8_t *scales) {
  NEXRT_PDL_TRIGGER();
  const int t = threadIdx.x, lane = t % 32;
  const int rank = blockIdx.x % kHeadBatchCluster, head = blockIdx.x / kHeadBatchCluster;
  extern __shared__ __align__(1024) uint8_t stages[];
  auto *wa = reinterpret_cast<uint4 *>(stages);
  auto *xb = stages + kHeadBatchCols * 1024;
  __shared__ __align__(16) BF tile[kBatchQueryRows][kHeadBatchCols], raw[kHeadRowsPerCta][512];
  __shared__ unsigned long long received[kHeadRowsPerCta];
  if (t < kHeadRowsPerCta) {
    const int qrow = rank + t * kHeadBatchCluster;
    if (qrow < kBatchQueryRows) {
      const unsigned bar = __cvta_generic_to_shared(&received[t]);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1; "
                   "fence.mbarrier_init.release.cluster; "
                   "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 1024;"
                   :: "r"(bar) : "memory");
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#pragma unroll
  for (int half = 0; half < kHeadBatchCols / 32; ++half) {
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const int off = (half * 8 + b) * 256 + t;
      Copy16(wa + off, weights + blockIdx.x * (kHeadBatchCols * 64) + off);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const uint8_t *qrq = launch.requests[0].qrq;
  const uint8_t *qrs = launch.requests[0].qrs;
  asm volatile("" : "+l"(qrq), "+l"(qrs) :: "memory");
#pragma unroll
  for (int v = t; v < kBatchTileRows * 64; v += 256) {
    const int b = v / (kBatchTileRows * 8), idx = v % (kBatchTileRows * 8);
    const int r = idx / 8, c = idx % 8;
    Copy16(reinterpret_cast<uint4 *>(xb) + b * kBatchTileRows * 8 + (idx ^ (r & 7)),
           qrq + r * 1024 + b * 128 + c * 16);
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  if (t < 128) {
    float total[kBatchTileAcc] = {};
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const uint64_t bd = NativeDescriptor(xb + b * kBatchTileRows * 128);
      float acc[kBatchTileAcc] = {};
      RowFence(acc);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const uint4 f = wa[((t / 64) * 8 + b) * 256 + kk * 64 + t % 64];
        RowMmaRS(acc, f.x, f.y, f.z, f.w, bd + kk * 2);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      RowWait(acc);
      const float ws = scale_value(scales[(blockIdx.x * kHeadBatchCols / 128) * 8 + b]);
#pragma unroll
      for (int j = 0; j < kBatchTileAcc; ++j) {
        const float scale = ws * scale_value(qrs[AccRow(lane, j) * 32 + b * 4]);
        total[j] = fmaf(acc[j], scale, total[j]);
      }
    }
#pragma unroll
    for (int j = 0; j < kBatchTileAcc; ++j) {
      const int row = AccRow(lane, j), col = AccColumn(lane, t / 32, j);
      if (row < kBatchQueryRows && col < kHeadBatchCols)
        tile[row][col] = __float2bfloat16_rn(total[j]);
    }
  }
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (t < kBatchQueryRows * (kHeadBatchCols / 8)) {
    const int row = t / (kHeadBatchCols / 8), col = (t % (kHeadBatchCols / 8)) * 8;
    const int dst_rank = row % kHeadBatchCluster, slot = row / kHeadBatchCluster;
    const uint4 packet = *reinterpret_cast<const uint4 *>(&tile[row][col]);
    unsigned dest, barrier;
    asm("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(dest)
        : "r"(unsigned(__cvta_generic_to_shared(raw[slot] + rank * kHeadBatchCols + col))),
          "r"(dst_rank));
    asm("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(barrier)
        : "r"(unsigned(__cvta_generic_to_shared(&received[slot]))), "r"(dst_rank));
    asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
                 "[%0], {%1,%2,%3,%4}, [%5];"
                 :: "r"(dest), "r"(packet.x), "r"(packet.y), "r"(packet.z), "r"(packet.w),
                    "r"(barrier) : "memory");
  }
  const int slot = t / 32;
  if (slot < kHeadRowsPerCta) {
    const int qrow = rank + slot * kHeadBatchCluster;
    if (qrow < kBatchQueryRows) {
      const unsigned bar = __cvta_generic_to_shared(&received[slot]);
      asm volatile("{ .reg .pred p; WAIT_ROW: "
                   "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; "
                   "@!p bra.uni WAIT_ROW; }" :: "r"(bar) : "memory");
      const int req = kBatchSize == 2 ? int(qrow >= kRows) : qrow / kRows;
      const int lr = kBatchSize == 2 ? (qrow >= kRows ? qrow - kRows : qrow) : qrow % kRows;
      const Args &ra = launch.requests[req];
#if NEXRT_ROWS == 8
      const int r_off = ra.draft_rows ? (lr == kDraftRows ? 0 : lr) : RowOffset(ra, lr);
      const int pos = int(*ra.position) + r_off;
#else
      const int pos = int(*ra.position) + (ra.draft_rows && lr == kDraftRows ? 0 : lr);
#endif
      FinishHead(raw[slot], ra.q + (lr * 8 + head) * 512, ra.freq + pos * 32, lane);
    }
  }
  if (rank == kHeadPoolRank && head < kBatchSize && launch.requests[head].ratio == 128)
    Pool<512, 128>(launch.requests[head], 0);
}
#endif
