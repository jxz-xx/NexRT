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
__device__ __forceinline__ unsigned MmaAddress(const void *p) {
  return unsigned(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int MmaOffset(int row, int col) {
  return ((row * 8 + col / 8) ^ (row & 7)) * 8 + col % 8;
}
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8
template <bool Transposed>
__device__ __forceinline__ void AttentionWarpgroupMma(float (&acc)[4], uint64_t a, uint64_t b) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3}, %4, %5, 1, 1, 1, %6, 0;"
               : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
               : "l"(a), "l"(b), "n"(int(Transposed)) : "memory");
}
#endif
template <bool Transpose>
__device__ __forceinline__ void MmaLoad4(unsigned (&r)[4], const BF *p) {
  const unsigned a = MmaAddress(p);
  if constexpr (Transpose)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(a)
        : "memory");
  else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a)
                 : "memory");
}
__device__ __forceinline__ void MmaLoad2(unsigned (&r)[2], const BF *p) {
  const unsigned a = MmaAddress(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(a)
               : "memory");
}
__device__ __forceinline__ void MmaBf16(float (&d)[4], const unsigned (&a)[4],
                                        const unsigned (&b)[2]) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]),
                 "r"(b[1]));
}
// Included inside nexrt::dsv4_flash, after Args and Key. SM90 BF16
// tensor-core MMA reproduces FlashMLA's K64 online softmax and BF16 probability
// boundary.
__device__ float AttentionExp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
template <int Vectors>
__device__ __forceinline__ void AttentionCopyKeys(BF *tile, int chunk,
                                                  const BF *const (&rows)[Vectors]) {
#pragma unroll
  for (int v = 0; v < Vectors; ++v) {
    const int vec = threadIdx.x + v * (512 / Vectors);
    auto *dst = reinterpret_cast<uint4 *>(tile + chunk * 4096) + (vec ^ ((vec / 8) & 7));
    if (rows[v])
      AttentionCopy16(dst, rows[v] + chunk * 64 + (vec % 8) * 8);
    else
      *dst = make_uint4(0, 0, 0, 0);
  }
}
struct alignas(1024) AttentionState {
  BF b[8 * 64];
  BF query[8][8 * 64];
  float scores[64 * 8], maximum[8], denom[8][4], alpha[8], inv[8];
};
// SGLang's FlashMLA (sparse decode, sm90) splits a query over SM parts only
// when the query has two or more K64 blocks; a one-block query is finished
// inside the attention kernel (sink folded into the denominator) and its
// combine kernel skips it. In the target that is a query of an SWA-only layer
// at position <= 63 (at most 64 window keys). CSA/HCA queries always have an
// extra block: SGLang clamps the compressed length to at least one. Draft
// queries share the same noncausal prefix plus M-1 proposal keys.
template <bool Draft>
__device__ __forceinline__ bool DirectAttention(int ratio, int position) {
  return ratio == 0 && (Draft ? position + kDraftRows <= 64 : position <= 63);
}
// FlashMLA numerical boundary, kr_dsv4flash_h100_longctx: SGLang's FlashMLA
// (sm90 sparse decode, sgl-project/FlashMLA 3620b63) schedules the M8 verify's
// eight rows (eight requests, s_q 1) over 132 SM parts: a row has nb =
// ceil((round64(window) + V) / 64) K64 blocks, total = sum(nb + 5), payload =
// ceil(total / 132) + 5, and a part takes payload - 5 consecutive blocks of a
// row (get_decoding_sched_meta.cu). Each part runs the online softmax over its
// blocks (scale_softmax: running max, rescaled O and per-lane denominators) and
// writes one partial for the combine. Every CSA row and every HCA row below
// ~73.8K context has payload 6 for eight total query rows. Twelve total rows
// can require two-block CSA parts, too; the batch-wide schedule is a numerical
// boundary because probabilities are rounded to BF16 inside each part.
// A partition can finish one query and start another. The first part of
// the next query then has fewer blocks than the normal per-part payload.
struct PartWidths { int first, next; };

__device__ __forceinline__ int NextQueryFirstWidth(int blocks, int first, int width) {
  const int spill = blocks - first;
  const int left = spill <= 0 ? -spill : width - 1 - (spill - 1) % width;
  return left > 5 ? left - 5 : width;
}

template <bool Draft>
__device__ __forceinline__ PartWidths FlashMlaParts(int ratio, int start,
                                                    const AttentionLaunchArgs &launch) {
  constexpr int Rows = Draft ? kDraftRows : kRows;
  int counts[kBatchSize], positions[kBatchSize];
  int total = 0;
#pragma unroll
  for (int request = 0; request < kBatchSize; ++request) {
#if NEXRT_BATCH_SIZE > 1
    const Args &owner = launch.requests[request];
    positions[request] = int(*owner.position);
    counts[request] = owner.done && *owner.done ? 0 : Rows;
#else
    positions[request] = start;
    counts[request] = Rows;
#endif
  }
  auto blocks = [&](int request, int pos, int row) {
    if constexpr (Draft) return (min(128, pos) + kDraftRows + 63) / 64;
#if NEXRT_ROWS == 8
#if NEXRT_BATCH_SIZE > 1
    const int r_off = RowOffset(launch.requests[request], row);
#else
    (void)request;
    const int r_off = RowOffset(launch, row);
#endif
    const int visible = pos + r_off + 1;
#else
    (void)request;
    const int visible = pos + row + 1;
#endif
    const int window = (min(128, visible) + 63) / 64;
    const int extra = ratio == 4 ? min(512, visible / 4) : visible / 128;
    return window + (ratio ? (max(kBatchSize > 1 || ratio == 4 ? 1 : 0, extra) + 63) / 64 : 0);
  };
#pragma unroll
  for (int request = 0; request < kBatchSize; ++request) {
#pragma unroll
    for (int r = 0; r < Rows; ++r)
      if (r < counts[request]) total += blocks(request, positions[request], r) + 5;
  }
  const int width = max(1, (total + 131) / 132);
  int first = width;
  if constexpr (kBatchSize >= 3 && !Draft) {
    if (width > 6) {
      const int query = (int(blockIdx.z) % kBatchSize) * Rows +
                        int(blockIdx.x);
#pragma unroll
      for (int owner = 0; owner < kBatchSize; ++owner) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          if (owner * Rows + r < query && r < counts[owner])
            first = NextQueryFirstWidth(blocks(owner, positions[owner], r), first, width);
        }
      }
    }
  }
  return {first, width};
}
#if NEXRT_BATCH_SIZE == 4 && NEXRT_ROWS == 6
constexpr int kHcaWorkers = 132;
constexpr int kHcaQueries = kBatchSize * kRows;
static_assert(2 * kHcaQueries <= kHcaWorkers);  // At most two tasks per worker.
// A row needs at most blocks / width + 2 entries (a short first part and a tail).
// Sum(blocks) <= 132 * width even when some requests have finished.
struct HcaPlan {
  int count, splits[kHcaQueries];
  int4 work[kHcaWorkers + 2 * kHcaQueries];  // query, split, first width, next width
};

__global__ void BuildHcaPlan(const __grid_constant__ AttentionLaunchArgs launch) {
  NEXRT_PDL_ENTER();
  const int q = threadIdx.x;
  int blocks = 0;
  if (q < kHcaQueries) {
    const Args &a = launch.requests[q / kRows];
    if (!a.done || !*a.done) {
      const int visible = int(*a.position) + q % kRows + 1;
      blocks = (min(128, visible) + 63) / 64 + (max(1, visible / 128) + 63) / 64;
    }
  }
  int total = blocks ? blocks + 5 : 0;
  for (int d = 16; d; d >>= 1)
    total += __shfl_xor_sync(0xffffffff, total, d);
  const int width = max(1, (total + kHcaWorkers - 1) / kHcaWorkers);
  int first = width;
  if (width > 6) {
    // A FlashMLA partition can continue into the next live query. Preserve
    // the exact first K64 boundary even after an arbitrary subset reaches EOS.
    int carry = width;
    for (int i = 0; i < kHcaQueries; ++i) {
      const int n = __shfl_sync(0xffffffff, blocks, i);
      if (i == q) first = carry;
      if (n) carry = NextQueryFirstWidth(n, carry, width);
    }
  }
  const int splits = blocks ? 1 + (max(0, blocks - first) + width - 1) / width : 0;
  int end = splits;
  for (int d = 1; d < 32; d <<= 1) {
    const int previous = __shfl_up_sync(0xffffffff, end, d);
    if (q >= d) end += previous;
  }
  HcaPlan *plan = launch.requests[0].hca_plan;
  if (q == kHcaQueries - 1) plan->count = end;
  if (q < kHcaQueries) plan->splits[q] = splits;
  for (int split = 0; split < splits; ++split)
    plan->work[end - splits + split] = make_int4(q, split, first, width);
}
#endif
// One TMA descriptor covers an owner's BF16 compressed KV cache [capacity,512].
// Construct descriptors on the host at capture; each replay uses the embedded values.
struct HcaCacheMaps {
  CUtensorMap owner[kBatchSize];
};

static cudaError_t EncodeHcaCaches(const AttentionLaunchArgs &launch, HcaCacheMaps *maps) {
  static const auto encode = [] {
    void *entry = nullptr;
    const auto status = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault);
    return status == cudaSuccess ? reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(entry)
                                 : nullptr;
  }();
  if (!encode)
    return cudaErrorNotSupported;
  const uint64_t stride[] = {512 * sizeof(BF)};
  const uint32_t box[] = {64, 64}, step[] = {1, 1};
  for (int i = 0; i < kBatchSize; ++i) {
#if NEXRT_BATCH_SIZE > 1
    const Args &a = launch.requests[i];
#else
    const Args &a = launch;
#endif
    const uint64_t shape[] = {512, uint64_t(a.capacity)};
    if (encode(&maps->owner[i], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, a.cache,
               shape, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
      return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

__device__ __forceinline__ void LoadHcaTile(const CUtensorMap *map, BF *tile, int key,
                                            uint64_t *barrier, bool first) {
  const auto bar = MmaAddress(barrier);
  if (first) {
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], 65536;" :: "r"(bar) : "memory");
  for (int chunk = 0; chunk < 8; ++chunk) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :: "r"(MmaAddress(tile + 4096 * chunk)), "l"(map), "r"(64 * chunk),
                    "r"(key), "r"(bar) : "memory");
  }
}

template <bool Warpgroup>
__device__ __forceinline__ void AttentionQk(float (&qk)[4], const BF *kv_tile,
                                            const BF (&query)[8][512], int warp, int lane) {
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8
  if constexpr (Warpgroup) {
    // Each BF16 K64 chunk has the same 128-byte swizzle as the FP8
    // K128 projection tiles. One warpgroup produces all 64 keys x 8 heads.
    RowFence(qk);
#pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
      const uint64_t ad = NativeDescriptor(kv_tile + chunk * 4096);
      const uint64_t bd = NativeDescriptor(query[chunk]);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        AttentionWarpgroupMma<false>(qk, ad + kk * 2, bd + kk * 2);
      }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    RowWait(qk);
  } else
#endif
  {
#pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        unsigned a[4], qb[2];
        MmaLoad4<false>(
            a, kv_tile + chunk * 4096 +
                   MmaOffset(warp * 16 + lane % 16, kk * 16 + lane / 16 * 8));
        MmaLoad2(qb, query[chunk] +
                         MmaOffset(lane % 8, kk * 16 + (lane / 8 % 2) * 8));
        MmaBf16(qk, a, qb);
      }
    }
  }
}

constexpr int kUngroupedAttentionThreads = (kRows == 4 || kRows == 6 || kRows == 8) ? 512 : 128;
constexpr int kGroupedAttentionThreads = (kRows == 4 || kRows == 6 || kRows == 8) ? 512 : 128;
constexpr int kHcaTmaThreads = (kRows == 4 || kRows == 6 || kRows == 8) ? 512 : 128;
template <bool Draft, bool Grouped, bool Tma = false, bool Planned = false>
__device__ __forceinline__ void AttentionPart(const AttentionLaunchArgs &launch,
                                             const CUtensorMap *map = nullptr,
                                             const Args *owner = nullptr, int4 work = {},
                                             int barrier_slot = 0,
                                             const uint8_t *next_weight = nullptr,
                                             unsigned next_bytes = 0) {
  Args args = Planned ? *owner : RequestArgs(launch);
  constexpr bool PrefixTile = (kRows == 4 || kRows == 6 || kRows == 8) &&
                              !Draft && !Grouped && !Tma && !Planned;
  if constexpr (PrefixTile) NEXRT_PDL_TRIGGER();
  else if constexpr (!Planned) NEXRT_PDL_ENTER();
  if constexpr (Tma && !Planned && (kRows == 4 || kRows == 6 || kRows == 8)) {
    if (next_weight && threadIdx.x < 32) {
      constexpr unsigned Chunk = 32768;
      const unsigned offset = reinterpret_cast<uintptr_t>(next_weight) & (Chunk - 1);
      const unsigned blocks =
          kBatchSize == 1 ? gridDim.x * gridDim.y : gridDim.x * gridDim.y * gridDim.z;
      const unsigned block =
          kBatchSize == 1 ? blockIdx.y * gridDim.x + blockIdx.x
                          : (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
      for (unsigned tile = block + threadIdx.x * blocks; tile * Chunk < next_bytes + offset;
           tile += 32 * blocks) {
        const unsigned first = tile ? tile * Chunk - offset : 0;
        const unsigned last = min(next_bytes, (tile + 1) * Chunk - offset);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                     :: "l"(next_weight + first), "r"(last - first) : "memory");
      }
    }
  }
  if constexpr (kBatchSize > 1)
    if (args.done && *args.done) {
      if constexpr (PrefixTile)
        asm volatile("griddepcontrol.wait;" ::: "memory");
      return;
    }
  constexpr int Chunks = 8;
  constexpr int Threads = (Tma || Planned) ? kHcaTmaThreads
                          : Grouped        ? kGroupedAttentionThreads
                                           : kUngroupedAttentionThreads;
  // The first warpgroup computes all 64 key scores for eight heads.
  // Each warpgroup then owns a different set of 64-feature value tiles.
  constexpr int Groups = Threads / 128;
  constexpr int Vectors = 512 / Threads;
  const int row = Planned ? work.x % kRows : int(blockIdx.x);
#if NEXRT_ROWS == 8
  const int r_off = Draft ? row : RowOffset(args, row);
#else
  const int &r_off = row;
#endif
  const int split = Planned ? work.y : int(blockIdx.y);
  const int start = int(*args.position);
  const int first = split * 64;
  const int t = threadIdx.x;
  extern __shared__ __align__(1024) BF kv_storage[];
  bool prefetched = false;
  if constexpr (PrefixTile) {
    // CommitTarget and AdvanceRound follow the entire verify. Split 1 is
    // wholly in the committed ring, and HCA can publish only from start/128.
    prefetched = (split == 1 && (kBatchSize == 1 || args.ring) &&
                  (reinterpret_cast<uintptr_t>(args.ring) & 15) == 0) ||
                 (args.ratio == 128 && split >= 2 && first - 128 + 64 <= start / 128);
    if (prefetched) {
      const BF *rows[Vectors];
#pragma unroll
      for (int v = 0; v < Vectors; ++v) {
        const int i = first + (t + v * Threads) / 8;
        const int p = start + r_off - i;
        rows[v] = split == 1 ? (p >= 0 ? args.ring + (p % 128) * 512 : nullptr)
                             : args.cache + (i - 128) * 512;
      }
#pragma unroll
      for (int chunk = 0; chunk < 8; ++chunk) {
        AttentionCopyKeys(kv_storage, chunk, rows);
        if (chunk % 2 == 1)
          asm volatile("cp.async.commit_group;" ::: "memory");
      }
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("" : "+l"(args.q), "+l"(args.window), "+l"(args.selected),
                      "+l"(args.cache) :: "memory");
  }
  const int lane = t % 32, warp = (t / 32) % 4;
  const int feature = warp * 16 + lane / 4, head = (lane % 4) * 2;
  const int capacity = (128 + (Draft ? kDraftRows : 0) +
                        (args.ratio == 4     ? 512
                         : args.ratio == 128 ? args.capacity
                                             : 0) +
                        63) /
                       64;
  const int visible =
      args.ratio ? CompressedLength(int(*args.position) + r_off + 1, args.ratio) : 0;
  const int window_slots = Grouped && !Draft && kBatchSize > 1 && args.ratio
                               ? (min(128, start + r_off + 1) + 63) / 64 * 64
                               : 128;
  const int extra_slots = args.ratio == 4 ? min(512, visible) : visible;
  const int nk = Grouped && !Draft && !args.ratio ? min(128, start + r_off + 1) : Draft ? min(start, 128) + kDraftRows
                       : window_slots + (Grouped && kBatchSize > 1 && args.ratio ? max(1, extra_slots) : extra_slots);
  // Repair (A): this CTA's blocks. One (the received split) unless FlashMLA's
  // part takes k > 1 blocks: then split s is the part [s k, min(s k + k, nb))
  // of its row.
  const PartWidths part = Planned ? PartWidths{work.z, work.w} :
      Grouped ? FlashMlaParts<Draft>(args.ratio, start, launch) : PartWidths{1, 1};
  const int block_lo = split ? part.first + (split - 1) * part.next : 0;
  const int block_hi = min(block_lo + (split ? part.next : part.first), (nk + 63) / 64);
  if (Grouped && block_lo >= block_hi) return;
  if (first >= nk) {
    // A split past every key of its rows contributes exactly nothing (lse -inf,
    // o 0): the target's combine reads only each row's key-holding splits, so
    // it writes nothing (kr_dsv4flash_h100_longctx c021: the work follows the
    // visible rows, not the capacity the graph was built for). The draft path
    // keeps the received writes.
    if (!Draft)
      return;
    if (t < 8)
      args.partial_lse[(row * capacity + split) * 8 + t] = -CUDART_INF_F;
    for (int i = t; i < 4096; i += Threads) {
      const int h = i / 512, f = i % 512;
      args.partial_o[((row * capacity + split) * 8 + h) * 512 + f] = 0.f;
    }
    return;
  }
  __shared__ AttentionState state;
  auto &b = state.b;
  auto &query = state.query;
  auto &scores = state.scores;
  auto &maximum = state.maximum;
  auto &denom = state.denom;
  auto &alpha = state.alpha;
  auto &inv = state.inv;
  BF *kv_tile = kv_storage;
  if constexpr (Grouped)
    if (t < 8)
      maximum[t] = -1e30f;
  float output[Chunks / Groups][4] = {};
  float running =
      0.f; // FlashMLA's per-lane rL (t < 32: head t / 4, lane t % 4)
  // A packed worker may take a second task. Keep its new TMA transaction
  // counter separate from the completed barrier epoch of the first task.
  __shared__ uint64_t barriers[Planned ? 2 : 1];
  uint64_t &barrier = barriers[barrier_slot];
  int transfer_number = 0;
  for (int block = block_lo; block < block_hi; ++block) {
    const int kfirst = block * 64;
    if (block != block_lo) {
      // Finish all generic-proxy reads before a subsequent TMA overwrite.
      if constexpr (Tma)
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();
    }
    // Keep the entire K64 tile on chip for both QK and PV. Each chunk is
    // directly consumable by QK MMA and transposed-A PV MMA.
    // TMA reads full tiles of compressed KV already committed before this
    // round. Window, partial tiles and this round's publication use Key().
    const int compressed_first = kfirst - window_slots;
    const bool tensor = Tma && compressed_first >= 0 &&
                        compressed_first + 64 <= start / 128;
    if constexpr (Tma) {
      if (tensor && t == 0)
        LoadHcaTile(map, kv_tile, compressed_first, &barrier, transfer_number == 0);
    }
    const BF *key_rows[Vectors];
#pragma unroll
    for (int v = 0; v < Vectors; ++v) {
      const int key = (t + v * Threads) / 8;
      const int logical_key = kfirst + key;
      const int physical_key = logical_key < window_slots ? logical_key : logical_key + 128 - window_slots;
      key_rows[v] = !prefetched && !tensor && logical_key < nk
                        ? Key<Draft>(args, row, physical_key) : nullptr;
    }
#pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
      if (!tensor && !prefetched) AttentionCopyKeys(kv_tile, chunk, key_rows);
      if (t < 64 && block == block_lo) {
        const int h = t / 8, col = t % 8;
        AttentionCopy16(reinterpret_cast<uint4 *>(query[chunk]) + (t ^ (h & 7)),
                        args.q + (row * 8 + h) * 512 + chunk * 64 + col * 8);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    if constexpr (Tma) {
      if (tensor) {
        __syncthreads();
        asm volatile("{ .reg .pred ready; check%=: "
                     "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 ready, [%0], %1; "
                     "@!ready bra check%=; }"
                     :: "r"(MmaAddress(&barrier)), "r"(transfer_number & 1) : "memory");
        ++transfer_number;
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    {
      const float old0 = Grouped ? maximum[head] : -1e30f;
      const float old1 = Grouped ? maximum[head + 1] : -1e30f;
      float qk[4] = {};
      if (Groups == 1 || t < 128) {
        AttentionQk<(Groups > 1)>(qk, kv_tile, query, warp, lane);
        // Keep the original K64 max and ordered four-lane denominator, while
        // distributing all 512 exponentials across the four compute warps.
        for (int j = 0; j < 4; ++j) {
          const int key = feature + (j / 2) * 8;
          const int logical_key = kfirst + key;
          const int physical_key = logical_key < window_slots ? logical_key : logical_key + 128 - window_slots;
          if (!(logical_key < nk && Key<Draft>(args, row, physical_key)))
            qk[j] = -CUDART_INF_F;
        }
        // FlashMLA's running max: rM = max(cur_max * scale, old), old = -1e30 at
        // a part's first block (the received single-block arithmetic is this with
        // old = -1e30).
        float mx0 = fmaxf(qk[0], qk[2]), mx1 = fmaxf(qk[1], qk[3]);
#pragma unroll
        for (int shift = 4; shift <= 16; shift *= 2) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, shift));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, shift));
        }
        if (lane < 4) {
          denom[head][warp] = mx0;
          denom[head + 1][warp] = mx1;
        }
      }
      __syncthreads();
      if (Groups == 1 || t < 128) {
        float hi[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          hi[0] = fmaxf(hi[0], denom[head][w]);
          hi[1] = fmaxf(hi[1], denom[head + 1][w]);
        }
        constexpr float scale = 0.04419417382415922f * CUDART_L2E_F;
        hi[0] = fmaxf(old0, hi[0] * scale);
        hi[1] = fmaxf(old1, hi[1] * scale);
        if (warp == 0 && lane < 4) {
          maximum[head] = hi[0];
          maximum[head + 1] = hi[1];
          if constexpr (Grouped) {
            alpha[head] = AttentionExp2(old0 - hi[0]);
            alpha[head + 1] = AttentionExp2(old1 - hi[1]);
          }
        }
        for (int j = 0; j < 4; ++j) {
          int key = feature + (j / 2) * 8, h = head + j % 2;
          float value = AttentionExp2(fmaf(qk[j], scale, -hi[j % 2]));
          scores[key * 8 + h] = value;
          if constexpr (Groups > 1)
            b[MmaOffset(h, key)] = __float2bfloat16_rn(value);
          else
            b[(key >> 3) * 64 + h * 8 + (key & 7)] = __float2bfloat16_rn(value);
        }
      }
      __syncthreads();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      if (t < 32) {
        int h = t / 4, lane4 = t % 4;
        float sum = 0.f;
        for (int i = 0; i < 16; ++i) {
          int key = (i & 1) + (i / 2) * 8 + lane4 * 2;
          sum += scores[key * 8 + h];
        }
        // rL = rL * scale_for_old + cur_sum (one FMA; exactly sum at a part's
        // first block).
        running = Grouped ? fmaf(running, alpha[h], sum) : sum;
        denom[h][lane4] = running;
        __syncwarp(0xffffffff);
      }

#pragma unroll
      for (int c = 0; c < Chunks / Groups; ++c) {
        const int chunk = c * Groups + t / 128;
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8
        if constexpr (Groups > 1) {
          if constexpr (Grouped)
            for (int j = 0; j < 4; ++j)
              output[c][j] *= alpha[head + j % 2];
          const uint64_t ad = NativeDescriptor(kv_tile + chunk * 4096);
          const uint64_t bd = NativeDescriptor(b);
          RowFence(output[c]);
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            AttentionWarpgroupMma<true>(output[c], ad + kk * 128, bd + kk * 2);
          asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
          RowWait(output[c]);
        } else
#endif
        {
          if constexpr (Grouped)
            for (int j = 0; j < 4; ++j)
              output[c][j] *= alpha[head + j % 2];
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            unsigned va[4], pb[2];
            MmaLoad4<true>(va, kv_tile + chunk * 4096 +
                                   MmaOffset(kk * 16 + lane % 8 + (lane / 16) * 8,
                                             warp * 16 + (lane / 8 % 2) * 8));
            const int key = kk * 16 + (lane / 8 % 2) * 8;
            MmaLoad2(pb, b + (key >> 3) * 64 + (lane % 8) * 8 + (key & 7));
            MmaBf16(output[c], va, pb);
          }
        }
      }
    }
  } // blocks of this CTA
  if (t < 8) {
    const float sum = (denom[t][0] + denom[t][1]) + (denom[t][2] + denom[t][3]);
    // FlashMLA's one-block epilogue: 1 / (rL + exp2(sink * log2e - rM)).
    float denominator = sum;
    if (DirectAttention<Draft>(args.ratio, start + (Draft ? 0 : r_off)) ||
        (Grouped && kBatchSize > 1 && (nk + 63) / 64 <= part.first))
      denominator = __fadd_rn(
          sum, AttentionExp2(__fsub_rn(__fmul_rn(args.sink[t], CUDART_L2E_F),
                                       maximum[t])));
    inv[t] = sum == 0.f ? 0.f : __fdividef(1.f, denominator);
    float lg;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(lg) : "f"(sum));
    args.partial_lse[(row * capacity + split) * 8 + t] = lg + maximum[t];
  }
  __syncthreads();
  for (int c = 0; c < Chunks / Groups; ++c)
    for (int j = 0; j < 4; ++j) {
      const int chunk = c * Groups + t / 128;
      const int h = head + j % 2, f = chunk * 64 + feature + (j / 2) * 8;
      args.partial_o[((row * capacity + split) * 8 + h) * 512 + f] =
          output[c][j] * inv[h];
    }
}

template <bool Draft = false, bool Grouped = false>
__global__ __launch_bounds__(Grouped ? kGroupedAttentionThreads : kUngroupedAttentionThreads) void NativeAttention(const __grid_constant__ AttentionLaunchArgs launch,
                                                      const uint8_t *next_weight, unsigned next_bytes) {
  if constexpr ((kBatchSize == 1 && (kRows == 4 || kRows == 8)) ||
                (kBatchSize >= 2 && (kRows == 4 || kRows == 6 || kRows == 8))) {
    if (next_weight && threadIdx.x < 32) {
      // Distribute the immutable projection over the grid. Bound every hint
      // to one aligned 32 KiB region, including offset weight storage.
      constexpr unsigned Chunk = 32768;
      const unsigned offset = reinterpret_cast<uintptr_t>(next_weight) & (Chunk - 1);
      const unsigned blocks =
          kBatchSize == 1 ? gridDim.x * gridDim.y : gridDim.x * gridDim.y * gridDim.z;
      const unsigned block =
          kBatchSize == 1 ? blockIdx.y * gridDim.x + blockIdx.x
                          : (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
      for (unsigned tile = block + threadIdx.x * blocks; tile * Chunk < next_bytes + offset;
           tile += 32 * blocks) {
        const unsigned first = tile ? tile * Chunk - offset : 0;
        const unsigned last = min(next_bytes, (tile + 1) * Chunk - offset);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                     :: "l"(next_weight + first), "r"(last - first) : "memory");
      }
    }
  }
  AttentionPart<Draft, Grouped>(launch);
}

#if NEXRT_BATCH_SIZE > 1 || NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8
__global__ __launch_bounds__(kHcaTmaThreads) void HcaAttentionTma(
    const __grid_constant__ AttentionLaunchArgs launch, const __grid_constant__ HcaCacheMaps maps,
    const uint8_t *next_weight, unsigned next_bytes) {
#if NEXRT_BATCH_SIZE > 1
  AttentionPart<false, true, true>(launch, &maps.owner[blockIdx.z % kBatchSize], nullptr, {}, 0,
                                   next_weight, next_bytes);
#else
  AttentionPart<false, true, true>(launch, &maps.owner[0], nullptr, {}, 0, next_weight, next_bytes);
#endif
}
#endif

#if NEXRT_BATCH_SIZE == 4 && NEXRT_ROWS == 6
__global__ __launch_bounds__(kHcaTmaThreads) void PlannedHcaAttention(
    const __grid_constant__ AttentionLaunchArgs launch, const __grid_constant__ HcaCacheMaps maps,
    const uint8_t *next_weight, unsigned next_bytes) {
  NEXRT_PDL_ENTER();
  if (next_weight && threadIdx.x < 32) {
    constexpr unsigned Chunk = 32768;
    const unsigned offset = reinterpret_cast<uintptr_t>(next_weight) & (Chunk - 1);
    const unsigned blocks = gridDim.x;
    const unsigned block = blockIdx.x;
    for (unsigned tile = block + threadIdx.x * blocks; tile * Chunk < next_bytes + offset;
         tile += 32 * blocks) {
      const unsigned first = tile ? tile * Chunk - offset : 0;
      const unsigned last = min(next_bytes, (tile + 1) * Chunk - offset);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                   :: "l"(next_weight + first), "r"(last - first) : "memory");
    }
  }
  const HcaPlan *plan = launch.requests[0].hca_plan;
  const int count = plan->count;
  for (int task = blockIdx.x; task < count; task += kHcaWorkers) {
    const int4 work = plan->work[task];
    const int request = work.x / kRows;
    AttentionPart<false, true, true, true>(launch, &maps.owner[request], &launch.requests[request],
                                            work, task / kHcaWorkers);
    if (task + kHcaWorkers < count) __syncthreads();
  }
}
#endif

__device__ float AttentionLog2(float x) {
  float y;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
template <bool Draft>
__device__ __forceinline__ void StoreAttentionPair(const Args &args, int row, int h,
                                                  int f, float x, float y) {
  // Adjacent features are one RoPE pair. Keep the original BF16 boundary
  // before inverse RoPE, but keep both values in registers for the tail.
  x = Round(x);
  y = Round(y);
  if (f >= 448) {
#if NEXRT_ROWS == 8
    const int r_off = Draft ? (row == kDraftRows ? 0 : row) : RowOffset(args, row);
    const float2 z = args.freq[(int(*args.position) + r_off) * 32 +
                               (f - 448) / 2];
#else
    const float2 z = args.freq[(int(*args.position) +
                                (Draft && row == kDraftRows ? 0 : row)) *
                                   32 +
                               (f - 448) / 2];
#endif
    const float old_x = x;
    x = fmaf(x, z.x, __fmul_rn(y, z.y));
    y = fmaf(y, z.x, -__fmul_rn(old_x, z.y));
  }
  *reinterpret_cast<__nv_bfloat162 *>(args.output + (row * 8 + h) * 512 + f) =
      __floats2bfloat162_rn(x, y);
}

template <int Splits, bool Draft>
__device__ __forceinline__ void CombineSmall(const Args &args, int row, int h,
                                             int capacity, int f) {
  constexpr int Width = Splits <= 2 ? 2 : Splits <= 4 ? 4 : 16;
  const int lane = threadIdx.x % 32;
  const int first = row * capacity * 8 + h;
  const float lse = lane < Splits ? args.partial_lse[first + lane * 8] : -CUDART_INF_F;
  float2 pairs[Splits];
#pragma unroll
  for (int s = 0; s < Splits; ++s)
    asm volatile("ld.global.v2.f32 {%0,%1}, [%2];"
                 : "=f"(pairs[s].x), "=f"(pairs[s].y)
                 : "l"(args.partial_o + (first + s * 8) * 512 + f) : "memory");
  // Higher lanes contributed -inf to max and zero to sum in the leading
  // XOR steps. Keep the remaining steps in their original order.
  const float maximum = Max(fmaxf(-CUDART_INF_F, lse), Width);
  const float sum = Sum(lane < Splits ? AttentionExp2(lse - maximum) : 0.f, Width);
  float global_lse = AttentionLog2(sum) + maximum;
  global_lse += AttentionLog2(1.f + AttentionExp2(args.sink[h] * CUDART_L2E_F - global_lse));
  const float scale = AttentionExp2(lse - global_lse);
  float x = 0.f, y = 0.f;
#pragma unroll
  for (int s = 0; s < Splits; ++s) {
    const float w = __shfl_sync(0xffffffff, scale, s);
    x = fmaf(w, pairs[s].x, x);
    y = fmaf(w, pairs[s].y, y);
  }
  StoreAttentionPair<Draft>(args, row, h, f, x, y);
}
template <bool Draft = false, bool Grouped = false, int LseSlots = 1, bool Planned = false>
__global__ void CombineAttention(AttentionLaunchArgs launch) {
  const Args args = RequestArgs(launch);
  // Brief v43: release the post-attention chain (WoAPart, WoAFoldQuantize,
  // wo_b, the attention exchange) only after this kernel's own wait, so it is
  // not resident beside NativeAttention.
  asm volatile("griddepcontrol.wait;" ::: "memory");
  NEXRT_PDL_TRIGGER();
  const int row = blockIdx.x, h = blockIdx.y, t = threadIdx.x, lane = t % 32;
  if constexpr (kBatchSize > 1) {
    if (args.done && *args.done) {
      const int f = AttentionZ() * 256 + 2 * t;
      *reinterpret_cast<__nv_bfloat162 *>(args.output + (row * 8 + h) * 512 + f) =
          __floats2bfloat162_rn(0.f, 0.f);
      return;
    }
  }
  const int capacity = (128 + (Draft ? kDraftRows : 0) +
                        (args.ratio == 4     ? 512
                         : args.ratio == 128 ? args.capacity
                                             : 0) +
                        63) /
                       64;
  // The row's key-holding splits (NativeAttention's nk keys, 64 a split): the
  // others hold lse -inf and o 0 and add exactly nothing to the max, the sum or
  // the output (c021: they are no longer written). The draft path reads every
  // split.
  int splits;
#if NEXRT_ROWS == 8
  const int r_off = Draft ? row : RowOffset(args, row);
#else
  const int &r_off = row;
#endif
#if NEXRT_BATCH_SIZE == 4 && NEXRT_ROWS == 6
  if constexpr (Planned) {
    splits = args.hca_plan->splits[(blockIdx.z % kBatchSize) * kRows + row];
  } else
#endif
  {
    const int visible =
        args.ratio ? CompressedLength(int(*args.position) + r_off + 1, args.ratio) : 0;
    const int window_slots = Grouped && !Draft && kBatchSize > 1 && args.ratio
                                 ? (min(128, int(*args.position) + r_off + 1) + 63) / 64 * 64
                                 : 128;
    const int extra_slots = args.ratio == 4 ? min(512, visible) : visible;
    const int key_blocks =
        Grouped && !Draft && !args.ratio ? (min(128, int(*args.position) + r_off + 1) + 63) / 64 :
        Grouped && Draft ? (min(128, int(*args.position)) + kDraftRows + 63) / 64 : Draft ? capacity
              : min(capacity,
                    (window_slots + (Grouped && kBatchSize > 1 && args.ratio ? max(1, extra_slots) : extra_slots) + 63) /
                        64);
    // Repair (A): with FlashMLA's k-block parts the row has ceil(blocks / k)
    // partials.
    const PartWidths part = Grouped ? FlashMlaParts<Draft>(args.ratio, int(*args.position), launch)
                                    : PartWidths{1, 1};
    splits = 1 + (max(0, key_blocks - part.first) + part.next - 1) / part.next;
  }
  if constexpr ((kRows == 4 || kRows == 6 || kRows == 8) && LseSlots == 1 && !Planned) {
    const int f = AttentionZ() * 256 + 2 * t;
    if constexpr (kBatchSize >= 3 || kRows == 8) {
      if (DirectAttention<Draft>(args.ratio, int(*args.position) + (Draft ? 0 : r_off)) ||
          (Grouped && splits == 1)) {
        const float2 pair = *reinterpret_cast<const float2 *>(
            args.partial_o + (row * capacity * 8 + h) * 512 + f);
        return StoreAttentionPair<Draft>(args, row, h, f, pair.x, pair.y);
      }
    }
    if (!DirectAttention<Draft>(args.ratio, int(*args.position) + (Draft ? 0 : r_off))) {
      if (splits == 2) return CombineSmall<2, Draft>(args, row, h, capacity, f);
      if (splits == 3) return CombineSmall<3, Draft>(args, row, h, capacity, f);
      if (splits == 4) return CombineSmall<4, Draft>(args, row, h, capacity, f);
      if constexpr (Grouped || kBatchSize >= 2 || kRows == 8) {
        if (splits == 5) return CombineSmall<5, Draft>(args, row, h, capacity, f);
        if (splits == 6) return CombineSmall<6, Draft>(args, row, h, capacity, f);
      }
      if (splits == 10) return CombineSmall<10, Draft>(args, row, h, capacity, f);
    }
  }
  // This lane's lse of every capacity split (<= 132 splits: 5 a lane), loaded
  // with the position read rather than after it; splits past the row's keys are
  // masked (in a skipping graph they were not written this step).
  float lse[LseSlots];
#pragma unroll
  for (int i = 0; i < LseSlots; ++i)
    lse[i] = lane + 32 * i < (Planned ? splits : capacity)
                 ? args.partial_lse[(row * capacity + lane + 32 * i) * 8 + h]
                 : -CUDART_INF_F;
  float maximum = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < LseSlots; ++i) {
    if (lane + 32 * i >= splits)
      lse[i] = -CUDART_INF_F;
    maximum = fmaxf(maximum, lse[i]);
  }
  maximum = Max(maximum);
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < LseSlots; ++i)
    if (lane + 32 * i < splits)
      sum += AttentionExp2(lse[i] - maximum);
  sum = Sum(sum);
  float global_lse = AttentionLog2(sum) + maximum;
  global_lse += AttentionLog2(
      1.f + AttentionExp2(args.sink[h] * CUDART_L2E_F - global_lse));
  __shared__ float scales[132];
  constexpr int kCombineBlock =
      (Planned || ((Grouped || kBatchSize >= 2) && (kRows == 4 || kRows == 6)) || kRows == 8) ? 256 : 128;
  for (int split = t; split < splits; split += kCombineBlock)
    scales[split] = AttentionExp2(
        args.partial_lse[(row * capacity + split) * 8 + h] - global_lse);
  __syncthreads();
  const int f = AttentionZ() * 256 + 2 * t;
  float x = 0.f, y = 0.f;
  if (DirectAttention<Draft>(args.ratio, int(*args.position) + (Draft ? 0 : r_off)) ||
      (Grouped && kBatchSize > 1 && splits == 1)) {
    // One-block query: NativeAttention wrote FlashMLA's final output.
    const float2 pair = *reinterpret_cast<const float2 *>(
        args.partial_o + (row * capacity * 8 + h) * 512 + f);
    x = pair.x;
    y = pair.y;
  } else
    for (int split = 0; split < splits; ++split) {
      const auto *p = reinterpret_cast<const float2 *>(
          args.partial_o + ((row * capacity + split) * 8 + h) * 512 + f);
      const float2 pair = *p;
      x = fmaf(scales[split], pair.x, x);
      y = fmaf(scales[split], pair.y, y);
    }
  StoreAttentionPair<Draft>(args, row, h, f, x, y);
}
