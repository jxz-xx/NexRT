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

// One CTA reads neighboring N64 tiles from all sixteen K16 planes of the
// same routed expert. Both WGMMA tiles reuse one K256 activation image.
struct alignas(1024) HummingDownMemory {
  uint8_t raw[16][kHummingDownTiles * 512], groups[8][kHummingDownTiles * 64];
  alignas(1024) uint8_t b[2][kTileRows * 128];
#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6 || NEXRT_ROWS == 8 || NEXRT_ROWS == 12
  unsigned long long ready[2];
#else
  unsigned long long ready;
#endif
};

template<bool Narrow>
__device__ __forceinline__ void HummingDownTile(const ExpertKernelArgs &a, int desc,
                                             int group, HummingDownMemory &s, int first_row) {
#if NEXRT_ROWS == 4
  constexpr int Tiles = kHummingDownTiles;
  static_assert(Tiles == 2 && kTileRows == 8);
  const int t = threadIdx.x, lane = t % 32, expert = a.experts[desc], first_tile = group * Tiles;
  InitCopies(s.ready, 2);
  if (t == 0) {
    const unsigned bar = __cvta_generic_to_shared(&s.ready[0]);
    constexpr int bytes = (8192 + 512) * Tiles;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(bytes) : "memory");
    MappedCopy(s.raw[0], &a.maps.weight, first_tile * 64, expert * 16, bar);
    MappedCopy(s.groups[0], &a.maps.groups, first_tile * 16, expert * 8, bar);
    // M4's weight map covers eight K16 planes per transaction.
    MappedCopy(s.raw[8], &a.maps.weight, first_tile * 64, expert * 16 + 8, bar);
    MappedCopy(s.groups[4], &a.maps.groups, first_tile * 16, expert * 8 + 4, bar);
  }
  const float ws = reinterpret_cast<const float *>(a.w2s)[expert];
  const int row0 = 2 * (lane % 4);
  const int slot[] = {a.slots[desc * 8 + row0], a.slots[desc * 8 + row0 + 1]};
  const unsigned bias = unsigned(int(__float_as_uint(ws) >> 23) - 5) * 0x08080808u;
  const int column = RoutedColumn(t / 32, lane);
  unsigned frag[Tiles][8][4];
  auto expand = [&](auto index) {
    constexpr int tile = decltype(index)::value;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const unsigned words[] = {HummingWord(s.raw[2 * kk] + tile * 512),
                                HummingWord(s.raw[2 * kk + 1] + tile * 512)};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned word = words[j / 2];
        const int channel = GroupLane(column + (j % 2) * 8);
        const unsigned delta = unsigned(s.groups[kk][tile * 64 + channel]) * 0x08080808u - bias;
        const unsigned sign = j % 2 ? Fp4Signs<1>(word) : Fp4Signs<0>(word);
        frag[tile][kk][j] = Prmt((0x14100800u + delta) & ~255u, 0x24201c18u + delta,
                                 (word >> (16 * (j % 2))) & 0x7777u) | (sign & 0x80808080u);
      }
      asm volatile("" :: "r"(frag[tile][kk][0]), "r"(frag[tile][kk][1]),
                         "r"(frag[tile][kk][2]), "r"(frag[tile][kk][3]));
    }
  };
  // W2 and the front's descriptors are ready when L1 triggers L2. Expand
  // the first N64 weight tile while L1 is still writing row activations.
  WaitCopy(&s.ready[0], 0);
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  expand(cuda::std::integral_constant<int, 0>{});
  const float *hs = a.hs;
  asm volatile("griddepcontrol.wait;" : "+l"(hs) : "r"(slot[0]), "r"(slot[1]), "f"(ws) : "memory");
  if (t == 0) {
    const unsigned bar = __cvta_generic_to_shared(&s.ready[1]);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 2048;" :: "r"(bar) : "memory");
    MappedCopy(s.b[0], &a.maps.input, 0, desc * 8, bar);
    MappedCopy(s.b[1], &a.maps.input, 32, desc * 8, bar);
  }
  const float xs[] = {hs[desc * 8 + row0], hs[desc * 8 + row0 + 1]};
  expand(cuda::std::integral_constant<int, 1>{});
  WaitCopy(&s.ready[1], 0);
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  float acc[Tiles][4] = {};
#pragma unroll
  for (int tile = 0; tile < Tiles; ++tile) {
    RowFence(acc[tile]);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
      RowMmaRS(acc[tile], frag[tile][kk][0], frag[tile][kk][1], frag[tile][kk][2],
               frag[tile][kk][3], NativeDescriptor(s.b[kk / 4]) + (kk % 4) * 2);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  }
  auto store = [&](int tile) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int row = AccRow(lane, j), col = (first_tile + tile) * 64 + column + (j / 2) * 8;
      if (slot[j % 2] >= 0)
        a.partial[(row * 7 + slot[j % 2]) * 4096 + col] = acc[tile][j] * (xs[j % 2] * ws);
    }
  };
  asm volatile("wgmma.wait_group.sync.aligned 1;"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]) :: "memory");
  store(0);
  RowWait(acc[1]);
  store(1);
#elif NEXRT_ROWS == 8 || NEXRT_ROWS == 12
  constexpr int Rows = Narrow ? 8 : kTileRows;
  constexpr bool CopyBand = Narrow;
  constexpr int N = 4096, Tiles = kHummingDownTiles;
  static_assert(Tiles == 2);
  const int t = threadIdx.x, lane = t % 32;
  const int expert = a.experts[desc], first_tile = group * Tiles;
  InitCopies(s.ready, 2);
  if (t == 0) {
    const unsigned bar0 = __cvta_generic_to_shared(&s.ready[0]);
    constexpr int w_bytes = (8192 + 512) * Tiles;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar0), "r"(w_bytes) : "memory");
    MappedCopy(s.raw[0], &a.maps.weight, first_tile * 64, expert * 16, bar0);
    MappedCopy(s.groups[0], &a.maps.groups, first_tile * 16, expert * 8, bar0);
  }
  const float ws = reinterpret_cast<const float *>(a.w2s)[expert];
  const unsigned bias = unsigned(int(__float_as_uint(ws) >> 23) - 5) * 0x08080808u;
  const int column = RoutedColumn(t / 32, lane);
  auto expand_tile = [&](auto index, unsigned (&dst)[8][4]) {
    constexpr int tile = decltype(index)::value;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const unsigned words[] = {HummingWord(s.raw[2 * kk] + tile * 512),
                                HummingWord(s.raw[2 * kk + 1] + tile * 512)};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned word = words[j / 2];
        const int channel = GroupLane(column + (j % 2) * 8);
        const unsigned delta = unsigned(s.groups[kk][tile * 64 + channel]) * 0x08080808u - bias;
        const unsigned sign = j % 2 ? Fp4Signs<1>(word) : Fp4Signs<0>(word);
        dst[kk][j] = Prmt((0x14100800u + delta) & ~255u, 0x24201c18u + delta,
                          (word >> (16 * (j % 2))) & 0x7777u) | (sign & 0x80808080u);
      }
      asm volatile("" :: "r"(dst[kk][0]), "r"(dst[kk][1]),
                         "r"(dst[kk][2]), "r"(dst[kk][3]));
    }
  };
  unsigned frag0[8][4];
  WaitCopy(&s.ready[0], 0);
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  expand_tile(cuda::std::integral_constant<int, 0>{}, frag0);
  const float *hs = a.hs;
  asm volatile("griddepcontrol.wait;" : "+l"(hs) : "f"(ws) : "memory");
  if (t == 0) {
    const unsigned bar1 = __cvta_generic_to_shared(&s.ready[1]);
    constexpr int b_bytes = 2 * Rows * 128;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar1), "r"(b_bytes) : "memory");
    const int row = CopyBand ? first_row : 0;
    const CUtensorMap *map = CopyBand ? &a.maps.input8 : &a.maps.input;
    MappedCopy(s.b[0], map, 0, desc * kTileRows + row, bar1);
    MappedCopy(s.b[1], map, 32, desc * kTileRows + row, bar1);
  }
  WaitCopy(&s.ready[1], 0);
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  float acc[Tiles][Rows / 2] = {};
  RowFence(acc[0]);
#pragma unroll
  for (int kk = 0; kk < 8; ++kk)
    RowMmaRS(acc[0], frag0[kk][0], frag0[kk][1], frag0[kk][2], frag0[kk][3],
             NativeDescriptor(s.b[kk / 4]) + (kk % 4) * 2);
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  RowFence(acc[1]);
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    const unsigned words[] = {HummingWord(s.raw[2 * kk] + 512),
                              HummingWord(s.raw[2 * kk + 1] + 512)};
    unsigned f[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned word = words[j / 2];
      const int channel = GroupLane(column + (j % 2) * 8);
      const unsigned delta = unsigned(s.groups[kk][64 + channel]) * 0x08080808u - bias;
      const unsigned sign = j % 2 ? Fp4Signs<1>(word) : Fp4Signs<0>(word);
      f[j] = Prmt((0x14100800u + delta) & ~255u, 0x24201c18u + delta,
                  (word >> (16 * (j % 2))) & 0x7777u) | (sign & 0x80808080u);
    }
    RowMmaRS(acc[1], f[0], f[1], f[2], f[3],
             NativeDescriptor(s.b[kk / 4]) + (kk % 4) * 2);
  }
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  int slot[Rows / 4];
  float xs[Rows / 4];
#pragma unroll
  for (int i = 0; i < Rows / 4; ++i) {
    const int row = first_row + 2 * (lane % 4) + i % 2 + (i / 2) * 8;
    slot[i] = a.slots[desc * kTileRows + row];
    xs[i] = hs[desc * kTileRows + row];
  }
  auto store = [&](int tile) {
#pragma unroll
    for (int j = 0; j < Rows / 2; ++j) {
      const int i = (j / 4) * 2 + j % 2;
      const int row = first_row + AccRow(lane, j);
      const int col = (first_tile + tile) * 64 + column + ((j % 4) / 2) * 8;
      if (slot[i] >= 0)
        a.partial[(row * 7 + slot[i]) * N + col] = acc[tile][j] * (xs[i] * ws);
    }
  };
  if constexpr (Rows == 8) {
    asm volatile("wgmma.wait_group.sync.aligned 1;"
                 : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]) :: "memory");
  } else {
    asm volatile("wgmma.wait_group.sync.aligned 1;"
                 : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]),
                   "+f"(acc[0][4]), "+f"(acc[0][5]), "+f"(acc[0][6]), "+f"(acc[0][7]) :: "memory");
  }
  store(0);
  RowWait(acc[1]);
  store(1);
#elif NEXRT_ROWS >= 16
  constexpr int Rows = Narrow ? 8 : kTileRows;
  constexpr bool CopyBand = Narrow;
  constexpr int N = 4096, Tiles = kHummingDownTiles;
  const int t = threadIdx.x, lane = t % 32;
  const int expert = a.experts[desc], first_tile = group * Tiles;
  InitCopies(&s.ready, 1);
  if (t == 0) {
    const unsigned bar = __cvta_generic_to_shared(&s.ready);
    constexpr int bytes = 8192 * Tiles + 512 * Tiles + 2 * Rows * 128;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(bytes) : "memory");
    MappedCopy(s.raw, &a.maps.weight, first_tile * 64, expert * 16, bar);
    MappedCopy(s.groups, &a.maps.groups, first_tile * 16, expert * 8, bar);
  }
  const float ws = reinterpret_cast<const float *>(a.w2s)[expert];
  int slot[Rows / 4];
#pragma unroll
  for (int i = 0; i < Rows / 4; ++i) {
    const int row = first_row + 2 * (lane % 4) + i % 2 + i / 2 * 8;
    slot[i] = a.slots[desc * kTileRows + row];
  }
  const float *hs = a.hs;
  if constexpr (Rows == 8) {
    asm volatile("griddepcontrol.wait;" : "+l"(hs)
                 : "r"(slot[0]), "r"(slot[1]), "f"(ws) : "memory");
  } else {
#pragma unroll
    for (int i = 0; i < Rows / 4; ++i)
      asm volatile("" :: "r"(slot[i]) : "memory");
    asm volatile("griddepcontrol.wait;" : "+l"(hs) : "f"(ws) : "memory");
  }
  if (t == 0) {
    const unsigned bar = __cvta_generic_to_shared(&s.ready);
    const int row = CopyBand ? first_row : 0;
    const CUtensorMap *map = CopyBand ? &a.maps.input8 : &a.maps.input;
    MappedCopy(s.b[0], map, 0, desc * kTileRows + row, bar);
    MappedCopy(s.b[1], map, 32, desc * kTileRows + row, bar);
  }
  const unsigned bias = unsigned(int(__float_as_uint(ws) >> 23) - 5) * 0x08080808u;
  const int column = RoutedColumn(t / 32, lane);
  float xs[Rows / 4];
#pragma unroll
  for (int i = 0; i < Rows / 4; ++i) {
    const int row = first_row + 2 * (lane % 4) + i % 2 + i / 2 * 8;
    xs[i] = hs[desc * kTileRows + row];
  }
  WaitCopy(&s.ready, 0);
  __syncthreads();
  if (t == 0) {
    const unsigned bar = __cvta_generic_to_shared(&s.ready);
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  float acc[Tiles][Rows / 2] = {};
#pragma unroll
  for (int tile = 0; tile < Tiles; ++tile) {
    RowFence(acc[tile]);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const unsigned words[] = {HummingWord(s.raw[2 * kk] + tile * 512),
                                HummingWord(s.raw[2 * kk + 1] + tile * 512)};
      unsigned frag[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned word = words[j / 2];
        const int channel = GroupLane(column + (j % 2) * 8);
        const unsigned delta = unsigned(s.groups[kk][tile * 64 + channel]) * 0x08080808u - bias;
        const unsigned sign = j % 2 ? Fp4Signs<1>(word) : Fp4Signs<0>(word);
        frag[j] = Prmt((0x14100800u + delta) & ~255u, 0x24201c18u + delta,
                       (word >> (16 * (j % 2))) & 0x7777u) | (sign & 0x80808080u);
      }
      RowMmaRS(acc[tile], frag[0], frag[1], frag[2], frag[3], NativeDescriptor(s.b[kk / 4]) + (kk % 4) * 2);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  }
  if constexpr (Rows == 8) {
    asm volatile("wgmma.wait_group.sync.aligned 1;"
                 : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]) :: "memory");
  } else if constexpr (Rows == 16) {
    asm volatile("wgmma.wait_group.sync.aligned 1;"
                 : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]),
                   "+f"(acc[0][4]), "+f"(acc[0][5]), "+f"(acc[0][6]), "+f"(acc[0][7]) :: "memory");
  } else {
    asm volatile("wgmma.wait_group.sync.aligned 1;"
                 : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]),
                   "+f"(acc[0][4]), "+f"(acc[0][5]), "+f"(acc[0][6]), "+f"(acc[0][7]),
                   "+f"(acc[0][8]), "+f"(acc[0][9]), "+f"(acc[0][10]), "+f"(acc[0][11]) :: "memory");
  }
#pragma unroll
  for (int j = 0; j < Rows / 2; ++j) {
    const int i = j / 4 * 2 + j % 2;
    const int row = first_row + AccRow(lane, j), col = first_tile * 64 + column + (j % 4) / 2 * 8;
    if (slot[i] >= 0)
      a.partial[(row * 7 + slot[i]) * N + col] = acc[0][j] * (xs[i] * ws);
  }
  RowWait(acc[1]);
#pragma unroll
  for (int j = 0; j < Rows / 2; ++j) {
    const int i = j / 4 * 2 + j % 2;
    const int row = first_row + AccRow(lane, j), col = (first_tile + 1) * 64 + column + (j % 4) / 2 * 8;
    if (slot[i] >= 0)
      a.partial[(row * 7 + slot[i]) * N + col] = acc[1][j] * (xs[i] * ws);
  }
#else
  static_assert(NEXRT_ROWS == 6 && !Narrow && kTileRows == 8 && kHummingDownTiles == 2);
  constexpr int Rows = 8, N = 4096, Tiles = 2;
  const int t = threadIdx.x, lane = t % 32;
  const int expert = a.experts[desc], first_tile = group * Tiles;
  InitCopies(s.ready, 2);
  if (t == 0) {
    const unsigned bar0 = __cvta_generic_to_shared(&s.ready[0]);
    constexpr int w_bytes = (8192 + 512) * Tiles;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar0), "r"(w_bytes) : "memory");
    MappedCopy(s.raw[0], &a.maps.weight, first_tile * 64, expert * 16, bar0);
    MappedCopy(s.groups[0], &a.maps.groups, first_tile * 16, expert * 8, bar0);
  }
  const float ws = reinterpret_cast<const float *>(a.w2s)[expert];
  const unsigned bias = unsigned(int(__float_as_uint(ws) >> 23) - 5) * 0x08080808u;
  const int column = RoutedColumn(t / 32, lane);
  unsigned frag0[8][4];
  WaitCopy(&s.ready[0], 0);
  __syncthreads();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    const unsigned words[] = {HummingWord(s.raw[2 * kk]),
                              HummingWord(s.raw[2 * kk + 1])};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned word = words[j / 2];
      const int channel = GroupLane(column + (j % 2) * 8);
      const unsigned delta = unsigned(s.groups[kk][channel]) * 0x08080808u - bias;
      const unsigned sign = j % 2 ? Fp4Signs<1>(word) : Fp4Signs<0>(word);
      frag0[kk][j] = Prmt((0x14100800u + delta) & ~255u, 0x24201c18u + delta,
                          (word >> (16 * (j % 2))) & 0x7777u) | (sign & 0x80808080u);
    }
    asm volatile("" :: "r"(frag0[kk][0]), "r"(frag0[kk][1]),
                       "r"(frag0[kk][2]), "r"(frag0[kk][3]));
  }
  asm volatile("griddepcontrol.wait;" :: "f"(ws) : "memory");
  if (t == 0) {
    const unsigned bar1 = __cvta_generic_to_shared(&s.ready[1]);
    constexpr int b_bytes = 2 * Rows * 128;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar1), "r"(b_bytes) : "memory");
    MappedCopy(s.b[0], &a.maps.input, 0, desc * kTileRows, bar1);
    MappedCopy(s.b[1], &a.maps.input, 32, desc * kTileRows, bar1);
  }
  WaitCopy(&s.ready[1], 0);
  __syncthreads();
  if (t < 2) {
    const unsigned bar = __cvta_generic_to_shared(&s.ready[t]);
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  float acc[Tiles][Rows / 2] = {};
  RowFence(acc[0]);
#pragma unroll
  for (int kk = 0; kk < 8; ++kk)
    RowMmaRS(acc[0], frag0[kk][0], frag0[kk][1], frag0[kk][2], frag0[kk][3],
             NativeDescriptor(s.b[kk / 4]) + (kk % 4) * 2);
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  const unsigned bias1 = unsigned(int(__float_as_uint(ws) >> 23) - 5) * 0x08080808u;
  RowFence(acc[1]);
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    const unsigned words[] = {HummingWord(s.raw[2 * kk] + 512),
                              HummingWord(s.raw[2 * kk + 1] + 512)};
    unsigned f[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned word = words[j / 2];
      const int channel = GroupLane(column + (j % 2) * 8);
      const unsigned delta = unsigned(s.groups[kk][64 + channel]) * 0x08080808u - bias1;
      const unsigned sign = j % 2 ? Fp4Signs<1>(word) : Fp4Signs<0>(word);
      f[j] = Prmt((0x14100800u + delta) & ~255u, 0x24201c18u + delta,
                  (word >> (16 * (j % 2))) & 0x7777u) | (sign & 0x80808080u);
    }
    RowMmaRS(acc[1], f[0], f[1], f[2], f[3],
             NativeDescriptor(s.b[kk / 4]) + (kk % 4) * 2);
  }
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  const float *hs = a.hs;
  asm volatile("" : "+l"(hs) :: "memory");
  int slot[Rows / 4];
  float xs[Rows / 4];
#pragma unroll
  for (int i = 0; i < Rows / 4; ++i) {
    const int row = 2 * (lane % 4) + i % 2 + (i / 2) * 8;
    slot[i] = a.slots[desc * kTileRows + row];
    xs[i] = hs[desc * kTileRows + row];
  }
  auto store = [&](int tile) {
#pragma unroll
    for (int j = 0; j < Rows / 2; ++j) {
      const int i = (j / 4) * 2 + j % 2;
      const int row = AccRow(lane, j);
      const int col = (first_tile + tile) * 64 + column + ((j % 4) / 2) * 8;
      if (slot[i] >= 0)
        a.partial[(row * 7 + slot[i]) * N + col] = acc[tile][j] * (xs[i] * ws);
    }
  };
  asm volatile("wgmma.wait_group.sync.aligned 1;"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]) :: "memory");
  store(0);
  RowWait(acc[1]);
  store(1);
#endif
}
__device__ __forceinline__ void HummingDown(const ExpertKernelArgs &a, int desc,
                                           int group, HummingDownMemory &s) {
  if constexpr (kRows >= 16) {
    const int first = HummingActiveBand(HummingActiveRows(a, desc, threadIdx.x % 32));
    if (first >= 0) {
      HummingDownTile<true>(a, desc, group, s, first);
      return;
    }
  }
  HummingDownTile<false>(a, desc, group, s, 0);
}

#if NEXRT_ROWS == 6 || NEXRT_ROWS == 8
__global__ __launch_bounds__(128, 7) void ExpertL2(const __grid_constant__ ExpertKernelArgs a) {
#elif NEXRT_ROWS == 16
__global__ __launch_bounds__(128, 8) void ExpertL2(const __grid_constant__ ExpertKernelArgs a) {
#elif NEXRT_ROWS >= 12
__global__ __launch_bounds__(128, 6) void ExpertL2(const __grid_constant__ ExpertKernelArgs a) {
#else
__global__ __launch_bounds__(128) void ExpertL2(const __grid_constant__ ExpertKernelArgs a) {
#endif
  NEXRT_PDL_TRIGGER();
  __shared__ union { HummingDownMemory routed; SharedDownMemory shared; } workspace;
  const int groups = 64 / kHummingDownTiles, count = 64 + a.plan->experts * groups;
  for (int job = blockIdx.x; job < count; job += gridDim.x) {
    if (job < 64) {
      SharedDown(a, job, workspace.shared);
    } else
      HummingDown(a, (job - 64) / groups, (job - 64) % groups, workspace.routed);
    if (job + gridDim.x < count)
      __syncthreads();
  }
}
