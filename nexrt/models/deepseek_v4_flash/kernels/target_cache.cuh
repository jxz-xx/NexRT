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
// Included inside nexrt::dsv4_flash; control Position=0, Count=6.
// Per layer: ring, speculative window, past_u/g, u/g, ape,
// past_iu/ig, iu/ig, iape. Compressed rows above floor(new_position / ratio)
// remain invisible; the next verify overwrites them before they become visible.
__global__ void CommitTarget(const int64_t *c, const uintptr_t *table) {
  c += blockIdx.z * 16;
  table += blockIdx.z * 43 * 12;
  const int layer = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
  if (row >= c[6])
    return;
  const auto *p = table + layer * 12;
  const int pos = int(c[0]) + row;
  auto *ring = reinterpret_cast<BF *>(p[0]);
  const auto *window = reinterpret_cast<const BF *>(p[1]);
  if (t < 64)
    reinterpret_cast<uint4 *>(ring + (pos % 128) * 512)[t] =
        reinterpret_cast<const uint4 *>(window + (127 + row) * 512)[t];
  if (layer < 2)
    return;
  const int ratio = layer % 2 == 0 ? 4 : 128;
  const int width = ratio == 4 ? 1024 : 512, history = ratio == 4 ? 16 : 128;
  for (int which = 0; which < (ratio == 4 ? 2 : 1); ++which) {
    const int offset = which ? 7 : 2, dim = which ? 256 : width;
    auto *pu = reinterpret_cast<float *>(p[offset]);
    auto *pg = reinterpret_cast<float *>(p[offset + 1]);
    const auto *u = reinterpret_cast<const float *>(p[offset + 2]);
    const auto *g = reinterpret_cast<const float *>(p[offset + 3]);
    const auto *ape = reinterpret_cast<const float *>(p[offset + 4]);
    for (int f = t; f < dim; f += 256) {
      pu[(pos % history) * dim + f] = u[row * dim + f];
      pg[(pos % history) * dim + f] =
          g[row * dim + f] + ape[(pos % ratio) * dim + f];
    }
  }
}

#if NEXRT_ROWS == 8
// Tree commit table has 20 pointers per layer:
// 0..11: identical to CommitTarget
// 12: cache, 13: icache, 14: ik_payload, 15: ik_scale
// 16: br_cache, 17: br_icache, 18: br_ik_payload, 19: br_ik_scale
__global__ void CommitTargetTree(const int64_t *c, const uintptr_t *table,
                                 const int *tree_meta) {
  c += blockIdx.z * 16;
  table += blockIdx.z * 43 * 20;
  tree_meta += blockIdx.z * 4;
  const int layer = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
  const int accepted = int(c[6]);
  if (row >= accepted)
    return;
  const int row_map = tree_meta[2];
  const int src_row = row_map ? ((row_map >> (4 * row)) & 0xf) : row;
  const auto *p = table + layer * 20;
  const int start = int(c[0]);
  const int pos = start + row;
  auto *ring = reinterpret_cast<BF *>(p[0]);
  const auto *window = reinterpret_cast<const BF *>(p[1]);
  if (t < 64)
    reinterpret_cast<uint4 *>(ring + (pos % 128) * 512)[t] =
        reinterpret_cast<const uint4 *>(window + (127 + src_row) * 512)[t];
  if (layer < 2)
    return;
  const int ratio = layer % 2 == 0 ? 4 : 128;
  if (ratio == 4 && row == 0 && row_map != 0) {
    const int j_br = tree_meta[3];
    if (j_br >= 0 && 4 * (j_br + 1) <= start + accepted) {
      auto *cache = reinterpret_cast<BF *>(p[12]);
      auto *icache = reinterpret_cast<float *>(p[13]);
      auto *ik_payload = reinterpret_cast<uint8_t *>(p[14]);
      auto *ik_scale = reinterpret_cast<float *>(p[15]);
      const auto *br_cache = reinterpret_cast<const BF *>(p[16]);
      const auto *br_icache = reinterpret_cast<const float *>(p[17]);
      const auto *br_ik_payload = reinterpret_cast<const uint8_t *>(p[18]);
      const auto *br_ik_scale = reinterpret_cast<const float *>(p[19]);
      for (int i = t; i < 512; i += 256)
        cache[j_br * 512 + i] = br_cache[i];
      if (t < 128) {
        icache[j_br * 128 + t] = br_icache[t];
        ik_payload[j_br * 128 + t] = br_ik_payload[t];
      }
      if (t == 0)
        ik_scale[j_br] = br_ik_scale[0];
    }
  }
  const int width = ratio == 4 ? 1024 : 512, history = ratio == 4 ? 16 : 128;
  for (int which = 0; which < (ratio == 4 ? 2 : 1); ++which) {
    const int offset = which ? 7 : 2, dim = which ? 256 : width;
    auto *pu = reinterpret_cast<float *>(p[offset]);
    auto *pg = reinterpret_cast<float *>(p[offset + 1]);
    const auto *u = reinterpret_cast<const float *>(p[offset + 2]);
    const auto *g = reinterpret_cast<const float *>(p[offset + 3]);
    const auto *ape = reinterpret_cast<const float *>(p[offset + 4]);
    for (int f = t; f < dim; f += 256) {
      pu[(pos % history) * dim + f] = u[src_row * dim + f];
      pg[(pos % history) * dim + f] =
          g[src_row * dim + f] + ape[(pos % ratio) * dim + f];
    }
  }
}
#endif

