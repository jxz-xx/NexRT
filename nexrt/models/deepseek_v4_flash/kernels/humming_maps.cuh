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

// Host setup only. Capture copies the aligned TMA descriptor sets by value into
// their kernel node parameters. The C++ host keeps no pointer-keyed cache.
namespace nexrt::dsv4_flash {
static int EncodeHummingMap(CUtensorMap *map, const void *base, CUtensorMapDataType type,
                            cuuint64_t width, cuuint64_t height, cuuint64_t byte_stride,
                            cuuint32_t columns, cuuint32_t rows, CUtensorMapSwizzle swizzle) {
  static const auto encode = [] {
    void *driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    return driver ? reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(
                        dlsym(driver, "cuTensorMapEncodeTiled")) : nullptr;
  }();
  if (!encode)
    return CUDA_ERROR_NOT_SUPPORTED;
  const cuuint64_t dims[2] = {width, height}, strides[1] = {byte_stride};
  const cuuint32_t tile[2] = {columns, rows}, step[2] = {1, 1};
  return encode(map, type, 2, const_cast<void *>(base), dims, strides, tile, step,
                CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
static int PrepareExpertMaps(HummingTileMaps &maps, const uint8_t *weight, const uint8_t *groups,
                             const uint8_t *input, bool up) {
  const int n = up ? 512 : 4096, k = up ? 4096 : 256;
  const int tiles = up ? 1 : kHummingDownTiles;
  // A 64-bit element lets the down map cover adjacent N64 tiles in one box.
  const auto type = up ? CU_TENSOR_MAP_DATA_TYPE_UINT32 : CU_TENSOR_MAP_DATA_TYPE_UINT64;
  constexpr bool split_down = (kRows == 4);
  int rc = EncodeHummingMap(&maps.weight, weight, type, up ? 2*n : n, 256*k/16,
      n*8, up ? 128 : 64*tiles, up ? 8 : (split_down ? 8 : 16), CU_TENSOR_MAP_SWIZZLE_NONE);
  if (!rc)
    rc = EncodeHummingMap(&maps.groups, groups, CU_TENSOR_MAP_DATA_TYPE_UINT32,
        n/4, 256*k/32, n, 16*tiles, up ? 4 : (split_down ? 4 : 8), CU_TENSOR_MAP_SWIZZLE_NONE);
  if (!rc)
    rc = EncodeHummingMap(&maps.input, input, CU_TENSOR_MAP_DATA_TYPE_UINT32,
        k/4, up ? kTileRows : kMaxRouted*kTileRows, k, 32, kTileRows, CU_TENSOR_MAP_SWIZZLE_128B);
  if (!rc && kRows >= 12)
    rc = EncodeHummingMap(&maps.input8, input, CU_TENSOR_MAP_DATA_TYPE_UINT32,
        k/4, up ? kTileRows : kMaxRouted*kTileRows, k, 32, 8, CU_TENSOR_MAP_SWIZZLE_128B);
#if NEXRT_ROWS == 12 || NEXRT_ROWS == 16 || NEXRT_ROWS == 18
  if (!rc && up)
    rc = EncodeHummingMap(&maps.weight_pair, weight, CU_TENSOR_MAP_DATA_TYPE_UINT32,
        1024, 256 * 256, 4096, 128, 16, CU_TENSOR_MAP_SWIZZLE_NONE);
  if (!rc && up)
    rc = EncodeHummingMap(&maps.groups_pair, groups, CU_TENSOR_MAP_DATA_TYPE_UINT32,
        128, 256 * 128, 512, 16, 8, CU_TENSOR_MAP_SWIZZLE_NONE);
#endif
  return rc;
}
}
extern "C" int ExpertMapBytes() { return sizeof(nexrt::dsv4_flash::HummingMaps); }
extern "C" int ExpertPrepareMaps(const nexrt::dsv4_flash::ExpertArgs *a,
                                 nexrt::dsv4_flash::HummingMaps *maps) {
  using namespace nexrt::dsv4_flash;
  const int rc = PrepareExpertMaps(maps->up, a->w1, a->g1, a->rx, true);
  return rc ? rc : PrepareExpertMaps(maps->down, a->w2, a->g2, a->hq, false);
}
