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

#include "m8_ops.cuh"

using namespace nexrt::dsv4_flash;
using BF = __nv_bfloat16;

static int LaunchMoeFront(bool after_router, const BF *x, const float *logits, const float *bias,
             const int *table, const int64_t *tokens, int *indices,
             float *weights, float *scores, int *status, int *experts,
             int *slots, ExpertPlan *plan, uint8_t *xq, uint8_t *xs,
             uint8_t *rxq, float *rxs, int capacity, int hash,
             cudaStream_t stream) {
  constexpr int front_threads = (kRows == 4 || kRows == 6) ? (128 * kRows) : (kRows >= 16 ? 256 : 128);
  const int front_ctas = (kRows == 4 || kRows == 6)
      ? (1 + (xq ? 32 : 0) + kRows)
      : (kRows >= 16)
            ? ((xq ? 18 : 2) * kRows)
            : (kRows == 12)
                  ? ((xq ? 34 : 2) * kRows)
                  : (xq ? ((kTileRows + 33 * kRows + 7) / 8 * 8)
                        : ((kTileRows + kRows + 7) / 8 * 8));
  cudaLaunchConfig_t config{};
  config.gridDim = front_ctas;
  config.blockDim = front_threads;
  config.stream = stream;
  cudaLaunchAttribute pdl{};
  // Compact quantization roles also run before the logits are ready. The
  // router acquires the normalized input and releases it before triggering
  // this front. A standalone caller may instead have a PDL producer of x.
  if (kRows > 6 || after_router) {
    pdl.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &pdl;
    config.numAttrs = 1;
  }
#if NEXRT_ROWS >= 16
  const auto kernel = after_router
      ? (hash ? Dsv4M8MoeFrontKernel<true, true> : Dsv4M8MoeFrontKernel<false, true>)
      : (hash ? Dsv4M8MoeFrontKernel<true, false> : Dsv4M8MoeFrontKernel<false, false>);
  const auto rc = cudaLaunchKernelEx(&config, kernel,
                                     x, logits, bias, table, tokens, indices, weights, scores, status, experts,
                                     slots, plan, xq, xs, rxq, rxs, capacity);
  if (rc != cudaSuccess) return rc;
#else
  const auto rc = cudaLaunchKernelEx(&config, hash ? Dsv4M8MoeFrontKernel<true> : Dsv4M8MoeFrontKernel<false>,
                                     x, logits, bias, table, tokens, indices, weights, scores, status, experts,
                                     slots, plan, xq, xs, rxq, rxs, capacity);
  if (rc != cudaSuccess) return rc;
  if constexpr (kRows > 12)
    NEXRT_LAUNCH_PDL((Dsv4BatchPlan), (1), (kMaxRouted >= 128 ? 256 : 128), (0), (stream), indices, experts, slots, plan, capacity);
#endif
  return cudaGetLastError();
}

extern "C" int MoeHummingFront(const BF *x, const float *logits, const float *bias,
             const int *table, const int64_t *tokens, int *indices,
             float *weights, float *scores, int *status, int *experts,
             int *slots, ExpertPlan *plan, uint8_t *xq, uint8_t *xs,
             uint8_t *rxq, float *rxs, int capacity, int hash,
             cudaStream_t stream) {
  return LaunchMoeFront(false, x, logits, bias, table, tokens, indices, weights, scores, status, experts, slots, plan,
                        xq, xs, rxq, rxs, capacity, hash, stream);
}

extern "C" int MoeHummingFrontAfterRouter(const BF *x, const float *logits, const float *bias,
             const int *table, const int64_t *tokens, int *indices,
             float *weights, float *scores, int *status, int *experts,
             int *slots, ExpertPlan *plan, uint8_t *xq, uint8_t *xs,
             uint8_t *rxq, float *rxs, int capacity, int hash,
             cudaStream_t stream) {
  return LaunchMoeFront(true, x, logits, bias, table, tokens, indices, weights, scores, status, experts, slots, plan,
                        xq, xs, rxq, rxs, capacity, hash, stream);
}

extern "C" {
int Reset(int *status, cudaStream_t stream) {
  Dsv4M8ResetKernel<<<1, 1, 0, stream>>>(status);
  return cudaGetLastError();
}
int Router(const BF *x, const BF *weight, float *out, int *status, cudaStream_t stream) {
  if (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(weight)) & 15) == 0) {
    NEXRT_LAUNCH_PDL((Dsv4M8RouterKernel<true>), (128), (128), (0), (stream),
                       x, weight, out, status, static_cast<const int64_t *>(nullptr), 6);
    return cudaGetLastError();
  }
  NEXRT_LAUNCH_PDL((Dsv4M8RouterKernel<false>), (128), (128), (0), (stream), x, weight, out, status, static_cast<const int64_t *>(nullptr), 6);
  return cudaGetLastError();
}
int RouterBatched(const BF *x, const BF *weight, float *out, int *status,
                  const int64_t *control, int live_per_request, cudaStream_t stream) {
  if constexpr (kRows != 18 && kRows != 24) return cudaErrorInvalidValue;
  if (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(weight)) & 15) == 0) {
    NEXRT_LAUNCH_PDL((Dsv4M8RouterKernel<true>), (128), (128), (0), (stream),
                       x, weight, out, status, control, live_per_request);
    return cudaGetLastError();
  }
  NEXRT_LAUNCH_PDL((Dsv4M8RouterKernel<false>), (128), (128), (0), (stream),
                     x, weight, out, status, control, live_per_request);
  return cudaGetLastError();
}
int Quantize(const BF *x, uint8_t *q, uint8_t *scales, int k, int rows,
             cudaStream_t stream) {
  if (k == 12288 && (rows == 1 || rows == 4 || rows == 6 || rows == 8 || rows == 12 || rows == 16 || rows == 18 || rows == 24))
    Dsv4M8QuantizeKernel<12288><<<dim3(rows, 96), 128, 0, stream>>>(x, q, scales);
  else if (k == 4096 && (rows == 1 || rows == 4 || rows == 6 || rows == 8 || rows == 12 || rows == 16 || rows == 18 || rows == 24))
    Dsv4M8QuantizeKernel<4096><<<dim3(rows, 32), 128, 0, stream>>>(x, q, scales);
  else if (k == 1024 && (rows == 1 || rows == 4 || rows == 6 || rows == 8 || rows == 12 || rows == 16 || rows == 18 || rows == 24))
    Dsv4M8QuantizeKernel<1024><<<dim3(rows, 8), 128, 0, stream>>>(x, q, scales);
  else if (k == 256 && ((rows == 1 || rows == 4 || rows == 6 || rows == 8 || rows == 12 || rows == 16 || rows == 18 || rows == 24) || rows == 384))
    Dsv4M8QuantizeKernel<256><<<dim3(rows, 2), 128, 0, stream>>>(x, q, scales);
  else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}
int HcProject(const BF *x, const float *fn, float *parts, float *sqrsum,
              cudaStream_t stream) {
  if constexpr (kRows > 8) return cudaErrorNotSupported;
  HcNativeProject<<<dim3(HC_FFN_SPLITS, 3), 128, 0, stream>>>(x, fn, parts,
                                                              sqrsum);
  return cudaGetLastError();
}
int HcMerge(const float *parts, const float *sqrsum, const float *scale,
            const float *base, const BF *x, float *pre, float *post,
            float *comb, float *mixes, float *inv, BF *raw,
            float *output_sqrsum, int draft, cudaStream_t stream) {
  if constexpr (kRows > 8) return cudaErrorNotSupported;
  if (draft)
    Dsv4M8HcMergeKernel<true><<<dim3(kRows, 34), 128, 0, stream>>>(
        parts, sqrsum, scale, base, x, pre, post, comb, mixes, inv, raw,
        output_sqrsum);
  else
    Dsv4M8HcMergeKernel<false><<<dim3(kRows, 34), 128, 0, stream>>>(
        parts, sqrsum, scale, base, x, pre, post, comb, mixes, inv, raw,
        output_sqrsum);
  return cudaGetLastError();
}

#if NEXRT_ROWS == 4 || NEXRT_ROWS == 6
int HcPackWeights(const float *fn, uint4 *packed, cudaStream_t stream) {
  HcPackProjectWeights<<<dim3(HC_FFN_SPLITS, 3), 128, 0, stream>>>(fn, packed);
  return cudaGetLastError();
}

int HcPackedConfigure(int *ok, cudaStream_t) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(HC_FFN_SPLITS + 8 * kRows);
  config.blockDim = dim3(128);
  *ok = 1;
  for (auto kernel : {Dsv4M8HcReduceKernel<true, true, true>,
                      Dsv4M8HcReduceKernel<false, true, true>,
                      Dsv4M8HcReduceKernel<true, false, true>,
                      Dsv4M8HcReduceKernel<false, false, true>}) {
    int active = 0;
    const auto rc = cudaOccupancyMaxActiveClusters(&active, kernel, &config);
    if (rc) return rc;
    if (active < config.gridDim.x / 8) *ok = 0;
  }
  return cudaSuccess;
}

int HcPackedReduce(const BF *x, const float *fn, float *parts, float *input_sqrsum,
             const float *scale, const float *base, float *pre, float *post,
             float *comb, float *mixes, float *inv, BF *raw,
             float *output_sqrsum, const BF *norm, BF *out, uint8_t *q,
             uint8_t *scales, int *sync, int flags, cudaStream_t stream) {
  float *stage = (flags & 2) ? comb : nullptr;
  const auto kernel = flags & 4
      ? (flags & 1 ? Dsv4M8HcReduceKernel<true, true, true> : Dsv4M8HcReduceKernel<false, true, true>)
      : (flags & 1 ? Dsv4M8HcReduceKernel<true, false, true> : Dsv4M8HcReduceKernel<false, false, true>);
  return NEXRT_LAUNCH_PDL((kernel), (HC_FFN_SPLITS + 8 * kRows), (128), (0), (stream),
      x, fn, parts, input_sqrsum, scale, base, pre, post, stage, mixes, inv,
      raw, output_sqrsum, norm, out, q, scales, sync);
}
#endif

// Fused target mHC reduce (project + merge + norm[+quant]) in one launch.
int HcReduceConfigure(int *ok, cudaStream_t) {
  int dev = 0, sm = 0, quantized = 0, plain = 0;
  auto rc = cudaGetDevice(&dev);
  if (!rc)
    rc = cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
#if NEXRT_ROWS >= 12 || NEXRT_ROWS == 8 || NEXRT_ROWS == 6 || NEXRT_ROWS == 4
  // Brief v42: all clusters of 8 must be resident at once (barrier A waits on
  // CTAs of other clusters); 24 project clusters plus one per live row.
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(kHcReduceCtas);
  config.blockDim = dim3(128);
  if (!rc)
    rc = cudaOccupancyMaxActiveClusters(&quantized, Dsv4M8HcReduceKernel<true>,
                                        &config);
  if (!rc)
    rc = cudaOccupancyMaxActiveClusters(&plain, Dsv4M8HcReduceKernel<false>,
                                        &config);
  if (rc)
    return rc;
  (void)sm;
  *ok = (quantized < plain ? quantized : plain) >= kHcReduceCtas / 8;
#else
  if (!rc)
    rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &quantized, Dsv4M8HcReduceKernel<true>, 128, 0);
  if (!rc)
    rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &plain, Dsv4M8HcReduceKernel<false>, 128, 0);
  if (rc)
    return rc;
  // Every CTA waits on others, so all must be resident at once.
  *ok = sm * (quantized < plain ? quantized : plain) >= kHcReduceCtas;
#endif
  return cudaSuccess;
}
// Brief v45: jobs 0 and 33 of the fused reduce, launched on a second captured stream.
int HcCombPost(const float *parts, const float *input_sqrsum,
               const float *scale, const float *base, float *pre, float *post,
               float *comb, float *mixes, float *inv, BF *raw,
               float *output_sqrsum, cudaStream_t stream) {
#if NEXRT_ROWS >= 12 || NEXRT_ROWS == 8 || NEXRT_ROWS == 6 || NEXRT_ROWS == 4
  Dsv4M8HcCombPostKernel<<<2 * kRows, 128, 0, stream>>>(parts, input_sqrsum, scale,
                                                  base, pre, post, comb, mixes,
                                                  inv, raw, output_sqrsum);
#endif
  return cudaGetLastError();
}
int HcReduce(const BF *x, const float *fn, float *parts, float *input_sqrsum,
             const float *scale, const float *base, float *pre, float *post,
             float *comb, float *mixes, float *inv, BF *raw,
             float *output_sqrsum, const BF *norm, BF *out, uint8_t *q,
             uint8_t *scales, int *sync, int quantize, cudaStream_t stream) {
  // BS1 (M4/M6): PDL launch, scheduled once the preceding exchange has passed
  // its own wait; the kernel waits (griddepcontrol.wait) before its first read
  // of x and loads its immutable project weights first. Wider batches keep
  // the plain launch (measured slower with PDL: larger co-resident grids);
  // griddepcontrol.wait is then a no-op.
  if constexpr (kRows > 6) {
    if (quantize)
      Dsv4M8HcReduceKernel<true><<<kHcReduceCtas, 128, 0, stream>>>(
          x, fn, parts, input_sqrsum, scale, base, pre, post, comb, mixes, inv,
          raw, output_sqrsum, norm, out, q, scales, sync);
    else
      Dsv4M8HcReduceKernel<false><<<kHcReduceCtas, 128, 0, stream>>>(
          x, fn, parts, input_sqrsum, scale, base, pre, post, comb, mixes, inv,
          raw, output_sqrsum, norm, out, nullptr, nullptr, sync);
    return cudaGetLastError();
  }
  if (quantize)
    NEXRT_LAUNCH_PDL((Dsv4M8HcReduceKernel<true>), (kHcReduceCtas), (128), (0), (stream),
        x, fn, parts, input_sqrsum, scale, base, pre, post, comb, mixes, inv,
        raw, output_sqrsum, norm, out, q, scales, sync);
  else
    NEXRT_LAUNCH_PDL((Dsv4M8HcReduceKernel<false>), (kHcReduceCtas), (128), (0), (stream),
        x, fn, parts, input_sqrsum, scale, base, pre, post, comb, mixes, inv,
        raw, output_sqrsum, norm, out, static_cast<uint8_t *>(nullptr),
        static_cast<uint8_t *>(nullptr), sync);
  return cudaGetLastError();
}

int HcDraftReduceConfigure(int *ok, cudaStream_t) {
  int dev = 0, sm = 0, quantized = 0, plain = 0;
  auto rc = cudaGetDevice(&dev);
  if (!rc)
    rc = cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
#if NEXRT_ROWS >= 12 || NEXRT_ROWS == 8 || NEXRT_ROWS == 6 || NEXRT_ROWS == 4
  // Brief v42: all clusters of 8 must be resident at once (barrier A waits on
  // CTAs of other clusters); 24 project clusters plus one per live row.
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(kHcReduceCtas);
  config.blockDim = dim3(128);
  if (!rc)
    rc = cudaOccupancyMaxActiveClusters(&quantized, Dsv4M8HcReduceKernel<true, true>,
                                        &config);
  if (!rc)
    rc = cudaOccupancyMaxActiveClusters(&plain, Dsv4M8HcReduceKernel<false, true>,
                                        &config);
  if (rc)
    return rc;
  (void)sm;
  *ok = (quantized < plain ? quantized : plain) >= kHcReduceCtas / 8;
#else
  if (!rc)
    rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &quantized, Dsv4M8HcReduceKernel<true, true>, 128, 0);
  if (!rc)
    rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &plain, Dsv4M8HcReduceKernel<false, true>, 128, 0);
  if (rc)
    return rc;
  *ok = sm * (quantized < plain ? quantized : plain) >= kHcReduceCtas;
#endif
  return cudaSuccess;
}
int HcDraftReduce(const BF *x, const float *fn, float *parts,
                  float *input_sqrsum, const float *scale, const float *base,
                  float *pre, float *post, float *comb, float *mixes, float *inv,
                  BF *raw, float *output_sqrsum, const BF *norm, BF *out,
                  uint8_t *q, uint8_t *scales, int *sync, int quantize,
                  cudaStream_t stream) {
  if constexpr (kRows == 4 || kRows == 6) {
    if (quantize)
      NEXRT_LAUNCH_PDL((Dsv4M8HcReduceKernel<true, true>), (kHcReduceCtas), (128), (0), (stream),
          x, fn, parts, input_sqrsum, scale, base, pre, post, comb, mixes, inv,
          raw, output_sqrsum, norm, out, q, scales, sync);
    else
      NEXRT_LAUNCH_PDL((Dsv4M8HcReduceKernel<false, true>), (kHcReduceCtas), (128), (0), (stream),
          x, fn, parts, input_sqrsum, scale, base, pre, post, comb, mixes, inv,
          raw, output_sqrsum, norm, out, static_cast<uint8_t *>(nullptr),
          static_cast<uint8_t *>(nullptr), sync);
    return cudaGetLastError();
  }
  if (quantize)
    Dsv4M8HcReduceKernel<true, true><<<kHcReduceCtas, 128, 0, stream>>>(
        x, fn, parts, input_sqrsum, scale, base, pre, post, comb, mixes, inv,
        raw, output_sqrsum, norm, out, q, scales, sync);
  else
    Dsv4M8HcReduceKernel<false, true><<<kHcReduceCtas, 128, 0, stream>>>(
        x, fn, parts, input_sqrsum, scale, base, pre, post, comb, mixes, inv,
        raw, output_sqrsum, norm, out, nullptr, nullptr, sync);
  return cudaGetLastError();
}

int HcNorm(const BF *raw, const float *sqrsum, const BF *norm, BF *out,
           cudaStream_t stream) {
  Dsv4M8HcNormKernel<false><<<dim3(kRows, 16), 256, 0, stream>>>(
      raw, sqrsum, norm, out, nullptr, nullptr);
  return cudaGetLastError();
}

int HcNormQuant(const BF *raw, const float *sqrsum, const BF *norm, BF *out,
                uint8_t *q, uint8_t *scales, cudaStream_t stream) {
  Dsv4M8HcNormKernel<true>
      <<<dim3(kRows, 16), 256, 0, stream>>>(raw, sqrsum, norm, out, q, scales);
  return cudaGetLastError();
}

int HcDraftNormPartials(const BF *raw, const float *sqrsum, const BF *norm,
                       BF *out, uint8_t *q, uint8_t *scales, int quantize,
                       cudaStream_t stream) {
  if (quantize)
    Dsv4M8HcNormKernel<true, true><<<dim3(kRows, 16), 256, 0, stream>>>(
        raw, sqrsum, norm, out, q, scales);
  else
    Dsv4M8HcNormKernel<false, true><<<dim3(kRows, 16), 256, 0, stream>>>(
        raw, sqrsum, norm, out, nullptr, nullptr);
  return cudaGetLastError();
}

int HcHeadProject(const BF *x, const float *fn, float *parts,
                  cudaStream_t stream) {
  Dsv4M8HcProjectKernel<4, 2048, false>
      <<<dim3(1, 8), kTileRows * 32, 0, stream>>>(x, fn, parts, nullptr);
  return cudaGetLastError();
}
int HcHeadScale(const BF *x, float *inv, cudaStream_t stream) {
  Dsv4M8HcScaleKernel<<<kRows, 256, 0, stream>>>(x, inv);
  return cudaGetLastError();
}
int HcHeadMix(const float *parts, const float *inv, const float *scale,
              const float *base, float *pre, cudaStream_t stream) {
  Dsv4M8HcHeadMixKernel<<<kRows, 32, 0, stream>>>(parts, inv, scale, base, pre);
  return cudaGetLastError();
}
int HcHeadNorm(const BF *x, const float *pre, const BF *norm, BF *raw, BF *out,
               cudaStream_t stream) {
  Dsv4M8HcHeadNormKernel<<<kRows, 256, 0, stream>>>(x, pre, norm, raw, out);
  return cudaGetLastError();
}
int HcPost(const BF *out, const BF *residual, const float *post,
           const float *comb, BF *result, cudaStream_t stream) {
  NEXRT_LAUNCH_PDL((Dsv4M8HcPostKernel), (dim3(kRows, 4, 16)), (256), (0), (stream), out, residual, post,
                                                         comb, result);
  return cudaGetLastError();
}
int EmbedPeers(const BF *const *shards, const int64_t *ids, BF *out, int *status,
               cudaStream_t stream) {
  Dsv4M8EmbedKernel<<<dim3(kTileRows, 16), 256, 0, stream>>>(shards, ids, out, status);
  return cudaGetLastError();
}
int GatherLogitsBf16(const float *local, float *out, cudaStream_t stream) {
  Dsv4M8GatherLogitsKernel<true>
      <<<dim3(8, kRows, 64), 256, 0, stream>>>(local, out);
  return cudaGetLastError();
}
}
