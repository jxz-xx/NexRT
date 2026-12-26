// Minimal CUDA compatibility for the vendored SGLang top-k device code.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>
#define SGL_DEVICE __device__ __forceinline__
#define SGL_CUDA_ARCH 900
namespace sglang {
namespace device {
constexpr uint32_t kWarpSize = 32;
using fp16x2_t = __half2;
using fp32x2_t = float2;
template <typename T> SGL_DEVICE T cast(__half2 value) { return __half22float2(value); }
template <typename T> SGL_DEVICE T div_ceil(T a, T b) { return (a + b - 1) / b; }
template <bool Enabled> SGL_DEVICE void PDLWaitPrimary() { static_assert(!Enabled); }
template <typename T, size_t N> struct alignas(sizeof(T) * N) AlignedVector {
  T data[N];
  SGL_DEVICE T& operator[](size_t i) { return data[i]; }
  SGL_DEVICE const T& operator[](size_t i) const { return data[i]; }
  SGL_DEVICE void load(const T* p, size_t i) { *this = reinterpret_cast<const AlignedVector*>(p)[i]; }
  SGL_DEVICE void store(T* p, size_t i) const { reinterpret_cast<AlignedVector*>(p)[i] = *this; }
  SGL_DEVICE void fill(T v) { for (size_t i=0; i<N; ++i) data[i]=v; }
};
namespace warp {
SGL_DEVICE uint32_t reduce_sum(uint32_t v) { return __reduce_add_sync(0xffffffffu, v); }
SGL_DEVICE uint32_t inclusive_sum(uint32_t v, uint32_t lane) {
  for (int offset=1; offset<32; offset*=2) {
    const uint32_t other=__shfl_up_sync(0xffffffffu,v,offset);
    if (lane>=offset) v+=other;
  }
  return v;
}
}
}
}
