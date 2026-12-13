// utils.cuh -- shared helpers for the BLASST HIP kernels (gfx90a / CDNA2).
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

static constexpr float kLog2e = 1.4426950408889634f;
static constexpr float kNegInfF = -INFINITY;

typedef short v4s __attribute__((ext_vector_type(4)));    // 4 x bf16 operand of MFMA
typedef float v4f __attribute__((ext_vector_type(4)));    // 16x16 MFMA accumulator
typedef float v16f __attribute__((ext_vector_type(16)));  // 32x32 MFMA accumulator

__device__ __forceinline__ float fast_exp2(float x) { return __builtin_amdgcn_exp2f(x); }

// fp32 -> bf16 bits, round to nearest even (inputs here are never NaN).
__device__ __forceinline__ uint32_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return u >> 16;
}

__device__ __forceinline__ uint64_t pack_bf16x4_u64(float a, float b, float c, float d) {
    const uint32_t lo = f2bf(a) | (f2bf(b) << 16);
    const uint32_t hi = f2bf(c) | (f2bf(d) << 16);
    return (uint64_t)lo | ((uint64_t)hi << 32);
}

__device__ __forceinline__ v4s pack_bf16x4(float a, float b, float c, float d) {
    return __builtin_bit_cast(v4s, pack_bf16x4_u64(a, b, c, d));
}

// Low / high half (4 bf16 each) of a 16-byte vector of 8 bf16.
__device__ __forceinline__ v4s frag_lo(const uint4& x) {
    return __builtin_bit_cast(v4s, (uint64_t)x.x | ((uint64_t)x.y << 32));
}
__device__ __forceinline__ v4s frag_hi(const uint4& x) {
    return __builtin_bit_cast(v4s, (uint64_t)x.z | ((uint64_t)x.w << 32));
}

__device__ __forceinline__ v4f mfma16(v4s a, v4s b, v4f c) {
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0);
}
__device__ __forceinline__ v16f mfma32(v4s a, v4s b, v16f c) {
    return __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(a, b, c, 0, 0, 0);
}

__device__ __forceinline__ v4f zero4() {
    v4f z;
    z[0] = 0.f; z[1] = 0.f; z[2] = 0.f; z[3] = 0.f;
    return z;
}
__device__ __forceinline__ v16f zero16() {
    v16f z;
#pragma unroll
    for (int i = 0; i < 16; ++i) z[i] = 0.f;
    return z;
}

// log2(lambda) with lambda = a / L; -inf means dense (a == 0 or lambda >= 1).
__host__ __device__ __forceinline__ float log2_lambda(float a, float L) {
    if (a <= 0.f || a >= L) return -INFINITY;
    return log2f(a / L);
}
