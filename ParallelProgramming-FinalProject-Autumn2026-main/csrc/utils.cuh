#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cmath>
#include <limits>

namespace blasst {

constexpr int WARP_SIZE = 64;
constexpr int HEAD_DIM = 128;
constexpr int PAGE_SIZE = 64;
constexpr float LOG2_E = 1.4426950408889634f;
constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

// Ép kiểu vector 128-bit (8 phần tử bf16 = 16 bytes)
struct __align__(16) bf16x8 {
    hip_bfloat16 val[8];
};

__device__ __forceinline__ float fast_exp2(float x) {
    return __builtin_amdgcn_exp2f(x);
}

// Thu gọn max trên 16 luồng liên tiếp trong cùng wavefront (cho chiều D=128)
__device__ __forceinline__ float warp_reduce_max_16(float val) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor(val, offset, WARP_SIZE));
    }
    return val;
}

// Thu gọn sum trên 16 luồng liên tiếp trong cùng wavefront
__device__ __forceinline__ float warp_reduce_sum_16(float val) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        val += __shfl_xor(val, offset, WARP_SIZE);
    }
    return val;
}

// Thu gọn max trên toàn bộ 64 luồng của 1 wavefront
__device__ __forceinline__ float wave_reduce_max_64(float val) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor(val, offset, WARP_SIZE));
    }
    return val;
}

// Thu gọn sum trên toàn bộ 64 luồng của 1 wavefront
__device__ __forceinline__ float wave_reduce_sum_64(float val) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        val += __shfl_xor(val, offset, WARP_SIZE);
    }
    return val;
}

} // namespace blasst