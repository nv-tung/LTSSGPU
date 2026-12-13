#pragma once

#include <torch/extension.h>
#include "utils.cuh"

namespace blasst {

constexpr int PREFILL_BR = 128;       // 4 wavefronts x 32 hàng
constexpr int PREFILL_BC = 64;        // 64 cột key/value mỗi block
constexpr int PREFILL_VOTE_ROWS = 32; // 1 wavefront = 1 đơn vị biểu quyết
constexpr int PREFILL_THREADS = 256;  // 4 wavefronts

// Khai báo kiểu vector cho lệnh nội tại __builtin_amdgcn_mfma_f32_32x32x8bf16_1k
using bf16x4_vec = short __attribute__((ext_vector_type(4)));
using fp32x16_vec = float __attribute__((ext_vector_type(16)));

template <bool TRACK_STATS>
__global__ void prefill_mfma_kernel(
    const hip_bfloat16* __restrict__ q,   // [B, L, Hq, D]
    const hip_bfloat16* __restrict__ k,   // [B, L, Hkv, D]
    const hip_bfloat16* __restrict__ v,   // [B, L, Hkv, D]
    hip_bfloat16* __restrict__ out,       // [B, L, Hq, D]
    int64_t* __restrict__ stats,          // [2]: {skipped, total}
    float scale_log2,                     // scale * LOG2_E
    float log2_lambda,                    // log2(a / L) hoặc NEG_INF
    int L,
    int Hq,
    int Hkv
) {
    // Grid: blockIdx.x = q_block_idx (0 .. ceil(L/128)-1), blockIdx.y = h_q, blockIdx.z = b
    const int q_blk   = blockIdx.x;
    const int h_q     = blockIdx.y;
    const int b       = blockIdx.z;
    const int G       = Hq / Hkv;
    const int h_kv    = h_q / G;
    const int wave_id = threadIdx.x / WARP_SIZE; // 0..3
    const int lane_id = threadIdx.x % WARP_SIZE; // 0..63

    // Bộ nhớ chia sẻ LDS: Double-buffer cho K [2][64][128] + Buffer cho V [64][128]
    __shared__ hip_bfloat16 lds_k[2][PREFILL_BC][HEAD_DIM + 8]; // +8 padding tránh bank conflict
    __shared__ hip_bfloat16 lds_v[PREFILL_BC][HEAD_DIM + 8];

    // TODO [Bước 1]: Nạp tile Q [32 x 128] của wavefront này vào thanh ghi q_reg
    // TODO [Bước 2]: Khởi tạo thanh ghi tích lũy AccVGPR acc_o[4] (cho 4 khối 32x32 = 32x128),
    //                m_run = NEG_INF, l_run = 0.0f
    // TODO [Bước 3]: Xác định giới hạn causal: max_kv_blocks = ceil(min(L, (q_blk + 1) * 128) / 64)
    //                Nạp trước K_0 vào lds_k[0]
    // TODO [Bước 4]: Vòng lặp j = 0 .. max_kv_blocks - 1:
    //                - Tính S_ij = Q_i * K_j^T dùng __builtin_amdgcn_mfma_f32_32x32x8bf16_1k
    //                - Áp dụng causal mask cho các block nằm trên đường chéo
    //                - Tính m_tile cục bộ trên từng hàng (32 hàng của wavefront)
    //                - Biểu quyết toàn wavefront (32 hàng): nếu tất cả hàng đều thỏa (m_tile - m_run < log2_lambda)
    //                  -> skip (không tính exp2, không nạp V_j, không nhân P*V_j)
    //                - Nếu không skip: nạp K_{j+1} vào lds_k[(j+1)%2] & V_j vào lds_v,
    //                  tính exp2, cập nhật l_run và nhân MFMA P_ij * V_j vào acc_o
    // TODO [Bước 5]: Chia acc_o / l_run và ghi kết quả bf16 ra global memory out
}

inline void launch_prefill(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    torch::Tensor& out,
    double scale,
    double threshold_scale_factor,
    c10::optional<torch::Tensor> stats
) {
    // TODO: Tính scale_log2, log2_lambda trên host và gọi prefill_mfma_kernel<TRACK_STATS>
}

} // namespace blasst