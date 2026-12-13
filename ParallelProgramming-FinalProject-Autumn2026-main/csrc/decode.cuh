#pragma once

#include <torch/extension.h>
#include "utils.cuh"

namespace blasst {

constexpr int DECODE_BC = 16;
constexpr int DECODE_THREADS = 256; // 16 (D-lanes) x 16 (Bc-tokens)

// Stage 1: Tính trên từng split-KV, batched 4 tiles (1 page = 64 tokens)
template <int G, bool TRACK_STATS>
__global__ void decode_split_kernel(
    const hip_bfloat16* __restrict__ q,          // [B, Hkv, G, D]
    const hip_bfloat16* __restrict__ k_cache,    // [num_pages, 64, Hkv, D]
    const hip_bfloat16* __restrict__ v_cache,    // [num_pages, 64, Hkv, D]
    const int32_t* __restrict__ block_tables,    // [B, max_pages]
    const int32_t* __restrict__ seq_lens,        // [B]
    float* __restrict__ partial_o,               // [B, Hkv, num_splits, G, D] (hoặc out trực tiếp nếu num_splits==1)
    hip_bfloat16* __restrict__ direct_out,       // [B, Hkv, G, D] (dùng khi num_splits == 1)
    float* __restrict__ partial_m,               // [B, Hkv, num_splits, G]
    float* __restrict__ partial_l,               // [B, Hkv, num_splits, G]
    int64_t* __restrict__ stats,                 // [2]: {skipped, total}
    float scale_log2,                            // scale * LOG2_E
    float threshold_scale_factor,                // a
    int max_pages,
    int num_splits
) {
    // Grid: blockIdx.x = split_id, blockIdx.y = h_kv, blockIdx.z = b
    const int split_id = blockIdx.x;
    const int h_kv     = blockIdx.y;
    const int b        = blockIdx.z;
    const int d_lane   = threadIdx.x; // 0..15 (mỗi lane = 8 bf16)
    const int t_lane   = threadIdx.y; // 0..15 (mỗi lane = 1 token trong Bc=16)

    const int seq_len = seq_lens[b];
    const int total_tiles = (seq_len + DECODE_BC - 1) / DECODE_BC;
    const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    const int tile_start = split_id * tiles_per_split;
    const int tile_end   = min(total_tiles, tile_start + tiles_per_split);

    // TODO [Bước 1]: Khởi tạo thanh ghi q_reg[G], acc_o[G], m_run[G] = NEG_INF, l_run[G] = 0.0f
    // TODO [Bước 2]: Nếu tile_start >= tile_end -> ghi output 0 (nếu num_splits > 1) và return sớm
    // TODO [Bước 3]: Tính ngưỡng log2_lambda = (a == 0 || a >= seq_len) ? NEG_INF : log2f(a / seq_len)
    // TODO [Bước 4]: Nếu seed_first_tile && split_id > 0:
    //                Đọc tile 0 (page = block_tables[b * max_pages + 0], offset 0..15), tính m_run[g] = m_tile_0[g]
    // TODO [Bước 5]: Vòng lặp theo từng page (4 tiles / lượt):
    //                - Tính S[g][0..3] cho 4 tile liên tiếp trong cùng page
    //                - Áp dụng mask hợp lệ (token_pos < seq_len ? score : NEG_INF)
    //                - Tính m_tile[g], cập nhật m_run[g], kiểm tra điều kiện skip toàn nhóm G heads
    //                - Chỉ tải V (float4) cho những tile không bị skip và cập nhật acc_o, l_run
    //                - Nếu TRACK_STATS: cập nhật biến đếm cục bộ và atomicAdd vào stats cuối kernel
    // TODO [Bước 6]: Chuẩn hóa (nếu num_splits == 1 ghi thẳng bf16 ra direct_out; ngược lại ghi ra partial_o/m/l)
}

// Stage 2: Gộp kết quả từ các splits (chỉ chạy khi num_splits > 1)
template <int G>
__global__ void decode_reduce_kernel(
    const float* __restrict__ partial_o,         // [B, Hkv, num_splits, G, D]
    const float* __restrict__ partial_m,         // [B, Hkv, num_splits, G]
    const float* __restrict__ partial_l,         // [B, Hkv, num_splits, G]
    const int32_t* __restrict__ seq_lens,        // [B]
    hip_bfloat16* __restrict__ out,              // [B, Hkv, G, D]
    int num_splits
) {
    // Grid: blockIdx.x = h_kv, blockIdx.y = b; Block: 128 threads (mỗi thread xử lý 1 chiều d = 0..127)
    // TODO: Duyệt qua các split có tile hợp lệ, gộp (m_s, l_s, o_s) theo quy tắc online-softmax và xuất bf16
}

inline void launch_decode(
    const torch::Tensor& q,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& block_tables,
    const torch::Tensor& seq_lens,
    torch::Tensor& out,
    double scale,
    double threshold_scale_factor,
    c10::optional<torch::Tensor> stats,
    int num_splits
) {
    // TODO: Dispatch theo G (4 hoặc 16) và TRACK_STATS (stats.has_value())
    // Cấp phát workspace partial_o/m/l chỉ khi num_splits > 1
}

} // namespace blasst