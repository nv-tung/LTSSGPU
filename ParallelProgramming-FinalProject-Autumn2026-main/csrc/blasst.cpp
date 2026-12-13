// Final Project: Sparse Attention with BLASST -- STARTER CODE
//
// This file is the libtorch twin of baselines/torch_blasst.py. It is correct and
// exactly as fast as the official PyTorch baseline: it computes every tile and
// then masks the skipped ones.
//
// YOUR JOB: replace the bodies of blasst_decode() and blasst_prefill() with HIP
// kernels that really skip work. Rules:
//   * Only edit files in csrc/. setup.py compiles every csrc/*.cpp, so you may add
//     more .cpp files and headers (#include them). Keep exactly one PYBIND11_MODULE.
//   * No 3rd-party kernels or libraries (AITER, CK, rocBLAS, torch ops ...).
//     torch::empty / torch::empty_like / torch::zeros are the only torch calls allowed.
//   * blasst_config() must describe what your kernels actually do. The grader
//     emulates exactly that configuration (see blasst_ref.py for the semantics).
//   * If `stats` is given, add (#skipped row-tiles, #total row-tiles) into it.
//     It is None in timed runs: keep the counting off the hot path.

#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>

#include "utils.cuh"
#include "decode.cuh"
#include "prefill.cuh"

using torch::Tensor;

static int64_t compute_decode_splits(int64_t B, int64_t Hq, int64_t Hkv, int64_t L) {
    const int64_t groups = B * Hkv;
    // Mục tiêu ~256 workgroups để lấp đầy 104 CUs của MI250
    int64_t target_splits = std::max<int64_t>(1, 256 / std::max<int64_t>(1, groups));
    // Giới hạn trên để mỗi split có ít nhất 4 tiles (64 tokens)
    int64_t max_splits = std::max<int64_t>(1, L / (blasst::DECODE_BC * 4));
    return std::min(target_splits, max_splits);
}

py::dict blasst_config(int64_t B, int64_t Hq, int64_t Hkv, int64_t L) {
    py::dict dec, pre, cfg;
    dec["Bc"]              = blasst::DECODE_BC;
    dec["group_heads"]     = true;
    dec["num_splits"]      = compute_decode_splits(B, Hq, Hkv, L);
    dec["seed_first_tile"] = true;

    pre["Br"]        = blasst::PREFILL_BR;
    pre["Bc"]        = blasst::PREFILL_BC;
    pre["vote_rows"] = blasst::PREFILL_VOTE_ROWS;

    cfg["decode"]  = dec;
    cfg["prefill"] = pre;
    return cfg;
}

Tensor blasst_decode(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache,
                     const Tensor& block_tables, const Tensor& seq_lens, double scale,
                     double threshold_scale_factor, c10::optional<Tensor> stats) {
    const int64_t B   = q.size(0);
    const int64_t Hq  = q.size(1);
    const int64_t D   = q.size(2);
    const int64_t P   = k_cache.size(1);
    const int64_t Hkv = k_cache.size(2);
    const int64_t Lmax = block_tables.size(1) * P;

    Tensor out = torch::empty_like(q);
    int64_t ns = compute_decode_splits(B, Hq, Hkv, Lmax);

    blasst::launch_decode(q, k_cache, v_cache, block_tables, seq_lens, out,
                          scale, threshold_scale_factor, stats, static_cast<int>(ns));
    return out;
}

Tensor blasst_prefill(const Tensor& q, const Tensor& k, const Tensor& v, double scale,
                      double threshold_scale_factor, c10::optional<Tensor> stats) {
    Tensor out = torch::empty_like(q);
    blasst::launch_prefill(q, k, v, out, scale, threshold_scale_factor, stats);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode", &blasst_decode, "BLASST decode over paged KV",
          py::arg("q"), py::arg("k_cache"), py::arg("v_cache"), py::arg("block_tables"),
          py::arg("seq_lens"), py::arg("scale"), py::arg("threshold_scale_factor"),
          py::arg("stats") = py::none());
    m.def("prefill", &blasst_prefill, "BLASST causal prefill",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("scale"),
          py::arg("threshold_scale_factor"), py::arg("stats") = py::none());
    m.def("config", &blasst_config, "Skip granularity of this implementation",
          py::arg("B"), py::arg("Hq"), py::arg("Hkv"), py::arg("L"));
}