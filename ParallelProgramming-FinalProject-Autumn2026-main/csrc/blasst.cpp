// BLASST on AMD MI250 (gfx90a): decode over a paged KV cache + causal prefill.
// Only torch::empty / empty_like / zeros are used as torch calls; all math is in HIP kernels.

#include <torch/extension.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>

#include "utils.cuh"
#include "decode.cuh"
#include "prefill.cuh"

using torch::Tensor;

// ---------------------------------------------------------------------------
// Configuration declared to the grader (must match what the kernels do).
// ---------------------------------------------------------------------------
py::dict blasst_config(int64_t B, int64_t Hq, int64_t Hkv, int64_t L) {
    py::dict dec, pre, cfg;
    dec["Bc"] = (int64_t)kDecBc;
    dec["group_heads"] = true;
    dec["num_splits"] = (int64_t)decode_num_splits_impl(B, Hkv, L);
    dec["seed_first_tile"] = true;
    pre["Br"] = (int64_t)kPfBr;
    pre["Bc"] = (int64_t)kPfBc;
    pre["vote_rows"] = (int64_t)32;
    cfg["decode"] = dec;
    cfg["prefill"] = pre;
    return cfg;
}

static void check_launch(const char* name) {
    hipError_t e = hipGetLastError();
    TORCH_CHECK(e == hipSuccess, name, " launch failed: ", hipGetErrorString(e));
}

// ---------------------------------------------------------------------------
// Decode
// ---------------------------------------------------------------------------
Tensor blasst_decode(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache,
                     const Tensor& block_tables, const Tensor& seq_lens, double scale,
                     double threshold_scale_factor, c10::optional<Tensor> stats) {
    const int B = (int)q.size(0), Hq = (int)q.size(1), D = (int)q.size(2);
    const int P = (int)k_cache.size(1), Hkv = (int)k_cache.size(2);
    TORCH_CHECK(D == kDecD && P == 64, "decode: expects D = 128 and 64-token pages");
    TORCH_CHECK(Hq % Hkv == 0, "decode: Hq must be a multiple of Hkv");
    const int G = Hq / Hkv;
    TORCH_CHECK(G >= 1 && G <= 16, "decode: this kernel supports GQA group size G <= 16");
    TORCH_CHECK(q.is_contiguous() && k_cache.is_contiguous() && v_cache.is_contiguous() &&
                    block_tables.is_contiguous() && seq_lens.is_contiguous(),
                "decode: tensors must be contiguous");
    TORCH_CHECK(block_tables.scalar_type() == torch::kInt32 && seq_lens.scalar_type() == torch::kInt32,
                "decode: block_tables / seq_lens must be int32");
    const int max_pages = (int)block_tables.size(1);
    const int ns = decode_num_splits_impl(B, Hkv, (int64_t)max_pages * P);  // same L as config() sees

    Tensor out = torch::empty_like(q);
    Tensor po, pm, pl;
    float *po_p = nullptr, *pm_p = nullptr, *pl_p = nullptr;
    if (ns > 1) {
        auto fopt = q.options().dtype(torch::kFloat32);
        po = torch::empty({B, Hq, ns, kDecD}, fopt);
        pm = torch::empty({B, Hq, ns}, fopt);
        pl = torch::empty({B, Hq, ns}, fopt);
        po_p = po.data_ptr<float>();
        pm_p = pm.data_ptr<float>();
        pl_p = pl.data_ptr<float>();
    }

    const float scale_log2 = (float)(scale * (double)kLog2e);
    const float a = (float)threshold_scale_factor;
    dim3 grid(ns, Hkv, B), block(64);
    auto qp = reinterpret_cast<const uint16_t*>(q.data_ptr());
    auto kp = reinterpret_cast<const uint16_t*>(k_cache.data_ptr());
    auto vp = reinterpret_cast<const uint16_t*>(v_cache.data_ptr());
    auto op = reinterpret_cast<uint16_t*>(out.data_ptr());
    const int* btp = block_tables.data_ptr<int>();
    const int* slp = seq_lens.data_ptr<int>();

    if (stats.has_value()) {
        auto sp = reinterpret_cast<unsigned long long*>(stats->data_ptr<int64_t>());
        decode_kernel<true><<<grid, block, 0, 0>>>(qp, kp, vp, btp, slp, po_p, pm_p, pl_p, op, sp, Hq, Hkv, G,
                                                   max_pages, ns, scale_log2, a);
    } else {
        decode_kernel<false><<<grid, block, 0, 0>>>(qp, kp, vp, btp, slp, po_p, pm_p, pl_p, op, nullptr, Hq,
                                                    Hkv, G, max_pages, ns, scale_log2, a);
    }
    check_launch("decode_kernel");
    if (ns > 1) {
        decode_reduce_kernel<<<dim3(Hq, B), dim3(256), 0, 0>>>(po_p, pm_p, pl_p, op, Hq, ns);
        check_launch("decode_reduce_kernel");
    }
    return out;
}

// ---------------------------------------------------------------------------
// Prefill
// ---------------------------------------------------------------------------
Tensor blasst_prefill(const Tensor& q, const Tensor& k, const Tensor& v, double scale,
                      double threshold_scale_factor, c10::optional<Tensor> stats) {
    const int B = (int)q.size(0), L = (int)q.size(1), Hq = (int)q.size(2), D = (int)q.size(3);
    const int Hkv = (int)k.size(2);
    TORCH_CHECK(D == kPfD, "prefill: expects D = 128");
    TORCH_CHECK(Hq % Hkv == 0, "prefill: Hq must be a multiple of Hkv");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "prefill: tensors must be contiguous");
    const int G = Hq / Hkv;

    Tensor out = torch::empty_like(q);
    const float scale_log2 = (float)(scale * (double)kLog2e);
    const float ll = log2_lambda((float)threshold_scale_factor, (float)L);
    dim3 grid((L + kPfBr - 1) / kPfBr, Hq, B), block(256);
    auto qp = reinterpret_cast<const uint16_t*>(q.data_ptr());
    auto kp = reinterpret_cast<const uint16_t*>(k.data_ptr());
    auto vp = reinterpret_cast<const uint16_t*>(v.data_ptr());
    auto op = reinterpret_cast<uint16_t*>(out.data_ptr());

    if (stats.has_value()) {
        auto sp = reinterpret_cast<unsigned long long*>(stats->data_ptr<int64_t>());
        prefill_kernel<true><<<grid, block, 0, 0>>>(qp, kp, vp, op, sp, L, Hq, Hkv, G, scale_log2, ll);
    } else {
        prefill_kernel<false><<<grid, block, 0, 0>>>(qp, kp, vp, op, nullptr, L, Hq, Hkv, G, scale_log2, ll);
    }
    check_launch("prefill_kernel");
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
