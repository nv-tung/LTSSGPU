// prefill.cuh -- BLASST causal prefill (FlashAttention-2 on MFMA 32x32x8 bf16).
//
// Workgroup = 256 threads = 4 wavefronts; it owns Br = 128 query rows of one head, each wavefront
// owns 32 consecutive rows (= one vote unit, vote_rows = 32). KV is walked in tiles of Bc = 64.
//   S^T[key][query] = K . Q^T   (A = K from LDS, B = Q^T kept in registers)
// so every lane owns one query column and 16 keys per 32-key half: the row max / row sum are
// register reductions plus one xor-32 shuffle. The C layout of S^T is exactly the B layout needed
// for O^T[d][query] += V^T[d][key] . P^T[key][query].
// Config: Br = 128, Bc = 64, vote_rows = 32.
#pragma once

#include "utils.cuh"

static constexpr int kPfBr = 128;
static constexpr int kPfBc = 64;
static constexpr int kPfD = 128;
static constexpr int kPfStr = kPfD + 8;  // K LDS row stride in bf16 elements (padding vs bank conflicts)
static constexpr int kPfVT = 68;         // V^T LDS row stride [d][key] in bf16 elements (34 words)

template <bool STATS>
__global__ __launch_bounds__(256) void prefill_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out, unsigned long long* __restrict__ stats, int L, int Hq, int Hkv,
    int G, float scale_log2, float ll) {
    __shared__ uint16_t Ks[2][kPfBc * kPfStr];  // double buffered K
    // V is stored transposed, Vs[d][key], key pairs packed in 32-bit words, with the 8-byte key group
    // XOR-swizzled by (d >> 3) to spread LDS banks.
    __shared__ __attribute__((aligned(16))) uint16_t Vs[kPfD * kPfVT];

    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int r = lane & 31;   // query column inside the wavefront
    const int kg = lane >> 5;  // 0/1
    const int bx = gridDim.x - 1 - blockIdx.x;  // heaviest (last) causal row blocks are scheduled first
    const int hq = blockIdx.y, b = blockIdx.z;
    const int kvh = hq / G;

    const int R0 = bx * kPfBr + wave * 32;
    const int qrow = R0 + r;
    const bool qvalid = qrow < L;

    // Q^T fragments (permuted reduction axis: d = p*16 + kg*8 + {0..7}).
    uint4 qr[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        qr[p] = qvalid ? *reinterpret_cast<const uint4*>(q + (((size_t)b * L + qrow) * Hq + hq) * kPfD + p * 16 + kg * 8)
                       : make_uint4(0u, 0u, 0u, 0u);
    }

    const uint16_t* kb = k + (size_t)b * L * Hkv * kPfD + kvh * kPfD;
    const uint16_t* vb = v + (size_t)b * L * Hkv * kPfD + kvh * kPfD;
    const int nj = (min(L, (bx + 1) * kPfBr) + kPfBc - 1) / kPfBc;

    // Cooperative tile copy: thread -> (key = tid/16 + 16*jj, 8 bf16 at dc*8).
    const int dc = tid & 15;
    const int key0 = tid >> 4;
    uint4 kreg[4], vreg[4];

    auto gload = [&](int j, uint4 (&dst)[4], const uint16_t* base) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int key = j * kPfBc + key0 + 16 * jj;
            dst[jj] = (key < L) ? *reinterpret_cast<const uint4*>(base + (size_t)key * Hkv * kPfD + dc * 8)
                                : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto sstore = [&](uint16_t* dst, const uint4 (&src)[4]) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            *reinterpret_cast<uint4*>(dst + (key0 + 16 * jj) * kPfStr + dc * 8) = src[jj];
        }
    };

    // Transposed V store. A thread holds 8 consecutive d of one key; the partner lane (tid ^ 16) holds
    // the neighbouring key. They swap half of their words so each lane ends up with 4 d-rows x 2 keys
    // and issues four 32-bit LDS writes per key pair.
    auto vstore_t = [&](const uint4 (&src)[4]) {
        uint32_t* Vw = reinterpret_cast<uint32_t*>(Vs);
        const int par = key0 & 1;
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const uint4 w = src[jj];
            const uint32_t s0 = par ? w.x : w.z;
            const uint32_t s1 = par ? w.y : w.w;
            const uint32_t r0 = __shfl_xor(s0, 16);
            const uint32_t r1 = __shfl_xor(s1, 16);
            const uint32_t E0 = par ? r0 : w.x, E1 = par ? r1 : w.y;  // even key, d = dc*8 + par*4 + 0..3
            const uint32_t O0 = par ? w.z : r0, O1 = par ? w.w : r1;  // odd key
            uint32_t wd[4];
            wd[0] = (E0 & 0xFFFFu) | (O0 << 16);
            wd[1] = (E0 >> 16) | (O0 & 0xFFFF0000u);
            wd[2] = (E1 & 0xFFFFu) | (O1 << 16);
            wd[3] = (E1 >> 16) | (O1 & 0xFFFF0000u);
            const int key = (key0 & ~1) + 16 * jj;  // even key inside the tile
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int d = dc * 8 + par * 4 + c;
                Vw[d * (kPfVT / 2) + ((((key >> 2) ^ (d >> 3)) << 1) | ((key >> 1) & 1))] = wd[c];
            }
        }
    };

    float m_run = kNegInfF, l_run = 0.f;
    v16f acc_o[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) acc_o[c] = zero16();
    int st_tot = 0, st_skip = 0;

    gload(0, kreg, kb);
    sstore(Ks[0], kreg);
    __syncthreads();

    for (int j = 0; j < nj; ++j) {
        const bool more = (j + 1) < nj;
        if (more) gload(j + 1, kreg, kb);  // prefetch next K behind the compute of this tile
        gload(j, vreg, vb);

        float sv[32];
        v4s pb[8];
        bool keep = false;
        float alpha = 1.f;

        const bool active = (j * kPfBc) <= (R0 + 31);  // wave-uniform; otherwise fully causal-masked
        if (active) {
            const uint16_t* Kc = Ks[j & 1];
            v16f c0 = zero16(), c1 = zero16();
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint4 ka0 = *reinterpret_cast<const uint4*>(Kc + r * kPfStr + p * 16 + kg * 8);
                const uint4 ka1 = *reinterpret_cast<const uint4*>(Kc + (32 + r) * kPfStr + p * 16 + kg * 8);
                c0 = mfma32(frag_lo(ka0), frag_lo(qr[p]), c0);
                c0 = mfma32(frag_hi(ka0), frag_hi(qr[p]), c0);
                c1 = mfma32(frag_lo(ka1), frag_lo(qr[p]), c1);
                c1 = mfma32(frag_hi(ka1), frag_hi(qr[p]), c1);
            }

            // Scale, causal mask (select, never multiply), row max.
            float mt = kNegInfF;
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int key = j * kPfBc + sub * 32 + 8 * (i >> 2) + 4 * kg + (i & 3);
                    const float raw = (sub == 0) ? c0[i] : c1[i];
                    const float x = (qvalid && key <= qrow) ? raw * scale_log2 : kNegInfF;
                    sv[sub * 16 + i] = x;
                    mt = fmaxf(mt, x);
                }
            }
            mt = fmaxf(mt, __shfl_xor(mt, 32));

            const float m_new = fmaxf(m_run, mt);
            const bool row_skip = (mt == kNegInfF) || ((mt - m_new) < ll);
            keep = (__ballot(!row_skip) != 0ull);  // wave-uniform vote over the 32 rows

            if (STATS) {
                if (kg == 0 && mt > kNegInfF) {
                    ++st_tot;
                    if (!keep) ++st_skip;
                }
            }

            if (keep) {
                const float m_use = (m_new == kNegInfF) ? 0.f : m_new;
                alpha = fast_exp2(m_run - m_use);
                float ps = 0.f;
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    sv[i] = fast_exp2(sv[i] - m_use);
                    ps += sv[i];
                }
                ps += __shfl_xor(ps, 32);
                l_run = l_run * alpha + ps;
                m_run = m_new;
#pragma unroll
                for (int c = 0; c < 4; ++c) acc_o[c] *= alpha;
#pragma unroll
                for (int kb8 = 0; kb8 < 8; ++kb8) {
                    pb[kb8] = pack_bf16x4(sv[kb8 * 4 + 0], sv[kb8 * 4 + 1], sv[kb8 * 4 + 2], sv[kb8 * 4 + 3]);
                }
            }
        }

        // Publish V_j and K_{j+1}.
        vstore_t(vreg);
        if (more) sstore(Ks[(j + 1) & 1], kreg);
        __syncthreads();

        if (keep) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int kb8 = 0; kb8 < 8; ++kb8) {
                    const int d = c * 32 + r;
                    const uint32_t* vw = reinterpret_cast<const uint32_t*>(Vs) + d * (kPfVT / 2) +
                                         (((kb8 * 2 + kg) ^ (d >> 3)) << 1);
                    const v4s a = *reinterpret_cast<const v4s*>(vw);  // keys kb8*8 + 4*kg + 0..3
                    acc_o[c] = mfma32(a, pb[kb8], acc_o[c]);
                }
            }
        }
        __syncthreads();  // all reads of Vs / Ks[j&1] finished before the next iteration overwrites them
    }

    if (STATS) {
        if (kg == 0 && (st_tot | st_skip)) {
            atomicAdd(&stats[0], (unsigned long long)st_skip);
            atomicAdd(&stats[1], (unsigned long long)st_tot);
        }
    }

    if (qvalid) {
        const float inv = 1.f / l_run;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint64_t pk = pack_bf16x4_u64(acc_o[c][4 * g + 0] * inv, acc_o[c][4 * g + 1] * inv,
                                                    acc_o[c][4 * g + 2] * inv, acc_o[c][4 * g + 3] * inv);
                *reinterpret_cast<uint64_t*>(out + (((size_t)b * L + qrow) * Hq + hq) * kPfD + c * 32 + 8 * g + 4 * kg) = pk;
            }
        }
    }
}
