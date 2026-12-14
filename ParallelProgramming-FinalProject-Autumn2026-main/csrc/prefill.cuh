// prefill.cuh -- BLASST causal prefill (FlashAttention-2 on MFMA 32x32x8 bf16), P4 version.
//
// Workgroup = 256 threads = 4 wavefronts; it owns Br = 128 query rows of one head, each wavefront
// owns 32 consecutive rows (= one vote unit, vote_rows = 32). KV is walked in tiles of Bc = 64.
//   S^T[key][query] = K . Q^T   (A = K from LDS, B = Q^T kept in registers)
//   O^T[d][query]  += V^T[d][key] . P^T[key][query]   (A = V^T from LDS, B = P^T from S^T's C layout)
// Config: Br = 128, Bc = 64, vote_rows = 32.
//
// P4 goals: 2 workgroups (= 2 waves per SIMD) resident per CU.
//   * LDS = exactly 32768 B per workgroup: one K tile + one V^T tile, no padding, XOR swizzled.
//   * <= 256 registers (VGPR + AGPR) per lane, forced with amdgpu_waves_per_eu(2, 2).
//
// LDS layouts (all byte offsets, verified bank-conflict free for the access patterns below):
//   Ks : [64 keys][128 d] bf16, 256 B rows, 16 B chunk c of row k stored at chunk (c ^ (k & 7)).
//   Vs : [128 d][64 keys] bf16, 128 B rows, 8 B slot s (= keys 4s..4s+3) of row d stored at
//        slot (s ^ g(d)), g(d) = ((d & 15) ^ (d >> 4)) & 15.
//
// Per tile j (single buffers => two barriers):
//   S_j = K_j . Q^T            (reads Ks)
//   barrier X1                 (everybody finished reading Ks, and PV_{j-1} on Vs)
//   Vs <- V_j^T, Ks <- K_{j+1} (global prefetch registers -> LDS), then refill the prefetch registers
//   softmax_j                  (VALU only, hides the LDS writes and the global loads)
//   barrier X2                 (Vs / Ks writes visible)
//   O += V_j^T . P_j           (reads Vs)
#pragma once

#include "utils.cuh"

static constexpr int kPfBr = 128;
static constexpr int kPfBc = 64;
static constexpr int kPfD = 128;

// Switches for bisecting a failure (all numerically equivalent up to fp32 / bf16 rounding).
static constexpr bool kPfFastMask = true;     // skip the causal select on tiles strictly below the diagonal
static constexpr bool kPfLazyRescale = true;  // skip the O / l rescale when no row's running max grew
static constexpr bool kPfRoundHalfUp = true;  // cheaper bf16 rounding of P (round-half-up instead of RNE)
static constexpr bool kPfGlobalLpt = true;    // dispatch heaviest row blocks of all heads first (shrinks the tail)

static constexpr int kPfLdsBytes = 2 * kPfBc * kPfD * (int)sizeof(uint16_t);
static_assert(kPfLdsBytes == 32768, "two workgroups per CU need <= 32768 B of LDS per workgroup");
static_assert(kPfBr == 128 && kPfBc == 64 && kPfD == 128, "LDS layouts below assume Br=128, Bc=64, D=128");

// LDS barrier without the vmcnt(0) wait that a generic fence may add: outstanding global prefetch
// loads stay in flight across the barrier. All LDS accesses of this wave are complete (lgkmcnt(0))
// before s_barrier; the "memory" clobber stops the compiler from moving LDS accesses across it.
__device__ __forceinline__ void block_sync_lds() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ uint32_t u4get(const uint4& x, int i) {
    return i == 0 ? x.x : (i == 1 ? x.y : (i == 2 ? x.z : x.w));
}

// Two fp32 -> two bf16 in one 32-bit word (a in the low half, b in the high half).
__device__ __forceinline__ uint32_t pf_pack2(float a, float b) {
    if constexpr (kPfRoundHalfUp) {
        // P is in [0, 1]: no NaN / Inf, so adding half an ulp and truncating is enough.
        return ((__float_as_uint(a) + 0x8000u) >> 16) | ((__float_as_uint(b) + 0x8000u) & 0xFFFF0000u);
    } else {
        return f2bf(a) | (f2bf(b) << 16);
    }
}

__device__ __forceinline__ v4s pf_pack4(float a, float b, float c, float d) {
    const uint64_t u = (uint64_t)pf_pack2(a, b) | ((uint64_t)pf_pack2(c, d) << 32);
    return __builtin_bit_cast(v4s, u);
}

template <bool STATS>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2, 2))) void prefill_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out, unsigned long long* __restrict__ stats, int L, int Hq, int Hkv,
    int G, float scale_log2, float ll) {
    __shared__ __attribute__((aligned(16))) uint16_t Ks[kPfBc * kPfD];  // 16384 B
    __shared__ __attribute__((aligned(16))) uint16_t Vs[kPfD * kPfBc];  // 16384 B
    char* const Kb = reinterpret_cast<char*>(Ks);
    char* const Vb = reinterpret_cast<char*>(Vs);

    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int r = lane & 31;   // query column inside the wavefront
    const int kg = lane >> 5;  // 0/1
    // Dispatch order. Workgroups are dispatched in linear-id order (x fastest, then y, then z).
    // kPfGlobalLpt: row-block index is the OUTER loop, so the heaviest causal row blocks of ALL heads
    // run first and the lightest ones fill the tail (longest-processing-time-first). Heads that share
    // a KV head (hq / G) are adjacent, so they walk the same K/V tiles at the same time (L2 reuse).
    // Without it, row blocks are heaviest-first only inside one head, and the heavy blocks of the
    // last heads start late and form the tail.
    int bx, hq, b;
    if constexpr (kPfGlobalLpt) {
        const int nrb = gridDim.x;
        const int hb_count = gridDim.y * gridDim.z;  // Hq * B
        const int lin = blockIdx.x + nrb * (blockIdx.y + gridDim.y * blockIdx.z);
        bx = nrb - 1 - lin / hb_count;
        const int hb = lin % hb_count;
        hq = hb % gridDim.y;
        b = hb / gridDim.y;
    } else {
        bx = gridDim.x - 1 - blockIdx.x;
        hq = blockIdx.y;
        b = blockIdx.z;
    }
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

    // Cooperative tile copy. Thread -> d-chunk dc (8 bf16) and key group tq.
    //   K: keys tq + 16*jj, jj = 0..3          (a thread stores 16 B chunks, no transpose)
    //   V: keys 4*tq + jj,  jj = 0..3          (a thread holds a 4 key x 8 d block and transposes it)
    const int dc = tid & 15;
    const int tq = tid >> 4;

    // ---- LDS byte offsets (see the layout description at the top) ----
    // K write: row = tq + 16*jj, (row & 7) == (tq & 7); jj adds jj * 4096.
    const uint32_t kw_off = (uint32_t)(tq * 256 + ((dc ^ (tq & 7)) << 4));
    // K read: row r (+32), chunk 2p + kg; chunk ^ (r & 7) == (2p) ^ (kg ^ (r & 7)) -> XOR with p * 32 B.
    const uint32_t kr_off = (uint32_t)(r * 256 + ((kg ^ (r & 7)) << 4));
    // V^T write: row d = dc*8 + e, slot tq ^ g(d), g(d) = gd ^ e with gd = ((dc & 1) << 3) ^ (dc >> 1).
    const int gd = ((dc & 1) << 3) ^ (dc >> 1);
    const uint32_t vw_off = (uint32_t)(dc * 1024 + ((tq ^ gd) << 3));
    // V^T read: row d = 32c + r, slot (2*kb8 + kg) ^ g(d), g(d) = g0 ^ 2c with g0 = (r & 15) ^ (r >> 4)
    //   -> slot = (kg ^ g0) ^ 2 * (kb8 ^ c): the (kb8 ^ c) part is a compile-time XOR on the byte offset.
    const int g0 = (r & 15) ^ (r >> 4);
    const uint32_t vr_off = (uint32_t)(r * 128 + ((kg ^ g0) << 3));

    uint4 kreg[4], vreg[4];

    auto gload_k = [&](int j, uint4 (&dst)[4]) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int key = j * kPfBc + tq + 16 * jj;
            dst[jj] = (key < L) ? *reinterpret_cast<const uint4*>(kb + (size_t)key * Hkv * kPfD + dc * 8)
                                : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto gload_v = [&](int j, uint4 (&dst)[4]) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int key = j * kPfBc + 4 * tq + jj;
            dst[jj] = (key < L) ? *reinterpret_cast<const uint4*>(vb + (size_t)key * Hkv * kPfD + dc * 8)
                                : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto sstore_k = [&](const uint4 (&src)[4]) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            *reinterpret_cast<uint4*>(Kb + kw_off + jj * 4096) = src[jj];
        }
    };
    // Transpose the 4 key x 8 d register block into 8 d x 4 key and store one 8-byte slot per d.
    // Word i of key row j holds d = 2i (low half) and d = 2i + 1 (high half).
    auto sstore_vt = [&](const uint4 (&w)[4]) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int i = e >> 1;
            const uint32_t w0 = u4get(w[0], i), w1 = u4get(w[1], i);
            const uint32_t w2 = u4get(w[2], i), w3 = u4get(w[3], i);
            uint32_t lo, hi;
            if (e & 1) {
                lo = (w0 >> 16) | (w1 & 0xFFFF0000u);
                hi = (w2 >> 16) | (w3 & 0xFFFF0000u);
            } else {
                lo = (w0 & 0xFFFFu) | (w1 << 16);
                hi = (w2 & 0xFFFFu) | (w3 << 16);
            }
            *reinterpret_cast<uint2*>(Vb + ((vw_off ^ (uint32_t)(e << 3)) + (uint32_t)(e * 128))) = make_uint2(lo, hi);
        }
    };

    float m_run = kNegInfF;
    float l_run = 0.f;  // partial row sum of this lane's key half; the two halves are added at the end
    v16f acc_o[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) acc_o[c] = zero16();
    int st_tot = 0, st_skip = 0;

    // Prologue: K_0 -> LDS, V_0 and K_1 in flight.
    gload_k(0, kreg);
    sstore_k(kreg);
    gload_v(0, vreg);
    if (nj > 1) gload_k(1, kreg);
    block_sync_lds();

    for (int j = 0; j < nj; ++j) {
        const bool more = (j + 1) < nj;
        const bool active = (j * kPfBc) <= (R0 + 31);  // wave-uniform; otherwise fully causal-masked

        // ---- S_j = K_j . Q^T ----
        v16f c0 = zero16(), c1 = zero16();
        if (active) {
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint32_t a = kr_off ^ (uint32_t)(p * 32);
                const uint4 ka0 = *reinterpret_cast<const uint4*>(Kb + a);
                const uint4 ka1 = *reinterpret_cast<const uint4*>(Kb + a + 32 * 256);
                c0 = mfma32(frag_lo(ka0), frag_lo(qr[p]), c0);
                c1 = mfma32(frag_lo(ka1), frag_lo(qr[p]), c1);
                c0 = mfma32(frag_hi(ka0), frag_hi(qr[p]), c0);
                c1 = mfma32(frag_hi(ka1), frag_hi(qr[p]), c1);
            }
        }

        // X1: all waves are done with Ks (S_j) and with Vs (PV_{j-1}).
        block_sync_lds();

        // Publish V_j^T and K_{j+1}, then refill the prefetch registers (V_{j+1}, K_{j+2}).
        sstore_vt(vreg);
        if (more) sstore_k(kreg);
        if (more) gload_v(j + 1, vreg);
        if (j + 2 < nj) gload_k(j + 2, kreg);

        // ---- softmax_j (registers only) ----
        bool keep = false;
        v4s pb[8];
        if (active) {
            bool need_mask = true;
            if constexpr (kPfFastMask) {
                // A tile strictly below the diagonal of every row of this wave, with all rows valid, needs no mask.
                need_mask = ((j * kPfBc + kPfBc - 1) > R0) || ((R0 + 31) >= L);
            }
            if (need_mask) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int key = j * kPfBc + 8 * (i >> 2) + 4 * kg + (i & 3);
                    c0[i] = (qvalid && key <= qrow) ? c0[i] : kNegInfF;
                    c1[i] = (qvalid && (key + 32) <= qrow) ? c1[i] : kNegInfF;
                }
            }

            // Row max on raw scores (scale > 0, so max commutes with the scaling).
            float mt = kNegInfF;
#pragma unroll
            for (int i = 0; i < 16; ++i) mt = fmaxf(mt, fmaxf(c0[i], c1[i]));
            mt = fmaxf(mt, __shfl_xor(mt, 32));
            const float mt_s = mt * scale_log2;

            const float m_new = fmaxf(m_run, mt_s);
            const bool row_skip = (mt_s == kNegInfF) || ((mt_s - m_new) < ll);
            keep = (__ballot(!row_skip) != 0ull);  // wave-uniform vote over the 32 rows

            if constexpr (STATS) {
                if (kg == 0 && mt_s > kNegInfF) {
                    ++st_tot;
                    if (!keep) ++st_skip;
                }
            }

            if (keep) {
                const float m_use = (m_new == kNegInfF) ? 0.f : m_new;
                const float negm = -m_use;
                float ps = 0.f;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    c0[i] = fast_exp2(__builtin_fmaf(c0[i], scale_log2, negm));
                    c1[i] = fast_exp2(__builtin_fmaf(c1[i], scale_log2, negm));
                    ps += c0[i] + c1[i];
                }
                bool rescale = true;
                if constexpr (kPfLazyRescale) rescale = (__ballot(m_new > m_run) != 0ull);
                if (rescale) {
                    const float alpha = fast_exp2(m_run - m_use);
                    l_run *= alpha;
#pragma unroll
                    for (int c = 0; c < 4; ++c) acc_o[c] *= alpha;
                }
                l_run += ps;
                m_run = m_new;
#pragma unroll
                for (int kb8 = 0; kb8 < 4; ++kb8) {
                    pb[kb8] = pf_pack4(c0[kb8 * 4 + 0], c0[kb8 * 4 + 1], c0[kb8 * 4 + 2], c0[kb8 * 4 + 3]);
                    pb[4 + kb8] = pf_pack4(c1[kb8 * 4 + 0], c1[kb8 * 4 + 1], c1[kb8 * 4 + 2], c1[kb8 * 4 + 3]);
                }
            }
        }

        // X2: Vs / Ks writes of this iteration are visible.
        block_sync_lds();

        // ---- O^T += V_j^T . P_j^T ----
        if (keep) {
#pragma unroll
            for (int kb8 = 0; kb8 < 8; ++kb8) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t a = (vr_off ^ (uint32_t)((kb8 ^ c) << 4)) + (uint32_t)(c * 4096);
                    const v4s av = *reinterpret_cast<const v4s*>(Vb + a);  // keys kb8*8 + 4*kg + 0..3
                    acc_o[c] = mfma32(av, pb[kb8], acc_o[c]);
                }
            }
        }
    }

    if constexpr (STATS) {
        if (kg == 0 && (st_tot | st_skip)) {
            atomicAdd(&stats[0], (unsigned long long)st_skip);
            atomicAdd(&stats[1], (unsigned long long)st_tot);
        }
    }

    // The two key halves (kg = 0 / 1) each accumulated their own partial row sum.
    const float l_tot = l_run + __shfl_xor(l_run, 32);
    if (qvalid) {
        const float inv = 1.f / l_tot;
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
