// decode.cuh -- BLASST decode (one query token / sequence, paged KV cache).
//
// Work item = one wavefront = (split, kv-head, sequence). The G <= 16 query heads of a KV head
// are the 16 columns of an MFMA 16x16x16 (rows >= G are zero padding and never vote).
//   S^T[tok][head] = K[tok][:] . Q[head][:]      (A = K tile, B = Q^T)
//   O^T[d][head]  += V^T[d][tok] . P^T[tok][head] (A = V^T from LDS, B = P^T = S^T C-layout)
// The reduction axis (d for S, tok for PV) may be permuted freely as long as A and B agree; we
// use that to load K / Q with 128-bit accesses.
//
// Config: Bc = 16, group_heads = true, seed_first_tile = true, num_splits = decode_num_splits().
#pragma once

#include "utils.cuh"

static constexpr int kDecBc = 16;
static constexpr int kDecD = 128;
static constexpr int kVStr = 20;  // LDS row stride (bf16 elements) of V^T [128][16 + 4]
static constexpr int kGrp = 2;    // tiles per batched group (keeps K/V register arrays small)

// Number of KV splits. Keep it a pure function of (B, Hkv, L) so config() and the launch agree.
static inline int decode_num_splits_impl(int64_t B, int64_t Hkv, int64_t L) {
    const int64_t Lp = (L + 63) / 64 * 64;
    int64_t want = ((Hkv >= 8 ? 4096 : 1536) + B * Hkv - 1) / (B * Hkv);  // aim for ~2048 wavefronts
    int64_t cap = Lp / 512;                            // >= 512 tokens per split
    if (cap > 512) cap = 512;                          // reduce kernel LDS limit (kMaxSplits)
    if (cap < 1) cap = 1;
    if (want > cap) want = cap;
    if (want < 1) want = 1;
    return (int)want;
}

// Scores of one 16-token tile for the lane's head, in the log2 domain. Returns the tile max
// (identical in all lanes that share a head). Invalid tokens get -inf through a select.
__device__ __forceinline__ float dec_scores(const uint4 (&kr)[4], const uint4 (&qr)[4], int tile,
                                            int L, int kg, float scale_log2, float (&s)[4]) {
    v4f acc = zero4();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc = mfma16(frag_lo(kr[i]), frag_lo(qr[i]), acc);
        acc = mfma16(frag_hi(kr[i]), frag_hi(qr[i]), acc);
    }
    float mt = kNegInfF;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int tok = tile * kDecBc + kg * 4 + i;
        const float x = (tok < L) ? acc[i] * scale_log2 : kNegInfF;
        s[i] = x;
        mt = fmaxf(mt, x);
    }
    mt = fmaxf(mt, __shfl_xor(mt, 16));
    mt = fmaxf(mt, __shfl_xor(mt, 32));
    return mt;
}

template <bool STATS>
__global__ __launch_bounds__(64) void decode_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const int* __restrict__ bt, const int* __restrict__ sl, float* __restrict__ po,
    float* __restrict__ pm, float* __restrict__ pl, uint16_t* __restrict__ out,
    unsigned long long* __restrict__ stats, int Hq, int Hkv, int G, int max_pages, int ns,
    float scale_log2, float a) {
    __shared__ uint16_t Vt[kDecD * kVStr];

    const int lane = threadIdx.x;
    const int r = lane & 15;   // head column (MFMA) / token row (K load)
    const int kg = lane >> 4;  // k-group 0..3
    const int split = blockIdx.x, kvh = blockIdx.y, b = blockIdx.z;

    const int L = sl[b];
    const int T = (L + kDecBc - 1) / kDecBc;
    const int tps = (T + ns - 1) / ns;
    const int t0 = split * tps;
    const int t1 = min(T, t0 + tps);
    const bool has = t0 < t1;
    const float ll = log2_lambda(a, (float)L);
    const bool hv = r < G;
    const int* btb = bt + (size_t)b * max_pages;

    // Q fragments (permuted reduction axis: d = s*32 + kg*8 + {0..7}).
    uint4 qr[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        qr[s] = hv ? *reinterpret_cast<const uint4*>(q + ((size_t)b * Hq + kvh * G + r) * kDecD + s * 32 + kg * 8)
                   : make_uint4(0u, 0u, 0u, 0u);
    }

    float m_run = kNegInfF, l_run = 0.f;
    v4f acc_o[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) acc_o[c] = zero4();
    int skipped = 0;

    // Seed the running max of splits > 0 with the max of tile 0 (the attention sink).
    if (split > 0 && has) {
        uint4 kr[4];
        const int page = btb[0];
        const uint16_t* p = kc + (((size_t)page * 64 + r) * Hkv + kvh) * kDecD + kg * 8;
#pragma unroll
        for (int s = 0; s < 4; ++s) kr[s] = *reinterpret_cast<const uint4*>(p + s * 32);
        float s4[4];
        m_run = dec_scores(kr, qr, 0, L, kg, scale_log2, s4);
    }

    for (int t = t0; t < t1;) {
        const int pg = t >> 2;
        const int nt = min(t1, ((t >> 1) + 1) << 1) - t;  // 1..kGrp tiles, never crossing a page
        const int page = btb[pg];

        // 1) issue all K loads of the group (kGrp tiles)
        uint4 kr[kGrp][4];
#pragma unroll
        for (int j = 0; j < kGrp; ++j) {
            if (j < nt) {
                const int tile = t + j;
                const uint16_t* p =
                    kc + (((size_t)page * 64 + ((tile & 3) << 4) + r) * Hkv + kvh) * kDecD + kg * 8;
#pragma unroll
                for (int s = 0; s < 4; ++s) kr[j][s] = *reinterpret_cast<const uint4*>(p + s * 32);
            }
        }

        // 2) scores + tile max for each tile of the page
        float s[kGrp][4], mt[kGrp];
#pragma unroll
        for (int j = 0; j < kGrp; ++j) {
            mt[j] = kNegInfF;
            if (j < nt) mt[j] = dec_scores(kr[j], qr, t + j, L, kg, scale_log2, s[j]);
        }

        // 3) sequential running max + group vote (all G heads must vote skip)
        bool keep[kGrp];
        float mo[kGrp], mn[kGrp];
#pragma unroll
        for (int j = 0; j < kGrp; ++j) {
            keep[j] = false;
            mo[j] = m_run;
            mn[j] = m_run;
            if (j < nt) {
                const float m_new = fmaxf(m_run, mt[j]);
                const bool sk = (!hv) || ((mt[j] - m_new) < ll);
                keep[j] = (__ballot(!sk) != 0ull);
                mn[j] = m_new;
                m_run = m_new;
                if (!keep[j]) ++skipped;
            }
        }

        // 4) V loads only for surviving tiles
        uint4 vr[kGrp][4];
#pragma unroll
        for (int j = 0; j < kGrp; ++j) {
            if (j < nt && keep[j]) {
                const int tile = t + j;
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int tok = (lane >> 4) + 4 * jj;
                    const bool valid = (tile * kDecBc + tok) < L;
                    const uint16_t* p =
                        vc + (((size_t)page * 64 + ((tile & 3) << 4) + tok) * Hkv + kvh) * kDecD + (lane & 15) * 8;
                    vr[j][jj] = valid ? *reinterpret_cast<const uint4*>(p) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        // 5) softmax update + P.V for surviving tiles (keep[] is wave-uniform)
#pragma unroll
        for (int j = 0; j < kGrp; ++j) {
            if (j < nt && keep[j]) {
                const float alpha = fast_exp2(mo[j] - mn[j]);
                float p0 = fast_exp2(s[j][0] - mn[j]);
                float p1 = fast_exp2(s[j][1] - mn[j]);
                float p2 = fast_exp2(s[j][2] - mn[j]);
                float p3 = fast_exp2(s[j][3] - mn[j]);
                float ps = (p0 + p1) + (p2 + p3);
                ps += __shfl_xor(ps, 16);
                ps += __shfl_xor(ps, 32);
                l_run = l_run * alpha + ps;
#pragma unroll
                for (int c = 0; c < 8; ++c) acc_o[c] *= alpha;

                __syncthreads();  // previous tile's LDS reads are done
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const int tok = (lane >> 4) + 4 * jj;
                    const int d0 = (lane & 15) * 8;
                    const uint4 w = vr[j][jj];
                    const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        Vt[(d0 + 2 * e) * kVStr + tok] = (uint16_t)(ws[e] & 0xFFFFu);
                        Vt[(d0 + 2 * e + 1) * kVStr + tok] = (uint16_t)(ws[e] >> 16);
                    }
                }
                __syncthreads();

                const v4s pb = pack_bf16x4(p0, p1, p2, p3);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const v4s va = *reinterpret_cast<const v4s*>(&Vt[(c * 16 + r) * kVStr + kg * 4]);
                    acc_o[c] = mfma16(va, pb, acc_o[c]);
                }
            }
        }
        t += nt;
    }

    if (STATS) {
        if (lane == 0) {
            atomicAdd(&stats[0], (unsigned long long)(skipped * G));
            atomicAdd(&stats[1], (unsigned long long)((t1 - t0) * G));
        }
    }

    if (!hv) return;
    const int head = kvh * G + r;
    if (ns == 1) {
        const float inv = 1.f / l_run;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint64_t pk = pack_bf16x4_u64(acc_o[c][0] * inv, acc_o[c][1] * inv, acc_o[c][2] * inv,
                                                acc_o[c][3] * inv);
            *reinterpret_cast<uint64_t*>(out + ((size_t)b * Hq + head) * kDecD + c * 16 + kg * 4) = pk;
        }
    } else {
        const size_t idx = ((size_t)b * Hq + head) * ns + split;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            *reinterpret_cast<v4f*>(po + idx * kDecD + c * 16 + kg * 4) = acc_o[c];
        }
        if (kg == 0) {
            pm[idx] = m_run;
            pl[idx] = l_run;
        }
    }
}

// Merge the per-split partial results of one (sequence, query head) with an online softmax.
// 256 threads: the split weights are computed cooperatively into LDS, then thread (d, h) sums the
// splits k = h (mod 2) with independent, unrolled loads (the old serial loop was latency bound).
static constexpr int kMaxSplits = 512;

__device__ __forceinline__ float block_max256(float v, float* red) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o));
    if ((threadIdx.x & 63) == 0) red[threadIdx.x >> 6] = v;
    __syncthreads();
    const float r = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    return r;
}
__device__ __forceinline__ float block_sum256(float v, float* red) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o);
    if ((threadIdx.x & 63) == 0) red[threadIdx.x >> 6] = v;
    __syncthreads();
    const float r = (red[0] + red[1]) + (red[2] + red[3]);
    __syncthreads();
    return r;
}

__global__ __launch_bounds__(256) void decode_reduce_kernel(
    const float* __restrict__ po, const float* __restrict__ pm, const float* __restrict__ pl,
    uint16_t* __restrict__ out, int Hq, int ns) {
    __shared__ float wsm[kMaxSplits];
    __shared__ float red[4];
    __shared__ float half1[kDecD];
    const int head = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int d = tid & 127, h = tid >> 7;
    const size_t idx = ((size_t)b * Hq + head) * ns;

    float M = kNegInfF;
    for (int k = tid; k < ns; k += 256) M = fmaxf(M, pm[idx + k]);
    M = block_max256(M, red);  // finite: split 0 always holds tile 0

    float den = 0.f;
    for (int k = tid; k < ns; k += 256) {
        const float w = fast_exp2(pm[idx + k] - M);  // empty split: m = -inf -> w = 0
        wsm[k] = w;
        den += w * pl[idx + k];
    }
    den = block_sum256(den, red);  // also orders the wsm writes before the reads below

    float num = 0.f;
#pragma unroll 8
    for (int k = h; k < ns; k += 2) num += wsm[k] * po[(idx + k) * kDecD + d];

    if (h == 1) half1[d] = num;
    __syncthreads();
    if (h == 0) out[((size_t)b * Hq + head) * kDecD + d] = (uint16_t)f2bf((num + half1[d]) / den);
}
