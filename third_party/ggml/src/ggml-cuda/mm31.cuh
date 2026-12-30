// MiniMax-M3.1 kernels for RDNA3/3.5 (WMMA): the indexer's block scores and the per-query block-sparse attention.
// Self-contained (HIP only), so tests can include it without ggml; mm31.cu wraps them as ggml internal ops.
#pragma once

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
#define MM31_WMMA 1
#endif

namespace mm31 {

typedef _Float16 h4 __attribute__((ext_vector_type(4)));
typedef _Float16 h8 __attribute__((ext_vector_type(8)));
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));

// D = A*B + C on 16x16 tiles, wave32. A: lane l (and l+16) holds row l%16, 16 values along k. B: lane l holds column l%16,
// 16 values along k. C/D: lane l holds column l%16, rows 2*i + l/16 for i = 0..7.
static __device__ __forceinline__ f8 wmma(const h16 a, const h16 b, const f8 c) {
#ifdef MM31_WMMA
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

static __device__ __forceinline__ h16 cat(const h8 a, const h8 b) {
    return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

// Indexer block scores. out [nblk, 4, T] (contiguous), for query t with own block o = pos[t]/128:
//   b <= o - n_local: max over the 128 keys of block b of dot(q[:, h, t], k[:, key])
//   o - n_local < b <= o: 1e30 (the forced local blocks)
//   b > o: -inf (the future)
// q F32 [128, 4, T] (strides sq1, sq2 in floats); k F16 [128, n] (row stride sk halves). The product runs as two F16
// WMMAs, q's F16 part and its F16 remainder, accumulated in F32: the keys are exact and q keeps about 22 bits, so the
// scores match an F32 product of the F16 keys, and the top-k with them (an F16 q flips near-tied blocks).
// A wave holds 16 columns (4 queries x 4 heads); a block of NW waves stages each key block once in LDS. blockIdx.y picks
// a range of bc key blocks, so few queries still spread over the GPU (the blocks are independent outputs).
static constexpr int kIdxD = 128, kIdxBlk = 128, kIdxKS = kIdxD + 8;

template <int NW>
__global__ void __launch_bounds__(NW * 32) index_blockmax(
        const float * __restrict__ q, const int64_t sq1, const int64_t sq2,
        const _Float16 * __restrict__ k, const int64_t sk,
        const int32_t * __restrict__ pos, float * __restrict__ out,
        const int T, const int nblk, const int n_local, const int bc) {
    __shared__ _Float16 ks[kIdxBlk * kIdxKS];
    __shared__ int bmax_s;

    const int lane = threadIdx.x & 31;
    const int w    = threadIdx.x >> 5;
    const int c    = lane & 15;
    const int t    = blockIdx.x * (NW * 4) + w * 4 + (c >> 2);
    const int h    = c & 3;
    const bool tv  = t < T;

    h16 qh[8], ql[8];
    {
        const float * qp = q + h * sq1 + (int64_t) (tv ? t : 0) * sq2;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) {
                const float4 v = tv ? *(const float4 *) (qp + 16 * s + 4 * e4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float vv[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const _Float16 hi = (_Float16) vv[e];
                    qh[s][4 * e4 + e] = hi;
                    ql[s][4 * e4 + e] = (_Float16) (vv[e] - (float) hi);
                }
            }
        }
    }

    const int own = tv ? pos[t] / kIdxBlk : -1;
    if (threadIdx.x == 0) {
        bmax_s = -1;
    }
    __syncthreads();
    if (tv && lane < 16) {
        atomicMax(&bmax_s, own - n_local);
    }
    __syncthreads();
    const int b0   = blockIdx.y * bc;
    const int b1   = min(b0 + bc, nblk);
    const int bmax = min(bmax_s, b1 - 1);
    float * o = out + ((int64_t) t * 4 + h) * nblk;

    for (int b = b0; b <= bmax; ++b) {
        __syncthreads();
        for (int i = threadIdx.x; i < kIdxBlk * (kIdxD / 8); i += NW * 32) {
            const int r = i / (kIdxD / 8), d8 = i % (kIdxD / 8);
            *(h8 *) (ks + r * kIdxKS + 8 * d8) = *(const h8 *) (k + (int64_t) (b * kIdxBlk + r) * sk + 8 * d8);
        }
        __syncthreads();

        float m = -INFINITY;
#pragma unroll 2
        for (int st = 0; st < kIdxBlk / 16; ++st) {
            f8 acc = {};
            const _Float16 * kr = ks + (st * 16 + c) * kIdxKS;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const h16 a = cat(*(const h8 *) (kr + 16 * s), *(const h8 *) (kr + 16 * s + 8));
                acc = wmma(a, qh[s], acc);
                acc = wmma(a, ql[s], acc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                m = fmaxf(m, acc[i]);
            }
        }
        m = fmaxf(m, __shfl_xor(m, 16, 32));
        if (tv && lane < 16) {
            o[b] = b > own ? -INFINITY : b > own - n_local ? 1e30f : m;
        }
    }
    if (tv && lane < 16) {
        for (int b = max(bmax + 1, b0); b < b1; ++b) {
            o[b] = b > own ? -INFINITY : 1e30f;
        }
    }
}

// One query (decode): index_blockmax gives each key block a block of threads in which one wave computes (its 4 useful
// WMMA columns are the 4 heads of the one query). Here wave w of key block blockIdx.x scores keys 16w..16w+15 straight
// from global memory with the same WMMA sequence, and the 8 wave maxima are combined in LDS: a maximum is exact in any
// order, so the output is the same bit for bit. out [nblk, 4] (one query), q F32 [128, 4] (head stride sq1).
__global__ void __launch_bounds__(256) index_blockmax_q1(
        const float * __restrict__ q, const int64_t sq1, const _Float16 * __restrict__ k, const int64_t sk,
        const int32_t * __restrict__ pos, float * __restrict__ out, const int nblk, const int n_local) {
    __shared__ float wm[8][4];
    const int lane = threadIdx.x & 31;
    const int w    = threadIdx.x >> 5;
    const int c    = lane & 15;
    const int h    = c & 3;  // columns 4..15 repeat the 4 heads and are dropped
    const int b    = blockIdx.x;
    const int own  = pos[0] / kIdxBlk;
    if (b > own - n_local) {
        if (threadIdx.x < 4) {
            out[(int64_t) threadIdx.x * nblk + b] = b > own ? -INFINITY : 1e30f;
        }
        return;  // the whole block of threads: b is uniform
    }
    h16 qh[8], ql[8];
    {
        const float * qp = q + h * sq1;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) {
                const float4 v = *(const float4 *) (qp + 16 * s + 4 * e4);
                const float vv[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const _Float16 hi = (_Float16) vv[e];
                    qh[s][4 * e4 + e] = hi;
                    ql[s][4 * e4 + e] = (_Float16) (vv[e] - (float) hi);
                }
            }
        }
    }
    f8 acc = {};
    const _Float16 * kr = k + (int64_t) (b * kIdxBlk + 16 * w + c) * sk;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const h16 a = cat(*(const h8 *) (kr + 16 * s), *(const h8 *) (kr + 16 * s + 8));
        acc = wmma(a, qh[s], acc);
        acc = wmma(a, ql[s], acc);
    }
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m = fmaxf(m, acc[i]);
    }
    m = fmaxf(m, __shfl_xor(m, 16, 32));
    if (lane < 4) {
        wm[w][lane] = m;
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        float mm = wm[0][threadIdx.x];
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            mm = fmaxf(mm, wm[i][threadIdx.x]);
        }
        out[(int64_t) threadIdx.x * nblk + b] = mm;
    }
}

// Block-sparse attention. A block of G waves takes G consecutive queries of one KV head hd, one wave per query: the
// 16 query heads of hd are the 16 WMMA columns. The block walks the union of the key blocks its queries selected (idx),
// stages each one's V^T in LDS once, and every wave whose query selected it adds it to its online softmax. Blocks in
// the future of a query are dropped; the own block is cut at pos[t]. Same arithmetic as ggml's F16 flash attention:
// Q, K, V and the probabilities in F16, the products accumulated in F32, the softmax in F32.
// q F32 [128, 16*4, T] (strides sq1 head, sq2 token, floats); kc, vc F16 [128, 4, n] (strides skv1 head, skv2 position,
// halves); idx I32 [nk, 4, T] (contiguous, nk <= 16); out F32 [128, 64, T] (contiguous).
static constexpr int kAttD = 128, kAttBlk = 128, kAttG = 16, kAttVW = 68;  // VW: LDS row stride of V^T in key pairs

// SPLIT (one query, T == 1): block x takes only selection x of its KV head and writes that block's partial softmax to
// out as a record of kAttRec floats at [hd, x]: the running maximum m[16] (log2 units), the sum l[16] and the
// unnormalized output o[16][128] (row = query head); sparse_attn_merge then combines a head's records. With one query the
// plain kernel runs 4 blocks of threads, each walking all 16 selections in one wave.
static constexpr int kAttRec = 2 * kAttG + kAttG * kAttD;

template <int G, bool SPLIT = false>
__global__ void __launch_bounds__(G * 32) sparse_attn(
        const float * __restrict__ q, const int64_t sq1, const int64_t sq2,
        const _Float16 * __restrict__ kc, const _Float16 * __restrict__ vc, const int64_t skv1, const int64_t skv2,
        const int32_t * __restrict__ idx, const int nk, const int32_t * __restrict__ pos,
        float * __restrict__ out, const int T, const float scale) {
    constexpr int NT = G * 32, NE = G * 16;
    static_assert(NE <= NT && (NE & (NE - 1)) == 0 && G <= 32, "G");
    __shared__ uint32_t vt[kAttD * kAttVW];  // V^T of the current block: (V[2kp][d], V[2kp+1][d]) at d*VW + kp
    __shared__ uint32_t ent[NE];             // (block << 5 | wave) per selection, sorted
    __shared__ uint32_t ublk[NE], umask[NE];
    __shared__ int wtot[NE / 32];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int w    = tid >> 5;
    const int hd   = blockIdx.y;
    const int t0   = SPLIT ? 0 : blockIdx.x * G;
    const int j    = lane & 15;
    const int hi   = lane >> 4;

    // the union of the selected blocks, and which waves selected each one
    if (tid < NE) {
        const int t = t0 + tid / 16, k = tid % 16;
        uint32_t key = 0xFFFFFFFFu;
        if (t < T && k < nk && (!SPLIT || k == (int) blockIdx.x)) {
            const int b = idx[((int64_t) t * 4 + hd) * nk + k];
            if (b >= 0 && b <= pos[t] / kAttBlk) {
                key = (uint32_t) b << 5 | (uint32_t) (tid / 16);
            }
        }
        ent[tid] = key;
        umask[tid] = 0;
    }
    __syncthreads();
    for (int kk = 2; kk <= NE; kk <<= 1) {
        for (int jj = kk >> 1; jj > 0; jj >>= 1) {
            if (tid < NE / 2) {
                const int lo = 2 * jj * (tid / jj) + tid % jj, up = (lo & kk) == 0;
                const uint32_t x = ent[lo], y = ent[lo + jj];
                if ((x > y) == up) {
                    ent[lo] = y;
                    ent[lo + jj] = x;
                }
            }
            __syncthreads();
        }
    }
    uint32_t key = 0xFFFFFFFFu;
    bool isnew = false;
    if (tid < NE) {
        key = ent[tid];
        isnew = key != 0xFFFFFFFFu && (tid == 0 || (ent[tid - 1] >> 5) != (key >> 5));
    }
    const uint32_t bal = (uint32_t) __ballot(isnew);
    if (tid < NE && lane == 0) {
        wtot[w] = __popc(bal);
    }
    __syncthreads();
    int U = 0, base = 0;
    for (int i = 0; i < NE / 32; ++i) {
        base += i < w ? wtot[i] : 0;
        U += wtot[i];
    }
    if (tid < NE && key != 0xFFFFFFFFu) {
        const int incl = base + __popc(bal & ((2u << lane) - 1u));
        if (isnew) {
            ublk[incl - 1] = key >> 5;
        }
        atomicOr(&umask[incl - 1], 1u << (key & 31));
    }

    const int t = t0 + w;
    const bool live = t < T;
    const int p = live ? pos[t] : 0;
    const int own = p / kAttBlk;
    const float sl2 = scale * 1.44269504088896341f;

    h16 qf[8];
    if (live) {
        const float * qp = q + (int64_t) (hd * kAttG + j) * sq1 + (int64_t) t * sq2;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) {
                const float4 v = *(const float4 *) (qp + 16 * s + 4 * e4);
                qf[s][4 * e4 + 0] = (_Float16) v.x;
                qf[s][4 * e4 + 1] = (_Float16) v.y;
                qf[s][4 * e4 + 2] = (_Float16) v.z;
                qf[s][4 * e4 + 3] = (_Float16) v.w;
            }
        }
    }
    f8 oacc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        oacc[m] = f8{};
    }
    float m_run = -INFINITY, l_run = 0.0f;
    const _Float16 * kh = kc + hd * skv1;
    const _Float16 * vh = vc + hd * skv1;

    // V^T staging: item = tid + NT*r covers key pair kp = item % 64 and dims 8*(item / 64) .. +7
    constexpr int NR = 1024 / NT;
    h8 va[NR], vb[NR];
    auto vload = [&](int b) {
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int item = tid + NT * r, kp = item & 63, c8 = item >> 6;
            const _Float16 * vr = vh + (int64_t) (b * kAttBlk + 2 * kp) * skv2 + 8 * c8;
            va[r] = *(const h8 *) vr;
            vb[r] = *(const h8 *) (vr + skv2);
        }
    };
    __syncthreads();  // ublk, umask
    if (U > 0) {
        vload(ublk[0]);
    }
    for (int u = 0; u < U; ++u) {
        const int b = ublk[u];
        const uint32_t msk = umask[u];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int item = tid + NT * r, kp = item & 63, c8 = item >> 6;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                union { _Float16 h[2]; uint32_t u32; } pk;
                pk.h[0] = va[r][e];
                pk.h[1] = vb[r][e];
                vt[(8 * c8 + e) * kAttVW + kp] = pk.u32;
            }
        }
        __syncthreads();
        if (u + 1 < U) {
            vload(ublk[u + 1]);
        }
        if (msk >> w & 1) {
            const int nvalid = b == own ? p - own * kAttBlk + 1 : kAttBlk;
            for (int st = 0; st * 16 < nvalid; ++st) {
                const int key0 = b * kAttBlk + st * 16;
                f8 sacc = {};
                {
                    const _Float16 * kr = kh + (int64_t) (key0 + j) * skv2;
#pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        const h16 a = cat(*(const h8 *) (kr + 16 * s), *(const h8 *) (kr + 16 * s + 8));
                        sacc = wmma(a, qf[s], sacc);
                    }
                }
                float mx = -INFINITY;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sacc[i] = st * 16 + 2 * i + hi < nvalid ? sacc[i] * sl2 : -INFINITY;
                    mx = fmaxf(mx, sacc[i]);
                }
                mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
                const float m_new = fmaxf(m_run, mx);
                const float alpha = exp2f(m_run - m_new);
                float ls = 0.0f;
                float pv[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    pv[i] = exp2f(sacc[i] - m_new);
                    ls += pv[i];
                }
                ls += __shfl_xor(ls, 16, 32);
                l_run = l_run * alpha + ls;
                m_run = m_new;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    oacc[m] *= alpha;
                }
                h16 pb;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float other = __shfl_xor(pv[i], 16, 32);
                    pb[2 * i]     = (_Float16) (hi ? other : pv[i]);
                    pb[2 * i + 1] = (_Float16) (hi ? pv[i] : other);
                }
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const uint32_t * vrow = vt + (16 * m + j) * kAttVW + 8 * st;
                    union { uint4 u[2]; h16 h; } av;
                    av.u[0] = *(const uint4 *) vrow;
                    av.u[1] = *(const uint4 *) (vrow + 4);
                    oacc[m] = wmma(av.h, pb, oacc[m]);
                }
            }
        }
        __syncthreads();
    }

    if constexpr (SPLIT) {
        if (w == 0) {  // the one query's wave
            float * rec = out + ((int64_t) hd * gridDim.x + blockIdx.x) * kAttRec;
            if (hi == 0) {
                rec[j] = m_run;
                rec[kAttG + j] = l_run;
            }
#pragma unroll
            for (int m = 0; m < 8; ++m) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    rec[2 * kAttG + j * kAttD + 16 * m + 2 * i + hi] = oacc[m][i];
                }
            }
        }
        return;
    }
    if (live) {
        const float inv = l_run > 0.0f ? 1.0f / l_run : 0.0f;
        float * op = out + ((int64_t) t * (4 * kAttG) + hd * kAttG + j) * kAttD;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                op[16 * m + 2 * i + hi] = oacc[m][i] * inv;
            }
        }
    }
}

// Combines the nk records per KV head of sparse_attn<G, true> in selection order: out F32 [128, 64] for the one query.
// Grid (4 KV heads, 16 query heads), one thread per output dimension.
__global__ void __launch_bounds__(kAttD) sparse_attn_merge(const float * __restrict__ part, const int nk, float * __restrict__ out) {
    const int hd = blockIdx.x, j = blockIdx.y, d = threadIdx.x;
    const float * rec0 = part + (int64_t) hd * nk * kAttRec;
    float mx = -INFINITY;
    for (int s = 0; s < nk; ++s) {
        mx = fmaxf(mx, rec0[(int64_t) s * kAttRec + j]);
    }
    float l = 0.0f, o = 0.0f;
    for (int s = 0; s < nk; ++s) {
        const float * rec = rec0 + (int64_t) s * kAttRec;
        if (rec[j] == -INFINITY) {
            continue;  // a selection without keys (also when every one is empty: mx is -inf)
        }
        const float f = exp2f(rec[j] - mx);
        l += rec[kAttG + j] * f;
        o += rec[2 * kAttG + j * kAttD + d] * f;
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    out[((int64_t) hd * kAttG + j) * kAttD + d] = o * inv;
}

// F32 GEMM for ggml's layout, both operands contiguous along k: C[n][m] = sum_k A[m][k] * B[n][k] (row strides lda,
// ldb, ldc in floats). rocBLAS has no tuned F32 kernels for gfx1151: its SGEMM ran the indexer projection
// (640 x 6144 x 6144) at 2.7 TFLOPS and the router (84 x 6144 x 6144) at 1.2 (kbench/gemm32, 2026-12-29).
// A block of 256 threads computes a 128 x 16*NJ tile (m x n), each thread an 8 x NJ piece: m = 4*tm + {0..3} and
// 64 + 4*tm + {0..3}, n = 4*tn + {0..3} (and 64 + 4*tn + {0..3} when NJ is 8). Tiles go through LDS 16 values of k at a
// time, and the next step's tiles are read into registers while the current one is multiplied. NJ 4 doubles the blocks
// for a matrix of few rows. Requires K % 16 == 0 and 16-byte aligned rows. The k loop is not unrolled: unrolled, the
// compiler hoisted every LDS load and spilled 106 registers (1.9 TFLOPS against 9.0).
static constexpr int kSgB = 128, kSgK = 16, kSgLS = kSgB + 4;

template <int NJ>
__global__ void __launch_bounds__(256) sgemm_tn(
        const float * __restrict__ A, const int64_t lda, const float * __restrict__ B, const int64_t ldb,
        float * __restrict__ C, const int64_t ldc, const int M, const int N, const int K) {
    __shared__ float as[kSgK * kSgLS];
    __shared__ float bs[kSgK * (16 * NJ + 4)];
    static_assert(NJ == 4 || NJ == 8, "NJ");
    constexpr int BN = 16 * NJ, BLS = BN + 4, NRB = NJ / 4;  // NRB: B staging items per thread
    const int tid = threadIdx.x;
    const int tm  = tid & 15, tn = tid >> 4;
    const int m0  = blockIdx.x * kSgB, n0 = blockIdx.y * BN;

    // staging: item tid + 256*r is row item/4 of the tile and k values 4*(item%4) .. +3 of the step
    const float * ap[2];
    const float * bp[NRB];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int item = tid + 256 * r, row = item >> 2, kq = item & 3;
        ap[r] = A + (int64_t) min(m0 + row, M - 1) * lda + 4 * kq;
        if (r < NRB) {
            bp[r] = B + (int64_t) min(n0 + row, N - 1) * ldb + 4 * kq;
        }
    }
    float4 ra[2], rb[NRB];
    auto gload = [&](const int k0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            ra[r] = *(const float4 *) (ap[r] + k0);
            if (r < NRB) {
                rb[r] = *(const float4 *) (bp[r] + k0);
            }
        }
    };
    auto sstore = [&]() {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int item = tid + 256 * r, row = item >> 2, k4 = 4 * (item & 3);
            as[(k4 + 0) * kSgLS + row] = ra[r].x;
            as[(k4 + 1) * kSgLS + row] = ra[r].y;
            as[(k4 + 2) * kSgLS + row] = ra[r].z;
            as[(k4 + 3) * kSgLS + row] = ra[r].w;
            if (r < NRB) {
                bs[(k4 + 0) * BLS + row] = rb[r].x;
                bs[(k4 + 1) * BLS + row] = rb[r].y;
                bs[(k4 + 2) * BLS + row] = rb[r].z;
                bs[(k4 + 3) * BLS + row] = rb[r].w;
            }
        }
    };

    float acc[NJ][8];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[j][i] = 0.0f;
        }
    }
    gload(0);
    sstore();
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += kSgK) {
        const bool more = k0 + kSgK < K;
        if (more) {
            gload(k0 + kSgK);
        }
#pragma unroll 1
        for (int kk = 0; kk < kSgK; ++kk) {
            const float4 a0 = *(const float4 *) (as + kk * kSgLS + 4 * tm);
            const float4 a1 = *(const float4 *) (as + kk * kSgLS + 64 + 4 * tm);
            const float4 b0 = *(const float4 *) (bs + kk * BLS + 4 * tn);
            const float4 b1 = NJ == 8 ? *(const float4 *) (bs + kk * BLS + 64 + 4 * tn) : b0;
            const float a[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            const float b[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[j][i] = fmaf(a[i], b[j], acc[j][i]);
                }
            }
        }
        __syncthreads();
        if (more) {
            sstore();
            __syncthreads();
        }
    }
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int n = n0 + (j < 4 ? 4 * tn + j : 64 + 4 * tn + j - 4);
        if (n >= N) {
            continue;
        }
        float * cp = C + (int64_t) n * ldc;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = m0 + 64 * h + 4 * tm;
            if (m + 3 < M) {
                *(float4 *) (cp + m) = make_float4(acc[j][4 * h], acc[j][4 * h + 1], acc[j][4 * h + 2], acc[j][4 * h + 3]);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (m + i < M) {
                        cp[m + i] = acc[j][4 * h + i];
                    }
                }
            }
        }
    }
}

// sgemm_tn for a matrix of at most 16*MR rows (the router, 84): a block of 256 threads computes all rows x NB tokens, thread
// (tm, tn) rows tm + 16*i (i < MR) and tokens NB/16 * tn + j (j < NB/16). KS values of k per LDS step; the next step is
// read into registers while the current one is multiplied. Each output is the same chain of fused multiply-adds over k
// as in sgemm_tn, so the result is bit-identical; at 84 x 6144 it takes 2.17 / 2.45 / 3.48 ms at 8192 / 10240 / 16384
// columns against sgemm_tn<8>'s 4.5-5.5 / 21.5 / 21-27 (kbench/router, gfx1151, 2026-12-29), whose 128-row tile
// wastes a third of its work there and leaves the GPU short of blocks.
template <int MR, int NB, int KS>
__global__ void __launch_bounds__(256) sgemm_tn_skinny(const float * __restrict__ A, const int64_t lda, const float * __restrict__ B,
                                              const int64_t ldb, float * __restrict__ C, const int64_t ldc, const int M,
                                              const int N, const int K) {
    constexpr int MB = 16 * MR, NJ = NB / 16, ALS = MB + 4, BLS = NB + 4;
    constexpr int AQ = MB * KS / 4 / 256, BQ = NB * KS / 4 / 256;  // float4 staging items per thread
    static_assert(AQ * 256 * 4 == MB * KS && BQ * 256 * 4 == NB * KS, "tile");
    __shared__ float as[KS * ALS];
    __shared__ float bs[KS * BLS];
    const int tid = threadIdx.x, tm = tid & 15, tn = tid >> 4, n0 = blockIdx.x * NB;
    constexpr int KQ = KS / 4;  // float4 per row per step
    const float * ap[AQ];
    const float * bp[BQ];
#pragma unroll
    for (int r = 0; r < AQ; ++r) {
        const int item = tid + 256 * r, row = item / KQ, kq = item % KQ;
        ap[r] = A + (int64_t) min(row, M - 1) * lda + 4 * kq;
    }
#pragma unroll
    for (int r = 0; r < BQ; ++r) {
        const int item = tid + 256 * r, row = item / KQ, kq = item % KQ;
        bp[r] = B + (int64_t) min(n0 + row, N - 1) * ldb + 4 * kq;
    }
    float4 ra[AQ], rb[BQ];
    auto gload = [&](const int k0) {
#pragma unroll
        for (int r = 0; r < AQ; ++r) ra[r] = *(const float4 *) (ap[r] + k0);
#pragma unroll
        for (int r = 0; r < BQ; ++r) rb[r] = *(const float4 *) (bp[r] + k0);
    };
    auto sstore = [&]() {
#pragma unroll
        for (int r = 0; r < AQ; ++r) {
            const int item = tid + 256 * r, row = item / KQ, k4 = 4 * (item % KQ);
            as[(k4 + 0) * ALS + row] = ra[r].x;
            as[(k4 + 1) * ALS + row] = ra[r].y;
            as[(k4 + 2) * ALS + row] = ra[r].z;
            as[(k4 + 3) * ALS + row] = ra[r].w;
        }
#pragma unroll
        for (int r = 0; r < BQ; ++r) {
            const int item = tid + 256 * r, row = item / KQ, k4 = 4 * (item % KQ);
            bs[(k4 + 0) * BLS + row] = rb[r].x;
            bs[(k4 + 1) * BLS + row] = rb[r].y;
            bs[(k4 + 2) * BLS + row] = rb[r].z;
            bs[(k4 + 3) * BLS + row] = rb[r].w;
        }
    };
    float acc[MR][NJ];
#pragma unroll
    for (int i = 0; i < MR; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) acc[i][j] = 0.0f;
    gload(0);
    sstore();
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += KS) {
        const bool more = k0 + KS < K;
        if (more) gload(k0 + KS);
#pragma unroll 1
        for (int kk = 0; kk < KS; ++kk) {
            float a[MR], b[NJ];
#pragma unroll
            for (int i = 0; i < MR; ++i) a[i] = as[kk * ALS + tm + 16 * i];
#pragma unroll
            for (int j = 0; j < NJ; ++j) b[j] = bs[kk * BLS + NJ * tn + j];
#pragma unroll
            for (int i = 0; i < MR; ++i)
#pragma unroll
                for (int j = 0; j < NJ; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
        if (more) {
            sstore();
            __syncthreads();
        }
    }
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int n = n0 + NJ * tn + j;
        if (n >= N) continue;
#pragma unroll
        for (int i = 0; i < MR; ++i) {
            const int m = tm + 16 * i;
            if (m < M) C[(int64_t) n * ldc + m] = acc[i][j];
        }
    }
}

// TOP_K over rows of at most 32*NPL F32 values: one wave per row keeps the row in registers and takes the k largest,
// largest first, the smaller column first on equal values. ggml's HIP path bitonic-sorts every row padded to 1024.
template <int NPL>
__global__ void __launch_bounds__(256) topk_rows(const float * __restrict__ x, int32_t * __restrict__ dst, const int ncols,
                                                 const int64_t nrows, const int k) {
    const int lane = threadIdx.x & 31;
    const int64_t row = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= nrows) {
        return;
    }
    const float * xr = x + row * ncols;
    float v[NPL];
    uint32_t gone = 0;  // bit i: v[i] taken, or past the row
#pragma unroll
    for (int i = 0; i < NPL; ++i) {
        const int c = 32 * i + lane;
        v[i] = c < ncols ? xr[c] : 0.0f;
        gone |= c < ncols ? 0u : 1u << i;
    }
    for (int r = 0; r < k; ++r) {
        float bv = -INFINITY;
        int bi = -1;
#pragma unroll
        for (int i = 0; i < NPL; ++i) {
            if (!(gone >> i & 1) && (bi < 0 || v[i] > bv)) {
                bv = v[i];
                bi = i;
            }
        }
        int bc = bi < 0 ? INT_MAX : 32 * bi + lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int   oc = __shfl_xor(bc, off, 32);
            if (ov > bv || (ov == bv && oc < bc)) {
                bv = ov;
                bc = oc;
            }
        }
        if (lane == 0) {
            dst[row * k + r] = bc;
        }
        if ((bc & 31) == lane) {
            gone |= 1u << (bc >> 5);
        }
    }
}

} // namespace mm31
