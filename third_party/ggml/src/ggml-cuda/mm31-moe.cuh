#pragma once
#include <type_traits>
// Prefill MoE matmul for the routed experts (iq2_xxs gate and up, iq3_xxs down) through F16 WMMA. ggml's MMQ path does
// int8 WMMAs over 32-value blocks and rescales every 16x16 result by both block scales on the VALU, which on RDNA3 also
// runs the WMMAs: 22.1 / 21.7 TOPS for gate / down at 8192 tokens (kbench/mmid, layer 30). Here a block of threads
// dequantizes a 128-row x 64-k weight tile to F16 in LDS through tables, reads BN token rows already converted to F16,
// and accumulates in F32 with no rescaling in the k loop: 26.9 / 26.4 TOPS (kbench/moe).
// Include after mm31.cuh, unary.cuh (ggml_cuda_op_swiglu_oai_single) and ggml-common.h (block structs, iq2xxs_grid,
// iq3xxs_grid, ksigns_iq2xs, kmask_iq2xs).

namespace mm31 {

// F16 dequantization tables, built once on the device from ggml's: g2h[i] the 8 values of iq2xxs_grid[i], g3h[i] the
// 4 of iq3xxs_grid[i], sgn[i] 0x8000 in each half whose ksigns_iq2xs[i] bit is set. A weight then costs an XOR and half
// of a packed multiply by the 32-value scale rounded to F16 (two roundings where ggml's F16 dequantization has one).
// In LDS instead of global memory the tables cost occupancy: 41.6-47.3 ms against 36.8-37.6 (kbench/moe, 6144 tokens).
struct moe_tables {
    uint4 g2h[256];
    uint2 g3h[256];
    uint4 sgn[128];
};

static __global__ void moe_tables_init(moe_tables * t) {
    const int i = threadIdx.x;
    union { _Float16 h[8]; uint4 u; } g2;
    union { _Float16 h[4]; uint2 u; } g3;
    const uint8_t * b2 = (const uint8_t *) (iq2xxs_grid + i);
    const uint8_t * b3 = (const uint8_t *) (iq3xxs_grid + i);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        g2.h[j] = (_Float16) b2[j];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        g3.h[j] = (_Float16) b3[j];
    }
    t->g2h[i] = g2.u;
    t->g3h[i] = g3.u;
    if (i < 128) {
        const uint8_t signs = ksigns_iq2xs[i];
        uint32_t m[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            m[q] = (signs & kmask_iq2xs[2 * q] ? 0x8000u : 0u) | (signs & kmask_iq2xs[2 * q + 1] ? 0x80000000u : 0u);
        }
        t->sgn[i] = make_uint4(m[0], m[1], m[2], m[3]);
    }
}

typedef _Float16 h2 __attribute__((ext_vector_type(2)));

static __device__ __forceinline__ uint32_t moe_mul2(const uint32_t v, const h2 d) {
    union { uint32_t u; h2 h; } a;
    a.u = v;
    a.h *= d;
    return a.u;
}

static constexpr int kMoeBK = 64, kMoeLS = kMoeBK + 8;

// tiles[blockIdx.y] = {expert, first, end, -}: entries [first, end) (at most BN) of the routed list sorted by expert, as
// ggml_cuda_launch_mm_ids_helper writes them (mmid.cu); expert < 0 or an empty range: nothing to do. Entry j reads input
// row rows_x[j] (x + rows_x[j] * sx, F16) and writes output row rows_c[j] (c + rows_c[j] * sc). Weights: expert e, row m
// at w + e * we + m * wr (bytes), K / 256 blocks per row. TYPE 0: iq2_xxs, 1: iq3_xxs. 64 * WM threads: 2 * WM waves in
// a WM x 2 grid, wave tile 32 rows x BN / 2 tokens, so a block covers BM = 32 * WM rows. K % 256 == 0.
// GLU false: output rows m0 .. m0 + BM - 1 of w, grid (M / BM, number of tiles), M % BM == 0.
// GLU true: w is the gate and w2 the up projection (same type and strides); the tile's first BM / 2 rows are gate rows
// m0 .. m0 + BM / 2 - 1 and the rest the same up rows, and the output is ggml_swiglu_oai(gate, up) for those rows: grid
// (2 * M / BM, number of tiles), M % (BM / 2) == 0. The gate and up values never leave the block.
// Waves per SIMD at WM 4: shared memory fits 3 blocks of 8 waves per WGP at BN 128 (36 KiB each). Without the cap the
// compiler took 250-256 VGPRs there, which fits only 5; capped it takes 179-182 with no spill. Capping BN 64 at the 8 its
// shared memory allows spilled 4 VGPRs in the iq2_xxs kernel, so it keeps the compiler's 7. At WM 8 shared memory fits 2
// blocks of 16 waves (54 KiB at BN 128, 45 KiB at BN 64), 8 waves per SIMD: capped at BN 128 the compiler takes 161-165
// VGPRs (231-237 without the cap, which fits 1 block); BN 64 takes 187-190 uncapped.
template <int WM, int BN>
constexpr int moe_waves_per_eu() {
    return BN == 128 ? (WM == 4 ? 6 : 8) : 1;
}

template <int TYPE, int BN, bool GLU, int WM = 4>
__global__ void __launch_bounds__(64 * WM) __attribute__((amdgpu_waves_per_eu(moe_waves_per_eu<WM, BN>()))) moe_hgemm(
        const moe_tables * __restrict__ tab, const char * __restrict__ w, const char * __restrict__ w2, const int64_t we,
        const int64_t wr, const _Float16 * __restrict__ x, const int64_t sx, const int32_t * __restrict__ rows_x,
        float * __restrict__ c, const int64_t sc, const int32_t * __restrict__ rows_c, const int4 * __restrict__ tiles,
        const int K, const float alpha, const float limit) {
    static_assert(BN == 64 || BN == 128, "BN");
    static_assert(WM == 4 || WM == 8, "WM");
    constexpr int NT = 64 * WM, BM = 32 * WM;
    constexpr int WN = BN / 32;  // 16-token blocks per wave
    // the weight tile, then the token tile; with GLU the up results go through it to the gate waves at the end
    __shared__ __attribute__((aligned(16))) _Float16 smem[(BM + BN) * kMoeLS];
    _Float16 * ws = smem;
    _Float16 * xs = smem + BM * kMoeLS;
    const int4 tile = tiles[blockIdx.y];
    const int e = tile.x, j0 = tile.y, nt = tile.z - tile.y;
    if (e < 0 || nt <= 0) {
        return;
    }
    const int tid = threadIdx.x, lane = tid & 31, wv = tid >> 5;
    const int cl = lane & 15, hi = lane >> 4;
    const int wm = wv % WM, wn = wv / WM;
    const int m0 = blockIdx.x * (GLU ? BM / 2 : BM);
    constexpr int BB = TYPE == 0 ? (int) sizeof(block_iq2_xxs) : (int) sizeof(block_iq3_xxs);
    constexpr int NU = TYPE == 0 ? 5 : 7;  // 16-bit words per item: d, then qs (iq2_xxs 4; iq3_xxs 4 + 2)
    // weight item: row tid / 2, 32-value sub-block 2*q + tid % 2 of the step's quarter q of the block (blocks are
    // 66 or 98 bytes, so only 2-byte aligned)
    const int lr = tid >> 1;  // the item's row of the tile
    const uint16_t * wrow = GLU ? (const uint16_t *) ((lr < BM / 2 ? w : w2) + (int64_t) e * we + (int64_t) (m0 + lr % (BM / 2)) * wr) :
                                  (const uint16_t *) (w + (int64_t) e * we + (int64_t) (m0 + lr) * wr);
    uint16_t raw[NU];
    // input items: item = tid + NT*r is token item / 8 and halves 8*(item % 8) .. +7 of the step
    constexpr int NX = BN * 8 / NT;
    uint4 rx[NX];
    int xrow[NX];
#pragma unroll
    for (int r = 0; r < NX; ++r) {
        const int t = (tid + NT * r) >> 3;
        xrow[r] = t < nt ? rows_x[j0 + t] : -1;
    }
    auto gload = [&](const int k0) {
        const int kb = k0 >> 8, sb = 2 * ((k0 >> 6) & 3) + (tid & 1);
        const uint16_t * blk = wrow + kb * (BB / 2);
        raw[0] = blk[0];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            raw[1 + u] = blk[1 + 4 * sb + u];  // iq2_xxs: qs[4*sb .. +3]; iq3_xxs: grid bytes 8*sb .. +7
        }
        if constexpr (TYPE == 1) {
            raw[5] = blk[1 + 32 + 2 * sb];  // iq3_xxs scales and signs: bytes QK_K/4 + 4*sb .. +3 of qs
            raw[6] = blk[1 + 32 + 2 * sb + 1];
        }
#pragma unroll
        for (int r = 0; r < NX; ++r) {
            rx[r] = xrow[r] >= 0 ? *(const uint4 *) (x + (int64_t) xrow[r] * sx + k0 + 8 * ((tid + NT * r) & 7)) :
                                   make_uint4(0, 0, 0, 0);
        }
    };
    auto sstore = [&]() {
        union { uint16_t u; _Float16 h; } dh;
        dh.u = raw[0];
        const float dd = (float) dh.h;
        uint4 * dst = (uint4 *) (ws + (tid >> 1) * kMoeLS + 32 * (tid & 1));
        if constexpr (TYPE == 0) {
            const uint8_t aux8[4] = { (uint8_t) raw[1], (uint8_t) (raw[1] >> 8), (uint8_t) raw[2], (uint8_t) (raw[2] >> 8) };
            const uint32_t aux32 = raw[3] | ((uint32_t) raw[4] << 16);
            const _Float16 ds = (_Float16) (dd * (0.5f + (aux32 >> 28)) * 0.25f);
            const h2 d2 = { ds, ds };
#pragma unroll
            for (int il = 0; il < 4; ++il) {
                const uint4 g = tab->g2h[aux8[il]], m = tab->sgn[(aux32 >> 7 * il) & 127];
                dst[il] = make_uint4(moe_mul2(g.x ^ m.x, d2), moe_mul2(g.y ^ m.y, d2), moe_mul2(g.z ^ m.z, d2),
                                     moe_mul2(g.w ^ m.w, d2));
            }
        } else {
            const uint8_t q3[8] = { (uint8_t) raw[1], (uint8_t) (raw[1] >> 8), (uint8_t) raw[2], (uint8_t) (raw[2] >> 8),
                                    (uint8_t) raw[3], (uint8_t) (raw[3] >> 8), (uint8_t) raw[4], (uint8_t) (raw[4] >> 8) };
            const uint32_t aux32 = raw[5] | ((uint32_t) raw[6] << 16);
            const _Float16 ds = (_Float16) (dd * (0.5f + (aux32 >> 28)) * 0.5f);
            const h2 d2 = { ds, ds };
#pragma unroll
            for (int il = 0; il < 4; ++il) {
                const uint2 g1 = tab->g3h[q3[2 * il + 0]], g2 = tab->g3h[q3[2 * il + 1]];
                const uint4 m = tab->sgn[(aux32 >> 7 * il) & 127];
                dst[il] = make_uint4(moe_mul2(g1.x ^ m.x, d2), moe_mul2(g1.y ^ m.y, d2), moe_mul2(g2.x ^ m.z, d2),
                                     moe_mul2(g2.y ^ m.w, d2));
            }
        }
#pragma unroll
        for (int r = 0; r < NX; ++r) {
            const int item = tid + NT * r;
            *(uint4 *) (xs + (item >> 3) * kMoeLS + 8 * (item & 7)) = rx[r];
        }
    };

    const int wcols = nt - (BN / 2) * wn;  // tokens of the tile left for this wave's half
    // A wave whose tokens of the tile are all past its end does no WMMA (wave-uniform), so a partly filled tile costs
    // about what a narrower tile would, and each expert's last tile adapts to its own count. Full tiles run a copy of the
    // loop without the checks: inside the loop they cost 2.4% at 8192 tokens (kbench/mmid).
    f8 acc[2][WN] = {};
    auto run = [&](auto full) {
        gload(0);
        sstore();
        __syncthreads();
        for (int k0 = 0; k0 < K; k0 += kMoeBK) {
            const bool more = k0 + kMoeBK < K;
            if (more) {
                gload(k0 + kMoeBK);
            }
            if (decltype(full)::value || wcols > 0) {
#pragma unroll
                for (int ks = 0; ks < kMoeBK / 16; ++ks) {
                    h16 a[2], b[WN];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const _Float16 * ar = ws + (32 * wm + 16 * i + cl) * kMoeLS + 16 * ks;
                        a[i] = cat(*(const h8 *) ar, *(const h8 *) (ar + 8));
                    }
#pragma unroll
                    for (int jn = 0; jn < WN; ++jn) {
                        if (decltype(full)::value || 16 * jn < wcols) {
                            const _Float16 * br = xs + ((BN / 2) * wn + 16 * jn + cl) * kMoeLS + 16 * ks;
                            b[jn] = cat(*(const h8 *) br, *(const h8 *) (br + 8));
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
#pragma unroll
                        for (int jn = 0; jn < WN; ++jn) {
                            if (decltype(full)::value || 16 * jn < wcols) {
                                acc[i][jn] = wmma(a[i], b[jn], acc[i][jn]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (more) {
                sstore();
                __syncthreads();
            }
        }
    };
    if (nt == BN) {
        run(std::true_type{});
    } else {
        run(std::false_type{});
    }
    // acc[i][jn][v]: tile row 32*wm + 16*i + 2*v + hi, token (BN/2)*wn + 16*jn + cl of the tile
    if constexpr (GLU) {
        // The up waves (wm >= WM / 2) pass their results to the gate waves holding the same rows and tokens, one row
        // fragment i at a time (16 rows per gate wave per pass), so the exchange fits the tiles' shared memory.
        constexpr int ES = BN + 4, HW = WM / 2;  // floats per row of the exchange; gate waves along M
        static_assert(16 * HW * ES * sizeof(float) <= sizeof(smem), "exchange");
        float * ex = (float *) smem;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            __syncthreads();  // every wave is done with the tiles, or with the previous pass
            if (wm >= HW) {
#pragma unroll
                for (int jn = 0; jn < WN; ++jn) {
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        ex[(16 * (wm - HW) + 2 * v + hi) * ES + (BN / 2) * wn + 16 * jn + cl] = acc[i][jn][v];
                    }
                }
            }
            __syncthreads();
            if (wm < HW) {
#pragma unroll
                for (int jn = 0; jn < WN; ++jn) {
                    const int t = (BN / 2) * wn + 16 * jn + cl;
                    if (t < nt) {
                        float * cr = c + (int64_t) rows_c[j0 + t] * sc + m0 + 32 * wm + 16 * i + hi;
#pragma unroll
                        for (int v = 0; v < 8; ++v) {
                            const float up = ex[(16 * wm + 2 * v + hi) * ES + t];
                            cr[2 * v] = ggml_cuda_op_swiglu_oai_single(acc[i][jn][v], up, alpha, limit);
                        }
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int jn = 0; jn < WN; ++jn) {
            const int t = (BN / 2) * wn + 16 * jn + cl;
            if (t < nt) {
                float * cr = c + (int64_t) rows_c[j0 + t] * sc + m0 + 32 * wm + hi;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        cr[16 * i + 2 * v] = acc[i][jn][v];
                    }
                }
            }
        }
    }
}

} // namespace mm31
