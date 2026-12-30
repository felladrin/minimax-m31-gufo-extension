// ggml internal ops around the MiniMax-M3.1 kernels in mm31.cuh (RDNA3/3.5 only, see the supported checks).
#include "common.cuh"
#include "convert.cuh"
#include "internal-ops.cuh"
#include "mm31.cuh"
#include "unary.cuh"
#include "mm31-moe.cuh"
#include "mmid.cuh"

#include <hipblaslt/hipblaslt.h>

#include <map>
#include <mutex>
#include <tuple>


static bool mm31_wmma_device() {
    return GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
}

static bool mm31_aligned16(const ggml_tensor * t) {
    return ((uintptr_t) t->data) % 16 == 0 && t->nb[0] == ggml_type_size(t->type) &&
        t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && t->nb[3] % 16 == 0;
}

// "mm31_index_blockmax": q F32 [128, 4, T], k F16 [128, n >= 128*nblk], pos I32 [T] -> F32 [nblk, 4, T];
// op param 0: the number of forced local blocks
bool ggml_cuda_mm31_index_blockmax_supported(const ggml_tensor * op) {
    const ggml_tensor * q   = op->src[0];
    const ggml_tensor * k   = op->src[1];
    const ggml_tensor * pos = op->src[2];
    return q && k && pos && mm31_wmma_device() &&
        q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && pos->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32 &&
        q->ne[0] == mm31::kIdxD && q->ne[1] == 4 && q->ne[3] == 1 && k->ne[0] == mm31::kIdxD &&
        k->ne[1] >= op->ne[0] * mm31::kIdxBlk && k->ne[2] == 1 && k->ne[3] == 1 &&
        pos->ne[0] == q->ne[2] && ggml_is_contiguous(pos) &&
        op->ne[1] == 4 && op->ne[2] == q->ne[2] && op->ne[3] == 1 && ggml_is_contiguous(op) &&
        mm31_aligned16(q) && mm31_aligned16(k);
}

void ggml_cuda_mm31_index_blockmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q   = dst->src[0];
    const ggml_tensor * k   = dst->src[1];
    const ggml_tensor * pos = dst->src[2];
    const int n_local = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int T       = (int) q->ne[2];
    const int nblk    = (int) dst->ne[0];
    if (T == 1) {
        mm31::index_blockmax_q1<<<nblk, 256, 0, ctx.stream()>>>((const float *) q->data, q->nb[1] / 4,
            (const _Float16 *) k->data, k->nb[1] / 2, (const int32_t *) pos->data, (float *) dst->data, nblk, n_local);
        return;
    }
    // measured on gfx1151: 8 waves, 8 key blocks per block of threads; one block when few queries leave the GPU idle
    constexpr int nw = 8;
    const int bc = T >= 32 ? 8 : 1;
    const dim3 grid((T + nw * 4 - 1) / (nw * 4), (nblk + bc - 1) / bc);
    mm31::index_blockmax<nw><<<grid, nw * 32, 0, ctx.stream()>>>(
        (const float *) q->data, q->nb[1] / 4, q->nb[2] / 4, (const _Float16 *) k->data, k->nb[1] / 2,
        (const int32_t *) pos->data, (float *) dst->data, T, nblk, n_local, bc);
}

// "mm31_sparse_attn": q F32 [128, 64, T], kc and vc F16 [128, 4, n], pos I32 [T], then the selections of each token chunk
// in order, idx I32 [nk <= 16, 4, t] (the chunks' t sum to T) -> F32 [128, 64, T]; op param 0: the softmax scale (float)
bool ggml_cuda_mm31_sparse_attn_supported(const ggml_tensor * op) {
    const ggml_tensor * q   = op->src[0];
    const ggml_tensor * kc  = op->src[1];
    const ggml_tensor * vc  = op->src[2];
    const ggml_tensor * pos = op->src[3];
    if (!(q && kc && vc && pos && op->src[4] && mm31_wmma_device())) {
        return false;
    }
    const int64_t T = q->ne[2];
    int64_t covered = 0;
    for (int i = 4; i < GGML_MAX_SRC && op->src[i]; ++i) {
        const ggml_tensor * idx = op->src[i];
        if (idx->type != GGML_TYPE_I32 || idx->ne[0] < 1 || idx->ne[0] > 16 || idx->ne[1] != 4 || idx->ne[3] != 1 ||
            !ggml_is_contiguous(idx)) {
            return false;
        }
        covered += idx->ne[2];
    }
    return covered == T && q->type == GGML_TYPE_F32 && kc->type == GGML_TYPE_F16 && vc->type == GGML_TYPE_F16 &&
        pos->type == GGML_TYPE_I32 && op->type == GGML_TYPE_F32 &&
        q->ne[0] == mm31::kAttD && q->ne[1] == 4 * mm31::kAttG && q->ne[3] == 1 &&
        kc->ne[0] == mm31::kAttD && kc->ne[1] == 4 && vc->ne[0] == mm31::kAttD && vc->ne[1] == 4 &&
        kc->nb[1] == vc->nb[1] && kc->nb[2] == vc->nb[2] && kc->ne[2] == vc->ne[2] && kc->ne[3] == 1 && vc->ne[3] == 1 &&
        kc->ne[2] % mm31::kAttBlk == 0 && pos->ne[0] == T && ggml_is_contiguous(pos) &&
        op->ne[0] == mm31::kAttD && op->ne[1] == 4 * mm31::kAttG && op->ne[2] == T && op->ne[3] == 1 &&
        ggml_is_contiguous(op) && mm31_aligned16(q) && mm31_aligned16(kc) && mm31_aligned16(vc);
}

void ggml_cuda_mm31_sparse_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q   = dst->src[0];
    const ggml_tensor * kc  = dst->src[1];
    const ggml_tensor * vc  = dst->src[2];
    const ggml_tensor * pos = dst->src[3];
    const float scale = ggml_get_op_params_f32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int T = (int) q->ne[2];
    if (T == 1) {
        // decode: a block of threads per selection and KV head, then the merge of each head's partials
        const ggml_tensor * idx = dst->src[4];
        const int nk = (int) idx->ne[0];
        ggml_cuda_pool_alloc<float> part(ctx.pool(), (size_t) 4 * nk * mm31::kAttRec);
        constexpr int gs = 4;  // measured on gfx1151 (kbench/attn1, 25,772 positions): 4 waves 35.7 us, 8 36.5, 16 45.5
        mm31::sparse_attn<gs, true><<<dim3(nk, 4), gs * 32, 0, ctx.stream()>>>(
            (const float *) q->data, q->nb[1] / 4, q->nb[2] / 4, (const _Float16 *) kc->data, (const _Float16 *) vc->data,
            kc->nb[1] / 2, kc->nb[2] / 2, (const int32_t *) idx->data, nk, (const int32_t *) pos->data, part.get(), T, scale);
        mm31::sparse_attn_merge<<<dim3(4, mm31::kAttG), mm31::kAttD, 0, ctx.stream()>>>(part.get(), nk, (float *) dst->data);
        return;
    }
    // one launch per chunk of selections, each grouping its queries from the chunk's first token as the separate ops did
    constexpr int g = 16;  // queries per block of threads, measured on gfx1151 (8 was 1.3x slower)
    int64_t t0 = 0;
    for (int i = 4; i < GGML_MAX_SRC && dst->src[i]; ++i) {
        const ggml_tensor * idx = dst->src[i];
        const int tc = (int) idx->ne[2];
        mm31::sparse_attn<g><<<dim3((tc + g - 1) / g, 4), g * 32, 0, ctx.stream()>>>(
            (const float *) q->data + t0 * (q->nb[2] / 4), q->nb[1] / 4, q->nb[2] / 4, (const _Float16 *) kc->data,
            (const _Float16 *) vc->data, kc->nb[1] / 2, kc->nb[2] / 2, (const int32_t *) idx->data, (int) idx->ne[0],
            (const int32_t *) pos->data + t0, (float *) dst->data + t0 * (dst->nb[2] / 4), tc, scale);
        t0 += tc;
    }
}

// F32 x F32 matmul with mm31::sgemm_tn in place of rocBLAS's SGEMM (see mm31.cuh): 2D, rows contiguous along k and
// 16-byte aligned, k a multiple of 16, at least 32 columns (fewer go to ggml's mat-vec kernels). Returns false, having
// done nothing, when the shapes do not fit.
bool ggml_cuda_mm31_sgemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (!mm31_wmma_device() || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    if (src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] != N || K % mm31::kSgK != 0 || N < 32 || M > INT32_MAX || N > INT32_MAX ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        !mm31_aligned16(src0) || !mm31_aligned16(src1) || !mm31_aligned16(dst) || (N + mm31::kSgB - 1) / mm31::kSgB > 65535) {
        return false;
    }
    if (M <= 96 && K % 32 == 0) {  // the router: sgemm_tn_skinny steps k by 32
        mm31::sgemm_tn_skinny<6, 64, 32><<<(N + 63) / 64, 256, 0, ctx.stream()>>>(
            (const float *) src0->data, src0->nb[1] / 4, (const float *) src1->data, src1->nb[1] / 4,
            (float *) dst->data, dst->nb[1] / 4, (int) M, (int) N, (int) K);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    mm31::sgemm_tn<8><<<dim3((M + mm31::kSgB - 1) / mm31::kSgB, (N + mm31::kSgB - 1) / mm31::kSgB), 256, 0, ctx.stream()>>>(
        (const float *) src0->data, src0->nb[1] / 4, (const float *) src1->data, src1->nb[1] / 4,
        (float *) dst->data, dst->nb[1] / 4, (int) M, (int) N, (int) K);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// Dense quantized matmuls over many tokens (prefill) through F16 and hipBLASLt instead of MMQ. On gfx1151 hipBLASLt runs
// F16 x F16 with F32 accumulation at 26-48 TOPS on this model's dense shapes, MMQ at about 23 (kbench/lt, kbench/hgemm).
// Only an F16 output is fast: with an F32 output its best kernel reaches 26 TOPS, its default 5.7. So the product goes to
// F16 scaled by 2^-6, far below the F16 limit of 65504, and is widened to F32 with the scale undone.
static constexpr int64_t kBltMinTokens = 512;
static constexpr float   kBltScale     = 64.0f;

#define MM31_BLT_CHECK(x)                                                              \
    do {                                                                               \
        const hipblasStatus_t st_ = (x);                                               \
        if (st_ != HIPBLAS_STATUS_SUCCESS) {                                           \
            GGML_ABORT("%s failed: hipBLASLt status %d", #x, (int) st_);                \
        }                                                                              \
    } while (0)

// y = s*x, with add y = add + s*x, with add2 too y = add2 + (add + s*x): the rounding of a widen followed by one or two
// ADDs (add and add2 may be y itself)
static __global__ void mm31_widen_f16(const half2 * __restrict__ x, float4 * y, const int64_t n4, const float s,
                                      const float4 * add, const float4 * add2) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float2 a = __half22float2(x[2*i]);
        const float2 b = __half22float2(x[2*i + 1]);
        float4 v = make_float4(s*a.x, s*a.y, s*b.x, s*b.y);
        if (add) {
            const float4 r = add[i];
            v = make_float4(r.x + v.x, r.y + v.y, r.z + v.z, r.w + v.w);
        }
        if (add2) {
            const float4 r = add2[i];
            v = make_float4(r.x + v.x, r.y + v.y, r.z + v.z, r.w + v.w);
        }
        y[i] = v;
    }
}

namespace {
struct mm31_blt_plan {
    hipblasLtMatrixLayout_t a, b, c;
    hipblasLtMatmulAlgo_t   algo;
    size_t                  workspace;
};

struct mm31_blt_state {
    std::mutex            mu;
    hipblasLtHandle_t     handle = nullptr;
    hipblasLtMatmulDesc_t desc   = nullptr;
    // nullptr: hipBLASLt has no algorithm for that shape
    std::map<std::tuple<int64_t, int64_t, int64_t>, const mm31_blt_plan *> plans;
};
}

static const mm31_blt_plan * mm31_blt_get_plan(const int device, const int64_t M, const int64_t N, const int64_t K,
                                               hipblasLtHandle_t * handle, hipblasLtMatmulDesc_t * desc) {
    static mm31_blt_state states[GGML_CUDA_MAX_DEVICES];
    mm31_blt_state & s = states[device];
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.handle) {
        MM31_BLT_CHECK(hipblasLtCreate(&s.handle));
        MM31_BLT_CHECK(hipblasLtMatmulDescCreate(&s.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        const hipblasOperation_t op_t = HIPBLAS_OP_T, op_n = HIPBLAS_OP_N;
        MM31_BLT_CHECK(hipblasLtMatmulDescSetAttribute(s.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof op_t));
        MM31_BLT_CHECK(hipblasLtMatmulDescSetAttribute(s.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof op_n));
    }
    *handle = s.handle;
    *desc   = s.desc;
    const auto key = std::make_tuple(M, N, K);
    const auto it  = s.plans.find(key);
    if (it != s.plans.end()) {
        return it->second;
    }
    mm31_blt_plan * p = new mm31_blt_plan{};
    MM31_BLT_CHECK(hipblasLtMatrixLayoutCreate(&p->a, HIP_R_16F, K, M, K));
    MM31_BLT_CHECK(hipblasLtMatrixLayoutCreate(&p->b, HIP_R_16F, K, N, K));
    MM31_BLT_CHECK(hipblasLtMatrixLayoutCreate(&p->c, HIP_R_16F, M, N, M));
    hipblasLtMatmulPreference_t pref;
    MM31_BLT_CHECK(hipblasLtMatmulPreferenceCreate(&pref));
    const uint64_t max_workspace = 64ull << 20;
    MM31_BLT_CHECK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_workspace, sizeof max_workspace));
    hipblasLtMatmulHeuristicResult_t res;
    int n = 0;
    MM31_BLT_CHECK(hipblasLtMatmulAlgoGetHeuristic(s.handle, s.desc, p->a, p->b, p->c, p->c, pref, 1, &res, &n));
    MM31_BLT_CHECK(hipblasLtMatmulPreferenceDestroy(pref));
    if (n < 1) {
        GGML_LOG_WARN("%s: hipBLASLt has no algorithm for M %lld N %lld K %lld, using MMQ\n", __func__, (long long) M, (long long) N, (long long) K);
        MM31_BLT_CHECK(hipblasLtMatrixLayoutDestroy(p->a));
        MM31_BLT_CHECK(hipblasLtMatrixLayoutDestroy(p->b));
        MM31_BLT_CHECK(hipblasLtMatrixLayoutDestroy(p->c));
        delete p;
        p = nullptr;
    } else {
        p->algo      = res.algo;
        p->workspace = res.workspaceSize;
    }
    s.plans.emplace(key, p);
    return p;
}

bool ggml_cuda_mm31_blaslt(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                           const ggml_tensor * add, const ggml_tensor * add2) {
    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    for (const ggml_tensor * a : { add, add2 }) {
        if (a && (a->type != GGML_TYPE_F32 || !ggml_are_same_shape(a, dst) || !ggml_is_contiguous(a) ||
                  ((uintptr_t) a->data) % 16 != 0)) {
            return false;
        }
    }
    if (add2 && !add) {
        return false;
    }
    if (!mm31_wmma_device() || !ggml_is_quantized(src0->type) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        N < kBltMinTokens || K % 8 != 0 || M % 4 != 0 || src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] != N ||
        ggml_nrows(src0) != M || ggml_nrows(src1) != N || ggml_nrows(dst) != N ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) ||
        ((uintptr_t) dst->data) % 16 != 0) {
        return false;
    }
    const to_fp16_cuda_t to_f16_w = ggml_get_to_fp16_cuda(src0->type);
    const to_fp16_cuda_t to_f16_x = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
    if (!to_f16_w || !to_f16_x) {
        return false;
    }
    hipblasLtHandle_t     handle;
    hipblasLtMatmulDesc_t desc;
    const mm31_blt_plan * p = mm31_blt_get_plan(ctx.device, M, N, K, &handle, &desc);
    if (!p) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<half> w(ctx.pool(), M*K);
    ggml_cuda_pool_alloc<half> x(ctx.pool(), N*K);
    ggml_cuda_pool_alloc<half> y(ctx.pool(), M*N);
    ggml_cuda_pool_alloc<char> workspace(ctx.pool());
    void * ws = p->workspace ? workspace.alloc(p->workspace) : nullptr;
    to_f16_w(src0->data, w.get(), M*K, stream);
    to_f16_x(src1->data, x.get(), N*K, stream);
    const float alpha = 1.0f / kBltScale, beta = 0.0f;
    MM31_BLT_CHECK(hipblasLtMatmul(handle, desc, &alpha, w.get(), p->a, x.get(), p->b, &beta, y.get(), p->c, y.get(), p->c,
                                   &p->algo, ws, p->workspace, stream));
    const int64_t n4 = M*N/4;
    mm31_widen_f16<<<(n4 + 255) / 256, 256, 0, stream>>>((const half2 *) y.get(), (float4 *) dst->data, n4, kBltScale,
                                                         add ? (const float4 *) add->data : nullptr,
                                                         add2 ? (const float4 *) add2->data : nullptr);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// glu = swiglu_oai(s*g, s*u) on hipBLASLt's F16 products: ggml's swiglu_oai on the widened values, bit for bit
static __global__ void mm31_swiglu_f16(const half2 * __restrict__ g, const half2 * __restrict__ u, float2 * __restrict__ y,
                                       const int64_t n2, const float s, const float alpha, const float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n2) {
        const float2 a = __half22float2(g[i]);
        const float2 b = __half22float2(u[i]);
        y[i] = make_float2(ggml_cuda_op_swiglu_oai_single(s*a.x, s*b.x, alpha, limit),
                           ggml_cuda_op_swiglu_oai_single(s*a.y, s*b.y, alpha, limit));
    }
}

bool ggml_cuda_mm31_blaslt_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu) {
    if (gate->op != GGML_OP_MUL_MAT || up->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU_OAI || glu->src[0] != gate || glu->src[1] != up || gate->src[1] != up->src[1] ||
        ggml_get_src_scale(gate, 0) || ggml_get_src_scale(up, 0)) {
        return false;
    }
    const ggml_tensor * w0 = gate->src[0], * w1 = up->src[0], * src1 = gate->src[1];
    const int64_t K = w0->ne[0], M = w0->ne[1], N = src1->ne[1];
    if (!mm31_wmma_device() || !ggml_is_quantized(w0->type) || w1->type != w0->type || !ggml_are_same_shape(w0, w1) ||
        src1->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
        N < kBltMinTokens || K % 8 != 0 || M % 4 != 0 || src1->ne[0] != K || gate->ne[0] != M || gate->ne[1] != N ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(glu, gate) || ggml_nrows(w0) != M || ggml_nrows(src1) != N ||
        ggml_nrows(glu) != N || !ggml_is_contiguous(w0) || !ggml_is_contiguous(w1) || !ggml_is_contiguous(src1) ||
        !ggml_is_contiguous(glu) || ((uintptr_t) glu->data) % 8 != 0) {
        return false;
    }
    const to_fp16_cuda_t to_f16_w = ggml_get_to_fp16_cuda(w0->type);
    const to_fp16_cuda_t to_f16_x = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
    if (!to_f16_w || !to_f16_x) {
        return false;
    }
    hipblasLtHandle_t     handle;
    hipblasLtMatmulDesc_t desc;
    const mm31_blt_plan * p = mm31_blt_get_plan(ctx.device, M, N, K, &handle, &desc);
    if (!p) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<half> w(ctx.pool(), M*K);
    ggml_cuda_pool_alloc<half> x(ctx.pool(), N*K);
    ggml_cuda_pool_alloc<half> yg(ctx.pool(), M*N);
    ggml_cuda_pool_alloc<half> yu(ctx.pool(), M*N);
    ggml_cuda_pool_alloc<char> workspace(ctx.pool());
    void * ws = p->workspace ? workspace.alloc(p->workspace) : nullptr;
    const float alpha = 1.0f / kBltScale, beta = 0.0f;
    to_f16_x(src1->data, x.get(), N*K, stream);
    to_f16_w(w0->data, w.get(), M*K, stream);
    MM31_BLT_CHECK(hipblasLtMatmul(handle, desc, &alpha, w.get(), p->a, x.get(), p->b, &beta, yg.get(), p->c, yg.get(), p->c,
                                   &p->algo, ws, p->workspace, stream));
    to_f16_w(w1->data, w.get(), M*K, stream);
    MM31_BLT_CHECK(hipblasLtMatmul(handle, desc, &alpha, w.get(), p->a, x.get(), p->b, &beta, yu.get(), p->c, yu.get(), p->c,
                                   &p->algo, ws, p->workspace, stream));
    const int64_t n2 = M*N/2;
    mm31_swiglu_f16<<<(n2 + 255) / 256, 256, 0, stream>>>((const half2 *) yg.get(), (const half2 *) yu.get(), (float2 *) glu->data,
                                                          n2, kBltScale, ggml_get_op_params_f32(glu, 2), ggml_get_op_params_f32(glu, 3));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// The indexer's TOP_K at prefill: 16 of up to 1024 block scores for every (token, head), ~13 ms per call through
// ggml's bitonic sort at 736 blocks x 65,536 rows. Only for many rows: sparse_attn sorts a group's selections, so
// their order does not matter there, but with one query (decode, 4 rows) sparse_attn_merge follows it.
bool ggml_cuda_mm31_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const int64_t ncols = src0->ne[0], nrows = ggml_nrows(src0), k = dst->ne[0];
    if (!mm31_wmma_device() || src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_I32 || !ggml_is_contiguous(src0) ||
        !ggml_is_contiguous(dst) || nrows < 64 || ncols > 1024 || k < 1 || k > 32 || k > ncols || ggml_nrows(dst) != nrows) {
        return false;
    }
    const dim3 grid((unsigned) ((nrows + 7) / 8));
    const float * x = (const float *) src0->data;
    int32_t * d = (int32_t *) dst->data;
    cudaStream_t stream = ctx.stream();
    if (ncols <= 256) {
        mm31::topk_rows<8><<<grid, 256, 0, stream>>>(x, d, (int) ncols, nrows, (int) k);
    } else if (ncols <= 512) {
        mm31::topk_rows<16><<<grid, 256, 0, stream>>>(x, d, (int) ncols, nrows, (int) k);
    } else {
        mm31::topk_rows<32><<<grid, 256, 0, stream>>>(x, d, (int) ncols, nrows, (int) k);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// Routed experts at prefill (mm31-moe.cuh): iq2_xxs / iq3_xxs MUL_MAT_ID, ahead of ggml's MMQ, once the routed entries
// average kMoeMinPerExpert per expert. ggml's helper sorts them by expert into tiles of BN; the input goes to F16 once
// per call. kbench/mmid on layer 30's experts (84, 4 used), against MMQ: 288 tokens (13.7 per expert) 0-13% slower,
// 352 tokens 30-40% faster, 512 26-41%, 1024 33-53%, 8192 27-37%. Below kMoeWidePerExpert the 64-token tile wins on
// uniform routing (512 tokens: 5.01 against 5.56 ms), above it the 128-token one (1024: 6.71 against 7.26).
static constexpr int64_t kMoeMinPerExpert = 16, kMoeWidePerExpert = 32;

static mm31::moe_tables * mm31_moe_tables(cudaStream_t stream) {
    static std::mutex mu;
    static mm31::moe_tables * t = nullptr;
    std::lock_guard<std::mutex> lock(mu);
    if (!t) {
        hipStreamCaptureStatus st;
        CUDA_CHECK(hipStreamIsCapturing(stream, &st));
        if (st != hipStreamCaptureStatusNone) {
            return nullptr;  // built at the first call outside a graph capture
        }
        CUDA_CHECK(cudaMalloc(&t, sizeof(*t)));
        mm31::moe_tables_init<<<1, 256, 0, stream>>>(t);
        CUDA_CHECK(cudaGetLastError());
    }
    return t;
}

// up == nullptr: dst = MUL_MAT_ID(src0, src1, ids). Otherwise src0 is the gate projection and dst = swiglu_oai(MUL_MAT_ID(
// src0), MUL_MAT_ID(up)) with the given alpha and limit, in one pass over the routed entries.
static bool mm31_moe_run(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * up, const ggml_tensor * src1,
                         const ggml_tensor * ids, ggml_tensor * dst, const float alpha, const float limit) {
    const int type = src0->type == GGML_TYPE_IQ2_XXS ? 0 : src0->type == GGML_TYPE_IQ3_XXS ? 1 : -1;
    if (type < 0 || !mm31_wmma_device() || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32) {
        return false;
    }
    const int64_t K = src0->ne[0], M = src0->ne[1], n_exp = src0->ne[2];
    const int64_t n_used = ids->ne[0], n_tok = ids->ne[1], n_ent = n_used * n_tok;
    // gate + up: 256-row blocks (8 waves along M), 128 gate rows each; one projection: 128-row blocks (4 waves).
    // kbench/moe: 8 waves along M take 1.3-2.5 % less on gate + up from 1209 to 8192 tokens (5-6 % at 400-512), and the
    // same or up to 4 % more on the down projection.
    const int64_t bm = 128;
    if (n_ent < kMoeMinPerExpert * n_exp || K % QK_K != 0 || M % bm != 0 || src0->ne[3] != 1 || src1->ne[3] != 1 ||
        src0->nb[1] != (size_t) ggml_row_size(src0->type, K) || ((uintptr_t) src0->data) % 2 != 0 || src0->nb[2] % 2 != 0 ||
        src1->ne[0] != K || (src1->ne[1] != 1 && src1->ne[1] != n_used) || src1->ne[2] != n_tok ||
        dst->ne[0] != M || dst->ne[1] != n_used || dst->ne[2] != n_tok || ids->nb[0] != sizeof(int32_t) ||
        !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (up && (up->type != src0->type || !ggml_are_same_shape(up, src0) || up->nb[1] != src0->nb[1] || up->nb[2] != src0->nb[2] ||
               ((uintptr_t) up->data) % 2 != 0)) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const mm31::moe_tables * tab = mm31_moe_tables(stream);
    if (!tab) {
        return false;
    }
    const int BN = n_ent >= kMoeWidePerExpert * n_exp ? 128 : 64;
    const int64_t ntiles = (n_ent + BN - 1) / BN + n_exp;
    if (ntiles > 65535) {
        return false;
    }
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_ent);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_ent);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool(), ntiles);
    const int64_t s1 = dst->nb[1] / sizeof(float), s2 = dst->nb[2] / sizeof(float);
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tiles.get(), (int) n_exp, (int) n_tok,
                                   (int) n_used, (int) src1->ne[1], BN, (int) (ids->nb[1] / sizeof(int32_t)),
                                   (int) (src1->nb[2] / src1->nb[1]), /*write_inverse =*/ false, (float *) dst->data, (int) M, s1, s2, stream);
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_pool_alloc<half> x16(ctx.pool(), ggml_nelements(src1));
    ggml_get_to_fp16_cuda(GGML_TYPE_F32)(src1->data, x16.get(), ggml_nelements(src1), stream);
    const dim3 grid((unsigned) (M / bm), (unsigned) ntiles);
    const char * w = (const char *) src0->data;
    const char * w2 = up ? (const char *) up->data : nullptr;
    const _Float16 * x = (const _Float16 *) x16.get();
    float * c = (float *) dst->data;
    const int4 * tl = (const int4 *) tiles.get();
#define MM31_MOE_LAUNCH(T_, B_, G_)                                                                                         \
    mm31::moe_hgemm<T_, B_, G_, G_ ? 8 : 4><<<grid, G_ ? 512 : 256, 0, stream>>>(tab, w, w2, src0->nb[2], src0->nb[1], x, K,   \
                                                                                ids_src1.get(), c, s1, ids_dst.get(), tl,     \
                                                                                (int) K, alpha, limit)
    if (up) {
        if (type == 0) {
            if (BN == 128) { MM31_MOE_LAUNCH(0, 128, true); } else { MM31_MOE_LAUNCH(0, 64, true); }
        } else {
            if (BN == 128) { MM31_MOE_LAUNCH(1, 128, true); } else { MM31_MOE_LAUNCH(1, 64, true); }
        }
    } else {
        if (type == 0) {
            if (BN == 128) { MM31_MOE_LAUNCH(0, 128, false); } else { MM31_MOE_LAUNCH(0, 64, false); }
        } else {
            if (BN == 128) { MM31_MOE_LAUNCH(1, 128, false); } else { MM31_MOE_LAUNCH(1, 64, false); }
        }
    }
#undef MM31_MOE_LAUNCH
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_mm31_moe(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                        ggml_tensor * dst) {
    return mm31_moe_run(ctx, src0, nullptr, src1, ids, dst, 0.0f, 0.0f);
}

bool ggml_cuda_mm31_moe_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu) {
    if (gate->op != GGML_OP_MUL_MAT_ID || up->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU_OAI || glu->src[0] != gate || glu->src[1] != up ||
        gate->src[1] != up->src[1] || gate->src[2] != up->src[2] || ggml_get_src_scale(gate, 0) || ggml_get_src_scale(up, 0) ||
        ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE ||
        !ggml_are_same_shape(glu, gate)) {
        return false;
    }
    return mm31_moe_run(ctx, gate->src[0], up->src[0], gate->src[1], gate->src[2], glu, ggml_get_op_params_f32(glu, 2),
                        ggml_get_op_params_f32(glu, 3));
}
