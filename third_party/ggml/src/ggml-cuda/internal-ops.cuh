#include "common.cuh"

#include <vector>

// internal ops (custom ops without a function, see ggml_custom_4d)

bool ggml_cuda_internal_op_supported(const ggml_tensor * op);

// false if the node is not an internal op of this backend
bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// internal ops that run on side streams next to the nodes after them, per backend context
struct ggml_cuda_internal_async {
    cudaStream_t streams[4] = {};
    cudaEvent_t  event      = nullptr;

    std::vector<const ggml_tensor *> fills; // copies that did not join yet, in turn on the first streams
    std::vector<const ggml_tensor *> books; // book ops that did not join yet, on the last stream

    ~ggml_cuda_internal_async();
};

// true while such an op did not join, a CUDA graph capture cannot end before
bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx);

// before a node is computed: its stream waits for the side ops that the node depends on, for all of them if node is NULL
void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// true if the node reads the result of a side op that did not join yet
bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// MiniMax-M3.1 ops (mm31.cu)
bool ggml_cuda_mm31_index_blockmax_supported(const ggml_tensor * op);
void ggml_cuda_mm31_index_blockmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_mm31_sparse_attn_supported(const ggml_tensor * op);
void ggml_cuda_mm31_sparse_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_mm31_sgemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
// add != nullptr: dst = add + src0 x src1 (the ADD node of a MUL_MAT + ADD pair, add its other operand); with add2 too,
// dst = add2 + (add + src0 x src1) (the second ADD of MUL_MAT + ADD + ADD)
bool ggml_cuda_mm31_blaslt(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                           const ggml_tensor * add = nullptr, const ggml_tensor * add2 = nullptr);
// glu = swiglu_oai(gate, up) for two quantized MUL_MATs of one input at prefill: the input goes to F16 once and the two
// F16 products go straight into the GLU, with the same result as the three ops apart
bool ggml_cuda_mm31_blaslt_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu);
bool ggml_cuda_mm31_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_mm31_moe(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                        ggml_tensor * dst);
bool ggml_cuda_mm31_moe_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu);
