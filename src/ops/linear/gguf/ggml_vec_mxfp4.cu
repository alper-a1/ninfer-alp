// The vector products (and Volta's matrix product) for one block type, in their own unit so they
// build in parallel with the others.
#include "ggml_bridge_vec.cuh"

NINFER_GGUF_VECTOR_INSTANCE(GGML_TYPE_MXFP4);
NINFER_GGUF_SM70_MATRIX_INSTANCE(GGML_TYPE_MXFP4);
template void ninfer::ops::gguf::detail::moe_matrix_sm70_bf16_launch<GGML_TYPE_MXFP4>(
    const void* const*, std::int64_t, int, int, int, const ninfer::ops::gguf::MoeRouting&,
    int, int, const void*, __nv_bfloat16*, bool, cudaStream_t, int);
