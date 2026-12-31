#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct ggml_cuda_n35_col_api {
    void (*pack_col)(void * stream, const void * src_nb35, void * dst_col);
    void (*unpack_col)(void * stream, const void * src_col, void * dst_nb35);
    void (*set_sparse)(int on);
};
extern "C" const ggml_cuda_n35_col_api * ggml_cuda_n35_col_ops();
extern "C" void ggml_cuda_n35_issue(void * stream, const void * up, const void * down, const float * input, float * out, void * temp, int count, const int32_t * slots);
extern "C" void ggml_cuda_n35_issue_ex(void * stream, const void * up, const void * down, const float * input, float * out, void * temp, int count, const int32_t * slots, int mode, int rank_base);
#endif

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

bool ggml_cuda_n35_mt_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst);
void ggml_cuda_n35_mt_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);
