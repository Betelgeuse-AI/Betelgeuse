#pragma once

#include "common.cuh"

// ids != nullptr: MUL_MAT_ID. dst is the MUL_MAT or MUL_MAT_ID node, it holds the src1 precision requested by the graph.
bool ggml_cuda_should_use_mmq_few(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// fusion: only the scalar weight scale of an NVFP4 src0 (x_scale) and the requested src1 precision of the MUL_MAT, applied in the write-back.
void ggml_cuda_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// Fused Q6_K few-row matmul + optional scale + exact top-16 selection (+ optional gathered values).
bool ggml_cuda_should_use_mmq_few_q6k_topk(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * mm_dst, const ggml_tensor * topk_dst, int cc);
void ggml_cuda_mul_mat_q_few_q6k_topk(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * logits_dst, ggml_tensor * ids_dst, ggml_tensor * vals_dst, float logit_scale);
