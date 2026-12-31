#pragma once

#include "ggml.h"

// Internal graph hints. Matmul uses [0] and [3] for precision and [1] for CPU vec_dot.
static inline bool ggml_moe_verify_rows(const struct ggml_tensor * op) {
    return (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) && op->op_params[2] == 1;
}

static inline void ggml_moe_set_verify_rows(struct ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID);
    op->op_params[2] = 1;
}

// This reshape carries physical slot IDs. Negative entries are absent from this chunk.
static inline void ggml_moe_set_chunk_ids(struct ggml_tensor * ids) {
    GGML_ASSERT(ids->op == GGML_OP_RESHAPE && ids->type == GGML_TYPE_I32);
    ids->op_params[0] = 1;
}

static inline bool ggml_moe_chunk_ids(const struct ggml_tensor * ids) {
    return ids->op == GGML_OP_RESHAPE && ids->op_params[0] == 1;
}
