#include "internal-ops.cuh"

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

// NemoChonk BF16 exponent-window fused matmul (see src/nemochonk-bf16win.h)
// dst[rows, T] = W[cols, rows] packed x x[cols, T]; one warp per output row,
// BF16 words reconstructed in registers once per BT-token tile, F32 FMA.
template<int BT, bool kNoPad>
static __global__ void nemo_bf16win_mm_kernel(const uint8_t * __restrict__ raw,
        const uint8_t * __restrict__ codes, const uint32_t * __restrict__ offsets,
        const uint8_t * __restrict__ escapes, const float * __restrict__ x,
        float * __restrict__ dst, const int64_t rows, const int64_t cols,
        const int64_t padded, const uint32_t base, const int64_t tokens) {
    const int64_t row = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) {
        return;
    }
    const unsigned lane = threadIdx.x % 32;
    const int32_t blocks_per_row = (int32_t) (padded / 256);
    const int32_t cols32 = (int32_t) cols;
    for (int64_t t0 = 0; t0 < tokens; t0 += BT) {
        float dot[BT];
        const float * xp[BT];
#pragma unroll
        for (int b = 0; b < BT; ++b) { dot[b] = 0.0f; xp[b] = x + (t0 + b) * cols; }
        for (int32_t blk_rel = 0; blk_rel < blocks_per_row; ++blk_rel) {
            const int32_t blk = (int32_t) row * blocks_per_row + blk_rel;
            uint32_t cursor = offsets[blk];
            const uint8_t * c = codes + blk * 96 + lane;
            const uint8_t * raw_blk = raw + blk * 256 + lane;
            const uint32_t bits = c[0] | (c[32] << 8) | (c[64] << 16);
            const int32_t col0 = blk_rel * 256;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int32_t col = col0 + 32 * i + (int32_t) lane;
                const unsigned code = (bits >> (3 * i)) & 7;
                const unsigned mask = __ballot_sync(~0u, code == 7);
                const unsigned pos = cursor + __popc(mask & ((1u << lane) - 1));
                const unsigned e = code == 7 ? escapes[pos] : base + code;
                const unsigned sm = raw_blk[32 * i];
                cursor += __popc(mask);
                if (kNoPad || col < cols32) {
                    const uint32_t v = ((sm & 128) << 8) | (e << 7) | (sm & 127);
                    const float w = __uint_as_float(v << 16);
#pragma unroll
                    for (int b = 0; b < BT; ++b) {
                        if (t0 + b < tokens) {
                            dot[b] = fmaf(w, xp[b][col], dot[b]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int b = 0; b < BT; ++b) {
            for (int i = 16; i > 0; i >>= 1) {
                dot[b] += __shfl_down_sync(~0u, dot[b], i);
            }
            if (lane == 0 && t0 + b < tokens) {
                dst[(t0 + b) * rows + row] = dot[b];
            }
        }
    }
}

// Decode only. Keep the same lane order and FMA chain as the tiled kernel.
static __global__ void nemo_bf16win_mv_kernel(const uint8_t * __restrict__ raw,
        const uint8_t * __restrict__ codes, const uint32_t * __restrict__ offsets,
        const uint8_t * __restrict__ escapes, const float * __restrict__ x,
        float * __restrict__ dst, int rows, int cols, unsigned base) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) {
        return;
    }
    const unsigned lane = threadIdx.x % 32;
    const int blocks_per_row = cols / 256;
    float dot = 0.0f;
#pragma unroll 1
    for (int j = 0; j < blocks_per_row; ++j) {
        const int blk = row * blocks_per_row + j;
        const unsigned cursor = offsets[blk];
        const uint8_t * c = codes + blk * 96 + lane;
        const uint8_t * r = raw + blk * 256 + lane;
        const unsigned bits = c[0] | (c[32] << 8) | (c[64] << 16);
        unsigned offset = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned code = (bits >> (3 * i)) & 7;
            const unsigned mask = __ballot_sync(~0u, code == 7);
            const unsigned pos = offset + __popc(mask & ((1u << lane) - 1));
            const unsigned e = code == 7 ? escapes[cursor + pos] : base + code;
            const unsigned sm = r[32 * i];
            offset += __popc(mask);
            const unsigned v = ((sm & 128) << 24) | (e << 23) | ((sm & 127) << 16);
            dot = fmaf(__uint_as_float(v), x[j * 256 + 32 * i + lane], dot);
        }
    }
    for (int i = 16; i > 0; i >>= 1) {
        dot += __shfl_down_sync(~0u, dot, i);
    }
    if (lane == 0) {
        dst[row] = dot;
    }
}

static bool nemo_bf16win_mm_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    return x != nullptr && op->src[1] != nullptr && op->src[2] != nullptr &&
        op->src[3] != nullptr && op->src[4] != nullptr &&
        x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        op->src[1]->type == GGML_TYPE_I8 && op->src[2]->type == GGML_TYPE_I8 &&
        op->src[3]->type == GGML_TYPE_I32 && op->src[4]->type == GGML_TYPE_I8 &&
        ggml_is_contiguous(x) && ggml_is_contiguous(op) &&
        x->ne[0] > 0 && x->ne[1] == op->ne[1] && op->ne[0] > 0 &&
        x->ne[0] <= INT32_MAX && ggml_nelements(op->src[1]) <= INT32_MAX &&
        op->ne[0] * ((x->ne[0] + 255) / 256) <= INT32_MAX;
}

static void nemo_bf16win_mm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const int64_t rows = dst->ne[0];
    const int64_t cols = x->ne[0];
    const int64_t tokens = dst->ne[1];
    const uint32_t base = (uint32_t) dst->op_params[GGML_INTERNAL_OP_PARAMS];
    const int64_t padded = (int64_t) dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int threads = 128;
    const int blocks = (int) ((rows * 32 + threads - 1) / threads);
    const uint8_t * raw_p = (const uint8_t *) dst->src[1]->data;
    const uint8_t * codes_p = (const uint8_t *) dst->src[2]->data;
    const uint32_t * offs_p = (const uint32_t *) dst->src[3]->data;
    const uint8_t * escs_p = (const uint8_t *) dst->src[4]->data;
    const float * x_p = (const float *) x->data;
    float * dst_p = (float *) dst->data;
    static const bool use_mv = [] {
        const char * flag = std::getenv("BEL_NEMO_BF16_GEMV");
        return flag && std::atoi(flag) != 0;
    }();
    if (use_mv && tokens == 1 && padded == cols && cols % 256 == 0 && rows <= INT32_MAX / cols) {
        nemo_bf16win_mv_kernel<<<blocks, threads, 0, ctx.stream()>>>(
            raw_p, codes_p, offs_p, escs_p, x_p, dst_p, (int) rows, (int) cols, base);
        return;
    }
    auto launch = [&](auto bt) {
        if (padded == cols) {
            nemo_bf16win_mm_kernel<decltype(bt)::value, true><<<blocks, threads, 0, ctx.stream()>>>(
                raw_p, codes_p, offs_p, escs_p, x_p, dst_p, rows, cols, padded, base, tokens);
        } else {
            nemo_bf16win_mm_kernel<decltype(bt)::value, false><<<blocks, threads, 0, ctx.stream()>>>(
                raw_p, codes_p, offs_p, escs_p, x_p, dst_p, rows, cols, padded, base, tokens);
        }
    };
    switch (tokens < 8 ? tokens : 8) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        default: launch(std::integral_constant<int, 8>{}); break;
    }
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy", ggml_cuda_internal_saxpy_supported, ggml_cuda_internal_saxpy },
    { "nemo_bf16win_mm", nemo_bf16win_mm_supported, nemo_bf16win_mm },
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
