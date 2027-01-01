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

// One warp emulates the native SM86 MMVF block. Each logical lane consumes adjacent pairs.
static __device__ __forceinline__ void nemo_window_block(const uint8_t * __restrict__ raw, const uint8_t * __restrict__ codes,
        const uint32_t * __restrict__ offsets, const uint8_t * __restrict__ escapes, unsigned base, size_t block, unsigned (&words)[8]) {
    const int lane = threadIdx.x & 31;
    const uint8_t * c = codes + block * 96 + lane;
    const uint8_t * r = raw + block * 256 + lane;
    const unsigned c0 = __ldcs(c);
    const unsigned c1 = __ldcs(c + 32);
    const unsigned c2 = __ldcs(c + 64);
    unsigned cursor = __ldcs(offsets + block);
    unsigned sm[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sm[i] = __ldcs(r + 32 * i);
    }
    const unsigned bits = c0 | (c1 << 8) | (c2 << 16);
    const bool any_esc = __any_sync(~0u,
        ((bits & 7u) == 7u) | (((bits >> 3) & 7u) == 7u) | (((bits >> 6) & 7u) == 7u) | (((bits >> 9) & 7u) == 7u) |
        (((bits >> 12) & 7u) == 7u) | (((bits >> 15) & 7u) == 7u) | (((bits >> 18) & 7u) == 7u) | (((bits >> 21) & 7u) == 7u));
    if (!any_esc) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned e = base + ((bits >> (3 * i)) & 7u);
            words[i] = ((sm[i] & 128u) << 8) | (e << 7) | (sm[i] & 127u);
        }
        return;
    }
    const unsigned lmask = (1u << lane) - 1u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned code = (bits >> (3 * i)) & 7u;
        const unsigned mask = __ballot_sync(~0u, code == 7u);
        const unsigned pos = cursor + __popc(mask & lmask);
        const unsigned e = code == 7u ? escapes[pos] : base + code;
        words[i] = ((sm[i] & 128u) << 8) | (e << 7) | (sm[i] & 127u);
        cursor += __popc(mask);
    }
}

template<int warps>
static __global__ void nemo_window_native_mv(const uint8_t * __restrict__ raw, const uint8_t * __restrict__ codes,
        const uint32_t * __restrict__ offsets, const uint8_t * __restrict__ escapes,
        const float2 * __restrict__ x, float * __restrict__ dst, int rows, int cols, unsigned base) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) {
        return;
    }
    const int lane = threadIdx.x & 31;
    float sums[8] = {};
    constexpr int blocks = warps == 6 ? 3 : 2;
    const int nb = cols / 256;
    const size_t rbase = (size_t) row * nb;
    for (int j = 0; j < nb; j += blocks) {
#pragma unroll
        for (int b = 0; b < blocks; ++b) {
            unsigned words[8];
            nemo_window_block(raw, codes, offsets, escapes, base, rbase + j + b, words);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 v = __ldg(x + (j + b) * 128 + i * 32 + lane);
                float & sum = sums[(4*b + i) % warps];
                sum = fmaf(__uint_as_float(words[2*i] << 16), v.x, sum);
                sum = fmaf(__uint_as_float(words[2*i + 1] << 16), v.y, sum);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < warps; ++i) {
        sums[i] = warp_reduce_sum(sums[i]);
    }
    if (lane == 0) {
        dst[row] = ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
    }
}

static __device__ __forceinline__ void nemo_decode_c42_block(unsigned sm0, unsigned sm1, unsigned cursor,
        unsigned bits, const uint8_t * __restrict__ escapes, unsigned base, unsigned lmask, unsigned (&words)[8]) {
    const unsigned sm[8] = {
        sm0 & 255u, (sm0 >> 8) & 255u, (sm0 >> 16) & 255u, sm0 >> 24,
        sm1 & 255u, (sm1 >> 8) & 255u, (sm1 >> 16) & 255u, sm1 >> 24
    };
    const unsigned is7 = bits & (bits >> 1) & (bits >> 2) & 0x00249249u;
    if (!__any_sync(~0u, is7 != 0u)) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned e = base + ((bits >> (3 * i)) & 7u);
            words[i] = ((sm[i] & 128u) << 8) | (e << 7) | (sm[i] & 127u);
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned code = (bits >> (3 * i)) & 7u;
        const unsigned mask = __ballot_sync(~0u, code == 7u);
        const unsigned pos = cursor + __popc(mask & lmask);
        const unsigned e = code == 7u ? __ldg(escapes + pos) : base + code;
        words[i] = ((sm[i] & 128u) << 8) | (e << 7) | (sm[i] & 127u);
        cursor += __popc(mask);
    }
}

// Vectorized BF16-window MV: raw_v2 holds 2 blocks as uint4/lane, codes holds c4 (u32) + c2 (u16).
static __global__ __launch_bounds__(64) void nemo_window_native_mv_c42(
        const uint4 * __restrict__ raw_v2, const uint32_t * __restrict__ c4, const uint16_t * __restrict__ c2,
        const uint2 * __restrict__ off_v2, const uint8_t * __restrict__ escapes,
        const float2 * __restrict__ x, float * __restrict__ dst, int rows, int cols, unsigned base, int row_base_off) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) {
        return;
    }
    if (row_base_off >= 0) {
        base = __ldg(escapes + row_base_off + row);
    }
    const int lane = threadIdx.x & 31;
    const unsigned lmask = (1u << lane) - 1u;
    float sums[8] = {};
    const int np = cols / 512;
    const size_t rbase = (size_t) row * np;
    for (int p = 0; p < np; ++p) {
        const size_t idx = (rbase + p) * 32 + lane;
        const uint4 rv = __ldcs(raw_v2 + idx);
        const uint32_t lo = __ldcs(c4 + idx);
        const uint32_t hi = __ldcs(c2 + idx);
        const uint2 ov = (lane == 0) ? __ldcs(off_v2 + rbase + p) : make_uint2(0, 0);
        const unsigned cur0 = __shfl_sync(~0u, ov.x, 0);
        const unsigned cur1 = __shfl_sync(~0u, ov.y, 0);
        unsigned w0[8], w1[8];
        nemo_decode_c42_block(rv.x, rv.y, cur0, lo & 0x00ffffffu, escapes, base, lmask, w0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2 * p) * 128 + i * 32 + lane);
            sums[i] = fmaf(__uint_as_float(w0[2 * i] << 16), v.x, sums[i]);
            sums[i] = fmaf(__uint_as_float(w0[2 * i + 1] << 16), v.y, sums[i]);
        }
        nemo_decode_c42_block(rv.z, rv.w, cur1, (lo >> 24) | (hi << 8), escapes, base, lmask, w1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2 * p + 1) * 128 + i * 32 + lane);
            sums[4 + i] = fmaf(__uint_as_float(w1[2 * i] << 16), v.x, sums[4 + i]);
            sums[4 + i] = fmaf(__uint_as_float(w1[2 * i + 1] << 16), v.y, sums[4 + i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sums[i] = warp_reduce_sum(sums[i]);
    }
    if (lane == 0) {
        dst[row] = ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
    }
}

static __device__ __forceinline__ void nemo_decode_c42_block_ro(unsigned sm0, unsigned sm1, unsigned & cursor,
        unsigned bits, const uint8_t * __restrict__ escapes, unsigned base, unsigned lmask, unsigned (&words)[8]) {
    const unsigned sm[8] = {
        sm0 & 255u, (sm0 >> 8) & 255u, (sm0 >> 16) & 255u, sm0 >> 24,
        sm1 & 255u, (sm1 >> 8) & 255u, (sm1 >> 16) & 255u, sm1 >> 24
    };
    const unsigned is7 = bits & (bits >> 1) & (bits >> 2) & 0x00249249u;
    if (!__any_sync(~0u, is7 != 0u)) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned e = base + ((bits >> (3 * i)) & 7u);
            words[i] = ((sm[i] & 128u) << 8) | (e << 7) | (sm[i] & 127u);
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned code = (bits >> (3 * i)) & 7u;
        const unsigned mask = __ballot_sync(~0u, code == 7u);
        const unsigned pos = cursor + __popc(mask & lmask);
        const unsigned e = code == 7u ? __ldg(escapes + pos) : base + code;
        words[i] = ((sm[i] & 128u) << 8) | (e << 7) | (sm[i] & 127u);
        cursor += __popc(mask);
    }
}

template<int kThreads, int N_ACC>
static __global__ __launch_bounds__(kThreads) void nemo_window_native_mv_c42_rowoff_shfl(
        const uint4 * __restrict__ raw_v2, const uint32_t * __restrict__ c4, const uint16_t * __restrict__ c2,
        const uint32_t * __restrict__ row_off, const uint8_t * __restrict__ escapes,
        const float2 * __restrict__ x, float * __restrict__ dst, int rows, int cols, unsigned base, int row_base_off) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) {
        return;
    }
    if (row_base_off >= 0) {
        base = __ldg(escapes + row_base_off + row);
    }
    const int lane = threadIdx.x & 31;
    const unsigned lmask = (1u << lane) - 1u;
    unsigned cur = __ldg(row_off + row);
    float sums[N_ACC] = {};
    const int np = cols / 512;
    const size_t rbase = (size_t) row * np;
    for (int p = 0; p < np; ++p) {
        const size_t idx = (rbase + p) * 32 + lane;
        const uint4 rv = __ldcs(raw_v2 + idx);
        const uint32_t lo = __ldcs(c4 + idx);
        const uint32_t hi = __ldcs(c2 + idx);
        unsigned w0[8], w1[8];
        nemo_decode_c42_block_ro(rv.x, rv.y, cur, lo & 0x00ffffffu, escapes, base, lmask, w0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2 * p) * 128 + i * 32 + lane);
            sums[i % N_ACC] = fmaf(__uint_as_float(w0[2 * i] << 16), v.x, sums[i % N_ACC]);
            sums[i % N_ACC] = fmaf(__uint_as_float(w0[2 * i + 1] << 16), v.y, sums[i % N_ACC]);
        }
        nemo_decode_c42_block_ro(rv.z, rv.w, cur, (lo >> 24) | (hi << 8), escapes, base, lmask, w1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2 * p + 1) * 128 + i * 32 + lane);
            sums[(4 + i) % N_ACC] = fmaf(__uint_as_float(w1[2 * i] << 16), v.x, sums[(4 + i) % N_ACC]);
            sums[(4 + i) % N_ACC] = fmaf(__uint_as_float(w1[2 * i + 1] << 16), v.y, sums[(4 + i) % N_ACC]);
        }
    }
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < N_ACC; ++i) {
        total += sums[i];
    }
    total = warp_reduce_sum(total);
    if (lane == 0) {
        dst[row] = total;
    }
}

template<int kThreads>
static __global__ __launch_bounds__(kThreads) void nemo_window_native_mv_c42_rowoff(
        const uint4 * __restrict__ raw_v2, const uint32_t * __restrict__ c4, const uint16_t * __restrict__ c2,
        const uint32_t * __restrict__ row_off, const uint8_t * __restrict__ escapes,
        const float2 * __restrict__ x, float * __restrict__ dst, int rows, int cols, unsigned base, int row_base_off) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) {
        return;
    }
    if (row_base_off >= 0) {
        base = __ldg(escapes + row_base_off + row);
    }
    const int lane = threadIdx.x & 31;
    const unsigned lmask = (1u << lane) - 1u;
    unsigned cur = __ldg(row_off + row);
    float sums[8] = {};
    const int np = cols / 512;
    const size_t rbase = (size_t) row * np;
    for (int p = 0; p < np; ++p) {
        const size_t idx = (rbase + p) * 32 + lane;
        const uint4 rv = __ldcs(raw_v2 + idx);
        const uint32_t lo = __ldcs(c4 + idx);
        const uint32_t hi = __ldcs(c2 + idx);
        unsigned w0[8], w1[8];
        nemo_decode_c42_block_ro(rv.x, rv.y, cur, lo & 0x00ffffffu, escapes, base, lmask, w0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2 * p) * 128 + i * 32 + lane);
            sums[i] = fmaf(__uint_as_float(w0[2 * i] << 16), v.x, sums[i]);
            sums[i] = fmaf(__uint_as_float(w0[2 * i + 1] << 16), v.y, sums[i]);
        }
        nemo_decode_c42_block_ro(rv.z, rv.w, cur, (lo >> 24) | (hi << 8), escapes, base, lmask, w1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2 * p + 1) * 128 + i * 32 + lane);
            sums[4 + i] = fmaf(__uint_as_float(w1[2 * i] << 16), v.x, sums[4 + i]);
            sums[4 + i] = fmaf(__uint_as_float(w1[2 * i + 1] << 16), v.y, sums[4 + i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        sums[i] = warp_reduce_sum(sums[i]);
    }
    if (lane == 0) {
        dst[row] = ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
    }
}

template<int kThreads, int NT_MAX>
static __global__ __launch_bounds__(kThreads) void nemo_window_native_mm_c42_rowoff(
        const uint4 * __restrict__ raw_v2, const uint32_t * __restrict__ c4, const uint16_t * __restrict__ c2,
        const uint32_t * __restrict__ row_off, const uint8_t * __restrict__ escapes,
        const float2 * __restrict__ x, float * __restrict__ dst, int rows, int cols, int tokens, unsigned base, int row_base_off) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) {
        return;
    }
    if (row_base_off >= 0) {
        base = __ldg(escapes + row_base_off + row);
    }
    const int lane = threadIdx.x & 31;
    const unsigned lmask = (1u << lane) - 1u;
    unsigned cur = __ldg(row_off + row);
    float sums[NT_MAX] = {};
    const int np = cols / 512;
    const int cols2 = cols / 2;
    const size_t rbase = (size_t) row * np;
    for (int p = 0; p < np; ++p) {
        const size_t idx = (rbase + p) * 32 + lane;
        const uint4 rv = __ldcs(raw_v2 + idx);
        const uint32_t lo = __ldcs(c4 + idx);
        const uint32_t hi = __ldcs(c2 + idx);
        unsigned w0[8], w1[8];
        nemo_decode_c42_block_ro(rv.x, rv.y, cur, lo & 0x00ffffffu, escapes, base, lmask, w0);
        nemo_decode_c42_block_ro(rv.z, rv.w, cur, (lo >> 24) | (hi << 8), escapes, base, lmask, w1);
        float wf0[8], wf1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wf0[i] = __uint_as_float(w0[i] << 16);
            wf1[i] = __uint_as_float(w1[i] << 16);
        }
        const int off0 = (2 * p) * 128 + lane;
        const int off1 = (2 * p + 1) * 128 + lane;
#pragma unroll
        for (int t = 0; t < NT_MAX; ++t) {
            if (t < tokens) {
                const float2 * xt = x + (size_t) t * cols2;
                float acc = sums[t];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 v0 = __ldg(xt + off0 + i * 32);
                    acc = fmaf(wf0[2 * i],     v0.x, acc);
                    acc = fmaf(wf0[2 * i + 1], v0.y, acc);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 v1 = __ldg(xt + off1 + i * 32);
                    acc = fmaf(wf1[2 * i],     v1.x, acc);
                    acc = fmaf(wf1[2 * i + 1], v1.y, acc);
                }
                sums[t] = acc;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT_MAX; ++t) {
        if (t < tokens) {
            const float s = warp_reduce_sum(sums[t]);
            if (lane == 0) {
                dst[(size_t) t * rows + row] = s;
            }
        }
    }
}

template<int NT_MAX>
static __global__ __launch_bounds__(64) void nemo_window_native_mm_c42_768(
        const uint2 * __restrict__ raw_b, const uint32_t * __restrict__ c4a, const uint32_t * __restrict__ c4b,
        const uint8_t * __restrict__ c1c, const uint32_t * __restrict__ offs, const uint8_t * __restrict__ escapes,
        const float2 * __restrict__ x, float * __restrict__ dst, int rows, int tokens, unsigned base, int row_base_off, bool row_off) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) {
        return;
    }
    if (row_base_off >= 0) {
        base = __ldg(escapes + row_base_off + row);
    }
    const int lane = threadIdx.x & 31;
    const unsigned lmask = (1u << lane) - 1u;
    const size_t cidx = (size_t) row * 32 + lane;
    const uint32_t a = __ldcs(c4a + cidx);
    const uint32_t b = __ldcs(c4b + cidx);
    const uint32_t c = __ldcs(c1c + cidx);
    const uint32_t bits[3] = { a & 0x00ffffffu, (a >> 24) | ((b & 0xffffu) << 8), (b >> 16) | (c << 16) };
    unsigned cur = row_off ? __ldg(offs + row) : 0u;
    float sums[NT_MAX] = {};
#pragma unroll
    for (int blk = 0; blk < 3; ++blk) {
        const uint2 rv = __ldcs(raw_b + ((size_t) row * 3 + blk) * 32 + lane);
        if (!row_off) {
            cur = __ldg(offs + (size_t) row * 3 + blk);
        }
        unsigned words[8];
        nemo_decode_c42_block_ro(rv.x, rv.y, cur, bits[blk], escapes, base, lmask, words);
        float wf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wf[i] = __uint_as_float(words[i] << 16);
        }
        const int off = blk * 128 + lane;
#pragma unroll
        for (int t = 0; t < NT_MAX; ++t) {
            if (t < tokens) {
                const float2 * xt = x + (size_t) t * 384 + off;
                float acc = sums[t];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 v = __ldg(xt + i * 32);
                    acc = fmaf(wf[2 * i],     v.x, acc);
                    acc = fmaf(wf[2 * i + 1], v.y, acc);
                }
                sums[t] = acc;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT_MAX; ++t) {
        if (t < tokens) {
            const float s = warp_reduce_sum(sums[t]);
            if (lane == 0) {
                dst[(size_t) t * rows + row] = s;
            }
        }
    }
}

static __global__ __launch_bounds__(64) void nemo_window_native_mv_c42_768(
        const uint2 * __restrict__ raw_b, const uint32_t * __restrict__ c4a, const uint32_t * __restrict__ c4b,
        const uint8_t * __restrict__ c1c, const uint32_t * __restrict__ offs, const uint8_t * __restrict__ escapes,
        const float2 * __restrict__ x, float * __restrict__ dst, int rows, unsigned base, int row_base_off, bool row_off) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) {
        return;
    }
    if (row_base_off >= 0) {
        base = __ldg(escapes + row_base_off + row);
    }
    const int lane = threadIdx.x & 31;
    const unsigned lmask = (1u << lane) - 1u;
    const size_t cidx = (size_t) row * 32 + lane;
    const uint32_t a = __ldcs(c4a + cidx);
    const uint32_t b = __ldcs(c4b + cidx);
    const uint32_t c = __ldcs(c1c + cidx);
    const uint32_t bits[3] = { a & 0x00ffffffu, (a >> 24) | ((b & 0xffffu) << 8), (b >> 16) | (c << 16) };
    unsigned cur = row_off ? __ldg(offs + row) : 0u;
    float sums[6] = {};
#pragma unroll
    for (int blk = 0; blk < 3; ++blk) {
        const uint2 rv = __ldcs(raw_b + ((size_t) row * 3 + blk) * 32 + lane);
        if (!row_off) {
            cur = __ldg(offs + (size_t) row * 3 + blk);
        }
        unsigned words[8];
        nemo_decode_c42_block_ro(rv.x, rv.y, cur, bits[blk], escapes, base, lmask, words);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + blk * 128 + i * 32 + lane);
            const int s = (4 * blk + i) % 6;
            sums[s] = fmaf(__uint_as_float(words[2 * i] << 16), v.x, sums[s]);
            sums[s] = fmaf(__uint_as_float(words[2 * i + 1] << 16), v.y, sums[s]);
        }
    }
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        sums[i] = warp_reduce_sum(sums[i]);
    }
    if (lane == 0) {
        dst[row] = ((sums[0] + sums[4]) + sums[2]) + ((sums[1] + sums[5]) + sums[3]);
    }
}

static __global__ void nemo_window_unpack_c42_768(
        const uint2 * __restrict__ raw_b, const uint32_t * __restrict__ c4a, const uint32_t * __restrict__ c4b,
        const uint8_t * __restrict__ c1c, const uint32_t * __restrict__ offs, const uint8_t * __restrict__ escapes,
        unsigned base, int row_base_off, bool row_off, uint16_t * __restrict__ dst, int first_row, int row_count) {
    const int row_rel = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row_rel >= row_count) {
        return;
    }
    const int row = first_row + row_rel;
    const int lane = threadIdx.x & 31;
    const unsigned lmask = (1u << lane) - 1u;
    if (row_base_off >= 0) {
        base = __ldg(escapes + row_base_off + row);
    }
    const size_t cidx = (size_t) row * 32 + lane;
    const uint32_t a = __ldcs(c4a + cidx);
    const uint32_t b = __ldcs(c4b + cidx);
    const uint32_t c = __ldcs(c1c + cidx);
    const uint32_t bits[3] = { a & 0x00ffffffu, (a >> 24) | ((b & 0xffffu) << 8), (b >> 16) | (c << 16) };
    unsigned cur = row_off ? __ldg(offs + row) : 0u;
#pragma unroll
    for (int blk = 0; blk < 3; ++blk) {
        const uint2 rv = __ldcs(raw_b + ((size_t) row * 3 + blk) * 32 + lane);
        if (!row_off) {
            cur = __ldg(offs + (size_t) row * 3 + blk);
        }
        unsigned words[8];
        nemo_decode_c42_block_ro(rv.x, rv.y, cur, bits[blk], escapes, base, lmask, words);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[(size_t) row_rel * 768 + blk * 256 + (i / 2) * 64 + 2 * lane + (i & 1)] = words[i];
        }
    }
}

static __global__ void nemo_window_unpack_c42_rowoff(const uint4 * __restrict__ raw_v2,
        const uint32_t * __restrict__ c4, const uint16_t * __restrict__ c2,
        const uint32_t * __restrict__ row_off, const uint8_t * __restrict__ escapes,
        unsigned base, int row_base_off, uint16_t * __restrict__ dst, int first_row, int row_count, int cols) {
    const int row_rel = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row_rel >= row_count) {
        return;
    }
    const int row = first_row + row_rel;
    const int lane = threadIdx.x & 31;
    const unsigned lmask = (1u << lane) - 1u;
    if (row_base_off >= 0) {
        base = __ldg(escapes + row_base_off + row);
    }
    unsigned cur = __ldg(row_off + row);
    const int np = cols / 512;
    const size_t rbase = (size_t) row * np;
    for (int p = 0; p < np; ++p) {
        const size_t pair = rbase + p;
        const uint4 rv = __ldcs(raw_v2 + pair * 32 + lane);
        const uint32_t lo = __ldcs(c4 + pair * 32 + lane);
        const uint32_t hi = __ldcs(c2 + pair * 32 + lane);
        const int col0 = p * 512;
        unsigned words[8];
        nemo_decode_c42_block_ro(rv.x, rv.y, cur, lo & 0x00ffffffu, escapes, base, lmask, words);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[(size_t) row_rel * cols + col0 + (i / 2) * 64 + 2 * lane + (i & 1)] = words[i];
        }
        nemo_decode_c42_block_ro(rv.z, rv.w, cur, (lo >> 24) | (hi << 8), escapes, base, lmask, words);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[(size_t) row_rel * cols + col0 + 256 + (i / 2) * 64 + 2 * lane + (i & 1)] = words[i];
        }
    }
}

static __global__ void nemo_window_unpack_c42(const uint4 * __restrict__ raw_v2,
        const uint32_t * __restrict__ c4, const uint16_t * __restrict__ c2,
        const uint2 * __restrict__ off_v2, const uint8_t * __restrict__ escapes,
        unsigned base, int row_base_off, uint16_t * __restrict__ dst, int first_pair, int pair_count, int cols) {
    const int pair_rel = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (pair_rel >= pair_count) {
        return;
    }
    const int lane = threadIdx.x & 31;
    const unsigned lmask = (1u << lane) - 1u;
    const size_t pair = (size_t) (first_pair + pair_rel);
    const uint4 rv = __ldcs(raw_v2 + pair * 32 + lane);
    const uint32_t lo = __ldcs(c4 + pair * 32 + lane);
    const uint32_t hi = __ldcs(c2 + pair * 32 + lane);
    const uint2 ov = (lane == 0) ? __ldcs(off_v2 + pair) : make_uint2(0, 0);
    const unsigned cur0 = __shfl_sync(~0u, ov.x, 0);
    const unsigned cur1 = __shfl_sync(~0u, ov.y, 0);
    const int row = (int) ((pair * 512) / cols);
    if (row_base_off >= 0) {
        base = __ldg(escapes + row_base_off + row);
    }
    const int col0 = (int) ((pair * 512) % cols);
    unsigned words[8];
    nemo_decode_c42_block(rv.x, rv.y, cur0, lo & 0x00ffffffu, escapes, base, lmask, words);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[(size_t) row * cols + col0 + (i / 2) * 64 + 2 * lane + (i & 1)] = words[i];
    }
    nemo_decode_c42_block(rv.z, rv.w, cur1, (lo >> 24) | (hi << 8), escapes, base, lmask, words);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[(size_t) row * cols + col0 + 256 + (i / 2) * 64 + 2 * lane + (i & 1)] = words[i];
    }
}

static __global__ void nemo_window_unpack(const uint8_t * raw, const uint8_t * codes, const uint32_t * offsets,
        const uint8_t * escapes, unsigned base, uint16_t * dst, int first, int count, int padded, int cols) {
    const int block = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (block >= count) {
        return;
    }
    unsigned words[8];
    nemo_window_block(raw, codes, offsets, escapes, base, first + block, words);
    const int row = block * 256 / padded;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = block * 256 % padded + (i / 2) * 64 + 2 * (threadIdx.x % 32) + i % 2;
        if (col < cols) {
            dst[row * cols + col] = words[i];
        }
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
    if (strcmp(ggml_internal_op_id(dst), "nemo_bf16win_native") == 0) {
        if (ggml_is_empty(dst)) {
            return;
        }
        const bool is_c42 = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2] != 0;
        const int row_base_off = is_c42 ? dst->op_params[GGML_INTERNAL_OP_PARAMS + 3] : -1;
        const bool is_rowoff = is_c42 && dst->op_params[GGML_INTERNAL_OP_PARAMS + 4] != 0;
        const size_t total_pairs = (size_t) rows * (size_t) (cols / 512);
        if (tokens == 1 && padded == cols && cols % 512 == 0) {
            if (is_c42) {
                const uint32_t * c4 = (const uint32_t *) codes_p;
                const uint16_t * c2 = (const uint16_t *) (codes_p + total_pairs * 32 * sizeof(uint32_t));
                if (is_rowoff) {
                    static const bool use_t128 = getenv("BEL_NEMO_BF16_T128") && atoi(getenv("BEL_NEMO_BF16_T128")) != 0;
                    static const bool use_shfl = getenv("BEL_NEMO_BF16_FAST_SHFL") && atoi(getenv("BEL_NEMO_BF16_FAST_SHFL")) != 0;
                    if (use_shfl) {
                        if (use_t128 || rows >= 32768) {
                            const int b128 = (int) ((rows * 32 + 127) / 128);
                            nemo_window_native_mv_c42_rowoff_shfl<128, 1><<<b128, 128, 0, ctx.stream()>>>(
                                (const uint4 *) raw_p, c4, c2, offs_p, escs_p, (const float2 *) x_p, dst_p, rows, cols, base, row_base_off);
                        } else {
                            const int b64 = (int) ((rows * 32 + 63) / 64);
                            nemo_window_native_mv_c42_rowoff_shfl<64, 2><<<b64, 64, 0, ctx.stream()>>>(
                                (const uint4 *) raw_p, c4, c2, offs_p, escs_p, (const float2 *) x_p, dst_p, rows, cols, base, row_base_off);
                        }
                    } else if (use_t128 || rows >= 32768) {
                        const int b128 = (int) ((rows * 32 + 127) / 128);
                        nemo_window_native_mv_c42_rowoff<128><<<b128, 128, 0, ctx.stream()>>>(
                            (const uint4 *) raw_p, c4, c2, offs_p, escs_p, (const float2 *) x_p, dst_p, rows, cols, base, row_base_off);
                    } else {
                        const int b64 = (int) ((rows * 32 + 63) / 64);
                        nemo_window_native_mv_c42_rowoff<64><<<b64, 64, 0, ctx.stream()>>>(
                            (const uint4 *) raw_p, c4, c2, offs_p, escs_p, (const float2 *) x_p, dst_p, rows, cols, base, row_base_off);
                    }
                } else {
                    const int b64 = (int) ((rows * 32 + 63) / 64);
                    nemo_window_native_mv_c42<<<b64, 64, 0, ctx.stream()>>>(
                        (const uint4 *) raw_p, c4, c2, (const uint2 *) offs_p, escs_p, (const float2 *) x_p, dst_p, rows, cols, base, row_base_off);
                }
            } else {
                nemo_window_native_mv<8><<<blocks, threads, 0, ctx.stream()>>>(
                    raw_p, codes_p, offs_p, escs_p, (const float2 *) x_p, dst_p, rows, cols, base);
            }
            return;
        }
        if (tokens == 1 && cols == 768 && padded == cols) {
            if (is_c42) {
                const uint32_t * c4a = (const uint32_t *) codes_p;
                const uint32_t * c4b = (const uint32_t *) (codes_p + (size_t) rows * 32 * sizeof(uint32_t));
                const uint8_t  * c1c = codes_p + (size_t) rows * 32 * 2 * sizeof(uint32_t);
                const int b64 = (int) ((rows * 32 + 63) / 64);
                nemo_window_native_mv_c42_768<<<b64, 64, 0, ctx.stream()>>>(
                    (const uint2 *) raw_p, c4a, c4b, c1c, offs_p, escs_p, (const float2 *) x_p, dst_p, rows, base, row_base_off, is_rowoff);
            } else {
                nemo_window_native_mv<6><<<blocks, threads, 0, ctx.stream()>>>(
                    raw_p, codes_p, offs_p, escs_p, (const float2 *) x_p, dst_p, rows, cols, base);
            }
            return;
        }
        static const bool fused_mm = []() {
            const char * e = std::getenv("BEL_NEMO_BF16_FUSED_MM");
            return !e || std::atoi(e) != 0;
        }();
        static const int fused_mm_max = []() {
            const char * e = std::getenv("BEL_NEMO_BF16_FUSED_MM_MAX");
            return e && *e ? std::atoi(e) : 8;
        }();
        if (fused_mm && tokens >= 2 && tokens <= fused_mm_max && is_c42 && padded == cols) {
            if (is_rowoff && cols % 512 == 0) {
                const uint32_t * c4 = (const uint32_t *) codes_p;
                const uint16_t * c2 = (const uint16_t *) (codes_p + total_pairs * 32 * sizeof(uint32_t));
                const bool use_t128 = rows >= 32768;
                const int blk = use_t128 ? 128 : 64;
                const int grid = (int) ((rows * 32 + blk - 1) / blk);
                auto launch_ro = [&](auto nt_tag) {
                    constexpr int NT = decltype(nt_tag)::value;
                    if (use_t128) {
                        nemo_window_native_mm_c42_rowoff<128, NT><<<grid, 128, 0, ctx.stream()>>>(
                            (const uint4 *) raw_p, c4, c2, offs_p, escs_p, (const float2 *) x_p, dst_p, (int) rows, (int) cols, (int) tokens, base, row_base_off);
                    } else {
                        nemo_window_native_mm_c42_rowoff<64, NT><<<grid, 64, 0, ctx.stream()>>>(
                            (const uint4 *) raw_p, c4, c2, offs_p, escs_p, (const float2 *) x_p, dst_p, (int) rows, (int) cols, (int) tokens, base, row_base_off);
                    }
                };
                if (tokens <= 4)       launch_ro(std::integral_constant<int, 4>{});
                else if (tokens <= 8)  launch_ro(std::integral_constant<int, 8>{});
                else                   launch_ro(std::integral_constant<int, 16>{});
                return;
            }
            if (cols == 768) {
                const uint32_t * c4a = (const uint32_t *) codes_p;
                const uint32_t * c4b = (const uint32_t *) (codes_p + (size_t) rows * 32 * sizeof(uint32_t));
                const uint8_t  * c1c = codes_p + (size_t) rows * 32 * 2 * sizeof(uint32_t);
                const int b64 = (int) ((rows * 32 + 63) / 64);
                if (tokens <= 4) {
                    nemo_window_native_mm_c42_768<4><<<b64, 64, 0, ctx.stream()>>>(
                        (const uint2 *) raw_p, c4a, c4b, c1c, offs_p, escs_p, (const float2 *) x_p, dst_p, (int) rows, (int) tokens, base, row_base_off, is_rowoff);
                } else if (tokens <= 8) {
                    nemo_window_native_mm_c42_768<8><<<b64, 64, 0, ctx.stream()>>>(
                        (const uint2 *) raw_p, c4a, c4b, c1c, offs_p, escs_p, (const float2 *) x_p, dst_p, (int) rows, (int) tokens, base, row_base_off, is_rowoff);
                } else {
                    nemo_window_native_mm_c42_768<16><<<b64, 64, 0, ctx.stream()>>>(
                        (const uint2 *) raw_p, c4a, c4b, c1c, offs_p, escs_p, (const float2 *) x_p, dst_p, (int) rows, (int) tokens, base, row_base_off, is_rowoff);
                }
                return;
            }
        }
        // Let native dispatch select activation precision and tensor-core math for prefill.
        const int64_t tile = std::min(rows, std::max<int64_t>(1, (72 << 20) / (2 * cols * 32)) * 32);
        ggml_cuda_pool_alloc<uint16_t> tmp(ctx.pool(), tile * cols);
        for (int64_t row = 0; row < rows; row += tile) {
            const int64_t n = std::min(tile, rows - row);
            if (is_c42 && padded == cols && cols == 768) {
                const uint32_t * c4a = (const uint32_t *) codes_p;
                const uint32_t * c4b = (const uint32_t *) (codes_p + (size_t) rows * 32 * sizeof(uint32_t));
                const uint8_t  * c1c = codes_p + (size_t) rows * 32 * 2 * sizeof(uint32_t);
                nemo_window_unpack_c42_768<<<(n + 3) / 4, threads, 0, ctx.stream()>>>(
                    (const uint2 *) raw_p, c4a, c4b, c1c, offs_p, escs_p, base, row_base_off, is_rowoff,
                    tmp.get(), (int) row, (int) n);
            } else if (is_c42 && padded == cols && cols % 512 == 0) {
                const uint32_t * c4 = (const uint32_t *) codes_p;
                const uint16_t * c2 = (const uint16_t *) (codes_p + total_pairs * 32 * sizeof(uint32_t));
                if (is_rowoff) {
                    nemo_window_unpack_c42_rowoff<<<(n + 3) / 4, threads, 0, ctx.stream()>>>(
                        (const uint4 *) raw_p, c4, c2, offs_p, escs_p, base, row_base_off, tmp.get(),
                        (int) row, (int) n, (int) cols);
                } else {
                    const int pair_count = (int) (n * (cols / 512));
                    nemo_window_unpack_c42<<<(pair_count + 3) / 4, threads, 0, ctx.stream()>>>(
                        (const uint4 *) raw_p, c4, c2, (const uint2 *) offs_p, escs_p, base, row_base_off, tmp.get(),
                        (int) (row * (cols / 512)), pair_count, (int) cols);
                }
            } else {
                const int count = n * (padded / 256);
                nemo_window_unpack<<<(count + 3) / 4, threads, 0, ctx.stream()>>>(
                    raw_p, codes_p, offs_p, escs_p, base, tmp.get(), row * (padded / 256), count, padded, cols);
            }
            ggml_tensor w = *dst->src[1];
            w.data = tmp.get();
            w.type = GGML_TYPE_BF16;
            w.ne[0] = cols;
            w.ne[1] = n;
            w.nb[0] = sizeof(uint16_t);
            w.nb[1] = cols * w.nb[0];
            w.nb[2] = w.nb[3] = n * w.nb[1];
            ggml_tensor out = *dst;
            out.data = dst_p + row;
            out.ne[0] = n;
            out.op = GGML_OP_MUL_MAT;
            memset(out.op_params, 0, sizeof(out.op_params));
            memset(out.src, 0, sizeof(out.src));
            out.src[0] = &w;
            out.src[1] = dst->src[0];
            ggml_cuda_mul_mat(ctx, &w, x, &out);
        }
        return;
    }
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

// Group maxima are BF16 magnitudes. Pulsar stores their integer deltas in a separate bit stream.
static __device__ __forceinline__ float nemo_i8_scale(const uint32_t * scales, int group, int bits, int base) {
    const unsigned bit = (unsigned) group * bits;
    const unsigned pair = __funnelshift_r(scales[bit / 32], scales[bit / 32 + 1], bit % 32);
    const unsigned code = pair & ((1u << bits) - 1);
    return __uint_as_float((code ? base + code : 0u) << 16) * (1.0f / 127.0f);
}

template<bool dp4a>
static __global__ void nemo_i8_mm_kernel(const int * __restrict__ weights, const uint32_t * __restrict__ scales,
        const float4 * __restrict__ x, float * __restrict__ dst, int rows, int cols, int group, int bits, int base) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) {
        return;
    }
    const int lane = threadIdx.x % 32;
    float dot = 0.0f;
#pragma unroll 4
    for (int c = lane; c < cols / 4; c += 32) {
        const int i = row * (cols / 4) + c;
        const float scale = nemo_i8_scale(scales, group == 32 ? i / 8 : row, bits, base);
        const int q = weights[i];
        const float4 a = x[blockIdx.y * (cols / 4) + c];
        if (dp4a) {
            float m = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
#pragma unroll
            for (int s = 4; s; s >>= 1) {
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
            }
            const float inv = m > 0 ? 127.0f / m : 0.0f;
            const int v = (__float2int_rn(a.x * inv) & 255) | ((__float2int_rn(a.y * inv) & 255) << 8) |
                          ((__float2int_rn(a.z * inv) & 255) << 16) | ((unsigned) __float2int_rn(a.w * inv) << 24);
            dot = fmaf(float(__dp4a(q, v, 0)), scale * (m / 127.0f), dot);
        } else {
            float sum = float(int8_t(q)) * a.x;
            sum = fmaf(float(int8_t(q >> 8)), a.y, sum);
            sum = fmaf(float(int8_t(q >> 16)), a.z, sum);
            sum = fmaf(float(int8_t(q >> 24)), a.w, sum);
            dot = fmaf(sum, scale, dot);
        }
    }
    for (int offset = 16; offset; offset >>= 1) {
        dot += __shfl_down_sync(0xffffffffu, dot, offset);
    }
    if (lane == 0) {
        dst[blockIdx.y * rows + row] = dot;
    }
}

static bool nemo_i8_supported(const ggml_tensor * op) {
    const auto * x = op->src[0];
    const auto * w = op->src[1];
    const auto * scales = op->src[2];
    const int * p = op->op_params + GGML_INTERNAL_OP_PARAMS;
    return x && w && scales && ggml_is_matrix(x) && ggml_is_matrix(op) && ggml_is_contiguous(x) &&
        ggml_is_contiguous(op) && ggml_is_contiguous(w) && ggml_is_contiguous(scales) &&
        x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && w->type == GGML_TYPE_I8 && scales->type == GGML_TYPE_I32 &&
        x->ne[0] > 0 && x->ne[0] % 128 == 0 && x->ne[1] >= 0 && x->ne[1] <= 65535 && op->ne[1] == x->ne[1] &&
        op->ne[0] > 0 && op->ne[0] <= INT32_MAX / x->ne[0] && ggml_nelements(w) == op->ne[0] * x->ne[0] &&
        ggml_nelements(x) <= INT32_MAX && ggml_nelements(op) <= INT32_MAX && (p[0] == 32 || p[0] == x->ne[0]) &&
        p[1] > 0 && p[1] <= 16 && ggml_nelements(scales) >= (ggml_nelements(w) / p[0] * p[1] + 31) / 32 + 1;
}

static void nemo_i8_mm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_is_empty(dst)) {
        return;
    }
    const int * p = dst->op_params + GGML_INTERNAL_OP_PARAMS;
    const dim3 grid((dst->ne[0] + 3) / 4, dst->ne[1]);
    auto launch = [&](auto dp4a) {
        nemo_i8_mm_kernel<decltype(dp4a)::value><<<grid, 128, 0, ctx.stream()>>>(
            (const int *) dst->src[1]->data, (const uint32_t *) dst->src[2]->data, (const float4 *) dst->src[0]->data,
            (float *) dst->data, dst->ne[0], dst->src[0]->ne[0], p[0], p[1], p[2]);
    };
    if (p[3]) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
}

using nemo_basinkv_cb_t = int32_t (*)(
        void * self_void, int32_t il, int32_t slot, int32_t n_kv,
        const float * k_cur_f32, const float * v_cur_f32,
        const int32_t * idxs, int32_t n_idxs, const uint16_t * mask_f16, int32_t mask_indexed,
        const uint16_t ** out_k, const uint16_t ** out_v);

using nemo_basinkv_sub_zc_cb_t = int32_t (*)(
        void * self_void, int32_t il, int32_t slot, int32_t n_kv,
        const float * k_cur_f32, const float * v_cur_f32,
        const int32_t * idxs, int32_t n_idxs, const uint16_t * mask_f16, int32_t mask_indexed,
        const uint32_t ** out_k_refs, const uint32_t ** out_v_refs,
        uint64_t * out_pool_dev_base, void ** out_ev_slot);

// Gather only the top-k mask entries to avoid D2H copying the full n_kv mask at long context.
__global__ void nemo_basinkv_gather_sel_mask_kernel(
        const uint16_t * __restrict__ mask_f16,
        const int32_t * __restrict__ idxs,
        uint16_t * __restrict__ out_mask,
        int32_t n_idx, int32_t n_kv) {
    for (int32_t i = threadIdx.x; i < n_idx; i += blockDim.x) {
        const int32_t slot = idxs[i];
        out_mask[i] = (slot >= 0 && slot < n_kv) ? mask_f16[slot] : uint16_t(0x7e00u);
    }
}

// Lossless F16 16-head sparse MQA kernel over compact BasinKV-gathered K/V rows [K, 256].
// Grid: 16 blocks (1 block per head), 256 threads (8 warps splitting K across blocks' threads).
__global__ void nemo_basinkv_mqa_f16_kernel(
        const float * __restrict__ q,       // [16, 256]
        const __half * __restrict__ k_rows, // [K, 256]
        const __half * __restrict__ v_rows, // [K, 256]
        float * __restrict__ out,           // [16, 256]
        int K, float scale) {
    constexpr int D = 256;
    const int h = blockIdx.x; // 0..15
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5; // 0..7

    const float * qh = q + h * D;
    float qr[8];
    float acc[8] = {0};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qr[i] = qh[lane * 8 + i] * scale;
    }

    float m = -INFINITY, l = 0.0f;
    for (int r = warp; r < K; r += 8) {
        const uint4 k4 = reinterpret_cast<const uint4 *>(k_rows + size_t(r) * D)[lane];
        const __half2 * kh2 = reinterpret_cast<const __half2 *>(&k4);
        float d = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 kf = __half22float2(kh2[i]);
            d = fmaf(qr[2 * i],     kf.x, d);
            d = fmaf(qr[2 * i + 1], kf.y, d);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            d += __shfl_xor_sync(0xffffffff, d, off);
        }
        const float mn = fmaxf(m, d);
        const float eo = (l > 0.0f) ? expf(m - mn) : 0.0f;
        const float en = expf(d - mn);
        l = l * eo + en;
        m = mn;

        const uint4 v4 = reinterpret_cast<const uint4 *>(v_rows + size_t(r) * D)[lane];
        const __half2 * vh2 = reinterpret_cast<const __half2 *>(&v4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 vf = __half22float2(vh2[i]);
            acc[2 * i]     = fmaf(vf.x, en, acc[2 * i]     * eo);
            acc[2 * i + 1] = fmaf(vf.y, en, acc[2 * i + 1] * eo);
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][D];
    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[warp][lane * 8 + i] = acc[i];
    }
    __syncthreads();

    if (warp == 0) {
        float mg = -INFINITY;
        for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) mg = fmaxf(mg, s_m[w]);
        float lg = 0.0f;
        float w_scale[8];
        for (int w = 0; w < 8; ++w) {
            w_scale[w] = (s_l[w] > 0.0f && isfinite(mg)) ? expf(s_m[w] - mg) : 0.0f;
            lg += s_l[w] * w_scale[w];
        }
        const float inv = (lg > 0.0f && isfinite(lg)) ? (1.0f / lg) : 0.0f;
        float * oh = out + h * D;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane * 8 + i;
            float sum = 0.0f;
            for (int w = 0; w < 8; ++w) sum = fmaf(s_acc[w][d], w_scale[w], sum);
            oh[d] = sum * inv;
        }
    }
}

static int64_t nemo_bkv_mt_max() {
    static const int64_t v = []() -> int64_t {
        const char * e = std::getenv("BEL_NEMO_IQ2_SCALABLE_PREFILL");
        if (!e || std::atoi(e) != 1) return 16;
        return std::getenv("BEL_NEMO_IQ2_TILE") ? 4096 : 512;
    }();
    return v;
}

static bool nemo_basinkv_mqa_mt_supported(const ggml_tensor * op) {
    const int64_t B = op->ne[2];
    return B >= 1 && B <= nemo_bkv_mt_max() && op->ne[3] == 1 &&
        op->src[0] && op->src[1] && op->src[2] && op->src[3] && op->src[4] &&
        op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[2] == B &&
        op->src[1]->type == GGML_TYPE_F32 && op->src[1]->ne[2] == B &&
        op->src[2]->type == GGML_TYPE_F32 && op->src[2]->ne[2] == B &&
        op->src[3]->type == GGML_TYPE_I64 && op->src[3]->ne[0] == B &&
        op->src[4]->type == GGML_TYPE_F16 && op->src[4]->ne[1] == B &&
        op->src[4]->ne[2] == 1 && op->src[4]->ne[3] == 1 &&
        (!op->src[5] || (op->src[5]->type == GGML_TYPE_I32 && op->src[5]->ne[1] == B)) &&
        op->type == GGML_TYPE_F32 && op->ne[0] == 256 && op->ne[1] == 16;
}

static bool nemo_basinkv_mqa_supported(const ggml_tensor * op) {
    return op->src[0] && op->src[1] && op->src[2] && op->src[3] && op->src[4] &&
        op->src[0]->type == GGML_TYPE_F32 &&
        op->src[1]->type == GGML_TYPE_F32 &&
        op->src[2]->type == GGML_TYPE_F32 &&
        op->src[3]->type == GGML_TYPE_I64 &&
        op->src[3]->ne[0] == 1 &&
        op->src[4]->type == GGML_TYPE_F16 &&
        op->src[4]->ne[1] == 1 && op->src[4]->ne[2] == 1 && op->src[4]->ne[3] == 1 &&
        ggml_is_contiguous(op->src[4]) &&
        (!op->src[5] || op->src[5]->type == GGML_TYPE_I32) &&
        op->type == GGML_TYPE_F32 &&
        op->ne[0] == 256 && op->ne[1] == 16 && op->ne[2] == 1 && op->ne[3] == 1;
}

template <int SPLIT_K>
__global__ void nemo_basinkv_mqa_f16_splitk_kernel(
        const float * __restrict__ q,       // [16, 256]
        const __half * __restrict__ k_rows, // [K, 256]
        const __half * __restrict__ v_rows, // [K, 256]
        float * __restrict__ part_m,        // [SPLIT_K, 16]
        float * __restrict__ part_l,        // [SPLIT_K, 16]
        float * __restrict__ part_acc,      // [SPLIT_K, 16, 256]
        int K, float scale) {
    constexpr int D = 256;
    constexpr float LOG2E = 1.4426950408889634f;
    const int sk = blockIdx.x;
    const int h  = blockIdx.y; // 0..15
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5; // 0..7

    const int chunk = (K + SPLIT_K - 1) / SPLIT_K;
    const int r_beg = sk * chunk;
    const int r_end = min(K, r_beg + chunk);
    if (r_beg >= r_end) {
        if (tid == 0) {
            part_m[sk * 16 + h] = -INFINITY;
            part_l[sk * 16 + h] = 0.0f;
        }
        return;
    }

    const float qscale = scale * LOG2E;
    const float * qh = q + h * D;
    float qr[8];
    float acc[8] = {0};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qr[i] = qh[lane * 8 + i] * qscale;
    }

    float m = -INFINITY, l = 0.0f;
    for (int r = r_beg + warp; r < r_end; r += 8) {
        const uint4 k4 = reinterpret_cast<const uint4 *>(k_rows + size_t(r) * D)[lane];
        const __half2 * kh2 = reinterpret_cast<const __half2 *>(&k4);
        float d = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 kf = __half22float2(kh2[i]);
            d = fmaf(qr[2 * i],     kf.x, d);
            d = fmaf(qr[2 * i + 1], kf.y, d);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            d += __shfl_xor_sync(0xffffffff, d, off);
        }
        const float mn = fmaxf(m, d);
        const float eo = (l > 0.0f) ? exp2f(m - mn) : 0.0f;
        const float en = exp2f(d - mn);
        l = l * eo + en;
        m = mn;

        const uint4 v4 = reinterpret_cast<const uint4 *>(v_rows + size_t(r) * D)[lane];
        const __half2 * vh2 = reinterpret_cast<const __half2 *>(&v4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 vf = __half22float2(vh2[i]);
            acc[2 * i]     = fmaf(vf.x, en, acc[2 * i]     * eo);
            acc[2 * i + 1] = fmaf(vf.y, en, acc[2 * i + 1] * eo);
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][D];
    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[warp][lane * 8 + i] = acc[i];
    }
    __syncthreads();

    if (warp == 0) {
        float mg = -INFINITY;
        for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) mg = fmaxf(mg, s_m[w]);
        float lg = 0.0f;
        float w_scale[8];
        for (int w = 0; w < 8; ++w) {
            w_scale[w] = (s_l[w] > 0.0f && isfinite(mg)) ? exp2f(s_m[w] - mg) : 0.0f;
            lg += s_l[w] * w_scale[w];
        }
        if (lane == 0) {
            part_m[sk * 16 + h] = mg;
            part_l[sk * 16 + h] = lg;
        }
        float * oa = part_acc + (size_t(sk) * 16 + h) * D;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane * 8 + i;
            float sum = 0.0f;
            for (int w = 0; w < 8; ++w) sum = fmaf(s_acc[w][d], w_scale[w], sum);
            oa[d] = sum;
        }
    }
}

template <int SPLIT_K>
__global__ void nemo_basinkv_mqa_zc_reduce_kernel(
        const float * __restrict__ part_m,
        const float * __restrict__ part_l,
        const float * __restrict__ part_acc,
        float * __restrict__ out);

static void nemo_basinkv_mqa_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int32_t * p = dst->op_params + GGML_INTERNAL_OP_PARAMS;
    uint64_t fn_u = 0, ctx_u = 0;
    memcpy(&fn_u,  p + 0, sizeof(uint64_t));
    memcpy(&ctx_u, p + 2, sizeof(uint64_t));
    auto cb = reinterpret_cast<nemo_basinkv_cb_t>(fn_u);
    void * bkv = reinterpret_cast<void *>(ctx_u);
    const int32_t il   = p[4];
    const int32_t n_kv = p[5];
    const int32_t topk = p[6];
    GGML_ASSERT(dst->src[4]->ne[0] == n_kv);

    static __half * d_stage_k = nullptr;
    static __half * d_stage_v = nullptr;
    static float *  d_part_m = nullptr;
    static float *  d_part_l = nullptr;
    static float *  d_part_acc = nullptr;
    static float *  h_kv_cur = nullptr;
    static int64_t * h_k_idx_pin = nullptr;
    static uint16_t * h_mask_pin = nullptr;
    static uint16_t * d_sel_mask = nullptr;
    static int32_t  h_mask_cap = 0;
    static int32_t * h_idxs_pin = nullptr;
    static int32_t  d_stage_cap = 0;
    constexpr int SPLIT_K = 8;
    if (topk > d_stage_cap) {
        if (d_stage_k) { cudaFree(d_stage_k); d_stage_k = nullptr; d_stage_v = nullptr; }
        if (d_sel_mask) { cudaFree(d_sel_mask); d_sel_mask = nullptr; }
        if (h_idxs_pin) { cudaFreeHost(h_idxs_pin); h_idxs_pin = nullptr; }
        CUDA_CHECK(cudaMalloc(&d_stage_k, size_t(topk) * 256 * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_stage_v, size_t(topk) * 256 * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_sel_mask, size_t(topk) * sizeof(uint16_t)));
        CUDA_CHECK(cudaHostAlloc(&h_idxs_pin, size_t(topk) * sizeof(int32_t), cudaHostAllocDefault));
        d_stage_cap = topk;
    }
    if (topk > h_mask_cap) {
        if (h_mask_pin) { cudaFreeHost(h_mask_pin); h_mask_pin = nullptr; }
        CUDA_CHECK(cudaHostAlloc(&h_mask_pin, size_t(topk) * sizeof(uint16_t), cudaHostAllocDefault));
        h_mask_cap = topk;
    }
    if (!h_k_idx_pin) {
        CUDA_CHECK(cudaHostAlloc(&h_k_idx_pin, sizeof(int64_t), cudaHostAllocDefault));
    }
    if (!h_kv_cur) {
        CUDA_CHECK(cudaHostAlloc(&h_kv_cur, 512 * sizeof(float), cudaHostAllocDefault));
    }
    if (!d_part_m) {
        CUDA_CHECK(cudaMalloc(&d_part_m, SPLIT_K * 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_part_l, SPLIT_K * 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_part_acc, SPLIT_K * 16 * 256 * sizeof(float)));
    }

    cudaStream_t stream = ctx.stream();
    float * h_k_cur = h_kv_cur;
    float * h_v_cur = h_kv_cur + 256;
    CUDA_CHECK(cudaMemcpyAsync(h_k_cur, dst->src[1]->data, 256 * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_v_cur, dst->src[2]->data, 256 * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_k_idx_pin, dst->src[3]->data, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    const int32_t * h_idxs = nullptr;
    int32_t n_idx = 0;
    int32_t mask_indexed = 0;
    if (dst->src[5] && n_kv > topk) {
        n_idx = std::min<int32_t>(topk, int32_t(dst->src[5]->ne[0]));
        CUDA_CHECK(cudaMemcpyAsync(h_idxs_pin, dst->src[5]->data, size_t(n_idx) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        nemo_basinkv_gather_sel_mask_kernel<<<1, 256, 0, stream>>>(
            (const uint16_t *) dst->src[4]->data, (const int32_t *) dst->src[5]->data, d_sel_mask, n_idx, n_kv);
        CUDA_CHECK(cudaMemcpyAsync(h_mask_pin, d_sel_mask, size_t(n_idx) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        h_idxs = h_idxs_pin;
        mask_indexed = 1;
    } else {
        const int32_t m_cnt = std::min<int32_t>(n_kv, topk);
        CUDA_CHECK(cudaMemcpyAsync(h_mask_pin, dst->src[4]->data, size_t(m_cnt) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    GGML_ASSERT(h_k_idx_pin[0] >= 0 && h_k_idx_pin[0] <= INT32_MAX);
    const int32_t live_slot = int32_t(h_k_idx_pin[0]);
    const uint16_t * pk = nullptr, * pv = nullptr;
    const int32_t n_rows = cb(bkv, il, live_slot, n_kv, h_k_cur, h_v_cur, h_idxs, n_idx, h_mask_pin, mask_indexed, &pk, &pv);
    GGML_ASSERT(n_rows >= 0);
    if (n_rows == 0) {
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, 16 * 256 * sizeof(float), stream));
        return;
    }
    GGML_ASSERT(pk && pv);

    const size_t copy_bytes = size_t(n_rows) * 256 * sizeof(__half);
    CUDA_CHECK(cudaMemcpyAsync(d_stage_k, pk, copy_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_stage_v, pv, copy_bytes, cudaMemcpyHostToDevice, stream));
    if (n_rows >= 256) {
        dim3 grid(SPLIT_K, 16);
        nemo_basinkv_mqa_f16_splitk_kernel<SPLIT_K><<<grid, 256, 0, stream>>>(
            (const float *) dst->src[0]->data, d_stage_k, d_stage_v, d_part_m, d_part_l, d_part_acc, n_rows, 0.0625f);
        nemo_basinkv_mqa_zc_reduce_kernel<SPLIT_K><<<16, 256, 0, stream>>>(
            d_part_m, d_part_l, d_part_acc, (float *) dst->data);
    } else {
        nemo_basinkv_mqa_f16_kernel<<<16, 256, 0, stream>>>(
            (const float *) dst->src[0]->data, d_stage_k, d_stage_v, (float *) dst->data, n_rows, 0.0625f);
    }
}

// Append single F16 K/V row directly into GPU-mapped BasinKV page over PCIe Gen4.
__global__ void nemo_basinkv_append_zc_f16_kernel(
        const float * __restrict__ k_cur,
        const float * __restrict__ v_cur,
        uint8_t * __restrict__ layer_base,
        const int64_t * __restrict__ k_idxs,
        int ctx_cap,
        int n_pages) {
    const int d = threadIdx.x;
    if (d >= 256) return;
    const int64_t slot64 = k_idxs[0];
    if (slot64 < 0 || slot64 >= ctx_cap || (slot64 >> 8) >= n_pages) {
        asm("trap;");
    }
    const int slot = (int) slot64;
    const size_t page_off = size_t(slot >> 8) * 262144ULL;
    const size_t row_off  = size_t(slot & 255) * 512ULL;
    __half * dst_k = reinterpret_cast<__half *>(layer_base + page_off + row_off);
    __half * dst_v = reinterpret_cast<__half *>(layer_base + page_off + 131072ULL + row_off);
    dst_k[d] = __float2half_rn(k_cur[d]);
    dst_v[d] = __float2half_rn(v_cur[d]);
    if (d == 0) {
        __threadfence_system();
    }
}

// Split-K 16-head cooperative sparse MQA reading lossless F16 rows directly from mapped RAM.
// Each row is read over PCIe Gen4 once across all 16 heads (2.0 MiB/layer vs 32 MiB/layer).
template <int SPLIT_K>
__global__ __launch_bounds__(256, 2) void nemo_basinkv_mqa_zc_splitk_kernel(
        const float * __restrict__ q,          // [16, 256]
        const float * __restrict__ k_cur,      // [256] (used directly when j == live slot)
        const float * __restrict__ v_cur,      // [256]
        const uint8_t * __restrict__ layer_base,
        const int64_t * __restrict__ k_idxs,   // [1] authoritative live physical KV slot
        const __half * __restrict__ mask,      // [n_kv] F16 causal/validity mask
        const int32_t * __restrict__ idxs,     // [K] or nullptr if n_kv <= topk
        float * __restrict__ part_m,           // [SPLIT_K, 16]
        float * __restrict__ part_l,           // [SPLIT_K, 16]
        float * __restrict__ part_acc,         // [SPLIT_K, 16, 256]
        int n_kv, int K, int n_pages, int ctx_cap, float scale) {
    constexpr int D = 256;
    constexpr int TILE = 8;
    constexpr float LOG2E = 1.4426950408889634f;
    const int sk = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5; // 0..7; warp owns heads h0=2*w, h1=2*w+1
    const int h0 = warp * 2;
    const int h1 = h0 + 1;

    const int chunk = (K + SPLIT_K - 1) / SPLIT_K;
    const int r_beg = sk * chunk;
    const int r_end = min(K, r_beg + chunk);
    if (r_beg >= r_end) {
        if (lane == 0) {
            part_m[sk * 16 + h0] = -INFINITY;
            part_m[sk * 16 + h1] = -INFINITY;
            part_l[sk * 16 + h0] = 0.0f;
            part_l[sk * 16 + h1] = 0.0f;
        }
        return;
    }

    const int64_t slot64 = __ldg(&k_idxs[0]);
    const int cur_slot = (slot64 >= 0 && slot64 < ctx_cap && (slot64 >> 8) < n_pages) ? (int) slot64 : -1;

    const float qscale = scale * LOG2E;
    const float * qv0 = q + h0 * D;
    const float * qv1 = q + h1 * D;
    float qf0[8], qf1[8];
    float acc0[8] = {0}, acc1[8] = {0};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane * 8 + i;
        qf0[i] = qv0[d] * qscale;
        qf1[i] = qv1[d] * qscale;
    }

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    __shared__ __align__(16) __half s_k[TILE][D];
    __shared__ __align__(16) __half s_v[TILE][D];
    __shared__ float s_m[TILE];

    for (int r0 = r_beg; r0 < r_end; r0 += TILE) {
        const int cnt = min(TILE, r_end - r0);
        // Each warp cooperatively loads one full 512B K row and 512B V row (128B-coalesced PCIe read).
        if (warp < cnt) {
            const int j = idxs ? __ldg(&idxs[r0 + warp]) : (r0 + warp);
            const bool in_bounds = (j >= 0 && j < n_kv && j < ctx_cap && (j >> 8) < n_pages);
            const float mv = in_bounds ? __half2float(__ldg(&mask[j])) : -INFINITY;
            const bool valid = in_bounds && isfinite(mv);
            if (lane == 0) {
                s_m[warp] = valid ? (mv * LOG2E) : -INFINITY;
            }
            if (valid) {
                if (j == cur_slot) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int d = lane * 8 + i;
                        s_k[warp][d] = __float2half_rn(k_cur[d]);
                        s_v[warp][d] = __float2half_rn(v_cur[d]);
                    }
                } else {
                    const uint8_t * pg = layer_base + size_t(j >> 8) * 262144ULL;
                    const size_t ro = size_t(j & 255) * 512ULL;
                    const uint4 * kp = reinterpret_cast<const uint4 *>(pg + ro);
                    const uint4 * vp = reinterpret_cast<const uint4 *>(pg + 131072ULL + ro);
                    reinterpret_cast<uint4 *>(s_k[warp])[lane] = __ldg(&kp[lane]);
                    reinterpret_cast<uint4 *>(s_v[warp])[lane] = __ldg(&vp[lane]);
                }
            }
        }
        __syncthreads();

        float d0_arr[TILE], d1_arr[TILE];
        float mn0 = m0, mn1 = m1;
        #pragma unroll
        for (int r = 0; r < TILE; ++r) {
            if (r >= cnt) break;
            const float mb = s_m[r];
            if (!isfinite(mb)) {
                d0_arr[r] = -INFINITY;
                d1_arr[r] = -INFINITY;
                continue;
            }
            const uint4 k4 = reinterpret_cast<const uint4 *>(s_k[r])[lane];
            const __half2 * kh2 = reinterpret_cast<const __half2 *>(&k4);
            float d0 = 0.0f, d1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 kf = __half22float2(kh2[i]);
                d0 = fmaf(qf0[2 * i],     kf.x, d0);
                d0 = fmaf(qf0[2 * i + 1], kf.y, d0);
                d1 = fmaf(qf1[2 * i],     kf.x, d1);
                d1 = fmaf(qf1[2 * i + 1], kf.y, d1);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(0xffffffff, d0, off);
                d1 += __shfl_xor_sync(0xffffffff, d1, off);
            }
            d0 += mb;
            d1 += mb;
            d0_arr[r] = d0;
            d1_arr[r] = d1;
            mn0 = fmaxf(mn0, d0);
            mn1 = fmaxf(mn1, d1);
        }

        if (isfinite(mn0)) {
            const float eo0 = (l0 > 0.0f) ? exp2f(m0 - mn0) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc0[i] *= eo0;
            l0 *= eo0;
            m0 = mn0;
        }
        if (isfinite(mn1)) {
            const float eo1 = (l1 > 0.0f) ? exp2f(m1 - mn1) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc1[i] *= eo1;
            l1 *= eo1;
            m1 = mn1;
        }

        #pragma unroll
        for (int r = 0; r < TILE; ++r) {
            if (r >= cnt) break;
            if (!isfinite(s_m[r])) continue;
            const float en0 = exp2f(d0_arr[r] - m0);
            const float en1 = exp2f(d1_arr[r] - m1);
            l0 += en0;
            l1 += en1;
            const uint4 v4 = reinterpret_cast<const uint4 *>(s_v[r])[lane];
            const __half2 * vh2 = reinterpret_cast<const __half2 *>(&v4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 vf = __half22float2(vh2[i]);
                acc0[2 * i]     = fmaf(vf.x, en0, acc0[2 * i]);
                acc0[2 * i + 1] = fmaf(vf.y, en0, acc0[2 * i + 1]);
                acc1[2 * i]     = fmaf(vf.x, en1, acc1[2 * i]);
                acc1[2 * i + 1] = fmaf(vf.y, en1, acc1[2 * i + 1]);
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        part_m[sk * 16 + h0] = m0;
        part_m[sk * 16 + h1] = m1;
        part_l[sk * 16 + h0] = l0;
        part_l[sk * 16 + h1] = l1;
    }
    float * oa0 = part_acc + (size_t(sk) * 16 + h0) * D;
    float * oa1 = part_acc + (size_t(sk) * 16 + h1) * D;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane * 8 + i;
        oa0[d] = acc0[i];
        oa1[d] = acc1[i];
    }
}

template <int SPLIT_K>
__global__ void nemo_basinkv_mqa_zc_reduce_kernel(
        const float * __restrict__ part_m,
        const float * __restrict__ part_l,
        const float * __restrict__ part_acc,
        float * __restrict__ out) {
    part_m += blockIdx.y * SPLIT_K * 16;
    part_l += blockIdx.y * SPLIT_K * 16;
    part_acc += blockIdx.y * SPLIT_K * 16 * 256;
    out += blockIdx.y * 16 * 256;
    constexpr int D = 256;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    __shared__ float s_w[SPLIT_K];
    __shared__ float s_inv;
    if (d == 0) {
        float mg = -INFINITY;
        for (int s = 0; s < SPLIT_K; ++s) {
            if (part_l[s * 16 + h] > 0.0f) mg = fmaxf(mg, part_m[s * 16 + h]);
        }
        float lg = 0.0f;
        for (int s = 0; s < SPLIT_K; ++s) {
            const float ls = part_l[s * 16 + h];
            const float ws = (ls > 0.0f && isfinite(mg)) ? exp2f(part_m[s * 16 + h] - mg) : 0.0f;
            s_w[s] = ws;
            lg += ls * ws;
        }
        s_inv = (lg > 0.0f && isfinite(lg)) ? (1.0f / lg) : 0.0f;
    }
    __syncthreads();
    float sum = 0.0f;
    for (int s = 0; s < SPLIT_K; ++s) {
        sum = fmaf(part_acc[(size_t(s) * 16 + h) * D + d], s_w[s], sum);
    }
    out[h * D + d] = sum * s_inv;
}

static void nemo_basinkv_mqa_zc_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int32_t * p = dst->op_params + GGML_INTERNAL_OP_PARAMS;
    uint64_t layer_ptr_u = 0;
    memcpy(&layer_ptr_u, p + 0, sizeof(uint64_t));
    uint8_t * layer_base = reinterpret_cast<uint8_t *>(layer_ptr_u);
    const int32_t n_kv    = p[2];
    const int32_t topk    = p[3];
    const int32_t n_pages = p[4];
    const int32_t ctx_cap = p[5];
    GGML_ASSERT(dst->src[4]->ne[0] == n_kv);
    const int32_t B = (int32_t) dst->ne[2];
    const int32_t K = (dst->src[5] && n_kv > topk) ? std::min<int32_t>(topk, int32_t(dst->src[5]->ne[0])) : std::min<int32_t>(n_kv, topk);
    const int32_t * d_idxs = (dst->src[5] && n_kv > topk) ? (const int32_t *) dst->src[5]->data : nullptr;
    const int64_t idx_stride = d_idxs ? (dst->src[5]->nb[1] / sizeof(int32_t)) : 0;
    const int64_t * d_k_idxs = (const int64_t *) dst->src[3]->data;
    const __half  * d_mask   = (const __half  *) dst->src[4]->data;
    const int64_t mask_stride = dst->src[4]->nb[1] / sizeof(__half);

    constexpr int SPLIT_K = 16;
    static float * d_part_m = nullptr;
    static float * d_part_l = nullptr;
    static float * d_part_acc = nullptr;
    if (!d_part_m) {
        CUDA_CHECK(cudaMalloc(&d_part_m, SPLIT_K * 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_part_l, SPLIT_K * 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_part_acc, SPLIT_K * 16 * 256 * sizeof(float)));
    }

    cudaStream_t stream = ctx.stream();
    const float * q_ptr = (const float *) dst->src[0]->data;
    const float * k_ptr = (const float *) dst->src[1]->data;
    const float * v_ptr = (const float *) dst->src[2]->data;
    for (int32_t t = 0; t < B; ++t) {
        nemo_basinkv_append_zc_f16_kernel<<<1, 256, 0, stream>>>(
            k_ptr + size_t(t) * 256, v_ptr + size_t(t) * 256, layer_base, d_k_idxs + t, ctx_cap, n_pages);
    }
    for (int32_t t = 0; t < B; ++t) {
        nemo_basinkv_mqa_zc_splitk_kernel<SPLIT_K><<<SPLIT_K, 256, 0, stream>>>(
            q_ptr + size_t(t) * 16 * 256, k_ptr + size_t(t) * 256, v_ptr + size_t(t) * 256,
            layer_base, d_k_idxs + t, d_mask + size_t(t) * mask_stride,
            d_idxs ? (d_idxs + size_t(t) * idx_stride) : nullptr,
            d_part_m, d_part_l, d_part_acc, n_kv, K, n_pages, ctx_cap, 0.0625f);
        nemo_basinkv_mqa_zc_reduce_kernel<SPLIT_K><<<16, 256, 0, stream>>>(
            d_part_m, d_part_l, d_part_acc, (float *) dst->data + size_t(t) * 16 * 256);
    }
}

// Split-K 16-head cooperative sparse MQA reading lossless F16 rows directly from mapped sub4k slots.
// Each row is fetched over PCIe Gen4 ONCE across all 16 heads (zero 2 MiB CPU memcpy, zero 2 MiB H2D).
template <int SPLIT_K>
__global__ __launch_bounds__(256, 2) void nemo_basinkv_mqa_sub_zc_splitk_kernel(
        const float * __restrict__ q,          // [16, 256]
        const uint8_t * __restrict__ pool_base,// mapped 4 KiB sub-page pool
        const uint32_t * __restrict__ k_refs,  // [K] packed (slot << 3) | off_in_sp
        const uint32_t * __restrict__ v_refs,  // [K] packed (slot << 3) | off_in_sp
        float * __restrict__ part_m,           // [SPLIT_K, 16]
        float * __restrict__ part_l,           // [SPLIT_K, 16]
        float * __restrict__ part_acc,         // [SPLIT_K, 16, 256]
        int K, float scale, const int * lengths = nullptr) {
    if (lengths) {
        q += blockIdx.y * 16 * 256;
        k_refs += blockIdx.y * K;
        v_refs += blockIdx.y * K;
        part_m += blockIdx.y * SPLIT_K * 16;
        part_l += blockIdx.y * SPLIT_K * 16;
        part_acc += blockIdx.y * SPLIT_K * 16 * 256;
        K = lengths[blockIdx.y];
    }
    constexpr int D = 256;
    constexpr int TILE = 8;
    constexpr float LOG2E = 1.4426950408889634f;
    const int sk = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int h0 = warp * 2;
    const int h1 = h0 + 1;

    const int chunk = (K + SPLIT_K - 1) / SPLIT_K;
    const int r_beg = sk * chunk;
    const int r_end = min(K, r_beg + chunk);
    if (r_beg >= r_end) {
        if (lane == 0) {
            part_m[sk * 16 + h0] = -INFINITY;
            part_m[sk * 16 + h1] = -INFINITY;
            part_l[sk * 16 + h0] = 0.0f;
            part_l[sk * 16 + h1] = 0.0f;
        }
        return;
    }

    const float qscale = scale * LOG2E;
    const float * qv0 = q + h0 * D;
    const float * qv1 = q + h1 * D;
    float qf0[8], qf1[8];
    float acc0[8] = {0}, acc1[8] = {0};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane * 8 + i;
        qf0[i] = qv0[d] * qscale;
        qf1[i] = qv1[d] * qscale;
    }

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    __shared__ __align__(16) __half s_k[TILE][D];
    __shared__ __align__(16) __half s_v[TILE][D];

    for (int r0 = r_beg; r0 < r_end; r0 += TILE) {
        const int cnt = min(TILE, r_end - r0);
        if (warp < cnt) {
            const uint32_t kr = __ldg(&k_refs[r0 + warp]);
            const uint32_t vr = __ldg(&v_refs[r0 + warp]);
            if (kr != 0xFFFFFFFFu && vr != 0xFFFFFFFFu) {
                const uint4 * kp = reinterpret_cast<const uint4 *>(pool_base + size_t(kr) * 512ULL);
                const uint4 * vp = reinterpret_cast<const uint4 *>(pool_base + size_t(vr) * 512ULL);
                reinterpret_cast<uint4 *>(s_k[warp])[lane] = __ldg(&kp[lane]);
                reinterpret_cast<uint4 *>(s_v[warp])[lane] = __ldg(&vp[lane]);
            } else {
                reinterpret_cast<uint4 *>(s_k[warp])[lane] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4 *>(s_v[warp])[lane] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        float d0_arr[TILE], d1_arr[TILE];
        float mn0 = m0, mn1 = m1;
        #pragma unroll
        for (int r = 0; r < TILE; ++r) {
            if (r >= cnt) break;
            const uint4 k4 = reinterpret_cast<const uint4 *>(s_k[r])[lane];
            const __half2 * kh2 = reinterpret_cast<const __half2 *>(&k4);
            float d0 = 0.0f, d1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 kf = __half22float2(kh2[i]);
                d0 = fmaf(qf0[2 * i],     kf.x, d0);
                d0 = fmaf(qf0[2 * i + 1], kf.y, d0);
                d1 = fmaf(qf1[2 * i],     kf.x, d1);
                d1 = fmaf(qf1[2 * i + 1], kf.y, d1);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(0xffffffff, d0, off);
                d1 += __shfl_xor_sync(0xffffffff, d1, off);
            }
            d0_arr[r] = d0;
            d1_arr[r] = d1;
            mn0 = fmaxf(mn0, d0);
            mn1 = fmaxf(mn1, d1);
        }

        const float eo0 = (l0 > 0.0f) ? exp2f(m0 - mn0) : 0.0f;
        const float eo1 = (l1 > 0.0f) ? exp2f(m1 - mn1) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] *= eo0;
            acc1[i] *= eo1;
        }
        l0 *= eo0; m0 = mn0;
        l1 *= eo1; m1 = mn1;

        #pragma unroll
        for (int r = 0; r < TILE; ++r) {
            if (r >= cnt) break;
            const float en0 = exp2f(d0_arr[r] - m0);
            const float en1 = exp2f(d1_arr[r] - m1);
            l0 += en0;
            l1 += en1;
            const uint4 v4 = reinterpret_cast<const uint4 *>(s_v[r])[lane];
            const __half2 * vh2 = reinterpret_cast<const __half2 *>(&v4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 vf = __half22float2(vh2[i]);
                acc0[2 * i]     = fmaf(vf.x, en0, acc0[2 * i]);
                acc0[2 * i + 1] = fmaf(vf.y, en0, acc0[2 * i + 1]);
                acc1[2 * i]     = fmaf(vf.x, en1, acc1[2 * i]);
                acc1[2 * i + 1] = fmaf(vf.y, en1, acc1[2 * i + 1]);
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        part_m[sk * 16 + h0] = m0;
        part_m[sk * 16 + h1] = m1;
        part_l[sk * 16 + h0] = l0;
        part_l[sk * 16 + h1] = l1;
    }
    float * oa0 = part_acc + (size_t(sk) * 16 + h0) * D;
    float * oa1 = part_acc + (size_t(sk) * 16 + h1) * D;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane * 8 + i;
        oa0[d] = acc0[i];
        oa1[d] = acc1[i];
    }
}

// Keep the slot order of the CPU gather, including padding and tree masks.
__global__ void nemo_hot_refs(const float * k, const float * v, const int64_t * slots,
        const __half * mask, size_t mask_stride, const int32_t * ids, size_t id_stride,
        __half * pool, int capacity, int n_kv, int topk, uint32_t * kr, uint32_t * vr, int * lengths) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    const int64_t slot = slots[t];
    if (slot < 0 || slot >= capacity) asm("trap;");
    pool[slot * 256 + lane] = __float2half_rn(k[t * 256 + lane]);
    pool[(slot + capacity) * 256 + lane] = __float2half_rn(v[t * 256 + lane]);
    if (lane >= 32) return;
    int n = 0;
    for (int base = 0; base < min(topk, n_kv); base += 32) {
        const int rank = base + lane;
        const int row = ids && rank < topk ? ids[t * id_stride + rank] : rank;
        const bool keep = rank < topk && row >= 0 && row < n_kv && isfinite(__half2float(mask[t * mask_stride + row]));
        const unsigned bits = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            const int pos = t * topk + n + __popc(bits & ((1u << lane) - 1u));
            kr[pos] = row;
            vr[pos] = row + capacity;
        }
        n += __popc(bits);
    }
    if (!lane) lengths[t] = n;
}

static int nemo_physical_tile() {
    static const int tile = [] {
        const char * value = std::getenv("BEL_NEMO_IQ2_TILE");
        return value ? std::clamp(std::atoi(value), 16, 512) : 512;
    }();
    return tile;
}

static void nemo_basinkv_mqa_hot_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using append_fn = uint64_t (*)(void *, int32_t, int32_t, const int64_t *, const float *, const float *);
    const int * p = dst->op_params + GGML_INTERNAL_OP_PARAMS;
    append_fn append;
    void * store;
    memcpy(&append, p, sizeof(append));
    memcpy(&store, p + 2, sizeof(store));
    const int il = p[4], n_kv = p[5], topk = p[6], capacity = p[7];
    const int batch = int(dst->ne[2]);
    GGML_ASSERT(append && store && n_kv <= capacity && n_kv > 0 && topk > 0 && topk <= 2048);
    GGML_ASSERT(dst->src[4]->ne[0] == n_kv && (n_kv <= topk || (dst->src[5] && dst->src[5]->ne[0] == topk)));
    const size_t stride = dst->src[4]->nb[1] / sizeof(__half);
    const size_t is = dst->src[5] ? dst->src[5]->nb[1] / sizeof(int32_t) : 0;
    constexpr int splits = 16;
    const int tile = std::min(nemo_physical_tile(), batch);
    const int rows = std::min(32, tile);
    ggml_cuda_pool_alloc<uint32_t> refs(ctx.pool(), 2 * tile * topk);
    ggml_cuda_pool_alloc<int> lengths(ctx.pool(), tile);
    ggml_cuda_pool_alloc<float> part(ctx.pool(), rows * splits * 16 * 258);
    auto * m = part.get();
    auto * l = m + rows * splits * 16;
    auto * acc = l + rows * splits * 16;
    auto stream = ctx.stream();
    static thread_local float * host = nullptr;
    if (!host) CUDA_CHECK(cudaHostAlloc(&host, 512 * (512 * sizeof(float) + sizeof(int64_t)), cudaHostAllocDefault));
    auto * slots = reinterpret_cast<int64_t *>(host + 512 * 512);
    for (int first = 0; first < batch; first += tile) {
        const int n = std::min(tile, batch - first);
        const auto * k = (const float *) dst->src[1]->data + first * 256;
        const auto * v = (const float *) dst->src[2]->data + first * 256;
        const auto * keys = (const int64_t *) dst->src[3]->data + first;
        CUDA_CHECK(cudaMemcpyAsync(host, k, n * 256 * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(host + n * 256, v, n * 256 * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(slots, keys, n * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto * pool = reinterpret_cast<uint8_t *>(append(store, il, n, slots, host, host + n * 256));
        GGML_ASSERT(pool);
        nemo_hot_refs<<<n, 256, 0, stream>>>(k, v, keys, (const __half *) dst->src[4]->data + first * stride, stride,
            is ? (const int32_t *) dst->src[5]->data + first * is : nullptr, is, (__half *) pool, capacity, n_kv, topk,
            refs.get(), refs.get() + tile * topk, lengths.get());
        for (int r = 0; r < n; r += rows) {
            const int count = std::min(rows, n - r);
            const int offset = (first + r) * 16 * 256;
            nemo_basinkv_mqa_sub_zc_splitk_kernel<splits><<<dim3(splits, count), 256, 0, stream>>>(
                (const float *) dst->src[0]->data + offset, pool, refs.get() + r * topk, refs.get() + (tile + r) * topk,
                m, l, acc, topk, 0.0625f, lengths.get() + r);
            nemo_basinkv_mqa_zc_reduce_kernel<splits><<<dim3(16, count), 256, 0, stream>>>(
                m, l, acc, (float *) dst->data + offset);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

static void nemo_basinkv_mqa_sub_zc_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int32_t * p = dst->op_params + GGML_INTERNAL_OP_PARAMS;
    uint64_t fn_u = 0, ctx_u = 0;
    memcpy(&fn_u,  p + 0, sizeof(uint64_t));
    memcpy(&ctx_u, p + 2, sizeof(uint64_t));
    auto cb = reinterpret_cast<nemo_basinkv_sub_zc_cb_t>(fn_u);
    void * bkv = reinterpret_cast<void *>(ctx_u);
    const int32_t il   = p[4];
    const int32_t n_kv = p[5];
    const int32_t topk = p[6];
    GGML_ASSERT(dst->src[4]->ne[0] == n_kv);

    constexpr int SPLIT_K = 16;
    static uint32_t * d_k_refs = nullptr;
    static uint32_t * d_v_refs = nullptr;
    static int32_t    d_refs_cap = 0;
    static float *    d_part_m = nullptr;
    static float *    d_part_l = nullptr;
    static float *    d_part_acc = nullptr;
    static float *    h_kv_cur = nullptr;
    static int64_t *  h_k_idx_pin = nullptr;
    static uint16_t * h_mask_pin = nullptr;
    static uint16_t * d_sel_mask = nullptr;
    static int32_t    h_mask_cap = 0;
    static int32_t *  h_idxs_pin = nullptr;
    static int32_t    h_idxs_cap = 0;
    static cudaEvent_t done_ev = nullptr;

    if (topk > d_refs_cap) {
        if (d_k_refs) { cudaFree(d_k_refs); d_k_refs = nullptr; d_v_refs = nullptr; }
        if (d_sel_mask) { cudaFree(d_sel_mask); d_sel_mask = nullptr; }
        CUDA_CHECK(cudaMalloc(&d_k_refs, size_t(topk) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_v_refs, size_t(topk) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_sel_mask, size_t(topk) * sizeof(uint16_t)));
        d_refs_cap = topk;
    }
    if (topk > h_idxs_cap) {
        if (h_idxs_pin) { cudaFreeHost(h_idxs_pin); h_idxs_pin = nullptr; }
        CUDA_CHECK(cudaHostAlloc(&h_idxs_pin, size_t(topk) * sizeof(int32_t), cudaHostAllocDefault));
        h_idxs_cap = topk;
    }
    if (topk > h_mask_cap) {
        if (h_mask_pin) { cudaFreeHost(h_mask_pin); h_mask_pin = nullptr; }
        CUDA_CHECK(cudaHostAlloc(&h_mask_pin, size_t(topk) * sizeof(uint16_t), cudaHostAllocDefault));
        h_mask_cap = topk;
    }
    if (!h_k_idx_pin) {
        CUDA_CHECK(cudaHostAlloc(&h_k_idx_pin, sizeof(int64_t), cudaHostAllocDefault));
    }
    if (!h_kv_cur) {
        CUDA_CHECK(cudaHostAlloc(&h_kv_cur, 512 * sizeof(float), cudaHostAllocDefault));
    }
    if (!d_part_m) {
        CUDA_CHECK(cudaMalloc(&d_part_m, SPLIT_K * 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_part_l, SPLIT_K * 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_part_acc, SPLIT_K * 16 * 256 * sizeof(float)));
    }
    if (!done_ev) {
        CUDA_CHECK(cudaEventCreateWithFlags(&done_ev, cudaEventDisableTiming));
    }

    cudaStream_t stream = ctx.stream();
    float * h_k_cur = h_kv_cur;
    float * h_v_cur = h_kv_cur + 256;
    CUDA_CHECK(cudaMemcpyAsync(h_k_cur, dst->src[1]->data, 256 * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_v_cur, dst->src[2]->data, 256 * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_k_idx_pin, dst->src[3]->data, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    const int32_t * h_idxs = nullptr;
    int32_t n_idx = 0;
    int32_t mask_indexed = 0;
    if (dst->src[5] && n_kv > topk) {
        n_idx = std::min<int32_t>(topk, int32_t(dst->src[5]->ne[0]));
        CUDA_CHECK(cudaMemcpyAsync(h_idxs_pin, dst->src[5]->data, size_t(n_idx) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        nemo_basinkv_gather_sel_mask_kernel<<<1, 256, 0, stream>>>(
            (const uint16_t *) dst->src[4]->data, (const int32_t *) dst->src[5]->data, d_sel_mask, n_idx, n_kv);
        CUDA_CHECK(cudaMemcpyAsync(h_mask_pin, d_sel_mask, size_t(n_idx) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        h_idxs = h_idxs_pin;
        mask_indexed = 1;
    } else {
        const int32_t m_cnt = std::min<int32_t>(n_kv, topk);
        CUDA_CHECK(cudaMemcpyAsync(h_mask_pin, dst->src[4]->data, size_t(m_cnt) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    GGML_ASSERT(h_k_idx_pin[0] >= 0 && h_k_idx_pin[0] <= INT32_MAX);
    const int32_t live_slot = int32_t(h_k_idx_pin[0]);
    const uint32_t * pk = nullptr, * pv = nullptr;
    uint64_t pool_dev_u = 0;
    void * ev_slot = nullptr;
    const int32_t n_rows = cb(bkv, il, live_slot, n_kv, h_k_cur, h_v_cur, h_idxs, n_idx, h_mask_pin, mask_indexed, &pk, &pv, &pool_dev_u, &ev_slot);
    GGML_ASSERT(n_rows >= 0);
    if (n_rows == 0) {
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, 16 * 256 * sizeof(float), stream));
        return;
    }
    GGML_ASSERT(pk && pv && pool_dev_u != 0);

    const size_t ref_bytes = size_t(n_rows) * sizeof(uint32_t);
    CUDA_CHECK(cudaMemcpyAsync(d_k_refs, pk, ref_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_v_refs, pv, ref_bytes, cudaMemcpyHostToDevice, stream));
    nemo_basinkv_mqa_sub_zc_splitk_kernel<SPLIT_K><<<SPLIT_K, 256, 0, stream>>>(
        (const float *) dst->src[0]->data,
        reinterpret_cast<const uint8_t *>(pool_dev_u),
        d_k_refs, d_v_refs, d_part_m, d_part_l, d_part_acc, n_rows, 0.0625f);
    nemo_basinkv_mqa_zc_reduce_kernel<SPLIT_K><<<16, 256, 0, stream>>>(
        d_part_m, d_part_l, d_part_acc, (float *) dst->data);
    // Record completion event so CPU unpins referenced sub-pages only after GPU kernel finishes.
    CUDA_CHECK(cudaEventRecord(done_ev, stream));
    if (ev_slot) {
        *static_cast<void **>(ev_slot) = static_cast<void *>(done_ev);
    }
}

using nemo_basinkv_sub_zc_mt_cb_t = int32_t (*)(
        void * self_void, int32_t il, int32_t n_tok, const int32_t * slots_in, int32_t n_kv,
        const float * k_cur_f32, const float * v_cur_f32,
        const int32_t * idxs, int32_t n_idxs, const uint16_t * mask_f16, int32_t mask_indexed,
        int32_t * out_n_rows, const uint32_t ** out_k_refs, const uint32_t ** out_v_refs,
        uint64_t * out_pool_dev_base, void ** out_ev_slot);

struct nemo_basinkv_sub_zc_mt_cbs {
    nemo_basinkv_sub_zc_mt_cb_t mt;
    nemo_basinkv_sub_zc_cb_t    single;
};

static void nemo_basinkv_mqa_sub_zc_mt_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int32_t * p = dst->op_params + GGML_INTERNAL_OP_PARAMS;
    uint64_t cbs_u = 0, ctx_u = 0;
    memcpy(&cbs_u, p + 0, sizeof(uint64_t));
    memcpy(&ctx_u, p + 2, sizeof(uint64_t));
    const auto * cbs = reinterpret_cast<const nemo_basinkv_sub_zc_mt_cbs *>(cbs_u);
    void * bkv = reinterpret_cast<void *>(ctx_u);
    const int32_t il    = p[4];
    const int32_t n_kv  = p[5];
    const int32_t topk  = p[6];
    const int32_t B     = p[7];
    GGML_ASSERT(cbs && cbs->mt && cbs->single && B >= 1 && B <= nemo_bkv_mt_max());
    const int tile = nemo_physical_tile();
    if (B > tile) {
        for (int offset = 0; offset < B; offset += tile) {
            const int count = std::min(tile, B - offset);
            ggml_tensor part = *dst;
            part.data = (char *) dst->data + offset * dst->nb[2];
            part.ne[2] = count;
            part.op_params[GGML_INTERNAL_OP_PARAMS + 7] = count;
            ggml_tensor args[6];
            for (int i = 0; i < 6 && dst->src[i]; ++i) {
                const int dim = i < 3 ? 2 : i == 3 ? 0 : 1;
                args[i] = *dst->src[i];
                args[i].data = (char *) args[i].data + offset * args[i].nb[dim];
                args[i].ne[dim] = count;
                part.src[i] = &args[i];
            }
            nemo_basinkv_mqa_sub_zc_mt_forward(ctx, &part);
        }
        return;
    }
    GGML_ASSERT(dst->src[4]->ne[0] == n_kv && dst->src[4]->ne[1] == B);

    constexpr int SPLIT_K = 16;
    static uint32_t * d_k_refs = nullptr;
    static uint32_t * d_v_refs = nullptr;
    static uint16_t * d_sel_mask = nullptr;
    static int32_t    d_cap = 0;
    static float *    d_part_m = nullptr;
    static float *    d_part_l = nullptr;
    static float *    d_part_acc = nullptr;
    static float *    h_kv_cur = nullptr;
    static int64_t *  h_k_idx_pin = nullptr;
    static int32_t    h_b_cap = 0;
    static int32_t *  h_idxs_pin = nullptr;
    static uint16_t * h_mask_pin = nullptr;
    static int32_t    h_cap = 0;
    static std::vector<int32_t> slots_i32;
    static std::vector<int32_t> n_rows;
    static cudaEvent_t done_ev = nullptr;

    const int32_t need_cap = B * topk;
    if (need_cap > d_cap) {
        if (d_k_refs) { cudaFree(d_k_refs); cudaFree(d_v_refs); cudaFree(d_sel_mask); }
        CUDA_CHECK(cudaMalloc(&d_k_refs, size_t(need_cap) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_v_refs, size_t(need_cap) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_sel_mask, size_t(need_cap) * sizeof(uint16_t)));
        d_cap = need_cap;
    }
    if (need_cap > h_cap) {
        if (h_idxs_pin) { cudaFreeHost(h_idxs_pin); cudaFreeHost(h_mask_pin); }
        CUDA_CHECK(cudaHostAlloc(&h_idxs_pin, size_t(need_cap) * sizeof(int32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_mask_pin, size_t(need_cap) * sizeof(uint16_t), cudaHostAllocDefault));
        h_cap = need_cap;
    }
    if (B > h_b_cap) {
        if (h_kv_cur) { cudaFreeHost(h_kv_cur); cudaFreeHost(h_k_idx_pin); }
        const int32_t new_b_cap = std::max(B, 16);
        CUDA_CHECK(cudaHostAlloc(&h_kv_cur, size_t(new_b_cap) * 512 * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_k_idx_pin, size_t(new_b_cap) * sizeof(int64_t), cudaHostAllocDefault));
        h_b_cap = new_b_cap;
    }
    if (!d_part_m) {
        CUDA_CHECK(cudaMalloc(&d_part_m, SPLIT_K * 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_part_l, SPLIT_K * 16 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_part_acc, SPLIT_K * 16 * 256 * sizeof(float)));
    }
    if (!done_ev) {
        CUDA_CHECK(cudaEventCreateWithFlags(&done_ev, cudaEventDisableTiming));
    }

    cudaStream_t stream = ctx.stream();
    float * h_k_cur = h_kv_cur;
    float * h_v_cur = h_kv_cur + size_t(B) * 256;
    CUDA_CHECK(cudaMemcpyAsync(h_k_cur, dst->src[1]->data, size_t(B) * 256 * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_v_cur, dst->src[2]->data, size_t(B) * 256 * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_k_idx_pin, dst->src[3]->data, size_t(B) * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));

    const bool has_idx = (dst->src[5] && n_kv > topk);
    const int32_t n_idx = has_idx ? std::min<int32_t>(topk, int32_t(dst->src[5]->ne[0])) : 0;
    const size_t mask_stride = dst->src[4]->nb[1] / sizeof(uint16_t);
    const size_t idx_stride = has_idx ? (dst->src[5]->nb[1] / sizeof(int32_t)) : 0;
    int32_t mask_indexed = 0;
    if (has_idx) {
        for (int32_t t = 0; t < B; ++t) {
            const int32_t * id_t = (const int32_t *) dst->src[5]->data + size_t(t) * idx_stride;
            CUDA_CHECK(cudaMemcpyAsync(h_idxs_pin + size_t(t) * n_idx, id_t, size_t(n_idx) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            nemo_basinkv_gather_sel_mask_kernel<<<1, 256, 0, stream>>>(
                (const uint16_t *) dst->src[4]->data + size_t(t) * mask_stride, id_t,
                d_sel_mask + size_t(t) * n_idx, n_idx, n_kv);
            CUDA_CHECK(cudaMemcpyAsync(h_mask_pin + size_t(t) * n_idx, d_sel_mask + size_t(t) * n_idx, size_t(n_idx) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        }
        mask_indexed = 1;
    } else {
        const int32_t m_cnt = std::min<int32_t>(n_kv, topk);
        for (int32_t t = 0; t < B; ++t) {
            CUDA_CHECK(cudaMemcpyAsync(h_mask_pin + size_t(t) * m_cnt,
                (const uint16_t *) dst->src[4]->data + size_t(t) * mask_stride,
                size_t(m_cnt) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    slots_i32.resize(B);
    for (int32_t t = 0; t < B; ++t) {
        GGML_ASSERT(h_k_idx_pin[t] >= 0 && h_k_idx_pin[t] <= INT32_MAX);
        slots_i32[t] = int32_t(h_k_idx_pin[t]);
    }
    n_rows.assign(B, 0);
    const uint32_t * pk = nullptr, * pv = nullptr;
    uint64_t pool_dev_u = 0;
    void * ev_slot = nullptr;
    const int32_t rc = cbs->mt(bkv, il, B, slots_i32.data(), n_kv, h_k_cur, h_v_cur,
            has_idx ? h_idxs_pin : nullptr, n_idx, h_mask_pin, mask_indexed,
            n_rows.data(), &pk, &pv, &pool_dev_u, &ev_slot);
    if (rc == -2) {
        // Pool smaller than full union: run tokens sequentially (each waits on prior done_ev).
        for (int32_t t = 0; t < B; ++t) {
            const uint32_t * pk1 = nullptr, * pv1 = nullptr;
            uint64_t pdev1 = 0;
            void * ev1 = nullptr;
            const int32_t m_step = has_idx ? n_idx : std::min<int32_t>(n_kv, topk);
            const int32_t nr = cbs->single(bkv, il, slots_i32[t], n_kv,
                    h_k_cur + size_t(t) * 256, h_v_cur + size_t(t) * 256,
                    has_idx ? (h_idxs_pin + size_t(t) * n_idx) : nullptr, n_idx,
                    h_mask_pin + size_t(t) * m_step, mask_indexed, &pk1, &pv1, &pdev1, &ev1);
            GGML_ASSERT(nr >= 0);
            float * dst_t = (float *) dst->data + size_t(t) * 16 * 256;
            if (nr == 0) {
                CUDA_CHECK(cudaMemsetAsync(dst_t, 0, 16 * 256 * sizeof(float), stream));
            } else {
                const size_t rb = size_t(nr) * sizeof(uint32_t);
                CUDA_CHECK(cudaMemcpyAsync(d_k_refs, pk1, rb, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_v_refs, pv1, rb, cudaMemcpyHostToDevice, stream));
                nemo_basinkv_mqa_sub_zc_splitk_kernel<SPLIT_K><<<SPLIT_K, 256, 0, stream>>>(
                    (const float *) dst->src[0]->data + size_t(t) * 16 * 256,
                    reinterpret_cast<const uint8_t *>(pdev1),
                    d_k_refs, d_v_refs, d_part_m, d_part_l, d_part_acc, nr, 0.0625f);
                nemo_basinkv_mqa_zc_reduce_kernel<SPLIT_K><<<16, 256, 0, stream>>>(
                    d_part_m, d_part_l, d_part_acc, dst_t);
                CUDA_CHECK(cudaEventRecord(done_ev, stream));
                if (ev1) *static_cast<void **>(ev1) = static_cast<void *>(done_ev);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }
        return;
    }
    GGML_ASSERT(rc == 0 && pk && pv && pool_dev_u != 0);

    bool any_rows = false;
    for (int32_t t = 0; t < B; ++t) {
        if (n_rows[t] > 0) {
            any_rows = true;
            const size_t off = size_t(t) * size_t(topk);
            const size_t rb = size_t(n_rows[t]) * sizeof(uint32_t);
            CUDA_CHECK(cudaMemcpyAsync(d_k_refs + off, pk + off, rb, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_v_refs + off, pv + off, rb, cudaMemcpyHostToDevice, stream));
        }
    }
    for (int32_t t = 0; t < B; ++t) {
        float * dst_t = (float *) dst->data + size_t(t) * 16 * 256;
        if (n_rows[t] <= 0) {
            CUDA_CHECK(cudaMemsetAsync(dst_t, 0, 16 * 256 * sizeof(float), stream));
            continue;
        }
        const size_t off = size_t(t) * size_t(topk);
        nemo_basinkv_mqa_sub_zc_splitk_kernel<SPLIT_K><<<SPLIT_K, 256, 0, stream>>>(
            (const float *) dst->src[0]->data + size_t(t) * 16 * 256,
            reinterpret_cast<const uint8_t *>(pool_dev_u),
            d_k_refs + off, d_v_refs + off, d_part_m, d_part_l, d_part_acc, n_rows[t], 0.0625f);
        nemo_basinkv_mqa_zc_reduce_kernel<SPLIT_K><<<16, 256, 0, stream>>>(
            d_part_m, d_part_l, d_part_acc, dst_t);
    }
    if (any_rows) {
        CUDA_CHECK(cudaEventRecord(done_ev, stream));
        if (ev_slot) *static_cast<void **>(ev_slot) = static_cast<void *>(done_ev);
    }
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

extern void nemo_bf16win_unpack_to_bf16(
        cudaStream_t stream,
        const void * raw, const void * codes, const void * offsets, const void * escapes,
        uint32_t base, int64_t rows, int64_t cols, int64_t padded, int32_t row_base_off, int32_t flags,
        uint16_t * dst, int64_t first_row, int64_t row_count);

void nemo_bf16win_unpack_to_bf16(
        cudaStream_t stream,
        const void * raw, const void * codes, const void * offsets, const void * escapes,
        uint32_t base, int64_t rows, int64_t cols, int64_t padded, int32_t row_base_off, int32_t flags,
        uint16_t * dst, int64_t first_row, int64_t row_count) {
    if (!raw || !codes || !offsets || !escapes || !dst || row_count <= 0) return;
    const uint8_t * raw_p   = (const uint8_t *) raw;
    const uint8_t * codes_p = (const uint8_t *) codes;
    const uint32_t * offs_p = (const uint32_t *) offsets;
    const uint8_t * escs_p  = (const uint8_t *) escapes;
    const bool is_c42    = (flags & 2) != 0;
    const bool is_rowoff = (flags & 4) != 0;
    const int threads = 128;
    const int64_t total_pairs = rows * (cols / 512);
    if (is_c42 && padded == cols && cols == 768) {
        const uint32_t * c4a = (const uint32_t *) codes_p;
        const uint32_t * c4b = (const uint32_t *) (codes_p + (size_t) rows * 32 * sizeof(uint32_t));
        const uint8_t  * c1c = codes_p + (size_t) rows * 32 * 2 * sizeof(uint32_t);
        nemo_window_unpack_c42_768<<<(int) ((row_count + 3) / 4), threads, 0, stream>>>(
            (const uint2 *) raw_p, c4a, c4b, c1c, offs_p, escs_p, base, row_base_off, is_rowoff,
            dst, (int) first_row, (int) row_count);
    } else if (is_c42 && padded == cols && cols % 512 == 0) {
        const uint32_t * c4 = (const uint32_t *) codes_p;
        const uint16_t * c2 = (const uint16_t *) (codes_p + total_pairs * 32 * sizeof(uint32_t));
        if (is_rowoff) {
            nemo_window_unpack_c42_rowoff<<<(int) ((row_count + 3) / 4), threads, 0, stream>>>(
                (const uint4 *) raw_p, c4, c2, offs_p, escs_p, base, row_base_off, dst,
                (int) first_row, (int) row_count, (int) cols);
        } else {
            const int pair_count = (int) (row_count * (cols / 512));
            nemo_window_unpack_c42<<<(pair_count + 3) / 4, threads, 0, stream>>>(
                (const uint4 *) raw_p, c4, c2, (const uint2 *) offs_p, escs_p, base, row_base_off, dst,
                (int) (first_row * (cols / 512)), pair_count, (int) cols);
        }
    } else {
        const int count = (int) (row_count * (padded / 256));
        nemo_window_unpack<<<(count + 3) / 4, threads, 0, stream>>>(
            raw_p, codes_p, offs_p, escs_p, base, dst, (int) (first_row * (padded / 256)), count, (int) padded, (int) cols);
    }
}

extern bool nemo_idx_inf_topk_supported(const ggml_tensor * op);
extern void nemo_idx_inf_topk_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy", ggml_cuda_internal_saxpy_supported, ggml_cuda_internal_saxpy },
    { "nemo_i8_mm", nemo_i8_supported, nemo_i8_mm },
    { "nemo_basinkv_mqa", nemo_basinkv_mqa_supported, nemo_basinkv_mqa_forward },
    { "nemo_basinkv_mqa_sub_zc", nemo_basinkv_mqa_supported, nemo_basinkv_mqa_sub_zc_forward },
    { "nemo_basinkv_mqa_hot", nemo_basinkv_mqa_mt_supported, nemo_basinkv_mqa_hot_forward },
    { "nemo_basinkv_mqa_sub_zc_mt", nemo_basinkv_mqa_mt_supported, nemo_basinkv_mqa_sub_zc_mt_forward },
    { "nemo_basinkv_mqa_zc", nemo_basinkv_mqa_mt_supported, nemo_basinkv_mqa_zc_forward },
    { "nemo_idx_inf_topk", nemo_idx_inf_topk_supported, nemo_idx_inf_topk_forward },
    { "nemo_bf16win_native", nemo_bf16win_mm_supported, nemo_bf16win_mm },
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
