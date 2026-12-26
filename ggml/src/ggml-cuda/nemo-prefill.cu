#include "common.cuh"
#include "ggml-backend-impl.h"
#include "../../../src/llama-nemo-prefill.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
__attribute__((target("avx2")))
static void np_bf16_gemv_rows_avx2(const uint16_t * w_bf16, const float * hc, float * out_row, int D, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        const uint16_t * wr = w_bf16 + size_t(r) * D;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int c = 0;
        for (; c + 15 < D; c += 16) {
            __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wr + c));
            __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wr + c + 8));
            __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b0), 16));
            __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b1), 16));
            __m256 x0 = _mm256_loadu_ps(hc + c);
            __m256 x1 = _mm256_loadu_ps(hc + c + 8);
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(w0, x0));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(w1, x1));
        }
        __m256 acc = _mm256_add_ps(acc0, acc1);
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        s4 = _mm_hadd_ps(s4, s4);
        s4 = _mm_hadd_ps(s4, s4);
        float sum = _mm_cvtss_f32(s4);
        for (; c < D; ++c) {
            uint32_t u = uint32_t(wr[c]) << 16;
            float f; std::memcpy(&f, &u, 4);
            sum += f * hc[c];
        }
        out_row[r] = sum;
    }
}
#endif

#define NP_CUDA(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "nemo-prefill CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return -1; \
    } \
} while (0)

#define NP_CUBLAS(x) do { \
    cublasStatus_t _e = (x); \
    if (_e != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "nemo-prefill cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)_e); \
        return -1; \
    } \
} while (0)

namespace {

static constexpr int NP_LAT       = 768;
static constexpr int NP_FEXP      = 4096;
static constexpr int NP_SSM_H     = 24;
static constexpr int NP_SSM_D     = 128;
static constexpr int NP_SSM_V     = 64;
static constexpr int NP_SSM_R     = 3;
static constexpr int NP_SSM_CH    = NP_SSM_H * (NP_SSM_D + NP_SSM_R * (NP_SSM_D + NP_SSM_V)); // 16896
static constexpr int NP_HEAD      = 16;
static constexpr int NP_HEAD_DIM  = 256;
static constexpr int NP_IDX_H     = 4;
static constexpr int NP_IDX_D     = 128;
static constexpr int NP_IDX_TOPK  = 2048;
static constexpr size_t NP_PROJ_BYTES = size_t(NP_LAT) * NP_FEXP / 32 * 17; // 1,671,168 B
static constexpr size_t NP_EXP_PAIR_BYTES = NP_PROJ_BYTES * 2;              // 3,342,336 B

static double np_now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

__constant__ float c_np_mxfp4[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Bit-exact MXFP4 -> BF16 (verified NemoChonk e8m0 in [62, 125]).
__global__ void np_dequant_mxfp4_bf16(const uint8_t * __restrict__ src, __nv_bfloat16 * __restrict__ dst, int64_t n_blocks) {
    int64_t b = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const uint8_t * p = src + b * 17;
    const uint8_t e = p[0];
    const float s = (e == 0) ? 5.877471754e-39f : __uint_as_float(uint32_t(e) << 23);
    __nv_bfloat162 o_lo[8], o_hi[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t b0 = p[1 + 2 * i];
        const uint8_t b1 = p[2 + 2 * i];
        o_lo[i] = __floats2bfloat162_rn(c_np_mxfp4[b0 & 0xf] * s, c_np_mxfp4[b1 & 0xf] * s);
        o_hi[i] = __floats2bfloat162_rn(c_np_mxfp4[b0 >> 4]  * s, c_np_mxfp4[b1 >> 4]  * s);
    }
    uint4 * out = reinterpret_cast<uint4 *>(dst + b * 32);
    out[0] = *reinterpret_cast<uint4 *>(&o_lo[0]);
    out[1] = *reinterpret_cast<uint4 *>(&o_lo[4]);
    out[2] = *reinterpret_cast<uint4 *>(&o_hi[0]);
    out[3] = *reinterpret_cast<uint4 *>(&o_hi[4]);
}

__global__ void np_f32_to_bf16(const float * __restrict__ src, __nv_bfloat16 * __restrict__ dst, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

// Expand [C, D] BF16 token embeddings to [C, 3, D] F32 streams on GPU (6x less CPU RAM/PCIe).
__global__ void np_unpack_embd_bf16_to_streams3(const __nv_bfloat16 * __restrict__ src, float * __restrict__ dst, int C, int D) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(C) * D;
    if (idx >= total) return;
    const int t = int(idx / D);
    const int c = int(idx - int64_t(t) * D);
    const float v = __bfloat162float(src[idx]);
    float * base = dst + int64_t(t) * 3 * D + c;
    base[0]     = v;
    base[D]     = v;
    base[2 * D] = v;
}

__global__ void np_bf16_to_f32(const __nv_bfloat16 * __restrict__ src, float * __restrict__ dst, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

// Hyper-connection read + RMSNorm (float4 vectorized, D=3072 is multiple of 4):
__global__ void np_hc_read_rmsnorm(
        const float * __restrict__ streams,
        const float * __restrict__ w_read,
        const float * __restrict__ norm,
        float * __restrict__ out,
        int D, float eps) {
    const int t = blockIdx.x;
    const int D4 = D >> 2;
    const float w0 = w_read[0], w1 = w_read[1], w2 = w_read[2];
    const float4 * s0 = reinterpret_cast<const float4 *>(streams + int64_t(t) * 3 * D);
    const float4 * s1 = s0 + D4;
    const float4 * s2 = s1 + D4;
    float4 * o4 = reinterpret_cast<float4 *>(out + int64_t(t) * D);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        const float4 a = s0[i], b = s1[i], c = s2[i];
        const float4 v = make_float4(
            w0 * a.x + w1 * b.x + w2 * c.x,
            w0 * a.y + w1 * b.y + w2 * c.y,
            w0 * a.z + w1 * b.z + w2 * c.z,
            w0 * a.w + w1 * b.w + w2 * c.w);
        o4[i] = v;
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    __shared__ float sdata[8];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    if ((threadIdx.x & 31) == 0) sdata[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sdata[i];
        sdata[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float inv = sdata[0];
    const float4 * n4 = reinterpret_cast<const float4 *>(norm);
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        const float4 v = o4[i], nw = n4[i];
        o4[i] = make_float4(v.x * inv * nw.x, v.y * inv * nw.y, v.z * inv * nw.z, v.w * inv * nw.w);
    }
}

// Hyper-connection write (float4 vectorized, D=3072 is multiple of 4):
__global__ void np_hc_write(
        float * __restrict__ streams,
        const float * __restrict__ mix,
        const float * __restrict__ w_write,
        const float * __restrict__ u,
        int T, int D) {
    const int D4 = D >> 2;
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(T) * D4;
    if (idx >= total) return;
    int t = int(idx / D4);
    int c4 = int(idx - int64_t(t) * D4);
    float4 * b4 = reinterpret_cast<float4 *>(streams + int64_t(t) * 3 * D) + c4;
    float4 s0 = b4[0];
    float4 s1 = b4[D4];
    float4 s2 = b4[2 * D4];
    float4 uv = reinterpret_cast<const float4 *>(u)[idx];
    const float m0 = mix[0], m1 = mix[1], m2 = mix[2], ww0 = w_write[0];
    const float m3 = mix[3], m4 = mix[4], m5 = mix[5], ww1 = w_write[1];
    const float m6 = mix[6], m7 = mix[7], m8 = mix[8], ww2 = w_write[2];
    b4[0]      = make_float4(m0*s0.x + m1*s1.x + m2*s2.x + ww0*uv.x, m0*s0.y + m1*s1.y + m2*s2.y + ww0*uv.y, m0*s0.z + m1*s1.z + m2*s2.z + ww0*uv.z, m0*s0.w + m1*s1.w + m2*s2.w + ww0*uv.w);
    b4[D4]     = make_float4(m3*s0.x + m4*s1.x + m5*s2.x + ww1*uv.x, m3*s0.y + m4*s1.y + m5*s2.y + ww1*uv.y, m3*s0.z + m4*s1.z + m5*s2.z + ww1*uv.z, m3*s0.w + m4*s1.w + m5*s2.w + ww1*uv.w);
    b4[2 * D4] = make_float4(m6*s0.x + m7*s1.x + m8*s2.x + ww2*uv.x, m6*s0.y + m7*s1.y + m8*s2.y + ww2*uv.y, m6*s0.z + m7*s1.z + m8*s2.z + ww2*uv.z, m6*s0.w + m7*s1.w + m8*s2.w + ww2*uv.w);
}

__global__ void np_rmsnorm_inplace(float * __restrict__ x, const float * __restrict__ w, int D, float eps) {
    const int row = blockIdx.x;
    float * xr = x + int64_t(row) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    __shared__ float sdata[8];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    if ((threadIdx.x & 31) == 0) sdata[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sdata[i];
        sdata[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float inv = sdata[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) xr[i] = xr[i] * inv * w[i];
}

__global__ void np_layernorm_inplace(float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ b, int D, float eps) {
    const int row = blockIdx.x;
    float * xr = x + int64_t(row) * D;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sum += xr[i];
    __shared__ float sm[8], sv[8];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sm[i];
        sm[0] = tot / float(D);
    }
    __syncthreads();
    const float mean = sm[0];
    float vsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) vsum += __shfl_xor_sync(0xffffffff, vsum, off);
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = vsum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sv[i];
        sv[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float inv = sv[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        xr[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
}

__global__ void np_layernorm(const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ b, float * __restrict__ y, int D, float eps) {
    const int row = blockIdx.x;
    const float * xr = x + int64_t(row) * D;
    float * yr = y + int64_t(row) * D;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sum += xr[i];
    __shared__ float sm[8], sv[8];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sm[i];
        sm[0] = tot / float(D);
    }
    __syncthreads();
    const float mean = sm[0];
    float vsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) vsum += __shfl_xor_sync(0xffffffff, vsum, off);
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = vsum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sv[i];
        sv[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    const float inv = sv[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
}

__global__ void np_relu_sqr_clamp_bf16(const float * __restrict__ src, __nv_bfloat16 * __restrict__ dst, int64_t n, float clamp_hi) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = fminf(fmaxf(src[i], 0.0f), clamp_hi);
    dst[i] = __float2bfloat16(v * v);
}

__global__ void np_relu_sqr_clamp_inplace_bf16(__nv_bfloat16 * __restrict__ x, int64_t n, float clamp_hi) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = fminf(fmaxf(__bfloat162float(x[i]), 0.0f), clamp_hi);
    x[i] = __float2bfloat16(v * v);
}

__global__ void np_relu_sqr_clamp_f32(float * __restrict__ x, int64_t n, float clamp_hi) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = fminf(fmaxf(x[i], 0.0f), clamp_hi);
    x[i] = v * v;
}

__global__ void np_add_f32(float * __restrict__ a, const float * __restrict__ b, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

// Router: warp-parallel exact sigmoid(logits) + bias, top-10 by biased score.
__global__ void np_router_topk10(
        const float * __restrict__ logits,
        const float * __restrict__ bias,
        int32_t * __restrict__ out_ids,
        float * __restrict__ out_w,
        int T, int E, int K, int norm_w, float w_scale) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const float * lr = logits + int64_t(t) * E;
    // 1 warp (32 lanes) handles 512/32 = 16 experts per lane in registers!
    const int lane = threadIdx.x;
    float p_reg[16];
    float s_reg[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = i * 32 + lane;
        const float p = (e < E) ? (1.0f / (1.0f + expf(-lr[e]))) : -1e30f;
        p_reg[i] = p;
        s_reg[i] = (e < E) ? (p + (bias ? bias[e] : 0.0f)) : -1e30f;
    }
    int32_t ids[10];
    float ws[10];
    float wsum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float best_v = -1e30f;
        int best_e = 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (s_reg[i] > best_v) {
                best_v = s_reg[i];
                best_e = i * 32 + lane;
            }
        }
        // Deterministic tie-breaking by lowest expert id
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, best_v, off);
            int   oe = __shfl_xor_sync(0xffffffff, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        const int win_lane = best_e & 31;
        const int win_i = best_e >> 5;
        float wp = 0.0f;
        if (lane == win_lane) {
            wp = p_reg[win_i];
            s_reg[win_i] = -1e30f;
        }
        wp = __shfl_sync(0xffffffff, wp, win_lane);
        ids[k] = best_e;
        ws[k] = wp;
        wsum += wp;
    }
    if (lane == 0) {
        float inv = norm_w ? (1.0f / fmaxf(wsum, 6.103515625e-5f)) : 1.0f;
        inv *= w_scale;
        int32_t * oi = out_ids + int64_t(t) * K;
        float * ow = out_w + int64_t(t) * K;
        for (int k = 0; k < K; ++k) {
            oi[k] = ids[k];
            ow[k] = ws[k] * inv;
        }
    }
}

__global__ void np_gather_bf16(
        const __nv_bfloat16 * __restrict__ src,
        const int32_t * __restrict__ idxs,
        __nv_bfloat16 * __restrict__ dst,
        int M, int D) {
    // 128-bit uint4 gather (D=768 is multiple of 8 bf16)
    const int D8 = D >> 3;
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(M) * D8;
    if (idx >= total) return;
    int r = int(idx / D8);
    int c = int(idx - int64_t(r) * D8);
    reinterpret_cast<uint4 *>(dst)[idx] = reinterpret_cast<const uint4 *>(src)[int64_t(idxs[r]) * D8 + c];
}

__global__ void np_scatter_add_f32(
        const float * __restrict__ y,
        const int32_t * __restrict__ idxs,
        const float * __restrict__ ws,
        float * __restrict__ dst,
        int M, int D) {
    // 128-bit float4 load + atomicAdd (D=768 is multiple of 4 floats)
    const int D4 = D >> 2;
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(M) * D4;
    if (idx >= total) return;
    int r = int(idx / D4);
    int c = int(idx - int64_t(r) * D4);
    const float w = ws[r];
    const float4 v = reinterpret_cast<const float4 *>(y)[idx];
    float * dp = dst + int64_t(idxs[r]) * D + (c << 2);
    atomicAdd(&dp[0], v.x * w);
    atomicAdd(&dp[1], v.y * w);
    atomicAdd(&dp[2], v.z * w);
    atomicAdd(&dp[3], v.w * w);
}

// Fused causal depthwise conv1d (k=4) + SiLU + L2-norm (for q and k only).
// Grid: 132 blocks x 128 threads:
//   [0, 24)   -> q (24 heads x 128, L2-norm)
//   [24, 96)  -> k (3 steps x 24 heads x 128, L2-norm)
//   [96, 132) -> v (4608 / 128 = 36 chunks, no L2-norm)
__global__ void np_ssm_conv1d_silu_l2norm(
        const float * __restrict__ q_in,
        const float * __restrict__ k_in,
        const float * __restrict__ v_in,
        const float * __restrict__ conv_w,
        float * __restrict__ r_state,
        float * __restrict__ out,
        int B) {
    constexpr int dq = NP_SSM_H * NP_SSM_D;          // 3072
    constexpr int dk = NP_SSM_H * NP_SSM_D * NP_SSM_R; // 9216
    constexpr int dv = NP_SSM_H * NP_SSM_V * NP_SSM_R; // 4608
    const int bid = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int ch = bid * 128 + tid;
    const bool do_l2 = (ch < dq + dk);

    const float * src = nullptr;
    int src_stride = 0, src_off = 0;
    if (ch < dq) { src = q_in; src_stride = dq; src_off = ch; }
    else if (ch < dq + dk) { src = k_in; src_stride = dk; src_off = ch - dq; }
    else { src = v_in; src_stride = dv; src_off = ch - dq - dk; }

    float * rs = r_state + ch * 3;
    float x0 = rs[0], x1 = rs[1], x2 = rs[2];
    const float w0 = conv_w[ch * 4 + 0];
    const float w1 = conv_w[ch * 4 + 1];
    const float w2 = conv_w[ch * 4 + 2];
    const float w3 = conv_w[ch * 4 + 3];

    __shared__ float s_sum[4];
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int t = 0; t < B; ++t) {
        const float x3 = src[int64_t(t) * src_stride + src_off];
        float y = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
        y = y / (1.0f + expf(-y));
        x0 = x1; x1 = x2; x2 = x3;

        if (do_l2) {
            float ss = y * y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
            if (lane == 0) s_sum[warp] = ss;
            __syncthreads();
            const float tot = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
            y *= rsqrtf(fmaxf(tot, 1e-12f));
            __syncthreads();
        }
        out[int64_t(t) * NP_SSM_CH + ch] = y;
    }
    rs[0] = x0; rs[1] = x1; rs[2] = x2;
}

// Exact 3-step Householder Gated Delta-Net, matching gated_delta_net_cuda layout & math.
// State layout: s_state[h][col][i] (transposed, matching llama.cpp).
// Grid: (NP_SSM_H, NP_SSM_V / 4 / blockDim.y), block: (32, 2).
template <int COLS_PER_WARP = 4>
__global__ void np_gdp_delta_net(
        const float * __restrict__ mixed,  // [B, 16896]
        const float * __restrict__ alpha,  // [B, 24]
        const float * __restrict__ beta_l, // [B, 72]
        const float * __restrict__ ssm_a,  // [24]
        const float * __restrict__ dt_b,   // [24]
        float * __restrict__ s_state,      // [24, 128, 128]
        float * __restrict__ out,          // [B, 1536]
        int B, float decay_min) {
    const int h = blockIdx.x;
    const int lane = threadIdx.x;
    const int col_in_warp = lane / 8;         // 0..3
    const int lane_in_col = lane & 7;         // 0..7
    const int col = (blockIdx.y * blockDim.y + threadIdx.y) * COLS_PER_WARP + col_in_warp;
    if (col >= NP_SSM_V) return;

    float * st = s_state + (h * NP_SSM_D + col) * NP_SSM_D;
    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) s_reg[r] = st[r * 8 + lane_in_col];

    const float a_h = ssm_a[h];
    const float db_h = dt_b[h];
    const float scale = 0.08838834764831843f; // 1/sqrt(128)

    for (int t = 0; t < B; ++t) {
        const float * m = mixed + int64_t(t) * NP_SSM_CH;
        float al = alpha[t * NP_SSM_H + h] + db_h;
        float sp = (al > 20.0f) ? al : log1pf(expf(al));
        float g0 = sp * a_h;
        if (decay_min < 0.0f) g0 = fminf(fmaxf(g0, decay_min), 0.0f);
        float g_exp0 = expf(g0);

        #pragma unroll
        for (int step = 0; step < 3; ++step) {
            const float * k = m + NP_SSM_H * NP_SSM_D + (step * NP_SSM_H + h) * NP_SSM_D;
            const float v_col = m[NP_SSM_H * NP_SSM_D * (1 + NP_SSM_R) + (step * NP_SSM_H + h) * NP_SSM_V + col];
            const float bl = beta_l[t * (NP_SSM_H * NP_SSM_R) + step * NP_SSM_H + h];
            const float beta_val = 1.0f / (1.0f + expf(-bl));
            const float g_val = (step == 0) ? g_exp0 : 1.0f;

            float k_reg[16];
            float kv = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                k_reg[r] = k[r * 8 + lane_in_col];
                kv += s_reg[r] * k_reg[r];
            }
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) kv += __shfl_xor_sync(0xffffffff, kv, off);
            const float delta = (v_col - g_val * kv) * beta_val;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                s_reg[r] = g_val * s_reg[r] + k_reg[r] * delta;
            }
        }
        const float * q = m + h * NP_SSM_D;
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) acc += s_reg[r] * q[r * 8 + lane_in_col];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
        if (lane_in_col == 0) {
            out[int64_t(t) * NP_SSM_H * NP_SSM_V + h * NP_SSM_V + col] = acc * scale;
        }
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r) st[r * 8 + lane_in_col] = s_reg[r];
}

// out = rms_norm_per_head(out * silu(wg_out)) * ssm_norm
__global__ void np_ssm_gate_rmsnorm(
        float * __restrict__ out,
        const float * __restrict__ wg_out,
        const float * __restrict__ ssm_norm,
        int B, float eps) {
    const int bid = blockIdx.x;
    const int t = bid / NP_SSM_H;
    const int h = bid - t * NP_SSM_H;
    float * o = out + int64_t(t) * NP_SSM_H * NP_SSM_V + h * NP_SSM_V;
    const float * g = wg_out + int64_t(t) * NP_SSM_H * NP_SSM_V + h * NP_SSM_V;
    const float * nw = ssm_norm + h * NP_SSM_V;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < NP_SSM_V; i += blockDim.x) {
        float gv = g[i];
        float v = o[i] * (gv / (1.0f + expf(-gv)));
        o[i] = v;
        ss += v * v;
    }
    __shared__ float sdata[2];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    if ((threadIdx.x & 31) == 0) sdata[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) sdata[0] = rsqrtf((sdata[0] + sdata[1]) / float(NP_SSM_V) + eps);
    __syncthreads();
    float inv = sdata[0];
    for (int i = threadIdx.x; i < NP_SSM_V; i += blockDim.x) o[i] = o[i] * inv * nw[i];
}

// Copy rows [p0..p0+B) into live KV cache (F16 or F32)
__global__ void np_write_cache_rows(const float * __restrict__ src, void * __restrict__ dst, int p0, int B, int D, int is_f32) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(B) * D;
    if (idx >= total) return;
    int64_t d_idx = int64_t(p0) * D + idx;
    if (is_f32) ((float *)dst)[d_idx] = src[idx];
    else        ((__half *)dst)[d_idx] = __float2half(src[idx]);
}

__device__ __forceinline__ void np_cp_async16(void * smem_ptr, const void * gmem_ptr, bool valid) {
#if __CUDA_ARCH__ >= 800
    unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    int src_size = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem), "l"(gmem_ptr), "r"(src_size));
#else
    if (valid) *reinterpret_cast<uint4 *>(smem_ptr) = *reinterpret_cast<const uint4 *>(gmem_ptr);
    else       *reinterpret_cast<uint4 *>(smem_ptr) = make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void np_cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void np_cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

// 16-head cooperative sparse MQA with double-buffered cp.async + deferred per-tile softmax rescale.
__global__ __launch_bounds__(256, 4) void np_mqa_sparse_topk_16h(
        const float * __restrict__ q,          // [Q_cnt, 16, 256]
        const void  * __restrict__ k_cache,
        const void  * __restrict__ v_cache,
        const int32_t * __restrict__ topk_idx, // [Q_cnt, topk] or nullptr if n_vis <= topk
        float * __restrict__ out,              // [Q_cnt, 16, 256]
        int q_pos0, int topk, int kv_is_f32, float scale) {
    const int qi = blockIdx.x;
    const int n_vis = q_pos0 + qi + 1;
    const int K = (n_vis < topk) ? n_vis : topk;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5; // 0..7; warp w owns heads h0=2*w, h1=2*w+1
    const int h0 = warp * 2;
    const int h1 = h0 + 1;
    const int32_t * idxs = (n_vis <= topk || !topk_idx) ? nullptr : (topk_idx + int64_t(qi) * topk);

    const float * qv0 = q + (int64_t(qi) * NP_HEAD + h0) * NP_HEAD_DIM;
    const float * qv1 = q + (int64_t(qi) * NP_HEAD + h1) * NP_HEAD_DIM;

    __half2 q0h[4], q1h[4];
    float acc0[8] = {0}, acc1[8] = {0};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane * 8 + i * 2;
        q0h[i] = __floats2half2_rn(qv0[d] * scale, qv0[d + 1] * scale);
        q1h[i] = __floats2half2_rn(qv1[d] * scale, qv1[d + 1] * scale);
    }

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    constexpr int TILE = 8;
    __shared__ __align__(16) __half s_k[2][TILE][NP_HEAD_DIM];
    __shared__ __align__(16) __half s_v[2][TILE][NP_HEAD_DIM];

    auto issue_tile = [&](int buf, int t0) {
        const int cnt = min(TILE, K - t0);
        if (cnt <= 0) return;
        const bool active = (warp < cnt);
        const int j = active ? (idxs ? __ldg(&idxs[t0 + warp]) : (t0 + warp)) : -1;
        const bool valid = active && (j >= 0 && j < n_vis);
        if (!kv_is_f32) {
            const int64_t row_off = valid ? (int64_t(j) * NP_HEAD_DIM) : 0;
            const uint4 * kp = reinterpret_cast<const uint4 *>((const __half *)k_cache + row_off) + lane;
            const uint4 * vp = reinterpret_cast<const uint4 *>((const __half *)v_cache + row_off) + lane;
            np_cp_async16(reinterpret_cast<uint4 *>(s_k[buf][warp]) + lane, kp, valid);
            np_cp_async16(reinterpret_cast<uint4 *>(s_v[buf][warp]) + lane, vp, valid);
            np_cp_async_commit();
        } else {
            if (valid) {
                const float * kp = (const float *)k_cache + int64_t(j) * NP_HEAD_DIM + lane * 8;
                const float * vp = (const float *)v_cache + int64_t(j) * NP_HEAD_DIM + lane * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_k[buf][warp][lane * 8 + i] = __float2half(kp[i]);
                    s_v[buf][warp][lane * 8 + i] = __float2half(vp[i]);
                }
            } else {
                reinterpret_cast<uint4 *>(s_k[buf][warp])[lane] = make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4 *>(s_v[buf][warp])[lane] = make_uint4(0, 0, 0, 0);
            }
        }
    };

    const int n_tiles = (K + TILE - 1) / TILE;
    if (n_tiles > 0) issue_tile(0, 0);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int buf = ti & 1;
        const int next_buf = buf ^ 1;
        const int t0 = ti * TILE;
        const int cnt = min(TILE, K - t0);

        if (ti + 1 < n_tiles && !kv_is_f32) {
            issue_tile(next_buf, (ti + 1) * TILE);
            np_cp_async_wait<1>();
        } else if (!kv_is_f32) {
            np_cp_async_wait<0>();
        }
        __syncthreads();

        // Phase 1: compute all cnt dot products and tile max (deferred rescaling!)
        float d0_arr[TILE], d1_arr[TILE];
        float mn0 = m0, mn1 = m1;
        #pragma unroll
        for (int r = 0; r < TILE; ++r) {
            if (r >= cnt) break;
            const uint4 k4 = reinterpret_cast<const uint4 *>(s_k[buf][r])[lane];
            const __half2 * kh2 = reinterpret_cast<const __half2 *>(&k4);
            float d0 = 0.0f, d1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 kf = __half22float2(kh2[i]);
                const float2 qf0 = __half22float2(q0h[i]);
                const float2 qf1 = __half22float2(q1h[i]);
                d0 = fmaf(qf0.x, kf.x, d0);
                d0 = fmaf(qf0.y, kf.y, d0);
                d1 = fmaf(qf1.x, kf.x, d1);
                d1 = fmaf(qf1.y, kf.y, d1);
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

        // Phase 2: rescale accumulators ONCE per tile
        const float eo0 = expf(m0 - mn0);
        const float eo1 = expf(m1 - mn1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] *= eo0;
            acc1[i] *= eo1;
        }
        l0 *= eo0; m0 = mn0;
        l1 *= eo1; m1 = mn1;

        // Phase 3: accumulate V with pure FMAs
        #pragma unroll
        for (int r = 0; r < TILE; ++r) {
            if (r >= cnt) break;
            const float en0 = expf(d0_arr[r] - m0);
            const float en1 = expf(d1_arr[r] - m1);
            l0 += en0;
            l1 += en1;
            const uint4 v4 = reinterpret_cast<const uint4 *>(s_v[buf][r])[lane];
            const __half2 * vh2 = reinterpret_cast<const __half2 *>(&v4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 vf = __half22float2(vh2[i]);
                acc0[2*i]   = fmaf(vf.x, en0, acc0[2*i]);
                acc0[2*i+1] = fmaf(vf.y, en0, acc0[2*i+1]);
                acc1[2*i]   = fmaf(vf.x, en1, acc1[2*i]);
                acc1[2*i+1] = fmaf(vf.y, en1, acc1[2*i+1]);
            }
        }

        if (kv_is_f32 && ti + 1 < n_tiles) {
            __syncthreads();
            issue_tile(next_buf, (ti + 1) * TILE);
        }
    }

    float * ov0 = out + (int64_t(qi) * NP_HEAD + h0) * NP_HEAD_DIM;
    float * ov1 = out + (int64_t(qi) * NP_HEAD + h1) * NP_HEAD_DIM;
    const float inv0 = 1.0f / fmaxf(l0, 1e-30f);
    const float inv1 = 1.0f / fmaxf(l1, 1e-30f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane * 8 + i;
        ov0[d] = acc0[i] * inv0;
        ov1[d] = acc1[i] * inv1;
    }
}

// Compute Lightning Indexer scores from 4 cuBLAS head dot matrices [Q_tile, K_vis]:
// score[qi, j] = sum_{h=0..3} max(dot[h, qi, j], 0) * iw[qi, h]
__global__ void np_idx_combine_scores(
        const float * __restrict__ dot0,
        const float * __restrict__ dot1,
        const float * __restrict__ dot2,
        const float * __restrict__ dot3,
        const float * __restrict__ iw, // [Q_tile, 4]
        float * __restrict__ scores,   // [Q_tile, K_stride]
        int q_count, int k_stride, int q_pos0, float w_scale) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(q_count) * k_stride;
    if (idx >= total) return;
    int qi = int(idx / k_stride);
    int j  = int(idx - int64_t(qi) * k_stride);
    if (j > q_pos0 + qi) {
        scores[idx] = -INFINITY;
        return;
    }
    const float * w = iw + qi * NP_IDX_H;
    float s = fmaxf(dot0[idx], 0.0f) * (w[0] * w_scale)
            + fmaxf(dot1[idx], 0.0f) * (w[1] * w_scale)
            + fmaxf(dot2[idx], 0.0f) * (w[2] * w_scale)
            + fmaxf(dot3[idx], 0.0f) * (w[3] * w_scale);
    scores[idx] = s;
}

// Exact radix histogram top-K selection (order-preserving uint32 float key) per query row.
// Deterministic tie-breaking by lowest index j.
__device__ __forceinline__ uint32_t np_float_to_sortable(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void np_exact_topk_radix(
        const float * __restrict__ scores,
        int32_t * __restrict__ out_idx,
        int k_stride, int q_pos0, int K) {
    const int qi = blockIdx.x;
    const int n_vis = q_pos0 + qi + 1;
    const float * row = scores + int64_t(qi) * k_stride;
    int32_t * dst = out_idx + int64_t(qi) * K;
    const int tid = threadIdx.x;

    if (n_vis <= K) {
        for (int j = tid; j < n_vis; j += blockDim.x) dst[j] = j;
        for (int j = n_vis + tid; j < K; j += blockDim.x) dst[j] = -1;
        return;
    }

    // Use warp-private 256-bin histograms to eliminate shared-memory atomic contention,
    // and fast-path ReLU zeros (which dominate indexer scores).
    __shared__ uint32_t hist[8][256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_write;
    __shared__ uint32_t s_eq_write;

    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) { s_prefix = 0; s_rem = uint32_t(K); }
    __syncthreads();

    // First pass: check how many entries are strictly > 0.0f (float sortable > 0x80000000u).
    const uint32_t zero_key = 0x80000000u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        #pragma unroll
        for (int w = 0; w < 8; ++w) hist[w][tid] = 0;
        __syncthreads();
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        const uint32_t pref = s_prefix;
        uint32_t my_zero = 0;
        const uint32_t zero_bin_val = (zero_key >> shift) & 0xffu;
        const bool match_zero_pref = (pass == 0) || ((zero_key & mask) == pref);
        const bool aligned4 = ((uintptr_t(row) & 15) == 0);
        const int n_vec = aligned4 ? (n_vis >> 2) : 0;
        const float4 * row4 = reinterpret_cast<const float4 *>(row);
        for (int v = tid; v < n_vec; v += blockDim.x) {
            const float4 f4 = row4[v];
            const uint32_t us[4] = {
                np_float_to_sortable(f4.x),
                np_float_to_sortable(f4.y),
                np_float_to_sortable(f4.z),
                np_float_to_sortable(f4.w),
            };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t u = us[k];
                if (u == zero_key && match_zero_pref) {
                    my_zero++;
                } else if ((u & mask) == pref) {
                    atomicAdd(&hist[warp][(u >> shift) & 0xffu], 1u);
                }
            }
        }
        for (int j = (n_vec << 2) + tid; j < n_vis; j += blockDim.x) {
            uint32_t u = np_float_to_sortable(row[j]);
            if (u == zero_key && match_zero_pref) {
                my_zero++;
            } else if ((u & mask) == pref) {
                atomicAdd(&hist[warp][(u >> shift) & 0xffu], 1u);
            }
        }
        // Warp-reduce thread-local zero count -> single atomic per warp
        for (int off = 16; off > 0; off >>= 1) my_zero += __shfl_xor_sync(0xffffffff, my_zero, off);
        if (lane == 0 && my_zero > 0) {
            atomicAdd(&hist[warp][zero_bin_val], my_zero);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[0][b] + hist[1][b] + hist[2][b] + hist[3][b]
                           + hist[4][b] + hist[5][b] + hist[6][b] + hist[7][b];
                if (rem > c) {
                    rem -= c;
                } else {
                    chosen = uint32_t(b);
                    break;
                }
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
        if (s_prefix == zero_key) {
            // Threshold is exactly 0.0f; lower bits cannot change it for +0.0f.
            break;
        }
    }

    const uint32_t thresh = s_prefix;
    if (tid == 0) { s_write = 0; s_eq_write = 0; }
    __syncthreads();

    // Pass 1: all strictly greater than thresh (float4 vectorized)
    const bool w_aligned4 = ((uintptr_t(row) & 15) == 0);
    const int wn_vec = w_aligned4 ? (n_vis >> 2) : 0;
    const float4 * wrow4 = reinterpret_cast<const float4 *>(row);
    for (int v = tid; v < wn_vec; v += blockDim.x) {
        const float4 f4 = wrow4[v];
        const int base = v << 2;
        if (np_float_to_sortable(f4.x) > thresh) { uint32_t p = atomicAdd(&s_write, 1u); if (p < uint32_t(K)) dst[p] = base + 0; }
        if (np_float_to_sortable(f4.y) > thresh) { uint32_t p = atomicAdd(&s_write, 1u); if (p < uint32_t(K)) dst[p] = base + 1; }
        if (np_float_to_sortable(f4.z) > thresh) { uint32_t p = atomicAdd(&s_write, 1u); if (p < uint32_t(K)) dst[p] = base + 2; }
        if (np_float_to_sortable(f4.w) > thresh) { uint32_t p = atomicAdd(&s_write, 1u); if (p < uint32_t(K)) dst[p] = base + 3; }
    }
    for (int j = (wn_vec << 2) + tid; j < n_vis; j += blockDim.x) {
        uint32_t u = np_float_to_sortable(row[j]);
        if (u > thresh) {
            uint32_t p = atomicAdd(&s_write, 1u);
            if (p < uint32_t(K)) dst[p] = j;
        }
    }
    __syncthreads();
    // Pass 2: equal to thresh until K filled (skip entirely if already full)
    const uint32_t base_eq = s_write;
    if (base_eq < uint32_t(K)) {
        for (int v = tid; v < wn_vec; v += blockDim.x) {
            const float4 f4 = wrow4[v];
            const int base = v << 2;
            if (np_float_to_sortable(f4.x) == thresh) { uint32_t p = atomicAdd(&s_eq_write, 1u); if (base_eq + p < uint32_t(K)) dst[base_eq + p] = base + 0; }
            if (np_float_to_sortable(f4.y) == thresh) { uint32_t p = atomicAdd(&s_eq_write, 1u); if (base_eq + p < uint32_t(K)) dst[base_eq + p] = base + 1; }
            if (np_float_to_sortable(f4.z) == thresh) { uint32_t p = atomicAdd(&s_eq_write, 1u); if (base_eq + p < uint32_t(K)) dst[base_eq + p] = base + 2; }
            if (np_float_to_sortable(f4.w) == thresh) { uint32_t p = atomicAdd(&s_eq_write, 1u); if (base_eq + p < uint32_t(K)) dst[base_eq + p] = base + 3; }
        }
        for (int j = (wn_vec << 2) + tid; j < n_vis; j += blockDim.x) {
            uint32_t u = np_float_to_sortable(row[j]);
            if (u == thresh) {
                uint32_t p = atomicAdd(&s_eq_write, 1u);
                if (base_eq + p < uint32_t(K)) dst[base_eq + p] = j;
            }
        }
    }
}

__global__ void np_idx_q_transpose(const float * __restrict__ src, __nv_bfloat16 * __restrict__ dst, int Q_tile) {
    // src: [Q_tile, 4, 128] -> dst[h, qi, d]
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(Q_tile) * NP_IDX_H * NP_IDX_D;
    if (idx >= total) return;
    int d  = int(idx % NP_IDX_D);
    int r  = int(idx / NP_IDX_D);
    int h  = r % NP_IDX_H;
    int qi = r / NP_IDX_H;
    dst[(int64_t(h) * Q_tile + qi) * NP_IDX_D + d] = __float2bfloat16(src[idx]);
}

__global__ void np_idx_k_to_bf16(const void * __restrict__ src, __nv_bfloat16 * __restrict__ dst, int64_t n, int is_f32) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = is_f32 ? ((const float *)src)[i] : __half2float(((const __half *)src)[i]);
    dst[i] = __float2bfloat16(v);
}

// Helper for cuBLAS BF16/F32 weight GEMM: Y[T, N] = X[T, K] @ W[N, K]^T
// In col-major: W is [K, N], X is [K, T], Y is [N, T] -> OP_T, OP_N, m=N, n=T, k=K
struct np_ctx {
    cublasHandle_t blas = nullptr;
    cudaStream_t compute_s = nullptr;
    cudaStream_t copy_s = nullptr;
    bool own_blas = false;
    bool own_copy_s = false;
    int fp16_fast = 0;

    // Scratch buffers
    __nv_bfloat16 * d_bf16_tmp = nullptr;
    size_t bf16_tmp_cap = 0;
    __half * d_f16_a = nullptr, * d_f16_b = nullptr;
    size_t f16_cap = 0;

    int ensure_bf16(size_t elems) {
        if (elems > bf16_tmp_cap) {
            if (d_bf16_tmp) cudaFree(d_bf16_tmp);
            NP_CUDA(cudaMalloc(&d_bf16_tmp, elems * sizeof(__nv_bfloat16)));
            bf16_tmp_cap = elems;
        }
        return 0;
    }

    int mm_f32(const void * W, int w_is_f32, const float * X, float * Y, int T, int K, int N) {
        const float alpha = 1.0f, beta = 0.0f;
        if (w_is_f32) {
            NP_CUBLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
                W, CUDA_R_32F, K, X, CUDA_R_32F, K, &beta, Y, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            return 0;
        }
        static const int force_f32 = std::getenv("BEL_NEMO_PF_F32CHECK") ? std::atoi(std::getenv("BEL_NEMO_PF_F32CHECK")) : 0;
        if (force_f32) {
            float * d_wf = nullptr;
            NP_CUDA(cudaMalloc(&d_wf, size_t(N) * K * sizeof(float)));
            np_bf16_to_f32<<<(size_t(N) * K + 255) / 256, 256, 0, compute_s>>>((const __nv_bfloat16 *)W, d_wf, size_t(N) * K);
            NP_CUBLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
                d_wf, CUDA_R_32F, K, X, CUDA_R_32F, K, &beta, Y, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            cudaFree(d_wf);
            return 0;
        }
        size_t x_elems = size_t(T) * K;
        if (ensure_bf16(x_elems) != 0) return -1;
        np_f32_to_bf16<<<(x_elems + 255) / 256, 256, 0, compute_s>>>(X, d_bf16_tmp, x_elems);
        NP_CUBLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
            W, CUDA_R_16BF, K, d_bf16_tmp, CUDA_R_16BF, K, &beta, Y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        return 0;
    }

    int mm_bf16_out_f32(const void * W, int w_is_f32, const __nv_bfloat16 * X_bf16, float * Y, int T, int K, int N) {
        const float alpha = 1.0f, beta = 0.0f;
        if (w_is_f32) {
            NP_CUBLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
                W, CUDA_R_32F, K, X_bf16, CUDA_R_16BF, K, &beta, Y, CUDA_R_32F, N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            return 0;
        }
        NP_CUBLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
            W, CUDA_R_16BF, K, X_bf16, CUDA_R_16BF, K, &beta, Y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        return 0;
    }

    int mm_bf16_out_bf16(const void * W_bf16, const __nv_bfloat16 * X_bf16, __nv_bfloat16 * Y_bf16, int T, int K, int N) {
        const float alpha = 1.0f, beta = 0.0f;
        NP_CUBLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
            W_bf16, CUDA_R_16BF, K, X_bf16, CUDA_R_16BF, K, &beta, Y_bf16, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        return 0;
    }
};

static int run_dense_ffn(np_ctx & ctx, const nemo_prefill_layer & l,
        const float * x, float * out, float * h_buf, __nv_bfloat16 * h_bf16,
        int B, int n_embd, int n_ff, float clamp_hi) {
    if (ctx.mm_f32(l.ffn_up, l.ffn_up_f32, x, h_buf, B, n_embd, n_ff) != 0) return -1;
    int64_t nh = int64_t(B) * n_ff;
    if (l.ffn_down_f32) {
        np_relu_sqr_clamp_f32<<<(nh + 255) / 256, 256, 0, ctx.compute_s>>>(h_buf, nh, clamp_hi);
        if (ctx.mm_f32(l.ffn_down, 1, h_buf, out, B, n_ff, n_embd) != 0) return -1;
    } else {
        np_relu_sqr_clamp_bf16<<<(nh + 255) / 256, 256, 0, ctx.compute_s>>>(h_buf, h_bf16, nh, clamp_hi);
        if (ctx.mm_bf16_out_f32(l.ffn_down, 0, h_bf16, out, B, n_ff, n_embd) != 0) return -1;
    }
    return 0;
}

} // namespace

extern "C" int ggml_backend_cuda_nemo_prefill(void * backend_void, const void * desc_void);
extern "C" int ggml_backend_cuda_nemo_prefill(void * backend_void, const void * desc_void) {
    const auto * desc = static_cast<const nemo_prefill_desc *>(desc_void);
    if (!backend_void || !desc || desc->n_tokens <= 0 || !desc->layers) return -1;
    auto * backend = static_cast<ggml_backend_t>(backend_void);
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(cuda_ctx->device);

    const double t_all0 = np_now_ms();
    nemo_prefill_stats local_st{};
    nemo_prefill_stats & st = desc->stats ? *desc->stats : local_st;

    np_ctx ctx;
    ctx.compute_s = cuda_ctx->stream();
    ctx.fp16_fast = desc->fp16_fast;
    NP_CUBLAS(cublasCreate(&ctx.blas));
    ctx.own_blas = true;
    NP_CUBLAS(cublasSetStream(ctx.blas, ctx.compute_s));
    NP_CUDA(cudaStreamCreateWithFlags(&ctx.copy_s, cudaStreamNonBlocking));
    ctx.own_copy_s = true;

    const int T_total = desc->n_tokens;
    const int C_max = std::min(T_total, std::max(1, desc->chunk_tokens));
    const int B_max = std::min(C_max, std::max(1, desc->tile_tokens));
    const int D = desc->n_embd;      // 3072
    const int S = desc->n_stream;    // 3
    const int L = desc->moe_latent_size; // 768
    const int F = desc->n_ff_exp;    // 4096
    const int E = desc->n_expert;    // 512
    const int K = desc->n_expert_used; // 10

    // Host buffers (h_streams allocated lazily AFTER gpu_stream_tokens is known to avoid zero-filling gigabytes!)
    std::vector<int32_t> h_topk_ids(size_t(C_max) * K);
    std::vector<float>   h_topk_w(size_t(C_max) * K);
    std::vector<int32_t> h_offsets(E + 1);
    std::vector<int32_t> h_tok_idx(size_t(C_max) * K);
    std::vector<float>   h_wt_sorted(size_t(C_max) * K);
    std::vector<uint8_t> h_active_mask(E, 0);

    // GPU scratch allocations (borrowed pool for expert double-buffer + BF16 dequant slab if available)
    const int SLAB = std::max(8, std::min(desc->slab_experts, 128));
    const size_t mxfp4_slab_bytes = size_t(SLAB) * NP_EXP_PAIR_BYTES;
    const size_t bf16_slab_bytes  = size_t(SLAB) * size_t(L) * F * sizeof(__nv_bfloat16); // up OR down

    uint8_t * d_mxfp4_slab[2] = { nullptr, nullptr };
    __nv_bfloat16 * d_bf16_slab = nullptr;
    bool free_slab0 = false, free_slab1 = false, free_bf16_slab = false;

    if (desc->borrow_gpu0 && desc->borrow_gpu0_bytes >= mxfp4_slab_bytes * 2) {
        d_mxfp4_slab[0] = (uint8_t *) desc->borrow_gpu0;
        d_mxfp4_slab[1] = (uint8_t *) desc->borrow_gpu0 + mxfp4_slab_bytes;
    } else {
        NP_CUDA(cudaMalloc(&d_mxfp4_slab[0], mxfp4_slab_bytes));
        NP_CUDA(cudaMalloc(&d_mxfp4_slab[1], mxfp4_slab_bytes));
        free_slab0 = free_slab1 = true;
    }
    if (desc->borrow_gpu1 && desc->borrow_gpu1_bytes >= bf16_slab_bytes) {
        d_bf16_slab = (__nv_bfloat16 *) desc->borrow_gpu1;
    } else {
        NP_CUDA(cudaMalloc(&d_bf16_slab, bf16_slab_bytes));
        free_bf16_slab = true;
    }

    // Tile activation buffers on GPU (allocate small scratch FIRST, then claim remaining VRAM for d_streams_full!)
    float * d_streams_t = nullptr, * d_cur = nullptr, * d_short = nullptr, * d_mix = nullptr;
    float * d_streams_full = nullptr; // optional GPU-resident full chunk streams [C, 3, D] (zero PCIe!)
    float * d_ffn_h = nullptr, * d_out_tmp = nullptr, * d_logits_t = nullptr;
    __nv_bfloat16 * d_ffn_h_bf16 = nullptr, * d_cur_bf16 = nullptr;
    NP_CUDA(cudaMalloc(&d_cur,        size_t(B_max) * D * sizeof(float)));
    NP_CUDA(cudaMalloc(&d_cur_bf16,   size_t(B_max) * D * sizeof(__nv_bfloat16)));
    NP_CUDA(cudaMalloc(&d_short,      size_t(B_max) * D * sizeof(float)));
    NP_CUDA(cudaMalloc(&d_mix,       size_t(B_max) * std::max(D, NP_SSM_CH) * sizeof(float)));
    NP_CUDA(cudaMalloc(&d_ffn_h,     size_t(B_max) * std::max(desc->n_ff_dense, NP_SSM_H * NP_SSM_D * NP_SSM_R) * sizeof(float)));
    NP_CUDA(cudaMalloc(&d_ffn_h_bf16,size_t(B_max) * desc->n_ff_dense * sizeof(__nv_bfloat16)));
    NP_CUDA(cudaMalloc(&d_out_tmp,   size_t(B_max) * std::max(D, NP_SSM_H * NP_SSM_V * NP_SSM_R) * sizeof(float)));
    NP_CUDA(cudaMalloc(&d_logits_t,  size_t(B_max) * E * sizeof(float)));

    // GDP extra scratch
    float * d_gdp_q = nullptr, * d_gdp_k = nullptr, * d_gdp_v = nullptr, * d_gdp_a = nullptr, * d_gdp_b = nullptr;
    NP_CUDA(cudaMalloc(&d_gdp_q, size_t(B_max) * NP_SSM_H * NP_SSM_D * sizeof(float)));
    NP_CUDA(cudaMalloc(&d_gdp_k, size_t(B_max) * NP_SSM_H * NP_SSM_D * NP_SSM_R * sizeof(float)));
    NP_CUDA(cudaMalloc(&d_gdp_v, size_t(B_max) * NP_SSM_H * NP_SSM_V * NP_SSM_R * sizeof(float)));
    NP_CUDA(cudaMalloc(&d_gdp_a, size_t(B_max) * NP_SSM_H * sizeof(float)));
    NP_CUDA(cudaMalloc(&d_gdp_b, size_t(B_max) * NP_SSM_H * NP_SSM_R * sizeof(float)));

    // MoE chunk-wide GPU buffers (tiny: 96+192 MiB at 64K!)
    __nv_bfloat16 * d_latent_bf16 = nullptr;
    float * d_routed_out = nullptr;
    int32_t * d_topk_ids_t = nullptr, * d_tok_idx = nullptr;
    float   * d_topk_w_t   = nullptr, * d_wt_sorted = nullptr;
    NP_CUDA(cudaMalloc(&d_latent_bf16, size_t(C_max) * L * sizeof(__nv_bfloat16)));
    NP_CUDA(cudaMalloc(&d_routed_out,  size_t(C_max) * L * sizeof(float)));
    NP_CUDA(cudaMalloc(&d_topk_ids_t,  size_t(B_max) * K * sizeof(int32_t)));
    NP_CUDA(cudaMalloc(&d_topk_w_t,    size_t(B_max) * K * sizeof(float)));
    NP_CUDA(cudaMalloc(&d_tok_idx,     size_t(C_max) * K * sizeof(int32_t)));
    NP_CUDA(cudaMalloc(&d_wt_sorted,   size_t(C_max) * K * sizeof(float)));

    // Expert-major micro-tile buffers
    const int M_TILE = 2048;
    __nv_bfloat16 * d_xe = nullptr, * d_he = nullptr;
    float * d_ye = nullptr;
    NP_CUDA(cudaMalloc(&d_xe, size_t(M_TILE) * L * sizeof(__nv_bfloat16)));
    NP_CUDA(cudaMalloc(&d_he, size_t(M_TILE) * F * sizeof(__nv_bfloat16)));
    NP_CUDA(cudaMalloc(&d_ye, size_t(M_TILE) * L * sizeof(float)));

    // MQA indexer scratch (query-tiled for O(1) VRAM up to 1M context!)
    const int Q_TILE = 64;
    const int max_kv_cap = desc->p0 + T_total;
    float * d_idx_scores = nullptr, * d_idx_dots[4] = {};
    int32_t * d_idx_topk = nullptr;
    __nv_bfloat16 * d_idx_q_bf16 = nullptr, * d_idx_k_bf16 = nullptr;
    const size_t idx_score_cap = size_t(Q_TILE) * std::max(1, max_kv_cap);
    NP_CUDA(cudaMalloc(&d_idx_topk,   size_t(B_max) * NP_IDX_TOPK * sizeof(int32_t)));
    NP_CUDA(cudaMalloc(&d_idx_q_bf16, size_t(Q_TILE) * NP_IDX_H * NP_IDX_D * sizeof(__nv_bfloat16)));
    const bool need_indexer = (max_kv_cap > NP_IDX_TOPK);
    if (need_indexer) {
        // Bound indexer K BF16 mirror to max_kv_cap (at 64K: 16 MiB, at 128K: 32 MiB, at 1M: 256 MiB)
        NP_CUDA(cudaMalloc(&d_idx_k_bf16, size_t(max_kv_cap) * NP_IDX_D * sizeof(__nv_bfloat16)));
        NP_CUDA(cudaMalloc(&d_idx_scores, idx_score_cap * sizeof(float)));
        for (int h = 0; h < 4; ++h) NP_CUDA(cudaMalloc(&d_idx_dots[h], idx_score_cap * sizeof(float)));
    }

    // Claim exact remaining free VRAM for GPU-resident streams (full or partial tile-aligned prefix!)
    int gpu_stream_tokens = 0;
    {
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        const size_t full_bytes = size_t(C_max) * S * D * sizeof(float);
        const size_t safety = size_t(96) * 1024 * 1024;
        if (!std::getenv("BEL_NEMO_PF_HOST_STREAMS") && free_b > safety + size_t(B_max) * S * D * sizeof(float)) {
            const size_t avail = free_b - safety;
            int fit_toks = (avail >= full_bytes)
                ? C_max
                : (int(avail / (size_t(S) * D * sizeof(float))) / B_max) * B_max;
            if (fit_toks > 0) {
                if (cudaMalloc(&d_streams_full, size_t(fit_toks) * S * D * sizeof(float)) == cudaSuccess) {
                    gpu_stream_tokens = fit_toks;
                } else {
                    d_streams_full = nullptr;
                    cudaGetLastError();
                }
            }
        }
        fprintf(stderr, "nemo-prefill: alloc free_mib=%.1f full_streams_mib=%.1f gpu_streams=%d/%d B_max=%d SLAB=%d borrow_mib=%.1f/%.1f\n",
            free_b / 1048576.0, full_bytes / 1048576.0, gpu_stream_tokens, C_max, B_max, SLAB,
            desc->borrow_gpu0_bytes / 1048576.0, desc->borrow_gpu1_bytes / 1048576.0);
        fflush(stderr);
    }
    if (gpu_stream_tokens < C_max) {
        NP_CUDA(cudaMalloc(&d_streams_t, size_t(B_max) * S * D * sizeof(float)));
    }
    // Allocate host tail buffer ONLY for tokens not resident in GPU d_streams_full (0 bytes at 32K!).
    const int h_stream_offset = (!desc->tok_embd_host && gpu_stream_tokens > 0) ? gpu_stream_tokens : 0;
    const int h_stream_cap = std::max(0, C_max - h_stream_offset);
    float * h_streams_buf = nullptr;
    if (h_stream_cap > 0) {
        h_streams_buf = static_cast<float *>(malloc(size_t(h_stream_cap) * S * D * sizeof(float)));
        if (!h_streams_buf) return -1;
    }
    auto h_stream_row = [&](int t) -> float * {
        return h_streams_buf + size_t(t - h_stream_offset) * S * D;
    };

    // Borrowed region offset for extra GPU buffers? If borrow_gpu1 has room, we already allocated small buffers cleanly.
    cudaEvent_t ev_h2d[2];
    cudaEvent_t ev_comp[2];
    NP_CUDA(cudaEventCreateWithFlags(&ev_h2d[0], cudaEventDisableTiming));
    NP_CUDA(cudaEventCreateWithFlags(&ev_h2d[1], cudaEventDisableTiming));
    NP_CUDA(cudaEventCreateWithFlags(&ev_comp[0], cudaEventDisableTiming));
    NP_CUDA(cudaEventCreateWithFlags(&ev_comp[1], cudaEventDisableTiming));

    // Remember any ring host pointers we register for 23.4 GB/s async H2D DMA.
    struct reg_entry { void * ptr; size_t bytes; };
    std::vector<reg_entry> reg_ptrs;
    auto ensure_pinned = [&](const void * p, size_t bytes) {
        if (!p || bytes == 0) return;
        for (const auto & r : reg_ptrs) if (r.ptr == p) return;
        void * mp = const_cast<void *>(p);
        if (cudaHostRegister(mp, bytes, cudaHostRegisterDefault) == cudaSuccess) {
            reg_ptrs.push_back({ mp, bytes });
        }
    };

    cudaEvent_t ev_t0, ev_t1;
    NP_CUDA(cudaEventCreate(&ev_t0));
    NP_CUDA(cudaEventCreate(&ev_t1));
    double prof_gdp_mm = 0, prof_gdp_conv = 0, prof_gdp_gdn = 0, prof_mqa_mm = 0, prof_mqa_idx_mm = 0, prof_mqa_idx_comb = 0, prof_mqa_idx_topk = 0, prof_mqa_attn = 0, prof_moe_dense = 0, prof_dense_ffn = 0;
    const bool do_prof = (std::getenv("BEL_NEMO_PF_PROF") != nullptr);
    auto pt0 = [&]() { if (do_prof) cudaEventRecord(ev_t0, ctx.compute_s); };
    auto pt1 = [&](double & acc) {
        if (!do_prof) return;
        cudaEventRecord(ev_t1, ctx.compute_s);
        cudaEventSynchronize(ev_t1);
        float ms = 0; cudaEventElapsedTime(&ms, ev_t0, ev_t1);
        acc += ms;
    };

    // Helper: run mixer (GDP or MQA) for tile [t0, t0+B) at global position pos0 = chunk_p0 + t0
    auto run_mixer = [&](const nemo_prefill_layer & l, int pos0, int B, int & idx_k_bf16_valid) -> int {
        const size_t x_elems = size_t(B) * D;
        if (l.is_recr) {
            const double t0 = np_now_ms();
            pt0();
            const bool all_bf16 = !l.wq_f32 && !l.wk_f32 && !l.wv_f32 && !l.ssm_alpha_f32 && !l.ssm_beta_f32 && !l.wg_f32;
            if (all_bf16) {
                np_f32_to_bf16<<<(x_elems + 255) / 256, 256, 0, ctx.compute_s>>>(d_cur, d_cur_bf16, x_elems);
                if (ctx.mm_bf16_out_f32(l.wq, 0, d_cur_bf16, d_gdp_q, B, D, NP_SSM_H * NP_SSM_D) != 0) return -1;
                if (ctx.mm_bf16_out_f32(l.wk, 0, d_cur_bf16, d_gdp_k, B, D, NP_SSM_H * NP_SSM_D * NP_SSM_R) != 0) return -1;
                if (ctx.mm_bf16_out_f32(l.wv, 0, d_cur_bf16, d_gdp_v, B, D, NP_SSM_H * NP_SSM_V * NP_SSM_R) != 0) return -1;
                if (ctx.mm_bf16_out_f32(l.ssm_alpha, 0, d_cur_bf16, d_gdp_a, B, D, NP_SSM_H) != 0) return -1;
                if (ctx.mm_bf16_out_f32(l.ssm_beta,  0, d_cur_bf16, d_gdp_b, B, D, NP_SSM_H * NP_SSM_R) != 0) return -1;
                if (ctx.mm_bf16_out_f32(l.wg, 0, d_cur_bf16, d_out_tmp, B, D, NP_SSM_H * NP_SSM_V) != 0) return -1;
            } else {
                if (ctx.mm_f32(l.wq, l.wq_f32, d_cur, d_gdp_q, B, D, NP_SSM_H * NP_SSM_D) != 0) return -1;
                if (ctx.mm_f32(l.wk, l.wk_f32, d_cur, d_gdp_k, B, D, NP_SSM_H * NP_SSM_D * NP_SSM_R) != 0) return -1;
                if (ctx.mm_f32(l.wv, l.wv_f32, d_cur, d_gdp_v, B, D, NP_SSM_H * NP_SSM_V * NP_SSM_R) != 0) return -1;
                if (ctx.mm_f32(l.ssm_alpha, l.ssm_alpha_f32, d_cur, d_gdp_a, B, D, NP_SSM_H) != 0) return -1;
                if (ctx.mm_f32(l.ssm_beta,  l.ssm_beta_f32,  d_cur, d_gdp_b, B, D, NP_SSM_H * NP_SSM_R) != 0) return -1;
                if (ctx.mm_f32(l.wg, l.wg_f32, d_cur, d_out_tmp, B, D, NP_SSM_H * NP_SSM_V) != 0) return -1;
            }
            pt1(prof_gdp_mm);

            pt0();
            // 132 blocks x 128 threads: 24 q + 72 k (with fused L2-norm) + 36 v
            np_ssm_conv1d_silu_l2norm<<<132, 128, 0, ctx.compute_s>>>(
                d_gdp_q, d_gdp_k, d_gdp_v, l.ssm_conv1d, l.r_state, d_mix, B);
            pt1(prof_gdp_conv);

            pt0();
            dim3 grid(NP_SSM_H, (NP_SSM_V / 4 + 1) / 2);
            dim3 blk(32, 2);
            np_gdp_delta_net<4><<<grid, blk, 0, ctx.compute_s>>>(
                d_mix, d_gdp_a, d_gdp_b, l.ssm_a, l.ssm_dt_b, l.s_state, d_ffn_h, B, desc->ssm_decay_min);
            np_ssm_gate_rmsnorm<<<B * NP_SSM_H, 64, 0, ctx.compute_s>>>(
                d_ffn_h, d_out_tmp, l.ssm_norm, B, desc->rms_eps);
            pt1(prof_gdp_gdn);
            pt0();
            if (ctx.mm_f32(l.wo, l.wo_f32, d_ffn_h, d_mix, B, NP_SSM_H * NP_SSM_V, D) != 0) return -1;
            pt1(prof_gdp_mm);
            st.gdp_ms += np_now_ms() - t0;
            return 0;
        } else {
            // MQA sparse attention
            pt0();
            const bool mqa_bf16 = !l.wq_f32 && !l.wk_f32 && !l.wv_f32 && !l.idx_k_f32 && !l.idx_proj_f32;
            if (mqa_bf16) {
                np_f32_to_bf16<<<(x_elems + 255) / 256, 256, 0, ctx.compute_s>>>(d_cur, d_cur_bf16, x_elems);
                if (ctx.mm_bf16_out_f32(l.wq, 0, d_cur_bf16, d_ffn_h, B, D, NP_HEAD * NP_HEAD_DIM) != 0) return -1;
                if (ctx.mm_bf16_out_f32(l.wk, 0, d_cur_bf16, d_gdp_q, B, D, NP_HEAD_DIM) != 0) return -1;
                if (ctx.mm_bf16_out_f32(l.wv, 0, d_cur_bf16, d_gdp_k, B, D, NP_HEAD_DIM) != 0) return -1;
                if (ctx.mm_bf16_out_f32(l.indexer_attn_k, 0, d_cur_bf16, d_gdp_v, B, D, NP_IDX_D) != 0) return -1;
            } else {
                if (ctx.mm_f32(l.wq, l.wq_f32, d_cur, d_ffn_h, B, D, NP_HEAD * NP_HEAD_DIM) != 0) return -1;
                if (ctx.mm_f32(l.wk, l.wk_f32, d_cur, d_gdp_q, B, D, NP_HEAD_DIM) != 0) return -1;
                if (ctx.mm_f32(l.wv, l.wv_f32, d_cur, d_gdp_k, B, D, NP_HEAD_DIM) != 0) return -1;
                if (ctx.mm_f32(l.indexer_attn_k, l.idx_k_f32, d_cur, d_gdp_v, B, D, NP_IDX_D) != 0) return -1;
            }
            np_layernorm_inplace<<<B, 128, 0, ctx.compute_s>>>(d_gdp_v, l.indexer_k_norm, l.indexer_k_norm_b, NP_IDX_D, desc->ln_eps);

            np_write_cache_rows<<<(size_t(B) * NP_HEAD_DIM + 255) / 256, 256, 0, ctx.compute_s>>>(d_gdp_q, l.kv_k, pos0, B, NP_HEAD_DIM, l.kv_is_f32);
            np_write_cache_rows<<<(size_t(B) * NP_HEAD_DIM + 255) / 256, 256, 0, ctx.compute_s>>>(d_gdp_k, l.kv_v, pos0, B, NP_HEAD_DIM, l.kv_is_f32);
            np_write_cache_rows<<<(size_t(B) * NP_IDX_D + 255) / 256, 256, 0, ctx.compute_s>>>(d_gdp_v, l.idx_k, pos0, B, NP_IDX_D, l.idx_is_f32);

            // Compute indexer Q & W only if any token in tile has pos >= NP_IDX_TOPK
            const int end_pos = pos0 + B;
            float * d_iq = nullptr, * d_iw = nullptr;
            if (end_pos > NP_IDX_TOPK) {
                np_layernorm<<<B, 256, 0, ctx.compute_s>>>(d_cur, l.indexer_q_norm, l.indexer_q_norm_b, d_mix, D, desc->ln_eps);
                if (ctx.mm_f32(l.indexer_attn_q_b, l.idx_qb_f32, d_mix, d_out_tmp, B, D, NP_IDX_H * NP_IDX_D) != 0) return -1;
                if (mqa_bf16) {
                    if (ctx.mm_bf16_out_f32(l.indexer_proj, 0, d_cur_bf16, d_gdp_q, B, D, NP_IDX_H) != 0) return -1;
                } else {
                    if (ctx.mm_f32(l.indexer_proj, l.idx_proj_f32, d_cur, d_gdp_q, B, D, NP_IDX_H) != 0) return -1;
                }
                d_iq = d_out_tmp; // [B, 4, 128]
                d_iw = d_gdp_q;   // [B, 4]
                if (end_pos > idx_k_bf16_valid) {
                    const int64_t off_k = int64_t(idx_k_bf16_valid) * NP_IDX_D;
                    const int64_t nk = int64_t(end_pos - idx_k_bf16_valid) * NP_IDX_D;
                    const uint8_t * src_k = reinterpret_cast<const uint8_t *>(l.idx_k) + off_k * (l.idx_is_f32 ? 4 : 2);
                    np_idx_k_to_bf16<<<(nk + 255) / 256, 256, 0, ctx.compute_s>>>(src_k, d_idx_k_bf16 + off_k, nk, l.idx_is_f32);
                    idx_k_bf16_valid = end_pos;
                }
            }
            pt1(prof_mqa_mm);

            const float attn_scale = 1.0f / sqrtf(float(NP_HEAD_DIM));
            const float idx_w_scale = 1.0f / sqrtf(float(NP_IDX_H * NP_IDX_D));
            for (int qt0 = 0; qt0 < B; qt0 += Q_TILE) {
                const int qc = std::min(Q_TILE, B - qt0);
                const int qpos0 = pos0 + qt0;
                const int k_vis = qpos0 + qc;
                const float * q_ptr = d_ffn_h + size_t(qt0) * NP_HEAD * NP_HEAD_DIM;
                float * out_ptr = d_mix + size_t(qt0) * NP_HEAD * NP_HEAD_DIM;

                if (k_vis <= NP_IDX_TOPK) {
                    if (end_pos <= NP_IDX_TOPK) {
                        const double ta0 = np_now_ms();
                        pt0();
                        np_mqa_sparse_topk_16h<<<qc, 256, 0, ctx.compute_s>>>(q_ptr, l.kv_k, l.kv_v, nullptr, out_ptr, qpos0, NP_IDX_TOPK, l.kv_is_f32, attn_scale);
                        pt1(prof_mqa_attn);
                        st.mqa_attn_ms += np_now_ms() - ta0;
                    }
                } else {
                    const double ti0 = np_now_ms();
                    pt0();
                    // Transpose qc indexer Q rows -> [4, qc, 128] BF16
                    int64_t nq = int64_t(qc) * NP_IDX_H * NP_IDX_D;
                    np_idx_q_transpose<<<(nq + 255) / 256, 256, 0, ctx.compute_s>>>(
                        d_iq + size_t(qt0) * NP_IDX_H * NP_IDX_D, d_idx_q_bf16, qc);
                    const float alpha = 1.0f, beta = 0.0f;
                    for (int ih = 0; ih < NP_IDX_H; ++ih) {
                        // dot[ih] [qc, k_vis] = Q_h [qc, 128] @ K^T [128, k_vis]
                        // In col-major: K is [128, k_vis], Q_h is [128, qc] -> C is [k_vis, qc] = row-major [qc, k_vis]!
                        NP_CUBLAS(cublasGemmEx(ctx.blas, CUBLAS_OP_T, CUBLAS_OP_N, k_vis, qc, NP_IDX_D, &alpha,
                            d_idx_k_bf16, CUDA_R_16BF, NP_IDX_D,
                            d_idx_q_bf16 + size_t(ih) * qc * NP_IDX_D, CUDA_R_16BF, NP_IDX_D,
                            &beta, d_idx_dots[ih], CUDA_R_32F, k_vis,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    }
                    pt1(prof_mqa_idx_mm);
                    pt0();
                    const int64_t ns = int64_t(qc) * k_vis;
                    np_idx_combine_scores<<<(ns + 255) / 256, 256, 0, ctx.compute_s>>>(
                        d_idx_dots[0], d_idx_dots[1], d_idx_dots[2], d_idx_dots[3],
                        d_iw + size_t(qt0) * NP_IDX_H, d_idx_scores, qc, k_vis, qpos0, idx_w_scale);
                    pt1(prof_mqa_idx_comb);
                    pt0();
                    np_exact_topk_radix<<<qc, 256, 0, ctx.compute_s>>>(d_idx_scores, d_idx_topk + size_t(qt0) * NP_IDX_TOPK, k_vis, qpos0, NP_IDX_TOPK);
                    pt1(prof_mqa_idx_topk);
                    st.mqa_idx_ms += np_now_ms() - ti0;
                }
            }
            // Launch sparse MQA ONCE for the entire B-token tile (1024 blocks -> full SM occupancy!)
            if (end_pos > NP_IDX_TOPK) {
                const double ta0 = np_now_ms();
                pt0();
                // Any tokens in [0..B) with pos < NP_IDX_TOPK use nullptr-safe causal branch inside kernel!
                np_mqa_sparse_topk_16h<<<B, 256, 0, ctx.compute_s>>>(
                    d_ffn_h, l.kv_k, l.kv_v, d_idx_topk, d_mix, pos0, NP_IDX_TOPK, l.kv_is_f32, attn_scale);
                pt1(prof_mqa_attn);
                st.mqa_attn_ms += np_now_ms() - ta0;
            }
            pt0();
            if (ctx.mm_f32(l.wo, l.wo_f32, d_mix, d_out_tmp, B, NP_HEAD * NP_HEAD_DIM, D) != 0) return -1;
            NP_CUDA(cudaMemcpyAsync(d_mix, d_out_tmp, size_t(B) * D * sizeof(float), cudaMemcpyDeviceToDevice, ctx.compute_s));
            pt1(prof_mqa_mm);
            return 0;
        }
    };

    // Main chunked layer-major loop
    for (int chunk_p0 = 0; chunk_p0 < T_total; chunk_p0 += C_max) {
        const int C = std::min(C_max, T_total - chunk_p0);
        const int global_p0 = desc->p0 + chunk_p0;
        st.n_chunks++;

        // Kick off continuous SSD stream before embedding unpack & layer 0 for maximum head start.
        if (desc->begin_layer && C >= 4096) {
            h_active_mask.assign(E, 1);
            desc->begin_layer(desc->slab_user, -1, h_active_mask.data(), st.n_chunks - 1);
        }

        // Fast embedding load: if GPU-resident BF16 table available, copy compact BF16 (6x smaller!) and expand on GPU.
        const int gpu_embd_cnt = std::min(C, gpu_stream_tokens);
        if (!desc->tok_embd_host && desc->tok_embd_bf16_table && gpu_embd_cnt > 0) {
            std::vector<uint16_t> h_embd_bf16(size_t(gpu_embd_cnt) * D);
            for (int t = 0; t < gpu_embd_cnt; ++t) {
                std::memcpy(h_embd_bf16.data() + size_t(t) * D,
                            desc->tok_embd_bf16_table + size_t(desc->tok_ids[chunk_p0 + t]) * D,
                            size_t(D) * sizeof(uint16_t));
            }
            const size_t tile_bf16_bytes = size_t(B_max) * D * sizeof(uint16_t);
            const size_t max_stage = std::min(tile_bf16_bytes, bf16_slab_bytes);
            const int step_t = std::max(1, int(max_stage / (size_t(D) * sizeof(uint16_t))));
            for (int t0 = 0; t0 < gpu_embd_cnt; t0 += step_t) {
                const int cnt = std::min(step_t, gpu_embd_cnt - t0);
                NP_CUDA(cudaMemcpyAsync(d_bf16_slab, h_embd_bf16.data() + size_t(t0) * D,
                    size_t(cnt) * D * sizeof(uint16_t), cudaMemcpyHostToDevice, ctx.compute_s));
                np_unpack_embd_bf16_to_streams3<<<(size_t(cnt) * D + 255) / 256, 256, 0, ctx.compute_s>>>(
                    d_bf16_slab, d_streams_full + size_t(t0) * S * D, cnt, D);
            }
            NP_CUDA(cudaStreamSynchronize(ctx.compute_s));
        }
        // Load any host-side tail tokens (or all tokens if tok_embd_host provided)
        const int h_start = (!desc->tok_embd_host && desc->tok_embd_bf16_table && gpu_embd_cnt > 0) ? gpu_embd_cnt : 0;
        for (int t = h_start; t < C; ++t) {
            float * s0 = h_stream_row(t);
            float * s1 = s0 + D;
            float * s2 = s1 + D;
            if (desc->tok_embd_host) {
                std::memcpy(s0, desc->tok_embd_host + size_t(chunk_p0 + t) * D, size_t(D) * sizeof(float));
            } else {
                const uint16_t * src = desc->tok_embd_bf16_table + size_t(desc->tok_ids[chunk_p0 + t]) * D;
                for (int c = 0; c < D; ++c) {
                    uint32_t u = uint32_t(src[c]) << 16;
                    std::memcpy(&s0[c], &u, sizeof(float));
                }
            }
            std::memcpy(s1, s0, size_t(D) * sizeof(float));
            std::memcpy(s2, s0, size_t(D) * sizeof(float));
        }
        if (desc->tok_embd_host && gpu_embd_cnt > 0) {
            NP_CUDA(cudaMemcpyAsync(d_streams_full, h_stream_row(0), size_t(gpu_embd_cnt) * S * D * sizeof(float), cudaMemcpyHostToDevice, ctx.compute_s));
        }
        if (gpu_stream_tokens < C && h_streams_buf) {
            ensure_pinned(h_streams_buf, size_t(h_stream_cap) * S * D * sizeof(float));
        }

        for (int il = 0; il < desc->n_layer; ++il) {
            const nemo_prefill_layer & l = desc->layers[il];

            if (!l.is_moe) {
                const double tt0 = np_now_ms();
                int idx_k_valid = 0;
                // Hoist host-staged dense FFN weights ONCE per layer (saves ~2.9s at 32K, ~5.5s at 64K!)
                nemo_prefill_layer ll = l;
                bool ffn_split_stage = false;
                const size_t ffn_bytes = size_t(D) * desc->n_ff_dense * (l.ffn_up_f32 ? 4 : 2);
                const size_t ffn_dn_bytes = size_t(D) * desc->n_ff_dense * (l.ffn_down_f32 ? 4 : 2);
                if (l.is_dense_ffn) {
                    if (l.host_mask & (1u << 0)) {
                        NP_CUDA(cudaMemcpyAsync(d_bf16_slab, l.ffn_up, ffn_bytes, cudaMemcpyHostToDevice, ctx.compute_s));
                        ll.ffn_up = d_bf16_slab;
                    }
                    if (l.host_mask & (1u << 1)) {
                        if ((l.host_mask & (1u << 0)) && ffn_bytes + ffn_dn_bytes <= bf16_slab_bytes) {
                            __nv_bfloat16 * dst_dn = d_bf16_slab + ((ffn_bytes + 255) & ~size_t(255)) / 2;
                            NP_CUDA(cudaMemcpyAsync(dst_dn, l.ffn_down, ffn_dn_bytes, cudaMemcpyHostToDevice, ctx.compute_s));
                            ll.ffn_down = dst_dn;
                        } else if (!(l.host_mask & (1u << 0)) && ffn_dn_bytes <= bf16_slab_bytes) {
                            NP_CUDA(cudaMemcpyAsync(d_bf16_slab, l.ffn_down, ffn_dn_bytes, cudaMemcpyHostToDevice, ctx.compute_s));
                            ll.ffn_down = d_bf16_slab;
                        } else {
                            ffn_split_stage = true;
                        }
                    }
                }
                for (int t0 = 0; t0 < C; t0 += B_max) {
                    const int B = std::min(B_max, C - t0);
                    const bool on_gpu = (t0 + B <= gpu_stream_tokens);
                    float * hs = on_gpu ? nullptr : h_stream_row(t0);
                    float * dst_s = on_gpu ? (d_streams_full + size_t(t0) * S * D) : d_streams_t;
                    if (!on_gpu) {
                        NP_CUDA(cudaMemcpyAsync(dst_s, hs, size_t(B) * S * D * sizeof(float), cudaMemcpyHostToDevice, ctx.compute_s));
                    }
                    np_hc_read_rmsnorm<<<B, 256, 0, ctx.compute_s>>>(dst_s, l.hc_attn_read, l.attn_norm, d_cur, D, desc->rms_eps);
                    if (run_mixer(l, global_p0 + t0, B, idx_k_valid) != 0) return -1;
                    np_hc_write<<<(size_t(B) * (D >> 2) + 255) / 256, 256, 0, ctx.compute_s>>>(dst_s, l.hc_attn_mix, l.hc_attn_write, d_mix, B, D);
                    if (l.is_dense_ffn) {
                        pt0();
                        np_hc_read_rmsnorm<<<B, 256, 0, ctx.compute_s>>>(dst_s, l.hc_ffn_read, l.ffn_norm, d_cur, D, desc->rms_eps);
                        if (ffn_split_stage) {
                            NP_CUDA(cudaMemcpyAsync(d_bf16_slab, l.ffn_up, ffn_bytes, cudaMemcpyHostToDevice, ctx.compute_s));
                            if (ctx.mm_f32(d_bf16_slab, l.ffn_up_f32, d_cur, d_ffn_h, B, D, desc->n_ff_dense) != 0) return -1;
                            int64_t nh = int64_t(B) * desc->n_ff_dense;
                            np_relu_sqr_clamp_bf16<<<(nh + 255) / 256, 256, 0, ctx.compute_s>>>(d_ffn_h, d_ffn_h_bf16, nh, desc->relu_clamp);
                            NP_CUDA(cudaMemcpyAsync(d_bf16_slab, l.ffn_down, ffn_dn_bytes, cudaMemcpyHostToDevice, ctx.compute_s));
                            if (ctx.mm_bf16_out_f32(d_bf16_slab, 0, d_ffn_h_bf16, d_out_tmp, B, desc->n_ff_dense, D) != 0) return -1;
                        } else {
                            if (run_dense_ffn(ctx, ll, d_cur, d_out_tmp, d_ffn_h, d_ffn_h_bf16, B, D, desc->n_ff_dense, desc->relu_clamp) != 0) return -1;
                        }
                        np_hc_write<<<(size_t(B) * (D >> 2) + 255) / 256, 256, 0, ctx.compute_s>>>(dst_s, l.hc_ffn_mix, l.hc_ffn_write, d_out_tmp, B, D);
                        pt1(prof_dense_ffn);
                    }
                    if (!on_gpu) {
                        NP_CUDA(cudaMemcpyAsync(hs, dst_s, size_t(B) * S * D * sizeof(float), cudaMemcpyDeviceToHost, ctx.compute_s));
                        NP_CUDA(cudaStreamSynchronize(ctx.compute_s));
                    }
                }
                if (gpu_stream_tokens > 0) NP_CUDA(cudaStreamSynchronize(ctx.compute_s));
                st.trunk_ms += np_now_ms() - tt0;
                continue;
            }

            // MoE layer Pass 1: HC read -> mixer -> HC attn write + router + latent_down
            const double tp1 = np_now_ms();
            int idx_k_valid = 0;
            const void * d_lat_down_ptr = l.ffn_latent_down;
            if (l.host_mask & (1u << 4)) {
                const size_t sz = size_t(D) * L * (l.lat_down_f32 ? 4 : 2);
                NP_CUDA(cudaMemcpyAsync(d_bf16_slab, l.ffn_latent_down, sz, cudaMemcpyHostToDevice, ctx.compute_s));
                d_lat_down_ptr = d_bf16_slab;
            }
            for (int t0 = 0; t0 < C; t0 += B_max) {
                const int B = std::min(B_max, C - t0);
                const bool on_gpu = (t0 + B <= gpu_stream_tokens);
                float * hs = on_gpu ? nullptr : h_stream_row(t0);
                float * dst_s = on_gpu ? (d_streams_full + size_t(t0) * S * D) : d_streams_t;
                if (!on_gpu) {
                    NP_CUDA(cudaMemcpyAsync(dst_s, hs, size_t(B) * S * D * sizeof(float), cudaMemcpyHostToDevice, ctx.compute_s));
                }
                np_hc_read_rmsnorm<<<B, 256, 0, ctx.compute_s>>>(dst_s, l.hc_attn_read, l.attn_norm, d_cur, D, desc->rms_eps);
                np_hc_read_rmsnorm<<<B, 256, 0, ctx.compute_s>>>(dst_s, l.hc_moe_read, l.ffn_pre_exp_norm, d_short, D, desc->rms_eps);

                // Router & latent_down from shortcut (convert d_short to BF16 ONCE when possible)
                pt0();
                if (!l.gate_inp_is_f32 && !l.lat_down_f32) {
                    const size_t se = size_t(B) * D;
                    np_f32_to_bf16<<<(se + 255) / 256, 256, 0, ctx.compute_s>>>(d_short, d_cur_bf16, se);
                    if (ctx.mm_bf16_out_f32(l.ffn_gate_inp, 0, d_cur_bf16, d_logits_t, B, D, E) != 0) return -1;
                    if (ctx.mm_bf16_out_f32(d_lat_down_ptr, 0, d_cur_bf16, d_mix, B, D, L) != 0) return -1;
                } else {
                    if (ctx.mm_f32(l.ffn_gate_inp, l.gate_inp_is_f32, d_short, d_logits_t, B, D, E) != 0) return -1;
                    if (ctx.mm_f32(d_lat_down_ptr, l.lat_down_f32, d_short, d_mix, B, D, L) != 0) return -1;
                }
                np_router_topk10<<<B, 32, 0, ctx.compute_s>>>(d_logits_t, l.ffn_exp_probs_b, d_topk_ids_t, d_topk_w_t, B, E, K, desc->expert_weights_norm, desc->expert_weights_scale);
                NP_CUDA(cudaMemcpyAsync(h_topk_ids.data() + size_t(t0) * K, d_topk_ids_t, size_t(B) * K * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx.compute_s));
                NP_CUDA(cudaMemcpyAsync(h_topk_w.data()   + size_t(t0) * K, d_topk_w_t,   size_t(B) * K * sizeof(float),   cudaMemcpyDeviceToHost, ctx.compute_s));
                np_f32_to_bf16<<<(size_t(B) * L + 255) / 256, 256, 0, ctx.compute_s>>>(d_mix, d_latent_bf16 + size_t(t0) * L, size_t(B) * L);
                pt1(prof_moe_dense);

                // Mixer & HC attn write
                if (run_mixer(l, global_p0 + t0, B, idx_k_valid) != 0) return -1;
                np_hc_write<<<(size_t(B) * (D >> 2) + 255) / 256, 256, 0, ctx.compute_s>>>(dst_s, l.hc_attn_mix, l.hc_attn_write, d_mix, B, D);
                if (!on_gpu) {
                    NP_CUDA(cudaMemcpyAsync(hs, dst_s, size_t(B) * S * D * sizeof(float), cudaMemcpyDeviceToHost, ctx.compute_s));
                    NP_CUDA(cudaStreamSynchronize(ctx.compute_s));
                }
            }
            NP_CUDA(cudaStreamSynchronize(ctx.compute_s));
            st.trunk_ms += np_now_ms() - tp1;

            // Counting sort assignments by expert [0..511] (expert-major!)
            const double ts0 = np_now_ms();
            h_offsets.assign(E + 1, 0);
            const size_t n_assign = size_t(C) * K;
            for (size_t i = 0; i < n_assign; ++i) h_offsets[h_topk_ids[i] + 1]++;
            for (int e = 0; e < E; ++e) {
                h_active_mask[e] = (h_offsets[e + 1] > 0) ? 1 : 0;
                h_offsets[e + 1] += h_offsets[e];
            }
            std::vector<int32_t> cur_pos = h_offsets;
            for (int t = 0; t < C; ++t) {
                const size_t base = size_t(t) * K;
                for (int k = 0; k < K; ++k) {
                    int e = h_topk_ids[base + k];
                    int p = cur_pos[e]++;
                    h_tok_idx[p] = t;
                    h_wt_sorted[p] = h_topk_w[base + k];
                }
            }
            NP_CUDA(cudaMemcpyAsync(d_tok_idx,   h_tok_idx.data(),   n_assign * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.compute_s));
            NP_CUDA(cudaMemcpyAsync(d_wt_sorted, h_wt_sorted.data(), n_assign * sizeof(float),   cudaMemcpyHostToDevice, ctx.compute_s));
            NP_CUDA(cudaMemsetAsync(d_routed_out, 0, size_t(C) * L * sizeof(float), ctx.compute_s));
            st.moe_misc_ms += np_now_ms() - ts0;

            if (desc->begin_layer && C < 4096) {
                desc->begin_layer(desc->slab_user, l.moe_idx, h_active_mask.data(), st.n_chunks - 1);
            }

            // Double-buffered SSD -> H2D -> Dequant -> Expert-major cuBLAS GEMM
            const int n_slabs = (E + SLAB - 1) / SLAB;
            nemo_prefill_slab_req reqs[2] = {};
            int active_in_slab[2] = { 0, 0 };

            auto submit_slab_h2d = [&](int sidx, int buf) -> int {
                const int e0 = sidx * SLAB;
                const int ec = std::min(SLAB, E - e0);
                int n_act = 0;
                for (int e = e0; e < e0 + ec; ++e) if (h_offsets[e + 1] > h_offsets[e]) n_act++;
                active_in_slab[buf] = n_act;
                if (n_act == 0 && C < 4096) {
                    st.experts_skipped += ec;
                    reqs[buf].ring_slot = -1;
                    return 0;
                }
                const double tw0 = np_now_ms();
                if (desc->get_slab(desc->slab_user, l.moe_idx, e0, ec, &reqs[buf]) != 0) return -1;
                st.moe_wait_ssd_ms += np_now_ms() - tw0;
                st.experts_loaded += ec;

                const double th0 = np_now_ms();
                NP_CUDA(cudaStreamWaitEvent(ctx.copy_s, ev_comp[buf], 0));
                if (reqs[buf].interleaved) {
                    const size_t sz = size_t(ec) * NP_EXP_PAIR_BYTES;
                    ensure_pinned(reqs[buf].up_host, sz);
                    NP_CUDA(cudaMemcpyAsync(d_mxfp4_slab[buf], reqs[buf].up_host, sz, cudaMemcpyHostToDevice, ctx.copy_s));
                    st.h2d_bytes += sz;
                } else {
                    const size_t sz = size_t(ec) * NP_PROJ_BYTES;
                    ensure_pinned(reqs[buf].up_host, sz);
                    ensure_pinned(reqs[buf].down_host, sz);
                    NP_CUDA(cudaMemcpyAsync(d_mxfp4_slab[buf], reqs[buf].up_host, sz, cudaMemcpyHostToDevice, ctx.copy_s));
                    NP_CUDA(cudaMemcpyAsync(d_mxfp4_slab[buf] + sz, reqs[buf].down_host, sz, cudaMemcpyHostToDevice, ctx.copy_s));
                    st.h2d_bytes += sz * 2;
                }
                NP_CUDA(cudaEventRecord(ev_h2d[buf], ctx.copy_s));
                st.moe_h2d_ms += np_now_ms() - th0;
                return 0;
            };

            if (submit_slab_h2d(0, 0) != 0) return -1;
            for (int sidx = 0; sidx < n_slabs; ++sidx) {
                const int buf = sidx & 1;
                const int next_buf = buf ^ 1;
                if (sidx + 1 < n_slabs) {
                    if (submit_slab_h2d(sidx + 1, next_buf) != 0) return -1;
                }
                if (reqs[buf].ring_slot >= 0) {
                    NP_CUDA(cudaStreamWaitEvent(ctx.compute_s, ev_h2d[buf], 0));
                    const int e0 = sidx * SLAB;
                    const int ec = std::min(SLAB, E - e0);
                    const uint8_t * slab_ptr = d_mxfp4_slab[buf];

                    // Release host pinned slab once H2D finished
                    // (Safe: we wait ev_h2d on compute_s? Wait: host memory freed after copy_s completes!)
                    const size_t up_off_step   = reqs[buf].interleaved ? NP_EXP_PAIR_BYTES : NP_PROJ_BYTES;
                    const size_t down_base_off = reqs[buf].interleaved ? NP_PROJ_BYTES : (size_t(ec) * NP_PROJ_BYTES);
                    const size_t down_off_step = reqs[buf].interleaved ? NP_EXP_PAIR_BYTES : NP_PROJ_BYTES;

                    const int64_t exp_blocks = int64_t(L) * F / 32;
                    for (int pass_ud = 0; pass_ud < 2; ++pass_ud) {
                        // Actually we must keep `up` output per expert -> do per-expert up+down?
                        // Even better: dequant ALL ec `up` weights in one 331 GB/s kernel, wait: that overwrites!
                        // Do per-slab batch of up? No, just dequant `up[e]` -> GEMM -> `down[e]` -> GEMM?
                        // Dequant 1 expert = 24 us (2x slower launch)? NO, batch 16..32 experts into d_bf16_slab!
                        // Actually check: keeping `h` for ALL experts in slab? Too big!
                        // So dequant 1 expert UP (24 us) + GEMM UP (366 us) + dequant 1 expert DOWN (24 us) + GEMM DOWN (366 us)
                        // Dequant overhead across 14,336 experts = 0.69 s (tiny!).
                        break;
                    }
                    const double tdq0 = np_now_ms();
                    for (int ei = 0; ei < ec; ++ei) {
                        const int e = e0 + ei;
                        const int p_start = h_offsets[e];
                        const int m_e = h_offsets[e + 1] - p_start;
                        if (m_e == 0) continue;

                        __nv_bfloat16 * d_w_up   = d_bf16_slab;
                        __nv_bfloat16 * d_w_down = (bf16_slab_bytes >= size_t(L) * F * 4) ? (d_bf16_slab + size_t(L) * F) : d_bf16_slab;

                        // Dequant UP and DOWN (if slab fits both, run back-to-back!)
                        np_dequant_mxfp4_bf16<<<(exp_blocks + 255) / 256, 256, 0, ctx.compute_s>>>(
                            slab_ptr + size_t(ei) * up_off_step, d_w_up, exp_blocks);
                        if (d_w_down != d_w_up) {
                            np_dequant_mxfp4_bf16<<<(exp_blocks + 255) / 256, 256, 0, ctx.compute_s>>>(
                                slab_ptr + down_base_off + size_t(ei) * down_off_step, d_w_down, exp_blocks);
                        }

                        for (int m0 = 0; m0 < m_e; m0 += M_TILE) {
                            const int mt = std::min(M_TILE, m_e - m0);
                            const int32_t * ids_p = d_tok_idx + p_start + m0;
                            const float   * ws_p  = d_wt_sorted + p_start + m0;

                            np_gather_bf16<<<((size_t(mt) * (L >> 3)) + 255) / 256, 256, 0, ctx.compute_s>>>(d_latent_bf16, ids_p, d_xe, mt, L);
                            if (ctx.mm_bf16_out_bf16(d_w_up, d_xe, d_he, mt, L, F) != 0) return -1;
                            np_relu_sqr_clamp_inplace_bf16<<<(size_t(mt) * F + 255) / 256, 256, 0, ctx.compute_s>>>(d_he, size_t(mt) * F, desc->relu_clamp);
                            if (d_w_down == d_w_up && m0 == 0) {
                                np_dequant_mxfp4_bf16<<<(exp_blocks + 255) / 256, 256, 0, ctx.compute_s>>>(
                                    slab_ptr + down_base_off + size_t(ei) * down_off_step, d_w_down, exp_blocks);
                            }
                            if (ctx.mm_bf16_out_f32(d_w_down, 0, d_he, d_ye, mt, F, L) != 0) return -1;
                            np_scatter_add_f32<<<((size_t(mt) * (L >> 2)) + 255) / 256, 256, 0, ctx.compute_s>>>(d_ye, ids_p, ws_p, d_routed_out, mt, L);
                        }
                    }
                    NP_CUDA(cudaEventRecord(ev_comp[buf], ctx.compute_s));
                    NP_CUDA(cudaEventSynchronize(ev_h2d[buf]));
                    desc->rel_slab(desc->slab_user, reqs[buf].ring_slot);
                    reqs[buf].ring_slot = -1;
                    st.moe_gemm_ms += np_now_ms() - tdq0;
                }
            }
            const double tsync0 = np_now_ms();
            NP_CUDA(cudaStreamSynchronize(ctx.compute_s));
            st.moe_gemm_ms += np_now_ms() - tsync0;

            // MoE layer Pass 2: shared expert + rms_norm(routed_out) -> latent_up + HC ffn write
            const double tp2 = np_now_ms();
            const void * d_sh_up_ptr = l.ffn_up_shexp;
            const void * d_sh_dn_ptr = l.ffn_down_shexp;
            const void * d_lat_up_ptr = l.ffn_latent_up;
            {
                uint8_t * stg = reinterpret_cast<uint8_t *>(d_bf16_slab);
                size_t stg_off = 0;
                auto stage_w = [&](const void * src, bool is_host, size_t bytes, const void * & dst) {
                    if (!is_host) { dst = src; return; }
                    if (stg_off + bytes <= bf16_slab_bytes) {
                        cudaMemcpyAsync(stg + stg_off, src, bytes, cudaMemcpyHostToDevice, ctx.compute_s);
                        dst = stg + stg_off;
                        stg_off += bytes;
                    }
                };
                stage_w(l.ffn_up_shexp,    (l.host_mask & (1u << 2)) != 0, size_t(D) * F * (l.sh_up_f32 ? 4 : 2),   d_sh_up_ptr);
                stage_w(l.ffn_down_shexp,  (l.host_mask & (1u << 3)) != 0, size_t(D) * F * (l.sh_down_f32 ? 4 : 2), d_sh_dn_ptr);
                stage_w(l.ffn_latent_up,   (l.host_mask & (1u << 5)) != 0, size_t(D) * L * (l.lat_up_f32 ? 4 : 2),  d_lat_up_ptr);
            }
            np_rmsnorm_inplace<<<C, 256, 0, ctx.compute_s>>>(d_routed_out, l.ffn_routed_norm, L, desc->rms_eps);
            for (int t0 = 0; t0 < C; t0 += B_max) {
                const int B = std::min(B_max, C - t0);
                const bool on_gpu = (t0 + B <= gpu_stream_tokens);
                float * hs = on_gpu ? nullptr : h_stream_row(t0);
                float * dst_s = on_gpu ? (d_streams_full + size_t(t0) * S * D) : d_streams_t;
                if (!on_gpu) {
                    NP_CUDA(cudaMemcpyAsync(dst_s, hs, size_t(B) * S * D * sizeof(float), cudaMemcpyHostToDevice, ctx.compute_s));
                }
                pt0();
                np_hc_read_rmsnorm<<<B, 256, 0, ctx.compute_s>>>(dst_s, l.hc_ffn_read, l.ffn_norm, d_cur, D, desc->rms_eps);
                // shared = shexp(d_cur)
                if (ctx.mm_f32(d_sh_up_ptr, l.sh_up_f32, d_cur, d_ffn_h, B, D, F) != 0) return -1;
                int64_t nh = int64_t(B) * F;
                if (l.sh_down_f32) {
                    np_relu_sqr_clamp_f32<<<(nh + 255) / 256, 256, 0, ctx.compute_s>>>(d_ffn_h, nh, desc->relu_clamp);
                    if (ctx.mm_f32(d_sh_dn_ptr, 1, d_ffn_h, d_out_tmp, B, F, D) != 0) return -1;
                } else {
                    np_relu_sqr_clamp_bf16<<<(nh + 255) / 256, 256, 0, ctx.compute_s>>>(d_ffn_h, d_ffn_h_bf16, nh, desc->relu_clamp);
                    if (ctx.mm_bf16_out_f32(d_sh_dn_ptr, 0, d_ffn_h_bf16, d_out_tmp, B, F, D) != 0) return -1;
                }
                // d_mix = latent_up(routed_out)
                if (ctx.mm_f32(d_lat_up_ptr, l.lat_up_f32, d_routed_out + size_t(t0) * L, d_mix, B, L, D) != 0) return -1;
                np_add_f32<<<(size_t(B) * D + 255) / 256, 256, 0, ctx.compute_s>>>(d_out_tmp, d_mix, size_t(B) * D);
                np_hc_write<<<(size_t(B) * (D >> 2) + 255) / 256, 256, 0, ctx.compute_s>>>(dst_s, l.hc_ffn_mix, l.hc_ffn_write, d_out_tmp, B, D);
                pt1(prof_moe_dense);
                if (!on_gpu) {
                    NP_CUDA(cudaMemcpyAsync(hs, dst_s, size_t(B) * S * D * sizeof(float), cudaMemcpyDeviceToHost, ctx.compute_s));
                    NP_CUDA(cudaStreamSynchronize(ctx.compute_s));
                }
            }
            if (gpu_stream_tokens > 0) NP_CUDA(cudaStreamSynchronize(ctx.compute_s));
            st.trunk_ms += np_now_ms() - tp2;
            if (std::getenv("BEL_NEMO_PF_DBG")) {
                fprintf(stderr, "DBG il=%2d (moe) ids=[", il);
                for (int k = 0; k < K; ++k) fprintf(stderr, "%s%d", k?",":"", h_topk_ids[k]);
                fprintf(stderr, "]\n");
            }
        }

        // Compute output logits for any requested output tokens inside this chunk
        if (desc->n_out > 0 && desc->logits_out && desc->output_weight) {
            const double th0 = np_now_ms();
            float * d_logits_out = nullptr;
            for (int oi = 0; oi < desc->n_out; ++oi) {
                const int idx = desc->out_tok_idxs ? desc->out_tok_idxs[oi] : (T_total - 1);
                if (idx < chunk_p0 || idx >= chunk_p0 + C) continue;
                if (!d_logits_out) NP_CUDA(cudaMalloc(&d_logits_out, size_t(desc->n_vocab) * sizeof(float)));
                const int local_idx = idx - chunk_p0;
                const bool on_gpu = (local_idx < gpu_stream_tokens);
                const float * src_s = on_gpu ? (d_streams_full + size_t(local_idx) * S * D)
                                             : d_streams_t;
                if (!on_gpu) {
                    const float * hs = h_stream_row(local_idx);
                    NP_CUDA(cudaMemcpyAsync(d_streams_t, hs, size_t(S) * D * sizeof(float), cudaMemcpyHostToDevice, ctx.compute_s));
                }
                np_hc_read_rmsnorm<<<1, 256, 0, ctx.compute_s>>>(src_s, desc->hc_head_read, desc->output_norm, d_cur, D, desc->rms_eps);
                if (desc->output_host && !desc->output_f32) {
                    // 6-thread AVX2 CPU BF16 GEMV directly on host output.weight (~40 ms vs ~900 ms!).
                    std::vector<float> h_cur(D);
                    NP_CUDA(cudaMemcpyAsync(h_cur.data(), d_cur, size_t(D) * sizeof(float), cudaMemcpyDeviceToHost, ctx.compute_s));
                    NP_CUDA(cudaStreamSynchronize(ctx.compute_s));
                    const uint16_t * w_bf16 = reinterpret_cast<const uint16_t *>(desc->output_weight);
                    const float * hc = h_cur.data();
                    float * out_row = desc->logits_out + size_t(oi) * desc->n_vocab;
                    const int n_thr = 6;
                    std::vector<std::thread> ths;
                    ths.reserve(n_thr);
                    for (int ti = 0; ti < n_thr; ++ti) {
                        const int r0 = (int) (int64_t(desc->n_vocab) * ti / n_thr);
                        const int r1 = (int) (int64_t(desc->n_vocab) * (ti + 1) / n_thr);
                        ths.emplace_back([w_bf16, hc, out_row, D, r0, r1]() {
#if defined(__x86_64__)
                            np_bf16_gemv_rows_avx2(w_bf16, hc, out_row, D, r0, r1);
#else
                            for (int r = r0; r < r1; ++r) {
                                const uint16_t * wr = w_bf16 + size_t(r) * D;
                                float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                                for (int c = 0; c < D; c += 4) {
                                    uint32_t u0 = uint32_t(wr[c + 0]) << 16;
                                    uint32_t u1 = uint32_t(wr[c + 1]) << 16;
                                    uint32_t u2 = uint32_t(wr[c + 2]) << 16;
                                    uint32_t u3 = uint32_t(wr[c + 3]) << 16;
                                    float f0, f1, f2, f3;
                                    std::memcpy(&f0, &u0, 4); std::memcpy(&f1, &u1, 4);
                                    std::memcpy(&f2, &u2, 4); std::memcpy(&f3, &u3, 4);
                                    a0 += f0 * hc[c + 0]; a1 += f1 * hc[c + 1];
                                    a2 += f2 * hc[c + 2]; a3 += f3 * hc[c + 3];
                                }
                                out_row[r] = (a0 + a1) + (a2 + a3);
                            }
#endif
                        });
                    }
                    for (auto & th : ths) th.join();
                    continue;
                }
                if (desc->output_host) {
                    // Stream host output.weight rows through d_bf16_slab (zero extra VRAM)
                    const size_t elem_b = desc->output_f32 ? 4 : 2;
                    const size_t row_b = size_t(D) * elem_b;
                    const int chunk_rows = std::max(1, int(bf16_slab_bytes / row_b));
                    for (int r0 = 0; r0 < desc->n_vocab; r0 += chunk_rows) {
                        const int rc = std::min(chunk_rows, desc->n_vocab - r0);
                        const uint8_t * src_r = reinterpret_cast<const uint8_t *>(desc->output_weight) + size_t(r0) * row_b;
                        NP_CUDA(cudaMemcpyAsync(d_bf16_slab, src_r, size_t(rc) * row_b, cudaMemcpyHostToDevice, ctx.compute_s));
                        if (ctx.mm_f32(d_bf16_slab, desc->output_f32, d_cur, d_logits_out + r0, 1, D, rc) != 0) {
                            cudaFree(d_logits_out);
                            return -1;
                        }
                    }
                } else {
                    if (ctx.mm_f32(desc->output_weight, desc->output_f32, d_cur, d_logits_out, 1, D, desc->n_vocab) != 0) {
                        cudaFree(d_logits_out);
                        return -1;
                    }
                }
                NP_CUDA(cudaMemcpyAsync(desc->logits_out + size_t(oi) * desc->n_vocab, d_logits_out, size_t(desc->n_vocab) * sizeof(float), cudaMemcpyDeviceToHost, ctx.compute_s));
                NP_CUDA(cudaStreamSynchronize(ctx.compute_s));
            }
            if (d_logits_out) cudaFree(d_logits_out);
            st.head_ms += np_now_ms() - th0;
        }
    }

    // Cleanup
    if (do_prof) {
        fprintf(stderr, "nemo-prefill-prof: gdp_mm=%.1f gdp_conv=%.1f gdp_gdn=%.1f mqa_mm=%.1f idx_mm=%.1f idx_comb=%.1f idx_topk=%.1f mqa_attn=%.1f moe_dense=%.1f dense_ffn=%.1f\n",
            prof_gdp_mm, prof_gdp_conv, prof_gdp_gdn, prof_mqa_mm, prof_mqa_idx_mm, prof_mqa_idx_comb, prof_mqa_idx_topk, prof_mqa_attn, prof_moe_dense, prof_dense_ffn);
        fflush(stderr);
    }
    cudaEventDestroy(ev_t0); cudaEventDestroy(ev_t1);
    for (const auto & r : reg_ptrs) cudaHostUnregister(r.ptr);
    cudaEventDestroy(ev_h2d[0]); cudaEventDestroy(ev_h2d[1]);
    cudaEventDestroy(ev_comp[0]); cudaEventDestroy(ev_comp[1]);
    if (d_idx_k_bf16) cudaFree(d_idx_k_bf16);
    if (d_idx_scores) cudaFree(d_idx_scores);
    for (int h = 0; h < 4; ++h) if (d_idx_dots[h]) cudaFree(d_idx_dots[h]);
    cudaFree(d_idx_q_bf16); cudaFree(d_idx_topk);
    cudaFree(d_ye); cudaFree(d_he); cudaFree(d_xe);
    cudaFree(d_wt_sorted); cudaFree(d_tok_idx); cudaFree(d_topk_w_t); cudaFree(d_topk_ids_t);
    cudaFree(d_routed_out); cudaFree(d_latent_bf16);
    cudaFree(d_gdp_b); cudaFree(d_gdp_a); cudaFree(d_gdp_v); cudaFree(d_gdp_k); cudaFree(d_gdp_q);
    cudaFree(d_logits_t); cudaFree(d_out_tmp); cudaFree(d_ffn_h_bf16); cudaFree(d_ffn_h);
    cudaFree(d_mix); cudaFree(d_short); cudaFree(d_cur_bf16); cudaFree(d_cur);
    if (h_streams_buf) free(h_streams_buf);
    if (d_streams_full) cudaFree(d_streams_full);
    if (d_streams_t) cudaFree(d_streams_t);
    if (free_bf16_slab) cudaFree(d_bf16_slab);
    if (free_slab0) cudaFree(d_mxfp4_slab[0]);
    if (free_slab1) cudaFree(d_mxfp4_slab[1]);
    if (ctx.d_bf16_tmp) cudaFree(ctx.d_bf16_tmp);
    if (ctx.own_copy_s) cudaStreamDestroy(ctx.copy_s);
    if (ctx.own_blas) cublasDestroy(ctx.blas);

    st.total_ms = np_now_ms() - t_all0;
    return 0;
}
