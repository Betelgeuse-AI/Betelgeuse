#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

static constexpr int IDX_INF_D     = 128;
static constexpr int IDX_INF_H     = 4;
static constexpr int IDX_INF_WORDS = 24;
static constexpr int IDX_INF_RADIX_BLOCKS = 64;
static constexpr int IDX_INF_RADIX_BINS   = 256;

using idx_inf_append_cb_t = int32_t (*)(
        void * self_void, int32_t il, int32_t slot, const float * k_cur_f32,
        const float ** out_d_mu,
        const uint32_t ** out_d_c1, const uint32_t ** out_d_m1,
        const uint32_t ** out_h_c1, const uint32_t ** out_h_m1,
        const uint32_t ** out_h_c2, const uint16_t ** out_h_e2,
        int32_t * out_gpu_rows, int32_t * out_ctx_cap);

using idx_inf_verify_cb_t = int32_t (*)(
        void * self_void, int32_t il, int32_t n_kv, int32_t topk,
        const float * q_f32, const float * w_f32,
        const int32_t * cert_idxs, const float * cert_scores, int32_t n_cert,
        const int32_t * bnd_idxs, int32_t n_bnd,
        int32_t * out_topk);

using idx_inf_stats_cb_t = void (*)(
        void * self_void, int32_t is_fallback, int32_t n_cands,
        int32_t n_cert, int32_t n_bnd, double op_ms);

struct idx_inf_op_cbs {
    idx_inf_append_cb_t append;
    idx_inf_verify_cb_t verify;
    idx_inf_stats_cb_t  record_stats;
};

__device__ __forceinline__ uint32_t idx_f_to_ord(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ float idx_ord_to_f(uint32_t o) {
    const uint32_t mask = ((o >> 31) - 1u) | 0x80000000u;
    return __uint_as_float(o ^ mask);
}

__device__ __forceinline__ void idx_dot4_group4(
        uint32_t w24, int d0,
        const float * q0, const float * q1, const float * q2, const float * q3,
        float & d_0, float & d_1, float & d_2, float & d_3) {
    const float v0 = float(int(w24 & 0x3fu) - 31);
    const float v1 = float(int((w24 >> 6) & 0x3fu) - 31);
    const float v2 = float(int((w24 >> 12) & 0x3fu) - 31);
    const float v3 = float(int((w24 >> 18) & 0x3fu) - 31);
    d_0 = fmaf(q0[d0 + 0], v0, fmaf(q0[d0 + 1], v1, fmaf(q0[d0 + 2], v2, fmaf(q0[d0 + 3], v3, d_0))));
    d_1 = fmaf(q1[d0 + 0], v0, fmaf(q1[d0 + 1], v1, fmaf(q1[d0 + 2], v2, fmaf(q1[d0 + 3], v3, d_1))));
    d_2 = fmaf(q2[d0 + 0], v0, fmaf(q2[d0 + 1], v1, fmaf(q2[d0 + 2], v2, fmaf(q2[d0 + 3], v3, d_2))));
    d_3 = fmaf(q3[d0 + 0], v0, fmaf(q3[d0 + 1], v1, fmaf(q3[d0 + 2], v2, fmaf(q3[d0 + 3], v3, d_3))));
}

// Stage 1: stream SoA-32 6-bit codes from VRAM (rows < gpu_rows) and mapped host tail (rows >= gpu_rows).
__global__ __launch_bounds__(256, 2) void idx_inf_stage1_kernel(
        const float * __restrict__ q,
        const float * __restrict__ w,
        const float * __restrict__ mu,
        const __half * __restrict__ mask_f16,
        const uint32_t * __restrict__ d_c1,
        const uint32_t * __restrict__ d_m1,
        const uint32_t * __restrict__ h_c1,
        const uint32_t * __restrict__ h_m1,
        float * __restrict__ out_lb,
        float * __restrict__ out_ub,
        int32_t gpu_rows,
        int32_t n_kv) {
    __shared__ float sq[IDX_INF_H][IDX_INF_D];
    __shared__ float sw[IDX_INF_H];
    __shared__ float sqn[IDX_INF_H];
    __shared__ float smu_dot[IDX_INF_H];
    __shared__ float smu_norm;

    const int tid = threadIdx.x;
    for (int i = tid; i < IDX_INF_H * IDX_INF_D; i += blockDim.x) {
        sq[i / IDX_INF_D][i % IDX_INF_D] = q[i];
    }
    if (tid < IDX_INF_H) sw[tid] = w[tid];
    __syncthreads();
    if (tid < IDX_INF_H) {
        float n2 = 0.0f, md = 0.0f;
        for (int d = 0; d < IDX_INF_D; ++d) {
            const float qv = sq[tid][d];
            n2 = fmaf(qv, qv, n2);
            md = fmaf(qv, mu[d], md);
        }
        sqn[tid] = sqrtf(n2);
        smu_dot[tid] = md;
    }
    if (tid == 0) {
        float mn2 = 0.0f;
        for (int d = 0; d < IDX_INF_D; ++d) mn2 = fmaf(mu[d], mu[d], mn2);
        smu_norm = sqrtf(mn2);
    }
    __syncthreads();

    const int32_t stride = gridDim.x * blockDim.x;
    const float w0 = sw[0], w1 = sw[1], w2 = sw[2], w3 = sw[3];
    const float qn0 = sqn[0], qn1 = sqn[1], qn2 = sqn[2], qn3 = sqn[3];
    const float md0 = smu_dot[0], md1 = smu_dot[1], md2 = smu_dot[2], md3 = smu_dot[3];
    const float eps_c = 5e-5f * (smu_norm + 16.0f);

    for (int32_t j = int32_t(blockIdx.x * blockDim.x) + tid; j < n_kv; j += stride) {
        const float mv = __half2float(mask_f16[j]);
        if (!isfinite(mv)) {
            out_lb[j] = -INFINITY;
            out_ub[j] = -INFINITY;
            continue;
        }
        const uint32_t * cbase = nullptr;
        uint32_t meta = 0;
        if (j < gpu_rows) {
            const int32_t t = j >> 5;
            const int32_t o = j & 31;
            cbase = d_c1 + size_t(t) * IDX_INF_WORDS * 32ULL + size_t(o);
            meta = d_m1[j];
        } else {
            const int32_t hj = j - gpu_rows;
            const int32_t t = hj >> 5;
            const int32_t o = hj & 31;
            cbase = h_c1 + size_t(t) * IDX_INF_WORDS * 32ULL + size_t(o);
            meta = h_m1[hj];
        }
        const float sc1 = __half2float(__ushort_as_half(uint16_t(meta & 0xffffu)));
        const float err1 = __half2float(__ushort_as_half(uint16_t(meta >> 16)));
        if (!isfinite(err1) || !isfinite(sc1) || sc1 <= 0.0f) {
            out_lb[j] = -INFINITY;
            out_ub[j] = INFINITY;
            continue;
        }

        float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
#pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            const uint32_t a = cbase[size_t(blk * 3 + 0) * 32ULL];
            const uint32_t b = cbase[size_t(blk * 3 + 1) * 32ULL];
            const uint32_t c = cbase[size_t(blk * 3 + 2) * 32ULL];
            const int d0 = blk * 16;
            idx_dot4_group4(a & 0xffffffu,                       d0 +  0, sq[0], sq[1], sq[2], sq[3], dot0, dot1, dot2, dot3);
            idx_dot4_group4((a >> 24) | ((b & 0xffffu) << 8),    d0 +  4, sq[0], sq[1], sq[2], sq[3], dot0, dot1, dot2, dot3);
            idx_dot4_group4((b >> 16) | ((c & 0xffu) << 16),     d0 +  8, sq[0], sq[1], sq[2], sq[3], dot0, dot1, dot2, dot3);
            idx_dot4_group4(c >> 8,                              d0 + 12, sq[0], sq[1], sq[2], sq[3], dot0, dot1, dot2, dot3);
        }
        const float d_est0 = fmaf(dot0, sc1, md0);
        const float d_est1 = fmaf(dot1, sc1, md1);
        const float d_est2 = fmaf(dot2, sc1, md2);
        const float d_est3 = fmaf(dot3, sc1, md3);
        const float r_base = 1.0002f * err1 + eps_c;
        const float r0 = qn0 * r_base, r1 = qn1 * r_base, r2 = qn2 * r_base, r3 = qn3 * r_base;

        float lb = mv, ub = mv;
        lb += (w0 >= 0.0f) ? w0 * fmaxf(0.0f, d_est0 - r0) : w0 * fmaxf(0.0f, d_est0 + r0);
        ub += (w0 >= 0.0f) ? w0 * fmaxf(0.0f, d_est0 + r0) : w0 * fmaxf(0.0f, d_est0 - r0);
        lb += (w1 >= 0.0f) ? w1 * fmaxf(0.0f, d_est1 - r1) : w1 * fmaxf(0.0f, d_est1 + r1);
        ub += (w1 >= 0.0f) ? w1 * fmaxf(0.0f, d_est1 + r1) : w1 * fmaxf(0.0f, d_est1 - r1);
        lb += (w2 >= 0.0f) ? w2 * fmaxf(0.0f, d_est2 - r2) : w2 * fmaxf(0.0f, d_est2 + r2);
        ub += (w2 >= 0.0f) ? w2 * fmaxf(0.0f, d_est2 + r2) : w2 * fmaxf(0.0f, d_est2 - r2);
        lb += (w3 >= 0.0f) ? w3 * fmaxf(0.0f, d_est3 - r3) : w3 * fmaxf(0.0f, d_est3 + r3);
        ub += (w3 >= 0.0f) ? w3 * fmaxf(0.0f, d_est3 + r3) : w3 * fmaxf(0.0f, d_est3 - r3);
        out_lb[j] = lb;
        out_ub[j] = ub;
    }
}

struct alignas(64) idx_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int32_t  rank;
};

__global__ void idx_radix_init_k(idx_radix_state * st, int32_t k) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        st->prefix = 0;
        st->prefix_mask = 0;
        st->rank = k;
    }
}

__global__ void idx_radix_hist_k(
        const float * __restrict__ src,
        const idx_radix_state * __restrict__ st,
        int32_t * __restrict__ hists,
        int32_t n, int32_t n_blocks, int shift) {
    __shared__ int32_t h[IDX_INF_RADIX_BINS];
    const int tid = threadIdx.x;
    h[tid] = 0;
    __syncthreads();
    const uint32_t prefix = st->prefix;
    const uint32_t pmask  = st->prefix_mask;
    const int32_t stride = n_blocks * blockDim.x;
    for (int32_t i = int32_t(blockIdx.x * blockDim.x) + tid; i < n; i += stride) {
        const uint32_t key = idx_f_to_ord(src[i]);
        if ((key & pmask) == prefix) {
            atomicAdd(&h[(key >> shift) & 255u], 1);
        }
    }
    __syncthreads();
    hists[size_t(blockIdx.x) * IDX_INF_RADIX_BINS + tid] = h[tid];
}

__global__ void idx_radix_sel_k(
        const int32_t * __restrict__ hists,
        idx_radix_state * __restrict__ st,
        int32_t n_blocks, int shift) {
    __shared__ int32_t h[IDX_INF_RADIX_BINS];
    const int tid = threadIdx.x;
    int32_t sum = 0;
    for (int b = 0; b < n_blocks; ++b) sum += hists[b * IDX_INF_RADIX_BINS + tid];
    h[tid] = sum;
    __syncthreads();
    if (tid == 0) {
        idx_radix_state s = *st;
        int bin = 255;
        while (bin > 0 && h[bin] < s.rank) {
            s.rank -= h[bin--];
        }
        s.prefix |= uint32_t(bin) << shift;
        s.prefix_mask |= uint32_t(255u) << shift;
        *st = s;
    }
}

__global__ void idx_radix_extract_k(const idx_radix_state * __restrict__ st, float * __restrict__ out_thr) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out_thr = idx_ord_to_f(st->prefix);
    }
}

static void idx_select_kth_largest(
        const float * d_src, int32_t n, int32_t k,
        idx_radix_state * d_state, int32_t * d_hists, float * d_out_thr,
        cudaStream_t stream) {
    const int32_t nb = std::min<int32_t>(IDX_INF_RADIX_BLOCKS, std::max<int32_t>(1, (n + 1023) / 1024));
    idx_radix_init_k<<<1, 1, 0, stream>>>(d_state, k);
    for (int shift = 24; shift >= 0; shift -= 8) {
        idx_radix_hist_k<<<nb, 256, 0, stream>>>(d_src, d_state, d_hists, n, nb, shift);
        idx_radix_sel_k<<<1, 256, 0, stream>>>(d_hists, d_state, nb, shift);
    }
    idx_radix_extract_k<<<1, 1, 0, stream>>>(d_state, d_out_thr);
}

__global__ void idx_compact_stage1_k(
        const float * __restrict__ lb1,
        const float * __restrict__ ub1,
        const __half * __restrict__ mask_f16,
        const float * __restrict__ d_tau1,
        int32_t * __restrict__ out_cand,
        int32_t * __restrict__ out_cnt,
        int32_t cand_cap,
        int32_t n_kv) {
    const float tau = *d_tau1;
    const int32_t stride = gridDim.x * blockDim.x;
    for (int32_t j = int32_t(blockIdx.x * blockDim.x) + threadIdx.x; j < n_kv; j += stride) {
        const bool keep = isfinite(__half2float(mask_f16[j])) && (ub1[j] >= tau) && (lb1[j] > -INFINITY || ub1[j] == INFINITY);
        const unsigned m = __ballot_sync(0xffffffffu, keep);
        const int lane = threadIdx.x & 31;
        if (m) {
            int base = 0;
            if (lane == 0) base = atomicAdd(out_cnt, __popc(m));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (keep) {
                const int pos = base + __popc(m & ((1u << lane) - 1u));
                if (pos < cand_cap) out_cand[pos] = j;
            }
        }
    }
}

__global__ void idx_compact_all_unmasked_k(
        const __half * __restrict__ mask_f16,
        int32_t * __restrict__ out_cand,
        int32_t * __restrict__ out_cnt,
        int32_t cand_cap,
        int32_t n_kv) {
    const int32_t stride = gridDim.x * blockDim.x;
    for (int32_t j = int32_t(blockIdx.x * blockDim.x) + threadIdx.x; j < n_kv; j += stride) {
        const bool keep = isfinite(__half2float(mask_f16[j]));
        const unsigned m = __ballot_sync(0xffffffffu, keep);
        const int lane = threadIdx.x & 31;
        if (m) {
            int base = 0;
            if (lane == 0) base = atomicAdd(out_cnt, __popc(m));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (keep) {
                const int pos = base + __popc(m & ((1u << lane) - 1u));
                if (pos < cand_cap) out_cand[pos] = j;
            }
        }
    }
}

// Stage 2: refine candidates with 6b residual from mapped host RAM -> exact 12b (lb2, ub2).
__global__ __launch_bounds__(256, 2) void idx_inf_stage2_kernel(
        const float * __restrict__ q,
        const float * __restrict__ w,
        const float * __restrict__ mu,
        const __half * __restrict__ mask_f16,
        const int32_t * __restrict__ cands,
        int32_t n_cands,
        const uint32_t * __restrict__ d_c1,
        const uint32_t * __restrict__ d_m1,
        const uint32_t * __restrict__ h_c1,
        const uint32_t * __restrict__ h_m1,
        const uint32_t * __restrict__ h_c2,
        const uint16_t * __restrict__ h_e2,
        float * __restrict__ out_lb2,
        float * __restrict__ out_ub2,
        int32_t gpu_rows) {
    __shared__ float sq[IDX_INF_H][IDX_INF_D];
    __shared__ float sw[IDX_INF_H];
    __shared__ float sqn[IDX_INF_H];
    __shared__ float smu_dot[IDX_INF_H];
    __shared__ float smu_norm;

    const int tid = threadIdx.x;
    for (int i = tid; i < IDX_INF_H * IDX_INF_D; i += blockDim.x) {
        sq[i / IDX_INF_D][i % IDX_INF_D] = q[i];
    }
    if (tid < IDX_INF_H) sw[tid] = w[tid];
    __syncthreads();
    if (tid < IDX_INF_H) {
        float n2 = 0.0f, md = 0.0f;
        for (int d = 0; d < IDX_INF_D; ++d) {
            n2 = fmaf(sq[tid][d], sq[tid][d], n2);
            md = fmaf(sq[tid][d], mu[d], md);
        }
        sqn[tid] = sqrtf(n2);
        smu_dot[tid] = md;
    }
    if (tid == 0) {
        float mn2 = 0.0f;
        for (int d = 0; d < IDX_INF_D; ++d) mn2 = fmaf(mu[d], mu[d], mn2);
        smu_norm = sqrtf(mn2);
    }
    __syncthreads();

    const float w0 = sw[0], w1 = sw[1], w2 = sw[2], w3 = sw[3];
    const float qn0 = sqn[0], qn1 = sqn[1], qn2 = sqn[2], qn3 = sqn[3];
    const float md0 = smu_dot[0], md1 = smu_dot[1], md2 = smu_dot[2], md3 = smu_dot[3];
    const float eps_c = 5e-5f * (smu_norm + 16.0f);

    const int32_t stride = gridDim.x * blockDim.x;
    for (int32_t ci = int32_t(blockIdx.x * blockDim.x) + tid; ci < n_cands; ci += stride) {
        const int32_t j = cands[ci];
        const float mv = __half2float(mask_f16[j]);
        if (!isfinite(mv)) {
            out_lb2[ci] = -INFINITY;
            out_ub2[ci] = -INFINITY;
            continue;
        }
        const uint32_t * c1base = nullptr;
        uint32_t meta = 0;
        if (j < gpu_rows) {
            const int32_t t = j >> 5;
            const int32_t o = j & 31;
            c1base = d_c1 + size_t(t) * IDX_INF_WORDS * 32ULL + size_t(o);
            meta = d_m1[j];
        } else {
            const int32_t hj = j - gpu_rows;
            const int32_t t = hj >> 5;
            const int32_t o = hj & 31;
            c1base = h_c1 + size_t(t) * IDX_INF_WORDS * 32ULL + size_t(o);
            meta = h_m1[hj];
        }
        const float sc1 = __half2float(__ushort_as_half(uint16_t(meta & 0xffffu)));
        const float err2 = __half2float(__ushort_as_half(h_e2[j]));
        if (!isfinite(err2) || !isfinite(sc1) || sc1 <= 0.0f) {
            out_lb2[ci] = -INFINITY;
            out_ub2[ci] = INFINITY;
            continue;
        }
        const uint32_t * c2base = h_c2 + size_t(j) * IDX_INF_WORDS;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float d2_0 = 0.0f, d2_1 = 0.0f, d2_2 = 0.0f, d2_3 = 0.0f;
#pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            const uint32_t a1 = c1base[size_t(blk * 3 + 0) * 32ULL];
            const uint32_t b1 = c1base[size_t(blk * 3 + 1) * 32ULL];
            const uint32_t c1 = c1base[size_t(blk * 3 + 2) * 32ULL];
            const uint32_t a2 = c2base[blk * 3 + 0];
            const uint32_t b2 = c2base[blk * 3 + 1];
            const uint32_t c2 = c2base[blk * 3 + 2];
            const int d0 = blk * 16;
            idx_dot4_group4(a1 & 0xffffffu,                    d0 +  0, sq[0], sq[1], sq[2], sq[3], d1_0, d1_1, d1_2, d1_3);
            idx_dot4_group4((a1 >> 24) | ((b1 & 0xffffu) << 8), d0 +  4, sq[0], sq[1], sq[2], sq[3], d1_0, d1_1, d1_2, d1_3);
            idx_dot4_group4((b1 >> 16) | ((c1 & 0xffu) << 16),  d0 +  8, sq[0], sq[1], sq[2], sq[3], d1_0, d1_1, d1_2, d1_3);
            idx_dot4_group4(c1 >> 8,                           d0 + 12, sq[0], sq[1], sq[2], sq[3], d1_0, d1_1, d1_2, d1_3);
            idx_dot4_group4(a2 & 0xffffffu,                    d0 +  0, sq[0], sq[1], sq[2], sq[3], d2_0, d2_1, d2_2, d2_3);
            idx_dot4_group4((a2 >> 24) | ((b2 & 0xffffu) << 8), d0 +  4, sq[0], sq[1], sq[2], sq[3], d2_0, d2_1, d2_2, d2_3);
            idx_dot4_group4((b2 >> 16) | ((c2 & 0xffu) << 16),  d0 +  8, sq[0], sq[1], sq[2], sq[3], d2_0, d2_1, d2_2, d2_3);
            idx_dot4_group4(c2 >> 8,                           d0 + 12, sq[0], sq[1], sq[2], sq[3], d2_0, d2_1, d2_2, d2_3);
        }
        const float sc2 = sc1 * (1.0f / 62.0f);
        const float e0 = fmaf(d2_0, sc2, fmaf(d1_0, sc1, md0));
        const float e1 = fmaf(d2_1, sc2, fmaf(d1_1, sc1, md1));
        const float e2 = fmaf(d2_2, sc2, fmaf(d1_2, sc1, md2));
        const float e3 = fmaf(d2_3, sc2, fmaf(d1_3, sc1, md3));
        const float r_base = 1.0002f * err2 + eps_c;
        const float r0 = qn0 * r_base, r1 = qn1 * r_base, r2 = qn2 * r_base, r3 = qn3 * r_base;

        float lb = mv, ub = mv;
        lb += (w0 >= 0.0f) ? w0 * fmaxf(0.0f, e0 - r0) : w0 * fmaxf(0.0f, e0 + r0);
        ub += (w0 >= 0.0f) ? w0 * fmaxf(0.0f, e0 + r0) : w0 * fmaxf(0.0f, e0 - r0);
        lb += (w1 >= 0.0f) ? w1 * fmaxf(0.0f, e1 - r1) : w1 * fmaxf(0.0f, e1 + r1);
        ub += (w1 >= 0.0f) ? w1 * fmaxf(0.0f, e1 + r1) : w1 * fmaxf(0.0f, e1 - r1);
        lb += (w2 >= 0.0f) ? w2 * fmaxf(0.0f, e2 - r2) : w2 * fmaxf(0.0f, e2 + r2);
        ub += (w2 >= 0.0f) ? w2 * fmaxf(0.0f, e2 + r2) : w2 * fmaxf(0.0f, e2 - r2);
        lb += (w3 >= 0.0f) ? w3 * fmaxf(0.0f, e3 - r3) : w3 * fmaxf(0.0f, e3 + r3);
        ub += (w3 >= 0.0f) ? w3 * fmaxf(0.0f, e3 + r3) : w3 * fmaxf(0.0f, e3 - r3);
        out_lb2[ci] = lb;
        out_ub2[ci] = ub;
    }
}

__global__ void idx_split_stage2_k(
        const int32_t * __restrict__ cands,
        const float * __restrict__ lb2,
        const float * __restrict__ ub2,
        int32_t n_cands,
        const float * __restrict__ d_tau_lb,
        const float * __restrict__ d_tau_ub,
        int32_t * __restrict__ out_cert,
        float   * __restrict__ out_cert_s,
        int32_t * __restrict__ out_cert_cnt,
        int32_t cert_cap,
        int32_t * __restrict__ out_bnd,
        int32_t * __restrict__ out_bnd_cnt,
        int32_t bnd_cap) {
    const float tlb = *d_tau_lb;
    const float tub = *d_tau_ub;
    const int32_t stride = gridDim.x * blockDim.x;
    for (int32_t ci = int32_t(blockIdx.x * blockDim.x) + threadIdx.x; ci < n_cands; ci += stride) {
        const float l = lb2[ci];
        const float u = ub2[ci];
        const bool is_cert = (l > tub);
        const bool is_bnd  = (!is_cert) && (u >= tlb);
        const int lane = threadIdx.x & 31;
        const unsigned mc = __ballot_sync(0xffffffffu, is_cert);
        if (mc) {
            int base = 0;
            if (lane == 0) base = atomicAdd(out_cert_cnt, __popc(mc));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (is_cert) {
                const int pos = base + __popc(mc & ((1u << lane) - 1u));
                if (pos < cert_cap) {
                    out_cert[pos] = cands[ci];
                    out_cert_s[pos] = 0.5f * (l + u);
                }
            }
        }
        const unsigned mb = __ballot_sync(0xffffffffu, is_bnd);
        if (mb) {
            int base = 0;
            if (lane == 0) base = atomicAdd(out_bnd_cnt, __popc(mb));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (is_bnd) {
                const int pos = base + __popc(mb & ((1u << lane) - 1u));
                if (pos < bnd_cap) {
                    out_bnd[pos] = cands[ci];
                }
            }
        }
    }
}

} // namespace

bool nemo_idx_inf_topk_supported(const ggml_tensor * op);
void nemo_idx_inf_topk_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool nemo_idx_inf_topk_supported(const ggml_tensor * op) {
    if (op->type != GGML_TYPE_I32 || op->ne[1] != 1 || op->ne[2] != 1 || op->ne[3] != 1) return false;
    if (!op->src[0] || !op->src[1] || !op->src[2] || !op->src[3] || !op->src[4]) return false;
    if (op->src[0]->type != GGML_TYPE_F32 || op->src[0]->ne[0] != IDX_INF_D || op->src[0]->ne[1] != IDX_INF_H) return false;
    if (op->src[1]->type != GGML_TYPE_F32 || op->src[1]->ne[0] != IDX_INF_H) return false;
    if (op->src[2]->type != GGML_TYPE_F32 || op->src[2]->ne[0] != IDX_INF_D) return false;
    if (op->src[3]->type != GGML_TYPE_I64) return false;
    if (op->src[4]->type != GGML_TYPE_F16) return false;
    return true;
}

void nemo_idx_inf_topk_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto t0_wall = std::chrono::steady_clock::now();
    const int32_t * p = dst->op_params + GGML_INTERNAL_OP_PARAMS;
    uint64_t cbs_u = 0, self_u = 0;
    memcpy(&cbs_u,  p + 0, sizeof(uint64_t));
    memcpy(&self_u, p + 2, sizeof(uint64_t));
    const int32_t il   = p[4];
    const int32_t n_kv = p[5];
    const int32_t topk = p[6];

    const auto * cbs = reinterpret_cast<const idx_inf_op_cbs *>(cbs_u);
    GGML_ASSERT(cbs && cbs->append && cbs->verify);
    auto app_cb = cbs->append;
    auto ver_cb = cbs->verify;
    auto st_cb  = cbs->record_stats;
    void * self = reinterpret_cast<void *>(self_u);
    GGML_ASSERT(dst->src[4]->ne[0] == n_kv);

    // Persistent scratch buffers (sized to n_kv max, ~8 MiB at 1M instead of 36+ MiB CUB argsort).
    static float *   d_lb1 = nullptr, * d_ub1 = nullptr;
    static int32_t   d_kv_cap = 0;
    static int32_t * d_cand = nullptr;
    static float   * d_lb2 = nullptr, * d_ub2 = nullptr;
    static int32_t   d_cand_cap = 0;
    static int32_t * d_cert = nullptr, * d_bnd = nullptr;
    static float   * d_cert_s = nullptr;
    static int32_t   d_cert_cap = 0, d_bnd_cap = 0;
    static int32_t * d_cnt = nullptr;
    static idx_radix_state * d_rstate = nullptr;
    static int32_t * d_rhists = nullptr;
    static float   * d_tau1 = nullptr, * d_tau2_lb = nullptr, * d_tau2_ub = nullptr;

    static float   * h_qw_ik = nullptr;
    static int64_t * h_slot = nullptr;
    static int32_t * h_cnt = nullptr;
    static int32_t * h_cert = nullptr, * h_bnd = nullptr, * h_out = nullptr;
    static float   * h_cert_s = nullptr;

    const bool need_select = (n_kv > topk);
    if (!h_qw_ik) {
        CUDA_CHECK(cudaHostAlloc(&h_qw_ik, (IDX_INF_H * IDX_INF_D + IDX_INF_H + IDX_INF_D) * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_slot, sizeof(int64_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_cnt, 4 * sizeof(int32_t), cudaHostAllocDefault));
    }
    if (need_select) {
        if (n_kv > d_kv_cap) {
            if (d_lb1) { cudaFree(d_lb1); cudaFree(d_ub1); }
            CUDA_CHECK(cudaMalloc(&d_lb1, size_t(n_kv) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ub1, size_t(n_kv) * sizeof(float)));
            d_kv_cap = n_kv;
        }
        const int32_t want_cand = std::min(n_kv, std::max(topk * 64, 262144));
        if (want_cand > d_cand_cap) {
            if (d_cand) { cudaFree(d_cand); cudaFree(d_lb2); cudaFree(d_ub2); }
            CUDA_CHECK(cudaMalloc(&d_cand, size_t(want_cand) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_lb2, size_t(want_cand) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ub2, size_t(want_cand) * sizeof(float)));
            d_cand_cap = want_cand;
        }
        if (topk > d_cert_cap) {
            if (d_cert) { cudaFree(d_cert); cudaFree(d_cert_s); }
            if (h_cert) { cudaFreeHost(h_cert); cudaFreeHost(h_cert_s); cudaFreeHost(h_out); }
            CUDA_CHECK(cudaMalloc(&d_cert, size_t(topk) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_cert_s, size_t(topk) * sizeof(float)));
            CUDA_CHECK(cudaHostAlloc(&h_cert, size_t(topk) * sizeof(int32_t), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_cert_s, size_t(topk) * sizeof(float), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_out, size_t(topk) * sizeof(int32_t), cudaHostAllocDefault));
            d_cert_cap = topk;
        }
        const int32_t want_bnd = std::min(n_kv, 65536);
        if (want_bnd > d_bnd_cap) {
            if (d_bnd) cudaFree(d_bnd);
            if (h_bnd) cudaFreeHost(h_bnd);
            CUDA_CHECK(cudaMalloc(&d_bnd, size_t(want_bnd) * sizeof(int32_t)));
            CUDA_CHECK(cudaHostAlloc(&h_bnd, size_t(want_bnd) * sizeof(int32_t), cudaHostAllocDefault));
            d_bnd_cap = want_bnd;
        }
        if (!d_cnt) {
            CUDA_CHECK(cudaMalloc(&d_cnt, 4 * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_rstate, sizeof(idx_radix_state)));
            CUDA_CHECK(cudaMalloc(&d_rhists, IDX_INF_RADIX_BLOCKS * IDX_INF_RADIX_BINS * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tau1, sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_tau2_lb, sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_tau2_ub, sizeof(float)));
        }
    }

    cudaStream_t stream = ctx.stream();
    float * h_q = h_qw_ik;
    float * h_w = h_qw_ik + IDX_INF_H * IDX_INF_D;
    float * h_ik = h_w + IDX_INF_H;
    CUDA_CHECK(cudaMemcpyAsync(h_ik, dst->src[2]->data, IDX_INF_D * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_slot, dst->src[3]->data, sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    if (need_select) {
        CUDA_CHECK(cudaMemcpyAsync(h_q, dst->src[0]->data, IDX_INF_H * IDX_INF_D * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_w, dst->src[1]->data, IDX_INF_H * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    GGML_ASSERT(h_slot[0] >= 0 && h_slot[0] <= INT32_MAX);
    const float * d_mu = nullptr;
    const uint32_t * d_c1 = nullptr, * d_m1 = nullptr, * h_c1 = nullptr, * h_m1 = nullptr, * h_c2 = nullptr;
    const uint16_t * h_e2 = nullptr;
    int32_t gpu_rows = 0, ctx_cap = 0;
    const int32_t app_rc = app_cb(self, il, int32_t(h_slot[0]), h_ik, &d_mu, &d_c1, &d_m1, &h_c1, &h_m1, &h_c2, &h_e2, &gpu_rows, &ctx_cap);
    GGML_ASSERT(app_rc == 0);

    if (!need_select) {
        return;
    }

    const float * q_d = (const float *) dst->src[0]->data;
    const float * w_d = (const float *) dst->src[1]->data;
    const __half * mask_d = (const __half *) dst->src[4]->data;

    // Stage 1: scan all [0, n_kv) with centered 6b bounds.
    const int32_t s1_blocks = std::min(512, (n_kv + 255) / 256);
    idx_inf_stage1_kernel<<<s1_blocks, 256, 0, stream>>>(
        q_d, w_d, d_mu, mask_d, d_c1, d_m1, h_c1, h_m1, d_lb1, d_ub1, gpu_rows, n_kv);
    idx_select_kth_largest(d_lb1, n_kv, topk, d_rstate, d_rhists, d_tau1, stream);

    CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, 4 * sizeof(int32_t), stream));
    idx_compact_stage1_k<<<std::min(256, (n_kv + 255) / 256), 256, 0, stream>>>(
        d_lb1, d_ub1, mask_d, d_tau1, d_cand, d_cnt + 0, d_cand_cap, n_kv);
    CUDA_CHECK(cudaMemcpyAsync(h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int32_t n_cands = h_cnt[0];
    int32_t is_fallback = 0;
    if (n_cands > d_cand_cap) {
        is_fallback = 1;
        // Fallback: grow d_cand to hold all n_kv unmasked rows so Stage 2 remains 100% sound.
        if (n_kv > d_cand_cap) {
            cudaFree(d_cand); cudaFree(d_lb2); cudaFree(d_ub2);
            CUDA_CHECK(cudaMalloc(&d_cand, size_t(n_kv) * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_lb2, size_t(n_kv) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ub2, size_t(n_kv) * sizeof(float)));
            d_cand_cap = n_kv;
        }
        CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, sizeof(int32_t), stream));
        idx_compact_all_unmasked_k<<<std::min(256, (n_kv + 255) / 256), 256, 0, stream>>>(
            mask_d, d_cand, d_cnt + 0, d_cand_cap, n_kv);
        CUDA_CHECK(cudaMemcpyAsync(h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        n_cands = h_cnt[0];
    }

    // Degenerate case: fewer than topk valid unmasked rows (pad remaining with -1 or fill with any).
    if (n_cands <= topk) {
        if (n_cands > 0) {
            CUDA_CHECK(cudaMemcpyAsync(h_bnd, d_cand, size_t(n_cands) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        for (int32_t i = 0; i < n_cands && i < topk; ++i) h_out[i] = h_bnd[i];
        for (int32_t i = n_cands; i < topk; ++i) h_out[i] = -1;
        CUDA_CHECK(cudaMemcpyAsync(dst->data, h_out, size_t(topk) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (st_cb) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_wall).count();
            st_cb(self, is_fallback, n_cands, 0, n_cands, ms);
        }
        return;
    }

    // Stage 2: refine candidates with 6b residual from mapped host RAM -> exact 12b bounds.
    const int32_t s2_blocks = std::min(256, (n_cands + 255) / 256);
    idx_inf_stage2_kernel<<<s2_blocks, 256, 0, stream>>>(
        q_d, w_d, d_mu, mask_d, d_cand, n_cands, d_c1, d_m1, h_c1, h_m1, h_c2, h_e2, d_lb2, d_ub2, gpu_rows);
    idx_select_kth_largest(d_lb2, n_cands, topk, d_rstate, d_rhists, d_tau2_lb, stream);
    idx_select_kth_largest(d_ub2, n_cands, topk, d_rstate, d_rhists, d_tau2_ub, stream);

    CUDA_CHECK(cudaMemsetAsync(d_cnt + 1, 0, 2 * sizeof(int32_t), stream));
    idx_split_stage2_k<<<s2_blocks, 256, 0, stream>>>(
        d_cand, d_lb2, d_ub2, n_cands, d_tau2_lb, d_tau2_ub,
        d_cert, d_cert_s, d_cnt + 1, d_cert_cap, d_bnd, d_cnt + 2, d_bnd_cap);
    CUDA_CHECK(cudaMemcpyAsync(h_cnt + 1, d_cnt + 1, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t n_cert = h_cnt[1];
    const int32_t n_bnd  = h_cnt[2];
    GGML_ASSERT(n_cert <= topk);

    // Handle rare boundary buffer overflow cleanly by growing and re-running split.
    if (n_bnd > d_bnd_cap) {
        is_fallback = 1;
        cudaFree(d_bnd);
        cudaFreeHost(h_bnd);
        CUDA_CHECK(cudaMalloc(&d_bnd, size_t(n_bnd) * sizeof(int32_t)));
        CUDA_CHECK(cudaHostAlloc(&h_bnd, size_t(n_bnd) * sizeof(int32_t), cudaHostAllocDefault));
        d_bnd_cap = n_bnd;
        CUDA_CHECK(cudaMemsetAsync(d_cnt + 1, 0, 2 * sizeof(int32_t), stream));
        idx_split_stage2_k<<<s2_blocks, 256, 0, stream>>>(
            d_cand, d_lb2, d_ub2, n_cands, d_tau2_lb, d_tau2_ub,
            d_cert, d_cert_s, d_cnt + 1, d_cert_cap, d_bnd, d_cnt + 2, d_bnd_cap);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    if (n_cert > 0) {
        CUDA_CHECK(cudaMemcpyAsync(h_cert, d_cert, size_t(n_cert) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_cert_s, d_cert_s, size_t(n_cert) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    if (n_bnd > 0) {
        CUDA_CHECK(cudaMemcpyAsync(h_bnd, d_bnd, size_t(n_bnd) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t vrc = ver_cb(self, il, n_kv, topk, h_q, h_w, h_cert, h_cert_s, n_cert, h_bnd, n_bnd, h_out);
    GGML_ASSERT(vrc == 0);
    CUDA_CHECK(cudaMemcpyAsync(dst->data, h_out, size_t(topk) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    if (st_cb) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_wall).count();
        st_cb(self, is_fallback, n_cands, n_cert, n_bnd, ms);
    }
}
