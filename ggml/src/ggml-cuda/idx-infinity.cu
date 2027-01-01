#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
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
        int32_t * out_gpu_rows, int32_t * out_ctx_cap, int32_t * out_s2_bits);

using idx_inf_verify_cb_t = int32_t (*)(
        void * self_void, int32_t il, int32_t n_kv, int32_t topk,
        const float * q_f32, const float * w_f32,
        const int32_t * cert_idxs, const float * cert_scores, int32_t n_cert,
        const int32_t * bnd_idxs, int32_t n_bnd,
        int32_t * out_topk);

using idx_inf_stats_cb_t = void (*)(
        void * self_void, int32_t is_fallback, int32_t n_cands,
        int32_t n_cert, int32_t n_bnd, double op_ms,
        double h2d_ms, double s1_ms, double s1_sync_ms,
        double s2_ms, double s2_sync_ms, double d2h_ms);

struct idx_inf_op_cbs {
    idx_inf_append_cb_t append;
    idx_inf_verify_cb_t verify;
    idx_inf_stats_cb_t  record_stats;
    int32_t (*stage)(void *, int32_t, int32_t, int32_t, uint16_t *);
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

__device__ __forceinline__ void idx_compute_bounds(
        float mv, float r_base,
        float d0, float d1, float d2, float d3,
        float w0, float w1, float w2, float w3,
        float qn0, float qn1, float qn2, float qn3,
        const float * smn, bool use_subset_cs,
        float & out_lb, float & out_ub) {
    const float r0 = qn0 * r_base, r1 = qn1 * r_base, r2 = qn2 * r_base, r3 = qn3 * r_base;
    float lb = mv, ub = mv;
    lb += (w0 >= 0.0f) ? w0 * fmaxf(0.0f, d0 - r0) : w0 * fmaxf(0.0f, d0 + r0);
    ub += (w0 >= 0.0f) ? w0 * fmaxf(0.0f, d0 + r0) : w0 * fmaxf(0.0f, d0 - r0);
    lb += (w1 >= 0.0f) ? w1 * fmaxf(0.0f, d1 - r1) : w1 * fmaxf(0.0f, d1 + r1);
    ub += (w1 >= 0.0f) ? w1 * fmaxf(0.0f, d1 + r1) : w1 * fmaxf(0.0f, d1 - r1);
    lb += (w2 >= 0.0f) ? w2 * fmaxf(0.0f, d2 - r2) : w2 * fmaxf(0.0f, d2 + r2);
    ub += (w2 >= 0.0f) ? w2 * fmaxf(0.0f, d2 + r2) : w2 * fmaxf(0.0f, d2 - r2);
    lb += (w3 >= 0.0f) ? w3 * fmaxf(0.0f, d3 - r3) : w3 * fmaxf(0.0f, d3 + r3);
    ub += (w3 >= 0.0f) ? w3 * fmaxf(0.0f, d3 + r3) : w3 * fmaxf(0.0f, d3 - r3);

    if (use_subset_cs) {
        // Exact ReLU active-subset Cauchy-Schwarz bound across all 4 heads (valid for all w signs).
        const int bm = ((d0 - r0 > 0.0f) ? 1 : 0) | ((d1 - r1 > 0.0f) ? 2 : 0) |
                       ((d2 - r2 > 0.0f) ? 4 : 0) | ((d3 - r3 > 0.0f) ? 8 : 0);
        const int um = ((d0 - r0 <= 0.0f && d0 + r0 > 0.0f) ? 1 : 0) |
                       ((d1 - r1 <= 0.0f && d1 + r1 > 0.0f) ? 2 : 0) |
                       ((d2 - r2 <= 0.0f && d2 + r2 > 0.0f) ? 4 : 0) |
                       ((d3 - r3 <= 0.0f && d3 + r3 > 0.0f) ? 8 : 0);
        const float wd0 = w0 * d0, wd1 = w1 * d1, wd2 = w2 * d2, wd3 = w3 * d3;
        const float eps_w = 1e-5f * (fabsf(wd0) + fabsf(wd1) + fabsf(wd2) + fabsf(wd3) + 0.01f);
        float lb2 = INFINITY, ub2 = -INFINITY;
        for (int sub = um; ; sub = (sub - 1) & um) {
            const int mk = bm | sub;
            const float est = ((mk & 1) ? wd0 : 0.0f) + ((mk & 2) ? wd1 : 0.0f) +
                              ((mk & 4) ? wd2 : 0.0f) + ((mk & 8) ? wd3 : 0.0f);
            const float rm = r_base * smn[mk] + eps_w;
            lb2 = fminf(lb2, est - rm);
            ub2 = fmaxf(ub2, est + rm);
            if (sub == 0) break;
        }
        lb = fmaxf(lb, mv + lb2);
        ub = fminf(ub, mv + ub2);
    }
    out_lb = lb;
    out_ub = ub;
}

// Stage 1: zero-spill SoA-32 6-bit scan across VRAM + mapped host tail with optional subsetCS.
template <bool USE_SUBSET_CS>
__global__ __launch_bounds__(256, 4) void idx_inf_stage1_kernel(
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
    __shared__ float4 sq[IDX_INF_D];
    __shared__ float  sw[IDX_INF_H];
    __shared__ float  sqn[IDX_INF_H];
    __shared__ float  smu_dot[IDX_INF_H];
    __shared__ float  smn[16];
    __shared__ float  smu_norm;

    const int tid = threadIdx.x;
    for (int d = tid; d < IDX_INF_D; d += blockDim.x) {
        sq[d] = make_float4(q[0 * IDX_INF_D + d], q[1 * IDX_INF_D + d], q[2 * IDX_INF_D + d], q[3 * IDX_INF_D + d]);
    }
    if (tid < IDX_INF_H) sw[tid] = w[tid];
    __syncthreads();
    if (tid < IDX_INF_H) {
        float n2 = 0.0f, md = 0.0f;
        for (int d = 0; d < IDX_INF_D; ++d) {
            const float4 q4 = sq[d];
            const float qv = (tid == 0) ? q4.x : (tid == 1) ? q4.y : (tid == 2) ? q4.z : q4.w;
            n2 = fmaf(qv, qv, n2);
            md = fmaf(qv, mu[d], md);
        }
        sqn[tid] = sqrtf(n2);
        smu_dot[tid] = md;
    }
    if (USE_SUBSET_CS && tid < 16) {
        float n2 = 0.0f;
        for (int d = 0; d < IDX_INF_D; ++d) {
            const float4 q4 = sq[d];
            const float s = ((tid & 1) ? sw[0] * q4.x : 0.0f) + ((tid & 2) ? sw[1] * q4.y : 0.0f) +
                            ((tid & 4) ? sw[2] * q4.z : 0.0f) + ((tid & 8) ? sw[3] * q4.w : 0.0f);
            n2 = fmaf(s, s, n2);
        }
        smn[tid] = sqrtf(n2) * 1.0001f;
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
        for (int blk = 0; blk < 8; ++blk) {
            const uint32_t a = cbase[size_t(blk * 3 + 0) * 32ULL];
            const uint32_t b = cbase[size_t(blk * 3 + 1) * 32ULL];
            const uint32_t c = cbase[size_t(blk * 3 + 2) * 32ULL];
            const uint32_t gs[4] = {
                a & 0xffffffu,
                (a >> 24) | ((b & 0xffffu) << 8),
                (b >> 16) | ((c & 0xffu) << 16),
                c >> 8
            };
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t w24 = gs[g];
                const int d = blk * 16 + g * 4;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v = float(int((w24 >> (k * 6)) & 0x3fu) - 31);
                    const float4 qv = sq[d + k];
                    dot0 = fmaf(qv.x, v, dot0);
                    dot1 = fmaf(qv.y, v, dot1);
                    dot2 = fmaf(qv.z, v, dot2);
                    dot3 = fmaf(qv.w, v, dot3);
                }
            }
        }
        const float d_est0 = fmaf(dot0, sc1, md0);
        const float d_est1 = fmaf(dot1, sc1, md1);
        const float d_est2 = fmaf(dot2, sc1, md2);
        const float d_est3 = fmaf(dot3, sc1, md3);
        const float r_base = 1.0002f * err1 + eps_c;
        float lb, ub;
        idx_compute_bounds(mv, r_base, d_est0, d_est1, d_est2, d_est3,
                           w0, w1, w2, w3, qn0, qn1, qn2, qn3, smn, USE_SUBSET_CS, lb, ub);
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
    st += blockIdx.y;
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
    st += blockIdx.y;
    src += size_t(blockIdx.y) * n;
    hists += size_t(blockIdx.y) * n_blocks * IDX_INF_RADIX_BINS;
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
    st += blockIdx.y;
    hists += size_t(blockIdx.y) * n_blocks * IDX_INF_RADIX_BINS;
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
        out_thr[blockIdx.y] = idx_ord_to_f(st[blockIdx.y].prefix);
    }
}

static void idx_select_kth_largest(
        const float * d_src, int32_t n, int32_t k,
        idx_radix_state * d_state, int32_t * d_hists, float * d_out_thr,
        cudaStream_t stream, int queries = 1) {
    const dim3 grid(1, queries);
    const int32_t nb = std::min<int32_t>(IDX_INF_RADIX_BLOCKS, std::max<int32_t>(1, (n + 1023) / 1024));
    idx_radix_init_k<<<grid, 1, 0, stream>>>(d_state, k);
    for (int shift = 24; shift >= 0; shift -= 8) {
        idx_radix_hist_k<<<dim3(nb, queries), 256, 0, stream>>>(d_src, d_state, d_hists, n, nb, shift);
        idx_radix_sel_k<<<grid, 256, 0, stream>>>(d_hists, d_state, nb, shift);
    }
    idx_radix_extract_k<<<grid, 1, 0, stream>>>(d_state, d_out_thr);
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

// Stage 2: zero-spill refinement with 6b (AoS-24) or 8b (int8[128]) residual from mapped host RAM.
template <bool USE_SUBSET_CS, int S2_BITS>
__global__ __launch_bounds__(256, 4) void idx_inf_stage2_kernel(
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
    __shared__ float4 sq[IDX_INF_D];
    __shared__ float  sw[IDX_INF_H];
    __shared__ float  sqn[IDX_INF_H];
    __shared__ float  smu_dot[IDX_INF_H];
    __shared__ float  smn[16];
    __shared__ float  smu_norm;

    const int tid = threadIdx.x;
    for (int d = tid; d < IDX_INF_D; d += blockDim.x) {
        sq[d] = make_float4(q[0 * IDX_INF_D + d], q[1 * IDX_INF_D + d], q[2 * IDX_INF_D + d], q[3 * IDX_INF_D + d]);
    }
    if (tid < IDX_INF_H) sw[tid] = w[tid];
    __syncthreads();
    if (tid < IDX_INF_H) {
        float n2 = 0.0f, md = 0.0f;
        for (int d = 0; d < IDX_INF_D; ++d) {
            const float4 q4 = sq[d];
            const float qv = (tid == 0) ? q4.x : (tid == 1) ? q4.y : (tid == 2) ? q4.z : q4.w;
            n2 = fmaf(qv, qv, n2);
            md = fmaf(qv, mu[d], md);
        }
        sqn[tid] = sqrtf(n2);
        smu_dot[tid] = md;
    }
    if (USE_SUBSET_CS && tid < 16) {
        float n2 = 0.0f;
        for (int d = 0; d < IDX_INF_D; ++d) {
            const float4 q4 = sq[d];
            const float s = ((tid & 1) ? sw[0] * q4.x : 0.0f) + ((tid & 2) ? sw[1] * q4.y : 0.0f) +
                            ((tid & 4) ? sw[2] * q4.z : 0.0f) + ((tid & 8) ? sw[3] * q4.w : 0.0f);
            n2 = fmaf(s, s, n2);
        }
        smn[tid] = sqrtf(n2) * 1.0001f;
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
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float d2_0 = 0.0f, d2_1 = 0.0f, d2_2 = 0.0f, d2_3 = 0.0f;
        if (S2_BITS == 8) {
            const int8_t * c2b = reinterpret_cast<const int8_t *>(h_c2 + size_t(j) * 32ULL);
            const uint4 * c2u4 = reinterpret_cast<const uint4 *>(c2b);
            for (int blk = 0; blk < 8; ++blk) {
                const uint32_t a1 = c1base[size_t(blk * 3 + 0) * 32ULL];
                const uint32_t b1 = c1base[size_t(blk * 3 + 1) * 32ULL];
                const uint32_t c1 = c1base[size_t(blk * 3 + 2) * 32ULL];
                const uint4 r4 = c2u4[blk];
                const uint32_t rw[4] = { r4.x, r4.y, r4.z, r4.w };
                const uint32_t gs1[4] = {
                    a1 & 0xffffffu,
                    (a1 >> 24) | ((b1 & 0xffffu) << 8),
                    (b1 >> 16) | ((c1 & 0xffu) << 16),
                    c1 >> 8
                };
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t w24 = gs1[g];
                    const uint32_t ri = rw[g];
                    const int d = blk * 16 + g * 4;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float v1 = float(int((w24 >> (k * 6)) & 0x3fu) - 31);
                        const float v2 = float(int8_t((ri >> (k * 8)) & 0xffu));
                        const float4 qv = sq[d + k];
                        d1_0 = fmaf(qv.x, v1, d1_0); d1_1 = fmaf(qv.y, v1, d1_1);
                        d1_2 = fmaf(qv.z, v1, d1_2); d1_3 = fmaf(qv.w, v1, d1_3);
                        d2_0 = fmaf(qv.x, v2, d2_0); d2_1 = fmaf(qv.y, v2, d2_1);
                        d2_2 = fmaf(qv.z, v2, d2_2); d2_3 = fmaf(qv.w, v2, d2_3);
                    }
                }
            }
        } else {
            const uint32_t * c2base = h_c2 + size_t(j) * IDX_INF_WORDS;
            for (int blk = 0; blk < 8; ++blk) {
                const uint32_t a1 = c1base[size_t(blk * 3 + 0) * 32ULL];
                const uint32_t b1 = c1base[size_t(blk * 3 + 1) * 32ULL];
                const uint32_t c1 = c1base[size_t(blk * 3 + 2) * 32ULL];
                const uint32_t a2 = c2base[blk * 3 + 0];
                const uint32_t b2 = c2base[blk * 3 + 1];
                const uint32_t c2 = c2base[blk * 3 + 2];
                const uint32_t gs1[4] = {
                    a1 & 0xffffffu,
                    (a1 >> 24) | ((b1 & 0xffffu) << 8),
                    (b1 >> 16) | ((c1 & 0xffu) << 16),
                    c1 >> 8
                };
                const uint32_t gs2[4] = {
                    a2 & 0xffffffu,
                    (a2 >> 24) | ((b2 & 0xffffu) << 8),
                    (b2 >> 16) | ((c2 & 0xffu) << 16),
                    c2 >> 8
                };
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t w1 = gs1[g];
                    const uint32_t w2 = gs2[g];
                    const int d = blk * 16 + g * 4;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float v1 = float(int((w1 >> (k * 6)) & 0x3fu) - 31);
                        const float v2 = float(int((w2 >> (k * 6)) & 0x3fu) - 31);
                        const float4 qv = sq[d + k];
                        d1_0 = fmaf(qv.x, v1, d1_0); d1_1 = fmaf(qv.y, v1, d1_1);
                        d1_2 = fmaf(qv.z, v1, d1_2); d1_3 = fmaf(qv.w, v1, d1_3);
                        d2_0 = fmaf(qv.x, v2, d2_0); d2_1 = fmaf(qv.y, v2, d2_1);
                        d2_2 = fmaf(qv.z, v2, d2_2); d2_3 = fmaf(qv.w, v2, d2_3);
                    }
                }
            }
        }
        const float sc2 = sc1 * ((S2_BITS == 8) ? (1.0f / 254.0f) : (1.0f / 62.0f));
        const float e0 = fmaf(d2_0, sc2, fmaf(d1_0, sc1, md0));
        const float e1 = fmaf(d2_1, sc2, fmaf(d1_1, sc1, md1));
        const float e2 = fmaf(d2_2, sc2, fmaf(d1_2, sc1, md2));
        const float e3 = fmaf(d2_3, sc2, fmaf(d1_3, sc1, md3));
        const float r_base = 1.0002f * err2 + eps_c;
        float lb, ub;
        idx_compute_bounds(mv, r_base, e0, e1, e2, e3,
                           w0, w1, w2, w3, qn0, qn1, qn2, qn3, smn, USE_SUBSET_CS, lb, ub);
        out_lb2[ci] = lb;
        out_ub2[ci] = ub;
    }
}

// Cooperative Stage 2 for 8b (8 lanes/cand, 128 B uint4 burst) and 12b (16 lanes/cand, 3x 64 B planar bursts).
template <bool USE_SUBSET_CS, int S2_BITS>
__global__ __launch_bounds__(256, 4) void idx_inf_stage2_coop_kernel(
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
    static_assert(S2_BITS == 8 || S2_BITS == 12 || S2_BITS == 16, "unsupported stage 2 layout");
    constexpr int GROUP = (S2_BITS == 8) ? 8 : 16;
    __shared__ float4 sq[IDX_INF_D];
    __shared__ float  sw[IDX_INF_H];
    __shared__ float  sqn[IDX_INF_H];
    __shared__ float  smu_dot[IDX_INF_H];
    __shared__ float  smn[16];
    __shared__ float  smu_norm;

    const int tid = threadIdx.x;
    for (int d = tid; d < IDX_INF_D; d += blockDim.x) {
        sq[d] = make_float4(q[0 * IDX_INF_D + d], q[1 * IDX_INF_D + d], q[2 * IDX_INF_D + d], q[3 * IDX_INF_D + d]);
    }
    if (tid < IDX_INF_H) sw[tid] = w[tid];
    __syncthreads();
    if (tid < IDX_INF_H) {
        float n2 = 0.0f, md = 0.0f;
        for (int d = 0; d < IDX_INF_D; ++d) {
            const float4 q4 = sq[d];
            const float qv = (tid == 0) ? q4.x : (tid == 1) ? q4.y : (tid == 2) ? q4.z : q4.w;
            n2 = fmaf(qv, qv, n2);
            md = fmaf(qv, mu[d], md);
        }
        sqn[tid] = sqrtf(n2);
        smu_dot[tid] = md;
    }
    if (USE_SUBSET_CS && tid < 16) {
        float n2 = 0.0f;
        for (int d = 0; d < IDX_INF_D; ++d) {
            const float4 q4 = sq[d];
            const float s = ((tid & 1) ? sw[0] * q4.x : 0.0f) + ((tid & 2) ? sw[1] * q4.y : 0.0f) +
                            ((tid & 4) ? sw[2] * q4.z : 0.0f) + ((tid & 8) ? sw[3] * q4.w : 0.0f);
            n2 = fmaf(s, s, n2);
        }
        smn[tid] = sqrtf(n2) * 1.0001f;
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

    const int sub = tid & (GROUP - 1);
    const int cands_per_blk = blockDim.x / GROUP;
    const int32_t stride = gridDim.x * cands_per_blk;
    const int32_t n_round = ((n_cands + stride - 1) / stride) * stride;

    for (int32_t base_ci = int32_t(blockIdx.x * cands_per_blk); base_ci < n_round; base_ci += stride) {
        const int32_t ci = base_ci + (tid / GROUP);
        const bool valid = (ci < n_cands);
        int32_t j = 0;
        float mv = -INFINITY, sc1 = 0.0f, err2 = INFINITY;
        bool need_dot = false;
        const uint32_t * c1base = nullptr;
        if (valid) {
            j = cands[ci];
            mv = __half2float(mask_f16[j]);
            if (isfinite(mv)) {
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
                sc1 = __half2float(__ushort_as_half(uint16_t(meta & 0xffffu)));
                err2 = __half2float(__ushort_as_half(h_e2[j]));
                need_dot = isfinite(err2) && isfinite(sc1) && sc1 > 0.0f;
            }
        }

        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float d2_0 = 0.0f, d2_1 = 0.0f, d2_2 = 0.0f, d2_3 = 0.0f;
        if (need_dot) {
            if (S2_BITS == 8) {
                const int blk = sub;
                const uint32_t a1 = c1base[size_t(blk * 3 + 0) * 32ULL];
                const uint32_t b1 = c1base[size_t(blk * 3 + 1) * 32ULL];
                const uint32_t c1 = c1base[size_t(blk * 3 + 2) * 32ULL];
                const uint4 r4 = reinterpret_cast<const uint4 *>(h_c2 + size_t(j) * 32ULL)[sub];
                const uint32_t rw[4] = { r4.x, r4.y, r4.z, r4.w };
                const uint32_t gs1[4] = {
                    a1 & 0xffffffu,
                    (a1 >> 24) | ((b1 & 0xffffu) << 8),
                    (b1 >> 16) | ((c1 & 0xffu) << 16),
                    c1 >> 8
                };
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t w24 = gs1[g];
                    const uint32_t ri = rw[g];
                    const int d = blk * 16 + g * 4;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float v1 = float(int((w24 >> (k * 6)) & 0x3fu) - 31);
                        const float v2 = float(int8_t((ri >> (k * 8)) & 0xffu));
                        const float4 qv = sq[d + k];
                        d1_0 = fmaf(qv.x, v1, d1_0); d1_1 = fmaf(qv.y, v1, d1_1);
                        d1_2 = fmaf(qv.z, v1, d1_2); d1_3 = fmaf(qv.w, v1, d1_3);
                        d2_0 = fmaf(qv.x, v2, d2_0); d2_1 = fmaf(qv.y, v2, d2_1);
                        d2_2 = fmaf(qv.z, v2, d2_2); d2_3 = fmaf(qv.w, v2, d2_3);
                    }
                }
            } else {
                const int blk = sub >> 1;
                const int hi = sub & 1;
                uint32_t gs1[2];
                if (hi == 0) {
                    const uint32_t a1 = c1base[size_t(blk * 3 + 0) * 32ULL];
                    const uint32_t b1 = c1base[size_t(blk * 3 + 1) * 32ULL];
                    gs1[0] = a1 & 0xffffffu;
                    gs1[1] = (a1 >> 24) | ((b1 & 0xffffu) << 8);
                } else {
                    const uint32_t b1 = c1base[size_t(blk * 3 + 1) * 32ULL];
                    const uint32_t c1 = c1base[size_t(blk * 3 + 2) * 32ULL];
                    gs1[0] = (b1 >> 16) | ((c1 & 0xffu) << 16);
                    gs1[1] = c1 >> 8;
                }
                int32_t qv2[8];
                if (S2_BITS == 16) {
                    // Recreate the same 12-bit residuals as the host encoder. Keep the two rounded divisions separate.
                    const float inv2 = __fdiv_rn(1.0f, __fdiv_rn(sc1, 4094.0f));
                    const uint4 raw = reinterpret_cast<const uint4 *>(h_c2 + size_t(j) * 64)[sub];
                    const uint32_t pairs[] = { raw.x, raw.y, raw.z, raw.w };
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float kf = __half2float(__ushort_as_half(uint16_t(pairs[k / 2] >> (16 * (k & 1)))));
                        const float x = __fsub_rn(kf, mu[sub * 8 + k]);
                        const int v1 = int((gs1[k / 4] >> (6 * (k & 3))) & 63u) - 31;
                        const float r1 = __fsub_rn(x, sc1 * v1);
                        qv2[k] = max(-2047, min(2047, __float2int_rn(r1 * inv2)));
                    }
                } else {
                    const uint32_t * c2base = h_c2 + size_t(j) * 48ULL;
                    const uint32_t w0 = c2base[sub];
                    const uint32_t w1 = c2base[16 + sub];
                    const uint32_t w2 = c2base[32 + sub];
                    const int32_t unpacked[8] = {
                        int32_t(w0 & 0xfffu) - 2047,
                        int32_t((w0 >> 12) & 0xfffu) - 2047,
                        int32_t((w0 >> 24) | ((w1 & 0xfu) << 8)) - 2047,
                        int32_t((w1 >> 4) & 0xfffu) - 2047,
                        int32_t((w1 >> 16) & 0xfffu) - 2047,
                        int32_t((w1 >> 28) | ((w2 & 0xffu) << 4)) - 2047,
                        int32_t((w2 >> 8) & 0xfffu) - 2047,
                        int32_t(w2 >> 20) - 2047,
                    };
#pragma unroll
                    for (int k = 0; k < 8; ++k) qv2[k] = unpacked[k];
                }
                const int d_base = sub * 8;
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const uint32_t w24 = gs1[g];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float v1 = float(int((w24 >> (k * 6)) & 0x3fu) - 31);
                        const float v2 = float(qv2[g * 4 + k]);
                        const float4 qv = sq[d_base + g * 4 + k];
                        d1_0 = fmaf(qv.x, v1, d1_0); d1_1 = fmaf(qv.y, v1, d1_1);
                        d1_2 = fmaf(qv.z, v1, d1_2); d1_3 = fmaf(qv.w, v1, d1_3);
                        d2_0 = fmaf(qv.x, v2, d2_0); d2_1 = fmaf(qv.y, v2, d2_1);
                        d2_2 = fmaf(qv.z, v2, d2_2); d2_3 = fmaf(qv.w, v2, d2_3);
                    }
                }
            }
        }

#pragma unroll
        for (int off = GROUP / 2; off > 0; off >>= 1) {
            d1_0 += __shfl_xor_sync(0xffffffffu, d1_0, off);
            d1_1 += __shfl_xor_sync(0xffffffffu, d1_1, off);
            d1_2 += __shfl_xor_sync(0xffffffffu, d1_2, off);
            d1_3 += __shfl_xor_sync(0xffffffffu, d1_3, off);
            d2_0 += __shfl_xor_sync(0xffffffffu, d2_0, off);
            d2_1 += __shfl_xor_sync(0xffffffffu, d2_1, off);
            d2_2 += __shfl_xor_sync(0xffffffffu, d2_2, off);
            d2_3 += __shfl_xor_sync(0xffffffffu, d2_3, off);
        }

        if (sub == 0 && valid) {
            if (!isfinite(mv)) {
                out_lb2[ci] = -INFINITY;
                out_ub2[ci] = -INFINITY;
            } else if (!need_dot) {
                out_lb2[ci] = -INFINITY;
                out_ub2[ci] = INFINITY;
            } else {
                const float sc2 = sc1 * ((S2_BITS >= 12) ? (1.0f / 4094.0f) : (1.0f / 254.0f));
                const float e0 = fmaf(d2_0, sc2, fmaf(d1_0, sc1, md0));
                const float e1 = fmaf(d2_1, sc2, fmaf(d1_1, sc1, md1));
                const float e2 = fmaf(d2_2, sc2, fmaf(d1_2, sc1, md2));
                const float e3 = fmaf(d2_3, sc2, fmaf(d1_3, sc1, md3));
                const float r_base = 1.0002f * err2 + 1.6e-5f * (smu_norm + 351.0f * sc1);
                float lb, ub;
                idx_compute_bounds(mv, r_base, e0, e1, e2, e3,
                                   w0, w1, w2, w3, qn0, qn1, qn2, qn3, smn, USE_SUBSET_CS, lb, ub);
                out_lb2[ci] = lb;
                out_ub2[ci] = ub;
            }
        }
    }
}

__global__ void idx_inf_exact_f16_score_k(
        const float * __restrict__ q,
        const float * __restrict__ w,
        const __half * __restrict__ mask_f16,
        const uint16_t * __restrict__ h_k_f16,
        float * __restrict__ out_scores,
        int32_t n_kv) {
    // Each warp loads one F16 key. Compute heads in parallel but retain the reference sum order.
    __shared__ float sq[IDX_INF_H * IDX_INF_D];
    __shared__ float sw[IDX_INF_H];
    __shared__ float sk[4][IDX_INF_D];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int i = tid; i < IDX_INF_H * IDX_INF_D; i += blockDim.x) {
        sq[i] = q[i];
    }
    if (tid < IDX_INF_H) {
        sw[tid] = w[tid];
    }
    __syncthreads();
    const int32_t stride = gridDim.x * 4;
    for (int32_t j = int32_t(blockIdx.x * 4) + warp; j < n_kv; j += stride) {
        const float mv = __half2float(mask_f16[j]);
        if (!isfinite(mv)) {
            if (lane == 0) out_scores[j] = -INFINITY;
            continue;
        }
        const uint2 v = reinterpret_cast<const uint2 *>(h_k_f16 + size_t(j) * IDX_INF_D)[lane];
        const uint16_t * h = reinterpret_cast<const uint16_t *>(&v);
        sk[warp][lane * 4 + 0] = __half2float(__ushort_as_half(h[0]));
        sk[warp][lane * 4 + 1] = __half2float(__ushort_as_half(h[1]));
        sk[warp][lane * 4 + 2] = __half2float(__ushort_as_half(h[2]));
        sk[warp][lane * 4 + 3] = __half2float(__ushort_as_half(h[3]));
        __syncwarp();
        float dot = 0.0f;
        if (lane < IDX_INF_H) {
            for (int d = 0; d < IDX_INF_D; ++d) {
                dot = __fadd_rn(dot, __fmul_rn(sq[lane * IDX_INF_D + d], sk[warp][d]));
            }
        }
        float score = 0.0f;
        for (int hi = 0; hi < IDX_INF_H; ++hi) {
            const float hdot = __shfl_sync(0xffffffffu, dot, hi);
            if (hdot > 0.0f) score = __fadd_rn(score, __fmul_rn(hdot, sw[hi]));
        }
        if (lane == 0) out_scores[j] = score;
        __syncwarp();
    }
}

__global__ void idx_cache_keys_k(const float * keys, const int64_t * slots, __half * hot, int rows) {
    const int64_t slot = slots[blockIdx.x];
    if (slot >= 0 && slot < rows) {
        hot[slot * IDX_INF_D + threadIdx.x] = __float2half_rn(keys[blockIdx.x * IDX_INF_D + threadIdx.x]);
    }
}

// One warp per head. Transpose 32 keys in shared memory and reuse them for up to four queries.
template<int Q>
__global__ void idx_tiled_score_k(const float * q, const float * w, const __half * mask, size_t mask_stride,
        const __half * keys, int first, int count, int n, int batch, float * scores) {
    __shared__ float sk[32][IDX_INF_D + 1];
    __shared__ float partial[Q][IDX_INF_H][32];
    const int lane = threadIdx.x % 32;
    const int head = threadIdx.x / 32;
    const int base = 32 * blockIdx.x;
    const int row = base + lane;
    const int t0 = Q * blockIdx.y;
    for (int i = threadIdx.x; i < 32 * IDX_INF_D / 8; i += 128) {
        const int key = i / (IDX_INF_D / 8);
        const int d = (i * 8) % IDX_INF_D;
        if (base + key < count) {
            const uint4 v = *reinterpret_cast<const uint4 *>(keys + size_t(base + key) * IDX_INF_D + d);
#pragma unroll
            for (int j = 0; j < 8; ++j) sk[key][d + j] = __half2float(reinterpret_cast<const __half *>(&v)[j]);
        }
    }
    __syncthreads();
    float dot[Q] = {};
    if (row < count) {
#pragma unroll 8
        for (int d = 0; d < IDX_INF_D; ++d) {
            const float k = sk[lane][d];
#pragma unroll
            for (int t = 0; t < Q; ++t) {
                if (t0 + t < batch) {
                    const float a = q[((t0 + t) * IDX_INF_H + head) * IDX_INF_D + d];
                    dot[t] = __fadd_rn(dot[t], __fmul_rn(a, k));
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Q; ++t) partial[t][head][lane] = dot[t];
    __syncthreads();
    const int query = t0 + head;
    if (head < Q && query < batch && row < count) {
        float score = 0;
#pragma unroll
        for (int h = 0; h < IDX_INF_H; ++h) {
            const float v = partial[head][h][lane];
            if (v > 0) score = __fadd_rn(score, __fmul_rn(v, w[query * IDX_INF_H + h]));
        }
        const int slot = first + row;
        scores[size_t(query) * n + slot] = isfinite(__half2float(mask[query * mask_stride + slot])) ? score : -INFINITY;
    }
}

struct idx_stage_ring {
    static constexpr int rows = 4096;
    __half * host[2] = {};
    cudaEvent_t done[2] = {};
    int next = 0;

    ~idx_stage_ring() {
        for (int i = 0; i < 2; ++i) {
            if (done[i]) {
                cudaEventSynchronize(done[i]);
                cudaEventDestroy(done[i]);
                cudaFreeHost(host[i]);
            }
        }
    }

    int acquire() {
        const int i = next;
        next ^= 1;
        if (!done[i]) {
            CUDA_CHECK(cudaHostAlloc(&host[i], rows * IDX_INF_D * sizeof(__half), cudaHostAllocMapped));
            CUDA_CHECK(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
        } else {
            CUDA_CHECK(cudaEventSynchronize(done[i]));
        }
        return i;
    }
};

// Single-CTA exact top-k selection and deterministic (score desc, slot asc) bitonic sort for topk <= 2048.
__global__ __launch_bounds__(1024) void idx_inf_exact_topk_sort_k(
        const float * __restrict__ scores,
        const __half * __restrict__ mask_f16,
        const float * __restrict__ d_tau,
        int32_t n_kv,
        int32_t topk,
        int32_t * __restrict__ out_topk, size_t mask_stride = 0) {
    scores += size_t(blockIdx.x) * n_kv;
    mask_f16 += size_t(blockIdx.x) * mask_stride;
    d_tau += blockIdx.x;
    out_topk += size_t(blockIdx.x) * topk;
    __shared__ uint64_t kv[2048];
    __shared__ int32_t cnt_gt;
    __shared__ int32_t cnt_eq;
    __shared__ int32_t warp_eq[32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float tau = *d_tau;
    if (tid == 0) {
        cnt_gt = 0;
        cnt_eq = 0;
    }
    kv[tid] = UINT64_MAX;
    kv[tid + 1024] = UINT64_MAX;
    __syncthreads();
    for (int32_t j = tid; j < n_kv; j += 1024) {
        if (!isfinite(__half2float(mask_f16[j]))) continue;
        const float s = scores[j];
        if (s > tau) {
            const int pos = atomicAdd(&cnt_gt, 1);
            if (pos < topk) {
                kv[pos] = (uint64_t(~idx_f_to_ord(s)) << 32) | uint32_t(j);
            }
        }
    }
    __syncthreads();
    const int need_eq = topk - cnt_gt;
    if (need_eq > 0) {
        for (int32_t base = 0; base < n_kv; base += 1024) {
            if (cnt_eq >= need_eq) break;
            const int32_t j = base + tid;
            const bool is_eq = (j < n_kv) && isfinite(__half2float(mask_f16[j])) && (scores[j] == tau);
            const unsigned warp_m = __ballot_sync(0xffffffffu, is_eq);
            if (lane == 0) warp_eq[warp] = __popc(warp_m);
            __syncthreads();
            int warp_off = 0;
            for (int w = 0; w < warp; ++w) warp_off += warp_eq[w];
            const int p = cnt_eq + warp_off + __popc(warp_m & ((1u << lane) - 1u));
            if (is_eq && p < need_eq && (cnt_gt + p) < topk) {
                kv[cnt_gt + p] = (uint64_t(~idx_f_to_ord(tau)) << 32) | uint32_t(j);
            }
            __syncthreads();
            if (tid == 0) {
                int tot = 0;
                for (int w = 0; w < 32; ++w) tot += warp_eq[w];
                cnt_eq += tot;
            }
            __syncthreads();
        }
    }
    // Bitonic sort ascending on (~ord(score) << 32 | slot) -> (score desc, slot asc).
    for (int k = 2; k <= 2048; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < 2048; i += 1024) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0);
                    const uint64_t a = kv[i];
                    const uint64_t b = kv[ixj];
                    if ((asc && a > b) || (!asc && a < b)) {
                        kv[i] = b;
                        kv[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (tid < topk) {
        out_topk[tid] = (kv[tid] == UINT64_MAX) ? -1 : int32_t(kv[tid] & 0xffffffffu);
    }
    if (tid + 1024 < topk) {
        out_topk[tid + 1024] = (kv[tid + 1024] == UINT64_MAX) ? -1 : int32_t(kv[tid + 1024] & 0xffffffffu);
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

// Multi-token Stage 1: scans 6-bit keys once for a tile of QT<=4 queries (cuts PCIe reads up to 4x).
template <bool USE_SUBSET_CS, int QT>
__global__ __launch_bounds__(256, 2) void idx_inf_stage1_mt_kernel(
        const float * __restrict__ q,
        const float * __restrict__ w,
        const float * __restrict__ mu,
        const __half * __restrict__ mask_f16,
        size_t mask_stride,
        const uint32_t * __restrict__ d_c1,
        const uint32_t * __restrict__ d_m1,
        const uint32_t * __restrict__ h_c1,
        const uint32_t * __restrict__ h_m1,
        float * __restrict__ out_lb,
        float * __restrict__ out_ub,
        int32_t gpu_rows,
        int32_t n_kv,
        int32_t n_q) {
    __shared__ float4 sq[QT][IDX_INF_D];
    __shared__ float  sw[QT][IDX_INF_H];
    __shared__ float  sqn[QT][IDX_INF_H];
    __shared__ float  smu_dot[QT][IDX_INF_H];
    __shared__ float  smn[QT][16];
    __shared__ float  smu_norm;

    const int tid = threadIdx.x;
    for (int t = 0; t < QT; ++t) {
        if (t < n_q) {
            const float * qt = q + size_t(t) * IDX_INF_H * IDX_INF_D;
            for (int d = tid; d < IDX_INF_D; d += blockDim.x) {
                sq[t][d] = make_float4(qt[0 * IDX_INF_D + d], qt[1 * IDX_INF_D + d], qt[2 * IDX_INF_D + d], qt[3 * IDX_INF_D + d]);
            }
            if (tid < IDX_INF_H) sw[t][tid] = w[size_t(t) * IDX_INF_H + tid];
        }
    }
    __syncthreads();
    for (int t = 0; t < QT; ++t) {
        if (t < n_q) {
            if (tid < IDX_INF_H) {
                float n2 = 0.0f, md = 0.0f;
                for (int d = 0; d < IDX_INF_D; ++d) {
                    const float4 q4 = sq[t][d];
                    const float qv = (tid == 0) ? q4.x : (tid == 1) ? q4.y : (tid == 2) ? q4.z : q4.w;
                    n2 = fmaf(qv, qv, n2);
                    md = fmaf(qv, mu[d], md);
                }
                sqn[t][tid] = sqrtf(n2);
                smu_dot[t][tid] = md;
            }
            if (USE_SUBSET_CS && tid < 16) {
                float n2 = 0.0f;
                for (int d = 0; d < IDX_INF_D; ++d) {
                    const float4 q4 = sq[t][d];
                    const float s = ((tid & 1) ? sw[t][0] * q4.x : 0.0f) + ((tid & 2) ? sw[t][1] * q4.y : 0.0f) +
                                    ((tid & 4) ? sw[t][2] * q4.z : 0.0f) + ((tid & 8) ? sw[t][3] * q4.w : 0.0f);
                    n2 = fmaf(s, s, n2);
                }
                smn[t][tid] = sqrtf(n2) * 1.0001f;
            }
        }
    }
    if (tid == 0) {
        float mn2 = 0.0f;
        for (int d = 0; d < IDX_INF_D; ++d) mn2 = fmaf(mu[d], mu[d], mn2);
        smu_norm = sqrtf(mn2);
    }
    __syncthreads();

    const int32_t stride = gridDim.x * blockDim.x;
    const float eps_c = 5e-5f * (smu_norm + 16.0f);
    for (int32_t j = int32_t(blockIdx.x * blockDim.x) + tid; j < n_kv; j += stride) {
        bool any_fin = false;
        float mv[QT];
#pragma unroll
        for (int t = 0; t < QT; ++t) {
            mv[t] = (t < n_q) ? __half2float(mask_f16[size_t(t) * mask_stride + size_t(j)]) : -INFINITY;
            if (isfinite(mv[t])) any_fin = true;
            else {
                if (t < n_q) {
                    out_lb[size_t(t) * n_kv + j] = -INFINITY;
                    out_ub[size_t(t) * n_kv + j] = -INFINITY;
                }
            }
        }
        if (!any_fin) continue;
        const uint32_t * cbase = nullptr;
        uint32_t meta = 0;
        if (j < gpu_rows) {
            cbase = d_c1 + size_t(j >> 5) * IDX_INF_WORDS * 32ULL + size_t(j & 31);
            meta = d_m1[j];
        } else {
            const int32_t hj = j - gpu_rows;
            cbase = h_c1 + size_t(hj >> 5) * IDX_INF_WORDS * 32ULL + size_t(hj & 31);
            meta = h_m1[hj];
        }
        const float sc1 = __half2float(__ushort_as_half(uint16_t(meta & 0xffffu)));
        const float err1 = __half2float(__ushort_as_half(uint16_t(meta >> 16)));
        if (!isfinite(err1) || !isfinite(sc1) || sc1 <= 0.0f) {
#pragma unroll
            for (int t = 0; t < QT; ++t) {
                if (t < n_q && isfinite(mv[t])) {
                    out_lb[size_t(t) * n_kv + j] = -INFINITY;
                    out_ub[size_t(t) * n_kv + j] = INFINITY;
                }
            }
            continue;
        }
        float dot[QT][4];
#pragma unroll
        for (int t = 0; t < QT; ++t) { dot[t][0] = dot[t][1] = dot[t][2] = dot[t][3] = 0.0f; }
        for (int blk = 0; blk < 8; ++blk) {
            const uint32_t a = cbase[size_t(blk * 3 + 0) * 32ULL];
            const uint32_t b = cbase[size_t(blk * 3 + 1) * 32ULL];
            const uint32_t c = cbase[size_t(blk * 3 + 2) * 32ULL];
            const uint32_t gs[4] = {
                a & 0xffffffu,
                (a >> 24) | ((b & 0xffffu) << 8),
                (b >> 16) | ((c & 0xffu) << 16),
                c >> 8
            };
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t w24 = gs[g];
                const int d = blk * 16 + g * 4;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float v = float(int((w24 >> (k * 6)) & 0x3fu) - 31);
#pragma unroll
                    for (int t = 0; t < QT; ++t) {
                        if (t < n_q && isfinite(mv[t])) {
                            const float4 qv = sq[t][d + k];
                            dot[t][0] = fmaf(qv.x, v, dot[t][0]);
                            dot[t][1] = fmaf(qv.y, v, dot[t][1]);
                            dot[t][2] = fmaf(qv.z, v, dot[t][2]);
                            dot[t][3] = fmaf(qv.w, v, dot[t][3]);
                        }
                    }
                }
            }
        }
        const float r_base = 1.0002f * err1 + eps_c;
#pragma unroll
        for (int t = 0; t < QT; ++t) {
            if (t < n_q && isfinite(mv[t])) {
                const float de0 = fmaf(dot[t][0], sc1, smu_dot[t][0]);
                const float de1 = fmaf(dot[t][1], sc1, smu_dot[t][1]);
                const float de2 = fmaf(dot[t][2], sc1, smu_dot[t][2]);
                const float de3 = fmaf(dot[t][3], sc1, smu_dot[t][3]);
                float lb, ub;
                idx_compute_bounds(mv[t], r_base, de0, de1, de2, de3,
                                   sw[t][0], sw[t][1], sw[t][2], sw[t][3],
                                   sqn[t][0], sqn[t][1], sqn[t][2], sqn[t][3],
                                   smn[t], USE_SUBSET_CS, lb, ub);
                out_lb[size_t(t) * n_kv + j] = lb;
                out_ub[size_t(t) * n_kv + j] = ub;
            }
        }
    }
}

static int64_t nemo_idx_inf_max_b() {
    static const int64_t v = []() -> int64_t {
        const char * e = std::getenv("BEL_NEMO_IQ2_SCALABLE_PREFILL");
        if (!e || std::atoi(e) != 1) return 16;
        return std::getenv("BEL_NEMO_IQ2_TILE") ? 4096 : 512;
    }();
    return v;
}

bool nemo_idx_inf_topk_supported(const ggml_tensor * op) {
    const int64_t B = op->ne[1];
    if (op->type != GGML_TYPE_I32 || B < 1 || B > nemo_idx_inf_max_b() || op->ne[2] != 1 || op->ne[3] != 1) return false;
    if (!op->src[0] || !op->src[1] || !op->src[2] || !op->src[3] || !op->src[4]) return false;
    if (op->src[0]->type != GGML_TYPE_F32 || op->src[0]->ne[0] != IDX_INF_D || op->src[0]->ne[1] != IDX_INF_H || op->src[0]->ne[2] != B) return false;
    if (op->src[1]->type != GGML_TYPE_F32 || op->src[1]->ne[0] != IDX_INF_H || op->src[1]->ne[1] != B) return false;
    if (op->src[2]->type != GGML_TYPE_F32 || op->src[2]->ne[0] != IDX_INF_D || op->src[2]->ne[1] != B) return false;
    if (op->src[3]->type != GGML_TYPE_I64 || op->src[3]->ne[0] != B) return false;
    if (op->src[4]->type != GGML_TYPE_F16 || op->src[4]->ne[1] != B) return false;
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
    static int32_t   h_b_cap = 0;
    static int32_t * h_cnt = nullptr;
    static int32_t * h_cert = nullptr, * h_bnd = nullptr, * h_out = nullptr;
    static float   * h_cert_s = nullptr;

    const bool need_select = (n_kv > topk);
    static const bool use_gpu_exact = []() {
        const char * e = std::getenv("BEL_NEMO_IDX_GPU_EXACT");
        return e && std::atoi(e) != 0;
    }();
    const bool tiled = p[7] == 2;
    const bool exact = tiled || (use_gpu_exact && p[7] && n_kv <= 8192 && topk <= 2048);
    const int32_t B = (int32_t) dst->ne[1];
    constexpr int32_t MT_QT = 4;
    if (B > h_b_cap) {
        if (h_qw_ik) { cudaFreeHost(h_qw_ik); cudaFreeHost(h_slot); }
        const int32_t new_b_cap = std::max(B, 16);
        CUDA_CHECK(cudaHostAlloc(&h_qw_ik, size_t(new_b_cap) * (IDX_INF_H * IDX_INF_D + IDX_INF_H + IDX_INF_D) * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_slot, size_t(new_b_cap) * sizeof(int64_t), cudaHostAllocDefault));
        h_b_cap = new_b_cap;
    }
    if (!h_cnt) {
        CUDA_CHECK(cudaHostAlloc(&h_cnt, 4 * sizeof(int32_t), cudaHostAllocDefault));
    }
    if (need_select && !tiled) {
        const int32_t lb_mult = (B > 1 && !exact) ? MT_QT : 1;
        if (n_kv * lb_mult > d_kv_cap) {
            if (d_lb1) { cudaFree(d_lb1); cudaFree(d_ub1); }
            CUDA_CHECK(cudaMalloc(&d_lb1, size_t(n_kv) * size_t(lb_mult) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ub1, size_t(n_kv) * size_t(lb_mult) * sizeof(float)));
            d_kv_cap = n_kv * lb_mult;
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
    static const bool use_subset_cs = []() {
        const char * e = std::getenv("BEL_NEMO_IDX_SUBSET_CS");
        return !e || std::atoi(e) != 0;
    }();
    auto ms_since = [](const std::chrono::steady_clock::time_point & a) -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    };

    float * h_q = h_qw_ik;
    float * h_w = h_qw_ik + size_t(B) * IDX_INF_H * IDX_INF_D;
    float * h_ik = h_w + size_t(B) * IDX_INF_H;
    CUDA_CHECK(cudaMemcpyAsync(h_ik, dst->src[2]->data, size_t(B) * IDX_INF_D * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_slot, dst->src[3]->data, size_t(B) * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    if (need_select && !exact) {
        CUDA_CHECK(cudaMemcpyAsync(h_q, dst->src[0]->data, size_t(B) * IDX_INF_H * IDX_INF_D * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_w, dst->src[1]->data, size_t(B) * IDX_INF_H * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double t_h2d_ms = ms_since(t0_wall);

    const float * d_mu = nullptr;
    const uint32_t * d_c1 = nullptr, * d_m1 = nullptr, * h_c1 = nullptr, * h_m1 = nullptr, * h_c2 = nullptr;
    const uint16_t * h_e2 = nullptr;
    int32_t gpu_rows = 0, ctx_cap = 0, s2_bits = 6;
    for (int32_t t = 0; t < B; ++t) {
        GGML_ASSERT(h_slot[t] >= 0 && h_slot[t] <= INT32_MAX);
        const int32_t app_rc = app_cb(self, il, int32_t(h_slot[t]), h_ik + size_t(t) * IDX_INF_D,
                &d_mu, &d_c1, &d_m1, &h_c1, &h_m1, &h_c2, &h_e2, &gpu_rows, &ctx_cap, &s2_bits);
        GGML_ASSERT(app_rc == 0);
    }

    if (tiled) {
        GGML_ASSERT(s2_bits == 16 && cbs->stage && n_kv <= ctx_cap && ctx_cap <= 1048576 && topk <= 2048);
        if (gpu_rows) {
            idx_cache_keys_k<<<B, IDX_INF_D, 0, stream>>>((const float *) dst->src[2]->data,
                    (const int64_t *) dst->src[3]->data, (__half *) d_c1, gpu_rows);
        }
        if (!need_select) return;

        const int hot = std::min(n_kv, cbs->stage(self, il, 0, 0, nullptr));
        GGML_ASSERT(hot >= std::min(gpu_rows, n_kv));
        const size_t stride = dst->src[4]->nb[1] / sizeof(__half);
        const int tile = std::min({ B, 32, (4 * 1024 * 1024) / n_kv });
        ggml_cuda_pool_alloc<float> scores(ctx.pool(), size_t(tile) * n_kv);
        ggml_cuda_pool_alloc<idx_radix_state> states(ctx.pool(), tile);
        ggml_cuda_pool_alloc<int32_t> hists(ctx.pool(), tile * IDX_INF_RADIX_BLOCKS * IDX_INF_RADIX_BINS);
        ggml_cuda_pool_alloc<float> tau(ctx.pool(), tile);
        for (int t = 0; t < B; t += tile) {
            const int nq = std::min(tile, B - t);
            const auto * q = (const float *) dst->src[0]->data + t * IDX_INF_H * IDX_INF_D;
            const auto * w = (const float *) dst->src[1]->data + t * IDX_INF_H;
            const auto * mask = (const __half *) dst->src[4]->data + size_t(t) * stride;
            auto scan = [&](const __half * keys, int first, int count) {
                if (!count) return;
                const dim3 grid((count + 31) / 32, (nq + 3) / 4);
                if (nq == 1) {
                    idx_tiled_score_k<1><<<grid, 128, 0, stream>>>(q, w, mask, stride, keys, first, count, n_kv, nq, scores.get());
                } else {
                    idx_tiled_score_k<4><<<grid, 128, 0, stream>>>(q, w, mask, stride, keys, first, count, n_kv, nq, scores.get());
                }
            };
            scan((const __half *) d_c1, 0, std::min(n_kv, gpu_rows));
            if (hot > gpu_rows) scan((const __half *) h_c2, gpu_rows, hot - gpu_rows);
            for (int first = hot; first < n_kv; first += idx_stage_ring::rows) {
                static thread_local idx_stage_ring ring;
                const int i = ring.acquire();
                const int count = std::min(n_kv - first, idx_stage_ring::rows);
                GGML_ASSERT(cbs->stage(self, il, first, count, (uint16_t *) ring.host[i]) == 0);
                __half * dev = nullptr;
                CUDA_CHECK(cudaHostGetDevicePointer(&dev, ring.host[i], 0));
                scan(dev, first, count);
                CUDA_CHECK(cudaEventRecord(ring.done[i], stream));
            }
            idx_select_kth_largest(scores.get(), n_kv, topk, states.get(), hists.get(), tau.get(), stream, nq);
            idx_inf_exact_topk_sort_k<<<nq, 1024, 0, stream>>>(scores.get(), mask, tau.get(), n_kv, topk,
                    (int32_t *) dst->data + size_t(t) * topk, stride);
        }
        CUDA_CHECK(cudaGetLastError());
        if (st_cb) st_cb(self, 0, n_kv, topk, 0, ms_since(t0_wall), t_h2d_ms, 0, 0, 0, 0, 0);
        return;
    }

    if (!need_select) {
        return;
    }

    const float * q_d0 = (const float *) dst->src[0]->data;
    const float * w_d0 = (const float *) dst->src[1]->data;
    const __half * mask_d0 = (const __half *) dst->src[4]->data;
    const size_t mask_stride = dst->src[4]->nb[1] / sizeof(__half);
    const int32_t s1_blocks = (n_kv > gpu_rows) ? std::min(112, (n_kv + 255) / 256) : std::min(512, (n_kv + 255) / 256);

    if (exact) {
        GGML_ASSERT(s2_bits == 16 && h_c2);
        const auto ts1 = std::chrono::steady_clock::now();
        const int32_t blocks = std::min(256, std::max(1, (n_kv + 3) / 4));
        for (int32_t t = 0; t < B; ++t) {
            const auto * mask = mask_d0 + size_t(t) * mask_stride;
            idx_inf_exact_f16_score_k<<<blocks, 128, 0, stream>>>(
                q_d0 + t * IDX_INF_H * IDX_INF_D, w_d0 + t * IDX_INF_H, mask,
                reinterpret_cast<const uint16_t *>(h_c2), d_lb1, n_kv);
            idx_select_kth_largest(d_lb1, n_kv, topk, d_rstate, d_rhists, d_tau1, stream);
            idx_inf_exact_topk_sort_k<<<1, 1024, 0, stream>>>(
                d_lb1, mask, d_tau1, n_kv, topk, (int32_t *) dst->data + size_t(t) * topk);
            if (st_cb) st_cb(self, 0, n_kv, topk, 0, ms_since(t0_wall) / B, t_h2d_ms / B, ms_since(ts1) / B, 0.0, 0.0, 0.0, 0.0);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (B > 1) {
        // Multi-token verify: tile up to MT_QT=4 queries per Stage-1 scan to amortize PCIe 6-bit reads.
        for (int32_t t0 = 0; t0 < B; t0 += MT_QT) {
            const int32_t tc = std::min(MT_QT, B - t0);
            const auto ts1 = std::chrono::steady_clock::now();
            const float * qt_d = q_d0 + size_t(t0) * IDX_INF_H * IDX_INF_D;
            const float * wt_d = w_d0 + size_t(t0) * IDX_INF_H;
            const __half * mt_d = mask_d0 + size_t(t0) * mask_stride;
            if (use_subset_cs) {
                idx_inf_stage1_mt_kernel<true, MT_QT><<<s1_blocks, 256, 0, stream>>>(
                    qt_d, wt_d, d_mu, mt_d, mask_stride, d_c1, d_m1, h_c1, h_m1, d_lb1, d_ub1, gpu_rows, n_kv, tc);
            } else {
                idx_inf_stage1_mt_kernel<false, MT_QT><<<s1_blocks, 256, 0, stream>>>(
                    qt_d, wt_d, d_mu, mt_d, mask_stride, d_c1, d_m1, h_c1, h_m1, d_lb1, d_ub1, gpu_rows, n_kv, tc);
            }
            const double t_s1_launch_ms = ms_since(ts1);
            for (int32_t ti = 0; ti < tc; ++ti) {
                const int32_t t = t0 + ti;
                const float * q_d = q_d0 + size_t(t) * IDX_INF_H * IDX_INF_D;
                const float * w_d = w_d0 + size_t(t) * IDX_INF_H;
                const __half * mask_d = mask_d0 + size_t(t) * mask_stride;
                float * lb1_t = d_lb1 + size_t(ti) * size_t(n_kv);
                float * ub1_t = d_ub1 + size_t(ti) * size_t(n_kv);
                int32_t * dst_t = (int32_t *) dst->data + size_t(t) * size_t(topk);

                idx_select_kth_largest(lb1_t, n_kv, topk, d_rstate, d_rhists, d_tau1, stream);
                CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, 4 * sizeof(int32_t), stream));
                idx_compact_stage1_k<<<std::min(256, (n_kv + 255) / 256), 256, 0, stream>>>(
                    lb1_t, ub1_t, mask_d, d_tau1, d_cand, d_cnt + 0, d_cand_cap, n_kv);
                CUDA_CHECK(cudaMemcpyAsync(h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                const auto ts1w = std::chrono::steady_clock::now();
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const double t_s1_sync_ms = ms_since(ts1w);

                int32_t n_cands = h_cnt[0];
                int32_t is_fallback = 0;
                if (n_cands > d_cand_cap) {
                    is_fallback = 1;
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
                if (n_cands <= topk) {
                    if (n_cands > 0) {
                        CUDA_CHECK(cudaMemcpyAsync(h_bnd, d_cand, size_t(n_cands) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                    }
                    for (int32_t i = 0; i < n_cands && i < topk; ++i) h_out[i] = h_bnd[i];
                    for (int32_t i = n_cands; i < topk; ++i) h_out[i] = -1;
                    CUDA_CHECK(cudaMemcpyAsync(dst_t, h_out, size_t(topk) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    if (st_cb) st_cb(self, is_fallback, n_cands, 0, n_cands, ms_since(t0_wall), (t == 0 ? t_h2d_ms : 0.0), (ti == 0 ? t_s1_launch_ms : 0.0), t_s1_sync_ms, 0.0, 0.0, 0.0);
                    continue;
                }
                const auto ts2 = std::chrono::steady_clock::now();
                const int32_t s2_blocks = std::min(112, std::max(1, (n_cands + 255) / 256));
                if (s2_bits == 16 || s2_bits == 12 || s2_bits == 8) {
                    auto launch = [&](auto bits, auto subset) {
                        constexpr int width = decltype(bits)::value;
                        constexpr int rows = width == 8 ? 32 : 16;
                        const int blocks = std::min(224, (n_cands + rows - 1) / rows);
                        idx_inf_stage2_coop_kernel<decltype(subset)::value, width><<<blocks, 256, 0, stream>>>(
                            q_d, w_d, d_mu, mask_d, d_cand, n_cands, d_c1, d_m1, h_c1, h_m1, h_c2, h_e2, d_lb2, d_ub2, gpu_rows);
                    };
                    auto refine = [&](auto bits) {
                        if (use_subset_cs) launch(bits, std::true_type{});
                        else               launch(bits, std::false_type{});
                    };
                    if (s2_bits == 16)      refine(std::integral_constant<int, 16>{});
                    else if (s2_bits == 12) refine(std::integral_constant<int, 12>{});
                    else                    refine(std::integral_constant<int, 8>{});
                } else {
                    if (use_subset_cs) {
                        idx_inf_stage2_kernel<true, 6><<<s2_blocks, 256, 0, stream>>>(
                            q_d, w_d, d_mu, mask_d, d_cand, n_cands, d_c1, d_m1, h_c1, h_m1, h_c2, h_e2, d_lb2, d_ub2, gpu_rows);
                    } else {
                        idx_inf_stage2_kernel<false, 6><<<s2_blocks, 256, 0, stream>>>(
                            q_d, w_d, d_mu, mask_d, d_cand, n_cands, d_c1, d_m1, h_c1, h_m1, h_c2, h_e2, d_lb2, d_ub2, gpu_rows);
                    }
                }
                idx_select_kth_largest(d_lb2, n_cands, topk, d_rstate, d_rhists, d_tau2_lb, stream);
                idx_select_kth_largest(d_ub2, n_cands, topk, d_rstate, d_rhists, d_tau2_ub, stream);
                CUDA_CHECK(cudaMemsetAsync(d_cnt + 1, 0, 2 * sizeof(int32_t), stream));
                idx_split_stage2_k<<<s2_blocks, 256, 0, stream>>>(
                    d_cand, d_lb2, d_ub2, n_cands, d_tau2_lb, d_tau2_ub,
                    d_cert, d_cert_s, d_cnt + 1, d_cert_cap, d_bnd, d_cnt + 2, d_bnd_cap);
                CUDA_CHECK(cudaMemcpyAsync(h_cnt + 1, d_cnt + 1, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                const double t_s2_launch_ms = ms_since(ts2);
                const auto ts2w = std::chrono::steady_clock::now();
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const double t_s2_sync_ms = ms_since(ts2w);
                const int32_t n_cert = h_cnt[1];
                const int32_t n_bnd  = h_cnt[2];
                GGML_ASSERT(n_cert <= topk);
                if (n_bnd > d_bnd_cap) {
                    is_fallback = 1;
                    cudaFree(d_bnd); cudaFreeHost(h_bnd);
                    CUDA_CHECK(cudaMalloc(&d_bnd, size_t(n_bnd) * sizeof(int32_t)));
                    CUDA_CHECK(cudaHostAlloc(&h_bnd, size_t(n_bnd) * sizeof(int32_t), cudaHostAllocDefault));
                    d_bnd_cap = n_bnd;
                    CUDA_CHECK(cudaMemsetAsync(d_cnt + 1, 0, 2 * sizeof(int32_t), stream));
                    idx_split_stage2_k<<<s2_blocks, 256, 0, stream>>>(
                        d_cand, d_lb2, d_ub2, n_cands, d_tau2_lb, d_tau2_ub,
                        d_cert, d_cert_s, d_cnt + 1, d_cert_cap, d_bnd, d_cnt + 2, d_bnd_cap);
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
                const auto td2h = std::chrono::steady_clock::now();
                if (n_cert > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(h_cert, d_cert, size_t(n_cert) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(h_cert_s, d_cert_s, size_t(n_cert) * sizeof(float), cudaMemcpyDeviceToHost, stream));
                }
                if (n_bnd > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(h_bnd, d_bnd, size_t(n_bnd) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                const double t_d2h_ms = ms_since(td2h);
                const int32_t vrc = ver_cb(self, il, n_kv, topk,
                        h_q + size_t(t) * IDX_INF_H * IDX_INF_D, h_w + size_t(t) * IDX_INF_H,
                        h_cert, h_cert_s, n_cert, h_bnd, n_bnd, h_out);
                GGML_ASSERT(vrc == 0);
                CUDA_CHECK(cudaMemcpyAsync(dst_t, h_out, size_t(topk) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                if (st_cb) {
                    st_cb(self, is_fallback, n_cands, n_cert, n_bnd, (t == B - 1 ? ms_since(t0_wall) : 0.0),
                          (t == 0 ? t_h2d_ms : 0.0), (ti == 0 ? t_s1_launch_ms : 0.0), t_s1_sync_ms, t_s2_launch_ms, t_s2_sync_ms, t_d2h_ms);
                }
            }
        }
        return;
    }

    const float * q_d = q_d0;
    const float * w_d = w_d0;
    const __half * mask_d = mask_d0;

    // Stage 1: scan all [0, n_kv) with centered 6b bounds (zero-spill float4 + optional subsetCS).
    const auto ts1 = std::chrono::steady_clock::now();
    if (use_subset_cs) {
        idx_inf_stage1_kernel<true><<<s1_blocks, 256, 0, stream>>>(
            q_d, w_d, d_mu, mask_d, d_c1, d_m1, h_c1, h_m1, d_lb1, d_ub1, gpu_rows, n_kv);
    } else {
        idx_inf_stage1_kernel<false><<<s1_blocks, 256, 0, stream>>>(
            q_d, w_d, d_mu, mask_d, d_c1, d_m1, h_c1, h_m1, d_lb1, d_ub1, gpu_rows, n_kv);
    }
    idx_select_kth_largest(d_lb1, n_kv, topk, d_rstate, d_rhists, d_tau1, stream);

    CUDA_CHECK(cudaMemsetAsync(d_cnt, 0, 4 * sizeof(int32_t), stream));
    idx_compact_stage1_k<<<std::min(256, (n_kv + 255) / 256), 256, 0, stream>>>(
        d_lb1, d_ub1, mask_d, d_tau1, d_cand, d_cnt + 0, d_cand_cap, n_kv);
    CUDA_CHECK(cudaMemcpyAsync(h_cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    const double t_s1_launch_ms = ms_since(ts1);
    const auto ts1w = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double t_s1_sync_ms = ms_since(ts1w);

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
            st_cb(self, is_fallback, n_cands, 0, n_cands, ms_since(t0_wall), t_h2d_ms, t_s1_launch_ms, t_s1_sync_ms, 0.0, 0.0, 0.0);
        }
        return;
    }

    // Stage 2: refine candidates with packed residuals or derive them from mapped F16 keys.
    const auto ts2 = std::chrono::steady_clock::now();
    const int32_t s2_blocks = std::min(112, std::max(1, (n_cands + 255) / 256));
    if (s2_bits == 16 || s2_bits == 12 || s2_bits == 8) {
        auto launch = [&](auto bits, auto subset) {
            constexpr int width = decltype(bits)::value;
            constexpr int rows = width == 8 ? 32 : 16;
            const int blocks = std::min(224, (n_cands + rows - 1) / rows);
            idx_inf_stage2_coop_kernel<decltype(subset)::value, width><<<blocks, 256, 0, stream>>>(
                q_d, w_d, d_mu, mask_d, d_cand, n_cands, d_c1, d_m1, h_c1, h_m1, h_c2, h_e2, d_lb2, d_ub2, gpu_rows);
        };
        auto refine = [&](auto bits) {
            if (use_subset_cs) launch(bits, std::true_type{});
            else               launch(bits, std::false_type{});
        };
        if (s2_bits == 16)      refine(std::integral_constant<int, 16>{});
        else if (s2_bits == 12) refine(std::integral_constant<int, 12>{});
        else                    refine(std::integral_constant<int, 8>{});
    } else {
        if (use_subset_cs) {
            idx_inf_stage2_kernel<true, 6><<<s2_blocks, 256, 0, stream>>>(
                q_d, w_d, d_mu, mask_d, d_cand, n_cands, d_c1, d_m1, h_c1, h_m1, h_c2, h_e2, d_lb2, d_ub2, gpu_rows);
        } else {
            idx_inf_stage2_kernel<false, 6><<<s2_blocks, 256, 0, stream>>>(
                q_d, w_d, d_mu, mask_d, d_cand, n_cands, d_c1, d_m1, h_c1, h_m1, h_c2, h_e2, d_lb2, d_ub2, gpu_rows);
        }
    }
    idx_select_kth_largest(d_lb2, n_cands, topk, d_rstate, d_rhists, d_tau2_lb, stream);
    idx_select_kth_largest(d_ub2, n_cands, topk, d_rstate, d_rhists, d_tau2_ub, stream);

    CUDA_CHECK(cudaMemsetAsync(d_cnt + 1, 0, 2 * sizeof(int32_t), stream));
    idx_split_stage2_k<<<s2_blocks, 256, 0, stream>>>(
        d_cand, d_lb2, d_ub2, n_cands, d_tau2_lb, d_tau2_ub,
        d_cert, d_cert_s, d_cnt + 1, d_cert_cap, d_bnd, d_cnt + 2, d_bnd_cap);
    CUDA_CHECK(cudaMemcpyAsync(h_cnt + 1, d_cnt + 1, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    const double t_s2_launch_ms = ms_since(ts2);
    const auto ts2w = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double t_s2_sync_ms = ms_since(ts2w);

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

    const auto td2h = std::chrono::steady_clock::now();
    if (n_cert > 0) {
        CUDA_CHECK(cudaMemcpyAsync(h_cert, d_cert, size_t(n_cert) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_cert_s, d_cert_s, size_t(n_cert) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    if (n_bnd > 0) {
        CUDA_CHECK(cudaMemcpyAsync(h_bnd, d_bnd, size_t(n_bnd) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double t_d2h_ms = ms_since(td2h);

    const int32_t vrc = ver_cb(self, il, n_kv, topk, h_q, h_w, h_cert, h_cert_s, n_cert, h_bnd, n_bnd, h_out);
    GGML_ASSERT(vrc == 0);
    CUDA_CHECK(cudaMemcpyAsync(dst->data, h_out, size_t(topk) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    if (st_cb) {
        st_cb(self, is_fallback, n_cands, n_cert, n_bnd, ms_since(t0_wall),
              t_h2d_ms, t_s1_launch_ms, t_s1_sync_ms, t_s2_launch_ms, t_s2_sync_ms, t_d2h_ms);
    }
}
