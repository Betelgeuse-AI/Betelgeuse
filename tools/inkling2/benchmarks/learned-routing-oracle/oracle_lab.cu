// Phase II.2 Deep Oracle Intelligence Lab:
// - Incremental scaling (12K / 50K / 100K / 250K) stored compactly in FP16 on GPU
// - Router soft-target distillation (sigmoid(rl) + static gate.bias) + hard-negative nonresident ranking loss
// - Shared residual trunk + LayerNorm + per-layer specialized heads + multi-tap + short temporal EMA history
// - Learning curves + Precision@60/70/80/90% Recall + Recall@Byte/Deadline budgets + exact INT8 quantization
// Compile:
//   nvcc -O3 -arch=sm_86 -std=c++17 tools/inkling2/benchmarks/learned-routing-oracle/oracle_lab.cu \
//        -lcublas -o ./oracle_lab

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define CK(call)                                                                                     \
    do {                                                                                             \
        cudaError_t e__ = (call);                                                                    \
        if (e__ != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e__)); \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

#define CUBLAS_CK(call)                                                                              \
    do {                                                                                             \
        cublasStatus_t s__ = (call);                                                                 \
        if (s__ != CUBLAS_STATUS_SUCCESS) {                                                          \
            std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int) s__);         \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

constexpr int H = 2304;
constexpr int NE = 128;
constexpr int TOPK = 8;
constexpr int NCALLS = 48;
constexpr int NOUTER = 12;
constexpr int NTAPS = 7;
constexpr uint64_t NV_BYTES = 4478976ull;
constexpr uint64_t MX_BYTES = 8211456ull;

struct OracleStep {
    int32_t tok_in, pos, next_tok, req_id;
    uint16_t h[NTAPS][H];
    uint8_t ids[NCALLS][TOPK];
    uint16_t wts[NCALLS][TOPK];
    uint16_t rl[NOUTER][NE];
    uint64_t res[NOUTER][2];
    uint8_t miss[NOUTER];
    uint32_t pad;
};
static_assert(sizeof(OracleStep) == 36704, "OracleStep size mismatch");

static inline int outer_visit(int oi) { return oi < 6 ? oi : (42 + (oi - 6)); }
static inline uint64_t outer_bytes(int oi) { return oi < 8 ? NV_BYTES : MX_BYTES; }
static inline bool is_resident(const OracleStep & s, int oi, int e) {
    return ((s.res[oi][e >> 6] >> (e & 63)) & 1ull) != 0;
}

__global__ void k_unpack_batch(const __half * __restrict__ X_all, const __half * __restrict__ SC_all,
                               const uint8_t * __restrict__ flags_all, const int * __restrict__ idx,
                               float * __restrict__ X_b, float * __restrict__ Y_b, float * __restrict__ SC_b,
                               float * __restrict__ RES_b, int B, int D_in, int M,
                               float in_keep_prob, uint64_t in_seed) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot_x = (size_t) B * D_in;
    if (tid < tot_x) {
        float v = __half2float(X_all[(size_t) idx[tid / D_in] * D_in + (tid % D_in)]);
        if (in_keep_prob < 0.9999f) {
            uint64_t x = tid ^ in_seed;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            x = x ^ (x >> 31);
            float u = (float) (x & 0xffffffu) / 16777216.0f;
            v = (u < in_keep_prob) ? (v / in_keep_prob) : 0.0f;
        }
        X_b[tid] = v;
    }
    size_t tot_m = (size_t) B * M;
    if (tid < tot_m) {
        size_t src_off = (size_t) idx[tid / M] * M + (tid % M);
        SC_b[tid] = __half2float(SC_all[src_off]);
        uint8_t f = flags_all[src_off];
        Y_b[tid] = (f & 1u) ? 1.0f : 0.0f;
        RES_b[tid] = (f & 2u) ? 1.0f : 0.0f;
    }
}

__global__ void k_rmsnorm_rows_to_fp16(const uint16_t * __restrict__ src, __half * __restrict__ dst,
                                       int N, int D_in, int dst_stride, int dst_col_off) {
    int n = blockIdx.x;
    if (n >= N) return;
    __shared__ float ssum[8];
    const uint16_t * x = src + (size_t) n * D_in;
    __half * y = dst + (size_t) n * dst_stride + dst_col_off;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < D_in; i += blockDim.x) {
        float v = __half2float(__ushort_as_half(x[i]));
        acc += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) ssum[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (int) (blockDim.x / 32); ++w) tot += ssum[w];
        ssum[0] = rsqrtf(tot / (float) D_in + 1e-6f);
    }
    __syncthreads();
    float inv = ssum[0];
    for (int i = threadIdx.x; i < D_in; i += blockDim.x) {
        y[i] = __float2half(__half2float(__ushort_as_half(x[i])) * inv);
    }
}

__global__ void k_rmsnorm_fwd(const float * __restrict__ X, float * __restrict__ Y, float * __restrict__ inv_out,
                              int B, int K) {
    int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float ssum[8];
    const float * x = X + (size_t) b * K;
    float * y = Y + (size_t) b * K;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) acc += x[i] * x[i];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) ssum[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int w = 0; w < (int) (blockDim.x / 32); ++w) t += ssum[w];
        float inv = rsqrtf(t / (float) K + 1e-6f);
        ssum[0] = inv;
        inv_out[b] = inv;
    }
    __syncthreads();
    float inv = ssum[0];
    for (int i = threadIdx.x; i < K; i += blockDim.x) y[i] = x[i] * inv;
}

__global__ void k_rmsnorm_bwd(const float * __restrict__ dY, const float * __restrict__ Y_norm,
                              const float * __restrict__ inv_rms, float * __restrict__ dX, int B, int K) {
    int b = blockIdx.x;
    if (b >= B) return;
    __shared__ float sdot[8];
    const float * dy = dY + (size_t) b * K;
    const float * y = Y_norm + (size_t) b * K;
    float * dx = dX + (size_t) b * K;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) acc += dy[i] * y[i];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) sdot[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int w = 0; w < (int) (blockDim.x / 32); ++w) t += sdot[w];
        sdot[0] = t / (float) K;
    }
    __syncthreads();
    float mean_dot = sdot[0], inv = inv_rms[b];
    for (int i = threadIdx.x; i < K; i += blockDim.x) dx[i] = (dy[i] - y[i] * mean_dot) * inv;
}

__global__ void k_add_bias_silu_drop(float * H_act, float * H_pre, const float * bias, int B, int K,
                                     float keep_prob, uint64_t seed) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < (size_t) B * K) {
        float z = H_act[tid] + bias[tid % K];
        H_pre[tid] = z;
        float s = z / (1.0f + expf(-z));
        if (keep_prob < 0.9999f) {
            uint64_t x = tid ^ seed;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            x = x ^ (x >> 31);
            float u = (float) (x & 0xffffffu) / 16777216.0f;
            s = (u < keep_prob) ? (s / keep_prob) : 0.0f;
        }
        H_act[tid] = s;
    }
}

__global__ void k_silu_bwd(float * dH, const float * H_pre, const float * H_act, int B, int K, float keep_prob) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < (size_t) B * K) {
        if (keep_prob < 0.9999f && H_act[tid] == 0.0f && H_pre[tid] != 0.0f) {
            dH[tid] = 0.0f; return;
        }
        float z = H_pre[tid], sig = 1.0f / (1.0f + expf(-z));
        float dsilu = sig * (1.0f + z * (1.0f - sig));
        dH[tid] *= dsilu * ((keep_prob < 0.9999f) ? (1.0f / keep_prob) : 1.0f);
    }
}

__global__ void k_add_bias_res(float * Y, const float * bias, const float * res, float scale, int B, int K) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < (size_t) B * K) {
        Y[tid] = res[tid] + scale * (Y[tid] + (bias ? bias[tid % K] : 0.0f));
    }
}

__global__ void k_add_bias_only(float * Y, const float * bias, int B, int M) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < (size_t) B * M) Y[tid] += bias[tid % M];
}

__global__ void k_add_vec(float * dst, const float * src, size_t n) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) dst[tid] += src[tid];
}

// Per-layer affine modulation writing contiguous [NL_t, B, T] so per-layer GEMMs are standard batched BLAS calls!
__global__ void k_layer_mod_fwd_lbt(const float * __restrict__ X, const float * __restrict__ gamma,
                                    const float * __restrict__ beta, float * __restrict__ Y_lbt,
                                    int B, int NL_t, int T) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) NL_t * B * T;
    if (tid < tot) {
        int k = (int) (tid % T);
        int b = (int) ((tid / T) % B);
        int l = (int) (tid / ((size_t) B * T));
        Y_lbt[tid] = gamma[l * T + k] * X[(size_t) b * T + k] + beta[l * T + k];
    }
}

__global__ void k_layer_mod_bwd_lbt(const float * __restrict__ dY_lbt, const float * __restrict__ X,
                                    const float * __restrict__ gamma, float * __restrict__ dX,
                                    float * __restrict__ dgamma, float * __restrict__ dbeta,
                                    int B, int NL_t, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < B * T) {
        int b = idx / T, k = idx % T;
        float acc = 0.0f;
        for (int l = 0; l < NL_t; ++l) acc += dY_lbt[((size_t) l * B + b) * T + k] * gamma[l * T + k];
        dX[idx] = acc;
    }
    if (idx < NL_t * T) {
        int l = idx / T, k = idx % T;
        float dg = 0.0f, db = 0.0f;
        for (int b = 0; b < B; ++b) {
            float g = dY_lbt[((size_t) l * B + b) * T + k];
            dg += g * X[(size_t) b * T + k];
            db += g;
        }
        dgamma[idx] = dg;
        dbeta[idx] = db;
    }
}

// Repack [NL_t, B, NE] <-> [B, NL_t, NE]
__global__ void k_z_lbn_to_bln(const float * __restrict__ src, float * __restrict__ dst, int B, int NL_t) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) B * NL_t * NE;
    if (tid < tot) {
        int e = (int) (tid % NE);
        int l = (int) ((tid / NE) % NL_t);
        int b = (int) (tid / ((size_t) NL_t * NE));
        dst[tid] = src[((size_t) l * B + b) * NE + e];
    }
}

__global__ void k_dz_bln_to_lbn(const float * __restrict__ src, float * __restrict__ dst, int B, int NL_t) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) NL_t * B * NE;
    if (tid < tot) {
        int e = (int) (tid % NE);
        int b = (int) ((tid / NE) % B);
        int l = (int) (tid / ((size_t) B * NE));
        dst[tid] = src[((size_t) b * NL_t + l) * NE + e];
    }
}

__global__ void k_hybrid_loss_grad(const float * __restrict__ Z, const float * __restrict__ Y_top8,
                                   const float * __restrict__ SC_soft, const float * __restrict__ RES,
                                   float * __restrict__ dZ, float * __restrict__ loss_out,
                                   int B, int NL_t, int oi_begin,
                                   float w_distill, float w_top8, float w_rank,
                                   float rank_margin, float hard_cut, float pos_boost) {
    int bl = blockIdx.x;
    int e = threadIdx.x;
    if (bl >= B * NL_t || e >= NE) return;
    int li = bl % NL_t;
    int oi = oi_begin + li;
    int off = bl * NE + e;

    float z = Z[off], y = Y_top8[off], sc = SC_soft[off];
    bool is_res = (RES[off] > 0.5f);
    float p = 1.0f / (1.0f + expf(-z));
    float log_sig = z >= 0.0f ? -log1pf(expf(-z)) : z - log1pf(expf(z));
    float log_1ms = z >= 0.0f ? -z - log1pf(expf(-z)) : -log1pf(expf(z));

    float byte_neg = (oi >= 8) ? 1.75f : 1.0f;
    float byte_pos = (oi >= 8) ? 1.35f : 1.0f;
    float dead_w = 1.0f + 0.15f * (float) (NL_t - 1 - li) / (float) max(1, NL_t - 1);

    float g_dist = w_distill * (p - sc);
    float l_dist = -w_distill * (sc * log_sig + (1.0f - sc) * log_1ms);

    float wt = is_res ? 0.35f : 3.20f;
    if (!is_res) {
        if (y < 0.5f) wt *= byte_neg;
        else wt *= pos_boost * byte_pos;
    }
    wt *= dead_w;
    float g_top = w_top8 * wt * (p - y);
    float l_top = -w_top8 * wt * (y * log_sig + (1.0f - y) * log_1ms);

    __shared__ float sz[NE];
    __shared__ uint8_t sy[NE], sres[NE];
    sz[e] = z; sy[e] = (y > 0.5f); sres[e] = is_res ? 1 : 0;
    __syncthreads();

    float g_rk = 0.0f, l_rk = 0.0f;
    if (w_rank > 0.0f && !is_res) {
        float pair_sc = w_rank * (oi >= 8 ? 1.50f : 1.0f) * dead_w * 0.20f;
        if (sy[e]) {
            for (int j = 0; j < NE; ++j) {
                if (!sres[j] && !sy[j]) {
                    float diff = z - sz[j] - rank_margin;
                    float prob_wrong = 1.0f / (1.0f + expf(diff));
                    float hard_w = (sz[j] > hard_cut) ? 2.0f : 0.4f;
                    g_rk -= pair_sc * hard_w * prob_wrong;
                    l_rk += pair_sc * hard_w * (diff >= 0.0f ? log1pf(expf(-diff)) : -diff + log1pf(expf(diff)));
                }
            }
        } else {
            for (int j = 0; j < NE; ++j) {
                if (!sres[j] && sy[j]) {
                    float diff = sz[j] - z - rank_margin;
                    float prob_wrong = 1.0f / (1.0f + expf(diff));
                    float hard_w = (z > hard_cut) ? 2.0f : 0.4f;
                    g_rk += pair_sc * hard_w * prob_wrong;
                }
            }
        }
    }

    float inv_b = 1.0f / (float) B;
    dZ[off] = (g_dist + g_top + g_rk) * inv_b;
    atomicAdd(loss_out, (l_dist + l_top + l_rk) / (float) (B * NL_t * NE));
}

__global__ void k_bias_grad(const float * dY, float * db, int B, int M) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M) {
        float acc = 0.0f;
        for (int b = 0; b < B; ++b) acc += dY[(size_t) b * M + m];
        db[m] = acc;
    }
}

__global__ void k_adamw(float * w, const float * g, float * m, float * v, int n,
                        float lr, float wd, float b1, float b2, float bc1, float bc2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gi = g[i];
        float mi = b1 * m[i] + (1.0f - b1) * gi;
        float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
        m[i] = mi; v[i] = vi;
        float mhat = mi / bc1, vhat = vi / bc2;
        w[i] = w[i] * (1.0f - lr * wd) - lr * mhat / (sqrtf(vhat) + 1e-8f);
    }
}

__global__ void k_sigmoid(const float * z, float * p, size_t tot) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tot) p[i] = 1.0f / (1.0f + expf(-z[i]));
}

__global__ void k_quant_act_sim(float * X, int N, int cols) {
    int n = blockIdx.x;
    if (n >= N) return;
    __shared__ float smax[8];
    float * row = X + (size_t) n * cols;
    float mx = 1e-6f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) mx = fmaxf(mx, fabsf(row[i]));
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 1e-6f;
        for (int w = 0; w < (int) (blockDim.x / 32); ++w) t = fmaxf(t, smax[w]);
        smax[0] = t;
    }
    __syncthreads();
    float s = smax[0] / 127.0f, inv_s = 127.0f / smax[0];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        row[i] = rintf(fminf(127.0f, fmaxf(-127.0f, row[i] * inv_s))) * s;
    }
}

static void quantize_weight_rows_inplace(float * d_w, int rows, int cols, std::vector<int8_t> * q_out = nullptr,
                                         std::vector<float> * sc_out = nullptr) {
    std::vector<float> h((size_t) rows * cols);
    CK(cudaMemcpy(h.data(), d_w, (size_t) rows * cols * 4, cudaMemcpyDeviceToHost));
    if (q_out) q_out->resize((size_t) rows * cols);
    if (sc_out) sc_out->resize(rows);
    for (int r = 0; r < rows; ++r) {
        float * row = h.data() + (size_t) r * cols;
        float amax = 1e-8f;
        for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(row[c]));
        float s = amax / 127.0f, inv_s = 127.0f / amax;
        if (sc_out) (*sc_out)[r] = s;
        for (int c = 0; c < cols; ++c) {
            int iv = std::max(-127, std::min(127, (int) std::lrintf(row[c] * inv_s)));
            row[c] = (float) iv * s;
            if (q_out) (*q_out)[(size_t) r * cols + c] = (int8_t) iv;
        }
    }
    CK(cudaMemcpy(d_w, h.data(), (size_t) rows * cols * 4, cudaMemcpyHostToDevice));
}

struct FullMetrics {
    double top8_rec = 0.0, miss_tok = 0.0;
    double mr_k[3] = {}, bp_k[3] = {};
    double prec_at_r[4] = {}, bprec_at_r[4] = {}, mb_at_r[4] = {};
    double rec_at_mb[4] = {}, bprec_at_mb[4] = {};
};

static FullMetrics compute_full_metrics(const std::vector<OracleStep> & steps, const std::vector<int> & y_idx,
                                        const float * probs, int oi_begin, int oi_end) {
    int N = (int) y_idx.size(), NL_t = oi_end - oi_begin, M = NL_t * NE;
    double top8_hit = 0, top8_tot = 0, miss_cnt = 0;
    double kh[3] = {}, kpb[3] = {}, kub[3] = {};
    struct Cand { float sc; uint8_t hit; uint64_t eb; };
    std::vector<Cand> all_nr;
    all_nr.reserve((size_t) N * NL_t * 95);

    std::vector<int> ord(NE);
    for (int n = 0; n < N; ++n) {
        const OracleStep & s = steps[y_idx[n]];
        const float * row = probs + (size_t) n * M;
        for (int li = 0; li < NL_t; ++li) {
            int oi = oi_begin + li, vis = outer_visit(oi);
            uint64_t eb = outer_bytes(oi);
            const float * sc = row + li * NE;
            bool sel[NE] = {}, res[NE] = {};
            for (int k = 0; k < TOPK; ++k) sel[s.ids[vis][k]] = true;
            for (int e = 0; e < NE; ++e) {
                res[e] = is_resident(s, oi, e);
                if (sel[e] && !res[e]) miss_cnt += 1.0;
            }
            std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin() + TOPK, ord.end(), [&](int a, int b) { return sc[a] > sc[b]; });
            for (int k = 0; k < TOPK; ++k) if (sel[ord[k]]) top8_hit += 1.0;
            top8_tot += TOPK;

            std::vector<int> nr;
            nr.reserve(NE);
            for (int e = 0; e < NE; ++e) {
                if (!res[e]) {
                    nr.push_back(e);
                    // Rank by expected bytes saved per transferred byte (utilizing p / (eb/NV_BYTES) vs raw p)
                    all_nr.push_back({sc[e], (uint8_t) (sel[e] ? 1 : 0), eb});
                }
            }
            int kmax = std::min((int) nr.size(), 4);
            std::partial_sort(nr.begin(), nr.begin() + kmax, nr.end(), [&](int a, int b) { return sc[a] > sc[b]; });
            int ks[3] = {1, 2, 4};
            for (int ki = 0; ki < 3; ++ki) {
                int K = std::min(ks[ki], (int) nr.size()), hits = 0;
                for (int i = 0; i < K; ++i) if (sel[nr[i]]) hits++;
                kh[ki] += hits; kpb[ki] += (double) K * eb; kub[ki] += (double) hits * eb;
            }
        }
    }

    std::sort(all_nr.begin(), all_nr.end(), [](const Cand & a, const Cand & b) { return a.sc > b.sc; });
    const double r_targets[4] = {0.60, 0.70, 0.80, 0.90};
    const double mb_targets[4] = {20.0, 35.0, 50.0, 75.0};
    FullMetrics fm;
    fm.top8_rec = top8_hit / std::max(1.0, top8_tot);
    fm.miss_tok = miss_cnt / std::max(1.0, (double) N);
    for (int i = 0; i < 3; ++i) {
        fm.mr_k[i] = kh[i] / std::max(1.0, miss_cnt);
        fm.bp_k[i] = kub[i] / std::max(1.0, kpb[i]);
    }

    double cum_hits = 0.0, cum_cnt = 0.0, cum_bytes = 0.0, cum_hbytes = 0.0;
    int ri = 0, mi = 0;
    for (const auto & c : all_nr) {
        cum_cnt += 1.0;
        cum_bytes += (double) c.eb;
        if (c.hit) { cum_hits += 1.0; cum_hbytes += (double) c.eb; }
        double cur_r = cum_hits / std::max(1.0, miss_cnt);
        double cur_mb = cum_bytes / (1e6 * std::max(1, N));
        while (ri < 4 && cur_r >= r_targets[ri]) {
            fm.prec_at_r[ri] = cum_hits / cum_cnt;
            fm.bprec_at_r[ri] = cum_hbytes / cum_bytes;
            fm.mb_at_r[ri] = cur_mb;
            ri++;
        }
        while (mi < 4 && cur_mb >= mb_targets[mi]) {
            fm.rec_at_mb[mi] = cur_r;
            fm.bprec_at_mb[mi] = cum_hbytes / cum_bytes;
            mi++;
        }
    }
    return fm;
}

static void print_fm(const char * name, const FullMetrics & m) {
    std::printf("%-34s | Top8 %5.2f%% | MR@1/2/4 %5.1f/%5.1f/%5.1f%% | BP@R60/70/80/90: %4.1f(%3.0fM) %4.1f(%3.0fM) %4.1f(%3.0fM) %4.1f(%3.0fM) | R@20/35/50/75M: %4.1f/%4.1f/%4.1f/%4.1f%%\n",
                name, 100.0 * m.top8_rec,
                100.0 * m.mr_k[0], 100.0 * m.mr_k[1], 100.0 * m.mr_k[2],
                100.0 * m.bprec_at_r[0], m.mb_at_r[0],
                100.0 * m.bprec_at_r[1], m.mb_at_r[1],
                100.0 * m.bprec_at_r[2], m.mb_at_r[2],
                100.0 * m.bprec_at_r[3], m.mb_at_r[3],
                100.0 * m.rec_at_mb[0], 100.0 * m.rec_at_mb[1],
                100.0 * m.rec_at_mb[2], 100.0 * m.rec_at_mb[3]);
}

static void print_per_layer_fm(const char * tag, const std::vector<OracleStep> & steps, const std::vector<int> & y_idx,
                               const float * probs, int oi_begin, int oi_end) {
    int N = (int) y_idx.size(), NL_t = oi_end - oi_begin, M = NL_t * NE;
    std::printf("  [Per-Layer %s]\n", tag);
    std::vector<int> ord(NE);
    for (int li = 0; li < NL_t; ++li) {
        int oi = oi_begin + li, vis = outer_visit(oi);
        double top8_hit = 0, miss_cnt = 0;
        std::vector<std::pair<float, uint8_t>> nr;
        nr.reserve((size_t) N * 95);
        for (int n = 0; n < N; ++n) {
            const OracleStep & s = steps[y_idx[n]];
            const float * sc = probs + (size_t) n * M + li * NE;
            bool sel[NE] = {}, res[NE] = {};
            for (int k = 0; k < TOPK; ++k) sel[s.ids[vis][k]] = true;
            for (int e = 0; e < NE; ++e) {
                res[e] = is_resident(s, oi, e);
                if (!res[e]) {
                    if (sel[e]) miss_cnt += 1.0;
                    nr.push_back({sc[e], (uint8_t) (sel[e] ? 1 : 0)});
                }
            }
            std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin() + TOPK, ord.end(), [&](int a, int b) { return sc[a] > sc[b]; });
            for (int k = 0; k < TOPK; ++k) if (sel[ord[k]]) top8_hit += 1.0;
        }
        std::sort(nr.begin(), nr.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        double ch = 0, cc = 0;
        double pr[4] = {}, cntr[4] = {};
        const double rt[4] = {0.60, 0.70, 0.80, 0.90};
        int ri = 0;
        for (const auto & c : nr) {
            cc += 1.0;
            if (c.second) ch += 1.0;
            double r = ch / std::max(1.0, miss_cnt);
            while (ri < 4 && r >= rt[ri]) {
                pr[ri] = ch / cc;
                cntr[ri] = cc / std::max(1, N);
                ri++;
            }
        }
        int lid = (oi < 6) ? oi : (oi + 12);
        std::printf("    L%02d (%s): Miss=%.2f Top8=%5.1f%% | P@R60/70/80/90: %4.1f(%.1f) %4.1f(%.1f) %4.1f(%.1f) %4.1f(%.1f)\n",
                    lid, (oi < 8 ? "NV" : "MX"), miss_cnt / std::max(1, N), 100.0 * top8_hit / (double) (8 * std::max(1, N)),
                    100.0 * pr[0], cntr[0], 100.0 * pr[1], cntr[1], 100.0 * pr[2], cntr[2], 100.0 * pr[3], cntr[3]);
    }
}

struct TrunkHeadsArch {
    int D_in, T, L_h, depth, NL_t;
    bool use_gate_bias;
    size_t int8_bytes() const {
        return (size_t) T * D_in + (size_t) depth * 2 * T * T + (size_t) NL_t * (L_h * T + NE * L_h + NE * T);
    }
};

struct TrainHParams {
    float w_distill = 1.0f, w_top8 = 0.7f, w_rank = 0.6f;
    float rank_margin = 0.3f, hard_cut = -2.5f, pos_boost = 1.0f;
    float lr = 1.0e-3f, wd = 3e-2f, drop_p = 0.25f;
    int epochs = 80, batch_size = 512;
    bool best_ckpt = true;
    float in_drop = 0.0f;
};

struct AdamBuf {
    float *d = nullptr, *g = nullptr, *m = nullptr, *v = nullptr;
    int n = 0;
    void alloc(int n_, float init_std, std::mt19937 & rng, float const_val = 0.0f) {
        n = n_;
        CK(cudaMalloc(&d, (size_t) n * 4));
        CK(cudaMalloc(&g, (size_t) n * 4));
        CK(cudaMalloc(&m, (size_t) n * 4));
        CK(cudaMalloc(&v, (size_t) n * 4));
        CK(cudaMemset(m, 0, (size_t) n * 4));
        CK(cudaMemset(v, 0, (size_t) n * 4));
        if (init_std > 0.0f) {
            std::normal_distribution<float> nd(0.0f, init_std);
            std::vector<float> h(n);
            for (float & x : h) x = nd(rng);
            CK(cudaMemcpy(d, h.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        } else if (const_val != 0.0f) {
            std::vector<float> h(n, const_val);
            CK(cudaMemcpy(d, h.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
        } else {
            CK(cudaMemset(d, 0, (size_t) n * 4));
        }
    }
    void save_h(std::vector<float> & dst) const {
        dst.resize(n);
        CK(cudaMemcpy(dst.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost));
    }
    void load_h(const std::vector<float> & src) const {
        CK(cudaMemcpy(d, src.data(), (size_t) n * 4, cudaMemcpyHostToDevice));
    }
    void step(float lr, float wd, float b1, float b2, float bc1, float bc2) {
        k_adamw<<<(n + 255) / 256, 256>>>(d, g, m, v, n, lr, wd, b1, b2, bc1, bc2);
    }
    void free_all() { if (d) cudaFree(d); if (g) cudaFree(g); if (m) cudaFree(m); if (v) cudaFree(v); }
};

struct TrainStats {
    FullMetrics val_fp32, val_i8, seal_i8;
    std::vector<float> val_probs_i8, seal_probs_i8;
    int best_epoch = 0;
};

static TrainStats train_trunk_heads(cublasHandle_t cublas, const TrunkHeadsArch & arch,
                                    const __half * d_Xtr, const __half * d_SCtr, const uint8_t * d_Ftr, int N_tr,
                                    const __half * d_Xva, const __half * d_SCva, const uint8_t * d_Fva, int N_va,
                                    const std::vector<OracleStep> & steps_va, const std::vector<int> & y_va,
                                    const __half * d_Xse, const __half * d_SCse, const uint8_t * d_Fse, int N_se,
                                    const std::vector<OracleStep> & steps_se, const std::vector<int> & y_se,
                                    const float * d_gate_bias, int oi_begin, int oi_end,
                                    const TrainHParams & hp, const char * tag,
                                    const std::string & export_i8_path = "") {
    const int D = arch.D_in, T = arch.T, Lh = arch.L_h, depth = arch.depth, NLt = arch.NL_t, M = NLt * NE;
    const float w_distill = hp.w_distill, w_top8 = hp.w_top8, w_rank = hp.w_rank;
    const float rank_margin = hp.rank_margin, hard_cut = hp.hard_cut, pos_boost = hp.pos_boost;
    const float lr = hp.lr, wd = hp.wd, drop_p = hp.drop_p;
    const int epochs = hp.epochs, BS = hp.batch_size;
    std::mt19937 rng(42);
    AdamBuf W_in, b_in, gamma, beta, bh2_all;
    std::vector<AdamBuf> Wr1(depth), br1(depth), Wr2(depth), br2(depth);
    std::vector<AdamBuf> Wh1(NLt), bh1(NLt), Wh2(NLt), Wskip(NLt);
    W_in.alloc(T * D, sqrtf(2.0f / (float) D), rng);
    b_in.alloc(T, 0.0f, rng);
    for (int d = 0; d < depth; ++d) {
        Wr1[d].alloc(T * T, sqrtf(2.0f / (float) T), rng);
        br1[d].alloc(T, 0.0f, rng);
        Wr2[d].alloc(T * T, sqrtf(0.25f / (float) T), rng);
        br2[d].alloc(T, 0.0f, rng);
    }
    gamma.alloc(NLt * T, 0.0f, rng, 1.0f);
    beta.alloc(NLt * T, 0.0f, rng, 0.0f);
    for (int l = 0; l < NLt; ++l) {
        Wh1[l].alloc(Lh * T, sqrtf(2.0f / (float) T), rng);
        bh1[l].alloc(Lh, 0.0f, rng);
        Wh2[l].alloc(NE * Lh, sqrtf(0.5f / (float) Lh), rng);
        Wskip[l].alloc(NE * T, sqrtf(0.25f / (float) T), rng);
    }
    bh2_all.alloc(M, 0.0f, rng);

    const int INF_CHUNK = 1024;
    int B_cap = std::max(BS, INF_CHUNK);
    int * d_idx = nullptr;
    float *d_Xb, *d_Yb, *d_SCb, *d_RESb, *d_Z, *d_Z_lbn, *d_dZ, *d_dZ_lbn, *d_loss;
    float *d_T0, *d_Tp0, *d_dT, *d_dT_tmp, *d_Tn, *d_invn, *d_Mod, *d_dMod, *d_Hh, *d_Hhp, *d_dHh;
    std::vector<float *> d_Rm(depth), d_Rpre(depth), d_Rn(depth), d_Rinv(depth), d_Rres(depth);
    CK(cudaMalloc(&d_idx, B_cap * 4));
    CK(cudaMalloc(&d_Xb, (size_t) B_cap * D * 4));
    CK(cudaMalloc(&d_Yb, (size_t) B_cap * M * 4));
    CK(cudaMalloc(&d_SCb, (size_t) B_cap * M * 4));
    CK(cudaMalloc(&d_RESb, (size_t) B_cap * M * 4));
    CK(cudaMalloc(&d_Z, (size_t) B_cap * M * 4));
    CK(cudaMalloc(&d_Z_lbn, (size_t) B_cap * M * 4));
    CK(cudaMalloc(&d_dZ, (size_t) B_cap * M * 4));
    CK(cudaMalloc(&d_dZ_lbn, (size_t) B_cap * M * 4));
    CK(cudaMalloc(&d_loss, 4));
    CK(cudaMalloc(&d_T0, (size_t) B_cap * T * 4));
    CK(cudaMalloc(&d_Tp0, (size_t) B_cap * T * 4));
    CK(cudaMalloc(&d_dT, (size_t) B_cap * T * 4));
    CK(cudaMalloc(&d_dT_tmp, (size_t) B_cap * T * 4));
    CK(cudaMalloc(&d_Tn, (size_t) B_cap * T * 4));
    CK(cudaMalloc(&d_invn, B_cap * 4));
    CK(cudaMalloc(&d_Mod, (size_t) NLt * B_cap * T * 4));
    CK(cudaMalloc(&d_dMod, (size_t) NLt * B_cap * T * 4));
    // Keep per-layer hidden states [NLt, B_cap, Lh] to avoid recompute in backward!
    CK(cudaMalloc(&d_Hh, (size_t) NLt * B_cap * Lh * 4));
    CK(cudaMalloc(&d_Hhp, (size_t) NLt * B_cap * Lh * 4));
    CK(cudaMalloc(&d_dHh, (size_t) B_cap * Lh * 4));
    for (int d = 0; d < depth; ++d) {
        CK(cudaMalloc(&d_Rm[d], (size_t) B_cap * T * 4));
        CK(cudaMalloc(&d_Rpre[d], (size_t) B_cap * T * 4));
        CK(cudaMalloc(&d_Rn[d], (size_t) B_cap * T * 4));
        CK(cudaMalloc(&d_Rinv[d], B_cap * 4));
        CK(cudaMalloc(&d_Rres[d], (size_t) B_cap * T * 4));
    }

    float one = 1.0f, zero = 0.0f;
    auto fwd_layers = [&](int B, bool train_mode, uint64_t seed, bool quant_act) {
        if (quant_act) k_quant_act_sim<<<B, 256>>>(d_Xb, B, D);
        CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, T, B, D, &one, W_in.d, D, d_Xb, D, &zero, d_T0, T));
        k_add_bias_silu_drop<<<((size_t) B * T + 255) / 256, 256>>>(d_T0, d_Tp0, b_in.d, B, T, train_mode ? (1.0f - drop_p) : 1.0f, seed);
        for (int d = 0; d < depth; ++d) {
            CK(cudaMemcpy(d_Rres[d], d_T0, (size_t) B * T * 4, cudaMemcpyDeviceToDevice));
            k_rmsnorm_fwd<<<B, 256>>>(d_Rres[d], d_Rn[d], d_Rinv[d], B, T);
            if (quant_act) k_quant_act_sim<<<B, 256>>>(d_Rn[d], B, T);
            CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, T, B, T, &one, Wr1[d].d, T, d_Rn[d], T, &zero, d_Rm[d], T));
            k_add_bias_silu_drop<<<((size_t) B * T + 255) / 256, 256>>>(d_Rm[d], d_Rpre[d], br1[d].d, B, T, train_mode ? (1.0f - drop_p) : 1.0f, seed + 131 + d);
            if (quant_act) k_quant_act_sim<<<B, 256>>>(d_Rm[d], B, T);
            CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, T, B, T, &one, Wr2[d].d, T, d_Rm[d], T, &zero, d_T0, T));
            k_add_bias_res<<<((size_t) B * T + 255) / 256, 256>>>(d_T0, br2[d].d, d_Rres[d], 1.0f, B, T);
        }
        k_rmsnorm_fwd<<<B, 256>>>(d_T0, d_Tn, d_invn, B, T);
        k_layer_mod_fwd_lbt<<<((size_t) NLt * B * T + 255) / 256, 256>>>(d_Tn, gamma.d, beta.d, d_Mod, B, NLt, T);
        if (quant_act) k_quant_act_sim<<<NLt * B, 256>>>(d_Mod, NLt * B, T);
        for (int l = 0; l < NLt; ++l) {
            const float * x_l = d_Mod + (size_t) l * B * T;
            float * h_l = d_Hh + (size_t) l * B * Lh;
            float * hp_l = d_Hhp + (size_t) l * B * Lh;
            float * z_l = d_Z_lbn + (size_t) l * B * NE;
            CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, Lh, B, T, &one, Wh1[l].d, T, x_l, T, &zero, h_l, Lh));
            k_add_bias_silu_drop<<<((size_t) B * Lh + 255) / 256, 256>>>(h_l, hp_l, bh1[l].d, B, Lh, train_mode ? (1.0f - drop_p * 0.5f) : 1.0f, seed + 503 + l);
            if (quant_act) k_quant_act_sim<<<B, 256>>>(h_l, B, Lh);
            CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, NE, B, Lh, &one, Wh2[l].d, Lh, h_l, Lh, &zero, z_l, NE));
            CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, NE, B, T, &one, Wskip[l].d, T, x_l, T, &one, z_l, NE));
        }
        k_z_lbn_to_bln<<<((size_t) B * M + 255) / 256, 256>>>(d_Z_lbn, d_Z, B, NLt);
        k_add_bias_only<<<((size_t) B * M + 255) / 256, 256>>>(d_Z, bh2_all.d, B, M);
        if (arch.use_gate_bias && d_gate_bias) {
            k_add_bias_only<<<((size_t) B * M + 255) / 256, 256>>>(d_Z, d_gate_bias, B, M);
        }
    };

    auto eval_split = [&](const __half * X_s, const __half * SC_s, const uint8_t * F_s, int N_s,
                          bool quant_act, float * loss_avg_out) {
        std::vector<float> probs((size_t) N_s * M);
        double loss_sum = 0.0;
        for (int off = 0; off < N_s; off += INF_CHUNK) {
            int B = std::min(INF_CHUNK, N_s - off);
            std::vector<int> h_idx(B);
            std::iota(h_idx.begin(), h_idx.end(), off);
            CK(cudaMemcpy(d_idx, h_idx.data(), B * 4, cudaMemcpyHostToDevice));
            k_unpack_batch<<<((size_t) B * std::max(D, M) + 255) / 256, 256>>>(X_s, SC_s, F_s, d_idx, d_Xb, d_Yb, d_SCb, d_RESb, B, D, M, 1.0f, 0ULL);
            fwd_layers(B, false, 0ULL, quant_act);
            CK(cudaMemset(d_loss, 0, 4));
            k_hybrid_loss_grad<<<B * NLt, 128>>>(d_Z, d_Yb, d_SCb, d_RESb, d_dZ, d_loss, B, NLt, oi_begin,
                                                 w_distill, w_top8, w_rank, rank_margin, hard_cut, pos_boost);
            float hl = 0.0f;
            CK(cudaMemcpy(&hl, d_loss, 4, cudaMemcpyDeviceToHost));
            loss_sum += hl * B;
            k_sigmoid<<<((size_t) B * M + 255) / 256, 256>>>(d_Z, d_dZ, (size_t) B * M);
            CK(cudaMemcpy(probs.data() + (size_t) off * M, d_dZ, (size_t) B * M * 4, cudaMemcpyDeviceToHost));
        }
        if (loss_avg_out) *loss_avg_out = (float) (loss_sum / std::max(1, N_s));
        return probs;
    };

    struct BestSnap {
        std::vector<float> W_in, b_in, gamma, beta, bh2_all;
        std::vector<std::vector<float>> Wr1, br1, Wr2, br2;
        std::vector<std::vector<float>> Wh1, bh1, Wh2, Wskip;
        double score = -1e9;
        int ep = 0;
    } snap;
    snap.Wr1.resize(depth); snap.br1.resize(depth); snap.Wr2.resize(depth); snap.br2.resize(depth);
    snap.Wh1.resize(NLt); snap.bh1.resize(NLt); snap.Wh2.resize(NLt); snap.Wskip.resize(NLt);
    auto save_snap = [&](int ep, double sc) {
        snap.ep = ep; snap.score = sc;
        W_in.save_h(snap.W_in); b_in.save_h(snap.b_in); gamma.save_h(snap.gamma); beta.save_h(snap.beta); bh2_all.save_h(snap.bh2_all);
        for (int d = 0; d < depth; ++d) { Wr1[d].save_h(snap.Wr1[d]); br1[d].save_h(snap.br1[d]); Wr2[d].save_h(snap.Wr2[d]); br2[d].save_h(snap.br2[d]); }
        for (int l = 0; l < NLt; ++l) { Wh1[l].save_h(snap.Wh1[l]); bh1[l].save_h(snap.bh1[l]); Wh2[l].save_h(snap.Wh2[l]); Wskip[l].save_h(snap.Wskip[l]); }
    };
    auto load_snap = [&]() {
        W_in.load_h(snap.W_in); b_in.load_h(snap.b_in); gamma.load_h(snap.gamma); beta.load_h(snap.beta); bh2_all.load_h(snap.bh2_all);
        for (int d = 0; d < depth; ++d) { Wr1[d].load_h(snap.Wr1[d]); br1[d].load_h(snap.br1[d]); Wr2[d].load_h(snap.Wr2[d]); br2[d].load_h(snap.br2[d]); }
        for (int l = 0; l < NLt; ++l) { Wh1[l].load_h(snap.Wh1[l]); bh1[l].load_h(snap.bh1[l]); Wh2[l].load_h(snap.Wh2[l]); Wskip[l].load_h(snap.Wskip[l]); }
    };

    std::vector<int> perm(N_tr);
    std::iota(perm.begin(), perm.end(), 0);
    int step = 0, tot_steps = epochs * ((N_tr + BS - 1) / BS);
    std::printf("\n=== Training %s (N_tr=%d, N_va=%d, %.2f MiB INT8, ep=%d, BS=%d, dist=%.2f/top8=%.2f/rk=%.2f/m=%.1f) ===\n",
                tag, N_tr, N_va, arch.int8_bytes() / (1024.0 * 1024.0), epochs, BS, w_distill, w_top8, w_rank, rank_margin);

    for (int ep = 1; ep <= epochs; ++ep) {
        std::shuffle(perm.begin(), perm.end(), rng);
        double tr_loss_acc = 0.0;
        for (int start = 0; start < N_tr; start += BS) {
            int B = std::min(BS, N_tr - start);
            step++;
            float cur_lr = lr * 0.5f * (1.0f + cosf(3.14159265f * (float) step / (float) std::max(1, tot_steps)));
            CK(cudaMemcpy(d_idx, perm.data() + start, B * 4, cudaMemcpyHostToDevice));
            k_unpack_batch<<<((size_t) B * std::max(D, M) + 255) / 256, 256>>>(d_Xtr, d_SCtr, d_Ftr, d_idx, d_Xb, d_Yb, d_SCb, d_RESb, B, D, M,
                                                                               1.0f - hp.in_drop, (uint64_t) step * 7919ULL);
            fwd_layers(B, true, (uint64_t) step * 999983ULL, false);
            CK(cudaMemset(d_loss, 0, 4));
            k_hybrid_loss_grad<<<B * NLt, 128>>>(d_Z, d_Yb, d_SCb, d_RESb, d_dZ, d_loss, B, NLt, oi_begin,
                                                 w_distill, w_top8, w_rank, rank_margin, hard_cut, pos_boost);
            float bl = 0.0f;
            CK(cudaMemcpy(&bl, d_loss, 4, cudaMemcpyDeviceToHost));
            tr_loss_acc += bl * B;

            // Backward pass
            k_bias_grad<<<(M + 255) / 256, 256>>>(d_dZ, bh2_all.g, B, M);
            k_dz_bln_to_lbn<<<((size_t) NLt * B * NE + 255) / 256, 256>>>(d_dZ, d_dZ_lbn, B, NLt);
            for (int l = 0; l < NLt; ++l) {
                const float * x_l = d_Mod + (size_t) l * B * T;
                const float * h_l = d_Hh + (size_t) l * B * Lh;
                const float * hp_l = d_Hhp + (size_t) l * B * Lh;
                const float * dz_l = d_dZ_lbn + (size_t) l * B * NE;
                float * dx_l = d_dMod + (size_t) l * B * T;

                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, Lh, NE, B, &one, h_l, Lh, dz_l, NE, &zero, Wh2[l].g, Lh));
                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, T, NE, B, &one, x_l, T, dz_l, NE, &zero, Wskip[l].g, T));
                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, T, B, NE, &one, Wskip[l].d, T, dz_l, NE, &zero, dx_l, T));
                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, Lh, B, NE, &one, Wh2[l].d, Lh, dz_l, NE, &zero, d_dHh, Lh));
                k_silu_bwd<<<((size_t) B * Lh + 255) / 256, 256>>>(d_dHh, hp_l, h_l, B, Lh, 1.0f - drop_p * 0.5f);
                k_bias_grad<<<(Lh + 255) / 256, 256>>>(d_dHh, bh1[l].g, B, Lh);
                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, T, Lh, B, &one, x_l, T, d_dHh, Lh, &zero, Wh1[l].g, T));
                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, T, B, Lh, &one, Wh1[l].d, T, d_dHh, Lh, &one, dx_l, T));
            }
            // Trunk backward: d_dMod -> d_dT (norm out) -> d_dT_tmp (pre-norm)
            k_layer_mod_bwd_lbt<<<(std::max(B * T, NLt * T) + 255) / 256, 256>>>(d_dMod, d_Tn, gamma.d, d_dT, gamma.g, beta.g, B, NLt, T);
            k_rmsnorm_bwd<<<B, 256>>>(d_dT, d_Tn, d_invn, d_dT_tmp, B, T);
            CK(cudaMemcpy(d_dT, d_dT_tmp, (size_t) B * T * 4, cudaMemcpyDeviceToDevice));

            for (int d = depth - 1; d >= 0; --d) {
                k_bias_grad<<<(T + 255) / 256, 256>>>(d_dT, br2[d].g, B, T);
                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, T, T, B, &one, d_Rm[d], T, d_dT, T, &zero, Wr2[d].g, T));
                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, T, B, T, &one, Wr2[d].d, T, d_dT, T, &zero, d_dT_tmp, T));
                k_silu_bwd<<<((size_t) B * T + 255) / 256, 256>>>(d_dT_tmp, d_Rpre[d], d_Rm[d], B, T, 1.0f - drop_p);
                k_bias_grad<<<(T + 255) / 256, 256>>>(d_dT_tmp, br1[d].g, B, T);
                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, T, T, B, &one, d_Rn[d], T, d_dT_tmp, T, &zero, Wr1[d].g, T));
                // d_Rn grad -> d_T0 skip + res branch
                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, T, B, T, &one, Wr1[d].d, T, d_dT_tmp, T, &zero, d_Rm[d], T)); // reuse d_Rm as scratch
                k_rmsnorm_bwd<<<B, 256>>>(d_Rm[d], d_Rn[d], d_Rinv[d], d_dT_tmp, B, T);
                k_add_vec<<<((size_t) B * T + 255) / 256, 256>>>(d_dT, d_dT_tmp, (size_t) B * T);
            }
            // Reuse d_Rres[0] (the saved d_T0 before ResBlocks) for k_silu_bwd.
            const float * h0_act = (depth > 0) ? d_Rres[0] : d_T0;
            k_silu_bwd<<<((size_t) B * T + 255) / 256, 256>>>(d_dT, d_Tp0, h0_act, B, T, 1.0f - drop_p);
            k_bias_grad<<<(T + 255) / 256, 256>>>(d_dT, b_in.g, B, T);
            CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, D, T, B, &one, d_Xb, D, d_dT, T, &zero, W_in.g, D));

            float b1 = 0.9f, b2 = 0.999f;
            float bc1 = 1.0f - powf(b1, (float) step), bc2 = 1.0f - powf(b2, (float) step);
            W_in.step(cur_lr, wd, b1, b2, bc1, bc2);
            b_in.step(cur_lr, 0.0f, b1, b2, bc1, bc2);
            for (int d = 0; d < depth; ++d) {
                Wr1[d].step(cur_lr, wd, b1, b2, bc1, bc2); br1[d].step(cur_lr, 0.0f, b1, b2, bc1, bc2);
                Wr2[d].step(cur_lr, wd, b1, b2, bc1, bc2); br2[d].step(cur_lr, 0.0f, b1, b2, bc1, bc2);
            }
            gamma.step(cur_lr, 0.0f, b1, b2, bc1, bc2); beta.step(cur_lr, 0.0f, b1, b2, bc1, bc2);
            bh2_all.step(cur_lr, 0.0f, b1, b2, bc1, bc2);
            for (int l = 0; l < NLt; ++l) {
                Wh1[l].step(cur_lr, wd, b1, b2, bc1, bc2); bh1[l].step(cur_lr, 0.0f, b1, b2, bc1, bc2);
                Wh2[l].step(cur_lr, wd, b1, b2, bc1, bc2); Wskip[l].step(cur_lr, wd, b1, b2, bc1, bc2);
            }
        }

        int val_stride = (epochs <= 45) ? 2 : 4;
        if (ep == 1 || (ep % val_stride == 0 && ep <= 45) || ep % 8 == 0 || ep == epochs) {
            float va_loss = 0.0f;
            auto vp = eval_split(d_Xva, d_SCva, d_Fva, N_va, false, &va_loss);
            auto fm = compute_full_metrics(steps_va, y_va, vp.data(), oi_begin, oi_end);
            double sc = fm.bprec_at_r[1] + 1.2 * fm.bprec_at_r[2] + 0.5 * fm.bprec_at_r[3] - 0.02 * va_loss;
            bool best_hit = (sc > snap.score);
            if (hp.best_ckpt && best_hit) save_snap(ep, sc);
            std::printf("  [ep %3d/%3d] tr_loss=%.4f va_loss=%.4f | Top8 %5.2f%% | MR@1/2 %5.1f/%5.1f%% | BP@R60/70/80/90: %4.1f / %4.1f / %4.1f / %4.1f%%%s\n",
                        ep, epochs, tr_loss_acc / std::max(1, N_tr), va_loss, 100.0 * fm.top8_rec,
                        100.0 * fm.mr_k[0], 100.0 * fm.mr_k[1],
                        100.0 * fm.bprec_at_r[0], 100.0 * fm.bprec_at_r[1],
                        100.0 * fm.bprec_at_r[2], 100.0 * fm.bprec_at_r[3],
                        (hp.best_ckpt && best_hit) ? " *" : "");
        }
    }

    TrainStats ts;
    if (hp.best_ckpt && snap.ep > 0) {
        load_snap();
        ts.best_epoch = snap.ep;
        std::printf("  [Restored best val ckpt from ep %d]\n", snap.ep);
    } else {
        ts.best_epoch = epochs;
    }
    float vl = 0.0f;
    auto vp_fp32 = eval_split(d_Xva, d_SCva, d_Fva, N_va, false, &vl);
    ts.val_fp32 = compute_full_metrics(steps_va, y_va, vp_fp32.data(), oi_begin, oi_end);

    // Quantize ALL weight matrices to INT8 per row & evaluate exact Q8 on Val and Sealed Test!
    quantize_weight_rows_inplace(W_in.d, T, D);
    for (int d = 0; d < depth; ++d) {
        quantize_weight_rows_inplace(Wr1[d].d, T, T);
        quantize_weight_rows_inplace(Wr2[d].d, T, T);
    }
    for (int l = 0; l < NLt; ++l) {
        quantize_weight_rows_inplace(Wh1[l].d, Lh, T);
        quantize_weight_rows_inplace(Wh2[l].d, NE, Lh);
        quantize_weight_rows_inplace(Wskip[l].d, NE, T);
    }
    ts.val_probs_i8 = eval_split(d_Xva, d_SCva, d_Fva, N_va, true, &vl);
    ts.val_i8 = compute_full_metrics(steps_va, y_va, ts.val_probs_i8.data(), oi_begin, oi_end);
    if (d_Xse && N_se > 0) {
        ts.seal_probs_i8 = eval_split(d_Xse, d_SCse, d_Fse, N_se, true, &vl);
        ts.seal_i8 = compute_full_metrics(steps_se, y_se, ts.seal_probs_i8.data(), oi_begin, oi_end);
    }
    if (!export_i8_path.empty()) {
        std::ofstream ef(export_i8_path, std::ios::binary);
        struct Hdr { uint32_t magic, ver, d_in, t_dim, lh, depth, nl, use_gb; } hdr = {
            0x324f3249u, 1u, (uint32_t) D, (uint32_t) T, (uint32_t) Lh, (uint32_t) depth, (uint32_t) NLt, arch.use_gate_bias ? 1u : 0u
        };
        ef.write((const char *) &hdr, sizeof(hdr));
        auto dump_f = [&](const AdamBuf & ab) {
            std::vector<float> v(ab.n);
            CK(cudaMemcpy(v.data(), ab.d, (size_t) ab.n * 4, cudaMemcpyDeviceToHost));
            ef.write((const char *) v.data(), (size_t) ab.n * 4);
        };
        auto dump_q8 = [&](const AdamBuf & ab, int rows, int cols) {
            std::vector<int8_t> q; std::vector<float> sc;
            quantize_weight_rows_inplace(ab.d, rows, cols, &q, &sc);
            ef.write((const char *) q.data(), q.size());
            ef.write((const char *) sc.data(), sc.size() * 4);
        };
        dump_q8(W_in, T, D); dump_f(b_in);
        for (int d = 0; d < depth; ++d) {
            dump_q8(Wr1[d], T, T); dump_f(br1[d]);
            dump_q8(Wr2[d], T, T); dump_f(br2[d]);
        }
        dump_f(gamma); dump_f(beta); dump_f(bh2_all);
        for (int l = 0; l < NLt; ++l) {
            dump_q8(Wh1[l], Lh, T); dump_f(bh1[l]);
            dump_q8(Wh2[l], NE, Lh); dump_q8(Wskip[l], NE, T);
        }
    }

    W_in.free_all(); b_in.free_all(); gamma.free_all(); beta.free_all(); bh2_all.free_all();
    for (int d = 0; d < depth; ++d) { Wr1[d].free_all(); br1[d].free_all(); Wr2[d].free_all(); br2[d].free_all(); }
    for (int l = 0; l < NLt; ++l) { Wh1[l].free_all(); bh1[l].free_all(); Wh2[l].free_all(); Wskip[l].free_all(); }
    CK(cudaFree(d_idx)); CK(cudaFree(d_Xb)); CK(cudaFree(d_Yb)); CK(cudaFree(d_SCb)); CK(cudaFree(d_RESb));
    CK(cudaFree(d_Z)); CK(cudaFree(d_Z_lbn)); CK(cudaFree(d_dZ)); CK(cudaFree(d_dZ_lbn)); CK(cudaFree(d_loss));
    CK(cudaFree(d_T0)); CK(cudaFree(d_Tp0)); CK(cudaFree(d_dT)); CK(cudaFree(d_dT_tmp)); CK(cudaFree(d_Tn));
    CK(cudaFree(d_invn)); CK(cudaFree(d_Mod)); CK(cudaFree(d_dMod)); CK(cudaFree(d_Hh)); CK(cudaFree(d_Hhp)); CK(cudaFree(d_dHh));
    for (int d = 0; d < depth; ++d) { cudaFree(d_Rm[d]); cudaFree(d_Rpre[d]); cudaFree(d_Rn[d]); cudaFree(d_Rinv[d]); cudaFree(d_Rres[d]); }
    return ts;
}

static std::vector<OracleStep> load_traj(const std::string & path, int req_offset = 0) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    size_t sz = (size_t) f.tellg();
    if (sz % sizeof(OracleStep) != 0) { std::fprintf(stderr, "Bad size %zu for %s\n", sz, path.c_str()); std::exit(1); }
    std::vector<OracleStep> v(sz / sizeof(OracleStep));
    f.seekg(0);
    f.read((char *) v.data(), sz);
    if (req_offset != 0) for (auto & s : v) s.req_id += req_offset;
    return v;
}

static void build_pairs(const std::vector<OracleStep> & steps, bool same_token,
                        std::vector<int> & x_idx, std::vector<int> & y_idx) {
    x_idx.clear(); y_idx.clear();
    for (int i = 0; i < (int) steps.size(); ++i) {
        if (same_token) { x_idx.push_back(i); y_idx.push_back(i); }
        else if (i + 1 < (int) steps.size() && steps[i + 1].req_id == steps[i].req_id && steps[i].pos + 1 == steps[i + 1].pos) {
            x_idx.push_back(i); y_idx.push_back(i + 1);
        }
    }
}

// Build compact GPU FP16 features X [N, D_in], SC [N, M], flags [N, M]
// tap_list specifies which h[t] slices to include (RMSNormed per tap); also includes short temporal routing EMA (fast + slow)!
static bool load_embed_table(const std::string & st_path, std::vector<uint16_t> & emb_bf16, std::vector<float> & norm_f32) {
    std::ifstream f(st_path, std::ios::binary);
    if (!f) return false;
    uint64_t hlen = 0;
    f.read((char *) &hlen, 8);
    std::string hdr(hlen, '\0');
    f.read(&hdr[0], hlen);
    uint64_t data_off = 8 + hlen;
    auto find_off = [&](const char * key, uint64_t & o0, uint64_t & o1) {
        size_t p = hdr.find(key);
        if (p == std::string::npos) return false;
        size_t b = hdr.find('[', hdr.find("data_offsets", p));
        size_t c = hdr.find(',', b);
        size_t e = hdr.find(']', c);
        o0 = std::stoull(hdr.substr(b + 1, c - b - 1));
        o1 = std::stoull(hdr.substr(c + 1, e - c - 1));
        return true;
    };
    uint64_t e0, e1, n0, n1;
    if (!find_off("\"model.llm.embed.weight\"", e0, e1) || !find_off("\"model.llm.embed_norm.weight\"", n0, n1)) return false;
    emb_bf16.resize((e1 - e0) / 2);
    f.seekg(data_off + e0);
    f.read((char *) emb_bf16.data(), e1 - e0);
    std::vector<uint16_t> nbf((n1 - n0) / 2);
    f.seekg(data_off + n0);
    f.read((char *) nbf.data(), n1 - n0);
    norm_f32.resize(nbf.size());
    for (size_t i = 0; i < nbf.size(); ++i) {
        uint32_t u = (uint32_t) nbf[i] << 16;
        float v; std::memcpy(&v, &u, 4);
        norm_f32[i] = v;
    }
    return true;
}

static void prepare_gpu_dataset(const std::vector<OracleStep> & steps, const std::vector<int> & x_idx, const std::vector<int> & y_idx,
                                const std::vector<int> & taps, bool include_cur_pre, int hist_mode,
                                int oi_begin, int oi_end,
                                __half * & d_X, __half * & d_SC, uint8_t * & d_F, int & D_in_out,
                                const std::vector<uint16_t> * emb_bf16 = nullptr, const std::vector<float> * emb_norm = nullptr) {
    // hist_mode: 0=last_only, 1=last+ema_fast(0.7), 2=last+ema_fast(0.7)+ema_slow(0.9)
    int N = (int) x_idx.size(), NL_t = oi_end - oi_begin, M = NL_t * NE;
    int has_emb = (emb_bf16 && !emb_bf16->empty()) ? 1 : 0;
    int n_hist_blocks = 1 + hist_mode + (include_cur_pre ? 1 : 0);
    int D_in = ((int) taps.size() + has_emb) * H + n_hist_blocks * (6 * NE);
    D_in_out = D_in;

    CK(cudaMalloc(&d_X, (size_t) N * D_in * sizeof(__half)));
    CK(cudaMalloc(&d_SC, (size_t) N * M * sizeof(__half)));
    CK(cudaMalloc(&d_F, (size_t) N * M));

    const int CHUNK = 4096;
    uint16_t * d_raw = nullptr;
    CK(cudaMalloc(&d_raw, (size_t) CHUNK * H * sizeof(uint16_t)));
    std::vector<uint16_t> h_raw((size_t) CHUNK * H);
    for (int ti = 0; ti < (int) taps.size(); ++ti) {
        int tap = taps[ti];
        for (int off = 0; off < N; off += CHUNK) {
            int B = std::min(CHUNK, N - off);
            for (int b = 0; b < B; ++b) {
                std::memcpy(h_raw.data() + (size_t) b * H, steps[x_idx[off + b]].h[tap], (size_t) H * 2);
            }
            CK(cudaMemcpy(d_raw, h_raw.data(), (size_t) B * H * 2, cudaMemcpyHostToDevice));
            k_rmsnorm_rows_to_fp16<<<B, 256>>>(d_raw, d_X + (size_t) off * D_in, B, H, D_in, ti * H);
        }
    }
    if (has_emb) {
        std::vector<__half> h_emb((size_t) N * H);
        int vocab_n = (int) (emb_bf16->size() / H);
        for (int n = 0; n < N; ++n) {
            int tok = std::max(0, std::min(vocab_n - 1, steps[y_idx[n]].tok_in));
            const uint16_t * row = emb_bf16->data() + (size_t) tok * H;
            double ssq = 0.0;
            float tmp[H];
            for (int i = 0; i < H; ++i) {
                uint32_t u = (uint32_t) row[i] << 16;
                float v; std::memcpy(&v, &u, 4);
                tmp[i] = v;
                ssq += (double) v * v;
            }
            float inv = 1.0f / sqrtf((float) (ssq / H) + 1e-6f);
            for (int i = 0; i < H; ++i) {
                float nv = tmp[i] * inv * (*emb_norm)[i];
                h_emb[(size_t) n * H + i] = __float2half(nv);
            }
        }
        CK(cudaMemcpy2D(d_X + (size_t) taps.size() * H, (size_t) D_in * 2,
                        h_emb.data(), (size_t) H * 2, (size_t) H * 2, N, cudaMemcpyHostToDevice));
    }
    CK(cudaFree(d_raw));

    // Build history blocks + soft router probabilities + flags on host in chunks and upload cleanly
    std::vector<__half> h_hist_blk((size_t) N * (n_hist_blocks * 6 * NE));
    std::vector<__half> h_sc((size_t) N * M);
    std::vector<uint8_t> h_fl((size_t) N * M);

    // Causal EMA per req_id across steps
    std::vector<float> ema_prev(6 * NE, 0.0f);
    std::vector<float> slow_prev(6 * NE, 0.0f);
    std::vector<float> last_prev(6 * NE, 0.0f);
    int last_req = -999;

    // For fast causal lookup, walk steps sequentially cleanly -> map step_idx to causal hist snapshot
    // Note: if same_token (Coda), step i reads hist up to i-1; if cross-token (Prelude), step i reads hist up to i!
    bool same_tok = (N > 0 && x_idx[0] == y_idx[0]);
    std::vector<int> step_to_n(steps.size(), -1);
    for (int n = 0; n < N; ++n) step_to_n[x_idx[n]] = n;

    int h_stride = n_hist_blocks * 6 * NE;
    for (int s_i = 0; s_i < (int) steps.size(); ++s_i) {
        const OracleStep & st = steps[s_i];
        if (st.req_id != last_req) {
            std::fill(ema_prev.begin(), ema_prev.end(), 0.0f);
            std::fill(slow_prev.begin(), slow_prev.end(), 0.0f);
            std::fill(last_prev.begin(), last_prev.end(), 0.0f);
            last_req = st.req_id;
        }
        auto write_hist_at = [&](int n_dst) {
            if (n_dst < 0) return;
            __half * dst = h_hist_blk.data() + (size_t) n_dst * h_stride;
            int col = 0;
            for (int j = 0; j < 6 * NE; ++j) dst[col++] = __float2half(last_prev[j]);
            if (hist_mode >= 1) {
                for (int j = 0; j < 6 * NE; ++j) dst[col++] = __float2half(ema_prev[j]);
            }
            if (hist_mode >= 2) {
                for (int j = 0; j < 6 * NE; ++j) dst[col++] = __float2half(slow_prev[j]);
            }
            if (include_cur_pre) {
                for (int li = 0; li < 6; ++li) {
                    uint8_t sel[NE] = {};
                    for (int k = 0; k < TOPK; ++k) sel[st.ids[li][k]] = 1;
                    for (int e = 0; e < NE; ++e) dst[col++] = __float2half(sel[e] ? 1.0f : 0.0f);
                }
            }
        };
        if (same_tok) {
            write_hist_at(step_to_n[s_i]);
        }
        // Update history with step s_i's actual target-side selections
        for (int li = 0; li < 6; ++li) {
            int oi = oi_begin + li, vis = outer_visit(oi);
            for (int e = 0; e < NE; ++e) {
                last_prev[li * NE + e] = 0.0f;
                ema_prev[li * NE + e] *= 0.70f;
                slow_prev[li * NE + e] *= 0.90f;
            }
            for (int k = 0; k < TOPK; ++k) {
                int e = st.ids[vis][k];
                last_prev[li * NE + e] = 1.0f;
                ema_prev[li * NE + e] = std::min(1.0f, ema_prev[li * NE + e] + 0.30f);
                slow_prev[li * NE + e] = std::min(1.0f, slow_prev[li * NE + e] + 0.10f);
            }
        }
        if (!same_tok) {
            write_hist_at(step_to_n[s_i]);
        }
    }

    // Upload history block into d_X[:, (taps+has_emb)*H : D_in] via cudaMemcpy2D
    CK(cudaMemcpy2D(d_X + ((size_t) taps.size() + has_emb) * H, (size_t) D_in * 2,
                    h_hist_blk.data(), (size_t) h_stride * 2,
                    (size_t) h_stride * 2, N, cudaMemcpyHostToDevice));

    // Build SC and flags from y_idx
    for (int n = 0; n < N; ++n) {
        const OracleStep & st = steps[y_idx[n]];
        for (int li = 0; li < NL_t; ++li) {
            int oi = oi_begin + li, vis = outer_visit(oi);
            uint8_t sel[NE] = {};
            for (int k = 0; k < TOPK; ++k) sel[st.ids[vis][k]] = 1;
            for (int e = 0; e < NE; ++e) {
                float rlv = __half2float(__ushort_as_half(st.rl[oi][e]));
                float scv = 1.0f / (1.0f + expf(-rlv));
                size_t idx_m = (size_t) n * M + li * NE + e;
                h_sc[idx_m] = __float2half(scv);
                h_fl[idx_m] = (sel[e] ? 1u : 0u) | (is_resident(st, oi, e) ? 2u : 0u);
            }
        }
    }
    CK(cudaMemcpy(d_SC, h_sc.data(), (size_t) N * M * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_F, h_fl.data(), (size_t) N * M, cudaMemcpyHostToDevice));
}

struct TrajFile {
    std::string path;
    int req_offset = 0;
};

static void count_traj_pairs(const std::vector<TrajFile> & files, bool same_token, size_t & n_steps_out, int & n_pairs_out) {
    n_steps_out = 0;
    size_t pairs = 0;
    const size_t CH = 4096;
    std::vector<OracleStep> buf(CH);
    for (const auto & tf : files) {
        std::ifstream f(tf.path, std::ios::binary | std::ios::ate);
        if (!f) continue;
        size_t sz = (size_t) f.tellg();
        if (sz % sizeof(OracleStep) != 0) { std::fprintf(stderr, "Bad size %zu for %s\n", sz, tf.path.c_str()); std::exit(1); }
        size_t ns = sz / sizeof(OracleStep);
        n_steps_out += ns;
        if (same_token) { pairs += ns; continue; }
        f.seekg(0);
        OracleStep prev{};
        bool has_prev = false;
        size_t rem = ns;
        while (rem > 0) {
            size_t b = std::min(CH, rem);
            f.read((char *) buf.data(), (std::streamsize) (b * sizeof(OracleStep)));
            for (size_t i = 0; i < b; ++i) {
                if (has_prev && prev.req_id == buf[i].req_id && prev.pos + 1 == buf[i].pos) pairs++;
                prev = buf[i];
                has_prev = true;
            }
            rem -= b;
        }
    }
    n_pairs_out = (int) pairs;
}

static void prepare_gpu_dataset_files(const std::vector<TrajFile> & files, bool same_tok,
                                      const std::vector<int> & taps, bool include_cur_pre, int hist_mode,
                                      int oi_begin, int oi_end,
                                      __half * & d_X, __half * & d_SC, uint8_t * & d_F, int & D_in_out, int & N_out,
                                      const std::vector<uint16_t> * emb_bf16 = nullptr, const std::vector<float> * emb_norm = nullptr) {
    size_t n_steps_tot = 0;
    int N = 0;
    count_traj_pairs(files, same_tok, n_steps_tot, N);
    N_out = N;
    int NL_t = oi_end - oi_begin, M = NL_t * NE;
    int has_emb = (emb_bf16 && !emb_bf16->empty()) ? 1 : 0;
    int n_hist_blocks = 1 + hist_mode + (include_cur_pre ? 1 : 0);
    int D_in = ((int) taps.size() + has_emb) * H + n_hist_blocks * (6 * NE);
    D_in_out = D_in;

    CK(cudaMalloc(&d_X, (size_t) N * D_in * sizeof(__half)));
    CK(cudaMalloc(&d_SC, (size_t) N * M * sizeof(__half)));
    CK(cudaMalloc(&d_F, (size_t) N * M));

    const size_t CH = 4096;
    uint16_t * d_raw = nullptr;
    CK(cudaMalloc(&d_raw, CH * H * sizeof(uint16_t)));
    std::vector<uint16_t> h_raw(CH * H);
    std::vector<__half> h_emb(has_emb ? CH * H : 1);
    int h_stride = n_hist_blocks * 6 * NE;
    std::vector<__half> h_hist_blk(CH * h_stride);
    std::vector<__half> h_sc(CH * M);
    std::vector<uint8_t> h_fl(CH * M);
    int vocab_n = has_emb ? (int) (emb_bf16->size() / H) : 0;

    std::vector<float> ema_prev(6 * NE, 0.0f), slow_prev(6 * NE, 0.0f), last_prev(6 * NE, 0.0f);
    int last_req = -999;
    size_t out_off = 0;

    std::vector<OracleStep> chunk;
    chunk.reserve(CH + 1);
    for (const auto & tf : files) {
        std::ifstream f(tf.path, std::ios::binary | std::ios::ate);
        if (!f) continue;
        size_t ns = (size_t) f.tellg() / sizeof(OracleStep);
        f.seekg(0);
        size_t pos_read = 0;
        bool has_carry = false;
        OracleStep carry{};

        while (pos_read < ns || has_carry) {
            chunk.clear();
            if (has_carry) { chunk.push_back(carry); has_carry = false; }
            size_t to_read = std::min(CH, ns - pos_read);
            size_t old_sz = chunk.size();
            chunk.resize(old_sz + to_read);
            if (to_read > 0) {
                f.read((char *) (chunk.data() + old_sz), (std::streamsize) (to_read * sizeof(OracleStep)));
                for (size_t k = old_sz; k < chunk.size(); ++k) chunk[k].req_id += tf.req_offset;
                pos_read += to_read;
            }
            bool more_in_file = (pos_read < ns);
            size_t lim = chunk.size();
            if (!same_tok && more_in_file && lim > 0) {
                carry = chunk.back();
                has_carry = true;
                lim -= 1;
            }

            size_t nb = 0;
            std::vector<size_t> emit_idx;
            emit_idx.reserve(lim);
            for (size_t i = 0; i < lim; ++i) {
                const OracleStep & sx = chunk[i];
                if (sx.req_id != last_req) {
                    std::fill(ema_prev.begin(), ema_prev.end(), 0.0f);
                    std::fill(slow_prev.begin(), slow_prev.end(), 0.0f);
                    std::fill(last_prev.begin(), last_prev.end(), 0.0f);
                    last_req = sx.req_id;
                }
                bool emit = same_tok || (i + 1 < chunk.size() && chunk[i + 1].req_id == sx.req_id && sx.pos + 1 == chunk[i + 1].pos);
                const OracleStep & sy = same_tok ? sx : (emit ? chunk[i + 1] : sx);

                auto write_hist_row = [&](size_t row) {
                    __half * dst = h_hist_blk.data() + row * h_stride;
                    int col = 0;
                    for (int j = 0; j < 6 * NE; ++j) dst[col++] = __float2half(last_prev[j]);
                    if (hist_mode >= 1) for (int j = 0; j < 6 * NE; ++j) dst[col++] = __float2half(ema_prev[j]);
                    if (hist_mode >= 2) for (int j = 0; j < 6 * NE; ++j) dst[col++] = __float2half(slow_prev[j]);
                    if (include_cur_pre) {
                        for (int li = 0; li < 6; ++li) {
                            uint8_t sel[NE] = {};
                            for (int k = 0; k < TOPK; ++k) sel[sx.ids[li][k]] = 1;
                            for (int e = 0; e < NE; ++e) dst[col++] = __float2half(sel[e] ? 1.0f : 0.0f);
                        }
                    }
                };
                if (same_tok && emit) write_hist_row(nb);

                for (int li = 0; li < 6; ++li) {
                    int oi = oi_begin + li, vis = outer_visit(oi);
                    for (int e = 0; e < NE; ++e) {
                        last_prev[li * NE + e] = 0.0f;
                        ema_prev[li * NE + e] *= 0.70f;
                        slow_prev[li * NE + e] *= 0.90f;
                    }
                    for (int k = 0; k < TOPK; ++k) {
                        int e = sx.ids[vis][k];
                        last_prev[li * NE + e] = 1.0f;
                        ema_prev[li * NE + e] = std::min(1.0f, ema_prev[li * NE + e] + 0.30f);
                        slow_prev[li * NE + e] = std::min(1.0f, slow_prev[li * NE + e] + 0.10f);
                    }
                }
                if (!same_tok && emit) write_hist_row(nb);

                if (emit) {
                    emit_idx.push_back(i);
                    if (has_emb) {
                        int tok = std::max(0, std::min(vocab_n - 1, sy.tok_in));
                        const uint16_t * row = emb_bf16->data() + (size_t) tok * H;
                        double ssq = 0.0; float tmp[H];
                        for (int k = 0; k < H; ++k) {
                            uint32_t u = (uint32_t) row[k] << 16; float v; std::memcpy(&v, &u, 4);
                            tmp[k] = v; ssq += (double) v * v;
                        }
                        float inv = 1.0f / sqrtf((float) (ssq / H) + 1e-6f);
                        for (int k = 0; k < H; ++k) h_emb[nb * H + k] = __float2half(tmp[k] * inv * (*emb_norm)[k]);
                    }
                    for (int li = 0; li < NL_t; ++li) {
                        int oi = oi_begin + li, vis = outer_visit(oi);
                        uint8_t sel[NE] = {};
                        for (int k = 0; k < TOPK; ++k) sel[sy.ids[vis][k]] = 1;
                        for (int e = 0; e < NE; ++e) {
                            float rlv = __half2float(__ushort_as_half(sy.rl[oi][e]));
                            size_t idx_m = nb * M + li * NE + e;
                            h_sc[idx_m] = __float2half(1.0f / (1.0f + expf(-rlv)));
                            h_fl[idx_m] = (sel[e] ? 1u : 0u) | (is_resident(sy, oi, e) ? 2u : 0u);
                        }
                    }
                    nb++;
                }
            }
            if (nb > 0) {
                for (int ti = 0; ti < (int) taps.size(); ++ti) {
                    int tap = taps[ti];
                    for (size_t b = 0; b < nb; ++b) {
                        std::memcpy(h_raw.data() + b * H, chunk[emit_idx[b]].h[tap], (size_t) H * 2);
                    }
                    CK(cudaMemcpy(d_raw, h_raw.data(), nb * H * 2, cudaMemcpyHostToDevice));
                    k_rmsnorm_rows_to_fp16<<<(int) nb, 256>>>(d_raw, d_X + out_off * D_in, (int) nb, H, D_in, ti * H);
                }
                if (has_emb) {
                    CK(cudaMemcpy2D(d_X + out_off * D_in + (size_t) taps.size() * H, (size_t) D_in * 2,
                                    h_emb.data(), (size_t) H * 2, (size_t) H * 2, nb, cudaMemcpyHostToDevice));
                }
                CK(cudaMemcpy2D(d_X + out_off * D_in + ((size_t) taps.size() + has_emb) * H, (size_t) D_in * 2,
                                h_hist_blk.data(), (size_t) h_stride * 2, (size_t) h_stride * 2, nb, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_SC + out_off * M, h_sc.data(), nb * M * 2, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_F + out_off * M, h_fl.data(), nb * M, cudaMemcpyHostToDevice));
                out_off += nb;
            }
        }
    }
    CK(cudaFree(d_raw));
}

static void save_bin(const std::string & p, const std::vector<float> & v) {
    std::ofstream f(p, std::ios::binary);
    f.write((const char *) v.data(), (std::streamsize) (v.size() * 4));
}

int main(int argc, char ** argv) {
    const std::string data_dir = (std::getenv("BETELGEUSE_ORACLE_DIR") ? std::string(std::getenv("BETELGEUSE_ORACLE_DIR")) : (std::getenv("HOME") ? (std::string(std::getenv("HOME")) + "/fluxaeros-data/phase2_oracle_data") : std::string("phase2_oracle_data")));
    std::string scale = "50k", mode = "scale";
    bool eval_seal = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seal") eval_seal = true;
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "12k" || a == "50k" || a == "100k" || a == "250k") scale = a;
    }

    std::vector<TrajFile> train_files = {
        {data_dir + "/train/oracle_traj.bin", 0},
        {data_dir + "/train_extra/oracle_traj.bin", 10},
    };
    if (scale == "50k" || scale == "100k" || scale == "250k") train_files.push_back({data_dir + "/train_50k/oracle_traj.bin", 24});
    if (scale == "100k" || scale == "250k") train_files.push_back({data_dir + "/train_100k/oracle_traj.bin", 174});
    if (scale == "250k") train_files.push_back({data_dir + "/train_250k/oracle_traj.bin", 400});

    size_t n_tr_steps = 0; int n_tr_coda = 0, n_tr_pre = 0;
    count_traj_pairs(train_files, true, n_tr_steps, n_tr_coda);
    count_traj_pairs(train_files, false, n_tr_steps, n_tr_pre);

    auto steps_va = load_traj(data_dir + "/eval/oracle_traj.bin", 0);
    std::vector<OracleStep> steps_se;
    if (eval_seal) steps_se = load_traj(data_dir + "/sealed_test/oracle_traj.bin", 0);
    std::printf("Scale=%s Mode=%s | Train=%zu steps (%d coda / %d pre), Val=%zu steps, SealedTest=%zu steps\n",
                scale.c_str(), mode.c_str(), n_tr_steps, n_tr_coda, n_tr_pre, steps_va.size(), steps_se.size());

    std::vector<float> h_gb(NOUTER * NE, 0.0f);
    {
        std::ifstream bf(data_dir + "/router_bias.bin", std::ios::binary);
        bf.read((char *) h_gb.data(), h_gb.size() * 4);
    }
    float * d_gb = nullptr;
    CK(cudaMalloc(&d_gb, h_gb.size() * 4));
    CK(cudaMemcpy(d_gb, h_gb.data(), h_gb.size() * 4, cudaMemcpyHostToDevice));

    cublasHandle_t cublas;
    CUBLAS_CK(cublasCreate(&cublas));

    std::vector<int> cx_va, cy_va, cx_se, cy_se;
    build_pairs(steps_va, true, cx_va, cy_va);
    build_pairs(steps_se, true, cx_se, cy_se);

    auto run_coda_exp = [&](const char * label, const std::vector<int> & taps, bool cur_pre, int hist_mode,
                            int T, int Lh, int depth, bool gb, const TrainHParams & hp,
                            const std::string & export_p = "", const std::string & val_p = "", const std::string & seal_p = "",
                            bool print_layers = false) {
        __half *d_Xtr, *d_SCtr, *d_Xva, *d_SCva, *d_Xse = nullptr, *d_SCse = nullptr;
        uint8_t *d_Ftr, *d_Fva, *d_Fse = nullptr;
        int D_in = 0, N_tr_p = 0;
        prepare_gpu_dataset_files(train_files, true, taps, cur_pre, hist_mode, 6, 12, d_Xtr, d_SCtr, d_Ftr, D_in, N_tr_p);
        prepare_gpu_dataset(steps_va, cx_va, cy_va, taps, cur_pre, hist_mode, 6, 12, d_Xva, d_SCva, d_Fva, D_in);
        if (!steps_se.empty()) {
            prepare_gpu_dataset(steps_se, cx_se, cy_se, taps, cur_pre, hist_mode, 6, 12, d_Xse, d_SCse, d_Fse, D_in);
        }
        TrunkHeadsArch arch{D_in, T, Lh, depth, 6, gb};
        auto ts = train_trunk_heads(cublas, arch, d_Xtr, d_SCtr, d_Ftr, N_tr_p,
                                    d_Xva, d_SCva, d_Fva, (int) cx_va.size(), steps_va, cy_va,
                                    d_Xse, d_SCse, d_Fse, (int) cx_se.size(), steps_se, cy_se,
                                    d_gb + 6 * NE, 6, 12, hp, label, export_p);
        print_fm((std::string(label) + " [VAL-Q8]").c_str(), ts.val_i8);
        if (print_layers) print_per_layer_fm("VAL-Q8", steps_va, cy_va, ts.val_probs_i8.data(), 6, 12);
        if (!steps_se.empty()) {
            print_fm((std::string(label) + " [SEAL-Q8]").c_str(), ts.seal_i8);
            if (print_layers) print_per_layer_fm("SEAL-Q8", steps_se, cy_se, ts.seal_probs_i8.data(), 6, 12);
        }
        if (!val_p.empty()) save_bin(data_dir + "/" + val_p, ts.val_probs_i8);
        if (!seal_p.empty()) save_bin(data_dir + "/" + seal_p, ts.seal_probs_i8);
        CK(cudaFree(d_Xtr)); CK(cudaFree(d_SCtr)); CK(cudaFree(d_Ftr));
        CK(cudaFree(d_Xva)); CK(cudaFree(d_SCva)); CK(cudaFree(d_Fva));
        if (d_Xse) { CK(cudaFree(d_Xse)); CK(cudaFree(d_SCse)); CK(cudaFree(d_Fse)); }
    };

    std::vector<int> px_va, py_va, px_se, py_se;
    build_pairs(steps_va, false, px_va, py_va);
    build_pairs(steps_se, false, px_se, py_se);

    std::vector<uint16_t> emb_bf16;
    std::vector<float> emb_norm;
    load_embed_table((std::string(std::getenv("BETELGEUSE_MODEL_DIR") ? std::getenv("BETELGEUSE_MODEL_DIR") : (std::getenv("HOME") ? (std::string(std::getenv("HOME")) + "/Models") : std::string("Models"))) + "/Inkling-2-Mini/model-00001-of-00001.safetensors"), emb_bf16, emb_norm);

    auto run_pre_exp = [&](const char * label, const std::vector<int> & taps, int hist_mode, bool use_next_emb,
                           int T, int Lh, int depth, bool gb, const TrainHParams & hp,
                           const std::string & export_p = "", const std::string & val_p = "", const std::string & seal_p = "",
                           bool print_layers = false) {
        __half *d_Xtr, *d_SCtr, *d_Xva, *d_SCva, *d_Xse = nullptr, *d_SCse = nullptr;
        uint8_t *d_Ftr, *d_Fva, *d_Fse = nullptr;
        int D_in = 0, N_tr_p = 0;
        const auto * ep = use_next_emb ? &emb_bf16 : nullptr;
        const auto * np = use_next_emb ? &emb_norm : nullptr;
        prepare_gpu_dataset_files(train_files, false, taps, false, hist_mode, 0, 6, d_Xtr, d_SCtr, d_Ftr, D_in, N_tr_p, ep, np);
        prepare_gpu_dataset(steps_va, px_va, py_va, taps, false, hist_mode, 0, 6, d_Xva, d_SCva, d_Fva, D_in, ep, np);
        if (!steps_se.empty()) {
            prepare_gpu_dataset(steps_se, px_se, py_se, taps, false, hist_mode, 0, 6, d_Xse, d_SCse, d_Fse, D_in, ep, np);
        }
        TrunkHeadsArch arch{D_in, T, Lh, depth, 6, gb};
        auto ts = train_trunk_heads(cublas, arch, d_Xtr, d_SCtr, d_Ftr, N_tr_p,
                                    d_Xva, d_SCva, d_Fva, (int) px_va.size(), steps_va, py_va,
                                    d_Xse, d_SCse, d_Fse, (int) px_se.size(), steps_se, py_se,
                                    d_gb, 0, 6, hp, label, export_p);
        print_fm((std::string(label) + " [VAL-Q8]").c_str(), ts.val_i8);
        if (print_layers) print_per_layer_fm("VAL-Q8", steps_va, py_va, ts.val_probs_i8.data(), 0, 6);
        if (!steps_se.empty()) {
            print_fm((std::string(label) + " [SEAL-Q8]").c_str(), ts.seal_i8);
            if (print_layers) print_per_layer_fm("SEAL-Q8", steps_se, py_se, ts.seal_probs_i8.data(), 0, 6);
        }
        if (!val_p.empty()) save_bin(data_dir + "/" + val_p, ts.val_probs_i8);
        if (!seal_p.empty()) save_bin(data_dir + "/" + seal_p, ts.seal_probs_i8);
        CK(cudaFree(d_Xtr)); CK(cudaFree(d_SCtr)); CK(cudaFree(d_Ftr));
        CK(cudaFree(d_Xva)); CK(cudaFree(d_SCva)); CK(cudaFree(d_Fva));
        if (d_Xse) { CK(cudaFree(d_Xse)); CK(cudaFree(d_SCse)); CK(cudaFree(d_Fse)); }
    };

    TrainHParams hp_base{1.0f, 0.7f, 0.6f, 0.3f, -2.5f, 1.0f, 1.0e-3f, 3e-2f, 0.25f, 40, 512, true, 0.0f};
    TrainHParams hp_coda_bal{0.45f, 1.00f, 1.50f, 0.90f, -3.5f, 1.25f, 9.0e-4f, 5e-2f, 0.30f, 44, 512, true, 0.10f};
    TrainHParams hp_pre_bal{0.95f, 0.75f, 0.75f, 0.40f, -3.0f, 1.05f, 9.0e-4f, 4e-2f, 0.28f, 44, 512, true, 0.08f};
    TrainHParams hp_taskonly{0.0f, 1.0f, 0.0f, 0.3f, -2.5f, 1.0f, 1.0e-3f, 3e-2f, 0.25f, 36, 512, true, 0.0f};
    if (scale != "250k") { hp_coda_bal.epochs = 36; hp_pre_bal.epochs = 36; }

    if (mode == "tune") {
        run_coda_exp("TUNE Coda {0,3} Base36",       {0, 3}, true, 1, 512, 128, 2, true, hp_base);
        run_coda_exp("TUNE Coda {0,3} Bal+InDrop10", {0, 3}, true, 1, 512, 128, 2, true, hp_coda_bal);
        run_coda_exp("TUNE Coda {0,3} T640 L160",    {0, 3}, true, 1, 640, 160, 2, true, hp_coda_bal);
        run_pre_exp("TUNE Pre {6}+Emb Base36",       {6},    1, true, 512, 128, 2, true, hp_base);
        run_pre_exp("TUNE Pre {6}+Emb Bal+InDrop8",  {6},    1, true, 512, 128, 2, true, hp_pre_bal);
        run_pre_exp("TUNE Pre {6}+Emb T640 L160",    {6},    1, true, 640, 160, 2, true, hp_pre_bal);
    } else if (mode == "curve") {
        run_coda_exp("Coda_tap0+3_576 (6.13M)", {0, 3}, true, 1, 576, 160, 2, true, hp_coda_bal);
        run_coda_exp("Coda_tap0+3_512 (5.22M)", {0, 3}, true, 1, 512, 128, 2, true, hp_coda_bal);
        run_pre_exp("Pre_tap6_2.53ms (3.72M)",  {6},    1, false, 512, 128, 2, true, hp_pre_bal);
        run_pre_exp("Pre_tap6+Emb_576 (5.71M)", {6},    1, true,  576, 160, 2, true, hp_pre_bal);
        run_pre_exp("Pre_tap6+Emb_512 (4.84M)", {6},    1, true,  512, 128, 2, true, hp_pre_bal);
    } else {
        // Primary scaling + offline ceiling comparison (prints per-layer metrics on final deployable pair!)
        run_coda_exp("Coda_tap0_TaskW (2.06M)",          {0},          false, 0, 384, 128, 1, false, hp_taskonly);
        run_coda_exp("Coda_tap0_10.5ms (4.09M)",         {0},          true,  1, 512, 128, 2, true,  hp_coda_bal,
                     data_dir + "/best_coda_tap0_i8.bin", "lab_coda_tap0_val.bin", eval_seal ? "lab_coda_tap0_seal.bin" : "", false);
        run_coda_exp("Coda_tap0+1_7.0ms (5.22M)",        {0, 1},       true,  1, 512, 128, 2, true,  hp_coda_bal,
                     data_dir + "/best_coda_tap01_i8.bin", "lab_coda_tap01_val.bin", eval_seal ? "lab_coda_tap01_seal.bin" : "", false);
        run_coda_exp("Coda_tap0+3_512 (5.22M)",          {0, 3},       true,  1, 512, 128, 2, true,  hp_coda_bal,
                     data_dir + "/best_coda_tap03_i8.bin", "lab_coda_tap03_val.bin", eval_seal ? "lab_coda_tap03_seal.bin" : "", false);
        run_coda_exp("Coda_tap0+3_576 (6.13M)",          {0, 3},       true,  1, 576, 160, 2, true,  hp_coda_bal,
                     data_dir + "/best_coda_tap03_576_i8.bin", "lab_coda_tap03_576_val.bin", eval_seal ? "lab_coda_tap03_576_seal.bin" : "", true);
        run_coda_exp("Coda_tap0+3_Wide (13.2M offline)", {0, 3},       true,  1, 896, 256, 2, true,  hp_coda_bal);
        run_coda_exp("Coda_tap0+1+3+5_Ceil (0ms)",       {0, 1, 3, 5}, true,  1, 512, 128, 2, true,  hp_coda_bal);

        run_pre_exp("Pre_tap6_TaskW (1.41M)",            {6},          0, false, 384, 128, 1, false, hp_taskonly);
        run_pre_exp("Pre_tap6_2.53ms (3.72M)",           {6},          1, false, 512, 128, 2, true,  hp_pre_bal,
                    data_dir + "/best_pre_tap6_i8.bin", "lab_pre_tap6_val.bin", eval_seal ? "lab_pre_tap6_seal.bin" : "", false);
        run_pre_exp("Pre_tap6+Emb_512 (4.84M)",          {6},          1, true,  512, 128, 2, true,  hp_pre_bal,
                    data_dir + "/best_pre_tap6emb_i8.bin", "lab_pre_tap6emb_val.bin", eval_seal ? "lab_pre_tap6emb_seal.bin" : "", false);
        run_pre_exp("Pre_tap6+Emb_576 (5.71M)",          {6},          1, true,  576, 160, 2, true,  hp_pre_bal,
                    data_dir + "/best_pre_tap6emb_576_i8.bin", "lab_pre_tap6emb_576_val.bin", eval_seal ? "lab_pre_tap6emb_576_seal.bin" : "", true);
        run_pre_exp("Pre_tap6+Emb_Wide (12.7M offline)", {6},          1, true,  896, 256, 2, true,  hp_pre_bal);
    }

    CK(cudaFree(d_gb));
    CUBLAS_CK(cublasDestroy(cublas));
    return 0;
}
