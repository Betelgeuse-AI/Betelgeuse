// Phase II.2 Inkling-2-Mini Learned Routing Oracle: GPU Trainer, Evaluator, and Latency Microbench.
// Compile:
//   nvcc -O3 -arch=sm_86 -std=c++17 tools/inkling2/benchmarks/learned-routing-oracle/oracle_cuda.cu \
//        -lcublas -lcusolver -o ./oracle_cuda

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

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

#define CUSOLVER_CK(call)                                                                            \
    do {                                                                                             \
        cusolverStatus_t s__ = (call);                                                               \
        if (s__ != CUSOLVER_STATUS_SUCCESS) {                                                        \
            std::fprintf(stderr, "cuSOLVER error %s:%d: %d\n", __FILE__, __LINE__, (int) s__);       \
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

static inline int outer_visit(int oi) {
    return oi < 6 ? oi : (42 + (oi - 6));
}

static inline uint64_t outer_bytes(int oi) {
    return oi < 8 ? NV_BYTES : MX_BYTES;
}

static inline bool is_resident(const OracleStep & s, int oi, int e) {
    return ((s.res[oi][e >> 6] >> (e & 63)) & 1ull) != 0;
}

// GPU kernels for activation conversion, RMSNorm, SiLU, BCE gradient, AdamW
__global__ void k_rmsnorm_bias(const uint16_t * __restrict__ src, float * __restrict__ dst, int N, int D_in) {
    int n = blockIdx.x;
    if (n >= N) return;
    __shared__ float ssum[8];
    const uint16_t * x = src + (size_t) n * D_in;
    float * y = dst + (size_t) n * (D_in + 1);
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
        y[i] = __half2float(__ushort_as_half(x[i])) * inv;
    }
    if (threadIdx.x == 0) y[D_in] = 1.0f;
}

__global__ void k_add_l2_diag(float * G, int D, float lam, bool skip_last_bias) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        if (skip_last_bias && i == D - 1) return;
        G[(size_t) i * D + i] += lam;
    }
}

__global__ void k_copy_top_cols(const float * V, int M, int r, float * Vr) {
    // V is col-major (M, M) ascending eigenvalues -> take columns [M - r, M)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = M * r;
    if (idx < tot) {
        int row = idx % M;
        int col = idx / M;
        Vr[idx] = V[(size_t) (M - r + col) * M + row];
    }
}

__global__ void k_gather_rows(const float * X_all, const int * idx, float * X_sub, int B, int D) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) B * D;
    if (tid < tot) {
        int b = (int) (tid / D);
        int d = (int) (tid % D);
        X_sub[tid] = X_all[(size_t) idx[b] * D + d];
    }
}

__global__ void k_add_bias_silu_dropout(float * H_act, float * H_pre, const float * bias, int B, int K,
                                        float keep_prob, uint64_t seed) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) B * K;
    if (tid < tot) {
        int k = (int) (tid % K);
        float z = H_act[tid] + bias[k];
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

__global__ void k_add_bias_only(float * Y, const float * bias, int B, int M) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) B * M;
    if (tid < tot) {
        Y[tid] += bias[tid % M];
    }
}

__global__ void k_bce_grad(const float * logits, const float * target, float * grad, float * loss_out,
                           int B, int M, float pos_w) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) B * M;
    if (tid < tot) {
        float z = logits[tid];
        float y = target[tid];
        float p = 1.0f / (1.0f + expf(-z));
        float w = (y > 0.5f) ? pos_w : 1.0f;
        float inv_n = 1.0f / (float) B;
        grad[tid] = w * (p - y) * inv_n;
        float log_sig = z >= 0.0f ? -log1pf(expf(-z)) : z - log1pf(expf(z));
        float log_1ms = z >= 0.0f ? -z - log1pf(expf(-z)) : -log1pf(expf(z));
        float l = -(y * pos_w * log_sig + (1.0f - y) * log_1ms);
        atomicAdd(loss_out, l * (1.0f / (float) tot));
    }
}

__global__ void k_silu_bwd(float * dH, const float * H_pre, const float * H_act, int B, int K, float keep_prob) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) B * K;
    if (tid < tot) {
        if (keep_prob < 0.9999f && H_act[tid] == 0.0f && H_pre[tid] != 0.0f) {
            dH[tid] = 0.0f;
            return;
        }
        float z = H_pre[tid];
        float sig = 1.0f / (1.0f + expf(-z));
        float dsilu = sig * (1.0f + z * (1.0f - sig));
        float sc = (keep_prob < 0.9999f) ? (1.0f / keep_prob) : 1.0f;
        dH[tid] *= dsilu * sc;
    }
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
        m[i] = mi;
        v[i] = vi;
        float mhat = mi / bc1;
        float vhat = vi / bc2;
        w[i] = w[i] * (1.0f - lr * wd) - lr * mhat / (sqrtf(vhat) + 1e-8f);
    }
}

__global__ void k_sigmoid(const float * z, float * p, size_t tot) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tot) p[i] = 1.0f / (1.0f + expf(-z[i]));
}

// Fast FP16 inference microbenchmark kernels
__global__ void k_rmsnorm_fp16(const __half * __restrict__ src, __half * __restrict__ dst, int D) {
    __shared__ float ssum[8];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __half2float(src[i]);
        acc += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0) ssum[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (int) (blockDim.x / 32); ++w) tot += ssum[w];
        ssum[0] = rsqrtf(tot / (float) D + 1e-6f);
    }
    __syncthreads();
    float inv = ssum[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        dst[i] = __float2half(__half2float(src[i]) * inv);
    }
}

__global__ void k_silu_fp16(__half * __restrict__ x, const __half * __restrict__ b, int K) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < K) {
        float v = __half2float(x[i]) + __half2float(b[i]);
        x[i] = __float2half(v / (1.0f + expf(-v)));
    }
}

__global__ void k_sigmoid_fp16(__half * __restrict__ x, const __half * __restrict__ b, int M) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) {
        float v = __half2float(x[i]) + __half2float(b[i]);
        x[i] = __float2half(1.0f / (1.0f + expf(-v)));
    }
}

static std::vector<OracleStep> load_traj(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "Failed to open %s\n", path.c_str());
        std::exit(1);
    }
    size_t sz = (size_t) f.tellg();
    if (sz % sizeof(OracleStep) != 0) {
        std::fprintf(stderr, "Bad file size %zu for %s\n", sz, path.c_str());
        std::exit(1);
    }
    size_t n = sz / sizeof(OracleStep);
    std::vector<OracleStep> v(n);
    f.seekg(0);
    f.read((char *) v.data(), sz);
    return v;
}

struct Metrics {
    double top8_recall = 0.0;
    double miss_tot = 0.0;
    double miss_rec_k1 = 0.0;
    double miss_rec_k2 = 0.0;
    double miss_rec_k4 = 0.0;
    double bprec_k1 = 0.0;
    double bprec_k2 = 0.0;
    double bprec_k4 = 0.0;
    // threshold points: tau = 0.20, 0.30, 0.40, 0.50
    double miss_rec_tau[4] = {};
    double bprec_tau[4] = {};
    double mb_tok_tau[4] = {};
};

// Evaluate predictions [N_eval, L*NE] (either logits or probabilities in [0,1]; if is_prob=false, sigmoid is applied for tau)
static Metrics eval_predictions(const std::vector<OracleStep> & steps, const std::vector<int> & sample_idx,
                                const float * preds, int oi_begin, int oi_end, bool is_prob,
                                int domain_filter_req_lo = -1, int domain_filter_req_hi = 1000000) {
    int NL_t = oi_end - oi_begin;
    int M = NL_t * NE;
    double top8_hit = 0.0, top8_cnt = 0.0;
    double miss_cnt = 0.0;
    double miss_hit_k1 = 0.0, miss_hit_k2 = 0.0, miss_hit_k4 = 0.0;
    double pf_bytes_k[3] = {}, useful_bytes_k[3] = {};
    const double taus[4] = {0.20, 0.30, 0.40, 0.50};
    double miss_hit_tau[4] = {}, pf_bytes_tau[4] = {}, useful_bytes_tau[4] = {};
    double tok_cnt = 0.0;

    std::vector<int> order(NE);
    for (int n = 0; n < (int) sample_idx.size(); ++n) {
        const OracleStep & s = steps[sample_idx[n]];
        if (s.req_id < domain_filter_req_lo || s.req_id > domain_filter_req_hi) continue;
        tok_cnt += 1.0;
        const float * row = preds + (size_t) n * M;

        for (int li = 0; li < NL_t; ++li) {
            int oi = oi_begin + li;
            int vis = outer_visit(oi);
            uint64_t eb = outer_bytes(oi);
            const float * sc = row + li * NE;

            bool is_sel[NE] = {};
            bool is_res[NE] = {};
            int n_miss = 0;
            for (int k = 0; k < TOPK; ++k) {
                int e = s.ids[vis][k];
                is_sel[e] = true;
            }
            for (int e = 0; e < NE; ++e) {
                is_res[e] = is_resident(s, oi, e);
                if (is_sel[e] && !is_res[e]) n_miss++;
            }
            miss_cnt += n_miss;

            // Top-8 overall recall
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + TOPK, order.end(),
                              [&](int a, int b) { return sc[a] > sc[b]; });
            for (int k = 0; k < TOPK; ++k) {
                if (is_sel[order[k]]) top8_hit += 1.0;
            }
            top8_cnt += TOPK;

            // Nonresident ranking
            std::vector<int> nonres;
            nonres.reserve(NE);
            for (int e = 0; e < NE; ++e) {
                if (!is_res[e]) nonres.push_back(e);
            }
            int kmax = std::min((int) nonres.size(), 4);
            std::partial_sort(nonres.begin(), nonres.begin() + kmax, nonres.end(),
                              [&](int a, int b) { return sc[a] > sc[b]; });
            int ks[3] = {1, 2, 4};
            for (int ki = 0; ki < 3; ++ki) {
                int K = std::min(ks[ki], (int) nonres.size());
                int hits = 0;
                for (int i = 0; i < K; ++i) {
                    if (is_sel[nonres[i]]) hits++;
                }
                pf_bytes_k[ki] += (double) K * eb;
                useful_bytes_k[ki] += (double) hits * eb;
                if (ki == 0) miss_hit_k1 += hits;
                else if (ki == 1) miss_hit_k2 += hits;
                else miss_hit_k4 += hits;
            }

            if (is_prob) {
                for (int ti = 0; ti < 4; ++ti) {
                    double th = taus[ti];
                    for (int e : nonres) {
                        if (sc[e] >= th) {
                            pf_bytes_tau[ti] += (double) eb;
                            if (is_sel[e]) {
                                miss_hit_tau[ti] += 1.0;
                                useful_bytes_tau[ti] += (double) eb;
                            }
                        }
                    }
                }
            }
        }
    }

    Metrics out;
    out.top8_recall = top8_hit / std::max(1.0, top8_cnt);
    out.miss_tot = miss_cnt / std::max(1.0, tok_cnt);
    out.miss_rec_k1 = miss_hit_k1 / std::max(1.0, miss_cnt);
    out.miss_rec_k2 = miss_hit_k2 / std::max(1.0, miss_cnt);
    out.miss_rec_k4 = miss_hit_k4 / std::max(1.0, miss_cnt);
    out.bprec_k1 = useful_bytes_k[0] / std::max(1.0, pf_bytes_k[0]);
    out.bprec_k2 = useful_bytes_k[1] / std::max(1.0, pf_bytes_k[1]);
    out.bprec_k4 = useful_bytes_k[2] / std::max(1.0, pf_bytes_k[2]);
    if (is_prob) {
        for (int ti = 0; ti < 4; ++ti) {
            out.miss_rec_tau[ti] = miss_hit_tau[ti] / std::max(1.0, miss_cnt);
            out.bprec_tau[ti] = pf_bytes_tau[ti] > 0.0 ? useful_bytes_tau[ti] / pf_bytes_tau[ti] : 0.0;
            out.mb_tok_tau[ti] = pf_bytes_tau[ti] / (1e6 * std::max(1.0, tok_cnt));
        }
    }
    return out;
}

// Build aligned pair indices:
// same_token == true: sample i uses step[i] hidden -> step[i] target (for h[0..5] -> coda)
// same_token == false: sample i uses step[i] hidden -> step[i+1] target (for next-token prelude)
static void build_pairs(const std::vector<OracleStep> & steps, bool same_token,
                        std::vector<int> & x_idx, std::vector<int> & y_idx, std::vector<int> & prev_idx) {
    x_idx.clear(); y_idx.clear(); prev_idx.clear();
    for (int i = 0; i < (int) steps.size(); ++i) {
        if (same_token) {
            int p = (i > 0 && steps[i - 1].req_id == steps[i].req_id && steps[i - 1].pos + 1 == steps[i].pos) ? (i - 1) : -1;
            x_idx.push_back(i);
            y_idx.push_back(i);
            prev_idx.push_back(p);
        } else {
            if (i + 1 < (int) steps.size() && steps[i + 1].req_id == steps[i].req_id && steps[i].pos + 1 == steps[i + 1].pos) {
                x_idx.push_back(i);
                y_idx.push_back(i + 1);
                prev_idx.push_back(i);
            }
        }
    }
}

// Build host feature matrix X [N, D] (done on GPU for hidden part) and Y [N, M]
static void build_targets(const std::vector<OracleStep> & steps, const std::vector<int> & y_idx,
                          int oi_begin, int oi_end, bool binary_target, std::vector<float> & Y_host) {
    int N = (int) y_idx.size();
    int NL_t = oi_end - oi_begin;
    int M = NL_t * NE;
    Y_host.assign((size_t) N * M, 0.0f);
    for (int n = 0; n < N; ++n) {
        const OracleStep & s = steps[y_idx[n]];
        float * row = Y_host.data() + (size_t) n * M;
        for (int li = 0; li < NL_t; ++li) {
            int oi = oi_begin + li;
            if (binary_target) {
                int vis = outer_visit(oi);
                for (int k = 0; k < TOPK; ++k) row[li * NE + s.ids[vis][k]] = 1.0f;
            } else {
                for (int e = 0; e < NE; ++e) row[li * NE + e] = __half2float(__ushort_as_half(s.rl[oi][e]));
            }
        }
    }
}

static void build_prev_route_feats(const std::vector<OracleStep> & steps, const std::vector<int> & prev_idx,
                                   int oi_begin, int oi_end, std::vector<float> & P_host) {
    int N = (int) prev_idx.size();
    int NL_t = oi_end - oi_begin;
    int F = NL_t * NE;
    P_host.assign((size_t) N * F, 0.0f);
    for (int n = 0; n < N; ++n) {
        int pi = prev_idx[n];
        if (pi < 0) continue;
        const OracleStep & s = steps[pi];
        float * row = P_host.data() + (size_t) n * F;
        for (int li = 0; li < NL_t; ++li) {
            int oi = oi_begin + li;
            int vis = outer_visit(oi);
            for (int k = 0; k < TOPK; ++k) row[li * NE + s.ids[vis][k]] = 1.0f;
        }
    }
}

static void extract_tap_rmsnorm(const std::vector<OracleStep> & steps, const std::vector<int> & x_idx,
                                int tap, float * d_X_out) {
    int N = (int) x_idx.size();
    std::vector<uint16_t> h_raw((size_t) N * H);
    for (int n = 0; n < N; ++n) {
        std::memcpy(h_raw.data() + (size_t) n * H, steps[x_idx[n]].h[tap], (size_t) H * sizeof(uint16_t));
    }
    uint16_t * d_raw = nullptr;
    CK(cudaMalloc(&d_raw, (size_t) N * H * sizeof(uint16_t)));
    CK(cudaMemcpy(d_raw, h_raw.data(), (size_t) N * H * sizeof(uint16_t), cudaMemcpyHostToDevice));
    k_rmsnorm_bias<<<N, 256>>>(d_raw, d_X_out, N, H);
    CK(cudaGetLastError());
    CK(cudaFree(d_raw));
}

struct RidgeResult {
    double best_lam;
    Metrics eval_m;
    std::vector<float> eval_preds; // [N_eval, M]
    // RRR metrics
    std::vector<std::pair<int, Metrics>> rrr;
};

// Balanced internal validation split across all 3 domains: prog(3), reas(6), prose(9)
static inline bool is_internal_val_req(int req_id) {
    return req_id == 3 || req_id == 6 || req_id == 9;
}

static RidgeResult run_ridge_and_rrr(cublasHandle_t cublas, cusolverDnHandle_t cusolver,
                                     const float * d_X_tr, const float * d_Y_tr, int N_tr,
                                     const float * d_X_ev, int N_ev, int D, int M,
                                     const std::vector<OracleStep> & steps_ev, const std::vector<int> & y_idx_ev,
                                     int oi_begin, int oi_end, const int * req_ids_tr,
                                     bool is_bin_target, bool do_rrr) {
    // Gather balanced train_sub and val_sub into contiguous device buffers
    std::vector<int> sub_tr_idx, sub_va_idx;
    for (int i = 0; i < N_tr; ++i) {
        if (is_internal_val_req(req_ids_tr[i])) sub_va_idx.push_back(i);
        else sub_tr_idx.push_back(i);
    }
    int N_sub_tr = (int) sub_tr_idx.size(), N_sub_va = (int) sub_va_idx.size();
    int *d_tr_i = nullptr, *d_va_i = nullptr;
    float *d_X_sub = nullptr, *d_Y_sub = nullptr, *d_X_va = nullptr;
    CK(cudaMalloc(&d_tr_i, N_sub_tr * sizeof(int)));
    CK(cudaMalloc(&d_va_i, N_sub_va * sizeof(int)));
    CK(cudaMemcpy(d_tr_i, sub_tr_idx.data(), N_sub_tr * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_va_i, sub_va_idx.data(), N_sub_va * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_X_sub, (size_t) N_sub_tr * D * sizeof(float)));
    CK(cudaMalloc(&d_Y_sub, (size_t) N_sub_tr * M * sizeof(float)));
    CK(cudaMalloc(&d_X_va, (size_t) N_sub_va * D * sizeof(float)));
    k_gather_rows<<<((size_t) N_sub_tr * D + 255) / 256, 256>>>(d_X_tr, d_tr_i, d_X_sub, N_sub_tr, D);
    k_gather_rows<<<((size_t) N_sub_tr * M + 255) / 256, 256>>>(d_Y_tr, d_tr_i, d_Y_sub, N_sub_tr, M);
    k_gather_rows<<<((size_t) N_sub_va * D + 255) / 256, 256>>>(d_X_tr, d_va_i, d_X_va, N_sub_va, D);

    float *d_G = nullptr, *d_Gtmp = nullptr, *d_RHS = nullptr, *d_W = nullptr, *d_Ypred = nullptr;
    CK(cudaMalloc(&d_G, (size_t) D * D * sizeof(float)));
    CK(cudaMalloc(&d_Gtmp, (size_t) D * D * sizeof(float)));
    CK(cudaMalloc(&d_RHS, (size_t) M * D * sizeof(float)));
    CK(cudaMalloc(&d_W, (size_t) M * D * sizeof(float)));
    CK(cudaMalloc(&d_Ypred, (size_t) std::max(N_ev, N_sub_va) * M * sizeof(float)));

    float one = 1.0f, zero = 0.0f;
    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, D, D, N_sub_tr, &one, d_X_sub, D, d_X_sub, D, &zero, d_G, D));
    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, D, M, N_sub_tr, &one, d_X_sub, D, d_Y_sub, M, &zero, d_RHS, D));

    int lwork = 0;
    CUSOLVER_CK(cusolverDnSpotrf_bufferSize(cusolver, CUBLAS_FILL_MODE_LOWER, D, d_Gtmp, D, &lwork));
    float * d_work = nullptr;
    int * d_info = nullptr;
    CK(cudaMalloc(&d_work, (size_t) lwork * sizeof(float)));
    CK(cudaMalloc(&d_info, sizeof(int)));

    std::vector<float> Y_va_host((size_t) N_sub_va * M), Y_va_pred((size_t) N_sub_va * M);
    {
        float * d_Y_va_tmp = nullptr;
        CK(cudaMalloc(&d_Y_va_tmp, (size_t) N_sub_va * M * sizeof(float)));
        k_gather_rows<<<((size_t) N_sub_va * M + 255) / 256, 256>>>(d_Y_tr, d_va_i, d_Y_va_tmp, N_sub_va, M);
        CK(cudaMemcpy(Y_va_host.data(), d_Y_va_tmp, (size_t) N_sub_va * M * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaFree(d_Y_va_tmp));
    }

    const double lams[6] = {1.0, 10.0, 50.0, 200.0, 800.0, 2500.0};
    double best_lam = 50.0, best_mse = 1e30;
    for (double lam : lams) {
        CK(cudaMemcpy(d_Gtmp, d_G, (size_t) D * D * sizeof(float), cudaMemcpyDeviceToDevice));
        k_add_l2_diag<<<(D + 255) / 256, 256>>>(d_Gtmp, D, (float) lam, true);
        CK(cudaMemcpy(d_W, d_RHS, (size_t) M * D * sizeof(float), cudaMemcpyDeviceToDevice));
        CUSOLVER_CK(cusolverDnSpotrf(cusolver, CUBLAS_FILL_MODE_LOWER, D, d_Gtmp, D, d_work, lwork, d_info));
        CUSOLVER_CK(cusolverDnSpotrs(cusolver, CUBLAS_FILL_MODE_LOWER, D, M, d_Gtmp, D, d_W, D, d_info));
        CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N_sub_va, D, &one,
                              d_W, D, d_X_va, D, &zero, d_Ypred, M));
        CK(cudaMemcpy(Y_va_pred.data(), d_Ypred, (size_t) N_sub_va * M * sizeof(float), cudaMemcpyDeviceToHost));
        double mse = 0.0;
        for (size_t i = 0; i < Y_va_pred.size(); ++i) {
            double df = (double) Y_va_pred[i] - (double) Y_va_host[i];
            mse += df * df;
        }
        mse /= (double) Y_va_pred.size();
        if (mse < best_mse) {
            best_mse = mse;
            best_lam = lam;
        }
    }
    CK(cudaFree(d_tr_i)); CK(cudaFree(d_va_i));
    CK(cudaFree(d_X_sub)); CK(cudaFree(d_Y_sub)); CK(cudaFree(d_X_va));

    // Refit on FULL N_tr using scaled lambda
    double final_lam = best_lam * ((double) N_tr / (double) N_sub_tr);
    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, D, D, N_tr, &one, d_X_tr, D, d_X_tr, D, &zero, d_G, D));
    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, D, M, N_tr, &one, d_X_tr, D, d_Y_tr, M, &zero, d_RHS, D));
    CK(cudaMemcpy(d_Gtmp, d_G, (size_t) D * D * sizeof(float), cudaMemcpyDeviceToDevice));
    k_add_l2_diag<<<(D + 255) / 256, 256>>>(d_Gtmp, D, (float) final_lam, true);
    CK(cudaMemcpy(d_W, d_RHS, (size_t) M * D * sizeof(float), cudaMemcpyDeviceToDevice));
    CUSOLVER_CK(cusolverDnSpotrf(cusolver, CUBLAS_FILL_MODE_LOWER, D, d_Gtmp, D, d_work, lwork, d_info));
    CUSOLVER_CK(cusolverDnSpotrs(cusolver, CUBLAS_FILL_MODE_LOWER, D, M, d_Gtmp, D, d_W, D, d_info));

    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N_ev, D, &one, d_W, D, d_X_ev, D, &zero, d_Ypred, M));
    RidgeResult res;
    res.best_lam = final_lam;
    res.eval_preds.resize((size_t) N_ev * M);
    CK(cudaMemcpy(res.eval_preds.data(), d_Ypred, (size_t) N_ev * M * sizeof(float), cudaMemcpyDeviceToHost));
    if (is_bin_target) {
        // Clip linear probability estimate to [0, 1] for threshold eval (or leave raw for ranking; let's clamp copy for threshold)
        std::vector<float> clipped = res.eval_preds;
        for (float & v : clipped) v = std::min(1.0f, std::max(0.0f, v));
        res.eval_m = eval_predictions(steps_ev, y_idx_ev, clipped.data(), oi_begin, oi_end, true);
    } else {
        res.eval_m = eval_predictions(steps_ev, y_idx_ev, res.eval_preds.data(), oi_begin, oi_end, false);
    }

    if (do_rrr) {
        // Optimal rank-r via eigendecomposition of C = W_cm^T G W_cm (M x M)
        float *d_GW = nullptr, *d_C = nullptr, *d_eig = nullptr, *d_sywork = nullptr;
        CK(cudaMalloc(&d_GW, (size_t) M * D * sizeof(float)));
        CK(cudaMalloc(&d_C, (size_t) M * M * sizeof(float)));
        CK(cudaMalloc(&d_eig, (size_t) M * sizeof(float)));
        CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, D, M, D, &one, d_G, D, d_W, D, &zero, d_GW, D));
        CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, M, D, &one, d_W, D, d_GW, D, &zero, d_C, M));
        int sylwork = 0;
        CUSOLVER_CK(cusolverDnSsyevd_bufferSize(cusolver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                                                M, d_C, M, d_eig, &sylwork));
        CK(cudaMalloc(&d_sywork, (size_t) sylwork * sizeof(float)));
        CUSOLVER_CK(cusolverDnSsyevd(cusolver, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                                     M, d_C, M, d_eig, d_sywork, sylwork, d_info));
        CK(cudaDeviceSynchronize());

        float *d_Vr = nullptr, *d_Z = nullptr, *d_rrr = nullptr;
        CK(cudaMalloc(&d_Vr, (size_t) M * 128 * sizeof(float)));
        CK(cudaMalloc(&d_Z, (size_t) N_ev * 128 * sizeof(float)));
        CK(cudaMalloc(&d_rrr, (size_t) N_ev * M * sizeof(float)));
        std::vector<float> rrr_pred((size_t) N_ev * M);
        const int ranks[5] = {8, 16, 32, 64, 128};
        for (int r : ranks) {
            if (r >= M) continue;
            k_copy_top_cols<<<(M * r + 255) / 256, 256>>>(d_C, M, r, d_Vr);
            // Z_cm(r, N_ev) = Vr^T(r, M) @ Ypred_full(M, N_ev)
            CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, r, N_ev, M, &one, d_Vr, M, d_Ypred, M, &zero, d_Z, r));
            CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, M, N_ev, r, &one, d_Vr, M, d_Z, r, &zero, d_rrr, M));
            CK(cudaMemcpy(rrr_pred.data(), d_rrr, (size_t) N_ev * M * sizeof(float), cudaMemcpyDeviceToHost));
            Metrics mr;
            if (is_bin_target) {
                for (float & v : rrr_pred) v = std::min(1.0f, std::max(0.0f, v));
                mr = eval_predictions(steps_ev, y_idx_ev, rrr_pred.data(), oi_begin, oi_end, true);
            } else {
                mr = eval_predictions(steps_ev, y_idx_ev, rrr_pred.data(), oi_begin, oi_end, false);
            }
            res.rrr.push_back({r, mr});
        }
        CK(cudaFree(d_Vr)); CK(cudaFree(d_Z)); CK(cudaFree(d_rrr));
        CK(cudaFree(d_GW)); CK(cudaFree(d_C)); CK(cudaFree(d_eig)); CK(cudaFree(d_sywork));
    }

    CK(cudaFree(d_G)); CK(cudaFree(d_Gtmp)); CK(cudaFree(d_RHS)); CK(cudaFree(d_W));
    CK(cudaFree(d_Ypred)); CK(cudaFree(d_work)); CK(cudaFree(d_info));
    return res;
}

struct NeuralResult {
    Metrics eval_m;
    std::vector<float> eval_probs; // [N_ev, M]
    std::vector<uint16_t> w1_h, b1_h, w2_h, b2_h;
};

// Trains Linear-BCE (K==0) or Residual 2-layer SiLU MLP (K>0: z = W_res x + W2 SiLU(W1 x + b1) + b2)
static NeuralResult run_bce_model(cublasHandle_t cublas,
                                  const float * d_X_tr, const float * d_Y_tr, int N_tr,
                                  const float * d_X_ev, int N_ev, int D_in, int K, int M,
                                  const std::vector<OracleStep> & steps_ev, const std::vector<int> & y_idx_ev,
                                  int oi_begin, int oi_end, const int * req_ids_tr,
                                  float lr, float wd, float drop_p, float pos_w, int max_epochs,
                                  bool residual_skip = true) {
    std::vector<int> tr_ids, va_ids;
    for (int i = 0; i < N_tr; ++i) {
        if (is_internal_val_req(req_ids_tr[i])) va_ids.push_back(i);
        else tr_ids.push_back(i);
    }
    int N_sub_tr = (int) tr_ids.size(), N_sub_va = (int) va_ids.size();

    auto allocate_and_train = [&](const std::vector<int> & train_pool, int N_val, const int * d_va_idx,
                                  int epochs, int * best_ep_out,
                                  float * & d_W1, float * & d_b1, float * & d_W2, float * & d_b2, float * & d_Wres) {
        std::mt19937 rng(42);
        auto rand_vec = [&](int n, float scale) {
            std::normal_distribution<float> nd(0.0f, scale);
            std::vector<float> v(n);
            for (float & x : v) x = nd(rng);
            return v;
        };

        int szW1 = (K > 0) ? (K * D_in) : (M * D_in);
        int szb1 = (K > 0) ? K : M;
        int szW2 = (K > 0) ? (M * K) : 0;
        int szb2 = (K > 0) ? M : 0;
        int szWres = (K > 0 && residual_skip) ? (M * D_in) : 0;

        CK(cudaMalloc(&d_W1, szW1 * sizeof(float)));
        CK(cudaMalloc(&d_b1, szb1 * sizeof(float)));
        float *d_gW1, *d_gb1, *d_mW1, *d_vW1, *d_mb1, *d_vb1;
        CK(cudaMalloc(&d_gW1, szW1 * sizeof(float))); CK(cudaMalloc(&d_mW1, szW1 * sizeof(float))); CK(cudaMalloc(&d_vW1, szW1 * sizeof(float)));
        CK(cudaMalloc(&d_gb1, szb1 * sizeof(float))); CK(cudaMalloc(&d_mb1, szb1 * sizeof(float))); CK(cudaMalloc(&d_vb1, szb1 * sizeof(float)));
        CK(cudaMemset(d_mW1, 0, szW1 * sizeof(float))); CK(cudaMemset(d_vW1, 0, szW1 * sizeof(float)));
        CK(cudaMemset(d_mb1, 0, szb1 * sizeof(float))); CK(cudaMemset(d_vb1, 0, szb1 * sizeof(float)));
        CK(cudaMemset(d_b1, 0, szb1 * sizeof(float)));
        {
            auto v1 = rand_vec(szW1, sqrtf(2.0f / (float) D_in));
            CK(cudaMemcpy(d_W1, v1.data(), szW1 * sizeof(float), cudaMemcpyHostToDevice));
        }

        float *d_W2_l = nullptr, *d_b2_l = nullptr, *d_gW2 = nullptr, *d_gb2 = nullptr, *d_mW2 = nullptr, *d_vW2 = nullptr, *d_mb2 = nullptr, *d_vb2 = nullptr;
        float *d_Wres_l = nullptr, *d_gWres = nullptr, *d_mWres = nullptr, *d_vWres = nullptr;
        if (K > 0) {
            CK(cudaMalloc(&d_W2_l, szW2 * sizeof(float))); CK(cudaMalloc(&d_b2_l, szb2 * sizeof(float)));
            CK(cudaMalloc(&d_gW2, szW2 * sizeof(float))); CK(cudaMalloc(&d_mW2, szW2 * sizeof(float))); CK(cudaMalloc(&d_vW2, szW2 * sizeof(float)));
            CK(cudaMalloc(&d_gb2, szb2 * sizeof(float))); CK(cudaMalloc(&d_mb2, szb2 * sizeof(float))); CK(cudaMalloc(&d_vb2, szb2 * sizeof(float)));
            CK(cudaMemset(d_mW2, 0, szW2 * sizeof(float))); CK(cudaMemset(d_vW2, 0, szW2 * sizeof(float)));
            CK(cudaMemset(d_mb2, 0, szb2 * sizeof(float))); CK(cudaMemset(d_vb2, 0, szb2 * sizeof(float)));
            CK(cudaMemset(d_b2_l, 0, szb2 * sizeof(float)));
            auto v2 = rand_vec(szW2, sqrtf(0.5f / (float) K));
            CK(cudaMemcpy(d_W2_l, v2.data(), szW2 * sizeof(float), cudaMemcpyHostToDevice));
            if (szWres > 0) {
                CK(cudaMalloc(&d_Wres_l, szWres * sizeof(float)));
                CK(cudaMalloc(&d_gWres, szWres * sizeof(float)));
                CK(cudaMalloc(&d_mWres, szWres * sizeof(float)));
                CK(cudaMalloc(&d_vWres, szWres * sizeof(float)));
                CK(cudaMemset(d_Wres_l, 0, szWres * sizeof(float)));
                CK(cudaMemset(d_mWres, 0, szWres * sizeof(float)));
                CK(cudaMemset(d_vWres, 0, szWres * sizeof(float)));
            }
        }
        d_W2 = d_W2_l; d_b2 = d_b2_l; d_Wres = d_Wres_l;

        const int BS = 256;
        int maxB = std::max(BS, N_val);
        int * d_bidx = nullptr;
        float *d_Xb, *d_Yb, *d_H, *d_Hpre, *d_dH, *d_Z, *d_dZ, *d_loss;
        CK(cudaMalloc(&d_bidx, maxB * sizeof(int)));
        CK(cudaMalloc(&d_Xb, (size_t) maxB * D_in * sizeof(float)));
        CK(cudaMalloc(&d_Yb, (size_t) maxB * M * sizeof(float)));
        CK(cudaMalloc(&d_Z, (size_t) maxB * M * sizeof(float)));
        CK(cudaMalloc(&d_dZ, (size_t) maxB * M * sizeof(float)));
        CK(cudaMalloc(&d_loss, sizeof(float)));
        if (K > 0) {
            CK(cudaMalloc(&d_H, (size_t) maxB * K * sizeof(float)));
            CK(cudaMalloc(&d_Hpre, (size_t) maxB * K * sizeof(float)));
            CK(cudaMalloc(&d_dH, (size_t) maxB * K * sizeof(float)));
        }

        float one = 1.0f, zero = 0.0f;
        int step = 0;
        int tot_steps = epochs * (((int) train_pool.size() + BS - 1) / BS);
        float best_val_loss = 1e30f;
        int best_ep = epochs;
        std::vector<int> perm = train_pool;

        for (int ep = 1; ep <= epochs; ++ep) {
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int start = 0; start < (int) perm.size(); start += BS) {
                int B = std::min(BS, (int) perm.size() - start);
                step++;
                float cur_lr = lr * 0.5f * (1.0f + cosf(3.14159265f * (float) step / (float) std::max(1, tot_steps)));
                CK(cudaMemcpy(d_bidx, perm.data() + start, B * sizeof(int), cudaMemcpyHostToDevice));
                k_gather_rows<<<((size_t) B * D_in + 255) / 256, 256>>>(d_X_tr, d_bidx, d_Xb, B, D_in);
                k_gather_rows<<<((size_t) B * M + 255) / 256, 256>>>(d_Y_tr, d_bidx, d_Yb, B, M);

                if (K == 0) {
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, B, D_in, &one, d_W1, D_in, d_Xb, D_in, &zero, d_Z, M));
                    k_add_bias_only<<<((size_t) B * M + 255) / 256, 256>>>(d_Z, d_b1, B, M);
                    CK(cudaMemset(d_loss, 0, sizeof(float)));
                    k_bce_grad<<<((size_t) B * M + 255) / 256, 256>>>(d_Z, d_Yb, d_dZ, d_loss, B, M, pos_w);
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, D_in, M, B, &one, d_Xb, D_in, d_dZ, M, &zero, d_gW1, D_in));
                    k_bias_grad<<<(M + 255) / 256, 256>>>(d_dZ, d_gb1, B, M);
                } else {
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, K, B, D_in, &one, d_W1, D_in, d_Xb, D_in, &zero, d_H, K));
                    k_add_bias_silu_dropout<<<((size_t) B * K + 255) / 256, 256>>>(d_H, d_Hpre, d_b1, B, K, 1.0f - drop_p, (uint64_t) step * 999983ULL);
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, B, K, &one, d_W2_l, K, d_H, K, &zero, d_Z, M));
                    if (d_Wres_l) {
                        CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, B, D_in, &one, d_Wres_l, D_in, d_Xb, D_in, &one, d_Z, M));
                    }
                    k_add_bias_only<<<((size_t) B * M + 255) / 256, 256>>>(d_Z, d_b2_l, B, M);
                    CK(cudaMemset(d_loss, 0, sizeof(float)));
                    k_bce_grad<<<((size_t) B * M + 255) / 256, 256>>>(d_Z, d_Yb, d_dZ, d_loss, B, M, pos_w);

                    if (d_Wres_l) {
                        CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, D_in, M, B, &one, d_Xb, D_in, d_dZ, M, &zero, d_gWres, D_in));
                    }
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, K, M, B, &one, d_H, K, d_dZ, M, &zero, d_gW2, K));
                    k_bias_grad<<<(M + 255) / 256, 256>>>(d_dZ, d_gb2, B, M);
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, K, B, M, &one, d_W2_l, K, d_dZ, M, &zero, d_dH, K));
                    k_silu_bwd<<<((size_t) B * K + 255) / 256, 256>>>(d_dH, d_Hpre, d_H, B, K, 1.0f - drop_p);
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, D_in, K, B, &one, d_Xb, D_in, d_dH, K, &zero, d_gW1, D_in));
                    k_bias_grad<<<(K + 255) / 256, 256>>>(d_dH, d_gb1, B, K);
                }

                float b1 = 0.9f, b2 = 0.999f;
                float bc1 = 1.0f - powf(b1, (float) step), bc2 = 1.0f - powf(b2, (float) step);
                k_adamw<<<(szW1 + 255) / 256, 256>>>(d_W1, d_gW1, d_mW1, d_vW1, szW1, cur_lr, wd, b1, b2, bc1, bc2);
                k_adamw<<<(szb1 + 255) / 256, 256>>>(d_b1, d_gb1, d_mb1, d_vb1, szb1, cur_lr, 0.0f, b1, b2, bc1, bc2);
                if (K > 0) {
                    k_adamw<<<(szW2 + 255) / 256, 256>>>(d_W2_l, d_gW2, d_mW2, d_vW2, szW2, cur_lr, wd, b1, b2, bc1, bc2);
                    k_adamw<<<(szb2 + 255) / 256, 256>>>(d_b2_l, d_gb2, d_mb2, d_vb2, szb2, cur_lr, 0.0f, b1, b2, bc1, bc2);
                    if (d_Wres_l) {
                        k_adamw<<<(szWres + 255) / 256, 256>>>(d_Wres_l, d_gWres, d_mWres, d_vWres, szWres, cur_lr, wd, b1, b2, bc1, bc2);
                    }
                }
            }

            if (N_val > 0 && d_va_idx) {
                k_gather_rows<<<((size_t) N_val * D_in + 255) / 256, 256>>>(d_X_tr, d_va_idx, d_Xb, N_val, D_in);
                k_gather_rows<<<((size_t) N_val * M + 255) / 256, 256>>>(d_Y_tr, d_va_idx, d_Yb, N_val, M);
                if (K == 0) {
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N_val, D_in, &one, d_W1, D_in, d_Xb, D_in, &zero, d_Z, M));
                    k_add_bias_only<<<((size_t) N_val * M + 255) / 256, 256>>>(d_Z, d_b1, N_val, M);
                } else {
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, K, N_val, D_in, &one, d_W1, D_in, d_Xb, D_in, &zero, d_H, K));
                    k_add_bias_silu_dropout<<<((size_t) N_val * K + 255) / 256, 256>>>(d_H, d_Hpre, d_b1, N_val, K, 1.0f, 0ULL);
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N_val, K, &one, d_W2_l, K, d_H, K, &zero, d_Z, M));
                    if (d_Wres_l) {
                        CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N_val, D_in, &one, d_Wres_l, D_in, d_Xb, D_in, &one, d_Z, M));
                    }
                    k_add_bias_only<<<((size_t) N_val * M + 255) / 256, 256>>>(d_Z, d_b2_l, N_val, M);
                }
                CK(cudaMemset(d_loss, 0, sizeof(float)));
                k_bce_grad<<<((size_t) N_val * M + 255) / 256, 256>>>(d_Z, d_Yb, d_dZ, d_loss, N_val, M, pos_w);
                float h_loss = 0.0f;
                CK(cudaMemcpy(&h_loss, d_loss, sizeof(float), cudaMemcpyDeviceToHost));
                if (h_loss < best_val_loss) {
                    best_val_loss = h_loss;
                    best_ep = ep;
                }
            }
        }
        if (best_ep_out) *best_ep_out = best_ep;

        CK(cudaFree(d_gW1)); CK(cudaFree(d_mW1)); CK(cudaFree(d_vW1));
        CK(cudaFree(d_gb1)); CK(cudaFree(d_mb1)); CK(cudaFree(d_vb1));
        if (K > 0) {
            CK(cudaFree(d_gW2)); CK(cudaFree(d_mW2)); CK(cudaFree(d_vW2));
            CK(cudaFree(d_gb2)); CK(cudaFree(d_mb2)); CK(cudaFree(d_vb2));
            CK(cudaFree(d_H)); CK(cudaFree(d_Hpre)); CK(cudaFree(d_dH));
            if (d_gWres) { CK(cudaFree(d_gWres)); CK(cudaFree(d_mWres)); CK(cudaFree(d_vWres)); }
        }
        CK(cudaFree(d_bidx)); CK(cudaFree(d_Xb)); CK(cudaFree(d_Yb));
        CK(cudaFree(d_Z)); CK(cudaFree(d_dZ)); CK(cudaFree(d_loss));
    };

    int * d_va_idx = nullptr;
    CK(cudaMalloc(&d_va_idx, N_sub_va * sizeof(int)));
    CK(cudaMemcpy(d_va_idx, va_ids.data(), N_sub_va * sizeof(int), cudaMemcpyHostToDevice));
    int best_ep = max_epochs;
    float *w1_tmp = nullptr, *b1_tmp = nullptr, *w2_tmp = nullptr, *b2_tmp = nullptr, *wr_tmp = nullptr;
    allocate_and_train(tr_ids, N_sub_va, d_va_idx, max_epochs, &best_ep, w1_tmp, b1_tmp, w2_tmp, b2_tmp, wr_tmp);
    CK(cudaFree(w1_tmp)); CK(cudaFree(b1_tmp));
    if (K > 0) { CK(cudaFree(w2_tmp)); CK(cudaFree(b2_tmp)); if (wr_tmp) CK(cudaFree(wr_tmp)); }
    CK(cudaFree(d_va_idx));

    std::vector<int> all_tr(N_tr);
    std::iota(all_tr.begin(), all_tr.end(), 0);
    float *d_W1 = nullptr, *d_b1 = nullptr, *d_W2 = nullptr, *d_b2 = nullptr, *d_Wres = nullptr;
    allocate_and_train(all_tr, 0, nullptr, std::max(5, best_ep), nullptr, d_W1, d_b1, d_W2, d_b2, d_Wres);

    float *d_Zev = nullptr, *d_Pev = nullptr;
    CK(cudaMalloc(&d_Zev, (size_t) N_ev * M * sizeof(float)));
    CK(cudaMalloc(&d_Pev, (size_t) N_ev * M * sizeof(float)));
    float one = 1.0f, zero = 0.0f;
    if (K == 0) {
        CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N_ev, D_in, &one, d_W1, D_in, d_X_ev, D_in, &zero, d_Zev, M));
        k_add_bias_only<<<((size_t) N_ev * M + 255) / 256, 256>>>(d_Zev, d_b1, N_ev, M);
    } else {
        float *d_H = nullptr, *d_Hpre = nullptr;
        CK(cudaMalloc(&d_H, (size_t) N_ev * K * sizeof(float)));
        CK(cudaMalloc(&d_Hpre, (size_t) N_ev * K * sizeof(float)));
        CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, K, N_ev, D_in, &one, d_W1, D_in, d_X_ev, D_in, &zero, d_H, K));
        k_add_bias_silu_dropout<<<((size_t) N_ev * K + 255) / 256, 256>>>(d_H, d_Hpre, d_b1, N_ev, K, 1.0f, 0ULL);
        CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N_ev, K, &one, d_W2, K, d_H, K, &zero, d_Zev, M));
        if (d_Wres) {
            CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N_ev, D_in, &one, d_Wres, D_in, d_X_ev, D_in, &one, d_Zev, M));
        }
        k_add_bias_only<<<((size_t) N_ev * M + 255) / 256, 256>>>(d_Zev, d_b2, N_ev, M);
        CK(cudaFree(d_H)); CK(cudaFree(d_Hpre));
    }
    k_sigmoid<<<((size_t) N_ev * M + 255) / 256, 256>>>(d_Zev, d_Pev, (size_t) N_ev * M);

    NeuralResult out;
    out.eval_probs.resize((size_t) N_ev * M);
    CK(cudaMemcpy(out.eval_probs.data(), d_Pev, (size_t) N_ev * M * sizeof(float), cudaMemcpyDeviceToHost));
    out.eval_m = eval_predictions(steps_ev, y_idx_ev, out.eval_probs.data(), oi_begin, oi_end, true);

    auto copy_f16 = [](const float * d_ptr, int n) {
        std::vector<float> tmp(n);
        std::vector<uint16_t> h(n);
        CK(cudaMemcpy(tmp.data(), d_ptr, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) {
            __half v = __float2half_rn(tmp[i]);
            h[i] = *reinterpret_cast<const uint16_t *>(&v);
        }
        return h;
    };
    if (K > 0) {
        out.w1_h = copy_f16(d_W1, K * D_in);
        out.b1_h = copy_f16(d_b1, K);
        out.w2_h = copy_f16(d_W2, M * K);
        out.b2_h = copy_f16(d_b2, M);
    }

    CK(cudaFree(d_W1)); CK(cudaFree(d_b1));
    if (K > 0) { CK(cudaFree(d_W2)); CK(cudaFree(d_b2)); if (d_Wres) CK(cudaFree(d_Wres)); }
    CK(cudaFree(d_Zev)); CK(cudaFree(d_Pev));
    return out;
}

static void print_row(const char * label, const Metrics & m, bool has_tau) {
    if (has_tau) {
        std::printf("%-30s | Top8 %5.2f%% | Miss/tok %5.2f | MissRec@1/2/4 %5.1f/%5.1f/%5.1f%% | BPrec@1/2/4 %5.1f/%5.1f/%5.1f%% | tau.30: Rec %5.1f%% BPrec %5.1f%% MB %5.1f | tau.40: Rec %5.1f%% BPrec %5.1f%% MB %5.1f\n",
                    label, 100.0 * m.top8_recall, m.miss_tot,
                    100.0 * m.miss_rec_k1, 100.0 * m.miss_rec_k2, 100.0 * m.miss_rec_k4,
                    100.0 * m.bprec_k1, 100.0 * m.bprec_k2, 100.0 * m.bprec_k4,
                    100.0 * m.miss_rec_tau[1], 100.0 * m.bprec_tau[1], m.mb_tok_tau[1],
                    100.0 * m.miss_rec_tau[2], 100.0 * m.bprec_tau[2], m.mb_tok_tau[2]);
    } else {
        std::printf("%-30s | Top8 %5.2f%% | Miss/tok %5.2f | MissRec@1/2/4 %5.1f/%5.1f/%5.1f%% | BPrec@1/2/4 %5.1f/%5.1f/%5.1f%%\n",
                    label, 100.0 * m.top8_recall, m.miss_tot,
                    100.0 * m.miss_rec_k1, 100.0 * m.miss_rec_k2, 100.0 * m.miss_rec_k4,
                    100.0 * m.bprec_k1, 100.0 * m.bprec_k2, 100.0 * m.bprec_k4);
    }
}

static void save_bin(const std::string & path, const std::vector<float> & data) {
    std::ofstream f(path, std::ios::binary);
    f.write((const char *) data.data(), (std::streamsize) (data.size() * sizeof(float)));
}

static double bench_fp16_predictor(cublasHandle_t cublas, int D_in, int K, int M) {
    // Measures single-token inference latency (us) for FP16 RMSNorm -> GEMV(1) -> [SiLU -> GEMV(2)] -> Sigmoid
    __half *d_in, *d_x, *d_W1, *d_b1, *d_h = nullptr, *d_W2 = nullptr, *d_b2 = nullptr, *d_out;
    CK(cudaMalloc(&d_in, D_in * sizeof(__half)));
    CK(cudaMalloc(&d_x, D_in * sizeof(__half)));
    CK(cudaMalloc(&d_out, M * sizeof(__half)));
    CK(cudaMemset(d_in, 0, D_in * sizeof(__half)));
    if (K == 0) {
        CK(cudaMalloc(&d_W1, (size_t) M * D_in * sizeof(__half)));
        CK(cudaMalloc(&d_b1, M * sizeof(__half)));
        CK(cudaMemset(d_W1, 0, (size_t) M * D_in * sizeof(__half)));
        CK(cudaMemset(d_b1, 0, M * sizeof(__half)));
    } else {
        CK(cudaMalloc(&d_W1, (size_t) K * D_in * sizeof(__half)));
        CK(cudaMalloc(&d_b1, K * sizeof(__half)));
        CK(cudaMalloc(&d_h, K * sizeof(__half)));
        CK(cudaMalloc(&d_W2, (size_t) M * K * sizeof(__half)));
        CK(cudaMalloc(&d_b2, M * sizeof(__half)));
        CK(cudaMemset(d_W1, 0, (size_t) K * D_in * sizeof(__half)));
        CK(cudaMemset(d_b1, 0, K * sizeof(__half)));
        CK(cudaMemset(d_W2, 0, (size_t) M * K * sizeof(__half)));
        CK(cudaMemset(d_b2, 0, M * sizeof(__half)));
    }
    float alpha = 1.0f, beta = 0.0f;
    auto run_once = [&]() {
        k_rmsnorm_fp16<<<1, 256>>>(d_in, d_x, D_in);
        if (K == 0) {
            CUBLAS_CK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, 1, D_in, &alpha,
                                   d_W1, CUDA_R_16F, D_in, d_x, CUDA_R_16F, D_in, &beta,
                                   d_out, CUDA_R_16F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            k_sigmoid_fp16<<<(M + 255) / 256, 256>>>(d_out, d_b1, M);
        } else {
            CUBLAS_CK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, K, 1, D_in, &alpha,
                                   d_W1, CUDA_R_16F, D_in, d_x, CUDA_R_16F, D_in, &beta,
                                   d_h, CUDA_R_16F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            k_silu_fp16<<<(K + 255) / 256, 256>>>(d_h, d_b1, K);
            CUBLAS_CK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, 1, K, &alpha,
                                   d_W2, CUDA_R_16F, K, d_h, CUDA_R_16F, K, &beta,
                                   d_out, CUDA_R_16F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            k_sigmoid_fp16<<<(M + 255) / 256, 256>>>(d_out, d_b2, M);
        }
    };
    for (int i = 0; i < 200; ++i) run_once();
    CK(cudaDeviceSynchronize());
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    const int ITERS = 2000;
    CK(cudaEventRecord(ev0));
    for (int i = 0; i < ITERS; ++i) run_once();
    CK(cudaEventRecord(ev1));
    CK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, ev0, ev1));
    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_in)); CK(cudaFree(d_x)); CK(cudaFree(d_out));
    CK(cudaFree(d_W1)); CK(cudaFree(d_b1));
    if (K > 0) { CK(cudaFree(d_h)); CK(cudaFree(d_W2)); CK(cudaFree(d_b2)); }
    return (double) ms * 1000.0 / (double) ITERS;
}

int main(int argc, char ** argv) {
    const std::string data_dir = (argc > 1) ? argv[1] : (std::getenv("BETELGEUSE_ORACLE_DIR") ? std::string(std::getenv("BETELGEUSE_ORACLE_DIR")) : (std::getenv("HOME") ? (std::string(std::getenv("HOME")) + "/fluxaeros-data/phase2_oracle_data") : std::string("phase2_oracle_data")));
    const std::string export_path = (argc > 2 && std::string(argv[2]) == "--export-small128h" && argc > 3) ? argv[3] : "";
    std::printf("Loading trajectories from %s...\n", data_dir.c_str());
    auto steps_tr = load_traj(data_dir + "/train/oracle_traj.bin");
    auto steps_ev = load_traj(data_dir + "/eval/oracle_traj.bin");
    std::printf("Loaded train=%zu steps (%.1f MB), eval=%zu steps (%.1f MB)\n",
                steps_tr.size(), steps_tr.size() * sizeof(OracleStep) / 1e6,
                steps_ev.size(), steps_ev.size() * sizeof(OracleStep) / 1e6);

    // Integrity check: argmax8(rl) vs ids, miss[oi] vs res[oi]
    int rl_mismatch = 0, miss_mismatch = 0, nan_h = 0;
    for (const auto * vec : {&steps_tr, &steps_ev}) {
        for (const auto & s : *vec) {
            for (int t = 0; t < NTAPS; ++t) {
                for (int i = 0; i < 16; ++i) {
                    float v = __half2float(__ushort_as_half(s.h[t][i * 128]));
                    if (!std::isfinite(v)) nan_h++;
                }
            }
            for (int oi = 0; oi < NOUTER; ++oi) {
                int vis = outer_visit(oi);
                int act_miss = 0;
                for (int k = 0; k < TOPK; ++k) {
                    if (!is_resident(s, oi, s.ids[vis][k])) act_miss++;
                }
                if (act_miss != (int) s.miss[oi]) miss_mismatch++;
                std::vector<int> ord(NE);
                std::iota(ord.begin(), ord.end(), 0);
                std::partial_sort(ord.begin(), ord.begin() + TOPK, ord.end(), [&](int a, int b) {
                    return __half2float(__ushort_as_half(s.rl[oi][a])) > __half2float(__ushort_as_half(s.rl[oi][b]));
                });
                for (int k = 0; k < TOPK; ++k) {
                    bool found = false;
                    for (int j = 0; j < TOPK; ++j) if (s.ids[vis][j] == ord[k]) found = true;
                    if (!found) { rl_mismatch++; break; }
                }
            }
        }
    }
    std::printf("Integrity check: nonfinite_h=%d, rl_top8_mismatch=%d, miss_mask_mismatch=%d\n",
                nan_h, rl_mismatch, miss_mismatch);

    cublasHandle_t cublas;
    cusolverDnHandle_t cusolver;
    CUBLAS_CK(cublasCreate(&cublas));
    CUSOLVER_CK(cusolverDnCreate(&cusolver));

    // Experiment 1: Coda (oi=6..11, L18..23) from each tap 0..5
    std::vector<int> x_tr, y_tr, prev_tr, x_ev, y_ev, prev_ev;
    build_pairs(steps_tr, true, x_tr, y_tr, prev_tr);
    build_pairs(steps_ev, true, x_ev, y_ev, prev_ev);
    int N_tr = (int) x_tr.size(), N_ev = (int) x_ev.size();
    std::vector<int> req_ids_tr(N_tr);
    for (int i = 0; i < N_tr; ++i) req_ids_tr[i] = steps_tr[x_tr[i]].req_id;

    const int oi_coda_b = 6, oi_coda_e = 12, M_coda = 6 * NE, D_bias = H + 1;
    std::vector<float> Y_tr_rl_host, Y_tr_bin_host;
    build_targets(steps_tr, y_tr, oi_coda_b, oi_coda_e, false, Y_tr_rl_host);
    build_targets(steps_tr, y_tr, oi_coda_b, oi_coda_e, true, Y_tr_bin_host);

    float *d_X_tr, *d_X_ev, *d_Y_tr_rl, *d_Y_tr_bin;
    CK(cudaMalloc(&d_X_tr, (size_t) N_tr * D_bias * sizeof(float)));
    CK(cudaMalloc(&d_X_ev, (size_t) N_ev * D_bias * sizeof(float)));
    CK(cudaMalloc(&d_Y_tr_rl, Y_tr_rl_host.size() * sizeof(float)));
    CK(cudaMalloc(&d_Y_tr_bin, Y_tr_bin_host.size() * sizeof(float)));
    CK(cudaMemcpy(d_Y_tr_rl, Y_tr_rl_host.data(), Y_tr_rl_host.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_Y_tr_bin, Y_tr_bin_host.data(), Y_tr_bin_host.size() * sizeof(float), cudaMemcpyHostToDevice));

    if (!export_path.empty()) {
        std::printf("\n=== EXPORTING Small128H WEIGHTS -> %s ===\n", export_path.c_str());
        std::vector<float> P_tr_c, P_ev_c;
        build_prev_route_feats(steps_tr, prev_tr, oi_coda_b, oi_coda_e, P_tr_c);
        build_prev_route_feats(steps_ev, prev_ev, oi_coda_b, oi_coda_e, P_ev_c);
        int D_hist = H + M_coda;
        float *d_Pt, *d_Pe, *d_XHt, *d_XHe;
        CK(cudaMalloc(&d_Pt, P_tr_c.size() * sizeof(float)));
        CK(cudaMalloc(&d_Pe, P_ev_c.size() * sizeof(float)));
        CK(cudaMalloc(&d_XHt, (size_t) N_tr * D_hist * sizeof(float)));
        CK(cudaMalloc(&d_XHe, (size_t) N_ev * D_hist * sizeof(float)));
        CK(cudaMemcpy(d_Pt, P_tr_c.data(), P_tr_c.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Pe, P_ev_c.data(), P_ev_c.size() * sizeof(float), cudaMemcpyHostToDevice));
        extract_tap_rmsnorm(steps_tr, x_tr, 0, d_X_tr);
        extract_tap_rmsnorm(steps_ev, x_ev, 0, d_X_ev);
        CK(cudaMemcpy2D(d_XHt, (size_t) D_hist * sizeof(float), d_X_tr, (size_t) D_bias * sizeof(float), (size_t) H * sizeof(float), N_tr, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy2D(d_XHt + H, (size_t) D_hist * sizeof(float), d_Pt, (size_t) M_coda * sizeof(float), (size_t) M_coda * sizeof(float), N_tr, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy2D(d_XHe, (size_t) D_hist * sizeof(float), d_X_ev, (size_t) D_bias * sizeof(float), (size_t) H * sizeof(float), N_ev, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy2D(d_XHe + H, (size_t) D_hist * sizeof(float), d_Pe, (size_t) M_coda * sizeof(float), (size_t) M_coda * sizeof(float), N_ev, cudaMemcpyDeviceToDevice));
        auto hcoda = run_bce_model(cublas, d_XHt, d_Y_tr_bin, N_tr, d_XHe, N_ev,
                                   D_hist, 128, M_coda, steps_ev, y_ev, oi_coda_b, oi_coda_e,
                                   req_ids_tr.data(), 1.5e-3f, 3e-2f, 0.25f, 1.0f, 50, false);
        print_row("Exported Coda Small128H tap0", hcoda.eval_m, true);

        std::vector<int> px_tr, py_tr, pp_tr, px_ev, py_ev, pp_ev;
        build_pairs(steps_tr, false, px_tr, py_tr, pp_tr);
        build_pairs(steps_ev, false, px_ev, py_ev, pp_ev);
        int PN_tr = (int) px_tr.size(), PN_ev = (int) px_ev.size();
        std::vector<int> preq_ids_tr(PN_tr);
        for (int i = 0; i < PN_tr; ++i) preq_ids_tr[i] = steps_tr[px_tr[i]].req_id;
        std::vector<float> pY_tr_b, P_tr_p, P_ev_p;
        build_targets(steps_tr, py_tr, 0, 6, true, pY_tr_b);
        build_prev_route_feats(steps_tr, pp_tr, 0, 6, P_tr_p);
        build_prev_route_feats(steps_ev, pp_ev, 0, 6, P_ev_p);
        CK(cudaMemcpy(d_Y_tr_bin, pY_tr_b.data(), pY_tr_b.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Pt, P_tr_p.data(), P_tr_p.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_Pe, P_ev_p.data(), P_ev_p.size() * sizeof(float), cudaMemcpyHostToDevice));
        extract_tap_rmsnorm(steps_tr, px_tr, 6, d_X_tr);
        extract_tap_rmsnorm(steps_ev, px_ev, 6, d_X_ev);
        CK(cudaMemcpy2D(d_XHt, (size_t) D_hist * sizeof(float), d_X_tr, (size_t) D_bias * sizeof(float), (size_t) H * sizeof(float), PN_tr, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy2D(d_XHt + H, (size_t) D_hist * sizeof(float), d_Pt, (size_t) M_coda * sizeof(float), (size_t) M_coda * sizeof(float), PN_tr, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy2D(d_XHe, (size_t) D_hist * sizeof(float), d_X_ev, (size_t) D_bias * sizeof(float), (size_t) H * sizeof(float), PN_ev, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy2D(d_XHe + H, (size_t) D_hist * sizeof(float), d_Pe, (size_t) M_coda * sizeof(float), (size_t) M_coda * sizeof(float), PN_ev, cudaMemcpyDeviceToDevice));
        auto hpre = run_bce_model(cublas, d_XHt, d_Y_tr_bin, PN_tr, d_XHe, PN_ev,
                                  D_hist, 128, M_coda, steps_ev, py_ev, 0, 6,
                                  preq_ids_tr.data(), 1.5e-3f, 3e-2f, 0.25f, 1.0f, 50, false);
        print_row("Exported Pre  Small128H tap6", hpre.eval_m, true);

        std::ofstream ef(export_path, std::ios::binary);
        struct Header { uint32_t magic, ver, d_in, k_hid, m_out; } hdr = {0x314f3249u, 1u, (uint32_t) D_hist, 128u, (uint32_t) M_coda};
        ef.write((const char *) &hdr, sizeof(hdr));
        for (const auto * nr : {&hcoda, &hpre}) {
            ef.write((const char *) nr->w1_h.data(), nr->w1_h.size() * 2);
            ef.write((const char *) nr->b1_h.data(), nr->b1_h.size() * 2);
            ef.write((const char *) nr->w2_h.data(), nr->w2_h.size() * 2);
            ef.write((const char *) nr->b2_h.data(), nr->b2_h.size() * 2);
        }
        std::printf("Wrote %zu bytes\n", (size_t) ef.tellp());
        return 0;
    }

    const char * tap_names[6] = {
        "tap0_L5_Prelude (~10.5ms)",
        "tap1_L17_Pass0  (~7.0ms)",
        "tap2_L11_Pass1  (~5.2ms)",
        "tap3_L17_Pass1  (~3.5ms)",
        "tap4_L11_Pass2  (~1.7ms)",
        "tap5_L17_Pass2  (~0.0ms)"
    };

    std::printf("\n=== EXPERIMENT 1: CODA (L18..23) BY TAP LEAD TIME (Ridge-Bin & Linear-BCE) ===\n");
    std::vector<float> best_coda_p0_lin, best_coda_p3_lin, best_coda_p3_mlp256, best_coda_p3_hist, best_coda_p4_lin;
    for (int t = 0; t < 6; ++t) {
        extract_tap_rmsnorm(steps_tr, x_tr, t, d_X_tr);
        extract_tap_rmsnorm(steps_ev, x_ev, t, d_X_ev);
        auto rr_rl = run_ridge_and_rrr(cublas, cusolver, d_X_tr, d_Y_tr_rl, N_tr, d_X_ev, N_ev,
                                       D_bias, M_coda, steps_ev, y_ev, oi_coda_b, oi_coda_e,
                                       req_ids_tr.data(), false, false);
        auto rr_bn = run_ridge_and_rrr(cublas, cusolver, d_X_tr, d_Y_tr_bin, N_tr, d_X_ev, N_ev,
                                       D_bias, M_coda, steps_ev, y_ev, oi_coda_b, oi_coda_e,
                                       req_ids_tr.data(), true, (t == 0 || t == 3));
        auto bce_l = run_bce_model(cublas, d_X_tr, d_Y_tr_bin, N_tr, d_X_ev, N_ev,
                                   D_bias, 0, M_coda, steps_ev, y_ev, oi_coda_b, oi_coda_e,
                                   req_ids_tr.data(), 2e-3f, 2e-2f, 0.0f, 1.0f, 40);

        char buf[64];
        std::snprintf(buf, sizeof(buf), "Ridge-RL  %s", tap_names[t]);
        print_row(buf, rr_rl.eval_m, false);
        std::snprintf(buf, sizeof(buf), "Ridge-Bin %s", tap_names[t]);
        print_row(buf, rr_bn.eval_m, true);
        std::snprintf(buf, sizeof(buf), "Lin-BCE   %s", tap_names[t]);
        print_row(buf, bce_l.eval_m, true);
        if (t == 0) best_coda_p0_lin = bce_l.eval_probs;
        if (t == 3) {
            std::printf("  -- Low-rank RRR sweep at tap3_L17_Pass1 --\n");
            for (auto & kv : rr_bn.rrr) {
                std::snprintf(buf, sizeof(buf), "  RRR rank=%-3d (%4.0f KiB)", kv.first,
                              2.0 * (D_bias * kv.first + kv.first * M_coda) / 1024.0);
                print_row(buf, kv.second, true);
            }
            best_coda_p3_lin = bce_l.eval_probs;
        }
        if (t == 4) {
            best_coda_p4_lin = bce_l.eval_probs;
        }
    }

    // Compare ResMLP capacities and History fusion at tap0 (~10.5ms), tap3 (~3.5ms) & tap4 (~1.75ms)
    std::printf("\n=== EXPERIMENT 2: ResMLP & HISTORY COMPARISON FOR CODA AT TAP 0 (~10.5ms), TAP 3 (~3.5ms), TAP 4 (~1.75ms) ===\n");
    std::vector<float> P_tr_coda, P_ev_coda;
    build_prev_route_feats(steps_tr, prev_tr, oi_coda_b, oi_coda_e, P_tr_coda);
    build_prev_route_feats(steps_ev, prev_ev, oi_coda_b, oi_coda_e, P_ev_coda);

    float *d_P_tr, *d_P_ev, *d_XH_tr, *d_XH_ev;
    CK(cudaMalloc(&d_P_tr, P_tr_coda.size() * sizeof(float)));
    CK(cudaMalloc(&d_P_ev, P_ev_coda.size() * sizeof(float)));
    CK(cudaMemcpy(d_P_tr, P_tr_coda.data(), P_tr_coda.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_P_ev, P_ev_coda.data(), P_ev_coda.size() * sizeof(float), cudaMemcpyHostToDevice));

    int D_hist = H + M_coda;
    CK(cudaMalloc(&d_XH_tr, (size_t) N_tr * D_hist * sizeof(float)));
    CK(cudaMalloc(&d_XH_ev, (size_t) N_ev * D_hist * sizeof(float)));

    auto mlp_hist_only = run_bce_model(cublas, d_P_tr, d_Y_tr_bin, N_tr, d_P_ev, N_ev,
                                       M_coda, 128, M_coda, steps_ev, y_ev, oi_coda_b, oi_coda_e,
                                       req_ids_tr.data(), 3e-3f, 3e-2f, 0.25f, 1.0f, 40);
    print_row("HistOnly ResMLP-128", mlp_hist_only.eval_m, true);

    std::vector<float> best_coda_p0_mlp256, best_coda_p0_hist, best_coda_p0_small;
    for (int t : {0, 3, 4}) {
        extract_tap_rmsnorm(steps_tr, x_tr, t, d_X_tr);
        extract_tap_rmsnorm(steps_ev, x_ev, t, d_X_ev);
        auto m64 = run_bce_model(cublas, d_X_tr, d_Y_tr_bin, N_tr, d_X_ev, N_ev,
                                 D_bias, 64, M_coda, steps_ev, y_ev, oi_coda_b, oi_coda_e,
                                 req_ids_tr.data(), 2e-3f, 3e-2f, 0.25f, 1.0f, 45);
        auto m128 = run_bce_model(cublas, d_X_tr, d_Y_tr_bin, N_tr, d_X_ev, N_ev,
                                  D_bias, 128, M_coda, steps_ev, y_ev, oi_coda_b, oi_coda_e,
                                  req_ids_tr.data(), 2e-3f, 3e-2f, 0.25f, 1.0f, 45);
        auto m256 = run_bce_model(cublas, d_X_tr, d_Y_tr_bin, N_tr, d_X_ev, N_ev,
                                  D_bias, 256, M_coda, steps_ev, y_ev, oi_coda_b, oi_coda_e,
                                  req_ids_tr.data(), 1.5e-3f, 4e-2f, 0.30f, 1.0f, 45);
        CK(cudaMemcpy2D(d_XH_tr, (size_t) D_hist * sizeof(float), d_X_tr, (size_t) D_bias * sizeof(float),
                        (size_t) H * sizeof(float), N_tr, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy2D(d_XH_tr + H, (size_t) D_hist * sizeof(float), d_P_tr, (size_t) M_coda * sizeof(float),
                        (size_t) M_coda * sizeof(float), N_tr, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy2D(d_XH_ev, (size_t) D_hist * sizeof(float), d_X_ev, (size_t) D_bias * sizeof(float),
                        (size_t) H * sizeof(float), N_ev, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy2D(d_XH_ev + H, (size_t) D_hist * sizeof(float), d_P_ev, (size_t) M_coda * sizeof(float),
                        (size_t) M_coda * sizeof(float), N_ev, cudaMemcpyDeviceToDevice));
        auto m256h = run_bce_model(cublas, d_XH_tr, d_Y_tr_bin, N_tr, d_XH_ev, N_ev,
                                   D_hist, 256, M_coda, steps_ev, y_ev, oi_coda_b, oi_coda_e,
                                   req_ids_tr.data(), 1.5e-3f, 4e-2f, 0.30f, 1.0f, 45);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "ResMLP-64  tap%d", t); print_row(buf, m64.eval_m, true);
        std::snprintf(buf, sizeof(buf), "ResMLP-128 tap%d", t); print_row(buf, m128.eval_m, true);
        std::snprintf(buf, sizeof(buf), "ResMLP-256 tap%d", t); print_row(buf, m256.eval_m, true);
        std::snprintf(buf, sizeof(buf), "ResMLP-256+Hist tap%d", t); print_row(buf, m256h.eval_m, true);
        if (t == 0) {
            // Also test zero-Wres pure low-VRAM MLP-128+Hist (0.94 MiB FP16 weights)
            auto m128h_nores = run_bce_model(cublas, d_XH_tr, d_Y_tr_bin, N_tr, d_XH_ev, N_ev,
                                             D_hist, 128, M_coda, steps_ev, y_ev, oi_coda_b, oi_coda_e,
                                             req_ids_tr.data(), 1.5e-3f, 3e-2f, 0.25f, 1.0f, 50, false);
            print_row("MLP-128+Hist(noWres) tap0", m128h_nores.eval_m, true);
            best_coda_p0_small = m128h_nores.eval_probs;
            best_coda_p0_mlp256 = m256.eval_probs;
            best_coda_p0_hist = m256h.eval_probs;
        } else if (t == 3) {
            best_coda_p3_mlp256 = m256.eval_probs;
            best_coda_p3_hist = m256h.eval_probs;
        } else {
            save_bin(data_dir + "/eval_probs_coda_tap4_mlp256.bin", m256.eval_probs);
        }
    }
    save_bin(data_dir + "/eval_probs_coda_tap0_small.bin", best_coda_p0_small);
    save_bin(data_dir + "/eval_probs_coda_tap0_lin.bin", best_coda_p0_lin);
    save_bin(data_dir + "/eval_probs_coda_tap0_mlp256.bin", best_coda_p0_mlp256);
    save_bin(data_dir + "/eval_probs_coda_tap0_hist.bin", best_coda_p0_hist);
    save_bin(data_dir + "/eval_probs_coda_tap3_lin.bin", best_coda_p3_lin);
    save_bin(data_dir + "/eval_probs_coda_tap3_mlp256.bin", best_coda_p3_mlp256);
    save_bin(data_dir + "/eval_probs_coda_tap3_hist.bin", best_coda_p3_hist);
    save_bin(data_dir + "/eval_probs_coda_tap4_lin.bin", best_coda_p4_lin);

    // Experiment 3: Next-token Prelude (t+1, oi=0..5, L0..5) from tap6 (pre-unembed, ~2.53ms lead)
    std::printf("\n=== EXPERIMENT 3: NEXT-TOKEN PRELUDE (t+1, L0..5) FROM PRE-UNEMBED (tap6) ===\n");
    std::vector<int> px_tr, py_tr, pp_tr, px_ev, py_ev, pp_ev;
    build_pairs(steps_tr, false, px_tr, py_tr, pp_tr);
    build_pairs(steps_ev, false, px_ev, py_ev, pp_ev);
    int PN_tr = (int) px_tr.size(), PN_ev = (int) px_ev.size();
    std::vector<int> preq_ids_tr(PN_tr);
    for (int i = 0; i < PN_tr; ++i) preq_ids_tr[i] = steps_tr[px_tr[i]].req_id;

    std::vector<float> pY_tr_bin_host, P_tr_pre, P_ev_pre;
    build_targets(steps_tr, py_tr, 0, 6, true, pY_tr_bin_host);
    build_prev_route_feats(steps_tr, pp_tr, 0, 6, P_tr_pre);
    build_prev_route_feats(steps_ev, pp_ev, 0, 6, P_ev_pre);
    CK(cudaMemcpy(d_Y_tr_bin, pY_tr_bin_host.data(), pY_tr_bin_host.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_P_tr, P_tr_pre.data(), P_tr_pre.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_P_ev, P_ev_pre.data(), P_ev_pre.size() * sizeof(float), cudaMemcpyHostToDevice));
    extract_tap_rmsnorm(steps_tr, px_tr, 6, d_X_tr);
    extract_tap_rmsnorm(steps_ev, px_ev, 6, d_X_ev);
    CK(cudaMemcpy2D(d_XH_tr, (size_t) D_hist * sizeof(float), d_X_tr, (size_t) D_bias * sizeof(float),
                    (size_t) H * sizeof(float), PN_tr, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy2D(d_XH_tr + H, (size_t) D_hist * sizeof(float), d_P_tr, (size_t) M_coda * sizeof(float),
                    (size_t) M_coda * sizeof(float), PN_tr, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy2D(d_XH_ev, (size_t) D_hist * sizeof(float), d_X_ev, (size_t) D_bias * sizeof(float),
                    (size_t) H * sizeof(float), PN_ev, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy2D(d_XH_ev + H, (size_t) D_hist * sizeof(float), d_P_ev, (size_t) M_coda * sizeof(float),
                    (size_t) M_coda * sizeof(float), PN_ev, cudaMemcpyDeviceToDevice));

    auto p_lin = run_bce_model(cublas, d_X_tr, d_Y_tr_bin, PN_tr, d_X_ev, PN_ev,
                               D_bias, 0, M_coda, steps_ev, py_ev, 0, 6,
                               preq_ids_tr.data(), 2e-3f, 2e-2f, 0.0f, 1.0f, 40);
    auto p_mlp = run_bce_model(cublas, d_X_tr, d_Y_tr_bin, PN_tr, d_X_ev, PN_ev,
                               D_bias, 256, M_coda, steps_ev, py_ev, 0, 6,
                               preq_ids_tr.data(), 1.5e-3f, 4e-2f, 0.30f, 1.0f, 45);
    auto p_hist = run_bce_model(cublas, d_XH_tr, d_Y_tr_bin, PN_tr, d_XH_ev, PN_ev,
                                D_hist, 256, M_coda, steps_ev, py_ev, 0, 6,
                                preq_ids_tr.data(), 1.5e-3f, 4e-2f, 0.30f, 1.0f, 45);
    auto p_small = run_bce_model(cublas, d_XH_tr, d_Y_tr_bin, PN_tr, d_XH_ev, PN_ev,
                                 D_hist, 128, M_coda, steps_ev, py_ev, 0, 6,
                                 preq_ids_tr.data(), 1.5e-3f, 3e-2f, 0.25f, 1.0f, 50, false);
    print_row("Lin-BCE     tap6 -> next Pre", p_lin.eval_m, true);
    print_row("ResMLP-256  tap6 -> next Pre", p_mlp.eval_m, true);
    print_row("ResMLP256+H tap6 -> next Pre", p_hist.eval_m, true);
    print_row("MLP128+H(noR) tap6->next Pre", p_small.eval_m, true);
    save_bin(data_dir + "/eval_probs_prelude_tap6_mlp256.bin", p_mlp.eval_probs);
    save_bin(data_dir + "/eval_probs_prelude_tap6_hist.bin", p_hist.eval_probs);
    save_bin(data_dir + "/eval_probs_prelude_tap6_small.bin", p_small.eval_probs);
    save_bin(data_dir + "/eval_probs_prelude_tap6_lin.bin", p_lin.eval_probs);

    // Experiment 4: Per-domain breakdown on best_coda_p0_hist and p_hist
    std::printf("\n=== EXPERIMENT 4: DOMAIN BREAKDOWN (tap0 ResMLP-256+Hist Coda & tap6 ResMLP-256+Hist Prelude) ===\n");
    print_row("  Coda PROG (req 0..1)", eval_predictions(steps_ev, y_ev, best_coda_p0_hist.data(), 6, 12, true, 0, 1), true);
    print_row("  Coda REAS (req 2..3)", eval_predictions(steps_ev, y_ev, best_coda_p0_hist.data(), 6, 12, true, 2, 3), true);
    print_row("  Coda PROSE(req 4..5)", eval_predictions(steps_ev, y_ev, best_coda_p0_hist.data(), 6, 12, true, 4, 5), true);
    print_row("  Coda SESS (req 6)   ", eval_predictions(steps_ev, y_ev, best_coda_p0_hist.data(), 6, 12, true, 6, 6), true);
    print_row("  Pre  PROG (req 0..1)", eval_predictions(steps_ev, py_ev, p_hist.eval_probs.data(), 0, 6, true, 0, 1), true);
    print_row("  Pre  REAS (req 2..3)", eval_predictions(steps_ev, py_ev, p_hist.eval_probs.data(), 0, 6, true, 2, 3), true);
    print_row("  Pre  PROSE(req 4..5)", eval_predictions(steps_ev, py_ev, p_hist.eval_probs.data(), 0, 6, true, 4, 5), true);
    print_row("  Pre  SESS (req 6)   ", eval_predictions(steps_ev, py_ev, p_hist.eval_probs.data(), 0, 6, true, 6, 6), true);

    // Experiment 5: CUDA FP16 inference latency & VRAM microbenchmark
    std::printf("\n=== EXPERIMENT 5: CUDA FP16 PREDICTOR LATENCY & VRAM FOOTPRINT (batch=1) ===\n");
    struct ArchSpec { const char * name; int din; int k; int m; };
    ArchSpec specs[7] = {
        {"LowRank r=32  (2304->32->768)",  2304,  32, 768},
        {"MLP-64       (2304->64->768)",  2304,  64, 768},
        {"MLP-128      (2304->128->768)", 2304, 128, 768},
        {"MLP-128+Hist (3072->128->768)", 3072, 128, 768},
        {"MLP-256      (2304->256->768)", 2304, 256, 768},
        {"MLP-256+Hist (3072->256->768)", 3072, 256, 768},
        {"Linear       (2304->768)",      2304,   0, 768},
    };
    for (auto & sp : specs) {
        double us = bench_fp16_predictor(cublas, sp.din, sp.k, sp.m);
        size_t params = (sp.k == 0) ? ((size_t) sp.din * sp.m + sp.m)
                                    : ((size_t) sp.din * sp.k + sp.k + (size_t) sp.k * sp.m + sp.m);
        double vram_mib = (double) params * 2.0 / (1024.0 * 1024.0);
        std::printf("%-32s | %6.2f us/tok | %7.3f MiB FP16 weights (%zu params)\n",
                    sp.name, us, vram_mib, params);
    }

    CK(cudaFree(d_X_tr)); CK(cudaFree(d_X_ev));
    CK(cudaFree(d_Y_tr_rl)); CK(cudaFree(d_Y_tr_bin));
    CK(cudaFree(d_P_tr)); CK(cudaFree(d_P_ev));
    CK(cudaFree(d_XH_tr)); CK(cudaFree(d_XH_ev));
    CUBLAS_CK(cublasDestroy(cublas));
    CUSOLVER_CK(cusolverDnDestroy(cusolver));
    return 0;
}
