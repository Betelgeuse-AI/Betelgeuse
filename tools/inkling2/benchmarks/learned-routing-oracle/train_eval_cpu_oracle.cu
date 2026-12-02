// Phase II.2 CPU INT8 vs GPU Small128H Oracle Trainer & INT8 Quantization Evaluator
// Trains on expanded train+train_extra (~12.2K tokens), evaluates strictly on held-out eval (3,321 tokens).
// Supports nonresident-focused + byte-cost-weighted + deadline-weighted BCE AND exact AVX-VNNI INT8 simulation.
// Compile:
//   nvcc -O3 -arch=sm_86 -std=c++17 tools/inkling2/benchmarks/learned-routing-oracle/train_eval_cpu_oracle.cu \
//        -lcublas -o ./train_eval_cpu_oracle

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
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

__global__ void k_gather_rows(const float * X_all, const int * idx, float * X_sub, int B, int D) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) B * D;
    if (tid < tot) {
        X_sub[tid] = X_all[(size_t) idx[tid / D] * D + (tid % D)];
    }
}

__global__ void k_add_bias_silu_dropout(float * H_act, float * H_pre, const float * bias, int B, int K,
                                        float keep_prob, uint64_t seed) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) B * K;
    if (tid < tot) {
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

__global__ void k_add_bias_only(float * Y, const float * bias, int B, int M) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < (size_t) B * M) Y[tid] += bias[tid % M];
}

__global__ void k_weighted_bce_grad(const float * logits, const float * target, const float * weight,
                                    float * grad, float * loss_out, int B, int M) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t) B * M;
    if (tid < tot) {
        float z = logits[tid];
        float y = target[tid];
        float w = weight[tid];
        float p = 1.0f / (1.0f + expf(-z));
        grad[tid] = w * (p - y) / (float) B;
        float log_sig = z >= 0.0f ? -log1pf(expf(-z)) : z - log1pf(expf(z));
        float log_1ms = z >= 0.0f ? -z - log1pf(expf(-z)) : -log1pf(expf(z));
        float l = -w * (y * log_sig + (1.0f - y) * log_1ms);
        atomicAdd(loss_out, l / (float) tot);
    }
}

__global__ void k_silu_bwd(float * dH, const float * H_pre, const float * H_act, int B, int K, float keep_prob) {
    size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < (size_t) B * K) {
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
        m[i] = mi; v[i] = vi;
        float mhat = mi / bc1, vhat = vi / bc2;
        w[i] = w[i] * (1.0f - lr * wd) - lr * mhat / (sqrtf(vhat) + 1e-8f);
    }
}

// Quantize row-major matrix W[rows, cols] to symmetric per-row INT8 + dequantized FP32 (for exact GPU eval of INT8 weights)
static void quantize_weight_i8_sim(const float * W_host, std::vector<int8_t> & q, std::vector<float> & scale,
                                   std::vector<float> & W_deq, int rows, int cols) {
    q.resize((size_t) rows * cols);
    scale.resize(rows);
    W_deq.resize((size_t) rows * cols);
    for (int r = 0; r < rows; ++r) {
        const float * row = W_host + (size_t) r * cols;
        float amax = 1e-8f;
        for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(row[c]));
        float s = amax / 127.0f;
        float inv_s = 127.0f / amax;
        scale[r] = s;
        for (int c = 0; c < cols; ++c) {
            int iv = (int) std::lrintf(row[c] * inv_s);
            iv = std::max(-127, std::min(127, iv));
            q[(size_t) r * cols + c] = (int8_t) iv;
            W_deq[(size_t) r * cols + c] = (float) iv * s;
        }
    }
}

// Symmetric per-token 8-bit activation quantization simulation matching AVX-VNNI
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
        float q = rintf(fminf(127.0f, fmaxf(-127.0f, row[i] * inv_s)));
        row[i] = q * s;
    }
}

__global__ void k_sigmoid(const float * z, float * p, size_t tot) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tot) p[i] = 1.0f / (1.0f + expf(-z[i]));
}

static std::vector<OracleStep> load_traj(const std::string & path, int req_offset = 0) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "Failed to open %s\n", path.c_str()); std::exit(1); }
    size_t sz = (size_t) f.tellg();
    if (sz % sizeof(OracleStep) != 0) { std::fprintf(stderr, "Bad size %zu\n", sz); std::exit(1); }
    std::vector<OracleStep> v(sz / sizeof(OracleStep));
    f.seekg(0);
    f.read((char *) v.data(), sz);
    if (req_offset != 0) {
        for (auto & s : v) s.req_id += req_offset;
    }
    return v;
}

struct Metrics {
    double top8_recall = 0.0, miss_tot = 0.0;
    double miss_rec_k[3] = {}, bprec_k[3] = {};
    double miss_rec_tau[4] = {}, bprec_tau[4] = {}, mb_tok_tau[4] = {};
};

static Metrics eval_predictions(const std::vector<OracleStep> & steps, const std::vector<int> & sample_idx,
                                const float * preds, int oi_begin, int oi_end) {
    int NL_t = oi_end - oi_begin, M = NL_t * NE;
    double top8_hit = 0, top8_cnt = 0, miss_cnt = 0;
    double kh[3] = {}, kpb[3] = {}, kub[3] = {};
    const double taus[4] = {0.25, 0.30, 0.35, 0.40};
    double th[4] = {}, tpb[4] = {}, tub[4] = {};
    double tok_cnt = (double) sample_idx.size();
    std::vector<int> ord(NE);
    for (int n = 0; n < (int) sample_idx.size(); ++n) {
        const OracleStep & s = steps[sample_idx[n]];
        const float * row = preds + (size_t) n * M;
        for (int li = 0; li < NL_t; ++li) {
            int oi = oi_begin + li, vis = outer_visit(oi);
            uint64_t eb = outer_bytes(oi);
            const float * sc = row + li * NE;
            bool is_sel[NE] = {}, is_res[NE] = {};
            for (int k = 0; k < TOPK; ++k) is_sel[s.ids[vis][k]] = true;
            for (int e = 0; e < NE; ++e) {
                is_res[e] = is_resident(s, oi, e);
                if (is_sel[e] && !is_res[e]) miss_cnt += 1.0;
            }
            std::iota(ord.begin(), ord.end(), 0);
            std::partial_sort(ord.begin(), ord.begin() + TOPK, ord.end(), [&](int a, int b) { return sc[a] > sc[b]; });
            for (int k = 0; k < TOPK; ++k) if (is_sel[ord[k]]) top8_hit += 1.0;
            top8_cnt += TOPK;

            std::vector<int> nonres;
            nonres.reserve(NE);
            for (int e = 0; e < NE; ++e) if (!is_res[e]) nonres.push_back(e);
            int kmax = std::min((int) nonres.size(), 4);
            std::partial_sort(nonres.begin(), nonres.begin() + kmax, nonres.end(),
                              [&](int a, int b) { return sc[a] > sc[b]; });
            int ks[3] = {1, 2, 4};
            for (int ki = 0; ki < 3; ++ki) {
                int K = std::min(ks[ki], (int) nonres.size()), hits = 0;
                for (int i = 0; i < K; ++i) if (is_sel[nonres[i]]) hits++;
                kh[ki] += hits; kpb[ki] += (double) K * eb; kub[ki] += (double) hits * eb;
            }
            for (int ti = 0; ti < 4; ++ti) {
                for (int e : nonres) {
                    if (sc[e] >= taus[ti]) {
                        tpb[ti] += (double) eb;
                        if (is_sel[e]) { th[ti] += 1.0; tub[ti] += (double) eb; }
                    }
                }
            }
        }
    }
    Metrics out;
    out.top8_recall = top8_hit / std::max(1.0, top8_cnt);
    out.miss_tot = miss_cnt / std::max(1.0, tok_cnt);
    for (int i = 0; i < 3; ++i) {
        out.miss_rec_k[i] = kh[i] / std::max(1.0, miss_cnt);
        out.bprec_k[i] = kub[i] / std::max(1.0, kpb[i]);
    }
    for (int i = 0; i < 4; ++i) {
        out.miss_rec_tau[i] = th[i] / std::max(1.0, miss_cnt);
        out.bprec_tau[i] = tpb[i] > 0.0 ? tub[i] / tpb[i] : 0.0;
        out.mb_tok_tau[i] = tpb[i] / (1e6 * std::max(1.0, tok_cnt));
    }
    return out;
}

static void build_pairs(const std::vector<OracleStep> & steps, bool same_token,
                        std::vector<int> & x_idx, std::vector<int> & y_idx, std::vector<int> & prev_idx) {
    x_idx.clear(); y_idx.clear(); prev_idx.clear();
    for (int i = 0; i < (int) steps.size(); ++i) {
        if (same_token) {
            int p = (i > 0 && steps[i - 1].req_id == steps[i].req_id && steps[i - 1].pos + 1 == steps[i].pos) ? (i - 1) : -1;
            x_idx.push_back(i); y_idx.push_back(i); prev_idx.push_back(p);
        } else if (i + 1 < (int) steps.size() && steps[i + 1].req_id == steps[i].req_id && steps[i].pos + 1 == steps[i + 1].pos) {
            x_idx.push_back(i); y_idx.push_back(i + 1); prev_idx.push_back(i);
        }
    }
}

// Build binary targets AND task-specific sample weights (miss focus, MXFP8 byte cost, layer urgency)
static void build_targets_and_weights(const std::vector<OracleStep> & steps, const std::vector<int> & y_idx,
                                      int oi_begin, int oi_end, bool task_weighted,
                                      std::vector<float> & Y_host, std::vector<float> & W_host) {
    int N = (int) y_idx.size(), NL_t = oi_end - oi_begin, M = NL_t * NE;
    Y_host.assign((size_t) N * M, 0.0f);
    W_host.assign((size_t) N * M, 1.0f);
    for (int n = 0; n < N; ++n) {
        const OracleStep & s = steps[y_idx[n]];
        float * yrow = Y_host.data() + (size_t) n * M;
        float * wrow = W_host.data() + (size_t) n * M;
        for (int li = 0; li < NL_t; ++li) {
            int oi = oi_begin + li, vis = outer_visit(oi);
            for (int k = 0; k < TOPK; ++k) yrow[li * NE + s.ids[vis][k]] = 1.0f;
            if (task_weighted) {
                // Nonresident loss emphasis (2.8x on ~res) + byte-cost penalty on expensive 8.21 MB MXFP8 negatives (1.75x) + slight earlier-layer urgency
                float deadline_w = 1.0f + 0.15f * (float) (NL_t - 1 - li) / (float) std::max(1, NL_t - 1);
                float byte_neg = (oi >= 8) ? 1.75f : 1.0f;
                for (int e = 0; e < NE; ++e) {
                    bool res = is_resident(s, oi, e);
                    float w = res ? 0.50f : 2.80f;
                    if (!res && yrow[li * NE + e] < 0.5f) w *= byte_neg;
                    wrow[li * NE + e] = w * deadline_w;
                }
            }
        }
    }
}

static void build_prev_route_feats(const std::vector<OracleStep> & steps, const std::vector<int> & prev_idx,
                                   int oi_begin, int oi_end, std::vector<float> & P_host) {
    int N = (int) prev_idx.size(), NL_t = oi_end - oi_begin, F = NL_t * NE;
    P_host.assign((size_t) N * F, 0.0f);
    for (int n = 0; n < N; ++n) {
        int pi = prev_idx[n];
        if (pi < 0) continue;
        const OracleStep & s = steps[pi];
        float * row = P_host.data() + (size_t) n * F;
        for (int li = 0; li < NL_t; ++li) {
            int oi = oi_begin + li, vis = outer_visit(oi);
            for (int k = 0; k < TOPK; ++k) row[li * NE + s.ids[vis][k]] = 1.0f;
        }
    }
}

static void extract_tap_rmsnorm_hist(const std::vector<OracleStep> & steps, const std::vector<int> & x_idx,
                                     const std::vector<float> & P_host, int tap, float * d_XH_out) {
    int N = (int) x_idx.size();
    int D_hist = H + 6 * NE;
    std::vector<uint16_t> h_raw((size_t) N * H);
    for (int n = 0; n < N; ++n) {
        std::memcpy(h_raw.data() + (size_t) n * H, steps[x_idx[n]].h[tap], (size_t) H * sizeof(uint16_t));
    }
    uint16_t * d_raw = nullptr;
    float * d_norm = nullptr, * d_P = nullptr;
    CK(cudaMalloc(&d_raw, (size_t) N * H * sizeof(uint16_t)));
    CK(cudaMalloc(&d_norm, (size_t) N * (H + 1) * sizeof(float)));
    CK(cudaMalloc(&d_P, P_host.size() * sizeof(float)));
    CK(cudaMemcpy(d_raw, h_raw.data(), (size_t) N * H * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_P, P_host.data(), P_host.size() * sizeof(float), cudaMemcpyHostToDevice));
    k_rmsnorm_bias<<<N, 256>>>(d_raw, d_norm, N, H);
    CK(cudaMemcpy2D(d_XH_out, (size_t) D_hist * sizeof(float), d_norm, (size_t) (H + 1) * sizeof(float),
                    (size_t) H * sizeof(float), N, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy2D(d_XH_out + H, (size_t) D_hist * sizeof(float), d_P, (size_t) (6 * NE) * sizeof(float),
                    (size_t) (6 * NE) * sizeof(float), N, cudaMemcpyDeviceToDevice));
    CK(cudaFree(d_raw)); CK(cudaFree(d_norm)); CK(cudaFree(d_P));
}

// Balanced internal validation across domains covering both original and extra train prompts
static inline bool is_val_req(int req_id) {
    return req_id == 3 || req_id == 6 || req_id == 9 || req_id == 13 || req_id == 17 || req_id == 21;
}

struct EvalPair {
    Metrics m_fp32, m_int8;
    std::vector<float> probs_fp32, probs_int8;
};

static EvalPair train_and_quant_eval(cublasHandle_t cublas,
                                     const float * d_X_tr, const float * d_Y_tr, const float * d_W_tr, int N_tr,
                                     const float * d_X_ev, int N_ev, int D_in, int K, int r_skip, int M,
                                     const std::vector<OracleStep> & steps_ev, const std::vector<int> & y_idx_ev,
                                     int oi_begin, int oi_end, const int * req_ids_tr,
                                     float lr, float wd, float drop_p, int max_epochs) {
    std::vector<int> tr_ids, va_ids;
    for (int i = 0; i < N_tr; ++i) {
        if (is_val_req(req_ids_tr[i])) va_ids.push_back(i);
        else tr_ids.push_back(i);
    }

    auto run_train = [&](const std::vector<int> & pool, int N_val, const int * d_va_idx,
                         int epochs, int * best_ep_out,
                         float * & d_W1, float * & d_b1, float * & d_W2, float * & d_b2,
                         float * & d_U, float * & d_V, float * & d_Wres) {
        std::mt19937 rng(42);
        auto rand_vec = [&](int n, float scale) {
            std::normal_distribution<float> nd(0.0f, scale);
            std::vector<float> v(n);
            for (float & x : v) x = nd(rng);
            return v;
        };

        int szW1 = K * D_in, szW2 = M * K;
        CK(cudaMalloc(&d_W1, szW1 * sizeof(float))); CK(cudaMalloc(&d_b1, K * sizeof(float)));
        CK(cudaMalloc(&d_W2, szW2 * sizeof(float))); CK(cudaMalloc(&d_b2, M * sizeof(float)));
        float *d_gW1, *d_gb1, *d_mW1, *d_vW1, *d_mb1, *d_vb1;
        float *d_gW2, *d_gb2, *d_mW2, *d_vW2, *d_mb2, *d_vb2;
        CK(cudaMalloc(&d_gW1, szW1 * 4)); CK(cudaMalloc(&d_mW1, szW1 * 4)); CK(cudaMalloc(&d_vW1, szW1 * 4));
        CK(cudaMalloc(&d_gb1, K * 4)); CK(cudaMalloc(&d_mb1, K * 4)); CK(cudaMalloc(&d_vb1, K * 4));
        CK(cudaMalloc(&d_gW2, szW2 * 4)); CK(cudaMalloc(&d_mW2, szW2 * 4)); CK(cudaMalloc(&d_vW2, szW2 * 4));
        CK(cudaMalloc(&d_gb2, M * 4)); CK(cudaMalloc(&d_mb2, M * 4)); CK(cudaMalloc(&d_vb2, M * 4));
        CK(cudaMemset(d_mW1, 0, szW1 * 4)); CK(cudaMemset(d_vW1, 0, szW1 * 4));
        CK(cudaMemset(d_mb1, 0, K * 4)); CK(cudaMemset(d_vb1, 0, K * 4)); CK(cudaMemset(d_b1, 0, K * 4));
        CK(cudaMemset(d_mW2, 0, szW2 * 4)); CK(cudaMemset(d_vW2, 0, szW2 * 4));
        CK(cudaMemset(d_mb2, 0, M * 4)); CK(cudaMemset(d_vb2, 0, M * 4)); CK(cudaMemset(d_b2, 0, M * 4));
        {
            auto v1 = rand_vec(szW1, sqrtf(2.0f / (float) D_in));
            auto v2 = rand_vec(szW2, sqrtf(0.5f / (float) K));
            CK(cudaMemcpy(d_W1, v1.data(), szW1 * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_W2, v2.data(), szW2 * 4, cudaMemcpyHostToDevice));
        }

        d_U = nullptr; d_V = nullptr; d_Wres = nullptr;
        float *d_gU = nullptr, *d_mU = nullptr, *d_vU = nullptr, *d_gV = nullptr, *d_mV = nullptr, *d_vV = nullptr;
        float *d_gWr = nullptr, *d_mWr = nullptr, *d_vWr = nullptr;
        if (r_skip == D_in) {
            int sz = M * D_in;
            CK(cudaMalloc(&d_Wres, sz * 4)); CK(cudaMalloc(&d_gWr, sz * 4)); CK(cudaMalloc(&d_mWr, sz * 4)); CK(cudaMalloc(&d_vWr, sz * 4));
            CK(cudaMemset(d_Wres, 0, sz * 4)); CK(cudaMemset(d_mWr, 0, sz * 4)); CK(cudaMemset(d_vWr, 0, sz * 4));
        } else if (r_skip > 0) {
            int szU = r_skip * D_in, szV = M * r_skip;
            CK(cudaMalloc(&d_U, szU * 4)); CK(cudaMalloc(&d_gU, szU * 4)); CK(cudaMalloc(&d_mU, szU * 4)); CK(cudaMalloc(&d_vU, szU * 4));
            CK(cudaMalloc(&d_V, szV * 4)); CK(cudaMalloc(&d_gV, szV * 4)); CK(cudaMalloc(&d_mV, szV * 4)); CK(cudaMalloc(&d_vV, szV * 4));
            CK(cudaMemset(d_mU, 0, szU * 4)); CK(cudaMemset(d_vU, 0, szU * 4));
            CK(cudaMemset(d_mV, 0, szV * 4)); CK(cudaMemset(d_vV, 0, szV * 4));
            auto vu = rand_vec(szU, sqrtf(1.0f / (float) D_in));
            CK(cudaMemcpy(d_U, vu.data(), szU * 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(d_V, 0, szV * 4));
        }

        const int BS = 256;
        int maxB = std::max(BS, N_val);
        int * d_bidx = nullptr;
        float *d_Xb, *d_Yb, *d_Wb, *d_H, *d_Hp, *d_dH, *d_S = nullptr, *d_dS = nullptr, *d_Z, *d_dZ, *d_loss;
        CK(cudaMalloc(&d_bidx, maxB * 4));
        CK(cudaMalloc(&d_Xb, (size_t) maxB * D_in * 4));
        CK(cudaMalloc(&d_Yb, (size_t) maxB * M * 4));
        CK(cudaMalloc(&d_Wb, (size_t) maxB * M * 4));
        CK(cudaMalloc(&d_H, (size_t) maxB * K * 4));
        CK(cudaMalloc(&d_Hp, (size_t) maxB * K * 4));
        CK(cudaMalloc(&d_dH, (size_t) maxB * K * 4));
        CK(cudaMalloc(&d_Z, (size_t) maxB * M * 4));
        CK(cudaMalloc(&d_dZ, (size_t) maxB * M * 4));
        CK(cudaMalloc(&d_loss, 4));
        if (d_U) {
            CK(cudaMalloc(&d_S, (size_t) maxB * r_skip * 4));
            CK(cudaMalloc(&d_dS, (size_t) maxB * r_skip * 4));
        }

        float one = 1.0f, zero = 0.0f;
        int step = 0, tot_steps = epochs * (((int) pool.size() + BS - 1) / BS);
        float best_val = 1e30f; int best_ep = epochs;
        std::vector<int> perm = pool;

        for (int ep = 1; ep <= epochs; ++ep) {
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int start = 0; start < (int) perm.size(); start += BS) {
                int B = std::min(BS, (int) perm.size() - start);
                step++;
                float cur_lr = lr * 0.5f * (1.0f + cosf(3.14159265f * (float) step / (float) std::max(1, tot_steps)));
                CK(cudaMemcpy(d_bidx, perm.data() + start, B * 4, cudaMemcpyHostToDevice));
                k_gather_rows<<<((size_t) B * D_in + 255) / 256, 256>>>(d_X_tr, d_bidx, d_Xb, B, D_in);
                k_gather_rows<<<((size_t) B * M + 255) / 256, 256>>>(d_Y_tr, d_bidx, d_Yb, B, M);
                k_gather_rows<<<((size_t) B * M + 255) / 256, 256>>>(d_W_tr, d_bidx, d_Wb, B, M);

                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, K, B, D_in, &one, d_W1, D_in, d_Xb, D_in, &zero, d_H, K));
                k_add_bias_silu_dropout<<<((size_t) B * K + 255) / 256, 256>>>(d_H, d_Hp, d_b1, B, K, 1.0f - drop_p, (uint64_t) step * 999983ULL);
                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, B, K, &one, d_W2, K, d_H, K, &zero, d_Z, M));
                if (d_Wres) {
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, B, D_in, &one, d_Wres, D_in, d_Xb, D_in, &one, d_Z, M));
                } else if (d_U) {
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, r_skip, B, D_in, &one, d_U, D_in, d_Xb, D_in, &zero, d_S, r_skip));
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, B, r_skip, &one, d_V, r_skip, d_S, r_skip, &one, d_Z, M));
                }
                k_add_bias_only<<<((size_t) B * M + 255) / 256, 256>>>(d_Z, d_b2, B, M);
                CK(cudaMemset(d_loss, 0, 4));
                k_weighted_bce_grad<<<((size_t) B * M + 255) / 256, 256>>>(d_Z, d_Yb, d_Wb, d_dZ, d_loss, B, M);

                if (d_Wres) {
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, D_in, M, B, &one, d_Xb, D_in, d_dZ, M, &zero, d_gWr, D_in));
                } else if (d_U) {
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, r_skip, M, B, &one, d_S, r_skip, d_dZ, M, &zero, d_gV, r_skip));
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, r_skip, B, M, &one, d_V, r_skip, d_dZ, M, &zero, d_dS, r_skip));
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, D_in, r_skip, B, &one, d_Xb, D_in, d_dS, r_skip, &zero, d_gU, D_in));
                }
                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, K, M, B, &one, d_H, K, d_dZ, M, &zero, d_gW2, K));
                k_bias_grad<<<(M + 255) / 256, 256>>>(d_dZ, d_gb2, B, M);
                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, K, B, M, &one, d_W2, K, d_dZ, M, &zero, d_dH, K));
                k_silu_bwd<<<((size_t) B * K + 255) / 256, 256>>>(d_dH, d_Hp, d_H, B, K, 1.0f - drop_p);
                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, D_in, K, B, &one, d_Xb, D_in, d_dH, K, &zero, d_gW1, D_in));
                k_bias_grad<<<(K + 255) / 256, 256>>>(d_dH, d_gb1, B, K);

                float b1 = 0.9f, b2 = 0.999f;
                float bc1 = 1.0f - powf(b1, (float) step), bc2 = 1.0f - powf(b2, (float) step);
                k_adamw<<<(szW1 + 255) / 256, 256>>>(d_W1, d_gW1, d_mW1, d_vW1, szW1, cur_lr, wd, b1, b2, bc1, bc2);
                k_adamw<<<(K + 255) / 256, 256>>>(d_b1, d_gb1, d_mb1, d_vb1, K, cur_lr, 0.0f, b1, b2, bc1, bc2);
                k_adamw<<<(szW2 + 255) / 256, 256>>>(d_W2, d_gW2, d_mW2, d_vW2, szW2, cur_lr, wd, b1, b2, bc1, bc2);
                k_adamw<<<(M + 255) / 256, 256>>>(d_b2, d_gb2, d_mb2, d_vb2, M, cur_lr, 0.0f, b1, b2, bc1, bc2);
                if (d_Wres) {
                    k_adamw<<<(M * D_in + 255) / 256, 256>>>(d_Wres, d_gWr, d_mWr, d_vWr, M * D_in, cur_lr, wd, b1, b2, bc1, bc2);
                } else if (d_U) {
                    k_adamw<<<(r_skip * D_in + 255) / 256, 256>>>(d_U, d_gU, d_mU, d_vU, r_skip * D_in, cur_lr, wd, b1, b2, bc1, bc2);
                    k_adamw<<<(M * r_skip + 255) / 256, 256>>>(d_V, d_gV, d_mV, d_vV, M * r_skip, cur_lr, wd, b1, b2, bc1, bc2);
                }
            }

            if (N_val > 0 && d_va_idx) {
                k_gather_rows<<<((size_t) N_val * D_in + 255) / 256, 256>>>(d_X_tr, d_va_idx, d_Xb, N_val, D_in);
                k_gather_rows<<<((size_t) N_val * M + 255) / 256, 256>>>(d_Y_tr, d_va_idx, d_Yb, N_val, M);
                k_gather_rows<<<((size_t) N_val * M + 255) / 256, 256>>>(d_W_tr, d_va_idx, d_Wb, N_val, M);
                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, K, N_val, D_in, &one, d_W1, D_in, d_Xb, D_in, &zero, d_H, K));
                k_add_bias_silu_dropout<<<((size_t) N_val * K + 255) / 256, 256>>>(d_H, d_Hp, d_b1, N_val, K, 1.0f, 0ULL);
                CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N_val, K, &one, d_W2, K, d_H, K, &zero, d_Z, M));
                if (d_Wres) CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N_val, D_in, &one, d_Wres, D_in, d_Xb, D_in, &one, d_Z, M));
                else if (d_U) {
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, r_skip, N_val, D_in, &one, d_U, D_in, d_Xb, D_in, &zero, d_S, r_skip));
                    CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N_val, r_skip, &one, d_V, r_skip, d_S, r_skip, &one, d_Z, M));
                }
                k_add_bias_only<<<((size_t) N_val * M + 255) / 256, 256>>>(d_Z, d_b2, N_val, M);
                CK(cudaMemset(d_loss, 0, 4));
                k_weighted_bce_grad<<<((size_t) N_val * M + 255) / 256, 256>>>(d_Z, d_Yb, d_Wb, d_dZ, d_loss, N_val, M);
                float hl = 0.0f;
                CK(cudaMemcpy(&hl, d_loss, 4, cudaMemcpyDeviceToHost));
                if (hl < best_val) { best_val = hl; best_ep = ep; }
            }
        }
        if (best_ep_out) *best_ep_out = best_ep;
        CK(cudaFree(d_gW1)); CK(cudaFree(d_mW1)); CK(cudaFree(d_vW1)); CK(cudaFree(d_gb1)); CK(cudaFree(d_mb1)); CK(cudaFree(d_vb1));
        CK(cudaFree(d_gW2)); CK(cudaFree(d_mW2)); CK(cudaFree(d_vW2)); CK(cudaFree(d_gb2)); CK(cudaFree(d_mb2)); CK(cudaFree(d_vb2));
        if (d_gWr) { CK(cudaFree(d_gWr)); CK(cudaFree(d_mWr)); CK(cudaFree(d_vWr)); }
        if (d_gU) { CK(cudaFree(d_gU)); CK(cudaFree(d_mU)); CK(cudaFree(d_vU)); CK(cudaFree(d_gV)); CK(cudaFree(d_mV)); CK(cudaFree(d_vV)); CK(cudaFree(d_S)); CK(cudaFree(d_dS)); }
        CK(cudaFree(d_bidx)); CK(cudaFree(d_Xb)); CK(cudaFree(d_Yb)); CK(cudaFree(d_Wb));
        CK(cudaFree(d_H)); CK(cudaFree(d_Hp)); CK(cudaFree(d_dH)); CK(cudaFree(d_Z)); CK(cudaFree(d_dZ)); CK(cudaFree(d_loss));
    };

    int * d_va = nullptr;
    CK(cudaMalloc(&d_va, va_ids.size() * 4));
    CK(cudaMemcpy(d_va, va_ids.data(), va_ids.size() * 4, cudaMemcpyHostToDevice));
    int best_ep = max_epochs;
    float *tW1 = nullptr, *tb1 = nullptr, *tW2 = nullptr, *tb2 = nullptr, *tU = nullptr, *tV = nullptr, *tWr = nullptr;
    run_train(tr_ids, (int) va_ids.size(), d_va, max_epochs, &best_ep, tW1, tb1, tW2, tb2, tU, tV, tWr);
    CK(cudaFree(tW1)); CK(cudaFree(tb1)); CK(cudaFree(tW2)); CK(cudaFree(tb2));
    if (tU) { CK(cudaFree(tU)); CK(cudaFree(tV)); }
    if (tWr) CK(cudaFree(tWr));
    CK(cudaFree(d_va));

    std::vector<int> all_tr(N_tr);
    std::iota(all_tr.begin(), all_tr.end(), 0);
    float *d_W1 = nullptr, *d_b1 = nullptr, *d_W2 = nullptr, *d_b2 = nullptr, *d_U = nullptr, *d_V = nullptr, *d_Wres = nullptr;
    run_train(all_tr, 0, nullptr, std::max(5, best_ep), nullptr, d_W1, d_b1, d_W2, d_b2, d_U, d_V, d_Wres);

    auto infer_ev = [&](float * d_X_use, float * d_W1_u, float * d_W2_u, float * d_U_u, float * d_V_u, float * d_Wr_u, bool quant_act) {
        float *d_H, *d_Hp, *d_Z, *d_P, *d_S = nullptr;
        CK(cudaMalloc(&d_H, (size_t) N_ev * K * 4));
        CK(cudaMalloc(&d_Hp, (size_t) N_ev * K * 4));
        CK(cudaMalloc(&d_Z, (size_t) N_ev * M * 4));
        CK(cudaMalloc(&d_P, (size_t) N_ev * M * 4));
        if (d_U_u) CK(cudaMalloc(&d_S, (size_t) N_ev * r_skip * 4));
        float one = 1.0f, zero = 0.0f;
        CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, K, N_ev, D_in, &one, d_W1_u, D_in, d_X_use, D_in, &zero, d_H, K));
        k_add_bias_silu_dropout<<<((size_t) N_ev * K + 255) / 256, 256>>>(d_H, d_Hp, d_b1, N_ev, K, 1.0f, 0ULL);
        if (quant_act) k_quant_act_sim<<<N_ev, 256>>>(d_H, N_ev, K);
        CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N_ev, K, &one, d_W2_u, K, d_H, K, &zero, d_Z, M));
        if (d_Wr_u) CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N_ev, D_in, &one, d_Wr_u, D_in, d_X_use, D_in, &one, d_Z, M));
        else if (d_U_u) {
            CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, r_skip, N_ev, D_in, &one, d_U_u, D_in, d_X_use, D_in, &zero, d_S, r_skip));
            if (quant_act) k_quant_act_sim<<<N_ev, 256>>>(d_S, N_ev, r_skip);
            CUBLAS_CK(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N_ev, r_skip, &one, d_V_u, r_skip, d_S, r_skip, &one, d_Z, M));
        }
        k_add_bias_only<<<((size_t) N_ev * M + 255) / 256, 256>>>(d_Z, d_b2, N_ev, M);
        k_sigmoid<<<((size_t) N_ev * M + 255) / 256, 256>>>(d_Z, d_P, (size_t) N_ev * M);
        std::vector<float> out((size_t) N_ev * M);
        CK(cudaMemcpy(out.data(), d_P, (size_t) N_ev * M * 4, cudaMemcpyDeviceToHost));
        CK(cudaFree(d_H)); CK(cudaFree(d_Hp)); CK(cudaFree(d_Z)); CK(cudaFree(d_P));
        if (d_S) CK(cudaFree(d_S));
        return out;
    };

    EvalPair ep;
    ep.probs_fp32 = infer_ev((float *) d_X_ev, d_W1, d_W2, d_U, d_V, d_Wres, false);
    ep.m_fp32 = eval_predictions(steps_ev, y_idx_ev, ep.probs_fp32.data(), oi_begin, oi_end);

    // Symmetrically quantize weights and 8-bit activations cleanly -> re-evaluate exact INT8 accuracy
    auto quant_dev = [](const float * d_src, int rows, int cols) {
        std::vector<float> h((size_t) rows * cols), deq;
        std::vector<int8_t> q; std::vector<float> sc;
        CK(cudaMemcpy(h.data(), d_src, (size_t) rows * cols * 4, cudaMemcpyDeviceToHost));
        quantize_weight_i8_sim(h.data(), q, sc, deq, rows, cols);
        float * d_out = nullptr;
        CK(cudaMalloc(&d_out, (size_t) rows * cols * 4));
        CK(cudaMemcpy(d_out, deq.data(), (size_t) rows * cols * 4, cudaMemcpyHostToDevice));
        return d_out;
    };
    float * d_Xq = nullptr;
    CK(cudaMalloc(&d_Xq, (size_t) N_ev * D_in * 4));
    CK(cudaMemcpy(d_Xq, d_X_ev, (size_t) N_ev * D_in * 4, cudaMemcpyDeviceToDevice));
    k_quant_act_sim<<<N_ev, 256>>>(d_Xq, N_ev, D_in);
    float * qW1 = quant_dev(d_W1, K, D_in);
    float * qW2 = quant_dev(d_W2, M, K);
    float * qU = d_U ? quant_dev(d_U, r_skip, D_in) : nullptr;
    float * qV = d_V ? quant_dev(d_V, M, r_skip) : nullptr;
    float * qWr = d_Wres ? quant_dev(d_Wres, M, D_in) : nullptr;

    ep.probs_int8 = infer_ev(d_Xq, qW1, qW2, qU, qV, qWr, true);
    ep.m_int8 = eval_predictions(steps_ev, y_idx_ev, ep.probs_int8.data(), oi_begin, oi_end);

    CK(cudaFree(d_Xq)); CK(cudaFree(qW1)); CK(cudaFree(qW2));
    if (qU) { CK(cudaFree(qU)); CK(cudaFree(qV)); } if (qWr) CK(cudaFree(qWr));
    CK(cudaFree(d_W1)); CK(cudaFree(d_b1)); CK(cudaFree(d_W2)); CK(cudaFree(d_b2));
    if (d_U) { CK(cudaFree(d_U)); CK(cudaFree(d_V)); } if (d_Wres) CK(cudaFree(d_Wres));
    return ep;
}

static void print_row(const char * label, const Metrics & m) {
    std::printf("%-34s | Top8 %5.2f%% | MissRec@1/2/4 %5.1f/%5.1f/%5.1f%% | BPrec@1/2/4 %5.1f/%5.1f/%5.1f%% | t.30: R %5.1f BP %5.1f MB %4.1f | t.35: R %5.1f BP %5.1f MB %4.1f | t.40: R %5.1f BP %5.1f MB %4.1f\n",
                label, 100.0 * m.top8_recall,
                100.0 * m.miss_rec_k[0], 100.0 * m.miss_rec_k[1], 100.0 * m.miss_rec_k[2],
                100.0 * m.bprec_k[0], 100.0 * m.bprec_k[1], 100.0 * m.bprec_k[2],
                100.0 * m.miss_rec_tau[1], 100.0 * m.bprec_tau[1], m.mb_tok_tau[1],
                100.0 * m.miss_rec_tau[2], 100.0 * m.bprec_tau[2], m.mb_tok_tau[2],
                100.0 * m.miss_rec_tau[3], 100.0 * m.bprec_tau[3], m.mb_tok_tau[3]);
}

static void save_bin(const std::string & path, const std::vector<float> & v) {
    std::ofstream f(path, std::ios::binary);
    f.write((const char *) v.data(), (std::streamsize) (v.size() * 4));
}

int main() {
    const std::string data_dir = (std::getenv("BETELGEUSE_ORACLE_DIR") ? std::string(std::getenv("BETELGEUSE_ORACLE_DIR")) : (std::getenv("HOME") ? (std::string(std::getenv("HOME")) + "/fluxaeros-data/phase2_oracle_data") : std::string("phase2_oracle_data")));
    auto steps_tr = load_traj(data_dir + "/train/oracle_traj.bin", 0);
    auto steps_ex = load_traj(data_dir + "/train_extra/oracle_traj.bin", 10);
    steps_tr.insert(steps_tr.end(), steps_ex.begin(), steps_ex.end());
    auto steps_ev = load_traj(data_dir + "/eval/oracle_traj.bin", 0);
    std::printf("Expanded Train=%zu steps (24 prompts), Held-out Eval=%zu steps (7 unseen prompts)\n",
                steps_tr.size(), steps_ev.size());

    cublasHandle_t cublas;
    CUBLAS_CK(cublasCreate(&cublas));

    const int D_hist = H + 6 * NE, M_out = 6 * NE;

    // 1. CODA (tap0 -> L18..23)
    std::vector<int> x_tr, y_tr, p_tr, x_ev, y_ev, p_ev;
    build_pairs(steps_tr, true, x_tr, y_tr, p_tr);
    build_pairs(steps_ev, true, x_ev, y_ev, p_ev);
    int N_tr = (int) x_tr.size(), N_ev = (int) x_ev.size();
    std::vector<int> req_tr(N_tr);
    for (int i = 0; i < N_tr; ++i) req_tr[i] = steps_tr[x_tr[i]].req_id;

    std::vector<float> P_tr_c, P_ev_c, Y_u, W_u, Y_t, W_t;
    build_prev_route_feats(steps_tr, p_tr, 6, 12, P_tr_c);
    build_prev_route_feats(steps_ev, p_ev, 6, 12, P_ev_c);
    build_targets_and_weights(steps_tr, y_tr, 6, 12, false, Y_u, W_u);
    build_targets_and_weights(steps_tr, y_tr, 6, 12, true,  Y_t, W_t);

    float *d_Xtr, *d_Xev, *d_Y, *d_W;
    CK(cudaMalloc(&d_Xtr, (size_t) N_tr * D_hist * 4));
    CK(cudaMalloc(&d_Xev, (size_t) N_ev * D_hist * 4));
    CK(cudaMalloc(&d_Y, Y_t.size() * 4));
    CK(cudaMalloc(&d_W, W_t.size() * 4));
    extract_tap_rmsnorm_hist(steps_tr, x_tr, P_tr_c, 0, d_Xtr);
    extract_tap_rmsnorm_hist(steps_ev, x_ev, P_ev_c, 0, d_Xev);

    std::printf("\n=== CODA (tap0 -> L18..23): UNIFORM vs NONRESIDENT/BYTE-WEIGHTED LOSS + INT8 SCALING ===\n");
    CK(cudaMemcpy(d_Y, Y_u.data(), Y_u.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_W, W_u.data(), W_u.size() * 4, cudaMemcpyHostToDevice));
    auto c_sm_u = train_and_quant_eval(cublas, d_Xtr, d_Y, d_W, N_tr, d_Xev, N_ev, D_hist, 128, 0, M_out, steps_ev, y_ev, 6, 12, req_tr.data(), 1.5e-3f, 3e-2f, 0.25f, 50);
    print_row("GPU Small128H (FP32, UniformBCE)", c_sm_u.m_fp32);

    CK(cudaMemcpy(d_Y, Y_t.data(), Y_t.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_W, W_t.data(), W_t.size() * 4, cudaMemcpyHostToDevice));
    auto c_sm_w = train_and_quant_eval(cublas, d_Xtr, d_Y, d_W, N_tr, d_Xev, N_ev, D_hist, 128, 0, M_out, steps_ev, y_ev, 6, 12, req_tr.data(), 1.5e-3f, 3e-2f, 0.25f, 50);
    print_row("GPU Small128H (FP32, TaskWeighted)", c_sm_w.m_fp32);

    struct HeadSpec { const char * name; const char * fname; int K; int r_skip; float drop; };
    HeadSpec coda_specs[] = {
        {"CPU-2M  Coda K=384 INT8",       "coda_2m_i8.bin",  384,    0, 0.25f},
        {"CPU-4M  Coda K=512+r192 INT8",  "coda_4m_i8.bin",  512,  192, 0.30f},
        {"CPU-8M  Coda K=768+Wr INT8",    "coda_8m_i8.bin",  768, 3072, 0.30f},
        {"CPU-12M Coda K=1536+Wr INT8",   "coda_12m_i8.bin",1536, 3072, 0.35f},
        {"CPU-16M Coda K=2048+Wr INT8",   "coda_16m_i8.bin",2048, 3072, 0.35f},
    };
    for (const auto & sp : coda_specs) {
        auto r = train_and_quant_eval(cublas, d_Xtr, d_Y, d_W, N_tr, d_Xev, N_ev, D_hist, sp.K, sp.r_skip, M_out,
                                      steps_ev, y_ev, 6, 12, req_tr.data(), 1.2e-3f, 4e-2f, sp.drop, 45);
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "%s (FP32)", sp.name);
        print_row(lbl, r.m_fp32);
        std::snprintf(lbl, sizeof(lbl), "%s (Q8)", sp.name);
        print_row(lbl, r.m_int8);
        save_bin(data_dir + "/" + sp.fname, r.probs_int8);
    }
    save_bin(data_dir + "/coda_small128h_u.bin", c_sm_u.probs_fp32);
    save_bin(data_dir + "/coda_small128h_w.bin", c_sm_w.probs_fp32);

    // 2. PRELUDE (tap6 -> next t+1 L0..5)
    std::vector<int> px_tr, py_tr, pp_tr, px_ev, py_ev, pp_ev;
    build_pairs(steps_tr, false, px_tr, py_tr, pp_tr);
    build_pairs(steps_ev, false, px_ev, py_ev, pp_ev);
    int PN_tr = (int) px_tr.size(), PN_ev = (int) px_ev.size();
    std::vector<int> preq_tr(PN_tr);
    for (int i = 0; i < PN_tr; ++i) preq_tr[i] = steps_tr[px_tr[i]].req_id;

    std::vector<float> P_tr_p, P_ev_p, pYu, pWu, pYt, pWt;
    build_prev_route_feats(steps_tr, pp_tr, 0, 6, P_tr_p);
    build_prev_route_feats(steps_ev, pp_ev, 0, 6, P_ev_p);
    build_targets_and_weights(steps_tr, py_tr, 0, 6, false, pYu, pWu);
    build_targets_and_weights(steps_tr, py_tr, 0, 6, true,  pYt, pWt);
    extract_tap_rmsnorm_hist(steps_tr, px_tr, P_tr_p, 6, d_Xtr);
    extract_tap_rmsnorm_hist(steps_ev, px_ev, P_ev_p, 6, d_Xev);

    std::printf("\n=== PRELUDE (tap6 -> t+1 L0..5): UNIFORM vs TASK-WEIGHTED + INT8 SCALING ===\n");
    CK(cudaMemcpy(d_Y, pYu.data(), pYu.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_W, pWu.data(), pWu.size() * 4, cudaMemcpyHostToDevice));
    auto p_sm_u = train_and_quant_eval(cublas, d_Xtr, d_Y, d_W, PN_tr, d_Xev, PN_ev, D_hist, 128, 0, M_out, steps_ev, py_ev, 0, 6, preq_tr.data(), 1.5e-3f, 3e-2f, 0.25f, 50);
    print_row("GPU Small128H Pre (FP32, Uniform)", p_sm_u.m_fp32);

    CK(cudaMemcpy(d_Y, pYt.data(), pYt.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_W, pWt.data(), pWt.size() * 4, cudaMemcpyHostToDevice));
    auto p_sm_w = train_and_quant_eval(cublas, d_Xtr, d_Y, d_W, PN_tr, d_Xev, PN_ev, D_hist, 128, 0, M_out, steps_ev, py_ev, 0, 6, preq_tr.data(), 1.5e-3f, 3e-2f, 0.25f, 50);
    print_row("GPU Small128H Pre (FP32, TaskW)", p_sm_w.m_fp32);
    save_bin(data_dir + "/pre_small128h_u.bin", p_sm_u.probs_fp32);
    save_bin(data_dir + "/pre_small128h_w.bin", p_sm_w.probs_fp32);

    HeadSpec pre_specs[] = {
        {"CPU-2M  Pre  K=160 INT8",       "pre_2m_i8.bin",  160,    0, 0.25f},
        {"CPU-4M  Pre  K=384 INT8",       "pre_4m_i8.bin",  384,    0, 0.25f},
        {"CPU-8M  Pre  K=512+r256 INT8",  "pre_8m_i8.bin",  512,  256, 0.30f},
        {"CPU-12M Pre  K=512+Wr INT8",    "pre_12m_i8.bin", 512, 3072, 0.30f},
        {"CPU-16M Pre  K=1024+Wr INT8",   "pre_16m_i8.bin",1024, 3072, 0.35f},
    };
    for (const auto & sp : pre_specs) {
        auto r = train_and_quant_eval(cublas, d_Xtr, d_Y, d_W, PN_tr, d_Xev, PN_ev, D_hist, sp.K, sp.r_skip, M_out,
                                      steps_ev, py_ev, 0, 6, preq_tr.data(), 1.2e-3f, 4e-2f, sp.drop, 45);
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "%s (FP32)", sp.name);
        print_row(lbl, r.m_fp32);
        std::snprintf(lbl, sizeof(lbl), "%s (Q8)", sp.name);
        print_row(lbl, r.m_int8);
        save_bin(data_dir + "/" + sp.fname, r.probs_int8);
    }

    CK(cudaFree(d_Xtr)); CK(cudaFree(d_Xev)); CK(cudaFree(d_Y)); CK(cudaFree(d_W));
    CUBLAS_CK(cublasDestroy(cublas));
    return 0;
}
