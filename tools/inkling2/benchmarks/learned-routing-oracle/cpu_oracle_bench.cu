// Phase II.2 CPU INT8 AVX-VNNI Oracle & PCIe/DDR4 Contention Hardware Microbenchmark
// Compile:
//   nvcc -O3 -arch=sm_86 -std=c++17 -Xcompiler "-O3 -march=native -pthread" \
//        tools/inkling2/benchmarks/learned-routing-oracle/cpu_oracle_bench.cu \
//        -o /home/zyxciss/fluxaeros-data/phase2_oracle_data/cpu_oracle_bench

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CK(call)                                                                                     \
    do {                                                                                             \
        cudaError_t e__ = (call);                                                                    \
        if (e__ != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e__)); \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

static inline double now_us() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count();
}

// Replicate exact k_fetch PCIe H2D streaming kernel from ink2_engine.cu
__global__ void k_fetch_bench(const uint8_t * const * __restrict__ fsrc, uint8_t * const * __restrict__ fdst,
                              int nfetch, size_t bytes) {
    if ((int) blockIdx.y >= nfetch) return;
    const uint4 * src = reinterpret_cast<const uint4 *>(fsrc[blockIdx.y]);
    uint4 * dst = reinterpret_cast<uint4 *>(fdst[blockIdx.y]);
    const size_t n = bytes / 16, st = (size_t) gridDim.x * blockDim.x;
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * st < n; i += 4 * st) {
        const uint4 a = src[i], b = src[i + st], cc = src[i + 2 * st], d = src[i + 3 * st];
        __stwt(dst + i, a); __stwt(dst + i + st, b); __stwt(dst + i + 2 * st, cc); __stwt(dst + i + 3 * st, d);
    }
    for (; i < n; i += st) __stwt(dst + i, src[i]);
}

// Compute kernel to keep GPU busy during async D2H measurements (simulates loop pass GEMVs)
__global__ void k_gpu_busy(float * buf, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = buf[i];
    for (int k = 0; k < iters; ++k) x = fmaf(x, 1.0001f, 0.0001f);
    buf[i] = x;
}

// Direct GPU->mapped pinned host copy + system fence sequence counter (no extra CUDA stream needed)
__global__ void k_tap_to_pinned(const __half * __restrict__ h_dev, const uint8_t * __restrict__ hist_dev,
                                  __half * __restrict__ out_h_host, uint8_t * __restrict__ out_hist_host,
                                  volatile uint32_t * __restrict__ seq_host, uint32_t seq_val,
                                  int H_dim, int hist_bytes) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int k = i; k < H_dim / 2; k += gridDim.x * blockDim.x) {
        reinterpret_cast<uint32_t *>(out_h_host)[k] = reinterpret_cast<const uint32_t *>(h_dev)[k];
    }
    for (int k = i; k < hist_bytes / 4; k += gridDim.x * blockDim.x) {
        reinterpret_cast<uint32_t *>(out_hist_host)[k] = reinterpret_cast<const uint32_t *>(hist_dev)[k];
    }
    __syncthreads();
    if (i == 0) {
        __threadfence_system();
        *seq_host = seq_val;
    }
}

// AVX-VNNI INT8 matrix-vector (rows M, cols K divisible by 64, x_u8 in [0,255], w_i8 symmetric)
__attribute__((target("avx2,avxvnni,fma")))
static void gemv_vnni_rows(const int8_t * __restrict__ W, const uint8_t * __restrict__ x_u8,
                           const float * __restrict__ row_scale, const float * __restrict__ zp_corr,
                           const float * __restrict__ bias, float * __restrict__ y,
                           int row0, int row1, int K, float act_scale, bool apply_silu) {
    for (int r = row0; r + 3 < row1; r += 4) {
        const int8_t * w0 = W + (size_t) (r + 0) * K;
        const int8_t * w1 = W + (size_t) (r + 1) * K;
        const int8_t * w2 = W + (size_t) (r + 2) * K;
        const int8_t * w3 = W + (size_t) (r + 3) * K;
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256();
        __m256i acc3 = _mm256_setzero_si256();
        for (int k = 0; k < K; k += 32) {
            __m256i xv = _mm256_loadu_si256((const __m256i *) (x_u8 + k));
            acc0 = _mm256_dpbusd_epi32(acc0, xv, _mm256_loadu_si256((const __m256i *) (w0 + k)));
            acc1 = _mm256_dpbusd_epi32(acc1, xv, _mm256_loadu_si256((const __m256i *) (w1 + k)));
            acc2 = _mm256_dpbusd_epi32(acc2, xv, _mm256_loadu_si256((const __m256i *) (w2 + k)));
            acc3 = _mm256_dpbusd_epi32(acc3, xv, _mm256_loadu_si256((const __m256i *) (w3 + k)));
        }
        auto hsum = [](__m256i v) -> int32_t {
            __m128i lo = _mm256_castsi256_si128(v);
            __m128i hi = _mm256_extracti128_si256(v, 1);
            __m128i s = _mm_add_epi32(lo, hi);
            s = _mm_hadd_epi32(s, s);
            s = _mm_hadd_epi32(s, s);
            return _mm_cvtsi128_si32(s);
        };
        int32_t s[4] = {hsum(acc0), hsum(acc1), hsum(acc2), hsum(acc3)};
        for (int i = 0; i < 4; ++i) {
            float v = (float) s[i] * act_scale * row_scale[r + i] - zp_corr[r + i] + bias[r + i];
            if (apply_silu) v = v / (1.0f + expf(-v));
            y[r + i] = v;
        }
    }
    for (int r = ((row1 - row0) / 4) * 4 + row0; r < row1; ++r) {
        const int8_t * wr = W + (size_t) r * K;
        __m256i acc = _mm256_setzero_si256();
        for (int k = 0; k < K; k += 32) {
            __m256i xv = _mm256_loadu_si256((const __m256i *) (x_u8 + k));
            acc = _mm256_dpbusd_epi32(acc, xv, _mm256_loadu_si256((const __m256i *) (wr + k)));
        }
        __m128i lo = _mm256_castsi256_si128(acc);
        __m128i hi = _mm256_extracti128_si256(acc, 1);
        __m128i ss = _mm_add_epi32(lo, hi);
        ss = _mm_hadd_epi32(ss, ss);
        ss = _mm_hadd_epi32(ss, ss);
        float v = (float) _mm_cvtsi128_si32(ss) * act_scale * row_scale[r] - zp_corr[r] + bias[r];
        if (apply_silu) v = v / (1.0f + expf(-v));
        y[r] = v;
    }
}

__attribute__((target("avx2,fma")))
static float quantize_fp16_hist_to_u8(const uint16_t * __restrict__ h_fp16, const uint8_t * __restrict__ hist_bits,
                                       uint8_t * __restrict__ x_u8, int H_dim, int hist_dim) {
    // Pass 1: RMS + max abs for quantization scale (all inside 4.7 KiB L1!)
    float sum_sq = 0.0f;
    for (int i = 0; i < H_dim; ++i) {
        float v = __half2float(*reinterpret_cast<const __half *>(&h_fp16[i]));
        sum_sq += v * v;
    }
    float inv_rms = 1.0f / sqrtf(sum_sq / (float) H_dim + 1e-6f);
    float max_abs = 1.0f; // >= 1.0 because hist bits take value 1.0
    for (int i = 0; i < H_dim; ++i) {
        float v = fabsf(__half2float(*reinterpret_cast<const __half *>(&h_fp16[i])) * inv_rms);
        if (v > max_abs) max_abs = v;
    }
    float scale = max_abs / 127.0f;
    float inv_s = 127.0f / max_abs;
    for (int i = 0; i < H_dim; ++i) {
        float v = __half2float(*reinterpret_cast<const __half *>(&h_fp16[i])) * inv_rms * inv_s;
        int q = (int) lrintf(v) + 128;
        x_u8[i] = (uint8_t) (q < 0 ? 0 : (q > 255 ? 255 : q));
    }
    int one_q = std::min(255, 128 + (int) lrintf(inv_s));
    for (int i = 0; i < hist_dim; ++i) {
        int bit = (hist_bits[i >> 3] >> (i & 7)) & 1;
        x_u8[H_dim + i] = bit ? (uint8_t) one_q : (uint8_t) 128;
    }
    return scale;
}

__attribute__((target("avx2,fma")))
static float quantize_f32_to_u8(const float * __restrict__ src, uint8_t * __restrict__ dst, int K) {
    float max_abs = 1e-6f;
    for (int i = 0; i < K; ++i) {
        float a = fabsf(src[i]);
        if (a > max_abs) max_abs = a;
    }
    float scale = max_abs / 127.0f;
    float inv_s = 127.0f / max_abs;
    for (int i = 0; i < K; ++i) {
        int q = (int) lrintf(src[i] * inv_s) + 128;
        dst[i] = (uint8_t) (q < 0 ? 0 : (q > 255 ? 255 : q));
    }
    return scale;
}

struct SpinPool {
    int nthreads = 1;
    std::vector<std::thread> workers;
    std::atomic<int> task_gen{0};
    std::atomic<int> done_cnt{0};
    std::atomic<bool> stop{false};

    // Active job parameters
    const int8_t * W = nullptr;
    const uint8_t * x_u8 = nullptr;
    const float *scale = nullptr, *zp = nullptr, *bias = nullptr;
    float * y = nullptr;
    int M = 0, K = 0;
    float act_scale = 0.0f;
    bool silu = false;

    void start(int nt) {
        nthreads = nt;
        workers.clear();
        for (int t = 1; t < nt; ++t) {
            workers.emplace_back([this, t]() {
                int local_gen = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    int g = task_gen.load(std::memory_order_acquire);
                    if (g == local_gen) {
                        _mm_pause();
                        continue;
                    }
                    local_gen = g;
                    if (stop.load(std::memory_order_relaxed)) break;
                    int r0 = (M * t) / nthreads;
                    int r1 = (M * (t + 1)) / nthreads;
                    gemv_vnni_rows(W, x_u8, scale, zp, bias, y, r0, r1, K, act_scale, silu);
                    done_cnt.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    void run_gemv(const int8_t * W_, const uint8_t * x_, const float * s_, const float * z_,
                  const float * b_, float * y_, int M_, int K_, float as_, bool silu_) {
        if (nthreads <= 1) {
            gemv_vnni_rows(W_, x_, s_, z_, b_, y_, 0, M_, K_, as_, silu_);
            return;
        }
        W = W_; x_u8 = x_; scale = s_; zp = z_; bias = b_; y = y_;
        M = M_; K = K_; act_scale = as_; silu = silu_;
        done_cnt.store(0, std::memory_order_release);
        task_gen.fetch_add(1, std::memory_order_release);
        int r0 = 0, r1 = M / nthreads;
        gemv_vnni_rows(W, x_u8, scale, zp, bias, y, r0, r1, K, act_scale, silu);
        while (done_cnt.load(std::memory_order_acquire) < nthreads - 1) {
            _mm_pause();
        }
    }

    ~SpinPool() {
        stop.store(true, std::memory_order_release);
        task_gen.fetch_add(1, std::memory_order_release);
        for (auto & w : workers) if (w.joinable()) w.join();
    }
};

struct CpuOracleModel {
    int D_in = 3072, K_hid = 512, r_skip = 0, M_out = 768;
    // W1[K_hid, D_in], W2[M_out, K_hid], optional low-rank skip U[r_skip, D_in], V[M_out, r_skip] (r_skip == D_in means direct Wres)
    std::vector<int8_t> W1, W2, U, V, Wres;
    std::vector<float> s1, z1, b1, s2, z2, b2, su, zu, bu, sv, zv, bv, sr, zr;
    size_t weight_bytes() const {
        return W1.size() + W2.size() + U.size() + V.size() + Wres.size();
    }
    void init(int d, int k, int r, int m) {
        D_in = d; K_hid = k; r_skip = r; M_out = m;
        W1.assign((size_t) k * d, 1); s1.assign(k, 0.01f); z1.assign(k, 0.0f); b1.assign(k, 0.0f);
        W2.assign((size_t) m * k, 1); s2.assign(m, 0.01f); z2.assign(m, 0.0f); b2.assign(m, 0.0f);
        if (r == d) {
            Wres.assign((size_t) m * d, 1); sr.assign(m, 0.01f); zr.assign(m, 0.0f);
        } else if (r > 0) {
            U.assign((size_t) r * d, 1); su.assign(r, 0.01f); zu.assign(r, 0.0f); bu.assign(r, 0.0f);
            V.assign((size_t) m * r, 1); sv.assign(m, 0.01f); zv.assign(m, 0.0f); bv.assign(m, 0.0f);
        }
    }
    void infer(SpinPool & pool, const uint16_t * h_fp16, const uint8_t * hist_bits,
               uint8_t * x_u8, uint8_t * h_u8, float * hid_f, float * skip_f, float * out_f) const {
        float as1 = quantize_fp16_hist_to_u8(h_fp16, hist_bits, x_u8, 2304, 768);
        pool.run_gemv(W1.data(), x_u8, s1.data(), z1.data(), b1.data(), hid_f, K_hid, D_in, as1, true);
        float as2 = quantize_f32_to_u8(hid_f, h_u8, K_hid);
        pool.run_gemv(W2.data(), h_u8, s2.data(), z2.data(), b2.data(), out_f, M_out, K_hid, as2, false);
        if (!Wres.empty()) {
            pool.run_gemv(Wres.data(), x_u8, sr.data(), zr.data(), out_f, out_f, M_out, D_in, as1, false);
        } else if (!U.empty()) {
            pool.run_gemv(U.data(), x_u8, su.data(), zu.data(), bu.data(), skip_f, r_skip, D_in, as1, false);
            float asv = quantize_f32_to_u8(skip_f, h_u8, r_skip);
            pool.run_gemv(V.data(), h_u8, sv.data(), zv.data(), out_f, out_f, M_out, r_skip, asv, false);
        }
        // Fast sigmoid on 768 logits
        for (int i = 0; i < M_out; ++i) out_f[i] = 1.0f / (1.0f + expf(-out_f[i]));
    }
};

static void flush_model(const CpuOracleModel & m) {
    auto flush_vec = [](const void * p, size_t n) {
        const char * cp = (const char *) p;
        for (size_t off = 0; off < n; off += 64) _mm_clflushopt((void *) (cp + off));
    };
    flush_vec(m.W1.data(), m.W1.size());
    flush_vec(m.W2.data(), m.W2.size());
    if (!m.U.empty()) { flush_vec(m.U.data(), m.U.size()); flush_vec(m.V.data(), m.V.size()); }
    if (!m.Wres.empty()) flush_vec(m.Wres.data(), m.Wres.size());
    _mm_mfence();
}

int main() {
    std::printf("=== 1. CPU INT8 AVX-VNNI ORACLE LATENCY (WARM L2/L3 vs COLD DRAM) ===\n");
    // Combined budget targets: ~2, 4, 8, 12, 16 MiB across (Coda + Prelude)
    // Define asymmetric splits (~65-75% Coda, ~25-35% Prelude) + check 1, 2, 4, 5 threads
    struct PairCfg {
        const char * name;
        int coda_k, coda_r;
        int pre_k, pre_r;
    };
    PairCfg cfgs[] = {
        {"CPU-2M  (C:K384,     P:K160)",     384,    0,  160,    0},
        {"CPU-4M  (C:K512+r192,P:K384)",     512,  192,  384,    0},
        {"CPU-8M  (C:K768+Wr,  P:K512+r256)",768, 3072,  512,  256},
        {"CPU-12M (C:K1536+Wr, P:K512+Wr)", 1536, 3072,  512, 3072},
        {"CPU-16M (C:K2048+Wr, P:K1024+Wr)",2048, 3072, 1024, 3072},
    };

    std::vector<uint16_t> h_in(2304, 0x3c00);
    std::vector<uint8_t> hist_bits(96, 0x11);
    std::vector<uint8_t> x_u8(3072), h_u8(4096);
    std::vector<float> hid_f(4096), skip_f(4096), out_f(768);

    for (int nt : {1, 2, 5}) {
        SpinPool pool;
        pool.start(nt);
        std::printf("\n-- Threads = %d --\n", nt);
        for (const auto & c : cfgs) {
            CpuOracleModel mc, mp;
            mc.init(3072, c.coda_k, c.coda_r, 768);
            mp.init(3072, c.pre_k,  c.pre_r,  768);
            double comb_mib = (mc.weight_bytes() + mp.weight_bytes()) / (1024.0 * 1024.0);

            // Warmup & warm measurement
            for (int i = 0; i < 100; ++i) {
                mc.infer(pool, h_in.data(), hist_bits.data(), x_u8.data(), h_u8.data(), hid_f.data(), skip_f.data(), out_f.data());
                mp.infer(pool, h_in.data(), hist_bits.data(), x_u8.data(), h_u8.data(), hid_f.data(), skip_f.data(), out_f.data());
            }
            const int NW = 600;
            double t0 = now_us();
            for (int i = 0; i < NW; ++i) mc.infer(pool, h_in.data(), hist_bits.data(), x_u8.data(), h_u8.data(), hid_f.data(), skip_f.data(), out_f.data());
            double coda_warm = (now_us() - t0) / NW;
            t0 = now_us();
            for (int i = 0; i < NW; ++i) mp.infer(pool, h_in.data(), hist_bits.data(), x_u8.data(), h_u8.data(), hid_f.data(), skip_f.data(), out_f.data());
            double pre_warm = (now_us() - t0) / NW;

            // Cold measurement (clflushopt weights between calls)
            const int NC = 60;
            double coda_cold = 0.0, pre_cold = 0.0;
            for (int i = 0; i < NC; ++i) {
                flush_model(mc);
                double s = now_us();
                mc.infer(pool, h_in.data(), hist_bits.data(), x_u8.data(), h_u8.data(), hid_f.data(), skip_f.data(), out_f.data());
                coda_cold += now_us() - s;
                flush_model(mp);
                s = now_us();
                mp.infer(pool, h_in.data(), hist_bits.data(), x_u8.data(), h_u8.data(), hid_f.data(), skip_f.data(), out_f.data());
                pre_cold += now_us() - s;
            }
            coda_cold /= NC;
            pre_cold /= NC;
            std::printf("%-34s | %5.2f MiB | Warm Coda %6.1f + Pre %6.1f = %6.1f us | Cold Coda %6.1f + Pre %6.1f = %6.1f us\n",
                        c.name, comb_mib, coda_warm, pre_warm, coda_warm + pre_warm, coda_cold, pre_cold, coda_cold + pre_cold);
        }
    }

    std::printf("\n=== 2. ASYNC HIDDEN-STATE D2H (4.7 KiB) & PINNED RESULT DELIVERY ===\n");
    __half *d_h_dev = nullptr, *h_pin_in = nullptr;
    uint8_t *d_hist_dev = nullptr, *h_pin_hist = nullptr;
    volatile uint32_t *h_pin_seq = nullptr;
    int *h_pin_out = nullptr, *d_out = nullptr;
    float *d_busy = nullptr;
    CK(cudaMalloc(&d_h_dev, 2304 * sizeof(__half)));
    CK(cudaMalloc(&d_hist_dev, 96));
    CK(cudaMalloc(&d_out, 64 * sizeof(int)));
    CK(cudaMalloc(&d_busy, 256 * 1024 * sizeof(float)));
    CK(cudaHostAlloc(&h_pin_in, 2304 * sizeof(__half), cudaHostAllocMapped));
    CK(cudaHostAlloc(&h_pin_hist, 96, cudaHostAllocMapped));
    CK(cudaHostAlloc((void **)&h_pin_seq, 64, cudaHostAllocMapped));
    CK(cudaHostAlloc(&h_pin_out, 64 * sizeof(int), cudaHostAllocMapped));

    __half *d_pin_in = nullptr; uint8_t *d_pin_hist = nullptr; uint32_t *d_pin_seq = nullptr; int *d_pin_out = nullptr;
    CK(cudaHostGetDevicePointer(&d_pin_in, h_pin_in, 0));
    CK(cudaHostGetDevicePointer(&d_pin_hist, h_pin_hist, 0));
    CK(cudaHostGetDevicePointer(&d_pin_seq, (void *)h_pin_seq, 0));
    CK(cudaHostGetDevicePointer(&d_pin_out, h_pin_out, 0));

    cudaStream_t compute_s, d2h_s;
    CK(cudaStreamCreateWithFlags(&compute_s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&d2h_s, cudaStreamNonBlocking));
    cudaEvent_t ev_tap, ev_d2h, ev_h2d;
    CK(cudaEventCreateWithFlags(&ev_tap, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_d2h, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_h2d, cudaEventDisableTiming));

    // Method A: Async cudaMemcpyAsync D2H + non-blocking cudaEventQuery while compute_s stays busy
    double d2h_async_lat = 0.0, tap_mapped_lat = 0.0, h2d_res_lat = 0.0;
    const int NB = 200;
    for (int i = 0; i < 20; ++i) {
        k_gpu_busy<<<256, 256, 0, compute_s>>>(d_busy, 256 * 1024, 500);
        CK(cudaEventRecord(ev_tap, compute_s));
        CK(cudaStreamWaitEvent(d2h_s, ev_tap, 0));
        CK(cudaMemcpyAsync(h_pin_in, d_h_dev, 2304 * sizeof(__half), cudaMemcpyDeviceToHost, d2h_s));
        CK(cudaEventRecord(ev_d2h, d2h_s));
        CK(cudaEventSynchronize(ev_d2h));
    }
    CK(cudaDeviceSynchronize());
    for (int i = 0; i < NB; ++i) {
        k_gpu_busy<<<256, 256, 0, compute_s>>>(d_busy, 256 * 1024, 200);
        double t0 = now_us();
        CK(cudaEventRecord(ev_tap, compute_s));
        CK(cudaStreamWaitEvent(d2h_s, ev_tap, 0));
        CK(cudaMemcpyAsync(h_pin_in, d_h_dev, 2304 * sizeof(__half), cudaMemcpyDeviceToHost, d2h_s));
        CK(cudaMemcpyAsync(h_pin_hist, d_hist_dev, 96, cudaMemcpyDeviceToHost, d2h_s));
        CK(cudaEventRecord(ev_d2h, d2h_s));
        k_gpu_busy<<<256, 256, 0, compute_s>>>(d_busy, 256 * 1024, 2000); // overlap work!
        while (cudaEventQuery(ev_d2h) == cudaErrorNotReady) _mm_pause();
        d2h_async_lat += now_us() - t0;
        CK(cudaStreamSynchronize(compute_s));
    }
    // Method B: Direct GPU kernel write to mapped pinned host + poll *seq (works inside CUDA Graph without extra D2H stream!)
    *h_pin_seq = 0;
    for (int i = 1; i <= NB; ++i) {
        k_gpu_busy<<<256, 256, 0, compute_s>>>(d_busy, 256 * 1024, 200);
        double t0 = now_us();
        k_tap_to_pinned<<<1, 256, 0, compute_s>>>(d_h_dev, d_hist_dev, d_pin_in, d_pin_hist, d_pin_seq, (uint32_t) i, 2304, 96);
        k_gpu_busy<<<256, 256, 0, compute_s>>>(d_busy, 256 * 1024, 2000);
        while (*h_pin_seq < (uint32_t) i) _mm_pause();
        tap_mapped_lat += now_us() - t0;
        CK(cudaStreamSynchronize(compute_s));
    }
    // Result H2D delivery (256 B)
    for (int i = 0; i < NB; ++i) {
        double t0 = now_us();
        CK(cudaMemcpyAsync(d_out, h_pin_out, 256, cudaMemcpyHostToDevice, d2h_s));
        CK(cudaEventRecord(ev_h2d, d2h_s));
        while (cudaEventQuery(ev_h2d) == cudaErrorNotReady) _mm_pause();
        h2d_res_lat += now_us() - t0;
    }
    std::printf("Async cudaMemcpyAsync D2H (4.7 KiB, behind GPU compute): %6.2f us\n", d2h_async_lat / NB);
    std::printf("Direct Mapped Write + Fence Seq (4.7 KiB, graph-safe):   %6.2f us\n", tap_mapped_lat / NB);
    std::printf("Result H2D Delivery (256 B):                             %6.2f us\n", h2d_res_lat / NB);

    std::printf("\n=== 3. PCIE k_fetch H2D vs CONCURRENT CPU INT8 DDR4 CONTENTION ===\n");
    constexpr size_t NV_BYTES = 4478976ull;
    constexpr int NF = 8; // 35.8 MB per batch
    uint8_t * h_arena = nullptr, * d_pool = nullptr;
    CK(cudaHostAlloc(&h_arena, (size_t) NF * NV_BYTES, cudaHostAllocMapped));
    CK(cudaMalloc(&d_pool, (size_t) NF * NV_BYTES));
    std::vector<const uint8_t *> h_fsrc(NF);
    std::vector<uint8_t *> h_fdst(NF);
    for (int j = 0; j < NF; ++j) {
        void * dv = nullptr;
        CK(cudaHostGetDevicePointer(&dv, h_arena + (size_t) j * NV_BYTES, 0));
        h_fsrc[j] = (const uint8_t *) dv;
        h_fdst[j] = d_pool + (size_t) j * NV_BYTES;
    }
    const uint8_t ** d_fsrc = nullptr; uint8_t ** d_fdst = nullptr;
    CK(cudaMalloc(&d_fsrc, NF * sizeof(void *)));
    CK(cudaMalloc(&d_fdst, NF * sizeof(void *)));
    CK(cudaMemcpy(d_fsrc, h_fsrc.data(), NF * sizeof(void *), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fdst, h_fdst.data(), NF * sizeof(void *), cudaMemcpyHostToDevice));

    auto run_pcie_bench = [&](const char * label, SpinPool * pool, CpuOracleModel * mc, bool do_cpu, bool flush_cold) {
        std::atomic<bool> cpu_run{do_cpu};
        std::atomic<double> cpu_sum{0.0};
        std::atomic<int> cpu_iters{0};
        std::thread cpu_thr([&]() {
            std::vector<uint8_t> lx(3072), lh(4096);
            std::vector<float> lf1(4096), lf2(4096), lo(768);
            while (cpu_run.load(std::memory_order_relaxed)) {
                if (flush_cold && mc) flush_model(*mc);
                double s = now_us();
                if (mc) mc->infer(*pool, h_in.data(), hist_bits.data(), lx.data(), lh.data(), lf1.data(), lf2.data(), lo.data());
                cpu_sum.store(cpu_sum.load() + (now_us() - s));
                cpu_iters.fetch_add(1);
            }
        });
        for (int i = 0; i < 4; ++i) k_fetch_bench<<<dim3(8, NF), 256, 0, compute_s>>>(d_fsrc, d_fdst, NF, NV_BYTES);
        CK(cudaStreamSynchronize(compute_s));
        const int NI = 30;
        double t0 = now_us();
        for (int i = 0; i < NI; ++i) k_fetch_bench<<<dim3(8, NF), 256, 0, compute_s>>>(d_fsrc, d_fdst, NF, NV_BYTES);
        CK(cudaStreamSynchronize(compute_s));
        double pcie_ms = (now_us() - t0) / (1000.0 * NI);
        cpu_run.store(false);
        cpu_thr.join();
        double gb_s = ((double) NF * NV_BYTES / 1e9) / (pcie_ms / 1e3);
        int ci = cpu_iters.load();
        double avg_cpu = ci > 0 ? cpu_sum.load() / ci : 0.0;
        std::printf("%-42s | k_fetch %5.3f ms/35.8MB (%5.2f GB/s) | CPU inf %6.1f us (%d iters)\n",
                    label, pcie_ms, gb_s, avg_cpu, ci);
    };

    SpinPool p5;
    p5.start(5);
    CpuOracleModel m8, m12, m16;
    m8.init(3072, 768, 3072, 768);
    m12.init(3072, 1536, 3072, 768);
    m16.init(3072, 2048, 3072, 768);

    run_pcie_bench("Idle CPU (PCIe k_fetch baseline)", &p5, nullptr, false, false);
    run_pcie_bench("Concurrent CPU-5t  5.1 MiB Warm L3", &p5, &m8,  true, false);
    run_pcie_bench("Concurrent CPU-5t  7.9 MiB Warm L3", &p5, &m12, true, false);
    run_pcie_bench("Concurrent CPU-5t  9.8 MiB Warm L3", &p5, &m16, true, false);
    run_pcie_bench("Concurrent CPU-5t  9.8 MiB Cold DRAM", &p5, &m16, true, true);

    return 0;
}
