#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "llama-model.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)))
#include <immintrin.h>
#endif

// Zero-GPU-cost async CPU N10R oracle using per-row INT8 quantized router weights.
// Runs on one persistent background thread while GPU executes mixer+shared.
// Predicts future MoE experts strictly for prefetching; model semantics are untouched.
struct llama_nemo_cpu_oracle {
    struct entry {
        int32_t src_blk = -1;
        int32_t tgt_blk = -1;
        int32_t n_expert = 0;
        std::vector<float> scale;       // [dim]
        std::vector<float> bias;        // [dim]
        std::vector<uint16_t> down_f16; // [rank * dim] row-major FP16
        std::vector<uint16_t> up_t_f16; // [rank * dim] transposed FP16 for AVX2+F16C axpy
        std::vector<int8_t> w_i8;       // [n_expert * dim]
        std::vector<float> w_scale;     // [n_expert]
        std::vector<int32_t> w_sum;     // [n_expert] for uint8 zero-point 128
        std::vector<float> exp_bias;    // [n_expert] ffn_exp_probs_b
    };

    bool enabled = false;
    bool use_avx2 = false;
    bool no_copy = false;
    bool no_d2d = false;
    bool no_predict = false;
    bool pause_on_dma = false;
    int32_t kind = 0;
    int32_t dim = 0;
    int32_t rank = 0;
    float tau = 0.45f;
    int32_t budget = 4;
    int32_t min_tgt_blk = 10; // default: let BEL_NEMO_TOKPF handle blk.3..9
    std::vector<entry> entries;
    std::vector<int32_t> entry_of_src_blk;

    // Worker thread state
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv;
    bool stop_flag = false;
    struct snapshot {
        float * cur = nullptr;
        void * device = nullptr;
        cudaEvent_t taken = nullptr;
        cudaEvent_t ready = nullptr;
        int32_t src = -1;
        uint64_t epoch = 0;
    };
    std::array<snapshot, 2> snapshots{};
    cudaStream_t stream = nullptr;
    uint64_t pending_captures = 0;
    size_t head = 0;
    size_t count = 0;
    uint64_t epoch = 0;
    uint64_t res_epoch = 0;

    // Completed prediction slot (consumed non-blockingly on main thread)
    bool has_result = false;
    int32_t res_tgt_blk = -1;
    int32_t res_n = 0;
    int32_t res_ids[10] = {};
    float res_scores[10] = {};
    std::atomic<uint64_t> jobs_submitted{0};
    std::atomic<uint64_t> jobs_dropped{0};
    std::atomic<uint64_t> jobs_completed{0};
    std::atomic<uint64_t> jobs_paused_dma{0};
    std::atomic<bool> dma_busy{false};
    std::atomic<uint64_t> capture_ns{0};
    std::atomic<uint64_t> ready_wait_ns{0};
    std::atomic<uint64_t> predict_ns{0};

    static uint64_t mono_ns() {
        timespec ts{};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
    }

    // Reusable worker scratch buffers
    std::vector<float> h_hat;
    std::vector<float> tmp_r;
    std::vector<uint8_t> x_u8;
    std::vector<float> scores;
    std::vector<int32_t> order;

    ~llama_nemo_cpu_oracle() {
        stop_worker();
        for (auto & slot : snapshots) {
            if (slot.ready) cudaEventDestroy(slot.ready);
            if (slot.taken) cudaEventDestroy(slot.taken);
            if (slot.device) cudaFree(slot.device);
            if (slot.cur) cudaFreeHost(slot.cur);
        }
        if (stream) cudaStreamDestroy(stream);
    }

    void stop_worker() {
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop_flag = true;
            }
            cv.notify_all();
            worker.join();
        }
    }

    static float fp16_to_f32(uint16_t h) {
        return ggml_fp16_to_fp32(ggml_fp16_t(h));
    }

    static bool read_tensor_f32(const ggml_tensor * t, std::vector<float> & out) {
        if (!t || !t->buffer) return false;
        const size_t n = (size_t) ggml_nelements(t);
        const bool is_host = ggml_backend_buffer_is_host(t->buffer);
        out.resize(n);
        if (t->type == GGML_TYPE_F32) {
            if (is_host) {
                std::memcpy(out.data(), t->data, n * sizeof(float));
            } else {
                ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
            }
            return true;
        }
        if (t->type == GGML_TYPE_BF16) {
            std::vector<uint16_t> tmp;
            const uint16_t * src = nullptr;
            if (is_host) {
                src = (const uint16_t *) t->data;
            } else {
                tmp.resize(n);
                ggml_backend_tensor_get(t, tmp.data(), 0, n * sizeof(uint16_t));
                src = tmp.data();
            }
            for (size_t i = 0; i < n; ++i) {
                uint32_t u = uint32_t(src[i]) << 16;
                std::memcpy(&out[i], &u, sizeof(float));
            }
            return true;
        }
        if (t->type == GGML_TYPE_F16) {
            std::vector<uint16_t> tmp;
            const uint16_t * src = nullptr;
            if (is_host) {
                src = (const uint16_t *) t->data;
            } else {
                tmp.resize(n);
                ggml_backend_tensor_get(t, tmp.data(), 0, n * sizeof(uint16_t));
                src = tmp.data();
            }
            for (size_t i = 0; i < n; ++i) out[i] = fp16_to_f32(src[i]);
            return true;
        }
        return false;
    }

    bool load(const char * path, const llama_model & model) {
        FILE * f = std::fopen(path, "rb");
        if (!f) return false;
        char magic[4] = {};
        uint32_t hdr[7] = {};
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "N10R", 4) != 0 ||
            std::fread(hdr, sizeof(uint32_t), 7, f) != 7 || hdr[0] != 1) {
            std::fclose(f);
            return false;
        }
        kind = (int32_t) hdr[1];
        dim = (int32_t) hdr[2];
        rank = (int32_t) hdr[3];
        const int32_t n_moe = (int32_t) hdr[4];
        if (dim <= 0 || dim % 32 != 0 || n_moe <= 0 || (kind == 1 && rank <= 0)) {
            std::fclose(f);
            return false;
        }
        if (const char * v = std::getenv("BEL_NEMO_CPU_ORACLE_TAU"); v && *v) tau = std::strtof(v, nullptr);
        if (const char * v = std::getenv("BEL_NEMO_CPU_ORACLE_BUDGET"); v && *v) budget = std::max(1, std::min(10, std::atoi(v)));
        if (const char * v = std::getenv("BEL_NEMO_CPU_ORACLE_MIN_IL"); v && *v) min_tgt_blk = std::max(0, std::atoi(v));
        if (const char * v = std::getenv("BEL_NEMO_CPU_ORACLE_NO_COPY"); v && std::atoi(v) != 0) no_copy = true;
        if (const char * v = std::getenv("BEL_NEMO_CPU_ORACLE_NO_D2D"); v && std::atoi(v) != 0) no_d2d = true;
        if (const char * v = std::getenv("BEL_NEMO_CPU_ORACLE_NO_PREDICT"); v && std::atoi(v) != 0) no_predict = true;
        if (const char * v = std::getenv("BEL_NEMO_CPU_ORACLE_PAUSE_DMA"); v && std::atoi(v) != 0) pause_on_dma = true;
#if defined(__AVX2__)
        use_avx2 = true;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        use_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#endif
        if (const char * v = std::getenv("BEL_NEMO_CPU_ORACLE_SCALAR"); v && std::atoi(v) != 0) use_avx2 = false;

        std::vector<int32_t> src_blks(n_moe), tgt_blks(n_moe);
        if (std::fread(src_blks.data(), sizeof(int32_t), n_moe, f) != (size_t) n_moe ||
            std::fread(tgt_blks.data(), sizeof(int32_t), n_moe, f) != (size_t) n_moe) {
            std::fclose(f);
            return false;
        }

        const int32_t n_layers = (int32_t) model.layers.size();
        entry_of_src_blk.assign(std::max(1, n_layers), -1);
        entries.resize(n_moe);
        std::vector<uint16_t> tmp_h((size_t) dim * (size_t) std::max(1, rank));
        std::vector<float> tmp_w;
        int loaded_cnt = 0;

        for (int32_t m = 0; m < n_moe; ++m) {
            auto & e = entries[m];
            e.src_blk = src_blks[m];
            e.tgt_blk = tgt_blks[m];
            e.scale.resize(dim);
            e.bias.resize(dim);
            float temp = 1.0f;
            if (std::fread(e.scale.data(), sizeof(float), dim, f) != (size_t) dim ||
                std::fread(e.bias.data(), sizeof(float), dim, f) != (size_t) dim ||
                std::fread(&temp, sizeof(float), 1, f) != 1) {
                std::fclose(f);
                return false;
            }
            if (kind == 1) {
                const size_t n_el = (size_t) dim * (size_t) rank;
                e.down_f16.resize(n_el);
                if (std::fread(e.down_f16.data(), sizeof(uint16_t), n_el, f) != n_el) { std::fclose(f); return false; }
                if (std::fread(tmp_h.data(), sizeof(uint16_t), n_el, f) != n_el) { std::fclose(f); return false; }
                // Transpose up [dim, rank] -> up_t_f16 [rank, dim] for contiguous AVX2+F16C FMA.
                e.up_t_f16.resize(n_el);
                for (int32_t c = 0; c < dim; ++c) {
                    for (int32_t r = 0; r < rank; ++r) {
                        e.up_t_f16[(size_t) r * dim + c] = tmp_h[(size_t) c * rank + r];
                    }
                }
            }
            if (m == 0 || e.src_blk < 0 || e.src_blk >= n_layers || e.tgt_blk <= e.src_blk ||
                e.tgt_blk >= n_layers || e.tgt_blk < min_tgt_blk) {
                continue;
            }
            const auto & lt = model.layers[e.tgt_blk];
            if (!lt.ffn_gate_inp || !lt.ffn_exp_probs_b) continue;
            if (!read_tensor_f32(lt.ffn_gate_inp, tmp_w) || !read_tensor_f32(lt.ffn_exp_probs_b, e.exp_bias)) {
                continue;
            }
            const int32_t ne = (int32_t) lt.ffn_gate_inp->ne[1];
            if ((int64_t) lt.ffn_gate_inp->ne[0] != dim || (int32_t) e.exp_bias.size() != ne) continue;
            e.n_expert = ne;
            e.w_i8.resize((size_t) ne * dim);
            e.w_scale.resize(ne);
            e.w_sum.resize(ne);
            for (int32_t r = 0; r < ne; ++r) {
                const float * wr = tmp_w.data() + (size_t) r * dim;
                float amax = 0.0f;
                for (int32_t c = 0; c < dim; ++c) amax = std::max(amax, std::fabs(wr[c]));
                const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
                const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                e.w_scale[r] = sc;
                int32_t sum = 0;
                int8_t * qr = e.w_i8.data() + (size_t) r * dim;
                for (int32_t c = 0; c < dim; ++c) {
                    int v = (int) std::lrintf(wr[c] * inv);
                    v = std::max(-127, std::min(127, v));
                    qr[c] = (int8_t) v;
                    sum += v;
                }
                e.w_sum[r] = sum;
            }
            entry_of_src_blk[e.src_blk] = m;
            ++loaded_cnt;
        }
        std::fclose(f);
        if (loaded_cnt == 0 || cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return false;
        for (auto & slot : snapshots) {
            if (cudaHostAlloc(reinterpret_cast<void **>(&slot.cur), size_t(dim) * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&slot.device, size_t(dim) * sizeof(float)) != cudaSuccess ||
                cudaEventCreateWithFlags(&slot.taken, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) {
                return false;
            }
        }
        h_hat.resize(dim);
        tmp_r.resize(std::max(1, rank));
        x_u8.resize(dim);
        scores.resize(512);
        order.resize(512);
        enabled = true;
        worker = std::thread([this]() { worker_loop(); });
        return true;
    }

    int32_t target_for(int32_t src_blk) const {
        if (!enabled || src_blk < 0 || src_blk >= (int32_t) entry_of_src_blk.size()) return -1;
        const int32_t m = entry_of_src_blk[src_blk];
        return m >= 0 ? entries[m].tgt_blk : -1;
    }

    // The exact ID fence has already made cur readable on the snapshot stream.
    cudaEvent_t capture(int32_t src_blk, const ggml_tensor * cur) {
        if (no_copy) return nullptr;
        if (target_for(src_blk) <= src_blk || !cur || !cur->buffer || cur->type != GGML_TYPE_F32 ||
            cur->ne[0] != dim || ggml_nelements(cur) != dim || !ggml_is_contiguous(cur) ||
            ggml_backend_buffer_is_host(cur->buffer)) return nullptr;
        const uint64_t t0 = mono_ns();
        std::unique_lock<std::mutex> lk(mu, std::try_to_lock);
        if (!lk.owns_lock() || count == snapshots.size()) {
            ++jobs_dropped;
            return nullptr;
        }
        auto & slot = snapshots[(head + count) % snapshots.size()];
        slot.src = src_blk;
        slot.epoch = epoch;
        const size_t bytes = size_t(dim) * sizeof(float);
        if (no_d2d) {
            if (cudaMemcpyAsync(slot.cur, cur->data, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                cudaEventRecord(slot.ready, stream) != cudaSuccess) GGML_ABORT("Nemo snapshot submission failed");
            ++count;
            ++jobs_submitted;
            lk.unlock();
            cv.notify_one();
            capture_ns.fetch_add(mono_ns() - t0, std::memory_order_relaxed);
            return slot.ready;
        }
        if (cudaMemcpyAsync(slot.device, cur->data, bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cudaEventRecord(slot.taken, stream) != cudaSuccess ||
            cudaMemcpyAsync(slot.cur, slot.device, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaEventRecord(slot.ready, stream) != cudaSuccess) GGML_ABORT("Nemo snapshot submission failed");
        ++count;
        ++jobs_submitted;
        lk.unlock();
        cv.notify_one();
        capture_ns.fetch_add(mono_ns() - t0, std::memory_order_relaxed);
        return slot.taken;
    }

    // Non-blocking poll for completed prediction.
    bool poll_result(int32_t & tgt_blk, int32_t * out_ids, float * out_scores, int32_t & out_n) {
        if (!enabled) return false;
        std::unique_lock<std::mutex> lk(mu, std::try_to_lock);
        if (!lk.owns_lock() || !has_result) return false;
        has_result = false;
        if (res_epoch != epoch) return false;
        tgt_blk = res_tgt_blk;
        out_n = res_n;
        std::memcpy(out_ids, res_ids, (size_t) out_n * sizeof(int32_t));
        std::memcpy(out_scores, res_scores, (size_t) out_n * sizeof(float));
        return out_n > 0;
    }

    void worker_loop() {
        for (;;) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return stop_flag || count; });
            if (!count) return;
            const auto slot = snapshots[head];
            lk.unlock();
            const uint64_t tw0 = mono_ns();
            if (cudaEventSynchronize(slot.ready) != cudaSuccess) GGML_ABORT("Nemo snapshot DMA failed");
            const uint64_t tw1 = mono_ns();
            ready_wait_ns.fetch_add(tw1 - tw0, std::memory_order_relaxed);
            int32_t ids[10] = {};
            float sc[10] = {};
            if (pause_on_dma && dma_busy.load(std::memory_order_relaxed)) {
                // Avoid DDR4 contention with heavy concurrent pager H2D/D2H transfers.
                jobs_paused_dma.fetch_add(1, std::memory_order_relaxed);
                lk.lock();
                head = (head + 1) % snapshots.size();
                --count;
                continue;
            }
            const int32_t n = no_predict ? 0 : compute_predict(slot.src, slot.cur, ids, sc, 10);
            predict_ns.fetch_add(mono_ns() - tw1, std::memory_order_relaxed);
            jobs_completed.fetch_add(1, std::memory_order_relaxed);
            lk.lock();
            head = (head + 1) % snapshots.size();
            --count;
            if (n > 0) {
                res_epoch = slot.epoch;
                res_tgt_blk = target_for(slot.src);
                res_n = n;
                std::memcpy(res_ids, ids, (size_t) n * sizeof(int32_t));
                std::memcpy(res_scores, sc, (size_t) n * sizeof(float));
                has_result = true;
            }
        }
    }

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("avx2,fma,f16c")))
    static void predict_matvecs_avx2(const entry & e, int32_t D, int32_t R, int32_t kind,
            const float * cur, float * h_hat, float * tmp_r, const uint8_t * x_u8,
            float x_scale, float * scores) {
        if (kind == 1 && !e.down_f16.empty()) {
            for (int32_t r = 0; r < R; ++r) {
                const uint16_t * dr = e.down_f16.data() + (size_t) r * D;
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                for (int32_t c = 0; c < D; c += 16) {
                    const __m256 d0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (dr + c)));
                    const __m256 d1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (dr + c + 8)));
                    acc0 = _mm256_fmadd_ps(d0, _mm256_loadu_ps(cur + c), acc0);
                    acc1 = _mm256_fmadd_ps(d1, _mm256_loadu_ps(cur + c + 8), acc1);
                }
                __m256 s8 = _mm256_add_ps(acc0, acc1);
                __m128 lo = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
                lo = _mm_hadd_ps(lo, lo);
                lo = _mm_hadd_ps(lo, lo);
                tmp_r[r] = _mm_cvtss_f32(lo);
            }
            for (int32_t r = 0; r < R; ++r) {
                const __m256 vr = _mm256_set1_ps(tmp_r[r]);
                const uint16_t * ur = e.up_t_f16.data() + (size_t) r * D;
                for (int32_t c = 0; c < D; c += 8) {
                    const __m256 u0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (ur + c)));
                    __m256 hv = _mm256_loadu_ps(h_hat + c);
                    hv = _mm256_fmadd_ps(u0, vr, hv);
                    _mm256_storeu_ps(h_hat + c, hv);
                }
            }
        }
        if (x_u8 == nullptr) return;
        const int32_t ne = e.n_expert;
        const __m256i ones = _mm256_set1_epi16(1);
        for (int32_t r = 0; r < ne; ++r) {
            const int8_t * wr = e.w_i8.data() + (size_t) r * D;
            __m256i acc = _mm256_setzero_si256();
            for (int32_t c = 0; c < D; c += 32) {
                const __m256i xv = _mm256_loadu_si256((const __m256i *) (x_u8 + c));
                const __m256i wv = _mm256_loadu_si256((const __m256i *) (wr + c));
                const __m256i p = _mm256_maddubs_epi16(xv, wv);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, ones));
            }
            __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            lo = _mm_hadd_epi32(lo, lo);
            lo = _mm_hadd_epi32(lo, lo);
            const int32_t dot = _mm_cvtsi128_si32(lo) - 128 * e.w_sum[r];
            const float logit = float(dot) * x_scale * e.w_scale[r];
            scores[r] = 1.0f / (1.0f + std::exp(-logit)) + e.exp_bias[r];
        }
    }
#endif

    int32_t compute_predict(int32_t src_blk, const float * cur, int32_t * out_ids, float * out_scores, int32_t max_k) {
        if (src_blk < 0 || src_blk >= (int32_t) entry_of_src_blk.size()) return 0;
        const int32_t m = entry_of_src_blk[src_blk];
        if (m < 0) return 0;
        const entry & e = entries[m];
        const int32_t D = dim;
        for (int32_t c = 0; c < D; ++c) {
            h_hat[c] = cur[c] * e.scale[c] + e.bias[c];
        }
        const int32_t ne = e.n_expert;
        scores.resize(ne);
        order.resize(ne);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (use_avx2) {
            if (kind == 1 && !e.down_f16.empty()) {
                predict_matvecs_avx2(e, D, rank, kind, cur, h_hat.data(), tmp_r.data(), nullptr, 0.0f, scores.data());
            }
            float amax = 0.0f;
            for (int32_t c = 0; c < D; ++c) amax = std::max(amax, std::fabs(h_hat[c]));
            const float x_scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float x_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            for (int32_t c = 0; c < D; ++c) {
                int v = (int) std::lrintf(h_hat[c] * x_inv) + 128;
                x_u8[c] = (uint8_t) std::max(1, std::min(255, v));
            }
            predict_matvecs_avx2(e, D, 0, 0, cur, h_hat.data(), tmp_r.data(), x_u8.data(), x_scale, scores.data());
            for (int32_t r = 0; r < ne; ++r) order[r] = r;
        } else
#endif
        {
            if (kind == 1 && !e.down_f16.empty()) {
                const int32_t R = rank;
                for (int32_t r = 0; r < R; ++r) {
                    const uint16_t * dr = e.down_f16.data() + (size_t) r * D;
                    float s = 0.0f;
                    for (int32_t c = 0; c < D; ++c) s += fp16_to_f32(dr[c]) * cur[c];
                    tmp_r[r] = s;
                }
                for (int32_t r = 0; r < R; ++r) {
                    const float tr = tmp_r[r];
                    const uint16_t * ur = e.up_t_f16.data() + (size_t) r * D;
                    for (int32_t c = 0; c < D; ++c) h_hat[c] += fp16_to_f32(ur[c]) * tr;
                }
            }
            float amax = 0.0f;
            for (int32_t c = 0; c < D; ++c) amax = std::max(amax, std::fabs(h_hat[c]));
            const float x_scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float x_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            for (int32_t c = 0; c < D; ++c) {
                int v = (int) std::lrintf(h_hat[c] * x_inv) + 128;
                x_u8[c] = (uint8_t) std::max(1, std::min(255, v));
            }
            const uint8_t * xp = x_u8.data();
            for (int32_t r = 0; r < ne; ++r) {
                const int8_t * wr = e.w_i8.data() + (size_t) r * D;
                int32_t dot = 0;
                for (int32_t c = 0; c < D; ++c) dot += (int32_t(xp[c]) - 128) * int32_t(wr[c]);
                const float logit = float(dot) * x_scale * e.w_scale[r];
                scores[r] = 1.0f / (1.0f + std::exp(-logit)) + e.exp_bias[r];
                order[r] = r;
            }
        }
        const int32_t k = std::min(max_k, ne);
        std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t a, int32_t b) {
            return scores[a] > scores[b];
        });
        int32_t out_n = 0;
        for (int32_t i = 0; i < k; ++i) {
            const int32_t id = order[i];
            if (scores[id] < tau) break;
            out_ids[out_n] = id;
            out_scores[out_n] = scores[id];
            ++out_n;
        }
        return out_n;
    }
};
