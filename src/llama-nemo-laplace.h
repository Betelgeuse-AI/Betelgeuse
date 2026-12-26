#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "llama-model.h"
#include "llama-nemo-cpu-oracle.h"
#include "../research/laplace/laplace.h"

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
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX2__) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)))
#include <immintrin.h>
#endif

// Async CPU Laplace secant lookahead using native router weights and shortcut/logit captures.
// Strictly a speculative hint generator; never alters routing, slot ownership, or model precision.
struct llama_nemo_laplace {
    enum mode_t {
        MODE_F32_REF = 0, // exact laplace::secant_history reference math (M=64, FP32 gate)
        MODE_F16     = 1, // M=64, FP16 gate (AVX2+FMA+F16C)
        MODE_I8      = 2, // M=64, per-row INT8 gate (AVX2 maddubs)
        MODE_I8_M32  = 3, // M=32, FP16 x history, per-row INT8 gate
        MODE_I8_M16  = 4, // M=16, FP16 x history, per-row INT8 gate
        MODE_EMA_I8  = 5, // shortcut + EMA(0.85), per-row INT8 gate, no x history
    };

    static constexpr int D = laplace::dim;
    static constexpr int E = laplace::experts;
    static constexpr int K = laplace::picks;

    struct opt_state {
        int limit = 64;
        bool fp16_x = false;
        bool use_ema = false;
        std::vector<float> x32;
        std::vector<uint16_t> x16;
        std::vector<float> chol;
        std::vector<float> white;
        std::vector<float> ema;
        std::vector<float> pred;
        int used = 0;
        int pending = -1;
        uint64_t generation = 0;
        bool has_ema = false;

        void init(int lim, bool hx, bool em) {
            limit = lim;
            fp16_x = hx;
            use_ema = em;
            reset();
            if (use_ema) {
                ema.assign(E, 0.0f);
            } else {
                if (fp16_x) x16.assign(size_t(lim) * D, 0);
                else x32.assign(size_t(lim) * D, 0.0f);
                chol.assign(size_t(lim) * lim, 0.0f);
                white.assign(size_t(lim) * E, 0.0f);
            }
            pred.assign(E, 0.0f);
        }

        void reset() {
            used = 0;
            pending = -1;
            generation = 0;
            has_ema = false;
        }

        size_t bytes() const {
            return x32.size() * sizeof(float) + x16.size() * sizeof(uint16_t) +
                   chol.size() * sizeof(float) + white.size() * sizeof(float) +
                   ema.size() * sizeof(float) + pred.size() * sizeof(float);
        }
    };

    struct pair_entry {
        int32_t src_blk = -1;
        int32_t tgt_blk = -1;
        int32_t lead_h = 0;
        std::vector<float> inv_gain;  // [D]
        std::vector<float> exp_bias;  // [E]
        std::vector<float> gate_f32;  // [E*D] when MODE_F32_REF
        std::vector<uint16_t> gate_f16; // [E*D] when MODE_F16
        std::vector<int8_t> gate_i8;  // [E*D] when INT8 modes
        std::vector<float> g8_scale;  // [E]
        std::vector<int32_t> g8_sum;  // [E]
        std::unique_ptr<laplace::secant_history> ref_hist;
        opt_state opt_hist;
    };

    struct pred_result {
        uint64_t epoch = 0;
        uint64_t ready_ns = 0;
        int32_t src_blk = -1;
        int32_t tgt_blk = -1;
        int32_t n = 0;
        int32_t ids[K] = {};
        float margins[K] = {};
    };

    bool enabled = false;
    bool shadow = true;
    bool use_avx2 = false;
    bool pause_on_dma = false;
    bool no_copy = false;
    bool no_predict = false;
    mode_t mode = MODE_F32_REF;
    float tau = 0.50f;
    int32_t budget = 2;
    int32_t min_tgt_blk = 0;
    std::vector<int32_t> horizons;
    std::vector<pair_entry> pairs;
    std::vector<std::vector<int32_t>> pairs_by_src;
    std::vector<std::vector<int32_t>> pairs_by_tgt;
    std::vector<uint8_t> need_sc;
    std::vector<uint8_t> need_lg;
    size_t gate_bytes = 0;
    size_t hist_bytes = 0;

    // Worker thread and DMA snapshot ring
    struct snapshot {
        float * sc_host = nullptr;
        float * lg_host = nullptr;
        void * sc_dev = nullptr;
        void * lg_dev = nullptr;
        cudaEvent_t taken = nullptr;
        cudaEvent_t ready = nullptr;
        int32_t blk = -1;
        uint64_t epoch = 0;
        uint64_t reset_gen = 0;
        bool has_sc = false;
        bool has_lg = false;
    };
    std::array<snapshot, 2> snapshots{};
    cudaStream_t stream = nullptr;
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv;
    bool stop_flag = false;
    size_t head = 0;
    size_t count = 0;
    uint64_t epoch = 0;
    uint64_t pending_captures = 0;
    std::atomic<uint64_t> reset_gen{0};
    uint64_t worker_reset_gen = 0;
    std::atomic<bool> dma_busy{false};

    // Bounded output queue drained non-blockingly on main thread
    std::array<pred_result, 16> res_ring{};
    size_t res_head = 0;
    size_t res_count = 0;

    // Worker scratch (heap allocated)
    std::unique_ptr<laplace::workspace> ws;
    alignas(32) float xf[D] = {};
    alignas(32) uint8_t xu[D] = {};
    alignas(32) float zbuf[E] = {};
    alignas(32) float sbuf[E] = {};
    int obuf[E] = {};

    // Telemetry
    std::atomic<uint64_t> jobs_submitted{0};
    std::atomic<uint64_t> jobs_dropped{0};
    std::atomic<uint64_t> jobs_paused_dma{0};
    std::atomic<uint64_t> preds_done{0};
    std::atomic<uint64_t> obs_done{0};
    std::atomic<uint64_t> obs_stale{0};
    std::atomic<uint64_t> capture_ns{0};
    std::atomic<uint64_t> ready_wait_ns{0};
    std::atomic<uint64_t> predict_ns{0};
    std::atomic<uint64_t> observe_ns{0};

    // Main-thread live shadow tracking (for P1/P4 verification)
    struct pending_eval {
        uint64_t epoch = 0;
        uint64_t ready_ns = 0;
        int32_t src_blk = -1;
        int32_t tgt_blk = -1;
        int32_t n_top10 = 0;
        int32_t top10[K] = {};
        int32_t n_hint = 0;
        int32_t hints[K] = {};
        uint8_t hint_cold[K] = {};
    };
    std::vector<pending_eval> evals;
    uint64_t eval_rows = 0;
    uint64_t eval_r10_hits = 0;
    uint64_t eval_hints_issued = 0;
    uint64_t eval_hints_useful = 0;
    uint64_t eval_hints_wasted = 0;
    uint64_t eval_lead_ns_sum = 0;
    uint64_t eval_lead_cnt = 0;

    static uint64_t mono_ns() {
        timespec ts{};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
    }

    static const char * mode_name(mode_t m) {
        switch (m) {
            case MODE_F32_REF: return "f32";
            case MODE_F16:     return "f16";
            case MODE_I8:      return "i8";
            case MODE_I8_M32:  return "i8_m32";
            case MODE_I8_M16:  return "i8_m16";
            case MODE_EMA_I8:  return "ema_i8";
        }
        return "f32";
    }

    static mode_t parse_mode(const char * s) {
        if (!s || !*s) return MODE_F32_REF;
        if (std::strcmp(s, "f16") == 0)    return MODE_F16;
        if (std::strcmp(s, "i8") == 0)     return MODE_I8;
        if (std::strcmp(s, "i8_m32") == 0) return MODE_I8_M32;
        if (std::strcmp(s, "i8_m16") == 0) return MODE_I8_M16;
        if (std::strcmp(s, "ema_i8") == 0) return MODE_EMA_I8;
        return MODE_F32_REF;
    }

    ~llama_nemo_laplace() {
        stop_worker();
        for (auto & slot : snapshots) {
            if (slot.ready) cudaEventDestroy(slot.ready);
            if (slot.taken) cudaEventDestroy(slot.taken);
            if (slot.sc_dev) cudaFree(slot.sc_dev);
            if (slot.lg_dev) cudaFree(slot.lg_dev);
            if (slot.sc_host) cudaFreeHost(slot.sc_host);
            if (slot.lg_host) cudaFreeHost(slot.lg_host);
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

    void request_reset() {
        reset_gen.fetch_add(1, std::memory_order_release);
    }

    bool load(const llama_model & model) {
        const char * en = std::getenv("BEL_NEMO_LAPLACE");
        if (!en || std::atoi(en) == 0) return false;
        if (const char * v = std::getenv("BEL_NEMO_LAPLACE_SHADOW"); v && *v) shadow = std::atoi(v) != 0;
        if (const char * v = std::getenv("BEL_NEMO_LAPLACE_TAU"); v && *v) tau = std::strtof(v, nullptr);
        if (const char * v = std::getenv("BEL_NEMO_LAPLACE_BUDGET"); v && *v) budget = std::max(1, std::min(10, std::atoi(v)));
        if (const char * v = std::getenv("BEL_NEMO_LAPLACE_MIN_IL"); v && *v) min_tgt_blk = std::max(0, std::atoi(v));
        if (const char * v = std::getenv("BEL_NEMO_LAPLACE_PAUSE_DMA"); v && *v) pause_on_dma = std::atoi(v) != 0;
        if (const char * v = std::getenv("BEL_NEMO_LAPLACE_NO_COPY"); v && *v) no_copy = std::atoi(v) != 0;
        if (const char * v = std::getenv("BEL_NEMO_LAPLACE_NO_PREDICT"); v && *v) no_predict = std::atoi(v) != 0;
        mode = parse_mode(std::getenv("BEL_NEMO_LAPLACE_MODE"));
#if defined(__AVX2__)
        use_avx2 = true;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        use_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#endif
        horizons.clear();
        if (const char * hs = std::getenv("BEL_NEMO_LAPLACE_H"); hs && *hs) {
            const char * p = hs;
            while (*p) {
                char * end = nullptr;
                const long h = std::strtol(p, &end, 10);
                if (end == p) { ++p; continue; }
                if (h >= 1 && h < 28 && std::find(horizons.begin(), horizons.end(), (int32_t) h) == horizons.end()) {
                    horizons.push_back((int32_t) h);
                }
                p = end;
                if (*p == ',') ++p;
            }
        }
        if (horizons.empty()) horizons.push_back(2);

        const int32_t n_layers = (int32_t) model.layers.size();
        if (n_layers <= 0) return false;
        std::vector<int32_t> moe_blocks;
        for (int32_t il = 0; il < n_layers; ++il) {
            const auto & l = model.layers[il];
            if (l.ffn_gate_inp && l.ffn_pre_exp_norm && l.ffn_exp_probs_b) {
                if ((int64_t) l.ffn_gate_inp->ne[0] != D || (int64_t) l.ffn_gate_inp->ne[1] != E) {
                    return false;
                }
                moe_blocks.push_back(il);
            }
        }
        if (moe_blocks.size() < 2) return false;

        pairs_by_src.assign(n_layers, {});
        pairs_by_tgt.assign(n_layers, {});
        need_sc.assign(n_layers, 0);
        need_lg.assign(n_layers, 0);
        gate_bytes = 0;
        hist_bytes = 0;

        std::vector<float> tmp_src_gain, tmp_tgt_gain, tmp_w;
        for (int32_t h : horizons) {
            for (size_t m = (size_t) h; m < moe_blocks.size(); ++m) {
                const int32_t src = moe_blocks[m - (size_t) h];
                const int32_t tgt = moe_blocks[m];
                if (tgt < min_tgt_blk) continue;
                const auto & ls = model.layers[src];
                const auto & lt = model.layers[tgt];
                pair_entry pe;
                pe.src_blk = src;
                pe.tgt_blk = tgt;
                pe.lead_h = h;
                if (!llama_nemo_cpu_oracle::read_tensor_f32(ls.ffn_pre_exp_norm, tmp_src_gain) ||
                    !llama_nemo_cpu_oracle::read_tensor_f32(lt.ffn_pre_exp_norm, tmp_tgt_gain) ||
                    !llama_nemo_cpu_oracle::read_tensor_f32(lt.ffn_gate_inp, tmp_w) ||
                    !llama_nemo_cpu_oracle::read_tensor_f32(lt.ffn_exp_probs_b, pe.exp_bias)) {
                    return false;
                }
                if ((int) tmp_src_gain.size() != D || (int) tmp_tgt_gain.size() != D ||
                    (int) tmp_w.size() != E * D || (int) pe.exp_bias.size() != E) {
                    return false;
                }
                pe.inv_gain.resize(D);
                for (int d = 0; d < D; ++d) {
                    pe.inv_gain[d] = std::fabs(tmp_src_gain[d]) >= 1e-6f ? (1.0f / tmp_src_gain[d]) : 0.0f;
                }
                // Fold target pre-expert RMS gain into G = W_b diag(g_b) in FP32 before optional hint packing.
                for (int e = 0; e < E; ++e) {
                    float * wr = tmp_w.data() + size_t(e) * D;
                    for (int d = 0; d < D; ++d) wr[d] *= tmp_tgt_gain[d];
                }
                if (mode == MODE_F32_REF) {
                    pe.gate_f32 = std::move(tmp_w);
                    pe.ref_hist = std::make_unique<laplace::secant_history>();
                    gate_bytes += pe.gate_f32.size() * sizeof(float);
                    hist_bytes += sizeof(laplace::secant_history);
                } else if (mode == MODE_F16) {
                    pe.gate_f16.resize(size_t(E) * D);
                    for (size_t i = 0; i < pe.gate_f16.size(); ++i) {
                        pe.gate_f16[i] = (uint16_t) ggml_fp32_to_fp16(tmp_w[i]);
                    }
                    pe.opt_hist.init(64, false, false);
                    gate_bytes += pe.gate_f16.size() * sizeof(uint16_t);
                    hist_bytes += pe.opt_hist.bytes();
                } else {
                    pe.gate_i8.resize(size_t(E) * D);
                    pe.g8_scale.resize(E);
                    pe.g8_sum.resize(E);
                    for (int e = 0; e < E; ++e) {
                        const float * wr = tmp_w.data() + size_t(e) * D;
                        float amax = 0.0f;
                        for (int d = 0; d < D; ++d) amax = std::max(amax, std::fabs(wr[d]));
                        const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
                        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                        pe.g8_scale[e] = sc;
                        int32_t sm = 0;
                        int8_t * qr = pe.gate_i8.data() + size_t(e) * D;
                        for (int d = 0; d < D; ++d) {
                            int v = std::max(-127, std::min(127, (int) std::lrintf(wr[d] * inv)));
                            qr[d] = (int8_t) v;
                            sm += v;
                        }
                        pe.g8_sum[e] = sm;
                    }
                    const int lim = (mode == MODE_I8_M32) ? 32 : ((mode == MODE_I8_M16) ? 16 : 64);
                    const bool hx = (mode == MODE_I8_M32 || mode == MODE_I8_M16);
                    const bool em = (mode == MODE_EMA_I8);
                    pe.opt_hist.init(lim, hx, em);
                    gate_bytes += pe.gate_i8.size() * sizeof(int8_t) + E * (sizeof(float) + sizeof(int32_t));
                    hist_bytes += pe.opt_hist.bytes();
                }
                const int32_t idx = (int32_t) pairs.size();
                pairs.push_back(std::move(pe));
                pairs_by_src[src].push_back(idx);
                pairs_by_tgt[tgt].push_back(idx);
                need_sc[src] = 1;
                need_lg[tgt] = 1;
            }
        }
        if (pairs.empty()) return false;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return false;
        for (auto & slot : snapshots) {
            if (cudaHostAlloc(reinterpret_cast<void **>(&slot.sc_host), size_t(D) * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void **>(&slot.lg_host), size_t(E) * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&slot.sc_dev, size_t(D) * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&slot.lg_dev, size_t(E) * sizeof(float)) != cudaSuccess ||
                cudaEventCreateWithFlags(&slot.taken, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) {
                return false;
            }
        }
        ws = std::make_unique<laplace::workspace>();
        evals.reserve(64);
        enabled = true;
        worker = std::thread([this]() { worker_loop(); });
        return true;
    }

    cudaEvent_t capture(int32_t blk, const ggml_tensor * sc, const ggml_tensor * lg) {
        if (!enabled || no_copy || blk < 0 || blk >= (int32_t) need_sc.size()) return nullptr;
        const bool want_sc = need_sc[blk] && sc && sc->buffer && sc->type == GGML_TYPE_F32 &&
                             sc->ne[0] == D && ggml_nelements(sc) == D && ggml_is_contiguous(sc) &&
                             !ggml_backend_buffer_is_host(sc->buffer);
        const bool want_lg = need_lg[blk] && lg && lg->buffer && lg->type == GGML_TYPE_F32 &&
                             lg->ne[0] == E && ggml_nelements(lg) == E && ggml_is_contiguous(lg) &&
                             !ggml_backend_buffer_is_host(lg->buffer);
        if (!want_sc && !want_lg) return nullptr;
        const uint64_t t0 = mono_ns();
        std::unique_lock<std::mutex> lk(mu, std::try_to_lock);
        if (!lk.owns_lock() || count == snapshots.size()) {
            ++jobs_dropped;
            return nullptr;
        }
        auto & slot = snapshots[(head + count) % snapshots.size()];
        slot.blk = blk;
        slot.epoch = epoch;
        slot.reset_gen = reset_gen.load(std::memory_order_acquire);
        slot.has_sc = want_sc;
        slot.has_lg = want_lg;
        if (want_sc) {
            const size_t bytes = size_t(D) * sizeof(float);
            if (cudaMemcpyAsync(slot.sc_dev, sc->data, bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                GGML_ABORT("Nemo Laplace shortcut D2D failed");
            }
        }
        if (want_lg) {
            const size_t bytes = size_t(E) * sizeof(float);
            if (cudaMemcpyAsync(slot.lg_dev, lg->data, bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                GGML_ABORT("Nemo Laplace logits D2D failed");
            }
        }
        if (cudaEventRecord(slot.taken, stream) != cudaSuccess) GGML_ABORT("Nemo Laplace taken event failed");
        if (want_sc) {
            const size_t bytes = size_t(D) * sizeof(float);
            if (cudaMemcpyAsync(slot.sc_host, slot.sc_dev, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                GGML_ABORT("Nemo Laplace shortcut D2H failed");
            }
        }
        if (want_lg) {
            const size_t bytes = size_t(E) * sizeof(float);
            if (cudaMemcpyAsync(slot.lg_host, slot.lg_dev, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                GGML_ABORT("Nemo Laplace logits D2H failed");
            }
        }
        if (cudaEventRecord(slot.ready, stream) != cudaSuccess) GGML_ABORT("Nemo Laplace ready event failed");
        ++count;
        ++jobs_submitted;
        lk.unlock();
        cv.notify_one();
        capture_ns.fetch_add(mono_ns() - t0, std::memory_order_relaxed);
        return slot.taken;
    }

    int drain_results(pred_result * out, int max_out) {
        if (!enabled || max_out <= 0) return 0;
        std::unique_lock<std::mutex> lk(mu, std::try_to_lock);
        if (!lk.owns_lock() || !res_count) return 0;
        int n = 0;
        while (res_count > 0 && n < max_out) {
            const auto & r = res_ring[res_head];
            res_head = (res_head + 1) % res_ring.size();
            --res_count;
            if (r.epoch == epoch) {
                out[n++] = r;
            }
        }
        return n;
    }

    // Track live shadow accuracy and lead time using authoritative routed IDs at target lookup.
    void record_hint_eval(const pred_result & r, const int32_t * sel_hints, const uint8_t * is_cold, int32_t n_hints) {
        pending_eval ev;
        ev.epoch = r.epoch;
        ev.ready_ns = r.ready_ns;
        ev.src_blk = r.src_blk;
        ev.tgt_blk = r.tgt_blk;
        ev.n_top10 = std::min(r.n, K);
        std::memcpy(ev.top10, r.ids, size_t(ev.n_top10) * sizeof(int32_t));
        ev.n_hint = std::min(n_hints, K);
        for (int i = 0; i < ev.n_hint; ++i) {
            ev.hints[i] = sel_hints[i];
            ev.hint_cold[i] = is_cold[i];
        }
        evals.push_back(ev);
    }

    void observe_truth(int32_t il, const int32_t * truth_ids, int32_t n_used) {
        if (!enabled || evals.empty()) return;
        const uint64_t now = mono_ns();
        size_t keep = 0;
        for (size_t i = 0; i < evals.size(); ++i) {
            const auto & ev = evals[i];
            if (ev.epoch != epoch || ev.tgt_blk < il) continue;
            if (ev.tgt_blk == il) {
                ++eval_rows;
                for (int j = 0; j < ev.n_top10; ++j) {
                    for (int t = 0; t < n_used; ++t) {
                        if (ev.top10[j] == truth_ids[t]) { ++eval_r10_hits; break; }
                    }
                }
                for (int j = 0; j < ev.n_hint; ++j) {
                    if (!ev.hint_cold[j]) continue;
                    ++eval_hints_issued;
                    bool hit = false;
                    for (int t = 0; t < n_used; ++t) {
                        if (ev.hints[j] == truth_ids[t]) { hit = true; break; }
                    }
                    if (hit) {
                        ++eval_hints_useful;
                        if (now > ev.ready_ns) {
                            eval_lead_ns_sum += now - ev.ready_ns;
                            ++eval_lead_cnt;
                        }
                    } else {
                        ++eval_hints_wasted;
                    }
                }
                continue;
            }
            evals[keep++] = ev;
        }
        evals.resize(keep);
    }

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __attribute__((target("avx2,fma,f16c")))
    static float hsum256_avx2(__m256 v) {
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        lo = _mm_hadd_ps(lo, lo);
        lo = _mm_hadd_ps(lo, lo);
        return _mm_cvtss_f32(lo);
    }

    __attribute__((target("avx2,fma,f16c")))
    static void compute_f16_avx2(const pair_entry & pe, const float * sc, float * xf, float * z, opt_state & st, bool use_ema) {
        for (int d = 0; d < D; d += 8) {
            _mm256_store_ps(xf + d, _mm256_mul_ps(_mm256_loadu_ps(sc + d), _mm256_loadu_ps(pe.inv_gain.data() + d)));
        }
        for (int e = 0; e < E; ++e) {
            const uint16_t * gr = pe.gate_f16.data() + size_t(e) * D;
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            for (int d = 0; d < D; d += 16) {
                const __m256 g0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (gr + d)));
                const __m256 g1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (gr + d + 8)));
                s0 = _mm256_fmadd_ps(g0, _mm256_load_ps(xf + d), s0);
                s1 = _mm256_fmadd_ps(g1, _mm256_load_ps(xf + d + 8), s1);
            }
            z[e] = hsum256_avx2(_mm256_add_ps(s0, s1));
        }
        if (use_ema) {
            if (st.has_ema) {
                for (int e = 0; e < E; e += 8) {
                    _mm256_store_ps(z + e, _mm256_add_ps(_mm256_load_ps(z + e), _mm256_loadu_ps(st.ema.data() + e)));
                }
            }
            return;
        }
        if (st.used == st.limit) st.used = 0;
        const int i = st.used;
        const int L = st.limit;
        float * xi = st.x32.data() + size_t(i) * D;
        std::memcpy(xi, xf, size_t(D) * sizeof(float));
        float * ci = st.chol.data() + size_t(i) * L;
        for (int j = 0; j <= i; ++j) {
            const float * xj = st.x32.data() + size_t(j) * D;
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            for (int d = 0; d < D; d += 16) {
                s0 = _mm256_fmadd_ps(_mm256_load_ps(xf + d), _mm256_loadu_ps(xj + d), s0);
                s1 = _mm256_fmadd_ps(_mm256_load_ps(xf + d + 8), _mm256_loadu_ps(xj + d + 8), s1);
            }
            const float a = hsum256_avx2(_mm256_add_ps(s0, s1)) / D;
            float v = 1.0f + a + a * a;
            const float * cj = st.chol.data() + size_t(j) * L;
            for (int k = 0; k < j; ++k) v -= ci[k] * cj[k];
            ci[j] = (i == j) ? std::sqrt(v + 0.25f) : (v / cj[j]);
        }
        for (int j = 0; j < i; ++j) {
            const __m256 cv = _mm256_set1_ps(ci[j]);
            const float * wj = st.white.data() + size_t(j) * E;
            for (int e = 0; e < E; e += 8) {
                _mm256_store_ps(z + e, _mm256_fmadd_ps(cv, _mm256_loadu_ps(wj + e), _mm256_load_ps(z + e)));
            }
        }
    }

    __attribute__((target("avx2,fma,f16c")))
    static void compute_i8_avx2(const pair_entry & pe, const float * sc, float * xf, uint8_t * xu, float * z, opt_state & st) {
        for (int d = 0; d < D; d += 8) {
            _mm256_store_ps(xf + d, _mm256_mul_ps(_mm256_loadu_ps(sc + d), _mm256_loadu_ps(pe.inv_gain.data() + d)));
        }
        float amax = 0.0f;
        for (int d = 0; d < D; ++d) amax = std::max(amax, std::fabs(xf[d]));
        const float x_sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float x_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        for (int d = 0; d < D; ++d) {
            xu[d] = (uint8_t) std::max(1, std::min(255, (int) std::lrintf(xf[d] * x_inv) + 128));
        }
        const __m256i ones = _mm256_set1_epi16(1);
        for (int e = 0; e < E; ++e) {
            const int8_t * wr = pe.gate_i8.data() + size_t(e) * D;
            __m256i acc = _mm256_setzero_si256();
            for (int d = 0; d < D; d += 32) {
                const __m256i p16 = _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *) (xu + d)),
                                                         _mm256_loadu_si256((const __m256i *) (wr + d)));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
            }
            __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
            lo = _mm_hadd_epi32(lo, lo);
            lo = _mm_hadd_epi32(lo, lo);
            z[e] = float(_mm_cvtsi128_si32(lo) - 128 * pe.g8_sum[e]) * x_sc * pe.g8_scale[e];
        }
        if (st.use_ema) {
            if (st.has_ema) {
                for (int e = 0; e < E; e += 8) {
                    _mm256_store_ps(z + e, _mm256_add_ps(_mm256_load_ps(z + e), _mm256_loadu_ps(st.ema.data() + e)));
                }
            }
            return;
        }
        if (st.used == st.limit) st.used = 0;
        const int i = st.used;
        const int L = st.limit;
        float * ci = st.chol.data() + size_t(i) * L;
        if (st.fp16_x) {
            uint16_t * xi = st.x16.data() + size_t(i) * D;
            for (int d = 0; d < D; d += 8) {
                _mm_storeu_si128((__m128i *) (xi + d), _mm256_cvtps_ph(_mm256_load_ps(xf + d), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            }
            for (int j = 0; j <= i; ++j) {
                const uint16_t * xj = st.x16.data() + size_t(j) * D;
                __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                for (int d = 0; d < D; d += 16) {
                    s0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (xj + d))), _mm256_load_ps(xf + d), s0);
                    s1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (xj + d + 8))), _mm256_load_ps(xf + d + 8), s1);
                }
                const float a = hsum256_avx2(_mm256_add_ps(s0, s1)) / D;
                float v = 1.0f + a + a * a;
                const float * cj = st.chol.data() + size_t(j) * L;
                for (int k = 0; k < j; ++k) v -= ci[k] * cj[k];
                ci[j] = (i == j) ? std::sqrt(v + 0.25f) : (v / cj[j]);
            }
        } else {
            float * xi = st.x32.data() + size_t(i) * D;
            std::memcpy(xi, xf, size_t(D) * sizeof(float));
            for (int j = 0; j <= i; ++j) {
                const float * xj = st.x32.data() + size_t(j) * D;
                __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
                for (int d = 0; d < D; d += 16) {
                    s0 = _mm256_fmadd_ps(_mm256_load_ps(xf + d), _mm256_loadu_ps(xj + d), s0);
                    s1 = _mm256_fmadd_ps(_mm256_load_ps(xf + d + 8), _mm256_loadu_ps(xj + d + 8), s1);
                }
                const float a = hsum256_avx2(_mm256_add_ps(s0, s1)) / D;
                float v = 1.0f + a + a * a;
                const float * cj = st.chol.data() + size_t(j) * L;
                for (int k = 0; k < j; ++k) v -= ci[k] * cj[k];
                ci[j] = (i == j) ? std::sqrt(v + 0.25f) : (v / cj[j]);
            }
        }
        for (int j = 0; j < i; ++j) {
            const __m256 cv = _mm256_set1_ps(ci[j]);
            const float * wj = st.white.data() + size_t(j) * E;
            for (int e = 0; e < E; e += 8) {
                _mm256_store_ps(z + e, _mm256_fmadd_ps(cv, _mm256_loadu_ps(wj + e), _mm256_load_ps(z + e)));
            }
        }
    }
#endif

    void select_from_z(const float * z, const float * bias, int32_t * out_ids, float * out_mar) {
        for (int e = 0; e < E; ++e) {
            sbuf[e] = 1.0f / (1.0f + std::exp(-z[e])) + bias[e];
            obuf[e] = e;
        }
        std::partial_sort(obuf, obuf + K + 1, obuf + E, [&](int a, int b) {
            return sbuf[a] > sbuf[b] || (sbuf[a] == sbuf[b] && a < b);
        });
        const float cutoff = sbuf[obuf[K]];
        for (int i = 0; i < K; ++i) {
            const int e = obuf[i];
            const float p = std::clamp(cutoff - bias[e], 1e-7f, 1.0f - 1e-7f);
            out_ids[i] = e;
            out_mar[i] = z[e] - std::log(p / (1.0f - p));
        }
    }

    void run_observe(pair_entry & pe, uint64_t ep, int32_t tgt, const float * logits) {
        if (mode == MODE_F32_REF) {
            if (pe.ref_hist->observe(ep, tgt, logits)) {
                obs_done.fetch_add(1, std::memory_order_relaxed);
            } else {
                obs_stale.fetch_add(1, std::memory_order_relaxed);
            }
            return;
        }
        auto & st = pe.opt_hist;
        if (st.pending < 0 || st.pending != tgt || st.generation != ep) {
            obs_stale.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (st.use_ema) {
            for (int e = 0; e < E; ++e) {
                const float err = logits[e] - st.pred[e];
                if (!std::isfinite(err)) { st.reset(); obs_stale.fetch_add(1, std::memory_order_relaxed); return; }
                st.ema[e] = st.has_ema ? (0.85f * st.ema[e] + 0.15f * err) : err;
            }
            st.has_ema = true;
            st.pending = -1;
            obs_done.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        const float inv_d = 1.0f / st.chol[size_t(st.used) * st.limit + st.used];
        float * wi = st.white.data() + size_t(st.used) * E;
        for (int e = 0; e < E; ++e) {
            wi[e] = (logits[e] - st.pred[e]) * inv_d;
            if (!std::isfinite(wi[e])) { st.reset(); obs_stale.fetch_add(1, std::memory_order_relaxed); return; }
        }
        st.pending = -1;
        ++st.used;
        obs_done.fetch_add(1, std::memory_order_relaxed);
    }

    int run_predict(pair_entry & pe, uint64_t ep, const float * sc, pred_result & out) {
        if (mode == MODE_F32_REF) {
            auto & rh = *pe.ref_hist;
            if (rh.pending >= 0 && rh.generation != ep) rh.pending = -1;
            laplace::hint hints[K];
            const int n = rh.predict(sc, pe.inv_gain.data(), pe.gate_f32.data(), pe.exp_bias.data(),
                                     ep, pe.src_blk, pe.tgt_blk, *ws, hints);
            if (n <= 0) return 0;
            out.epoch = ep;
            out.src_blk = pe.src_blk;
            out.tgt_blk = pe.tgt_blk;
            out.n = n;
            for (int i = 0; i < n; ++i) {
                out.ids[i] = hints[i].expert;
                out.margins[i] = hints[i].margin;
            }
            return n;
        }
        auto & st = pe.opt_hist;
        if (st.pending >= 0 && st.generation != ep) st.pending = -1;
        if (st.pending >= 0) return 0;
        if (mode == MODE_F16) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (use_avx2) compute_f16_avx2(pe, sc, xf, zbuf, st, false);
            else
#endif
            {
                for (int d = 0; d < D; ++d) xf[d] = sc[d] * pe.inv_gain[d];
                for (int e = 0; e < E; ++e) {
                    const uint16_t * gr = pe.gate_f16.data() + size_t(e) * D;
                    float s = 0.0f;
                    for (int d = 0; d < D; ++d) s += ggml_fp16_to_fp32(ggml_fp16_t(gr[d])) * xf[d];
                    zbuf[e] = s;
                }
                if (st.used == st.limit) st.used = 0;
                const int i = st.used, L = st.limit;
                std::memcpy(st.x32.data() + size_t(i) * D, xf, size_t(D) * sizeof(float));
                float * ci = st.chol.data() + size_t(i) * L;
                for (int j = 0; j <= i; ++j) {
                    const float * xj = st.x32.data() + size_t(j) * D;
                    float a = 0.0f;
                    for (int d = 0; d < D; ++d) a += xf[d] * xj[d];
                    a /= D;
                    float v = 1.0f + a + a * a;
                    const float * cj = st.chol.data() + size_t(j) * L;
                    for (int k = 0; k < j; ++k) v -= ci[k] * cj[k];
                    ci[j] = (i == j) ? std::sqrt(v + 0.25f) : (v / cj[j]);
                }
                for (int j = 0; j < i; ++j) {
                    const float * wj = st.white.data() + size_t(j) * E;
                    for (int e = 0; e < E; ++e) zbuf[e] += ci[j] * wj[e];
                }
            }
        } else {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (use_avx2) {
                compute_i8_avx2(pe, sc, xf, xu, zbuf, st);
            } else
#endif
            {
                for (int d = 0; d < D; ++d) xf[d] = sc[d] * pe.inv_gain[d];
                float amax = 0.0f;
                for (int d = 0; d < D; ++d) amax = std::max(amax, std::fabs(xf[d]));
                const float x_sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
                const float x_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
                for (int d = 0; d < D; ++d) xu[d] = (uint8_t) std::max(1, std::min(255, (int) std::lrintf(xf[d] * x_inv) + 128));
                for (int e = 0; e < E; ++e) {
                    const int8_t * wr = pe.gate_i8.data() + size_t(e) * D;
                    int32_t dot = 0;
                    for (int d = 0; d < D; ++d) dot += (int32_t(xu[d]) - 128) * int32_t(wr[d]);
                    zbuf[e] = float(dot) * x_sc * pe.g8_scale[e];
                }
                if (st.use_ema && st.has_ema) {
                    for (int e = 0; e < E; ++e) zbuf[e] += st.ema[e];
                }
            }
        }
        // Check diagonal validity before selecting.
        if (!st.use_ema) {
            const float diag = st.chol[size_t(st.used) * st.limit + st.used];
            if (!(diag > 0.0f) || !std::isfinite(diag)) { st.reset(); return 0; }
        }
        for (int e = 0; e < E; ++e) {
            if (!std::isfinite(zbuf[e])) { st.reset(); return 0; }
        }
        std::copy_n(zbuf, E, st.pred.data());
        select_from_z(zbuf, pe.exp_bias.data(), out.ids, out.margins);
        out.epoch = ep;
        out.src_blk = pe.src_blk;
        out.tgt_blk = pe.tgt_blk;
        out.n = K;
        st.pending = pe.tgt_blk;
        st.generation = ep;
        return K;
    }

    void worker_loop() {
        for (;;) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&]() { return stop_flag || count; });
            if (!count) return;
            const auto slot = snapshots[head];
            lk.unlock();

            const uint64_t tw0 = mono_ns();
            if (cudaEventSynchronize(slot.ready) != cudaSuccess) GGML_ABORT("Nemo Laplace DMA failed");
            const uint64_t tw1 = mono_ns();
            ready_wait_ns.fetch_add(tw1 - tw0, std::memory_order_relaxed);

            if (slot.reset_gen != worker_reset_gen) {
                worker_reset_gen = slot.reset_gen;
                for (auto & p : pairs) {
                    if (p.ref_hist) p.ref_hist->reset();
                    else p.opt_hist.reset();
                }
            }

            if (slot.has_lg && !no_predict) {
                const uint64_t to0 = mono_ns();
                for (int32_t pi : pairs_by_tgt[slot.blk]) {
                    run_observe(pairs[pi], slot.epoch, slot.blk, slot.lg_host);
                }
                observe_ns.fetch_add(mono_ns() - to0, std::memory_order_relaxed);
            }

            pred_result local_res[4];
            int n_res = 0;
            if (slot.has_sc && !no_predict) {
                if (pause_on_dma && dma_busy.load(std::memory_order_relaxed)) {
                    jobs_paused_dma.fetch_add(1, std::memory_order_relaxed);
                } else {
                    const uint64_t tp0 = mono_ns();
                    for (int32_t pi : pairs_by_src[slot.blk]) {
                        if (n_res >= 4) break;
                        if (run_predict(pairs[pi], slot.epoch, slot.sc_host, local_res[n_res]) > 0) {
                            local_res[n_res].ready_ns = mono_ns();
                            preds_done.fetch_add(1, std::memory_order_relaxed);
                            ++n_res;
                        }
                    }
                    predict_ns.fetch_add(mono_ns() - tp0, std::memory_order_relaxed);
                }
            }

            lk.lock();
            head = (head + 1) % snapshots.size();
            --count;
            for (int i = 0; i < n_res; ++i) {
                if (res_count == res_ring.size()) {
                    res_head = (res_head + 1) % res_ring.size();
                    --res_count;
                }
                res_ring[(res_head + res_count) % res_ring.size()] = local_res[i];
                ++res_count;
            }
        }
    }
};
