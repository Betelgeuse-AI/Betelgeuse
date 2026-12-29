#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>

// Unified deadline-aware SSD I/O coordinator for FluxAeros (experts) and BasinKV (lossless F16 context).
// Coordinates 3 logical queues on a single NVMe controller:
//   Q0: KV_DEMAND (active MQA layer, earliest deadline - blocks attention output, wo, and shared FFN)
//   Q1: EXPERT_DEMAND (active MoE layer - held on SSD-overflow MQA layers until Q0 finishes NVMe reads)
//   Q2: EXPERT_PREFETCH (speculative future layers - gated whenever Q0 or Q1 is active or imminent)
struct fluxaeros_io_sched {
    enum mode_t : int {
        MODE_LEGACY          = 0, // immediate expert submit at pager::start (KV blocked behind experts)
        MODE_KV_FIRST_DRAIN  = 1, // hold Q1 on overflow MQA layers until Q0 CQEs complete, then release Q1
        MODE_KV_FIRST_SUBMIT = 2, // hold Q1 until Q0 SQEs are submitted (overlaps on NVMe queue)
        MODE_KV_FIRST_SEG    = 3, // MODE_KV_FIRST_DRAIN + segmented expert reads (exp_seg_bytes)
        MODE_ADAPTIVE        = 4, // MODE_KV_FIRST_DRAIN + adaptive QD + starvation guard + optional seg
        MODE_DOORBELL_V2     = 5, // paced Q1 start during idx GPU scan, yield on Q0 busy, full pump on KV_EV_DONE
        MODE_DOORBELL_V3     = 6, // issue before latent projection and drain whole-expert CQEs during KV waits
    };

    enum kv_event_t : int {
        KV_EV_START     = 0, // KV burst about to build/submit
        KV_EV_SUBMITTED = 1, // KV SQEs submitted to NVMe
        KV_EV_DONE      = 2, // KV CQEs completed (release held Q1 before CPU memcpy!)
        KV_EV_NO_MISS   = 3, // 0 KV SSD misses (release held Q1 immediately)
    };

    using release_cb_t = void (*)(void * user, int32_t il, int kv_event);

    static uint64_t mono_ns() {
        timespec ts{};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
    }

    static int size_bucket(size_t bytes) {
        if (bytes <= 4096)         return 0; // <= 4 KiB
        if (bytes <= 256 * 1024)   return 1; // <= 256 KiB
        if (bytes <= 512 * 1024)   return 2; // <= 512 KiB
        if (bytes <= 1024 * 1024)  return 3; // <= 1 MiB
        if (bytes <= 2048 * 1024)  return 4; // <= 2 MiB
        return 5;                            // > 2 MiB
    }

    int      mode              = MODE_KV_FIRST_DRAIN;
    size_t   exp_seg_bytes     = 256ULL * 1024ULL; // 256 KiB matches NVMe max_sectors_kb; 0 = whole expert (3.1875 MiB)
    int      exp_qd            = 32;    // max in-flight expert SQEs
    int      v2_pre_qd         = 8;     // initial Q1 segment QD during idx GPU scan in MODE_DOORBELL_V2
    int      v2_kv_qd          = 0;     // Q1 segment QD while kv_io_busy in MODE_DOORBELL_V2 (0 = pause)
    int      kv_qd             = 32;    // adaptive KV queue depth ceiling
    uint64_t hold_deadline_ns  = 40000000ULL; // 40 ms hard cap before starving Q1
    int      max_starve_streak = 4;

    std::array<uint8_t, 256> mqa_ssd_mask{}; // 1 if layer il is BasinKV SSD-overflow managed
    std::atomic<bool>        kv_io_busy{false};
    std::atomic<bool>        kv_hold_active{false};
    std::atomic<int32_t>     kv_hold_il{-1};
    std::atomic<int32_t>     kv_expect_il{-1};

    mutable std::mutex mu;
    release_cb_t       release_cb      = nullptr;
    void *             release_user    = nullptr;
    uint64_t           hold_start_ns   = 0;
    uint64_t           last_exp_cqe_ns = 0;
    int                kv_win_streak   = 0;
    int                exp_win_streak  = 0;

    // Unified telemetry
    std::atomic<uint64_t> stat_kv_bursts{0};
    std::atomic<uint64_t> stat_kv_holds{0};
    std::atomic<uint64_t> stat_kv_rel_done{0};
    std::atomic<uint64_t> stat_kv_rel_nomiss{0};
    std::atomic<uint64_t> stat_kv_rel_submit{0};
    std::atomic<uint64_t> stat_kv_rel_finish{0};
    std::atomic<uint64_t> stat_kv_rel_timeout{0};
    std::atomic<uint64_t> stat_kv_hold_ns{0};
    std::atomic<uint64_t> stat_pf_paused_kv{0};
    std::atomic<uint64_t> stat_exp_dem_ops{0};
    std::atomic<uint64_t> stat_exp_dem_bytes{0};
    std::atomic<uint64_t> stat_exp_dem_lat_ns{0};
    std::atomic<uint64_t> stat_exp_dem_lat_max_ns{0};
    std::atomic<uint64_t> stat_exp_batch_ns{0};
    std::atomic<uint64_t> stat_exp_idle_ns{0};
    std::atomic<uint64_t> stat_exp_batches{0};
    std::atomic<uint64_t> stat_exp_seg_sqes{0};
    std::array<std::atomic<uint64_t>, 6> stat_size_hist{};

    fluxaeros_io_sched() {
        mqa_ssd_mask.fill(0);
        for (auto & c : stat_size_hist) c.store(0, std::memory_order_relaxed);
        if (const char * e = std::getenv("BEL_NEMO_SCHED_MODE"); e && *e) {
            mode = std::max(0, std::min(6, std::atoi(e)));
        }
        if (const char * vq = std::getenv("BEL_NEMO_V2_PRE_QD"); vq && *vq) {
            v2_pre_qd = std::max(0, std::min(32, std::atoi(vq)));
        }
        if (const char * vk = std::getenv("BEL_NEMO_V2_KV_QD"); vk && *vk) {
            v2_kv_qd = std::max(0, std::min(32, std::atoi(vk)));
        }
        if (const char * s = std::getenv("BEL_NEMO_EXP_SEG_KB"); s && *s) {
            const int kb = std::atoi(s);
            exp_seg_bytes = (kb >= 64) ? (size_t(kb) * 1024ULL) : 0;
        }
        if (mode == MODE_KV_FIRST_SEG && exp_seg_bytes == 0) {
            exp_seg_bytes = 512ULL * 1024ULL; // default 512 KiB segmentation for MODE_KV_FIRST_SEG
        }
        if (const char * q = std::getenv("BEL_NEMO_EXP_QD"); q && *q) {
            exp_qd = std::max(1, std::min(128, std::atoi(q)));
        }
        if (const char * kq = std::getenv("BEL_NEMO_BASINKV_QD"); kq && *kq) {
            kv_qd = std::max(1, std::min(64, std::atoi(kq)));
        }
        if (const char * hd = std::getenv("BEL_NEMO_KV_HOLD_MS"); hd && *hd) {
            const int ms = std::max(1, std::atoi(hd));
            hold_deadline_ns = uint64_t(ms) * 1000000ULL;
        }
    }

    void set_release_callback(release_cb_t cb, void * user) {
        std::lock_guard<std::mutex> lk(mu);
        release_cb = cb;
        release_user = user;
    }

    void register_mqa_ssd_layer(int32_t il, bool enabled) {
        if (il >= 0 && il < int32_t(mqa_ssd_mask.size())) {
            mqa_ssd_mask[size_t(il)] = enabled ? 1 : 0;
        }
    }

    bool is_mqa_ssd_layer(int32_t il) const {
        return il >= 0 && il < int32_t(mqa_ssd_mask.size()) && mqa_ssd_mask[size_t(il)] != 0;
    }

    bool should_hold_experts(int32_t il) const {
        if (mode == MODE_LEGACY || mode == MODE_DOORBELL_V2 || mode == MODE_DOORBELL_V3) return false;
        if (!is_mqa_ssd_layer(il)) return false;
        if (mode == MODE_ADAPTIVE && kv_win_streak >= max_starve_streak) {
            return false;
        }
        return true;
    }

    bool should_pause_prefetch(int32_t active_il) const {
        if (kv_io_busy.load(std::memory_order_relaxed)) return true;
        if (kv_hold_active.load(std::memory_order_relaxed)) return true;
        if (mode != MODE_LEGACY && active_il >= 0 && is_mqa_ssd_layer(active_il) &&
            kv_expect_il.load(std::memory_order_relaxed) == active_il) {
            return true;
        }
        return false;
    }

    int effective_kv_qd(size_t n_misses) const {
        if (mode != MODE_ADAPTIVE) return kv_qd;
        if (n_misses <= 16) return std::min(kv_qd, 16);
        if (n_misses <= 64) return std::min(kv_qd, 24);
        return kv_qd;
    }

    void note_hold_begin(int32_t il) {
        std::lock_guard<std::mutex> lk(mu);
        kv_hold_active.store(true, std::memory_order_release);
        kv_hold_il.store(il, std::memory_order_release);
        kv_expect_il.store(il, std::memory_order_release);
        hold_start_ns = mono_ns();
        stat_kv_holds.fetch_add(1, std::memory_order_relaxed);
    }

    void note_hold_released(int reason) {
        std::lock_guard<std::mutex> lk(mu);
        if (!kv_hold_active.exchange(false, std::memory_order_acq_rel)) return;
        const uint64_t now = mono_ns();
        if (hold_start_ns > 0 && now > hold_start_ns) {
            stat_kv_hold_ns.fetch_add(now - hold_start_ns, std::memory_order_relaxed);
        }
        hold_start_ns = 0;
        kv_hold_il.store(-1, std::memory_order_release);
        kv_expect_il.store(-1, std::memory_order_release);
        if (reason == KV_EV_DONE) {
            stat_kv_rel_done.fetch_add(1, std::memory_order_relaxed);
            ++kv_win_streak;
            exp_win_streak = 0;
        } else if (reason == KV_EV_NO_MISS) {
            stat_kv_rel_nomiss.fetch_add(1, std::memory_order_relaxed);
        } else if (reason == KV_EV_SUBMITTED) {
            stat_kv_rel_submit.fetch_add(1, std::memory_order_relaxed);
            ++kv_win_streak;
        } else if (reason == 100) {
            stat_kv_rel_finish.fetch_add(1, std::memory_order_relaxed);
            kv_win_streak = 0;
            ++exp_win_streak;
        } else if (reason == 101) {
            stat_kv_rel_timeout.fetch_add(1, std::memory_order_relaxed);
            kv_win_streak = 0;
            ++exp_win_streak;
        }
    }

    void notify_kv_event(int32_t il, int ev) {
        if (ev == KV_EV_START) {
            kv_io_busy.store(true, std::memory_order_release);
            stat_kv_bursts.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (ev == KV_EV_DONE || ev == KV_EV_NO_MISS) {
            kv_io_busy.store(false, std::memory_order_release);
        }
        release_cb_t cb = nullptr;
        void * user = nullptr;
        bool should_release = false;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (kv_hold_active.load(std::memory_order_relaxed)) {
                const int32_t hil = kv_hold_il.load(std::memory_order_relaxed);
                if (hil == il || il < 0) {
                    if (ev == KV_EV_SUBMITTED && mode == MODE_KV_FIRST_SUBMIT) {
                        should_release = true;
                    } else if (ev == KV_EV_DONE || ev == KV_EV_NO_MISS) {
                        should_release = true;
                    }
                }
            } else if (mode == MODE_DOORBELL_V2 && (ev == KV_EV_DONE || ev == KV_EV_NO_MISS)) {
                // Resume full-QD expert segment pumping immediately after Q0 finishes.
                should_release = true;
            }
            if (should_release) {
                cb = release_cb;
                user = release_user;
            }
        }
        if (should_release && cb) {
            cb(user, il, ev);
        }
    }

    void record_io_size(size_t bytes) {
        stat_size_hist[size_t(size_bucket(bytes))].fetch_add(1, std::memory_order_relaxed);
    }

    void record_exp_batch_begin(uint64_t t_ns) {
        std::lock_guard<std::mutex> lk(mu);
        if (last_exp_cqe_ns > 0 && t_ns > last_exp_cqe_ns) {
            stat_exp_idle_ns.fetch_add(t_ns - last_exp_cqe_ns, std::memory_order_relaxed);
        }
    }

    void record_exp_batch_end(uint64_t t_start_ns, uint64_t t_end_ns, uint64_t ops, uint64_t bytes) {
        if (ops == 0) return;
        const uint64_t dt = t_end_ns > t_start_ns ? (t_end_ns - t_start_ns) : 0;
        stat_exp_dem_ops.fetch_add(ops, std::memory_order_relaxed);
        stat_exp_dem_bytes.fetch_add(bytes, std::memory_order_relaxed);
        stat_exp_dem_lat_ns.fetch_add(dt, std::memory_order_relaxed);
        stat_exp_batch_ns.fetch_add(dt, std::memory_order_relaxed);
        stat_exp_batches.fetch_add(1, std::memory_order_relaxed);
        uint64_t prev = stat_exp_dem_lat_max_ns.load(std::memory_order_relaxed);
        while (dt > prev && !stat_exp_dem_lat_max_ns.compare_exchange_weak(prev, dt, std::memory_order_relaxed)) {}
        std::lock_guard<std::mutex> lk(mu);
        last_exp_cqe_ns = t_end_ns;
    }

    void log_summary(const char * tag) const {
        const uint64_t batches = stat_exp_batches.load();
        const uint64_t ebytes  = stat_exp_dem_bytes.load();
        const double   eb_ms   = stat_exp_batch_ns.load() * 1e-6;
        const double   idle_ms = stat_exp_idle_ns.load() * 1e-6;
        const double   gbps    = eb_ms > 0.0 ? (ebytes / 1e9) / (eb_ms * 1e-3) : 0.0;
        fprintf(stderr, "fluxaeros-sched[%s]: mode=%d seg_kb=%zu exp_qd=%d kv_qd=%d | kv_bursts=%llu holds=%llu rel(done=%llu nomiss=%llu sub=%llu fin=%llu to=%llu) hold_ms=%.1f pf_pause_kv=%llu | exp_batches=%llu ops=%llu seg_sqes=%llu bytes=%.2f MB active_ms=%.1f idle_ms=%.1f avg_b=%.2fms max_b=%.2fms eff=%.3f GB/s | hist[4K/256K/512K/1M/2M/gt2M]=%llu/%llu/%llu/%llu/%llu/%llu\n",
            tag ? tag : "summary",
            mode, exp_seg_bytes / 1024, exp_qd, kv_qd,
            (unsigned long long) stat_kv_bursts.load(),
            (unsigned long long) stat_kv_holds.load(),
            (unsigned long long) stat_kv_rel_done.load(),
            (unsigned long long) stat_kv_rel_nomiss.load(),
            (unsigned long long) stat_kv_rel_submit.load(),
            (unsigned long long) stat_kv_rel_finish.load(),
            (unsigned long long) stat_kv_rel_timeout.load(),
            stat_kv_hold_ns.load() * 1e-6,
            (unsigned long long) stat_pf_paused_kv.load(),
            (unsigned long long) batches,
            (unsigned long long) stat_exp_dem_ops.load(),
            (unsigned long long) stat_exp_seg_sqes.load(),
            ebytes / 1e6,
            eb_ms, idle_ms,
            batches ? (eb_ms / double(batches)) : 0.0,
            stat_exp_dem_lat_max_ns.load() * 1e-6,
            gbps,
            (unsigned long long) stat_size_hist[0].load(),
            (unsigned long long) stat_size_hist[1].load(),
            (unsigned long long) stat_size_hist[2].load(),
            (unsigned long long) stat_size_hist[3].load(),
            (unsigned long long) stat_size_hist[4].load(),
            (unsigned long long) stat_size_hist[5].load());
        fflush(stderr);
    }
};
