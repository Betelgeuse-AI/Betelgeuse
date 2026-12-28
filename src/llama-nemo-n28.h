#pragma once

// N28 opt-in hierarchical exact MXFP4 execution manager (P0/P1/P2/P4).
// Splits existing VRAM expert pool into G_UP (W_up) and G_DN (lossless col W_down, subset of G_UP),
// keeps full backing copies in mapped pinned host RAM (zero extra RAM/VRAM, zero SSD sidecar),
// preserves exact K unique complete experts via paired RAM_FULL -> SSD eviction,
// and executes GPU-hit W_down via K11v2 exact sparse and RAM-hit W_down via K15 mapped-host sparse.

#include "llama-nemo-pager.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

struct n28_exp_desc {
    const void * up_ptr;
    const void * dn_ptr;
    uint32_t dn_is_gpu;
    uint32_t dn_is_col;
    uint32_t up_is_gpu;
    uint32_t pad;
};
static_assert(sizeof(n28_exp_desc) == 32, "n28_exp_desc size");

struct llama_nemo_n28 {
    using set_descs_fn = void (*)(const void * d_descs, uint32_t flags);
    using raw_to_col_fn = void (*)(const void * raw_src, void * col_dst, void * stream_void);

    static constexpr int N_KEYS = 40 * 512; // matches moe_cache_lru block-indexed keys (0..39)
    static constexpr size_t PROJ = llama_nemo_pager::projection; // 1,671,168

    int mode = 0; // 0=off, 2=split_up+sparse_col+mapped_host
    bool adopted = false;
    bool raw_only = false;
    bool up_promote = true;
    int up_promote_hits = 1;
    int dn_promote_hits = 2;
    bool use_reuse = true;
    bool use_cpu_r2c = false;
    bool full_scan = true;
    float full_frac = 0.0f;

    set_descs_fn set_descs = nullptr;
    raw_to_col_fn raw_to_col = nullptr;
    raw_to_col_fn col_to_raw = nullptr;

    llama_nemo_pager * pager = nullptr;
    int n_bank_slots = 0; // slots per original bank[0] / bank[1]
    int g_up_cap = 0;
    int g_dn_cap = 0;
    int h_cap = 0;
    char * d_tmp_raw = nullptr;
    char * d_tmp_col = nullptr;

    n28_exp_desc * h_desc_pin = nullptr;
    n28_exp_desc * d_desc = nullptr;

    // Physical slot -> key (-1 if free)
    std::vector<int32_t> g_up_key;
    std::vector<int32_t> g_dn_key;
    std::vector<int32_t> h_key;
    std::vector<uint8_t> h_is_dn; // 0=W_up, 1=W_down
    std::vector<int32_t> g_up_free;
    std::vector<int32_t> g_dn_free;
    std::vector<int32_t> h_free;

    // Logical key -> location
    // tier: 0=SSD, 1=RAM, 2=GPU
    std::array<uint8_t, N_KEYS> up_tier{};
    std::array<uint8_t, N_KEYS> dn_tier{};
    std::array<uint8_t, N_KEYS> dn_is_col{};
    std::array<int32_t, N_KEYS> up_slot{};
    std::array<int32_t, N_KEYS> dn_slot{};
    std::array<uint64_t, N_KEYS> last_seq{};
    std::array<uint32_t, N_KEYS> dec_hits{};
    std::array<uint32_t, N_KEYS> act_gen{};
    uint64_t seq_clk = 1;
    uint32_t cur_gen = 1;
    size_t h_scan_hand = 0;
    size_t g_up_hand = 0;
    size_t g_dn_hand = 0;

    std::vector<uint8_t> gpu_is_col;  // [n_bank_slots] for mode=1
    std::vector<uint8_t> host_is_col; // [h_pairs] for mode=1
    std::array<uint32_t, N_KEYS> m1_ram_hits{};
    int promote_hits = 3;
    bool bypass_all = false;
    uint64_t cnt_m1_gpu = 0, cnt_m1_byp = 0, cnt_m1_prom = 0, cnt_m1_ssd = 0;
    uint64_t cnt_gf = 0, cnt_gs = 0, cnt_rf = 0, cnt_ssd = 0;
    uint64_t cnt_up_h2d = 0, cnt_up_d2h = 0, cnt_dn_h2d = 0, cnt_dn_d2h = 0;
    uint64_t cnt_r2c = 0, cnt_evict_ssd = 0, cnt_ssd_bytes = 0;
    uint64_t cnt_calls = 0;
    uint64_t t_ssd_wait_ns = 0, t_rf_ns = 0, t_r2c_ns = 0, t_evict_ns = 0, t_install_ns = 0;
    uint64_t t_desc_ns = 0, t_between_ns = 0, t_last_end_ns = 0;
    moe_cache_lru * lru_ptr = nullptr;

    ~llama_nemo_n28() {
        if (set_descs) set_descs(nullptr, 0);
        if (d_desc) cudaFree(d_desc);
        if (h_desc_pin) cudaFreeHost(h_desc_pin);
        if (mode == 1 && d_tmp_col) cudaFree(d_tmp_col);
    }

    static bool requested() {
        const char * e = std::getenv("BEL_NEMO_N28_MODE");
        return e && std::atoi(e) != 0;
    }

    void init(llama_nemo_pager * p, const moe_cache_lru & lru, set_descs_fn sd, raw_to_col_fn r2c, raw_to_col_fn c2r) {
        const char * e = std::getenv("BEL_NEMO_N28_MODE");
        mode = e ? std::atoi(e) : 0;
        if (mode == 0) return;
        if (mode != 1 && mode != 2) {
            throw std::runtime_error("BEL_NEMO_N28_MODE supports 0 (off), 1 (B_slow+bypass+sparse), or 2 (split_up+sparse)");
        }
        if (const char * ph = std::getenv("BEL_NEMO_N28_PROMOTE_HITS"); ph && *ph) {
            promote_hits = std::max(0, std::atoi(ph));
        }
        if (const char * ba = std::getenv("BEL_NEMO_N28_BYPASS_ALL"); ba && *ba) {
            bypass_all = std::atoi(ba) != 0;
        }
        if (!p || !p->use_nss || !p->d_memory || !sd || !r2c) {
            throw std::runtime_error("N28 requires NNS1 O_DIRECT pager, mapped host memory, and CUDA hooks");
        }
        if (const char * ff = std::getenv("BEL_NEMO_N28_FULL_FRAC"); ff && *ff) {
            full_frac = std::max(0.0f, std::min(1.0f, std::strtof(ff, nullptr)));
        }
        if (const char * dh = std::getenv("BEL_NEMO_N28_DN_HITS"); dh && *dh) {
            dn_promote_hits = std::max(1, std::atoi(dh));
        }
        if (const char * up = std::getenv("BEL_NEMO_N28_UP_PROMOTE"); up && *up) {
            up_promote = std::atoi(up) != 0;
        }
        if (const char * uh = std::getenv("BEL_NEMO_N28_UP_HITS"); uh && *uh) {
            up_promote_hits = std::max(1, std::atoi(uh));
        }
        if (const char * ur = std::getenv("BEL_NEMO_N28_REUSE"); ur && *ur) {
            use_reuse = std::atoi(ur) != 0;
        }
        if (const char * cr = std::getenv("BEL_NEMO_N28_CPU_R2C"); cr && *cr) {
            use_cpu_r2c = std::atoi(cr) != 0;
        }
        if (const char * fs = std::getenv("BEL_NEMO_N28_FULL_SCAN"); fs && *fs) {
            full_scan = std::atoi(fs) != 0;
        }
        if (const char * ro = std::getenv("BEL_NEMO_N28_RAW_ONLY"); ro && *ro) {
            raw_only = std::atoi(ro) != 0;
        }
        pager = p;
        set_descs = sd;
        raw_to_col = r2c;
        col_to_raw = c2r;
        n_bank_slots = lru.n_slots;

        // Partition 2 * n_bank_slots - 1 GPU projection slots into G_UP and G_DN.
        // Reserve 2 slots (banks[1] tail) as d_tmp_raw and d_tmp_col for fast VRAM raw->col + DMA D2H.
        const int total_gpu = 2 * n_bank_slots - 2;
        d_tmp_raw = gpu_phys_ptr(2 * n_bank_slots - 2);
        d_tmp_col = gpu_phys_ptr(2 * n_bank_slots - 1);
        g_dn_cap = std::max(0, std::min(n_bank_slots - 2, int(total_gpu * (full_frac * 0.5f))));
        g_up_cap = total_gpu - g_dn_cap;
        h_cap = int(pager->keys.size()) * 2; // each pair host slot holds 2 projection slots
        gpu_is_col.assign(n_bank_slots, 0);
        host_is_col.assign(pager->keys.size(), 0);
        if (mode == 1) {
            pager->n28_gpu_is_col.assign(n_bank_slots, 0);
            pager->n28_host_is_col.assign(pager->keys.size(), 0);
            void * tc = nullptr;
            if (cudaMalloc(&tc, PROJ) != cudaSuccess) {
                throw std::runtime_error("N28 mode=1 failed to allocate d_tmp_col");
            }
            d_tmp_col = static_cast<char *>(tc);
        }

        g_up_key.assign(g_up_cap, -1);
        g_dn_key.assign(g_dn_cap, -1);
        h_key.assign(h_cap, -1);
        h_is_dn.assign(h_cap, 0);
        up_slot.fill(-1);
        dn_slot.fill(-1);
        up_tier.fill(0);
        dn_tier.fill(0);
        dn_is_col.fill(0);

        void * hp = nullptr;
        void * dp = nullptr;
        if (cudaHostAlloc(&hp, 10 * sizeof(n28_exp_desc), cudaHostAllocDefault) != cudaSuccess ||
            cudaMalloc(&dp, 10 * sizeof(n28_exp_desc)) != cudaSuccess) {
            throw std::runtime_error("N28 failed to allocate descriptor buffers");
        }
        h_desc_pin = static_cast<n28_exp_desc *>(hp);
        d_desc = static_cast<n28_exp_desc *>(dp);
        LLAMA_LOG_INFO("N28: initialized mode=%d full_frac=%.2f g_up=%d g_dn=%d h_proj=%d dn_hits=%d up_promote=%d up_hits=%d reuse=%d cpu_r2c=%d full_scan=%d raw_only=%d\n",
                mode, full_frac, g_up_cap, g_dn_cap, h_cap, dn_promote_hits, (int) up_promote, up_promote_hits, (int) use_reuse, (int) use_cpu_r2c, (int) full_scan, (int) raw_only);
    }

    char * gpu_phys_ptr(int phys) const {
        return (phys < n_bank_slots)
            ? (pager->banks[0] + size_t(phys) * PROJ)
            : (pager->banks[1] + size_t(phys - n_bank_slots) * PROJ);
    }

    // Physical GPU slot mapping: G_UP gets [0 .. g_up_cap-1], G_DN gets [g_up_cap .. g_up_cap+g_dn_cap-1].
    char * g_up_ptr(int s) const { return gpu_phys_ptr(s); }
    char * g_dn_ptr(int s) const { return gpu_phys_ptr(g_up_cap + s); }

    char * h_ptr(int s) const {
        const int pair_slot = s >> 1;
        const int part = s & 1;
        return pager->host(pair_slot, part);
    }
    char * h_dptr(int s) const {
        const size_t off = size_t(h_ptr(s) - pager->memory);
        return static_cast<char *>(pager->d_memory) + off;
    }

    // One-time zero-copy adoption right after prompt eval completes (before first decode token).
    // Preserves every single expert already residing in GPU banks[0..1] and RAM pager->memory!
    void adopt_from_pager(moe_cache_lru & lru) {
        if (adopted) return;
        pager->retire_pending();
        if (pager->reuse) {
            pager->reuse->recycle(lru, pager->directory);
        }
        // Snapshot current GPU experts (banks[0] = W_up, banks[1] = W_down)
        std::vector<uint8_t> is_gpu(N_KEYS, 0);
        std::vector<int32_t> gpu_keys;
        gpu_keys.reserve(n_bank_slots);
        for (int s = 0; s < n_bank_slots; ++s) {
            const int32_t k = lru.key_of[s];
            if (k >= 0 && k < N_KEYS) {
                is_gpu[k] = 1;
                gpu_keys.push_back(k);
            }
        }
        // Build host free list from unused pager pair slots (skip loaned GPU duplicates).
        for (size_t ps = 0; ps < pager->keys.size(); ++ps) {
            const int32_t k = pager->keys[ps];
            if (k >= 0 && k < N_KEYS && !is_gpu[k]) {
                const int hs0 = int(ps) * 2;
                const int hs1 = hs0 + 1;
                h_key[hs0] = k; h_is_dn[hs0] = 0; up_tier[k] = 1; up_slot[k] = hs0;
                h_key[hs1] = k; h_is_dn[hs1] = 1; dn_tier[k] = 1; dn_slot[k] = hs1; dn_is_col[k] = 0;
            } else {
                h_free.push_back(int32_t(ps) * 2 + 1);
                h_free.push_back(int32_t(ps) * 2 + 0);
            }
        }
        // Initialize G_UP slots [0 .. n_bank_slots-1] in-place from banks[0] (zero copy!)
        for (int s = 0; s < n_bank_slots; ++s) {
            const int32_t k = lru.key_of[s];
            if (k >= 0 && k < N_KEYS) {
                g_up_key[s] = k;
                up_tier[k] = 2;
                up_slot[k] = s;
                last_seq[k] = 1;
            } else {
                g_up_free.push_back(s);
            }
        }
        for (int s = n_bank_slots; s < g_up_cap; ++s) {
            g_up_free.push_back(s);
        }
        for (int s = 0; s < g_dn_cap; ++s) {
            g_dn_free.push_back(s);
        }
        // Move W_down for the initial GPU residents: keep first g_dn_cap in G_DN?
        // Simpler & guaranteed no overlap: D2H all initial W_down from banks[1] to h_free (one-time ~120 ms)
        // or keep those at s >= (g_up_cap - n_bank_slots) directly in G_DN!
        const int overlap_end = g_up_cap - n_bank_slots; // banks[1][0..overlap_end-1] reassigned to G_UP
        for (int s = 0; s < n_bank_slots; ++s) {
            const int32_t k = lru.key_of[s];
            if (k < 0 || k >= N_KEYS) continue;
            char * src_dn = pager->banks[1] + size_t(s) * PROJ;
            if (s >= overlap_end && s < n_bank_slots - 2) {
                // Already sits inside G_DN region! Zero copy!
                const int ds = s - overlap_end;
                g_dn_key[ds] = k;
                dn_tier[k] = 2;
                dn_slot[k] = ds;
                dn_is_col[k] = 0;
            } else {
                // Spill to host RAM (freeing paired RAM_FULL victim only if h_free empty)
                if (h_free.empty()) {
                    evict_one_ram_full();
                }
                const int hs = h_free.back(); h_free.pop_back();
                h_key[hs] = k; h_is_dn[hs] = 1;
                dn_tier[k] = 1; dn_slot[k] = hs; dn_is_col[k] = 0;
                cudaMemcpyAsync(h_ptr(hs), src_dn, PROJ, cudaMemcpyDeviceToHost, pager->stream);
                ++cnt_dn_d2h;
            }
        }
        // Rebuild g_dn_free cleanly
        g_dn_free.clear();
        for (int s = 0; s < g_dn_cap; ++s) {
            if (g_dn_key[s] < 0) g_dn_free.push_back(s);
        }
        cudaStreamSynchronize(pager->stream);
        // Zero-overhead clear of pager's duplicate tracking (n28 owns everything now)
        adopted = true;
        LLAMA_LOG_INFO("N28: adopted %zu GPU experts (g_up_used=%d/%d, g_dn_used=%d/%d, h_free=%zu)\n",
                gpu_keys.size(),
                g_up_cap - int(g_up_free.size()), g_up_cap,
                g_dn_cap - int(g_dn_free.size()), g_dn_cap,
                h_free.size());
    }

    int alloc_h_slot() {
        if (h_free.empty()) {
            evict_one_ram_full();
        }
        const int hs = h_free.back();
        h_free.pop_back();
        return hs;
    }

    static void cpu_raw_to_col(const uint8_t * raw, uint8_t * col_dst) {
        constexpr int F = 4096, D = 768, NB = F / 32, CB = D / 2;
        uint8_t * scales_col = col_dst;
        uint8_t * cols = col_dst + size_t(D) * NB;
        // Raw block_mxfp4 layout: 17 bytes = 1 scale byte + 16 packed nibble bytes.
        for (int b = 0; b < NB; ++b) {
            const int f_lo_base = b << 5;
            const int f_hi_base = f_lo_base + 16;
            uint8_t * sc_row = scales_col + size_t(b) * D;
            for (int r2 = 0; r2 < D / 2; ++r2) {
                const uint8_t * p0 = raw + (size_t(r2 * 2 + 0) * NB + b) * 17;
                const uint8_t * p1 = raw + (size_t(r2 * 2 + 1) * NB + b) * 17;
                sc_row[r2 * 2 + 0] = p0[0];
                sc_row[r2 * 2 + 1] = p1[0];
                for (int q = 0; q < 16; ++q) {
                    const uint8_t b0 = p0[1 + q];
                    const uint8_t b1 = p1[1 + q];
                    cols[size_t(f_lo_base + q) * CB + r2] = uint8_t((b0 & 0x0fu) | ((b1 & 0x0fu) << 4));
                    cols[size_t(f_hi_base + q) * CB + r2] = uint8_t((b0 >> 4) | (b1 & 0xf0u));
                }
            }
        }
    }

    double score_ram_evict(int32_t k) const {
        if (use_reuse && pager->reuse && lru_ptr) {
            return pager->reuse->host_eviction_score(*lru_ptr, k);
        }
        return -double(last_seq[k]);
    }

    double score_gpu_evict(int32_t k) const {
        if (use_reuse && pager->reuse && lru_ptr) {
            return pager->reuse->eviction_score(*lru_ptr, k);
        }
        return -double(last_seq[k]);
    }

    // Evict one complete STATE_RAM_FULL expert (frees 2 RAM slots atomically; zero orphaned halves!).
    int evict_one_ram_full() {
        const uint64_t t0 = llama_nemo_pager::mono_ns();
        int best_k = -1;
        double best_score = -1.0e300;
        const size_t n = h_key.size();
        const size_t probes = full_scan ? n : std::min<size_t>(n, 256);
        for (size_t i = 0; i < probes; ++i) {
            const size_t idx = full_scan ? i : ((h_scan_hand + i) % n);
            const int32_t k = h_key[idx];
            if (k < 0) continue;
            if (act_gen[k] == cur_gen) continue;
            if (up_tier[k] != 1 || dn_tier[k] != 1) continue;
            const double sc = score_ram_evict(k);
            if (sc > best_score) {
                best_score = sc;
                best_k = k;
            }
        }
        if (!full_scan) h_scan_hand = (h_scan_hand + probes) % n;
        if (best_k < 0) {
            for (size_t idx = 0; idx < n; ++idx) {
                const int32_t k = h_key[idx];
                if (k < 0 || act_gen[k] == cur_gen) continue;
                if (up_tier[k] != 1 || dn_tier[k] != 1) continue;
                const double sc = score_ram_evict(k);
                if (sc > best_score) {
                    best_score = sc;
                    best_k = k;
                }
            }
        }
        GGML_ASSERT(best_k >= 0);
        const int hs_up = up_slot[best_k];
        const int hs_dn = dn_slot[best_k];
        h_key[hs_up] = -1;
        h_key[hs_dn] = -1;
        h_free.push_back(hs_up);
        h_free.push_back(hs_dn);
        up_tier[best_k] = 0; up_slot[best_k] = -1;
        dn_tier[best_k] = 0; dn_slot[best_k] = -1;
        dn_is_col[best_k] = 0;
        dec_hits[best_k] = 0;
        ++cnt_evict_ssd;
        t_evict_ns += llama_nemo_pager::mono_ns() - t0;
        return best_k;
    }

    int pick_g_dn_victim() {
        const uint64_t t0 = llama_nemo_pager::mono_ns();
        int best_s = -1;
        double best_score = -1.0e300;
        const int n = g_dn_cap;
        const int probes = full_scan ? n : std::min(n, 128);
        for (int i = 0; i < probes; ++i) {
            const int s = full_scan ? i : int((g_dn_hand + i) % n);
            const int32_t k = g_dn_key[s];
            if (k < 0 || act_gen[k] == cur_gen) continue;
            const double sc = score_gpu_evict(k);
            if (sc > best_score) { best_score = sc; best_s = s; }
        }
        if (!full_scan) g_dn_hand = (g_dn_hand + probes) % n;
        if (best_s < 0) {
            for (int s = 0; s < n; ++s) {
                const int32_t k = g_dn_key[s];
                if (k >= 0 && act_gen[k] != cur_gen) {
                    const double sc = score_gpu_evict(k);
                    if (sc > best_score) { best_score = sc; best_s = s; }
                }
            }
        }
        GGML_ASSERT(best_s >= 0);
        t_evict_ns += llama_nemo_pager::mono_ns() - t0;
        return best_s;
    }

    int pick_g_up_victim() {
        const uint64_t t0 = llama_nemo_pager::mono_ns();
        int best_s = -1;
        double best_score = -1.0e300;
        const int n = g_up_cap;
        const int probes = full_scan ? n : std::min(n, 128);
        for (int i = 0; i < probes; ++i) {
            const int s = full_scan ? i : int((g_up_hand + i) % n);
            const int32_t k = g_up_key[s];
            if (k < 0 || act_gen[k] == cur_gen) continue;
            const double sc = score_gpu_evict(k);
            if (sc > best_score) { best_score = sc; best_s = s; }
        }
        if (!full_scan) g_up_hand = (g_up_hand + probes) % n;
        if (best_s < 0) {
            for (int s = 0; s < n; ++s) {
                const int32_t k = g_up_key[s];
                if (k >= 0 && act_gen[k] != cur_gen) {
                    const double sc = score_gpu_evict(k);
                    if (sc > best_score) { best_score = sc; best_s = s; }
                }
            }
        }
        GGML_ASSERT(best_s >= 0);
        t_evict_ns += llama_nemo_pager::mono_ns() - t0;
        return best_s;
    }

    // Demote a W_down from G_DN -> RAM (converting to lossless col format if raw!).
    void demote_dn_to_ram(int ds, int target_hslot) {
        const int32_t k = g_dn_key[ds];
        GGML_ASSERT(k >= 0);
        const int hs = (target_hslot >= 0) ? target_hslot : alloc_h_slot();
        if (!raw_only && !dn_is_col[k]) {
            raw_to_col(g_dn_ptr(ds), d_tmp_raw, pager->stream);
            cudaMemcpyAsync(h_ptr(hs), d_tmp_raw, PROJ, cudaMemcpyDeviceToHost, pager->stream);
            dn_is_col[k] = 1;
            ++cnt_r2c;
        } else {
            cudaMemcpyAsync(h_ptr(hs), g_dn_ptr(ds), PROJ, cudaMemcpyDeviceToHost, pager->stream);
        }
        ++cnt_dn_d2h;
        h_key[hs] = k;
        h_is_dn[hs] = 1;
        dn_tier[k] = 1;
        dn_slot[k] = hs;
        g_dn_key[ds] = -1;
    }

    // Ensure W_down for key k in RAM is converted to lossless col format before K15 runs.
    void ensure_ram_dn_col(int32_t k) {
        if (raw_only || dn_is_col[k]) return;
        const uint64_t t0 = llama_nemo_pager::mono_ns();
        const int hs = dn_slot[k];
        if (use_cpu_r2c) {
            static thread_local std::vector<uint8_t> tmp(PROJ);
            cpu_raw_to_col(reinterpret_cast<const uint8_t *>(h_ptr(hs)), tmp.data());
            std::memcpy(h_ptr(hs), tmp.data(), PROJ);
        } else {
            cudaMemcpyAsync(d_tmp_raw, h_ptr(hs), PROJ, cudaMemcpyHostToDevice, pager->stream);
            raw_to_col(d_tmp_raw, d_tmp_col, pager->stream);
            cudaMemcpyAsync(h_ptr(hs), d_tmp_col, PROJ, cudaMemcpyDeviceToHost, pager->stream);
        }
        dn_is_col[k] = 1;
        ++cnt_r2c;
        t_r2c_ns += llama_nemo_pager::mono_ns() - t0;
    }

    // Execute one decode MoE layer (n_tokens == 1, topk == 10).
    // Returns bytes read from SSD.
    size_t step(int layer, moe_cache_lru & lru, const int32_t * ids, int n_used) {
        GGML_ASSERT(n_used == 10);
        const uint64_t t_enter = llama_nemo_pager::mono_ns();
        if (t_last_end_ns > 0) t_between_ns += t_enter - t_last_end_ns;
        lru_ptr = &lru;
        if (!adopted) {
            adopt_from_pager(lru);
        }
        ++cnt_calls;
        ++cur_gen;
        std::array<int32_t, 10> keys10{};
        std::array<uint8_t, 10> is_ssd{};
        int n_ssd = 0;

        lru.clock[layer]++;
        lru.uniq.clear();
        for (int ch = 0; ch < 10; ++ch) {
            const int32_t k = lru.make_key(layer, ids[ch]);
            keys10[ch] = k;
            act_gen[k] = cur_gen;
            lru.uniq.push_back(ids[ch]);
            if (up_tier[k] == 0 || dn_tier[k] == 0) {
                is_ssd[ch] = 1;
                ++n_ssd;
            }
        }
        if (use_reuse && pager->reuse) {
            pager->reuse->observe(lru, layer, true);
        }

        // 1. Submit all contiguous 3.19 MiB O_DIRECT SSD reads immediately!
        std::array<int, 10> ssd_idx{};
        ssd_idx.fill(-1);
        size_t ssd_bytes = 0;
        if (n_ssd > 0) {
            int sub = 0;
            for (int ch = 0; ch < 10; ++ch) {
                if (!is_ssd[ch]) continue;
                char * stage = pager->nss_stage(sub);
                const unsigned len = unsigned(BEL_NEMO_EXPERT_BYTES);
                auto * sqe = io_uring_get_sqe(&pager->ring);
                GGML_ASSERT(sqe);
                io_uring_prep_read(sqe, pager->nss_fd, stage, len, pager->nss_offset(layer, ids[ch]));
                io_uring_sqe_set_data64(sqe, uint64_t(sub));
                ssd_idx[ch] = sub++;
                ssd_bytes += len;
            }
            const int rc = io_uring_submit(&pager->ring);
            GGML_ASSERT(rc == sub);
            cnt_ssd_bytes += ssd_bytes;
        }

        // 2. While SSD reads fly, handle hits/swaps for resident experts!
        const uint64_t t_rf0 = llama_nemo_pager::mono_ns();
        for (int ch = 0; ch < 10; ++ch) {
            if (is_ssd[ch]) continue;
            const int32_t k = keys10[ch];
            ++dec_hits[k];
            last_seq[k] = ++seq_clk;

            if (up_tier[k] == 2 && dn_tier[k] == 2) {
                ++cnt_gf;
            } else if (up_tier[k] == 2 && dn_tier[k] == 1) {
                ++cnt_gs;
                // Optional promotion to G_DN if hot!
                if (g_dn_cap > 0 && dec_hits[k] >= uint32_t(dn_promote_hits)) {
                    int ds = -1;
                    int victim_hs = -1;
                    if (!g_dn_free.empty()) {
                        ds = g_dn_free.back(); g_dn_free.pop_back();
                    } else {
                        ds = pick_g_dn_victim();
                        // Reuse incoming expert's RAM slot for the evicted W_down (zero h_free churn)!
                        victim_hs = dn_slot[k];
                        const int32_t vk = g_dn_key[ds];
                        if (raw_only || dn_is_col[vk]) {
                            // Two-step safe swap using d_tmp_raw!
                            cudaMemcpyAsync(d_tmp_raw, g_dn_ptr(ds), PROJ, cudaMemcpyDeviceToDevice, pager->stream);
                            cudaMemcpyAsync(g_dn_ptr(ds), h_ptr(victim_hs), PROJ, cudaMemcpyHostToDevice, pager->stream);
                            cudaMemcpyAsync(h_ptr(victim_hs), d_tmp_raw, PROJ, cudaMemcpyDeviceToHost, pager->stream);
                            ++cnt_dn_h2d; ++cnt_dn_d2h;
                            h_key[victim_hs] = vk; h_is_dn[victim_hs] = 1;
                            dn_tier[vk] = 1; dn_slot[vk] = victim_hs;
                            g_dn_key[ds] = k; dn_tier[k] = 2; dn_slot[k] = ds;
                            continue;
                        }
                        // Fallback: demote_dn_to_ram converts raw->col cleanly using d_tmp_raw.
                    }
                    const int old_hs = dn_slot[k];
                    if (g_dn_key[ds] >= 0) {
                        demote_dn_to_ram(ds, -1);
                    }
                    cudaMemcpyAsync(g_dn_ptr(ds), h_ptr(old_hs), PROJ, cudaMemcpyHostToDevice, pager->stream);
                    ++cnt_dn_h2d;
                    h_key[old_hs] = -1; h_free.push_back(old_hs);
                    g_dn_key[ds] = k; dn_tier[k] = 2; dn_slot[k] = ds;
                } else {
                    ensure_ram_dn_col(k);
                }
            } else {
                // STATE_RAM_FULL
                ++cnt_rf;
                ensure_ram_dn_col(k);
                if (up_promote && dec_hits[k] >= uint32_t(up_promote_hits)) {
                    // Promote ONLY W_up (1.59 MiB H2D swap, W_down stays in mapped pinned RAM!)
                    const int old_hs_up = up_slot[k];
                    if (!g_up_free.empty()) {
                        const int us = g_up_free.back(); g_up_free.pop_back();
                        cudaMemcpyAsync(g_up_ptr(us), h_ptr(old_hs_up), PROJ, cudaMemcpyHostToDevice, pager->stream);
                        ++cnt_up_h2d;
                        h_key[old_hs_up] = -1; h_free.push_back(old_hs_up);
                        g_up_key[us] = k; up_tier[k] = 2; up_slot[k] = us;
                    } else {
                        const int us = pick_g_up_victim();
                        const int32_t vk = g_up_key[us];
                        if (dn_tier[vk] == 2) {
                            const int vds = dn_slot[vk];
                            demote_dn_to_ram(vds, -1);
                            g_dn_free.push_back(vds);
                        }
                        // Exact symmetric W_up swap reusing old_hs_up!
                        cudaMemcpyAsync(d_tmp_raw, g_up_ptr(us), PROJ, cudaMemcpyDeviceToDevice, pager->stream);
                        cudaMemcpyAsync(g_up_ptr(us), h_ptr(old_hs_up), PROJ, cudaMemcpyHostToDevice, pager->stream);
                        cudaMemcpyAsync(h_ptr(old_hs_up), d_tmp_raw, PROJ, cudaMemcpyDeviceToHost, pager->stream);
                        ++cnt_up_h2d; ++cnt_up_d2h;
                        h_key[old_hs_up] = vk; h_is_dn[old_hs_up] = 0;
                        up_tier[vk] = 1; up_slot[vk] = old_hs_up;
                        g_up_key[us] = k; up_tier[k] = 2; up_slot[k] = us;
                    }
                }
            }
        }

        t_rf_ns += llama_nemo_pager::mono_ns() - t_rf0;

        // 3. Wait for SSD completions and install arrived experts into (G_UP + RAM/G_DN)!
        if (n_ssd > 0) {
            const uint64_t t_w0 = llama_nemo_pager::mono_ns();
            int rem = n_ssd;
            while (rem > 0) {
                io_uring_cqe * cqe = nullptr;
                const int rc = io_uring_wait_cqe(&pager->ring, &cqe);
                GGML_ASSERT(rc == 0 && cqe != nullptr);
                GGML_ASSERT(cqe->res == int(BEL_NEMO_EXPERT_BYTES));
                io_uring_cqe_seen(&pager->ring, cqe);
                --rem;
            }
            const uint64_t t_i0 = llama_nemo_pager::mono_ns();
            t_ssd_wait_ns += t_i0 - t_w0;
            for (int ch = 0; ch < 10; ++ch) {
                if (!is_ssd[ch]) continue;
                ++cnt_ssd;
                const int32_t k = keys10[ch];
                char * stage = pager->nss_stage(ssd_idx[ch]);
                last_seq[k] = ++seq_clk;
                dec_hits[k] = 1;

                // Free stale half if somehow partially present (defensive)
                if (up_tier[k] == 1) { h_key[up_slot[k]] = -1; h_free.push_back(up_slot[k]); up_tier[k] = 0; up_slot[k] = -1; }
                if (dn_tier[k] == 1) { h_key[dn_slot[k]] = -1; h_free.push_back(dn_slot[k]); dn_tier[k] = 0; dn_slot[k] = -1; }

                // Install W_up into G_UP
                int us = -1;
                if (!g_up_free.empty()) {
                    us = g_up_free.back(); g_up_free.pop_back();
                } else {
                    us = pick_g_up_victim();
                    const int32_t vk = g_up_key[us];
                    if (dn_tier[vk] == 2) {
                        const int vds = dn_slot[vk];
                        demote_dn_to_ram(vds, -1);
                        g_dn_free.push_back(vds);
                    }
                    const int vhs = alloc_h_slot();
                    cudaMemcpyAsync(h_ptr(vhs), g_up_ptr(us), PROJ, cudaMemcpyDeviceToHost, pager->stream);
                    ++cnt_up_d2h;
                    h_key[vhs] = vk; h_is_dn[vhs] = 0;
                    up_tier[vk] = 1; up_slot[vk] = vhs;
                }
                cudaMemcpyAsync(g_up_ptr(us), stage, PROJ, cudaMemcpyHostToDevice, pager->stream);
                ++cnt_up_h2d;
                g_up_key[us] = k; up_tier[k] = 2; up_slot[k] = us;

                // Install W_down: if G_DN has free slot, convert straight into G_DN VRAM (zero D2H!),
                // else convert into RAM mapped host (zero G_DN churn!).
                if (!g_dn_free.empty()) {
                    const int ds = g_dn_free.back(); g_dn_free.pop_back();
                    if (!raw_only) {
                        cudaMemcpyAsync(d_tmp_raw, stage + PROJ, PROJ, cudaMemcpyHostToDevice, pager->stream);
                        raw_to_col(d_tmp_raw, g_dn_ptr(ds), pager->stream);
                        dn_is_col[k] = 1;
                        ++cnt_r2c;
                    } else {
                        cudaMemcpyAsync(g_dn_ptr(ds), stage + PROJ, PROJ, cudaMemcpyHostToDevice, pager->stream);
                        dn_is_col[k] = 0;
                    }
                    ++cnt_dn_h2d;
                    g_dn_key[ds] = k; dn_tier[k] = 2; dn_slot[k] = ds;
                } else {
                    const int hs_dn = alloc_h_slot();
                    if (!raw_only) {
                        const uint64_t t_r0 = llama_nemo_pager::mono_ns();
                        if (use_cpu_r2c) {
                            cpu_raw_to_col(reinterpret_cast<const uint8_t *>(stage + PROJ),
                                           reinterpret_cast<uint8_t *>(h_ptr(hs_dn)));
                        } else {
                            cudaMemcpyAsync(d_tmp_raw, stage + PROJ, PROJ, cudaMemcpyHostToDevice, pager->stream);
                            raw_to_col(d_tmp_raw, d_tmp_col, pager->stream);
                            cudaMemcpyAsync(h_ptr(hs_dn), d_tmp_col, PROJ, cudaMemcpyDeviceToHost, pager->stream);
                        }
                        dn_is_col[k] = 1;
                        ++cnt_r2c;
                        t_r2c_ns += llama_nemo_pager::mono_ns() - t_r0;
                    } else {
                        std::memcpy(h_ptr(hs_dn), stage + PROJ, PROJ);
                        dn_is_col[k] = 0;
                    }
                    h_key[hs_dn] = k; h_is_dn[hs_dn] = 1;
                    dn_tier[k] = 1; dn_slot[k] = hs_dn;
                }
            }
            t_install_ns += llama_nemo_pager::mono_ns() - t_i0;
        }

        // 4. Populate 10-expert descriptor array (320 B) and launch async H2D on pager->stream!
        const uint64_t t_d0 = llama_nemo_pager::mono_ns();
        uint32_t flags = 0;
        for (int ch = 0; ch < 10; ++ch) {
            const int32_t k = keys10[ch];
            n28_exp_desc d{};
            if (up_tier[k] == 2) {
                d.up_ptr = g_up_ptr(up_slot[k]);
                d.up_is_gpu = 1;
                flags |= 1u;
            } else {
                d.up_ptr = h_dptr(up_slot[k]);
                d.up_is_gpu = 0;
                flags |= 2u;
            }
            if (dn_tier[k] == 2) {
                d.dn_ptr = g_dn_ptr(dn_slot[k]);
                d.dn_is_gpu = 1;
                d.dn_is_col = dn_is_col[k];
                flags |= dn_is_col[k] ? 4u : 16u;
            } else {
                d.dn_ptr = h_dptr(dn_slot[k]);
                d.dn_is_gpu = 0;
                d.dn_is_col = dn_is_col[k];
                flags |= dn_is_col[k] ? 8u : 16u;
            }
            h_desc_pin[ch] = d;
        }
        cudaMemcpyAsync(d_desc, h_desc_pin, 10 * sizeof(n28_exp_desc), cudaMemcpyHostToDevice, pager->stream);
        set_descs(d_desc, flags);
        if (pager->async_event && pager->done_ev) {
            cudaEventRecord(pager->done_ev, pager->stream);
        } else {
            cudaStreamSynchronize(pager->stream);
        }
        const uint64_t t_exit = llama_nemo_pager::mono_ns();
        t_desc_ns += t_exit - t_d0;
        t_last_end_ns = t_exit;
        return ssd_bytes;
    }

    // Restore any mode=1 col-format W_down slots back to raw before canonical prompt-eval kernels run.
    void revert_mode1_to_raw() {
        if (mode != 1 || !pager || !col_to_raw) return;
        bool any = false;
        for (uint8_t v : pager->n28_gpu_is_col) { if (v) { any = true; break; } }
        if (!any) {
            for (uint8_t v : pager->n28_host_is_col) { if (v) { any = true; break; } }
        }
        if (!any) return;
        for (size_t s = 0; s < pager->n28_gpu_is_col.size(); ++s) {
            if (!pager->n28_gpu_is_col[s]) continue;
            char * g_dn = pager->banks[1] + s * PROJ;
            col_to_raw(g_dn, d_tmp_col, pager->stream);
            cudaMemcpyAsync(g_dn, d_tmp_col, PROJ, cudaMemcpyDeviceToDevice, pager->stream);
            pager->n28_gpu_is_col[s] = 0;
        }
        void * tmp_raw = nullptr;
        for (size_t hs = 0; hs < pager->n28_host_is_col.size(); ++hs) {
            if (!pager->n28_host_is_col[hs]) continue;
            if (!tmp_raw) {
                if (cudaMalloc(&tmp_raw, PROJ) != cudaSuccess) {
                    throw std::runtime_error("N28 revert_mode1_to_raw failed to allocate tmp_raw");
                }
            }
            char * h_dn = pager->host(int(hs), 1);
            cudaMemcpyAsync(d_tmp_col, h_dn, PROJ, cudaMemcpyHostToDevice, pager->stream);
            col_to_raw(d_tmp_col, tmp_raw, pager->stream);
            cudaMemcpyAsync(h_dn, tmp_raw, PROJ, cudaMemcpyDeviceToHost, pager->stream);
            pager->n28_host_is_col[hs] = 0;
        }
        cudaStreamSynchronize(pager->stream);
        if (tmp_raw) cudaFree(tmp_raw);
    }

    void log_stats() const {
        if (mode == 0) return;
        if (mode == 1) {
            if (cnt_m1_gpu + cnt_m1_byp + cnt_m1_prom + cnt_m1_ssd == 0) return;
            std::fprintf(stderr, "n28-sparse[teardown]: mode=1 promote_hits=%d bypass_all=%d raw_only=%d | gpu=%llu bypass_ram=%llu prom_ram=%llu ssd=%llu r2c=%llu\n",
                    promote_hits, (int) bypass_all, (int) raw_only,
                    (unsigned long long) cnt_m1_gpu, (unsigned long long) cnt_m1_byp,
                    (unsigned long long) cnt_m1_prom, (unsigned long long) cnt_m1_ssd,
                    (unsigned long long) cnt_r2c);
            return;
        }
        const double tot = double(cnt_gf + cnt_gs + cnt_rf + cnt_ssd);
        if (tot == 0.0) return;
        const double toks = std::max(1.0, double(cnt_calls) / 28.0);
        std::fprintf(stderr, "n28-sparse[teardown]: mode=%d g_up=%d g_dn=%d h_proj=%d reuse=%d cpu_r2c=%d up_hits=%d | gf=%llu gs=%llu rf=%llu ssd=%llu (%.2f MB) | up_h2d=%llu up_d2h=%llu dn_h2d=%llu dn_d2h=%llu r2c=%llu evict=%llu\n",
                mode, g_up_cap, g_dn_cap, h_cap, (int) use_reuse, (int) use_cpu_r2c, up_promote_hits,
                (unsigned long long) cnt_gf, (unsigned long long) cnt_gs,
                (unsigned long long) cnt_rf, (unsigned long long) cnt_ssd,
                cnt_ssd_bytes / 1e6,
                (unsigned long long) cnt_up_h2d, (unsigned long long) cnt_up_d2h,
                (unsigned long long) cnt_dn_h2d, (unsigned long long) cnt_dn_d2h,
                (unsigned long long) cnt_r2c, (unsigned long long) cnt_evict_ssd);
        std::fprintf(stderr, "n28-time[ms/tok]: between=%.2f ssd_wait=%.2f rf=%.2f install=%.2f (r2c=%.2f evict=%.2f) desc=%.2f\n",
                t_between_ns / 1e6 / toks, t_ssd_wait_ns / 1e6 / toks,
                t_rf_ns / 1e6 / toks, t_install_ns / 1e6 / toks,
                t_r2c_ns / 1e6 / toks, t_evict_ns / 1e6 / toks,
                t_desc_ns / 1e6 / toks);
    }
};
