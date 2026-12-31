#pragma once

#include "llama-model.h"
#include "llama-fluxaeros-io.h"
#include "llama-nemo-reuse.h"
#include "llama-nemo-n29.h"
#include "llama-moe-cache-lru.h"
#include "llama-nemochonk-trace.h"

#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <liburing.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <ctime>
#include <mutex>
#include <thread>
#include <vector>

// One pager per CUDA context. The scheduler fences the previous layer before plan().
struct llama_nemo_pager {
    static constexpr size_t projection = BEL_NEMO_EXPERT_BYTES / 2;
    static constexpr size_t page = 4096;
    static constexpr size_t stride = projection + page;
    static constexpr size_t nss_data_off = 4096;
    static constexpr int depth = 32;
    static constexpr int nss_depth = 16;
    static constexpr int pf_experts = 16;
    static constexpr int pf_queue_cap = 32;
    static constexpr uint64_t PF_TAG = 1ULL << 63;
    static constexpr uint64_t EFD_TAG = 1ULL << 62;
    static_assert(projection % page == 0);

    static uint64_t mono_ns() {
        timespec ts{};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
    }

    int fd = -1;
    int nss_fd = -1;
    int efd = -1;
    bool use_nss = false;
    bool packed_nss = false;
    bool direct_rows = false;
    bool n35_mt = false;
    struct union_bucket {
        uint64_t calls = 0;
        uint64_t total_sel = 0;
        uint64_t uniq_sel = 0;
        uint64_t gpu_hit = 0;
        uint64_t host_fill = 0;
        uint64_t ssd_fill = 0;
        uint64_t read_bytes = 0;
    };
    std::array<union_bucket, 18> mt_union{};
    uint64_t tot_host_hits = 0;
    uint64_t tot_saves = 0;
    uint64_t tot_ssd_fills = 0;
    size_t nss_stride = BEL_NEMO_EXPERT_BYTES;
    std::unique_ptr<llama_nemo_reuse> reuse;
    std::unique_ptr<llama_nemo_n29> n29;
    size_t host_stride = BEL_NEMO_EXPERT_BYTES;
    std::array<size_t, 2> part_bytes{projection, projection};
    size_t read_stride = stride;
    size_t stage_bytes = 0;
    std::vector<char *> landing;
    std::array<char *, pf_experts> pf_ptrs{};
    std::array<std::array<char *, 2>, pf_experts> pf_gpu_ptrs{};
    std::array<std::array<cudaEvent_t, 2>, pf_experts> pf_gpu_ev{};
    std::array<std::array<bool, 2>, pf_experts> pf_gpu_issued{};
    std::array<std::array<bool, 2>, pf_experts> pf_gpu_need_h2d{};
    std::array<bool, pf_experts> pf_gpu_busy{};
    cudaStream_t pf_h2d_stream = nullptr;
    int pf_gpu_pool = 0; // transient GPU staging slots (0=disabled)
    int nss_cap = nss_depth;
    int pf_cap = pf_experts;
    int nss_total = nss_depth; // nss_cap * (dbuf ? 2 : 1)
    int cur_bank = 0;
    int ex_base = 0;
    int host_sample = 64;
    bool use_dbuf = false;
    bool use_split2 = false;
    bool use_sqpoll = false;
    std::array<int, pf_experts> pf_exchange_slot;
    std::array<int, nss_depth> exchange;
    int exchanges = 0;
    bool async_event = false;
    bool h2d_first = false;
    bool pf_exchange = false;
    bool pf_slice = false;
    bool pf_chain = false;
    int last_active_il = -1;
    bool async_io = false;
    bool split_ev = false;
    int pf_slack_us = 0; // >0: skip starting unbound pair if remaining lead < pf_slack_us
    bool submit_first = true;
    bool ev_pending = false;
    cudaEvent_t done_ev = nullptr;
    cudaEvent_t done_ev_up = nullptr;
    std::array<int32_t, 256> nss_moe_idx{};
    std::vector<std::array<size_t, 2>> offsets;
    std::array<char *, 2> banks{};
    std::vector<int> directory, keys, free_slots;
    std::vector<uint8_t> second_chance;
    std::vector<uint8_t> shadow;
    size_t shadow_hand = 0;
    size_t shadow_count = 0;
    size_t shadow_limit = 0;
    int host_policy = 0; // 0=clock, 1=lru_fifo, 2=score_sample
    std::unique_ptr<fluxaeros_io_sched> sched = std::make_unique<fluxaeros_io_sched>();
    int pf_demand_gate = 0; // >0: skip prefetch if current layer issued > gate demand SSD reads
    bool pressure = false;
    bool probation = false;
    bool keep_evicted = false;
    uint32_t disk_history = 0;
    size_t hand = 0;
    size_t bytes = 0;
    char * memory = nullptr;
    void * d_memory = nullptr;
    bool registered = false;
    std::array<int32_t, 10> n28_pin_hslot{};
    int n28_pin_n = 0;
    std::vector<uint8_t> n28_gpu_is_col;
    std::vector<uint8_t> n28_host_is_col;
    bool n28_is_pinned(int slot) const {
        for (int i = 0; i < n28_pin_n; ++i) {
            if (n28_pin_hslot[i] == slot) return true;
        }
        return false;
    }
    cudaStream_t stream = nullptr;
    io_uring ring{};
    bool initialized = false;

    struct transfer {
        char * device;
        char * source;
        unsigned length;
        bool is_nss_pair = false;
        int slot = -1;
        int parts_rem = 1;
        size_t remaining = 0;
        size_t payload = projection;
    };
    struct seg_sqe_item {
        size_t offset = 0;
        unsigned len = 0;
        char * dst = nullptr;
        int parent = -1;
    };
    std::array<transfer, depth> reads{};
    std::vector<seg_sqe_item> seg_q;
    int seg_inflight = 0;
    bool grouped = false;
    bool group_decode = false;
    bool stream_up = false;
    bool up_early = false;
    static constexpr uint64_t UP_PART_TAG = 1ULL << 60;
    static constexpr uint64_t RA_TAG      = 1ULL << 59;
    static constexpr int RA_CAP           = 12;
    struct ra_slot {
        int state = 0; // 0=free, 1=inflight, 2=ready, 3=attached_inflight
        int key = -1;
        int tgt_il = -1;
        int32_t gpu_slot = -1;
        char * buf = nullptr;
    };
    bool ra_enabled = false;
    float ra_margin = 0.04f;
    int ra_max = 4;
    bool ra_only_disk = false;
    int ra_cur_layer = -1;
    cudaStream_t ra_stream = nullptr;
    float * ra_h_scores = nullptr;
    void * ra_mem = nullptr;
    ra_slot ra_slots[RA_CAP]{};
    int ra_pending = 0;
    int pre_pending = 0;
    int32_t ra_pending_slots[10]{};
    uint64_t ra_sub = 0, ra_ready_hit = 0, ra_inflight_hit = 0, ra_waste = 0, ra_bytes = 0;
    uint64_t ra_calls = 0, ra_skip_gpu = 0, ra_skip_host = 0, ra_skip_margin = 0;
    int group_ready_n = 0;
    int32_t group_ready[10]{};
    int group_up_ready_n = 0;
    int32_t group_up_ready[10]{};
    cudaEvent_t up_ev[10]{};
    int group_host_n = 0;
    int32_t group_host_gpu_slot[10]{};
    int32_t group_host_ram_slot[10]{};
    int pending = 0;
    int held_reads_cnt = 0;
    uint64_t exp_batch_t0_ns = 0;
    uint64_t exp_batch_bytes = 0;
    uint64_t exp_batch_ops = 0;
    std::mutex hold_mu;

    // Dedicated async prefetch staging ring (never evicts GPU slots on mispredict).
    // pf_state: 0=free, 1=inflight_unbound, 2=ready_unbound, 3=copying_to_gpu, 4=inflight_bound_to_demand
    // Sliced NSS also uses 5=queued without I/O and 6=discard after CQE.
    std::array<uint8_t, pf_experts> pf_state{};
    std::array<uint8_t, pf_experts> pf_parts_done{};
    std::array<uint8_t, pf_experts> pf_parts_issued{};
    std::array<std::array<bool, 2>, pf_experts> pf_part_inflight{};
    std::array<int32_t, pf_experts> pf_key{};
    std::array<int32_t, pf_experts> pf_target_il{};
    std::array<uint64_t, pf_experts> pf_gen{};
    std::array<uint64_t, pf_experts> pf_epoch{};
    std::array<uint64_t, pf_experts> pf_rel_ns{};
    std::array<uint64_t, pf_experts> pf_sub_ns{};
    std::array<std::array<uint64_t, 2>, pf_experts> pf_cqe_ns{};
    std::array<std::array<char *, 2>, pf_experts> pf_dst{};
    std::array<std::array<unsigned, 2>, pf_experts> pf_len{};
    std::array<std::array<unsigned, 2>, pf_experts> pf_pad{};
    std::array<std::array<bool, 2>, pf_experts> pf_part_ok{};
    std::vector<int32_t> pf_dir;
    int pf_inflight = 0;
    int pf_demand_wait = 0;
    uint64_t next_gen = 1;
    uint64_t cur_epoch = 0;

    // Counters (read at teardown)
    uint64_t pf_submitted = 0;
    uint64_t pf_bytes = 0;
    uint64_t pf_hits = 0;
    uint64_t pf_ontime = 0;       // both SSD parts ready at bind time
    uint64_t pf_h2d_ontime = 0;   // both parts GPU-resident (H2D event done) at bind time
    uint64_t pf_part0_ontime = 0; // UP half SSD-ready at bind time
    uint64_t pf_late = 0;
    uint64_t pf_wasted = 0;
    uint64_t pf_gated = 0;
    uint64_t pf_waste_bytes = 0;
    uint64_t pf_promoted = 0;
    uint64_t pf_q_dropped = 0;
    uint64_t pf_stale_queued = 0;
    uint64_t pf_slack_skipped = 0;
    uint64_t pf_age_ns_sum = 0;
    uint64_t pf_sub_delay_ns_sum = 0;
    uint64_t pf_ssd_ns_sum = 0;
    uint64_t pf_stage_wait_ns_sum = 0;
    uint64_t pf_life_cnt = 0;
    uint64_t pf_sub_cnt = 0;
    uint64_t pf_cqe_cnt = 0;

    size_t host_hits = 0;
    size_t saves = 0;
    size_t read_bytes = 0;
    uint64_t completed_reads = 0;
    uint64_t completed_bytes = 0;

    // Single-owner async SQ/CQ worker state (active when async_io == true).
    struct pf_q_item {
        uint64_t epoch = 0;
        int32_t key = -1;
        int32_t target_il = -1;
        int32_t expert = -1;
        float score = 0.0f;
        uint64_t rel_ns = 0;
    };
    struct dem_q_item {
        size_t offset = 0;
        unsigned len = 0;
        char * stage = nullptr;
        char * dev0 = nullptr;
        char * dev1 = nullptr;
        bool is_pair = false;
        int slot = -1;
        int pf_slot = -1;
        int part = 0;
    };
    struct dem_done_item {
        char * stage = nullptr;
        char * dev0 = nullptr;
        char * dev1 = nullptr;
        bool is_pair = false;
        int slot = -1;
        int pf_slot = -1;
        int part = 0;
        int res = 0;
        unsigned exp_len = 0;
    };
    std::thread io_worker;
    std::mutex io_mu;
    std::condition_variable dem_cv;
    bool io_stop = false;
    bool efd_armed = false;
    uint64_t efd_buf = 0;
    int32_t active_il_shared = -1;
    uint64_t epoch_shared = 0;
    int dem_inflight = 0;
    std::vector<pf_q_item> pf_q;
    std::vector<dem_q_item> dem_q;
    std::vector<dem_q_item> held_dem_q;
    std::vector<dem_done_item> dem_done;
    std::array<dem_q_item, depth> dem_slots{};
    uint64_t dem_slot_busy = 0;
    // Per-pf-slot tag encodes (PF_TAG | (gen_low << 16) | (ps << 1) | part).
    std::array<uint16_t, pf_experts> pf_tag_gen{};

    ~llama_nemo_pager() {
        stop_io_worker();
        if (ra_stream) cudaStreamDestroy(ra_stream);
        if (ra_h_scores) cudaFreeHost(ra_h_scores);
        if (efd >= 0) close(efd);
        if (pf_h2d_stream) {
            cudaStreamSynchronize(pf_h2d_stream);
            for (int s = 0; s < pf_experts; ++s) {
                for (int p = 0; p < 2; ++p) {
                    if (pf_gpu_ev[s][p]) cudaEventDestroy(pf_gpu_ev[s][p]);
                    if (pf_gpu_ptrs[s][p]) cudaFree(pf_gpu_ptrs[s][p]);
                }
            }
            cudaStreamDestroy(pf_h2d_stream);
        }
        if (stream) {
            cudaStreamSynchronize(stream);
            for (auto & ev : up_ev) {
                if (ev) cudaEventDestroy(ev);
            }
            if (done_ev_up) cudaEventDestroy(done_ev_up);
            if (done_ev) cudaEventDestroy(done_ev);
            cudaStreamDestroy(stream);
        }
        n29.reset();
        if (ra_mem) {
            // Drain any leftover RA reads before freeing backing memory.
            bool busy = false;
            for (const auto & rs : ra_slots) busy |= (rs.state == 1 || rs.state == 3);
            while (busy) {
                io_uring_cqe * cqe = nullptr;
                int rc = io_uring_wait_cqe(&ring, &cqe);
                if (rc == -EINTR) continue;
                if (rc < 0) break;
                const uint64_t tag = io_uring_cqe_get_data64(cqe);
                io_uring_cqe_seen(&ring, cqe);
                if (tag & RA_TAG) {
                    const int s = int(tag & ~RA_TAG);
                    if (s >= 0 && s < RA_CAP) ra_slots[s].state = 0;
                }
                busy = false;
                for (const auto & rs : ra_slots) busy |= (rs.state == 1 || rs.state == 3);
            }
            free(ra_mem);
            ra_mem = nullptr;
            fprintf(stderr, "nemo-ra[teardown]: calls=%llu sub=%llu ready_hit=%llu inflight_hit=%llu waste=%llu skip_gpu=%llu skip_host=%llu skip_m=%llu bytes=%.2f MB margin=%.3f max=%d only_disk=%d\n",
                    (unsigned long long) ra_calls, (unsigned long long) ra_sub, (unsigned long long) ra_ready_hit,
                    (unsigned long long) ra_inflight_hit, (unsigned long long) ra_waste,
                    (unsigned long long) ra_skip_gpu, (unsigned long long) ra_skip_host, (unsigned long long) ra_skip_margin,
                    ra_bytes / 1e6, ra_margin, ra_max, (int) ra_only_disk);
        }
        if (initialized) io_uring_queue_exit(&ring);
        if (registered) cudaHostUnregister(memory);
        if (memory) munmap(memory, bytes);
        if (nss_fd >= 0) close(nss_fd);
    }

    void wake_io() const {
        if (efd < 0) return;
        const uint64_t one = 1;
        const ssize_t rc = write(efd, &one, sizeof(one));
        (void) rc;
    }

    void stop_io_worker() {
        if (!io_worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(io_mu);
            io_stop = true;
        }
        wake_io();
        io_worker.join();
    }

    void notify_epoch() {
        ++cur_epoch;
        last_active_il = -1;
        if (!async_io) return;
        {
            std::lock_guard<std::mutex> lk(io_mu);
            epoch_shared = cur_epoch;
            active_il_shared = -1;
            pf_stale_queued += pf_q.size();
            pf_q.clear();
        }
        wake_io();
    }

    bool try_open_nss(const char * path, const moe_cache_lru & lru) {
        struct nns1_hdr {
            char magic[4];
            uint32_t version;
            uint32_t n_moe;
            uint32_t n_expert;
            uint64_t proj_bytes;
            uint64_t expert_bytes;
            uint64_t data_offset;
            uint64_t checksum;
            int32_t moe_blocks[28];
        };
        int nfd = open(path, O_RDONLY | O_DIRECT);
        if (nfd < 0) {
            LLAMA_LOG_WARN("Nemo NSS: failed to open %s with O_DIRECT (errno=%d)\n", path, errno);
            return false;
        }
        alignas(4096) uint8_t hdr_buf[4096] = {};
        if (pread(nfd, hdr_buf, sizeof(hdr_buf), 0) != (ssize_t) sizeof(hdr_buf)) {
            close(nfd);
            LLAMA_LOG_WARN("Nemo NSS: failed to read header from %s\n", path);
            return false;
        }
        nns1_hdr h{};
        std::memcpy(&h, hdr_buf, sizeof(h));
        struct stat st{};
        const char * opt = std::getenv("BEL_NEMO_NB33");
        const char * rows = std::getenv("BEL_NEMO_NB35");
        direct_rows = rows && std::atoi(rows) != 0;
        const char * su = std::getenv("BEL_NEMO_NB35_STREAM");
        stream_up = direct_rows && su && std::atoi(su) != 0;
        const char * ue = std::getenv("BEL_NEMO_NB35_UP_EARLY");
        up_early = stream_up && ue && std::atoi(ue) != 0;
        const char * mt_env = std::getenv("BEL_NEMO_N35_MT");
        n35_mt = direct_rows && (!mt_env || std::atoi(mt_env) != 0);
        packed_nss = direct_rows || (opt && std::atoi(opt) != 0);
        if (packed_nss) {
            nss_stride = (ggml_cuda_n29::pair + page - 1) & ~(page - 1);
        }
        if (std::memcmp(h.magic, direct_rows ? "NB35" : packed_nss ? "NB33" : "NNS1", 4) != 0 || h.version != 1 ||
            h.n_moe != 28 || h.n_expert != (uint32_t) lru.n_expert ||
            h.proj_bytes != projection || h.expert_bytes != BEL_NEMO_EXPERT_BYTES ||
            h.data_offset != nss_data_off || fstat(nfd, &st) != 0 ||
            (uint64_t) st.st_size < nss_data_off + uint64_t(h.n_moe) * h.n_expert * nss_stride ||
            (packed_nss && (uint64_t) st.st_size != nss_data_off + uint64_t(h.n_moe) * h.n_expert * nss_stride)) {
            close(nfd);
            LLAMA_LOG_WARN("Nemo NSS: invalid header/size in %s\n", path);
            return false;
        }
        nss_moe_idx.fill(-1);
        for (int32_t m = 0; m < 28; ++m) {
            if (packed_nss && (h.moe_blocks[m] < 0 || h.moe_blocks[m] >= int(lru.clock.size()) ||
                    h.moe_blocks[m] >= int(nss_moe_idx.size()) || !lru.slot_map[h.moe_blocks[m]] || nss_moe_idx[h.moe_blocks[m]] != -1)) {
                close(nfd);
                return false;
            }
            if (h.moe_blocks[m] >= 0 && h.moe_blocks[m] < (int32_t) nss_moe_idx.size()) {
                nss_moe_idx[h.moe_blocks[m]] = m;
            }
        }
        nss_fd = nfd;
        use_nss = true;
        LLAMA_LOG_INFO("Nemo NSS: enabled 4K-aligned sidecar %s (checksum=0x%016llx)\n",
                path, (unsigned long long) h.checksum);
        return true;
    }

    size_t nss_offset(int il, int expert) const {
        const int32_t m = nss_moe_idx[il];
        GGML_ASSERT(m >= 0);
        return nss_data_off + (size_t(m) * 512 + size_t(expert)) * nss_stride;
    }

    static int key_layer_static(int key) { return key / 512; }
    static int key_expert_static(int key) { return key % 512; }

    void init(size_t mib, const moe_cache_lru & lru, const std::vector<ggml_tensor *> & pool, bool mixed = false) {
        if (fd < 0 || pool.size() != 2 || (!mixed && mib < 2048) || mib > 65536) {
            throw std::runtime_error("Nemo pager needs mapped experts and a victim budget of 2048..65536 MiB");
        }
        for (size_t i = 0; i < 2; ++i) {
            banks[i] = static_cast<char *>(pool[i]->data);
        }
        if (mixed) {
            for (size_t i = 0; i < 2; ++i) {
                part_bytes[i] = pool[i]->nb[2];
                if (!part_bytes[i] || part_bytes[i] > projection) {
                    throw std::runtime_error("Unsupported Nano expert projection size");
                }
            }
            host_stride = part_bytes[0] + part_bytes[1];
            read_stride = GGML_PAD(std::max(part_bytes[0], part_bytes[1]) + page - 1, page);
        }
        if (const char * nss_path = std::getenv("BEL_NEMO_NSS"); !mixed && nss_path && *nss_path) {
            if (!try_open_nss(nss_path, lru)) {
                throw std::runtime_error("Nemo BEL_NEMO_NSS requested but failed to validate");
            }
        }
        const char * orc_env = std::getenv("BEL_NEMO_ORACLE");
        const char * corc_env = std::getenv("BEL_NEMO_CPU_ORACLE");
        const char * tpf_env = std::getenv("BEL_NEMO_TOKPF");
        const bool has_oracle = (orc_env && *orc_env) || (corc_env && *corc_env) || (tpf_env && std::atoi(tpf_env) != 0);
        const char * nd_env = std::getenv("BEL_NEMO_NSS_DEPTH");
        nss_cap = (use_nss && nd_env && *nd_env) ? std::max(10, std::min(nss_depth, std::atoi(nd_env))) : nss_depth;
        const char * npr_env = std::getenv("BEL_NEMO_NO_PF_RESERVE");
        pf_cap = (!has_oracle && npr_env && std::atoi(npr_env) != 0) ? 0 : pf_experts;
        if (const char * pc_env = std::getenv("BEL_NEMO_PF_CAP"); pc_env && *pc_env) {
            pf_cap = std::max(0, std::min(pf_experts, std::atoi(pc_env)));
        }
        const char * db_env = std::getenv("BEL_NEMO_DBUF");
        use_dbuf = use_nss && db_env && std::atoi(db_env) != 0;
        nss_total = use_dbuf ? (nss_cap * 2) : nss_cap;
        const char * s2_env = std::getenv("BEL_NEMO_SPLIT2");
        use_split2 = use_nss && s2_env && std::atoi(s2_env) != 0;
        if (const char * hs_env = std::getenv("BEL_NEMO_HOST_SAMPLE"); hs_env && *hs_env) {
            host_sample = std::max(0, std::atoi(hs_env));
        }
        bytes = mib * 1024 * 1024;
        if (mixed) pf_cap = 0;
        stage_bytes = use_nss
                ? (size_t(nss_total) + size_t(pf_cap)) * BEL_NEMO_EXPERT_BYTES
                : (mixed ? depth : depth + pf_experts * 2) * read_stride;
        if (const char * e = std::getenv("BEL_NEMO_N29"); !mixed && e && std::atoi(e)) {
            if (const char * lp = std::getenv("BEL_NEMO_LAYER_PREFILL"); lp && std::atoi(lp)) {
                throw std::runtime_error("N29 does not support layer-major prefill; disable BEL_NEMO_LAYER_PREFILL or use N25");
            }
            n29 = std::make_unique<llama_nemo_n29>();
            host_stride = ggml_cuda_n29::pair;
        }
        if (packed_nss) {
            if (!n29) {
                throw std::runtime_error("NB33 and NB35 need N29");
            }
            n29->rows = direct_rows;
            host_stride = nss_stride;
        }
        if (bytes < stage_bytes + host_stride) {
            throw std::runtime_error("Nemo victim budget cannot hold staging and one expert per layout");
        }
        const int slots = (bytes - stage_bytes) / host_stride;
        directory.assign(lru.crf.size(), -1);
        pf_dir.assign(lru.crf.size(), -1);
        pf_key.fill(-1);
        pf_target_il.fill(-1);
        pf_state.fill(0);
        pf_parts_done.fill(0);
        pf_parts_issued.fill(0);
        for (int s = 0; s < pf_experts; ++s) {
            pf_part_inflight[s] = { false, false };
            pf_gpu_issued[s] = { false, false };
            pf_gpu_need_h2d[s] = { false, false };
            pf_gpu_busy[s] = false;
            pf_gpu_ptrs[s] = { nullptr, nullptr };
            pf_gpu_ev[s] = { nullptr, nullptr };
        }
        keys.assign(slots, -1);
        second_chance.resize(slots);
        const char * flag = std::getenv("BEL_NEMO_SHADOW");
        const char * nosh = std::getenv("BEL_NEMO_NO_SHADOW");
        if (!mixed && flag && std::atoi(flag) != 0 && !(nosh && std::atoi(nosh) != 0)) {
            shadow_limit = std::min(lru.n_slots / 3, slots / 8);
            shadow.resize(slots);
            const char * mode = std::getenv("BEL_NEMO_PRESSURE");
            pressure = mode && std::atoi(mode) != 0;
            probation = mode && std::atoi(mode) == 2;
        }
        if (const char * path = std::getenv("BEL_NEMO_REUSE"); !mixed && path && *path) {
            if (!use_nss || shadow_limit) {
                throw std::runtime_error("Nemo reuse needs NNS1 and shadows disabled");
            }
            reuse = std::make_unique<llama_nemo_reuse>();
            reuse->load(path, lru);
        }
        if (const char * hp = std::getenv("BEL_NEMO_HOST_POLICY"); hp && *hp) {
            if (std::strcmp(hp, "lru") == 0) host_policy = 1;
            else if (std::strcmp(hp, "score") == 0) host_policy = 2;
            else host_policy = 0;
        }
        if (const char * pg = std::getenv("BEL_NEMO_PF_DEMAND_GATE"); pg && *pg) {
            pf_demand_gate = std::max(0, std::atoi(pg));
        }
        const char * ke = std::getenv("BEL_NEMO_KEEP_EVICTED");
        keep_evicted = ke && std::atoi(ke) != 0;
        const char * ae = std::getenv("BEL_NEMO_ASYNC_EVENT");
        async_event = mixed || (ae && std::atoi(ae) != 0);
        const char * hf = std::getenv("BEL_NEMO_H2D_FIRST");
        h2d_first = !mixed && hf && std::atoi(hf) != 0;
        const char * pe = std::getenv("BEL_NEMO_PF_EXCHANGE");
        pf_exchange = pe && std::atoi(pe) != 0;
        const char * slice = std::getenv("BEL_NEMO_PF_SLICE");
        pf_slice = use_nss && pf_cap > 0 && slice && std::atoi(slice) != 0;
        const char * chn = std::getenv("BEL_NEMO_PF_CHAIN");
        pf_chain = use_nss && pf_cap > 0 && chn && std::atoi(chn) != 0;
        const char * aio = std::getenv("BEL_NEMO_ASYNC_IO");
        async_io = use_nss && pf_cap > 0 && aio && std::atoi(aio) != 0;
        if (async_io) pf_chain = false;
        if (async_io || pf_chain) pf_slice = true;
        const char * sev = std::getenv("BEL_NEMO_SPLIT_EV");
        split_ev = !mixed && sev && std::atoi(sev) != 0;
        if (const char * slk = std::getenv("BEL_NEMO_PF_SLACK_US"); slk && *slk) {
            pf_slack_us = std::max(0, std::atoi(slk));
        }
        const char * sf = std::getenv("BEL_NEMO_SUBMIT_FIRST");
        submit_first = !sf || std::atoi(sf) != 0;
        pf_exchange_slot.fill(-1);
        for (int i = slots - 1; i >= 0; --i) free_slots.push_back(i);
        const char * sqp_env = std::getenv("BEL_NEMO_SQPOLL");
        use_sqpoll = sqp_env && std::atoi(sqp_env) != 0;
        const unsigned ring_entries = 256;
        if (use_sqpoll) {
            io_uring_params params{};
            params.flags = IORING_SETUP_SQPOLL;
            params.sq_thread_idle = 2000;
            if (io_uring_queue_init_params(ring_entries, &ring, &params) < 0) {
                throw std::runtime_error("Nemo io_uring SQPOLL setup failed");
            }
        } else if (io_uring_queue_init(ring_entries, &ring, 0) < 0) {
            throw std::runtime_error("Nemo io_uring setup failed");
        }
        initialized = true;
        sched->set_release_callback([](void * user, int32_t il, int ev) {
            static_cast<llama_nemo_pager *>(user)->release_held_demand(il, ev);
        }, this);
        void * base = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
        if (base == MAP_FAILED) throw std::runtime_error("Nemo victim allocation failed");
        memory = static_cast<char *>(base);
        if (reuse) {
            exchange.fill(-1);
            for (int i = 0; i < nss_total; ++i) {
                landing.push_back(memory + size_t(i) * BEL_NEMO_EXPERT_BYTES);
            }
            for (int i = 0; i < pf_cap; ++i) {
                pf_ptrs[i] = memory + (size_t(nss_total) + size_t(i)) * BEL_NEMO_EXPERT_BYTES;
            }
            for (int i = 0; i < slots; ++i) {
                landing.push_back(memory + stage_bytes + size_t(i) * host_stride);
            }
        }
        const char * n28_env = std::getenv("BEL_NEMO_N28_MODE");
        if (n29 && (!reuse || pf_cap || use_dbuf || h2d_first || !submit_first || !use_split2 || split_ev || (n28_env && std::atoi(n28_env)))) {
            throw std::runtime_error("N29 requires N25 reuse, submit-first, split2, no split event, no prefetch reserve, no double buffer and N28 off");
        }
        const bool n28_map = n29 || (n28_env && std::atoi(n28_env) != 0);
        const unsigned int reg_flags = n28_map ? (cudaHostRegisterDefault | cudaHostRegisterMapped) : cudaHostRegisterDefault;
        if (cudaHostRegister(memory, bytes, reg_flags) != cudaSuccess) {
            throw std::runtime_error("Nemo victim registration failed");
        }
        registered = true;
        if (n28_map) {
            check(cudaHostGetDevicePointer(&d_memory, memory, 0));
        }
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            throw std::runtime_error("Nemo DMA stream creation failed");
        }
        if (cudaEventCreateWithFlags(&done_ev, cudaEventDisableTiming) != cudaSuccess) {
            throw std::runtime_error("Nemo DMA event creation failed");
        }
        if (split_ev && cudaEventCreateWithFlags(&done_ev_up, cudaEventDisableTiming) != cudaSuccess) {
            throw std::runtime_error("Nemo DMA up event creation failed");
        }
        if (up_early) {
            for (auto & ev : up_ev) {
                check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            }
        }
        if (const char * ra = std::getenv("BEL_NEMO_RA"); ra && std::atoi(ra) != 0 && direct_rows && !async_io && use_nss) {
            ra_enabled = true;
            if (const char * m = std::getenv("BEL_NEMO_RA_MARGIN"); m && *m) ra_margin = std::strtof(m, nullptr);
            if (const char * x = std::getenv("BEL_NEMO_RA_MAX"); x && *x) ra_max = std::max(1, std::min(RA_CAP, std::atoi(x)));
            if (const char * od = std::getenv("BEL_NEMO_RA_ONLY_DISK"); od && *od) ra_only_disk = std::atoi(od) != 0;
            if (posix_memalign(&ra_mem, page, size_t(RA_CAP) * nss_stride) != 0) {
                throw std::runtime_error("Nemo RA staging allocation failed");
            }
            std::memset(ra_mem, 0, size_t(RA_CAP) * nss_stride);
            for (int i = 0; i < RA_CAP; ++i) {
                ra_slots[i].buf = static_cast<char *>(ra_mem) + size_t(i) * nss_stride;
            }
            fprintf(stderr, "nemo-ra: enabled cap=%d bytes=%.2f MB margin=%.3f max=%d only_disk=%d\n",
                    RA_CAP, double(RA_CAP) * nss_stride / 1e6, ra_margin, ra_max, (int) ra_only_disk);
        }
        if (const char * gp = std::getenv("BEL_NEMO_PF_GPU_POOL"); gp && *gp && pf_cap > 0 && use_nss) {
            const int want = std::max(0, std::min(pf_cap, std::atoi(gp)));
            if (want > 0) {
                size_t free_b = 0, tot_b = 0;
                cudaMemGetInfo(&free_b, &tot_b);
                const size_t need_b = size_t(want) * BEL_NEMO_EXPERT_BYTES;
                if (free_b >= need_b + (256ULL << 20)) {
                    if (cudaStreamCreateWithFlags(&pf_h2d_stream, cudaStreamNonBlocking) != cudaSuccess) {
                        throw std::runtime_error("Nemo PF H2D stream creation failed");
                    }
                    int ok_cnt = 0;
                    for (int s = 0; s < want; ++s) {
                        if (cudaMalloc(reinterpret_cast<void **>(&pf_gpu_ptrs[s][0]), projection) != cudaSuccess ||
                            cudaMalloc(reinterpret_cast<void **>(&pf_gpu_ptrs[s][1]), projection) != cudaSuccess ||
                            cudaEventCreateWithFlags(&pf_gpu_ev[s][0], cudaEventDisableTiming) != cudaSuccess ||
                            cudaEventCreateWithFlags(&pf_gpu_ev[s][1], cudaEventDisableTiming) != cudaSuccess) {
                            break;
                        }
                        ++ok_cnt;
                    }
                    pf_gpu_pool = ok_cnt;
                } else {
                    LLAMA_LOG_WARN("Nemo PF GPU pool: insufficient free VRAM (%.1f MiB), disabled\n", free_b / 1048576.0);
                }
            }
        }
        if (async_io) {
            efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
            if (efd < 0) throw std::runtime_error("Nemo eventfd setup failed");
            pf_q.reserve(pf_queue_cap);
            dem_q.reserve(depth);
            dem_done.reserve(depth);
            io_worker = std::thread([this]() { io_worker_loop(); });
        }
        LLAMA_LOG_INFO("Nemo pager: GPU %d, host %d slots, stage=%d+%d (nss=%d dbuf=%d split2=%d sqpoll=%d aio=%d chain=%d gpool=%d slice=%d split_ev=%d slack=%d hsample=%d host_pol=%d pf_gate=%d sched=%d seg_kb=%zu exp_qd=%d)\n",
                lru.n_slots, slots, nss_total, pf_cap, (int) use_nss, (int) use_dbuf, (int) use_split2, (int) use_sqpoll,
                (int) async_io, (int) pf_chain, pf_gpu_pool, (int) pf_slice, (int) split_ev, pf_slack_us, host_sample, host_policy, pf_demand_gate,
                sched->mode, sched->exp_seg_bytes / 1024, sched->exp_qd);
    }

    char * host(int slot, int part) const {
        if (reuse) {
            return landing[nss_total + slot] + size_t(part) * projection;
        }
        return memory + stage_bytes + size_t(slot) * host_stride + (part ? part_bytes[0] : 0);
    }

    char * nss_stage(int idx) const {
        const int off = use_dbuf ? (cur_bank * nss_cap + idx) : idx;
        return reuse ? landing[off] : memory + size_t(off) * BEL_NEMO_EXPERT_BYTES;
    }

    char * pf_stage(int pf_slot, int part) const {
        if (use_nss) {
            char * base = reuse ? pf_ptrs[pf_slot] : memory + (size_t(nss_total) + size_t(pf_slot)) * BEL_NEMO_EXPERT_BYTES;
            return base + size_t(part) * projection;
        }
        return memory + (depth + size_t(pf_slot) * 2 + part) * stride;
    }

    bool pf_gpu_events_done(int s) const {
        if (pf_gpu_pool <= 0) return true;
        return !pf_gpu_busy[s];
    }

    // Main-thread only: poll pending transient GPU events and launch newly ready speculative H2Ds.
    // Keeps io_worker 100% free of libcuda.so mutex contention.
    void service_pf_gpu_main() {
        if (pf_gpu_pool <= 0) return;
        for (int s = 0; s < pf_gpu_pool; ++s) {
            bool need[2] = { false, false };
            {
                std::lock_guard<std::mutex> lk(io_mu);
                if (pf_gpu_busy[s]) {
                    bool all_done = true;
                    for (int p = 0; p < 2; ++p) {
                        if (pf_gpu_issued[s][p] && cudaEventQuery(pf_gpu_ev[s][p]) != cudaSuccess) {
                            all_done = false;
                        }
                    }
                    if (all_done) {
                        pf_gpu_busy[s] = false;
                        if (pf_state[s] == 6 && pf_parts_done[s] >= pf_parts_issued[s]) {
                            pf_gpu_issued[s] = { false, false };
                            pf_gpu_need_h2d[s] = { false, false };
                            pf_state[s] = 0;
                        }
                    }
                }
                if (pf_state[s] == 1 || pf_state[s] == 2) {
                    for (int p = 0; p < 2; ++p) {
                        if (pf_gpu_need_h2d[s][p] && !pf_gpu_issued[s][p] && pf_part_ok[s][p]) {
                            need[p] = true;
                            pf_gpu_need_h2d[s][p] = false;
                            pf_gpu_issued[s][p] = true;
                            pf_gpu_busy[s] = true;
                        }
                    }
                }
            }
            for (int p = 0; p < 2; ++p) {
                if (need[p] && pf_gpu_ptrs[s][p]) {
                    check(cudaMemcpyAsync(pf_gpu_ptrs[s][p], pf_stage(s, p), projection, cudaMemcpyHostToDevice, pf_h2d_stream));
                    check(cudaEventRecord(pf_gpu_ev[s][p], pf_h2d_stream));
                }
            }
        }
    }

    void maybe_launch_pf_gpu_h2d(int s, int part) {
        if (pf_gpu_pool <= 0 || s >= pf_gpu_pool || !pf_gpu_ptrs[s][part]) return;
        if (pf_gpu_issued[s][part]) return;
        pf_gpu_need_h2d[s][part] = true;
        pf_gpu_busy[s] = true;
    }

    // ---- Async single-owner SQ/CQ worker (active only when async_io == true) ----
    void arm_efd_locked() {
        if (efd_armed) return;
        auto * sqe = io_uring_get_sqe(&ring);
        if (!sqe) return;
        io_uring_prep_read(sqe, efd, &efd_buf, sizeof(efd_buf), 0);
        io_uring_sqe_set_data64(sqe, EFD_TAG);
        efd_armed = true;
    }

    void io_reclaim_locked() {
        const int32_t act = active_il_shared;
        const uint64_t ep = epoch_shared;
        // Drop stale queued hints with zero I/O.
        size_t keep = 0;
        for (size_t i = 0; i < pf_q.size(); ++i) {
            const auto & q = pf_q[i];
            if (q.epoch != ep || (act >= 0 && q.target_il <= act)) {
                ++pf_stale_queued;
                continue;
            }
            pf_q[keep++] = q;
        }
        pf_q.resize(keep);
        // Reclaim stale unbound staging slots (never touch inflight buffers until CQE returns).
        for (int s = 0; s < pf_cap; ++s) {
            if (pf_state[s] == 2 || pf_state[s] == 1) {
                const bool stale = (pf_epoch[s] != ep) || (act >= 0 && pf_target_il[s] <= act);
                if (!stale) continue;
                if (pf_key[s] >= 0) {
                    pf_dir[pf_key[s]] = -1;
                    pf_key[s] = -1;
                }
                ++pf_wasted;
                pf_waste_bytes += size_t(pf_parts_issued[s]) * projection;
                if (pf_parts_done[s] < pf_parts_issued[s]) {
                    pf_state[s] = 6; // wait for kernel DMA CQE
                } else if (pf_gpu_events_done(s)) {
                    pf_gpu_issued[s] = { false, false };
                    pf_gpu_need_h2d[s] = { false, false };
                    pf_state[s] = 0;
                } else {
                    pf_state[s] = 6;
                }
            } else if (pf_state[s] == 6 && pf_parts_done[s] >= pf_parts_issued[s] && pf_gpu_events_done(s)) {
                pf_gpu_issued[s] = { false, false };
                pf_gpu_need_h2d[s] = { false, false };
                pf_state[s] = 0;
            }
        }
    }

    int io_alloc_dem_slot_locked() {
        for (int i = 0; i < depth; ++i) {
            if (!(dem_slot_busy & (1ULL << i))) {
                dem_slot_busy |= (1ULL << i);
                return i;
            }
        }
        return -1;
    }

    void io_submit_locked() {
        bool need_submit = false;
        // Priority 1: authoritative demand SQEs.
        size_t di = 0;
        while (di < dem_q.size()) {
            const int dslot = io_alloc_dem_slot_locked();
            if (dslot < 0) break;
            auto * sqe = io_uring_get_sqe(&ring);
            if (!sqe) {
                dem_slot_busy &= ~(1ULL << dslot);
                break;
            }
            dem_slots[dslot] = dem_q[di++];
            const auto & d = dem_slots[dslot];
            io_uring_prep_read(sqe, nss_fd, d.stage, d.len, d.offset);
            io_uring_sqe_set_data64(sqe, uint64_t(dslot));
            ++dem_inflight;
            need_submit = true;
        }
        if (di > 0) dem_q.erase(dem_q.begin(), dem_q.begin() + di);

        // Priority 2: speculative projections ONLY when zero demand (or held KV-first demand) is queued or in flight.
        if (sched && sched->should_pause_prefetch(active_il_shared)) {
            sched->stat_pf_paused_kv.fetch_add(1, std::memory_order_relaxed);
            if (!efd_armed) {
                arm_efd_locked();
                need_submit = true;
            }
            if (need_submit || io_uring_sq_ready(&ring)) {
                while (io_uring_sq_ready(&ring)) {
                    const int n = io_uring_submit(&ring);
                    if (n <= 0 && n != -EINTR) GGML_ABORT("Nemo async io_uring submit failed: %d", n);
                }
            }
            return;
        }
        if (dem_q.empty() && held_dem_q.empty() && dem_inflight == 0 && pf_inflight == 0) {
            const uint64_t now = mono_ns();
            // First finish part 1 (DOWN) of any already-started valid pair (earliest target_il first).
            int best_s = -1;
            for (int s = 0; s < pf_cap; ++s) {
                if (pf_state[s] != 1 || pf_parts_issued[s] != 1 || pf_parts_done[s] != 1) continue;
                if (pf_epoch[s] != epoch_shared || (active_il_shared >= 0 && pf_target_il[s] <= active_il_shared)) continue;
                if (best_s < 0 || pf_target_il[s] < pf_target_il[best_s]) best_s = s;
            }
            if (best_s >= 0) {
                auto * sqe = io_uring_get_sqe(&ring);
                if (sqe) {
                    const int part = pf_parts_issued[best_s]++;
                    const int key = pf_key[best_s];
                    const size_t off = nss_offset(key_layer_static(key), key_expert_static(key)) + size_t(part) * projection;
                    io_uring_prep_read(sqe, nss_fd, pf_stage(best_s, part), unsigned(projection), off);
                    io_uring_sqe_set_data64(sqe, PF_TAG | (uint64_t(pf_tag_gen[best_s]) << 16) | (uint64_t(best_s) << 1) | uint64_t(part));
                    pf_len[best_s][part] = unsigned(projection);
                    pf_part_inflight[best_s][part] = true;
                    ++pf_inflight;
                    pf_bytes += projection;
                    need_submit = true;
                }
            } else if (!pf_q.empty()) {
                // Find free staging slot (never overwrite pending GPU event or active DMA).
                int free_s = -1;
                for (int s = 0; s < pf_cap; ++s) {
                    if (pf_state[s] == 0 && pf_gpu_events_done(s)) {
                        free_s = s;
                        break;
                    }
                }
                if (free_s >= 0) {
                    // Pick earliest deadline (target_il ascending, tie-break score descending).
                    size_t best_q = 0;
                    for (size_t i = 1; i < pf_q.size(); ++i) {
                        if (pf_q[i].target_il < pf_q[best_q].target_il ||
                            (pf_q[i].target_il == pf_q[best_q].target_il && pf_q[i].score > pf_q[best_q].score)) {
                            best_q = i;
                        }
                    }
                    const pf_q_item qi = pf_q[best_q];
                    pf_q.erase(pf_q.begin() + best_q);
                    bool skip = (qi.epoch != epoch_shared || (active_il_shared >= 0 && qi.target_il <= active_il_shared) || pf_dir[qi.key] >= 0);
                    if (!skip && pf_slack_us > 0 && active_il_shared >= 0) {
                        // Rough remaining slack estimate: ~1100 us per MoE layer lead.
                        const int lead_layers = std::max(0, qi.target_il - active_il_shared);
                        if (lead_layers * 1100 < pf_slack_us) {
                            ++pf_slack_skipped;
                            skip = true;
                        }
                    }
                    if (!skip) {
                        auto * sqe = io_uring_get_sqe(&ring);
                        if (sqe) {
                            pf_state[free_s] = 1;
                            pf_key[free_s] = qi.key;
                            pf_target_il[free_s] = qi.target_il;
                            pf_epoch[free_s] = qi.epoch;
                            pf_gen[free_s] = next_gen++;
                            pf_tag_gen[free_s] = uint16_t(pf_gen[free_s] & 0xFFFFu);
                            pf_rel_ns[free_s] = qi.rel_ns;
                            pf_sub_ns[free_s] = now;
                            pf_cqe_ns[free_s] = { 0, 0 };
                            pf_parts_done[free_s] = 0;
                            pf_parts_issued[free_s] = 1;
                            pf_part_ok[free_s] = { false, false };
                            pf_part_inflight[free_s] = { true, false };
                            pf_gpu_issued[free_s] = { false, false };
                            pf_gpu_need_h2d[free_s] = { false, false };
                            pf_gpu_busy[free_s] = false;
                            pf_dst[free_s] = { nullptr, nullptr };
                            pf_pad[free_s] = { 0, 0 };
                            pf_len[free_s] = { unsigned(projection), unsigned(projection) };
                            pf_dir[qi.key] = free_s;
                            const size_t off = nss_offset(qi.target_il, qi.expert);
                            io_uring_prep_read(sqe, nss_fd, pf_stage(free_s, 0), unsigned(projection), off);
                            io_uring_sqe_set_data64(sqe, PF_TAG | (uint64_t(pf_tag_gen[free_s]) << 16) | (uint64_t(free_s) << 1) | 0ULL);
                            ++pf_inflight;
                            ++pf_submitted;
                            pf_bytes += projection;
                            pf_sub_delay_ns_sum += (now > qi.rel_ns ? (now - qi.rel_ns) : 0);
                            ++pf_sub_cnt;
                            need_submit = true;
                        } else {
                            pf_q.push_back(qi);
                        }
                    }
                }
            }
        }
        if (!efd_armed) {
            arm_efd_locked();
            need_submit = true;
        }
        if (need_submit || io_uring_sq_ready(&ring)) {
            while (io_uring_sq_ready(&ring)) {
                const int n = io_uring_submit(&ring);
                if (n <= 0 && n != -EINTR) GGML_ABORT("Nemo async io_uring submit failed: %d", n);
            }
        }
    }

    void io_process_cqe_locked(uint64_t tag, int res) {
        if (tag == EFD_TAG) {
            efd_armed = false;
            return;
        }
        const uint64_t now = mono_ns();
        if (tag & PF_TAG) {
            const uint16_t gen_lo = uint16_t((tag >> 16) & 0xFFFFu);
            const int ps = int((tag >> 1) & 0x7FFFu);
            const int part = int(tag & 1);
            if (ps < 0 || ps >= pf_cap || pf_tag_gen[ps] != gen_lo) {
                GGML_ABORT("Nemo async PF stale generation mismatch: slot=%d got=%u exp=%u", ps, gen_lo, pf_tag_gen[ps]);
            }
            if (res != int(projection)) GGML_ABORT("Nemo async PF short read: %d / %u", res, unsigned(projection));
            ++completed_reads;
            completed_bytes += res;
            --pf_inflight;
            pf_part_inflight[ps][part] = false;
            pf_parts_done[ps]++;
            pf_cqe_ns[ps][part] = now;
            if (pf_sub_ns[ps] > 0) {
                pf_ssd_ns_sum += (now > pf_sub_ns[ps] ? (now - pf_sub_ns[ps]) : 0);
                ++pf_cqe_cnt;
            }
            if (pf_state[ps] == 6) {
                if (pf_parts_done[ps] >= pf_parts_issued[ps] && pf_gpu_events_done(ps)) {
                    pf_gpu_issued[ps] = { false, false };
                    pf_gpu_need_h2d[ps] = { false, false };
                    pf_state[ps] = 0;
                }
                return;
            }
            pf_part_ok[ps][part] = true;
            if (pf_state[ps] == 4) {
                // Bound to active demand: notify main thread immediately.
                dem_done.push_back({ pf_stage(ps, part), pf_dst[ps][part], nullptr, false, -1, ps, part, res, unsigned(projection) });
                pf_dst[ps][part] = nullptr;
                dem_cv.notify_one();
                return;
            }
            // Unbound speculative completion: launch H2D into transient GPU pool right away if enabled.
            if (pf_gpu_pool > 0 && pf_epoch[ps] == epoch_shared && (active_il_shared < 0 || pf_target_il[ps] > active_il_shared)) {
                maybe_launch_pf_gpu_h2d(ps, part);
            }
            if (pf_parts_done[ps] == 2 && pf_state[ps] == 1) {
                pf_state[ps] = 2;
            }
            return;
        }
        // Authoritative demand CQE.
        const int dslot = int(tag);
        if (dslot < 0 || dslot >= depth) GGML_ABORT("Nemo async demand bad slot: %d", dslot);
        const auto d = dem_slots[dslot];
        dem_slot_busy &= ~(1ULL << dslot);
        --dem_inflight;
        ++completed_reads;
        completed_bytes += res;
        dem_done.push_back({ d.stage, d.dev0, d.dev1, d.is_pair, d.slot, d.pf_slot, d.part, res, d.len });
        if (d.pf_slot >= 0) {
            pf_part_ok[d.pf_slot][d.part] = true;
            pf_parts_done[d.pf_slot]++;
            pf_part_inflight[d.pf_slot][d.part] = false;
        }
        dem_cv.notify_one();
    }

    void io_worker_loop() {
        for (;;) {
            std::unique_lock<std::mutex> lk(io_mu);
            if (io_stop && dem_inflight == 0 && pf_inflight == 0) {
                return;
            }
            // Drain all already-ready CQEs first.
            io_uring_cqe * cqe = nullptr;
            while (io_uring_peek_cqe(&ring, &cqe) == 0 && cqe != nullptr) {
                const uint64_t tag = io_uring_cqe_get_data64(cqe);
                const int res = cqe->res;
                io_uring_cqe_seen(&ring, cqe);
                io_process_cqe_locked(tag, res);
                cqe = nullptr;
            }
            io_reclaim_locked();
            if (!io_stop) io_submit_locked();
            if (io_stop && dem_inflight == 0 && pf_inflight == 0) return;
            // Release lock while waiting in io_uring_wait_cqe (single owner of ring).
            lk.unlock();
            io_uring_cqe * wcqe = nullptr;
            const int rc = io_uring_wait_cqe(&ring, &wcqe);
            lk.lock();
            if (rc == 0 && wcqe != nullptr) {
                const uint64_t tag = io_uring_cqe_get_data64(wcqe);
                const int res = wcqe->res;
                io_uring_cqe_seen(&ring, wcqe);
                io_process_cqe_locked(tag, res);
            } else if (rc < 0 && rc != -EINTR) {
                GGML_ABORT("Nemo async io_uring wait failed: %d", rc);
            }
        }
    }

    // ---- Legacy single-thread handlers (when async_io == false) ----
    void handle_pf_cqe(uint64_t tag, int res) {
        const int ps = int((tag & ~PF_TAG) >> 1);
        const int part = int(tag & 1);
        const unsigned exp_len = use_nss && !pf_slice ? unsigned(BEL_NEMO_EXPERT_BYTES) : pf_len[ps][part];
        if (res != int(exp_len)) GGML_ABORT("Nemo PF short read: %d / %u", res, exp_len);
        ++completed_reads;
        completed_bytes += res;
        if (pf_slice) {
            --pf_inflight;
            if (pf_state[ps] == 6) {
                pf_state[ps] = 0;
                return;
            }
        }
        if (use_nss && !pf_slice) {
            for (int p = 0; p < 2; ++p) {
                pf_part_ok[ps][p] = true;
                if (pf_dst[ps][p] != nullptr) {
                    check(cudaMemcpyAsync(pf_dst[ps][p], pf_stage(ps, p), projection, cudaMemcpyHostToDevice, stream));
                    pf_dst[ps][p] = nullptr;
                    --pf_demand_wait;
                }
            }
            pf_parts_done[ps] = pf_parts_issued[ps];
        } else {
            pf_part_ok[ps][part] = true;
            pf_parts_done[ps]++;
            if (pf_dst[ps][part] != nullptr) {
                check(cudaMemcpyAsync(pf_dst[ps][part], pf_stage(ps, part) + pf_pad[ps][part], projection, cudaMemcpyHostToDevice, stream));
                pf_dst[ps][part] = nullptr;
                --pf_demand_wait;
            }
        }
        if (pf_parts_done[ps] == (pf_slice ? 2 : pf_parts_issued[ps])) {
            if (!pf_slice) --pf_inflight;
            if (pf_state[ps] == 1) {
                pf_state[ps] = 2; // ready (unbound)
            } else if (pf_state[ps] == 4) {
                pf_state[ps] = 3; // bound demand H2D queued; free only after stream sync in finish()
            }
        }
    }

    // ---- FluxAeros Q1 demand submission (supports whole-expert and segmented chunks) ----
    static constexpr uint64_t SEG_TAG = 1ULL << 61;

    void pump_seg_q(int qd_override = -1, bool force = false) {
        int max_qd = (qd_override >= 0) ? qd_override : (sched ? sched->exp_qd : 32);
        if (!force && sched && sched->mode == fluxaeros_io_sched::MODE_DOORBELL_V2 &&
            sched->kv_io_busy.load(std::memory_order_relaxed)) {
            if (sched->v2_kv_qd <= 0) return;
            max_qd = std::min(max_qd, sched->v2_kv_qd);
        }
        bool pushed = false;
        while (seg_inflight < max_qd && !seg_q.empty()) {
            auto * sqe = io_uring_get_sqe(&ring);
            if (!sqe) break;
            const seg_sqe_item si = seg_q.back();
            seg_q.pop_back();
            io_uring_prep_read(sqe, nss_fd, si.dst, si.len, off_t(si.offset));
            io_uring_sqe_set_data64(sqe, SEG_TAG | uint64_t(si.parent));
            if (sched) {
                sched->record_io_size(si.len);
                sched->stat_exp_seg_sqes.fetch_add(1, std::memory_order_relaxed);
            }
            ++seg_inflight;
            pushed = true;
        }
        if (pushed) submit();
    }

    int cur_seg_qd_cap = -1;

    void enqueue_nss_sqe_sync(size_t off, unsigned len, char * stage, char * dev0, bool is_pair, int slot) {
        const int parent = pending++;
        const size_t seg_sz = (sched && sched->exp_seg_bytes >= 65536) ? sched->exp_seg_bytes : 0;
        if (exp_batch_t0_ns == 0) {
            exp_batch_t0_ns = mono_ns();
            if (sched) sched->record_exp_batch_begin(exp_batch_t0_ns);
        }
        exp_batch_bytes += len;
        exp_batch_ops++;
        if (seg_sz > 0 && len > seg_sz) {
            int n_segs = 0;
            for (size_t pos = 0; pos < len; ) {
                const unsigned take = unsigned(std::min<size_t>(seg_sz, len - pos));
                n_segs++;
                pos += take;
            }
            reads[parent] = { dev0, stage, len, is_pair, slot, n_segs, len };
            // Push in reverse so pop_back issues offsets in ascending order.
            size_t base_idx = seg_q.size();
            seg_q.resize(base_idx + size_t(n_segs));
            int si = n_segs - 1;
            for (size_t pos = 0; pos < len; ) {
                const unsigned take = unsigned(std::min<size_t>(seg_sz, len - pos));
                seg_q[base_idx + size_t(si--)] = { off + pos, take, stage + pos, parent };
                pos += take;
            }
            pump_seg_q(cur_seg_qd_cap);
        } else if (stream_up && group_decode && direct_rows && n29 && n29->compact && is_pair && len == nss_stride) {
            // Issue 4K-aligned W_up and W_down concurrently so W_up H2D overlaps W_down NVMe service.
            const unsigned up_len = unsigned(ggml_cuda_n29::up);
            const unsigned dn_len = unsigned(nss_stride - ggml_cuda_n29::up);
            auto * sqe0 = io_uring_get_sqe(&ring);
            auto * sqe1 = io_uring_get_sqe(&ring);
            GGML_ASSERT(sqe0 && sqe1);
            io_uring_prep_read(sqe0, nss_fd, stage, up_len, off_t(off));
            io_uring_sqe_set_data64(sqe0, UP_PART_TAG | (uint64_t(parent) << 1) | 0ULL);
            io_uring_prep_read(sqe1, nss_fd, stage + up_len, dn_len, off_t(off + up_len));
            io_uring_sqe_set_data64(sqe1, UP_PART_TAG | (uint64_t(parent) << 1) | 1ULL);
            reads[parent] = { dev0, stage, len, is_pair, slot, 2, len };
            if (sched) {
                sched->record_io_size(up_len);
                sched->record_io_size(dn_len);
            }
        } else {
            auto * sqe = io_uring_get_sqe(&ring);
            GGML_ASSERT(sqe);
            io_uring_prep_read(sqe, nss_fd, stage, len, off_t(off));
            io_uring_sqe_set_data64(sqe, uint64_t(parent));
            reads[parent] = { dev0, stage, len, is_pair, slot, 1, len };
            if (sched) sched->record_io_size(len);
        }
    }

    void release_held_demand(int32_t il, int reason) {
        std::vector<dem_q_item> to_go;
        {
            std::lock_guard<std::mutex> lk(hold_mu);
            to_go.swap(held_dem_q);
            held_reads_cnt = 0;
        }
        if (to_go.empty()) {
            if (!async_io && sched && sched->mode == fluxaeros_io_sched::MODE_DOORBELL_V2 && !seg_q.empty()) {
                pump_seg_q(-1, true);
            }
            if (sched) sched->note_hold_released(reason);
            return;
        }
        (void) il;
        if (async_io) {
            {
                std::lock_guard<std::mutex> lk(io_mu);
                for (const auto & d : to_go) {
                    dem_q.push_back(d);
                    if (sched) sched->record_io_size(d.len);
                }
                if (exp_batch_t0_ns == 0) {
                    exp_batch_t0_ns = mono_ns();
                    if (sched) sched->record_exp_batch_begin(exp_batch_t0_ns);
                }
            }
            if (sched) sched->note_hold_released(reason);
            wake_io();
            return;
        }
        for (const auto & d : to_go) {
            enqueue_nss_sqe_sync(d.offset, d.len, d.stage, d.dev0, d.is_pair, d.slot);
        }
        submit();
        if (sched) sched->note_hold_released(reason);
    }

    void pump_pf_chain() {
        if (!pf_chain || async_io || !pf_slice || pending || pf_demand_wait || pf_inflight || last_active_il < 0) return;
        if (sched && sched->should_pause_prefetch(last_active_il)) {
            sched->stat_pf_paused_kv.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        // Reclaim stale unbound hints/slots before choosing the next projection.
        for (int s = 0; s < pf_cap; ++s) {
            if (pf_state[s] == 2 || pf_state[s] == 1 || pf_state[s] == 5) {
                const int pl = key_layer_static(pf_key[s]);
                if (last_active_il >= 0 && pl <= last_active_il) {
                    const bool was_q = (pf_state[s] == 5);
                    pf_dir[pf_key[s]] = -1;
                    pf_key[s] = -1;
                    if (!was_q) {
                        ++pf_wasted;
                        pf_waste_bytes += size_t(pf_parts_issued[s]) * projection;
                    }
                    pf_state[s] = pf_parts_done[s] < pf_parts_issued[s] ? 6 : 0;
                }
            }
        }
        if (pf_inflight) return;
        int best = -1;
        for (int s = 0; s < pf_cap; ++s) {
            if (pf_state[s] != 1 && pf_state[s] != 5) continue;
            if (pf_parts_issued[s] >= 2) continue;
            if (best < 0) {
                best = s;
                continue;
            }
            const int bl = key_layer_static(pf_key[best]);
            const int sl = key_layer_static(pf_key[s]);
            if (sl < bl || (sl == bl && pf_state[s] == 1 && pf_state[best] != 1)) {
                best = s;
            }
        }
        if (best < 0) return;
        const int part = pf_parts_issued[best]++;
        const int key = pf_key[best];
        auto * sqe = io_uring_get_sqe(&ring);
        if (!sqe) {
            pf_parts_issued[best]--;
            return;
        }
        const size_t offset = nss_offset(key_layer_static(key), key_expert_static(key)) + size_t(part) * projection;
        io_uring_prep_read(sqe, nss_fd, pf_stage(best, part), unsigned(projection), offset);
        io_uring_sqe_set_data64(sqe, PF_TAG | (uint64_t(best) << 1) | uint64_t(part));
        pf_len[best][part] = unsigned(projection);
        ++pf_inflight;
        pf_state[best] = 1;
        pf_bytes += projection;
        if (part == 0) ++pf_submitted;
        submit();
    }

    void poll_pf_cqes(bool allow_chain = true) {
        if (async_io) return;
        io_uring_cqe * cqe = nullptr;
        while (io_uring_peek_cqe(&ring, &cqe) == 0 && cqe != nullptr) {
            const uint64_t tag = io_uring_cqe_get_data64(cqe);
            if (!(tag & PF_TAG)) break; // leave demand CQEs for finish()
            handle_pf_cqe(tag, cqe->res);
            io_uring_cqe_seen(&ring, cqe);
            cqe = nullptr;
        }
        if (allow_chain) pump_pf_chain();
    }

    void issue_projection(int s, const moe_cache_lru & lru, bool demand) {
        const int part = pf_parts_issued[s]++;
        const int key = pf_key[s];
        auto * sqe = io_uring_get_sqe(&ring);
        GGML_ASSERT(sqe && part < 2);
        const size_t offset = nss_offset(lru.key_layer(key), lru.key_expert(key)) + size_t(part) * projection;
        io_uring_prep_read(sqe, nss_fd, pf_stage(s, part), unsigned(projection), offset);
        io_uring_sqe_set_data64(sqe, PF_TAG | (uint64_t(s) << 1) | uint64_t(part));
        pf_len[s][part] = unsigned(projection);
        ++pf_inflight;
        if (demand) {
            read_bytes += projection;
            ++pf_promoted;
        } else {
            pf_state[s] = 1;
            pf_bytes += projection;
            if (part == 0) ++pf_submitted;
        }
    }

    void pump_pf(int layer, const moe_cache_lru & lru) {
        if (async_io) {
            service_pf_gpu_main();
            {
                std::lock_guard<std::mutex> lk(io_mu);
                active_il_shared = layer;
            }
            wake_io();
            return;
        }
        if (pf_chain) {
            last_active_il = layer;
            poll_pf_cqes(true);
            return;
        }
        if (!pf_slice || pending || pf_demand_wait) return;
        if (sched && sched->should_pause_prefetch(layer)) {
            sched->stat_pf_paused_kv.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        poll_pf_cqes();
        reclaim_stale_pf(layer, -1, lru);
        if (pf_inflight) return;
        int best = -1;
        for (int s = 0; s < pf_cap; ++s) {
            if (pf_state[s] != 1 && pf_state[s] != 5) continue;
            if (best < 0 || lru.key_layer(pf_key[s]) < lru.key_layer(pf_key[best]) ||
                (lru.key_layer(pf_key[s]) == lru.key_layer(pf_key[best]) && pf_parts_done[s] > pf_parts_done[best])) {
                best = s;
            }
        }
        if (best >= 0) {
            issue_projection(best, lru, false);
            submit();
        }
    }

    void reclaim_stale_pf(int active_il, int tgt_il, const moe_cache_lru & lru) {
        if (async_io) return; // io_worker owns reclamation
        for (int s = 0; s < pf_cap; ++s) {
            if (pf_state[s] == 2 || (pf_slice && (pf_state[s] == 1 || pf_state[s] == 5))) {
                const int pl = lru.key_layer(pf_key[s]);
                if (active_il < 0 || pl <= active_il || (tgt_il >= 0 && pl > tgt_il)) {
                    pf_dir[pf_key[s]] = -1;
                    pf_key[s] = -1;
                    if (pf_state[s] != 5) {
                        ++pf_wasted;
                        pf_waste_bytes += pf_slice ? size_t(pf_parts_issued[s]) * projection : BEL_NEMO_EXPERT_BYTES;
                    }
                    pf_state[s] = pf_parts_done[s] < pf_parts_issued[s] ? 6 : 0;
                }
            }
        }
    }

    int enqueue_pf_one(int tgt_il, int e, const moe_cache_lru & lru, float score = 1.0f) {
        if (e < 0 || e >= lru.n_expert) return 0;
        if (lru.slot_map[tgt_il][e] < lru.n_slots) return 0;
        const int key = lru.make_key(tgt_il, e);
        if (async_io) {
            if (directory[key] >= 0) return 0;
            std::lock_guard<std::mutex> lk(io_mu);
            if (pf_dir[key] >= 0) return 0;
            for (const auto & q : pf_q) {
                if (q.key == key && q.epoch == epoch_shared) return 0;
            }
            if ((int) pf_q.size() >= pf_queue_cap) {
                ++pf_q_dropped;
                return -1;
            }
            pf_q.push_back({ epoch_shared, key, tgt_il, e, score, mono_ns() });
            return 1;
        }
        if (directory[key] >= 0 || pf_dir[key] >= 0) return 0;
        int ps = -1;
        for (int s = 0; s < pf_cap; ++s) {
            if (pf_state[s] == 0) { ps = s; break; }
        }
        if (ps < 0) return -1;
        pf_state[ps] = 1;
        pf_key[ps] = key;
        pf_target_il[ps] = tgt_il;
        pf_parts_done[ps] = 0;
        pf_dst[ps][0] = pf_dst[ps][1] = nullptr;
        pf_part_ok[ps][0] = pf_part_ok[ps][1] = false;
        pf_dir[key] = ps;
        if (pf_slice) {
            pf_parts_issued[ps] = 0;
            pf_state[ps] = 5;
            return 1;
        }
        if (use_nss) {
            pf_parts_issued[ps] = 1;
            pf_len[ps][0] = unsigned(BEL_NEMO_EXPERT_BYTES);
            pf_pad[ps][0] = pf_pad[ps][1] = 0;
            auto * sqe = io_uring_get_sqe(&ring);
            if (!sqe) { pf_state[ps] = 0; pf_dir[key] = -1; pf_key[ps] = -1; return -1; }
            io_uring_prep_read(sqe, nss_fd, pf_stage(ps, 0), unsigned(BEL_NEMO_EXPERT_BYTES), nss_offset(tgt_il, e));
            io_uring_sqe_set_data64(sqe, PF_TAG | (uint64_t(ps) << 1));
            pf_bytes += BEL_NEMO_EXPERT_BYTES;
        } else {
            pf_parts_issued[ps] = 2;
            for (int part = 0; part < 2; ++part) {
                const size_t offset = offsets[tgt_il][part] + size_t(e) * projection;
                const size_t pad = offset % page;
                const unsigned len = pad ? stride : projection;
                pf_len[ps][part] = len;
                pf_pad[ps][part] = pad;
                auto * sqe = io_uring_get_sqe(&ring);
                if (!sqe) { pf_state[ps] = 0; pf_dir[key] = -1; pf_key[ps] = -1; return -1; }
                io_uring_prep_read(sqe, fd, pf_stage(ps, part), len, offset - pad);
                io_uring_sqe_set_data64(sqe, PF_TAG | (uint64_t(ps) << 1) | uint64_t(part));
                pf_bytes += len;
            }
        }
        ++pf_inflight;
        ++pf_submitted;
        return 1;
    }

    void prefetch_submit_pairs(int active_il, const moe_cache_lru & lru, const std::vector<std::pair<int32_t, int32_t>> & pairs, int budget) {
        if (pf_cap <= 0 || pairs.empty() || budget <= 0) return;
        if (sched && sched->should_pause_prefetch(active_il)) {
            sched->stat_pf_paused_kv.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (async_io) {
            int issued = 0;
            {
                std::lock_guard<std::mutex> lk(io_mu);
                active_il_shared = active_il;
            }
            for (const auto & [tgt_il, e] : pairs) {
                if (issued >= budget) break;
                const int rc = enqueue_pf_one(tgt_il, e, lru, 1.0f);
                if (rc < 0) break;
                issued += rc;
            }
            if (issued > 0) wake_io();
            return;
        }
        poll_pf_cqes();
        reclaim_stale_pf(active_il, -1, lru);
        int issued = 0;
        for (const auto & [tgt_il, e] : pairs) {
            if (issued >= budget) break;
            const int rc = enqueue_pf_one(tgt_il, e, lru);
            if (rc < 0) break;
            issued += rc;
        }
        if (issued > 0 && !pf_slice) submit();
    }

    void prefetch_submit(int active_il, int tgt_il, const moe_cache_lru & lru, const int32_t * pred_ids,
                         const float * pred_scores, int n_pred, float tau, int budget) {
        if (pf_cap <= 0 || n_pred <= 0 || budget <= 0) return;
        if (pf_demand_gate > 0) {
            const size_t dem_exps = read_bytes / BEL_NEMO_EXPERT_BYTES;
            if (dem_exps > (size_t) pf_demand_gate) {
                ++pf_gated;
                return;
            }
        }
        if (async_io) {
            int issued = 0;
            {
                std::lock_guard<std::mutex> lk(io_mu);
                active_il_shared = active_il;
            }
            for (int i = 0; i < n_pred && issued < budget; ++i) {
                const float sc = pred_scores ? pred_scores[i] : 1.0f;
                if (pred_scores && sc < tau) continue;
                const int rc = enqueue_pf_one(tgt_il, pred_ids[i], lru, sc);
                if (rc < 0) break;
                issued += rc;
            }
            if (issued > 0) wake_io();
            return;
        }
        poll_pf_cqes();
        reclaim_stale_pf(active_il, -1, lru);
        int issued = 0;
        for (int i = 0; i < n_pred && issued < budget; ++i) {
            if (pred_scores && pred_scores[i] < tau) continue;
            const int rc = enqueue_pf_one(tgt_il, pred_ids[i], lru);
            if (rc < 0) break;
            issued += rc;
        }
        if (issued > 0 && !pf_slice) submit();
    }

    double eviction_score(const moe_cache_lru & lru, int key) const {
        if (reuse) {
            return reuse->host_eviction_score(lru, key);
        }
        const double age = lru.eff_age(key);
        return (pressure || host_policy == 2) ? age / std::sqrt(std::max(1.0, 2.0 * lru.crf[key] - 1.0)) : age;
    }

    int reserve(const moe_cache_lru & lru, int layer, int key, bool promotion) {
        const size_t limit = pressure && disk_history ? std::min<size_t>(shadow_limit, 16) : shadow_limit;
        int slot;
        if (!free_slots.empty()) {
            slot = free_slots.back();
            free_slots.pop_back();
        } else if (shadow_count > (promotion ? limit : limit / 2)) {
            while (!shadow[shadow_hand]) {
                shadow_hand = (shadow_hand + 1) % keys.size();
            }
            slot = shadow_hand;
            shadow_hand = (shadow_hand + 1) % keys.size();
            directory[keys[slot]] = -1;
        } else if (reuse || shadow_limit || host_policy == 2) {
            double oldest = -1;
            slot = -1;
            const bool horizon = reuse && reuse->horizon && reuse->horizon->decoding;
            const bool sentinel = reuse && reuse->sentinel && reuse->sentinel->decoding;
            const int sample = sentinel ? llama_nemo_sentinel::probes : horizon ? llama_nemo_horizon::probes : host_sample;
            const int probes = sample == 0 ? (int) keys.size() : std::min<int>(sample, (int) keys.size());
            for (int i = 0; i < probes || slot < 0; ++i) {
                const int candidate = hand;
                hand = (hand + 1) % keys.size();
                const int cached = keys[candidate];
                if (lru.is_selected(layer, cached) || (shadow_limit && shadow[candidate]) || n28_is_pinned(candidate) || (n29 && n29->pinned[candidate])) {
                    continue;
                }
                const double age = eviction_score(lru, cached);
                if (age > oldest) {
                    oldest = age;
                    slot = candidate;
                }
            }
            if (sentinel && !lru.is_selected(layer, key) && eviction_score(lru, key) >= oldest) {
                return -1;
            }
            if (!keep_evicted && pressure && eviction_score(lru, key) >= oldest) {
                return -1;
            }
            if (horizon) {
                reuse->horizon->evict(keys[slot]);
            }
            directory[keys[slot]] = -1;
        } else if (host_policy == 1) {
            for (;;) {
                slot = hand;
                hand = (hand + 1) % keys.size();
                if (!lru.is_selected(layer, keys[slot])) break;
            }
            directory[keys[slot]] = -1;
        } else {
            for (;;) {
                slot = hand;
                hand = (hand + 1) % keys.size();
                if (lru.is_selected(layer, keys[slot])) continue;
                if (!second_chance[slot]) break;
                second_chance[slot] = 0;
            }
            directory[keys[slot]] = -1;
        }
        if (shadow_limit && shadow[slot]) {
            shadow[slot] = 0;
            --shadow_count;
        }
        GGML_ASSERT(directory[key] == -1);
        directory[key] = slot;
        keys[slot] = key;
        second_chance[slot] = lru.crf[key] >= 1.5f;
        if (!n28_host_is_col.empty()) {
            n28_host_is_col[slot] = 0;
        }
        return slot;
    }

    static void check(cudaError_t status) {
        if (status != cudaSuccess) GGML_ABORT("Nemo DMA: %s", cudaGetErrorString(status));
    }

    void submit() {
        if (async_io) return;
        if (use_sqpoll) {
            const int n = io_uring_submit(&ring);
            if (n < 0 && n != -EINTR) GGML_ABORT("Nemo submission failed: %d", n);
            return;
        }
        while (io_uring_sq_ready(&ring)) {
            const int n = io_uring_submit(&ring);
            if (n <= 0 && n != -EINTR) GGML_ABORT("Nemo submission failed: %d", n);
        }
    }

    void retire_pending() {
        if (ev_pending) {
            check(cudaEventSynchronize(done_ev));
            ev_pending = false;
        }
        for (int i = 0; i < exchanges; ++i) {
            if (exchange[i] >= 0) {
                std::swap(landing[ex_base + i], landing[nss_total + exchange[i]]);
                if (packed_nss) {
                    // The logical slot now owns a different mapped allocation.
                    const int h = exchange[i];
                    n29->addresses[h] = static_cast<const uint8_t *>(d_memory) + (host(h, 0) - memory) + ggml_cuda_n29::up;
                }
                exchange[i] = -1;
            }
        }
        exchanges = 0;
        if (async_io) {
            service_pf_gpu_main();
            std::lock_guard<std::mutex> lk(io_mu);
            for (int s = 0; s < pf_cap; ++s) {
                if (pf_state[s] == 3) {
                    if (pf_exchange_slot[s] >= 0) {
                        std::swap(pf_ptrs[s], landing[nss_total + pf_exchange_slot[s]]);
                        pf_exchange_slot[s] = -1;
                    }
                    if (pf_key[s] >= 0) {
                        pf_dir[pf_key[s]] = -1;
                        pf_key[s] = -1;
                    }
                    if (pf_gpu_events_done(s)) {
                        pf_gpu_issued[s] = { false, false };
                        pf_gpu_need_h2d[s] = { false, false };
                        pf_state[s] = 0;
                    } else {
                        pf_state[s] = 6;
                    }
                }
            }
            return;
        }
        for (int s = 0; s < pf_cap; ++s) {
            if (pf_state[s] == 3) {
                if (pf_exchange_slot[s] >= 0) {
                    std::swap(pf_ptrs[s], landing[nss_total + pf_exchange_slot[s]]);
                    pf_exchange_slot[s] = -1;
                }
                if (pf_key[s] >= 0) pf_dir[pf_key[s]] = -1;
                pf_key[s] = -1;
                pf_state[s] = 0;
            }
        }
    }

    void upload_demand(const transfer & t) {
        if (packed_nss) {
            n29->load(t.slot, -1, t.source, false);
        } else if (t.is_nss_pair) {
            check(cudaMemcpyAsync(banks[0] + size_t(t.slot) * projection, t.source, projection, cudaMemcpyHostToDevice, stream));
            check(cudaMemcpyAsync(banks[1] + size_t(t.slot) * projection, t.source + projection, projection, cudaMemcpyHostToDevice, stream));
        } else {
            check(cudaMemcpyAsync(t.device, t.source, t.payload, cudaMemcpyHostToDevice, stream));
        }
    }

    int ra_find_live(int key) const {
        if (!ra_enabled) return -1;
        for (int i = 0; i < RA_CAP; ++i) {
            if ((ra_slots[i].state == 1 || ra_slots[i].state == 2) && ra_slots[i].key == key) return i;
        }
        return -1;
    }

    void ra_submit(int tgt_il, const moe_cache_lru & lru, const float * scores, int cur_il) {
        if (!ra_enabled || !scores || tgt_il <= cur_il || tgt_il >= (int) lru.slot_map.size() || !lru.slot_map[tgt_il]) return;
        if (ra_only_disk && pending == 0) return;
        ++ra_calls;
        std::array<int, 512> ord;
        for (int i = 0; i < 512; ++i) ord[i] = i;
        auto cmp = [&](int a, int b) {
            const float va = std::isfinite(scores[a]) ? scores[a] : -1e30f;
            const float vb = std::isfinite(scores[b]) ? scores[b] : -1e30f;
            return va > vb;
        };
        std::partial_sort(ord.begin(), ord.begin() + 11, ord.end(), cmp);
        const float s11 = std::isfinite(scores[ord[10]]) ? scores[ord[10]] : -1e30f;
        int issued = 0;
        for (int r = 0; r < 10 && issued < ra_max; ++r) {
            const int e = ord[r];
            const float v = std::isfinite(scores[e]) ? scores[e] : -1e30f;
            if (v - s11 < ra_margin) { ++ra_skip_margin; break; }
            if (lru.slot_map[tgt_il][e] != lru.empty) { ++ra_skip_gpu; continue; }
            const int key = lru.make_key(tgt_il, e);
            if (directory[key] >= 0) { ++ra_skip_host; continue; }
            bool dup = false;
            for (int i = 0; i < RA_CAP; ++i) {
                if (ra_slots[i].state != 0 && ra_slots[i].key == key) { dup = true; break; }
            }
            if (dup) continue;
            int free_i = -1;
            for (int i = 0; i < RA_CAP; ++i) {
                if (ra_slots[i].state == 2 && ra_slots[i].tgt_il <= cur_il) {
                    ra_slots[i].state = 0;
                    ra_slots[i].key = -1;
                    ++ra_waste;
                }
                if (free_i < 0 && ra_slots[i].state == 0) free_i = i;
            }
            if (free_i < 0) break;
            io_uring_sqe * sqe = io_uring_get_sqe(&ring);
            if (!sqe) break;
            ra_slot & rs = ra_slots[free_i];
            io_uring_prep_read(sqe, nss_fd, rs.buf, unsigned(nss_stride), nss_offset(tgt_il, e));
            io_uring_sqe_set_data64(sqe, RA_TAG | uint64_t(free_i));
            rs.state = 1;
            rs.key = key;
            rs.tgt_il = tgt_il;
            rs.gpu_slot = -1;
            ++ra_sub;
            ra_bytes += nss_stride;
            ++issued;
        }
        if (issued > 0) submit();
    }

    void complete_whole(io_uring_cqe * cqe, uint64_t tag) {
        if (tag & RA_TAG) {
            const int s = int(tag & ~RA_TAG);
            GGML_ASSERT(s >= 0 && s < RA_CAP);
            ra_slot & rs = ra_slots[s];
            if (cqe->res != int(nss_stride)) GGML_ABORT("Nemo RA short read: %d / %zu", cqe->res, nss_stride);
            ++completed_reads;
            completed_bytes += cqe->res;
            io_uring_cqe_seen(&ring, cqe);
            if (rs.state == 3) {
                n29->load(rs.gpu_slot, -1, rs.buf, false);
                if (group_decode) {
                    GGML_ASSERT(group_ready_n < 10);
                    group_ready[group_ready_n++] = rs.gpu_slot;
                }
                --pending;
                rs.state = 0;
                rs.key = -1;
                rs.gpu_slot = -1;
            } else if (rs.tgt_il < ra_cur_layer) {
                rs.state = 0;
                rs.key = -1;
                ++ra_waste;
            } else {
                rs.state = 2;
            }
            return;
        }
        if (tag & UP_PART_TAG) {
            const uint64_t raw_idx = tag & ~UP_PART_TAG;
            const int idx = int(raw_idx >> 1);
            const bool is_down = (raw_idx & 1) != 0;
            transfer & t = reads[idx];
            const unsigned exp_len = is_down ? unsigned(nss_stride - ggml_cuda_n29::up) : unsigned(ggml_cuda_n29::up);
            if (cqe->res != int(exp_len)) GGML_ABORT("Nemo stream short read: %d / %u", cqe->res, exp_len);
            ++completed_reads;
            completed_bytes += cqe->res;
            if (!is_down) {
                check(cudaMemcpyAsync(n29->gpu[0] + size_t(t.slot) * n29->raw, t.source, ggml_cuda_n29::up, cudaMemcpyHostToDevice, stream));
                if (up_early && group_decode) {
                    GGML_ASSERT(group_up_ready_n < 10);
                    check(cudaEventRecord(up_ev[group_up_ready_n], stream));
                    group_up_ready[group_up_ready_n++] = t.slot;
                }
            } else {
                if (n29->sparse_down && n29->compact) {
                    check(cudaMemcpyAsync(n29->tmp + ggml_cuda_n29::up, t.source + ggml_cuda_n29::up, ggml_cuda_n29::down, cudaMemcpyHostToDevice, stream));
                    n29->pack_col(n29->tmp + ggml_cuda_n29::up, n29->gpu[1] + size_t(t.slot) * n29->raw);
                } else {
                    check(cudaMemcpyAsync(n29->gpu[1] + size_t(t.slot) * n29->raw, t.source + ggml_cuda_n29::up, ggml_cuda_n29::down, cudaMemcpyHostToDevice, stream));
                }
                ++n29->promotions;
            }
            io_uring_cqe_seen(&ring, cqe);
            if (--t.parts_rem == 0) {
                if (group_decode) {
                    GGML_ASSERT(group_ready_n < 10);
                    group_ready[group_ready_n++] = t.slot;
                }
                --pending;
            }
            return;
        }
        const transfer & t = reads[tag];
        // A page-aligned read can extend past EOF. Require the full packed projection, not trailing padding.
        if (cqe->res < int(t.length)) GGML_ABORT("Nemo short read: %d / %u", cqe->res, t.length);
        ++completed_reads;
        completed_bytes += cqe->res;
        upload_demand(t);
        if (group_decode) {
            GGML_ASSERT(group_ready_n < 10);
            group_ready[group_ready_n++] = t.slot;
        }
        io_uring_cqe_seen(&ring, cqe);
        --pending;
    }

    // KV callbacks run on the scheduler thread after start() enqueues all victim saves. Keep the event join in finish().
    void poll_demand() {
        if (async_io || !packed_nss || !n29->compact) return;
        while (pending) {
            io_uring_cqe * cqe = nullptr;
            if (io_uring_peek_cqe(&ring, &cqe) != 0) return;
            const uint64_t tag = io_uring_cqe_get_data64(cqe);
            if (tag & (SEG_TAG | PF_TAG)) return;
            complete_whole(cqe, tag);
        }
    }

    void finish(void (*wait_event)(void *, void *) = nullptr, void * backend = nullptr) {
        // Hard barrier: release any held Q1 demand reads if BasinKV did not already trigger release.
        if (sched && sched->kv_hold_active.load(std::memory_order_relaxed)) {
            release_held_demand(-1, 100);
        } else {
            bool has_held = false;
            {
                std::lock_guard<std::mutex> lk(hold_mu);
                has_held = !held_dem_q.empty();
            }
            if (has_held) release_held_demand(-1, 100);
        }
        if (async_io) {
            std::vector<dem_done_item> batch;
            for (;;) {
                {
                    std::unique_lock<std::mutex> lk(io_mu);
                    if (!dem_done.empty()) {
                        batch.swap(dem_done);
                    } else if (pending || pf_demand_wait) {
                        dem_cv.wait(lk, [&]() { return !dem_done.empty() || io_stop; });
                        batch.swap(dem_done);
                    } else {
                        break;
                    }
                }
                for (const auto & d : batch) {
                    if (d.res != int(d.exp_len)) GGML_ABORT("Nemo async short read: %d / %u", d.res, d.exp_len);
                    if (d.pf_slot >= 0) {
                        std::lock_guard<std::mutex> lk(io_mu);
                        check(cudaMemcpyAsync(d.dev0, d.stage, projection, cudaMemcpyHostToDevice, stream));
                        --pf_demand_wait;
                        if (pf_parts_done[d.pf_slot] == 2 && pf_state[d.pf_slot] == 4) {
                            pf_state[d.pf_slot] = 3;
                        }
                    } else if (d.is_pair) {
                        check(cudaMemcpyAsync(banks[0] + size_t(d.slot) * projection, d.stage, projection, cudaMemcpyHostToDevice, stream));
                        check(cudaMemcpyAsync(banks[1] + size_t(d.slot) * projection, d.stage + projection, projection, cudaMemcpyHostToDevice, stream));
                        --pending;
                    } else {
                        check(cudaMemcpyAsync(d.dev0, d.stage, projection, cudaMemcpyHostToDevice, stream));
                        --pending;
                    }
                }
                batch.clear();
            }
            if (exp_batch_t0_ns > 0 && exp_batch_ops > 0 && sched) {
                sched->record_exp_batch_end(exp_batch_t0_ns, mono_ns(), exp_batch_ops, exp_batch_bytes);
                exp_batch_t0_ns = 0; exp_batch_ops = 0; exp_batch_bytes = 0;
            }
            if (async_event && wait_event != nullptr) {
                check(cudaEventRecord(done_ev, stream));
                wait_event(backend, done_ev);
                ev_pending = true;
                return;
            }
            check(cudaStreamSynchronize(stream));
            ev_pending = false;
            retire_pending();
            return;
        }
        while (pending || pf_demand_wait) {
            if (!seg_q.empty()) pump_seg_q(-1, true);
            io_uring_cqe * cqe = nullptr;
            const int rc = io_uring_wait_cqe(&ring, &cqe);
            if (rc == -EINTR) continue;
            if (rc < 0) GGML_ABORT("Nemo completion failed: %d", rc);
            const uint64_t tag = io_uring_cqe_get_data64(cqe);
            if (tag & PF_TAG) {
                handle_pf_cqe(tag, cqe->res);
                io_uring_cqe_seen(&ring, cqe);
                continue;
            }
            if (tag & RA_TAG) {
                complete_whole(cqe, tag);
                continue;
            }
            if (tag & SEG_TAG) {
                const int parent = int(tag & ~SEG_TAG);
                transfer & t = reads[parent];
                if (cqe->res <= 0 || size_t(cqe->res) > t.remaining) {
                    GGML_ABORT("Nemo invalid segment size: %d", cqe->res);
                }
                t.remaining -= cqe->res;
                ++completed_reads;
                completed_bytes += cqe->res;
                --seg_inflight;
                io_uring_cqe_seen(&ring, cqe);
                if (!seg_q.empty()) pump_seg_q(-1, true);
                if (--t.parts_rem == 0) {
                    if (t.remaining != 0) {
                        GGML_ABORT("Nemo incomplete expert read: %zu bytes missing", t.remaining);
                    }
                    upload_demand(t);
                    --pending;
                }
                continue;
            }
            complete_whole(cqe, tag);
        }
        if (exp_batch_t0_ns > 0 && exp_batch_ops > 0 && sched) {
            sched->record_exp_batch_end(exp_batch_t0_ns, mono_ns(), exp_batch_ops, exp_batch_bytes);
            exp_batch_t0_ns = 0; exp_batch_ops = 0; exp_batch_bytes = 0;
        }
        if (pf_chain) pump_pf_chain();
        const bool event = async_event && wait_event != nullptr;
        if (event) {
            check(cudaEventRecord(done_ev, stream));
            wait_event(backend, done_ev);
        }
        if (n29 && !n29->arrivals.empty()) {
            // Compute and packing only read the arrived weights. Retire the host copies before reusing slots.
            for (auto [g, h] : n29->arrivals) {
                n29->save(g, host(h, 0));
            }
            n29->ssd_loans += n29->arrivals.size();
            n29->arrivals.clear();
            if (event) check(cudaEventRecord(done_ev, stream));
        }
        if (event) {
            ev_pending = true;
            return;
        }
        check(cudaStreamSynchronize(stream));
        ev_pending = false;
        retire_pending();
    }

    void start(int layer, moe_cache_lru & lru, const std::vector<moe_cache_lru::fill> & fills,
               const std::vector<int32_t> & previous, bool overlap, bool decode, bool keep_compact = false, int n_tokens = 1) {
        group_decode = grouped && decode;
        group_ready_n = 0;
        group_up_ready_n = 0;
        group_host_n = 0;
        ra_pending = 0;
        pre_pending = 0;
        ra_cur_layer = layer;
        if (ra_enabled) {
            for (int i = 0; i < RA_CAP; ++i) {
                if (ra_slots[i].state == 2 && ra_slots[i].tgt_il < layer) {
                    ra_slots[i].state = 0;
                    ra_slots[i].key = -1;
                    ++ra_waste;
                }
            }
        }
        host_hits = saves = read_bytes = 0;
        const bool use_compact = decode || keep_compact;
        GGML_ASSERT(pending == 0);
        const uint64_t bind_ns = mono_ns();
        if (async_io) {
            service_pf_gpu_main();
            std::lock_guard<std::mutex> lk(io_mu);
            // Keep target_il == layer alive until all fills for this layer are bound below.
            active_il_shared = std::max(0, layer) - 1;
            // Remove any queued hints for this layer or earlier (zero wasted bytes).
            size_t keep = 0;
            for (size_t i = 0; i < pf_q.size(); ++i) {
                if (pf_q[i].target_il <= layer || pf_q[i].epoch != epoch_shared) {
                    ++pf_stale_queued;
                    continue;
                }
                pf_q[keep++] = pf_q[i];
            }
            pf_q.resize(keep);
        } else if (pf_slice) {
            last_active_il = layer;
            poll_pf_cqes(false);
            for (int s = 0; s < pf_cap; ++s) {
                if (pf_state[s] == 5 && lru.key_layer(pf_key[s]) <= layer) {
                    pf_dir[pf_key[s]] = -1;
                    pf_key[s] = -1;
                    pf_state[s] = 0;
                }
            }
        }
        if (use_dbuf) {
            cur_bank ^= 1;
        } else {
            retire_pending();
        }
        if (reuse) {
            if (direct_rows) {
                n29->set_decode(previous, use_compact);
            } else if (n29 && !decode) {
                n29->restore(landing, nss_total);
            }
            reuse->observe(lru, layer, use_compact, int(fills.size()));
            reuse->recycle(lru, directory);
        }
        // Pass 0: submit NNS1 O_DIRECT SSD reads immediately (or hold in Q1 on SSD-overflow MQA layers).
        const bool hold_q1 = sched && use_nss && decode && overlap && sched->should_hold_experts(layer) && fills.size() <= (size_t) nss_cap;
        int pre_submitted = 0;
        std::vector<uint8_t> is_pre_ssd(fills.size(), 0);
        std::array<int, 10> ra_pre_idx{};
        if (submit_first && use_nss && fills.size() <= (size_t) nss_cap) {
            int first_fi = -1;
            if (async_io) {
                std::lock_guard<std::mutex> lk(io_mu);
                for (size_t fi = 0; fi < fills.size(); ++fi) {
                    const auto & f = fills[fi];
                    const int key = lru.make_key(layer, f.expert);
                    if (directory[key] >= 0) continue;
                    if (const int ps = pf_dir[key]; ps >= 0 && (pf_state[ps] == 1 || pf_state[ps] == 2 || pf_state[ps] == 4)) continue;
                    is_pre_ssd[fi] = 1;
                    if (first_fi < 0) first_fi = (int) fi;
                    ++pre_submitted;
                }
            } else {
                for (size_t fi = 0; fi < fills.size(); ++fi) {
                    const auto & f = fills[fi];
                    const int key = lru.make_key(layer, f.expert);
                    if (directory[key] >= 0) continue;
                    if (const int ps = pf_dir[key]; ps >= 0 && (pf_state[ps] == 1 || pf_state[ps] == 2 || pf_state[ps] == 4)) continue;
                    if (const int ri = ra_find_live(key); group_decode && ri >= 0) {
                        ra_pre_idx[fi] = ri + 1;
                        continue;
                    }
                    is_pre_ssd[fi] = 1;
                    if (first_fi < 0) first_fi = (int) fi;
                    ++pre_submitted;
                }
            }
            if (hold_q1 && pre_submitted > 0) {
                std::lock_guard<std::mutex> hlk(hold_mu);
                for (size_t fi = 0; fi < fills.size(); ++fi) {
                    if (!is_pre_ssd[fi]) continue;
                    const auto & f = fills[fi];
                    if (!packed_nss && use_split2 && pre_submitted == 1) {
                        char * stage = nss_stage(0);
                        const size_t base_off = nss_offset(layer, f.expert);
                        for (int part = 0; part < 2; ++part) {
                            held_dem_q.push_back({ base_off + size_t(part) * projection, unsigned(projection),
                                    stage + size_t(part) * projection, banks[part] + size_t(f.slot) * projection,
                                    nullptr, false, f.slot, -1, part });
                            read_bytes += projection;
                        }
                    } else {
                        char * stage = nss_stage(held_reads_cnt++);
                        const unsigned len = unsigned(nss_stride);
                        held_dem_q.push_back({ nss_offset(layer, f.expert), len, stage, nullptr, nullptr, true, f.slot, -1, 0 });
                        read_bytes += len;
                    }
                }
                sched->note_hold_begin(layer);
            } else if (!packed_nss && use_split2 && pre_submitted == 1) {
                const auto & f = fills[(size_t) first_fi];
                char * stage = nss_stage(0);
                const size_t base_off = nss_offset(layer, f.expert);
                if (async_io) {
                    std::lock_guard<std::mutex> lk(io_mu);
                    for (int part = 0; part < 2; ++part) {
                        dem_q.push_back({ base_off + size_t(part) * projection, unsigned(projection),
                                stage + size_t(part) * projection, banks[part] + size_t(f.slot) * projection,
                                nullptr, false, f.slot, -1, part });
                        ++pending;
                        read_bytes += projection;
                    }
                    wake_io();
                } else {
                    for (int part = 0; part < 2; ++part) {
                        enqueue_nss_sqe_sync(base_off + size_t(part) * projection, unsigned(projection),
                                stage + size_t(part) * projection, banks[part] + size_t(f.slot) * projection, false, f.slot);
                        read_bytes += projection;
                    }
                    submit();
                }
            } else if (pre_submitted > 0) {
                if (async_io) {
                    std::lock_guard<std::mutex> lk(io_mu);
                    for (size_t fi = 0; fi < fills.size(); ++fi) {
                        if (!is_pre_ssd[fi]) continue;
                        const auto & f = fills[fi];
                        char * stage = nss_stage(pending);
                        const unsigned len = unsigned(nss_stride);
                        dem_q.push_back({ nss_offset(layer, f.expert), len, stage, nullptr, nullptr, true, f.slot, -1, 0 });
                        ++pending;
                        read_bytes += len;
                    }
                    wake_io();
                } else {
                    const bool v2_pace = (sched && sched->mode == fluxaeros_io_sched::MODE_DOORBELL_V2 &&
                                          decode && overlap && sched->is_mqa_ssd_layer(layer));
                    cur_seg_qd_cap = v2_pace ? sched->v2_pre_qd : -1;
                    for (size_t fi = 0; fi < fills.size(); ++fi) {
                        if (!is_pre_ssd[fi]) continue;
                        const auto & f = fills[fi];
                        char * stage = nss_stage(pending);
                        const unsigned len = unsigned(nss_stride);
                        enqueue_nss_sqe_sync(nss_offset(layer, f.expert), len, stage, nullptr, true, f.slot);
                        read_bytes += len;
                    }
                    cur_seg_qd_cap = -1;
                    submit();
                }
            }
        }
        pre_pending = pending;
        if (use_dbuf) {
            retire_pending();
            ex_base = cur_bank * nss_cap;
        } else {
            ex_base = 0;
        }
        int pre_idx = 0;
        std::vector<std::pair<char *, char *>> deferred_d2h;
        bool wake_needed = false;
        size_t cur_host_fills = 0, cur_ssd_fills = 0;
        for (size_t fi = 0; fi < fills.size(); ++fi) {
            const auto & f = fills[fi];
            const int key = lru.make_key(layer, f.expert);
            const int src = directory[key];
            const int victim = previous[f.slot];
            const bool can_borrow = reuse && (decode || (direct_rows && keep_compact && fills.size() <= (size_t) nss_cap)) &&
                lru.n_filled == lru.n_slots && reuse->borrow(key);
            const bool borrow = can_borrow && (!reuse->ssd_only || src < 0);
            int dst = -1;
            if (victim >= 0 && directory[victim] >= 0) {
                const int slot = directory[victim];
                if (!reuse) {
                    GGML_ASSERT(shadow_limit && shadow[slot]);
                    shadow[slot] = 0;
                    --shadow_count;
                }
                second_chance[slot] = lru.crf[victim] >= 1.5f;
            } else if (victim >= 0 && (use_nss || !free_slots.empty() || keys.size() > lru.uniq.size())) {
                dst = reserve(lru, layer, victim, src >= 0);
            }
            if (dst >= 0) {
                ++saves;
                ++tot_saves;
                if (!n28_host_is_col.empty() && !n28_gpu_is_col.empty()) {
                    n28_host_is_col[dst] = n28_gpu_is_col[f.slot];
                }
            }
            if (src >= 0) {
                ++host_hits;
                ++tot_host_hits;
                ++cur_host_fills;
            } else {
                ++tot_ssd_fills;
                ++cur_ssd_fills;
            }
            if (n29) {
                GGML_ASSERT(n29->backing[f.slot] < 0 || (victim >= 0 && directory[victim] == n29->backing[f.slot]));
                n29->release(f.slot);
            }
            if (dst >= 0 && n29) {
                n29->save(f.slot, host(dst, 0));
            } else if (dst >= 0) {
                for (int part = 0; part < 2; ++part) {
                    char * gpu = banks[part] + f.slot * part_bytes[part];
                    if (h2d_first) {
                        deferred_d2h.emplace_back(host(dst, part), gpu);
                    } else {
                        check(cudaMemcpyAsync(host(dst, part), gpu, part_bytes[part], cudaMemcpyDeviceToHost, stream));
                    }
                }
            }
            if (src >= 0 && n29) {
                if (group_decode && group_host_n < 10) {
                    group_host_gpu_slot[group_host_n] = f.slot;
                    group_host_ram_slot[group_host_n] = src;
                    ++group_host_n;
                }
                n29->load(f.slot, src, host(src, 0), borrow);
            } else if (src >= 0) {
                if (!n28_gpu_is_col.empty() && !n28_host_is_col.empty()) {
                    n28_gpu_is_col[f.slot] = n28_host_is_col[src];
                }
                for (int part = 0; part < 2; ++part) {
                    char * gpu = banks[part] + f.slot * part_bytes[part];
                    check(cudaMemcpyAsync(gpu, host(src, part), part_bytes[part], cudaMemcpyHostToDevice, stream));
                }
            } else if (const int ps = [&]() {
                    if (!n28_gpu_is_col.empty()) n28_gpu_is_col[f.slot] = 0;
                    if (!async_io) return pf_dir[key];
                    std::lock_guard<std::mutex> lk(io_mu);
                    return pf_dir[key];
                }(); ps >= 0 && (async_io || pf_state[ps] == 1 || pf_state[ps] == 2 || pf_state[ps] == 4)) {
                ++pf_hits;
                if (async_io) {
                    bool ok0 = false, ok1 = false;
                    {
                        std::lock_guard<std::mutex> lk(io_mu);
                        if (pf_state[ps] != 1 && pf_state[ps] != 2 && pf_state[ps] != 4) {
                            // Race with reclaim before bind: fall back to normal demand read.
                            if (borrow) {
                                exchange[pending] = reserve(lru, layer, key, false);
                                exchanges = std::max(exchanges, pending + 1);
                                reuse->loans.emplace_back(f.slot, key);
                            }
                            char * stage = nss_stage(pending);
                            const unsigned len = unsigned(nss_stride);
                            dem_q.push_back({ nss_offset(layer, f.expert), len, stage, nullptr, nullptr, true, f.slot, -1, 0 });
                            ++pending;
                            read_bytes += len;
                            wake_needed = true;
                            continue;
                        }
                        ok0 = pf_part_ok[ps][0];
                        ok1 = pf_part_ok[ps][1];
                        if (ok0) ++pf_part0_ontime;
                        if (ok0 && ok1) {
                            ++pf_ontime;
                            if (pf_rel_ns[ps] > 0 && bind_ns > pf_rel_ns[ps]) {
                                pf_age_ns_sum += bind_ns - pf_rel_ns[ps];
                                if (pf_cqe_ns[ps][1] > 0 && bind_ns > pf_cqe_ns[ps][1]) {
                                    pf_stage_wait_ns_sum += bind_ns - pf_cqe_ns[ps][1];
                                }
                                ++pf_life_cnt;
                            }
                        } else {
                            ++pf_late;
                        }
                        if (pf_gpu_pool > 0 && ps < pf_gpu_pool) {
                            const bool gpu0_ready = pf_gpu_issued[ps][0] && cudaEventQuery(pf_gpu_ev[ps][0]) == cudaSuccess;
                            const bool gpu1_ready = pf_gpu_issued[ps][1] && cudaEventQuery(pf_gpu_ev[ps][1]) == cudaSuccess;
                            if (gpu0_ready && gpu1_ready) ++pf_h2d_ontime;
                        }
                        if (pf_exchange && use_nss && borrow) {
                            pf_exchange_slot[ps] = reserve(lru, layer, key, false);
                            reuse->loans.emplace_back(f.slot, key);
                        }
                        bool all_ssd_ok = true;
                        for (int part = 0; part < 2; ++part) {
                            char * gpu = banks[part] + f.slot * projection;
                            if (pf_part_ok[ps][part]) {
                                if (pf_gpu_pool > 0 && ps < pf_gpu_pool && pf_gpu_issued[ps][part] && pf_gpu_ptrs[ps][part]) {
                                    if (cudaEventQuery(pf_gpu_ev[ps][part]) != cudaSuccess) {
                                        check(cudaStreamWaitEvent(stream, pf_gpu_ev[ps][part], 0));
                                    }
                                    check(cudaMemcpyAsync(gpu, pf_gpu_ptrs[ps][part], projection, cudaMemcpyDeviceToDevice, stream));
                                } else {
                                    check(cudaMemcpyAsync(gpu, pf_stage(ps, part), projection, cudaMemcpyHostToDevice, stream));
                                }
                            } else if (pf_part_inflight[ps][part]) {
                                pf_dst[ps][part] = gpu;
                                ++pf_demand_wait;
                                all_ssd_ok = false;
                            } else {
                                pf_parts_issued[ps]++;
                                pf_part_inflight[ps][part] = true;
                                const size_t off = nss_offset(layer, f.expert) + size_t(part) * projection;
                                dem_q.push_back({ off, unsigned(projection), pf_stage(ps, part), gpu, nullptr, false, f.slot, ps, part });
                                ++pf_demand_wait;
                                ++pf_promoted;
                                read_bytes += projection;
                                all_ssd_ok = false;
                                wake_needed = true;
                            }
                        }
                        pf_gpu_need_h2d[ps] = { false, false };
                        if (!pf_gpu_issued[ps][0] && !pf_gpu_issued[ps][1]) {
                            pf_gpu_busy[ps] = false;
                        }
                        pf_state[ps] = all_ssd_ok ? 3 : 4;
                        pf_dir[key] = -1;
                    }
                    (void) ok0; (void) ok1;
                } else {
                    if (pf_slice && pf_parts_issued[ps] == 1) issue_projection(ps, lru, true);
                    const bool ok0 = pf_part_ok[ps][0];
                    const bool ok1 = pf_part_ok[ps][1];
                    if (ok0) ++pf_part0_ontime;
                    if (ok0 && ok1) ++pf_ontime;
                    else ++pf_late;
                    if (pf_exchange && use_nss && borrow) {
                        pf_exchange_slot[ps] = reserve(lru, layer, key, false);
                        reuse->loans.emplace_back(f.slot, key);
                    }
                    for (int part = 0; part < 2; ++part) {
                        char * gpu = banks[part] + f.slot * projection;
                        if (pf_part_ok[ps][part]) {
                            check(cudaMemcpyAsync(gpu, pf_stage(ps, part) + pf_pad[ps][part], projection, cudaMemcpyHostToDevice, stream));
                        } else {
                            pf_dst[ps][part] = gpu;
                            ++pf_demand_wait;
                        }
                    }
                    pf_state[ps] = (pf_parts_done[ps] == pf_parts_issued[ps]) ? 3 : 4;
                    pf_dir[key] = -1;
                }
            } else if (group_decode && ra_pre_idx[fi]) {
                ra_slot & rs = ra_slots[ra_pre_idx[fi] - 1];
                if (rs.state == 2) {
                    n29->load(f.slot, -1, rs.buf, false);
                    rs.state = 0;
                    rs.key = -1;
                    ++ra_ready_hit;
                } else if (rs.state == 1) {
                    rs.state = 3;
                    rs.gpu_slot = f.slot;
                    GGML_ASSERT(ra_pending < 10);
                    ra_pending_slots[ra_pending++] = f.slot;
                    ++pending;
                    ++ra_inflight_hit;
                } else {
                    GGML_ABORT("Nemo RA invalid state %d", rs.state);
                }
            } else if (is_pre_ssd[fi]) {
                if (borrow) {
                    const int h = reserve(lru, layer, key, false);
                    if (n29 && !packed_nss) {
                        n29->arrivals.emplace_back(f.slot, h);
                    } else {
                        exchange[pre_idx] = h;
                        exchanges = std::max(exchanges, pre_idx + 1);
                    }
                    reuse->loans.emplace_back(f.slot, key);
                }
                ++pre_idx;
            } else if (use_nss) {
                GGML_ASSERT(!n29 || !borrow);
                if (borrow) {
                    exchange[pending] = reserve(lru, layer, key, false);
                    exchanges = std::max(exchanges, pending + 1);
                    reuse->loans.emplace_back(f.slot, key);
                }
                char * stage = nss_stage(pending);
                const unsigned len = unsigned(nss_stride);
                if (async_io) {
                    {
                        std::lock_guard<std::mutex> lk(io_mu);
                        dem_q.push_back({ nss_offset(layer, f.expert), len, stage, nullptr, nullptr, true, f.slot, -1, 0 });
                        ++pending;
                        read_bytes += len;
                    }
                    wake_needed = true;
                    if (pending == nss_cap) {
                        wake_io();
                        wake_needed = false;
                        finish();
                    }
                } else {
                    enqueue_nss_sqe_sync(nss_offset(layer, f.expert), len, stage, nullptr, true, f.slot);
                    read_bytes += len;
                    if (pending == nss_cap) {
                        submit();
                        finish();
                    }
                }
            } else {
                for (int part = 0; part < 2; ++part) {
                    const size_t payload = part_bytes[part];
                    char * gpu = banks[part] + f.slot * payload;
                    const size_t offset = offsets[layer][part] + f.expert * payload;
                    const size_t pad = offset % page;
                    char * stage = memory + pending * read_stride;
                    const unsigned len = GGML_PAD(pad + payload, page);
                    auto * sqe = io_uring_get_sqe(&ring);
                    GGML_ASSERT(sqe);
                    io_uring_prep_read(sqe, fd, stage, len, offset - pad);
                    io_uring_sqe_set_data64(sqe, pending);
                    reads[pending++] = { gpu, stage + pad, unsigned(pad + payload), false, -1, 1, 0, payload };
                    read_bytes += len;
                    if (pending == depth) {
                        submit();
                        finish();
                    }
                }
            }
            if (src >= 0 && borrow) {
                reuse->loans.emplace_back(f.slot, key);
            } else if (src >= 0 && shadow_limit) {
                GGML_ASSERT(!shadow[src]);
                shadow[src] = 1;
                second_chance[src] = 0;
                ++shadow_count;
            } else if (src >= 0) {
                directory[key] = -1;
                keys[src] = -1;
                free_slots.push_back(src);
            }
        }
        for (const auto & p : deferred_d2h) {
            check(cudaMemcpyAsync(p.first, p.second, projection, cudaMemcpyDeviceToHost, stream));
        }
        if (n_tokens >= 1) {
            const int bucket = n_tokens <= 16 ? n_tokens : 17;
            auto & b = mt_union[bucket];
            const uint64_t uniq = (uint64_t) lru.uniq.size();
            b.calls++;
            b.total_sel += (uint64_t) n_tokens * 10u;
            b.uniq_sel += uniq;
            b.gpu_hit += uniq >= fills.size() ? uniq - fills.size() : 0;
            b.host_fill += cur_host_fills;
            b.ssd_fill += cur_ssd_fills;
            b.read_bytes += read_bytes;
        }
        disk_history = (disk_history << 1) | (read_bytes != 0);
        if (reuse) {
            reuse->recycle(lru, directory);
            if (n29 && use_compact) {
                n29->observe(lru.n_filled, keys.size() - free_slots.size(), reuse->loans.size());
            }
        } else {
            lru.recyclable.clear();
        }
        if (probation && disk_history && lru.n_filled == lru.n_slots && fills.size() <= BEL_NEMO_TOPK) {
            for (const auto & f : fills) {
                const int key = lru.make_key(layer, f.expert);
                if (directory[key] >= 0 && lru.crf[key] < 8.0f) {
                    lru.recyclable.push_back(f.slot);
                }
            }
        }
        if (async_io) {
            (void) wake_needed;
            {
                std::lock_guard<std::mutex> lk(io_mu);
                active_il_shared = layer;
            }
            wake_io();
        } else {
            submit();
        }
        if (!overlap && !fills.empty()) finish();
    }
};
