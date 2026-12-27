#include "llama-nemo-prefill.h"
#include "llama-impl.h"

#if defined(__linux__)
#include <fcntl.h>
#include <liburing.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
namespace {

static constexpr size_t NP_PROJ_BYTES = 1671168;
static constexpr size_t NP_PAIR_BYTES = NP_PROJ_BYTES * 2;
static constexpr size_t NP_NSS_DATA_OFF = 4096;
static constexpr size_t NP_PAGE = 4096;

struct np_ssd_streamer {
    int nss_fd = -1;
    int gguf_fd = -1;
    bool use_nss = false;
    bool own_fd = false;
    int n_moe = 28;
    int n_expert = 512;
    int slab_experts = 64;
    size_t io_block = 2 * 1024 * 1024;
    int io_qd = 4;

    // Pinned host ring (for io_uring O_DIRECT) - up to 16 slots (default 8 when seeding to keep ~92% of host arena free!)
    static constexpr int MAX_RING_SLOTS = 16;
    int ring_slots = 16;
    struct slot_buf {
        char * ptr = nullptr;
        size_t alloc_bytes = 0;
        int moe_idx = -1;
        int exp_start = -1;
        int exp_count = 0;
        int ready = 0;    // 0=free, 1=reading, 2=ready, 3=in_use
        int error = 0;
    };
    slot_buf slots[MAX_RING_SLOTS];
    bool borrowed_ring = false;

    std::mutex mu;
    std::condition_variable cv_prod;
    std::condition_variable cv_cons;
    std::thread worker;
    bool stop = false;
    bool stream_all = false;
    int stream_cur_moe = 0;
    int stream_cur_exp = 0;
    int last_chunk_idx = -1;
    int sync_next_slot = 0;
    uint64_t total_bytes = 0;
    double worker_ms = 0.0;

    // On-demand single-layer offsets (when gguf fallback used)
    std::vector<std::array<size_t, 2>> gguf_offsets;

    ~np_ssd_streamer() {
        stop_worker();
        if (!borrowed_ring) {
            for (int i = 0; i < MAX_RING_SLOTS; ++i) {
                if (slots[i].ptr) free(slots[i].ptr);
            }
        }
        if (own_fd && nss_fd >= 0) close(nss_fd);
    }

    bool init(int ext_nss_fd, const char * nss_path, int ext_gguf_fd,
              const std::vector<std::array<size_t, 2>> & off,
              int n_moe_, int n_exp_, int slab_exp_,
              void * borrow_host = nullptr, size_t borrow_host_bytes = 0,
              int req_ring_slots = 16) {
        n_moe = n_moe_;
        n_expert = n_exp_;
        slab_experts = slab_exp_;
        ring_slots = std::min(MAX_RING_SLOTS, std::max(4, req_ring_slots));
        gguf_offsets = off;
        gguf_fd = ext_gguf_fd;

        if (const char * qb = std::getenv("BEL_NEMO_PF_IO_QD"); qb && std::atoi(qb) > 0) {
            io_qd = std::min(32, std::max(1, std::atoi(qb)));
        } else {
            io_qd = 8;
        }
        if (const char * bb = std::getenv("BEL_NEMO_PF_IO_MB"); bb && std::atoi(bb) > 0) {
            io_block = size_t(std::min(8, std::max(1, std::atoi(bb)))) * 1024 * 1024;
        }

        if (ext_nss_fd >= 0) {
            nss_fd = ext_nss_fd;
            use_nss = true;
        } else if (nss_path && *nss_path) {
            int fd = open(nss_path, O_RDONLY | O_DIRECT);
            if (fd >= 0) {
                nss_fd = fd;
                use_nss = true;
                own_fd = true;
            }
        }
        if (!use_nss && gguf_fd < 0) {
            LLAMA_LOG_ERROR("nemo-prefill: no O_DIRECT fd available for expert streaming\n");
            return false;
        }

        const size_t max_slab = (size_t(slab_experts) * NP_PAIR_BYTES + 2 * NP_PAGE + NP_PAGE - 1) & ~(NP_PAGE - 1);
        const size_t need_ring = max_slab * size_t(ring_slots);
        if (borrow_host && borrow_host_bytes >= need_ring && (reinterpret_cast<uintptr_t>(borrow_host) & (NP_PAGE - 1)) == 0) {
            // Reuse already-pinned pager->memory for zero extra host RAM & zero cudaHostRegister.
            char * base = static_cast<char *>(borrow_host);
            borrowed_ring = true;
            for (int i = 0; i < ring_slots; ++i) {
                slots[i].ptr = base + size_t(i) * max_slab;
                slots[i].alloc_bytes = max_slab;
            }
            return true;
        }
        for (int i = 0; i < ring_slots; ++i) {
            void * p = nullptr;
            if (posix_memalign(&p, NP_PAGE, max_slab) != 0 || !p) {
                LLAMA_LOG_ERROR("nemo-prefill: posix_memalign(%zu) failed\n", max_slab);
                return false;
            }
            // Touch pages once so O_DIRECT does not fault during streaming.
            std::memset(p, 0, NP_PAGE);
            slots[i].ptr = static_cast<char *>(p);
            slots[i].alloc_bytes = max_slab;
        }
        return true;
    }

    static double now_ms() {
        using clk = std::chrono::steady_clock;
        return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
    }

    void read_nss_slab(io_uring & ring, char * dst, int moe_idx, int exp_start, int exp_count) {
        const size_t off0 = NP_NSS_DATA_OFF + (size_t(moe_idx) * n_expert + size_t(exp_start)) * NP_PAIR_BYTES;
        const size_t total = size_t(exp_count) * NP_PAIR_BYTES;
        size_t issued = 0, done = 0;
        int inflight = 0;
        while (done < total) {
            while (inflight < io_qd && issued < total) {
                const size_t len = std::min(io_block, total - issued);
                io_uring_sqe * sqe = io_uring_get_sqe(&ring);
                if (!sqe) break;
                io_uring_prep_read(sqe, nss_fd, dst + issued, len, off0 + issued);
                sqe->user_data = len;
                issued += len;
                inflight++;
            }
            io_uring_submit_and_wait(&ring, 1);
            io_uring_cqe * cqe;
            unsigned head;
            int n = 0;
            io_uring_for_each_cqe(&ring, head, cqe) {
                if (cqe->res != (int) cqe->user_data) {
                    LLAMA_LOG_ERROR("nemo-prefill: NSS short read %d vs %llu\n", cqe->res, (unsigned long long) cqe->user_data);
                }
                done += size_t(cqe->user_data);
                inflight--;
                n++;
            }
            io_uring_cq_advance(&ring, n);
        }
        total_bytes += total;
    }

    void start_continuous() {
        stop_worker();
        stop = false;
        stream_all = true;
        stream_cur_moe = 0;
        stream_cur_exp = 0;
        for (int i = 0; i < ring_slots; ++i) slots[i].ready = 0;
        if (!use_nss) return;
        worker = std::thread([this]() {
            const double wt0 = now_ms();
            io_uring ring{};
            if (io_uring_queue_init(64, &ring, 0) < 0) {
                LLAMA_LOG_ERROR("nemo-prefill: io_uring_queue_init failed\n");
                return;
            }
            // Keep io_qd SQEs in flight continuously across slab boundaries.
            size_t slot_off[MAX_RING_SLOTS] = {};
            size_t slot_tot[MAX_RING_SLOTS] = {};
            size_t slot_done[MAX_RING_SLOTS] = {};
            int active_sidx = -1;
            int next_slot = 0;
            int inflight = 0;
            size_t bytes_done_local = 0;

            auto acquire_next_slot = [&](bool wait_if_empty) -> bool {
                std::unique_lock<std::mutex> lk(mu);
                if (stream_cur_moe >= n_moe || stop) return false;
                if (slots[next_slot].ready != 0) {
                    if (!wait_if_empty) return false;
                    cv_prod.wait(lk, [&]() {
                        return stop || stream_cur_moe >= n_moe || slots[next_slot].ready == 0;
                    });
                    if (stop || stream_cur_moe >= n_moe) return false;
                }
                const int sidx = next_slot;
                next_slot = (next_slot + 1) % ring_slots;
                const int m = stream_cur_moe;
                const int e0 = stream_cur_exp;
                const int ec = std::min(slab_experts, n_expert - e0);
                stream_cur_exp += ec;
                if (stream_cur_exp >= n_expert) {
                    stream_cur_exp = 0;
                    stream_cur_moe++;
                }
                slots[sidx].ready = 1;
                slots[sidx].moe_idx = m;
                slots[sidx].exp_start = e0;
                slots[sidx].exp_count = ec;
                slots[sidx].error = 0;
                slot_off[sidx] = 0;
                slot_tot[sidx] = size_t(ec) * NP_PAIR_BYTES;
                slot_done[sidx] = 0;
                active_sidx = sidx;
                return true;
            };

            while (true) {
                // Fill queue depth without waiting for the current slab to drain.
                bool did_submit = false;
                while (inflight < io_qd) {
                    if (active_sidx < 0 || slot_off[active_sidx] >= slot_tot[active_sidx]) {
                        if (!acquire_next_slot(inflight == 0)) break;
                    }
                    const int sidx = active_sidx;
                    const size_t rem = slot_tot[sidx] - slot_off[sidx];
                    const size_t len = std::min(io_block, rem);
                    const size_t file_off = NP_NSS_DATA_OFF
                        + (size_t(slots[sidx].moe_idx) * n_expert + size_t(slots[sidx].exp_start)) * NP_PAIR_BYTES
                        + slot_off[sidx];
                    io_uring_sqe * sqe = io_uring_get_sqe(&ring);
                    if (!sqe) break;
                    io_uring_prep_read(sqe, nss_fd, slots[sidx].ptr + slot_off[sidx], len, file_off);
                    sqe->user_data = (uint64_t(uint32_t(sidx)) << 32) | uint64_t(uint32_t(len));
                    slot_off[sidx] += len;
                    inflight++;
                    did_submit = true;
                }
                if (inflight == 0) break;
                if (did_submit) {
                    io_uring_submit_and_wait(&ring, 1);
                } else {
                    io_uring_cqe * tmp_cqe = nullptr;
                    io_uring_wait_cqe(&ring, &tmp_cqe);
                }
                io_uring_cqe * cqe;
                unsigned head;
                int n = 0;
                bool any_ready = false;
                io_uring_for_each_cqe(&ring, head, cqe) {
                    const uint64_t ud = cqe->user_data;
                    const int sidx = int(uint32_t(ud >> 32));
                    const size_t len = size_t(uint32_t(ud));
                    if (cqe->res != (int) len) {
                        LLAMA_LOG_ERROR("nemo-prefill: NSS short read %d vs %zu (slot=%d)\n", cqe->res, len, sidx);
                        std::lock_guard<std::mutex> lk(mu);
                        stop = true;
                    }
                    slot_done[sidx] += len;
                    bytes_done_local += len;
                    inflight--;
                    n++;
                    if (slot_done[sidx] >= slot_tot[sidx]) {
                        std::lock_guard<std::mutex> lk(mu);
                        slots[sidx].ready = 2;
                        any_ready = true;
                    }
                }
                io_uring_cq_advance(&ring, n);
                if (any_ready) cv_cons.notify_all();
            }
            total_bytes += bytes_done_local;
            worker_ms += now_ms() - wt0;
            io_uring_queue_exit(&ring);
        });
    }

    void stop_worker() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_prod.notify_all();
        cv_cons.notify_all();
        worker.join();
    }

    static void cb_begin_layer(void * user, int32_t moe_idx, const uint8_t * active, int32_t chunk_idx) {
        auto * self = static_cast<np_ssd_streamer *>(user);
        const bool new_chunk = (chunk_idx != self->last_chunk_idx);
        if (moe_idx <= 0 && self->use_nss && active && (new_chunk || !self->worker.joinable())) {
            bool all_active = true;
            for (int e = 0; e < self->n_expert; ++e) {
                if (!active[e]) { all_active = false; break; }
            }
            if (all_active) {
                self->last_chunk_idx = chunk_idx;
                self->start_continuous();
            }
        }
    }

    static int cb_get_slab(void * user, int32_t moe_idx, int32_t exp_start, int32_t exp_count, nemo_prefill_slab_req * out) {
        auto * self = static_cast<np_ssd_streamer *>(user);
        if (self->use_nss && self->worker.joinable()) {
            std::unique_lock<std::mutex> lk(self->mu);
            int found = -1;
            self->cv_cons.wait(lk, [&]() {
                for (int i = 0; i < self->ring_slots; ++i) {
                    if (self->slots[i].ready == 2 &&
                        self->slots[i].moe_idx == moe_idx &&
                        self->slots[i].exp_start == exp_start &&
                        self->slots[i].exp_count == exp_count) {
                        found = i;
                        return true;
                    }
                }
                return self->stop;
            });
            if (found < 0) return -1;
            self->slots[found].ready = 3;
            out->moe_idx = moe_idx;
            out->exp_start = exp_start;
            out->exp_count = exp_count;
            out->up_host = self->slots[found].ptr;
            out->down_host = nullptr;
            out->interleaved = 1;
            out->ring_slot = found;
            return 0;
        }
        // Synchronous fallback (short prompt or GGUF)
        const int sidx = self->sync_next_slot;
        self->sync_next_slot = (self->sync_next_slot + 1) % self->ring_slots;
        if (self->use_nss) {
            io_uring ring{};
            if (io_uring_queue_init(16, &ring, 0) < 0) return -1;
            self->read_nss_slab(ring, self->slots[sidx].ptr, moe_idx, exp_start, exp_count);
            io_uring_queue_exit(&ring);
            out->up_host = self->slots[sidx].ptr;
            out->down_host = nullptr;
            out->interleaved = 1;
            out->ring_slot = sidx;
            return 0;
        }
        // GGUF fallback via pread (4K aligned)
        const size_t bytes = size_t(exp_count) * NP_PROJ_BYTES;
        char * up_dst = self->slots[sidx].ptr;
        char * dn_dst = self->slots[sidx].ptr + bytes;
        for (int p = 0; p < 2; ++p) {
            const size_t off = self->gguf_offsets[moe_idx][p] + size_t(exp_start) * NP_PROJ_BYTES;
            const size_t aoff = off & ~(NP_PAGE - 1);
            const size_t lead = off - aoff;
            const size_t alen = (lead + bytes + NP_PAGE - 1) & ~(NP_PAGE - 1);
            void * tmp = nullptr;
            if (posix_memalign(&tmp, NP_PAGE, alen) != 0) return -1;
            size_t got = 0;
            while (got < alen) {
                ssize_t r = pread(self->gguf_fd, (char *)tmp + got, alen - got, aoff + got);
                if (r <= 0) { free(tmp); return -1; }
                got += size_t(r);
            }
            std::memcpy(p == 0 ? up_dst : dn_dst, (char *)tmp + lead, bytes);
            free(tmp);
            self->total_bytes += alen;
        }
        out->up_host = up_dst;
        out->down_host = dn_dst;
        out->interleaved = 0;
        out->ring_slot = sidx;
        return 0;
    }

    static void cb_rel_slab(void * user, int32_t ring_slot) {
        auto * self = static_cast<np_ssd_streamer *>(user);
        if (ring_slot < 0 || ring_slot >= self->ring_slots) return;
        {
            std::lock_guard<std::mutex> lk(self->mu);
            self->slots[ring_slot].ready = 0;
        }
        self->cv_prod.notify_all();
    }
};

} // namespace
#endif

// Public helper called from llama_context
int llama_nemo_prefill_exec(
        ggml_backend_cuda_nemo_prefill_fn cuda_fn,
        void * cuda_backend,
        nemo_prefill_desc & desc,
        int ext_nss_fd,
        const char * nss_path,
        int ext_gguf_fd,
        const std::vector<std::array<size_t, 2>> & gguf_offsets) {
#if defined(__linux__)
    np_ssd_streamer streamer;
    int req_ring = (desc.seed_out != nullptr) ? 12 : 16;
    if (const char * re = std::getenv("BEL_NEMO_PF_RING"); re && std::atoi(re) > 0) {
        req_ring = std::atoi(re);
    }
    if (!streamer.init(ext_nss_fd, nss_path, ext_gguf_fd, gguf_offsets, desc.n_moe, desc.n_expert, desc.slab_experts,
                       desc.borrow_host, desc.borrow_host_bytes, req_ring)) {
        return -1;
    }
    // If ring borrowed the head of desc.borrow_host, expose remaining tail for host stream staging.
    const size_t ring_used = streamer.borrowed_ring ? (streamer.slots[0].alloc_bytes * size_t(streamer.ring_slots)) : 0;
    void * orig_bh = desc.borrow_host;
    size_t orig_bh_b = desc.borrow_host_bytes;
    desc.seed_protected_end = (ring_used > 0 && orig_bh) ? (reinterpret_cast<uintptr_t>(orig_bh) + ring_used) : 0;
    if (ring_used > 0 && desc.borrow_host_bytes > ring_used) {
        desc.borrow_host = static_cast<char *>(desc.borrow_host) + ring_used;
        desc.borrow_host_bytes -= ring_used;
    } else if (ring_used > 0) {
        desc.borrow_host = nullptr;
        desc.borrow_host_bytes = 0;
    }
    desc.slab_user   = &streamer;
    desc.begin_layer = &np_ssd_streamer::cb_begin_layer;
    desc.get_slab    = &np_ssd_streamer::cb_get_slab;
    desc.rel_slab    = &np_ssd_streamer::cb_rel_slab;
    const int rc = cuda_fn(cuda_backend, &desc);
    desc.borrow_host = orig_bh;
    desc.borrow_host_bytes = orig_bh_b;
    streamer.stop_worker();
    if (desc.stats) desc.stats->ssd_bytes_read = streamer.total_bytes;
    if (streamer.worker_ms > 0.0) {
        fprintf(stderr, "nemo-prefill-io: ssd=%.2f GB worker=%.1f ms (%.2f GB/s) qd=%d mb=%zu\n",
            streamer.total_bytes / 1e9, streamer.worker_ms,
            (streamer.total_bytes / 1e9) / (streamer.worker_ms * 1e-3),
            streamer.io_qd, streamer.io_block / (1024 * 1024));
        fflush(stderr);
    }
    return rc;
#else
    (void) cuda_fn; (void) cuda_backend; (void) desc; (void) ext_nss_fd; (void) nss_path; (void) ext_gguf_fd; (void) gguf_offsets;
    return -1;
#endif
}
