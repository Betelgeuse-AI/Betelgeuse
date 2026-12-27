#include "llama-basinkv.h"
#include "llama-impl.h"

#if defined(__linux__)
#include <fcntl.h>
#include <liburing.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

#if defined(GGML_USE_CUDA)
#include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace {

static double bkv_now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static bool bkv_write_all(int fd, const void * buf, size_t len, uint64_t off) {
    const uint8_t * p = static_cast<const uint8_t *>(buf);
    size_t done = 0;
    while (done < len) {
        ssize_t w = pwrite(fd, p + done, len - done, off_t(off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += size_t(w);
    }
    return true;
}

static bool bkv_read_all(int fd, void * buf, size_t len, uint64_t off) {
    uint8_t * p = static_cast<uint8_t *>(buf);
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, p + done, len - done, off_t(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += size_t(r);
    }
    return true;
}

} // namespace

llama_basinkv::~llama_basinkv() {
    if (h_stage_k) {
#if defined(GGML_USE_CUDA)
        if (stage_pinned) {
            cudaFreeHost(h_stage_k);
        } else
#endif
        {
            free(h_stage_k);
        }
        h_stage_k = nullptr;
        h_stage_v = nullptr;
    }
#if defined(__linux__)
    if (ring) {
        io_uring_queue_exit(ring);
        delete ring;
        ring = nullptr;
    }
    if (ssd_fd >= 0) {
        close(ssd_fd);
        ssd_fd = -1;
    }
#endif
    if (bulk_io_buf) {
        free(bulk_io_buf);
        bulk_io_buf = nullptr;
        bulk_io_bytes = 0;
    }
    if (pool_base) {
#if defined(GGML_USE_CUDA)
        if (zc_enabled) {
            cudaHostUnregister(pool_base);
            zc_enabled = false;
            pool_dev_base = nullptr;
        }
#endif
        free(pool_base);
        pool_base = nullptr;
    }
}

bool llama_basinkv::init(const std::vector<int32_t> & mqa_layers,
                         int32_t n_ctx_in,
                         int32_t top_k_in,
                         size_t  ram_mib,
                         const char * ssd_path,
                         io_busy_cb_t io_cb_in,
                         void * io_cb_user_in) {
    std::lock_guard<std::mutex> lk(mu);
    if (mqa_layers.empty() || n_ctx_in <= 0 || top_k_in <= 0) {
        return false;
    }
    n_mqa = int32_t(mqa_layers.size());
    ctx_cap = n_ctx_in;
    n_pages = (n_ctx_in + PAGE_TOKENS - 1) / PAGE_TOKENS;
    n_sub_parts = n_pages * SUBPAGES_PER_PART;
    topk_cap = top_k_in;
    io_cb = io_cb_in;
    io_cb_user = io_cb_user_in;

    int32_t max_il = 0;
    for (int32_t il : mqa_layers) max_il = std::max(max_il, il);
    il_to_mi.assign(size_t(max_il) + 1, -1);
    for (int32_t mi = 0; mi < n_mqa; ++mi) {
        il_to_mi[size_t(mqa_layers[mi])] = mi;
    }

    const int64_t total_pages = int64_t(n_mqa) * int64_t(n_pages);
    const size_t total_bytes = size_t(total_pages) * PAGE_BYTES;

    // Determine whether SSD backing is required.
    const size_t ram_req_bytes = (ram_mib > 0) ? (ram_mib * 1024ULL * 1024ULL) : total_bytes;
    int64_t want_slots = int64_t(ram_req_bytes / PAGE_BYTES);
    const char * sp_env = std::getenv("BEL_NEMO_BASINKV_SUBPAGE");
    const bool want_subpage = (!sp_env || std::atoi(sp_env) != 0);

    if (want_slots >= total_pages) {
        want_slots = total_pages;
        use_ssd = false;
        subpage_mode = false;
    } else {
        use_ssd = (ssd_path && *ssd_path);
        if (!use_ssd) {
            LLAMA_LOG_ERROR("basinkv: context requires %.1f MiB > ram budget %.1f MiB and no SSD path given\n",
                total_bytes / 1048576.0, ram_req_bytes / 1048576.0);
            return false;
        }
        subpage_mode = want_subpage;
    }

    if (subpage_mode) {
        const int64_t total_subs = int64_t(n_mqa) * int64_t(n_sub_parts) * 2;
        int64_t want_sub = int64_t(ram_req_bytes / SUBPAGE_BYTES);
        // Worst case single gather pins 2 * topk_cap distinct 4 KiB sub-pages (16 MiB at topk=2048).
        const int64_t min_sub = std::min<int64_t>(total_subs, int64_t(topk_cap) * 2 + int64_t(n_mqa) * 4);
        if (want_sub < min_sub) want_sub = min_sub;
        if (want_sub >= total_subs) {
            want_sub = total_subs;
        }
        ram_sub_slots = int32_t(want_sub);
        ram_slots = 0;
        pool_bytes = size_t(ram_sub_slots) * SUBPAGE_BYTES;
        if (const char * qe = std::getenv("BEL_NEMO_BASINKV_QD"); qe && std::atoi(qe) > 0) {
            subpage_qd = std::min(64, std::max(1, std::atoi(qe)));
        }
        if (const char * ce = std::getenv("BEL_NEMO_BASINKV_COALESCE"); ce && std::atoi(ce) > 0) {
            subpage_coalesce_iov = std::min(32, std::max(1, std::atoi(ce)));
        }
    } else {
        // Always keep at least enough slots to hold one decode gather (top_k rows worst case) + active tail pages.
        const int64_t min_slots = std::min<int64_t>(total_pages, int64_t(topk_cap) + int64_t(n_mqa) * 2);
        if (want_slots < min_slots) want_slots = min_slots;
        if (want_slots > total_pages) want_slots = total_pages;
        ram_slots = int32_t(want_slots);
        ram_sub_slots = 0;
        pool_bytes = size_t(ram_slots) * PAGE_BYTES;
    }

    void * mem = nullptr;
    if (posix_memalign(&mem, 4096, pool_bytes) != 0 || !mem) {
        LLAMA_LOG_ERROR("basinkv: posix_memalign(%.1f MiB) failed\n", pool_bytes / 1048576.0);
        return false;
    }
    pool_base = static_cast<uint8_t *>(mem);
    if (subpage_mode) {
        const size_t total_subs = size_t(n_mqa) * size_t(n_sub_parts) * 2;
        sub_dir.assign(total_subs, -1);
        sub_slots.assign(size_t(ram_sub_slots), sub_slot_meta{});
        sub_written.assign(total_subs, 0);
        bulk_io_bytes = PART_PAGE_BYTES; // 128 KiB aligned O_DIRECT bulk write buffer
        void * bbuf = nullptr;
        if (posix_memalign(&bbuf, 4096, bulk_io_bytes) != 0 || !bbuf) {
            LLAMA_LOG_ERROR("basinkv: bulk_io_buf alloc failed\n");
            return false;
        }
        bulk_io_buf = static_cast<uint8_t *>(bbuf);
    } else {
        dir.assign(size_t(total_pages), -1);
        slots.assign(size_t(ram_slots), slot_meta{});
        page_written.assign(size_t(total_pages), 0);
    }
    clock_hand = 0;

    // In RAM-only mode, pre-assign deterministic static slots so each layer is contiguous in VA.
    // Register with CUDA mapped zero-copy so decode kernels read pages directly over PCIe Gen4.
    if (!use_ssd) {
        for (int32_t mi = 0; mi < n_mqa; ++mi) {
            for (int32_t pi = 0; pi < n_pages; ++pi) {
                const int32_t idx = mi * n_pages + pi;
                dir[size_t(idx)] = idx;
                slots[size_t(idx)].mi = mi;
                slots[size_t(idx)].pi = pi;
                slots[size_t(idx)].ref = 1;
            }
        }
#if defined(GGML_USE_CUDA)
        const char * zc_env = std::getenv("BEL_NEMO_BASINKV_ZC");
        const bool want_zc = (!zc_env || std::atoi(zc_env) != 0);
        if (want_zc) {
            if (cudaHostRegister(pool_base, pool_bytes, cudaHostRegisterMapped) == cudaSuccess) {
                void * dev_p = nullptr;
                if (cudaHostGetDevicePointer(&dev_p, pool_base, 0) == cudaSuccess && dev_p) {
                    pool_dev_base = dev_p;
                    zc_enabled = true;
                } else {
                    cudaGetLastError();
                    cudaHostUnregister(pool_base);
                }
            } else {
                cudaGetLastError();
                LLAMA_LOG_WARN("basinkv: cudaHostRegisterMapped(%.1f MiB) failed; using CPU gather\n",
                    pool_bytes / 1048576.0);
            }
        }
#endif
    }

    // Pinned host staging buffer for lossless F16 K+V gather -> H2D DMA.
    const size_t stage_bytes = size_t(topk_cap) * ROW_BYTES * 2;
#if defined(GGML_USE_CUDA)
    void * stg = nullptr;
    if (cudaHostAlloc(&stg, stage_bytes, cudaHostAllocDefault) == cudaSuccess) {
        h_stage_k = static_cast<uint16_t *>(stg);
        h_stage_v = h_stage_k + size_t(topk_cap) * HEAD_DIM;
        stage_pinned = true;
    } else {
        cudaGetLastError();
    }
#endif
    if (!h_stage_k) {
        void * stg_fb = nullptr;
        if (posix_memalign(&stg_fb, 4096, stage_bytes) != 0 || !stg_fb) {
            LLAMA_LOG_ERROR("basinkv: stage alloc failed\n");
            return false;
        }
        h_stage_k = static_cast<uint16_t *>(stg_fb);
        h_stage_v = h_stage_k + size_t(topk_cap) * HEAD_DIM;
    }

#if defined(__linux__)
    if (use_ssd) {
        backing_path = ssd_path;
        ssd_fd = open(ssd_path, O_RDWR | O_CREAT | O_DIRECT, 0644);
        if (ssd_fd >= 0) {
            direct_io = true;
        } else {
            ssd_fd = open(ssd_path, O_RDWR | O_CREAT, 0644);
            direct_io = false;
        }
        if (ssd_fd < 0) {
            LLAMA_LOG_ERROR("basinkv: failed to open backing file '%s' (errno=%d)\n", ssd_path, errno);
            return false;
        }
        // Pre-allocate exact sparse/contiguous backing size.
        if (fallocate(ssd_fd, 0, 0, off_t(total_bytes)) != 0) {
            if (ftruncate(ssd_fd, off_t(total_bytes)) != 0) {
                LLAMA_LOG_ERROR("basinkv: failed to size backing file to %.2f GiB (errno=%d)\n",
                    total_bytes / (1024.0 * 1024.0 * 1024.0), errno);
                return false;
            }
        }
        ring = new io_uring{};
        if (io_uring_queue_init(128, ring, 0) < 0) {
            LLAMA_LOG_WARN("basinkv: io_uring init failed, falling back to pread/pwrite\n");
            delete ring;
            ring = nullptr;
        }
    }
#endif

    LLAMA_LOG_INFO("basinkv: init lossless F16 pages=%d/layer (%d tok/page, 256 KiB K+V), mode=%s, layers=%d, ctx=%d, total=%.2f GiB, ram=%.1f MiB (%d %s), zc=%d, ssd=%s (direct=%d, uring=%d, qd=%d, iov=%d)\n",
        n_pages, PAGE_TOKENS, subpage_mode ? "sub4k" : "page256k", n_mqa, ctx_cap,
        total_bytes / (1024.0 * 1024.0 * 1024.0),
        pool_bytes / 1048576.0,
        subpage_mode ? ram_sub_slots : ram_slots,
        subpage_mode ? "sub4k-slots" : "pg256k-slots",
        (int) zc_enabled,
        use_ssd ? backing_path.c_str() : "none",
        (int) direct_io, (int) (ring != nullptr),
        subpage_mode ? subpage_qd : 16,
        subpage_mode ? subpage_coalesce_iov : 1);
    return true;
}

bool llama_basinkv::is_layer_managed(int32_t il) const {
    return il >= 0 && size_t(il) < il_to_mi.size() && il_to_mi[size_t(il)] >= 0;
}

int32_t llama_basinkv::layer_index(int32_t il) const {
    if (!is_layer_managed(il)) return -1;
    return il_to_mi[size_t(il)];
}

void llama_basinkv::reset() {
    std::lock_guard<std::mutex> lk(mu);
    if (subpage_mode) {
        std::fill(sub_written.begin(), sub_written.end(), 0);
        std::fill(sub_dir.begin(), sub_dir.end(), -1);
        for (auto & s : sub_slots) s = sub_slot_meta{};
    } else {
        std::fill(page_written.begin(), page_written.end(), 0);
        if (!use_ssd) {
            for (int32_t mi = 0; mi < n_mqa; ++mi) {
                for (int32_t pi = 0; pi < n_pages; ++pi) {
                    const int32_t idx = mi * n_pages + pi;
                    dir[size_t(idx)] = idx;
                    slots[size_t(idx)] = slot_meta{ mi, pi, false, false, 1 };
                }
            }
        } else {
            std::fill(dir.begin(), dir.end(), -1);
            for (auto & s : slots) s = slot_meta{};
        }
    }
    clock_hand = 0;
    st = stats{};
}

uint64_t llama_basinkv::prepare_zc_layer(int32_t il, int32_t pos, int32_t n_kv) {
    if (!zc_enabled || !pool_dev_base) return 0;
    const int32_t mi = layer_index(il);
    if (mi < 0 || pos < 0 || pos >= ctx_cap) return 0;
    const int32_t pi = pos / PAGE_TOKENS;
    const size_t key = size_t(mi) * size_t(n_pages) + size_t(pi);
    page_written[key] = 1;
    const int32_t n_vis = std::min(n_kv, topk_cap);
    st.rows_appended++;
    st.rows_gathered += uint64_t(n_vis);
    st.ram_hits += uint64_t(n_vis);
    return reinterpret_cast<uint64_t>(static_cast<uint8_t *>(pool_dev_base) + size_t(mi) * size_t(n_pages) * PAGE_BYTES);
}

bool llama_basinkv::flush_slot(int32_t slot) {
    slot_meta & s = slots[size_t(slot)];
    if (!s.dirty || s.mi < 0 || s.pi < 0 || !use_ssd || ssd_fd < 0) {
        s.dirty = false;
        return true;
    }
    const double t0 = bkv_now_ms();
    if (io_cb) io_cb(io_cb_user, true);
    const bool ok = bkv_write_all(ssd_fd, slot_ptr(slot), PAGE_BYTES, page_file_off(s.mi, s.pi));
    if (io_cb) io_cb(io_cb_user, false);
    if (!ok) {
        LLAMA_LOG_ERROR("basinkv: flush_slot failed (mi=%d pi=%d errno=%d)\n", s.mi, s.pi, errno);
        return false;
    }
    s.dirty = false;
    st.ssd_write_bytes += PAGE_BYTES;
    st.ssd_write_pages++;
    st.flush_ms += bkv_now_ms() - t0;
    return true;
}

bool llama_basinkv::load_slot_sync(int32_t slot, int32_t mi, int32_t pi) {
    if (!use_ssd || ssd_fd < 0) return false;
    if (io_cb) io_cb(io_cb_user, true);
    const bool ok = bkv_read_all(ssd_fd, slot_ptr(slot), PAGE_BYTES, page_file_off(mi, pi));
    if (io_cb) io_cb(io_cb_user, false);
    if (!ok) {
        LLAMA_LOG_ERROR("basinkv: load_slot failed (mi=%d pi=%d errno=%d)\n", mi, pi, errno);
        return false;
    }
    st.ssd_read_bytes += PAGE_BYTES;
    st.ssd_read_pages++;
    return true;
}

bool llama_basinkv::load_slots_batch(const std::vector<int32_t> & sl_vec,
                                     const std::vector<int32_t> & mi_vec,
                                     const std::vector<int32_t> & pi_vec) {
    const size_t n = sl_vec.size();
    if (n == 0) return true;
#if defined(__linux__)
    if (!ring || n == 1) {
        for (size_t i = 0; i < n; ++i) {
            if (!load_slot_sync(sl_vec[i], mi_vec[i], pi_vec[i])) return false;
        }
        return true;
    }
    if (io_cb) io_cb(io_cb_user, true);
    size_t issued = 0, done = 0;
    int inflight = 0;
    const int qd = 16;
    bool ok = true;
    while (done < n) {
        while (inflight < qd && issued < n) {
            io_uring_sqe * sqe = io_uring_get_sqe(ring);
            if (!sqe) break;
            io_uring_prep_read(sqe, ssd_fd, slot_ptr(sl_vec[issued]), PAGE_BYTES,
                               off_t(page_file_off(mi_vec[issued], pi_vec[issued])));
            sqe->user_data = issued;
            issued++;
            inflight++;
        }
        io_uring_submit_and_wait(ring, 1);
        io_uring_cqe * cqe;
        unsigned head;
        int cnt = 0;
        io_uring_for_each_cqe(ring, head, cqe) {
            if (cqe->res != int(PAGE_BYTES)) {
                LLAMA_LOG_ERROR("basinkv: uring short read %d vs %zu\n", cqe->res, PAGE_BYTES);
                ok = false;
            }
            done++;
            inflight--;
            cnt++;
        }
        io_uring_cq_advance(ring, cnt);
    }
    if (io_cb) io_cb(io_cb_user, false);
    st.ssd_read_bytes += uint64_t(n) * PAGE_BYTES;
    st.ssd_read_pages += uint64_t(n);
    return ok;
#else
    for (size_t i = 0; i < n; ++i) {
        if (!load_slot_sync(sl_vec[i], mi_vec[i], pi_vec[i])) return false;
    }
    return true;
#endif
}

int32_t llama_basinkv::alloc_slot(int32_t mi, int32_t pi) {
    // Fast clock sweep: prefer unpinned clean pages; flush dirty if necessary.
    const int32_t n = ram_slots;
    for (int32_t pass = 0; pass < 3; ++pass) {
        for (int32_t step = 0; step < n; ++step) {
            const int32_t idx = clock_hand;
            clock_hand = (clock_hand + 1) % n;
            slot_meta & s = slots[size_t(idx)];
            if (s.pinned) continue;
            if (s.mi < 0) {
                s.mi = mi;
                s.pi = pi;
                s.dirty = false;
                s.ref = 1;
                dir[size_t(mi) * n_pages + size_t(pi)] = idx;
                return idx;
            }
            if (s.ref && pass == 0) {
                s.ref = 0;
                continue;
            }
            if (s.dirty && pass < 2) {
                continue;
            }
            if (s.dirty && !flush_slot(idx)) {
                return -1;
            }
            dir[size_t(s.mi) * n_pages + size_t(s.pi)] = -1;
            st.evictions++;
            s.mi = mi;
            s.pi = pi;
            s.dirty = false;
            s.ref = 1;
            dir[size_t(mi) * n_pages + size_t(pi)] = idx;
            return idx;
        }
    }
    return -1;
}

int32_t llama_basinkv::acquire_page(int32_t mi, int32_t pi, bool load_from_ssd) {
    const size_t key = size_t(mi) * n_pages + size_t(pi);
    int32_t slot = dir[key];
    if (slot >= 0) {
        slots[size_t(slot)].ref = 1;
        st.ram_hits++;
        return slot;
    }
    st.ram_misses++;
    slot = alloc_slot(mi, pi);
    if (slot < 0) return -1;
    if (load_from_ssd && use_ssd && page_written[key]) {
        if (!load_slot_sync(slot, mi, pi)) return -1;
    } else if (!page_written[key]) {
        std::memset(slot_ptr(slot), 0, PAGE_BYTES);
    }
    return slot;
}

bool llama_basinkv::flush_sub_slot(int32_t slot) {
    sub_slot_meta & s = sub_slots[size_t(slot)];
    if (!s.dirty() || s.key == UINT32_MAX || !use_ssd || ssd_fd < 0) {
        s.set_dirty(false);
        return true;
    }
    const double t0 = bkv_now_ms();
    if (io_cb) io_cb(io_cb_user, true);
    const bool ok = bkv_write_all(ssd_fd, sub_slot_ptr(slot), SUBPAGE_BYTES, sub_file_off(s.key));
    if (io_cb) io_cb(io_cb_user, false);
    if (!ok) {
        LLAMA_LOG_ERROR("basinkv: flush_sub_slot failed (key=%u errno=%d)\n", s.key, errno);
        return false;
    }
    s.set_dirty(false);
    st.ssd_write_bytes += SUBPAGE_BYTES;
    st.ssd_write_pages++;
    st.flush_ms += bkv_now_ms() - t0;
    return true;
}

bool llama_basinkv::load_sub_slot_sync(int32_t slot, uint32_t key) {
    if (!use_ssd || ssd_fd < 0) return false;
    const double t0 = bkv_now_ms();
    if (io_cb) io_cb(io_cb_user, true);
    const bool ok = bkv_read_all(ssd_fd, sub_slot_ptr(slot), SUBPAGE_BYTES, sub_file_off(key));
    if (io_cb) io_cb(io_cb_user, false);
    st.io_wait_ms += bkv_now_ms() - t0;
    if (!ok) {
        LLAMA_LOG_ERROR("basinkv: load_sub_slot failed (key=%u errno=%d)\n", key, errno);
        return false;
    }
    st.ssd_read_bytes += SUBPAGE_BYTES;
    st.ssd_read_pages++;
    st.io_read_ops++;
    return true;
}

bool llama_basinkv::load_sub_slots_batch(std::vector<sub_miss_req> & reqs) {
    const size_t n = reqs.size();
    if (n == 0) return true;
    // Sort by physical file offset so adjacent missing 4 KiB sub-pages coalesce into zero-waste readv SQEs.
    std::sort(reqs.begin(), reqs.end(), [](const sub_miss_req & a, const sub_miss_req & b) {
        return a.off < b.off;
    });
#if defined(__linux__)
    if (!ring || n == 1) {
        for (size_t i = 0; i < n; ++i) {
            if (!load_sub_slot_sync(reqs[i].slot, reqs[i].key)) return false;
        }
        return true;
    }
    static constexpr int MAX_QD  = 64;
    static constexpr int MAX_IOV = 32;
    struct sqe_run {
        struct iovec iovs[MAX_IOV];
        int          iovcnt = 0;
        uint64_t     off = 0;
        size_t       bytes = 0;
        bool         in_use = false;
    };
    const int qd = std::min(MAX_QD, std::max(1, subpage_qd));
    const int max_iov = std::min(MAX_IOV, std::max(1, subpage_coalesce_iov));
    // Build coalesced contiguous runs (exact missing sub-pages only; zero gap fill).
    struct run_desc {
        size_t beg;
        int    cnt;
    };
    std::vector<run_desc> runs;
    runs.reserve(n);
    for (size_t i = 0; i < n; ) {
        int cnt = 1;
        while (i + size_t(cnt) < n && cnt < max_iov &&
               reqs[i + size_t(cnt)].off == reqs[i + size_t(cnt) - 1].off + SUBPAGE_BYTES) {
            cnt++;
        }
        runs.push_back({ i, cnt });
        i += size_t(cnt);
    }

    sqe_run ctxs[MAX_QD];
    int free_ctx[MAX_QD];
    for (int i = 0; i < qd; ++i) free_ctx[i] = i;
    int free_top = qd;

    const double t0 = bkv_now_ms();
    if (io_cb) io_cb(io_cb_user, true);

    size_t issued = 0, done = 0;
    int inflight = 0;
    uint64_t coalesced = 0;
    bool ok = true;
    const size_t n_runs = runs.size();
    while (done < n_runs) {
        while (inflight < qd && issued < n_runs && free_top > 0) {
            io_uring_sqe * sqe = io_uring_get_sqe(ring);
            if (!sqe) break;
            const int ci = free_ctx[--free_top];
            sqe_run & rc = ctxs[ci];
            const run_desc & rd = runs[issued];
            rc.iovcnt = rd.cnt;
            rc.off = reqs[rd.beg].off;
            rc.bytes = size_t(rd.cnt) * SUBPAGE_BYTES;
            rc.in_use = true;
            for (int k = 0; k < rd.cnt; ++k) {
                rc.iovs[k].iov_base = sub_slot_ptr(reqs[rd.beg + size_t(k)].slot);
                rc.iovs[k].iov_len  = SUBPAGE_BYTES;
            }
            if (rd.cnt == 1) {
                io_uring_prep_read(sqe, ssd_fd, rc.iovs[0].iov_base, SUBPAGE_BYTES, off_t(rc.off));
            } else {
                io_uring_prep_readv(sqe, ssd_fd, rc.iovs, rd.cnt, off_t(rc.off));
                coalesced++;
            }
            sqe->user_data = uint64_t(ci);
            issued++;
            inflight++;
        }
        io_uring_submit_and_wait(ring, 1);
        io_uring_cqe * cqe;
        unsigned head;
        int cnt = 0;
        io_uring_for_each_cqe(ring, head, cqe) {
            const int ci = int(cqe->user_data);
            const size_t expect = ctxs[ci].bytes;
            if (cqe->res != int(expect)) {
                LLAMA_LOG_ERROR("basinkv: sub4k uring short read %d vs %zu (off=%llu cnt=%d)\n",
                    cqe->res, expect, (unsigned long long) ctxs[ci].off, ctxs[ci].iovcnt);
                ok = false;
            }
            ctxs[ci].in_use = false;
            free_ctx[free_top++] = ci;
            done++;
            inflight--;
            cnt++;
        }
        io_uring_cq_advance(ring, cnt);
    }

    if (io_cb) io_cb(io_cb_user, false);
    st.io_wait_ms += bkv_now_ms() - t0;
    st.ssd_read_bytes += uint64_t(n) * SUBPAGE_BYTES;
    st.ssd_read_pages += uint64_t(n);
    st.io_read_ops += uint64_t(n_runs);
    st.io_coalesced_runs += coalesced;
    return ok;
#else
    for (size_t i = 0; i < n; ++i) {
        if (!load_sub_slot_sync(reqs[i].slot, reqs[i].key)) return false;
    }
    return true;
#endif
}

int32_t llama_basinkv::alloc_sub_slot(uint32_t key) {
    const int32_t n = ram_sub_slots;
    for (int32_t pass = 0; pass < 3; ++pass) {
        for (int32_t step = 0; step < n; ++step) {
            const int32_t idx = clock_hand;
            clock_hand = (clock_hand + 1) % n;
            sub_slot_meta & s = sub_slots[size_t(idx)];
            if (s.pinned()) continue;
            if (s.key == UINT32_MAX) {
                s.key = key;
                s.flags = 4u; // ref=1, dirty=0, pinned=0
                sub_dir[size_t(key)] = idx;
                return idx;
            }
            if (s.ref() && pass == 0) {
                s.set_ref(false);
                continue;
            }
            if (s.dirty() && pass < 2) {
                continue;
            }
            if (s.dirty() && !flush_sub_slot(idx)) {
                return -1;
            }
            sub_dir[size_t(s.key)] = -1;
            st.evictions++;
            s.key = key;
            s.flags = 4u;
            sub_dir[size_t(key)] = idx;
            return idx;
        }
    }
    return -1;
}

int32_t llama_basinkv::acquire_subpage(uint32_t key, bool load_from_ssd) {
    int32_t slot = sub_dir[size_t(key)];
    if (slot >= 0) {
        sub_slots[size_t(slot)].set_ref(true);
        st.ram_hits++;
        return slot;
    }
    st.ram_misses++;
    slot = alloc_sub_slot(key);
    if (slot < 0) return -1;
    if (load_from_ssd && use_ssd && sub_written[size_t(key)]) {
        if (!load_sub_slot_sync(slot, key)) return -1;
    } else if (!sub_written[size_t(key)]) {
        std::memset(sub_slot_ptr(slot), 0, SUBPAGE_BYTES);
    }
    return slot;
}

void llama_basinkv::flush_all() {
    std::lock_guard<std::mutex> lk(mu);
    if (!use_ssd) return;
    if (subpage_mode) {
        for (int32_t i = 0; i < ram_sub_slots; ++i) {
            if (sub_slots[size_t(i)].dirty()) {
                flush_sub_slot(i);
            }
        }
        return;
    }
    for (int32_t i = 0; i < ram_slots; ++i) {
        if (slots[size_t(i)].dirty) {
            flush_slot(i);
        }
    }
}

bool llama_basinkv::write_layer_kv_bulk(int32_t il, int32_t p0, int32_t n_tokens,
                                        const uint16_t * k_f16, const uint16_t * v_f16) {
    std::lock_guard<std::mutex> lk(mu);
    const int32_t mi = layer_index(il);
    if (mi < 0 || p0 < 0 || n_tokens <= 0 || p0 + n_tokens > ctx_cap) return false;
    if (subpage_mode) {
        int32_t done = 0;
        while (done < n_tokens) {
            const int32_t pos = p0 + done;
            const int32_t pi = pos / PAGE_TOKENS;
            const int32_t off_in_page = pos % PAGE_TOKENS;
            const int32_t cnt = std::min(PAGE_TOKENS - off_in_page, n_tokens - done);
            // Aligned full sub-page spans stream straight to SSD via bulk_io_buf (no RAM cache thrash!).
            if ((off_in_page % SUBPAGE_ROWS) == 0 && cnt >= SUBPAGE_ROWS) {
                const int32_t sp_cnt = cnt / SUBPAGE_ROWS;
                const int32_t tok_cnt = sp_cnt * SUBPAGE_ROWS;
                const int32_t sp0 = off_in_page / SUBPAGE_ROWS;
                const size_t  bytes = size_t(tok_cnt) * ROW_BYTES;
                const uint64_t k_off = page_file_off(mi, pi) + size_t(sp0) * SUBPAGE_BYTES;
                const uint64_t v_off = k_off + PART_PAGE_BYTES;
                std::memcpy(bulk_io_buf, k_f16 + size_t(done) * HEAD_DIM, bytes);
                const double tw0 = bkv_now_ms();
                if (io_cb) io_cb(io_cb_user, true);
                const bool ok_k = bkv_write_all(ssd_fd, bulk_io_buf, bytes, k_off);
                std::memcpy(bulk_io_buf, v_f16 + size_t(done) * HEAD_DIM, bytes);
                const bool ok_v = ok_k && bkv_write_all(ssd_fd, bulk_io_buf, bytes, v_off);
                if (io_cb) io_cb(io_cb_user, false);
                st.flush_ms += bkv_now_ms() - tw0;
                if (!ok_v) {
                    LLAMA_LOG_ERROR("basinkv: sub4k bulk write failed (mi=%d pi=%d errno=%d)\n", mi, pi, errno);
                    return false;
                }
                st.ssd_write_bytes += bytes * 2;
                st.ssd_write_pages += uint64_t(sp_cnt) * 2;
                // Keep any already-cached overlapping sub-pages coherent with disk.
                for (int32_t s = 0; s < sp_cnt; ++s) {
                    const int32_t row_sp = pi * SUBPAGES_PER_PART + sp0 + s;
                    const uint32_t kk = make_sub_key(mi, row_sp, 0);
                    const uint32_t vk = make_sub_key(mi, row_sp, 1);
                    sub_written[size_t(kk)] = 1;
                    sub_written[size_t(vk)] = 1;
                    const int32_t ks = sub_dir[size_t(kk)];
                    if (ks >= 0) {
                        std::memcpy(sub_slot_ptr(ks), k_f16 + size_t(done + s * SUBPAGE_ROWS) * HEAD_DIM, SUBPAGE_BYTES);
                        sub_slots[size_t(ks)].set_dirty(false);
                    }
                    const int32_t vs = sub_dir[size_t(vk)];
                    if (vs >= 0) {
                        std::memcpy(sub_slot_ptr(vs), v_f16 + size_t(done + s * SUBPAGE_ROWS) * HEAD_DIM, SUBPAGE_BYTES);
                        sub_slots[size_t(vs)].set_dirty(false);
                    }
                }
                st.rows_appended += uint64_t(tok_cnt);
                done += tok_cnt;
            } else {
                const int32_t row_sp = pos / SUBPAGE_ROWS;
                const int32_t off_in_sp = pos % SUBPAGE_ROWS;
                const int32_t take = std::min(SUBPAGE_ROWS - off_in_sp, cnt);
                const bool full_sp = (off_in_sp == 0 && take == SUBPAGE_ROWS);
                const uint32_t kk = make_sub_key(mi, row_sp, 0);
                const uint32_t vk = make_sub_key(mi, row_sp, 1);
                const int32_t ks = acquire_subpage(kk, !full_sp);
                const int32_t vs = acquire_subpage(vk, !full_sp);
                if (ks < 0 || vs < 0) return false;
                std::memcpy(sub_slot_ptr(ks) + size_t(off_in_sp) * ROW_BYTES,
                            k_f16 + size_t(done) * HEAD_DIM, size_t(take) * ROW_BYTES);
                std::memcpy(sub_slot_ptr(vs) + size_t(off_in_sp) * ROW_BYTES,
                            v_f16 + size_t(done) * HEAD_DIM, size_t(take) * ROW_BYTES);
                sub_slots[size_t(ks)].set_dirty(true);
                sub_slots[size_t(vs)].set_dirty(true);
                sub_written[size_t(kk)] = 1;
                sub_written[size_t(vk)] = 1;
                st.rows_appended += uint64_t(take);
                done += take;
            }
        }
        return true;
    }
    int32_t done = 0;
    while (done < n_tokens) {
        const int32_t pos = p0 + done;
        const int32_t pi = pos / PAGE_TOKENS;
        const int32_t off_in_page = pos % PAGE_TOKENS;
        const int32_t cnt = std::min(PAGE_TOKENS - off_in_page, n_tokens - done);
        const size_t key = size_t(mi) * n_pages + size_t(pi);
        const bool full_page = (off_in_page == 0 && cnt == PAGE_TOKENS);
        // When SSD-backed and writing a full page, stream directly to SSD if cache is full to avoid thrashing hot pages.
        if (use_ssd && full_page && dir[key] < 0) {
            // Stage K+V into one temporary slot or directly flush via a scratch slot
            int32_t slot = alloc_slot(mi, pi);
            if (slot < 0) return false;
            uint8_t * base = slot_ptr(slot);
            std::memcpy(base, k_f16 + size_t(done) * HEAD_DIM, size_t(cnt) * ROW_BYTES);
            std::memcpy(base + PART_PAGE_BYTES, v_f16 + size_t(done) * HEAD_DIM, size_t(cnt) * ROW_BYTES);
            slots[size_t(slot)].dirty = true;
            page_written[key] = 1;
            // Flush immediately so page is clean & evictable with zero decode stall.
            if (!flush_slot(slot)) return false;
        } else {
            int32_t slot = acquire_page(mi, pi, !full_page);
            if (slot < 0) return false;
            uint8_t * base = slot_ptr(slot);
            std::memcpy(base + size_t(off_in_page) * ROW_BYTES,
                        k_f16 + size_t(done) * HEAD_DIM, size_t(cnt) * ROW_BYTES);
            std::memcpy(base + PART_PAGE_BYTES + size_t(off_in_page) * ROW_BYTES,
                        v_f16 + size_t(done) * HEAD_DIM, size_t(cnt) * ROW_BYTES);
            slots[size_t(slot)].dirty = true;
            page_written[key] = 1;
        }
        st.rows_appended += uint64_t(cnt);
        done += cnt;
    }
    return true;
}

bool llama_basinkv::read_layer_kv_bulk(int32_t il, int32_t p0, int32_t n_tokens,
                                       uint16_t * k_f16, uint16_t * v_f16) {
    std::lock_guard<std::mutex> lk(mu);
    const int32_t mi = layer_index(il);
    if (mi < 0 || p0 < 0 || n_tokens <= 0 || p0 + n_tokens > ctx_cap) return false;
    if (subpage_mode) {
        int32_t done = 0;
        while (done < n_tokens) {
            const int32_t pos = p0 + done;
            const int32_t pi = pos / PAGE_TOKENS;
            const int32_t off_in_page = pos % PAGE_TOKENS;
            const int32_t cnt = std::min(PAGE_TOKENS - off_in_page, n_tokens - done);
            // Aligned full sub-page spans read straight via bulk_io_buf (32x fewer syscalls, no cache thrash).
            if ((off_in_page % SUBPAGE_ROWS) == 0 && cnt >= SUBPAGE_ROWS) {
                const int32_t sp_cnt = cnt / SUBPAGE_ROWS;
                const int32_t tok_cnt = sp_cnt * SUBPAGE_ROWS;
                const int32_t sp0 = off_in_page / SUBPAGE_ROWS;
                const size_t  bytes = size_t(tok_cnt) * ROW_BYTES;
                const uint64_t k_off = page_file_off(mi, pi) + size_t(sp0) * SUBPAGE_BYTES;
                const uint64_t v_off = k_off + PART_PAGE_BYTES;
                const double tr0 = bkv_now_ms();
                if (io_cb) io_cb(io_cb_user, true);
                const bool ok_k = bkv_read_all(ssd_fd, bulk_io_buf, bytes, k_off);
                if (ok_k) std::memcpy(k_f16 + size_t(done) * HEAD_DIM, bulk_io_buf, bytes);
                const bool ok_v = ok_k && bkv_read_all(ssd_fd, bulk_io_buf, bytes, v_off);
                if (ok_v) std::memcpy(v_f16 + size_t(done) * HEAD_DIM, bulk_io_buf, bytes);
                if (io_cb) io_cb(io_cb_user, false);
                st.io_wait_ms += bkv_now_ms() - tr0;
                if (!ok_v) {
                    LLAMA_LOG_ERROR("basinkv: sub4k bulk read failed (mi=%d pi=%d errno=%d)\n", mi, pi, errno);
                    return false;
                }
                st.ssd_read_bytes += bytes * 2;
                st.ssd_read_pages += uint64_t(sp_cnt) * 2;
                st.io_read_ops += 2;
                // Overlay any dirty RAM-cached sub-pages in this span so reads stay coherent.
                for (int32_t s = 0; s < sp_cnt; ++s) {
                    const int32_t row_sp = pi * SUBPAGES_PER_PART + sp0 + s;
                    const uint32_t kk = make_sub_key(mi, row_sp, 0);
                    const uint32_t vk = make_sub_key(mi, row_sp, 1);
                    const int32_t ks = sub_dir[size_t(kk)];
                    if (ks >= 0 && sub_slots[size_t(ks)].dirty()) {
                        std::memcpy(k_f16 + size_t(done + s * SUBPAGE_ROWS) * HEAD_DIM, sub_slot_ptr(ks), SUBPAGE_BYTES);
                    }
                    const int32_t vs = sub_dir[size_t(vk)];
                    if (vs >= 0 && sub_slots[size_t(vs)].dirty()) {
                        std::memcpy(v_f16 + size_t(done + s * SUBPAGE_ROWS) * HEAD_DIM, sub_slot_ptr(vs), SUBPAGE_BYTES);
                    }
                }
                done += tok_cnt;
            } else {
                const int32_t row_sp = pos / SUBPAGE_ROWS;
                const int32_t off_in_sp = pos % SUBPAGE_ROWS;
                const int32_t take = std::min(SUBPAGE_ROWS - off_in_sp, cnt);
                const uint32_t kk = make_sub_key(mi, row_sp, 0);
                const uint32_t vk = make_sub_key(mi, row_sp, 1);
                const int32_t ks = acquire_subpage(kk, true);
                const int32_t vs = acquire_subpage(vk, true);
                if (ks < 0 || vs < 0) return false;
                std::memcpy(k_f16 + size_t(done) * HEAD_DIM,
                            sub_slot_ptr(ks) + size_t(off_in_sp) * ROW_BYTES, size_t(take) * ROW_BYTES);
                std::memcpy(v_f16 + size_t(done) * HEAD_DIM,
                            sub_slot_ptr(vs) + size_t(off_in_sp) * ROW_BYTES, size_t(take) * ROW_BYTES);
                done += take;
            }
        }
        return true;
    }
    int32_t done = 0;
    while (done < n_tokens) {
        const int32_t pos = p0 + done;
        const int32_t pi = pos / PAGE_TOKENS;
        const int32_t off_in_page = pos % PAGE_TOKENS;
        const int32_t cnt = std::min(PAGE_TOKENS - off_in_page, n_tokens - done);
        int32_t slot = acquire_page(mi, pi, true);
        if (slot < 0) return false;
        const uint8_t * base = slot_ptr(slot);
        std::memcpy(k_f16 + size_t(done) * HEAD_DIM,
                    base + size_t(off_in_page) * ROW_BYTES, size_t(cnt) * ROW_BYTES);
        std::memcpy(v_f16 + size_t(done) * HEAD_DIM,
                    base + PART_PAGE_BYTES + size_t(off_in_page) * ROW_BYTES, size_t(cnt) * ROW_BYTES);
        done += cnt;
    }
    return true;
}

bool llama_basinkv::append_row(int32_t il, int32_t pos, const uint16_t * k_row, const uint16_t * v_row) {
    std::lock_guard<std::mutex> lk(mu);
    const int32_t mi = layer_index(il);
    if (mi < 0 || pos < 0 || pos >= ctx_cap) return false;
    if (subpage_mode) {
        const int32_t row_sp = pos / SUBPAGE_ROWS;
        const int32_t off_in_sp = pos % SUBPAGE_ROWS;
        const uint32_t kk = make_sub_key(mi, row_sp, 0);
        const uint32_t vk = make_sub_key(mi, row_sp, 1);
        const int32_t ks = acquire_subpage(kk, off_in_sp != 0);
        const int32_t vs = acquire_subpage(vk, off_in_sp != 0);
        if (ks < 0 || vs < 0) return false;
        std::memcpy(sub_slot_ptr(ks) + size_t(off_in_sp) * ROW_BYTES, k_row, ROW_BYTES);
        std::memcpy(sub_slot_ptr(vs) + size_t(off_in_sp) * ROW_BYTES, v_row, ROW_BYTES);
        sub_slots[size_t(ks)].set_dirty(true);
        sub_slots[size_t(vs)].set_dirty(true);
        sub_written[size_t(kk)] = 1;
        sub_written[size_t(vk)] = 1;
        st.rows_appended++;
        return true;
    }
    const int32_t pi = pos / PAGE_TOKENS;
    const int32_t off_in_page = pos % PAGE_TOKENS;
    const size_t key = size_t(mi) * n_pages + size_t(pi);
    int32_t slot = acquire_page(mi, pi, off_in_page != 0);
    if (slot < 0) return false;
    uint8_t * base = slot_ptr(slot);
    std::memcpy(base + size_t(off_in_page) * ROW_BYTES, k_row, ROW_BYTES);
    std::memcpy(base + PART_PAGE_BYTES + size_t(off_in_page) * ROW_BYTES, v_row, ROW_BYTES);
    slots[size_t(slot)].dirty = true;
    page_written[key] = 1;
    st.rows_appended++;
    return true;
}

int32_t llama_basinkv::gather_rows(int32_t il, const int32_t * idxs, int32_t n_idxs, int32_t n_vis,
                                   uint16_t * dst_k, uint16_t * dst_v) {
    const double t0 = bkv_now_ms();
    std::lock_guard<std::mutex> lk(mu);
    const int32_t mi = layer_index(il);
    if (mi < 0 || !dst_k || !dst_v || n_vis <= 0) return -1;
    const int32_t count = idxs ? std::min(n_idxs, n_vis) : std::min(n_vis, topk_cap);
    if (count > topk_cap) return -1;

    // Fast path when 100% RAM-resident: zero pinning, zero heap alloc, direct page memcpy.
    const size_t dir_base = size_t(mi) * size_t(n_pages);
    if (!use_ssd) {
        const int32_t * dir_row = dir.data() + dir_base;
        for (int32_t i = 0; i < count; ++i) {
            if (i + 4 < count) {
                const int32_t ppos = idxs ? idxs[i + 4] : (i + 4);
                if (ppos >= 0 && ppos < n_vis && ppos < ctx_cap) {
                    const int32_t pslot = dir_row[ppos >> 8];
                    if (pslot >= 0) {
                        const uint8_t * pb = slot_ptr(pslot);
                        const size_t poff = size_t(ppos & 255) * ROW_BYTES;
                        __builtin_prefetch(pb + poff, 0, 1);
                        __builtin_prefetch(pb + PART_PAGE_BYTES + poff, 0, 1);
                    }
                }
            }
            const int32_t pos = idxs ? idxs[i] : i;
            if (pos < 0 || pos >= n_vis || pos >= ctx_cap) {
                std::memset(dst_k + size_t(i) * HEAD_DIM, 0, ROW_BYTES);
                std::memset(dst_v + size_t(i) * HEAD_DIM, 0, ROW_BYTES);
                continue;
            }
            const int32_t pi = pos >> 8; // PAGE_TOKENS == 256
            const int32_t off_in_page = pos & 255;
            const int32_t slot = dir_row[pi];
            if (slot < 0) {
                std::memset(dst_k + size_t(i) * HEAD_DIM, 0, ROW_BYTES);
                std::memset(dst_v + size_t(i) * HEAD_DIM, 0, ROW_BYTES);
                continue;
            }
            const uint8_t * base = slot_ptr(slot);
            std::memcpy(dst_k + size_t(i) * HEAD_DIM,
                        base + size_t(off_in_page) * ROW_BYTES, ROW_BYTES);
            std::memcpy(dst_v + size_t(i) * HEAD_DIM,
                        base + PART_PAGE_BYTES + size_t(off_in_page) * ROW_BYTES, ROW_BYTES);
        }
        st.ram_hits += uint64_t(count);
        st.rows_gathered += uint64_t(count);
        st.gather_ms += bkv_now_ms() - t0;
        return count;
    }

    // SSD-backed 4 KiB sub-page path: pin resident sub-pages FIRST, deduplicate misses, readv-coalesce.
    if (subpage_mode) {
        scratch_pinned.clear();
        scratch_sub_reqs.clear();
        scratch_k_slots.resize(size_t(count));
        scratch_v_slots.resize(size_t(count));
        scratch_k_seen.clear(); // stores unique missing (pos<<1)|is_v for exact logical_miss_bytes
        scratch_v_seen.clear(); // stores 1 if row had a cache hit on both K and V (pass 1)
        scratch_v_seen.resize(size_t(count), 0);

        // Pass 1: pin all already-resident K/V sub-pages before any eviction can occur.
        for (int32_t i = 0; i < count; ++i) {
            const int32_t pos = idxs ? idxs[i] : i;
            if (pos < 0 || pos >= n_vis || pos >= ctx_cap) {
                scratch_k_slots[size_t(i)] = -1;
                scratch_v_slots[size_t(i)] = -1;
                continue;
            }
            const int32_t row_sp = pos >> 3;
            const uint32_t kk = make_sub_key(mi, row_sp, 0);
            const uint32_t vk = make_sub_key(mi, row_sp, 1);
            const int32_t ks = sub_dir[size_t(kk)];
            const int32_t vs = sub_dir[size_t(vk)];
            scratch_k_slots[size_t(i)] = ks;
            scratch_v_slots[size_t(i)] = vs;
            if (ks >= 0 && !sub_slots[size_t(ks)].pinned()) {
                sub_slots[size_t(ks)].set_pinned(true);
                sub_slots[size_t(ks)].set_ref(true);
                scratch_pinned.push_back(ks);
            }
            if (vs >= 0 && !sub_slots[size_t(vs)].pinned()) {
                sub_slots[size_t(vs)].set_pinned(true);
                sub_slots[size_t(vs)].set_ref(true);
                scratch_pinned.push_back(vs);
            }
            if (ks >= 0 && vs >= 0) {
                scratch_v_seen[size_t(i)] = 1;
                st.row_hits++;
            } else {
                st.row_misses++;
            }
        }

        // Pass 2: allocate slots for missing K/V sub-pages and queue exact 4 KiB SSD reads.
        for (int32_t i = 0; i < count; ++i) {
            const int32_t pos = idxs ? idxs[i] : i;
            if (pos < 0 || pos >= n_vis || pos >= ctx_cap) continue;
            const int32_t row_sp = pos >> 3;
            const uint32_t kk = make_sub_key(mi, row_sp, 0);
            const uint32_t vk = make_sub_key(mi, row_sp, 1);
            int32_t ks = scratch_k_slots[size_t(i)];
            int32_t vs = scratch_v_slots[size_t(i)];
            if (ks < 0) {
                ks = sub_dir[size_t(kk)];
                if (ks < 0) {
                    st.ram_misses++;
                    ks = alloc_sub_slot(kk);
                    if (ks < 0) {
                        for (int32_t ps : scratch_pinned) sub_slots[size_t(ps)].set_pinned(false);
                        return -1;
                    }
                    sub_slots[size_t(ks)].set_pinned(true);
                    scratch_pinned.push_back(ks);
                    if (sub_written[size_t(kk)]) {
                        scratch_sub_reqs.push_back({ sub_file_off(kk), ks, kk });
                    } else {
                        std::memset(sub_slot_ptr(ks), 0, SUBPAGE_BYTES);
                    }
                }
                scratch_k_slots[size_t(i)] = ks;
                if (sub_written[size_t(kk)] && sub_dir[size_t(kk)] == ks && !scratch_v_seen[size_t(i)]) {
                    scratch_k_seen.push_back((uint32_t(pos) << 1) | 0u);
                }
            } else {
                st.ram_hits++;
            }
            if (vs < 0) {
                vs = sub_dir[size_t(vk)];
                if (vs < 0) {
                    st.ram_misses++;
                    vs = alloc_sub_slot(vk);
                    if (vs < 0) {
                        for (int32_t ps : scratch_pinned) sub_slots[size_t(ps)].set_pinned(false);
                        return -1;
                    }
                    sub_slots[size_t(vs)].set_pinned(true);
                    scratch_pinned.push_back(vs);
                    if (sub_written[size_t(vk)]) {
                        scratch_sub_reqs.push_back({ sub_file_off(vk), vs, vk });
                    } else {
                        std::memset(sub_slot_ptr(vs), 0, SUBPAGE_BYTES);
                    }
                }
                scratch_v_slots[size_t(i)] = vs;
                if (sub_written[size_t(vk)] && sub_dir[size_t(vk)] == vs && !scratch_v_seen[size_t(i)]) {
                    scratch_k_seen.push_back((uint32_t(pos) << 1) | 1u);
                }
            } else {
                st.ram_hits++;
            }
        }

        if (!scratch_k_seen.empty()) {
            std::sort(scratch_k_seen.begin(), scratch_k_seen.end());
            const size_t uniq = size_t(std::unique(scratch_k_seen.begin(), scratch_k_seen.end()) - scratch_k_seen.begin());
            st.logical_miss_bytes += uint64_t(uniq) * ROW_BYTES;
        }
        st.logical_req_bytes += uint64_t(count) * ROW_BYTES * 2;

        if (!scratch_sub_reqs.empty()) {
            if (!load_sub_slots_batch(scratch_sub_reqs)) {
                for (int32_t ps : scratch_pinned) sub_slots[size_t(ps)].set_pinned(false);
                return -1;
            }
        }

        for (int32_t i = 0; i < count; ++i) {
            const int32_t ks = scratch_k_slots[size_t(i)];
            const int32_t vs = scratch_v_slots[size_t(i)];
            if (ks < 0 || vs < 0) {
                std::memset(dst_k + size_t(i) * HEAD_DIM, 0, ROW_BYTES);
                std::memset(dst_v + size_t(i) * HEAD_DIM, 0, ROW_BYTES);
            } else {
                const int32_t pos = idxs ? idxs[i] : i;
                const int32_t off_in_sp = pos & 7;
                std::memcpy(dst_k + size_t(i) * HEAD_DIM,
                            sub_slot_ptr(ks) + size_t(off_in_sp) * ROW_BYTES, ROW_BYTES);
                std::memcpy(dst_v + size_t(i) * HEAD_DIM,
                            sub_slot_ptr(vs) + size_t(off_in_sp) * ROW_BYTES, ROW_BYTES);
            }
        }
        for (int32_t ps : scratch_pinned) {
            sub_slots[size_t(ps)].set_pinned(false);
        }
        st.rows_gathered += uint64_t(count);
        st.gather_ms += bkv_now_ms() - t0;
        return count;
    }

    // SSD-backed 256 KiB page path: reuse scratch vectors, deduplicate & pin unique pages, batch-load via io_uring.
    scratch_pinned.clear();
    scratch_miss_slots.clear();
    scratch_miss_mis.clear();
    scratch_miss_pis.clear();
    scratch_page_ids.resize(static_cast<size_t>(count));

    for (int32_t i = 0; i < count; ++i) {
        const int32_t pos = idxs ? idxs[i] : i;
        if (pos < 0 || pos >= n_vis || pos >= ctx_cap) {
            scratch_page_ids[size_t(i)] = -1;
            continue;
        }
        const int32_t pi = pos / PAGE_TOKENS;
        scratch_page_ids[size_t(i)] = pi;
        const size_t key = dir_base + size_t(pi);
        int32_t slot = dir[key];
        if (slot >= 0) {
            if (!slots[size_t(slot)].pinned) {
                slots[size_t(slot)].pinned = true;
                slots[size_t(slot)].ref = 1;
                scratch_pinned.push_back(slot);
            }
            st.ram_hits++;
        } else {
            st.ram_misses++;
            slot = alloc_slot(mi, pi);
            if (slot < 0) {
                for (int32_t ps : scratch_pinned) slots[size_t(ps)].pinned = false;
                return -1;
            }
            slots[size_t(slot)].pinned = true;
            scratch_pinned.push_back(slot);
            if (page_written[key]) {
                scratch_miss_slots.push_back(slot);
                scratch_miss_mis.push_back(mi);
                scratch_miss_pis.push_back(pi);
            } else {
                std::memset(slot_ptr(slot), 0, PAGE_BYTES);
            }
        }
    }

    if (!scratch_miss_slots.empty()) {
        if (!load_slots_batch(scratch_miss_slots, scratch_miss_mis, scratch_miss_pis)) {
            for (int32_t ps : scratch_pinned) slots[size_t(ps)].pinned = false;
            return -1;
        }
    }

    int32_t out_n = 0;
    for (int32_t i = 0; i < count; ++i) {
        const int32_t pos = idxs ? idxs[i] : i;
        const int32_t pi = scratch_page_ids[size_t(i)];
        if (pi < 0) {
            std::memset(dst_k + size_t(out_n) * HEAD_DIM, 0, ROW_BYTES);
            std::memset(dst_v + size_t(out_n) * HEAD_DIM, 0, ROW_BYTES);
        } else {
            const int32_t off_in_page = pos % PAGE_TOKENS;
            const int32_t slot = dir[dir_base + size_t(pi)];
            const uint8_t * base = slot_ptr(slot);
            std::memcpy(dst_k + size_t(out_n) * HEAD_DIM,
                        base + size_t(off_in_page) * ROW_BYTES, ROW_BYTES);
            std::memcpy(dst_v + size_t(out_n) * HEAD_DIM,
                        base + PART_PAGE_BYTES + size_t(off_in_page) * ROW_BYTES, ROW_BYTES);
        }
        out_n++;
    }

    for (int32_t ps : scratch_pinned) {
        slots[size_t(ps)].pinned = false;
    }
    st.rows_gathered += uint64_t(out_n);
    st.gather_ms += bkv_now_ms() - t0;
    return out_n;
}

static uint16_t bkv_f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = int32_t((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t half_m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half_m & 1u))) half_m++;
        return uint16_t(sign | half_m);
    }
    if (exp >= 31) {
        if (((x >> 23) & 0xffu) == 0xffu && mant != 0) return uint16_t(sign | 0x7e00u);
        return uint16_t(sign | 0x7c00u);
    }
    uint32_t half_m = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        half_m++;
        if (half_m == 0x400u) {
            half_m = 0;
            exp++;
            if (exp >= 31) return uint16_t(sign | 0x7c00u);
        }
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | half_m);
}

int32_t llama_basinkv::decode_append_gather_cb(
        void * self_void, int32_t il, int32_t pos, int32_t n_kv,
        const float * k_cur_f32, const float * v_cur_f32,
        const int32_t * idxs, int32_t n_idxs,
        const uint16_t ** out_k, const uint16_t ** out_v) {
    auto * self = static_cast<llama_basinkv *>(self_void);
    if (!self || !k_cur_f32 || !v_cur_f32 || !out_k || !out_v) return -1;
    uint16_t k16[HEAD_DIM];
    uint16_t v16[HEAD_DIM];
    for (int32_t d = 0; d < HEAD_DIM; ++d) {
        k16[d] = bkv_f32_to_f16(k_cur_f32[d]);
        v16[d] = bkv_f32_to_f16(v_cur_f32[d]);
    }
    if (!self->append_row(il, pos, k16, v16)) return -1;
    const int32_t n_out = self->gather_rows(il, idxs, n_idxs, n_kv, self->h_stage_k, self->h_stage_v);
    if (n_out < 0) return -1;
    *out_k = self->h_stage_k;
    *out_v = self->h_stage_v;
    return n_out;
}

llama_basinkv::stats llama_basinkv::get_stats() const {
    std::lock_guard<std::mutex> lk(mu);
    return st;
}

void llama_basinkv::reset_stats() {
    std::lock_guard<std::mutex> lk(mu);
    st = stats{};
}

void llama_basinkv::log_summary(const char * tag) const {
    std::lock_guard<std::mutex> lk(mu);
    const double read_amp = st.logical_miss_bytes > 0
        ? double(st.ssd_read_bytes) / double(st.logical_miss_bytes) : 0.0;
    fprintf(stderr, "basinkv[%s]: ram=%.1f MiB mode=%s ssd=%d zc=%d | hits=%llu misses=%llu row_hit=%llu row_miss=%llu evict=%llu | ssd_r=%.2f MB (%llu pg) log_miss=%.2f MB amp=%.2fx io_ops=%llu coal=%llu ssd_w=%.2f MB (%llu pg) | app=%llu gath=%llu gath_ms=%.1f io_ms=%.1f flush_ms=%.1f\n",
        tag ? tag : "summary",
        pool_bytes / 1048576.0, subpage_mode ? "sub4k" : "page256k", (int) use_ssd, (int) zc_enabled,
        (unsigned long long) st.ram_hits, (unsigned long long) st.ram_misses,
        (unsigned long long) st.row_hits, (unsigned long long) st.row_misses,
        (unsigned long long) st.evictions,
        st.ssd_read_bytes / 1e6, (unsigned long long) st.ssd_read_pages,
        st.logical_miss_bytes / 1e6, read_amp,
        (unsigned long long) st.io_read_ops, (unsigned long long) st.io_coalesced_runs,
        st.ssd_write_bytes / 1e6, (unsigned long long) st.ssd_write_pages,
        (unsigned long long) st.rows_appended, (unsigned long long) st.rows_gathered,
        st.gather_ms, st.io_wait_ms, st.flush_ms);
    fflush(stderr);
}
