#include "llama-basinkv.h"
#include "llama-continuum.h"
#include "llama-impl.h"

#include <nlohmann/json.hpp>

#if defined(__linux__)
#include <fcntl.h>
#include <liburing.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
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

static inline bool bkv_f16_is_finite(uint16_t h) {
    return (h & 0x7c00u) != 0x7c00u;
}

static inline bool bkv_f16_is_zero(uint16_t h) {
    return (h & 0x7fffu) == 0u;
}

} // namespace

llama_basinkv::~llama_basinkv() {
    drain_hot();
#if defined(GGML_USE_CUDA)
    if (hot_base) cudaFree(hot_base);
#endif
    release_deferred_pins();
    if (h_sub_refs_k) {
#if defined(GGML_USE_CUDA)
        cudaFreeHost(h_sub_refs_k);
#else
        free(h_sub_refs_k);
#endif
        h_sub_refs_k = nullptr;
        h_sub_refs_v = nullptr;
    }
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
    clear_extents();
    close_kv4k_base();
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
        if (zc_enabled || sub_zc_enabled) {
            cudaHostUnregister(pool_base);
            zc_enabled = false;
            sub_zc_enabled = false;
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
                         void * io_cb_user_in,
                         kv_event_cb_t kv_ev_cb_in) {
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
    kv_ev_cb = kv_ev_cb_in;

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

    const char * hot_env = std::getenv("BEL_NEMO_BASINKV_GPU_MIB");
    const int hot_mib = hot_env ? std::atoi(hot_env) : 0;
    if (hot_mib < 0 || hot_mib > 2048) return false;
    if (want_slots >= total_pages && !hot_mib) {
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
        const char * kv4k_env = std::getenv("BEL_NEMO_BASINKV_KV4K_FILE");
        const char * kv1k_env = std::getenv("BEL_NEMO_BASINKV_KV1K");
        if (kv4k_env && *kv4k_env) {
            kv4k_base_path = kv4k_env;
            if (kv1k_env && std::atoi(kv1k_env) != 0) {
                kv1k_mode = true;
                kv4k_mode = false;
                sub_slot_bytes = 1024;
            } else {
                kv4k_mode = true;
                kv1k_mode = false;
                sub_slot_bytes = SUBPAGE_BYTES;
            }
        }
        n_kv4k_parts = n_pages * (PAGE_TOKENS / 4);
        n_kv1k_parts = n_pages * PAGE_TOKENS;
        const int64_t total_subs = kv1k_mode
            ? int64_t(n_mqa) * int64_t(n_kv1k_parts)
            : (kv4k_mode
                ? int64_t(n_mqa) * int64_t(n_kv4k_parts)
                : int64_t(n_mqa) * int64_t(n_sub_parts) * 2);
        int64_t want_sub = int64_t(ram_req_bytes / sub_slot_bytes);
        // Worst case single gather pins 2 * topk_cap distinct 4 KiB sub-pages (or topk_cap in kv4k/kv1k mode).
        const int64_t min_sub = std::min<int64_t>(total_subs, int64_t(topk_cap) * ((kv4k_mode || kv1k_mode) ? 1 : 2) + int64_t(n_mqa) * 4);
        if (want_sub < min_sub) want_sub = min_sub;
        if (want_sub >= total_subs) {
            want_sub = total_subs;
        }
        ram_sub_slots = int32_t(want_sub);
        ram_slots = 0;
        pool_bytes = size_t(ram_sub_slots) * sub_slot_bytes;
        if (const char * qe = std::getenv("BEL_NEMO_BASINKV_QD"); qe && std::atoi(qe) > 0) {
            subpage_qd = std::min(64, std::max(1, std::atoi(qe)));
        }
        if (const char * wm = std::getenv("BEL_NEMO_BASINKV_WAIT_MIN"); wm && std::atoi(wm) > 0) {
            subpage_wait_min = std::min(32, std::max(1, std::atoi(wm)));
        }
        if (const char * ce = std::getenv("BEL_NEMO_BASINKV_COALESCE"); ce && std::atoi(ce) > 0) {
            subpage_coalesce_iov = std::min(32, std::max(1, std::atoi(ce)));
        }
        if (const char * se = std::getenv("BEL_NEMO_BASINKV_SORT"); se && *se) {
            subpage_sort_offs = (std::atoi(se) != 0);
        }
        if (const char * le = std::getenv("BEL_NEMO_BASINKV_EXACT_LOG_MISS"); le && std::atoi(le) != 0) {
            exact_log_miss = true;
        }
        if (const char * ms = std::getenv("BEL_NEMO_BASINKV_MAX_SCAN"); ms && std::atoi(ms) > 0) {
            max_clock_scan = std::max(16, std::atoi(ms));
        }
        if (const char * pe = std::getenv("BEL_NEMO_BASINKV_POLICY"); pe && *pe) {
            aged_evict = (std::atoi(pe) != 0);
        }
        if (const char * de = std::getenv("BEL_NEMO_BASINKV_DIRECT_EXTENT"); de && *de) {
            direct_extent_mode = (std::atoi(de) != 0);
        } else {
            direct_extent_mode = true;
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
    const size_t align_bytes = (pool_bytes >= 2ULL * 1024 * 1024) ? (2ULL * 1024 * 1024) : 4096;
    if (posix_memalign(&mem, align_bytes, pool_bytes) != 0 || !mem) {
        LLAMA_LOG_ERROR("basinkv: posix_memalign(%.1f MiB) failed\n", pool_bytes / 1048576.0);
        return false;
    }
    pool_base = static_cast<uint8_t *>(mem);
#if defined(__linux__)
    (void) madvise(pool_base, pool_bytes, MADV_HUGEPAGE);
#endif
    if (subpage_mode) {
        const size_t total_subs = kv1k_mode
            ? size_t(n_mqa) * size_t(n_kv1k_parts)
            : (kv4k_mode
                ? size_t(n_mqa) * size_t(n_kv4k_parts)
                : size_t(n_mqa) * size_t(n_sub_parts) * 2);
        sub_dir.assign(total_subs, -1);
        sub_slots.assign(size_t(ram_sub_slots), sub_slot_meta{});
        free_sub_slots.resize(size_t(ram_sub_slots));
        for (int32_t i = 0; i < ram_sub_slots; ++i) {
            free_sub_slots[size_t(i)] = ram_sub_slots - 1 - i;
        }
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
    } else if (subpage_mode) {
#if defined(GGML_USE_CUDA)
        const char * szc_env = std::getenv("BEL_NEMO_BASINKV_SUB_ZC");
        const bool want_sub_zc = (!szc_env || std::atoi(szc_env) != 0);
        if (want_sub_zc) {
            if (cudaHostRegister(pool_base, pool_bytes, cudaHostRegisterMapped) == cudaSuccess) {
                void * dev_p = nullptr;
                if (cudaHostGetDevicePointer(&dev_p, pool_base, 0) == cudaSuccess && dev_p) {
                    void * rbuf = nullptr;
                    if (cudaHostAlloc(&rbuf, size_t(topk_cap) * sizeof(uint32_t) * 2, cudaHostAllocDefault) == cudaSuccess && rbuf) {
                        pool_dev_base = dev_p;
                        h_sub_refs_k = static_cast<uint32_t *>(rbuf);
                        h_sub_refs_v = h_sub_refs_k + size_t(topk_cap);
                        sub_zc_enabled = true;
                    } else {
                        cudaGetLastError();
                        cudaHostUnregister(pool_base);
                    }
                } else {
                    cudaGetLastError();
                    cudaHostUnregister(pool_base);
                }
            } else {
                cudaGetLastError();
                LLAMA_LOG_WARN("basinkv: sub4k cudaHostRegisterMapped(%.1f MiB) failed; using CPU gather\n",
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
        struct stat st_ex{};
        const bool is_new_file = (stat(ssd_path, &st_ex) != 0);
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
        // Set NOCOW on new btrfs files before allocation to avoid COW/checksum read overhead.
        if (is_new_file) {
            int attr = 0;
            if (ioctl(ssd_fd, FS_IOC_GETFLAGS, &attr) == 0) {
                attr |= FS_NOCOW_FL;
                (void) ioctl(ssd_fd, FS_IOC_SETFLAGS, &attr);
            }
        }
        // Pre-allocate exact backing size only when not using sparse delta + direct Continuum extents.
        if (!direct_extent_mode) {
            if (fallocate(ssd_fd, 0, 0, off_t(total_bytes)) != 0) {
                if (ftruncate(ssd_fd, off_t(total_bytes)) != 0) {
                    LLAMA_LOG_ERROR("basinkv: failed to size backing file to %.2f GiB (errno=%d)\n",
                        total_bytes / (1024.0 * 1024.0 * 1024.0), errno);
                    return false;
                }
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

#if defined(GGML_USE_CUDA)
    if (hot_mib) {
        hot_capacity = std::min(ctx_cap, int32_t(size_t(hot_mib) * 1024 / n_mqa));
        const size_t bytes = size_t(hot_capacity) * n_mqa * ROW_BYTES * 2;
        if (!sub_zc_enabled || kv1k_mode || kv4k_mode || !hot_capacity || cudaMalloc(reinterpret_cast<void **>(&hot_base), bytes) != cudaSuccess) {
            LLAMA_LOG_ERROR("basinkv: GPU tier needs subpage SSD and %zu bytes free\n", bytes);
            return false;
        }
        LLAMA_LOG_INFO("basinkv: GPU hot rows=%d/layer (%.1f MiB) with SSD backing\n", hot_capacity, bytes / 1048576.0);
    }
#endif
    LLAMA_LOG_INFO("basinkv: init lossless F16 pages=%d/layer (%d tok/page, 256 KiB K+V), mode=%s, layers=%d, ctx=%d, total=%.2f GiB, ram=%.1f MiB (%d %s), zc=%d, sub_zc=%d, pol=%s, ext=%d, ssd=%s (direct=%d, uring=%d, qd=%d, iov=%d)\n",
        n_pages, PAGE_TOKENS, subpage_mode ? (kv1k_mode ? "kv1k" : (kv4k_mode ? "kv4k" : "sub4k")) : "page256k", n_mqa, ctx_cap,
        total_bytes / (1024.0 * 1024.0 * 1024.0),
        pool_bytes / 1048576.0,
        subpage_mode ? ram_sub_slots : ram_slots,
        subpage_mode ? (kv1k_mode ? "kv1k-slots" : (kv4k_mode ? "kv4k-slots" : "sub4k-slots")) : "pg256k-slots",
        (int) zc_enabled, (int) sub_zc_enabled,
        (subpage_mode && aged_evict) ? "aged" : "clock",
        (int) direct_extent_mode,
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

void llama_basinkv::release_deferred_pins() {
#if defined(GGML_USE_CUDA)
    if (sub_zc_ev_pending && sub_zc_ev) {
        cudaEventSynchronize(static_cast<cudaEvent_t>(sub_zc_ev));
        sub_zc_ev_pending = false;
    }
#endif
    if (!deferred_pinned.empty()) {
        for (int32_t ps : deferred_pinned) {
            if (ps >= 0 && size_t(ps) < sub_slots.size()) {
                sub_slots[size_t(ps)].set_pinned(false);
            }
        }
        deferred_pinned.clear();
    }
}

void llama_basinkv::record_sub_zc_event(void * cuda_event_ptr) {
    sub_zc_ev = cuda_event_ptr;
    sub_zc_ev_pending = (cuda_event_ptr != nullptr);
}

void llama_basinkv::clear_extents() {
#if defined(__linux__)
    for (auto & s : ext_fds) {
        if (s.fd >= 0) {
            close(s.fd);
        }
        s = ext_fd_slot{};
    }
#endif
    ext_fds.clear();
    ext_to_slot.clear();
    ext_fd_to_slot.clear();
    extents.clear();
    page_ext_idx.clear();
    ext_lru_clock = 0;
}

int llama_basinkv::acquire_ext_fd(int ext_idx, bool & out_is_temp) {
    out_is_temp = false;
#if defined(__linux__)
    if (ext_idx < 0 || size_t(ext_idx) >= extents.size()) return -1;
    if (ext_fds.empty()) {
        struct rlimit rl{};
        int32_t lim = 64;
        if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur > 576) {
            lim = int32_t(std::min<rlim_t>(EXT_FD_MAX, rl.rlim_cur - 512));
        }
        ext_fd_limit = std::max<int32_t>(64, lim);
        ext_fds.resize(size_t(ext_fd_limit));
    }
    if (ext_to_slot.size() < extents.size()) {
        ext_to_slot.resize(extents.size(), -1);
    }
    ext_lru_clock++;
    const int32_t cached = ext_to_slot[size_t(ext_idx)];
    if (cached >= 0 && ext_fds[size_t(cached)].fd >= 0) {
        ext_fds[size_t(cached)].pins++;
        ext_fds[size_t(cached)].lru = ext_lru_clock;
        return ext_fds[size_t(cached)].fd;
    }
    int free_slot = -1;
    int lru_slot = -1;
    uint64_t lru_val = UINT64_MAX;
    for (int i = 0; i < ext_fd_limit; ++i) {
        if (ext_fds[size_t(i)].fd < 0) {
            free_slot = i;
            break;
        }
        if (ext_fds[size_t(i)].pins == 0 && ext_fds[size_t(i)].lru < lru_val) {
            lru_val = ext_fds[size_t(i)].lru;
            lru_slot = i;
        }
    }
    const std::string & p = extents[size_t(ext_idx)].path;
    int fd = open(p.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) fd = open(p.c_str(), O_RDONLY);
    if (fd < 0) return -1;
    const int target = (free_slot >= 0) ? free_slot : lru_slot;
    if (target >= 0) {
        auto & slot = ext_fds[size_t(target)];
        if (slot.fd >= 0) {
            if (slot.ext_idx >= 0 && size_t(slot.ext_idx) < ext_to_slot.size()) {
                ext_to_slot[size_t(slot.ext_idx)] = -1;
            }
            if (size_t(slot.fd) < ext_fd_to_slot.size()) {
                ext_fd_to_slot[size_t(slot.fd)] = -1;
            }
            close(slot.fd);
        }
        slot = { ext_idx, fd, ext_lru_clock, 1 };
        ext_to_slot[size_t(ext_idx)] = target;
        if (size_t(fd) >= ext_fd_to_slot.size()) {
            ext_fd_to_slot.resize(size_t(fd) + 64, -1);
        }
        ext_fd_to_slot[size_t(fd)] = target;
        return fd;
    }
    out_is_temp = true;
    return fd;
#else
    (void) ext_idx;
    return -1;
#endif
}

void llama_basinkv::unpin_ext_fd(int fd, bool is_temp) {
#if defined(__linux__)
    if (fd < 0) return;
    if (is_temp) {
        close(fd);
        return;
    }
    if (size_t(fd) < ext_fd_to_slot.size()) {
        const int32_t s = ext_fd_to_slot[size_t(fd)];
        if (s >= 0 && size_t(s) < ext_fds.size() && ext_fds[size_t(s)].fd == fd && ext_fds[size_t(s)].pins > 0) {
            ext_fds[size_t(s)].pins--;
        }
    }
#else
    (void) fd; (void) is_temp;
#endif
}

void llama_basinkv::close_kv4k_base() {
#if defined(__linux__)
    if (kv4k_base_fd >= 0) {
        close(kv4k_base_fd);
        kv4k_base_fd = -1;
    }
#endif
    kv4k_base_per_layer = 0;
}

bool llama_basinkv::resolve_sub_read(uint32_t key, int & out_fd, uint64_t & out_off, bool & out_is_ext, int & out_temp_fd) {
    out_temp_fd = -1;
    out_is_ext = false;
    const uint8_t sw = sub_written[size_t(key)];
    if (kv1k_mode) {
        if (sw == 2 && kv4k_base_fd >= 0) {
            out_fd = kv4k_base_fd;
            out_off = kv1k_base_off(key);
            return true;
        }
        out_fd = ssd_fd;
        out_off = kv1k_file_off(key);
        return (ssd_fd >= 0 && sw == 1);
    }
    if (kv4k_mode) {
        if (sw == 2 && kv4k_base_fd >= 0) {
            out_fd = kv4k_base_fd;
            out_off = kv4k_base_off(key);
            return true;
        }
        out_fd = ssd_fd;
        out_off = kv4k_file_off(key);
        return (ssd_fd >= 0 && sw == 1);
    }
    if (sw == 2 && !page_ext_idx.empty()) {
        const uint64_t is_v   = key & 1u;
        const uint64_t q      = key >> 1;
        const uint64_t mi     = q / uint64_t(n_sub_parts);
        const uint64_t row_sp = q - mi * uint64_t(n_sub_parts);
        const uint64_t pi     = row_sp >> 5;
        const uint64_t sp     = row_sp & 31;
        const int32_t ei = page_ext_idx[size_t(mi) * size_t(n_pages) + size_t(pi)];
        if (ei >= 0 && size_t(ei) < extents.size()) {
            bool is_tmp = false;
            const int efd = acquire_ext_fd(ei, is_tmp);
            if (efd >= 0) {
                const extent_entry & ex = extents[size_t(ei)];
                out_fd = efd;
                out_off = uint64_t(int32_t(pi) - ex.p_start) * PAGE_BYTES + (is_v ? PART_PAGE_BYTES : 0) + sp * SUBPAGE_BYTES;
                out_is_ext = true;
                if (is_tmp) out_temp_fd = efd;
                return true;
            }
        }
        return false;
    }
    out_fd = ssd_fd;
    out_off = sub_file_off(key);
    return (ssd_fd >= 0 && sw == 1);
}

bool llama_basinkv::read_sub_source(uint32_t key, uint8_t * dst) {
    const uint8_t sw = sub_written[size_t(key)];
    if (sw == 0) {
        std::memset(dst, 0, sub_slot_bytes);
        return true;
    }
    int fd = -1, tmp_fd = -1;
    uint64_t off = 0;
    bool is_ext = false;
    if (!resolve_sub_read(key, fd, off, is_ext, tmp_fd)) return false;
    const bool ok = bkv_read_all(fd, dst, sub_slot_bytes, off);
    if (is_ext) unpin_ext_fd(fd, tmp_fd >= 0);
    return ok;
}

static uint16_t bkv_f32_to_f16(float f);

bool llama_basinkv::drain_hot() {
    if (!hot_write.valid()) return true;
    if (hot_write.get()) return true;
    LLAMA_LOG_ERROR("basinkv: asynchronous hot write failed\n");
    return false;
}

uint64_t llama_basinkv::append_hot(void * self, int32_t il, int32_t count, const int64_t * slots, const float * k, const float * v) {
    auto & store = *static_cast<llama_basinkv *>(self);
    const int mi = store.layer_index(il);
    if (mi < 0 || !store.hot_base || count <= 0 || count > 512 || !store.drain_hot()) return 0;
    const size_t n = size_t(count) * HEAD_DIM;
    std::vector<uint16_t> data(2 * n);
    bool contiguous = true;
    for (int t = 0; t < count; ++t) {
        if (slots[t] < 0 || slots[t] >= store.hot_capacity) return 0;
        contiguous &= slots[t] == slots[0] + t;
    }
    for (size_t i = 0; i < n; ++i) {
        data[i] = bkv_f32_to_f16(k[i]);
        data[n + i] = bkv_f32_to_f16(v[i]);
    }
    if (count >= 8 && contiguous) {
        // One owned tile in flight. No worker may outlive the store or race checkpoint I/O.
        store.hot_write = std::async(std::launch::async, [&store, il, start = int32_t(slots[0]), count, n, rows = std::move(data)] {
            return store.write_layer_kv_bulk(il, start, count, rows.data(), rows.data() + n);
        });
    } else {
        for (int t = 0; t < count; ++t) {
            const uint16_t * row = data.data() + size_t(t) * HEAD_DIM;
            if (!store.append_row(il, int32_t(slots[t]), row, row + n)) return 0;
        }
    }
    return reinterpret_cast<uint64_t>(store.hot_base + size_t(mi) * store.hot_capacity * 2 * ROW_BYTES);
}

void llama_basinkv::reset() {
    GGML_ASSERT(drain_hot());
    std::lock_guard<std::mutex> lk(mu);
    release_deferred_pins();
    clear_extents();
    close_kv4k_base();
    if (subpage_mode) {
        std::fill(sub_written.begin(), sub_written.end(), 0);
        std::fill(sub_dir.begin(), sub_dir.end(), -1);
        for (auto & s : sub_slots) s = sub_slot_meta{};
        free_sub_slots.resize(size_t(ram_sub_slots));
        for (int32_t i = 0; i < ram_sub_slots; ++i) {
            free_sub_slots[size_t(i)] = ram_sub_slots - 1 - i;
        }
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

uint64_t llama_basinkv::zc_layer_dev_ptr(int32_t il) const {
    if (!zc_enabled || !pool_dev_base) return 0;
    const int32_t mi = layer_index(il);
    if (mi < 0) return 0;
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
    const uint64_t woff = kv1k_mode ? kv1k_file_off(s.key) : (kv4k_mode ? kv4k_file_off(s.key) : sub_file_off(s.key));
    const bool ok = bkv_write_all(ssd_fd, sub_slot_ptr(slot), sub_slot_bytes, woff);
    if (io_cb) io_cb(io_cb_user, false);
    if (!ok) {
        LLAMA_LOG_ERROR("basinkv: flush_sub_slot failed (key=%u errno=%d)\n", s.key, errno);
        return false;
    }
    s.set_dirty(false);
    sub_written[size_t(s.key)] = 1; // now authoritative in mutable delta ssd_fd
    st.ssd_write_bytes += sub_slot_bytes;
    st.ssd_write_pages++;
    st.flush_ms += bkv_now_ms() - t0;
    return true;
}

bool llama_basinkv::load_sub_slot_sync(int32_t slot, uint32_t key) {
    if (!use_ssd) return false;
    int fd = -1, tmp_fd = -1;
    uint64_t off = 0;
    bool is_ext = false;
    if (!resolve_sub_read(key, fd, off, is_ext, tmp_fd)) {
        LLAMA_LOG_ERROR("basinkv: resolve_sub_read failed (key=%u sw=%u)\n", key, (unsigned) sub_written[size_t(key)]);
        return false;
    }
    const double t0 = bkv_now_ms();
    if (io_cb) io_cb(io_cb_user, true);
    const bool ok = bkv_read_all(fd, sub_slot_ptr(slot), sub_slot_bytes, off);
    if (io_cb) io_cb(io_cb_user, false);
    if (is_ext) unpin_ext_fd(fd, tmp_fd >= 0);
    st.io_wait_ms += bkv_now_ms() - t0;
    if (!ok) {
        LLAMA_LOG_ERROR("basinkv: load_sub_slot failed (key=%u ext=%d errno=%d)\n", key, (int) is_ext, errno);
        return false;
    }
    st.ssd_read_bytes += sub_slot_bytes;
    st.ssd_read_pages++;
    if (is_ext) {
        st.ext_read_bytes += sub_slot_bytes;
        st.ext_read_pages++;
    }
    st.io_read_ops++;
    return true;
}

bool llama_basinkv::load_sub_slots_batch(int32_t il, std::vector<sub_miss_req> & reqs) {
    const size_t n = reqs.size();
    if (n == 0) return true;
    const size_t slot_sz = sub_slot_bytes;
    scratch_pinned_fds.clear();
    scratch_temp_fds.clear();
    uint64_t ext_bytes_batch = 0;
    uint64_t ext_pages_batch = 0;
    for (size_t i = 0; i < n; ++i) {
        int fd = -1, tmp_fd = -1;
        uint64_t off = 0;
        bool is_ext = false;
        if (!resolve_sub_read(reqs[i].key, fd, off, is_ext, tmp_fd)) {
            for (int pf : scratch_pinned_fds) unpin_ext_fd(pf, false);
            for (int tf : scratch_temp_fds) unpin_ext_fd(tf, true);
            LLAMA_LOG_ERROR("basinkv: resolve_sub_read failed in batch (key=%u sw=%u)\n",
                reqs[i].key, (unsigned) sub_written[size_t(reqs[i].key)]);
            return false;
        }
        reqs[i].fd = fd;
        reqs[i].off = off;
        reqs[i].is_ext = is_ext;
        if (is_ext) {
            if (tmp_fd >= 0) scratch_temp_fds.push_back(tmp_fd);
            else scratch_pinned_fds.push_back(fd);
            ext_bytes_batch += slot_sz;
            ext_pages_batch++;
        }
    }
    auto release_fds = [&]() {
        for (int pf : scratch_pinned_fds) unpin_ext_fd(pf, false);
        for (int tf : scratch_temp_fds) unpin_ext_fd(tf, true);
        scratch_pinned_fds.clear();
        scratch_temp_fds.clear();
    };
    const bool do_coal = (subpage_coalesce_iov > 1);
    if (subpage_sort_offs || do_coal) {
        std::sort(reqs.begin(), reqs.end(), [](const sub_miss_req & a, const sub_miss_req & b) {
            if (a.fd != b.fd) return a.fd < b.fd;
            return a.off < b.off;
        });
    }
#if defined(__linux__)
    if (!ring || n == 1) {
        bool ok = true;
        const double t0 = bkv_now_ms();
        if (io_cb) io_cb(io_cb_user, true);
        for (size_t i = 0; i < n; ++i) {
            if (!bkv_read_all(reqs[i].fd, sub_slot_ptr(reqs[i].slot), slot_sz, reqs[i].off)) {
                ok = false;
                break;
            }
        }
        if (io_cb) io_cb(io_cb_user, false);
        st.io_wait_ms += bkv_now_ms() - t0;
        release_fds();
        if (ok) {
            st.ssd_read_bytes += uint64_t(n) * slot_sz;
            st.ssd_read_pages += uint64_t(n);
            st.ext_read_bytes += ext_bytes_batch;
            st.ext_read_pages += ext_pages_batch;
            st.io_read_ops += uint64_t(n);
        }
        return ok;
    }
    static constexpr int MAX_QD  = 64;
    static constexpr int MAX_IOV = 32;
    struct sqe_run {
        struct iovec iovs[MAX_IOV];
        int          iovcnt = 0;
        int          fd = -1;
        uint64_t     off = 0;
        size_t       bytes = 0;
        bool         in_use = false;
    };
    const int qd = std::min(MAX_QD, std::max(1, subpage_qd));
    const int wait_min = std::min(qd, std::max(1, subpage_wait_min));
    const int max_iov = std::min(MAX_IOV, std::max(1, subpage_coalesce_iov));
    // Build coalesced contiguous runs sharing the same fd (zero gap fill).
    scratch_runs.clear();
    if (scratch_runs.capacity() < n) scratch_runs.reserve(n);
    for (size_t i = 0; i < n; ) {
        int cnt = 1;
        while (i + size_t(cnt) < n && cnt < max_iov &&
               reqs[i + size_t(cnt)].fd == reqs[i].fd &&
               reqs[i + size_t(cnt)].off == reqs[i + size_t(cnt) - 1].off + slot_sz) {
            cnt++;
        }
        scratch_runs.push_back({ i, cnt });
        i += size_t(cnt);
    }

    sqe_run ctxs[MAX_QD];
    int free_ctx[MAX_QD];
    for (int i = 0; i < qd; ++i) free_ctx[i] = i;
    int free_top = qd;

    const double t0 = bkv_now_ms();
    if (kv_ev_cb) kv_ev_cb(io_cb_user, il, 0); // KV_EV_START
    else if (io_cb) io_cb(io_cb_user, true);

    size_t issued = 0, done = 0;
    int inflight = 0;
    uint64_t coalesced = 0;
    bool ok = true;
    bool notified_sub = false;
    const size_t n_runs = scratch_runs.size();
    bool got_first = false;
    double t_first = t0;
    while (done < n_runs) {
        while (inflight < qd && issued < n_runs && free_top > 0) {
            io_uring_sqe * sqe = io_uring_get_sqe(ring);
            if (!sqe) break;
            const int ci = free_ctx[--free_top];
            sqe_run & rc = ctxs[ci];
            const run_desc & rd = scratch_runs[issued];
            rc.iovcnt = rd.cnt;
            rc.fd = reqs[rd.beg].fd;
            rc.off = reqs[rd.beg].off;
            rc.bytes = size_t(rd.cnt) * slot_sz;
            rc.in_use = true;
            for (int k = 0; k < rd.cnt; ++k) {
                rc.iovs[k].iov_base = sub_slot_ptr(reqs[rd.beg + size_t(k)].slot);
                rc.iovs[k].iov_len  = slot_sz;
            }
            if (rd.cnt == 1) {
                io_uring_prep_read(sqe, rc.fd, rc.iovs[0].iov_base, slot_sz, off_t(rc.off));
            } else {
                io_uring_prep_readv(sqe, rc.fd, rc.iovs, rd.cnt, off_t(rc.off));
                coalesced++;
            }
            sqe->user_data = uint64_t(ci);
            issued++;
            inflight++;
        }
        const int want = std::min(wait_min, inflight);
        io_uring_submit_and_wait(ring, want);
        if (!notified_sub && kv_ev_cb) {
            notified_sub = true;
            kv_ev_cb(io_cb_user, il, 1); // KV_EV_SUBMITTED
        }
        if (!got_first) {
            t_first = bkv_now_ms();
            got_first = true;
        }
        io_uring_cqe * cqe;
        unsigned head;
        int cnt = 0;
        io_uring_for_each_cqe(ring, head, cqe) {
            const int ci = int(cqe->user_data);
            const size_t expect = ctxs[ci].bytes;
            if (cqe->res != int(expect)) {
                LLAMA_LOG_ERROR("basinkv: sub4k uring short read %d vs %zu (fd=%d off=%llu cnt=%d)\n",
                    cqe->res, expect, ctxs[ci].fd, (unsigned long long) ctxs[ci].off, ctxs[ci].iovcnt);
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

    const double t_end = bkv_now_ms();
    const double bms = t_end - t0;
    st.io_wait_ms += bms;
    st.io_bursts++;
    st.io_first_cqe_ms += (t_first - t0);
    st.io_rest_ms += (t_end - t_first);
    if (bms > st.io_max_burst_ms) st.io_max_burst_ms = bms;
    st.io_readv_runs += coalesced;
    if (n_runs > st.io_max_runs_burst) st.io_max_runs_burst = n_runs;
    st.ssd_read_bytes += uint64_t(n) * slot_sz;
    st.ssd_read_pages += uint64_t(n);
    st.ext_read_bytes += ext_bytes_batch;
    st.ext_read_pages += ext_pages_batch;
    st.io_read_ops += uint64_t(n_runs);
    st.io_coalesced_runs += coalesced;
    release_fds();
    // Release held Q1 expert demand reads immediately, BEFORE Pass 3 scattered CPU memcpy.
    if (kv_ev_cb) kv_ev_cb(io_cb_user, il, 2); // KV_EV_DONE
    else if (io_cb) io_cb(io_cb_user, false);
    if (const char * dbg = std::getenv("BEL_NEMO_BASINKV_DEBUG"); dbg && std::atoi(dbg) != 0) {
        if (st.io_bursts <= 32 || bms > 2.0) {
            fprintf(stderr, "bkv_burst #%llu: il=%d n=%zu runs=%zu coal=%llu first=%.3fms rest=%.3fms tot=%.3fms\n",
                (unsigned long long) st.io_bursts, il, n, n_runs, (unsigned long long) coalesced,
                t_first - t0, t_end - t_first, bms);
        }
    }
    return ok;
#else
    bool ok = true;
    for (size_t i = 0; i < n; ++i) {
        if (!bkv_read_all(reqs[i].fd, sub_slot_ptr(reqs[i].slot), slot_sz, reqs[i].off)) { ok = false; break; }
    }
    release_fds();
    return ok;
#endif
}

int32_t llama_basinkv::alloc_sub_slot(uint32_t key) {
    // O(1) free-list fast path while cache is warming.
    if (!free_sub_slots.empty()) {
        const int32_t idx = free_sub_slots.back();
        free_sub_slots.pop_back();
        sub_slot_meta & s = sub_slots[size_t(idx)];
        s.key = key;
        s.flags = 4u; // ref=1, dirty=0, pinned=0
        s.freq = 1u;
        sub_dir[size_t(key)] = idx;
        st.io_clock_allocs++;
        st.io_sum_clock_scan += 1;
        if (1 > st.io_max_clock_scan) st.io_max_clock_scan = 1;
        return idx;
    }
    // Bounded sweep: aged frequency-aware clock protects hot anchors against 1-hit scans.
    const int32_t n = ram_sub_slots;
    const int32_t max_unpinned = std::min(n, std::max(16, max_clock_scan));
    uint64_t scan = 0;
    int32_t unpinned_seen = 0;
    int32_t best_clean = -1;
    uint8_t best_clean_freq = 255;
    int32_t best_dirty = -1;
    uint8_t best_dirty_freq = 255;
    for (int32_t step = 0; step < n; ++step) {
        scan++;
        const int32_t idx = clock_hand;
        clock_hand = (clock_hand + 1) % n;
        sub_slot_meta & s = sub_slots[size_t(idx)];
        if (s.pinned()) continue;
        if (s.key == UINT32_MAX) {
            s.key = key;
            s.flags = 4u;
            s.freq = 1u;
            sub_dir[size_t(key)] = idx;
            st.io_clock_allocs++;
            st.io_sum_clock_scan += scan;
            if (scan > st.io_max_clock_scan) st.io_max_clock_scan = scan;
            return idx;
        }
        if (!aged_evict) {
            if (best_clean < 0 && !s.dirty()) best_clean = idx;
            if (best_dirty < 0 && s.dirty()) best_dirty = idx;
            if (!s.ref() && !s.dirty()) {
                best_clean = idx;
                break;
            }
            if (s.ref()) s.set_ref(false);
        } else {
            const bool is_dirty = s.dirty();
            const uint8_t cur_f = s.freq;
            if (!is_dirty && cur_f == 0 && !s.ref()) {
                best_clean = idx;
                break;
            }
            if (!is_dirty) {
                if (best_clean < 0 || cur_f < best_clean_freq) {
                    best_clean = idx;
                    best_clean_freq = cur_f;
                }
            } else {
                if (best_dirty < 0 || cur_f < best_dirty_freq) {
                    best_dirty = idx;
                    best_dirty_freq = cur_f;
                }
            }
            if (s.ref()) {
                s.set_ref(false);
            } else if (s.freq > 0) {
                s.freq--;
            }
        }
        unpinned_seen++;
        if (unpinned_seen >= max_unpinned) {
            break;
        }
    }
    const int32_t victim = (best_clean >= 0) ? best_clean : best_dirty;
    if (victim >= 0) {
        sub_slot_meta & vs = sub_slots[size_t(victim)];
        if (vs.dirty() && !flush_sub_slot(victim)) {
            return -1;
        }
        sub_dir[size_t(vs.key)] = -1;
        st.evictions++;
        vs.key = key;
        vs.flags = 4u;
        vs.freq = 1u;
        sub_dir[size_t(key)] = victim;
        st.io_clock_allocs++;
        st.io_sum_clock_scan += scan;
        if (scan > st.io_max_clock_scan) st.io_max_clock_scan = scan;
        return victim;
    }
    return -1;
}

int32_t llama_basinkv::acquire_subpage(uint32_t key, bool load_from_ssd) {
    int32_t slot = sub_dir[size_t(key)];
    if (slot >= 0) {
        sub_slots[size_t(slot)].touch();
        st.ram_hits++;
        return slot;
    }
    st.ram_misses++;
    slot = alloc_sub_slot(key);
    if (slot < 0) return -1;
    if (load_from_ssd && use_ssd && sub_written[size_t(key)]) {
        if (!load_sub_slot_sync(slot, key)) return -1;
    } else if (!sub_written[size_t(key)]) {
        std::memset(sub_slot_ptr(slot), 0, sub_slot_bytes);
    }
    return slot;
}

void llama_basinkv::flush_all() {
    std::lock_guard<std::mutex> lk(mu);
    release_deferred_pins();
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
    release_deferred_pins();
    const int32_t mi = layer_index(il);
    if (mi < 0 || p0 < 0 || n_tokens <= 0 || p0 + n_tokens > ctx_cap) return false;
    if (kv1k_mode) {
        for (int32_t done = 0; done < n_tokens; ++done) {
            const uint32_t key = make_kv1k_key(mi, p0 + done);
            const int32_t slot = acquire_subpage(key, false);
            if (slot < 0) return false;
            uint8_t * base = sub_slot_ptr(slot);
            std::memcpy(base, k_f16 + size_t(done) * HEAD_DIM, ROW_BYTES);
            std::memcpy(base + 512, v_f16 + size_t(done) * HEAD_DIM, ROW_BYTES);
            sub_slots[size_t(slot)].set_dirty(true);
            sub_written[size_t(key)] = 1;
            st.rows_appended++;
        }
        return true;
    }
    if (kv4k_mode) {
        int32_t done = 0;
        while (done < n_tokens) {
            const int32_t pos = p0 + done;
            const int32_t row_sp4 = pos >> 2;
            const int32_t off_r = pos & 3;
            const int32_t take = std::min(4 - off_r, n_tokens - done);
            const uint32_t key = make_kv4k_key(mi, row_sp4);
            const int32_t slot = acquire_subpage(key, off_r != 0 || take < 4);
            if (slot < 0) return false;
            uint8_t * base = sub_slot_ptr(slot);
            for (int32_t r = 0; r < take; ++r) {
                std::memcpy(base + size_t(off_r + r) * 1024, k_f16 + size_t(done + r) * HEAD_DIM, ROW_BYTES);
                std::memcpy(base + size_t(off_r + r) * 1024 + 512, v_f16 + size_t(done + r) * HEAD_DIM, ROW_BYTES);
            }
            sub_slots[size_t(slot)].set_dirty(true);
            sub_written[size_t(key)] = 1;
            st.rows_appended += uint64_t(take);
            done += take;
        }
        return true;
    }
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
                if (write_gate) write_gate(io_cb_user, true);
                if (io_cb) io_cb(io_cb_user, true);
                const bool ok_k = bkv_write_all(ssd_fd, bulk_io_buf, bytes, k_off);
                std::memcpy(bulk_io_buf, v_f16 + size_t(done) * HEAD_DIM, bytes);
                const bool ok_v = ok_k && bkv_write_all(ssd_fd, bulk_io_buf, bytes, v_off);
                if (io_cb) io_cb(io_cb_user, false);
                if (write_gate) write_gate(io_cb_user, false);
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
    release_deferred_pins();
    const int32_t mi = layer_index(il);
    if (mi < 0 || p0 < 0 || n_tokens <= 0 || p0 + n_tokens > ctx_cap) return false;
    if (kv1k_mode) {
        for (int32_t done = 0; done < n_tokens; ++done) {
            const uint32_t key = make_kv1k_key(mi, p0 + done);
            const int32_t slot = acquire_subpage(key, true);
            if (slot < 0) return false;
            const uint8_t * base = sub_slot_ptr(slot);
            std::memcpy(k_f16 + size_t(done) * HEAD_DIM, base, ROW_BYTES);
            std::memcpy(v_f16 + size_t(done) * HEAD_DIM, base + 512, ROW_BYTES);
        }
        return true;
    }
    if (kv4k_mode) {
        int32_t done = 0;
        while (done < n_tokens) {
            const int32_t pos = p0 + done;
            const int32_t row_sp4 = pos >> 2;
            const int32_t off_r = pos & 3;
            const int32_t take = std::min(4 - off_r, n_tokens - done);
            const uint32_t key = make_kv4k_key(mi, row_sp4);
            const int32_t slot = acquire_subpage(key, true);
            if (slot < 0) return false;
            const uint8_t * base = sub_slot_ptr(slot);
            for (int32_t r = 0; r < take; ++r) {
                std::memcpy(k_f16 + size_t(done + r) * HEAD_DIM, base + size_t(off_r + r) * 1024, ROW_BYTES);
                std::memcpy(v_f16 + size_t(done + r) * HEAD_DIM, base + size_t(off_r + r) * 1024 + 512, ROW_BYTES);
            }
            done += take;
        }
        return true;
    }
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
                bool ok_all = true;
                for (int32_t s = 0; s < sp_cnt && ok_all; ) {
                    const int32_t row_sp = pi * SUBPAGES_PER_PART + sp0 + s;
                    const uint32_t kk = make_sub_key(mi, row_sp, 0);
                    const uint32_t vk = make_sub_key(mi, row_sp, 1);
                    const uint8_t swk = sub_written[size_t(kk)];
                    const uint8_t swv = sub_written[size_t(vk)];
                    if (swk == swv && swk != 0) {
                        int32_t run = 1;
                        int fd_k = -1, tmp_k = -1, fd_v = -1, tmp_v = -1;
                        uint64_t off_k = 0, off_v = 0;
                        bool ext_k = false, ext_v = false;
                        if (swk == 2) {
                            if (!resolve_sub_read(kk, fd_k, off_k, ext_k, tmp_k) ||
                                !resolve_sub_read(vk, fd_v, off_v, ext_v, tmp_v) ||
                                fd_k != fd_v) {
                                if (ext_k) unpin_ext_fd(fd_k, tmp_k >= 0);
                                if (ext_v) unpin_ext_fd(fd_v, tmp_v >= 0);
                                ok_all = false;
                                break;
                            }
                            const int32_t ei = page_ext_idx[size_t(mi) * size_t(n_pages) + size_t(pi)];
                            while (s + run < sp_cnt) {
                                const int32_t nr = pi * SUBPAGES_PER_PART + sp0 + s + run;
                                if (sub_written[size_t(make_sub_key(mi, nr, 0))] != 2 ||
                                    sub_written[size_t(make_sub_key(mi, nr, 1))] != 2) break;
                                const int32_t npi = nr >> 5;
                                if (page_ext_idx[size_t(mi) * size_t(n_pages) + size_t(npi)] != ei) break;
                                run++;
                            }
                        } else {
                            fd_k = fd_v = ssd_fd;
                            off_k = k_off + size_t(s) * SUBPAGE_BYTES;
                            off_v = v_off + size_t(s) * SUBPAGE_BYTES;
                            while (s + run < sp_cnt) {
                                const int32_t nr = pi * SUBPAGES_PER_PART + sp0 + s + run;
                                if (sub_written[size_t(make_sub_key(mi, nr, 0))] != 1 ||
                                    sub_written[size_t(make_sub_key(mi, nr, 1))] != 1) break;
                                run++;
                            }
                        }
                        const size_t rbytes = size_t(run) * SUBPAGE_BYTES;
                        const bool ok_k = bkv_read_all(fd_k, bulk_io_buf, rbytes, off_k);
                        if (ok_k) std::memcpy(k_f16 + size_t(done + s * SUBPAGE_ROWS) * HEAD_DIM, bulk_io_buf, rbytes);
                        const bool ok_v = ok_k && bkv_read_all(fd_v, bulk_io_buf, rbytes, off_v);
                        if (ok_v) std::memcpy(v_f16 + size_t(done + s * SUBPAGE_ROWS) * HEAD_DIM, bulk_io_buf, rbytes);
                        if (ext_k) unpin_ext_fd(fd_k, tmp_k >= 0);
                        if (ext_v) unpin_ext_fd(fd_v, tmp_v >= 0);
                        if (!ok_v) { ok_all = false; break; }
                        if (swk == 2) {
                            st.ext_read_bytes += rbytes * 2;
                            st.ext_read_pages += uint64_t(run) * 2;
                        }
                        st.io_read_ops += 2;
                        s += run;
                    } else {
                        ok_all = read_sub_source(kk, bulk_io_buf);
                        if (ok_all) std::memcpy(k_f16 + size_t(done + s * SUBPAGE_ROWS) * HEAD_DIM, bulk_io_buf, SUBPAGE_BYTES);
                        if (ok_all) ok_all = read_sub_source(vk, bulk_io_buf);
                        if (ok_all) std::memcpy(v_f16 + size_t(done + s * SUBPAGE_ROWS) * HEAD_DIM, bulk_io_buf, SUBPAGE_BYTES);
                        st.io_read_ops += 2;
                        s += 1;
                    }
                }
                if (io_cb) io_cb(io_cb_user, false);
                st.io_wait_ms += bkv_now_ms() - tr0;
                if (!ok_all) {
                    LLAMA_LOG_ERROR("basinkv: sub4k bulk read failed (mi=%d pi=%d errno=%d)\n", mi, pi, errno);
                    return false;
                }
                st.ssd_read_bytes += bytes * 2;
                st.ssd_read_pages += uint64_t(sp_cnt) * 2;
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
    if (kv1k_mode) {
        const uint32_t key = make_kv1k_key(mi, pos);
        const int32_t slot = acquire_subpage(key, false);
        if (slot < 0) return false;
        uint8_t * base = sub_slot_ptr(slot);
        std::memcpy(base, k_row, ROW_BYTES);
        std::memcpy(base + 512, v_row, ROW_BYTES);
        sub_slots[size_t(slot)].set_dirty(true);
        sub_written[size_t(key)] = 1;
        st.rows_appended++;
        return true;
    }
    if (kv4k_mode) {
        const int32_t row_sp4 = pos >> 2;
        const int32_t off_r = pos & 3;
        const uint32_t key = make_kv4k_key(mi, row_sp4);
        const int32_t slot = acquire_subpage(key, off_r != 0);
        if (slot < 0) return false;
        uint8_t * base = sub_slot_ptr(slot);
        std::memcpy(base + size_t(off_r) * 1024, k_row, ROW_BYTES);
        std::memcpy(base + size_t(off_r) * 1024 + 512, v_row, ROW_BYTES);
        sub_slots[size_t(slot)].set_dirty(true);
        sub_written[size_t(key)] = 1;
        st.rows_appended++;
        return true;
    }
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
                                   uint16_t * dst_k, uint16_t * dst_v, const uint16_t * mask_f16,
                                   bool mask_indexed) {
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
        int32_t out_n = 0;
        for (int32_t i = 0; i < count; ++i) {
            if (i + 4 < count) {
                const int32_t ppos = idxs ? idxs[i + 4] : (i + 4);
                const uint16_t pm = mask_f16 ? mask_f16[mask_indexed ? (i + 4) : ppos] : uint16_t(0);
                if (ppos >= 0 && ppos < n_vis && ppos < ctx_cap && bkv_f16_is_finite(pm)) {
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
                continue;
            }
            if (mask_f16) {
                const uint16_t m = mask_f16[mask_indexed ? i : pos];
                if (!bkv_f16_is_finite(m)) {
                    continue;
                }
                if (!bkv_f16_is_zero(m)) {
                    LLAMA_LOG_ERROR("basinkv: non-zero finite attention bias unsupported in gather path\n");
                    return -1;
                }
            }
            const int32_t pi = pos >> 8; // PAGE_TOKENS == 256
            const int32_t off_in_page = pos & 255;
            const int32_t slot = dir_row[pi];
            if (slot < 0) {
                continue;
            }
            const uint8_t * base = slot_ptr(slot);
            std::memcpy(dst_k + size_t(out_n) * HEAD_DIM,
                        base + size_t(off_in_page) * ROW_BYTES, ROW_BYTES);
            std::memcpy(dst_v + size_t(out_n) * HEAD_DIM,
                        base + PART_PAGE_BYTES + size_t(off_in_page) * ROW_BYTES, ROW_BYTES);
            out_n++;
        }
        st.ram_hits += uint64_t(out_n);
        st.rows_gathered += uint64_t(out_n);
        st.gather_ms += bkv_now_ms() - t0;
        return out_n;
    }

    // SSD-backed exact 1 KiB row path: 1 [K:512B, V:512B] slot per row, zero neighbor amplification.
    if (kv1k_mode) {
        scratch_pinned.clear();
        scratch_sub_reqs.clear();
        scratch_k_slots.resize(size_t(count));
        scratch_v_slots.resize(size_t(count));
        int32_t valid_cnt = 0;
        for (int32_t i = 0; i < count; ++i) {
            const int32_t pos = idxs ? idxs[i] : i;
            if (pos < 0 || pos >= n_vis || pos >= ctx_cap) { scratch_k_slots[size_t(i)] = -1; continue; }
            if (mask_f16) {
                const uint16_t m = mask_f16[mask_indexed ? i : pos];
                if (!bkv_f16_is_finite(m)) { scratch_k_slots[size_t(i)] = -1; continue; }
                if (!bkv_f16_is_zero(m)) {
                    for (int32_t ps : scratch_pinned) sub_slots[size_t(ps)].set_pinned(false);
                    LLAMA_LOG_ERROR("basinkv: non-zero finite attention bias unsupported in kv1k gather\n");
                    return -1;
                }
            }
            valid_cnt++;
            const uint32_t key = make_kv1k_key(mi, pos);
            const int32_t s = sub_dir[size_t(key)];
            scratch_k_slots[size_t(i)] = s;
            if (s >= 0) {
                if (!sub_slots[size_t(s)].pinned()) {
                    sub_slots[size_t(s)].set_pinned(true);
                    sub_slots[size_t(s)].touch();
                    scratch_pinned.push_back(s);
                }
                st.row_hits++;
            } else {
                st.row_misses++;
            }
        }
        for (int32_t i = 0; i < count; ++i) {
            const int32_t pos = idxs ? idxs[i] : i;
            if (pos < 0 || pos >= n_vis || pos >= ctx_cap) continue;
            if (mask_f16 && !bkv_f16_is_finite(mask_f16[mask_indexed ? i : pos])) continue;
            int32_t s = scratch_k_slots[size_t(i)];
            if (s < 0) {
                const uint32_t key = make_kv1k_key(mi, pos);
                s = sub_dir[size_t(key)];
                if (s < 0) {
                    st.ram_misses++;
                    s = alloc_sub_slot(key);
                    if (s < 0) {
                        for (int32_t ps : scratch_pinned) sub_slots[size_t(ps)].set_pinned(false);
                        return -1;
                    }
                    sub_slots[size_t(s)].set_pinned(true);
                    scratch_pinned.push_back(s);
                    if (sub_written[size_t(key)]) scratch_sub_reqs.push_back({ kv1k_file_off(key), s, key });
                    else std::memset(sub_slot_ptr(s), 0, 1024);
                }
                scratch_k_slots[size_t(i)] = s;
            } else {
                st.ram_hits++;
            }
        }
        st.logical_req_bytes += uint64_t(valid_cnt) * ROW_BYTES * 2;
        if (!scratch_sub_reqs.empty()) {
            if (!load_sub_slots_batch(il, scratch_sub_reqs)) {
                for (int32_t ps : scratch_pinned) sub_slots[size_t(ps)].set_pinned(false);
                return -1;
            }
        } else if (kv_ev_cb) {
            kv_ev_cb(io_cb_user, il, 3);
        }
        const double tc0 = bkv_now_ms();
        int32_t out_n = 0;
        for (int32_t i = 0; i < count; ++i) {
            const int32_t s = scratch_k_slots[size_t(i)];
            if (s < 0) continue;
            const uint8_t * base = sub_slot_ptr(s);
            std::memcpy(dst_k + size_t(out_n) * HEAD_DIM, base, ROW_BYTES);
            std::memcpy(dst_v + size_t(out_n) * HEAD_DIM, base + 512, ROW_BYTES);
            out_n++;
        }
        st.cpu_copy_ms += bkv_now_ms() - tc0;
        for (int32_t ps : scratch_pinned) sub_slots[size_t(ps)].set_pinned(false);
        st.rows_gathered += uint64_t(out_n);
        st.gather_ms += bkv_now_ms() - t0;
        return out_n;
    }

    // SSD-backed interleaved kv4k path: 1 4 KiB slot/read per missed row (4 interleaved [K,V] rows per 4 KiB).
    if (kv4k_mode) {
        scratch_pinned.clear();
        scratch_sub_reqs.clear();
        scratch_k_slots.resize(size_t(count));
        scratch_v_slots.resize(size_t(count));
        int32_t valid_cnt = 0;
        for (int32_t i = 0; i < count; ++i) {
            const int32_t pos = idxs ? idxs[i] : i;
            if (pos < 0 || pos >= n_vis || pos >= ctx_cap) { scratch_k_slots[size_t(i)] = -1; continue; }
            if (mask_f16) {
                const uint16_t m = mask_f16[mask_indexed ? i : pos];
                if (!bkv_f16_is_finite(m)) { scratch_k_slots[size_t(i)] = -1; continue; }
                if (!bkv_f16_is_zero(m)) {
                    for (int32_t ps : scratch_pinned) sub_slots[size_t(ps)].set_pinned(false);
                    LLAMA_LOG_ERROR("basinkv: non-zero finite attention bias unsupported in kv4k gather\n");
                    return -1;
                }
            }
            valid_cnt++;
            const uint32_t key = make_kv4k_key(mi, pos >> 2);
            const int32_t s = sub_dir[size_t(key)];
            scratch_k_slots[size_t(i)] = s;
            if (s >= 0) {
                if (!sub_slots[size_t(s)].pinned()) {
                    sub_slots[size_t(s)].set_pinned(true);
                    sub_slots[size_t(s)].touch();
                    scratch_pinned.push_back(s);
                }
                st.row_hits++;
            } else {
                st.row_misses++;
            }
        }
        for (int32_t i = 0; i < count; ++i) {
            const int32_t pos = idxs ? idxs[i] : i;
            if (pos < 0 || pos >= n_vis || pos >= ctx_cap) continue;
            if (mask_f16 && !bkv_f16_is_finite(mask_f16[mask_indexed ? i : pos])) continue;
            int32_t s = scratch_k_slots[size_t(i)];
            if (s < 0) {
                const uint32_t key = make_kv4k_key(mi, pos >> 2);
                s = sub_dir[size_t(key)];
                if (s < 0) {
                    st.ram_misses++;
                    s = alloc_sub_slot(key);
                    if (s < 0) {
                        for (int32_t ps : scratch_pinned) sub_slots[size_t(ps)].set_pinned(false);
                        return -1;
                    }
                    sub_slots[size_t(s)].set_pinned(true);
                    scratch_pinned.push_back(s);
                    if (sub_written[size_t(key)]) scratch_sub_reqs.push_back({ kv4k_file_off(key), s, key });
                    else std::memset(sub_slot_ptr(s), 0, SUBPAGE_BYTES);
                }
                scratch_k_slots[size_t(i)] = s;
            } else {
                st.ram_hits++;
            }
        }
        st.logical_req_bytes += uint64_t(valid_cnt) * ROW_BYTES * 2;
        if (!scratch_sub_reqs.empty()) {
            if (!load_sub_slots_batch(il, scratch_sub_reqs)) {
                for (int32_t ps : scratch_pinned) sub_slots[size_t(ps)].set_pinned(false);
                return -1;
            }
        } else if (kv_ev_cb) {
            kv_ev_cb(io_cb_user, il, 3);
        }
        const double tc0 = bkv_now_ms();
        int32_t out_n = 0;
        for (int32_t i = 0; i < count; ++i) {
            const int32_t s = scratch_k_slots[size_t(i)];
            if (s < 0) continue;
            const int32_t pos = idxs ? idxs[i] : i;
            const uint8_t * base = sub_slot_ptr(s) + size_t(pos & 3) * 1024;
            std::memcpy(dst_k + size_t(out_n) * HEAD_DIM, base, ROW_BYTES);
            std::memcpy(dst_v + size_t(out_n) * HEAD_DIM, base + 512, ROW_BYTES);
            out_n++;
        }
        st.cpu_copy_ms += bkv_now_ms() - tc0;
        for (int32_t ps : scratch_pinned) sub_slots[size_t(ps)].set_pinned(false);
        st.rows_gathered += uint64_t(out_n);
        st.gather_ms += bkv_now_ms() - t0;
        return out_n;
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
        int32_t valid_cnt = 0;

        // Pass 1: pin all already-resident K/V sub-pages before any eviction can occur.
        for (int32_t i = 0; i < count; ++i) {
            const int32_t pos = idxs ? idxs[i] : i;
            if (pos < 0 || pos >= n_vis || pos >= ctx_cap) {
                scratch_k_slots[size_t(i)] = -1;
                scratch_v_slots[size_t(i)] = -1;
                continue;
            }
            if (mask_f16) {
                const uint16_t m = mask_f16[mask_indexed ? i : pos];
                if (!bkv_f16_is_finite(m)) {
                    scratch_k_slots[size_t(i)] = -1;
                    scratch_v_slots[size_t(i)] = -1;
                    continue;
                }
                if (!bkv_f16_is_zero(m)) {
                    for (int32_t ps : scratch_pinned) sub_slots[size_t(ps)].set_pinned(false);
                    LLAMA_LOG_ERROR("basinkv: non-zero finite attention bias unsupported in gather path\n");
                    return -1;
                }
            }
            valid_cnt++;
            const int32_t row_sp = pos >> 3;
            const uint32_t kk = make_sub_key(mi, row_sp, 0);
            const uint32_t vk = make_sub_key(mi, row_sp, 1);
            const int32_t ks = sub_dir[size_t(kk)];
            const int32_t vs = sub_dir[size_t(vk)];
            scratch_k_slots[size_t(i)] = ks;
            scratch_v_slots[size_t(i)] = vs;
            if (ks >= 0 && !sub_slots[size_t(ks)].pinned()) {
                sub_slots[size_t(ks)].set_pinned(true);
                sub_slots[size_t(ks)].touch();
                scratch_pinned.push_back(ks);
            }
            if (vs >= 0 && !sub_slots[size_t(vs)].pinned()) {
                sub_slots[size_t(vs)].set_pinned(true);
                sub_slots[size_t(vs)].touch();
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
            if (mask_f16 && !bkv_f16_is_finite(mask_f16[mask_indexed ? i : pos])) continue;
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
                if (exact_log_miss && sub_written[size_t(kk)] && sub_dir[size_t(kk)] == ks && !scratch_v_seen[size_t(i)]) {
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
                if (exact_log_miss && sub_written[size_t(vk)] && sub_dir[size_t(vk)] == vs && !scratch_v_seen[size_t(i)]) {
                    scratch_k_seen.push_back((uint32_t(pos) << 1) | 1u);
                }
            } else {
                st.ram_hits++;
            }
        }

        if (exact_log_miss && !scratch_k_seen.empty()) {
            std::sort(scratch_k_seen.begin(), scratch_k_seen.end());
            const size_t uniq = size_t(std::unique(scratch_k_seen.begin(), scratch_k_seen.end()) - scratch_k_seen.begin());
            st.logical_miss_bytes += uint64_t(uniq) * ROW_BYTES;
        }
        st.logical_req_bytes += uint64_t(valid_cnt) * ROW_BYTES * 2;

        if (!scratch_sub_reqs.empty()) {
            if (!load_sub_slots_batch(il, scratch_sub_reqs)) {
                for (int32_t ps : scratch_pinned) sub_slots[size_t(ps)].set_pinned(false);
                return -1;
            }
        } else if (kv_ev_cb) {
            kv_ev_cb(io_cb_user, il, 3); // KV_EV_NO_MISS: release Q1 immediately before memcpy
        }

        const double tc0 = bkv_now_ms();
        int32_t out_n = 0;
        for (int32_t i = 0; i < count; ++i) {
            if (i + 4 < count) {
                const int32_t pks = scratch_k_slots[size_t(i + 4)];
                const int32_t pvs = scratch_v_slots[size_t(i + 4)];
                const int32_t ppos = idxs ? idxs[i + 4] : (i + 4);
                const size_t poff = size_t(ppos & 7) * ROW_BYTES;
                if (pks >= 0) __builtin_prefetch(sub_slot_ptr(pks) + poff, 0, 1);
                if (pvs >= 0) __builtin_prefetch(sub_slot_ptr(pvs) + poff, 0, 1);
            }
            const int32_t ks = scratch_k_slots[size_t(i)];
            const int32_t vs = scratch_v_slots[size_t(i)];
            if (ks < 0 || vs < 0) {
                continue;
            }
            const int32_t pos = idxs ? idxs[i] : i;
            const int32_t off_in_sp = pos & 7;
            std::memcpy(dst_k + size_t(out_n) * HEAD_DIM,
                        sub_slot_ptr(ks) + size_t(off_in_sp) * ROW_BYTES, ROW_BYTES);
            std::memcpy(dst_v + size_t(out_n) * HEAD_DIM,
                        sub_slot_ptr(vs) + size_t(off_in_sp) * ROW_BYTES, ROW_BYTES);
            out_n++;
        }
        st.cpu_copy_ms += bkv_now_ms() - tc0;
        for (int32_t ps : scratch_pinned) {
            sub_slots[size_t(ps)].set_pinned(false);
        }
        st.rows_gathered += uint64_t(out_n);
        st.gather_ms += bkv_now_ms() - t0;
        return out_n;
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
        if (mask_f16) {
            const uint16_t m = mask_f16[mask_indexed ? i : pos];
            if (!bkv_f16_is_finite(m)) {
                scratch_page_ids[size_t(i)] = -1;
                continue;
            }
            if (!bkv_f16_is_zero(m)) {
                for (int32_t ps : scratch_pinned) slots[size_t(ps)].pinned = false;
                LLAMA_LOG_ERROR("basinkv: non-zero finite attention bias unsupported in gather path\n");
                return -1;
            }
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
        const int32_t pi = scratch_page_ids[size_t(i)];
        if (pi < 0) {
            continue;
        }
        const int32_t pos = idxs ? idxs[i] : i;
        const int32_t off_in_page = pos % PAGE_TOKENS;
        const int32_t slot = dir[dir_base + size_t(pi)];
        const uint8_t * base = slot_ptr(slot);
        std::memcpy(dst_k + size_t(out_n) * HEAD_DIM,
                    base + size_t(off_in_page) * ROW_BYTES, ROW_BYTES);
        std::memcpy(dst_v + size_t(out_n) * HEAD_DIM,
                    base + PART_PAGE_BYTES + size_t(off_in_page) * ROW_BYTES, ROW_BYTES);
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

int32_t llama_basinkv::decode_append_gather_sub_zc_cb(
        void * self_void, int32_t il, int32_t slot, int32_t n_kv,
        const float * k_cur_f32, const float * v_cur_f32,
        const int32_t * idxs, int32_t n_idxs, const uint16_t * mask_f16, int32_t mask_indexed,
        const uint32_t ** out_k_refs, const uint32_t ** out_v_refs,
        uint64_t * out_pool_dev_base, void ** out_ev_slot) {
    auto * self = static_cast<llama_basinkv *>(self_void);
    if (self && !self->drain_hot()) return -1;
    if (!self || !self->sub_zc_enabled || !k_cur_f32 || !v_cur_f32 ||
        !out_k_refs || !out_v_refs || !out_pool_dev_base) return -1;
    // Wait for prior GPU sub4k-ZC kernel (already finished ~6 ms ago) and unpin its slots.
    {
        std::lock_guard<std::mutex> lk(self->mu);
        self->release_deferred_pins();
    }
    uint16_t k16[HEAD_DIM];
    uint16_t v16[HEAD_DIM];
    for (int32_t d = 0; d < HEAD_DIM; ++d) {
        k16[d] = bkv_f32_to_f16(k_cur_f32[d]);
        v16[d] = bkv_f32_to_f16(v_cur_f32[d]);
    }
    if (!self->append_row(il, slot, k16, v16)) return -1;

    const double t0 = bkv_now_ms();
    std::lock_guard<std::mutex> lk(self->mu);
    const int32_t mi = self->layer_index(il);
    if (mi < 0 || n_kv <= 0) return -1;
    const int32_t count = idxs ? std::min(n_idxs, n_kv) : std::min(n_kv, self->topk_cap);
    if (count > self->topk_cap) return -1;

    self->scratch_pinned.clear();
    self->scratch_sub_reqs.clear();
    self->scratch_k_slots.resize(size_t(count));
    self->scratch_v_slots.resize(size_t(count));
    self->scratch_v_seen.clear();
    self->scratch_v_seen.resize(size_t(count), 0);

    // Pass 1: pin resident K/V sub-pages before any eviction can occur.
    if (self->kv1k_mode) {
        for (int32_t i = 0; i < count; ++i) {
            const int32_t p = idxs ? idxs[i] : i;
            if (p < 0 || p >= n_kv || p >= self->ctx_cap) { self->scratch_k_slots[size_t(i)] = -1; continue; }
            if (mask_f16) {
                const uint16_t m = mask_f16[mask_indexed ? i : p];
                if (!bkv_f16_is_finite(m)) { self->scratch_k_slots[size_t(i)] = -1; continue; }
                if (!bkv_f16_is_zero(m)) {
                    for (int32_t ps : self->scratch_pinned) self->sub_slots[size_t(ps)].set_pinned(false);
                    LLAMA_LOG_ERROR("basinkv: non-zero finite attention bias unsupported in kv1k sub_zc\n");
                    return -1;
                }
            }
            const uint32_t key = self->make_kv1k_key(mi, p);
            const int32_t s = self->sub_dir[size_t(key)];
            self->scratch_k_slots[size_t(i)] = s;
            if (s >= 0) {
                if (!self->sub_slots[size_t(s)].pinned()) {
                    self->sub_slots[size_t(s)].set_pinned(true);
                    self->sub_slots[size_t(s)].touch();
                    self->scratch_pinned.push_back(s);
                }
                self->st.row_hits++;
            } else {
                self->st.row_misses++;
            }
        }
        for (int32_t i = 0; i < count; ++i) {
            const int32_t p = idxs ? idxs[i] : i;
            if (p < 0 || p >= n_kv || p >= self->ctx_cap) continue;
            if (mask_f16 && !bkv_f16_is_finite(mask_f16[mask_indexed ? i : p])) continue;
            int32_t s = self->scratch_k_slots[size_t(i)];
            if (s < 0) {
                const uint32_t key = self->make_kv1k_key(mi, p);
                s = self->sub_dir[size_t(key)];
                if (s < 0) {
                    self->st.ram_misses++;
                    s = self->alloc_sub_slot(key);
                    if (s < 0) {
                        for (int32_t ps : self->scratch_pinned) self->sub_slots[size_t(ps)].set_pinned(false);
                        return -1;
                    }
                    self->sub_slots[size_t(s)].set_pinned(true);
                    self->scratch_pinned.push_back(s);
                    if (self->sub_written[size_t(key)]) self->scratch_sub_reqs.push_back({ self->kv1k_file_off(key), s, key });
                    else std::memset(self->sub_slot_ptr(s), 0, 1024);
                }
                self->scratch_k_slots[size_t(i)] = s;
            } else {
                self->st.ram_hits++;
            }
        }
        if (!self->scratch_sub_reqs.empty()) {
            if (!self->load_sub_slots_batch(il, self->scratch_sub_reqs)) {
                for (int32_t ps : self->scratch_pinned) self->sub_slots[size_t(ps)].set_pinned(false);
                return -1;
            }
        } else if (self->kv_ev_cb) {
            self->kv_ev_cb(self->io_cb_user, il, 3);
        }
        const double tc0 = bkv_now_ms();
        int32_t out_n = 0;
        for (int32_t i = 0; i < count; ++i) {
            const int32_t s = self->scratch_k_slots[size_t(i)];
            if (s < 0) continue;
            self->h_sub_refs_k[size_t(out_n)] = uint32_t(s) << 1;
            self->h_sub_refs_v[size_t(out_n)] = (uint32_t(s) << 1) | 1u;
            out_n++;
        }
        self->st.cpu_copy_ms += bkv_now_ms() - tc0;
        if (out_n == 0) {
            for (int32_t ps : self->scratch_pinned) self->sub_slots[size_t(ps)].set_pinned(false);
            self->scratch_pinned.clear();
            self->deferred_pinned.clear();
            if (out_ev_slot) { self->sub_zc_ev_pending = false; *out_ev_slot = nullptr; }
        } else {
            self->deferred_pinned.swap(self->scratch_pinned);
            if (out_ev_slot) { self->sub_zc_ev_pending = true; *out_ev_slot = &self->sub_zc_ev; }
        }
        self->st.rows_gathered += uint64_t(out_n);
        self->st.gather_ms += bkv_now_ms() - t0;
        *out_k_refs = self->h_sub_refs_k;
        *out_v_refs = self->h_sub_refs_v;
        *out_pool_dev_base = reinterpret_cast<uint64_t>(self->pool_dev_base);
        return out_n;
    }

    if (self->kv4k_mode) {
        for (int32_t i = 0; i < count; ++i) {
            const int32_t p = idxs ? idxs[i] : i;
            if (p < 0 || p >= n_kv || p >= self->ctx_cap) { self->scratch_k_slots[size_t(i)] = -1; continue; }
            if (mask_f16) {
                const uint16_t m = mask_f16[mask_indexed ? i : p];
                if (!bkv_f16_is_finite(m)) { self->scratch_k_slots[size_t(i)] = -1; continue; }
                if (!bkv_f16_is_zero(m)) {
                    for (int32_t ps : self->scratch_pinned) self->sub_slots[size_t(ps)].set_pinned(false);
                    LLAMA_LOG_ERROR("basinkv: non-zero finite attention bias unsupported in kv4k sub_zc\n");
                    return -1;
                }
            }
            const uint32_t key = self->make_kv4k_key(mi, p >> 2);
            const int32_t s = self->sub_dir[size_t(key)];
            self->scratch_k_slots[size_t(i)] = s;
            if (s >= 0) {
                if (!self->sub_slots[size_t(s)].pinned()) {
                    self->sub_slots[size_t(s)].set_pinned(true);
                    self->sub_slots[size_t(s)].touch();
                    self->scratch_pinned.push_back(s);
                }
                self->st.row_hits++;
            } else {
                self->st.row_misses++;
            }
        }
        for (int32_t i = 0; i < count; ++i) {
            const int32_t p = idxs ? idxs[i] : i;
            if (p < 0 || p >= n_kv || p >= self->ctx_cap) continue;
            if (mask_f16 && !bkv_f16_is_finite(mask_f16[mask_indexed ? i : p])) continue;
            int32_t s = self->scratch_k_slots[size_t(i)];
            if (s < 0) {
                const uint32_t key = self->make_kv4k_key(mi, p >> 2);
                s = self->sub_dir[size_t(key)];
                if (s < 0) {
                    self->st.ram_misses++;
                    s = self->alloc_sub_slot(key);
                    if (s < 0) {
                        for (int32_t ps : self->scratch_pinned) self->sub_slots[size_t(ps)].set_pinned(false);
                        return -1;
                    }
                    self->sub_slots[size_t(s)].set_pinned(true);
                    self->scratch_pinned.push_back(s);
                    if (self->sub_written[size_t(key)]) self->scratch_sub_reqs.push_back({ self->kv4k_file_off(key), s, key });
                    else std::memset(self->sub_slot_ptr(s), 0, SUBPAGE_BYTES);
                }
                self->scratch_k_slots[size_t(i)] = s;
            } else {
                self->st.ram_hits++;
            }
        }
        if (!self->scratch_sub_reqs.empty()) {
            if (!self->load_sub_slots_batch(il, self->scratch_sub_reqs)) {
                for (int32_t ps : self->scratch_pinned) self->sub_slots[size_t(ps)].set_pinned(false);
                return -1;
            }
        } else if (self->kv_ev_cb) {
            self->kv_ev_cb(self->io_cb_user, il, 3);
        }
        const double tc0 = bkv_now_ms();
        int32_t out_n = 0;
        for (int32_t i = 0; i < count; ++i) {
            const int32_t s = self->scratch_k_slots[size_t(i)];
            if (s < 0) continue;
            const int32_t p = idxs ? idxs[i] : i;
            const uint32_t r2 = uint32_t((p & 3) * 2);
            self->h_sub_refs_k[size_t(out_n)] = (uint32_t(s) << 3) | r2;
            self->h_sub_refs_v[size_t(out_n)] = (uint32_t(s) << 3) | (r2 + 1u);
            out_n++;
        }
        self->st.cpu_copy_ms += bkv_now_ms() - tc0;
        if (out_n == 0) {
            for (int32_t ps : self->scratch_pinned) self->sub_slots[size_t(ps)].set_pinned(false);
            self->scratch_pinned.clear();
            self->deferred_pinned.clear();
            if (out_ev_slot) { self->sub_zc_ev_pending = false; *out_ev_slot = nullptr; }
        } else {
            self->deferred_pinned.swap(self->scratch_pinned);
            if (out_ev_slot) { self->sub_zc_ev_pending = true; *out_ev_slot = &self->sub_zc_ev; }
        }
        self->st.rows_gathered += uint64_t(out_n);
        self->st.gather_ms += bkv_now_ms() - t0;
        *out_k_refs = self->h_sub_refs_k;
        *out_v_refs = self->h_sub_refs_v;
        *out_pool_dev_base = reinterpret_cast<uint64_t>(self->pool_dev_base);
        return out_n;
    }

    for (int32_t i = 0; i < count; ++i) {
        const int32_t p = idxs ? idxs[i] : i;
        if (p < 0 || p >= n_kv || p >= self->ctx_cap) {
            self->scratch_k_slots[size_t(i)] = -1;
            self->scratch_v_slots[size_t(i)] = -1;
            continue;
        }
        if (mask_f16) {
            const uint16_t m = mask_f16[mask_indexed ? i : p];
            if (!bkv_f16_is_finite(m)) {
                self->scratch_k_slots[size_t(i)] = -1;
                self->scratch_v_slots[size_t(i)] = -1;
                continue;
            }
            if (!bkv_f16_is_zero(m)) {
                for (int32_t ps : self->scratch_pinned) self->sub_slots[size_t(ps)].set_pinned(false);
                LLAMA_LOG_ERROR("basinkv: non-zero finite attention bias unsupported in sub_zc path\n");
                return -1;
            }
        }
        const int32_t row_sp = p >> 3;
        const uint32_t kk = self->make_sub_key(mi, row_sp, 0);
        const uint32_t vk = self->make_sub_key(mi, row_sp, 1);
        const int32_t ks = self->sub_dir[size_t(kk)];
        const int32_t vs = self->sub_dir[size_t(vk)];
        self->scratch_k_slots[size_t(i)] = ks;
        self->scratch_v_slots[size_t(i)] = vs;
        if (ks >= 0 && !self->sub_slots[size_t(ks)].pinned()) {
            self->sub_slots[size_t(ks)].set_pinned(true);
            self->sub_slots[size_t(ks)].touch();
            self->scratch_pinned.push_back(ks);
        }
        if (vs >= 0 && !self->sub_slots[size_t(vs)].pinned()) {
            self->sub_slots[size_t(vs)].set_pinned(true);
            self->sub_slots[size_t(vs)].touch();
            self->scratch_pinned.push_back(vs);
        }
        if (ks >= 0 && vs >= 0) {
            self->scratch_v_seen[size_t(i)] = 1;
            self->st.row_hits++;
        } else {
            self->st.row_misses++;
        }
    }

    // Pass 2: allocate missing sub-pages and queue 4 KiB SSD reads.
    for (int32_t i = 0; i < count; ++i) {
        const int32_t p = idxs ? idxs[i] : i;
        if (p < 0 || p >= n_kv || p >= self->ctx_cap) continue;
        if (mask_f16 && !bkv_f16_is_finite(mask_f16[mask_indexed ? i : p])) continue;
        const int32_t row_sp = p >> 3;
        const uint32_t kk = self->make_sub_key(mi, row_sp, 0);
        const uint32_t vk = self->make_sub_key(mi, row_sp, 1);
        int32_t ks = self->scratch_k_slots[size_t(i)];
        int32_t vs = self->scratch_v_slots[size_t(i)];
        if (ks < 0) {
            ks = self->sub_dir[size_t(kk)];
            if (ks < 0) {
                self->st.ram_misses++;
                ks = self->alloc_sub_slot(kk);
                if (ks < 0) {
                    for (int32_t ps : self->scratch_pinned) self->sub_slots[size_t(ps)].set_pinned(false);
                    return -1;
                }
                self->sub_slots[size_t(ks)].set_pinned(true);
                self->scratch_pinned.push_back(ks);
                if (self->sub_written[size_t(kk)]) {
                    self->scratch_sub_reqs.push_back({ self->sub_file_off(kk), ks, kk });
                } else {
                    std::memset(self->sub_slot_ptr(ks), 0, SUBPAGE_BYTES);
                }
            }
            self->scratch_k_slots[size_t(i)] = ks;
        } else {
            self->st.ram_hits++;
        }
        if (vs < 0) {
            vs = self->sub_dir[size_t(vk)];
            if (vs < 0) {
                self->st.ram_misses++;
                vs = self->alloc_sub_slot(vk);
                if (vs < 0) {
                    for (int32_t ps : self->scratch_pinned) self->sub_slots[size_t(ps)].set_pinned(false);
                    return -1;
                }
                self->sub_slots[size_t(vs)].set_pinned(true);
                self->scratch_pinned.push_back(vs);
                if (self->sub_written[size_t(vk)]) {
                    self->scratch_sub_reqs.push_back({ self->sub_file_off(vk), vs, vk });
                } else {
                    std::memset(self->sub_slot_ptr(vs), 0, SUBPAGE_BYTES);
                }
            }
            self->scratch_v_slots[size_t(i)] = vs;
        } else {
            self->st.ram_hits++;
        }
    }

    if (!self->scratch_sub_reqs.empty()) {
        if (!self->load_sub_slots_batch(il, self->scratch_sub_reqs)) {
            for (int32_t ps : self->scratch_pinned) self->sub_slots[size_t(ps)].set_pinned(false);
            return -1;
        }
    } else if (self->kv_ev_cb) {
        self->kv_ev_cb(self->io_cb_user, il, 3); // KV_EV_NO_MISS
    }

    // Write compact packed ref table for valid unmasked rows only.
    const double tc0 = bkv_now_ms();
    int32_t out_n = 0;
    for (int32_t i = 0; i < count; ++i) {
        const int32_t ks = self->scratch_k_slots[size_t(i)];
        const int32_t vs = self->scratch_v_slots[size_t(i)];
        if (ks < 0 || vs < 0) {
            continue;
        }
        const int32_t p = idxs ? idxs[i] : i;
        const uint32_t off_in_sp = uint32_t(p & 7);
        self->h_sub_refs_k[size_t(out_n)] = (uint32_t(ks) << 3) | off_in_sp;
        self->h_sub_refs_v[size_t(out_n)] = (uint32_t(vs) << 3) | off_in_sp;
        out_n++;
    }
    self->st.cpu_copy_ms += bkv_now_ms() - tc0;
    if (out_n == 0) {
        for (int32_t ps : self->scratch_pinned) self->sub_slots[size_t(ps)].set_pinned(false);
        self->scratch_pinned.clear();
        self->deferred_pinned.clear();
        if (out_ev_slot) {
            self->sub_zc_ev_pending = false;
            *out_ev_slot = nullptr;
        }
    } else {
        // Keep referenced slots pinned until GPU kernel completes (event recorded by CUDA op).
        self->deferred_pinned.swap(self->scratch_pinned);
        if (out_ev_slot) {
            self->sub_zc_ev_pending = true;
            *out_ev_slot = &self->sub_zc_ev;
        }
    }
    self->st.rows_gathered += uint64_t(out_n);
    self->st.gather_ms += bkv_now_ms() - t0;
    *out_k_refs = self->h_sub_refs_k;
    *out_v_refs = self->h_sub_refs_v;
    *out_pool_dev_base = reinterpret_cast<uint64_t>(self->pool_dev_base);
    return out_n;
}

const llama_basinkv::sub_zc_mt_cbs * llama_basinkv::get_sub_zc_mt_cbs() {
    static const sub_zc_mt_cbs cbs = {
        &llama_basinkv::decode_append_gather_sub_zc_mt_cb,
        &llama_basinkv::decode_append_gather_sub_zc_cb,
    };
    return &cbs;
}

int32_t llama_basinkv::decode_append_gather_sub_zc_mt_cb(
        void * self_void, int32_t il, int32_t n_tok, const int32_t * slots_in, int32_t n_kv,
        const float * k_cur_f32, const float * v_cur_f32,
        const int32_t * idxs, int32_t n_idxs, const uint16_t * mask_f16, int32_t mask_indexed,
        int32_t * out_n_rows, const uint32_t ** out_k_refs, const uint32_t ** out_v_refs,
        uint64_t * out_pool_dev_base, void ** out_ev_slot) {
    auto * self = static_cast<llama_basinkv *>(self_void);
    if (self && !self->drain_hot()) return -1;
    if (!self || !self->sub_zc_enabled || n_tok <= 0 || n_tok > 512 || !slots_in ||
        !k_cur_f32 || !v_cur_f32 || !out_n_rows || !out_k_refs || !out_v_refs || !out_pool_dev_base) return -1;
    {
        std::lock_guard<std::mutex> lk(self->mu);
        self->release_deferred_pins();
    }
    uint16_t k16[HEAD_DIM], v16[HEAD_DIM];
    for (int32_t t = 0; t < n_tok; ++t) {
        for (int32_t d = 0; d < HEAD_DIM; ++d) {
            k16[d] = bkv_f32_to_f16(k_cur_f32[size_t(t) * HEAD_DIM + d]);
            v16[d] = bkv_f32_to_f16(v_cur_f32[size_t(t) * HEAD_DIM + d]);
        }
        if (!self->append_row(il, slots_in[t], k16, v16)) return -1;
    }

    const double t0 = bkv_now_ms();
    std::lock_guard<std::mutex> lk(self->mu);
    const int32_t mi = self->layer_index(il);
    if (mi < 0 || n_kv <= 0) return -1;
    const int32_t count = idxs ? std::min(n_idxs, n_kv) : std::min(n_kv, self->topk_cap);
    if (count > self->topk_cap) return -1;

    const size_t total_elems = size_t(n_tok) * size_t(count);
    const size_t cap_elems = size_t(n_tok) * size_t(self->topk_cap);
    if (self->h_sub_refs_k_mt.size() < cap_elems) {
        self->h_sub_refs_k_mt.resize(cap_elems);
        self->h_sub_refs_v_mt.resize(cap_elems);
    }

    self->scratch_pinned.clear();
    self->scratch_sub_reqs.clear();
    self->scratch_k_slots.resize(total_elems);
    self->scratch_v_slots.resize(total_elems);

    auto unpin_all = [&]() {
        for (int32_t ps : self->scratch_pinned) self->sub_slots[size_t(ps)].set_pinned(false);
        self->scratch_pinned.clear();
    };
    auto pin_existing = [&](int32_t s) {
        if (!self->sub_slots[size_t(s)].pinned()) {
            self->sub_slots[size_t(s)].set_pinned(true);
            self->sub_slots[size_t(s)].touch();
            self->scratch_pinned.push_back(s);
        }
    };
    auto idx_at = [&](int32_t t, int32_t i) -> int32_t {
        return idxs ? idxs[size_t(t) * size_t(n_idxs) + size_t(i)] : i;
    };
    auto mask_at = [&](int32_t t, int32_t i, int32_t p) -> uint16_t {
        if (!mask_f16) return uint16_t(0);
        return mask_indexed
            ? mask_f16[size_t(t) * size_t(n_idxs) + size_t(i)]
            : mask_f16[size_t(t) * size_t(n_kv) + size_t(p)];
    };

    // Pass 1: pin all union-resident sub-pages before any eviction can occur.
    for (int32_t t = 0; t < n_tok; ++t) {
        for (int32_t i = 0; i < count; ++i) {
            const size_t flat = size_t(t) * size_t(count) + size_t(i);
            const int32_t p = idx_at(t, i);
            if (p < 0 || p >= n_kv || p >= self->ctx_cap) {
                self->scratch_k_slots[flat] = -1;
                self->scratch_v_slots[flat] = -1;
                continue;
            }
            const uint16_t m = mask_at(t, i, p);
            if (!bkv_f16_is_finite(m)) {
                self->scratch_k_slots[flat] = -1;
                self->scratch_v_slots[flat] = -1;
                continue;
            }
            if (!bkv_f16_is_zero(m)) {
                unpin_all();
                LLAMA_LOG_ERROR("basinkv: non-zero finite attention bias unsupported in sub_zc_mt\n");
                return -1;
            }
            if (self->kv1k_mode || self->kv4k_mode) {
                const uint32_t key = self->kv1k_mode ? self->make_kv1k_key(mi, p) : self->make_kv4k_key(mi, p >> 2);
                const int32_t s = self->sub_dir[size_t(key)];
                self->scratch_k_slots[flat] = s;
                if (s >= 0) { pin_existing(s); self->st.row_hits++; }
                else { self->st.row_misses++; }
            } else {
                const int32_t row_sp = p >> 3;
                const int32_t ks = self->sub_dir[size_t(self->make_sub_key(mi, row_sp, 0))];
                const int32_t vs = self->sub_dir[size_t(self->make_sub_key(mi, row_sp, 1))];
                self->scratch_k_slots[flat] = ks;
                self->scratch_v_slots[flat] = vs;
                if (ks >= 0) pin_existing(ks);
                if (vs >= 0) pin_existing(vs);
                if (ks >= 0 && vs >= 0) self->st.row_hits++;
                else self->st.row_misses++;
            }
        }
    }

    // Pass 2: allocate missing union sub-pages once and queue deduplicated SSD reads.
    const size_t slot_bytes = self->kv1k_mode ? 1024 : SUBPAGE_BYTES;
    for (int32_t t = 0; t < n_tok; ++t) {
        for (int32_t i = 0; i < count; ++i) {
            const size_t flat = size_t(t) * size_t(count) + size_t(i);
            const int32_t p = idx_at(t, i);
            if (p < 0 || p >= n_kv || p >= self->ctx_cap) continue;
            if (mask_f16 && !bkv_f16_is_finite(mask_at(t, i, p))) continue;
            if (self->kv1k_mode || self->kv4k_mode) {
                int32_t s = self->scratch_k_slots[flat];
                if (s < 0) {
                    const uint32_t key = self->kv1k_mode ? self->make_kv1k_key(mi, p) : self->make_kv4k_key(mi, p >> 2);
                    s = self->sub_dir[size_t(key)];
                    if (s < 0) {
                        self->st.ram_misses++;
                        s = self->alloc_sub_slot(key);
                        if (s < 0) { unpin_all(); return -2; }
                        self->sub_slots[size_t(s)].set_pinned(true);
                        self->scratch_pinned.push_back(s);
                        if (self->sub_written[size_t(key)]) {
                            const uint64_t foff = self->kv1k_mode ? self->kv1k_file_off(key) : self->kv4k_file_off(key);
                            self->scratch_sub_reqs.push_back({ foff, s, key });
                        } else {
                            std::memset(self->sub_slot_ptr(s), 0, slot_bytes);
                        }
                    }
                    self->scratch_k_slots[flat] = s;
                } else {
                    self->st.ram_hits++;
                }
            } else {
                const int32_t row_sp = p >> 3;
                const uint32_t kk = self->make_sub_key(mi, row_sp, 0);
                const uint32_t vk = self->make_sub_key(mi, row_sp, 1);
                int32_t ks = self->scratch_k_slots[flat];
                int32_t vs = self->scratch_v_slots[flat];
                if (ks < 0) {
                    ks = self->sub_dir[size_t(kk)];
                    if (ks < 0) {
                        self->st.ram_misses++;
                        ks = self->alloc_sub_slot(kk);
                        if (ks < 0) { unpin_all(); return -2; }
                        self->sub_slots[size_t(ks)].set_pinned(true);
                        self->scratch_pinned.push_back(ks);
                        if (self->sub_written[size_t(kk)]) self->scratch_sub_reqs.push_back({ self->sub_file_off(kk), ks, kk });
                        else std::memset(self->sub_slot_ptr(ks), 0, SUBPAGE_BYTES);
                    }
                    self->scratch_k_slots[flat] = ks;
                } else { self->st.ram_hits++; }
                if (vs < 0) {
                    vs = self->sub_dir[size_t(vk)];
                    if (vs < 0) {
                        self->st.ram_misses++;
                        vs = self->alloc_sub_slot(vk);
                        if (vs < 0) { unpin_all(); return -2; }
                        self->sub_slots[size_t(vs)].set_pinned(true);
                        self->scratch_pinned.push_back(vs);
                        if (self->sub_written[size_t(vk)]) self->scratch_sub_reqs.push_back({ self->sub_file_off(vk), vs, vk });
                        else std::memset(self->sub_slot_ptr(vs), 0, SUBPAGE_BYTES);
                    }
                    self->scratch_v_slots[flat] = vs;
                } else { self->st.ram_hits++; }
            }
        }
    }

    if (!self->scratch_sub_reqs.empty()) {
        if (!self->load_sub_slots_batch(il, self->scratch_sub_reqs)) {
            unpin_all();
            return -1;
        }
    } else if (self->kv_ev_cb) {
        self->kv_ev_cb(self->io_cb_user, il, 3);
    }

    const double tc0 = bkv_now_ms();
    int32_t tot_out = 0;
    for (int32_t t = 0; t < n_tok; ++t) {
        int32_t out_n = 0;
        const size_t base = size_t(t) * size_t(self->topk_cap);
        for (int32_t i = 0; i < count; ++i) {
            const size_t flat = size_t(t) * size_t(count) + size_t(i);
            const int32_t p = idx_at(t, i);
            if (self->kv1k_mode) {
                const int32_t s = self->scratch_k_slots[flat];
                if (s < 0) continue;
                self->h_sub_refs_k_mt[base + size_t(out_n)] = uint32_t(s) << 1;
                self->h_sub_refs_v_mt[base + size_t(out_n)] = (uint32_t(s) << 1) | 1u;
            } else if (self->kv4k_mode) {
                const int32_t s = self->scratch_k_slots[flat];
                if (s < 0) continue;
                const uint32_t r2 = uint32_t((p & 3) * 2);
                self->h_sub_refs_k_mt[base + size_t(out_n)] = (uint32_t(s) << 3) | r2;
                self->h_sub_refs_v_mt[base + size_t(out_n)] = (uint32_t(s) << 3) | (r2 + 1u);
            } else {
                const int32_t ks = self->scratch_k_slots[flat];
                const int32_t vs = self->scratch_v_slots[flat];
                if (ks < 0 || vs < 0) continue;
                const uint32_t off = uint32_t(p & 7);
                self->h_sub_refs_k_mt[base + size_t(out_n)] = (uint32_t(ks) << 3) | off;
                self->h_sub_refs_v_mt[base + size_t(out_n)] = (uint32_t(vs) << 3) | off;
            }
            out_n++;
        }
        out_n_rows[t] = out_n;
        tot_out += out_n;
    }
    self->st.cpu_copy_ms += bkv_now_ms() - tc0;
    if (tot_out == 0) {
        unpin_all();
        self->deferred_pinned.clear();
        if (out_ev_slot) { self->sub_zc_ev_pending = false; *out_ev_slot = nullptr; }
    } else {
        self->deferred_pinned.swap(self->scratch_pinned);
        if (out_ev_slot) { self->sub_zc_ev_pending = true; *out_ev_slot = &self->sub_zc_ev; }
    }
    self->st.rows_gathered += uint64_t(tot_out);
    self->st.gather_ms += bkv_now_ms() - t0;
    *out_k_refs = self->h_sub_refs_k_mt.data();
    *out_v_refs = self->h_sub_refs_v_mt.data();
    *out_pool_dev_base = reinterpret_cast<uint64_t>(self->pool_dev_base);
    return 0;
}

int32_t llama_basinkv::decode_append_gather_cb(
        void * self_void, int32_t il, int32_t slot, int32_t n_kv,
        const float * k_cur_f32, const float * v_cur_f32,
        const int32_t * idxs, int32_t n_idxs, const uint16_t * mask_f16, int32_t mask_indexed,
        const uint16_t ** out_k, const uint16_t ** out_v) {
    auto * self = static_cast<llama_basinkv *>(self_void);
    if (!self || !k_cur_f32 || !v_cur_f32 || !out_k || !out_v) return -1;
    uint16_t k16[HEAD_DIM];
    uint16_t v16[HEAD_DIM];
    for (int32_t d = 0; d < HEAD_DIM; ++d) {
        k16[d] = bkv_f32_to_f16(k_cur_f32[d]);
        v16[d] = bkv_f32_to_f16(v_cur_f32[d]);
    }
    if (!self->append_row(il, slot, k16, v16)) return -1;
    const int32_t n_out = self->gather_rows(il, idxs, n_idxs, n_kv, self->h_stage_k, self->h_stage_v, mask_f16, mask_indexed != 0);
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
    fprintf(stderr, "basinkv[%s]: ram=%.1f MiB mode=%s pol=%s ext=%d ssd=%d zc=%d sub_zc=%d direct=%d uring=%d | hits=%llu misses=%llu row_hit=%llu row_miss=%llu evict=%llu | ssd_r=%.2f MB (%llu pg) ext_r=%.2f MB (%llu pg) log_miss=%.2f MB amp=%.2fx io_ops=%llu coal=%llu ssd_w=%.2f MB (%llu pg) | app=%llu gath=%llu gath_ms=%.1f io_ms=%.1f copy_ms=%.1f flush_ms=%.1f | bursts=%llu first=%.1fms rest=%.1fms max_b=%.2fms max_r=%llu clk_avg=%.1f clk_max=%llu\n",
        tag ? tag : "summary",
        pool_bytes / 1048576.0, subpage_mode ? (kv1k_mode ? "kv1k" : (kv4k_mode ? "kv4k" : "sub4k")) : "page256k", (subpage_mode && aged_evict) ? "aged" : "clock",
        (int) (!extents.empty() || kv4k_base_fd >= 0), (int) use_ssd, (int) zc_enabled, (int) sub_zc_enabled,
        (int) direct_io, (int) (ring != nullptr),
        (unsigned long long) st.ram_hits, (unsigned long long) st.ram_misses,
        (unsigned long long) st.row_hits, (unsigned long long) st.row_misses,
        (unsigned long long) st.evictions,
        st.ssd_read_bytes / 1e6, (unsigned long long) st.ssd_read_pages,
        st.ext_read_bytes / 1e6, (unsigned long long) st.ext_read_pages,
        st.logical_miss_bytes / 1e6, read_amp,
        (unsigned long long) st.io_read_ops, (unsigned long long) st.io_coalesced_runs,
        st.ssd_write_bytes / 1e6, (unsigned long long) st.ssd_write_pages,
        (unsigned long long) st.rows_appended, (unsigned long long) st.rows_gathered,
        st.gather_ms, st.io_wait_ms, st.cpu_copy_ms, st.flush_ms,
        (unsigned long long) st.io_bursts,
        st.io_first_cqe_ms, st.io_rest_ms, st.io_max_burst_ms,
        (unsigned long long) st.io_max_runs_burst,
        st.io_clock_allocs ? double(st.io_sum_clock_scan) / double(st.io_clock_allocs) : 0.0,
        (unsigned long long) st.io_max_clock_scan);
    fflush(stderr);
}

bool llama_basinkv::continuum_export(
        uint32_t n_tokens,
        continuum_store & store,
        std::string & out_meta_sha,
        uint64_t & out_meta_bytes,
        uint64_t & out_logical_bytes,
        uint64_t & out_written_bytes,
        uint64_t & out_dedup_bytes,
        std::string & out_err) {
    using json = nlohmann::json;
    if (!drain_hot()) {
        out_err = "basinkv: pending write failed";
        return false;
    }
    std::lock_guard<std::mutex> lk(mu);
    release_deferred_pins();
    out_logical_bytes = 0;
    out_written_bytes = 0;
    out_dedup_bytes   = 0;

    if (n_mqa <= 0 || n_pages <= 0 || int32_t(n_tokens) > ctx_cap) {
        out_err = "basinkv export: invalid token count or uninitialized store";
        return false;
    }
    if (kv4k_mode || kv1k_mode) {
        out_err = "basinkv export: unsupported in kv4k/kv1k read-sidecar mode";
        return false;
    }

    // Flush dirty RAM slots so SSD backing holds exact state before streaming export.
    if (use_ssd) {
        if (subpage_mode) {
            for (int32_t i = 0; i < ram_sub_slots; ++i) {
                if (sub_slots[size_t(i)].dirty() && !flush_sub_slot(i)) {
                    out_err = "basinkv export: failed flushing dirty sub-page";
                    return false;
                }
            }
        } else {
            for (int32_t i = 0; i < ram_slots; ++i) {
                if (slots[size_t(i)].dirty && !flush_slot(i)) {
                    out_err = "basinkv export: failed flushing dirty page";
                    return false;
                }
            }
        }
    }

    const int32_t valid_pages = (int32_t(n_tokens) + PAGE_TOKENS - 1) / PAGE_TOKENS;
    constexpr int32_t CHUNK_PAGES = 32; // 8 MiB K+V per chunk (8192 tokens)
    json chunks = json::array();

    std::vector<uint8_t> aligned_page;
    uint8_t * page_buf = nullptr;
    if (use_ssd) {
        if (bulk_io_buf && bulk_io_bytes >= PART_PAGE_BYTES) {
            page_buf = bulk_io_buf;
        } else {
            void * tmp = nullptr;
            if (posix_memalign(&tmp, 4096, PART_PAGE_BYTES) != 0 || !tmp) {
                out_err = "basinkv export: aligned buffer alloc failed";
                return false;
            }
            page_buf = static_cast<uint8_t *>(tmp);
        }
    }
    struct buf_guard {
        uint8_t * p;
        bool own;
        ~buf_guard() { if (own && p) free(p); }
    } guard{ page_buf, use_ssd && page_buf && page_buf != bulk_io_buf };

    for (int32_t mi = 0; mi < n_mqa; ++mi) {
        for (int32_t p0 = 0; p0 < valid_pages; p0 += CHUNK_PAGES) {
            const int32_t pcnt = std::min(CHUNK_PAGES, valid_pages - p0);
            // Zero-copy deduplication: reuse unchanged immutable Continuum extent blob directly.
            if (use_ssd && subpage_mode && !page_ext_idx.empty()) {
                const int32_t ei0 = page_ext_idx[size_t(mi) * size_t(n_pages) + size_t(p0)];
                if (ei0 >= 0 && size_t(ei0) < extents.size()) {
                    const extent_entry & ex = extents[size_t(ei0)];
                    if (ex.p_start == p0 && ex.p_count == pcnt && ex.bytes == uint64_t(pcnt) * PAGE_BYTES) {
                        bool all_clean_ext = true;
                        for (int32_t pi = p0; pi < p0 + pcnt && all_clean_ext; ++pi) {
                            if (page_ext_idx[size_t(mi) * size_t(n_pages) + size_t(pi)] != ei0) {
                                all_clean_ext = false;
                                break;
                            }
                            for (int32_t sp = 0; sp < SUBPAGES_PER_PART; ++sp) {
                                const int32_t row_sp = pi * SUBPAGES_PER_PART + sp;
                                if (sub_written[size_t(make_sub_key(mi, row_sp, 0))] != 2 ||
                                    sub_written[size_t(make_sub_key(mi, row_sp, 1))] != 2) {
                                    all_clean_ext = false;
                                    break;
                                }
                            }
                        }
                        struct stat est{};
                        if (all_clean_ext && stat(ex.path.c_str(), &est) == 0 && uint64_t(est.st_size) == ex.bytes) {
                            out_logical_bytes += ex.bytes;
                            out_dedup_bytes   += ex.bytes;
                            chunks.push_back({
                                {"mi", mi},
                                {"p_start", p0},
                                {"p_count", pcnt},
                                {"blob", ex.blob},
                                {"bytes", ex.bytes},
                            });
                            continue;
                        }
                    }
                }
            }
            std::string sha;
            uint64_t cbytes = 0, wbytes = 0, dbytes = 0;
            const bool ok = store.put_blob_stream(
                [&](continuum_blob_sink & sink, std::string & e) -> bool {
                    for (int32_t pi = p0; pi < p0 + pcnt; ++pi) {
                        if (!use_ssd) {
                            const int32_t idx = mi * n_pages + pi;
                            const uint8_t * ptr = slot_ptr(idx);
                            if (!sink.write(ptr, PAGE_BYTES)) {
                                e = "short write exporting BasinKV RAM page";
                                return false;
                            }
                        } else if (subpage_mode && !page_ext_idx.empty()) {
                            for (int is_v = 0; is_v < 2; ++is_v) {
                                for (int32_t sp = 0; sp < SUBPAGES_PER_PART; ++sp) {
                                    const uint32_t key = make_sub_key(mi, pi * SUBPAGES_PER_PART + sp, is_v);
                                    if (!read_sub_source(key, page_buf + size_t(sp) * SUBPAGE_BYTES)) {
                                        e = "failed reading BasinKV sub-page source";
                                        return false;
                                    }
                                }
                                if (!sink.write(page_buf, PART_PAGE_BYTES)) {
                                    e = "short write exporting BasinKV sub-page part";
                                    return false;
                                }
                            }
                        } else {
                            // Read K then V half (each 128 KiB aligned for O_DIRECT).
                            const uint64_t off_k = page_file_off(mi, pi);
                            const uint64_t off_v = off_k + PART_PAGE_BYTES;
                            if (!bkv_read_all(ssd_fd, page_buf, PART_PAGE_BYTES, off_k) ||
                                !sink.write(page_buf, PART_PAGE_BYTES) ||
                                !bkv_read_all(ssd_fd, page_buf, PART_PAGE_BYTES, off_v) ||
                                !sink.write(page_buf, PART_PAGE_BYTES)) {
                                e = "failed reading/exporting BasinKV SSD page";
                                return false;
                            }
                        }
                    }
                    return true;
                },
                sha, cbytes, wbytes, dbytes, out_err, true);
            if (!ok) return false;
            out_logical_bytes += cbytes;
            out_written_bytes += wbytes;
            out_dedup_bytes   += dbytes;
            chunks.push_back({
                {"mi", mi},
                {"p_start", p0},
                {"p_count", pcnt},
                {"blob", sha},
                {"bytes", cbytes},
            });
        }
    }

    json meta = {
        {"version", 1},
        {"n_mqa", n_mqa},
        {"n_pages", n_pages},
        {"n_tokens", n_tokens},
        {"page_tokens", PAGE_TOKENS},
        {"head_dim", HEAD_DIM},
        {"chunk_pages", CHUNK_PAGES},
        {"chunks", std::move(chunks)},
    };
    const std::string meta_str = meta.dump();
    uint64_t mw = 0, md = 0;
    if (!store.put_blob_mem(meta_str.data(), meta_str.size(), out_meta_sha, mw, md, out_err)) {
        return false;
    }
    out_meta_bytes = meta_str.size();
    out_logical_bytes += out_meta_bytes;
    out_written_bytes += mw;
    out_dedup_bytes   += md;
    return true;
}

bool llama_basinkv::continuum_import(
        continuum_store & store,
        const std::string & meta_sha,
        uint64_t meta_bytes,
        bool verify_checksums,
        uint64_t & out_ssd_read_bytes,
        uint64_t & out_h2d_bytes,
        uint32_t & out_n_tokens,
        std::string & out_err) {
    using json = nlohmann::json;
    out_ssd_read_bytes = 0;
    out_h2d_bytes      = 0;
    out_n_tokens       = 0;

    std::vector<uint8_t> meta_raw;
    if (!store.read_blob_mem(meta_sha, meta_bytes, verify_checksums, meta_raw, out_err)) {
        return false;
    }
    out_ssd_read_bytes += meta_raw.size();
    json meta = json::parse(meta_raw.begin(), meta_raw.end(), nullptr, false);
    if (meta.is_discarded() || !meta.is_object()) {
        out_err = "basinkv import: invalid metadata JSON";
        return false;
    }

    int32_t m_ver = 0, m_mqa = 0, m_pt = 0, m_hd = 0;
    uint32_t m_tokens = 0;
    try {
        m_ver    = meta.at("version").get<int32_t>();
        m_mqa    = meta.at("n_mqa").get<int32_t>();
        m_tokens = meta.at("n_tokens").get<uint32_t>();
        m_pt     = meta.at("page_tokens").get<int32_t>();
        m_hd     = meta.at("head_dim").get<int32_t>();
    } catch (const std::exception & e) {
        out_err = std::string("basinkv import: malformed metadata: ") + e.what();
        return false;
    }
    if (m_ver != 1 || m_mqa != n_mqa || m_pt != PAGE_TOKENS || m_hd != HEAD_DIM) {
        out_err = "basinkv import: geometry mismatch";
        return false;
    }
    if (int32_t(m_tokens) > ctx_cap) {
        out_err = "basinkv import: n_tokens exceeds context capacity";
        return false;
    }
    if (!meta.contains("chunks") || !meta["chunks"].is_array()) {
        out_err = "basinkv import: missing chunks array";
        return false;
    }

    const int32_t valid_pages = (int32_t(m_tokens) + PAGE_TOKENS - 1) / PAGE_TOKENS;
    std::vector<uint8_t> covered(size_t(n_mqa) * size_t(std::max(1, valid_pages)), 0);

    // Reset before streaming so stale pages cannot survive; reset again on any error.
    reset();

    std::unique_lock<std::mutex> lk(mu);
    release_deferred_pins();

    uint8_t * page_buf = nullptr;
    if (use_ssd) {
        if (bulk_io_buf && bulk_io_bytes >= PART_PAGE_BYTES) {
            page_buf = bulk_io_buf;
        } else {
            void * tmp = nullptr;
            if (posix_memalign(&tmp, 4096, PART_PAGE_BYTES) != 0 || !tmp) {
                out_err = "basinkv import: aligned buffer alloc failed";
                return false;
            }
            page_buf = static_cast<uint8_t *>(tmp);
        }
    }
    struct buf_guard {
        uint8_t * p;
        bool own;
        ~buf_guard() { if (own && p) free(p); }
    } guard{ page_buf, use_ssd && page_buf && page_buf != bulk_io_buf };

    auto fail_closed = [&](const std::string & msg) -> bool {
        out_err = msg;
        clear_extents();
        close_kv4k_base();
        if (subpage_mode) {
            std::fill(sub_written.begin(), sub_written.end(), 0);
            std::fill(sub_dir.begin(), sub_dir.end(), -1);
            for (auto & s : sub_slots) s = sub_slot_meta{};
            free_sub_slots.resize(size_t(ram_sub_slots));
            for (int32_t i = 0; i < ram_sub_slots; ++i) free_sub_slots[size_t(i)] = ram_sub_slots - 1 - i;
        } else {
            std::fill(page_written.begin(), page_written.end(), 0);
            if (use_ssd) {
                std::fill(dir.begin(), dir.end(), -1);
                for (auto & s : slots) s = slot_meta{};
            }
        }
        return false;
    };

    const bool use_direct_ext = (use_ssd && subpage_mode && !kv4k_mode && !kv1k_mode && direct_extent_mode);
    if (kv4k_mode || kv1k_mode) {
        const std::string mpath = kv4k_base_path + ".meta";
        std::vector<uint8_t> kmeta_raw;
        FILE * mf = std::fopen(mpath.c_str(), "rb");
        if (!mf) return fail_closed("basinkv kv4k/kv1k import: missing meta file " + mpath);
        std::fseek(mf, 0, SEEK_END);
        const long mlen = std::ftell(mf);
        std::fseek(mf, 0, SEEK_SET);
        kmeta_raw.resize(size_t(std::max<long>(0, mlen)));
        if (mlen > 0 && std::fread(kmeta_raw.data(), 1, size_t(mlen), mf) != size_t(mlen)) {
            std::fclose(mf);
            return fail_closed("basinkv kv4k/kv1k import: failed reading meta file");
        }
        std::fclose(mf);
        json km = json::parse(kmeta_raw.begin(), kmeta_raw.end(), nullptr, false);
        if (km.is_discarded() || !km.is_object()) return fail_closed("basinkv kv4k/kv1k import: bad meta JSON");
        try {
            if (km.at("format").get<std::string>() != "betelgeuse.basinkv_kv4k" ||
                km.at("version").get<int32_t>() != 1 ||
                km.at("basinkv_meta_sha").get<std::string>() != meta_sha ||
                km.at("n_mqa").get<int32_t>() != n_mqa ||
                km.at("n_tokens").get<uint32_t>() != m_tokens ||
                km.at("valid_pages").get<int32_t>() != valid_pages) {
                return fail_closed("basinkv kv4k/kv1k import: metadata mismatch against checkpoint");
            }
            kv4k_base_per_layer = km.at("kv4k_per_layer").get<uint32_t>();
            const uint64_t exp_bytes = km.at("bytes").get<uint64_t>();
            struct stat kst{};
            if (stat(kv4k_base_path.c_str(), &kst) != 0 || uint64_t(kst.st_size) != exp_bytes ||
                exp_bytes != uint64_t(n_mqa) * uint64_t(kv4k_base_per_layer) * SUBPAGE_BYTES ||
                uint64_t(kv4k_base_per_layer) * 4ULL < uint64_t(m_tokens)) {
                return fail_closed("basinkv kv4k/kv1k import: backing size mismatch");
            }
        } catch (const std::exception & e) {
            return fail_closed(std::string("basinkv kv4k/kv1k import: malformed meta: ") + e.what());
        }
        int kfd = open(kv4k_base_path.c_str(), O_RDONLY | O_DIRECT);
        if (kfd < 0) kfd = open(kv4k_base_path.c_str(), O_RDONLY);
        if (kfd < 0) return fail_closed("basinkv kv4k/kv1k import: failed opening " + kv4k_base_path);
        kv4k_base_fd = kfd;
        if (kv1k_mode) {
            for (int32_t mi = 0; mi < n_mqa; ++mi) {
                for (int32_t tok = 0; tok < int32_t(m_tokens); ++tok) {
                    sub_written[size_t(make_kv1k_key(mi, tok))] = 2;
                }
            }
        } else {
            for (int32_t mi = 0; mi < n_mqa; ++mi) {
                const int32_t valid_sps = (int32_t(m_tokens) + 3) / 4;
                for (int32_t sp = 0; sp < valid_sps; ++sp) {
                    sub_written[size_t(make_kv4k_key(mi, sp))] = 2;
                }
            }
        }
        out_n_tokens = m_tokens;
        return true;
    }
    if (use_direct_ext) {
        page_ext_idx.assign(size_t(n_mqa) * size_t(n_pages), -1);
    }

    for (const auto & jc : meta["chunks"]) {
        int32_t mi = -1, p_start = -1, p_count = 0;
        std::string blob;
        uint64_t bytes = 0;
        try {
            mi      = jc.at("mi").get<int32_t>();
            p_start = jc.at("p_start").get<int32_t>();
            p_count = jc.at("p_count").get<int32_t>();
            blob    = jc.at("blob").get<std::string>();
            bytes   = jc.at("bytes").get<uint64_t>();
        } catch (const std::exception & e) {
            return fail_closed(std::string("basinkv import: malformed chunk entry: ") + e.what());
        }
        if (mi < 0 || mi >= n_mqa || p_start < 0 || p_count <= 0 || p_start + p_count > valid_pages) {
            return fail_closed("basinkv import: chunk range out of bounds");
        }
        if (bytes != uint64_t(p_count) * PAGE_BYTES) {
            return fail_closed("basinkv import: chunk byte size mismatch");
        }
        for (int32_t pi = p_start; pi < p_start + p_count; ++pi) {
            size_t ci = size_t(mi) * size_t(std::max(1, valid_pages)) + size_t(pi);
            if (covered[ci]) {
                return fail_closed("basinkv import: overlapping chunk page");
            }
            covered[ci] = 1;
        }

        if (use_direct_ext) {
            const std::string bpath = store.blob_path(blob);
            struct stat bst{};
            if (stat(bpath.c_str(), &bst) != 0 || uint64_t(bst.st_size) != bytes) {
                return fail_closed("basinkv import: extent blob missing or size mismatch");
            }
            if (verify_checksums) {
                uint64_t rb = 0;
                const bool okv = store.read_blob_stream(
                    blob, bytes, true,
                    [](const void *, size_t, std::string &) { return true; },
                    rb, out_err);
                if (!okv) return fail_closed("basinkv import: " + out_err);
                out_ssd_read_bytes += rb;
            }
            const int32_t ei = int32_t(extents.size());
            extents.push_back({ bpath, blob, bytes, p_start, p_count });
            for (int32_t pi = p_start; pi < p_start + p_count; ++pi) {
                page_ext_idx[size_t(mi) * size_t(n_pages) + size_t(pi)] = ei;
            }
            continue;
        }

        // Stream chunk directly into final mapped RAM pool or aligned O_DIRECT SSD backing.
        uint64_t chunk_off = 0;
        uint64_t rb = 0;
        const bool ok = store.read_blob_stream(
            blob, bytes, verify_checksums,
            [&](const void * data, size_t len, std::string & e) -> bool {
                const uint8_t * src = static_cast<const uint8_t *>(data);
                size_t rem = len;
                while (rem > 0) {
                    const uint64_t rel_page = chunk_off / PAGE_BYTES;
                    const uint64_t off_in_page = chunk_off % PAGE_BYTES;
                    const int32_t pi = p_start + int32_t(rel_page);
                    if (!use_ssd) {
                        const size_t take = std::min(rem, size_t(PAGE_BYTES - off_in_page));
                        const int32_t idx = mi * n_pages + pi;
                        std::memcpy(slot_ptr(idx) + off_in_page, src, take);
                        src += take;
                        rem -= take;
                        chunk_off += take;
                    } else {
                        const bool is_v = off_in_page >= PART_PAGE_BYTES;
                        const uint64_t off_in_half = is_v ? (off_in_page - PART_PAGE_BYTES) : off_in_page;
                        const size_t take = std::min(rem, size_t(PART_PAGE_BYTES - off_in_half));
                        std::memcpy(page_buf + off_in_half, src, take);
                        src += take;
                        rem -= take;
                        chunk_off += take;
                        if (off_in_half + take == PART_PAGE_BYTES) {
                            const uint64_t dst_off = page_file_off(mi, pi) + (is_v ? PART_PAGE_BYTES : 0);
                            if (!bkv_write_all(ssd_fd, page_buf, PART_PAGE_BYTES, dst_off)) {
                                e = "failed writing BasinKV SSD backing page";
                                return false;
                            }
                        }
                    }
                }
                return true;
            },
            rb, out_err);
        if (!ok) {
            return fail_closed("basinkv import: " + out_err);
        }
        out_ssd_read_bytes += rb;
    }

    // Ensure every logical page covering [0, n_tokens) was restored.
    for (int32_t mi = 0; mi < n_mqa; ++mi) {
        for (int32_t pi = 0; pi < valid_pages; ++pi) {
            if (!covered[size_t(mi) * size_t(std::max(1, valid_pages)) + size_t(pi)]) {
                return fail_closed("basinkv import: missing page in checkpoint");
            }
            if (subpage_mode) {
                const int32_t tok_start = pi * PAGE_TOKENS;
                const int32_t valid_rows = std::min(PAGE_TOKENS, int32_t(m_tokens) - tok_start);
                const int32_t valid_sps = (valid_rows + SUBPAGE_ROWS - 1) / SUBPAGE_ROWS;
                const uint8_t mark = use_direct_ext ? 2 : 1;
                for (int32_t sp = 0; sp < valid_sps; ++sp) {
                    const int32_t row_sp = pi * SUBPAGES_PER_PART + sp;
                    sub_written[size_t(make_sub_key(mi, row_sp, 0))] = mark;
                    sub_written[size_t(make_sub_key(mi, row_sp, 1))] = mark;
                }
            } else {
                page_written[size_t(mi) * size_t(n_pages) + size_t(pi)] = 1;
            }
        }
    }

#if defined(GGML_USE_CUDA)
    if (hot_base) {
        lk.unlock();
        const int rows = std::min(hot_capacity, int(m_tokens));
        std::vector<uint16_t> tmp(size_t(PAGE_TOKENS) * 2 * HEAD_DIM);
        for (size_t il = 0; il < il_to_mi.size(); ++il) {
            const int mi = il_to_mi[il];
            if (mi < 0) continue;
            auto * base = hot_base + size_t(mi) * hot_capacity * 2 * ROW_BYTES;
            for (int r = 0; r < rows; r += PAGE_TOKENS) {
                const int count = std::min(PAGE_TOKENS, rows - r);
                auto * v = tmp.data() + size_t(count) * HEAD_DIM;
                if (!read_layer_kv_bulk(il, r, count, tmp.data(), v) ||
                    cudaMemcpy(base + size_t(r) * ROW_BYTES, tmp.data(), size_t(count) * ROW_BYTES, cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(base + size_t(hot_capacity + r) * ROW_BYTES, v, size_t(count) * ROW_BYTES, cudaMemcpyHostToDevice) != cudaSuccess) {
                    out_err = "basinkv: failed seeding GPU tier";
                    reset();
                    return false;
                }
            }
        }
    }
#endif
    out_n_tokens = m_tokens;
    return true;
}
