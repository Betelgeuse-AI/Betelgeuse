#include "llama-idx-infinity.h"
#include "llama-continuum.h"
#include "llama-impl.h"

#if defined(__linux__)
#include <fcntl.h>
#include <liburing.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

#if defined(GGML_USE_CUDA)
#include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

static double idx_now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static inline float idx_f16_to_f32(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x03ffu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            int32_t exp = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                exp--;
            }
            m &= 0x03ffu;
            out = s | (uint32_t(exp + 127) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7f800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline uint16_t idx_f32_to_f16_rn(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x00800000u;
        const uint32_t shift = uint32_t(14 - exp);
        uint32_t half_m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (half_m & 1u))) half_m++;
        return uint16_t(sign | half_m);
    }
    if (exp >= 31) {
        if (((x >> 23) & 0xffu) == 0xffu && mant != 0) return uint16_t(sign | 0x7e00u);
        return uint16_t(sign | 0x7c00u);
    }
    uint32_t half_m = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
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

// Strict upper-bound F16 encoding for non-negative error norms (returns +INF on overflow/NaN).
static inline uint16_t idx_f32_to_f16_up(float x) {
    if (!std::isfinite(x) || x > 65504.0f) return 0x7c00u;
    if (x <= 0.0f) return 0x0000u;
    uint16_t h = idx_f32_to_f16_rn(x);
    if (h < 0x7c00u && idx_f16_to_f32(h) < x) {
        h++;
    }
    return h;
}

static inline void idx_pack_6b_128(const int32_t q[128], uint32_t out_w[24]) {
    uint8_t bytes[96];
    for (int g = 0; g < 32; ++g) {
        const uint32_t u0 = uint32_t(q[g * 4 + 0] + 31);
        const uint32_t u1 = uint32_t(q[g * 4 + 1] + 31);
        const uint32_t u2 = uint32_t(q[g * 4 + 2] + 31);
        const uint32_t u3 = uint32_t(q[g * 4 + 3] + 31);
        const uint32_t w = u0 | (u1 << 6) | (u2 << 12) | (u3 << 18);
        bytes[g * 3 + 0] = uint8_t(w & 0xffu);
        bytes[g * 3 + 1] = uint8_t((w >> 8) & 0xffu);
        bytes[g * 3 + 2] = uint8_t((w >> 16) & 0xffu);
    }
    std::memcpy(out_w, bytes, 96);
}

static inline void idx_pack_12b_128(const int32_t q[128], uint32_t out_w[48]) {
    for (int s = 0; s < 16; ++s) {
        const int b = s * 8;
        const uint32_t u0 = uint32_t(q[b + 0] + 2047);
        const uint32_t u1 = uint32_t(q[b + 1] + 2047);
        const uint32_t u2 = uint32_t(q[b + 2] + 2047);
        const uint32_t u3 = uint32_t(q[b + 3] + 2047);
        const uint32_t u4 = uint32_t(q[b + 4] + 2047);
        const uint32_t u5 = uint32_t(q[b + 5] + 2047);
        const uint32_t u6 = uint32_t(q[b + 6] + 2047);
        const uint32_t u7 = uint32_t(q[b + 7] + 2047);
        out_w[s]      = u0 | (u1 << 12) | ((u2 & 0xffu) << 24);
        out_w[16 + s] = (u2 >> 8) | (u3 << 4) | (u4 << 16) | ((u5 & 0xfu) << 28);
        out_w[32 + s] = (u5 >> 4) | (u6 << 8) | (u7 << 20);
    }
}

static bool idx_pread_all(int fd, void * buf, size_t len, uint64_t off) {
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

static bool idx_pread_eof_ok(int fd, void * buf, size_t want_len, uint64_t off, uint64_t file_size, bool is_exact_size) {
    const size_t min_ok = is_exact_size && off < file_size
        ? size_t(std::min<uint64_t>(want_len, file_size - off))
        : want_len;
    uint8_t * p = static_cast<uint8_t *>(buf);
    size_t done = 0;
    while (done < min_ok) {
        ssize_t r = pread(fd, p + done, want_len - done, off_t(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += size_t(r);
    }
    return true;
}

static bool idx_pwrite_all(int fd, const void * buf, size_t len, uint64_t off) {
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

} // namespace

llama_idx_infinity::~llama_idx_infinity() {
    free_layer_bufs();
    if (s3_pool) {
        free(s3_pool);
        s3_pool = nullptr;
        s3_pool_cap = 0;
    }
    if (bulk_io_buf) {
        free(bulk_io_buf);
        bulk_io_buf = nullptr;
        bulk_io_bytes = 0;
    }
#if defined(__linux__)
    if (ring) {
        io_uring_queue_exit(ring);
        delete ring;
        ring = nullptr;
    }
    if (prefix_fd >= 0) {
        close(prefix_fd);
        prefix_fd = -1;
    }
    if (delta_fd >= 0) {
        close(delta_fd);
        delta_fd = -1;
    }
#endif
}

bool llama_idx_infinity::alloc_pinned_mapped(size_t bytes, void ** out_host, void ** out_dev) {
    *out_host = nullptr;
    *out_dev = nullptr;
    if (bytes == 0) return true;
    void * mem = nullptr;
    const size_t align = (bytes >= 2ULL * 1024 * 1024) ? (2ULL * 1024 * 1024) : 4096;
    if (posix_memalign(&mem, align, bytes) != 0 || !mem) return false;
    std::memset(mem, 0, bytes);
#if defined(__linux__)
    (void) madvise(mem, bytes, MADV_HUGEPAGE);
#endif
#if defined(GGML_USE_CUDA)
    if (cudaHostRegister(mem, bytes, cudaHostRegisterMapped) != cudaSuccess) {
        cudaGetLastError();
        free(mem);
        return false;
    }
    void * dev = nullptr;
    if (cudaHostGetDevicePointer(&dev, mem, 0) != cudaSuccess || !dev) {
        cudaGetLastError();
        cudaHostUnregister(mem);
        free(mem);
        return false;
    }
    *out_dev = dev;
#else
    *out_dev = mem;
#endif
    *out_host = mem;
    total_host_bytes += bytes;
    return true;
}

void llama_idx_infinity::free_pinned_mapped(void * host) {
    if (!host) return;
#if defined(GGML_USE_CUDA)
    cudaHostUnregister(host);
#endif
    free(host);
}

void llama_idx_infinity::free_layer_bufs() {
    for (auto & lb : layers) {
#if defined(GGML_USE_CUDA)
        if (lb.d_mu) cudaFree(lb.d_mu);
        if (lb.d_codes1) cudaFree(lb.d_codes1);
        if (lb.d_meta1) cudaFree(lb.d_meta1);
#endif
        free_pinned_mapped(lb.h_codes1_hi);
        free_pinned_mapped(lb.h_meta1_hi);
        free_pinned_mapped(lb.h_codes2);
        free_pinned_mapped(lb.h_err2);
        lb = layer_buf{};
    }
    layers.clear();
    total_vram_bytes = 0;
    total_host_bytes = 0;
}

bool llama_idx_infinity::init(const std::vector<int32_t> & mqa_layers,
                              int32_t n_ctx_in,
                              int32_t top_k_in,
                              const char * delta_ssd_path,
                              io_busy_cb_t io_cb_in,
                              void * io_cb_user_in) {
    std::lock_guard<std::mutex> lk(mu);
    if (mqa_layers.empty() || n_ctx_in <= 0 || top_k_in <= 0) return false;
    free_layer_bufs();

    n_mqa = int32_t(mqa_layers.size());
    ctx_cap = n_ctx_in;
    n_tiles = (ctx_cap + 31) / 32;
    topk_cap = top_k_in;
    io_cb = io_cb_in;
    io_cb_user = io_cb_user_in;

    int32_t max_il = 0;
    for (int32_t il : mqa_layers) max_il = std::max(max_il, il);
    il_to_mi.assign(size_t(max_il) + 1, -1);
    for (int32_t mi = 0; mi < n_mqa; ++mi) il_to_mi[size_t(mqa_layers[mi])] = mi;

    // Auto-size VRAM Stage-1 rows from available free VRAM minus safety reserve.
    if (const char * b2 = std::getenv("BEL_NEMO_IDX_S2_BITS"); b2 && *b2) {
        const int v = std::atoi(b2);
        s2_bits = (v == 16 || v == 12 || v == 8) ? v : 6;
    } else {
        s2_bits = 6;
    }
    s2_codes_bytes = HEAD_DIM * size_t(s2_bits) / 8;
    s2_words       = int32_t(s2_codes_bytes / sizeof(uint32_t));
    if (const char * qe = std::getenv("BEL_NEMO_IDX_QD"); qe && std::atoi(qe) > 0) {
        s3_qd = std::min(64, std::max(1, std::atoi(qe)));
    }
    if (const char * wm = std::getenv("BEL_NEMO_IDX_WAIT_MIN"); wm && std::atoi(wm) > 0) {
        s3_wait_min = std::min(32, std::max(1, std::atoi(wm)));
    }
    if (const char * ce = std::getenv("BEL_NEMO_IDX_COALESCE"); ce && std::atoi(ce) > 0) {
        s3_coalesce_iov = std::min(32, std::max(1, std::atoi(ce)));
    }

    size_t gpu_budget = 0;
#if defined(GGML_USE_CUDA)
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess) {
        size_t reserve = size_t(512) * 1024 * 1024;
        if (const char * re = std::getenv("BEL_NEMO_IDX_VRAM_RESERVE_MIB"); re && std::atoi(re) >= 0) {
            reserve = size_t(std::atoi(re)) * 1024 * 1024;
        }
        LLAMA_LOG_INFO("idx-infinity: cudaMemGetInfo free=%.1f MiB total=%.1f MiB reserve=%.1f MiB\n",
            free_b / 1048576.0, tot_b / 1048576.0, reserve / 1048576.0);
        if (free_b > reserve) gpu_budget = free_b - reserve;
    } else {
        cudaGetLastError();
    }
    if (const char * cap_e = std::getenv("BEL_NEMO_IDX_VRAM_MIB"); cap_e && *cap_e) {
        const size_t cap_b = size_t(std::max(0, std::atoi(cap_e))) * 1024 * 1024;
        gpu_budget = std::min(gpu_budget, cap_b);
    }
#endif
    const char * tile_env = std::getenv("BEL_NEMO_IDX_TILED");
    tiled = tile_env && std::atoi(tile_env) == 1;
    if (tiled && (s2_bits != 16 || !delta_ssd_path || !*delta_ssd_path || ctx_cap > 1048576 || topk_cap > 2048)) {
        LLAMA_LOG_ERROR("idx-infinity: tiled exact needs F16, SSD, context <= 1048576 and topk <= 2048\n");
        return false;
    }
    if (tiled && !std::getenv("BEL_NEMO_IDX_VRAM_MIB")) {
        gpu_budget = std::min<size_t>(gpu_budget, 96ULL << 20);
    }
    const size_t row_bytes = tiled ? ROW_F16_B : STAGE1_B;
    const size_t need_all_s1 = size_t(n_mqa) * size_t(n_tiles) * 32ULL * row_bytes;
    gpu_budget = std::min(gpu_budget, need_all_s1);
    const size_t per_layer_b = gpu_budget / size_t(n_mqa);
    gpu_tiles = std::min(n_tiles, int32_t(per_layer_b / (32ULL * row_bytes)));
    gpu_rows = gpu_tiles * 32;
    host_hi_tiles = n_tiles - gpu_tiles;
    if (tiled) {
        const char * host_env = std::getenv("BEL_NEMO_IDX_HOST_MIB");
        const int mib = host_env ? std::atoi(host_env) : 64;
        if (mib < 0 || mib > 2048) return false;
        host_hi_tiles = std::min(host_hi_tiles, int32_t((size_t(mib) << 20) / (n_mqa * 32 * ROW_F16_B)));
    }
    host_hi_rows = host_hi_tiles * 32;

    layers.resize(size_t(n_mqa));
    for (int32_t mi = 0; mi < n_mqa; ++mi) {
        auto & lb = layers[size_t(mi)];
        lb.mu.assign(HEAD_DIM, 0.0f);
        lb.has_mu = false;
#if defined(GGML_USE_CUDA)
        if (tiled) {
            const size_t bytes = size_t(gpu_rows) * ROW_F16_B;
            void * host = nullptr;
            if ((bytes && cudaMalloc(reinterpret_cast<void **>(&lb.d_codes1), bytes) != cudaSuccess) ||
                !alloc_pinned_mapped(size_t(host_hi_rows) * ROW_F16_B, &host, &lb.dev_codes2)) {
                free_layer_bufs();
                return false;
            }
            total_vram_bytes += bytes;
            lb.h_codes2 = static_cast<uint32_t *>(host);
            continue;
        }
        if (cudaMalloc(reinterpret_cast<void **>(&lb.d_mu), HEAD_DIM * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            free_layer_bufs();
            return false;
        }
        cudaMemset(lb.d_mu, 0, HEAD_DIM * sizeof(float));
        total_vram_bytes += HEAD_DIM * sizeof(float);
        if (gpu_tiles > 0) {
            const size_t c1_b = size_t(gpu_tiles) * 32ULL * CODES_BYTES;
            const size_t m1_b = size_t(gpu_tiles) * 32ULL * sizeof(uint32_t);
            if (cudaMalloc(reinterpret_cast<void **>(&lb.d_codes1), c1_b) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&lb.d_meta1), m1_b) != cudaSuccess) {
                cudaGetLastError();
                free_layer_bufs();
                return false;
            }
            cudaMemset(lb.d_codes1, 0, c1_b);
            cudaMemset(lb.d_meta1, 0, m1_b);
            total_vram_bytes += c1_b + m1_b;
        }
#endif
        if (host_hi_tiles > 0) {
            const size_t c1_b = size_t(host_hi_tiles) * 32ULL * CODES_BYTES;
            const size_t m1_b = size_t(host_hi_tiles) * 32ULL * sizeof(uint32_t);
            void * ch = nullptr, * cd = nullptr, * mh = nullptr, * md = nullptr;
            if (!alloc_pinned_mapped(c1_b, &ch, &cd) || !alloc_pinned_mapped(m1_b, &mh, &md)) {
                free_pinned_mapped(ch);
                free_pinned_mapped(mh);
                free_layer_bufs();
                return false;
            }
            lb.h_codes1_hi = static_cast<uint32_t *>(ch);
            lb.dev_codes1_hi = cd;
            lb.h_meta1_hi = static_cast<uint32_t *>(mh);
            lb.dev_meta1_hi = md;
        }
        {
            const size_t c2_b = size_t(ctx_cap) * s2_codes_bytes;
            const size_t e2_b = size_t(ctx_cap) * sizeof(uint16_t);
            void * ch = nullptr, * cd = nullptr, * eh = nullptr, * ed = nullptr;
            if (!alloc_pinned_mapped(c2_b, &ch, &cd) || !alloc_pinned_mapped(e2_b, &eh, &ed)) {
                free_pinned_mapped(ch);
                free_pinned_mapped(eh);
                free_layer_bufs();
                return false;
            }
            lb.h_codes2 = static_cast<uint32_t *>(ch);
            lb.dev_codes2 = cd;
            lb.h_err2 = static_cast<uint16_t *>(eh);
            lb.dev_err2 = ed;
        }
    }

    delta_stride_bytes = size_t(ctx_cap + 7) / 8;
    delta_written.assign(size_t(n_mqa) * delta_stride_bytes, 0);

    bulk_io_bytes = 4ULL * 1024 * 1024;
    void * bbuf = nullptr;
    if (posix_memalign(&bbuf, 4096, bulk_io_bytes) != 0 || !bbuf) {
        free_layer_bufs();
        return false;
    }
    bulk_io_buf = static_cast<uint8_t *>(bbuf);

    s3_pool_cap = 2048ULL * 4096ULL; // 8 MiB aligned scratch for Stage 3 O_DIRECT page reads
    void * sbuf = nullptr;
    if (posix_memalign(&sbuf, 4096, s3_pool_cap) != 0 || !sbuf) {
        free_layer_bufs();
        return false;
    }
    s3_pool = static_cast<uint8_t *>(sbuf);

#if defined(__linux__)
    if (delta_ssd_path && *delta_ssd_path) {
        delta_path = delta_ssd_path;
        struct stat st_ex{};
        const bool is_new = (stat(delta_ssd_path, &st_ex) != 0);
        delta_fd = open(delta_ssd_path, O_RDWR | O_CREAT | O_DIRECT, 0644);
        if (delta_fd < 0) delta_fd = open(delta_ssd_path, O_RDWR | O_CREAT, 0644);
        if (delta_fd < 0) {
            LLAMA_LOG_ERROR("idx-infinity: failed to open delta file '%s' (errno=%d)\n", delta_ssd_path, errno);
            free_layer_bufs();
            return false;
        }
        if (is_new) {
            int attr = 0;
            if (ioctl(delta_fd, FS_IOC_GETFLAGS, &attr) == 0) {
                attr |= FS_NOCOW_FL;
                (void) ioctl(delta_fd, FS_IOC_SETFLAGS, &attr);
            }
        }
    }
    ring = new io_uring{};
    if (io_uring_queue_init(128, ring, 0) < 0) {
        delete ring;
        ring = nullptr;
    }
#endif

    if (tiled) {
        LLAMA_LOG_INFO("idx-infinity: tiled F16 GPU=%d host=%d rows/layer, SSD after %d, VRAM=%.1f MiB pinned=%.1f MiB\n",
            gpu_rows, host_hi_rows, gpu_rows + host_hi_rows, total_vram_bytes / 1048576.0, total_host_bytes / 1048576.0);
        return true;
    }
    LLAMA_LOG_INFO("idx-infinity: init exact 6b+%db+SSD layers=%d ctx=%d topk=%d | s1_gpu_rows=%d/%d (%.1f MiB VRAM) host_total=%.1f MiB | qd=%d wm=%d iov=%d delta=%s uring=%d\n",
        s2_bits, n_mqa, ctx_cap, topk_cap, gpu_rows, n_tiles * 32,
        total_vram_bytes / 1048576.0, total_host_bytes / 1048576.0,
        s3_qd, s3_wait_min, s3_coalesce_iov,
        delta_fd >= 0 ? delta_path.c_str() : "none", (int) (ring != nullptr));
    return true;
}

void llama_idx_infinity::reset() {
    std::lock_guard<std::mutex> lk(mu);
#if defined(__linux__)
    if (prefix_fd >= 0) {
        close(prefix_fd);
        prefix_fd = -1;
    }
#endif
    prefix_path.clear();
    prefix_bytes = 0;
    prefix_tokens = 0;
    prefix_layer_off.clear();
    std::fill(delta_written.begin(), delta_written.end(), 0);
    for (auto & lb : layers) {
        std::fill(lb.mu.begin(), lb.mu.end(), 0.0f);
        lb.has_mu = false;
        lb.end = 0;
        lb.tail_f16.clear();
#if defined(GGML_USE_CUDA)
        if (lb.d_mu) cudaMemset(lb.d_mu, 0, HEAD_DIM * sizeof(float));
#endif
    }
    st = stats{};
}

bool llama_idx_infinity::is_layer_managed(int32_t il) const {
    return il >= 0 && size_t(il) < il_to_mi.size() && il_to_mi[size_t(il)] >= 0;
}

int32_t llama_idx_infinity::layer_index(int32_t il) const {
    if (!is_layer_managed(il)) return -1;
    return il_to_mi[size_t(il)];
}

bool llama_idx_infinity::set_layer_anchor(int32_t mi, const float * mu_128) {
    if (mi < 0 || mi >= n_mqa || !mu_128) return false;
    auto & lb = layers[size_t(mi)];
    std::memcpy(lb.mu.data(), mu_128, HEAD_DIM * sizeof(float));
    lb.has_mu = true;
#if defined(GGML_USE_CUDA)
    if (lb.d_mu) {
        cudaMemcpy(lb.d_mu, lb.mu.data(), HEAD_DIM * sizeof(float), cudaMemcpyHostToDevice);
    }
#endif
    return true;
}

void llama_idx_infinity::set_layer_anchor_from_rows(int32_t mi, const uint16_t * k_f16, int32_t n_rows) {
    if (mi < 0 || mi >= n_mqa || !k_f16 || n_rows <= 0) return;
    double acc[HEAD_DIM] = {};
    const int32_t use_n = std::min<int32_t>(n_rows, 4096);
    int32_t good = 0;
    for (int32_t i = 0; i < use_n; ++i) {
        const uint16_t * row = k_f16 + size_t(i) * HEAD_DIM;
        bool ok = true;
        for (int32_t d = 0; d < HEAD_DIM; ++d) {
            if ((row[d] & 0x7c00u) == 0x7c00u) { ok = false; break; }
        }
        if (!ok) continue;
        for (int32_t d = 0; d < HEAD_DIM; ++d) acc[d] += double(idx_f16_to_f32(row[d]));
        good++;
    }
    if (good == 0) return;
    float mu_f[HEAD_DIM];
    for (int32_t d = 0; d < HEAD_DIM; ++d) mu_f[d] = float(acc[d] / double(good));
    set_layer_anchor(mi, mu_f);
}

void llama_idx_infinity::encode_row_internal(int32_t mi, int32_t slot, const uint16_t * k_f16, bool upload_gpu) {
    auto & lb = layers[size_t(mi)];
    const float * mu_p = lb.mu.data();
    float x[HEAD_DIM];
    bool finite_ok = true;
    float amax = 0.0f;
    for (int32_t d = 0; d < HEAD_DIM; ++d) {
        const float kf = idx_f16_to_f32(k_f16[d]);
        if (!std::isfinite(kf)) { finite_ok = false; break; }
        const float v = kf - mu_p[d];
        x[d] = v;
        const float av = std::fabs(v);
        if (av > amax) amax = av;
    }

    uint32_t c1[WORDS_6B] = {};
    uint32_t c2[48] = {};
    uint16_t sc1_h = 0, e1_h = 0x7c00u, e2_h = 0x7c00u;
    if (finite_ok) {
        const float sc1_raw = (amax > 0.0f) ? (amax / 31.0f) : 1.0f;
        sc1_h = idx_f32_to_f16_rn(sc1_raw);
        const float sc1 = idx_f16_to_f32(sc1_h);
        if (sc1 > 0.0f && std::isfinite(sc1)) {
            int32_t q1[HEAD_DIM];
            int32_t q2[HEAD_DIM];
            int8_t  q2_i8[HEAD_DIM];
            const float inv_sc1 = 1.0f / sc1;
            const int32_t qmax2 = (s2_bits >= 12) ? 2047 : ((s2_bits == 8) ? 127 : 31);
            const float sc2 = sc1 / float(2 * qmax2);
            const float inv_sc2 = 1.0f / sc2;
            double s1 = 0.0, s2 = 0.0;
            for (int32_t d = 0; d < HEAD_DIM; ++d) {
                int32_t v1 = int32_t(std::lrintf(x[d] * inv_sc1));
                v1 = std::max(-31, std::min(31, v1));
                q1[d] = v1;
                const float xh1 = sc1 * float(v1);
                const float r1 = x[d] - xh1;
                s1 += double(r1) * double(r1);
                int32_t v2 = int32_t(std::lrintf(r1 * inv_sc2));
                v2 = std::max(-qmax2, std::min(qmax2, v2));
                q2[d] = v2;
                q2_i8[d] = int8_t(v2);
                const float r2 = x[d] - (xh1 + sc2 * float(v2));
                s2 += double(r2) * double(r2);
            }
            idx_pack_6b_128(q1, c1);
            if (s2_bits == 12) {
                idx_pack_12b_128(q2, c2);
            } else if (s2_bits == 8) {
                std::memcpy(c2, q2_i8, HEAD_DIM);
            } else if (s2_bits == 6) {
                idx_pack_6b_128(q2, c2);
            }
            e1_h = idx_f32_to_f16_up(float(std::sqrt(s1)));
            e2_h = idx_f32_to_f16_up(float(std::sqrt(s2)));
        }
    }
    const uint32_t meta1 = uint32_t(sc1_h) | (uint32_t(e1_h) << 16);

    // Stage 2 (AoS mapped host)
    std::memcpy(lb.h_codes2 + size_t(slot) * size_t(s2_words), s2_bits == 16 ? static_cast<const void *>(k_f16) : c2, s2_codes_bytes);
    lb.h_err2[size_t(slot)] = e2_h;

    // Stage 1 (SoA-32 in VRAM or mapped host tail)
    if (slot < gpu_rows) {
        if (upload_gpu) {
#if defined(GGML_USE_CUDA)
            const int32_t tile = slot >> 5;
            const int32_t off  = slot & 31;
            const size_t base = size_t(tile) * WORDS_6B * 32ULL + size_t(off);
            // Copy one column of the SoA tile, not 24 independent four-byte transfers.
            if (cudaMemcpy2D(lb.d_codes1 + base, 32 * sizeof(uint32_t), c1, sizeof(uint32_t), sizeof(uint32_t), WORDS_6B, cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemcpy(lb.d_meta1 + size_t(slot), &meta1, sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                GGML_ABORT("Indexer Infinity row upload failed");
            }
#endif
        }
    } else {
        const int32_t hslot = slot - gpu_rows;
        const int32_t tile = hslot >> 5;
        const int32_t off  = hslot & 31;
        uint32_t * dst = lb.h_codes1_hi + size_t(tile) * WORDS_6B * 32ULL + size_t(off);
        for (int32_t w = 0; w < WORDS_6B; ++w) dst[size_t(w) * 32ULL] = c1[w];
        lb.h_meta1_hi[size_t(hslot)] = meta1;
    }
}

bool llama_idx_infinity::encode_row_host(int32_t mi, int32_t slot, const uint16_t * k_f16) {
    std::lock_guard<std::mutex> lk(mu);
    if (mi < 0 || mi >= n_mqa || slot < 0 || slot >= ctx_cap || !k_f16) return false;
    encode_row_internal(mi, slot, k_f16, true);
    return true;
}

bool llama_idx_infinity::cache_exact(int32_t mi, int32_t start, int32_t count, const uint16_t * keys) {
    auto & lb = layers[size_t(mi)];
    const int32_t end = start + count;
#if defined(GGML_USE_CUDA)
    if (start < gpu_rows) {
        const size_t bytes = size_t(std::min(gpu_rows, end) - start) * ROW_F16_B;
        auto * dst = reinterpret_cast<uint16_t *>(lb.d_codes1) + size_t(start) * HEAD_DIM;
        if (cudaMemcpy(dst, keys, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    }
#endif
    const int32_t a = std::max(gpu_rows, start);
    const int32_t b = std::min(end, gpu_rows + host_hi_rows);
    if (a < b) {
        auto * dst = reinterpret_cast<uint16_t *>(lb.h_codes2) + size_t(a - gpu_rows) * HEAD_DIM;
        std::memcpy(dst, keys + size_t(a - start) * HEAD_DIM, size_t(b - a) * ROW_F16_B);
    }
    lb.end = std::max(lb.end, end);
    return true;
}

bool llama_idx_infinity::write_layer_bulk(int32_t il, int32_t p0, int32_t n_tokens, const uint16_t * k_f16) {
    std::lock_guard<std::mutex> lk(mu);
    const int32_t mi = layer_index(il);
    if (mi < 0 || p0 < 0 || n_tokens <= 0 || p0 + n_tokens > ctx_cap || !k_f16) return false;
    auto & lb = layers[size_t(mi)];
    if (!tiled && !lb.has_mu && p0 == 0) {
        set_layer_anchor_from_rows(mi, k_f16, n_tokens);
    }

    // Write exact F16 rows to delta_fd in aligned 4 MiB chunks (handling unaligned tail via tail_f16).
    if (delta_fd >= 0) {
        int32_t done = 0;
        while (done < n_tokens) {
            const int32_t slot = p0 + done;
            const int32_t cnt = std::min<int32_t>(n_tokens - done, int32_t(bulk_io_bytes / ROW_F16_B));
            const size_t bytes = size_t(cnt) * ROW_F16_B;
            const uint64_t foff = delta_file_off(mi, slot);
            if ((foff & 4095ULL) == 0 && (bytes & 4095ULL) == 0) {
                std::memcpy(bulk_io_buf, k_f16 + size_t(done) * HEAD_DIM, bytes);
                if (!idx_pwrite_all(delta_fd, bulk_io_buf, bytes, foff)) {
                    LLAMA_LOG_ERROR("idx-infinity: delta bulk write failed (mi=%d p0=%d errno=%d)\n", mi, slot, errno);
                    return false;
                }
                for (int32_t i = 0; i < cnt; ++i) {
                    const int32_t s = slot + i;
                    delta_written[size_t(mi) * delta_stride_bytes + size_t(s >> 3)] |= uint8_t(1u << (s & 7));
                    lb.tail_f16.erase(s);
                }
                done += cnt;
            } else {
                // Keep small unaligned head/tail rows in tail_f16 (and flush aligned middle spans next loop).
                std::array<uint16_t, HEAD_DIM> row;
                std::memcpy(row.data(), k_f16 + size_t(done) * HEAD_DIM, ROW_F16_B);
                lb.tail_f16[slot] = row;
                done += 1;
            }
        }
    } else {
        for (int32_t i = 0; i < n_tokens; ++i) {
            std::array<uint16_t, HEAD_DIM> row;
            std::memcpy(row.data(), k_f16 + size_t(i) * HEAD_DIM, ROW_F16_B);
            lb.tail_f16[p0 + i] = row;
        }
    }

    if (tiled) return cache_exact(mi, p0, n_tokens, k_f16);

    // Batch-encode Stage 1 (SoA-32) + Stage 2 (AoS-24) and upload any GPU rows in tile order.
    const int32_t s_end = p0 + n_tokens;
    for (int32_t s = p0; s < s_end; ++s) {
        encode_row_internal(mi, s, k_f16 + size_t(s - p0) * HEAD_DIM, false);
    }
#if defined(GGML_USE_CUDA)
    if (p0 < gpu_rows) {
        const int32_t g_end = std::min(s_end, gpu_rows);
        const int32_t t0 = p0 >> 5;
        const int32_t t1 = (g_end + 31) >> 5;
        std::vector<uint32_t> tile_c1(size_t(t1 - t0) * WORDS_6B * 32ULL, 0);
        std::vector<uint32_t> tile_m1(size_t(t1 - t0) * 32ULL, 0);
        // Download partial edge tiles if unaligned so untouched rows stay intact.
        if ((p0 & 31) != 0) {
            cudaMemcpy(tile_c1.data(), lb.d_codes1 + size_t(t0) * WORDS_6B * 32ULL, WORDS_6B * 32ULL * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(tile_m1.data(), lb.d_meta1 + size_t(t0) * 32ULL, 32ULL * 4, cudaMemcpyDeviceToHost);
        }
        if (t1 > t0 + 1 && (g_end & 31) != 0) {
            const size_t last = size_t(t1 - t0 - 1);
            cudaMemcpy(tile_c1.data() + last * WORDS_6B * 32ULL, lb.d_codes1 + size_t(t1 - 1) * WORDS_6B * 32ULL, WORDS_6B * 32ULL * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(tile_m1.data() + last * 32ULL, lb.d_meta1 + size_t(t1 - 1) * 32ULL, 32ULL * 4, cudaMemcpyDeviceToHost);
        }
        // Re-encode just [p0, g_end) directly into the staging tile buffer.
        const float * mu_p = lb.mu.data();
        for (int32_t s = p0; s < g_end; ++s) {
            const uint16_t * kr = k_f16 + size_t(s - p0) * HEAD_DIM;
            float x[HEAD_DIM];
            bool ok = true;
            float amax = 0.0f;
            for (int32_t d = 0; d < HEAD_DIM; ++d) {
                const float kf = idx_f16_to_f32(kr[d]);
                if (!std::isfinite(kf)) { ok = false; break; }
                const float v = kf - mu_p[d];
                x[d] = v;
                amax = std::max(amax, std::fabs(v));
            }
            uint32_t c1[WORDS_6B] = {};
            uint16_t sc1_h = 0, e1_h = 0x7c00u;
            if (ok) {
                sc1_h = idx_f32_to_f16_rn(amax > 0.0f ? (amax / 31.0f) : 1.0f);
                const float sc1 = idx_f16_to_f32(sc1_h);
                if (sc1 > 0.0f && std::isfinite(sc1)) {
                    int32_t q1[HEAD_DIM];
                    const float inv = 1.0f / sc1;
                    double s1 = 0.0;
                    for (int32_t d = 0; d < HEAD_DIM; ++d) {
                        int32_t v = std::max(-31, std::min(31, int32_t(std::lrintf(x[d] * inv))));
                        q1[d] = v;
                        const float r = x[d] - sc1 * float(v);
                        s1 += double(r) * double(r);
                    }
                    idx_pack_6b_128(q1, c1);
                    e1_h = idx_f32_to_f16_up(float(std::sqrt(s1)));
                }
            }
            const int32_t rel = s - t0 * 32;
            const int32_t lt = rel >> 5;
            const int32_t lo = rel & 31;
            for (int32_t w = 0; w < WORDS_6B; ++w) tile_c1[size_t(lt) * WORDS_6B * 32ULL + size_t(w) * 32ULL + size_t(lo)] = c1[w];
            tile_m1[size_t(rel)] = uint32_t(sc1_h) | (uint32_t(e1_h) << 16);
        }
        cudaMemcpy(lb.d_codes1 + size_t(t0) * WORDS_6B * 32ULL, tile_c1.data(), tile_c1.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(lb.d_meta1 + size_t(t0) * 32ULL, tile_m1.data(), tile_m1.size() * 4, cudaMemcpyHostToDevice);
    }
#endif
    return true;
}

bool llama_idx_infinity::resolve_exact_file(int32_t mi, int32_t slot, int & out_fd, uint64_t & out_off) const {
    const uint8_t dbit = delta_written[size_t(mi) * delta_stride_bytes + size_t(slot >> 3)];
    if (delta_fd >= 0 && (dbit & uint8_t(1u << (slot & 7)))) {
        out_fd = delta_fd;
        out_off = delta_file_off(mi, slot);
        return true;
    }
    if (prefix_fd >= 0 && uint32_t(slot) < prefix_tokens && size_t(mi) < prefix_layer_off.size()) {
        out_fd = prefix_fd;
        out_off = prefix_layer_off[size_t(mi)] + uint64_t(slot) * ROW_F16_B;
        return true;
    }
    return false;
}

bool llama_idx_infinity::read_exact_row(int32_t mi, int32_t slot, uint16_t * out_f16) {
    if (mi < 0 || mi >= n_mqa || slot < 0 || slot >= ctx_cap || !out_f16) return false;
    auto & lb = layers[size_t(mi)];
    auto it = lb.tail_f16.find(slot);
    if (it != lb.tail_f16.end()) {
        std::memcpy(out_f16, it->second.data(), ROW_F16_B);
        return true;
    }
    int fd = -1;
    uint64_t off = 0;
    if (!resolve_exact_file(mi, slot, fd, off)) return false;
    const uint64_t aoff = off & ~4095ULL;
    const uint64_t lead = off - aoff;
    const size_t rlen = (lead + ROW_F16_B <= 4096) ? 4096 : 8192;
    const bool is_pfx = (fd == prefix_fd && prefix_bytes > 0);
    if (!idx_pread_eof_ok(fd, s3_pool, rlen, aoff, prefix_bytes, is_pfx)) return false;
    std::memcpy(out_f16, s3_pool + lead, ROW_F16_B);
    return true;
}

bool llama_idx_infinity::read_layer_bulk(int32_t il, int32_t p0, int32_t n_tokens, uint16_t * k_f16) {
    std::lock_guard<std::mutex> lk(mu);
    const int32_t mi = layer_index(il);
    if (mi < 0 || p0 < 0 || n_tokens <= 0 || p0 + n_tokens > ctx_cap || !k_f16) return false;
    auto & lb = layers[size_t(mi)];
    int32_t done = 0;
    while (done < n_tokens) {
        const int32_t s0 = p0 + done;
        int fd0 = -1;
        uint64_t off0 = 0;
        const bool in_tail0 = (lb.tail_f16.find(s0) != lb.tail_f16.end());
        if (in_tail0) {
            std::memcpy(k_f16 + size_t(done) * HEAD_DIM, lb.tail_f16[s0].data(), ROW_F16_B);
            done++;
            continue;
        }
        if (!resolve_exact_file(mi, s0, fd0, off0)) return false;
        int32_t run = 1;
        const int32_t max_run = std::min<int32_t>(n_tokens - done, int32_t((bulk_io_bytes - 8192) / ROW_F16_B));
        while (run < max_run) {
            const int32_t sr = s0 + run;
            if (lb.tail_f16.find(sr) != lb.tail_f16.end()) break;
            int fdr = -1;
            uint64_t offr = 0;
            if (!resolve_exact_file(mi, sr, fdr, offr) || fdr != fd0 || offr != off0 + uint64_t(run) * ROW_F16_B) break;
            run++;
        }
        const uint64_t aoff = off0 & ~4095ULL;
        const uint64_t lead = off0 - aoff;
        const size_t raw_b = size_t(run) * ROW_F16_B;
        const size_t alen = (size_t(lead) + raw_b + 4095ULL) & ~4095ULL;
        const bool is_pfx = (fd0 == prefix_fd && prefix_bytes > 0);
        if (!idx_pread_eof_ok(fd0, bulk_io_buf, alen, aoff, prefix_bytes, is_pfx)) return false;
        st.stage3_ssd_bytes += alen;
        st.stage3_ssd_ops++;
        st.stage3_ssd_pg += alen / 4096;
        std::memcpy(k_f16 + size_t(done) * HEAD_DIM, bulk_io_buf + lead, raw_b);
        done += run;
    }
    return true;
}

bool llama_idx_infinity::continuum_import_kv_cache_v1(
        const std::string & blob_path,
        uint64_t blob_bytes,
        uint32_t n_tokens,
        bool verify_checksums,
        const std::string & expected_sha256,
        uint64_t & out_read_bytes,
        uint64_t & out_h2d_bytes,
        std::string & out_err) {
    out_read_bytes = 0;
    out_h2d_bytes = 0;
    reset();
    std::lock_guard<std::mutex> lk(mu);
    if (int32_t(n_tokens) > ctx_cap) {
        out_err = "idx-infinity: n_tokens exceeds ctx_cap";
        return false;
    }
#if defined(__linux__)
    int fd = open(blob_path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) fd = open(blob_path.c_str(), O_RDONLY);
    if (fd < 0) {
        out_err = "idx-infinity: failed opening idx_kv blob";
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || uint64_t(st.st_size) != blob_bytes) {
        close(fd);
        out_err = "idx-infinity: idx_kv blob size mismatch";
        return false;
    }

    // Read header using plain buffered fd so arbitrary offsets parse cleanly.
    int bfd = open(blob_path.c_str(), O_RDONLY);
    if (bfd < 0) {
        close(fd);
        out_err = "idx-infinity: failed opening buffered idx_kv blob";
        return false;
    }
    uint32_t n_stream = 0, cell_count = 0;
    uint64_t off = 0;
    if (!idx_pread_all(bfd, &n_stream, 4, off) || !idx_pread_all(bfd, &cell_count, 4, off + 4) ||
        n_stream != 1 || cell_count != n_tokens) {
        close(bfd); close(fd);
        out_err = "idx-infinity: unsupported idx_kv header (expected single-stream contiguous)";
        return false;
    }
    off += 8;
    // Skip contiguous cell metadata (12 B/cell: pos i32, n_seq u32, seq_id i32) and verify contiguity.
    std::vector<uint8_t> meta_buf(size_t(n_tokens) * 12);
    if (!idx_pread_all(bfd, meta_buf.data(), meta_buf.size(), off)) {
        close(bfd); close(fd);
        out_err = "idx-infinity: short read on idx_kv meta";
        return false;
    }
    off += meta_buf.size();

    uint32_t v_trans = 0, n_layer_blob = 0, n_rot_k = 0, n_rot_v = 0;
    if (!idx_pread_all(bfd, &v_trans, 4, off) ||
        !idx_pread_all(bfd, &n_layer_blob, 4, off + 4) ||
        !idx_pread_all(bfd, &n_rot_k, 4, off + 8) ||
        !idx_pread_all(bfd, &n_rot_v, 4, off + 12) ||
        n_layer_blob != uint32_t(n_mqa)) {
        close(bfd); close(fd);
        out_err = "idx-infinity: idx_kv layer header mismatch";
        return false;
    }
    off += 16;

    prefix_layer_off.assign(size_t(n_mqa), 0);
    for (int32_t mi = 0; mi < n_mqa; ++mi) {
        int32_t k_type = -1;
        uint64_t k_row_sz = 0;
        if (!idx_pread_all(bfd, &k_type, 4, off) || !idx_pread_all(bfd, &k_row_sz, 8, off + 4) ||
            k_type != 1 || k_row_sz != ROW_F16_B) {
            close(bfd); close(fd);
            out_err = "idx-infinity: expected F16 256B rows in idx_kv blob";
            return false;
        }
        off += 12;
        prefix_layer_off[size_t(mi)] = off;
        off += uint64_t(n_tokens) * ROW_F16_B;
    }
    if (off != blob_bytes) {
        close(bfd); close(fd);
        out_err = "idx-infinity: trailing bytes in idx_kv blob";
        return false;
    }

    // Optional streaming SHA-256 verification of the whole blob.
    if (verify_checksums) {
        continuum_sha256_ctx sha;
        std::vector<uint8_t> vbuf(4ULL * 1024 * 1024);
        uint64_t pos = 0;
        while (pos < blob_bytes) {
            const size_t take = size_t(std::min<uint64_t>(vbuf.size(), blob_bytes - pos));
            if (!idx_pread_all(bfd, vbuf.data(), take, pos)) {
                close(bfd); close(fd);
                out_err = "idx-infinity: read failed during SHA-256 verification";
                return false;
            }
            sha.update(vbuf.data(), take);
            pos += take;
        }
        if (sha.final_hex() != expected_sha256) {
            close(bfd); close(fd);
            out_err = "idx-infinity: idx_kv SHA-256 mismatch";
            return false;
        }
    }

    // Stream each layer once through buffered fd to build anchor mu + Stage 1 (6b) + Stage 2 (6b).
    const int32_t step_rows = 4096;
    std::vector<uint16_t> chunk(size_t(step_rows) * HEAD_DIM);
    for (int32_t mi = 0; mi < n_mqa; ++mi) {
        const uint64_t l_off = prefix_layer_off[size_t(mi)];
        if (tiled) {
            const int32_t hot = std::min(int32_t(n_tokens), gpu_rows + host_hi_rows);
            for (int32_t r = 0; r < hot; r += step_rows) {
                const int32_t n = std::min(step_rows, hot - r);
                if (!idx_pread_all(bfd, chunk.data(), size_t(n) * ROW_F16_B, l_off + size_t(r) * ROW_F16_B) ||
                    !cache_exact(mi, r, n, chunk.data())) {
                    close(bfd); close(fd);
                    out_err = "idx-infinity: failed restoring exact F16 tier";
                    return false;
                }
            }
            layers[size_t(mi)].end = n_tokens;
            out_h2d_bytes += size_t(std::min(int32_t(n_tokens), gpu_rows)) * ROW_F16_B;
            continue;
        }
        const int32_t first_n = std::min<int32_t>(int32_t(n_tokens), step_rows);
        if (first_n > 0) {
            if (!idx_pread_all(bfd, chunk.data(), size_t(first_n) * ROW_F16_B, l_off)) {
                close(bfd); close(fd);
                out_err = "idx-infinity: failed reading layer anchor chunk";
                return false;
            }
            set_layer_anchor_from_rows(mi, chunk.data(), first_n);
        }
        auto & lb = layers[size_t(mi)];
        const int32_t g_end = std::min<int32_t>(int32_t(n_tokens), gpu_rows);
        std::vector<uint32_t> gpu_c1;
        std::vector<uint32_t> gpu_m1;
        if (g_end > 0) {
            const int32_t gt = (g_end + 31) >> 5;
            gpu_c1.assign(size_t(gt) * WORDS_6B * 32ULL, 0);
            gpu_m1.assign(size_t(gt) * 32ULL, 0);
        }
        const float * mu_p = lb.mu.data();
        for (int32_t r0 = 0; r0 < int32_t(n_tokens); r0 += step_rows) {
            const int32_t cnt = std::min<int32_t>(step_rows, int32_t(n_tokens) - r0);
            if (r0 > 0) {
                if (!idx_pread_all(bfd, chunk.data(), size_t(cnt) * ROW_F16_B, l_off + uint64_t(r0) * ROW_F16_B)) {
                    close(bfd); close(fd);
                    out_err = "idx-infinity: failed reading idx_kv layer chunk";
                    return false;
                }
            }
            for (int32_t i = 0; i < cnt; ++i) {
                const int32_t slot = r0 + i;
                const uint16_t * kr = chunk.data() + size_t(i) * HEAD_DIM;
                float x[HEAD_DIM];
                bool ok = true;
                float amax = 0.0f;
                for (int32_t d = 0; d < HEAD_DIM; ++d) {
                    const float kf = idx_f16_to_f32(kr[d]);
                    if (!std::isfinite(kf)) { ok = false; break; }
                    const float v = kf - mu_p[d];
                    x[d] = v;
                    amax = std::max(amax, std::fabs(v));
                }
                uint32_t c1[WORDS_6B] = {};
                uint32_t c2[48] = {};
                uint16_t sc1_h = 0, e1_h = 0x7c00u, e2_h = 0x7c00u;
                if (ok) {
                    sc1_h = idx_f32_to_f16_rn(amax > 0.0f ? (amax / 31.0f) : 1.0f);
                    const float sc1 = idx_f16_to_f32(sc1_h);
                    if (sc1 > 0.0f && std::isfinite(sc1)) {
                        int32_t q1[HEAD_DIM], q2[HEAD_DIM];
                        int8_t  q2_i8[HEAD_DIM];
                        const float inv1 = 1.0f / sc1;
                        const int32_t qmax2 = (s2_bits >= 12) ? 2047 : ((s2_bits == 8) ? 127 : 31);
                        const float sc2 = sc1 / float(2 * qmax2);
                        const float inv2 = 1.0f / sc2;
                        double s1 = 0.0, s2 = 0.0;
                        for (int32_t d = 0; d < HEAD_DIM; ++d) {
                            const int32_t v1 = std::max(-31, std::min(31, int32_t(std::lrintf(x[d] * inv1))));
                            q1[d] = v1;
                            const float xh1 = sc1 * float(v1);
                            const float r1 = x[d] - xh1;
                            s1 += double(r1) * double(r1);
                            const int32_t v2 = std::max(-qmax2, std::min(qmax2, int32_t(std::lrintf(r1 * inv2))));
                            q2[d] = v2;
                            q2_i8[d] = int8_t(v2);
                            const float r2 = x[d] - (xh1 + sc2 * float(v2));
                            s2 += double(r2) * double(r2);
                        }
                        idx_pack_6b_128(q1, c1);
                        if (s2_bits == 12) {
                            idx_pack_12b_128(q2, c2);
                        } else if (s2_bits == 8) {
                            std::memcpy(c2, q2_i8, HEAD_DIM);
                        } else if (s2_bits == 6) {
                            idx_pack_6b_128(q2, c2);
                        }
                        e1_h = idx_f32_to_f16_up(float(std::sqrt(s1)));
                        e2_h = idx_f32_to_f16_up(float(std::sqrt(s2)));
                    }
                }
                const uint32_t meta1 = uint32_t(sc1_h) | (uint32_t(e1_h) << 16);
                std::memcpy(lb.h_codes2 + size_t(slot) * size_t(s2_words), s2_bits == 16 ? static_cast<const void *>(kr) : c2, s2_codes_bytes);
                lb.h_err2[size_t(slot)] = e2_h;
                if (slot < gpu_rows) {
                    const int32_t t = slot >> 5;
                    const int32_t o = slot & 31;
                    for (int32_t w = 0; w < WORDS_6B; ++w) {
                        gpu_c1[size_t(t) * WORDS_6B * 32ULL + size_t(w) * 32ULL + size_t(o)] = c1[w];
                    }
                    gpu_m1[size_t(slot)] = meta1;
                } else {
                    const int32_t hs = slot - gpu_rows;
                    const int32_t t = hs >> 5;
                    const int32_t o = hs & 31;
                    uint32_t * dst = lb.h_codes1_hi + size_t(t) * WORDS_6B * 32ULL + size_t(o);
                    for (int32_t w = 0; w < WORDS_6B; ++w) dst[size_t(w) * 32ULL] = c1[w];
                    lb.h_meta1_hi[size_t(hs)] = meta1;
                }
            }
        }
#if defined(GGML_USE_CUDA)
        if (!gpu_c1.empty()) {
            cudaMemcpy(lb.d_codes1, gpu_c1.data(), gpu_c1.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(lb.d_meta1, gpu_m1.data(), gpu_m1.size() * 4, cudaMemcpyHostToDevice);
            out_h2d_bytes += gpu_c1.size() * 4 + gpu_m1.size() * 4;
        }
#endif
    }
    (void) posix_fadvise(bfd, 0, 0, POSIX_FADV_DONTNEED);
    close(bfd);
    prefix_fd = fd;
    prefix_path = blob_path;
    prefix_bytes = blob_bytes;
    prefix_tokens = n_tokens;
    out_read_bytes = blob_bytes;
    return true;
#else
    (void) blob_path; (void) blob_bytes; (void) n_tokens; (void) verify_checksums; (void) expected_sha256;
    out_err = "idx-infinity: unsupported platform";
    return false;
#endif
}

bool llama_idx_infinity::continuum_export_kv_cache_v1(
        const uint8_t * meta_hdr,
        size_t meta_hdr_bytes,
        uint32_t n_tokens,
        void * sink_ctx,
        bool (*sink_write)(void * ctx, const void * data, size_t len),
        std::string & out_err) {
    std::lock_guard<std::mutex> lk(mu);
    if (!meta_hdr || meta_hdr_bytes == 0 || !sink_write || int32_t(n_tokens) > ctx_cap) {
        out_err = "idx-infinity export: invalid arguments";
        return false;
    }
    if (!sink_write(sink_ctx, meta_hdr, meta_hdr_bytes)) {
        out_err = "idx-infinity export: failed writing meta header";
        return false;
    }
    const uint32_t v_trans = 0, n_layer_out = uint32_t(n_mqa), n_rot_k = 0, n_rot_v = 0;
    if (!sink_write(sink_ctx, &v_trans, 4) ||
        !sink_write(sink_ctx, &n_layer_out, 4) ||
        !sink_write(sink_ctx, &n_rot_k, 4) ||
        !sink_write(sink_ctx, &n_rot_v, 4)) {
        out_err = "idx-infinity export: failed writing layer header";
        return false;
    }
    const int32_t step_rows = 4096;
    std::vector<uint16_t> buf(size_t(step_rows) * HEAD_DIM);
    for (int32_t mi = 0; mi < n_mqa; ++mi) {
        const int32_t k_type = 1; // GGML_TYPE_F16
        const uint64_t k_row_sz = ROW_F16_B;
        if (!sink_write(sink_ctx, &k_type, 4) || !sink_write(sink_ctx, &k_row_sz, 8)) {
            out_err = "idx-infinity export: failed writing k header";
            return false;
        }
        auto & lb = layers[size_t(mi)];
        for (int32_t r0 = 0; r0 < int32_t(n_tokens); r0 += step_rows) {
            const int32_t cnt = std::min<int32_t>(step_rows, int32_t(n_tokens) - r0);
            int32_t done = 0;
            while (done < cnt) {
                const int32_t s0 = r0 + done;
                if (lb.tail_f16.find(s0) != lb.tail_f16.end()) {
                    std::memcpy(buf.data() + size_t(done) * HEAD_DIM, lb.tail_f16[s0].data(), ROW_F16_B);
                    done++;
                    continue;
                }
                int fd0 = -1;
                uint64_t off0 = 0;
                if (!resolve_exact_file(mi, s0, fd0, off0)) {
                    out_err = "idx-infinity export: missing exact F16 row";
                    return false;
                }
                int32_t run = 1;
                while (done + run < cnt) {
                    const int32_t sr = s0 + run;
                    if (lb.tail_f16.find(sr) != lb.tail_f16.end()) break;
                    int fdr = -1;
                    uint64_t offr = 0;
                    if (!resolve_exact_file(mi, sr, fdr, offr) || fdr != fd0 || offr != off0 + uint64_t(run) * ROW_F16_B) break;
                    run++;
                }
                const uint64_t aoff = off0 & ~4095ULL;
                const uint64_t lead = off0 - aoff;
                const size_t raw_b = size_t(run) * ROW_F16_B;
                const size_t alen = (size_t(lead) + raw_b + 4095ULL) & ~4095ULL;
                const bool is_pfx = (fd0 == prefix_fd && prefix_bytes > 0);
                if (!idx_pread_eof_ok(fd0, bulk_io_buf, alen, aoff, prefix_bytes, is_pfx)) {
                    out_err = "idx-infinity export: read error";
                    return false;
                }
                std::memcpy(buf.data() + size_t(done) * HEAD_DIM, bulk_io_buf + lead, raw_b);
                done += run;
            }
            if (!sink_write(sink_ctx, buf.data(), size_t(cnt) * ROW_F16_B)) {
                out_err = "idx-infinity export: short write";
                return false;
            }
        }
    }
    return true;
}

bool llama_idx_infinity::append_row_f32(int32_t il, int32_t slot, const float * k_cur_f32, gpu_layer_desc & out_desc) {
    std::lock_guard<std::mutex> lk(mu);
    const int32_t mi = layer_index(il);
    if (mi < 0 || slot < 0 || slot >= ctx_cap || !k_cur_f32) return false;
    std::array<uint16_t, HEAD_DIM> row;
    for (int32_t d = 0; d < HEAD_DIM; ++d) row[size_t(d)] = idx_f32_to_f16_rn(k_cur_f32[d]);
    auto & lb = layers[size_t(mi)];
    lb.tail_f16[slot] = row;
#if defined(__linux__)
    // The decode path also ingests prompt rows. Spill full, contiguous 64 KiB runs, not individual keys.
    constexpr int32_t run = 65536 / ROW_F16_B;
    if (delta_fd >= 0 && (slot + 1) % run == 0 && lb.tail_f16.size() >= run) {
        const int32_t first = slot + 1 - run;
        int32_t i = 0;
        for (; i < run; ++i) {
            const auto it = lb.tail_f16.find(first + i);
            if (it == lb.tail_f16.end()) break;
            std::memcpy(bulk_io_buf + i * ROW_F16_B, it->second.data(), ROW_F16_B);
        }
        if (i == run) {
            if (!idx_pwrite_all(delta_fd, bulk_io_buf, run * ROW_F16_B, delta_file_off(mi, first))) return false;
            st.delta_bytes += run * ROW_F16_B;
            std::memset(delta_written.data() + size_t(mi) * delta_stride_bytes + first / 8, 0xff, run / 8);
            for (int32_t s = first; s <= slot; ++s) lb.tail_f16.erase(s);
        }
    }
#endif
    if (tiled) {
        // The CUDA op appends the device tier on its own stream, once per batch.
        if (slot >= gpu_rows && !cache_exact(mi, slot, 1, row.data())) return false;
        lb.end = std::max(lb.end, slot + 1);
    } else {
        encode_row_internal(mi, slot, row.data(), true);
    }
    st.appends++;

    out_desc.d_mu = lb.d_mu;
    out_desc.d_codes1 = lb.d_codes1;
    out_desc.d_meta1 = lb.d_meta1;
    out_desc.h_codes1_hi = static_cast<const uint32_t *>(lb.dev_codes1_hi);
    out_desc.h_meta1_hi = static_cast<const uint32_t *>(lb.dev_meta1_hi);
    out_desc.h_codes2 = static_cast<const uint32_t *>(lb.dev_codes2);
    out_desc.h_err2 = static_cast<const uint16_t *>(lb.dev_err2);
    out_desc.gpu_rows = gpu_rows;
    out_desc.ctx_cap = ctx_cap;
    out_desc.s2_bits = s2_bits;
    return true;
}

bool llama_idx_infinity::read_exact_batch(int32_t mi, const int32_t * slots, int32_t count, std::vector<uint16_t> & out_rows) {
    out_rows.resize(size_t(count) * HEAD_DIM);
    if (count <= 0) return true;
    auto & lb = layers[size_t(mi)];

    // In F16 mode the mapped refinement table is also the authoritative boundary store.
    if (tiled) return false;
    if (s2_bits == 16) {
        for (int32_t i = 0; i < count; ++i) {
            if (slots[i] < 0 || slots[i] >= ctx_cap) return false;
            std::memcpy(out_rows.data() + size_t(i) * HEAD_DIM, lb.h_codes2 + size_t(slots[i]) * s2_words, ROW_F16_B);
        }
        return true;
    }

    struct disk_item {
        int      fd;
        uint64_t aoff;
        uint32_t lead;
        uint16_t rlen;
        int32_t  out_i;
    };
    std::vector<disk_item> items;
    items.reserve(size_t(count));
    for (int32_t i = 0; i < count; ++i) {
        const int32_t s = slots[i];
        auto it = lb.tail_f16.find(s);
        if (it != lb.tail_f16.end()) {
            std::memcpy(out_rows.data() + size_t(i) * HEAD_DIM, it->second.data(), ROW_F16_B);
            st.stage3_tail_hits++;
            continue;
        }
        int fd = -1;
        uint64_t off = 0;
        if (!resolve_exact_file(mi, s, fd, off)) return false;
        const uint64_t aoff = off & ~4095ULL;
        const uint32_t lead = uint32_t(off - aoff);
        const uint16_t rlen = uint16_t((lead + ROW_F16_B <= 4096) ? 4096 : 8192);
        items.push_back({ fd, aoff, lead, rlen, i });
    }
    if (items.empty()) return true;

    std::sort(items.begin(), items.end(), [](const disk_item & a, const disk_item & b) {
        if (a.fd != b.fd) return a.fd < b.fd;
        return a.aoff < b.aoff;
    });

    // Deduplicate aligned 4 KiB pages into a compact batch (8 KiB straddlers become two 4 KiB pages or 1 8K read).
    struct uniq_pg {
        int fd;
        uint64_t aoff;
        size_t len;
        size_t buf_off;
    };
    std::vector<uniq_pg> pgs;
    pgs.reserve(items.size());
    std::vector<int32_t> item_pg(items.size(), -1);
    size_t pool_used = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        if (!pgs.empty() && pgs.back().fd == items[i].fd &&
            items[i].aoff >= pgs.back().aoff &&
            items[i].aoff + items[i].lead + ROW_F16_B <= pgs.back().aoff + pgs.back().len) {
            item_pg[i] = int32_t(pgs.size() - 1);
            continue;
        }
        const size_t len = items[i].rlen;
        if (pool_used + len > s3_pool_cap) {
            // Drain chunked if a single worst-case fallback batch exceeds 8 MiB.
            break;
        }
        item_pg[i] = int32_t(pgs.size());
        pgs.push_back({ items[i].fd, items[i].aoff, len, pool_used });
        pool_used += len;
    }

    auto exec_pages = [&](const std::vector<uniq_pg> & batch) -> bool {
        if (batch.empty()) return true;
        const double t0 = idx_now_ms();
        if (io_cb) io_cb(io_cb_user, true);
        bool ok = true;
        uint64_t bytes = 0;
        uint64_t n_ops = uint64_t(batch.size());
#if defined(__linux__)
        if (ring && batch.size() > 1) {
            static constexpr int MAX_QD  = 64;
            static constexpr int MAX_IOV = 32;
            const int qd = std::min(MAX_QD, std::max(1, s3_qd));
            const int wait_min = std::min(qd, std::max(1, s3_wait_min));
            const int max_iov = std::min(MAX_IOV, std::max(1, s3_coalesce_iov));
            struct run_t { size_t beg; int cnt; };
            std::vector<run_t> runs;
            runs.reserve(batch.size());
            for (size_t i = 0; i < batch.size(); ) {
                int cnt = 1;
                while (i + size_t(cnt) < batch.size() && cnt < max_iov &&
                       batch[i + size_t(cnt)].fd == batch[i].fd &&
                       batch[i + size_t(cnt)].aoff == batch[i + size_t(cnt - 1)].aoff + batch[i + size_t(cnt - 1)].len &&
                       !(batch[i + size_t(cnt - 1)].fd == prefix_fd && prefix_bytes > 0 &&
                         batch[i + size_t(cnt - 1)].aoff + batch[i + size_t(cnt - 1)].len >= prefix_bytes)) {
                    cnt++;
                }
                runs.push_back({ i, cnt });
                i += size_t(cnt);
            }
            n_ops = uint64_t(runs.size());
            struct sqe_ctx {
                struct iovec iovs[MAX_IOV];
                int fd;
                uint64_t aoff;
                size_t total_len;
            };
            sqe_ctx ctxs[MAX_QD];
            int free_ctx[MAX_QD];
            for (int i = 0; i < qd; ++i) free_ctx[i] = i;
            int free_top = qd;

            size_t issued = 0, done = 0;
            int inflight = 0;
            while (done < runs.size()) {
                while (inflight < qd && issued < runs.size() && free_top > 0) {
                    io_uring_sqe * sqe = io_uring_get_sqe(ring);
                    if (!sqe) break;
                    const int ci = free_ctx[--free_top];
                    const run_t & rd = runs[issued];
                    sqe_ctx & sc = ctxs[ci];
                    sc.fd = batch[rd.beg].fd;
                    sc.aoff = batch[rd.beg].aoff;
                    sc.total_len = 0;
                    for (int k = 0; k < rd.cnt; ++k) {
                        const auto & pg = batch[rd.beg + size_t(k)];
                        sc.iovs[k].iov_base = s3_pool + pg.buf_off;
                        sc.iovs[k].iov_len  = pg.len;
                        sc.total_len += pg.len;
                    }
                    if (rd.cnt == 1) {
                        io_uring_prep_read(sqe, sc.fd, sc.iovs[0].iov_base, sc.iovs[0].iov_len, off_t(sc.aoff));
                    } else {
                        io_uring_prep_readv(sqe, sc.fd, sc.iovs, rd.cnt, off_t(sc.aoff));
                    }
                    sqe->user_data = uint64_t(ci);
                    issued++;
                    inflight++;
                }
                io_uring_submit_and_wait(ring, std::min(wait_min, inflight));
                io_uring_cqe * cqe;
                unsigned head;
                int cnt = 0;
                io_uring_for_each_cqe(ring, head, cqe) {
                    const int ci = int(cqe->user_data);
                    const sqe_ctx & sc = ctxs[ci];
                    const int min_ok = (sc.fd == prefix_fd && prefix_bytes > 0 && sc.aoff < prefix_bytes)
                        ? int(std::min<uint64_t>(sc.total_len, prefix_bytes - sc.aoff))
                        : int(sc.total_len);
                    if (cqe->res < min_ok) ok = false;
                    else bytes += uint64_t(cqe->res);
                    free_ctx[free_top++] = ci;
                    done++;
                    inflight--;
                    cnt++;
                }
                io_uring_cq_advance(ring, cnt);
            }
        } else
#endif
        {
            for (const auto & pg : batch) {
                const bool is_pfx = (pg.fd == prefix_fd && prefix_bytes > 0);
                if (!idx_pread_eof_ok(pg.fd, s3_pool + pg.buf_off, pg.len, pg.aoff, prefix_bytes, is_pfx)) { ok = false; break; }
                bytes += (is_pfx && pg.aoff < prefix_bytes)
                    ? std::min<uint64_t>(pg.len, prefix_bytes - pg.aoff)
                    : pg.len;
            }
        }
        if (io_cb) io_cb(io_cb_user, false);
        st.stage3_io_ms += idx_now_ms() - t0;
        st.stage3_ssd_ops += n_ops;
        st.stage3_ssd_pg += uint64_t(bytes / 4096);
        st.stage3_ssd_bytes += bytes;
        return ok;
    };

    // Handle full items list cleanly in <= 8 MiB page batches.
    size_t cur = 0;
    while (cur < items.size()) {
        pgs.clear();
        pool_used = 0;
        size_t end = cur;
        for (; end < items.size(); ++end) {
            if (!pgs.empty() && pgs.back().fd == items[end].fd &&
                items[end].aoff >= pgs.back().aoff &&
                items[end].aoff + items[end].lead + ROW_F16_B <= pgs.back().aoff + pgs.back().len) {
                item_pg[end] = int32_t(pgs.size() - 1);
                continue;
            }
            const size_t len = items[end].rlen;
            if (pool_used + len > s3_pool_cap) break;
            item_pg[end] = int32_t(pgs.size());
            pgs.push_back({ items[end].fd, items[end].aoff, len, pool_used });
            pool_used += len;
        }
        if (!exec_pages(pgs)) return false;
        for (size_t i = cur; i < end; ++i) {
            const auto & pg = pgs[size_t(item_pg[i])];
            const size_t rel = size_t(items[i].aoff - pg.aoff) + size_t(items[i].lead);
            std::memcpy(out_rows.data() + size_t(items[i].out_i) * HEAD_DIM, s3_pool + pg.buf_off + rel, ROW_F16_B);
        }
        cur = end;
    }
    return true;
}

bool llama_idx_infinity::verify_boundary_cb(
        int32_t il, int32_t n_kv, int32_t topk,
        const float * q_f32, const float * w_f32,
        const int32_t * cert_idxs, const float * cert_scores, int32_t n_cert,
        const int32_t * bnd_idxs, int32_t n_bnd,
        int32_t * out_topk) {
    (void) n_kv;
    std::lock_guard<std::mutex> lk(mu);
    const int32_t mi = layer_index(il);
    if (mi < 0 || !q_f32 || !w_f32 || !out_topk || n_cert < 0 || n_bnd < 0 || n_cert > topk) return false;

    const int32_t need = topk - n_cert;
    s3_final.clear();
    s3_final.reserve(size_t(topk));
    for (int32_t i = 0; i < n_cert; ++i) {
        s3_final.push_back({ cert_scores[i], cert_idxs[i] });
    }

    if (need > 0) {
        if (n_bnd < need) return false;
        if (!read_exact_batch(mi, bnd_idxs, n_bnd, s3_rows)) return false;
        const double tc0 = idx_now_ms();
        s3_ranked.resize(size_t(n_bnd));
        for (int32_t i = 0; i < n_bnd; ++i) {
            const uint16_t * kr = s3_rows.data() + size_t(i) * HEAD_DIM;
            float kf[HEAD_DIM];
            for (int32_t d = 0; d < HEAD_DIM; ++d) kf[d] = idx_f16_to_f32(kr[d]);
            float score = 0.0f;
            for (int32_t h = 0; h < N_HEAD; ++h) {
                const float * qh = q_f32 + size_t(h) * HEAD_DIM;
                float dot = 0.0f;
                for (int32_t d = 0; d < HEAD_DIM; ++d) dot += qh[d] * kf[d];
                if (dot > 0.0f) score += dot * w_f32[h];
            }
            s3_ranked[size_t(i)] = { score, bnd_idxs[i] };
        }
        auto cmp = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        };
        if (need < n_bnd) {
            std::partial_sort(s3_ranked.begin(), s3_ranked.begin() + need, s3_ranked.end(), cmp);
        } else {
            std::sort(s3_ranked.begin(), s3_ranked.end(), cmp);
        }
        for (int32_t i = 0; i < need; ++i) s3_final.push_back(s3_ranked[size_t(i)]);
        st.stage3_cpu_ms += idx_now_ms() - tc0;
    }

    // Order exact top-k deterministically (score desc, slot index asc) to match BEL_NEMO_STABLE_INDEXER=1.
    std::sort(s3_final.begin(), s3_final.end(), [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    for (int32_t i = 0; i < topk; ++i) out_topk[i] = s3_final[size_t(i)].second;
    return true;
}

int32_t llama_idx_infinity::append_cb(
        void * self_void, int32_t il, int32_t slot, const float * k_cur_f32,
        const float ** out_d_mu,
        const uint32_t ** out_d_c1, const uint32_t ** out_d_m1,
        const uint32_t ** out_h_c1, const uint32_t ** out_h_m1,
        const uint32_t ** out_h_c2, const uint16_t ** out_h_e2,
        int32_t * out_gpu_rows, int32_t * out_ctx_cap, int32_t * out_s2_bits) {
    auto * self = static_cast<llama_idx_infinity *>(self_void);
    if (!self) return -1;
    gpu_layer_desc desc;
    if (!self->append_row_f32(il, slot, k_cur_f32, desc)) return -1;
    *out_d_mu = desc.d_mu;
    *out_d_c1 = desc.d_codes1;
    *out_d_m1 = desc.d_meta1;
    *out_h_c1 = desc.h_codes1_hi;
    *out_h_m1 = desc.h_meta1_hi;
    *out_h_c2 = desc.h_codes2;
    *out_h_e2 = desc.h_err2;
    *out_gpu_rows = desc.gpu_rows;
    *out_ctx_cap = desc.ctx_cap;
    *out_s2_bits = desc.s2_bits;
    return 0;
}

int32_t llama_idx_infinity::verify_cb(
        void * self_void, int32_t il, int32_t n_kv, int32_t topk,
        const float * q_f32, const float * w_f32,
        const int32_t * cert_idxs, const float * cert_scores, int32_t n_cert,
        const int32_t * bnd_idxs, int32_t n_bnd,
        int32_t * out_topk) {
    auto * self = static_cast<llama_idx_infinity *>(self_void);
    if (!self) return -1;
    return self->verify_boundary_cb(il, n_kv, topk, q_f32, w_f32, cert_idxs, cert_scores, n_cert, bnd_idxs, n_bnd, out_topk) ? 0 : -1;
}

int32_t llama_idx_infinity::stage_cb(void * self, int32_t il, int32_t start, int32_t count, uint16_t * out) {
    auto & idx = *static_cast<llama_idx_infinity *>(self);
    const int32_t mi = idx.layer_index(il);
    if (!idx.tiled || mi < 0) return -1;
    if (!out) return idx.gpu_rows + idx.host_hi_rows;
    if (start < 0 || count <= 0 || count > 4096 || start > idx.ctx_cap - count) return -1;
    const int32_t valid = std::clamp(idx.layers[size_t(mi)].end - start, 0, count);
    if (valid < count) std::memset(out + size_t(valid) * HEAD_DIM, 0, size_t(count - valid) * ROW_F16_B);
    if (!valid) return 0;
    const double t0 = idx_now_ms();
    if (idx.io_cb) idx.io_cb(idx.io_cb_user, true);
    const bool ok = idx.read_layer_bulk(il, start, valid, out);
    if (idx.io_cb) idx.io_cb(idx.io_cb_user, false);
    idx.st.stage3_io_ms += idx_now_ms() - t0;
    return ok ? 0 : -1;
}

const llama_idx_infinity::op_cbs * llama_idx_infinity::get_op_cbs() {
    static const op_cbs cbs = {
        &llama_idx_infinity::append_cb,
        &llama_idx_infinity::verify_cb,
        &llama_idx_infinity::record_op_stats_cb,
        &llama_idx_infinity::stage_cb,
    };
    return &cbs;
}

void llama_idx_infinity::record_op_stats_cb(void * self_void, int32_t is_fallback, int32_t n_cands,
                                            int32_t n_cert, int32_t n_bnd, double op_ms,
                                            double h2d_ms, double s1_ms, double s1_sync_ms,
                                            double s2_ms, double s2_sync_ms, double d2h_ms) {
    auto * self = static_cast<llama_idx_infinity *>(self_void);
    if (!self) return;
    std::lock_guard<std::mutex> lk(self->mu);
    self->st.queries++;
    if (is_fallback) self->st.stage1_fallbacks++;
    self->st.stage2_cands += uint64_t(std::max(0, n_cands));
    self->st.stage2_cert_in += uint64_t(std::max(0, n_cert));
    self->st.stage3_bnd_rows += uint64_t(std::max(0, n_bnd));
    self->st.total_op_ms += op_ms;
    self->st.prof_h2d_sync_ms += h2d_ms;
    self->st.prof_s1_ms += s1_ms;
    self->st.prof_s1_sync_ms += s1_sync_ms;
    self->st.prof_s2_ms += s2_ms;
    self->st.prof_s2_sync_ms += s2_sync_ms;
    self->st.prof_d2h_sync_ms += d2h_ms;
}

llama_idx_infinity::stats llama_idx_infinity::get_stats() const {
    std::lock_guard<std::mutex> lk(mu);
    return st;
}

void llama_idx_infinity::reset_stats() {
    std::lock_guard<std::mutex> lk(mu);
    st = stats{};
}

void llama_idx_infinity::log_summary(const char * tag) const {
    std::lock_guard<std::mutex> lk(mu);
    const double q = st.queries > 0 ? double(st.queries) : 1.0;
    fprintf(stderr, "idx-infinity[%s]: layers=%d ctx=%d s2_bits=%d gpu_rows=%d vram=%.1f MiB host=%.1f MiB | q=%llu fb=%llu app=%llu | avg_cands=%.1f avg_cert=%.1f avg_bnd=%.1f | tail_hits=%llu ssd_ops=%llu ssd_r=%.2f MB (%llu pg) io_ms=%.1f cpu_ms=%.1f op_ms=%.1f (%.2f ms/q) | prof(h2d=%.1f s1=%.1f s1w=%.1f s2=%.1f s2w=%.1f d2h=%.1f)\n",
        tag ? tag : "summary", n_mqa, ctx_cap, s2_bits, gpu_rows,
        total_vram_bytes / 1048576.0, total_host_bytes / 1048576.0,
        (unsigned long long) st.queries, (unsigned long long) st.stage1_fallbacks,
        (unsigned long long) st.appends,
        st.stage2_cands / q, st.stage2_cert_in / q, st.stage3_bnd_rows / q,
        (unsigned long long) st.stage3_tail_hits,
        (unsigned long long) st.stage3_ssd_ops,
        st.stage3_ssd_bytes / 1e6, (unsigned long long) st.stage3_ssd_pg,
        st.stage3_io_ms, st.stage3_cpu_ms, st.total_op_ms,
        st.queries ? st.total_op_ms / q : 0.0,
        st.prof_h2d_sync_ms, st.prof_s1_ms, st.prof_s1_sync_ms,
        st.prof_s2_ms, st.prof_s2_sync_ms, st.prof_d2h_sync_ms);
    fflush(stderr);
}
