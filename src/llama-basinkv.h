#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

struct io_uring;

// Lossless F16 256-token paged KV store for NemoChonk sparse MQA layers.
// Indexer keys (idx_k) remain authoritative and GPU-resident.
// Backing is either RAM-only or O_DIRECT SSD-backed with a bounded RAM page cache.
class llama_basinkv {
public:
    static constexpr int32_t PAGE_TOKENS     = 256;
    static constexpr int32_t HEAD_DIM        = 256;
    static constexpr size_t  ROW_BYTES       = size_t(HEAD_DIM) * sizeof(uint16_t);     // 512 B (F16)
    static constexpr size_t  PART_PAGE_BYTES = size_t(PAGE_TOKENS) * ROW_BYTES;         // 128 KiB (K or V)
    static constexpr size_t  PAGE_BYTES      = PART_PAGE_BYTES * 2;                     // 256 KiB (K + V)

    struct stats {
        uint64_t ssd_read_bytes  = 0;
        uint64_t ssd_write_bytes = 0;
        uint64_t ssd_read_pages  = 0;
        uint64_t ssd_write_pages = 0;
        uint64_t ram_hits        = 0;
        uint64_t ram_misses      = 0;
        uint64_t evictions       = 0;
        uint64_t h2d_bytes       = 0;
        uint64_t d2h_bytes       = 0;
        uint64_t rows_appended   = 0;
        uint64_t rows_gathered   = 0;
        double   gather_ms       = 0.0;
        double   flush_ms        = 0.0;
    };

    // Optional FluxAeros coordination callback (e.g. pause expert prefetch during KV SSD burst).
    using io_busy_cb_t = void (*)(void * user, bool busy);

    llama_basinkv() = default;
    ~llama_basinkv();

    llama_basinkv(const llama_basinkv &) = delete;
    llama_basinkv & operator=(const llama_basinkv &) = delete;

    bool init(const std::vector<int32_t> & mqa_layers,
              int32_t n_ctx,
              int32_t top_k,
              size_t  ram_mib,
              const char * ssd_path,
              io_busy_cb_t io_cb = nullptr,
              void * io_cb_user = nullptr);

    void reset();
    void flush_all();

    bool is_layer_managed(int32_t il) const;
    int32_t layer_index(int32_t il) const;

    int32_t n_layers() const { return n_mqa; }
    int32_t n_ctx() const { return ctx_cap; }
    int32_t n_pages_per_layer() const { return n_pages; }
    int32_t top_k() const { return topk_cap; }
    size_t  ram_budget_bytes() const { return size_t(ram_slots) * PAGE_BYTES; }
    size_t  ssd_backing_bytes() const { return use_ssd ? size_t(n_mqa) * size_t(n_pages) * PAGE_BYTES : 0; }
    bool    is_ssd_backed() const { return use_ssd; }
    bool    is_zc_enabled() const { return zc_enabled; }
    const std::string & ssd_file_path() const { return backing_path; }

    // Zero-copy GPU-mapped device pointer for layer il's contiguous RAM pages (0 if unavailable).
    uint64_t prepare_zc_layer(int32_t il, int32_t pos, int32_t n_kv);

    // Bulk write contiguous F16 K/V rows [p0, p0 + n_tokens) for layer il into BasinKV pages.
    bool write_layer_kv_bulk(int32_t il, int32_t p0, int32_t n_tokens,
                             const uint16_t * k_f16, const uint16_t * v_f16);

    // Bulk read contiguous F16 K/V rows [p0, p0 + n_tokens) for layer il (for p0 > 0 continuation).
    bool read_layer_kv_bulk(int32_t il, int32_t p0, int32_t n_tokens,
                            uint16_t * k_f16, uint16_t * v_f16);

    // Single-token decode append of lossless F16 K/V row at position pos.
    bool append_row(int32_t il, int32_t pos, const uint16_t * k_row, const uint16_t * v_row);

    // Gather exact lossless F16 rows selected by authoritative indexer top-k indices.
    // If idxs == nullptr (n_vis <= top_k), reads [0, n_vis).
    // Returns number of valid rows written into dst_k/dst_v (each [n_out, HEAD_DIM] F16).
    int32_t gather_rows(int32_t il, const int32_t * idxs, int32_t n_idxs, int32_t n_vis,
                        uint16_t * dst_k, uint16_t * dst_v);

    // Pinned host staging buffer for zero-overhead H2D transfer during decode.
    uint16_t * host_stage_k() const { return h_stage_k; }
    uint16_t * host_stage_v() const { return h_stage_v; }

    // C-ABI callback invoked by ggml-cuda nemo_basinkv_mqa custom op (avoids cross-library link dep).
    // Returns number of lossless F16 K/V rows staged into *out_k / *out_v.
    static int32_t decode_append_gather_cb(
            void * self_void, int32_t il, int32_t pos, int32_t n_kv,
            const float * k_cur_f32, const float * v_cur_f32,
            const int32_t * idxs, int32_t n_idxs,
            const uint16_t ** out_k, const uint16_t ** out_v);

    stats get_stats() const;
    void  reset_stats();
    void  log_summary(const char * tag) const;

private:
    struct slot_meta {
        int32_t  mi     = -1;
        int32_t  pi     = -1;
        bool     dirty  = false;
        bool     pinned = false;
        uint8_t  ref    = 0;
    };

    uint8_t * slot_ptr(int32_t slot) const { return pool_base + size_t(slot) * PAGE_BYTES; }
    uint64_t  page_file_off(int32_t mi, int32_t pi) const {
        return (uint64_t(mi) * uint64_t(n_pages) + uint64_t(pi)) * uint64_t(PAGE_BYTES);
    }

    int32_t acquire_page(int32_t mi, int32_t pi, bool load_from_ssd);
    int32_t alloc_slot(int32_t mi, int32_t pi);
    bool    flush_slot(int32_t slot);
    bool    load_slot_sync(int32_t slot, int32_t mi, int32_t pi);
    bool    load_slots_batch(const std::vector<int32_t> & slots,
                             const std::vector<int32_t> & mis,
                             const std::vector<int32_t> & pis);

    mutable std::mutex mu;
    int32_t n_mqa    = 0;
    int32_t ctx_cap  = 0;
    int32_t n_pages  = 0;
    int32_t topk_cap = 2048;
    int32_t ram_slots = 0;
    int32_t clock_hand = 0;
    std::vector<int32_t> il_to_mi; // sized to max(il)+1, -1 if not managed

    uint8_t * pool_base = nullptr;
    size_t    pool_bytes = 0;
    std::vector<int32_t>   dir;   // [n_mqa * n_pages] -> slot or -1
    std::vector<slot_meta> slots;
    std::vector<uint8_t>   page_written; // [n_mqa * n_pages] -> 1 if ever written

    bool        use_ssd = false;
    bool        direct_io = false;
    bool        zc_enabled = false;
    void *      pool_dev_base = nullptr;
    int         ssd_fd = -1;
    std::string backing_path;
    io_uring *  ring = nullptr;

    uint16_t * h_stage_k = nullptr;
    uint16_t * h_stage_v = nullptr;
    bool       stage_pinned = false;

    io_busy_cb_t io_cb = nullptr;
    void *       io_cb_user = nullptr;

    // Reusable scratch vectors for gather_rows (avoids per-token heap allocation).
    std::vector<int32_t> scratch_pinned;
    std::vector<int32_t> scratch_miss_slots;
    std::vector<int32_t> scratch_miss_mis;
    std::vector<int32_t> scratch_miss_pis;
    std::vector<int32_t> scratch_page_ids;

    stats st{};
};
