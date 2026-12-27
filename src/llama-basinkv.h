#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

struct io_uring;

// Lossless F16 paged KV store for NemoChonk sparse MQA layers.
// Indexer keys (idx_k) remain authoritative and GPU-resident.
// RAM-only mode uses contiguous 256-token mapped pages for zero-copy GPU Split-K.
// SSD overflow mode defaults to 4 KiB (8-row) K/V sub-pages with O_DIRECT io_uring
// readv coalescing (256 KiB page fallback via BEL_NEMO_BASINKV_SUBPAGE=0).
class llama_basinkv {
public:
    static constexpr int32_t PAGE_TOKENS       = 256;
    static constexpr int32_t HEAD_DIM          = 256;
    static constexpr size_t  ROW_BYTES         = size_t(HEAD_DIM) * sizeof(uint16_t);     // 512 B (F16)
    static constexpr size_t  PART_PAGE_BYTES   = size_t(PAGE_TOKENS) * ROW_BYTES;         // 128 KiB (K or V)
    static constexpr size_t  PAGE_BYTES        = PART_PAGE_BYTES * 2;                     // 256 KiB (K + V)
    static constexpr int32_t SUBPAGE_ROWS      = 8;                                       // 8 F16 rows = 4 KiB
    static constexpr size_t  SUBPAGE_BYTES     = size_t(SUBPAGE_ROWS) * ROW_BYTES;        // 4 KiB (K or V)
    static constexpr int32_t SUBPAGES_PER_PART = PAGE_TOKENS / SUBPAGE_ROWS;              // 32

    struct stats {
        uint64_t ssd_read_bytes     = 0; // physical SSD bytes read (4 KiB sub-pages or 256 KiB pages)
        uint64_t ssd_write_bytes    = 0; // physical SSD bytes written
        uint64_t ssd_read_pages     = 0; // physical sub-pages (or pages) read
        uint64_t ssd_write_pages    = 0; // physical sub-pages (or pages) written
        uint64_t logical_miss_bytes = 0; // unique K/V row halves (512 B each) that required an SSD read
        uint64_t logical_req_bytes  = 0; // total K+V row bytes requested by attention
        uint64_t io_read_ops        = 0; // io_uring SQEs / pread calls after coalescing
        uint64_t io_coalesced_runs  = 0; // readv calls combining >= 2 contiguous sub-pages
        uint64_t ram_hits           = 0;
        uint64_t ram_misses         = 0;
        uint64_t row_hits           = 0; // attention rows whose K and V were both RAM-resident
        uint64_t row_misses         = 0;
        uint64_t evictions          = 0;
        uint64_t h2d_bytes          = 0;
        uint64_t d2h_bytes          = 0;
        uint64_t rows_appended      = 0;
        uint64_t rows_gathered      = 0;
        double   gather_ms          = 0.0;
        double   flush_ms           = 0.0;
        double   io_wait_ms         = 0.0;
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
    size_t  ram_budget_bytes() const { return pool_bytes; }
    size_t  ssd_backing_bytes() const { return use_ssd ? size_t(n_mqa) * size_t(n_pages) * PAGE_BYTES : 0; }
    bool    is_ssd_backed() const { return use_ssd; }
    bool    is_subpage_mode() const { return subpage_mode; }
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

    struct sub_slot_meta {
        uint32_t key   = UINT32_MAX;
        uint8_t  flags = 0; // bit 0: dirty, bit 1: pinned, bit 2: ref
        uint8_t  pad[3] = {};
        bool dirty()  const { return (flags & 1u) != 0; }
        bool pinned() const { return (flags & 2u) != 0; }
        bool ref()    const { return (flags & 4u) != 0; }
        void set_dirty(bool v)  { flags = v ? (flags | 1u) : (flags & ~1u); }
        void set_pinned(bool v) { flags = v ? (flags | 2u) : (flags & ~2u); }
        void set_ref(bool v)    { flags = v ? (flags | 4u) : (flags & ~4u); }
    };

    struct sub_miss_req {
        uint64_t off;
        int32_t  slot;
        uint32_t key;
    };

    uint8_t * slot_ptr(int32_t slot) const { return pool_base + size_t(slot) * PAGE_BYTES; }
    uint8_t * sub_slot_ptr(int32_t slot) const { return pool_base + size_t(slot) * SUBPAGE_BYTES; }
    uint64_t  page_file_off(int32_t mi, int32_t pi) const {
        return (uint64_t(mi) * uint64_t(n_pages) + uint64_t(pi)) * uint64_t(PAGE_BYTES);
    }
    uint32_t  make_sub_key(int32_t mi, int32_t row_sp, int32_t is_v) const {
        return uint32_t((size_t(mi) * size_t(n_sub_parts) + size_t(row_sp)) * 2 + size_t(is_v));
    }
    uint64_t  sub_file_off(uint32_t key) const {
        const uint64_t is_v   = key & 1u;
        const uint64_t q      = key >> 1;
        const uint64_t mi     = q / uint64_t(n_sub_parts);
        const uint64_t row_sp = q - mi * uint64_t(n_sub_parts);
        const uint64_t pi     = row_sp >> 5; // SUBPAGES_PER_PART == 32
        const uint64_t sp     = row_sp & 31;
        return page_file_off(int32_t(mi), int32_t(pi)) + (is_v ? PART_PAGE_BYTES : 0) + sp * SUBPAGE_BYTES;
    }

    int32_t acquire_page(int32_t mi, int32_t pi, bool load_from_ssd);
    int32_t alloc_slot(int32_t mi, int32_t pi);
    bool    flush_slot(int32_t slot);
    bool    load_slot_sync(int32_t slot, int32_t mi, int32_t pi);
    bool    load_slots_batch(const std::vector<int32_t> & slots,
                             const std::vector<int32_t> & mis,
                             const std::vector<int32_t> & pis);

    int32_t alloc_sub_slot(uint32_t key);
    int32_t acquire_subpage(uint32_t key, bool load_from_ssd);
    bool    flush_sub_slot(int32_t slot);
    bool    load_sub_slot_sync(int32_t slot, uint32_t key);
    bool    load_sub_slots_batch(std::vector<sub_miss_req> & reqs);

    mutable std::mutex mu;
    int32_t n_mqa    = 0;
    int32_t ctx_cap  = 0;
    int32_t n_pages  = 0;
    int32_t n_sub_parts = 0; // n_pages * SUBPAGES_PER_PART
    int32_t topk_cap = 2048;
    int32_t ram_slots = 0;
    int32_t ram_sub_slots = 0;
    int32_t clock_hand = 0;
    std::vector<int32_t> il_to_mi; // sized to max(il)+1, -1 if not managed

    uint8_t * pool_base = nullptr;
    size_t    pool_bytes = 0;
    std::vector<int32_t>       dir;          // [n_mqa * n_pages] -> slot or -1
    std::vector<slot_meta>     slots;
    std::vector<uint8_t>       page_written; // [n_mqa * n_pages] -> 1 if ever written

    // 4 KiB sub-page overflow state (used when subpage_mode == true)
    bool                       subpage_mode = false;
    int32_t                    subpage_qd = 32;
    int32_t                    subpage_coalesce_iov = 32;
    std::vector<int32_t>       sub_dir;      // [n_mqa * n_sub_parts * 2] -> slot or -1
    std::vector<sub_slot_meta> sub_slots;
    std::vector<uint8_t>       sub_written;  // [n_mqa * n_sub_parts * 2] -> 1 if ever written
    uint8_t *                  bulk_io_buf = nullptr;
    size_t                     bulk_io_bytes = 0;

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
    std::vector<int32_t>      scratch_pinned;
    std::vector<int32_t>      scratch_miss_slots;
    std::vector<int32_t>      scratch_miss_mis;
    std::vector<int32_t>      scratch_miss_pis;
    std::vector<int32_t>      scratch_page_ids;
    std::vector<sub_miss_req> scratch_sub_reqs;
    std::vector<uint32_t>     scratch_k_seen;
    std::vector<uint32_t>     scratch_v_seen;
    std::vector<int32_t>      scratch_k_slots;
    std::vector<int32_t>      scratch_v_slots;
    uint32_t                  gather_gen = 1;

    stats st{};
};
