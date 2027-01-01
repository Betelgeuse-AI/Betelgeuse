#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <future>
#include <string>
#include <vector>

class continuum_store;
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
        uint64_t ext_read_bytes     = 0; // bytes read directly from immutable Continuum extent blobs
        uint64_t ext_read_pages     = 0; // sub-pages read directly from immutable Continuum extent blobs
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
        uint64_t io_bursts          = 0;
        double   io_first_cqe_ms    = 0.0;
        double   io_rest_ms         = 0.0;
        double   io_max_burst_ms    = 0.0;
        uint64_t io_readv_runs      = 0;
        uint64_t io_max_runs_burst  = 0;
        uint64_t io_max_clock_scan  = 0;
        uint64_t io_sum_clock_scan  = 0;
        uint64_t io_clock_allocs    = 0;
        double   cpu_lookup_ms      = 0.0;
        double   cpu_alloc_ms       = 0.0;
        double   cpu_copy_ms        = 0.0;
    };

    // Optional FluxAeros coordination callbacks.
    using io_busy_cb_t  = void (*)(void * user, bool busy);
    using kv_event_cb_t = void (*)(void * user, int32_t il, int kv_event);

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
              void * io_cb_user = nullptr,
              kv_event_cb_t kv_ev_cb = nullptr);

    void reset();
    void flush_all();

    // Continuum content-addressed export/import (no full-context RAM copy).
    bool continuum_export(uint32_t n_tokens,
                          continuum_store & store,
                          std::string & out_meta_sha,
                          uint64_t & out_meta_bytes,
                          uint64_t & out_logical_bytes,
                          uint64_t & out_written_bytes,
                          uint64_t & out_dedup_bytes,
                          std::string & out_err);

    bool continuum_import(continuum_store & store,
                          const std::string & meta_sha,
                          uint64_t meta_bytes,
                          bool verify_checksums,
                          uint64_t & out_ssd_read_bytes,
                          uint64_t & out_h2d_bytes,
                          uint32_t & out_n_tokens,
                          std::string & out_err);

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
    bool    is_kv4k_mode() const { return kv4k_mode; }
    bool    is_kv1k_mode() const { return kv1k_mode; }
    void set_write_gate(io_busy_cb_t gate) { write_gate = gate; }
    int32_t hot_rows() const { return hot_capacity; }
    static uint64_t append_hot(void * self, int32_t il, int32_t count, const int64_t * slots, const float * k, const float * v);
    bool    is_zc_enabled() const { return zc_enabled; }
    bool    is_sub_zc_enabled() const { return sub_zc_enabled; }
    bool    is_direct_extent_mode() const { return direct_extent_mode; }
    uint64_t sub_pool_dev_base() const { return reinterpret_cast<uint64_t>(pool_dev_base); }
    const std::string & ssd_file_path() const { return backing_path; }

    // Zero-copy GPU-mapped device pointer for layer il's contiguous RAM pages (0 if unavailable).
    uint64_t zc_layer_dev_ptr(int32_t il) const;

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
    // When mask_f16 is non-null, skips any row whose mask is non-finite (indexed by i when mask_indexed, else by slot).
    // Returns number of valid rows written into dst_k/dst_v (each [n_out, HEAD_DIM] F16), or -1 on error.
    int32_t gather_rows(int32_t il, const int32_t * idxs, int32_t n_idxs, int32_t n_vis,
                        uint16_t * dst_k, uint16_t * dst_v, const uint16_t * mask_f16 = nullptr,
                        bool mask_indexed = false);

    // Pinned host staging buffer for zero-overhead H2D transfer during decode.
    uint16_t * host_stage_k() const { return h_stage_k; }
    uint16_t * host_stage_v() const { return h_stage_v; }

    // C-ABI callback invoked by ggml-cuda nemo_basinkv_mqa custom op (avoids cross-library link dep).
    // slot is the live physical KV slot from attn->get_k_idxs().
    // Returns number of valid unmasked F16 K/V rows staged into *out_k / *out_v, or -1 on error.
    static int32_t decode_append_gather_cb(
            void * self_void, int32_t il, int32_t slot, int32_t n_kv,
            const float * k_cur_f32, const float * v_cur_f32,
            const int32_t * idxs, int32_t n_idxs, const uint16_t * mask_f16, int32_t mask_indexed,
            const uint16_t ** out_k, const uint16_t ** out_v);

    // C-ABI callback for zero-copy sub4k GPU direct consumption (zero 2 MiB CPU memcpy / H2D).
    // slot is the live physical KV slot from attn->get_k_idxs().
    // Writes packed uint32_t ((slot << 3) | off_in_sp) into *out_k_refs / *out_v_refs.
    static int32_t decode_append_gather_sub_zc_cb(
            void * self_void, int32_t il, int32_t slot, int32_t n_kv,
            const float * k_cur_f32, const float * v_cur_f32,
            const int32_t * idxs, int32_t n_idxs, const uint16_t * mask_f16, int32_t mask_indexed,
            const uint32_t ** out_k_refs, const uint32_t ** out_v_refs,
            uint64_t * out_pool_dev_base, void ** out_ev_slot);

    // Multi-token union pin + coalesced SSD load across B<=16 verify tokens.
    // Returns 0 on success, -2 if union exceeds pool capacity (caller falls back per token), -1 on error.
    static int32_t decode_append_gather_sub_zc_mt_cb(
            void * self_void, int32_t il, int32_t n_tok, const int32_t * slots_in, int32_t n_kv,
            const float * k_cur_f32, const float * v_cur_f32,
            const int32_t * idxs, int32_t n_idxs, const uint16_t * mask_f16, int32_t mask_indexed,
            int32_t * out_n_rows, const uint32_t ** out_k_refs, const uint32_t ** out_v_refs,
            uint64_t * out_pool_dev_base, void ** out_ev_slot);

    struct sub_zc_mt_cbs {
        int32_t (*mt)(void * self_void, int32_t il, int32_t n_tok, const int32_t * slots_in, int32_t n_kv,
                      const float * k_cur_f32, const float * v_cur_f32,
                      const int32_t * idxs, int32_t n_idxs, const uint16_t * mask_f16, int32_t mask_indexed,
                      int32_t * out_n_rows, const uint32_t ** out_k_refs, const uint32_t ** out_v_refs,
                      uint64_t * out_pool_dev_base, void ** out_ev_slot);
        int32_t (*single)(void * self_void, int32_t il, int32_t slot, int32_t n_kv,
                          const float * k_cur_f32, const float * v_cur_f32,
                          const int32_t * idxs, int32_t n_idxs, const uint16_t * mask_f16, int32_t mask_indexed,
                          const uint32_t ** out_k_refs, const uint32_t ** out_v_refs,
                          uint64_t * out_pool_dev_base, void ** out_ev_slot);
    };

    static const sub_zc_mt_cbs * get_sub_zc_mt_cbs();

    // Wait for prior GPU sub4k-ZC kernel (if any) and unpin its referenced slots.
    void release_deferred_pins();
    void record_sub_zc_event(void * cuda_event_ptr);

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
        uint8_t  freq  = 0; // 4-bit saturating hit counter (0..15) for aged eviction
        uint8_t  pad[2] = {};
        bool dirty()  const { return (flags & 1u) != 0; }
        bool pinned() const { return (flags & 2u) != 0; }
        bool ref()    const { return (flags & 4u) != 0; }
        void set_dirty(bool v)  { flags = v ? (flags | 1u) : (flags & ~1u); }
        void set_pinned(bool v) { flags = v ? (flags | 2u) : (flags & ~2u); }
        void set_ref(bool v)    { flags = v ? (flags | 4u) : (flags & ~4u); }
        void touch()            { set_ref(true); if (freq < 15u) freq++; }
    };

    struct sub_miss_req {
        uint64_t off;
        int32_t  slot;
        uint32_t key;
        int      fd = -1;
        bool     is_ext = false;
    };

    struct extent_entry {
        std::string path;
        std::string blob;
        uint64_t    bytes   = 0;
        int32_t     p_start = 0;
        int32_t     p_count = 0;
    };

    struct ext_fd_slot {
        int      ext_idx = -1;
        int      fd      = -1;
        uint64_t lru     = 0;
        int      pins    = 0;
    };

    static constexpr int32_t EXT_CHUNK_PAGES = 32;
    static constexpr int32_t EXT_FD_MAX      = 1280;

    void clear_extents();
    bool resolve_sub_read(uint32_t key, int & out_fd, uint64_t & out_off, bool & out_is_ext, int & out_temp_fd);
    void unpin_ext_fd(int fd, bool is_temp);
    int  acquire_ext_fd(int ext_idx, bool & out_is_temp);
    bool read_sub_source(uint32_t key, uint8_t * dst);

    uint8_t * slot_ptr(int32_t slot) const { return pool_base + size_t(slot) * PAGE_BYTES; }
    uint8_t * sub_slot_ptr(int32_t slot) const { return pool_base + size_t(slot) * sub_slot_bytes; }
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

    uint32_t  make_kv4k_key(int32_t mi, int32_t row_sp4) const {
        return uint32_t(size_t(mi) * size_t(n_kv4k_parts) + size_t(row_sp4));
    }
    uint64_t  kv4k_file_off(uint32_t key) const {
        return uint64_t(key) * SUBPAGE_BYTES;
    }
    uint64_t  kv4k_base_off(uint32_t key) const {
        const uint64_t mi = uint64_t(key) / uint64_t(n_kv4k_parts);
        const uint64_t sp = uint64_t(key) - mi * uint64_t(n_kv4k_parts);
        return (mi * uint64_t(kv4k_base_per_layer) + sp) * SUBPAGE_BYTES;
    }
    uint32_t  make_kv1k_key(int32_t mi, int32_t pos) const {
        return uint32_t(size_t(mi) * size_t(n_kv1k_parts) + size_t(pos));
    }
    uint64_t  kv1k_file_off(uint32_t key) const {
        return uint64_t(key) * 1024ULL;
    }
    uint64_t  kv1k_base_off(uint32_t key) const {
        const uint64_t mi  = uint64_t(key) / uint64_t(n_kv1k_parts);
        const uint64_t pos = uint64_t(key) - mi * uint64_t(n_kv1k_parts);
        return (mi * uint64_t(kv4k_base_per_layer) * 4ULL + pos) * 1024ULL;
    }
    void close_kv4k_base();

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
    bool    load_sub_slots_batch(int32_t il, std::vector<sub_miss_req> & reqs);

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
    bool                       kv4k_mode = false;
    bool                       kv1k_mode = false;
    size_t                     sub_slot_bytes = SUBPAGE_BYTES; // 4096 (sub4k/kv4k) or 1024 (kv1k)
    int32_t                    n_kv4k_parts = 0; // n_pages * 64 (4 interleaved K+V rows per 4 KiB)
    int32_t                    n_kv1k_parts = 0; // n_pages * 256 (1 interleaved K+V row per 1 KiB)
    uint32_t                   kv4k_base_per_layer = 0;
    int                        kv4k_base_fd = -1;
    std::string                kv4k_base_path;
    int32_t                    subpage_qd = 32;
    int32_t                    subpage_wait_min = 1;
    int32_t                    subpage_coalesce_iov = 32;
    bool                       subpage_sort_offs = true;
    bool                       exact_log_miss = false;
    bool                       aged_evict = true;
    bool                       direct_extent_mode = false;
    int32_t                    max_clock_scan = 128;
    std::vector<int32_t>       sub_dir;      // [n_mqa * n_sub_parts * 2] -> slot or -1
    std::vector<sub_slot_meta> sub_slots;
    std::vector<int32_t>       free_sub_slots;
    std::vector<uint8_t>       sub_written;  // 0=unwritten, 1=delta ssd_fd, 2=immutable Continuum extent
    io_busy_cb_t write_gate = nullptr;
    int32_t hot_capacity = 0;
    uint8_t * hot_base = nullptr;
    std::future<bool> hot_write;
    bool drain_hot();
    uint8_t *                  bulk_io_buf = nullptr;
    size_t                     bulk_io_bytes = 0;

    // Immutable Continuum extent table (active when direct_extent_mode == true and checkpoint attached).
    std::vector<extent_entry>  extents;
    std::vector<int32_t>       page_ext_idx; // [n_mqa * n_pages] -> index into extents or -1
    std::vector<ext_fd_slot>   ext_fds;
    std::vector<int32_t>       ext_to_slot;
    std::vector<int32_t>       ext_fd_to_slot;
    int32_t                    ext_fd_limit = 64;
    uint64_t                   ext_lru_clock = 0;
    std::vector<int>           scratch_pinned_fds;
    std::vector<int>           scratch_temp_fds;

    bool    use_ssd = false;
    bool    direct_io = false;
    bool    zc_enabled = false;
    bool    sub_zc_enabled = false;
    void *  pool_dev_base = nullptr;
    void *  sub_zc_ev = nullptr;
    bool    sub_zc_ev_pending = false;
    uint32_t * h_sub_refs_k = nullptr;
    uint32_t * h_sub_refs_v = nullptr;
    std::vector<uint32_t> h_sub_refs_k_mt;
    std::vector<uint32_t> h_sub_refs_v_mt;
    std::vector<int32_t> deferred_pinned;
    int     ssd_fd = -1;
    std::string backing_path;
    io_uring *  ring = nullptr;

    uint16_t * h_stage_k = nullptr;
    uint16_t * h_stage_v = nullptr;
    bool       stage_pinned = false;

    io_busy_cb_t  io_cb = nullptr;
    kv_event_cb_t kv_ev_cb = nullptr;
    void *        io_cb_user = nullptr;

    struct run_desc {
        size_t beg;
        int    cnt;
    };

    // Reusable scratch vectors for gather_rows (avoids per-token heap allocation).
    std::vector<int32_t>      scratch_pinned;
    std::vector<int32_t>      scratch_miss_slots;
    std::vector<int32_t>      scratch_miss_mis;
    std::vector<int32_t>      scratch_miss_pis;
    std::vector<int32_t>      scratch_page_ids;
    std::vector<sub_miss_req> scratch_sub_reqs;
    std::vector<run_desc>     scratch_runs;
    std::vector<uint32_t>     scratch_k_seen;
    std::vector<uint32_t>     scratch_v_seen;
    std::vector<int32_t>      scratch_k_slots;
    std::vector<int32_t>      scratch_v_slots;
    uint32_t                  gather_gen = 1;

    stats st{};
};
