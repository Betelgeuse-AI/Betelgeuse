#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

class continuum_store;
struct io_uring;

// Exact 3-stage bounded-memory Lightning Indexer store (Infinity).
// Stage 1: centered 6-bit codes (100 B/row, SoA-32) in VRAM + pinned zero-copy host tail.
// Stage 2: fixed-scale 6-bit residual (98 B/row, AoS-24) in pinned zero-copy host RAM.
// Stage 3: exact F16 keys on SSD (direct Continuum idx_kv blob + sparse delta + RAM tail).
// All bounds round error norms UP so top-k retrieval is exact with zero approximation.
class llama_idx_infinity {
public:
    static constexpr int32_t HEAD_DIM    = 128;
    static constexpr int32_t N_HEAD      = 4;
    static constexpr int32_t WORDS_6B    = 24;   // 128 * 6 bits / 32 bits = 24 uint32_t (96 B)
    static constexpr size_t  CODES_BYTES = 96;
    static constexpr size_t  ROW_F16_B   = size_t(HEAD_DIM) * sizeof(uint16_t); // 256 B
    static constexpr size_t  STAGE1_B    = CODES_BYTES + 4; // 96 B codes1 + 2 B sc1_f16 + 2 B err1_f16
    static constexpr size_t  STAGE2_B    = CODES_BYTES + 2; // 96 B codes2 + 2 B err2_f16

    struct stats {
        uint64_t queries         = 0;
        uint64_t stage1_fallbacks = 0;
        uint64_t stage2_cands    = 0;
        uint64_t stage2_cert_in  = 0;
        uint64_t stage3_bnd_rows = 0;
        uint64_t stage3_tail_hits = 0;
        uint64_t stage3_ssd_ops  = 0;
        uint64_t stage3_ssd_pg   = 0;
        uint64_t stage3_ssd_bytes = 0;
        uint64_t delta_bytes = 0;
        double   stage3_io_ms    = 0.0;
        double   stage3_cpu_ms   = 0.0;
        double   total_op_ms     = 0.0;
        uint64_t appends         = 0;
        double   prof_h2d_sync_ms = 0.0;
        double   prof_s1_ms       = 0.0;
        double   prof_s1_sync_ms  = 0.0;
        double   prof_s2_ms       = 0.0;
        double   prof_s2_sync_ms  = 0.0;
        double   prof_d2h_sync_ms = 0.0;
    };

    struct gpu_layer_desc {
        const float    * d_mu        = nullptr; // [128] on GPU
        const uint32_t * d_codes1    = nullptr; // [gpu_rows/32][24][32] on GPU (if gpu_rows > 0)
        const uint32_t * d_meta1     = nullptr; // [gpu_rows] packed (sc1_f16 | err1_f16<<16) on GPU
        const uint32_t * h_codes1_hi = nullptr; // mapped device ptr for rows [gpu_rows, ctx_cap)
        const uint32_t * h_meta1_hi  = nullptr; // mapped device ptr for rows [gpu_rows, ctx_cap)
        const uint32_t * h_codes2    = nullptr; // mapped device ptr for [0, ctx_cap) AoS-24 (6b) or int8[128] (8b)
        const uint16_t * h_err2      = nullptr; // mapped device ptr for [0, ctx_cap)
        int32_t          gpu_rows    = 0;
        int32_t          ctx_cap     = 0;
        int32_t          s2_bits     = 6;
    };

    using io_busy_cb_t = void (*)(void * user, bool busy);

    llama_idx_infinity() = default;
    ~llama_idx_infinity();

    llama_idx_infinity(const llama_idx_infinity &) = delete;
    llama_idx_infinity & operator=(const llama_idx_infinity &) = delete;

    bool init(const std::vector<int32_t> & mqa_layers,
              int32_t n_ctx,
              int32_t top_k,
              const char * delta_ssd_path,
              io_busy_cb_t io_cb = nullptr,
              void * io_cb_user = nullptr);

    void reset();

    bool is_layer_managed(int32_t il) const;
    int32_t layer_index(int32_t il) const;
    int32_t n_layers() const { return n_mqa; }
    int32_t n_ctx() const { return ctx_cap; }
    int32_t top_k() const { return topk_cap; }
    bool tiled_exact() const { return tiled; }
    bool has_f16_keys() const { return s2_bits == 16; }
    int32_t gpu_rows_per_layer() const { return gpu_rows; }
    size_t  vram_bytes() const { return total_vram_bytes; }
    size_t  host_ram_bytes() const { return total_host_bytes; }

    // Bulk read/write exact F16 rows [p0, p0 + n_tokens) for nemo-prefill.
    bool write_layer_bulk(int32_t il, int32_t p0, int32_t n_tokens, const uint16_t * k_f16);
    bool read_layer_bulk(int32_t il, int32_t p0, int32_t n_tokens, uint16_t * k_f16);

    // Continuum kv_cache_v1 compatible export/import (direct prefix blob read, zero 2 GiB copy).
    bool continuum_import_kv_cache_v1(const std::string & blob_path,
                                      uint64_t blob_bytes,
                                      uint32_t n_tokens,
                                      bool verify_checksums,
                                      const std::string & expected_sha256,
                                      uint64_t & out_read_bytes,
                                      uint64_t & out_h2d_bytes,
                                      std::string & out_err);

    // Stream out a standard kv_cache_v1 payload for Continuum save (uses attn_meta bytes as header).
    bool continuum_export_kv_cache_v1(const uint8_t * meta_hdr,
                                      size_t meta_hdr_bytes,
                                      uint32_t n_tokens,
                                      void * sink_ctx,
                                      bool (*sink_write)(void * ctx, const void * data, size_t len),
                                      std::string & out_err);

    // Single-token decode append + layer descriptor retrieval for custom CUDA op.
    bool append_row_f32(int32_t il, int32_t slot, const float * k_cur_f32, gpu_layer_desc & out_desc);

    // Stage 3: verify uncertain boundary rows using exact F16 keys from SSD/tail and write top-k dst.
    bool verify_boundary_cb(int32_t il,
                            int32_t n_kv,
                            int32_t topk,
                            const float * q_f32,
                            const float * w_f32,
                            const int32_t * cert_idxs,
                            const float   * cert_scores,
                            int32_t n_cert,
                            const int32_t * bnd_idxs,
                            int32_t n_bnd,
                            int32_t * out_topk);

    // C-ABI callbacks for ggml-cuda nemo_idx_inf_topk custom op.
    static int32_t append_cb(void * self_void, int32_t il, int32_t slot, const float * k_cur_f32,
                             const float ** out_d_mu,
                             const uint32_t ** out_d_c1, const uint32_t ** out_d_m1,
                             const uint32_t ** out_h_c1, const uint32_t ** out_h_m1,
                             const uint32_t ** out_h_c2, const uint16_t ** out_h_e2,
                             int32_t * out_gpu_rows, int32_t * out_ctx_cap, int32_t * out_s2_bits);

    static int32_t verify_cb(void * self_void, int32_t il, int32_t n_kv, int32_t topk,
                             const float * q_f32, const float * w_f32,
                             const int32_t * cert_idxs, const float * cert_scores, int32_t n_cert,
                             const int32_t * bnd_idxs, int32_t n_bnd,
                             int32_t * out_topk);

    static int32_t stage_cb(void * self, int32_t il, int32_t start, int32_t count, uint16_t * out);

    struct op_cbs {
        int32_t (*append)(void * self_void, int32_t il, int32_t slot, const float * k_cur_f32,
                          const float ** out_d_mu,
                          const uint32_t ** out_d_c1, const uint32_t ** out_d_m1,
                          const uint32_t ** out_h_c1, const uint32_t ** out_h_m1,
                          const uint32_t ** out_h_c2, const uint16_t ** out_h_e2,
                          int32_t * out_gpu_rows, int32_t * out_ctx_cap, int32_t * out_s2_bits);
        int32_t (*verify)(void * self_void, int32_t il, int32_t n_kv, int32_t topk,
                          const float * q_f32, const float * w_f32,
                          const int32_t * cert_idxs, const float * cert_scores, int32_t n_cert,
                          const int32_t * bnd_idxs, int32_t n_bnd,
                          int32_t * out_topk);
        void    (*record_stats)(void * self_void, int32_t is_fallback, int32_t n_cands,
                                int32_t n_cert, int32_t n_bnd, double op_ms,
                                double h2d_ms, double s1_ms, double s1_sync_ms,
                                double s2_ms, double s2_sync_ms, double d2h_ms);
        int32_t (*stage)(void * self, int32_t il, int32_t start, int32_t count, uint16_t * out);
    };

    static const op_cbs * get_op_cbs();

    static void record_op_stats_cb(void * self_void, int32_t is_fallback, int32_t n_cands,
                                   int32_t n_cert, int32_t n_bnd, double op_ms,
                                   double h2d_ms, double s1_ms, double s1_sync_ms,
                                   double s2_ms, double s2_sync_ms, double d2h_ms);

    // Helper exposed for standalone unit tests.
    bool encode_row_host(int32_t mi, int32_t slot, const uint16_t * k_f16);
    bool set_layer_anchor(int32_t mi, const float * mu_128);
    void set_layer_anchor_from_rows(int32_t mi, const uint16_t * k_f16, int32_t n_rows);
    bool read_exact_row(int32_t mi, int32_t slot, uint16_t * out_f16);

    stats get_stats() const;
    void  reset_stats();
    void  log_summary(const char * tag) const;

private:
    struct layer_buf {
        float    * d_mu        = nullptr;
        uint32_t * d_codes1    = nullptr;
        uint32_t * d_meta1     = nullptr;
        uint32_t * h_codes1_hi = nullptr;
        uint32_t * h_meta1_hi  = nullptr;
        void     * dev_codes1_hi = nullptr;
        void     * dev_meta1_hi  = nullptr;
        uint32_t * h_codes2    = nullptr;
        uint16_t * h_err2      = nullptr;
        void     * dev_codes2  = nullptr;
        void     * dev_err2    = nullptr;
        std::vector<float> mu;
        bool has_mu = false;
        int32_t end = 0;
        // Overlay of recently appended exact F16 rows (decode path, avoids SSD write per token).
        std::unordered_map<int32_t, std::array<uint16_t, HEAD_DIM>> tail_f16;
    };

    bool cache_exact(int32_t mi, int32_t start, int32_t count, const uint16_t * keys);
    void free_layer_bufs();
    bool alloc_pinned_mapped(size_t bytes, void ** out_host, void ** out_dev);
    void free_pinned_mapped(void * host);
    uint64_t delta_file_off(int32_t mi, int32_t slot) const {
        return (uint64_t(mi) * uint64_t(ctx_cap) + uint64_t(slot)) * ROW_F16_B;
    }
    bool resolve_exact_file(int32_t mi, int32_t slot, int & out_fd, uint64_t & out_off) const;
    bool read_exact_batch(int32_t mi, const int32_t * slots, int32_t count, std::vector<uint16_t> & out_rows);
    void encode_row_internal(int32_t mi, int32_t slot, const uint16_t * k_f16, bool upload_gpu);

    mutable std::mutex mu;
    int32_t n_mqa    = 0;
    int32_t ctx_cap  = 0;
    int32_t n_tiles  = 0;
    int32_t topk_cap = 2048;
    int32_t gpu_rows = 0; // multiple of 32
    int32_t gpu_tiles = 0;
    int32_t host_hi_rows = 0;
    int32_t host_hi_tiles = 0;
    bool tiled = false;
    int32_t s2_bits = 6;
    size_t  s2_codes_bytes = CODES_BYTES;
    int32_t s2_words = WORDS_6B;
    int32_t s3_qd = 64;
    int32_t s3_wait_min = 8;
    int32_t s3_coalesce_iov = 32;
    size_t  total_vram_bytes = 0;
    size_t  total_host_bytes = 0;
    std::vector<int32_t> il_to_mi;
    std::vector<layer_buf> layers;

    // Backing files for exact F16 Stage-3 keys.
    int prefix_fd = -1;
    std::string prefix_path;
    uint64_t prefix_bytes = 0;
    uint32_t prefix_tokens = 0;
    std::vector<uint64_t> prefix_layer_off;
    int delta_fd = -1;
    std::string delta_path;
    // 1 bit per (mi, slot) indicating row was written to delta_fd after prefix (for prefill extensions).
    std::vector<uint8_t> delta_written; // [n_mqa * ((ctx_cap + 7) / 8)]
    size_t delta_stride_bytes = 0;
    uint8_t * bulk_io_buf = nullptr;
    size_t bulk_io_bytes = 0;
    io_uring * ring = nullptr;

    // Reusable scratch for Stage 3 verification.
    struct page_req {
        int fd;
        uint64_t aoff;
        size_t len;
        uint8_t * buf;
    };
    uint8_t * s3_pool = nullptr;
    size_t s3_pool_cap = 0;
    std::vector<uint16_t> s3_rows;
    std::vector<int32_t>  s3_miss_pos;
    std::vector<std::pair<float, int32_t>> s3_ranked;
    std::vector<std::pair<float, int32_t>> s3_final;

    io_busy_cb_t io_cb = nullptr;
    void * io_cb_user = nullptr;
    stats st{};
};
