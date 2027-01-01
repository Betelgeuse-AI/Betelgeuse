#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

struct ggml_tensor;
struct ggml_cuda_custom_dispatch;

namespace qsa_host {

using cuda_callback = void (*)(ggml_tensor * dst, void * stream, void * data);

struct config {
    uint32_t layers;
    uint32_t cells;
    uint32_t block_rows;
    uint32_t hot_blocks;
    uint32_t tile_rows;
    uint32_t admit_rows;
    size_t row_bytes;
    size_t history_budget;
    size_t pin_budget;
    bool uva;
    uint32_t write_rows = 0;
    uint32_t selector_ids = 0;
    const char * nvme_path = nullptr;
    size_t nvme_budget = 0;
    uint32_t kv_format = 0; // 0 = Q4_0 rows, 1 = NVFP4 rows (same 576 B/cell)
    bool gpu_resident = false; // persistent per-layer GPU history during layer-streamed prefill
    bool direct = false; // GPU owns all physical NVFP4 cells
    uint32_t direct_init_cells = 0; // initial physical cells mapped in direct mode (0 = all cells)
};

// Historical KV row formats. Both pack one cell (K+V, 2 heads x 256 dims) into
// 576 bytes, so block, directory, DMA and NVMe layouts are format-neutral.
enum kv_format : uint32_t {
    KV_Q4_0   = 0,
    KV_NVFP4  = 1,
};

// NVFP4 head row: 256 values as 128 packed E2M1 bytes followed by 16 E4M3
// block scales (144 bytes). No global scale; the block scale already carries
// amax/6. This matches the vLLM Qwen4 QSA KV writer byte for byte.
inline uint8_t nvfp4_e4m3_encode(float v) {
    if (std::isnan(v)) return 0x7f;
    const uint8_t sign = std::signbit(v) ? 0x80 : 0x00;
    const float ax = std::fabs(v);
    if (!(ax > 0.0f)) return sign;
    if (ax >= 448.0f) return sign | 0x7e;
    auto round_even = [](float x) {
        const float lo = std::floor(x);
        const float frac = x - lo;
        int r = (int) lo;
        if (frac > 0.5f || (frac == 0.5f && (r & 1))) ++r;
        return r;
    };
    int e = 0;
    const float f = std::frexp(ax, &e); // ax = f * 2^e, f in [0.5, 1)
    int exp_unb = e - 1;
    if (exp_unb < -6) {
        int m = round_even(ax*512.0f); // subnormal step is 2^-9
        if (m >= 8) return sign | 0x08;
        return sign | (uint8_t) m;
    }
    int m = round_even((2.0f*f - 1.0f)*8.0f);
    if (m == 8) { m = 0; ++exp_unb; }
    if (exp_unb > 8) return sign | 0x7e;
    return sign | (uint8_t) ((exp_unb + 7) << 3 | m);
}

inline float nvfp4_e4m3_decode(uint8_t b) {
    const int e = (b >> 3) & 0xf;
    const int m = b & 0x7;
    float v;
    if (e == 15 && m == 7) {
        v = std::numeric_limits<float>::quiet_NaN();
    } else if (e == 0) {
        v = std::ldexp((float) m, -9);
    } else {
        v = std::ldexp((float) (8 + m), e - 10);
    }
    return (b >> 7) ? -v : v;
}

inline void quantize_nvfp4_head_cpu(const float * x, uint8_t * out /*144*/) {
    uint8_t codes[256];
    for (int g = 0; g < 16; ++g) {
        float amax = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float v = x[g*16 + j];
            const float ax = std::fabs(v);
            amax = std::isnan(v) ? std::numeric_limits<float>::infinity() : std::fmax(amax, ax);
        }
        float scaled = amax*(1.0f/6.0f);
        if (scaled < 0x1p-9f) scaled = 0x1p-9f;
        if (scaled > 448.0f) scaled = 448.0f;
        const uint8_t enc = nvfp4_e4m3_encode(scaled);
        out[128 + g] = (amax < std::numeric_limits<float>::infinity()) ? enc : 0x7f;
        const float s = nvfp4_e4m3_decode(enc);
        for (int j = 0; j < 16; ++j) {
            const float v = x[g*16 + j];
            const float ax = std::fabs(v);
            uint32_t mag = 0;
            mag += (ax > 0.25f*s);
            mag += (ax >= 0.75f*s);
            mag += (ax > 1.25f*s);
            mag += (ax >= 1.75f*s);
            mag += (ax > 2.5f*s);
            mag += (ax >= 3.5f*s);
            mag += (ax > 5.0f*s);
            codes[g*16 + j] = (uint8_t) (mag | (std::signbit(v) ? 8u : 0u));
        }
    }
    for (int i = 0; i < 128; ++i) out[i] = (uint8_t) (codes[2*i] | (codes[2*i + 1] << 4));
}

inline void dequantize_nvfp4_head_cpu(const uint8_t * in /*144*/, float * x) {
    static constexpr float mag_val[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (int g = 0; g < 16; ++g) {
        const float s = nvfp4_e4m3_decode(in[128 + g]);
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = in[(g*16 + j)/2];
            const uint8_t code = (j & 1) ? (uint8_t) (byte >> 4) : (uint8_t) (byte & 0xf);
            float v = mag_val[code & 0x7]*s;
            x[g*16 + j] = (code >> 3) ? -v : v;
        }
    }
}

inline void quantize_nvfp4_row_cpu(const float * x /*512*/, uint8_t * out /*288*/) {
    quantize_nvfp4_head_cpu(x, out);
    quantize_nvfp4_head_cpu(x + 256, out + 144);
}

inline void dequantize_nvfp4_row_cpu(const uint8_t * in /*288*/, float * x /*512*/) {
    dequantize_nvfp4_head_cpu(in, x);
    dequantize_nvfp4_head_cpu(in + 144, x + 256);
}

// Quantize 512-wide rows (2 heads x 256) to 288-byte NVFP4 rows on CUDA.
// src_kind: 0 = F32, 1 = F16, 2 = BF16. src_stride is in bytes per row.
void quantize_nvfp4_cuda(const void * src, uint32_t src_kind, uint32_t rows,
        size_t src_stride, void * dst, cudaStream_t stream);

struct stats {
    size_t history_bytes = 0;
    size_t pinned_bytes = 0;
    size_t host_metadata_bytes = 0;
    size_t ram_history_bytes = 0;
    size_t nvme_capacity_bytes = 0;
    size_t nvme_resident_bytes = 0;
    size_t nvme_allocated_bytes = 0;
    size_t gpu_hot_bytes = 0;
    size_t gpu_work_bytes = 0;
    size_t gpu_resident_bytes = 0; // live GPU-resident history buffers (0 after handoff flush)
    bool history_live = false;     // host history backing allocated (lazy; see ensure_history)
    uint64_t block_hits = 0;
    uint64_t block_misses = 0;
    uint64_t evictions = 0;
    uint64_t clean_evictions = 0;
    uint64_t dirty_evictions = 0;
    uint64_t ownership_invalidations = 0;
    uint64_t writebacks = 0;
    uint64_t cell_reuses = 0;
    uint64_t repeated_write_same_hash = 0;
    uint64_t repeated_write_changed_hash = 0;
    uint64_t h2d_bytes = 0; // KV only
    uint64_t h2d_write_input_bytes = 0; // logical write rows; write() may carry them in a block load
    uint64_t h2d_write_block_load_bytes = 0;
    uint64_t h2d_gather_block_bytes = 0;
    uint64_t h2d_gather_row_bytes = 0;
    uint64_t h2d_metadata_bytes = 0; // H2D descriptors, excluded from h2d_bytes
    uint64_t uva_bytes = 0; // KV requested by the gather kernel
    uint64_t d2h_bytes = 0;
    uint64_t d2h_writeback_bytes = 0;
    uint64_t d2h_gather_bytes = 0;
    uint64_t d2h_selector_bytes = 0;
    uint64_t write_ns = 0;
    uint64_t gather_ns = 0;
    uint64_t selector_ns = 0;
    uint64_t copy_to_host_ns = 0;
    uint64_t lease_wait_ns = 0;
    uint64_t sync_wait_ns = 0;
    uint64_t ram_history_hits = 0;
    uint64_t ram_history_misses = 0;
    uint64_t nvme_read_bytes = 0;
    uint64_t nvme_write_bytes = 0;
    uint64_t nvme_read_ops = 0;
    uint64_t nvme_write_ops = 0;
    uint64_t nvme_read_ns = 0;
    uint64_t nvme_write_ns = 0;
    size_t gpu_hot_reserved_bytes = 0;
    uint32_t direct_mapped_cells = 0;
    bool direct_vmm = false;
    bool overflowed = false;
    uint64_t migrated_valid_cells = 0;
    uint64_t migrated_partial_blocks = 0;
};

struct selection {
    std::vector<uint32_t> cells;
    std::vector<int32_t> local;
};

// At most 32 native query lists. Retain physical cell order; the selector owns visibility.
selection plan(const int32_t * ids, size_t count, uint32_t cells, uint32_t tile_rows);

class store {
    struct impl;

public:
    class tile {
    public:
        tile(tile &&) noexcept;
        tile & operator=(tile &&) = delete;
        ~tile();
        // The view has one consumer stream, until tile destruction.
        const void * data(cudaStream_t stream);
        void copy_to_host(void * dst, size_t bytes);
        void copy_q4(void * dst, const uint32_t * cells, size_t rows,
                uint32_t active_cells, uint32_t cap, cudaStream_t stream);
        void copy_q4_compact(void * dst, size_t rows, uint32_t cap, cudaStream_t stream);
        // Dequantize NVFP4 rows to F16 plane layout [256, 2, cap, 2] bytes:
        // per cell K is head0|head1 (1024 B), then the V plane at cap*1024.
        void copy_nvfp4_f16_compact(void * dst, size_t rows, uint32_t cap, cudaStream_t stream);
        // Dequantize NVFP4 rows into physical cell rows of a dense F16 tile.
        void copy_nvfp4_f16_dense(void * dst, const uint32_t * cells, size_t rows,
                uint32_t active_cells, uint32_t cap, cudaStream_t stream);

    private:
        friend class store;
        explicit tile(std::shared_ptr<impl> pool);
        std::shared_ptr<impl> pool;
        cudaStream_t consumer = nullptr;
        bool consuming = false;
    };

    explicit store(const config & cfg);
    store(const store &) = delete;
    store & operator=(const store &) = delete;
    ~store();

    // CPU operations accept and return stored bytes, not decoded floats.
    void seed(uint32_t layer, const void * rows, size_t bytes);
    const void * history_prefix(uint32_t layer, uint32_t cells);
    void write(uint32_t layer, uint32_t cell, const void * row);
    void write_rows(uint32_t layer, const uint32_t * cells, const void * rows, size_t count);
    void read(uint32_t layer, uint32_t cell, void * row);
    void flush();
    tile gather(uint32_t layer, const std::vector<uint32_t> & sorted_cells);
    void record_gather_time(uint64_t nanoseconds);
    void select_union_cuda(const int32_t * ids, size_t count, uint32_t cells,
            cudaStream_t stream, std::vector<uint32_t> & selected);
    // Bitmap selector for bounded cell counts (cells <= tile_rows): marks ids
    // on the GPU and copies only the bitmap back. Restored from 23fbb0cd8.
    void select_union_bitmap_cuda(const int32_t * ids, size_t count, uint32_t cells,
            cudaStream_t stream, std::vector<uint32_t> & selected);
    void clear_q4_cuda(void * dst, uint32_t active_cells, uint32_t cap, cudaStream_t stream);
    void build_mask_cuda(const int32_t * ids, size_t stride, size_t width,
            uint32_t cells, uint32_t cap, void * dst, cudaStream_t stream);
    void build_compact_mask_cuda(const int32_t * ids, size_t stride, size_t width,
            uint32_t cells, uint32_t cap, void * dst, cudaStream_t stream);
    // GPU-side compact mask via bitmap + word prefix sums. No host transfer
    // or stream synchronization. Throws std::invalid_argument before any
    // launch when the bitmap workspace does not fit.
    void build_compact_mask_bitmap_cuda(const int32_t * ids, size_t stride, size_t width,
            uint32_t cells, uint32_t cap, void * dst, cudaStream_t stream);
    // Layer-streamed prefill: two reusable GPU buffers holding one QSA
    // layer's complete NVFP4 history ([K plane cells][V plane cells]).
    // Allocation is lazy and failure is reported, never fatal.
    bool ensure_layer_buffers();
    // GPU-resident prefill handoff: copy rows appended on the GPU since the
    // last host write back to the host store (exact bytes), then invalidate
    // the resident copies. Also runs automatically before any host-side
    // operation (read/write/gather/seed/seq ops) via prepare().
    void flush_resident();
    uint32_t load_layer(uint32_t layer, uint32_t first_cell, cudaStream_t consumer);
    void append_layer_rows(const void * kk, const void * vv, const int64_t * cells,
            uint32_t rows, cudaStream_t stream);
    void dequant_layer_tiles(const int32_t * ids, size_t stride, size_t width,
            uint32_t cap, uint32_t sel_len, void * dst_f16, int32_t * kv_rows,
            uint16_t * mask, cudaStream_t stream);
    void remap_layer_tiles(const int32_t * ids, size_t stride, size_t width,
            uint32_t sel_len, int32_t * kv_rows, uint16_t * mask, cudaStream_t stream);
    void mask_layer_tiles(const int32_t * ids, size_t stride, size_t width,
            uint32_t sel_len, uint16_t * mask, cudaStream_t stream);
    void layer_tiles_impl(const int32_t * ids, size_t stride, size_t width,
            uint32_t cap, uint32_t sel_len, void * dst_f16, int32_t * kv_rows,
            uint16_t * mask, cudaStream_t stream, int mode);
    void writeback_layer_rows(uint32_t layer, const int64_t * cells, uint32_t rows,
            cudaStream_t stream);
    bool direct() const;
    uint32_t direct_mapped_cells() const;
    uint32_t direct_max_cells() const;
    bool direct_uses_vmm() const;
    size_t estimate_grow_direct_bytes(uint32_t target_cells) const;
    size_t estimate_overflow_work_bytes() const;
    bool grow_direct(uint32_t target_cells, cudaStream_t stream = nullptr);
    void transition_direct_to_host(size_t hot_vram_budget, uint32_t populated_cells,
            const uint8_t * authoritative_valid = nullptr, size_t authoritative_len = 0);
    uint8_t cell_state(uint32_t layer, uint32_t cell) const;
    uint64_t cell_hash(uint32_t layer, uint32_t cell) const;
    void append_direct(uint32_t layer, const void * k, const void * v, const int64_t * ki, const int64_t * vi,
            uint32_t rows, cudaStream_t stream);
    void gather_direct(uint32_t layer, const int32_t * ids, size_t count, uint32_t cells, uint32_t cap,
            void * dst, cudaStream_t stream, bool compact = false);
    void set_cuda_append_callback(cuda_callback callback);
    ggml_cuda_custom_dispatch * cuda_append_dispatch();
    void set_cuda_gather_callback(cuda_callback callback);
    ggml_cuda_custom_dispatch * cuda_gather_dispatch();
    void set_cuda_quantize_callback(cuda_callback callback);
    ggml_cuda_custom_dispatch * cuda_quantize_dispatch();
    void set_cuda_layer_callback(cuda_callback callback);
    ggml_cuda_custom_dispatch * cuda_layer_dispatch();
    uint32_t kv_format() const;

    // Ownership: drop the native sequence range [p0, p1) of one layer. Waits for
    // outstanding asynchronous leases, writes dirty blocks back exactly, and
    // invalidates the directory generations of every touched block.
    void seq_rm(uint32_t layer, uint32_t p0, uint32_t p1);
    void prepare_seq_rm(uint32_t layer, uint32_t p0, uint32_t p1);

    // Ownership: copy the native sequence range [p0, p1) to dst0 in the same layer.
    // Source dirty blocks are written back first and destination generations are
    // invalidated, so no stale backing can be resurrected.
    void seq_cp(uint32_t layer, uint32_t p0, uint32_t p1, uint32_t dst0);

    // Explicitly rejected until implemented: context shift and state save/restore.
    // They throw std::logic_error so an experimental caller cannot bypass the store.
    void seq_add(uint32_t layer, uint32_t p0, uint32_t p1, int32_t shift);
    void state_save(std::vector<unsigned char> & out) const;
    void state_restore(const std::vector<unsigned char> & in);
    stats statistics() const;

private:
    std::shared_ptr<impl> pool;
};

} // namespace qsa_host
