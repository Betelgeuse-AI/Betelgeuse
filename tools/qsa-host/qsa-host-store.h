#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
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
};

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
    void write(uint32_t layer, uint32_t cell, const void * row);
    void write_rows(uint32_t layer, const uint32_t * cells, const void * rows, size_t count);
    void read(uint32_t layer, uint32_t cell, void * row);
    void flush();
    tile gather(uint32_t layer, const std::vector<uint32_t> & sorted_cells);
    void record_gather_time(uint64_t nanoseconds);
    void select_union_cuda(const int32_t * ids, size_t count, uint32_t cells,
            cudaStream_t stream, std::vector<uint32_t> & selected);
    void clear_q4_cuda(void * dst, uint32_t active_cells, uint32_t cap, cudaStream_t stream);
    void build_mask_cuda(const int32_t * ids, size_t stride, size_t width,
            uint32_t cells, uint32_t cap, void * dst, cudaStream_t stream);
    void build_compact_mask_cuda(const int32_t * ids, size_t stride, size_t width,
            uint32_t cells, uint32_t cap, void * dst, cudaStream_t stream);
    void set_cuda_gather_callback(cuda_callback callback);
    ggml_cuda_custom_dispatch * cuda_gather_dispatch();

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
