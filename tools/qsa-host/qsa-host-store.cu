#include "qsa-host-store.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace qsa_host {
namespace {

void cu(cudaError_t e) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("QSA host CUDA: ") + cudaGetErrorString(e));
    }
}

size_t mul(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max()/b) {
        throw std::invalid_argument("QSA host size overflow");
    }
    return a*b;
}

size_t add(size_t a, size_t b) {
    if (a > std::numeric_limits<size_t>::max() - b) {
        throw std::invalid_argument("QSA host size overflow");
    }
    return a + b;
}

struct device_buffer {
    void * p = nullptr;
    void allocate(size_t n) { cu(cudaMalloc(&p, n)); }
    ~device_buffer() { if (p) cudaFree(p); }
};

struct pinned_buffer {
    void * p = nullptr;
    void allocate(size_t n, unsigned flags = cudaHostAllocDefault) { cu(cudaHostAlloc(&p, n, flags)); }
    ~pinned_buffer() { if (p) cudaFreeHost(p); }
};

struct events {
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;
    cudaEvent_t done = nullptr;
    void allocate() {
        cu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        cu(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        cu(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    }
    ~events() {
        if (done) cudaEventDestroy(done);
        if (ready) cudaEventDestroy(ready);
        if (stream) cudaStreamDestroy(stream);
    }
};

// One warp per selected row, adapted from BasinKV's QSA hot/UVA gather; copy raw bytes instead of dequantizing.
__global__ void pack(const unsigned char * const * src, unsigned char * dst, size_t row_bytes, uint32_t n) {
    const uint32_t row = blockIdx.x*4 + threadIdx.x/32;
    const uint32_t lane = threadIdx.x%32;
    if (row >= n) return;
    const auto * from = reinterpret_cast<const uint32_t *>(src[row]);
    auto * to = reinterpret_cast<uint32_t *>(dst + row*row_bytes);
    for (size_t i = lane; i < row_bytes/4; i += 32) to[i] = from[i];
}

__global__ void scatter(const unsigned char * src, unsigned char * dst, const uint32_t * offsets, size_t row_bytes, uint32_t n) {
    const uint32_t row = blockIdx.x*4 + threadIdx.x/32;
    const uint32_t lane = threadIdx.x%32;
    if (row >= n) return;
    const auto * from = reinterpret_cast<const uint32_t *>(src + row*row_bytes);
    auto * to = reinterpret_cast<uint32_t *>(dst + offsets[row]);
    for (size_t i = lane; i < row_bytes/4; i += 32) to[i] = from[i];
}

} // namespace

selection plan(const int32_t * ids, size_t count, uint32_t cells, uint32_t tile_rows) {
    if (count && !ids) throw std::invalid_argument("missing QSA selection");
    if (!tile_rows || tile_rows > INT32_MAX || count > 32u*2304u) {
        throw std::invalid_argument("QSA selection exceeds the configured tile");
    }
    selection out;
    out.cells.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] < 0) continue;
        if (uint32_t(ids[i]) >= cells) throw std::out_of_range("QSA selected cell");
        out.cells.push_back(ids[i]);
    }
    std::sort(out.cells.begin(), out.cells.end());
    out.cells.erase(std::unique(out.cells.begin(), out.cells.end()), out.cells.end());
    if (out.cells.size() > tile_rows) throw std::invalid_argument("QSA selection exceeds the configured tile");
    out.local.resize(count, -1);
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] >= 0) {
            out.local[i] = std::lower_bound(out.cells.begin(), out.cells.end(), uint32_t(ids[i])) - out.cells.begin();
        }
    }
    return out;
}

struct store::impl {
    static constexpr size_t absent = SIZE_MAX;

    struct block {
        size_t slot = absent;
        uint64_t generation = 0;
    };
    struct slot {
        size_t block_id = absent;
        uint64_t generation = 0;
        uint64_t last_use = 0;
        bool dirty = false;
        bool leased = false;
    };

    const config cfg;
    size_t blocks_per_layer;
    size_t block_bytes;
    int device;
    std::vector<block> directory;
    std::vector<slot> slots;
    std::vector<uint8_t> cell_state;
    std::vector<unsigned char> history;
    pinned_buffer history_pin, stage, ptrs, writeback;
    device_buffer hot, packed, device_stage, device_ptrs, device_write;
    events sync;
    unsigned char * host = nullptr;
    unsigned char * host_uva = nullptr;
    stats metrics;
    uint64_t epoch = 0;
    bool live = false;
    bool pending = false;
    bool failed = false;

    explicit impl(const config & c) : cfg(c) {
        if (!c.layers || !c.cells || !c.block_rows || !c.hot_blocks || c.tile_rows < c.block_rows ||
                c.tile_rows > INT32_MAX || !c.row_bytes || c.row_bytes%4 || c.admit_rows > c.block_rows) {
            throw std::invalid_argument("invalid QSA host geometry");
        }
        blocks_per_layer = (size_t(c.cells) + c.block_rows - 1)/c.block_rows;
        const size_t blocks = mul(blocks_per_layer, c.layers);
        block_bytes = mul(c.block_rows, c.row_bytes);
        metrics.history_bytes = mul(block_bytes, blocks);
        metrics.host_metadata_bytes = add(mul(blocks, sizeof(block)), add(mul(c.hot_blocks, sizeof(slot)), mul(c.cells, c.layers)));
        if (add(metrics.history_bytes, metrics.host_metadata_bytes) > c.history_budget) {
            throw std::invalid_argument("QSA host history budget exceeded");
        }
        const size_t rows_bytes = mul(c.row_bytes, c.tile_rows);
        const size_t ptr_bytes = mul(c.tile_rows, sizeof(void *));
        metrics.gpu_hot_bytes = mul(c.hot_blocks, block_bytes);
        const size_t stage_bytes = c.uva ? rows_bytes : add(rows_bytes, metrics.gpu_hot_bytes);
        metrics.pinned_bytes = add(add(stage_bytes, ptr_bytes), add(block_bytes, c.uva ? metrics.history_bytes : 0));
        if (metrics.pinned_bytes > c.pin_budget) throw std::invalid_argument("QSA host pin budget exceeded");
        metrics.gpu_work_bytes = add(add(add(rows_bytes, ptr_bytes), rows_bytes), c.uva ? 0 : stage_bytes);
        cu(cudaGetDevice(&device));
        if (c.uva) {
            int mapped = 0;
            cu(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device));
            if (!mapped) throw std::runtime_error("QSA host UVA unavailable");
        }
        sync.allocate();
        directory.resize(blocks);
        slots.resize(c.hot_blocks);
        cell_state.resize(mul(c.cells, c.layers), 0);
        if (c.uva) {
            history_pin.allocate(metrics.history_bytes, cudaHostAllocMapped);
            host = static_cast<unsigned char *>(history_pin.p);
            cu(cudaHostGetDevicePointer(reinterpret_cast<void **>(&host_uva), host, 0));
            std::memset(host, 0, metrics.history_bytes);
        } else {
            history.resize(metrics.history_bytes, 0);
            host = history.data();
        }
        stage.allocate(stage_bytes);
        ptrs.allocate(ptr_bytes);
        writeback.allocate(block_bytes);
        hot.allocate(metrics.gpu_hot_bytes);
        packed.allocate(rows_bytes);
        device_write.allocate(rows_bytes);
        device_ptrs.allocate(ptr_bytes);
        if (!c.uva) device_stage.allocate(stage_bytes);
    }

    ~impl() {
        cudaSetDevice(device);
        if (pending) cudaEventSynchronize(sync.done);
        if (sync.stream) cudaStreamSynchronize(sync.stream);
    }

    unsigned char * slot_ptr(size_t s) { return static_cast<unsigned char *>(hot.p) + s*block_bytes; }
    unsigned char * host_ptr(size_t b) { return host + b*block_bytes; }
    size_t id(uint32_t layer, uint32_t cell) const {
        if (layer >= cfg.layers || cell >= cfg.cells) throw std::out_of_range("QSA host cell");
        return size_t(layer)*blocks_per_layer + cell/cfg.block_rows;
    }
    size_t offset(uint32_t cell) const { return (cell%cfg.block_rows)*cfg.row_bytes; }
    size_t cell_id(uint32_t layer, uint32_t cell) const { return size_t(layer)*cfg.cells + cell; }

    void prepare() {
        cu(cudaSetDevice(device));
        if (failed) throw std::runtime_error("QSA host store failed");
        if (live) throw std::logic_error("QSA host tile still leased");
        if (pending) {
            const auto start = std::chrono::steady_clock::now();
            cu(cudaEventSynchronize(sync.done));
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
            metrics.lease_wait_ns += elapsed;
            metrics.sync_wait_ns += elapsed;
            pending = false;
        }
        for (auto & s : slots) s.leased = false;
    }

    void sync_stream(cudaStream_t stream) {
        const auto start = std::chrono::steady_clock::now();
        cu(cudaStreamSynchronize(stream));
        metrics.sync_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    }

    void flush_slot(size_t s) {
        auto & entry = slots[s];
        if (!entry.dirty) return;
        cu(cudaMemcpyAsync(writeback.p, slot_ptr(s), block_bytes, cudaMemcpyDeviceToHost, sync.stream));
        sync_stream(sync.stream);
        std::memcpy(host_ptr(entry.block_id), writeback.p, block_bytes);
        entry.dirty = false;
        ++metrics.writebacks;
        metrics.d2h_bytes += block_bytes;
    }

    size_t hit(size_t b) const {
        const auto & info = directory[b];
        const size_t s = info.slot;
        if (s != absent && slots[s].block_id == b && slots[s].generation == info.generation) return s;
        return absent;
    }

    size_t admit(size_t b) {
        size_t victim = absent;
        for (size_t s = 0; s < slots.size(); ++s) {
            if (slots[s].leased) continue;
            if (slots[s].block_id == absent) { victim = s; break; }
            if (victim == absent || slots[s].last_use < slots[victim].last_use) victim = s;
        }
        if (victim == absent) return absent;
        flush_slot(victim);
        auto & entry = slots[victim];
        if (entry.block_id != absent) {
            directory[entry.block_id].slot = absent;
            ++metrics.evictions;
        }
        auto & block = directory[b];
        block.slot = victim;
        entry = {b, block.generation, ++epoch, false, true};
        return victim;
    }

    void release(cudaStream_t stream) noexcept {
        const auto status = cudaSetDevice(device);
        if (status == cudaSuccess && cudaEventRecord(sync.done, stream) == cudaSuccess) {
            pending = true;
        } else {
            cudaDeviceSynchronize();
            failed = true;
        }
        live = false;
    }
};

store::store(const config & cfg) : pool(std::make_shared<impl>(cfg)) {}
store::~store() = default;
store::tile::tile(std::shared_ptr<impl> p) : pool(std::move(p)) {}
store::tile::tile(tile && other) noexcept = default;
store::tile::~tile() {
    if (pool) pool->release(consuming ? consumer : pool->sync.stream);
}
const void * store::tile::data(cudaStream_t stream) {
    if (!pool || (consuming && stream != consumer)) throw std::logic_error("invalid QSA host tile consumer");
    cu(cudaSetDevice(pool->device));
    cu(cudaStreamWaitEvent(stream, pool->sync.ready, 0));
    consumer = stream;
    consuming = true;
    return pool->packed.p;
}

void store::tile::copy_to_host(void * dst, size_t bytes) {
    if (!pool || !dst || bytes > pool->cfg.tile_rows*pool->cfg.row_bytes) throw std::invalid_argument("invalid QSA host tile copy");
    auto * src = static_cast<const unsigned char *>(data(nullptr));
    const auto start = std::chrono::steady_clock::now();
    cu(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, nullptr));
    pool->sync_stream(nullptr);
    pool->metrics.d2h_bytes += bytes;
    pool->metrics.copy_to_host_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
}

void store::seed(uint32_t layer, const void * rows, size_t bytes) {
    auto & p = *pool;
    const size_t first = p.id(layer, 0);
    if (!rows || bytes != mul(p.cfg.cells, p.cfg.row_bytes)) throw std::invalid_argument("QSA host layer byte count");
    p.prepare();
    for (size_t b = first; b < first + p.blocks_per_layer; ++b) {
        const size_t s = p.hit(b);
        if (s != impl::absent) p.slots[s] = {};
        p.directory[b].slot = impl::absent;
        ++p.directory[b].generation;
    }
    std::memcpy(p.host_ptr(first), rows, bytes);
    std::fill(p.cell_state.begin() + size_t(layer)*p.cfg.cells,
            p.cell_state.begin() + size_t(layer + 1)*p.cfg.cells, 1);
}

void store::seq_rm(uint32_t layer, uint32_t p0, uint32_t p1) {
    auto & p = *pool;
    if (layer >= p.cfg.layers || p0 > p1 || p1 > p.cfg.cells) throw std::out_of_range("QSA host cell");
    if (p0 == p1) return;
    p.prepare(); // waits for the released consumer event, refuses a live tile
    const size_t first = p.id(layer, p0);
    const size_t last  = p.id(layer, p1 - 1);
    for (size_t b = first; b <= last; ++b) {
        const size_t s = p.hit(b);
        if (s != impl::absent) {
            p.flush_slot(s); // exact bytes back to history before invalidation
            p.slots[s] = {};
            ++p.metrics.evictions;
        }
        p.directory[b].slot = impl::absent;
        ++p.directory[b].generation;
    }
    for (uint32_t cell = p0; cell < p1; ++cell) {
        auto & state = p.cell_state[p.cell_id(layer, cell)];
        if (state == 1) state = 2;
    }
}

void store::prepare_seq_rm(uint32_t layer, uint32_t p0, uint32_t p1) {
    auto & p = *pool;
    if (layer >= p.cfg.layers || p0 > p1 || p1 > p.cfg.cells) throw std::out_of_range("QSA host cell");
    if (p0 == p1) return;
    p.prepare();
    const size_t first = p.id(layer, p0);
    const size_t last = p.id(layer, p1 - 1);
    for (size_t b = first; b <= last; ++b) {
        const size_t s = p.hit(b);
        if (s != impl::absent) p.flush_slot(s);
    }
}

void store::seq_cp(uint32_t layer, uint32_t p0, uint32_t p1, uint32_t dst0) {
    auto & p = *pool;
    if (layer >= p.cfg.layers || p0 > p1 || p1 > p.cfg.cells || dst0 > p.cfg.cells - (p1 - p0)) {
        throw std::out_of_range("QSA host cell");
    }
    if (p0 == p1 || p0 == dst0) return;
    p.prepare();
    // the source must be exact in history before it is copied
    for (size_t b = p.id(layer, p0); b <= p.id(layer, p1 - 1); ++b) {
        const size_t s = p.hit(b);
        if (s != impl::absent) p.flush_slot(s);
    }
    // destination bytes are preserved before being replaced, then invalidated
    for (size_t b = p.id(layer, dst0); b <= p.id(layer, dst0 + (p1 - p0) - 1); ++b) {
        const size_t s = p.hit(b);
        if (s != impl::absent) {
            p.flush_slot(s);
            p.slots[s] = {};
            ++p.metrics.evictions;
        }
        p.directory[b].slot = impl::absent;
        ++p.directory[b].generation;
    }
    // history is cell-contiguous per layer; memmove covers overlapping ranges
    auto * base = static_cast<unsigned char *>(p.host_ptr(p.id(layer, 0)));
    std::memmove(base + (size_t) dst0 * p.cfg.row_bytes, base + (size_t) p0 * p.cfg.row_bytes,
                 (size_t) (p1 - p0) * p.cfg.row_bytes);
    std::fill(p.cell_state.begin() + size_t(layer)*p.cfg.cells + dst0,
            p.cell_state.begin() + size_t(layer)*p.cfg.cells + dst0 + (p1 - p0), 1);
}

void store::seq_add(uint32_t, uint32_t, uint32_t, int32_t) {
    throw std::logic_error("QSA host store context shift is not implemented");
}

void store::state_save(std::vector<unsigned char> &) const {
    throw std::logic_error("QSA host store state save is not implemented");
}

void store::state_restore(const std::vector<unsigned char> &) {
    throw std::logic_error("QSA host store state restore is not implemented");
}

void store::write(uint32_t layer, uint32_t cell, const void * row) {
    auto & p = *pool;
    const size_t b = p.id(layer, cell);
    if (!row) throw std::invalid_argument("missing QSA host write row");
    p.prepare();
    const auto start = std::chrono::steady_clock::now();
    try {
        size_t s = p.hit(b);
        const size_t off = p.offset(cell);
        if (s == impl::absent) {
            s = p.admit(b);
            if (s == impl::absent) throw std::logic_error("QSA host write has no evictable block");
            std::memcpy(p.stage.p, p.host_ptr(b), p.block_bytes);
            std::memcpy(static_cast<unsigned char *>(p.stage.p) + off, row, p.cfg.row_bytes);
            cu(cudaMemcpyAsync(p.slot_ptr(s), p.stage.p, p.block_bytes, cudaMemcpyHostToDevice, p.sync.stream));
            p.metrics.h2d_bytes += p.block_bytes;
        } else {
            std::memcpy(p.stage.p, row, p.cfg.row_bytes);
            cu(cudaMemcpyAsync(p.slot_ptr(s) + off, p.stage.p, p.cfg.row_bytes, cudaMemcpyHostToDevice, p.sync.stream));
            p.metrics.h2d_bytes += p.cfg.row_bytes;
        }
        p.slots[s].generation = ++p.directory[b].generation;
        p.slots[s].dirty = true;
        p.slots[s].last_use = ++p.epoch;
        auto & cell_state = p.cell_state[p.cell_id(layer, cell)];
        if (cell_state == 2) ++p.metrics.cell_reuses;
        cell_state = 1;
        p.sync_stream(p.sync.stream);
        p.metrics.write_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    } catch (...) {
        p.failed = true;
        throw;
    }
}

void store::write_rows(uint32_t layer, const uint32_t * cells, const void * rows, size_t count) {
    auto & p = *pool;
    if (layer >= p.cfg.layers || (count && (!cells || !rows)) || count > p.cfg.tile_rows) {
        throw std::invalid_argument("invalid QSA host write batch");
    }
    if (!count) return;
    p.prepare();
    const auto start = std::chrono::steady_clock::now();
    try {
        std::vector<size_t> order(count);
        for (size_t i = 0; i < count; ++i) {
            p.id(layer, cells[i]);
            order[i] = i;
        }
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return cells[a] < cells[b]; });
        for (size_t i = 1; i < count; ++i) {
            if (cells[order[i - 1]] == cells[order[i]]) throw std::invalid_argument("duplicate QSA host write cell");
        }

        auto * staged = static_cast<unsigned char *>(p.stage.p);
        auto * offsets = static_cast<uint32_t *>(p.ptrs.p);
        const auto * src = static_cast<const unsigned char *>(rows);
        for (size_t i = 0; i < count; ++i) {
            const uint32_t cell = cells[order[i]];
            std::memcpy(staged + i*p.cfg.row_bytes, src + order[i]*p.cfg.row_bytes, p.cfg.row_bytes);
            offsets[i] = p.offset(cell);
        }

        const size_t data_bytes = count*p.cfg.row_bytes;
        cu(cudaMemcpyAsync(p.device_write.p, staged, data_bytes, cudaMemcpyHostToDevice, p.sync.stream));
        cu(cudaMemcpyAsync(p.device_ptrs.p, offsets, count*sizeof(uint32_t), cudaMemcpyHostToDevice, p.sync.stream));
        auto * device_offsets = static_cast<const uint32_t *>(p.device_ptrs.p);
        auto * device_rows = static_cast<const unsigned char *>(p.device_write.p);

        for (size_t i = 0; i < count;) {
            const size_t b = p.id(layer, cells[order[i]]);
            size_t end = i + 1;
            while (end < count && p.id(layer, cells[order[end]]) == b) ++end;
            size_t s = p.hit(b);
            if (s == impl::absent) {
                s = p.admit(b);
                if (s == impl::absent) throw std::logic_error("QSA host write has no evictable block");
                cu(cudaMemcpyAsync(p.slot_ptr(s), p.host_ptr(b), p.block_bytes, cudaMemcpyHostToDevice, p.sync.stream));
                p.metrics.h2d_bytes += p.block_bytes;
            }
            scatter<<<(end - i + 3)/4, 128, 0, p.sync.stream>>>(device_rows + i*p.cfg.row_bytes,
                    p.slot_ptr(s), device_offsets + i, p.cfg.row_bytes, end - i);
            cu(cudaGetLastError());
            auto & slot = p.slots[s];
            for (size_t j = i; j < end; ++j) {
                slot.generation = ++p.directory[b].generation;
                auto & cell_state = p.cell_state[p.cell_id(layer, cells[order[j]])];
                if (cell_state == 2) ++p.metrics.cell_reuses;
                cell_state = 1;
            }
            slot.dirty = true;
            slot.last_use = ++p.epoch;
            slot.leased = false;
            i = end;
        }
        p.metrics.h2d_bytes += data_bytes;
        p.sync_stream(p.sync.stream);
        p.metrics.write_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    } catch (...) {
        p.failed = true;
        throw;
    }
}

void store::read(uint32_t layer, uint32_t cell, void * row) {
    auto & p = *pool;
    const size_t b = p.id(layer, cell);
    if (!row) throw std::invalid_argument("missing QSA host read row");
    p.prepare();
    try {
        if (const size_t s = p.hit(b); s != impl::absent) p.flush_slot(s);
        std::memcpy(row, p.host_ptr(b) + p.offset(cell), p.cfg.row_bytes);
    } catch (...) {
        p.failed = true;
        throw;
    }
}

void store::flush() {
    auto & p = *pool;
    p.prepare();
    try {
        for (size_t s = 0; s < p.slots.size(); ++s) p.flush_slot(s);
    } catch (...) {
        p.failed = true;
        throw;
    }
}

store::tile store::gather(uint32_t layer, const std::vector<uint32_t> & sorted_cells) {
    auto & p = *pool;
    if (layer >= p.cfg.layers || sorted_cells.empty() || sorted_cells.size() > p.cfg.tile_rows ||
            sorted_cells.back() >= p.cfg.cells || !std::is_sorted(sorted_cells.begin(), sorted_cells.end()) ||
            std::adjacent_find(sorted_cells.begin(), sorted_cells.end()) != sorted_cells.end()) {
        throw std::invalid_argument("invalid QSA host gather cells");
    }
    p.prepare();
    auto * staged = static_cast<unsigned char *>(p.stage.p);
    auto * dev_staged = static_cast<unsigned char *>(p.device_stage.p);
    auto ** ptr = static_cast<const unsigned char **>(p.ptrs.p);
    size_t staged_bytes = 0;
    size_t cold_bytes = 0;
    const size_t cold_base = p.metrics.gpu_hot_bytes;
    try {
        // Protect all hits before admitting any misses for this tile.
        for (const auto cell : sorted_cells) {
            if (const size_t s = p.hit(p.id(layer, cell)); s != impl::absent) p.slots[s].leased = true;
        }
        for (size_t i = 0; i < sorted_cells.size();) {
            const size_t b = p.id(layer, sorted_cells[i]);
            size_t end = i + 1;
            while (end < sorted_cells.size() && p.id(layer, sorted_cells[end]) == b) ++end;
            size_t s = p.hit(b);
            if (s != impl::absent) {
                ++p.metrics.block_hits;
                p.slots[s].last_use = ++p.epoch;
            } else {
                ++p.metrics.block_misses;
                if (end - i >= p.cfg.admit_rows && p.cfg.admit_rows) {
                    s = p.admit(b);
                    if (s != impl::absent) {
                        if (p.cfg.uva) {
                            cu(cudaMemcpyAsync(p.slot_ptr(s), p.host_ptr(b), p.block_bytes, cudaMemcpyHostToDevice, p.sync.stream));
                        } else {
                            std::memcpy(staged + staged_bytes, p.host_ptr(b), p.block_bytes);
                            cu(cudaMemcpyAsync(p.slot_ptr(s), staged + staged_bytes, p.block_bytes, cudaMemcpyHostToDevice, p.sync.stream));
                            staged_bytes += p.block_bytes;
                        }
                        p.metrics.h2d_bytes += p.block_bytes;
                    }
                }
            }
            for (; i < end; ++i) {
                const size_t off = p.offset(sorted_cells[i]);
                if (s != impl::absent) {
                    ptr[i] = p.slot_ptr(s) + off;
                } else if (p.cfg.uva) {
                    ptr[i] = p.host_uva + b*p.block_bytes + off;
                    p.metrics.uva_bytes += p.cfg.row_bytes;
                } else {
                    std::memcpy(staged + cold_base + cold_bytes, p.host_ptr(b) + off, p.cfg.row_bytes);
                    ptr[i] = dev_staged + cold_base + cold_bytes;
                    cold_bytes += p.cfg.row_bytes;
                }
            }
        }
        if (cold_bytes) {
            cu(cudaMemcpyAsync(dev_staged + cold_base, staged + cold_base, cold_bytes, cudaMemcpyHostToDevice, p.sync.stream));
            p.metrics.h2d_bytes += cold_bytes;
        }
        cu(cudaMemcpyAsync(p.device_ptrs.p, p.ptrs.p, sorted_cells.size()*sizeof(void *), cudaMemcpyHostToDevice, p.sync.stream));
        pack<<<(sorted_cells.size() + 3)/4, 128, 0, p.sync.stream>>>(static_cast<const unsigned char * const *>(p.device_ptrs.p),
            static_cast<unsigned char *>(p.packed.p), p.cfg.row_bytes, sorted_cells.size());
        cu(cudaGetLastError());
        cu(cudaEventRecord(p.sync.ready, p.sync.stream));
        p.live = true;
        return tile(pool);
    } catch (...) {
        p.failed = true;
        throw;
    }
}

stats store::statistics() const { return pool->metrics; }

void store::record_gather_time(uint64_t nanoseconds) {
    pool->metrics.gather_ns += nanoseconds;
}

} // namespace qsa_host
