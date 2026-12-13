#include "qsa-host-store.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace {

constexpr size_t row_bytes = 576;

void check_impl(bool ok, int line) {
    if (!ok) throw std::runtime_error("QSA host test failed at line " + std::to_string(line));
}

#define check(condition) check_impl(condition, __LINE__)

void cu(cudaError_t e) { check(e == cudaSuccess); }

void round_trip(bool uva) {
    constexpr uint32_t layers = 2, cells = 70, hot = 2;
    constexpr size_t budget = 1 << 20;
    const qsa_host::config cfg{layers, cells, 4, hot, 24, 1, row_bytes, budget, budget, uva};
    qsa_host::store s(cfg);
    std::vector<unsigned char> history[layers];
    for (uint32_t layer = 0; layer < layers; ++layer) {
        auto & data = history[layer];
        data.resize(cells*row_bytes);
        for (size_t i = 0; i < data.size(); ++i) data[i] = (i*17 + (i >> 8) + layer*11)%253;
        s.seed(layer, data.data(), data.size());
    }
    cudaStream_t stream;
    cu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    unsigned char * pinned = nullptr;
    cu(cudaMallocHost(&pinned, cfg.tile_rows*row_bytes));
    std::vector<unsigned char> row(row_bytes), actual(row_bytes);
    auto overwrite = [&](uint32_t layer, uint32_t cell, int byte) {
        std::fill(row.begin(), row.end(), byte);
        s.write(layer, cell, row.data());
        std::memcpy(history[layer].data() + cell*row_bytes, row.data(), row_bytes);
    };
    overwrite(0, 0, 241);
    overwrite(0, 5, 242);
    overwrite(1, 69, 243); // forces dirty eviction of block zero
    const uint32_t write_cells[] = {12, 13, 16, 50};
    std::vector<unsigned char> write_rows(std::size(write_cells)*row_bytes);
    for (size_t i = 0; i < std::size(write_cells); ++i) {
        std::fill(write_rows.begin() + i*row_bytes, write_rows.begin() + (i + 1)*row_bytes, 220 + i);
        std::memcpy(history[0].data() + write_cells[i]*row_bytes, write_rows.data() + i*row_bytes, row_bytes);
    }
    s.write_rows(0, write_cells, write_rows.data(), std::size(write_cells));
    check(s.statistics().writebacks >= 1 && s.statistics().evictions >= 1);

    const int32_t ids[] = {5, -1, 0, 6, 5, 10, 69, -1, 8};
    const auto sel = qsa_host::plan(ids, std::size(ids), cells, cfg.tile_rows);
    check((sel.cells == std::vector<uint32_t>{0, 5, 6, 8, 10, 69}));
    check((sel.local == std::vector<int32_t>{1, -1, 0, 2, 1, 4, 5, -1, 3}));
    {
        auto t = s.gather(0, sel.cells);
        cu(cudaMemcpyAsync(pinned, t.data(stream), sel.cells.size()*row_bytes, cudaMemcpyDeviceToHost, stream));
        bool rejected = false;
        try { s.write(0, 5, row.data()); } catch (const std::logic_error &) { rejected = true; }
        check(rejected);
    }
    // Do not synchronize the consumer. A different write must wait for the released tile.
    const auto before = history[0];
    overwrite(0, 5, 247);
    for (size_t i = 0; i < sel.cells.size(); ++i) {
        check(std::memcmp(pinned + i*row_bytes, before.data() + sel.cells[i]*row_bytes, row_bytes) == 0);
    }
    {
        auto t = s.gather(0, sel.cells);
        t.copy_to_host(pinned, sel.cells.size()*row_bytes);
    }
    for (size_t i = 0; i < sel.cells.size(); ++i) {
        check(std::memcmp(pinned + i*row_bytes, history[0].data() + sel.cells[i]*row_bytes, row_bytes) == 0);
    }
    s.flush();
    for (uint32_t layer = 0; layer < layers; ++layer) {
        for (uint32_t cell = 0; cell < cells; ++cell) {
            s.read(layer, cell, actual.data());
            check(std::memcmp(actual.data(), history[layer].data() + cell*row_bytes, row_bytes) == 0);
        }
    }
    auto bad = cfg;
    bad.pin_budget = 1;
    bool rejected = false;
    try { qsa_host::store unused(bad); } catch (const std::invalid_argument &) { rejected = true; }
    check(rejected);
    bad = cfg;
    bad.history_budget = 1;
    rejected = false;
    try { qsa_host::store unused(bad); } catch (const std::invalid_argument &) { rejected = true; }
    check(rejected);
    const int32_t invalid[] = {0, 70};
    rejected = false;
    try { qsa_host::plan(invalid, std::size(invalid), cells, cfg.tile_rows); } catch (const std::out_of_range &) { rejected = true; }
    check(rejected);

    // The tile owns the allocation even when the original store is gone.
    auto last = [&] {
        qsa_host::store temp(cfg);
        temp.seed(0, before.data(), before.size());
        return temp.gather(0, {5});
    };
    {
        auto t = last();
        t.copy_to_host(pinned, row_bytes);
    }
    check(std::memcmp(pinned, before.data() + 5*row_bytes, row_bytes) == 0);
    cu(cudaStreamDestroy(stream));
    cu(cudaFreeHost(pinned));
    const auto st = s.statistics();
    check(st.block_hits > 0 && st.block_misses > 0);
    check(uva ? st.uva_bytes > 0 : st.uva_bytes == 0);
    printf("%s round-trip=exact eviction=%llu writeback=%llu hits=%llu misses=%llu\n", uva ? "uva" : "dma",
        (unsigned long long) st.evictions, (unsigned long long) st.writebacks,
        (unsigned long long) st.block_hits, (unsigned long long) st.block_misses);
}


void ownership(bool uva) {
    constexpr uint32_t layers = 1, cells = 70, hot = 2;
    constexpr size_t budget = 1 << 20;
    const qsa_host::config cfg{layers, cells, 4, hot, 24, 1, row_bytes, budget, budget, uva};
    qsa_host::store s(cfg);
    std::vector<unsigned char> history(cells*row_bytes);
    for (size_t i = 0; i < history.size(); ++i) history[i] = (i*29 + 7)%251;
    s.seed(0, history.data(), history.size());
    std::vector<unsigned char> row(row_bytes);
    for (uint32_t cell : {4u, 5u, 6u}) { // one block
        std::fill(row.begin(), row.end(), (int) (200 + cell));
        s.write(0, cell, row.data());
        std::memcpy(history.data() + cell*row_bytes, row.data(), row_bytes);
    }
    const auto wb0 = s.statistics().writebacks;
    cudaStream_t stream;
    cu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    unsigned char * pinned = nullptr;
    cu(cudaMallocHost(&pinned, cfg.tile_rows*row_bytes));
    {
        auto t = s.gather(0, {4, 5, 6});
        cu(cudaMemcpyAsync(pinned, t.data(stream), 3*row_bytes, cudaMemcpyDeviceToHost, stream));
        bool rejected = false;
        try { s.seq_rm(0, 0, cells); } catch (const std::logic_error &) { rejected = true; }
        check(rejected); // a live lease blocks ownership changes
    }
    s.seq_rm(0, 0, cells); // waits for the released tile
    check(s.statistics().writebacks > wb0); // dirty blocks written back first
    const auto ms0 = s.statistics().block_misses;
    {
        auto t = s.gather(0, {4, 5, 6});
        cu(cudaMemcpyAsync(pinned, t.data(stream), 3*row_bytes, cudaMemcpyDeviceToHost, stream));
        cu(cudaStreamSynchronize(stream));
        for (int i = 0; i < 3; ++i) check(std::memcmp(pinned + i*row_bytes, history.data() + (4 + i)*row_bytes, row_bytes) == 0);
    }
    check(s.statistics().block_misses > ms0); // generations invalidated the stale slots
    bool rejected = false;
    try { s.seq_rm(0, 0, cells + 1); } catch (const std::out_of_range &) { rejected = true; }
    check(rejected);
    cu(cudaStreamDestroy(stream));
    cu(cudaFreeHost(pinned));
    printf("%s ownership seq_rm=exact writebacks=%llu\n", uva ? "uva" : "dma",
        (unsigned long long) s.statistics().writebacks);
}


void ownership_copy(bool uva) {
    constexpr uint32_t layers = 1, cells = 70, hot = 2;
    constexpr size_t budget = 1 << 20;
    const qsa_host::config cfg{layers, cells, 4, hot, 24, 1, row_bytes, budget, budget, uva};
    qsa_host::store s(cfg);
    std::vector<unsigned char> history(cells*row_bytes);
    for (size_t i = 0; i < history.size(); ++i) history[i] = (i*13 + 3)%249;
    s.seed(0, history.data(), history.size());
    std::vector<unsigned char> row(row_bytes), actual(row_bytes);
    for (uint32_t cell : {8u, 9u, 10u}) {
        std::fill(row.begin(), row.end(), (int) (100 + cell));
        s.write(0, cell, row.data());
        std::memcpy(history.data() + cell*row_bytes, row.data(), row_bytes);
    }
    const auto wb0 = s.statistics().writebacks;
    s.seq_cp(0, 8, 11, 40);
    check(s.statistics().writebacks > wb0); // source dirty blocks written back first
    for (uint32_t i = 0; i < 3; ++i) {
        s.read(0, 40 + i, actual.data());
        check(std::memcmp(actual.data(), history.data() + (8 + i)*row_bytes, row_bytes) == 0);
    }
    // overlapping copy uses memmove semantics
    s.seq_cp(0, 8, 14, 9);
    for (uint32_t i = 0; i < 6; ++i) {
        s.read(0, 9 + i, actual.data());
        check(std::memcmp(actual.data(), history.data() + (8 + i)*row_bytes, row_bytes) == 0);
    }
    bool rejected = false;
    try { s.seq_add(0, 0, cells, 4); } catch (const std::logic_error &) { rejected = true; }
    check(rejected);
    rejected = false;
    std::vector<unsigned char> state;
    try { s.state_save(state); } catch (const std::logic_error &) { rejected = true; }
    check(rejected);
    rejected = false;
    try { s.state_restore(state); } catch (const std::logic_error &) { rejected = true; }
    check(rejected);
    rejected = false;
    try { s.seq_cp(0, 0, 10, cells - 5); } catch (const std::out_of_range &) { rejected = true; }
    check(rejected);
    printf("%s ownership seq_cp=exact rejects=explicit\n", uva ? "uva" : "dma");
}

void eviction_transfer_accounting() {
    constexpr uint32_t cells = 64;
    constexpr size_t budget = 1 << 20;
    const qsa_host::config cfg{1, cells, 4, 1, 16, 1, row_bytes, budget, budget, false};
    qsa_host::store s(cfg);
    std::vector<unsigned char> history(cells*row_bytes);
    std::vector<unsigned char> gathered(16*row_bytes);
    for (size_t i = 0; i < history.size(); ++i) history[i] = (i*31 + 5)%251;
    s.seed(0, history.data(), history.size());
    {
        auto t = s.gather(0, {0});
        t.copy_to_host(gathered.data(), row_bytes);
    }
    {
        auto t = s.gather(0, {4});
        t.copy_to_host(gathered.data(), row_bytes);
    }
    check(s.statistics().clean_evictions == 1);
    check(s.statistics().dirty_evictions == 0);
    check(s.statistics().d2h_writeback_bytes == 0);

    std::vector<unsigned char> row(row_bytes, 231), actual(row_bytes);
    s.write(0, 8, row.data());
    std::memcpy(history.data() + 8*row_bytes, row.data(), row_bytes);
    {
        auto t = s.gather(0, {12});
        t.copy_to_host(gathered.data(), row_bytes);
    }
    check(s.statistics().dirty_evictions == 1);
    check(s.statistics().d2h_writeback_bytes == row_bytes);
    s.read(0, 8, actual.data());
    check(std::memcmp(actual.data(), row.data(), row_bytes) == 0);
    printf("eviction clean-writeback=0 dirty-writeback=%zu row-bytes=%zu\n",
            (size_t) s.statistics().d2h_writeback_bytes, row_bytes);
}

void selector_union() {
    constexpr uint32_t cells = 64;
    constexpr size_t budget = 1 << 20;
    const qsa_host::config cfg{1, cells, 4, 1, cells, 1, row_bytes, budget, budget, false};
    qsa_host::store s(cfg);
    const int32_t input[] = {31, 3, 31, -1, 0, 33, 32, 3, 63, -1};
    int32_t * device_ids = nullptr;
    cu(cudaMalloc(&device_ids, sizeof(input)));
    cu(cudaMemcpy(device_ids, input, sizeof(input), cudaMemcpyHostToDevice));
    std::vector<uint32_t> selected;
    s.select_union_cuda(device_ids, std::size(input), cells, nullptr, selected);
    check((selected == std::vector<uint32_t>{0, 3, 31, 32, 33, 63}));
    check(s.statistics().d2h_selector_bytes == sizeof(input));
    constexpr uint32_t mask_cells = 40;
    constexpr uint32_t mask_cap = mask_cells + 256;
    uint16_t * device_mask = nullptr;
    cu(cudaMalloc(&device_mask, mask_cap*sizeof(uint16_t)));
    s.build_mask_cuda(device_ids, std::size(input), 1, mask_cells, mask_cap, device_mask, nullptr);
    std::vector<uint16_t> mask(mask_cap);
    cu(cudaMemcpy(mask.data(), device_mask, mask_cap*sizeof(uint16_t), cudaMemcpyDeviceToHost));
    for (uint32_t cell = 0; cell < mask_cap; ++cell) {
        check(mask[cell] == (cell == 0 || cell == 3 || cell == 31 || cell == 32 || cell == 33 ? 0x0000 : 0xfc00));
    }
    cu(cudaFree(device_mask));

    const int32_t invalid[] = {65, -1};
    cu(cudaMemcpy(device_ids, invalid, sizeof(invalid), cudaMemcpyHostToDevice));
    bool rejected = false;
    try { s.select_union_cuda(device_ids, std::size(invalid), cells, nullptr, selected); }
    catch (const std::out_of_range &) { rejected = true; }
    check(rejected);
    cu(cudaFree(device_ids));
    printf("selector exact GPU union cells=%zu D2H=%llu bytes\n", selected.size(),
            (unsigned long long) s.statistics().d2h_selector_bytes);
}

void selector_padded_stride() {
    constexpr uint32_t cells = 64;
    constexpr uint32_t stride = 2304;
    constexpr uint32_t width = 16;
    constexpr uint32_t cap = 32;
    constexpr size_t budget = 1 << 20;
    std::vector<int32_t> input(size_t(stride)*width, -1);
    for (uint32_t q = 0; q < width; ++q) {
        input[size_t(q)*stride] = q;
        input[size_t(q)*stride + 1] = q + 1;
    }
    const qsa_host::config cfg{1, cells, 4, 2, cap, 1, row_bytes, budget, budget, false,
            0, stride*width};
    qsa_host::store s(cfg);
    int32_t * device_ids = nullptr;
    uint16_t * device_mask = nullptr;
    cu(cudaMalloc(&device_ids, input.size()*sizeof(int32_t)));
    cu(cudaMemcpy(device_ids, input.data(), input.size()*sizeof(int32_t), cudaMemcpyHostToDevice));
    cu(cudaMalloc(&device_mask, size_t(cap)*width*sizeof(uint16_t)));
    std::vector<uint32_t> selected;
    s.select_union_cuda(device_ids, input.size(), cells, nullptr, selected);
    check(selected.size() == width + 1);
    s.build_compact_mask_cuda(device_ids, stride, width, cells, cap, device_mask, nullptr);
    std::vector<uint16_t> mask(size_t(cap)*width);
    cu(cudaMemcpy(mask.data(), device_mask, mask.size()*sizeof(uint16_t), cudaMemcpyDeviceToHost));
    for (uint32_t q = 0; q < width; ++q) {
        for (uint32_t c = 0; c < cap; ++c) {
            check(mask[size_t(q)*cap + c] == (c == q || c == q + 1 ? 0x0000 : 0xfc00));
        }
    }
    // kv select + compact mask share one selector transfer via the cache.
    check(s.statistics().d2h_selector_bytes == input.size()*sizeof(int32_t));
    // GPU bitmap mask must reproduce the identical mask with no transfer.
    cu(cudaMemset(device_mask, 0xff, size_t(cap)*width*sizeof(uint16_t)));
    s.build_compact_mask_bitmap_cuda(device_ids, stride, width, cells, cap, device_mask, nullptr);
    cu(cudaDeviceSynchronize());
    cu(cudaMemcpy(mask.data(), device_mask, mask.size()*sizeof(uint16_t), cudaMemcpyDeviceToHost));
    for (uint32_t q = 0; q < width; ++q) {
        for (uint32_t c = 0; c < cap; ++c) {
            check(mask[size_t(q)*cap + c] == (c == q || c == q + 1 ? 0x0000 : 0xfc00));
        }
    }
    check(s.statistics().d2h_selector_bytes == input.size()*sizeof(int32_t));
    cu(cudaFree(device_mask));
    cu(cudaFree(device_ids));
    printf("selector padded stride exact width=%u stride=%u ids=%zu\n", width, stride, input.size());
}

void q4_dense_layout() {
    constexpr uint32_t cells = 32;
    constexpr size_t budget = 1 << 20;
    const qsa_host::config cfg{1, cells, 4, 2, cells, 1, row_bytes, budget, budget, false};
    qsa_host::store s(cfg);
    std::vector<unsigned char> history(cells*row_bytes);
    for (size_t i = 0; i < history.size(); ++i) history[i] = (i*19 + 3)%251;
    s.seed(0, history.data(), history.size());
    const std::vector<uint32_t> selected{1, 8, 17};
    constexpr uint32_t cap = cells + 256;
    unsigned char * device = nullptr;
    cu(cudaMalloc(&device, cap*row_bytes));
    {
        auto t = s.gather(0, selected);
        t.copy_q4(device, selected.data(), selected.size(), 24, cap, nullptr);
    }
    std::vector<unsigned char> actual(cap*row_bytes), expected(cap*row_bytes, 0);
    cu(cudaMemcpy(actual.data(), device, actual.size(), cudaMemcpyDeviceToHost));
    for (const auto cell : selected) {
        std::memcpy(expected.data() + size_t(cell)*288, history.data() + size_t(cell)*row_bytes, 288);
        std::memcpy(expected.data() + size_t(cap)*288 + size_t(cell)*288,
                history.data() + size_t(cell)*row_bytes + 288, 288);
    }
    check(actual == expected);
    cu(cudaFree(device));
    printf("Q4 attention columns exact rows=%zu cells=%u padded-cap=%u\n", selected.size(), cells, cap);
}

void q4_compact_layout() {
    constexpr uint32_t cells = 64;
    constexpr size_t budget = 1 << 20;
    const qsa_host::config cfg{1, cells, 4, 2, 32, 1, row_bytes, budget, budget, false};
    qsa_host::store s(cfg);
    std::vector<unsigned char> history(cells*row_bytes);
    for (size_t i = 0; i < history.size(); ++i) history[i] = (i*23 + 9)%251;
    s.seed(0, history.data(), history.size());
    const int32_t ids[] = {31, 3, 31, -1, 0, 33, 32, 3, 63, -1};
    int32_t * device_ids = nullptr;
    cu(cudaMalloc(&device_ids, sizeof(ids)));
    cu(cudaMemcpy(device_ids, ids, sizeof(ids), cudaMemcpyHostToDevice));
    std::vector<uint32_t> selected;
    s.select_union_cuda(device_ids, std::size(ids), cells, nullptr, selected);
    constexpr uint32_t cap = 8;
    unsigned char * device_kv = nullptr;
    cu(cudaMalloc(&device_kv, cap*row_bytes));
    {
        auto t = s.gather(0, selected);
        t.copy_q4_compact(device_kv, selected.size(), cap, nullptr);
    }
    std::vector<unsigned char> actual(cap*row_bytes), expected(cap*row_bytes, 0);
    cu(cudaMemcpy(actual.data(), device_kv, actual.size(), cudaMemcpyDeviceToHost));
    for (size_t row = 0; row < selected.size(); ++row) {
        std::memcpy(expected.data() + row*288, history.data() + size_t(selected[row])*row_bytes, 288);
        std::memcpy(expected.data() + cap*288 + row*288,
                history.data() + size_t(selected[row])*row_bytes + 288, 288);
    }
    check(actual == expected);

    constexpr uint32_t width = 2;
    constexpr uint32_t stride = 5;
    uint16_t * device_mask = nullptr;
    cu(cudaMalloc(&device_mask, cap*width*sizeof(uint16_t)));
    s.build_compact_mask_cuda(device_ids, stride, width, cells, cap, device_mask, nullptr);
    std::vector<uint16_t> mask(cap*width);
    cu(cudaMemcpy(mask.data(), device_mask, mask.size()*sizeof(uint16_t), cudaMemcpyDeviceToHost));
    const uint16_t expected_mask[] = {0, 0, 0, 0xfc00, 0xfc00, 0xfc00, 0xfc00, 0xfc00,
                                      0xfc00, 0, 0xfc00, 0, 0, 0, 0xfc00, 0xfc00};
    check(std::equal(mask.begin(), mask.end(), std::begin(expected_mask)));
    cu(cudaFree(device_mask));
    cu(cudaFree(device_kv));
    cu(cudaFree(device_ids));
    printf("Q4 compact layout and selector mask exact rows=%zu cap=%u\n", selected.size(), cap);
}

void nvme_round_trip_and_lease() {
    constexpr uint32_t cells = 256;
    constexpr uint32_t block_rows = 4;
    constexpr size_t budget = 32*1024;
    constexpr size_t disk_budget = 58*4096;
    const qsa_host::config cfg{1, cells, block_rows, 2, 32, 1, row_bytes,
            budget, 1024*1024, false, 8, 64, "build", disk_budget};
    qsa_host::store s(cfg);
    check(s.statistics().ram_history_bytes == 6*4096);
    std::vector<unsigned char> history(cells*row_bytes), actual(row_bytes), changed(row_bytes, 239);
    for (size_t i = 0; i < history.size(); ++i) history[i] = (i*37 + 17)%253;
    s.seed(0, history.data(), history.size());
    check(s.statistics().nvme_write_bytes > 0);
    check(s.statistics().nvme_resident_bytes <= disk_budget);
    cudaStream_t stream;
    cu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    unsigned char * pinned = nullptr;
    cu(cudaMallocHost(&pinned, 3*row_bytes));
    {
        auto tile = s.gather(0, {0, 4, 8});
        cu(cudaMemcpyAsync(pinned, tile.data(stream), 3*row_bytes, cudaMemcpyDeviceToHost, stream));
    }
    s.write(0, 12, changed.data());
    std::memcpy(history.data() + 12*row_bytes, changed.data(), row_bytes);
    cu(cudaStreamSynchronize(stream));
    for (uint32_t i = 0; i < 3; ++i) {
        check(std::memcmp(pinned + size_t(i)*row_bytes, history.data() + size_t(i*4)*row_bytes, row_bytes) == 0);
    }
    for (uint32_t cell = 0; cell < cells; ++cell) {
        s.read(0, cell, actual.data());
        check(std::memcmp(actual.data(), history.data() + size_t(cell)*row_bytes, row_bytes) == 0);
    }
    s.seq_rm(0, 12, 13);
    s.write(0, 12, changed.data());
    std::memcpy(history.data() + 12*row_bytes, changed.data(), row_bytes);
    s.seq_cp(0, 20, 24, 32);
    std::memmove(history.data() + 32*row_bytes, history.data() + 20*row_bytes, 4*row_bytes);
    s.seq_cp(0, 40, 46, 41);
    std::memmove(history.data() + 41*row_bytes, history.data() + 40*row_bytes, 6*row_bytes);
    for (uint32_t cell = 0; cell < cells; ++cell) {
        s.read(0, cell, actual.data());
        check(std::memcmp(actual.data(), history.data() + size_t(cell)*row_bytes, row_bytes) == 0);
    }
    check(s.statistics().nvme_read_ops > 0);
    check(s.statistics().nvme_write_ops > 0);
    check(s.statistics().nvme_resident_bytes <= disk_budget);
    check(s.statistics().cell_reuses > 0);
    cu(cudaFreeHost(pinned));
    cu(cudaStreamDestroy(stream));
    const auto st = s.statistics();
    printf("NVMe O_DIRECT round-trip exact RAM=%zu KiB disk-resident=%zu KiB reads=%llu/%llu bytes writes=%llu/%llu bytes\n",
            st.ram_history_bytes/1024, st.nvme_resident_bytes/1024,
            (unsigned long long) st.nvme_read_ops, (unsigned long long) st.nvme_read_bytes,
            (unsigned long long) st.nvme_write_ops, (unsigned long long) st.nvme_write_bytes);
}

void bounded_write_workspace() {
    constexpr uint32_t cells = 64;
    constexpr uint32_t write_rows = 4;
    constexpr size_t budget = 1 << 20;
    const qsa_host::config cfg{1, cells, 4, 1, cells, 1, row_bytes, budget, budget, false, write_rows};
    qsa_host::store s(cfg);
    const size_t expected = 2*size_t(cells)*row_bytes + size_t(cells)*sizeof(void *) + size_t(write_rows)*row_bytes;
    check(s.statistics().gpu_work_bytes == expected);
    const uint32_t write_cells[] = {0, 1, 2, 3};
    std::vector<unsigned char> rows(write_rows*row_bytes), actual(row_bytes);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = (i*17 + 11)%251;
    s.write_rows(0, write_cells, rows.data(), write_rows);
    for (uint32_t row = 0; row < write_rows; ++row) {
        s.read(0, row, actual.data());
        check(std::memcmp(actual.data(), rows.data() + size_t(row)*row_bytes, row_bytes) == 0);
    }
    const uint32_t too_many[] = {0, 1, 2, 3, 4};
    bool rejected = false;
    try { s.write_rows(0, too_many, rows.data(), std::size(too_many)); }
    catch (const std::invalid_argument &) { rejected = true; }
    check(rejected);
    printf("write workspace exact bytes=%zu rows=%u\n", expected, write_rows);
}

} // namespace

void resident_round_trip() {
    constexpr uint32_t layers = 1, cells = 256, hot = 4;
    constexpr size_t budget = 1 << 22;
    qsa_host::config cfg{layers, cells, 4, hot, 24, 1, row_bytes, budget, budget, false};
    cfg.gpu_resident = true;
    qsa_host::store s(cfg);
    std::vector<unsigned char> history(cells*row_bytes, 0);
    check(!s.statistics().history_live); // lazy: no host backing yet
    check(s.ensure_layer_buffers());
    check(s.statistics().gpu_resident_bytes == size_t(cells)*row_bytes);
    std::vector<unsigned char> row(row_bytes);
    auto append_rows = [&](uint32_t first, uint32_t n, uint8_t base_k, uint8_t base_v) {
        std::vector<unsigned char> kk(size_t(n)*288, 0), vv(size_t(n)*288, 0);
        for (uint32_t r = 0; r < n; ++r) {
            std::fill(kk.begin() + r*288, kk.begin() + (r + 1)*288, (unsigned char) (base_k + r));
            std::fill(vv.begin() + r*288, vv.begin() + (r + 1)*288, (unsigned char) (base_v + r));
        }
        unsigned char *dkk = nullptr, *dvv = nullptr;
        int64_t *dcells = nullptr;
        cu(cudaMalloc(&dkk, kk.size())); cu(cudaMalloc(&dvv, vv.size())); cu(cudaMalloc(&dcells, n*sizeof(int64_t)));
        cu(cudaMemcpy(dkk, kk.data(), kk.size(), cudaMemcpyHostToDevice));
        cu(cudaMemcpy(dvv, vv.data(), vv.size(), cudaMemcpyHostToDevice));
        std::vector<int64_t> hc(n);
        for (uint32_t r = 0; r < n; ++r) hc[r] = first + r;
        cu(cudaMemcpy(dcells, hc.data(), n*sizeof(int64_t), cudaMemcpyHostToDevice));
        s.append_layer_rows(dkk, dvv, dcells, n, nullptr);
        s.writeback_layer_rows(0, hc.data(), n, nullptr);
        cu(cudaFree(dkk)); cu(cudaFree(dvv)); cu(cudaFree(dcells));
        for (uint32_t r = 0; r < n; ++r) {
            std::memcpy(history.data() + (first + r)*row_bytes, kk.data() + size_t(r)*288, 288);
            std::memcpy(history.data() + (first + r)*row_bytes + 288, vv.data() + size_t(r)*288, 288);
        }
    };
    // Session 1: GPU-authoritative from cell 0 (no host backing, no prefix
    // DMA), append on GPU, read triggers the handoff flush.
    s.load_layer(0, 0, nullptr);
    append_rows(0, 8, 0xA0, 0xB0);
    check(!s.statistics().history_live);
    s.read(0, 2, row.data());
    check(s.statistics().history_live); // allocated at handoff
    check(s.statistics().gpu_resident_bytes == 0); // released after transfer
    check(std::memcmp(row.data(), history.data() + 2*row_bytes, row_bytes) == 0);
    s.read(0, 10, row.data());
    check(std::memcmp(row.data(), history.data() + 10*row_bytes, row_bytes) == 0);
    // Session 2: buffers reallocated on demand; prefix DMA from host,
    // append, explicit flush releases again.
    check(s.ensure_layer_buffers());
    s.load_layer(0, 8, nullptr);
    append_rows(8, 8, 0xC0, 0xD0);
    s.flush_resident();
    check(s.statistics().gpu_resident_bytes == 0);
    s.read(0, 11, row.data());
    check(std::memcmp(row.data(), history.data() + 11*row_bytes, row_bytes) == 0);
    check(s.statistics().d2h_writeback_bytes >= 16*row_bytes);
    printf("resident round-trip=exact writeback-bytes=%llu\n",
           (unsigned long long) s.statistics().d2h_writeback_bytes);
}

void lazy_history_and_invalidation() {
    constexpr uint32_t layers = 2, cells = 65536, block_rows = 4, hot = 2;
    const size_t hist_bytes = size_t(layers)*cells*row_bytes; // 72 MiB
    const size_t budget = 128ull << 20;
    const qsa_host::config cfg{layers, cells, block_rows, hot, 24, 1, row_bytes, budget, budget, false};
    qsa_host::store s(cfg);
    check(!s.statistics().history_live);

    std::vector<unsigned char> row0(row_bytes, 0x3A);
    std::vector<unsigned char> row1(row_bytes, 0x5C);
    std::vector<unsigned char> zero(row_bytes, 0);
    std::vector<unsigned char> actual(row_bytes, 0xff);

#ifndef _WIN32
    auto rss_bytes = []() -> size_t {
        std::ifstream f("/proc/self/statm");
        size_t total = 0, rss = 0;
        if (f >> total >> rss) return rss*size_t(sysconf(_SC_PAGESIZE));
        return 0;
    };
    const size_t rss_before = rss_bytes();
#endif

    // Force host allocation by reading untouched cell 0 (zero-init preserved without committing all 72 MiB).
    s.read(0, 0, actual.data());
    check(s.statistics().history_live);
    check(std::memcmp(actual.data(), zero.data(), row_bytes) == 0);

    // Dirty writes + eviction across partial block 0: cells 1 and 2 written, cell 1 invalidated via seq_rm.
    s.write(0, 1, row0.data());
    s.write(0, 2, row1.data());
    s.flush();
    s.seq_rm(0, 1, 2);

    // Cell reuse overwrites cell 1 cleanly while neighbor cell 2 keeps its exact bytes and untouched cell 3 stays zeroed.
    std::vector<unsigned char> reused(row_bytes, 0x7E);
    s.write(0, 1, reused.data());
    check(s.statistics().cell_reuses >= 1);
    s.flush();
    s.read(0, 1, actual.data());
    check(std::memcmp(actual.data(), reused.data(), row_bytes) == 0);
    s.read(0, 2, actual.data());
    check(std::memcmp(actual.data(), row1.data(), row_bytes) == 0);
    s.read(0, 3, actual.data());
    check(std::memcmp(actual.data(), zero.data(), row_bytes) == 0);

    // Wide seq_rm spanning untouched tail must not fault untouched lazy pages.
    s.seq_rm(0, 100, cells);
#ifndef _WIN32
    const char * lazy_env = std::getenv("BEL_QSA_LAZY_HISTORY");
    const bool use_lazy = !lazy_env || std::strcmp(lazy_env, "0") != 0;
    const size_t rss_after = rss_bytes();
    if (use_lazy) {
        check(rss_after <= rss_before + (16ull << 20));
    }
    printf("lazy_history(%d) rss_delta=%.2f MiB (history=%.2f MiB)\n",
           use_lazy ? 1 : 0,
           double(rss_after > rss_before ? rss_after - rss_before : 0)/1048576.0,
           double(hist_bytes)/1048576.0);
#endif
}

int main() {
    round_trip(false);
    round_trip(true);
    ownership(false);
    ownership(true);
    ownership_copy(false);
    ownership_copy(true);
    eviction_transfer_accounting();
    selector_union();
    selector_padded_stride();
    q4_dense_layout();
    q4_compact_layout();
    nvme_round_trip_and_lease();
    bounded_write_workspace();
    resident_round_trip();
    lazy_history_and_invalidation();
}
