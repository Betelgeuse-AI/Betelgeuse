#include "qsa-host-store.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace {

constexpr size_t row_bytes = 576;

void check(bool ok) {
    if (!ok) throw std::runtime_error("QSA host test failed");
}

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
        cu(cudaMemcpyAsync(pinned, t.data(stream), row_bytes, cudaMemcpyDeviceToHost, stream));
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

} // namespace

int main() {
    round_trip(false);
    round_trip(true);
}
