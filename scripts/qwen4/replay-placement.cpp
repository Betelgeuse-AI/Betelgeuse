#include "llama-moe-cache-lru.h"

#include <array>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

// Offline replay for four groups of ten UD-IQ4_XS layers. Preserve prefill eviction order.
template<typename T>
static T read_value(std::istream & input) {
    T value;
    if (!input.read(reinterpret_cast<char *>(&value), sizeof(value))) {
        throw std::runtime_error("incomplete trace or layout");
    }
    return value;
}

static void require(bool ok) {
    if (!ok) {
        throw std::runtime_error("invalid layout, trace geometry or decode suffix");
    }
}

struct row {
    int32_t layer;
    std::vector<int32_t> ids;
};

using order = std::array<std::array<uint8_t, 256>, 40>;

static std::vector<row> read_trace(std::istream & input) {
    require(read_value<uint32_t>(input) == 0x3154434d); // MCT1, little endian
    require(read_value<uint32_t>(input) >= 40);
    require(read_value<uint32_t>(input) == 8);
    require(read_value<uint32_t>(input) == 4);
    for (int i = 0; i < 4; ++i) {
        read_value<uint32_t>(input);
        require(read_value<uint32_t>(input) == 256);
        require(read_value<uint32_t>(input) == 10);
        for (int j = 0; j < 10; ++j) {
            require(read_value<int32_t>(input) == i*10 + j);
        }
        input.ignore(40); // split weights, host sizes and alignment
        require(read_value<uint32_t>(input) == 3);
        for (uint64_t bytes : {557056, 557056, 589824}) {
            require(read_value<uint64_t>(input) == bytes);
        }
    }
    std::vector<row> rows;
    while (input.peek() != EOF) {
        const int il = read_value<int32_t>(input);
        require(il >= 0 && il < 40 && read_value<int32_t>(input) == 8);
        const int count = read_value<int32_t>(input);
        require(count > 0 && count <= 8*65536 && count % 8 == 0);
        rows.push_back({il, std::vector<int32_t>(count)});
        for (int32_t & id : rows.back().ids) {
            id = read_value<int32_t>(input);
            require(id >= 0 && id < 256);
        }
    }
    return rows;
}

static void replay(const order & fit, const std::vector<row> & rows, int slots, size_t steps, int full, int hot) {
    const int fixed = full*256 + (10 - full)*hot;
    if (slots - fixed < 256 - hot) {
        return;
    }
    int32_t maps[40][256];
    moe_cache_lru groups[4];
    for (int i = 0; i < 4; ++i) {
        auto & lru = groups[i];
        lru.init(40, 256, slots);
        int s = 0;
        for (int il = i*10; il < (i + 1)*10; ++il) {
            lru.slot_map[il] = maps[il];
            std::fill_n(maps[il], 256, slots);
            for (int k = 0; k < (il%10 < full ? 256 : hot); ++k) {
                const int id = fit[il][k];
                require(maps[il][id] == slots);
                maps[il][id] = s;
                lru.key_of[s++] = lru.make_key(il, id);
            }
        }
        lru.set_fixed(fixed);
    }

    size_t hits, fills = 0, layers_with_misses = 0;
    std::vector<moe_cache_lru::fill> misses, cpu;
    const size_t start = rows.size() - steps*40;
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto & r = rows[i];
        require(groups[r.layer/10].plan(r.layer, r.ids.data(), r.ids.size(), r.ids.size()/8, 8, 0,
                [](size_t) { return size_t(0); }, misses, cpu, hits));
        if (i >= start) {
            require(r.ids.size() == 8 && r.layer == int((i - start)%40));
            fills += misses.size();
            layers_with_misses += !misses.empty();
        }
    }
    printf("%d,%d,%d,%zu,%.4f,%.4f\n", full, hot, slots - fixed, fills, fills*1.625/steps, double(layers_with_misses)/steps);
}

int main(int argc, char ** argv) try {
    if (argc != 5) {
        fprintf(stderr, "usage: %s FIT MCT1 SLOTS_PER_GROUP LAST_DECODE_STEPS\n", argv[0]);
        return 1;
    }
    std::ifstream layout(argv[1], std::ios::binary), trace(argv[2], std::ios::binary);
    const auto fit = read_value<order>(layout);
    const auto rows = read_trace(trace);
    const int slots = std::stoi(argv[3]);
    const size_t steps = std::stoul(argv[4]);
    require(slots >= 256 && slots <= 2560 && steps > 0 && steps <= rows.size()/40);
    puts("full_per_group,hot_per_partial,dynamic_slots,fills,mib_per_step,miss_layers_per_step");
    for (int full = 0; full <= 4; ++full) {
        for (int hot : {0, 25, 40, 55, 65, 75, 85, 90, 95, 100, 105, 110, 115, 120}) {
            replay(fit, rows, slots, steps, full, hot);
        }
    }
    return 0;
} catch (const std::exception & e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
