#include "llama-moe-cache-lru.h"

#include <cassert>
#include <cstdio>
#include <numeric>
#include <vector>

static void init_fixed_group(moe_cache_lru & lru, std::vector<std::vector<int32_t>> & slot_maps,
        int32_t n_layer, int32_t n_expert, int32_t hot_per_layer, int32_t dyn_slots) {
    const int32_t fixed = n_layer * hot_per_layer;
    const int32_t n_slots = fixed + dyn_slots;
    lru.init(n_layer, n_expert, n_slots);
    slot_maps.resize(n_layer);
    int32_t s = 0;
    for (int32_t il = 0; il < n_layer; ++il) {
        slot_maps[il].assign(n_expert, lru.empty);
        lru.slot_map[il] = slot_maps[il].data();
        for (int32_t e = 0; e < hot_per_layer; ++e) {
            slot_maps[il][e] = s;
            lru.key_of[s++] = lru.make_key(il, e);
        }
    }
    lru.set_fixed(fixed);
}

int main() {
    constexpr int32_t n_layer = 10;
    constexpr int32_t n_expert = 256;
    constexpr int32_t hot = 100;
    constexpr int32_t cold = n_expert - hot; // 156

    {
        moe_cache_lru lru;
        std::vector<std::vector<int32_t>> slot_maps;
        init_fixed_group(lru, slot_maps, n_layer, n_expert, hot, cold);

        std::vector<moe_cache_lru::fill> fills, cpu;
        auto no_cpu = [](size_t) { return size_t(0); };
        size_t n_hit = 0;

        // Adversarial batch hitting all 256 experts (100 permanent + 156 cold) on layers 0 then 1.
        std::vector<int32_t> all_256(256);
        std::iota(all_256.begin(), all_256.end(), 0);
        for (int rep = 0; rep < 3; ++rep) {
            for (int32_t il = 0; il < n_layer; ++il) {
                const bool ok = lru.plan(il, all_256.data(), all_256.size(), 32, 8, 0, no_cpu, fills, cpu, n_hit);
                assert(ok);
                assert(cpu.empty());
                for (int32_t e = 0; e < n_expert; ++e) {
                    assert(slot_maps[il][e] < lru.n_slots);
                    if (e < hot) {
                        assert(slot_maps[il][e] < lru.fixed);
                    } else {
                        assert(slot_maps[il][e] >= lru.fixed);
                    }
                }
            }
        }
        assert(lru.n_filled == lru.n_slots);

        // Layer 0 now holds 156 cold experts cleanly in dynamic slots; layer 2 cold experts evict cleanly.
        std::vector<int32_t> cold_156(cold);
        std::iota(cold_156.begin(), cold_156.end(), hot);
        assert(lru.plan(2, cold_156.data(), cold_156.size(), 20, 8, 0, no_cpu, fills, cpu, n_hit));

        // Partial dynamic hits (100 cold already cached) + 56 new cold misses must fit in D = 156.
        std::vector<int32_t> mixed_ok;
        for (int32_t e = hot; e < hot + 100; ++e) mixed_ok.push_back(e);
        assert(lru.plan(3, mixed_ok.data(), mixed_ok.size(), 13, 8, 0, no_cpu, fills, cpu, n_hit));
        assert(lru.plan(3, cold_156.data(), cold_156.size(), 20, 8, 0, no_cpu, fills, cpu, n_hit));
    }

    {
        // Under-provisioned dynamic capacity (155 dynamic slots for 156 cold experts): must return false instead of aborting.
        moe_cache_lru lru;
        std::vector<std::vector<int32_t>> slot_maps;
        init_fixed_group(lru, slot_maps, n_layer, n_expert, hot, cold - 1);

        std::vector<moe_cache_lru::fill> fills, cpu;
        auto no_cpu = [](size_t) { return size_t(0); };
        size_t n_hit = 0;

        std::vector<int32_t> cold_156(cold);
        std::iota(cold_156.begin(), cold_156.end(), hot);
        const bool ok_cold = lru.plan(0, cold_156.data(), cold_156.size(), 20, 8, 0, no_cpu, fills, cpu, n_hit);
        assert(!ok_cold);

        // 100 dynamic hits on layer 0 + 56 misses = 156 > 155 must also return false cleanly.
        std::vector<int32_t> prefix_100(100);
        std::iota(prefix_100.begin(), prefix_100.end(), hot);
        assert(lru.plan(0, prefix_100.data(), prefix_100.size(), 13, 8, 0, no_cpu, fills, cpu, n_hit));
        assert(!lru.plan(0, cold_156.data(), cold_156.size(), 20, 8, 0, no_cpu, fills, cpu, n_hit));
    }

    {
        // All-permanent layout (dyn_slots = 0).
        moe_cache_lru lru;
        std::vector<std::vector<int32_t>> slot_maps;
        init_fixed_group(lru, slot_maps, n_layer, n_expert, n_expert, 0);
        std::vector<moe_cache_lru::fill> fills, cpu;
        auto no_cpu = [](size_t) { return size_t(0); };
        size_t n_hit = 0;
        std::vector<int32_t> all_256(n_expert);
        std::iota(all_256.begin(), all_256.end(), 0);
        assert(lru.plan(0, all_256.data(), all_256.size(), 32, 8, 0, no_cpu, fills, cpu, n_hit));
        assert(fills.empty());
        assert(n_hit == n_expert);
    }

    {
        // Split-bank dynamic resizing: permanent slots [0, fixed) stay invariant while dynamic suffix shrinks/grows.
        moe_cache_lru lru;
        std::vector<std::vector<int32_t>> slot_maps;
        init_fixed_group(lru, slot_maps, n_layer, n_expert, hot, 260);
        std::vector<moe_cache_lru::fill> fills, cpu;
        auto no_cpu = [](size_t) { return size_t(0); };
        size_t n_hit = 0;
        std::vector<int32_t> prefill_toks(hot + 156);
        std::iota(prefill_toks.begin(), prefill_toks.end(), 0);
        assert(lru.plan(0, prefill_toks.data(), prefill_toks.size(), 32, 8, 0, no_cpu, fills, cpu, n_hit));
        assert(lru.n_filled > lru.fixed);

        std::vector<int32_t> perm_snapshot(n_layer * hot);
        for (int32_t il = 0; il < n_layer; ++il) {
            for (int32_t e = 0; e < hot; ++e) {
                perm_snapshot[il * hot + e] = slot_maps[il][e];
            }
        }

        // Shrink dynamic segment to decode-only floor (8 slots): permanent slots intact, cold entries reset to empty,
        // single-token decode succeeds, unrestricted prefill rejects cleanly before restore.
        lru.resize_dynamic(lru.fixed + 8);
        assert(lru.n_slots == lru.fixed + 8);
        assert(lru.n_filled == lru.fixed);
        for (int32_t il = 0; il < n_layer; ++il) {
            for (int32_t e = 0; e < hot; ++e) {
                assert(slot_maps[il][e] == perm_snapshot[il * hot + e]);
            }
            for (int32_t e = hot; e < n_expert; ++e) {
                assert(slot_maps[il][e] == lru.empty);
            }
        }
        std::vector<int32_t> decode_cold = { 100, 101, 102, 103, 104, 105, 106, 107 };
        assert(lru.plan(0, decode_cold.data(), decode_cold.size(), 1, 8, 0, no_cpu, fills, cpu, n_hit));
        std::vector<int32_t> cold_16(16);
        std::iota(cold_16.begin(), cold_16.end(), 100);
        assert(!lru.plan(0, cold_16.data(), cold_16.size(), 2, 8, 0, no_cpu, fills, cpu, n_hit));

        // Grow dynamic segment to 64 slots: 8-token batch with 64 cold experts fits, 65 fails cleanly.
        lru.resize_dynamic(lru.fixed + 64);
        assert(lru.n_slots == lru.fixed + 64);
        std::vector<int32_t> cold_64(64);
        std::iota(cold_64.begin(), cold_64.end(), 100);
        assert(lru.plan(0, cold_64.data(), cold_64.size(), 8, 8, 0, no_cpu, fills, cpu, n_hit));
        std::vector<int32_t> cold_65(65);
        std::iota(cold_65.begin(), cold_65.end(), 100);
        assert(!lru.plan(0, cold_65.data(), cold_65.size(), 9, 8, 0, no_cpu, fills, cpu, n_hit));

        // Grow dynamic segment back to 156: permanent slots still untouched, full prefill works again.
        lru.resize_dynamic(lru.fixed + cold);
        assert(lru.n_slots == lru.fixed + cold);
        assert(lru.plan(0, prefill_toks.data(), prefill_toks.size(), 32, 8, 0, no_cpu, fills, cpu, n_hit));
        for (int32_t il = 0; il < n_layer; ++il) {
            for (int32_t e = 0; e < hot; ++e) {
                assert(slot_maps[il][e] == perm_snapshot[il * hot + e]);
            }
        }
    }

    std::printf("test-moe-cache-floor: all invariants passed\n");
    return 0;
}
