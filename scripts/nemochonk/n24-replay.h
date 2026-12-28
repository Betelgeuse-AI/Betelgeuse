#pragma once

// CPU replay of the native N24 GPU planner, host directory and temporary loans.
#include "llama-nemo-reuse.h"
#include "llama-nemochonk-trace.h"

static constexpr int n_keys = 40 * BEL_NEMO_N_EXPERT;
static constexpr int gpu_slots = 1685;

struct n24_cache {
    moe_cache_lru lru;
    llama_nemo_reuse reuse;
    std::vector<int32_t> slots, directory, keys, free_slots;
    std::vector<bool> seen;
    std::vector<int> seq;
    int reads = 0;
    int uploads = 0;
    int saves = 0;

    n24_cache(const char * fit, int host) : slots(n_keys, gpu_slots), directory(n_keys, -1), keys(host, -1), seen(n_keys) {
        lru.init(40, BEL_NEMO_N_EXPERT, gpu_slots);
        for (int i = 0; i < 40; ++i) {
            lru.slot_map[i] = slots.data() + i * BEL_NEMO_N_EXPERT;
        }
        for (int i = host - 1; i >= 0; --i) {
            free_slots.push_back(i);
        }
        reuse.load(fit, lru);
        reuse.thresh = 95;
        lru.victim_ctx = &reuse;
        lru.victim_score = [](const void * ctx, const moe_cache_lru & cache, int32_t key) {
            return static_cast<const llama_nemo_reuse *>(ctx)->eviction_score(cache, key);
        };
    }

    virtual ~n24_cache() = default;

    virtual void reserve(int layer, int key) {
        int dst = -1;
        if (!free_slots.empty()) {
            dst = free_slots.back();
            free_slots.pop_back();
        } else {
            double best = -1;
            for (int i = 0; i < int(keys.size()); ++i) {
                if (lru.is_selected(layer, keys[i])) {
                    continue;
                }
                const double score = reuse.host_eviction_score(lru, keys[i]);
                if (score > best) {
                    best = score;
                    dst = i;
                }
            }
            if (dst < 0) {
                throw std::runtime_error("No host victim");
            }
            directory[keys[dst]] = -1;
        }
        keys[dst] = key;
        directory[key] = dst;
    }

    std::vector<moe_cache_lru::fill> fills, cpu;
    std::vector<int32_t> old;

    void access(int layer, const int32_t * ids, int tokens) {
        old = lru.key_of;
        size_t hits;
        if (!lru.plan(layer, ids, tokens * BEL_NEMO_TOPK, tokens, BEL_NEMO_TOPK, 0, [](size_t) { return size_t(0); }, fills, cpu, hits)) {
            throw std::runtime_error("Invalid route");
        }
        for (int e : lru.uniq) {
            const int key = lru.make_key(layer, e);
            seen[key] = true;
            seq.push_back(key);
        }
        reuse.observe(lru, layer, tokens == 1, int(fills.size()));
        reuse.recycle(lru, directory);
        uploads += int(fills.size());
        for (auto f : fills) {
            const int key = lru.make_key(layer, f.expert);
            const int src = directory[key];
            const int victim = old[f.slot];
            const bool loan = tokens == 1 && lru.n_filled == gpu_slots && reuse.borrow(key);
            if (victim >= 0 && directory[victim] < 0) {
                reserve(layer, victim);
                saves += directory[victim] >= 0;
            }
            if (src < 0) {
                ++reads;
                if (loan) {
                    reserve(layer, key);
                }
            }
            if (loan) {
                reuse.loans.emplace_back(f.slot, key);
            } else if (src >= 0) {
                directory[key] = keys[src] = -1;
                free_slots.push_back(src);
            }
        }
        reuse.recycle(lru, directory);
    }
};
