#pragma once

#include "llama-moe-cache-lru.h"

#include <array>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

// N11R stores a prior group per pair and conditional reuse probabilities from n11_profile.py.
struct llama_nemo_reuse {
    static constexpr int groups = 24;
    static constexpr int bursts = 8;
    static constexpr int ages = 10;

    int max_loans = 10;
    int thresh = 100;
    bool ssd_only = false;
    bool gpu_evict = false;

    struct history {
        int64_t last = -10000;
        float recent = 0;
        int feature = 0;
    };

    struct epoch {
        int64_t prompt_end = -1;
        int64_t decode_end = -1;
        int64_t bridge_first = 0;
        int64_t bridge_last = -1;
    };

    bool bridge = false;
    std::vector<epoch> epochs;
    std::vector<history> state;
    std::vector<uint8_t> prior;
    std::array<uint8_t, ages * groups * bursts> rates{};
    std::array<double, 256> inv_w4{};
    std::vector<std::pair<int, int>> loans; // GPU slot and key with a host backing copy

    void load(const char * path, const moe_cache_lru & lru) {
        std::ifstream in(path, std::ios::binary);
        char magic[4];
        prior.resize(40 * 512);
        if (lru.n_expert != 512 || lru.crf.size() != prior.size() ||
            !in.read(magic, 4) || std::string(magic, 4) != "N11R" ||
            !in.read(reinterpret_cast<char *>(prior.data()), prior.size()) ||
            !in.read(reinterpret_cast<char *>(rates.data()), rates.size()) ||
            in.peek() != EOF || *std::max_element(prior.begin(), prior.end()) >= groups) {
            throw std::runtime_error("Invalid Nemo N11R reuse profile");
        }
        state.resize(prior.size());
        for (int r = 0; r < 256; ++r) {
            const double w = 1.0 + r / 32.0;
            inv_w4[(size_t) r] = 1.0 / (w * w * w * w);
        }
        if (const char * e = std::getenv("BEL_NEMO_REUSE_EPOCH"); e && std::atoi(e) != 0) {
            epochs.resize(lru.clock.size());
            bridge = std::atoi(e) == 2;
        }
        if (const char * e = std::getenv("BEL_NEMO_REUSE_MAX_LOANS"); e && *e) {
            max_loans = std::max(0, std::atoi(e));
        }
        if (const char * e = std::getenv("BEL_NEMO_REUSE_THRESH"); e && *e) {
            thresh = std::max(0, std::min(256, std::atoi(e)));
        }
        if (const char * e = std::getenv("BEL_NEMO_REUSE_SSD_ONLY"); e && *e) {
            ssd_only = std::atoi(e) != 0;
        }
        if (const char * e = std::getenv("BEL_NEMO_REUSE_GPU"); e && *e) {
            gpu_evict = std::atoi(e) != 0;
        }
    }

    void observe(const moe_cache_lru & lru, int layer, bool decode) {
        if (!epochs.empty()) {
            epoch & ep = epochs[layer];
            if (decode) {
                ep.decode_end = lru.clock[layer];
            } else {
                // Capture the previous decode once, not once per prompt microbatch.
                if (bridge && ep.decode_end > ep.prompt_end) {
                    ep.bridge_first = std::max(ep.prompt_end + 1, ep.decode_end - 128);
                    ep.bridge_last = ep.decode_end;
                }
                ep.prompt_end = lru.clock[layer];
            }
        }
        for (int expert : lru.uniq) {
            const int key = lru.make_key(layer, expert);
            history & h = state[key];
            const int64_t t = lru.clock[layer];
            const float v = 1 + h.recent * std::exp2((h.last - t) / 16.0f);
            h.last = t;
            h.recent = v;
            h.feature = prior[key] * bursts + (v >= 1.01f) + (v >= 1.25f) + (v >= 1.6f) + (v >= 2) + (v >= 2.75f) + (v >= 4) + (v >= 7);
        }
    }

    bool borrow(int key) const {
        return (int) loans.size() < max_loans && rates[state[key].feature] < thresh;
    }

    double eviction_score(const moe_cache_lru & lru, int key) const {
        const history & h = state[key];
        const int64_t age = std::max<int64_t>(1, lru.clock[lru.key_layer(key)] - h.last);
        const int bin = 1 + (age >= 2) + (age >= 4) + (age >= 8) + (age >= 16) + (age >= 32) + (age >= 48) + (age >= 64) + (age >= 96);
        return (age + 8) * inv_w4[rates[bin * groups * bursts + h.feature]];
    }

    double host_eviction_score(const moe_cache_lru & lru, int key) const {
        const double score = eviction_score(lru, key);
        if (!epochs.empty()) {
            const int layer = lru.key_layer(key);
            const epoch & ep = epochs[layer];
            const int64_t last = state[key].last;
            // Give prompt pairs a grace period, then prefer pairs used by this decode.
            if (ep.prompt_end >= 0 && lru.clock[layer] - ep.prompt_end >= 64) {
                return last <= ep.prompt_end ? 4.0 * score : score;
            }
            if (last >= ep.bridge_first && last <= ep.bridge_last) {
                return 0.25 * score;
            }
        }
        return score;
    }

    void recycle(moe_cache_lru & lru, const std::vector<int> & directory) {
        lru.recyclable.clear();
        size_t used = 0;
        for (auto [slot, key] : loans) {
            if (lru.key_of[slot] == key && directory[key] >= 0) {
                loans[used++] = {slot, key};
                lru.recyclable.push_back(slot);
            }
        }
        loans.resize(used);
    }
};
