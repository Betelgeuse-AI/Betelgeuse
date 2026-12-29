#pragma once

#include "llama-moe-cache-lru.h"
#include "llama-nemo-horizon.h"
#include "llama-nemo-sentinel.h"

#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <optional>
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

    std::optional<llama_nemo_horizon> horizon;
    std::optional<llama_nemo_sentinel> sentinel;
    bool bridge = false;
    float slow_hl = 128.0f;
    float slow_pwr = 0.0f;
    float nm_alpha = 0.0f;
    float nm_hl = 16.0f;
    int   nm_k = 64;
    std::vector<epoch> epochs;
    std::vector<history> state;
    std::vector<float> slow_ema;
    std::vector<int64_t> slow_last;
    std::vector<float> nm_ema;
    std::vector<int64_t> nm_last;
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
        if (const char * e = std::getenv("BEL_NEMO_REUSE_SLOW_PWR"); e && *e) {
            slow_pwr = std::max(0.0f, std::strtof(e, nullptr));
            if (slow_pwr > 0.0f) {
                slow_ema.assign(prior.size(), 0.0f);
                slow_last.assign(prior.size(), -10000);
            }
        }
        if (const char * e = std::getenv("BEL_NEMO_REUSE_SLOW_HL"); e && *e) {
            slow_hl = std::max(16.0f, std::strtof(e, nullptr));
        }
        if (const char * e = std::getenv("BEL_NEMO_REUSE_HORIZON"); e && std::atoi(e) == 1) {
            horizon.emplace(prior.size());
        }
        if (const char * e = std::getenv("BEL_NEMO_REUSE_NM_ALPHA"); e && *e) {
            nm_alpha = std::max(0.0f, std::strtof(e, nullptr));
            if (nm_alpha > 0.0f) {
                nm_ema.assign(prior.size(), 0.0f);
                nm_last.assign(prior.size(), -10000);
            }
        }
        if (const char * e = std::getenv("BEL_NEMO_REUSE_NM_HL"); e && *e) {
            nm_hl = std::max(2.0f, std::strtof(e, nullptr));
        }
        if (const char * e = std::getenv("BEL_NEMO_REUSE_NM_K"); e && *e) {
            nm_k = std::max(10, std::min(512, std::atoi(e)));
        }
    }

    // Update zero-I/O near-miss rank EMA from already-computed router logits.
    void observe_logits(int layer, int64_t clock_val, const float * logits, int n_expert) {
        if ((!sentinel && nm_alpha <= 0.0f) || !logits || n_expert != 512) return;
        if (sentinel) {
            sentinel->margins(layer, logits);
            return;
        }
        std::array<int, 512> ord;
        for (int i = 0; i < 512; ++i) ord[i] = i;
        const int k = std::min(nm_k, 512);
        auto cmp = [&](int a, int b) {
            const float va = std::isfinite(logits[a]) ? logits[a] : -1e30f;
            const float vb = std::isfinite(logits[b]) ? logits[b] : -1e30f;
            return va > vb;
        };
        std::partial_sort(ord.begin(), ord.begin() + k, ord.end(), cmp);
        const int base = layer * 512;
        for (int r = 0; r < k; ++r) {
            const int key = base + ord[r];
            const int64_t dt = (nm_last[key] > -5000) ? std::max<int64_t>(0, clock_val - nm_last[key]) : 10000;
            if (horizon) {
                horizon->rank(key, r);
            }
            nm_last[key] = clock_val;
            nm_ema[key] = nm_ema[key] * std::exp2(-float(dt) / nm_hl) + (1.0f / float(1 + r));
        }
    }

    static int burst_bin(float v) {
        return (v >= 1.01f) + (v >= 1.25f) + (v >= 1.6f) + (v >= 2) + (v >= 2.75f) + (v >= 4) + (v >= 7);
    }

    // Seed epoch boundary and reuse metadata after layer-major prefill bypasses observe().
    void seed_epoch(int layer, int64_t clock_val) {
        if (horizon) {
            horizon->prompt();
        }
        if (!epochs.empty() && layer >= 0 && size_t(layer) < epochs.size()) {
            epochs[layer].prompt_end = clock_val;
        }
    }

    void seed_key(int key, int64_t clock_val, float recent_val) {
        if (key < 0 || size_t(key) >= state.size()) return;
        history & h = state[key];
        h.last = clock_val;
        h.recent = recent_val;
        h.feature = prior[key] * bursts + burst_bin(recent_val);
    }

    void observe(const moe_cache_lru & lru, int layer, bool decode, int fills = 0) {
        if (sentinel) {
            if (decode) {
                sentinel->observe(layer, lru.uniq);
            } else if (sentinel->decoding) {
                sentinel->reset();
            }
        }
        if (horizon) {
            if (decode) {
                horizon->observe(lru, layer, prior, fills);
            } else {
                horizon->prompt();
            }
        }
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
            h.feature = prior[key] * bursts + burst_bin(v);
            if (decode && slow_pwr > 0.0f) {
                const int64_t dt = (slow_last[key] > -5000) ? std::max<int64_t>(0, t - slow_last[key]) : 10000;
                slow_last[key] = t;
                slow_ema[key] = 1.0f + slow_ema[key] * std::exp2(-float(dt) / slow_hl);
            }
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
        if (sentinel && sentinel->decoding) {
            return sentinel->eviction(key, prior[key]);
        }
        double score = eviction_score(lru, key);
        const int layer = lru.key_layer(key);
        if (!epochs.empty()) {
            const epoch & ep = epochs[layer];
            const int64_t last = state[key].last;
            // Give prompt pairs a grace period, then prefer pairs used by this decode.
            if (ep.prompt_end >= 0 && lru.clock[layer] - ep.prompt_end >= 64) {
                if (last <= ep.prompt_end) score *= 4.0;
            } else if (last >= ep.bridge_first && last <= ep.bridge_last) {
                score *= 0.25;
            }
        }
        if (slow_pwr > 0.0f && slow_last[key] > -5000) {
            const int64_t dt = std::max<int64_t>(0, lru.clock[layer] - slow_last[key]);
            const float e = slow_ema[key] * std::exp2(-float(dt) / slow_hl);
            score /= std::pow(1.0 + e, double(slow_pwr));
        }
        if (nm_alpha > 0.0f && nm_last[key] > -5000) {
            const int64_t dt = std::max<int64_t>(0, lru.clock[layer] - nm_last[key]);
            const float nm = nm_ema[key] * std::exp2(-float(dt) / nm_hl);
            score /= (1.0 + double(nm_alpha) * double(nm));
        }
        if (horizon && horizon->decoding) {
            return horizon->score(key, prior[key], score);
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
