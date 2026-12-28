#pragma once

#include "llama-moe-cache-lru.h"

#include <array>
#include <cmath>

// Conditional reuse within each window, including observations of nonresident keys.
struct llama_nemo_horizon {
    static constexpr int width = 512;
    static constexpr int probes = 128;
    static constexpr std::array<int, 6> windows = { 4, 16, 32, 64, 128, 256 };
    using features = std::array<float, 12>;

    struct history {
        int last = 0;
        int ranked = 0;
        int evicted = 0;
        int peer = -1;
        int anchor = -1;
        float interval = 0;
        float fast = 0;
        float slow = 0;
        float soft = 0;
        float momentum = 0;
        float rescue = 0;
    };
    struct phase {
        int step = 0;
        float expansion = 0;
        float trend = 0;
        float gpu = 0;
        float host = 0;
    };
    struct head {
        features weight{};
        std::vector<features> sample;

        float predict(const features & x) const {
            float z = 0;
            for (size_t i = 0; i < x.size(); ++i) {
                z += x[i] * weight[i];
            }
            return 1.0f / (1.0f + std::exp(-z));
        }
    };
    std::array<head, windows.size()> heads;
    std::vector<history> keys;
    std::vector<phase> layers;
    float returning = 0;
    int previous = -1;
    bool decoding = false;

    explicit llama_nemo_horizon(size_t count) : keys(count), layers(count / width) {
        for (size_t j = 0; j < heads.size(); ++j) {
            head & h = heads[j];
            h.sample.resize(count / 4);
            h.weight = { std::log(windows[j] / 180.0f), -0.45f, 0.38f, 0.25f, 0.68f, -0.15f,
                         0.6f, 0.25f, 0.1f, 0.25f, -0.35f, -0.25f };
        }
    }

    void prompt() {
        if (decoding) {
            std::fill(keys.begin(), keys.end(), history{});
            std::fill(layers.begin(), layers.end(), phase{});
            returning = 0;
            previous = -1;
            decoding = false;
        }
    }

    void rank(int key, int r) {
        history & h = keys[key];
        const int t = layers[key / width].step + 1;
        const int dt = t - h.ranked;
        const float value = 100.0f / ((10 + r) * (10 + r));
        h.momentum = h.momentum * std::exp2(-dt / 8.0f) + value;
        h.soft = h.soft * std::exp2(-dt / 96.0f) + value;
        h.ranked = t;
    }

    features describe(int key, int group) const {
        const history & h = keys[key];
        const phase & p = layers[key / width];
        const int age = p.step - h.last;
        const int dt = p.step - h.ranked;
        const float fresh = std::exp2(-age / 16.0f);
        const float slow = std::exp2(-age / 128.0f);
        const float drift = std::clamp(6 * (p.expansion - p.trend), 0.0f, 1.0f);
        const auto active = [&](int k) {
            return k >= 0 && keys[k].last > 0 && layers[k / width].step - keys[k].last < 8;
        };
        return { 1, std::log2((age + 4) / 64.0f), float(group % 8 - 2), std::log1p(h.fast * fresh),
                 std::log1p(h.slow * slow), h.interval, std::log1p(h.soft * std::exp2(-dt / 96.0f)),
                 std::log1p(h.momentum * std::exp2(-dt / 8.0f)), float(active(h.peer) + active(h.anchor)),
                 h.rescue * slow, float(!h.last) * (1 - fresh), drift * (1 - fresh) };
    }

    void observe(const moe_cache_lru & lru, int layer, const std::vector<uint8_t> & prior, int fills) {
        decoding = true;
        phase & p = layers[layer];
        const int t = ++p.step;
        int outside = 0;
        int revisits = 0;
        for (int e : lru.uniq) {
            history & h = keys[lru.make_key(layer, e)];
            const int gap = t - h.last;
            outside += !h.last || gap > 32;
            revisits += h.last && gap > 32;
            if (h.last) {
                h.interval = 0.5f * (h.interval + std::log2(gap / 32.0f));
            }
            h.rescue = 0.5f * h.rescue + float(h.evicted && t - h.evicted <= 64);
            h.evicted = 0;
            h.fast = 1 + h.fast * std::exp2(-gap / 16.0f);
            h.slow = 1 + h.slow * std::exp2(-gap / 128.0f);
            h.last = t;
            h.anchor = previous;
            if (lru.uniq.size() > 1) {
                h.peer = lru.make_key(layer, lru.uniq[e == lru.uniq[0] ? 1 : 0]);
            }
        }
        if (!lru.uniq.empty()) {
            previous = lru.make_key(layer, lru.uniq[0]);
        }
        returning += (0.1f * revisits - returning) / (28 * 32);
        p.gpu += (fills * 0.1f - p.gpu) / 16;
        p.host *= 31.0f / 32;
        p.expansion += (outside * 0.1f - p.expansion) / 8;
        p.trend += (p.expansion - p.trend) / 64;

        // Stagger a quarter of the keys per head. Label (t - window, t] before replacing that snapshot.
        for (size_t j = 0; j < heads.size(); ++j) {
            head & model = heads[j];
            const int window = windows[j];
            const int start = 4 * (t % window) + (layer + int(j)) % 4;
            for (int e = start; e < width; e += 4 * window) {
                const int key = lru.make_key(layer, e);
                features & x = model.sample[key / 4];
                if (t > window) {
                    const float error = float(keys[key].last > t - window) - model.predict(x);
                    const float rate = 0.002f * std::sqrt(float(window));
                    for (size_t i = 0; i < x.size(); ++i) {
                        model.weight[i] = std::clamp(model.weight[i] + rate * error * x[i], -6.0f, 6.0f);
                    }
                }
                x = describe(key, prior[key]);
            }
        }
    }

    void evict(int key) {
        phase & p = layers[key / width];
        keys[key].evicted = p.step;
        p.host += 0.1f / 32;
    }

    double score(int key, int group, double anchor) const {
        const phase & p = layers[key / width];
        const features x = describe(key, group);
        // Shorten the lease price under churn. Keep a medium-horizon component in both regimes.
        const float pressure = std::clamp(p.host + p.gpu * 0.5f + p.expansion - p.trend, 0.0f, 1.0f);
        const float horizon = 128 - 96 * pressure;
        float loss = 0;
        float norm = 0;
        for (size_t j = 0; j < heads.size(); ++j) {
            const float ratio = windows[j] / horizon;
            const float cost = ratio / ((1 + ratio) * (1 + ratio));
            loss += cost * heads[j].predict(x);
            norm += cost;
        }
        const history & h = keys[key];
        const int age = p.step - h.last;
        const float momentum = h.momentum * std::exp2(-(p.step - h.ranked) / 8.0f);
        const float slow = h.slow * std::exp2(-age / 128.0f);
        const float stable = std::clamp((returning - 0.125f) * 16, 0.0f, 1.0f);
        const float odds = (norm - loss + 0.0001f) / (loss + 0.0001f);
        // More returns from outside the recent working set justify longer leases.
        const float retention = std::pow(1 + slow, 0.5f + 1.5f * stable) * (1 + stable * h.soft * std::exp2(-(p.step - h.ranked) / 96.0f));
        const float rising = 1 + 4 * momentum;
        return std::sqrt(anchor * odds) * (age + 8) / (retention * rising * rising);
    }
};
