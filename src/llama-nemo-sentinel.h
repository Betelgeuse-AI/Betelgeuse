#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

// Retention only. Selection still comes from the authoritative top ten.
struct llama_nemo_sentinel {
    static constexpr int probes = 160;
    struct history {
        float recent = 0;
        float slow = 0;
        float fast_mass = 0;
        float slow_mass = 0;
        float strength = 0;
        int gap = 0;
        int last = -1;
    };
    std::vector<history> state;
    std::vector<float> bias;
    std::array<float, 512> score{};
    std::array<int, 40> tick{};
    std::array<float, 40> breadth{};
    float pressure = 0;
    int pending = -1;
    bool decoding = false;

    explicit llama_nemo_sentinel(size_t n) : state(n), bias(n) {}

    void reset() {
        std::fill(state.begin(), state.end(), history{});
        tick.fill(0);
        breadth.fill(0);
        pressure = 0;
        pending = -1;
        decoding = false;
    }

    void margins(int layer, const float * logits) {
        for (int i = 0; i < 512; ++i) {
            score[i] = 1.0f / (1.0f + std::exp(-logits[i])) + bias[512*layer + i];
        }
        pending = layer;
    }

    void observe(int layer, const std::vector<int32_t> & ids) {
        decoding = pending == layer && ids.size() == 10;
        pending = -1;
        if (!decoding) return;
        history * row = state.data() + 512*layer;
        const int t = ++tick[layer];
        float threshold = 2;
        for (int e : ids) {
            threshold = std::min(threshold, score[e]);
        }
        const float scale = std::max(threshold, 0.04f);
        for (int e : ids) {
            row[e].strength = std::min(2.0f, score[e]/scale);
            row[e].gap = t - row[e].last;
            row[e].last = t;
        }

        // Share ten observations across the threshold band. A diffuse router gives less evidence per key.
        float mass = 0;
        const float gain = 1.0f / (0.35f * scale);
        for (float & p : score) {
            const float z = std::max(0.0f, 1.0f - std::max(0.0f, threshold - p)*gain);
            p = z*z;
            mass += p;
        }
        int active = 0;
        const float norm = 10.0f / std::max(mass, 1.0f);
        for (int e = 0; e < 512; ++e) {
            history & h = row[e];
            active += h.last >= 0 && t - h.last < 64;
            const float q = score[e]*norm;
            h.fast_mass = h.fast_mass*0.95760328f + q;
            h.slow_mass = h.slow_mass*0.99459942f + q;
            h.recent = h.recent*0.95760328f + (h.last == t);
            h.slow = h.slow*0.99459942f + (h.last == t);
        }
        breadth[layer] = std::log(active/180.0f);
        pressure += 0.005f*(active - pressure);
    }

    // Larger means cheaper to lose. Equal pair sizes and acquisition costs cancel in the comparison.
    float eviction(int key, int prior) const {
        const history & h = state[key];
        const int layer = key/512;
        const float age = std::log(float(tick[layer] - h.last + 3));
        const float recent = std::log(0.25f + h.recent);
        const float slow = std::log(0.5f + h.slow);
        const float fast = std::log(0.25f + h.fast_mass);
        const float mass = std::log(0.5f + h.slow_mass);
        const float group = 0.5f*(prior % 8);
        const float gap = std::log(float(h.gap + 4));
        const float w = breadth[layer];
        const float z = h.strength;
        const float h16  = -0.386f*age - 0.630f*recent + 0.850f*slow + 0.515f*fast + 0.309f*mass + 0.041f*group - 0.046f*gap + 0.319f*z - 0.040f*w + 0.070f*age*w - 0.042f*age*mass;
        const float h128 = -0.470f*age - 0.810f*recent + 0.884f*slow + 0.763f*fast + 1.226f*mass + 0.115f*group + 0.021f*gap + 0.562f*z + 0.093f*w + 0.123f*age*w - 0.193f*age*mass;
        const float h256 = -0.136f*age - 0.076f*recent + 0.522f*slow + 0.935f*fast + 0.619f*mass + 0.219f*group + 0.082f*gap + 0.549f*z + 0.323f*w + 0.101f*age*w - 0.051f*age*mass;
        const float mix = std::clamp((pressure - 100)/80, 0.0f, 1.0f);
        return std::exp(-((1 - mix*0.70f)*h16 + mix*0.55f*h128 + mix*0.15f*h256));
    }
};
