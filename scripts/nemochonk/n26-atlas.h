#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

// One instance per decode. No access to future routes, cache contents or context size.
struct atlas {
    static constexpr int horizon = 16;
    static constexpr int width = 512;
    static constexpr int top = 10;
    static constexpr int blocks = 28;
    static constexpr int bins = 12;
    using features = std::array<int, 9>;
    using weights = std::array<std::array<float, bins>, features{}.size()>;

    struct history {
        int last = -10000;
        int gap = 10000;
        int rank = top;
        float fast = 0;
        float slow = 0;
        int prior = 0;
        std::array<int, top> peers{};
        features snapshot{};
        features pending{};
        int count[2] = {};
    };

    std::vector<history> state;
    weights model{};
    std::array<float, blocks> drift{};
    bool groups;
    bool adaptive;

    static int bucket(int n) {
        int b = 0;
        while (n > 0 && b < bins - 1) {
            ++b;
            n >>= 1;
        }
        return b;
    }

    atlas(const std::vector<int> & counts, bool groups, bool adaptive) : state(counts.size()), groups(groups), adaptive(adaptive) {
        for (size_t i = 0; i < counts.size(); ++i) {
            state[i].prior = bucket(counts[i]);
        }
        for (int b = 0; b < bins; ++b) {
            model[0][b] = -0.32f * std::min(9, b);
            model[1][b] = 0.36f * (b - 5);
            model[2][b] = 0.18f * b;
            model[3][b] = 0.22f * b;
        }
    }

    float log_odds(const features & x) const {
        float v = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            v += model[i][x[i]];
        }
        return v;
    }

    // Delayed feedback only for complete non-overlapping windows. Cap the influence of a single window.
    void learn(int t) {
        weights error{}, curvature{};
        for (const auto & h : state) {
            const float p = 1 / (1 + std::exp(-log_odds(h.snapshot)));
            const float residual = float(h.last > t - horizon) - p;
            for (size_t i = 0; i < h.snapshot.size(); ++i) {
                error[i][h.snapshot[i]] += residual;
                curvature[i][h.snapshot[i]] += p * (1 - p);
            }
        }
        for (size_t i = 0; i < model.size(); ++i) {
            for (int j = 0; j < bins; ++j) {
                const float step = 0.25f * error[i][j] / (32 + curvature[i][j]);
                model[i][j] = std::clamp(model[i][j] + std::clamp(step, -0.25f, 0.25f), -5.0f, 5.0f);
            }
        }
    }

    void observe(int t, int layer, const int * ids, float * value) {
        if (adaptive && layer == 0 && t > 2 * horizon && (t - 1) % horizon == 0) {
            learn(t - 1);
        }
        history * row = state.data() + width * layer;
        const int window = ((t - 1) / horizon) % 2;
        for (int j = 0; j < top; ++j) {
            history & h = row[ids[j]];
            h.gap = t - h.last;
            h.last = t;
            h.rank = j;
            h.fast = 1 + h.fast * std::exp2(-h.gap / 8.0f);
            h.slow = 1 + h.slow * std::exp2(-h.gap / 128.0f);
            std::copy_n(ids, top, h.peers.begin());
            ++h.count[window];
        }
        if (t % horizon == 0) {
            // Excess two-window squared distance above the multinomial sampling noise.
            int distance = 0;
            for (int e = 0; e < width; ++e) {
                history & h = row[e];
                const int d = h.count[0] - h.count[1];
                distance += d * d;
                h.count[1 - window] = 0;
            }
            if (t >= 2 * horizon && adaptive) {
                drift[layer] = std::clamp(distance / float(2 * top * horizon) - 1, 0.0f, 1.0f);
            }
        }
        for (int e = 0; e < width; ++e) {
            history & h = row[e];
            const int age = t - h.last;
            int peers = 0;
            if (groups && h.last > 0) {
                for (int other : h.peers) {
                    peers += row[other].last > std::max(t - 8, h.last);
                }
            }
            const features x = { bucket(age), h.prior, bucket(int(2 * h.fast)), bucket(int(h.slow)),
                bucket(h.gap), h.rank / 3, peers, layer / 4, bucket(int(h.slow * std::exp2(-age / 128.0f))) };
            if (t % horizon == 0) {
                h.snapshot = h.pending;
                h.pending = x;
            }
            value[e] = log_odds(x) - (age >= horizon ? drift[layer] : 0);
        }
    }
};
