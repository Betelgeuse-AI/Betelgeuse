#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace laplace {

constexpr int dim = 3072;
constexpr int experts = 512;
constexpr int rank = 64;
constexpr int picks = 10;

// Non-owning FP32 rows. Keep all arrays alive through worker retirement.
struct head {
    const float * inverse_gain; // [2, dim], source shortcut then attention
    const float * mean;         // [2, dim]
    const float * coeff;        // [2, dim]
    const float * gate;         // [experts, dim], target gain folded in
    const float * offset;       // [experts]
    const float * bias;         // [experts], score space
    const float * spread;       // [experts]
    const float * down;         // [rank, 2*dim], both factors optional
    const float * up;           // [experts, rank]
};

struct hint {
    uint64_t epoch;
    int32_t target;
    int32_t expert;
    float margin;
};

struct workspace {
    float u[2*dim];
    float x[dim];
    float tmp[rank];
    float z[experts];
    float score[experts];
    int order[experts];
};

inline float dot(const float * a, const float * b, int n) {
    float s[8] = {};
    for (int i = 0; i < n; i += 8) {
        for (int j = 0; j < 8; ++j) {
            s[j] += a[i+j]*b[i+j];
        }
    }
    return (s[0]+s[1]+s[2]+s[3]) + (s[4]+s[5]+s[6]+s[7]);
}

inline int select(const float * bias, const float * spread, const float * drift, uint64_t epoch,
                  int32_t target, workspace & w, hint * out) {
    for (int e = 0; e < experts; ++e) {
        const float z = w.z[e] + (drift ? drift[e] : 0.0f);
        w.score[e] = 1.0f/(1.0f + std::exp(-z)) + bias[e];
        if (!std::isfinite(z) || !std::isfinite(w.score[e])) {
            return 0;
        }
        w.order[e] = e;
    }
    std::partial_sort(w.order, w.order + picks + 1, w.order + experts, [&](int a, int b) {
        return w.score[a] > w.score[b] || (w.score[a] == w.score[b] && a < b);
    });
    const float cutoff = w.score[w.order[picks]];
    for (int i = 0; i < picks; ++i) {
        const int e = w.order[i];
        const float p = std::clamp(cutoff - bias[e], 1e-7f, 1.0f - 1e-7f);
        const float z = w.z[e] + (drift ? drift[e] : 0.0f);
        out[i] = {epoch, target, e, (z - std::log(p/(1.0f - p)))/(spread ? std::max(1e-4f, spread[e]) : 1.0f)};
    }
    return picks;
}

// One worker per workspace. No resident state, I/O, slot ownership or routing is modified.
inline int predict(const head & h, const float * shortcut, const float * attention, const float * drift,
                   uint64_t epoch, int32_t source, int32_t target, workspace & w, hint * out) {
    if (source < 0 || source >= target || target >= 40 || (h.down == nullptr) != (h.up == nullptr)) {
        return 0;
    }
    for (int i = 0; i < dim; ++i) {
        w.u[i] = shortcut[i]*h.inverse_gain[i] - h.mean[i];
        w.u[dim+i] = attention[i]*h.inverse_gain[dim+i] - h.mean[dim+i];
        w.x[i] = w.u[i]*h.coeff[i] + w.u[dim+i]*h.coeff[dim+i];
    }
    if (h.down) {
        for (int j = 0; j < rank; ++j) {
            w.tmp[j] = dot(w.u, h.down + 2*dim*j, 2*dim);
        }
    }
    for (int e = 0; e < experts; ++e) {
        w.z[e] = dot(w.x, h.gate + dim*e, dim) + h.offset[e];
        if (h.up) {
            w.z[e] += dot(w.tmp, h.up + rank*e, rank);
        }
    }
    return select(h.bias, h.spread, drift, epoch, target, w, out);
}

// One history per (request, source, target). Never share between requests.
struct secant_history {
    static constexpr int limit = 64;
    float x[limit][dim];
    float chol[limit][limit];
    float white[limit][experts];
    float predicted[experts];
    int used = 0;
    int pending = -1;
    uint64_t generation = 0;

    void reset() {
        used = 0;
        pending = -1;
    }

    int predict(const float * shortcut, const float * inverse_gain, const float * gate, const float * bias,
                uint64_t epoch, int32_t source, int32_t target, workspace & w, hint * out) {
        if (source < 0 || source >= target || target >= 40 || pending >= 0) {
            return 0;
        }
        if (used == limit) {
            used = 0;
        }
        const int i = used;
        for (int d = 0; d < dim; ++d) {
            x[i][d] = shortcut[d]*inverse_gain[d];
        }
        for (int j = 0; j <= i; ++j) {
            const float a = dot(x[i], x[j], dim)/dim;
            float v = 1.0f + a + a*a;
            for (int k = 0; k < j; ++k) {
                v -= chol[i][k]*chol[j][k];
            }
            chol[i][j] = i == j ? std::sqrt(v + 0.25f) : v/chol[j][j];
        }
        if (!(chol[i][i] > 0) || !std::isfinite(chol[i][i])) {
            return 0;
        }
        for (int e = 0; e < experts; ++e) {
            w.z[e] = dot(x[i], gate + dim*e, dim);
        }
        for (int j = 0; j < i; ++j) {
            for (int e = 0; e < experts; ++e) {
                w.z[e] += chol[i][j]*white[j][e];
            }
        }
        const int n = select(bias, nullptr, nullptr, epoch, target, w, out);
        if (n) {
            pending = target;
            generation = epoch;
            std::copy_n(w.z, experts, predicted);
        }
        return n;
    }

    // Call only after the authoritative target logits have arrived. Drop stale observations.
    bool observe(uint64_t epoch, int32_t target, const float * logits) {
        if (pending < 0 || pending != target || generation != epoch) {
            return false;
        }
        for (int e = 0; e < experts; ++e) {
            white[used][e] = (logits[e] - predicted[e])/chol[used][used];
            if (!std::isfinite(white[used][e])) {
                reset();
                return false;
            }
        }
        pending = -1;
        ++used;
        return true;
    }
};

} // namespace laplace
