#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <vector>

// Pure-online token_id -> early MoE layer (blk.3..9) expert frequency table.
// Zero GPU cost, zero extra weights, strictly causal updates after routing.
struct llama_nemo_tokpf {
    static constexpr int max_layers = 8;
    static constexpr int slot_cap = 16;

    bool enabled = false;
    float tau = 0.75f;
    float alpha = 0.0f; // optional Laplace smoothing: score = c / (tc + alpha)
    int min_count = 2;
    int max_moe_layers = 6; // blk.3,4,5,7,8,9 by default
    int budget = 4;

    int32_t cur_tok = -1;
    bool prefetched_this_tok = false;
    std::array<int32_t, max_layers> moe_to_il{};
    std::array<int32_t, 256> il_to_moe{};
    int n_mapped = 0;

    // Last prefill token IDs for strictly causal online updates.
    std::vector<int32_t> ub_tokens;

    struct slot_t {
        int16_t expert = -1;
        uint8_t count = 0;
    };

    struct layer_rec {
        std::array<slot_t, slot_cap> items{};
    };

    struct tok_rec {
        uint8_t total = 0;
        std::array<layer_rec, max_layers> layers{};
    };

    std::unordered_map<int32_t, tok_rec> table;

    struct cand {
        int32_t il;
        int32_t expert;
        float score;
    };

    void init(const std::vector<int32_t> & moe_blocks) {
        const char * e = std::getenv("BEL_NEMO_TOKPF");
        enabled = e && std::atoi(e) != 0;
        if (!enabled) {
            return;
        }
        if (const char * v = std::getenv("BEL_NEMO_TOKPF_TAU"); v && *v) {
            tau = std::strtof(v, nullptr);
        }
        if (const char * v = std::getenv("BEL_NEMO_TOKPF_ALPHA"); v && *v) {
            alpha = std::max(0.0f, std::strtof(v, nullptr));
        }
        if (const char * v = std::getenv("BEL_NEMO_TOKPF_MIN"); v && *v) {
            min_count = std::max(1, std::atoi(v));
        }
        if (const char * v = std::getenv("BEL_NEMO_TOKPF_LAYERS"); v && *v) {
            max_moe_layers = std::max(1, std::min(max_layers, std::atoi(v)));
        }
        if (const char * v = std::getenv("BEL_NEMO_TOKPF_BUDGET"); v && *v) {
            budget = std::max(1, std::min(16, std::atoi(v)));
        }
        moe_to_il.fill(-1);
        il_to_moe.fill(-1);
        n_mapped = std::min<int>(max_moe_layers, (int) moe_blocks.size());
        for (int m = 0; m < n_mapped; ++m) {
            const int32_t il = moe_blocks[m];
            moe_to_il[m] = il;
            if (il >= 0 && il < (int32_t) il_to_moe.size()) {
                il_to_moe[il] = m;
            }
        }
        table.reserve(8192);
    }

    void begin_ubatch(const int32_t * tokens, int32_t n_tokens) {
        if (!enabled || tokens == nullptr || n_tokens <= 0) {
            cur_tok = -1;
            ub_tokens.clear();
            prefetched_this_tok = false;
            return;
        }
        ub_tokens.assign(tokens, tokens + n_tokens);
        if (n_tokens == 1) {
            cur_tok = tokens[0];
            prefetched_this_tok = false;
        } else {
            cur_tok = -1;
            prefetched_this_tok = true;
        }
    }

    void predict(std::vector<cand> & out) const {
        out.clear();
        if (!enabled || cur_tok < 0) {
            return;
        }
        const auto it = table.find(cur_tok);
        if (it == table.end()) {
            return;
        }
        const tok_rec & rec = it->second;
        if (rec.total < min_count) {
            return;
        }
        const float denom = float(rec.total) + alpha;
        for (int m = 0; m < n_mapped; ++m) {
            const int32_t il = moe_to_il[m];
            if (il < 0) continue;
            for (const auto & s : rec.layers[m].items) {
                if (s.expert < 0) continue;
                const float sc = float(s.count) / denom;
                if (sc >= tau) {
                    out.push_back({ il, s.expert, sc });
                }
            }
        }
        // Highest confidence first; tie-break by earliest layer (tightest deadline).
        std::sort(out.begin(), out.end(), [](const cand & a, const cand & b) {
            if (a.score != b.score) return a.score > b.score;
            return a.il < b.il;
        });
    }

    void observe_layer(int32_t il, const int32_t * ids, int64_t n_tokens, int32_t n_used) {
        if (!enabled || il < 0 || il >= (int32_t) il_to_moe.size()) {
            return;
        }
        const int m = il_to_moe[il];
        if (m < 0 || m >= n_mapped) {
            return;
        }
        if ((int64_t) ub_tokens.size() != n_tokens || ids == nullptr) {
            return;
        }
        // Cap unique tracked tokens to bound RAM (< 6 MB even on long sessions).
        const bool allow_insert = table.size() < 16384;
        for (int64_t t = 0; t < n_tokens; ++t) {
            const int32_t tid = ub_tokens[t];
            if (tid < 0) continue;
            auto it = table.find(tid);
            if (it == table.end()) {
                if (!allow_insert) continue;
                it = table.emplace(tid, tok_rec{}).first;
            }
            tok_rec & rec = it->second;
            if (m == 0) {
                if (rec.total == 255) {
                    // Exponential aging keeps counts responsive to topic shifts.
                    rec.total = 128;
                    for (int lm = 0; lm < n_mapped; ++lm) {
                        for (auto & s : rec.layers[lm].items) {
                            if (s.expert >= 0) {
                                s.count >>= 1;
                                if (s.count == 0) s.expert = -1;
                            }
                        }
                    }
                } else {
                    ++rec.total;
                }
            } else if (rec.total == 0) {
                continue;
            }
            auto & items = rec.layers[m].items;
            const int32_t * row = ids + t * n_used;
            for (int32_t k = 0; k < n_used; ++k) {
                const int16_t e = (int16_t) row[k];
                int hit = -1;
                int empty = -1;
                int min_i = 0;
                uint8_t min_c = 255;
                for (int i = 0; i < slot_cap; ++i) {
                    if (items[i].expert == e) {
                        hit = i;
                        break;
                    }
                    if (items[i].expert < 0 && empty < 0) {
                        empty = i;
                    }
                    if (items[i].count < min_c) {
                        min_c = items[i].count;
                        min_i = i;
                    }
                }
                if (hit >= 0) {
                    if (items[hit].count < 255) ++items[hit].count;
                } else if (empty >= 0) {
                    items[empty] = { e, 1 };
                } else if (min_c <= 1) {
                    items[min_i] = { e, 1 };
                }
            }
        }
    }
};
