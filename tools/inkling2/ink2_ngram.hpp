#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ink2 {

// Hash layout follows llama.cpp common_ngram_mod (PR #19164); see the repository MIT license.
class NativeNgramMod {
public:
    static constexpr size_t ENTRY_COUNT = 4 * 1024 * 1024;
    static constexpr int32_t EMPTY = -1;

    explicit NativeNgramMod(int n) : n_(n), entries_(ENTRY_COUNT, EMPTY) {}

    void reset() {
        std::fill(entries_.begin(), entries_.end(), EMPTY);
    }

    void add_ready(const std::vector<int> & tokens, size_t & next_start) {
        if (tokens.size() <= (size_t) n_) {
            return;
        }
        const size_t end = tokens.size() - n_;
        for (; next_start < end; ++next_start) {
            entries_[index(tokens.data() + next_start)] = tokens[next_start + n_];
        }
    }

    std::vector<int> draft(const std::vector<int> & history, int max_tokens, int min_tokens) const {
        std::vector<int> result;
        if (history.size() < (size_t) n_) {
            return result;
        }
        std::vector<int> key(history.end() - n_, history.end());
        result.reserve(max_tokens);
        for (int i = 0; i < max_tokens; ++i) {
            const int32_t token = entries_[index(key.data())];
            if (token == EMPTY) {
                break;
            }
            result.push_back(token);
            std::move(key.begin() + 1, key.end(), key.begin());
            key.back() = token;
        }
        if ((int) result.size() < min_tokens) {
            result.clear();
        }
        return result;
    }

    size_t size_bytes() const { return entries_.size() * sizeof(entries_[0]); }

private:
    size_t index(const int * tokens) const {
        size_t hash = 0;
        for (int i = 0; i < n_; ++i) {
            hash = hash * 6364136223846793005ULL + (size_t) tokens[i];
        }
        return hash % entries_.size();
    }

    int n_;
    std::vector<int32_t> entries_;
};

}
