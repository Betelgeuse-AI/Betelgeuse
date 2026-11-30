#include "ink2_ngram.hpp"

#include <cstdlib>
#include <iostream>
#include <vector>

static void require(bool ok, const char * message) {
    if (!ok) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

int main() {
    ink2::NativeNgramMod ngram(3);
    size_t next_start = 0;
    std::vector<int> history = {1, 2, 3, 4, 5, 6, 1, 2, 3};
    ngram.add_ready(history, next_start);
    require(next_start == 6, "complete ngrams were not indexed");
    require(ngram.draft(history, 3, 1) == std::vector<int>({4, 5, 6}), "lookup did not follow its continuation chain");
    require(ngram.draft(history, 3, 4).empty(), "minimum candidate length was not enforced");

    std::vector<int> growing = {9, 8, 7, 6};
    next_start = 0;
    ngram.add_ready(growing, next_start);
    growing.insert(growing.end(), {8, 7, 6, 5});
    ngram.add_ready(growing, next_start);
    require(next_start == 5, "incremental history was not indexed");

    require(ngram.size_bytes() == 16 * 1024 * 1024, "cache size differs from the reported size");
    ngram.reset();
    next_start = 0;
    require(ngram.draft(history, 4, 1).empty(), "reset left stale candidates");

    std::cout << "native ngram cache tests passed\n";
}
