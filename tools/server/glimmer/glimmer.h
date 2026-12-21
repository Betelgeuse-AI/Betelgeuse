#pragma once

#include "llama.h"
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct glimmer_stats {
    int cached = 0;
    int rounds = 0;
    int proposed = 0;
    int accepted = 0;
    double prompt_ms = 0;
    double decode_ms = 0;
    double proposal_ms = 0;
    double verify_ms = 0;
};

struct glimmer_engine {
    struct impl;
    std::unique_ptr<impl> state;

    glimmer_engine(const std::string & path, int capacity, const std::string & mode);
    ~glimmer_engine();
    llama_model * model() const;
    llama_context * context() const;
    glimmer_stats generate(const std::vector<llama_token> & prompt, int limit, bool cache,
                           const std::function<bool(llama_token)> & emit, const std::function<bool()> & cancelled,
                           const std::function<llama_token(int)> & sample);
};
