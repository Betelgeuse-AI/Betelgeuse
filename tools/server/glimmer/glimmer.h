#pragma once

#include "llama.h"
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct glimmer_config {
    std::string mode;
    std::string draft_path;
    std::string solo_path;
    int basin_bits = 0; // 0 = auto (native <=4096, INT8 >4096), 4 = WHT4, 8 = INT8
    bool ngram = false;
    bool trace = false;
};

struct glimmer_stats {
    int cached = 0;
    int emitted = 0;
    int rounds = 0;
    int proposed = 0;
    int accepted = 0;
    int reasoning_tokens = 0;
    int output_tokens = 0;
    double prompt_ms = 0;
    double decode_ms = 0;
    double proposal_ms = 0;
    double verify_ms = 0;
    double reasoning_ms = 0;
    double output_ms = 0;
};

struct glimmer_telemetry {
    bool active = false;
    std::string mode;
    std::string draft_name;
    std::string draft_type = "none"; // dflash | solospec | none
    std::string phase = "idle"; // idle | prefill | decode
    std::string last_drafter = "base"; // dflash | solo | ngram | base
    std::string last_token_phase = "transition";
    int capacity = 0;
    int pos = 0;
    int basin_bits = 0;
    int basin_hot_len = 0;
    int basin_layers = 0;
    int ubatch = 0;
    int promoted = 0;
    int last_width = 0;
    int spilled_tensors = 0;
    int dma_slots = 0;
    bool zip_verify = false;
    bool ngram = false;
    uint64_t mt12_raw_bytes = 0;
    uint64_t mt12_stored_bytes = 0;
    uint64_t mt12_pinned_bytes = 0;
    uint64_t mt12_arena_bytes = 0;
    uint64_t mt12_arena_slack_bytes = 0;
    uint64_t mt12_packed_tensors = 0;
    uint64_t dma_stage_bytes = 0;
    uint64_t basin_gpu_hot_bytes = 0;
    uint64_t basin_gpu_index_bytes = 0;
    uint64_t basin_gpu_meta_bytes = 0;
    uint64_t basin_gpu_total_bytes = 0;
    uint64_t basin_host_pinned_bytes = 0;
    uint64_t requests = 0;
    uint64_t prompt_tokens_total = 0;
    uint64_t prompt_tokens_cached_total = 0;
    uint64_t continuation_reuses = 0;
    uint64_t emitted_total = 0;
    uint64_t current_generated_tokens = 0;
    uint64_t reasoning_tokens_total = 0;
    uint64_t output_tokens_total = 0;
    uint64_t rounds_total = 0;
    uint64_t proposed_total = 0;
    uint64_t accepted_total = 0;
    uint64_t ngram_rounds_total = 0;
    double prompt_ms_total = 0;
    double decode_ms_total = 0;
    double proposal_ms_total = 0;
    double verify_ms_total = 0;
    double reasoning_ms_total = 0;
    double output_ms_total = 0;
    double rolling_decode_tps = 0;
    double rolling_prefill_tps = 0;
    double last_round_tps = 0;
    double last_prefill_tps = 0;
    double last_req_prompt_tps = 0;
    double last_req_decode_tps = 0;
    int last_req_generated_tokens = 0;
    int last_prompt_tokens = 0;
    int last_cached_tokens = 0;
    int last_prefill_done = 0;
    int last_committed = 0;
    double last_proposal_ms = 0;
    double last_verify_ms = 0;
    double last_round_ms = 0;
    double last_free_mib = 0;
};

struct glimmer_engine {
    struct impl;
    std::unique_ptr<impl> state;

    glimmer_engine(const std::string & path, int capacity, const glimmer_config & cfg);
    ~glimmer_engine();
    llama_model * model() const;
    llama_context * context() const;
    glimmer_telemetry telemetry() const;
    glimmer_stats generate(const std::vector<llama_token> & prompt, int limit, bool cache,
                           const std::function<bool(llama_token)> & emit, const std::function<bool()> & cancelled,
                           const std::function<llama_token(int)> & sample);
};
