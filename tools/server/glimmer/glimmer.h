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
    double projector_mib = 0; // host memory to keep for a CPU image projector
    double vram_reserve_mib = 0; // device memory to keep for a GPU image projector
};

// An image in the prompt. Its rows are LLAMA_TOKEN_NULL in the token list, one position each.
struct glimmer_media {
    int pos = 0;
    int count = 0;
    std::string id; // content id: rows have no token ids, so the prompt cache compares this
    std::function<const float *()> encode; // count rows of n_embd floats, valid until the next encode; called only when needed

    int end() const { return pos + count; }
    bool same(const glimmer_media & other) const {
        return !id.empty() && pos == other.pos && count == other.count && id == other.id;
    }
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
    // media is ordered by position and does not overlap
    glimmer_stats generate(const std::vector<llama_token> & prompt, const std::vector<glimmer_media> & media, int limit, bool cache,
                           const std::function<bool(llama_token)> & emit, const std::function<bool()> & cancelled,
                           const std::function<llama_token(int)> & sample);
};
