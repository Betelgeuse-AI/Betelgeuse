#include "common.h"
#include "llama-context.h"
#include "llama-memory-hybrid.h"
#include "llama-model.h"
#include "qsa-host-store.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

namespace {

struct blob {
    int type = -1;
    std::array<int64_t, 4> ne{};
    std::vector<uint8_t> data;
};

struct capture_state {
    bool enabled = false;
    std::map<std::string, blob> tensors;
};

static bool starts_with(const std::string & value, const char * prefix) {
    return value.rfind(prefix, 0) == 0;
}

static bool capture_name(const char * name) {
    static const char * prefixes[] = {
        "indexer_rows-", "indexer_top_k-", "indexer_sel-", "ffn_moe_topk-", "ffn_out-", "result_output", "qsa_host_quant-"
    };
    for (const char * p : prefixes) {
        if (std::strncmp(name, p, std::strlen(p)) == 0) {
            return true;
        }
    }
    return false;
}

static blob read_blob(const ggml_tensor * tensor) {
    blob r;
    r.type = tensor->type;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        r.ne[i] = tensor->ne[i];
    }
    r.data.resize(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, r.data.data(), 0, r.data.size());
    return r;
}

static bool eval_cb(ggml_tensor * tensor, bool ask, void * user_data) {
    auto * cap = static_cast<capture_state *>(user_data);
    if (!cap->enabled || !capture_name(tensor->name)) {
        return false;
    }
    if (ask) {
        return true;
    }
    cap->tensors[tensor->name] = read_blob(tensor);
    return true;
}

struct run_out {
    std::string mode_name;
    std::vector<float> prefill_logits;
    std::vector<std::vector<float>> step_logits;
    std::vector<std::map<std::string, blob>> step_tensors;
    bool overflowed = false;
    size_t ram_history_bytes = 0;
    size_t history_bytes = 0;
    size_t gpu_hot_bytes = 0;
    uint64_t migrated_valid_cells = 0;
    uint64_t migrated_partial_blocks = 0;
    size_t kv_occupied_cells = 0;
    uint32_t valid_l0_0 = 0;
    uint32_t valid_l0_3513 = 0;
    uint32_t valid_l0_tail = 0;
    uint32_t invalid_l0_after = 0;
};

static json cmp_logits(const std::vector<float> & a, const std::vector<float> & b) {
    double sq = 0.0, max_abs = 0.0;
    size_t gt1e5 = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double) a[i] - (double) b[i]);
        max_abs = std::max(max_abs, d);
        sq += d * d;
        if (d > 1e-5) {
            ++gt1e5;
        }
    }
    const size_t ta = std::max_element(a.begin(), a.end()) - a.begin();
    const size_t tb = std::max_element(b.begin(), b.end()) - b.begin();
    return {
        {"max_abs", max_abs},
        {"rmse", std::sqrt(sq / std::max<size_t>(1, a.size()))},
        {"gt_1e5", gt1e5},
        {"ref_top1", ta},
        {"cand_top1", tb},
        {"same_top1", ta == tb},
    };
}

static json cmp_tensor(const blob & a, const blob & b) {
    json j = {{"exact_bytes", a.data == b.data}, {"same_shape", a.ne == b.ne}, {"same_type", a.type == b.type}};
    if (a.ne != b.ne || a.type != b.type) {
        return j;
    }
    const size_t n = (size_t) std::accumulate(a.ne.begin(), a.ne.end(), (int64_t) 1, std::multiplies<int64_t>());
    if (a.type == GGML_TYPE_I32) {
        size_t mis = 0;
        for (size_t i = 0; i < n; ++i) {
            int32_t x, y;
            std::memcpy(&x, a.data.data() + i * 4, 4);
            std::memcpy(&y, b.data.data() + i * 4, 4);
            mis += x != y;
        }
        j["mismatches"] = mis;
        j["elements"] = n;
        return j;
    }
    return j;
}

static run_out run_case(
        const std::string & name,
        const common_params & base_params,
        llama_model * model,
        const llama_vocab * vocab,
        const std::vector<llama_token> & prefix,
        const std::vector<llama_token> & teacher,
        bool direct,
        bool governor,
        int32_t init_cells,
        int32_t step_cells,
        int32_t reserve_mib,
        capture_state * cap) {
    auto set_or_unset = [](const char * k, const char * v) {
#ifdef _WIN32
        _putenv_s(k, v ? v : "");
#else
        if (v) {
            setenv(k, v, 1);
        } else {
            unsetenv(k);
        }
#endif
    };
    set_or_unset("BEL_QSA_DIRECT", direct ? "1" : nullptr);
    set_or_unset("BEL_QSA_GPU_HISTORY_MIB", nullptr);
    set_or_unset("BEL_MEM_GOVERNOR", governor ? "1" : nullptr);
    set_or_unset("BEL_QSA_KV_INIT_CELLS", std::to_string(init_cells).c_str());
    set_or_unset("BEL_QSA_KV_STEP_CELLS", std::to_string(step_cells).c_str());
    const std::string res_s = std::to_string(reserve_mib);
    set_or_unset("BEL_MEM_RESERVE_MIB", reserve_mib > 0 ? res_s.c_str() : nullptr);

    common_params p = base_params;
    p.kv_hot_mib = direct ? 360 : 64;
    auto cparams = common_context_params_to_llama(p);
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr ctx_ptr(llama_init_from_model(model, cparams));
    if (!ctx_ptr) {
        throw std::runtime_error("failed to create context for " + name);
    }
    llama_context * ctx = ctx_ptr.get();
    const size_t n_vocab = (size_t) llama_vocab_n_tokens(vocab);

    auto decode_chunk = [&](const llama_token * toks, size_t cnt, llama_pos pos0, bool last_logits) {
        constexpr size_t bs = 251;
        llama_batch batch = llama_batch_init((int32_t) bs, 0, 1);
        for (size_t off = 0; off < cnt; off += bs) {
            const size_t n = std::min(bs, cnt - off);
            batch.n_tokens = (int32_t) n;
            for (size_t i = 0; i < n; ++i) {
                batch.token[i] = toks[off + i];
                batch.pos[i] = pos0 + (llama_pos) (off + i);
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = last_logits && (off + i + 1 == cnt);
            }
            if (llama_decode(ctx, batch) != 0) {
                llama_batch_free(batch);
                throw std::runtime_error("llama_decode failed in " + name);
            }
        }
        llama_batch_free(batch);
    };

    cap->enabled = false;
    decode_chunk(prefix.data(), prefix.size(), 0, true);
    run_out out;
    out.mode_name = name;
    const float * pl = llama_get_logits_ith(ctx, -1);
    out.prefill_logits.assign(pl, pl + n_vocab);

    for (size_t s = 0; s < teacher.size(); ++s) {
        cap->tensors.clear();
        cap->enabled = true;
        decode_chunk(&teacher[s], 1, (llama_pos) prefix.size() + (llama_pos) s, true);
        cap->enabled = false;
        const float * sl = llama_get_logits_ith(ctx, -1);
        out.step_logits.emplace_back(sl, sl + n_vocab);
        out.step_tensors.push_back(cap->tensors);
    }

    auto * hyb = dynamic_cast<llama_memory_hybrid *>(ctx->get_memory());
    if (hyb) {
        const auto occ = hyb->get_cell_occupancy();
        for (uint8_t v : occ) {
            out.kv_occupied_cells += (v != 0);
        }
        if (auto * st = hyb->get_host_store()) {
            const auto stats = st->statistics();
            out.overflowed = stats.overflowed;
            out.ram_history_bytes = stats.ram_history_bytes;
            out.history_bytes = stats.history_bytes;
            out.gpu_hot_bytes = stats.gpu_hot_bytes;
            out.migrated_valid_cells = stats.migrated_valid_cells;
            out.migrated_partial_blocks = stats.migrated_partial_blocks;
            out.valid_l0_0 = st->cell_state(0, 0);
            out.valid_l0_3513 = st->cell_state(0, 3513);
            out.valid_l0_tail = st->cell_state(0, (uint32_t) (prefix.size() + teacher.size() - 1));
            out.invalid_l0_after = st->cell_state(0, (uint32_t) (prefix.size() + teacher.size() + 2));
        }
    }
    return out;
}

} // namespace

int main(int argc, char ** argv) {
    const char * m1 = argc >= 3 ? argv[1] : std::getenv("BEL_TEST_QWEN4_SHARD1");
    const char * m2 = argc >= 3 ? argv[2] : std::getenv("BEL_TEST_QWEN4_SHARD2");
    if (!m1 || !m2 || !*m1 || !*m2) {
        std::printf("test-qsa-migration-parity: skipped (pass <shard1> <shard2> [out.json] or set BEL_TEST_QWEN4_SHARD1/2)\n");
        return 77;
    }

    ggml_backend_load_all();
    llama_backend_init();

    capture_state cap;
    common_params params;
    params.model.path = m1;
    params.model.shards.push_back(m2);
    params.n_ctx = 65536;
    params.n_batch = 251;
    params.n_ubatch = 251;
    params.n_parallel = 1;
    params.n_gpu_layers = 99;
    params.split_mode = LLAMA_SPLIT_MODE_LAYER;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.lazy_mode = LLAMA_LAZY_MODE_ON;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.cache_type_k = GGML_TYPE_NVFP4;
    params.cache_type_v = GGML_TYPE_NVFP4;
    params.kv_host_mib = 1024;
    params.kv_hot_mib = 64;
    params.kv_placement = "host";
    params.prefill_min_tokens = 32768;
    params.moe_cache_size = size_t(7550) * 1024 * 1024;
    params.moe_cache_cpu_share = 0.0f;
    params.cpuparams.n_threads = 6;
    params.cpuparams_batch.n_threads = 6;
    params.fit_params = false;
    params.warmup = false;
    params.cache_ram_mib = 0;
    params.cb_eval = eval_cb;
    params.cb_eval_user_data = &cap;
    llm_add_n_cpu_ffn_overrides(25, LLM_FFN_EXPS_REGEX, params.tensor_buft_overrides);
    params.tensor_buft_overrides.push_back({"per_layer_token_embd\\.weight", ggml_backend_cpu_buffer_type()});
    params.tensor_buft_overrides.push_back({nullptr, nullptr});

    auto set_env = [](const char * k, const char * v) {
#ifdef _WIN32
        _putenv_s(k, v);
#else
        setenv(k, v, 1);
#endif
    };
    set_env("BEL_EXPERT_SPLIT_BANK", "1");
    set_env("BEL_EXPERT_BACKING", "tier1");
    set_env("BEL_EXPERT_BACKING_PIN_MIB", "400");
    set_env("BEL_EXPERT_FILE_PREAD", "1");
    set_env("BEL_QSA_NO_LAYER_BUFS", "1");
    set_env("BEL_QSA_ROTATIONS", "1");
    set_env("BEL_EXPERT_GGUF_PATH", m1);

    auto mparams = common_model_params_to_llama(params);
    llama_model_ptr model(llama_model_load_from_file(params.model.path.c_str(), mparams));
    if (!model) {
        std::fprintf(stderr, "failed to load model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model.get());

    std::string seed_text;
    for (int i = 0; i < 420; ++i) {
        seed_text += "Question " + std::to_string(i) + ": compute exact modular prefix sum over indexed memory blocks.\n";
    }
    std::vector<llama_token> all_toks(8192);
    int32_t nt = llama_tokenize(vocab, seed_text.data(), (int32_t) seed_text.size(), all_toks.data(), (int32_t) all_toks.size(), true, true);
    if (nt < 4108) {
        std::fprintf(stderr, "insufficient tokens: %d\n", nt);
        return 1;
    }
    all_toks.resize(4108);
    std::vector<llama_token> prefix(all_toks.begin(), all_toks.begin() + 4100);
    std::vector<llama_token> teacher(all_toks.begin() + 4100, all_toks.end());

    // Chunk size 251 populates 14*251 = 3514 cells (leaving a partial block at the end) before crossing 3640.
    auto res_host   = run_case("native-host", params, model.get(), vocab, prefix, teacher, false, false, 3640, 4096, 256, &cap);
    auto res_direct = run_case("direct-vmm",  params, model.get(), vocab, prefix, teacher, true,  true,  3640, 4096, 256, &cap);
    const int32_t mig_reserve = std::getenv("MIG_RESERVE_MIB") ? std::atoi(std::getenv("MIG_RESERVE_MIB")) : 1780;
    auto res_mig    = run_case("forced-migrated", params, model.get(), vocab, prefix, teacher, true, true, 3640, 4096, mig_reserve, &cap);

    auto summarize = [&](const run_out & cand, const run_out & ref) {
        json j;
        j["candidate"] = cand.mode_name;
        j["reference"] = ref.mode_name;
        j["prefill_logits"] = cmp_logits(ref.prefill_logits, cand.prefill_logits);
        json steps = json::array();
        size_t idx_mismatches = 0;
        size_t idx_checked = 0;
        double worst_logit_abs = (double) j["prefill_logits"]["max_abs"];
        bool all_top1 = (bool) j["prefill_logits"]["same_top1"];
        for (size_t i = 0; i < ref.step_logits.size(); ++i) {
            auto jl = cmp_logits(ref.step_logits[i], cand.step_logits[i]);
            worst_logit_abs = std::max(worst_logit_abs, (double) jl["max_abs"]);
            all_top1 = all_top1 && (bool) jl["same_top1"];
            size_t step_mis = 0, step_chk = 0;
            for (const auto & [tn, tb] : ref.step_tensors[i]) {
                if (starts_with(tn, "indexer_rows-") || starts_with(tn, "indexer_top_k-") || starts_with(tn, "indexer_sel-")) {
                    auto it = cand.step_tensors[i].find(tn);
                    if (it != cand.step_tensors[i].end()) {
                        auto tc = cmp_tensor(tb, it->second);
                        ++step_chk;
                        if (tc.contains("mismatches")) {
                            step_mis += (size_t) tc["mismatches"];
                        }
                    }
                }
            }
            idx_mismatches += step_mis;
            idx_checked += step_chk;
            steps.push_back({{"step", i}, {"logits", jl}, {"pool_id_tensors", step_chk}, {"pool_id_mismatches", step_mis}});
        }
        j["worst_logit_max_abs"] = worst_logit_abs;
        j["all_top1_match"] = all_top1;
        j["pool_id_tensors_checked"] = idx_checked;
        j["pool_id_mismatches"] = idx_mismatches;
        j["steps"] = steps;
        return j;
    };

    auto stats_json = [](const run_out & r) -> json {
        return {
            {"mode", r.mode_name},
            {"overflowed", r.overflowed},
            {"history_bytes", r.history_bytes},
            {"ram_history_bytes", r.ram_history_bytes},
            {"gpu_hot_bytes", r.gpu_hot_bytes},
            {"migrated_valid_cells", r.migrated_valid_cells},
            {"migrated_partial_blocks", r.migrated_partial_blocks},
            {"kv_occupied_cells", r.kv_occupied_cells},
            {"cell_state_l0_0", r.valid_l0_0},
            {"cell_state_l0_3513", r.valid_l0_3513},
            {"cell_state_l0_tail", r.valid_l0_tail},
            {"cell_state_l0_after_tail", r.invalid_l0_after},
        };
    };

    json summary = {
        {"prefix_tokens", prefix.size()},
        {"teacher_tokens", teacher.size()},
        {"runs", {stats_json(res_host), stats_json(res_direct), stats_json(res_mig)}},
        {"migrated_vs_direct", summarize(res_mig, res_direct)},
        {"migrated_vs_host", summarize(res_mig, res_host)},
        {"direct_vs_host", summarize(res_direct, res_host)},
    };
    if (argc >= 4) {
        std::ofstream out(argv[3], std::ios::trunc);
        out << summary.dump(2) << "\n";
    }
    std::printf("mig_vs_direct worst_max_abs=%.6f top1=%s pool_mis=%zu | mig_vs_host worst_max_abs=%.6f top1=%s pool_mis=%zu\n",
            (double) summary["migrated_vs_direct"]["worst_logit_max_abs"],
            ((bool) summary["migrated_vs_direct"]["all_top1_match"]) ? "true" : "false",
            (size_t) summary["migrated_vs_direct"]["pool_id_mismatches"],
            (double) summary["migrated_vs_host"]["worst_logit_max_abs"],
            ((bool) summary["migrated_vs_host"]["all_top1_match"]) ? "true" : "false",
            (size_t) summary["migrated_vs_host"]["pool_id_mismatches"]);

    llama_backend_free();

    const bool ok =
        res_mig.overflowed &&
        res_mig.migrated_valid_cells == 35140 &&
        res_mig.migrated_partial_blocks > 0 &&
        res_mig.valid_l0_0 == 1 && res_mig.valid_l0_3513 == 1 &&
        res_mig.valid_l0_tail == 1 && res_mig.invalid_l0_after == 0 &&
        (double) summary["migrated_vs_direct"]["worst_logit_max_abs"] == 0.0 &&
        (size_t) summary["migrated_vs_direct"]["pool_id_mismatches"] == 0 &&
        (double) summary["migrated_vs_host"]["worst_logit_max_abs"] == 0.0 &&
        (size_t) summary["migrated_vs_host"]["pool_id_mismatches"] == 0;
    return ok ? 0 : 1;
}
