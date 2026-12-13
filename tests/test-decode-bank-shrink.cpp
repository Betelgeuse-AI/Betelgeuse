#include "common.h"
#include "llama-context.h"
#include "llama-memory-hybrid.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "nlohmann/json.hpp"

#ifdef GGML_USE_CUDA
#include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

namespace {

static void set_env_var(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) {
        setenv(k, v, 1);
    } else {
        unsetenv(k);
    }
#endif
}

struct logits_cmp {
    double max_abs = 0.0;
    double rmse = 0.0;
    size_t ref_top1 = 0;
    size_t cand_top1 = 0;
    bool same_top1 = false;
};

static logits_cmp compare_logits(const std::vector<float> & a, const std::vector<float> & b) {
    logits_cmp res;
    double sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double) a[i] - (double) b[i]);
        res.max_abs = std::max(res.max_abs, d);
        sq += d * d;
    }
    res.rmse = std::sqrt(sq / std::max<size_t>(1, a.size()));
    res.ref_top1 = (size_t) (std::max_element(a.begin(), a.end()) - a.begin());
    res.cand_top1 = (size_t) (std::max_element(b.begin(), b.end()) - b.begin());
    res.same_top1 = res.ref_top1 == res.cand_top1;
    return res;
}

static void decode_span(
        llama_context * ctx,
        const llama_token * toks,
        size_t cnt,
        llama_pos pos0,
        bool last_logits) {
    llama_batch batch = llama_batch_init((int32_t) cnt, 0, 1);
    batch.n_tokens = (int32_t) cnt;
    for (size_t i = 0; i < cnt; ++i) {
        batch.token[i] = toks[i];
        batch.pos[i] = pos0 + (llama_pos) i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = last_logits && (i + 1 == cnt);
    }
    if (llama_decode(ctx, batch) != 0) {
        llama_batch_free(batch);
        throw std::runtime_error("llama_decode failed at pos0=" + std::to_string(pos0));
    }
    llama_batch_free(batch);
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <shard1.gguf> <shard2.gguf> [out.json]\n", argv[0]);
        return 77;
    }
    const char * layout_env = std::getenv("BEL_EXPERT_LAYOUT");
    if (!layout_env || !*layout_env) {
        std::fprintf(stderr, "skipping test-decode-bank-shrink: BEL_EXPERT_LAYOUT not set\n");
        return 77;
    }

    const std::string m1 = argv[1];
    const std::string m2 = argv[2];
    const std::string out_path = argc > 3 ? argv[3] : "";

    llama_backend_init();

    common_params params;
    params.model.path = m1;
    params.model.shards.push_back(m2);
    params.n_ctx = 65536;
    params.n_batch = 512;
    params.n_ubatch = 256;
    params.n_parallel = 1;
    params.n_gpu_layers = 99;
    params.split_mode = LLAMA_SPLIT_MODE_LAYER;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.lazy_mode = LLAMA_LAZY_MODE_ON;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.cache_type_k = GGML_TYPE_NVFP4;
    params.cache_type_v = GGML_TYPE_NVFP4;
    params.kv_hot_mib = 64;
    params.moe_cache_size = size_t(7550) * 1024 * 1024;
    params.moe_cache_cpu_share = 0.0f;
    params.cpuparams.n_threads = 6;
    params.cpuparams_batch.n_threads = 6;
    params.fit_params = false;
    params.warmup = false;
    params.cache_ram_mib = 0;
    llm_add_n_cpu_ffn_overrides(25, LLM_FFN_EXPS_REGEX, params.tensor_buft_overrides);
    params.tensor_buft_overrides.push_back({"per_layer_token_embd\\.weight", ggml_backend_cpu_buffer_type()});
    params.tensor_buft_overrides.push_back({nullptr, nullptr});

    set_env_var("BEL_EXPERT_SPLIT_BANK", "1");
    set_env_var("BEL_EXPERT_BACKING", "tier1");
    set_env_var("BEL_EXPERT_BACKING_PIN_MIB", "400");
    set_env_var("BEL_EXPERT_FILE_PREAD", "1");
    set_env_var("BEL_QSA_NO_LAYER_BUFS", "1");
    set_env_var("BEL_QSA_ROTATIONS", "1");
    set_env_var("BEL_EXPERT_GGUF_PATH", m1.c_str());

    auto mparams = common_model_params_to_llama(params);
    llama_model_ptr model(llama_model_load_from_file(params.model.path.c_str(), mparams));
    if (!model) {
        std::fprintf(stderr, "failed to load model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const size_t n_vocab = (size_t) llama_vocab_n_tokens(vocab);

    std::string seed_text;
    for (int i = 0; i < 420; ++i) {
        seed_text += "Question " + std::to_string(i) + ": compute exact modular sum and verify invariant.\n";
    }
    std::vector<llama_token> toks(8192);
    const int32_t nt = llama_tokenize(vocab, seed_text.data(), (int32_t) seed_text.size(), toks.data(), (int32_t) toks.size(), true, true);
    if (nt < 3745) {
        std::fprintf(stderr, "insufficient tokens: %d\n", nt);
        return 1;
    }
    toks.resize(3745);

    // 1. Reference control without decode-only shrinking.
    std::vector<float> ref_logits(n_vocab);
    {
        set_env_var("BEL_QSA_DIRECT", "1");
        set_env_var("BEL_MEM_GOVERNOR", "1");
        set_env_var("BEL_QSA_KV_INIT_CELLS", "3584");
        set_env_var("BEL_QSA_KV_STEP_CELLS", "8192");
        set_env_var("BEL_MEM_RESERVE_MIB", "256");
        set_env_var("BEL_EXPERT_DECODE_MIN_DYN", nullptr);
        set_env_var("BEL_EXPERT_RESIZE_FAIL_GROW", nullptr);

        auto cparams = common_context_params_to_llama(params);
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context_ptr ctx_ptr(llama_init_from_model(model.get(), cparams));
        if (!ctx_ptr) {
            throw std::runtime_error("failed to create reference context");
        }
        for (size_t off = 0; off < 3584; off += 256) {
            decode_span(ctx_ptr.get(), toks.data() + off, 256, (llama_pos) off, false);
        }
        decode_span(ctx_ptr.get(), toks.data() + 3584, 1, 3584, false);
        decode_span(ctx_ptr.get(), toks.data() + 3585, 64, 3585, false);
        decode_span(ctx_ptr.get(), toks.data() + 3649, 32, 3649, false);
        decode_span(ctx_ptr.get(), toks.data() + 3681, 64, 3681, true);
        const float * logits = llama_get_logits_ith(ctx_ptr.get(), 63);
        std::copy(logits, logits + n_vocab, ref_logits.begin());
    }

    // 2. Elastic decode-shrink, insufficient-VRAM cap, grow-failure rollback, and restore test.
    json rep;
    set_env_var("BEL_QSA_DIRECT", "1");
    set_env_var("BEL_MEM_GOVERNOR", "1");
    set_env_var("BEL_QSA_KV_INIT_CELLS", "3584");
    set_env_var("BEL_QSA_KV_STEP_CELLS", "8192");
    set_env_var("BEL_MEM_RESERVE_MIB", "256");
    set_env_var("BEL_EXPERT_DECODE_MIN_DYN", "8");
    set_env_var("BEL_EXPERT_RESIZE_FAIL_GROW", nullptr);

    auto cparams = common_context_params_to_llama(params);
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context_ptr ctx_ptr(llama_init_from_model(model.get(), cparams));
    if (!ctx_ptr) {
        throw std::runtime_error("failed to create elastic context");
    }
    llama_context * ctx = ctx_ptr.get();
    const llama_moe_cache * mc = ctx->get_moe_cache();
    if (!mc || !mc->has_split_banks()) {
        throw std::runtime_error("expected split-bank MoE cache");
    }

    const int32_t prefill_floor = mc->min_prefill_dyn_slots();
    const int32_t decode_floor = mc->min_decode_dyn_slots();
    const int32_t init_dyn = mc->dyn_slots_per_group();
    const uint32_t init_ubatch = ctx->n_ubatch();

    if (init_dyn < prefill_floor || decode_floor != 8) {
        throw std::runtime_error("unexpected initial bank floors: init=" + std::to_string(init_dyn) +
                " prefill_floor=" + std::to_string(prefill_floor) + " decode_floor=" + std::to_string(decode_floor));
    }

    for (size_t off = 0; off < 3584; off += 256) {
        decode_span(ctx, toks.data() + off, 256, (llama_pos) off, false);
    }

    // Hold temporary GPU memory so free VRAM is just above reserve (forcing Priority 2 bank shrink on next KV grow).
    void * pressure_ptr = nullptr;
    size_t pressure_bytes = 0;
#ifdef GGML_USE_CUDA
    {
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        const size_t keep_above_zero = (size_t(256 + 1) << 20);
        if (free_b > keep_above_zero) {
            pressure_bytes = free_b - keep_above_zero;
            if (cudaMalloc(&pressure_ptr, pressure_bytes) != cudaSuccess) {
                throw std::runtime_error("cudaMalloc pressure slab failed");
            }
        }
    }
#endif

    // Step 2a: Decode 1 token at pos 3584 -> crosses 3640 boundary (20 MiB VMM chunk), forcing Priority 2 shrink (< prefill_floor).
    decode_span(ctx, toks.data() + 3584, 1, 3584, false);
    const int32_t shrunk_dyn = mc->dyn_slots_per_group();
    const uint32_t safe_cap_shrunk = mc->max_safe_prefill_ubatch();
    const auto ledger_shrink = ctx->get_memory_ledger();
    if (shrunk_dyn >= prefill_floor) {
        if (pressure_ptr) cudaFree(pressure_ptr);
        throw std::runtime_error("expected dyn_slots < prefill_floor after Priority 2 shrink, got " + std::to_string(shrunk_dyn));
    }

    // Also pin freed headroom above reserve so bank restoration (shrunk_dyn -> prefill_floor) stays impossible in Step 2b.
    void * pressure2_ptr = nullptr;
    size_t pressure2_bytes = 0;
#ifdef GGML_USE_CUDA
    {
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        const size_t keep_after_shrink = (size_t(256 + 64) << 20);
        if (free_b > keep_after_shrink) {
            pressure2_bytes = free_b - keep_after_shrink;
            if (cudaMalloc(&pressure2_ptr, pressure2_bytes) != cudaSuccess) {
                if (pressure_ptr) cudaFree(pressure_ptr);
                throw std::runtime_error("cudaMalloc pressure2 slab failed");
            }
        }
    }
#endif

    // Step 2b: Ingest 64-token prompt under insufficient VRAM -> bank stays shrunk, ubatch safely capped, prompt completes.
    decode_span(ctx, toks.data() + 3585, 64, 3585, false);
    const int32_t dyn_after_insuff = mc->dyn_slots_per_group();
    const uint32_t ub_after_insuff = ctx->n_ubatch();
    if (dyn_after_insuff >= prefill_floor || ub_after_insuff > safe_cap_shrunk) {
        if (pressure2_ptr) cudaFree(pressure2_ptr);
        if (pressure_ptr) cudaFree(pressure_ptr);
        throw std::runtime_error("expected ubatch cap under insufficient VRAM, got ub=" + std::to_string(ub_after_insuff) +
                " cap=" + std::to_string(safe_cap_shrunk) + " dyn=" + std::to_string(dyn_after_insuff));
    }

#ifdef GGML_USE_CUDA
    if (pressure2_ptr) {
        cudaFree(pressure2_ptr);
        pressure2_ptr = nullptr;
    }
    if (pressure_ptr) {
        cudaFree(pressure_ptr);
        pressure_ptr = nullptr;
    }
#endif

    // Step 2c: Force restoration alloc failure while VRAM is free -> must roll back cleanly to dyn_after_insuff and stay capped.
    set_env_var("BEL_EXPERT_RESIZE_FAIL_GROW", "1");
    decode_span(ctx, toks.data() + 3649, 32, 3649, false);
    const int32_t dyn_after_fail = mc->dyn_slots_per_group();
    const uint32_t ub_after_fail = ctx->n_ubatch();
    if (dyn_after_fail != dyn_after_insuff || ub_after_fail > safe_cap_shrunk) {
        set_env_var("BEL_EXPERT_RESIZE_FAIL_GROW", nullptr);
        throw std::runtime_error("expected clean rollback on resize failure: got dyn=" + std::to_string(dyn_after_fail) +
                " vs " + std::to_string(dyn_after_insuff));
    }
    set_env_var("BEL_EXPERT_RESIZE_FAIL_GROW", nullptr);

    // Step 2d: Clear failure hook and ingest 64-token prompt -> bank must restore >= prefill_floor and ubatch must restore.
    decode_span(ctx, toks.data() + 3681, 64, 3681, true);
    const int32_t dyn_restored = mc->dyn_slots_per_group();
    const uint32_t ub_restored = ctx->n_ubatch();
    const auto ledger_restore = ctx->get_memory_ledger();
    if (dyn_restored < prefill_floor || ub_restored <= ub_after_fail || mc->max_safe_prefill_ubatch() != UINT32_MAX) {
        throw std::runtime_error("expected bank and ubatch restore, got dyn=" + std::to_string(dyn_restored) +
                " ub=" + std::to_string(ub_restored) + " (prev_ub=" + std::to_string(ub_after_fail) + ")");
    }

    std::vector<float> cand_logits(n_vocab);
    const float * logits = llama_get_logits_ith(ctx, 63);
    std::copy(logits, logits + n_vocab, cand_logits.begin());
    for (float v : cand_logits) {
        if (!std::isfinite(v)) {
            throw std::runtime_error("non-finite logit after shrink/rollback/restore");
        }
    }
    const auto cmp = compare_logits(ref_logits, cand_logits);

    rep["init_dyn_slots"] = init_dyn;
    rep["prefill_floor_slots"] = prefill_floor;
    rep["decode_floor_slots"] = decode_floor;
    rep["init_ubatch"] = init_ubatch;
    rep["pressure_mib"] = pressure_bytes / 1048576.0;
    rep["pressure2_mib"] = pressure2_bytes / 1048576.0;
    rep["shrunk_dyn_slots"] = shrunk_dyn;
    rep["shrunk_safe_ubatch_cap"] = safe_cap_shrunk;
    rep["shrink_reason"] = ledger_shrink.reason;
    rep["after_insuff_dyn_slots"] = dyn_after_insuff;
    rep["after_insuff_ubatch"] = ub_after_insuff;
    rep["after_fail_dyn_slots"] = dyn_after_fail;
    rep["after_fail_ubatch"] = ub_after_fail;
    rep["restored_dyn_slots"] = dyn_restored;
    rep["restored_ubatch"] = ub_restored;
    rep["restore_reason"] = ledger_restore.reason;
    rep["logits_max_abs"] = cmp.max_abs;
    rep["logits_rmse"] = cmp.rmse;
    rep["ref_top1"] = cmp.ref_top1;
    rep["cand_top1"] = cmp.cand_top1;
    rep["same_top1"] = cmp.same_top1;

    if (!out_path.empty()) {
        std::ofstream os(out_path);
        os << rep.dump(2) << "\n";
    }
    std::cout << rep.dump(2) << std::endl;

    if (!cmp.same_top1) {
        std::fprintf(stderr, "top-1 mismatch after bank shrink/restore (%zu vs %zu)\n", cmp.ref_top1, cmp.cand_top1);
        return 1;
    }

    llama_backend_free();
    return 0;
}
