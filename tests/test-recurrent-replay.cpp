// Regression test: recurrent-state snapshot restore after attention suffix
// removal must reproduce fresh decoding exactly. Based on the bisect-snap
// reproducer; eval callbacks stay disabled (Cap never turns on). Requires a
// Qwen4exp GGUF pair via argv or BEL_TEST_QWEN4_SHARD1/2; skips (77) without.
#include "common.h"
#include "llama-context.h"
#include "llama-ext.h"
#include "llama-model.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <map>
#include <cstring>
struct Cap { bool on = false; std::map<std::string, std::vector<float>> f; std::map<std::string, std::vector<int32_t>> i32; };
static bool cb(ggml_tensor * t, bool ask, void * u) {
    auto * c = (Cap *) u;
    if (!c->on) return false;
    bool keep = (t->type == GGML_TYPE_F32) && (
                std::strstr(t->name, "-0") || std::strstr(t->name, "-1") ||
                std::strstr(t->name, "-2") || std::strstr(t->name, "-3") ||
                std::strstr(t->name, "_l0") || std::strncmp(t->name, "inp_", 4)==0);
    if (!keep) return false;
    if (ask) return true;
    if (t->type == GGML_TYPE_F32) {
        std::vector<float> v(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, v.size()*4);
        if (c->f.find(t->name) == c->f.end()) c->f[t->name] = std::move(v); /* first layer 0..3 */
    } else if (t->type == GGML_TYPE_I32) {
        std::vector<int32_t> v(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, v.size()*4);
        c->i32[t->name] = std::move(v);
    }
    return true;
}


static void set_env_var(const char * k, const char * v) {
    if (v) setenv(k, v, 1); else unsetenv(k);
}

static void decode_span(llama_context * ctx, const llama_token * toks, size_t cnt, llama_pos pos0, bool last_logits) {
    llama_batch batch = llama_batch_init((int32_t) cnt, 0, 1);
    batch.n_tokens = (int32_t) cnt;
    for (size_t i = 0; i < cnt; ++i) {
        batch.token[i] = toks[i];
        batch.pos[i] = pos0 + (llama_pos) i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = last_logits && (i + 1 == cnt);
    }
    if (llama_decode(ctx, batch) != 0) abort();
    llama_batch_free(batch);
}

int main(int argc, char ** argv) {
    const char * m1 = argc >= 3 ? argv[1] : std::getenv("BEL_TEST_QWEN4_SHARD1");
    const char * m2 = argc >= 3 ? argv[2] : std::getenv("BEL_TEST_QWEN4_SHARD2");
    if (!m1 || !m2 || !*m1 || !*m2) {
        std::printf("test-recurrent-replay: skipped (pass <shard1> <shard2> or set BEL_TEST_QWEN4_SHARD1/2)\n");
        return 77;
    }
    if (const char * layout = std::getenv("BEL_EXPERT_LAYOUT")) {
        if (*layout) set_env_var("BEL_EXPERT_LAYOUT", layout);
    }
    set_env_var("BEL_EXPERT_SPLIT_BANK", "1");
    set_env_var("BEL_EXPERT_BACKING", "tier1");
    set_env_var("BEL_EXPERT_BACKING_PIN_MIB", "400");
    set_env_var("BEL_EXPERT_FILE_PREAD", "1");
    set_env_var("BEL_QSA_NO_LAYER_BUFS", "1");
    set_env_var("BEL_QSA_ROTATIONS", "1");
    set_env_var("BEL_EXPERT_GGUF_PATH", m1);
    set_env_var("BEL_QSA_DIRECT", "1");
    set_env_var("BEL_MEM_GOVERNOR", "1");
    set_env_var("BEL_QSA_KV_INIT_CELLS", "512");
    set_env_var("BEL_QSA_KV_STEP_CELLS", "512");

    llama_backend_init();
    common_params p;
    p.model.path = m1;
    p.model.shards.push_back(m2);
    p.n_ctx = 65536;
    p.n_batch = 512;
    p.n_ubatch = 256;
    p.n_parallel = 4;
    p.kv_unified = true;
    p.n_gpu_layers = 99;
    p.split_mode = LLAMA_SPLIT_MODE_LAYER;
    p.load_mode = LLAMA_LOAD_MODE_NONE;
    p.lazy_mode = LLAMA_LAZY_MODE_ON;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.cache_type_k = GGML_TYPE_NVFP4;
    p.cache_type_v = GGML_TYPE_NVFP4;
    p.kv_hot_mib = 64;
    p.moe_cache_size = size_t(7550) * 1024 * 1024;
    p.moe_cache_cpu_share = 0.0f;
    p.cpuparams.n_threads = 6;
    p.cpuparams_batch.n_threads = 6;
    p.fit_params = false;
    p.warmup = false;
    p.cache_ram_mib = 0;
    llm_add_n_cpu_ffn_overrides(25, LLM_FFN_EXPS_REGEX, p.tensor_buft_overrides);
    p.tensor_buft_overrides.push_back({"per_layer_token_embd\\.weight", ggml_backend_cpu_buffer_type()});
    p.tensor_buft_overrides.push_back({nullptr, nullptr});

    auto mparams = common_model_params_to_llama(p);
    llama_model_ptr model(llama_model_load_from_file(m1, mparams));
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const size_t nv = llama_vocab_n_tokens(vocab);

    std::string txt = "Follow instructions.\n";
    for (int i = 0; i < 40; ++i) txt += "Fact " + std::to_string(i) + ": code=" + std::to_string(i*31+7) + "\n";
    std::string txtA = txt + "Repeat ZEBRA and nothing else.\nAnswer:";
    std::string txtB = txt + "Repeat QUARTZ and nothing else.\nAnswer:";
    std::vector<llama_token> tokA(1024), tokB(1024);
    if (0) {}; int nA = llama_tokenize(vocab, txtA.data(), txtA.size(), tokA.data(), 1024, true, true);
    int nB = llama_tokenize(vocab, txtB.data(), txtB.size(), tokB.data(), 1024, true, true);
    tokA.resize(nA); tokB.resize(nB);
    int lcp = 0;
    while (lcp < nA && lcp < nB && tokA[lcp] == tokB[lcp]) ++lcp;
    std::printf("nA=%d nB=%d lcp=%d\n", nA, nB, lcp);

    Cap cap0, cap2; Cap * cur_cap = &cap0;
    p.cb_eval = cb;
    auto cparams = common_context_params_to_llama(p);
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    auto run_logits = [&](int mode, Cap * cp) {
        cparams.cb_eval_user_data = cp;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        if (mode == 0) {
            for (size_t off = 0; off < (size_t)(lcp - 10); off += 256) decode_span(ctx.get(), tokB.data() + off, std::min<size_t>(256, (lcp - 10) - off), off, false);
            cp->on = false;
            decode_span(ctx.get(), tokB.data() + lcp - 10, nB - (lcp - 10), lcp - 10, true);
            cp->on = false;
        } else if (mode == 1) {
            // ONLY recr snap get + set at (lcp - 10), NO dummy suffix, NO seq_rm
            for (size_t off = 0; off < (size_t)(lcp - 10); off += 256) decode_span(ctx.get(), tokB.data() + off, std::min<size_t>(256, (lcp - 10) - off), off, false);
            std::vector<uint8_t> snap;
            if (!llama_recurrent_snapshot_get(ctx.get(), 0, snap)) abort();
            if (!llama_recurrent_snapshot_set(ctx.get(), 0, snap.data(), snap.size())) abort();
            cp->on = false;
            decode_span(ctx.get(), tokB.data() + lcp - 10, nB - (lcp - 10), lcp - 10, true);
            cp->on = false;
        } else {
            // Decode A all the way, then truncate to lcp - 10 via seq_rm_attn_only + recr_snap_set, then decode B tail
            for (size_t off = 0; off < (size_t)(lcp - 10); off += 256) decode_span(ctx.get(), tokA.data() + off, std::min<size_t>(256, (lcp - 10) - off), off, false);
            std::vector<uint8_t> snap;
            if (!llama_recurrent_snapshot_get(ctx.get(), 0, snap)) abort();
            decode_span(ctx.get(), tokA.data() + lcp - 10, nA - (lcp - 10), lcp - 10, false);
            if (!llama_attn_seq_rm(ctx.get(), 0, lcp - 10, -1)) abort();
            if (!llama_recurrent_snapshot_set(ctx.get(), 0, snap.data(), snap.size())) abort();
            cp->on = false;
            decode_span(ctx.get(), tokB.data() + lcp - 10, nB - (lcp - 10), lcp - 10, true);
            cp->on = false;
        }
        const float * lg = llama_get_logits_ith(ctx.get(), nB - (lcp - 10) - 1);
        return std::vector<float>(lg, lg + nv);
    };

    auto r0 = run_logits(0, &cap0);
    Cap cap1;
    auto r2 = run_logits(2, &cap2);
    auto r1 = run_logits(1, &cap1);
    auto cmp = [&](const char * name, const std::vector<float> & a, const std::vector<float> & b) {
        double m = 0;
        for (size_t i = 0; i < nv; ++i) m = std::max(m, std::fabs((double)a[i] - b[i]));
        size_t ta = std::max_element(a.begin(), a.end()) - a.begin();
        size_t tb = std::max_element(b.begin(), b.end()) - b.begin();
        std::printf("%s: max_abs=%.6f top1=%zu vs %zu (%s)\n", name, m, ta, tb, ta==tb?"MATCH":"DIFF");
    };
    cmp("snap_only_vs_fresh", r0, r1);
    cmp("trunc_replay_vs_fresh", r0, r2);
    {
        double m = 0;
        for (size_t i = 0; i < nv; ++i) m = std::max(m, std::fabs((double)r0[i] - (double)r2[i]));
        if (m != 0.0) {
            std::fprintf(stderr, "FAIL: recurrent replay diverges from fresh decoding\n");
            return 1;
        }
        std::printf("test-recurrent-replay: PASS\n");
    }
    for (auto & [k, a] : cap0.i32) {
        auto it = cap2.i32.find(k);
        if (it == cap2.i32.end() || it->second.size() != a.size()) continue;
        size_t mis = 0;
        for (size_t i = 0; i < a.size(); ++i) mis += a[i] != it->second[i];
        if (mis) std::printf("I32 DIFF %-24s mis=%zu/%zu\n", k.c_str(), mis, a.size());
    }
    for (auto & [k, a] : cap0.f) {
        auto it = cap2.f.find(k);
        if (it == cap2.f.end() || it->second.size() != a.size()) continue;
        double m = 0;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs((double)a[i] - it->second[i]));
        if (m > 1e-6) std::printf("F32 DIFF %-28s max_abs=%.6f\n", k.c_str(), m);
    }
    return 0;
}
