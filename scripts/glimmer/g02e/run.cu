#include "model.cuh"
#include "zip_s8.cuh"
#include <chrono>
#include <fstream>

using namespace g02e;

static const u32 * arena;
static activation * q;
static uint4 * panel_w;
static half2 * panel_m;
static int max_batch;
static int active_chunk_rows = chunk_rows;
static bool use_profile = false;
static double prof_q_us = 0, prof_unp_us = 0, prof_mm_us = 0, prof_dec_us = 0;
static int prof_pp_calls = 0, prof_tg_calls = 0;
static cudaEvent_t ev0, ev1, ev2, ev3;

static void matmul(ggml_tensor * dst, void * stream_ptr, void * user) {
    const auto & w = *static_cast<const projection *>(user);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int batch = int(dst->ne[1]);
    GGML_ASSERT(batch > 0 && batch <= max_batch && dst->ne[0] == w.rows);
    const float * x = static_cast<const float *>(dst->src[0]->data);
    float * y = static_cast<float *>(dst->data);
    const u32 * data = arena + w.offset;
    const int kg = w.k / 256;
    if (batch == 1) {
        if (use_profile) CU(cudaEventRecord(ev0, stream));
        quantize<<<w.k / 256, 256, 0, stream>>>(x, q, w.k);
        gemv_mt(data, q, y, reinterpret_cast<float *>(panel_w), w.rows, w.k, stream);
        if (use_profile) {
            CU(cudaEventRecord(ev1, stream));
            CU(cudaEventSynchronize(ev1));
            float ms = 0; CU(cudaEventElapsedTime(&ms, ev0, ev1));
            prof_dec_us += ms * 1000.0;
            prof_tg_calls++;
        }
    } else {
        auto * b_s8 = reinterpret_cast<uint4 *>(q);
        auto * b_stat = reinterpret_cast<float2 *>(b_s8 + size_t(batch) * kg * 16);
        if (use_profile) CU(cudaEventRecord(ev0, stream));
        quantize_s8_g256<<<(batch * kg + 7) / 8, 256, 0, stream>>>(x, b_s8, b_stat, batch, kg);
        if (use_profile) CU(cudaEventRecord(ev1, stream));
        for (int row = 0; row < w.rows; row += active_chunk_rows) {
            int rows = std::min(active_chunk_rows, w.rows - row);
            if (use_profile) CU(cudaEventRecord(ev1, stream));
            unpack_mt_s8panel(data, panel_w, panel_m, row, rows, w.k, stream);
            if (use_profile) CU(cudaEventRecord(ev2, stream));
            zip_s8_mm(panel_w, panel_m, b_s8, b_stat, y + row, w.k, rows, batch, w.rows, stream);
            if (use_profile) {
                CU(cudaEventRecord(ev3, stream));
                CU(cudaEventSynchronize(ev3));
                float t0 = 0, t1 = 0, t2 = 0;
                CU(cudaEventElapsedTime(&t0, ev0, ev1));
                CU(cudaEventElapsedTime(&t1, ev1, ev2));
                CU(cudaEventElapsedTime(&t2, ev2, ev3));
                if (row == 0) prof_q_us += t0 * 1000.0;
                prof_unp_us += t1 * 1000.0;
                prof_mm_us += t2 * 1000.0;
                prof_pp_calls++;
            }
        }
    }
    CU(cudaGetLastError());
}

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void eval(llama_context * ctx, llama_token * tokens, int n) {
    llama_batch batch = {};
    batch.n_tokens = n;
    batch.token = tokens;
    GGML_ASSERT(llama_decode(ctx, batch) == 0);
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> tokens(text.size() + 32);
    int n = llama_tokenize(vocab, text.c_str(), text.size(), tokens.data(), tokens.size(), true, true);
    GGML_ASSERT(n > 0);
    tokens.resize(n);
    return tokens;
}

static void teacher(llama_context * ctx, const llama_vocab * vocab, const char * path) {
    auto prompt = tokenize(vocab, "Question: What is the capital of France? Answer: Paris. Explain in a sentence why the city is well known.");
    std::ofstream output(path, std::ios::binary);
    int nv = llama_vocab_n_tokens(vocab);
    for (int mode = 0; mode < 2; ++mode) {
        llama_memory_clear(llama_get_memory(ctx), true);
        int prefix = int(prompt.size()) - 8;
        if (mode == 0) {
            for (int i = 0; i < prefix; ++i) eval(ctx, &prompt[i], 1);
        } else {
            eval(ctx, prompt.data(), prefix);
        }
        for (int i = prefix; i < int(prompt.size()); ++i) {
            eval(ctx, &prompt[i], 1);
            auto * p = llama_get_logits_ith(ctx, -1);
            output.write(reinterpret_cast<const char *>(p), nv * sizeof(float));
        }
    }
    GGML_ASSERT(output.good());
    printf("teacher vocab=%d prefix=%zu forced=8 modes=2\n", nv, prompt.size() - 8);
}

// 128-token multi-domain teacher-forced eval (4 prompts x 32 forced tokens: Q&A, code, prose, reasoning)
// Saves [4*32, nv] float32 logits OR [4*32] top-5 + full logprobs compactly? Save raw float32 [128, 202048] = 103 MB!
static void teacher128(llama_context * ctx, const llama_vocab * vocab, const char * path) {
    const char * prompts[4] = {
        "Question: What is the capital of France? Answer: Paris. Explain in three clear sentences why the city is historically significant in European science, philosophy, diplomacy, literature, and urban architecture across the centuries. Note the Enlightenment salons, the Academy of Sciences, and the nineteenth-century civic boulevards designed by Haussmann that shaped modern European cities.",
        "```cpp\n#include <vector>\n#include <algorithm>\nint binary_search(const std::vector<int>& a, int target) {\n    int lo = 0, hi = (int)a.size() - 1;\n    while (lo <= hi) {\n        int mid = lo + (hi - lo) / 2;\n        if (a[mid] == target) return mid;\n        if (a[mid] < target) lo = mid + 1;\n        else hi = mid - 1;\n    }\n    return -1;\n}\nint lower_bound_idx(const std::vector<int>& a, int target) {\n    int lo = 0, hi = (int)a.size();\n    while (lo < hi) { int mid = lo + (hi - lo) / 2; if (a[mid] < target) lo = mid + 1; else hi = mid; }\n    return lo;\n}\n```",
        "The autumn wind swept across the limestone valley, carrying the dry scent of pine needles and woodsmoke. Along the ridge, old stone walls marked pastures abandoned fifty years earlier, while the creek below ran clear and cold over flat gray shale. Birds gathered along the cedar fence posts before sunset, and long shadows stretched east across the meadow.",
        "To solve 3x + 7 = 28, subtract 7 from both sides to obtain 3x = 21, then divide both sides by 3 to get x = 7. Verification: 3(7) + 7 = 21 + 7 = 28, confirming the solution is exact. Next consider 5y - 12 = 33: add 12 to both sides to get 5y = 45, then divide by 5 to obtain y = 9. Check: 5(9) - 12 = 45 - 12 = 33."
    };
    std::ofstream output(path, std::ios::binary);
    int nv = llama_vocab_n_tokens(vocab);
    int total_forced = 0;
    for (int d = 0; d < 4; ++d) {
        auto tok = tokenize(vocab, prompts[d]);
        GGML_ASSERT(int(tok.size()) >= 40);
        int prefix = int(tok.size()) - 32;
        llama_memory_clear(llama_get_memory(ctx), true);
        eval(ctx, tok.data(), prefix);
        for (int i = prefix; i < int(tok.size()); ++i) {
            eval(ctx, &tok[i], 1);
            auto * p = llama_get_logits_ith(ctx, -1);
            output.write(reinterpret_cast<const char *>(p), nv * sizeof(float));
            total_forced++;
        }
    }
    GGML_ASSERT(output.good());
    printf("teacher128 vocab=%d domains=4 forced=%d\n", nv, total_forced);
}

static void benchmark(llama_context * ctx, const llama_vocab * vocab, int pp, int tg) {
    std::string text;
    for (int i = 0; i < pp / 10 + 10; ++i) {
        text += "Record " + std::to_string(i) + ": A scheduler batches queued tokens into contiguous segments while preserving strict causal dependencies across attention windows.\n";
    }
    auto prompt = tokenize(vocab, text);
    const auto question = tokenize(vocab, "\nQuestion: What is the capital of France? Answer:");
    GGML_ASSERT(int(prompt.size()) > pp && int(question.size()) < pp);
    prompt.resize(pp);
    std::copy(question.begin(), question.end(), prompt.end() - question.size());
    llama_memory_clear(llama_get_memory(ctx), true);
    int nv = llama_vocab_n_tokens(vocab);
    auto next = [&]() {
        float * p = llama_get_logits_ith(ctx, -1);
        GGML_ASSERT(p && std::isfinite(p[0]));
        return llama_token(std::max_element(p, p + nv) - p);
    };
    prof_q_us = prof_unp_us = prof_mm_us = prof_dec_us = 0;
    prof_pp_calls = prof_tg_calls = 0;
    double t0 = now();
    eval(ctx, prompt.data(), pp);
    llama_synchronize(ctx);
    double t1 = now();
    std::vector<llama_token> result;
    result.reserve(tg);
    for (int i = 0; i < tg; ++i) {
        llama_token token = next();
        result.push_back(token);
        eval(ctx, &token, 1);
    }
    llama_synchronize(ctx);
    double t2 = now();
    printf("pp=%d tg=%d pp_ms=%.3f tg_ms=%.3f pp_tps=%.3f tg_tps=%.3f\n", pp, tg, 1e3 * (t1 - t0), 1e3 * (t2 - t1), pp / (t1 - t0), tg / (t2 - t1));
    if (use_profile) {
        printf("profile pp_calls=%d quant_ms=%.2f unpack_ms=%.2f zip_s8_ms=%.2f | tg_calls=%d gemv_ms=%.2f (per_tok=%.2f ms)\n",
               prof_pp_calls, prof_q_us * 1e-3, prof_unp_us * 1e-3, prof_mm_us * 1e-3, prof_tg_calls, prof_dec_us * 1e-3, (prof_dec_us * 1e-3) / tg);
    }
    std::vector<char> answer(4096);
    int n = llama_detokenize(vocab, result.data(), result.size(), answer.data(), answer.size(), false, true);
    if (n > 0) printf("greedy=%.*s\n", n, answer.data());
    memory("post_decode");
}

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 8) {
        fprintf(stderr, "usage: run gguf audit|packed|reference [ubatch [pp [tg [teacher.bin [teacher128.bin]]]]]\n");
        return 1;
    }
    setbuf(stdout, nullptr);
    use_profile = !!std::getenv("G02E_PROFILE");
    if (const char * cr = std::getenv("G02E_CHUNK_ROWS")) active_chunk_rows = std::stoi(cr);
    std::string mode = argv[2];
    const bool audit = mode == "audit", reference = mode == "reference";
    if (!reference && !audit && mode != "packed") return 1;
    max_batch = argc > 3 ? std::stoi(argv[3]) : 512;
    int pp = argc > 4 ? std::stoi(argv[4]) : 2048;
    int tg = argc > 5 ? std::stoi(argv[5]) : 32;
    if (max_batch < 32 || max_batch > 2048 || pp < 64 || pp > 3072 || tg < 1 || tg > 512) return 1;
    if (use_profile) { CU(cudaEventCreate(&ev0)); CU(cudaEventCreate(&ev1)); CU(cudaEventCreate(&ev2)); CU(cudaEventCreate(&ev3)); }
    auto * model = open_model(argv[1], reference);
    memory("model");
    residency data;
    size_t cap_ovr = 0;
    if (const char * cm = std::getenv("G02E_CAP_MIB")) cap_ovr = size_t(std::stod(cm) * mib);
    if (!reference) {
        data.load(model, audit, matmul, cap_ovr);
        arena = data.device;
    }
    if (!audit) {
        void * reserve = nullptr;
        if (!reference && std::getenv("G02_RESERVE_128")) {
            CU(cudaMalloc(&reserve, 128 * 1024 * 1024));
            printf("fixed_reserve_mib=128\n");
        }
        if (!reference) {
            size_t p_groups = size_t(active_chunk_rows) * 78;
            CU(cudaMalloc(&panel_w, std::max(p_groups * 128, size_t(202048) * 26 * 4)));
            CU(cudaMalloc(&panel_m, p_groups * sizeof(half2)));
            CU(cudaMalloc(&q, size_t(max_batch) * (19968 / 32) * sizeof(activation)));
            printf("codec=MT%d chunk_rows=%d prefill=zip_s8_g256\n", TBITS, active_chunk_rows);
        }
        memory("ready");
        auto cp = llama_context_default_params();
        cp.n_ctx = 4096;
        cp.n_batch = 4096;
        cp.n_ubatch = max_batch;
        cp.n_threads = cp.n_threads_batch = 6;
        cp.n_outputs_max = 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = GGML_TYPE_Q4_0;
        auto * ctx = llama_init_from_model(model, cp);
        GGML_ASSERT(ctx);
        auto * vocab = llama_model_get_vocab(model);
        memory("context");
        benchmark(ctx, vocab, 64, 3);
        if (argc < 8) benchmark(ctx, vocab, pp, tg);
        if (argc > 6 && std::string(argv[6]) != "-") teacher(ctx, vocab, argv[6]);
        if (argc > 7 && std::string(argv[7]) != "-") teacher128(ctx, vocab, argv[7]);
        llama_free(ctx);
        CU(cudaFree(reserve));
        CU(cudaFree(q));
        CU(cudaFree(panel_w));
        CU(cudaFree(panel_m));
    }
    llama_model_free(model);
    llama_backend_free();
}
