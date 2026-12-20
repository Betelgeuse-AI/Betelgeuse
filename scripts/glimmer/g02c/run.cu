#include "model.cuh"
#include "mmq.cuh"
#include "grouped.cuh"
#include <chrono>
#include <fstream>

using namespace pairs;

// One context, one stream. The scratch is reused after each projection.
static const u32 * arena;
static activation * q;
static block * panel;
static int max_batch;
static bool group256;

static void matmul(ggml_tensor * dst, void * stream_ptr, void * user) {
    const auto & w = *static_cast<const projection *>(user);
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int batch = int(dst->ne[1]);
    GGML_ASSERT(batch > 0 && batch <= max_batch && dst->ne[0] == w.rows);
    const float * x = static_cast<const float *>(dst->src[0]->data);
    float * y = static_cast<float *>(dst->data);
    const bool grouped_batch = batch > 1 && group256;
    auto * groups = reinterpret_cast<uint4 *>(q);
    if (grouped_batch) {
        quantize_groups<false><<<(w.k * batch + 2047) / 2048, 256, 0, stream>>>(x, groups, w.k * batch / 256, w.k / 256);
    } else {
        quantize<<<w.k * batch / 256, 256, 0, stream>>>(x, q, w.k * batch);
    }
    const u32 * data = arena + w.offset;
    if (batch == 1) {
        gemv(data, q, y, reinterpret_cast<float *>(panel), w.rows, w.k, stream);
    } else {
        for (int row = 0; row < w.rows; row += chunk_rows) {
            int rows = std::min(chunk_rows, w.rows - row);
            unpack<true>(data, panel, row * (w.k / 256), rows * (w.k / 256), w.k, stream);
            if (grouped_batch) {
                group_mm<false>(panel, groups, y + row, w.k, rows, batch, w.rows, stream);
            } else {
                gemm(panel, q, y + row, w.k, rows, batch, w.rows, stream);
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
            for (int i = 0; i < prefix; ++i) { eval(ctx, &prompt[i], 1); }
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
    printf("pp=%d tg=%d pp_ms=%.3f tg_ms=%.3f pp_tps=%.3f tg_tps=%.3f\n", pp, tg, 1e3*(t1-t0), 1e3*(t2-t1), pp/(t1-t0), tg/(t2-t1));
    std::vector<char> answer(4096);
    int n = llama_detokenize(vocab, result.data(), result.size(), answer.data(), answer.size(), false, true);
    if (n > 0) { printf("greedy=%.*s\n", n, answer.data()); }
    memory("post_decode");
}

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 7) {
        fprintf(stderr, "usage: run gguf audit|packed|reference [ubatch [pp [tg [teacher.bin]]]]\n");
        return 1;
    }
    setbuf(stdout, nullptr);
    group256 = !std::getenv("G02D_G32");
    std::string mode = argv[2];
    const bool audit = mode == "audit", reference = mode == "reference";
    if (!reference && !audit && mode != "packed") { return 1; }
    max_batch = argc > 3 ? std::stoi(argv[3]) : 512;
    int pp = argc > 4 ? std::stoi(argv[4]) : 2048;
    int tg = argc > 5 ? std::stoi(argv[5]) : 32;
    if (max_batch < 32 || max_batch > 1024 || pp < 64 || pp > 3072 || tg < 1 || tg > 512) { return 1; }
    auto * model = open_model(argv[1], reference);
    memory("model");
    residency data;
    if (!reference) {
        data.load(model, audit, matmul);
        arena = data.device;
    }
    if (!audit) {
        void * reserve = nullptr;
        if (!reference && std::getenv("G02_RESERVE_128")) {
            CU(cudaMalloc(&reserve, 128 * 1024 * 1024));
            printf("fixed_reserve_mib=128\n");
        }
        if (!reference) {
            CU(cudaMalloc(&panel, std::max(max_groups * sizeof(block), size_t(202048 * 26 * 4))));
            CU(cudaMalloc(&q, max_batch * (19968/32) * sizeof(activation)));
        }
        if (!reference) { printf("activation_group=%d decode_group=32\n", group256 ? 256 : 32); }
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
        benchmark(ctx, vocab, pp, tg);
        if (argc > 6) { teacher(ctx, vocab, argv[6]); }
        llama_free(ctx);
        CU(cudaFree(reserve));
        CU(cudaFree(q));
        CU(cudaFree(panel));
    }
    llama_model_free(model);
    llama_backend_free();
}
