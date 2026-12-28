// LD_PRELOAD diagnostic for bounded single-slot greedy decode. Do not use for timings.
#include "ggml-backend.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

static ggml_backend_sched_eval_callback prior;
static void * prior_data;

static void record(FILE * f, const float * x, size_t n) {
    if (!f || !x || fwrite(x, sizeof(float), n, f) != n) {
        std::abort();
    }
}

static bool observe(ggml_tensor * t, bool ask, void *) {
    const bool pass = prior && prior(t, true, prior_data);
    const bool capture = t->type == GGML_TYPE_F32 && t->ne[1] == 10 && t->ne[2] == 1 &&
        (!std::strncmp(t->name, "ffn_moe_up-", 11) || !std::strncmp(t->name, "ffn_moe_down-", 13));
    if (ask) {
        return pass || capture;
    }
    if (capture) {
        static FILE * file = fopen(std::getenv("N29_EXPERTS"), "wbx");
        GGML_ASSERT(ggml_is_contiguous(t));
        std::vector<float> data(ggml_nelements(t));
        ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
        record(file, data.data(), data.size());
    }
    return !pass || prior(t, false, prior_data);
}

extern "C" void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback cb, void * data) {
    static auto set = reinterpret_cast<decltype(&ggml_backend_sched_set_eval_callback)>(dlsym(RTLD_NEXT, "ggml_backend_sched_set_eval_callback"));
    prior = cb;
    prior_data = data;
    set(sched, observe, nullptr);
}

extern "C" float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    static auto get = reinterpret_cast<decltype(&llama_get_logits_ith)>(dlsym(RTLD_NEXT, "llama_get_logits_ith"));
    static FILE * file = fopen(std::getenv("N29_LOGITS"), "wbx");
    float * logits = get(ctx, i);
    record(file, logits, llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx))));
    return logits;
}
