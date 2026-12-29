// Diagnostic for a single-slot native Nano run. Reuse Sentinel's existing sync, not a graph callback.
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>

static thread_local const float * logits;
static thread_local float input[3072];
static thread_local ggml_backend_t source;

extern "C" void ggml_backend_tensor_get_async(ggml_backend_t backend, const ggml_tensor * t, void * data, size_t offset, size_t size) {
    static auto get = reinterpret_cast<decltype(&ggml_backend_tensor_get_async)>(dlsym(RTLD_NEXT, "ggml_backend_tensor_get_async"));
    get(backend, t, data, offset, size);
    if (size == 512*sizeof(float) && offset == 0 && t->type == GGML_TYPE_F32 && !std::strncmp(t->name, "ffn_moe_logits-", 15)) {
        const auto * x = t->src[t->op == GGML_OP_MUL_MAT ? 1 : 0];
        if (logits || !x || x->ne[0] != 3072 || x->ne[1] != 1 || x->type != GGML_TYPE_F32 || !x->buffer) {
            std::abort();
        }
        get(backend, x, input, 0, sizeof(input));
        logits = static_cast<const float *>(data);
        source = backend;
    }
}

extern "C" void ggml_backend_synchronize(ggml_backend_t backend) {
    static auto sync = reinterpret_cast<decltype(&ggml_backend_synchronize)>(dlsym(RTLD_NEXT, "ggml_backend_synchronize"));
    sync(backend);
    if (logits && source == backend) {
        static const char * path = std::getenv("N31_RANK");
        static FILE * fp = path ? std::fopen(path, "wbx") : nullptr;
        struct timespec ts;
        if (!fp || clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
            std::abort();
        }
        const uint64_t ns = uint64_t(ts.tv_sec)*1000000000 + ts.tv_nsec;
        if (std::fwrite(&ns, sizeof(ns), 1, fp) != 1 || std::fwrite(logits, sizeof(float), 512, fp) != 512 ||
            std::fwrite(input, sizeof(float), 3072, fp) != 3072) {
            std::abort();
        }
        logits = nullptr;
    }
}
