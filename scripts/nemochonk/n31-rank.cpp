// LD_PRELOAD diagnostic. Record N30's existing readback after its normal fence.
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

static thread_local const float * pending;
static thread_local ggml_backend_t source;

extern "C" void ggml_backend_tensor_get_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    static auto get = reinterpret_cast<decltype(&ggml_backend_tensor_get_async)>(dlsym(RTLD_NEXT, "ggml_backend_tensor_get_async"));
    get(backend, tensor, data, offset, size);
    if (tensor->type == GGML_TYPE_F32 && size == 512 * sizeof(float) && offset == 0 && !std::strncmp(tensor->name, "ffn_moe_logits-", 15)) {
        if (pending) {
            std::abort();
        }
        pending = static_cast<const float *>(data);
        source = backend;
    }
}

extern "C" void ggml_backend_synchronize(ggml_backend_t backend) {
    static auto sync = reinterpret_cast<decltype(&ggml_backend_synchronize)>(dlsym(RTLD_NEXT, "ggml_backend_synchronize"));
    sync(backend);
    if (pending && backend == source) {
        static const char * path = std::getenv("N31_RANK");
        static FILE * file = path ? std::fopen(path, "wbx") : nullptr;
        if (!file || std::fwrite(pending, sizeof(float), 512, file) != 512) {
            std::abort();
        }
        pending = nullptr;
    }
}
