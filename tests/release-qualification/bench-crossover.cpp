#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static void ck(bool ok) { if (!ok) throw std::runtime_error("check failed"); }
static std::vector<unsigned char> readfile(const char * p) {
    FILE * f = fopen(p, "rb"); ck(f);
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<unsigned char> v(n); ck(fread(v.data(), 1, n, f) == (size_t) n); fclose(f);
    return v;
}

int main() {
    // --- pinned H2D latency for one expert slice (gate+up+down = 1.625 MiB) ---
    {
        const size_t bytes = size_t(512) * 1088 * 2 + size_t(2048) * 288;
        void * hp = nullptr, *dp = nullptr;
        ck(cudaHostAlloc(&hp, bytes, cudaHostAllocDefault) == cudaSuccess);
        ck(cudaMalloc(&dp, bytes) == cudaSuccess);
        memset(hp, 1, bytes);
        cudaStream_t s; ck(cudaStreamCreate(&s) == cudaSuccess);
        cudaEvent_t a, b; ck(cudaEventCreate(&a) == cudaSuccess); ck(cudaEventCreate(&b) == cudaSuccess);
        // cold (first-touch) + warm timings
        for (int trial = 0; trial < 2; ++trial) {
            ck(cudaEventRecord(a, s) == cudaSuccess);
            for (int i = 0; i < 100; ++i) ck(cudaMemcpyAsync(dp, hp, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess);
            ck(cudaEventRecord(b, s) == cudaSuccess);
            ck(cudaEventSynchronize(b) == cudaSuccess);
            float ms = 0; ck(cudaEventElapsedTime(&ms, a, b) == cudaSuccess);
            printf("H2D 1 expert (%.3f MiB) trial%d: %.1f us/expert (%.1f GB/s)\n", bytes / 1048576.0, trial,
                   ms * 10.0f, bytes / (ms / 1000.0f) / 1e9);
        }
        cudaFree(dp); cudaFreeHost(hp);
    }
    ggml_backend_load_all();
    auto gate_b = readfile("/tmp/opencode/expert26-ffn_gate_exps.bin");
    auto up_b   = readfile("/tmp/opencode/expert26-ffn_up_exps.bin");
    auto down_b = readfile("/tmp/opencode/expert26-ffn_down_exps.bin");
    std::mt19937 gen(7);
    std::normal_distribution<float> nd;
    for (const char * devname : {"CPU", "CUDA0"}) {
        auto * dev = ggml_backend_dev_by_name(devname);
        if (!dev) continue;
        auto * backend = ggml_backend_dev_init(dev, nullptr);
        if (!strcmp(devname, "CPU")) ggml_backend_cpu_set_n_threads(backend, 6);
        for (int tokens : {32, 128, 512, 2048}) {
            const int mult = tokens * 8 / 256;
            auto * ctx = ggml_init({1 << 22, nullptr, true});
            auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 1, tokens);
            auto * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ4_XS, 2048, 512, 256);
            auto * up   = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ4_XS, 2048, 512, 256);
            auto * down = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, 512, 2048, 256);
            auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, tokens);
            auto * g = ggml_mul_mat_id(ctx, gate, x, ids);
            auto * u = ggml_mul_mat_id(ctx, up, x, ids);
            auto * h = ggml_mul(ctx, ggml_silu(ctx, g), u);
            auto * out = ggml_mul_mat_id(ctx, down, h, ids);
            auto * graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, out);
            auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend); ck(buf);
            std::vector<float> xf(size_t(2048) * tokens);
            for (auto & v : xf) v = nd(gen) * 0.1f;
            std::vector<int32_t> idv(size_t(8) * tokens);
            std::uniform_int_distribution<int> ed(0, 255);
            for (auto & v : idv) v = ed(gen);
            ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
            ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * 4);
            ggml_backend_tensor_set(gate, gate_b.data(), 0, gate_b.size());
            ggml_backend_tensor_set(up, up_b.data(), 0, up_b.size());
            ggml_backend_tensor_set(down, down_b.data(), 0, down_b.size());
            const int iters = !strcmp(devname, "CPU") ? 5 : 20;
            for (int i = 0; i < 2; ++i) ck(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) ck(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);
            double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters * 1000.0;
            printf("%s tokens=%d (avg mult %d): %.3f ms/layer, %.1f us/expert, %.2f us/row\n",
                   devname, tokens, mult, ms, ms * 1000.0 / 256.0, ms * 1000.0 / (tokens * 8));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        ggml_backend_free(backend);
    }
    return 0;
}
