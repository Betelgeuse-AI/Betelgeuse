#include "ggml.h"
#include "ggml-backend.h"
#include <cuda_runtime.h>
#include "strata/kernels/iq_kernels.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <map>
#include <random>
#include <vector>

namespace K = strata::kernels;
static void ck(bool ok) { if (!ok) throw std::runtime_error("check failed"); }
static std::vector<unsigned char> readfile(const char * p) {
    FILE * f = fopen(p, "rb"); ck(f);
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<unsigned char> v(n); ck(fread(v.data(), 1, n, f) == (size_t) n); fclose(f);
    return v;
}

int main() {
    cudaStream_t stream; ck(cudaStreamCreate(&stream) == cudaSuccess);
    cudaEvent_t ea, eb; ck(cudaEventCreate(&ea) == cudaSuccess); ck(cudaEventCreate(&eb) == cudaSuccess);
    auto gate_b = readfile("/tmp/opencode/gsq-blk7-gate.bin");
    auto up_b   = readfile("/tmp/opencode/gsq-blk7-up.bin");
    auto down_b = readfile("/tmp/opencode/gsq-blk7-down.bin");
    const int TOKENS[] = {1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 256, 2048};
    std::mt19937 gen(7);
    std::normal_distribution<float> nd;
    std::uniform_int_distribution<int> ed(0, 255);

    // ---------- ggml FFN (dispatch selected by GSQ_IQ3S_MAXBATCH env in libggml) ----------
    ggml_backend_load_all();
    auto * dev = ggml_backend_dev_by_name("CUDA0"); ck(dev);
    auto * backend = ggml_backend_dev_init(dev, nullptr);
    for (int tokens : TOKENS) {
        auto * ctx = ggml_init({1 << 22, nullptr, true});
        auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 1, tokens);
        auto * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ3_S, 2048, 512, 256);
        auto * up   = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ3_S, 2048, 512, 256);
        auto * down = ggml_new_tensor_3d(ctx, GGML_TYPE_IQ3_S, 512, 2048, 256);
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
        for (auto & v : idv) v = ed(gen);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
        ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * 4);
        ggml_backend_tensor_set(gate, gate_b.data(), 0, gate_b.size());
        ggml_backend_tensor_set(up, up_b.data(), 0, up_b.size());
        ggml_backend_tensor_set(down, down_b.data(), 0, down_b.size());
        const int iters = tokens <= 8 ? 200 : tokens <= 32 ? 100 : tokens <= 64 ? 50 : tokens <= 256 ? 20 : 5;
        for (int i = 0; i < 3; ++i) ck(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) ck(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / iters * 1000.0;
        std::vector<int> uniq(idv.begin(), idv.end());
        std::sort(uniq.begin(), uniq.end()); uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        double gb = (double) uniq.size() * 1351840.0 / (ms / 1000.0) / 1e9;
        printf("GGML  tokens=%4d uniq=%3zu: %8.3f ms/layer %8.2f us/tok %6.1f GB/s\n",
               tokens, uniq.size(), ms, ms * 1000.0 / tokens, gb);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);

    // ---------- strata native_expert_grouped (raw IQ3_S blobs) ----------
    auto L = K::native_expert_layout(21, 21, 2048, 512);
    printf("STRATA layout bytes=%.1f MiB gu_row=%zu d_row=%zu\n", L.bytes / 1048576.0, L.gu_row, L.d_row);
    uint8_t * dpool = nullptr; ck(cudaMalloc(&dpool, (size_t) 256 * L.bytes) == cudaSuccess);
    const size_t gu_exp = size_t(512) * L.gu_row, d_exp = size_t(2048) * L.d_row;
    for (int e = 0; e < 256; ++e) {
        ck(cudaMemcpyAsync(dpool + (size_t) e * L.bytes, gate_b.data() + (size_t) e * gu_exp, gu_exp, cudaMemcpyHostToDevice, stream) == cudaSuccess);
        ck(cudaMemcpyAsync(dpool + (size_t) e * L.bytes + L.up_off, up_b.data() + (size_t) e * gu_exp, gu_exp, cudaMemcpyHostToDevice, stream) == cudaSuccess);
        ck(cudaMemcpyAsync(dpool + (size_t) e * L.bytes + L.down_off, down_b.data() + (size_t) e * d_exp, d_exp, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    }
    ck(cudaStreamSynchronize(stream) == cudaSuccess);
    for (int tokens : TOKENS) {
        std::vector<int32_t> ids(size_t(8) * tokens);
        for (auto & v : ids) v = ed(gen);
        std::map<int, std::vector<int>> byexp;
        for (int t = 0; t < tokens; ++t)
            for (int k = 0; k < 8; ++k) byexp[ids[t * 8 + k]].push_back(t);
        std::vector<unsigned long long> hptr;
        std::vector<int32_t> hstart{0};
        std::vector<int32_t> hdst, htok;
        for (auto & [e, toks] : byexp) {
            hptr.push_back((unsigned long long) (dpool + (size_t) e * L.bytes));
            for (int t : toks) { hdst.push_back((int32_t) hdst.size()); htok.push_back(t); }
            hstart.push_back((int32_t) hdst.size());
        }
        const int G = (int) hptr.size(), NE = (int) hdst.size();
        std::vector<float> xf(size_t(2048) * tokens);
        for (auto & v : xf) v = nd(gen) * 0.1f;
        float * dx = nullptr; void * dxq = nullptr; void * dscr = nullptr; float * dout = nullptr;
        unsigned long long * dptr = nullptr; int32_t * dstart = nullptr; int32_t * dn = nullptr;
        int32_t * ddst = nullptr; int32_t * dtok = nullptr;
        ck(cudaMalloc(&dx, xf.size() * 4) == cudaSuccess);
        ck(cudaMalloc(&dxq, (size_t) tokens * 2048 / 32 * 36) == cudaSuccess);
        ck(cudaMalloc(&dscr, K::native_expert_scratch_bytes(NE, 512)) == cudaSuccess);
        ck(cudaMalloc(&dout, (size_t) NE * 2048 * 4) == cudaSuccess);
        ck(cudaMalloc(&dptr, G * 8) == cudaSuccess);
        ck(cudaMalloc(&dstart, hstart.size() * 4) == cudaSuccess);
        ck(cudaMalloc(&dn, 4) == cudaSuccess);
        ck(cudaMalloc(&ddst, NE * 4) == cudaSuccess);
        ck(cudaMalloc(&dtok, NE * 4) == cudaSuccess);
        ck(cudaMemcpyAsync(dx, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice, stream) == cudaSuccess);
        K::quantize_q8_1_rows(dx, tokens, 2048, dxq, (void *) stream);
        ck(cudaMemcpyAsync(dptr, hptr.data(), G * 8, cudaMemcpyHostToDevice, stream) == cudaSuccess);
        ck(cudaMemcpyAsync(dstart, hstart.data(), hstart.size() * 4, cudaMemcpyHostToDevice, stream) == cudaSuccess);
        ck(cudaMemcpyAsync(dn, &G, 4, cudaMemcpyHostToDevice, stream) == cudaSuccess);
        ck(cudaMemcpyAsync(ddst, hdst.data(), NE * 4, cudaMemcpyHostToDevice, stream) == cudaSuccess);
        ck(cudaMemcpyAsync(dtok, htok.data(), NE * 4, cudaMemcpyHostToDevice, stream) == cudaSuccess);
        ck(cudaStreamSynchronize(stream) == cudaSuccess);
        auto call = [&]() {
            K::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, G, NE, dxq, dscr, dout, (void *) stream, 0);
        };
        const int iters = tokens <= 8 ? 200 : tokens <= 32 ? 100 : tokens <= 64 ? 50 : tokens <= 256 ? 20 : 5;
        for (int i = 0; i < 3; ++i) call();
        ck(cudaStreamSynchronize(stream) == cudaSuccess);
        ck(cudaEventRecord(ea, stream) == cudaSuccess);
        for (int i = 0; i < iters; ++i) call();
        ck(cudaEventRecord(eb, stream) == cudaSuccess);
        ck(cudaStreamSynchronize(stream) == cudaSuccess);
        float ms = 0; ck(cudaEventElapsedTime(&ms, ea, eb) == cudaSuccess); ms /= iters;
        double gb = (double) G * (double) L.bytes / (ms / 1000.0) / 1e9;
        printf("STRATA tokens=%4d uniq=%3d: %8.3f ms/layer %8.2f us/tok %6.1f GB/s\n",
               tokens, G, ms, ms * 1000.0 / tokens, gb);
        cudaFree(dx); cudaFree(dxq); cudaFree(dscr); cudaFree(dout);
        cudaFree(dptr); cudaFree(dstart); cudaFree(dn); cudaFree(ddst); cudaFree(dtok);
    }
    printf("DONE\n");
    return 0;
}
