#include "ggml.h"
#include "ggml-backend.h"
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
static void dump(ggml_backend_t be, ggml_tensor * t, const char * name) {
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
    double s = 0, mx = 0; int bad = 0;
    for (float x : v) { s += x; mx = std::max(mx, (double) std::fabs(x)); if (!std::isfinite(x)) bad++; }
    printf("%s sum=%.6f maxabs=%.6f first=%.6f,%0.6f bad=%d\n", name, s, mx, v[0], v.size() > 1 ? v[1] : 0.0f, bad);
}
int main(int argc, char ** argv) {
    ggml_backend_load_all();
    auto gate_b = readfile("/tmp/opencode/gsq-blk7-gate.bin");
    auto up_b   = readfile("/tmp/opencode/gsq-blk7-up.bin");
    auto down_b = readfile("/tmp/opencode/gsq-blk7-down.bin");
    auto * dev = ggml_backend_dev_by_name(argc > 1 ? argv[1] : "CUDA0"); ck(dev);
    auto * backend = ggml_backend_dev_init(dev, nullptr);
    std::mt19937 gen(7);
    std::normal_distribution<float> nd;
    for (int tokens : {1, 2, 3, 4, 5, 6, 7, 8}) {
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
        std::uniform_int_distribution<int> ed(0, 255);
        for (auto & v : idv) v = ed(gen);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
        ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * 4);
        ggml_backend_tensor_set(gate, gate_b.data(), 0, gate_b.size());
        ggml_backend_tensor_set(up, up_b.data(), 0, up_b.size());
        ggml_backend_tensor_set(down, down_b.data(), 0, down_b.size());
        ck(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        printf("tokens=%d\n", tokens);
        dump(backend, g, " gate");
        dump(backend, u, " up  ");
        dump(backend, h, " h   ");
        dump(backend, out, " out ");
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    return 0;
}
