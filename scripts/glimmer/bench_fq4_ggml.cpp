// Microbenchmark comparing actual ggml-cuda FQ4_G256 vs Q4_1 vs Q4_K vs Q4_0
// on real Muse-Glimmer-1.5-30B-INT4 layer shapes (MMVQ decode + batched prefill).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

struct shape_spec {
    const char * name;
    int64_t K;
    int64_t N;
};

static double bench_op(ggml_backend_t be, ggml_type wtype, int64_t K, int64_t N, int64_t B, int reps) {
    ggml_init_params gp = { 8 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * tw = ggml_new_tensor_2d(ctx, wtype, K, N);
    ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, B);
    ggml_tensor * ty = ggml_mul_mat(ctx, tw, tx);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ty);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_buffer_clear(buf, 0);

    for (int i = 0; i < 4; ++i) ggml_backend_graph_compute(be, gf);
    ggml_backend_synchronize(be);

    std::vector<double> us(reps);
    for (int i = 0; i < reps; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(be, gf);
        ggml_backend_synchronize(be);
        auto t1 = std::chrono::steady_clock::now();
        us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    std::sort(us.begin(), us.end());
    double med = us[reps / 2];
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return med;
}

int main() {
    ggml_backend_t cuda = ggml_backend_cuda_init(0);
    if (!cuda) { fprintf(stderr, "no CUDA backend\n"); return 1; }

    const shape_spec shapes[] = {
        { "mlp_gate_up", 6656, 19968 },
        { "mlp_down",   19968,  6656 },
        { "attn_q_gate", 6656,  4096 },
        { "lm_head",     6656, 202048 },
    };
    const ggml_type types[] = { GGML_TYPE_FQ4_G256, GGML_TYPE_Q4_1, GGML_TYPE_Q4_K, GGML_TYPE_Q4_0 };
    const int64_t batches[] = { 1, 4, 16, 128, 512 };

    printf("{\n  \"benchmarks\": [\n");
    bool first = true;
    for (const auto & s : shapes) {
        for (ggml_type t : types) {
            size_t wbytes = (size_t) s.N * ggml_row_size(t, s.K);
            for (int64_t b : batches) {
                if (strcmp(s.name, "lm_head") == 0 && b > 16) continue;
                int reps = b >= 128 ? 10 : 25;
                double med_us = bench_op(cuda, t, s.K, s.N, b, reps);
                double eff_gbs = (double) wbytes / (med_us * 1e3);
                double tflops = (2.0 * (double) s.K * (double) s.N * (double) b) / (med_us * 1e6);
                if (!first) printf(",\n");
                first = false;
                printf("    {\"shape\":\"%s\",\"K\":%ld,\"N\":%ld,\"type\":\"%s\",\"batch\":%ld,\"w_bytes\":%zu,\"med_us\":%.2f,\"w_bw_gb_s\":%.2f,\"tflops\":%.3f}",
                       s.name, (long) s.K, (long) s.N, ggml_type_name(t), (long) b, wbytes, med_us, eff_gbs, tflops);
                fprintf(stderr, "  %-11s %-9s b=%3ld: %8.1f us  w_bw=%6.1f GB/s  %6.2f TFLOPS  (%.1f MiB)\n",
                        s.name, ggml_type_name(t), (long) b, med_us, eff_gbs, tflops, wbytes / 1048576.0);
            }
        }
    }
    printf("\n  ]\n}\n");
    ggml_backend_free(cuda);
    return 0;
}
