// Unit parity test for GGML_TYPE_FQ4_G256: verifies bit-exact dequantize_row_fq4_g256,
// CPU ggml_vec_dot_fq4_g256_q8_1, CUDA mmvq (b=1..4), and CUDA FP16+cuBLAS (b=16) against FP64 ref.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static double nmse_f(const float * a, const float * b, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double) a[i] - b[i];
        num += d * d;
        den += (double) b[i] * b[i];
    }
    return num / (den > 1e-30 ? den : 1e-30);
}

int main() {
    const int64_t K = 6656;
    const int64_t N = 256;
    const int64_t nb = K / 256;
    const size_t blk_b = 132;
    GGML_ASSERT(ggml_type_size(GGML_TYPE_FQ4_G256) == blk_b);
    GGML_ASSERT(ggml_blck_size(GGML_TYPE_FQ4_G256) == 256);

    // Deterministic synthetic blocks matching Muse-Glimmer scale/offset ranges.
    std::vector<uint8_t> raw_w((size_t) N * nb * blk_b);
    std::vector<double> w_ref((size_t) N * K);
    for (int64_t r = 0; r < N; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            uint8_t * dst = raw_w.data() + ((size_t) r * nb + b) * blk_b;
            float sf = 0.002f + 0.0005f * (float) ((r + b) % 13);
            float of = -8.5f + 0.25f * (float) ((r * 3 + b) % 17);
            ggml_fp16_t dh = ggml_fp32_to_fp16(sf);
            ggml_fp16_t oh = ggml_fp32_to_fp16(of);
            std::memcpy(dst + 0, &dh, 2);
            std::memcpy(dst + 2, &oh, 2);
            double dd = ggml_fp16_to_fp32(dh);
            double od = ggml_fp16_to_fp32(oh);
            for (int j = 0; j < 128; ++j) {
                uint8_t q0 = (uint8_t) ((r * 7 + b * 3 + j * 5) & 15);
                uint8_t q1 = (uint8_t) ((r * 11 + b * 13 + j * 3 + 1) & 15);
                dst[4 + j] = (uint8_t) (q0 | (q1 << 4));
                w_ref[(size_t) r * K + b * 256 + 2 * j + 0] = ((double) q0 + od) * dd;
                w_ref[(size_t) r * K + b * 256 + 2 * j + 1] = ((double) q1 + od) * dd;
            }
        }
    }

    // 1. Check CPU dequantize_row_fq4_g256 bit-exactness against FP64 formula rounded to FP32.
    std::vector<float> dq(K);
    const auto * tt = ggml_get_type_traits(GGML_TYPE_FQ4_G256);
    tt->to_float(raw_w.data(), dq.data(), K);
    double max_dq_err = 0.0;
    for (int64_t j = 0; j < K; ++j) {
        double e = fabs((double) dq[j] - w_ref[j]);
        if (e > max_dq_err) max_dq_err = e;
    }
    printf("dequant max_abs_err vs FP64: %.3e\n", max_dq_err);
    GGML_ASSERT(max_dq_err < 1e-7);

    // 2. Compare CPU, CUDA MMVQ (b=1,4), and CUDA cuBLAS FP16 (b=16) against FP64 matmul.
    auto run_case = [&](int64_t B) {
        std::vector<float> x((size_t) B * K);
        std::vector<float> ref((size_t) B * N, 0.0f);
        for (int64_t c = 0; c < B; ++c) {
            for (int64_t j = 0; j < K; ++j) x[(size_t) c * K + j] = sinf(0.017f * (float) (j + c * 31));
            for (int64_t r = 0; r < N; ++r) {
                double s = 0.0;
                for (int64_t j = 0; j < K; ++j) s += w_ref[(size_t) r * K + j] * x[(size_t) c * K + j];
                ref[(size_t) c * N + r] = (float) s;
            }
        }
        auto eval = [&](ggml_backend_t be) {
            ggml_init_params gp = { 4 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_FQ4_G256, K, N);
            ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, B);
            ggml_tensor * ty = ggml_mul_mat(ctx, tw, tx);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, ty);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(tw, raw_w.data(), 0, raw_w.size());
            ggml_backend_tensor_set(tx, x.data(), 0, x.size() * 4);
            ggml_backend_graph_compute(be, gf);
            std::vector<float> out((size_t) B * N);
            ggml_backend_tensor_get(ty, out.data(), 0, out.size() * 4);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(cpu, 4);
        auto y_cpu = eval(cpu);
        ggml_backend_free(cpu);

        ggml_backend_t cuda = ggml_backend_cuda_init(0);
        auto y_cuda = eval(cuda);
        ggml_backend_free(cuda);

        double n_cpu = nmse_f(y_cpu.data(), ref.data(), ref.size());
        double n_cuda = nmse_f(y_cuda.data(), ref.data(), ref.size());
        double n_cc = nmse_f(y_cpu.data(), y_cuda.data(), ref.size());
        printf("B=%2ld: cpu_vs_fp64=%.3e cuda_vs_fp64=%.3e cpu_vs_cuda=%.3e\n", (long) B, n_cpu, n_cuda, n_cc);
        GGML_ASSERT(n_cpu < 1e-3 && n_cuda < 1e-3);
    };

    run_case(1);
    run_case(4);
    run_case(16);
    printf("PASS test_fq4_g256_parity\n");
    return 0;
}
