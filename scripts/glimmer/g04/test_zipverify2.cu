#include "zip_verify.cuh"
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

using namespace g02e;
using namespace g03;
using namespace g04;

static float time_ms(int reps, std::function<void()> fn) {
    cudaEvent_t a, b;
    CU(cudaEventCreate(&a)); CU(cudaEventCreate(&b));
    fn(); fn(); CU(cudaDeviceSynchronize());
    CU(cudaEventRecord(a));
    for (int i = 0; i < reps; ++i) fn();
    CU(cudaEventRecord(b)); CU(cudaEventSynchronize(b));
    float ms = 0; CU(cudaEventElapsedTime(&ms, a, b));
    CU(cudaEventDestroy(a)); CU(cudaEventDestroy(b));
    return ms / reps;
}

int main() {
    auto * model = open_model("/home/zyxciss/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf", false, false);
    init_mt_codec();
    int b2 = 0, b4 = 0, sk2 = 0, sk4 = 0;
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b2, zip_verify_fused<16, 2, false>, 64, 0));
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b4, zip_verify_fused<16, 4, false>, 128, 0));
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&sk2, zip_verify_splitk<16, 2, 4>, 64, 0));
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&sk4, zip_verify_splitk<16, 4, 2>, 128, 0));
    printf("occ blocks/SM: f_w2=%d f_w4=%d sk2_4=%d sk4_2=%d\n", b2, b4, sk2, sk4);

    const char * names[] = { "blk.0.attn_q.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight" };
    for (const char * nm : names) {
        ggml_tensor * t = nullptr;
        for (const auto & item : llama_internal_get_tensor_map(model)) if (item.first == nm) { t = item.second; break; }
        GGML_ASSERT(t);
        const int rows = int(t->ne[1]), k = int(t->ne[0]), kg = k / 256, groups = rows * kg;
        block * raw; u32 * scratch, * packed, * cursor;
        CU(cudaMalloc(&raw, size_t(groups) * sizeof(block)));
        CU(cudaMalloc(&scratch, size_t(groups / 32) * (1 + MT::hdr_f + 256 + MT::max_words) * 4));
        CU(cudaMalloc(&cursor, 4));
        CU(cudaMemcpy(raw, t->data, size_t(groups) * sizeof(block), cudaMemcpyHostToDevice));
        size_t pbytes = encode_mt(raw, scratch, groups, cursor, k);
        CU(cudaMalloc(&packed, pbytes));
        CU(cudaMemcpy(packed, scratch, pbytes, cudaMemcpyDeviceToDevice));
        CU(cudaFree(raw)); CU(cudaFree(scratch)); CU(cudaFree(cursor));

        uint4 * panel; half2 * meta; float * parts, * sparts, * y_ref, * y_new, * x_dev; activation * q_dev;
        CU(cudaMalloc(&panel, size_t(std::min(rows, chunk_rows)) * kg * 128));
        CU(cudaMalloc(&meta, size_t(std::min(rows, chunk_rows)) * kg * sizeof(half2)));
        CU(cudaMalloc(&parts, size_t(std::min(rows, chunk_rows)) * kg * 16 * sizeof(float)));
        CU(cudaMalloc(&sparts, size_t(rows) * 16 * 4 * sizeof(float)));
        CU(cudaMalloc(&y_ref, size_t(16) * rows * sizeof(float)));
        CU(cudaMalloc(&y_new, size_t(16) * rows * sizeof(float)));
        CU(cudaMalloc(&x_dev, size_t(16) * k * sizeof(float)));
        CU(cudaMalloc(&q_dev, size_t(16) * kg * 8 * sizeof(activation)));
        std::mt19937 rng(42); std::normal_distribution<float> dist(0.f, 0.25f);
        std::vector<float> xh(size_t(16) * k); for (float & v : xh) v = dist(rng);
        CU(cudaMemcpy(x_dev, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice));

        for (int batch : { 6, 10, 16 }) {
            quantize<<<batch * kg, 256>>>(x_dev, q_dev, batch * k);
            auto run_ref = [&]() {
                for (int r0 = 0; r0 < rows; r0 += chunk_rows) {
                    int nr = std::min(chunk_rows, rows - r0);
                    unpack_mt_s8panel(packed, panel, meta, r0, nr, k, 0);
                    verify_mm<16, true><<<dim3(nr / 64, (batch + 15) / 16, kg), 128>>>(panel, meta, q_dev, parts, kg, batch, nr);
                    finish_mm<<<dim3((nr + 127) / 128, batch), 128>>>(parts, y_ref + r0, nr, kg, rows);
                }
            };
            auto run_f4 = [&]() { if (batch <= 8) launch_zip_verify<8, 4>(packed, q_dev, y_new, rows, k, batch, rows, 0); else launch_zip_verify<16, 4>(packed, q_dev, y_new, rows, k, batch, rows, 0); };
            auto run_sk24 = [&]() { if (batch <= 8) launch_zip_verify_sk<8, 2, 4>(packed, q_dev, sparts, y_new, rows, k, batch, rows, 0); else launch_zip_verify_sk<16, 2, 4>(packed, q_dev, sparts, y_new, rows, k, batch, rows, 0); };
            auto run_sk42 = [&]() { if (batch <= 8) launch_zip_verify_sk<8, 4, 2>(packed, q_dev, sparts, y_new, rows, k, batch, rows, 0); else launch_zip_verify_sk<16, 4, 2>(packed, q_dev, sparts, y_new, rows, k, batch, rows, 0); };
            auto run_sk22 = [&]() { if (batch <= 8) launch_zip_verify_sk<8, 2, 2>(packed, q_dev, sparts, y_new, rows, k, batch, rows, 0); else launch_zip_verify_sk<16, 2, 2>(packed, q_dev, sparts, y_new, rows, k, batch, rows, 0); };
            auto run_sk14 = [&]() { if (batch <= 8) launch_zip_verify_sk<8, 1, 4>(packed, q_dev, sparts, y_new, rows, k, batch, rows, 0); else launch_zip_verify_sk<16, 1, 4>(packed, q_dev, sparts, y_new, rows, k, batch, rows, 0); };
            run_ref(); run_sk24();
            std::vector<float> hr(size_t(batch) * rows), hn(size_t(batch) * rows);
            CU(cudaMemcpy(hr.data(), y_ref, hr.size() * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(hn.data(), y_new, hn.size() * 4, cudaMemcpyDeviceToHost));
            double maxd = 0; for (size_t i = 0; i < hr.size(); ++i) maxd = std::max(maxd, std::abs(double(hr[i]) - double(hn[i])));
            float t_ref = time_ms(30, run_ref) * 1000.f;
            float t_f4 = time_ms(30, run_f4) * 1000.f;
            float t_sk24 = time_ms(30, run_sk24) * 1000.f;
            float t_sk42 = time_ms(30, run_sk42) * 1000.f;
            float t_sk22 = time_ms(30, run_sk22) * 1000.f;
            float t_sk14 = time_ms(30, run_sk14) * 1000.f;
            float best = std::min({t_f4, t_sk24, t_sk42, t_sk22, t_sk14});
            printf("%-21s B=%2d ref=%5.1f  f4=%5.1f  sk24=%5.1f  sk42=%5.1f  sk22=%5.1f  sk14=%5.1f  best=%.1f (%.1f GB/s, %.2fx) maxd=%.1e\n",
                   nm, batch, t_ref, t_f4, t_sk24, t_sk42, t_sk22, t_sk14, best, (pbytes / 1e9) / (best / 1e6), t_ref / best, maxd);
        }
        CU(cudaFree(packed)); CU(cudaFree(panel)); CU(cudaFree(meta)); CU(cudaFree(parts)); CU(cudaFree(sparts));
        CU(cudaFree(y_ref)); CU(cudaFree(y_new)); CU(cudaFree(x_dev)); CU(cudaFree(q_dev));
    }
    llama_model_free(model); llama_backend_free();
}
