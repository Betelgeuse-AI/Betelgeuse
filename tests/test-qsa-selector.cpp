#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("component assertion failed");
}

static ggml_cgraph * graph(ggml_context * ctx, ggml_tensor * result) {
    auto * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, result);
    return g;
}

template<typename T>
static std::vector<T> read_tensor(ggml_tensor * t) {
    std::vector<T> result(ggml_nbytes(t)/sizeof(T));
    ggml_backend_tensor_get(t, result.data(), 0, ggml_nbytes(t));
    return result;
}

static int test_selector(ggml_backend_t backend, int pools, int rows, int mode, bool compact_k = false) {
    const int cells = pools*4;
    const int k_rows = compact_k ? pools + 17 : cells;
    const int top = std::min(pools, 512);
    auto * ctx = ggml_init({4 << 20, nullptr, true});
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 4, rows);
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, rows);
    auto * k = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 128, k_rows);
    auto * maps = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, pools);
    auto * members = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, pools);
    auto * tails = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, rows);
    auto * spans = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, rows);
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, pools, rows);
    auto * dense_k = ggml_reshape_3d(ctx, ggml_get_rows(ctx, k, maps), 128, 1, pools);
    auto * scores = ggml_lightning_indexer(ctx, q, dense_k, w, mask);
    auto * top_k = ggml_top_k(ctx, scores, top);
    auto * compact = ggml_lightning_indexer_qsa(ctx, q, k, w, spans, maps, members, tails, cells);
    auto * g_dense = graph(ctx, top_k);
    auto * g_compact = graph(ctx, compact);
    if (!ggml_backend_supports_op(backend, compact)) {
        ggml_free(ctx);
        return -1;
    }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buf != nullptr);
    std::mt19937 gen(42);
    std::normal_distribution<float> normal;
    std::vector<float> qf(128*4*rows), kf(128*k_rows), wf(4*rows, 1/std::sqrt(128.0f));
    for (auto & x : qf) x = normal(gen);
    for (auto & x : kf) x = mode == 1 ? 0 : normal(gen);
    if (mode == 2) {
        std::fill(qf.begin(), qf.end(), INFINITY);
        std::fill(kf.begin(), kf.begin() + 128*k_rows/2, 1.0f);
    }
    if (mode == 3) {
        std::fill(kf.begin(), kf.end(), 0.0f);
        std::fill(kf.end() - 4*128, kf.end(), 1.0f);
        std::fill(qf.begin(), qf.end(), 1.0f);
    }
    std::vector<unsigned char> q4(ggml_nbytes(k));
    ggml_quantize_chunk(GGML_TYPE_Q4_0, kf.data(), q4.data(), 0, k_rows, 128, nullptr);
    std::vector<int32_t> ordered(cells), reps(pools), kslots(k_rows), tail(rows*3), limits(rows*2);
    std::iota(ordered.begin(), ordered.end(), 0);
    std::iota(kslots.begin(), kslots.end(), 0);
    if (mode == 0) std::shuffle(ordered.begin(), ordered.end(), gen);
    if (compact_k) {
        std::shuffle(kslots.begin(), kslots.end(), gen);
        for (int i = 0; i < pools; ++i) reps[i] = kslots[i];
    } else {
        for (int i = 0; i < pools; ++i) reps[i] = ordered[4*i + 3];
    }
    std::vector<ggml_fp16_t> m(rows*pools, ggml_fp32_to_fp16(-INFINITY));
    for (int i = 0; i < rows; ++i) {
        int begin = 0;
        if (mode == 0 && i%4 == 1) begin = pools/2;
        int end = mode != 0 || i%5 == 0 ? pools : begin + (pools - begin)*i/rows;
        if (mode == 0 && i%7 == 3) end = begin;
        limits[2*i] = begin;
        limits[2*i + 1] = end;
        std::fill(m.begin() + i*pools + begin, m.begin() + i*pools + end, ggml_fp32_to_fp16(0));
        tail[i*3] = mode == 0 ? ordered[4*std::min(end, pools - 1)] : cells;
        tail[i*3 + 1] = tail[i*3];
        tail[i*3 + 2] = cells;
    }
    ggml_backend_tensor_set(q, qf.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, q4.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(w, wf.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(maps, reps.data(), 0, ggml_nbytes(maps));
    ggml_backend_tensor_set(members, ordered.data(), 0, ggml_nbytes(members));
    ggml_backend_tensor_set(tails, tail.data(), 0, ggml_nbytes(tails));
    ggml_backend_tensor_set(spans, limits.data(), 0, ggml_nbytes(spans));
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    check(ggml_backend_graph_compute(backend, g_dense) == GGML_STATUS_SUCCESS);
    check(ggml_backend_graph_compute(backend, g_compact) == GGML_STATUS_SUCCESS);
    const auto pick = read_tensor<int>(top_k);
    const auto ref_score = read_tensor<float>(scores);
    const auto sparse = read_tensor<int>(compact);
    int mismatches = 0;
    for (int row = 0; row < rows; ++row) {
        std::vector<int> expected, got;
        for (int i = 0; i < top; ++i) {
            const int p = pick[row*top + i];
            check(p >= 0 && p < pools);
            if (ref_score[row*pools + p] > -INFINITY) {
                expected.insert(expected.end(), ordered.begin() + 4*p, ordered.begin() + 4*p + 4);
            }
        }
        for (int i = 0; i < 3; ++i) if (tail[3*row + i] < cells) expected.push_back(tail[3*row + i]);
        std::sort(expected.begin(), expected.end());
        expected.erase(std::unique(expected.begin(), expected.end()), expected.end());
        for (int i = 0; i < compact->ne[0]; ++i) {
            const auto selected = sparse[row*compact->ne[0] + i];
            if (selected >= 0) got.push_back(selected);
        }
        mismatches += expected != got;
    }
    if (mismatches) {
        fprintf(stderr, "selector pools=%d queries=%d mode=%d mismatched_rows=%d\n", pools, rows, mode, mismatches);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return mismatches;
}

int main() {
    ggml_backend_load_all();
    auto * dev = ggml_backend_dev_by_name("CUDA0");
    if (!dev) {
        return 77;
    }
    auto * backend = ggml_backend_dev_init(dev, nullptr);
    check(backend != nullptr);
    int mismatches = 0;
    int checked = 0;
    for (int pools : {64, 512, 576, 1024, 1088, 4096, 4160}) {
        for (int queries : {1, 2, 7, 8, 64, 73}) {
            for (int mode = 0; mode < 4; ++mode) {
                for (bool compact_k : {false, true}) {
                    const int result = test_selector(backend, pools, queries, mode, compact_k);
                    if (result >= 0) {
                        mismatches += result;
                        checked += queries;
                    }
                }
            }
        }
    }
    printf("qsa_selector checked_rows=%d mismatched_rows=%d\n", checked, mismatches);
    ggml_backend_free(backend);
    return checked == 0 ? 77 : mismatches != 0;
}
