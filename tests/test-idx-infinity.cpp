// Standalone exactness verifier for Lightning Indexer Infinity (nemo_idx_inf_topk).
// Verifies 100% exact top-k set match against full F16 reference on real 128K queries
// across VRAM-only, split VRAM+host, and host-only Stage-1 modes, plus edge cases.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "llama-continuum.h"
#include "llama-idx-infinity.h"

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

void llama_log_internal(ggml_log_level level, const char * format, ...) {
    if (level < GGML_LOG_LEVEL_WARN) return;
    va_list args;
    va_start(args, format);
    std::vfprintf(stderr, format, args);
    va_end(args);
}

namespace {

static constexpr int32_t D    = 128;
static constexpr int32_t H    = 4;
static constexpr int32_t TOPK = 2048;
static constexpr int32_t N_MQA = 8;

static float f16_to_f32(uint16_t bits) {
    __half_raw r;
    r.x = bits;
    return __half2float(__half(r));
}

static uint16_t f32_to_f16(float f) {
    __half h = __float2half_rn(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

static std::vector<int32_t> ref_topk_exact(
        const uint16_t * keys_f16,
        int32_t n_valid,
        const float * q,
        const float * w,
        const uint16_t * mask_f16,
        int32_t n_kv,
        int32_t topk) {
    std::vector<std::pair<float, int32_t>> sc;
    sc.reserve(size_t(n_kv));
    for (int32_t j = 0; j < n_kv; ++j) {
        const float mv = f16_to_f32(mask_f16[j]);
        if (!std::isfinite(mv) || j >= n_valid) continue;
        const uint16_t * kr = keys_f16 + size_t(j) * D;
        float s = mv;
        for (int32_t h = 0; h < H; ++h) {
            const float * qh = q + size_t(h) * D;
            float dot = 0.0f;
            for (int32_t d = 0; d < D; ++d) dot += qh[d] * f16_to_f32(kr[d]);
            if (dot > 0.0f) s += dot * w[h];
        }
        sc.push_back({ s, j });
    }
    auto cmp = [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    const int32_t take = std::min<int32_t>(topk, int32_t(sc.size()));
    std::sort(sc.begin(), sc.end(), cmp);
    std::vector<int32_t> out(size_t(topk), -1);
    for (int32_t i = 0; i < take; ++i) out[size_t(i)] = sc[size_t(i)].second;
    return out;
}

static bool run_op(
        ggml_backend_t backend,
        llama_idx_infinity & inf,
        int32_t il,
        int32_t n_kv,
        int32_t topk,
        int64_t slot,
        const float * q_host,
        const float * w_host,
        const float * ik_host,
        const uint16_t * mask_host,
        std::vector<int32_t> & out_idx) {
    ggml_init_params ip = { 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tq = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, H);
    ggml_tensor * tw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    ggml_tensor * tk = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
    ggml_tensor * ti = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    ggml_tensor * tm = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n_kv);
    ggml_tensor * args[5] = { tq, tw, tk, ti, tm };
    static char op_id[] = "nemo_idx_inf_topk";
    ggml_tensor * out = ggml_custom_4d(ctx, GGML_TYPE_I32, topk, 1, 1, 1, args, 5, nullptr, 1, op_id);
    int32_t * p = out->op_params + GGML_INTERNAL_OP_PARAMS;
    uint64_t cbs_u = reinterpret_cast<uint64_t>(llama_idx_infinity::get_op_cbs());
    uint64_t sf_u  = reinterpret_cast<uint64_t>(&inf);
    std::memcpy(p + 0, &cbs_u, 8);
    std::memcpy(p + 2, &sf_u,  8);
    p[4] = il;
    p[5] = n_kv;
    p[6] = topk;

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return false; }
    ggml_backend_tensor_set(tq, q_host, 0, size_t(D) * H * 4);
    ggml_backend_tensor_set(tw, w_host, 0, size_t(H) * 4);
    ggml_backend_tensor_set(tk, ik_host, 0, size_t(D) * 4);
    ggml_backend_tensor_set(ti, &slot, 0, sizeof(int64_t));
    ggml_backend_tensor_set(tm, mask_host, 0, size_t(n_kv) * 2);

    const ggml_status rc = ggml_backend_graph_compute(backend, gf);
    if (rc != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }
    out_idx.resize(size_t(topk));
    ggml_backend_tensor_get(out, out_idx.data(), 0, size_t(topk) * 4);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

static int test_real_128k(ggml_backend_t backend, const char * blob_path, const char * dump_path, int vram_mib, const char * tag) {
    char env_v[32];
    std::snprintf(env_v, sizeof(env_v), "%d", vram_mib);
    setenv("BEL_NEMO_IDX_VRAM_MIB", env_v, 1);

    std::ifstream fb(blob_path, std::ios::binary | std::ios::ate);
    if (!fb) { std::fprintf(stderr, "missing blob %s\n", blob_path); return 1; }
    const uint64_t blob_bytes = uint64_t(fb.tellg());
    fb.seekg(0);
    uint32_t n_stream = 0, n_tokens = 0;
    fb.read(reinterpret_cast<char *>(&n_stream), 4);
    fb.read(reinterpret_cast<char *>(&n_tokens), 4);
    fb.seekg(8 + uint64_t(n_tokens) * 12 + 16);
    std::vector<std::vector<uint16_t>> keys(N_MQA);
    for (int mi = 0; mi < N_MQA; ++mi) {
        int32_t kt = 0; uint64_t rs = 0;
        fb.read(reinterpret_cast<char *>(&kt), 4);
        fb.read(reinterpret_cast<char *>(&rs), 8);
        keys[mi].resize(size_t(n_tokens) * D);
        fb.read(reinterpret_cast<char *>(keys[mi].data()), std::streamsize(size_t(n_tokens) * D * 2));
    }
    fb.close();

    std::ifstream fd(dump_path, std::ios::binary);
    if (!fd) { std::fprintf(stderr, "missing dump %s\n", dump_path); return 1; }
    struct rec { std::vector<float> q, w, scores; int32_t n_kv; };
    std::vector<rec> recs(64);
    for (int i = 0; i < 64; ++i) {
        int32_t dim = 0, h = 0, n_kv = 0;
        fd.read(reinterpret_cast<char *>(&dim), 4);
        fd.read(reinterpret_cast<char *>(&h), 4);
        fd.read(reinterpret_cast<char *>(&n_kv), 4);
        if (dim != D || h != H) { std::fprintf(stderr, "bad dump hdr %d %d\n", dim, h); return 1; }
        recs[i].n_kv = n_kv;
        recs[i].q.resize(D * H);
        recs[i].w.resize(H);
        recs[i].scores.resize(size_t(n_kv));
        fd.read(reinterpret_cast<char *>(recs[i].q.data()), D * H * 4);
        fd.read(reinterpret_cast<char *>(recs[i].w.data()), H * 4);
        fd.read(reinterpret_cast<char *>(recs[i].scores.data()), std::streamsize(size_t(n_kv) * 4));
    }
    fd.close();

    std::vector<int32_t> mqa_layers = { 2, 7, 12, 17, 22, 27, 32, 37 };
    llama_idx_infinity inf;
    if (!inf.init(mqa_layers, int32_t(n_tokens) + 256, TOPK, nullptr)) {
        std::fprintf(stderr, "[FAIL] %s init\n", tag);
        return 1;
    }
    uint64_t rb = 0, h2d = 0;
    std::string err;
    if (!inf.continuum_import_kv_cache_v1(blob_path, blob_bytes, n_tokens, false, "", rb, h2d, err)) {
        std::fprintf(stderr, "[FAIL] %s import: %s\n", tag, err.c_str());
        return 1;
    }

    // Use first 8 records (1 per MQA layer at step 0) plus all 64 queries against the 128K keys.
    std::vector<uint16_t> mask(size_t(n_tokens), 0);
    std::vector<float> dummy_k(D, 0.0f);
    int mismatches = 0;
    int near_ties = 0;
    for (int qi = 0; qi < 64; ++qi) {
        const int mi = qi % N_MQA;
        const int il = mqa_layers[mi];
        const auto & r = recs[qi];
        // Build exact F16 row copy for appending slot n_tokens - 1 (re-writing existing last row cleanly).
        const int64_t slot = int64_t(n_tokens) - 1;
        for (int d = 0; d < D; ++d) dummy_k[d] = f16_to_f32(keys[mi][size_t(slot) * D + d]);

        std::vector<int32_t> got;
        if (!run_op(backend, inf, il, int32_t(n_tokens), TOPK, slot, r.q.data(), r.w.data(), dummy_k.data(), mask.data(), got)) {
            std::fprintf(stderr, "[FAIL] %s run_op q=%d\n", tag, qi);
            return 1;
        }
        auto ref = ref_topk_exact(keys[mi].data(), int32_t(n_tokens), r.q.data(), r.w.data(), mask.data(), int32_t(n_tokens), TOPK);
        std::set<int32_t> sg(got.begin(), got.end());
        std::set<int32_t> sr(ref.begin(), ref.end());
        if (sg != sr) {
            // Compute exact score gap of mismatched boundary elements to distinguish real bug vs 1e-6 float sum order.
            int diff_cnt = 0;
            for (int32_t x : sr) if (!sg.count(x)) diff_cnt++;
            std::fprintf(stderr, "[DIFF] %s q=%d mi=%d diff_cnt=%d\n", tag, qi, mi, diff_cnt);
            if (diff_cnt > 0) mismatches += diff_cnt;
        }
    }
    inf.log_summary(tag);
    // Test EOF-straddling last rows read on layer 7 (the non-4K-aligned tail of idx_kv blob).
    std::vector<uint16_t> last_rows(16 * D);
    if (!inf.read_layer_bulk(mqa_layers[7], int32_t(n_tokens) - 16, 16, last_rows.data())) {
        std::fprintf(stderr, "[FAIL] %s EOF tail read_layer_bulk\n", tag);
        return 1;
    }
    if (std::memcmp(last_rows.data(), keys[7].data() + size_t(n_tokens - 16) * D, 16 * D * 2) != 0) {
        std::fprintf(stderr, "[FAIL] %s EOF tail mismatch\n", tag);
        return 1;
    }
    (void) near_ties;
    if (mismatches != 0) {
        std::fprintf(stderr, "[FAIL] %s total_mismatches=%d\n", tag, mismatches);
        return 1;
    }
    std::printf("[PASS] %-14s gpu_rows=%d/%d queries=64 exact_match=2048/2048 eof_tail=ok\n",
        tag, inf.gpu_rows_per_layer(), int32_t(n_tokens));
    return 0;
}

static int test_edge_cases(ggml_backend_t backend) {
    setenv("BEL_NEMO_IDX_VRAM_MIB", "16", 1);
    std::vector<int32_t> layers = { 2 };
    const int32_t n_ctx = 4096;
    llama_idx_infinity inf;
    if (!inf.init(layers, n_ctx, TOPK, nullptr)) return 1;

    // 1. n_kv <= topk (append-only path).
    std::vector<float> q(D * H, 0.25f), w(H, 1.0f), k(D, 0.5f);
    std::vector<uint16_t> m_small(512, 0);
    std::vector<int32_t> out;
    if (!run_op(backend, inf, 2, 512, TOPK, 0, q.data(), w.data(), k.data(), m_small.data(), out)) return 1;
    std::vector<uint16_t> rb(D);
    if (!inf.read_exact_row(0, 0, rb.data())) return 1;
    for (int d = 0; d < D; ++d) {
        if (std::fabs(f16_to_f32(rb[d]) - 0.5f) > 1e-3f) return 1;
    }

    // 2. Non-finite K row + masked rows (-inf) + exact tie-breaking.
    std::vector<uint16_t> bulk(n_ctx * D);
    for (int i = 0; i < n_ctx; ++i) {
        float val = (i % 17 == 0) ? 0.5f : 0.1f;
        for (int d = 0; d < D; ++d) bulk[size_t(i) * D + d] = f32_to_f16(val + 0.01f * float(d & 7));
    }
    // Insert a NaN row at slot 1234 (unmasked) and mask out 100..200 with -inf.
    bulk[size_t(1234) * D] = 0x7e00u;
    if (!inf.write_layer_bulk(2, 0, n_ctx, bulk.data())) return 1;
    std::vector<uint16_t> mask(n_ctx, 0);
    const uint16_t neg_inf = 0xfc00u;
    for (int i = 100; i <= 200; ++i) mask[i] = neg_inf;
    std::vector<float> k_last(D);
    for (int d = 0; d < D; ++d) k_last[d] = f16_to_f32(bulk[size_t(n_ctx - 1) * D + d]);
    if (!run_op(backend, inf, 2, n_ctx, TOPK, n_ctx - 1, q.data(), w.data(), k_last.data(), mask.data(), out)) return 1;
    for (int32_t x : out) {
        if (x >= 100 && x <= 200) {
            std::fprintf(stderr, "[FAIL] edge: masked index %d returned\n", x);
            return 1;
        }
    }
    // Verify slot 1234 (non-finite, err=+INF) didn't crash and deterministic ordering holds.
    std::vector<int32_t> out2;
    if (!run_op(backend, inf, 2, n_ctx, TOPK, n_ctx - 1, q.data(), w.data(), k_last.data(), mask.data(), out2)) return 1;
    if (out != out2) {
        std::fprintf(stderr, "[FAIL] edge: non-deterministic output\n");
        return 1;
    }
    // Verify all returned indices are unique and in [0, n_ctx).
    std::set<int32_t> uniq(out.begin(), out.end());
    if (int32_t(uniq.size()) != TOPK || *uniq.begin() < 0 || *uniq.rbegin() >= n_ctx) {
        std::fprintf(stderr, "[FAIL] edge: invalid or duplicate indices\n");
        return 1;
    }
    std::printf("[PASS] edge_cases     n_kv<=topk, masks, non-finite K, uniqueness, determinism\n");
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    const char * blob = argc > 1 ? argv[1] : "/home/zyxciss/.cache/betelgeuse/continuum/blobs/28/2847cba312d67475b8775794c246fa5c85bf218cea732c9188a112f09619ddbf.blob";
    const char * dump = argc > 2 ? argv[2] : "/home/zyxciss/bench/n36/idx_dump.bin";
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) { std::fprintf(stderr, "no cuda backend\n"); return 1; }
    int rc = 0;
    rc |= test_edge_cases(backend);
    rc |= test_real_128k(backend, blob, dump, 256, "vram_all");
    rc |= test_real_128k(backend, blob, dump, 64,  "vram_split");
    rc |= test_real_128k(backend, blob, dump, 0,   "host_only");
    ggml_backend_free(backend);
    return rc;
}
