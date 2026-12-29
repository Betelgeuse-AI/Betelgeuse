// Standalone deterministic reproducer and independent FP64 reference verifier
// for NemoChonk BasinKV live-slot, graph-reuse, and attention-mask semantics.
//
// Exercises the exact compiled ggml-cuda internal ops:
//   - nemo_basinkv_mqa_zc      (RAM-only zero-copy mapped pages)
//   - nemo_basinkv_mqa_sub_zc  (SSD-backed 4 KiB sub-pages, zero-copy mapped)
//   - nemo_basinkv_mqa         (CPU gather -> H2D staging)
//
// Build (after building llama-server with CUDA):
//   ccache g++ -std=c++17 -O2 -Wall -Wextra -Isrc -Iinclude -Iggml/include -Ivendor
//     -DGGML_USE_CUDA -I/opt/cuda/include
//     tests/test-basinkv-canonical.cpp src/llama-basinkv.cpp src/llama-continuum.cpp
//     -Lbuild-nemo/bin -L/opt/cuda/lib64 -Wl,-rpath,"$PWD/build-nemo/bin:/opt/cuda/lib64"
//     -lggml-cuda -lggml-base -lggml -lcudart -luring -o build-nemo/bin/test-basinkv-canonical

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "llama-basinkv.h"

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static constexpr int32_t D     = 256;
static constexpr int32_t H     = 16;
static constexpr int32_t TOPK  = 2048;
static constexpr int32_t LAYER = 3;
static constexpr float   SCALE = 0.0625f; // 1 / sqrt(256)

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;

static float rand_sym(float amp = 1.0f) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    const uint32_t u = uint32_t((x * 2685821657736338717ULL) >> 40);
    return (float(u) / float(1u << 24) * 2.0f - 1.0f) * amp;
}

static uint16_t f32_to_f16_bits(float f) {
    __half h = __float2half_rn(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static float f16_bits_to_f32(uint16_t bits) {
    __half_raw r;
    r.x = bits;
    return __half2float(__half(r));
}

static double f16_bits_to_f64(uint16_t bits) {
    return double(f16_bits_to_f32(bits));
}

static void fill_vec(std::vector<float> & v, float amp = 0.7f) {
    for (float & x : v) x = rand_sym(amp);
}

static void f32_to_f16_vec(const std::vector<float> & src, std::vector<uint16_t> & dst) {
    dst.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = f32_to_f16_bits(src[i]);
}

// Independent FP64 scalar reference matching canonical causal sparse MQA semantics.
// Only indices with in_bounds && isfinite(mask[j]) contribute.
static std::vector<double> ref_mqa_fp64(
        const std::vector<float> & q,           // [H, D]
        const std::vector<uint16_t> & store_k,  // [cap, D] F16 (expected truth)
        const std::vector<uint16_t> & store_v,  // [cap, D] F16 (expected truth)
        const std::vector<uint16_t> & mask_f16, // [n_kv] F16
        const int32_t * idxs,                   // [n_idxs] or nullptr
        int32_t n_idxs,
        int32_t n_kv,
        int32_t cap) {
    std::vector<double> out(H * D, 0.0);
    const int32_t count = idxs ? std::min(n_idxs, n_kv) : std::min(n_kv, TOPK);
    std::vector<int32_t> valid_slots;
    std::vector<double> valid_bias;
    valid_slots.reserve(count);
    valid_bias.reserve(count);
    for (int32_t i = 0; i < count; ++i) {
        const int32_t j = idxs ? idxs[i] : i;
        if (j < 0 || j >= n_kv || j >= cap) continue;
        const float mv = f16_bits_to_f32(mask_f16[j]);
        if (!std::isfinite(mv)) continue;
        valid_slots.push_back(j);
        valid_bias.push_back(double(mv));
    }
    if (valid_slots.empty()) {
        return out;
    }
    std::vector<double> scores(valid_slots.size());
    for (int32_t h = 0; h < H; ++h) {
        double m = -INFINITY;
        for (size_t r = 0; r < valid_slots.size(); ++r) {
            const int32_t j = valid_slots[r];
            double dot = 0.0;
            for (int32_t d = 0; d < D; ++d) {
                dot += double(q[h * D + d]) * f16_bits_to_f64(store_k[size_t(j) * D + d]);
            }
            const double s = dot * double(SCALE) + valid_bias[r];
            scores[r] = s;
            if (s > m) m = s;
        }
        double denom = 0.0;
        for (size_t r = 0; r < valid_slots.size(); ++r) {
            const double w = std::exp(scores[r] - m);
            scores[r] = w;
            denom += w;
        }
        const double inv = 1.0 / denom;
        for (int32_t d = 0; d < D; ++d) {
            double acc = 0.0;
            for (size_t r = 0; r < valid_slots.size(); ++r) {
                const int32_t j = valid_slots[r];
                acc += scores[r] * f16_bits_to_f64(store_v[size_t(j) * D + d]);
            }
            out[h * D + d] = acc * inv;
        }
    }
    return out;
}

static void check_diff(const std::vector<float> & got, const std::vector<double> & ref,
                       double & out_max, double & out_mean) {
    out_max = 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs(double(got[i]) - ref[i]);
        if (d > out_max) out_max = d;
        sum += d;
    }
    out_mean = sum / double(got.size());
}

struct op_runner {
    ggml_backend_t backend = nullptr;
    enum mode_t { ZC, SUB_ZC, CPU } mode;
    llama_basinkv * bkv = nullptr;

    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * t_q = nullptr;
    ggml_tensor * t_k = nullptr;
    ggml_tensor * t_v = nullptr;
    ggml_tensor * t_k_idxs = nullptr;
    ggml_tensor * t_mask = nullptr;
    ggml_tensor * t_idxs = nullptr;
    ggml_tensor * t_out = nullptr;
    int32_t built_n_kv = -1;
    bool    built_has_idxs = false;

    void release_graph() {
        if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; }
        if (ctx) { ggml_free(ctx); ctx = nullptr; }
        gf = nullptr;
        t_q = t_k = t_v = t_k_idxs = t_mask = t_idxs = t_out = nullptr;
        built_n_kv = -1;
        built_has_idxs = false;
    }

    ~op_runner() { release_graph(); }

    void build(int32_t n_kv, bool has_idxs) {
        release_graph();
        const size_t meta_sz = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
        ggml_init_params p = { meta_sz, nullptr, true };
        ctx = ggml_init(p);
        gf = ggml_new_graph(ctx);
        t_q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, 1, 1);
        t_k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 1, 1, 1);
        t_v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, 1, 1, 1);
        t_k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
        t_mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, 1, 1, 1);
        ggml_set_input(t_q);
        ggml_set_input(t_k);
        ggml_set_input(t_v);
        ggml_set_input(t_k_idxs);
        ggml_set_input(t_mask);
        ggml_tensor * args[6] = { t_q, t_k, t_v, t_k_idxs, t_mask, nullptr };
        int n_args = 5;
        if (has_idxs) {
            t_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, TOPK);
            ggml_set_input(t_idxs);
            args[5] = t_idxs;
            n_args = 6;
        }
        if (mode == ZC) {
            static char op_id[] = "nemo_basinkv_mqa_zc";
            t_out = ggml_custom_4d(ctx, GGML_TYPE_F32, D, H, 1, 1, args, n_args, nullptr, 1, op_id);
            const uint64_t layer_ptr = bkv->zc_layer_dev_ptr(LAYER);
            if (layer_ptr == 0) {
                std::fprintf(stderr, "FATAL: zc_layer_dev_ptr returned 0\n");
                std::exit(1);
            }
            int32_t * op_p = t_out->op_params + GGML_INTERNAL_OP_PARAMS;
            std::memcpy(op_p + 0, &layer_ptr, sizeof(uint64_t));
            op_p[2] = n_kv;
            op_p[3] = TOPK;
            op_p[4] = bkv->n_pages_per_layer();
            op_p[5] = bkv->n_ctx();
        } else if (mode == SUB_ZC) {
            static char op_id[] = "nemo_basinkv_mqa_sub_zc";
            t_out = ggml_custom_4d(ctx, GGML_TYPE_F32, D, H, 1, 1, args, n_args, nullptr, 1, op_id);
            int32_t * op_p = t_out->op_params + GGML_INTERNAL_OP_PARAMS;
            uint64_t fn_u = reinterpret_cast<uint64_t>(&llama_basinkv::decode_append_gather_sub_zc_cb);
            uint64_t ctx_u = reinterpret_cast<uint64_t>(bkv);
            std::memcpy(op_p + 0, &fn_u, sizeof(uint64_t));
            std::memcpy(op_p + 2, &ctx_u, sizeof(uint64_t));
            op_p[4] = LAYER;
            op_p[5] = n_kv;
            op_p[6] = TOPK;
        } else {
            static char op_id[] = "nemo_basinkv_mqa";
            t_out = ggml_custom_4d(ctx, GGML_TYPE_F32, D, H, 1, 1, args, n_args, nullptr, 1, op_id);
            int32_t * op_p = t_out->op_params + GGML_INTERNAL_OP_PARAMS;
            uint64_t fn_u = reinterpret_cast<uint64_t>(&llama_basinkv::decode_append_gather_cb);
            uint64_t ctx_u = reinterpret_cast<uint64_t>(bkv);
            std::memcpy(op_p + 0, &fn_u, sizeof(uint64_t));
            std::memcpy(op_p + 2, &ctx_u, sizeof(uint64_t));
            op_p[4] = LAYER;
            op_p[5] = n_kv;
            op_p[6] = TOPK;
        }
        ggml_set_output(t_out);
        ggml_build_forward_expand(gf, t_out);
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) {
            std::fprintf(stderr, "FATAL: ggml_backend_alloc_ctx_tensors failed\n");
            std::exit(1);
        }
        built_n_kv = n_kv;
        built_has_idxs = has_idxs;
    }

    // Reuses the graph whenever n_kv and has_idxs are unchanged, exactly like bel-server.
    std::vector<float> run(
            const std::vector<float> & q,
            const std::vector<float> & k_cur,
            const std::vector<float> & v_cur,
            int64_t live_slot,
            const std::vector<uint16_t> & mask_f16,
            const std::vector<int32_t> * idxs,
            bool & reused_out) {
        const int32_t n_kv = int32_t(mask_f16.size());
        const bool has_idxs = (idxs != nullptr);
        if (built_n_kv != n_kv || built_has_idxs != has_idxs) {
            build(n_kv, has_idxs);
            reused_out = false;
        } else {
            reused_out = true;
        }
        ggml_backend_tensor_set(t_q, q.data(), 0, q.size() * sizeof(float));
        ggml_backend_tensor_set(t_k, k_cur.data(), 0, k_cur.size() * sizeof(float));
        ggml_backend_tensor_set(t_v, v_cur.data(), 0, v_cur.size() * sizeof(float));
        ggml_backend_tensor_set(t_k_idxs, &live_slot, 0, sizeof(int64_t));
        ggml_backend_tensor_set(t_mask, mask_f16.data(), 0, mask_f16.size() * sizeof(uint16_t));
        if (has_idxs) {
            ggml_backend_tensor_set(t_idxs, idxs->data(), 0, idxs->size() * sizeof(int32_t));
        }
        const ggml_status st = ggml_backend_graph_compute(backend, gf);
        if (st != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "FATAL: graph compute failed (%d)\n", int(st));
            std::exit(1);
        }
        std::vector<float> out(H * D);
        ggml_backend_tensor_get(t_out, out.data(), 0, out.size() * sizeof(float));
        return out;
    }
};

static int32_t pad_n_kv(int32_t used_max_p1, int32_t cap) {
    return std::min(cap, std::max(256, ((used_max_p1 + 255) / 256) * 256));
}

static bool test_mode(const char * name, ggml_backend_t backend, op_runner::mode_t mode,
                      int32_t cap, size_t ram_mib, const char * ssd_path, bool test_128k) {
    if (mode == op_runner::ZC) {
        setenv("BEL_NEMO_BASINKV_ZC", "1", 1);
        setenv("BEL_NEMO_BASINKV_SUB_ZC", "0", 1);
    } else if (mode == op_runner::SUB_ZC) {
        setenv("BEL_NEMO_BASINKV_ZC", "0", 1);
        setenv("BEL_NEMO_BASINKV_SUB_ZC", "1", 1);
        setenv("BEL_NEMO_BASINKV_SUBPAGE", "1", 1);
    } else {
        setenv("BEL_NEMO_BASINKV_ZC", "0", 1);
        setenv("BEL_NEMO_BASINKV_SUB_ZC", "0", 1);
    }
    llama_basinkv bkv;
    if (!bkv.init({LAYER}, cap, TOPK, ram_mib, ssd_path)) {
        std::fprintf(stderr, "[%s] bkv.init failed\n", name);
        return false;
    }
    if (mode == op_runner::ZC && !bkv.is_zc_enabled()) {
        std::fprintf(stderr, "[%s] expected zc_enabled\n", name);
        return false;
    }
    if (mode == op_runner::SUB_ZC && !bkv.is_sub_zc_enabled()) {
        std::fprintf(stderr, "[%s] expected sub_zc_enabled\n", name);
        return false;
    }

    // Seed sentinel poison (+7.0) into unused/padding rows so ANY read of an
    // invalid/padding/future/hole slot immediately blows up against FP64 reference.
    std::vector<uint16_t> truth_k(size_t(cap) * D, f32_to_f16_bits(7.0f));
    std::vector<uint16_t> truth_v(size_t(cap) * D, f32_to_f16_bits(-9.0f));
    std::vector<uint16_t> poison_k(size_t(cap) * D, f32_to_f16_bits(7.0f));
    std::vector<uint16_t> poison_v(size_t(cap) * D, f32_to_f16_bits(-9.0f));

    auto write_truth_prefix = [&](int32_t p0, int32_t cnt) {
        std::vector<float> fk(size_t(cnt) * D), fv(size_t(cnt) * D);
        fill_vec(fk, 0.4f);
        fill_vec(fv, 0.4f);
        std::vector<uint16_t> hk, hv;
        f32_to_f16_vec(fk, hk);
        f32_to_f16_vec(fv, hv);
        std::memcpy(truth_k.data() + size_t(p0) * D, hk.data(), hk.size() * sizeof(uint16_t));
        std::memcpy(truth_v.data() + size_t(p0) * D, hv.data(), hv.size() * sizeof(uint16_t));
        if (!bkv.write_layer_kv_bulk(LAYER, p0, cnt, hk.data(), hv.data())) {
            std::fprintf(stderr, "[%s] write_layer_kv_bulk failed\n", name);
            std::exit(1);
        }
    };

    const uint16_t M_KEEP = f32_to_f16_bits(0.0f);
    const uint16_t M_DROP = f32_to_f16_bits(-INFINITY);

    op_runner runner;
    runner.backend = backend;
    runner.mode = mode;
    runner.bkv = &bkv;

    double worst_max = 0.0;
    int checks = 0;
    int reused_checks = 0;

    auto run_and_check = [&](const char * tag, int32_t live_slot, int32_t n_kv,
                             const std::vector<uint16_t> & mask_f16,
                             const std::vector<int32_t> * idxs,
                             bool expect_reuse) {
        std::vector<float> q(H * D), k_cur(D), v_cur(D);
        fill_vec(q, 0.6f);
        fill_vec(k_cur, 0.6f);
        fill_vec(v_cur, 0.6f);
        std::vector<uint16_t> k16, v16;
        f32_to_f16_vec(k_cur, k16);
        f32_to_f16_vec(v_cur, v16);
        std::memcpy(truth_k.data() + size_t(live_slot) * D, k16.data(), D * sizeof(uint16_t));
        std::memcpy(truth_v.data() + size_t(live_slot) * D, v16.data(), D * sizeof(uint16_t));

        bool reused = false;
        auto got = runner.run(q, k_cur, v_cur, live_slot, mask_f16, idxs, reused);
        if (expect_reuse && !reused) {
            std::fprintf(stderr, "[%s] %s expected graph reuse\n", name, tag);
            return false;
        }
        if (reused) reused_checks++;
        auto ref = ref_mqa_fp64(q, truth_k, truth_v, mask_f16, idxs ? idxs->data() : nullptr,
                                idxs ? int32_t(idxs->size()) : 0, n_kv, cap);
        double max_d = 0.0, mean_d = 0.0;
        check_diff(got, ref, max_d, mean_d);
        if (max_d > worst_max) worst_max = max_d;
        // Verify exact stored K/V row landed at live_slot (not n_kv - 1!).
        bkv.flush_all();
        std::vector<uint16_t> rk(D), rv(D);
        if (!bkv.read_layer_kv_bulk(LAYER, live_slot, 1, rk.data(), rv.data())) {
            std::fprintf(stderr, "[%s] %s readback failed at slot %d\n", name, tag, live_slot);
            return false;
        }
        if (std::memcmp(rk.data(), k16.data(), D * sizeof(uint16_t)) != 0 ||
            std::memcmp(rv.data(), v16.data(), D * sizeof(uint16_t)) != 0) {
            std::fprintf(stderr, "[%s] %s FAIL: live_slot=%d K/V bits mismatch (n_kv=%d)\n",
                         name, tag, live_slot, n_kv);
            return false;
        }
        // Verify padded slot n_kv - 1 remained untouched sentinel if live_slot != n_kv - 1.
        if (live_slot < n_kv - 1) {
            std::vector<uint16_t> pk(D), pv(D);
            if (!bkv.read_layer_kv_bulk(LAYER, n_kv - 1, 1, pk.data(), pv.data())) {
                std::fprintf(stderr, "[%s] %s padded readback failed at %d\n", name, tag, n_kv - 1);
                return false;
            }
            if (std::memcmp(pk.data(), truth_k.data() + size_t(n_kv - 1) * D, D * sizeof(uint16_t)) != 0 ||
                std::memcmp(pv.data(), truth_v.data() + size_t(n_kv - 1) * D, D * sizeof(uint16_t)) != 0) {
                std::fprintf(stderr, "[%s] %s FAIL: padded slot %d was clobbered by live_slot=%d!\n",
                             name, tag, n_kv - 1, live_slot);
                return false;
            }
        }
        checks++;
        if (max_d > 1e-4) {
            std::fprintf(stderr, "[%s] %s FAIL: live_slot=%d n_kv=%d max=%.6e mean=%.6e\n",
                         name, tag, live_slot, n_kv, max_d, mean_d);
            return false;
        }
        return true;
    };

    if (!test_128k) {
        // Fill entire cache with poison first so unwritten padding/holes are loud.
        bkv.write_layer_kv_bulk(LAYER, 0, cap, poison_k.data(), poison_v.data());

        // 1. Short contexts & consecutive graph-reused appends across 255/256/257/512!
        //    Includes slot 0..260 (first 256 share n_kv=256, then 256..511 share n_kv=512).
        for (int32_t s = 0; s <= 260; ++s) {
            const int32_t n_kv = pad_n_kv(s + 1, cap);
            std::vector<uint16_t> mask(n_kv, M_DROP);
            for (int32_t j = 0; j <= s; ++j) mask[j] = M_KEEP;
            const bool expect_reuse = (s > 0 && s != 256);
            if (!run_and_check("contig_append", s, n_kv, mask, nullptr, expect_reuse)) return false;
        }

        // 2. Fragmented physical slot (kv_slot != logical_pos) + hole + future cell masked out!
        //    Pretend slots [100..119] are removed (hole), future slot 270 belongs to another seq/future,
        //    and new token with logical_pos=300 lands in reused physical slot 105!
        {
            const int32_t n_kv = 512;
            std::vector<uint16_t> mask(n_kv, M_DROP);
            for (int32_t j = 0; j <= 260; ++j) {
                if (j >= 100 && j < 120) continue;
                mask[j] = M_KEEP;
            }
            mask[105] = M_KEEP; // reused slot for current token
            // Note: slot 270 stays M_DROP (poison future/other-seq row)
            if (!run_and_check("frag_reused_slot", 105, n_kv, mask, nullptr, true)) return false;
        }

        // 3. Above top_k=2048 boundary: 2048, 2049, 2305 with explicit indices AND masked-out indices!
        write_truth_prefix(261, 2050 - 261); // populate [261, 2050)
        for (int32_t live : {2048, 2049, 2050, 2303, 2304, 2305}) {
            if (live > 2050) write_truth_prefix(2051, live - 2051);
            const int32_t n_kv = pad_n_kv(live + 1, cap);
            std::vector<uint16_t> mask(n_kv, M_DROP);
            for (int32_t j = 0; j <= live; ++j) mask[j] = M_KEEP;
            // Create a masked hole inside [50..69] AND force top_k to return live, hole, and padding slots!
            for (int32_t j = 50; j < 70; ++j) mask[j] = M_DROP;
            std::vector<int32_t> idxs(TOPK);
            idxs[0] = live;        // current token at live_slot (NOT n_kv - 1!)
            idxs[1] = 55;          // masked hole (poison!)
            idxs[2] = n_kv - 1;    // masked padding (poison!)
            idxs[3] = 0;
            int32_t p = 1;
            for (int32_t i = 4; i < TOPK; ++i) {
                while (p == live || p == 55 || p == n_kv - 1 || p >= n_kv) p = (p + 3) % (live + 1);
                idxs[i] = p++;
                if (p > live) p = 1;
            }
            if (!run_and_check("topk_masked_and_live", live, n_kv, mask, &idxs, false)) return false;
        }

        // 4. Case where n_kv > topk (2304) but valid cells < topk (only 12 valid cells + 2036 masked slots)!
        {
            const int32_t n_kv = 2304;
            const int32_t live = 2055;
            std::vector<uint16_t> mask(n_kv, M_DROP);
            std::vector<int32_t> idxs(TOPK);
            for (int32_t i = 0; i < 11; ++i) {
                mask[i * 10] = M_KEEP;
                idxs[i] = i * 10;
            }
            mask[live] = M_KEEP;
            idxs[11] = live;
            for (int32_t i = 12; i < TOPK; ++i) {
                idxs[i] = (i % 2 == 0) ? (n_kv - 1) : (50 + (i % 20)); // all masked poison
            }
            if (!run_and_check("sparse_lt_topk_valid", live, n_kv, mask, &idxs, false)) return false;
        }

        // 5. All-masked degenerate case -> output must be exact 0.0 (no NaN/Inf).
        {
            const int32_t n_kv = 256;
            std::vector<uint16_t> mask(n_kv, M_DROP);
            std::vector<float> q(H * D), kc(D), vc(D);
            fill_vec(q, 0.5f); fill_vec(kc, 0.5f); fill_vec(vc, 0.5f);
            bool reused = false;
            auto got = runner.run(q, kc, vc, 7, mask, nullptr, reused);
            for (float x : got) {
                if (!std::isfinite(x) || x != 0.0f) {
                    std::fprintf(stderr, "[%s] all_masked FAIL: got %f\n", name, x);
                    return false;
                }
            }
            checks++;
        }
    } else {
        // Exact 128K boundary test: cap=135168, n_kv=131328, live_slots = 131072..131329 across page 512->513!
        write_truth_prefix(0, 2048); // historical rows sampled below
        // Also populate poison on page 512 (131072..131327) and page 513 (131328..131583)
        bkv.write_layer_kv_bulk(LAYER, 131072, 512, poison_k.data() + size_t(131072) * D, poison_v.data() + size_t(131072) * D);
        for (int32_t s = 131072; s <= 131329; ++s) {
            const int32_t n_kv = pad_n_kv(s + 1, cap);
            std::vector<uint16_t> mask(n_kv, M_DROP);
            for (int32_t j = 0; j < 2048; ++j) mask[j] = M_KEEP;
            for (int32_t j = 131072; j <= s; ++j) mask[j] = M_KEEP;
            std::vector<int32_t> idxs(TOPK);
            int32_t k = 0;
            // Include every newly appended slot since 131072 + masked padding n_kv-1 (when s != n_kv-1)
            for (int32_t j = 131072; j <= s && k < TOPK; ++j) idxs[k++] = j;
            if (s < n_kv - 1) idxs[k++] = n_kv - 1; // masked poison!
            for (int32_t j = 0; k < TOPK; ++j) idxs[k++] = j;
            const bool expect_reuse = (s > 131072 && s != 131328);
            if (!run_and_check("128k_boundary", s, n_kv, mask, &idxs, expect_reuse)) return false;
        }
        // Reused physical slot far below n_kv at 128K scale (slot=500, n_kv=131584, hole=100 masked).
        {
            const int32_t n_kv = 131584;
            std::vector<uint16_t> mask(n_kv, M_DROP);
            for (int32_t j = 0; j < 2048; ++j) mask[j] = M_KEEP;
            mask[100] = M_DROP;
            for (int32_t j = 131072; j <= 131329; ++j) mask[j] = M_KEEP;
            std::vector<int32_t> idxs(TOPK);
            int32_t k = 0;
            idxs[k++] = 500;       // reused live slot
            idxs[k++] = 100;       // masked hole
            idxs[k++] = n_kv - 1;  // masked padding
            for (int32_t j = 0; k < TOPK; ++j) {
                if (j == 500 || j == 100) continue;
                idxs[k++] = j;
            }
            if (!run_and_check("128k_reused_slot", 500, n_kv, mask, &idxs, true)) return false;
        }
    }

    std::printf("[PASS] %-20s checks=%d reused=%d worst_max_abs=%.6e\n", name, checks, reused_checks, worst_max);
    if (bkv.is_ssd_backed()) {
        bkv.log_summary(name);
    }
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    const std::string ssd_path = (argc > 1) ? argv[1] : "/home/zyxciss/bench/n34/test_basinkv_sub4k.bin";
    ggml_backend_t cuda = ggml_backend_cuda_init(0);
    if (!cuda) {
        std::fprintf(stderr, "FATAL: ggml_backend_cuda_init(0) failed\n");
        return 2;
    }

    bool ok = true;
    // 1. Short/boundary/fragmented/top-k masked across all 3 BasinKV modes.
    ok = ok && test_mode("zc_4k",      cuda, op_runner::ZC,     4096, 0, nullptr, false);
    ok = ok && test_mode("cpu_4k",     cuda, op_runner::CPU,    4096, 0, nullptr, false);
    // RAM=16 MiB < 32 MiB (1 layer x 32768 tok) -> genuine SSD-backed 4 KiB sub-page overflow!
    std::remove(ssd_path.c_str());
    ok = ok && test_mode("sub_zc_32k",  cuda, op_runner::SUB_ZC, 32768, 16, ssd_path.c_str(), false);
    std::remove(ssd_path.c_str());
    ok = ok && test_mode("sub_cpu_32k", cuda, op_runner::CPU,    32768, 16, ssd_path.c_str(), false);
    std::remove(ssd_path.c_str());

    // 2. Exact 128K boundary (131072..131329, n_kv 131328 -> 131584) in RAM-only ZC, CPU gather,
    //    and genuinely oversubscribed SSD-backed sub4k modes (32 MiB RAM < 132 MiB layer KV -> real NVMe eviction!).
    ok = ok && test_mode("zc_128k",      cuda, op_runner::ZC,     135168, 0,  nullptr,          true);
    ok = ok && test_mode("cpu_128k",     cuda, op_runner::CPU,    135168, 0,  nullptr,          true);
    std::remove(ssd_path.c_str());
    ok = ok && test_mode("sub_zc_128k",  cuda, op_runner::SUB_ZC, 135168, 32, ssd_path.c_str(), true);
    std::remove(ssd_path.c_str());
    ok = ok && test_mode("sub_cpu_128k", cuda, op_runner::CPU,    135168, 32, ssd_path.c_str(), true);
    std::remove(ssd_path.c_str());

    ggml_backend_free(cuda);
    return ok ? 0 : 1;
}
