#include "llama-moe-cache.h"
#include "ggml-moe-policy.h"
#include "llama-moe-cache-lru.h"
#include "llama-nemochonk-trace.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-backend-prefix.h"
#include "gguf.h"
#include <cerrno>
#ifndef _WIN32
#include <fcntl.h>
#endif
#ifdef GGML_USE_CUDA
#include "moe-pull.h"
#include <cuda_runtime_api.h>
#ifdef __linux__
#include "llama-nemo-pager.h"
#include "llama-nemo-groups.h"
#include "llama-nemo-n28.h"
#include "llama-nemo-prefill.h"
#include "llama-nemo-oracle.h"
#include "llama-nemo-cpu-oracle.h"
#include "llama-nemo-laplace.h"
#include "llama-nemo-tokpf.h"
#endif
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
#include <immintrin.h>
#endif

#ifndef _WIN32
#include <sys/resource.h>
#endif

#ifdef __has_include
    #if __has_include(<unistd.h>)
        #include <unistd.h>
        #if defined(_POSIX_MAPPED_FILES)
            #include <sys/mman.h>
        #endif
    #endif
#endif

namespace {

struct moe_q4o3_oracle {
    static constexpr uint32_t k_magic   = 0x334F3451u; // "Q4O3"
    static constexpr uint32_t k_version = 1u;
    static constexpr int32_t  k_max_tok = 8;

    struct head_weights {
        int32_t src_il = -1;
        int32_t tgt_il = -1;
        std::vector<int8_t>  w_i8;   // [n_expert, d_in]
        std::vector<float>   scale;  // [n_expert]
        std::vector<float>   bias;   // [n_expert]
        std::vector<int32_t> zp_i32; // [n_expert] = 128 * sum_k w_i8[r, k]
    };

    int32_t d_in = 0;
    int32_t n_expert = 0;
    int32_t lead_k = 1;
    float   tau = 0.45f;
    float   logit_tau = 0.0f;
    bool    use_avx_vnni = false;
    std::vector<head_weights> heads;

    bool load(const char * path, float tau_override) {
        FILE * fp = std::fopen(path, "rb");
        if (!fp) {
            LLAMA_LOG_WARN("%s: failed to open oracle file '%s'\n", __func__, path);
            return false;
        }
        uint32_t hdr_u32[6] = {};
        float    def_tau = 0.45f;
        uint32_t flags = 0;
        uint8_t  res[16] = {};
        const bool ok_hdr = std::fread(hdr_u32, sizeof(uint32_t), 6, fp) == 6 &&
                            std::fread(&def_tau, sizeof(float), 1, fp) == 1 &&
                            std::fread(&flags, sizeof(uint32_t), 1, fp) == 1 &&
                            std::fread(res, 1, sizeof(res), fp) == sizeof(res);
        if (!ok_hdr || hdr_u32[0] != k_magic || hdr_u32[1] != k_version || hdr_u32[4] == 0 || (hdr_u32[2] % 32) != 0) {
            std::fclose(fp);
            LLAMA_LOG_WARN("%s: invalid Q4O3 header in '%s'\n", __func__, path);
            return false;
        }
        d_in     = (int32_t) hdr_u32[2];
        n_expert = (int32_t) hdr_u32[3];
        const uint32_t n_tgt = hdr_u32[4];
        lead_k   = (int32_t) hdr_u32[5];
        tau      = tau_override > 0.0f ? std::clamp(tau_override, 0.01f, 0.99f) : std::clamp(def_tau, 0.01f, 0.99f);
        logit_tau = std::log(tau / (1.0f - tau));

        std::vector<int32_t> src_l(n_tgt), tgt_l(n_tgt);
        if (std::fread(src_l.data(), sizeof(int32_t), n_tgt, fp) != n_tgt ||
            std::fread(tgt_l.data(), sizeof(int32_t), n_tgt, fp) != n_tgt) {
            std::fclose(fp);
            return false;
        }
        heads.resize(n_tgt);
        for (uint32_t hi = 0; hi < n_tgt; ++hi) {
            auto & h = heads[hi];
            h.src_il = src_l[hi];
            h.tgt_il = tgt_l[hi];
            h.w_i8.resize((size_t) n_expert * d_in);
            h.scale.resize((size_t) n_expert);
            h.bias.resize((size_t) n_expert);
            h.zp_i32.resize((size_t) n_expert);
            if (std::fread(h.w_i8.data(), 1, h.w_i8.size(), fp) != h.w_i8.size() ||
                std::fread(h.scale.data(), sizeof(float), n_expert, fp) != (size_t) n_expert ||
                std::fread(h.bias.data(), sizeof(float), n_expert, fp) != (size_t) n_expert) {
                std::fclose(fp);
                return false;
            }
            for (int32_t r = 0; r < n_expert; ++r) {
                int32_t wsum = 0;
                const int8_t * wr = h.w_i8.data() + (size_t) r * d_in;
                for (int32_t k = 0; k < d_in; ++k) {
                    wsum += (int32_t) wr[k];
                }
                h.zp_i32[r] = 128 * wsum;
            }
        }
        std::fclose(fp);
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
        use_avx_vnni = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("avxvnni") && __builtin_cpu_supports("fma");
#endif
        LLAMA_LOG_INFO("llama_moe_cache: loaded Q4O3 oracle '%s' (heads=%u, lead_k=%d, d_in=%d, tau=%.2f, avx_vnni=%d)\n",
                path, n_tgt, lead_k, d_in, tau, use_avx_vnni ? 1 : 0);
        return true;
    }

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
    __attribute__((target("avx2,avxvnni,fma")))
    static inline int32_t hsum_epi32(__m256i v) {
        const __m128i lo = _mm256_castsi256_si128(v);
        const __m128i hi = _mm256_extracti128_si256(v, 1);
        __m128i s = _mm_add_epi32(lo, hi);
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        return _mm_cvtsi128_si32(s);
    }

    __attribute__((target("avx2,avxvnni,fma")))
    static float quant_rmsnorm_u8_avx2(const float * __restrict__ src, uint8_t * __restrict__ dst, int n) {
        __m256 ssq = _mm256_setzero_ps();
        for (int i = 0; i < n; i += 8) {
            __m256 v = _mm256_loadu_ps(src + i);
            ssq = _mm256_fmadd_ps(v, v, ssq);
        }
        __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(ssq), _mm256_extractf128_ps(ssq, 1));
        s1 = _mm_hadd_ps(s1, s1);
        s1 = _mm_hadd_ps(s1, s1);
        const float inv_rms = 1.0f / std::sqrt(_mm_cvtss_f32(s1) / (float) n + 1e-6f);
        const __m256 v_inv_rms = _mm256_set1_ps(inv_rms);
        __m256 v_max = _mm256_setzero_ps();
        const __m256 v_sign = _mm256_set1_ps(-0.0f);
        for (int i = 0; i < n; i += 8) {
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(src + i), v_inv_rms);
            v_max = _mm256_max_ps(v_max, _mm256_andnot_ps(v_sign, v));
        }
        __m128 m1 = _mm_max_ps(_mm256_castps256_ps128(v_max), _mm256_extractf128_ps(v_max, 1));
        m1 = _mm_max_ps(m1, _mm_permute_ps(m1, 0x4E));
        m1 = _mm_max_ps(m1, _mm_permute_ps(m1, 0xB1));
        const float amax = std::max(1e-6f, _mm_cvtss_f32(m1));
        const float scale = amax / 127.0f;
        const __m256 v_inv_q = _mm256_set1_ps(127.0f * inv_rms / amax);
        const __m256 v_128 = _mm256_set1_ps(128.0f);
        for (int i = 0; i < n; i += 8) {
            const __m256i qi = _mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(src + i), v_inv_q, v_128));
            alignas(32) int32_t tmp[8];
            _mm256_store_si256((__m256i *) tmp, qi);
            for (int j = 0; j < 8; ++j) {
                const int q = tmp[j];
                dst[i + j] = (uint8_t) (q < 0 ? 0 : (q > 255 ? 255 : q));
            }
        }
        return scale;
    }

    template <int TB>
    __attribute__((target("avx2,avxvnni,fma")))
    static void lin_vnni_max(const head_weights & h, const uint8_t * __restrict__ X_u8,
                             const float * __restrict__ act_sc, float * __restrict__ max_out, int K, int R) {
        const uint8_t * xp[TB];
        for (int t = 0; t < TB; ++t) {
            xp[t] = X_u8 + (size_t) t * K;
        }
        const int8_t * W = h.w_i8.data();
        const float * rs = h.scale.data();
        const int32_t * zp = h.zp_i32.data();
        const float * bias = h.bias.data();
        int r = 0;
        for (; r + 1 < R; r += 2) {
            const int8_t * w0 = W + (size_t) (r + 0) * K;
            const int8_t * w1 = W + (size_t) (r + 1) * K;
            __m256i a0[TB], a1[TB];
            for (int t = 0; t < TB; ++t) {
                a0[t] = _mm256_setzero_si256();
                a1[t] = _mm256_setzero_si256();
            }
            for (int k = 0; k < K; k += 32) {
                const __m256i wv0 = _mm256_loadu_si256((const __m256i *) (w0 + k));
                const __m256i wv1 = _mm256_loadu_si256((const __m256i *) (w1 + k));
                for (int t = 0; t < TB; ++t) {
                    const __m256i xv = _mm256_loadu_si256((const __m256i *) (xp[t] + k));
                    a0[t] = _mm256_dpbusd_epi32(a0[t], xv, wv0);
                    a1[t] = _mm256_dpbusd_epi32(a1[t], xv, wv1);
                }
            }
            float m0 = -1e30f;
            float m1 = -1e30f;
            const float rs0 = rs[r + 0], rs1 = rs[r + 1];
            const float b0 = bias[r + 0], b1 = bias[r + 1];
            const int32_t z0 = zp[r + 0], z1 = zp[r + 1];
            for (int t = 0; t < TB; ++t) {
                m0 = std::max(m0, (float) (hsum_epi32(a0[t]) - z0) * (act_sc[t] * rs0) + b0);
                m1 = std::max(m1, (float) (hsum_epi32(a1[t]) - z1) * (act_sc[t] * rs1) + b1);
            }
            max_out[r + 0] = m0;
            max_out[r + 1] = m1;
        }
        for (; r < R; ++r) {
            const int8_t * wr = W + (size_t) r * K;
            __m256i acc[TB];
            for (int t = 0; t < TB; ++t) acc[t] = _mm256_setzero_si256();
            for (int k = 0; k < K; k += 32) {
                const __m256i wv = _mm256_loadu_si256((const __m256i *) (wr + k));
                for (int t = 0; t < TB; ++t) {
                    acc[t] = _mm256_dpbusd_epi32(acc[t], _mm256_loadu_si256((const __m256i *) (xp[t] + k)), wv);
                }
            }
            float m = -1e30f;
            for (int t = 0; t < TB; ++t) {
                m = std::max(m, (float) (hsum_epi32(acc[t]) - zp[r]) * (act_sc[t] * rs[r]) + bias[r]);
            }
            max_out[r] = m;
        }
    }
#endif

    void predict_max_logits(int32_t head_idx, const float * cur_f32, int n_tokens, float * max_out) const {
        const head_weights & h = heads[head_idx];
        uint8_t x_u8[k_max_tok * 2048];
        float act_sc[k_max_tok];
        std::vector<uint8_t> dyn_u8;
        uint8_t * u8_ptr = x_u8;
        if (d_in > 2048) {
            dyn_u8.resize((size_t) n_tokens * d_in);
            u8_ptr = dyn_u8.data();
        }
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
        if (use_avx_vnni) {
            for (int t = 0; t < n_tokens; ++t) {
                act_sc[t] = quant_rmsnorm_u8_avx2(cur_f32 + (size_t) t * d_in, u8_ptr + (size_t) t * d_in, d_in);
            }
            switch (n_tokens) {
                case 1: lin_vnni_max<1>(h, u8_ptr, act_sc, max_out, d_in, n_expert); return;
                case 2: lin_vnni_max<2>(h, u8_ptr, act_sc, max_out, d_in, n_expert); return;
                case 3: lin_vnni_max<3>(h, u8_ptr, act_sc, max_out, d_in, n_expert); return;
                case 4: lin_vnni_max<4>(h, u8_ptr, act_sc, max_out, d_in, n_expert); return;
                case 5: lin_vnni_max<5>(h, u8_ptr, act_sc, max_out, d_in, n_expert); return;
                case 6: lin_vnni_max<6>(h, u8_ptr, act_sc, max_out, d_in, n_expert); return;
                case 7: lin_vnni_max<7>(h, u8_ptr, act_sc, max_out, d_in, n_expert); return;
                case 8: lin_vnni_max<8>(h, u8_ptr, act_sc, max_out, d_in, n_expert); return;
                default: break;
            }
        }
#endif
        for (int t = 0; t < n_tokens; ++t) {
            const float * src = cur_f32 + (size_t) t * d_in;
            uint8_t * dst = u8_ptr + (size_t) t * d_in;
            double ssq = 0.0;
            for (int k = 0; k < d_in; ++k) ssq += (double) src[k] * src[k];
            const float inv_rms = 1.0f / std::sqrt((float) (ssq / d_in) + 1e-6f);
            float amax = 1e-6f;
            for (int k = 0; k < d_in; ++k) amax = std::max(amax, std::fabs(src[k] * inv_rms));
            act_sc[t] = amax / 127.0f;
            const float inv_q = 127.0f * inv_rms / amax;
            for (int k = 0; k < d_in; ++k) {
                const int q = (int) std::lrintf(src[k] * inv_q) + 128;
                dst[k] = (uint8_t) std::clamp(q, 0, 255);
            }
        }
        std::fill(max_out, max_out + n_expert, -1e30f);
        for (int t = 0; t < n_tokens; ++t) {
            const uint8_t * xt = u8_ptr + (size_t) t * d_in;
            for (int r = 0; r < n_expert; ++r) {
                const int8_t * wr = h.w_i8.data() + (size_t) r * d_in;
                int32_t acc = 0;
                for (int k = 0; k < d_in; ++k) acc += (int32_t) xt[k] * (int32_t) wr[k];
                const float v = (float) (acc - h.zp_i32[r]) * (act_sc[t] * h.scale[r]) + h.bias[r];
                max_out[r] = std::max(max_out[r], v);
            }
        }
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    using copy_stream_set_t           = void (*)(ggml_backend_t, ggml_tensor *, const void *, size_t, size_t);
    using copy_stream_record_t        = void (*)(ggml_backend_t);
    using wait_copy_stream_t          = void (*)(ggml_backend_t);
    using wait_event_t                = void (*)(void *, void *);
    using overlap_max_batch_t         = int (*)(ggml_backend_t, ggml_type);
    using copy_stream_record_pf_t     = void (*)(ggml_backend_t);
    using copy_stream_query_pf_t      = bool (*)(ggml_backend_t);
    using stream_record_t             = void (*)(ggml_backend_t, void *, bool);

    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        copy_stream_set_t       copy_set          = nullptr;
        copy_stream_record_t    copy_record       = nullptr;
        wait_copy_stream_t      wait_copy         = nullptr;
        wait_event_t            wait_event        = nullptr;
        overlap_max_batch_t     overlap_max_batch = nullptr;
        copy_stream_record_pf_t pf_record         = nullptr;
        copy_stream_query_pf_t  pf_query          = nullptr;
        stream_record_t         stream_record     = nullptr;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views (permanent/unified bank in ctx/buf, split dynamic suffix in ctx_dyn/buf_dyn)
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        ggml_context_ptr ctx_dyn;
        ggml_backend_buffer_ptr buf_dyn;
        size_t buf_dyn_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of permanent slots (or all slots if !split_banks)
        std::vector<ggml_tensor *> dyn_banks; // device storage of replaceable dynamic slots if split_banks
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        std::vector<llama_moe_cache_scales> dyn_scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        int32_t perm_slots = 0;
        int32_t dyn_slots = 0;
        int32_t max_slots = 0;
        int32_t max_cold_layer = 0;
        moe_cache_lru lru;
#ifdef GGML_USE_CUDA
        ggml_backend_buffer_ptr directory;
#endif
#if defined(__linux__) && defined(GGML_USE_CUDA)
        std::unique_ptr<llama_nemo_pager> mixed_pager;
#endif
        std::vector<std::vector<int32_t>> canonical_slots;
    };

    struct layer {
        int32_t ig = -1;                      // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;     // I32 [1, n_expert] in host memory (or dynamic map if split_banks)
        ggml_tensor * slot_map_perm = nullptr;// I32 [1, n_expert] resident on GPU for constant permanent slots if split_banks
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        bool compact_fill = false;
        ggml_tensor * slot_map_fill = nullptr;// I32 [1, n_expert] fill slots when overlapping hits and transfers
        std::vector<ggml_tensor *> slot_map_chunks; // extra chunk slot maps for mixed pager overflow
        std::vector<std::vector<int32_t>> chunk_experts; // expert partition per chunk on active layer call
        ggml_tensor * cpu_map  = nullptr;     // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;     // experts set in cpu_map
        bool     has_fills          = false;
        bool     fill_dirty         = true;
        int32_t  overlap_max_tokens = 1;
        uint32_t cpu_acc = 0;                 // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                   // experts selected per token by the graph, set by build_lookup
        int32_t cold_count = 0;
        uint64_t telemetry_token_refs = 0;
        uint64_t telemetry_hits = 0;
        uint64_t telemetry_misses = 0;
        uint64_t telemetry_cpu_misses = 0;
        uint64_t telemetry_h2d_bytes = 0;
        uint64_t telemetry_exposed_wait_us = 0;
#ifdef GGML_USE_CUDA
        moe_pull_layer pull{};
        ggml_cuda_custom_dispatch dispatch{};
#endif
        std::vector<int32_t> host_index;
        std::vector<ggml_backend_buffer_ptr> backing;
        std::vector<ggml_tensor *> experts;   // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
        int32_t oracle_head = -1;
        int32_t oracle_tgt  = -1;
        mutable std::unordered_map<const ggml_tensor *, ggml_tensor *> cur_of_lookup;
        std::vector<moe_cache_lru::fill> pf_inflight;
        mutable int32_t       nemo_pred_tgt    = -1;
        mutable ggml_tensor * nemo_pred_ids    = nullptr;
        mutable ggml_tensor * nemo_pred_scores = nullptr;
        mutable ggml_tensor * nemo_cpu_cur     = nullptr;
        mutable ggml_tensor * nemo_laplace_sc  = nullptr;
        mutable ggml_tensor * nemo_laplace_lg  = nullptr;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the permanent/unified bank used in place of the host experts
        ggml_tensor * dyn_cached = nullptr; // view of the dynamic bank when split_banks is active
        llama_moe_cache_scales scales;
        llama_moe_cache_scales dyn_scales = {};
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    enum class cold_backing_mode { PIN, FILE, TIER1 };

    int32_t n_expert_used;
    bool no_alloc = false;
    bool overlap_enabled = true;
    bool nemo_single_pass = false;
    bool nemo_mt_overlap = false;
    bool nemo_verify_active = false;
    int32_t nemo_vp = 0;
    int32_t nemo_lt_budget = -1;
    int32_t nemo_lt_min_prefix = 1;
    int32_t nemo_lt_host_budget = -1;
    uint64_t nemo_lt_rounds = 0;
    uint64_t nemo_lt_orig = 0;
    uint64_t nemo_lt_kept = 0;
    bool nemo_batch = false;
    bool mixed_layout = false;
    bool coordinate_io = false;
    std::mutex storage_mu;
    std::condition_variable storage_ready;
    unsigned demand_waiters = 0;
    bool storage_busy = false;

    // Bound submission to one demand batch or one KV page. Demand wins the next grant.
    void storage(bool start, bool write) {
        if (!coordinate_io) return;
        std::unique_lock<std::mutex> lock(storage_mu);
        if (start) {
            if (!write) ++demand_waiters;
            storage_ready.wait(lock, [&] { return !storage_busy && (!write || !demand_waiters); });
            if (!write) --demand_waiters;
            storage_busy = true;
        } else {
            storage_busy = false;
            storage_ready.notify_all();
        }
    }
    struct route_history {
        int32_t token = -1;
        int32_t last = -1;
        std::vector<int32_t> keys;
    };
    std::vector<route_history> recent;
    std::vector<int32_t> batch_tokens;
    bool iq2_scalable_prefill = false;
    uint64_t iq2_union_calls = 0;
    uint64_t iq2_sum_union = 0;
    uint64_t iq2_max_union = 0;
    uint64_t iq2_chunk_overflow_calls = 0;
    uint64_t iq2_hits = 0;
    uint64_t iq2_host = 0;
    uint64_t iq2_saves = 0;
    uint64_t iq2_read = 0;

#if defined(__linux__) && defined(GGML_USE_CUDA)
    void record_union(const group & g, size_t hits, bool first) {
        const auto & p = *g.mixed_pager;
        iq2_union_calls += first;
        iq2_sum_union += g.lru.uniq.size();
        iq2_hits += hits;
        iq2_host += p.host_hits;
        iq2_saves += p.saves;
        iq2_read += p.read_bytes;
    }
#endif
    bool fixed_layout = false;
    bool split_banks = false;
    size_t vmm_page = 0;
    using vmm_page_t = size_t (*)(ggml_backend_buffer_type_t);
    using vmm_alloc_t = ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t, size_t, size_t, size_t);
    using vmm_resize_t = bool (*)(ggml_backend_buffer_t, size_t);
    vmm_alloc_t vmm_alloc = nullptr;
    vmm_resize_t vmm_resize = nullptr;
    std::vector<ggml_backend_buffer_ptr> vmm_buffers;

    size_t bank_bytes(const ggml_tensor * w, int32_t slots) const {
        return GGML_PAD(w->nb[2]*slots, vmm_page);
    }
    bool device_pull = false;
    int32_t decode_min_dyn = 0;
    cold_backing_mode backing_mode = cold_backing_mode::PIN;
    size_t backing_pin_mib = 400;
    int32_t hot_per_layer = 100;
    std::vector<uint8_t> layout_order;
    std::vector<uint8_t> tier1_layout_order;

    static std::vector<uint8_t> load_layout_file(const char * path, const char * err_msg) {
        std::ifstream file(path, std::ios::binary);
        std::vector<uint8_t> order(40*256);
        if (!file.read((char *) order.data(), order.size()) || file.peek() != EOF) {
            throw std::runtime_error(err_msg);
        }
        for (int32_t il = 0; il < 40; ++il) {
            std::array<bool, 256> seen{};
            for (int32_t i = 0; i < 256; ++i) {
                const uint8_t e = order[il*256 + i];
                if (seen[e]) {
                    throw std::runtime_error("duplicate expert in placement");
                }
                seen[e] = true;
            }
        }
        return order;
    }

    struct selective_backing {
        ggml_backend_buffer_ptr stage_buf;
        size_t stage_slots = 0;
        size_t expert_bytes = 0;
        std::array<size_t, 3> proj_bytes{};
        std::array<size_t, 3> proj_off{};
        uint8_t * stage_base = nullptr;
        mutable size_t stage_cursor = 0;
        mutable std::vector<void *> stage_ev;
        mutable std::vector<uint8_t> stage_busy;
        mutable size_t stage_copies = 0;
        mutable size_t stage_waits = 0;

        // opt-in buffered pread fills (BEL_EXPERT_FILE_PREAD=1 + BEL_EXPERT_GGUF_PATH):
        // per (layer, projection) shard fd + absolute slice base, indexed like moe_pager
        bool file_pread = false;
        struct pread_src { int fd = -1; uint64_t base = 0; };
        std::array<std::array<pread_src, 3>, 40> pread_tab{};
        std::vector<int> pread_fds;

        bool pread_full(int fd, uint8_t * dst, size_t bytes, uint64_t off) const {
#ifndef _WIN32
            size_t done = 0;
            while (done < bytes) {
                const ssize_t r = ::pread(fd, dst + done, bytes - done, (off_t) (off + done));
                if (r < 0 && errno == EINTR) {
                    continue;
                }
                if (r <= 0) {
                    return false;
                }
                done += (size_t) r;
            }
            return true;
#else
            GGML_UNUSED(fd); GGML_UNUSED(dst); GGML_UNUSED(bytes); GGML_UNUSED(off);
            return false;
#endif
        }
        void pread_close() {
            for (int fd : pread_fds) {
#ifndef _WIN32
                ::close(fd);
#endif
            }
            pread_fds.clear();
            file_pread = false;
        }

        ggml_backend_buffer_ptr tier1_buf;
        size_t tier1_slots = 0;
        uint8_t * tier1_base = nullptr;
        mutable std::vector<int32_t> tier1_slot_of; // [40*256], -1 if uncached
        mutable std::vector<int32_t> tier1_key_of;  // [tier1_slots], -1 if empty
        mutable std::vector<int32_t> tier1_prev;
        mutable std::vector<int32_t> tier1_next;
        mutable int32_t tier1_head = -1;
        mutable int32_t tier1_tail = -1;
        mutable std::vector<void *> tier1_ev;
        mutable std::vector<uint8_t> tier1_busy;
        mutable size_t tier1_hits = 0;
        mutable size_t tier1_misses = 0;
        mutable size_t tier1_evicts = 0;
        mutable size_t tier1_admits = 0;
        mutable size_t tier1_protected_hits = 0;
        size_t tier1_protected = 0;
        int tier1_admit_after = 2;
        mutable std::vector<uint8_t> tier1_count; // per-expert miss counts for probationary admission

        // opt-in transfer timing (BEL_EXPERT_BACKING_TIMING=1): aggregates only, no per-fill logging
        bool timing = false;
        mutable uint64_t tm_fills = 0;
        mutable uint64_t tm_memcpy_ns = 0;
        mutable uint64_t tm_memcpy_bytes = 0;
        mutable uint64_t tm_wait_ns = 0;
        mutable uint64_t tm_enqueue_ns = 0;
        mutable uint64_t tm_minor_faults = 0;
        mutable uint64_t tm_major_faults = 0;

        static uint64_t tm_now_ns() {
            return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        }
        static void tm_faults(long & minor, long & major) {
#ifndef _WIN32
            struct rusage ru {};
            if (getrusage(RUSAGE_SELF, &ru) == 0) {
                minor = ru.ru_minflt;
                major = ru.ru_majflt;
                return;
            }
#endif
            minor = 0;
            major = 0;
        }

        uint8_t * stage_ptr(size_t s, size_t ip) const {
            return stage_base + s*expert_bytes + proj_off[ip];
        }
        uint8_t * tier1_ptr(int32_t s, size_t ip) const {
            return tier1_base + (size_t) s*expert_bytes + proj_off[ip];
        }
        void touch(int32_t s) const {
            if ((size_t) s < tier1_protected) return;
            if (s == tier1_tail) return;
            if (tier1_prev[s] >= 0) tier1_next[tier1_prev[s]] = tier1_next[s];
            else tier1_head = tier1_next[s];
            if (tier1_next[s] >= 0) tier1_prev[tier1_next[s]] = tier1_prev[s];
            else tier1_tail = tier1_prev[s];
            tier1_prev[s] = tier1_tail;
            tier1_next[s] = -1;
            if (tier1_tail >= 0) tier1_next[tier1_tail] = s;
            else tier1_head = s;
            tier1_tail = s;
        }
        void wait_slot(const device & d, void * ev, uint8_t & busy, size_t * waits = nullptr) const {
            if (!busy) return;
#ifdef GGML_USE_CUDA
            if (ev != nullptr) {
                if (waits && cudaEventQuery((cudaEvent_t) ev) == cudaErrorNotReady) {
                    (*waits)++;
                }
                cudaEventSynchronize((cudaEvent_t) ev);
            } else
#endif
            {
                if (waits) (*waits)++;
                ggml_backend_synchronize(d.backend);
            }
            busy = 0;
        }
        void record_slot(const device & d, void * ev, uint8_t & busy, bool use_copy_stream) const {
#ifdef GGML_USE_CUDA
            if (ev != nullptr && d.stream_record != nullptr) {
                d.stream_record(d.backend, ev, use_copy_stream);
                busy = 1;
                return;
            }
#else
            GGML_UNUSED(ev);
            GGML_UNUSED(use_copy_stream);
#endif
            ggml_backend_synchronize(d.backend);
            busy = 0;
        }
        int32_t victim() const {
#ifdef GGML_USE_CUDA
            int32_t s = tier1_head;
            for (int probe = 0; probe < 8 && s >= 0; ++probe, s = tier1_next[s]) {
                if (!tier1_busy[s] || (tier1_ev[s] != nullptr && cudaEventQuery((cudaEvent_t) tier1_ev[s]) == cudaSuccess)) {
                    return s;
                }
            }
#endif
            return tier1_head;
        }
        void release_events() {
#ifdef GGML_USE_CUDA
            for (size_t s = 0; s < stage_ev.size(); ++s) {
                if (stage_ev[s]) {
                    cudaEventSynchronize((cudaEvent_t) stage_ev[s]);
                    cudaEventDestroy((cudaEvent_t) stage_ev[s]);
                    stage_ev[s] = nullptr;
                }
                stage_busy[s] = 0;
            }
            for (size_t s = 0; s < tier1_ev.size(); ++s) {
                if (tier1_ev[s]) {
                    cudaEventSynchronize((cudaEvent_t) tier1_ev[s]);
                    cudaEventDestroy((cudaEvent_t) tier1_ev[s]);
                    tier1_ev[s] = nullptr;
                }
                tier1_busy[s] = 0;
            }
#endif
        }
    };
    selective_backing sel_back;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part
    std::unordered_map<const ggml_tensor *, int32_t> layer_of_fill;
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, int32_t>> chunk_of; // extra chunk slot map -> {layer, chunk_idx >= 1}

    std::vector<int32_t> ids;
    ggml_backend_buffer_ptr buf_ids_pin;
    int32_t * ids_pin = nullptr;
    size_t ids_pin_cap = 0;
    ggml_backend_buffer_ptr buf_nm_pin;
    float * nm_pin = nullptr;
    ggml_backend_buffer_ptr buf_cur_pin;
    float * cur_pin = nullptr;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

#if defined(__linux__) && defined(GGML_USE_CUDA)
    struct ra_entry {
        int32_t tgt = -1;
        ggml_tensor * scores = nullptr;
    };
    std::vector<ra_entry> nemo_ra_entries;
    bool nemo_ra_on = false;
    std::unique_ptr<llama_nemo_pager> pager;
    std::unique_ptr<llama_nemo_groups> nemo_groups;
    std::unique_ptr<llama_nemo_oracle_gpu> nemo_oracle;
    std::unique_ptr<llama_nemo_cpu_oracle> nemo_cpu_oracle;
    std::unique_ptr<llama_nemo_laplace> nemo_laplace;
    std::unique_ptr<llama_nemo_n28> n28_mgr;
    std::vector<std::pair<int32_t, int32_t>> nemo_laplace_pairs;
    llama_nemo_tokpf nemo_tokpf;
    std::vector<llama_nemo_tokpf::cand> nemo_tokpf_cands;
    std::vector<std::pair<int32_t, int32_t>> nemo_tokpf_pairs;
    float nemo_oracle_tau = 0.35f;
    int32_t nemo_oracle_budget = 4;
    std::array<uint8_t, 256> nemo_oracle_mask{};
    bool nemo_oracle_filtered = false;
    std::array<int32_t, 10> nemo_pred_ids_buf{};
    std::array<float, 10> nemo_pred_sc_buf{};
#endif
    size_t nemo_host_hits = 0;
    size_t nemo_saves = 0;
    size_t nemo_read_bytes = 0;

    struct oracle_stats {
        size_t calls      = 0;
        size_t prefetched = 0;
        size_t hits       = 0;
        size_t bytes      = 0;
        double cpu_us     = 0.0;
    };
    moe_q4o3_oracle oracle;
    bool oracle_enabled     = false;
    bool oracle_sync        = false;
    int32_t oracle_min_tok  = 1;
    int32_t oracle_max_pf   = 8;
    oracle_stats stats_oracle;
    std::vector<std::pair<float, int32_t>> pf_cand;
    std::vector<int32_t> pf_selected;
    std::vector<moe_cache_lru::fill> pf_fills;
    std::vector<int32_t> pf_still_copying;

    mutable std::mutex pf_mu;
    mutable std::condition_variable pf_cv;
    std::thread pf_thread;
    bool pf_stop    = false;
    bool pf_busy    = false;
    int32_t pf_head = -1;
    int32_t pf_src_il = -1;
    int32_t pf_tgt_il = -1;
    int32_t pf_n_tok  = 0;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;
    bool telemetry_enabled = false;
    FILE * nemo_prof_fp = nullptr;
    bool nemo_prof_first = true;
    uint64_t nemo_last_copy_end_ns = 0;
    uint64_t nemo_sum_d2h_sync_ns = 0;
    uint64_t nemo_sum_plan_ns = 0;
    uint64_t nemo_sum_fill_upload_ns = 0;
    uint64_t nemo_sum_wait_ns = 0;
    uint64_t nemo_sum_between_ns = 0;
    uint64_t nemo_sum_phys_read_bytes = 0;
    uint64_t nemo_sum_minor_faults = 0;
    uint64_t nemo_sum_major_faults = 0;
    uint64_t nemo_lookups = 0;
    uint64_t nemo_hits = 0;
    uint64_t nemo_misses = 0;
    uint64_t nemo_h2d_bytes = 0;

    static uint64_t read_proc_io_bytes() {
#ifndef _WIN32
        std::ifstream f("/proc/self/io");
        std::string k;
        uint64_t v = 0;
        while (f >> k >> v) {
            if (k == "read_bytes:") return v;
        }
#endif
        return 0;
    }

    static uint64_t now_ns() {
        return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), no_alloc(no_alloc), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        const char * layout = std::getenv("BEL_EXPERT_LAYOUT");
        fixed_layout = model.arch == LLM_ARCH_QWEN4EXP && layout && *layout;
#ifdef GGML_USE_CUDA
        const char * pull = std::getenv("BEL_EXPERT_PULL");
        device_pull = fixed_layout && pull && !std::strcmp(pull, "1");
#endif
        if (fixed_layout && (cpu_share != 0 || std::getenv("BEL_QWEN4_ORACLE") || model.n_devices() != 1 ||
                model.hparams.n_layer() != 40 || n_expert_used != 8 || model.hparams.n_expert != 256)) {
            throw std::runtime_error("expert layout requires single-device Qwen4 35B with GPU-only computation and no oracle");
        }
        {
            const char * split_env = std::getenv("BEL_EXPERT_SPLIT_BANK");
            const char * d_env = std::getenv("BEL_QSA_DIRECT");
            const char * gh_env = std::getenv("BEL_QSA_GPU_HISTORY_MIB");
            const char * gov_env = std::getenv("BEL_MEM_GOVERNOR");
            const bool elastic_req = (d_env && std::strcmp(d_env, "1") == 0) ||
                                     (gh_env && *gh_env && std::strcmp(gh_env, "0") != 0) ||
                                     (gov_env && std::strcmp(gov_env, "1") == 0);
            split_banks = fixed_layout && !device_pull && (split_env ? std::strcmp(split_env, "0") != 0 : elastic_req);
            if (const char * dec_min_env = std::getenv("BEL_EXPERT_DECODE_MIN_DYN"); dec_min_env && *dec_min_env) {
                char * end = nullptr;
                const long parsed = std::strtol(dec_min_env, &end, 10);
                if (end == dec_min_env || *end != '\0' || parsed < n_expert_used || parsed > model.hparams.n_expert) {
                    throw std::runtime_error("invalid BEL_EXPERT_DECODE_MIN_DYN");
                }
                decode_min_dyn = (int32_t) parsed;
            }
        }
        if (fixed_layout) {
            if (const char * pin_env = std::getenv("BEL_EXPERT_BACKING_PIN_MIB"); pin_env && *pin_env) {
                char * end = nullptr;
                const long parsed = std::strtol(pin_env, &end, 10);
                if (end == pin_env || *end != '\0' || parsed < 0) {
                    throw std::runtime_error("invalid BEL_EXPERT_BACKING_PIN_MIB");
                }
                backing_pin_mib = (size_t) parsed;
            }
            const char * back_env = std::getenv("BEL_EXPERT_BACKING");
            if (back_env && *back_env) {
                if (!std::strcmp(back_env, "pin")) {
                    backing_mode = cold_backing_mode::PIN;
                } else if (!std::strcmp(back_env, "file")) {
                    backing_mode = cold_backing_mode::FILE;
                } else if (!std::strcmp(back_env, "tier1")) {
                    backing_mode = backing_pin_mib > 0 ? cold_backing_mode::TIER1 : cold_backing_mode::FILE;
                } else {
                    throw std::runtime_error("invalid BEL_EXPERT_BACKING (expected pin, file or tier1)");
                }
            } else {
                backing_mode = device_pull ? cold_backing_mode::PIN :
                    (backing_pin_mib > 0 ? cold_backing_mode::TIER1 : cold_backing_mode::FILE);
            }
            if (device_pull && backing_mode != cold_backing_mode::PIN) {
                throw std::runtime_error("BEL_EXPERT_PULL requires BEL_EXPERT_BACKING=pin");
            }
            if (const char * tm_env = std::getenv("BEL_EXPERT_BACKING_TIMING"); tm_env && *tm_env && std::strcmp(tm_env, "0") != 0) {
                sel_back.timing = true;
            }
            if (const char * hot_env = std::getenv("BEL_EXPERT_HOT_PER_LAYER"); hot_env && *hot_env) {
                char * end = nullptr;
                const long parsed = std::strtol(hot_env, &end, 10);
                if (end == hot_env || *end != '\0' || parsed < 0 || parsed > (long) model.hparams.n_expert) {
                    throw std::runtime_error("invalid BEL_EXPERT_HOT_PER_LAYER");
                }
                hot_per_layer = (int32_t) parsed;
            }
            layout_order = load_layout_file(layout, "expected 40 x 256 bytes of expert placement data");
            if (const char * t1_layout = std::getenv("BEL_EXPERT_TIER1_LAYOUT"); t1_layout && *t1_layout) {
                tier1_layout_order = load_layout_file(t1_layout, "expected 40 x 256 bytes of Tier-1 expert placement data");
            }
        }
        telemetry_enabled = std::getenv("BEL_EXEC_TELEMETRY_JSONL") != nullptr && *std::getenv("BEL_EXEC_TELEMETRY_JSONL") != '\0';
        if (const char * np = std::getenv("BEL_NEMO_PROFILE"); np != nullptr && *np != '\0') {
            nemo_prof_fp = std::fopen(np, "w");
            if (nemo_prof_fp) {
                std::fprintf(nemo_prof_fp, "{\"lookups\":[\n");
            }
        }
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(d.backend));
                d.copy_set          = (copy_stream_set_t)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_tensor_copy_stream_async");
                d.copy_record       = (copy_stream_record_t)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_copy_stream_record");
                d.wait_copy         = (wait_copy_stream_t)      ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_wait_copy_stream");
                d.wait_event        = (wait_event_t)            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_wait_event");
                d.overlap_max_batch = (overlap_max_batch_t)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_cache_overlap_max_batch");
                d.pf_record         = (copy_stream_record_pf_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_copy_stream_record_prefetch");
                d.pf_query          = (copy_stream_query_pf_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_copy_stream_query_prefetch");
                d.stream_record     = (stream_record_t)         ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_stream_record");
            }
        }
        if (const char * ov = getenv("BEL_MOE_CACHE_OVERLAP"); ov != nullptr && *ov != '\0') {
            overlap_enabled = atoi(ov) != 0;
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return (!fixed_layout || g.layers.size() < 10) && g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (fixed_layout && (groups.size() != 4 || std::any_of(groups.begin(), groups.end(), [](const group & g) {
                return g.layers.size() != 10 || g.ref.size() != 3 || g.ref[0]->type != GGML_TYPE_IQ4_XS ||
                        g.ref[1]->type != GGML_TYPE_IQ4_XS || g.ref[2]->type != GGML_TYPE_Q4_K || g.n_scalar ||
                        g.host_bytes != 4160ULL*1024*1024;
            }))) {
            throw std::runtime_error("expert layout requires 40 mapped IQ4_XS/IQ4_XS/Q4_K layers");
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        const char * vmm = std::getenv("BEL_EXPERT_VMM");
        if (split_banks && !no_alloc && vmm && std::strcmp(vmm, "1") == 0) {
            const auto & d = devices.front();
            const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(d.backend));
            auto page = (vmm_page_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_page");
            vmm_alloc = (vmm_alloc_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_alloc");
            vmm_resize = (vmm_resize_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_resize");
            vmm_page = page ? page(d.buft) : 0;
            if (!vmm_page || !vmm_alloc || !vmm_resize || devices.size() != 1) {
                throw std::runtime_error("BEL_EXPERT_VMM requires one CUDA device with VMM");
            }
            split_banks = false; // One slot space for both mappings.
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_perm_size = [&](const group & g) {
            if (!split_banks) return size_t(0);
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(g.perm_slots + 2), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(g.perm_slots + 2), alignment);
                    }
                }
            }
            res += g.layers.size()*GGML_PAD(g.ref[0]->ne[2]*sizeof(int32_t), alignment);
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };
        auto alloc_dyn_size = [&](const group & g, int32_t dyn_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            const int32_t extra = split_banks ? 2 : 1;
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(dyn_slots + n_zero + extra), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(dyn_slots + n_zero + extra), alignment);
                    }
                }
            }
            if (!split_banks) {
                res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            }
            return res;
        };
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            if (vmm_page) {
                size_t res = 0;
                for (const auto * w : g.ref) {
                    res += bank_bytes(w, n_slots + 1);
                }
                return res;
            }
            if (!split_banks) {
                return alloc_dyn_size(g, n_slots);
            }
            const int32_t d_slots = std::max<int32_t>(0, n_slots - g.perm_slots);
            return alloc_perm_size(g) + alloc_dyn_size(g, d_slots);
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        std::vector<size_t> n_tensors_dyn(devices.size(), 0);
        size_t n_tensors_host = 0;
        {
            const char * e = std::getenv("BEL_NEMO_IQ2_SCALABLE_PREFILL");
            iq2_scalable_prefill = (model.arch == LLM_ARCH_NEMOCHONK && e && std::atoi(e) == 1);
        }
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            g.max_slots = (int32_t) g.layers.size()*n_expert;
            if (fixed_layout) {
                g.perm_slots = (int32_t) g.layers.size()*hot_per_layer;
                g.max_cold_layer = 0;
                for (int32_t il : g.layers) {
                    layers[il].cold_count = n_expert - hot_per_layer;
                    g.max_cold_layer = std::max(g.max_cold_layer, layers[il].cold_count);
                }
            } else {
                g.perm_slots = 0;
                g.max_cold_layer = n_expert;
                for (int32_t il : g.layers) {
                    layers[il].cold_count = n_expert;
                }
            }
            while (g.n_slots < g.max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (fixed_layout) {
                const int32_t prefill_min_dyn = std::max<int32_t>(g.max_cold_layer > 0 ? n_expert_used : 0, g.max_cold_layer);
                const int32_t eff_min_dyn = decode_min_dyn > 0 ? std::min(decode_min_dyn, prefill_min_dyn) : prefill_min_dyn;
                const int32_t min_slots = g.perm_slots + eff_min_dyn;
                if (g.n_slots < min_slots) {
                    throw std::runtime_error("expert bank needs " + std::to_string(g.perm_slots) +
                        " permanent and at least " + std::to_string(eff_min_dyn) +
                        " replaceable slots (got " + std::to_string(g.n_slots) + ")");
                }
                g.dyn_slots = g.n_slots - g.perm_slots;
            } else {
                g.dyn_slots = g.n_slots;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                g.dyn_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            if (model.arch == LLM_ARCH_NEMOCHONK) {
                const char * seed_env = std::getenv("BEL_NEMO_PREFILL_SEED");
                if (seed_env && std::atoi(seed_env) != 0) {
                    g.lru.seed_protect = true;
                    LLAMA_LOG_INFO("%s: prefill-seeded expert residency enabled\n", __func__);
                }
            }
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            if (vmm_page && n_scales) {
                throw std::runtime_error("BEL_EXPERT_VMM requires unscaled expert tensors");
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            if (split_banks) {
                n_tensors[g.id] += g.layers.size(); // permanent GPU slot maps
                n_tensors_dyn[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size());
            }
            const int32_t extra_chunks = (iq2_scalable_prefill && g.n_slots > 0 && g.n_slots < g.ref[0]->ne[2])
                ? (int32_t) ((g.ref[0]->ne[2] + g.n_slots - 1) / g.n_slots) - 1 : 0;
            n_tensors_host  += g.layers.size()*((n_zero > 0 ? 4 : 2) + (size_t) extra_chunks); // slot maps, fill map, CPU map, overflow chunks
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
            if (n_tensors_dyn[id] > 0) {
                devices[id].ctx_dyn = init_ctx(n_tensors_dyn[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            ggml_context * ctx_dyn = devices[g.id].ctx_dyn.get();
            const int32_t base_slots = split_banks ? g.perm_slots + 2 : g.n_slots + n_zero + 1;
            const int32_t base_view_slots = split_banks ? g.perm_slots + 1 : g.n_slots + n_zero;
            const int32_t dyn_bank_slots = g.dyn_slots + n_zero + 2;
            const int32_t dyn_view_slots = g.dyn_slots + n_zero + 1;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], base_slots);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, split_banks ? "moe_cache.perm.%zu.%s" : "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], base_slots);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
                if (split_banks) {
                    ggml_tensor * dyn_bank = ggml_new_tensor_3d(ctx_dyn, t->type, t->ne[0], t->ne[1], dyn_bank_slots);
                    GGML_ASSERT(dyn_bank->nb[2] == t->nb[2]);
                    ggml_format_name(dyn_bank, "moe_cache.dyn.%zu.%s", ig, t->name);
                    g.dyn_banks.push_back(dyn_bank);
                    llama_moe_cache_scales dyn_s = {};
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (g.scale_rows[ip][k] > 0) {
                            dyn_s[k] = ggml_new_tensor_2d(ctx_dyn, GGML_TYPE_F32, g.scale_rows[ip][k], dyn_bank_slots);
                            ggml_format_name(dyn_s[k], "moe_cache.dyn.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                        }
                    }
                    g.dyn_scale_banks.push_back(dyn_s);
                }
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], base_view_slots, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, split_banks ? "moe_cache.perm.%s" : "moe_cache.%s", l.experts[ip]->name);
                    ggml_tensor * dyn_cached = nullptr;
                    if (split_banks) {
                        ggml_tensor * dbank = g.dyn_banks[ip];
                        dyn_cached = ggml_view_3d(ctx_dyn, dbank, dbank->ne[0], dbank->ne[1], dyn_view_slots, dbank->nb[1], dbank->nb[2], 0);
                        ggml_format_name(dyn_cached, "moe_cache.dyn.%s", l.experts[ip]->name);
                    }
                    llama_moe_cache_scales bound = scales[ip];
                    llama_moe_cache_scales dyn_bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                                dyn_bound[k] = bound[k];
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, base_view_slots, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, base_view_slots, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                        if (split_banks && g.dyn_scale_banks[ip][k] != nullptr) {
                            ggml_tensor * dsbank = g.dyn_scale_banks[ip][k];
                            dyn_bound[k] = rows == 1 ? ggml_view_1d(ctx_dyn, dsbank, dyn_view_slots, 0) :
                                ggml_view_2d(ctx_dyn, dsbank, rows, dyn_view_slots, dsbank->nb[1], 0);
                            ggml_format_name(dyn_bound[k], "moe_cache.dyn.%s", scale->name);
                        }
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, dyn_cached, bound, dyn_bound };
                }
                if (split_banks) {
                    l.slot_map_perm = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_perm, "moe_cache.slot_map_perm-%d", il);
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                l.slot_map_fill = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map_fill, "moe_cache.slot_map_fill-%d", il);
                layer_of_fill[l.slot_map_fill] = il;
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_fill), alignment_host);
                if (iq2_scalable_prefill && g.n_slots > 0 && g.n_slots < g.ref[0]->ne[2]) {
                    const int32_t n_chunks = (int32_t) ((g.ref[0]->ne[2] + g.n_slots - 1) / g.n_slots);
                    l.slot_map_chunks.reserve((size_t) (n_chunks - 1));
                    l.chunk_experts.resize((size_t) n_chunks);
                    for (int32_t ci = 1; ci < n_chunks; ++ci) {
                        ggml_tensor * cmap = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                        ggml_format_name(cmap, "moe_cache.slot_map_c%d-%d", ci, il);
                        chunk_of[cmap] = { il, ci };
                        l.slot_map_chunks.push_back(cmap);
                        buf_host_size += GGML_PAD(ggml_nbytes(cmap), alignment_host);
                    }
                }
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            if (vmm_page) {
                device & d = devices[g.id];
                for (auto * bank : g.banks) {
                    const size_t prefix = bank_bytes(bank, g.perm_slots);
                    const size_t bytes = bank_bytes(bank, g.n_slots + 1);
                    auto & buf = vmm_buffers.emplace_back(vmm_alloc(d.buft, prefix, bytes, bank_bytes(bank, g.max_slots + 1)));
                    if (!buf || ggml_backend_tensor_alloc(buf.get(), bank, ggml_backend_buffer_get_base(buf.get())) != GGML_STATUS_SUCCESS) {
                        throw std::runtime_error("failed to allocate VMM expert bank");
                    }
                    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    ggml_backend_buffer_clear(buf.get(), 0);
                    d.buf_size += prefix;
                    d.buf_dyn_size += bytes - prefix;
                }
                for (int32_t il : g.layers) {
                    for (const auto * w : layers[il].experts) {
                        if (ggml_backend_view_init(bindings.at(w).cached) != GGML_STATUS_SUCCESS) {
                            throw std::runtime_error("failed to initialize VMM expert view");
                        }
                    }
                }
            } else if (split_banks) {
                devices[g.id].buf_size += alloc_perm_size(g);
                devices[g.id].buf_dyn_size += alloc_dyn_size(g, g.dyn_slots);
            } else {
                devices[g.id].buf_size += alloc_size(g, g.n_slots);
            }
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (d.ctx && !vmm_page) {
                d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, split_banks ? "MoE cache perm" : "MoE cache");
                if (!no_alloc) {
                    ggml_backend_buffer_clear(d.buf.get(), 0);
                    d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
                }
            }
            if (d.ctx_dyn) {
                d.buf_dyn = llama_memory_bufs::alloc_buf(d.ctx_dyn.get(), d.buft, no_alloc, "MoE cache dyn");
                if (!no_alloc) {
                    ggml_backend_buffer_clear(d.buf_dyn.get(), 0);
                    d.buf_dyn_size = ggml_backend_buffer_get_size(d.buf_dyn.get());
                }
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
                for (const auto & banks : g.dyn_scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                g.canonical_slots.resize(model.layers.size());
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        g.canonical_slots[il].assign(layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = g.canonical_slots[il].data();
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                    }
                }
            }
            if (auto * hbuft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[0].backend))) {
                const size_t cap = (size_t) max_batch * n_expert_used;
                if (auto * b = ggml_backend_buft_alloc_buffer(hbuft, std::max<size_t>(cap * sizeof(int32_t), 4096))) {
                    buf_ids_pin.reset(b);
                    ids_pin = (int32_t *) ggml_backend_buffer_get_base(b);
                    ids_pin_cap = cap;
                }
                if (auto * b = ggml_backend_buft_alloc_buffer(hbuft, 4096)) {
                    buf_nm_pin.reset(b);
                    nm_pin = (float *) ggml_backend_buffer_get_base(b);
                }
            }
            if (fixed_layout) {
                init_layout();
            }
            init_oracle(model);
#if defined(__linux__) && defined(GGML_USE_CUDA)
            const char * budget = std::getenv("BEL_NEMO_VICTIM_MIB");
            const bool use_victims = model.arch == LLM_ARCH_NEMOCHONK && budget && std::atoi(budget) > 0;
            const bool mixed = use_victims && std::any_of(groups.begin(), groups.end(), [](const group & g) {
                return std::any_of(g.ref.begin(), g.ref.end(), [](const ggml_tensor * w) { return w->type != GGML_TYPE_MXFP4; });
            });
            if (mixed) {
                mixed_layout = true;
                const char * hot = std::getenv("BEL_NEMO_BASINKV_GPU_MIB");
                coordinate_io = hot && std::atoi(hot) > 0;
                const char * profile = std::getenv("BEL_NEMO_ROUTE_HISTORY");
                if (profile && std::atoi(profile) == 1) recent.resize(256);
                const size_t mib = std::atoi(budget);
                if (devices.size() != 1 || fixed_layout || cpu_share || oracle_enabled || !devices.front().copy_set ||
                        mib < 2048 || mib > 65536 || n_expert_used != 10) {
                    throw std::runtime_error("Mixed Nano victims require a single CUDA device and 2048..65536 MiB");
                }
                // Keep each layout's LRU, slot map and packed weights together. Never interpret a native sidecar as IQ data.
                size_t gpu_slots = 0, host_slots = 0;
                for (auto & g : groups) {
                    if (g.ref.size() != 2 || g.banks.size() != 2 || g.lru.n_expert != 512) {
                        throw std::runtime_error("Mixed Nano needs a cached pool for each expert layout");
                    }
                    auto & p = g.mixed_pager = std::make_unique<llama_nemo_pager>();
                    p->offsets.resize(layers.size());
                    for (int il : g.layers) {
                        for (size_t i = 0; i < 2; ++i) {
                            const auto * w = layers[il].experts[i];
                            p->fd = model.nemo_expert_file(w, p->offsets[il][i]);
                            if (p->fd < 0 || !ggml_is_quantized(w->type) || !ggml_is_contiguous(w) ||
                                    g.scale_banks[i][0] || g.scale_banks[i][1]) {
                                throw std::runtime_error("Mixed Nano requires packed expert pairs in a single mmap GGUF");
                            }
                        }
                    }
                    const size_t share = size_t(double(mib) * g.host_bytes / devices.front().host_bytes);
                    p->init(share, g.lru, g.banks, true);
                    gpu_slots += g.lru.n_slots;
                    host_slots += p->keys.size();
                }
                nemo_single_pass = true;
                if (iq2_scalable_prefill) {
                    nemo_batch = true;
                }
                LLAMA_LOG_INFO("Mixed Nano: %zu layouts, %zu GPU and %zu host slots, raw GGUF, native sidecars disabled (scalable_prefill=%d)\n",
                        groups.size(), gpu_slots, host_slots, iq2_scalable_prefill ? 1 : 0);
            } else if (use_victims) {
                const auto & g = groups.front();
                if (groups.size() != 1 || devices.size() != 1 || fixed_layout || cpu_share || oracle_enabled ||
                    g.ref.size() != 2 || g.lru.n_expert != 512 || !devices.front().copy_set) {
                    throw std::runtime_error("Nemo victim cache requires a single CUDA expert pool");
                }
                pager = std::make_unique<llama_nemo_pager>();
                pager->offsets.resize(layers.size());
                for (int il : g.layers) {
                    for (size_t i = 0; i < 2; ++i) {
                        const auto * w = layers[il].experts[i];
                        pager->fd = model.nemo_expert_file(w, pager->offsets[il][i]);
                        if (pager->fd < 0 || w->type != GGML_TYPE_MXFP4 || w->nb[2] != pager->projection ||
                            !ggml_is_contiguous(w) || g.scale_banks[i][0] || g.scale_banks[i][1]) {
                            throw std::runtime_error("Nemo pager requires a single mmap GGUF with native MXFP4 pairs");
                        }
                    }
                }
                pager->init(std::atoi(budget), g.lru, g.banks);
                if (const char * e = std::getenv("BEL_NEMO_SENTINEL"); e && std::atoi(e)) {
                    if (!pager->reuse || pager->reuse->horizon || !nm_pin || pager->pf_cap || g.lru.clock.size() != 40) {
                        throw std::runtime_error("Sentinel needs the Nano reuse pager without Horizon or prefetch");
                    }
                    auto & policy = *pager->reuse;
                    auto & sentinel = policy.sentinel.emplace(policy.prior.size());
                    for (int il : g.layers) {
                        const auto * b = model.layers[il].ffn_exp_probs_b;
                        if (!b || b->type != GGML_TYPE_F32 || ggml_nelements(b) != 512 || !ggml_is_contiguous(b)) {
                            throw std::runtime_error("Sentinel needs F32 expert biases");
                        }
                        ggml_backend_tensor_get(b, sentinel.bias.data() + il*512, 0, 512*sizeof(float));
                    }
                }
                if (pager->n29) {
                    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices.front().backend));
                    auto get = reinterpret_cast<const ggml_cuda_n29 * (*)()>(ggml_backend_reg_get_proc_address(reg, "ggml_cuda_n29_get"));
                    pager->n29->init(get ? get() : nullptr, pager->stream, pager->banks[0], pager->banks[1], g.lru.n_slots,
                            pager->keys.size(), pager->host(0, 0) - pager->memory, pager->host_stride, pager->d_memory);
                }
                if (llama_nemo_n28::requested()) {
                    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices.front().backend));
                    auto sd = (llama_nemo_n28::set_descs_fn) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_n28_set_descs");
                    auto r2c = (llama_nemo_n28::raw_to_col_fn) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_n28_raw_to_col");
                    auto c2r = (llama_nemo_n28::raw_to_col_fn) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_n28_col_to_raw");
                    n28_mgr = std::make_unique<llama_nemo_n28>();
                    n28_mgr->init(pager.get(), g.lru, sd, r2c, c2r);
                }
                nemo_tokpf.init(g.layers);
                if (nemo_tokpf.enabled) {
                    LLAMA_LOG_INFO("Nemo tokpf: enabled (tau=%.2f alpha=%.2f min=%d layers=%d budget=%d pf_cap=%d)\n",
                            nemo_tokpf.tau, nemo_tokpf.alpha, nemo_tokpf.min_count,
                            nemo_tokpf.n_mapped, nemo_tokpf.budget, pager->pf_cap);
                }
                if (pager->reuse && pager->reuse->gpu_evict) {
                    groups.front().lru.victim_ctx = pager->reuse.get();
                    groups.front().lru.victim_score = [](const void * ctx, const moe_cache_lru & lru, int32_t key) {
                        return static_cast<const llama_nemo_reuse *>(ctx)->eviction_score(lru, key);
                    };
                    LLAMA_LOG_INFO("Nemo reuse: enabled N11R GPU eviction scoring\n");
                }
                if (const char * cop = std::getenv("BEL_NEMO_CPU_ORACLE"); cop && *cop) {
                    auto co = std::make_unique<llama_nemo_cpu_oracle>();
                    if (co->load(cop, model)) {
                        LLAMA_LOG_INFO("Nemo CPU oracle: loaded %s (kind=%d dim=%d rank=%d tau=%.3f budget=%d min_il=%d avx2=%d no_copy=%d no_d2d=%d no_pred=%d)\n",
                                cop, co->kind, co->dim, co->rank, co->tau, co->budget, co->min_tgt_blk,
                                (int) co->use_avx2, (int) co->no_copy, (int) co->no_d2d, (int) co->no_predict);
                        nemo_cpu_oracle = std::move(co);
                    } else {
                        LLAMA_LOG_WARN("Nemo CPU oracle: failed to load %s\n", cop);
                    }
                }
                if (const char * len = std::getenv("BEL_NEMO_LAPLACE"); len && std::atoi(len) != 0) {
                    auto lp = std::make_unique<llama_nemo_laplace>();
                    if (lp->load(model)) {
                        std::string hstr;
                        for (size_t i = 0; i < lp->horizons.size(); ++i) {
                            if (i) hstr += ',';
                            hstr += std::to_string(lp->horizons[i]);
                        }
                        LLAMA_LOG_INFO("Nemo Laplace: enabled (mode=%s h=%s shadow=%d tau=%.2f budget=%d min_il=%d pause_dma=%d avx2=%d pairs=%zu gate_mb=%.2f hist_mb=%.2f)\n",
                                llama_nemo_laplace::mode_name(lp->mode), hstr.c_str(), (int) lp->shadow, lp->tau, lp->budget,
                                lp->min_tgt_blk, (int) lp->pause_on_dma, (int) lp->use_avx2, lp->pairs.size(),
                                lp->gate_bytes / 1e6, lp->hist_bytes / 1e6);
                        nemo_laplace = std::move(lp);
                    } else {
                        LLAMA_LOG_WARN("Nemo Laplace: failed to initialize\n");
                    }
                }
                const char * opath = std::getenv("BEL_NEMO_ORACLE");
                if (opath && *opath) {
                    auto no = std::make_unique<llama_nemo_oracle_gpu>();
                    if (no->load(opath, devices.front().backend, (int32_t) layers.size())) {
                        const char * otau = std::getenv("BEL_NEMO_ORACLE_TAU");
                        const char * obud = std::getenv("BEL_NEMO_ORACLE_BUDGET");
                        nemo_oracle_tau = otau ? std::strtof(otau, nullptr) : 0.35f;
                        nemo_oracle_budget = obud ? std::max(1, std::min(10, std::atoi(obud))) : 4;
                        nemo_oracle_mask.fill(1);
                        if (const char * ol = std::getenv("BEL_NEMO_ORACLE_LAYERS"); ol && *ol) {
                            nemo_oracle_mask.fill(0);
                            nemo_oracle_filtered = true;
                            const char * p = ol;
                            while (*p) {
                                char * end = nullptr;
                                long v = std::strtol(p, &end, 10);
                                if (end == p) break;
                                if (v >= 0 && v < (long) nemo_oracle_mask.size()) nemo_oracle_mask[v] = 1;
                                p = (*end == ',') ? end + 1 : end;
                            }
                        }
                        LLAMA_LOG_INFO("Nemo oracle: loaded %s (kind=%d rank=%d n_moe=%d tau=%.3f budget=%d filtered=%d)\n",
                                opath, no->kind, no->rank, no->n_moe, nemo_oracle_tau, nemo_oracle_budget, (int) nemo_oracle_filtered);
                        nemo_oracle = std::move(no);
                    } else {
                        LLAMA_LOG_WARN("Nemo oracle: failed to load %s\n", opath);
                    }
                }
                const char * single = std::getenv("BEL_NEMO_SINGLE_PASS");
                nemo_single_pass = single && std::atoi(single) != 0;
                if (pager->n29 && (!nemo_single_pass || !overlap_enabled)) {
                    throw std::runtime_error("N29 requires single-pass overlap");
                }
                const char * mto = std::getenv("BEL_NEMO_MT_OVERLAP");
                nemo_mt_overlap = nemo_single_pass && pager->n35_mt && (!mto || std::atoi(mto) != 0);
                if (const char * ltb = std::getenv("BEL_NEMO_LAZY_TAIL_BUDGET"); ltb && *ltb) {
                    nemo_lt_budget = std::atoi(ltb);
                }
                if (const char * ltm = std::getenv("BEL_NEMO_LAZY_TAIL_MIN_PREFIX"); ltm && *ltm) {
                    nemo_lt_min_prefix = std::max(1, std::atoi(ltm));
                }
                if (const char * lth = std::getenv("BEL_NEMO_LAZY_TAIL_HOST_BUDGET"); lth && *lth) {
                    nemo_lt_host_budget = std::atoi(lth);
                }
                if (pager->n29 && pager->n29->rows) {
                    const char * sp_env = std::getenv("BEL_NEMO_NB35_SPARSE_DOWN");
                    if (sp_env && std::atoi(sp_env) != 0) {
                        const auto & dev = devices.front();
                        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(dev.backend));
                        struct n35_col_api {
                            void (*pack_col)(void *, const void *, void *);
                            void (*unpack_col)(void *, const void *, void *);
                            void (*set_sparse)(int);
                        };
                        auto get_col = reinterpret_cast<const n35_col_api * (*)()>(ggml_backend_reg_get_proc_address(reg, "ggml_cuda_n35_col_ops"));
                        const auto * col_api = get_col ? get_col() : nullptr;
                        if (!col_api || devices.size() != 1) {
                            throw std::runtime_error("BEL_NEMO_NB35_SPARSE_DOWN requires single-device CUDA n35_col_ops");
                        }
                        pager->n29->set_col_ops(col_api->pack_col, col_api->unpack_col, col_api->set_sparse, true);
                        LLAMA_LOG_INFO("Nemo NB35: sparse 128B-sector DP4A W_down enabled\n");
                    }
                }
                if (const char * e = std::getenv("BEL_NEMO_NB35_GROUPS"); e && std::atoi(e)) {
                    const auto & dev = devices.front();
                    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(dev.backend));
                    auto kernel = reinterpret_cast<llama_nemo_groups::kernel_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_cuda_n35_issue"));
                    auto kernel_ex = reinterpret_cast<llama_nemo_groups::kernel_ex_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_cuda_n35_issue_ex"));
                    int gpu = 0, major = 0, minor = 0;
                    llama_nemo_pager::check(cudaGetDevice(&gpu));
                    llama_nemo_pager::check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, gpu));
                    llama_nemo_pager::check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, gpu));
                    if (!pager->n29 || !pager->n29->rows || pager->async_io || !pager->sched || pager->sched->exp_seg_bytes ||
                            pager->sched->mode != fluxaeros_io_sched::MODE_DOORBELL_V3 || groups.size() != 1 || devices.size() != 1 ||
                            major != 8 || minor != 6 || !dev.stream_record || !dev.wait_event || !kernel || pager->pf_cap ||
                            oracle_enabled || nemo_cpu_oracle || nemo_laplace || nemo_oracle || nemo_tokpf.enabled) {
                        throw std::runtime_error("Nano grouped decode requires SM86, single-device V3 NB35 whole reads without prefetch");
                    }
                    nemo_groups = std::make_unique<llama_nemo_groups>(kernel, kernel_ex, init_ctx(3), dev.buft, groups.front().lru.n_slots, pager->n29->sparse_down, pager->up_early);
                    pager->grouped = true;
                    if (pager->ra_enabled && !nemo_groups->cpu_offload && !pager->up_early && !pager->n29->sparse_down) {
                        llama_nemo_pager::check(cudaStreamCreateWithFlags(&pager->ra_stream, cudaStreamNonBlocking));
                        llama_nemo_pager::check(cudaMallocHost(reinterpret_cast<void **>(&pager->ra_h_scores), 512 * sizeof(float)));
                        nemo_ra_entries.resize(layers.size());
                        nemo_ra_on = true;
                    }
                }
                const char * batch = std::getenv("BEL_NEMO_BATCH");
                nemo_batch = batch && std::atoi(batch) != 0;
                buf_host_size += pager->bytes;
            }
#endif
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
            if (d.buf_dyn) {
                ggml_backend_buffer_set_usage(d.buf_dyn.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB%s for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), (d.buf_size + d.buf_dyn_size)/1024.0/1024.0,
                vmm_page ? " (VMM)" : split_banks ? " (split perm+dyn)" : "", d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
    }

    bool reclaim_enabled() const {
        const char * reclaim = std::getenv("BEL_EXPERT_LAYOUT_RECLAIM");
        return !reclaim || std::strcmp(reclaim, "0") != 0;
    }

    size_t reclaim_expert_interior(const layer & l, int32_t e) const {
#ifdef _POSIX_MAPPED_FILES
        const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
        size_t dropped = 0;
        for (const ggml_tensor * w : l.experts) {
            const size_t bytes = w->nb[2];
            const uintptr_t raw = (uintptr_t) w->data + (size_t) e*bytes;
            const uintptr_t beg = (raw + page - 1) & ~(page - 1);
            const uintptr_t end = (raw + bytes) & ~(page - 1);
            if (end > beg && madvise((void *) beg, end - beg, MADV_DONTNEED) == 0) {
                dropped += end - beg;
            }
        }
        return dropped;
#else
        GGML_UNUSED(l);
        GGML_UNUSED(e);
        return 0;
#endif
    }

    // The layout is an expert permutation per layer. It affects placement only.
    void init_layout() {
        const int32_t hot = hot_per_layer;
        size_t total_cold = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            auto * buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(d.backend));
            if (!buft) throw std::runtime_error("expert layout needs pinned memory");
            int32_t fixed = 0;
            for (int32_t il : g.layers) {
                if (il < 0 || il >= 40) throw std::runtime_error("unexpected expert layer");
                auto & l = layers[il];
                l.host_index.assign(256, -1);
                for (int32_t i = 0; i < 256; ++i) {
                    const int32_t e = layout_order[il*256 + i];
                    if (i < hot) {
                        g.lru.slot_map[il][e] = fixed;
                        g.lru.key_of[fixed++] = g.lru.make_key(il, e);
                    }
                }
                int32_t cold = 0;
                for (int32_t e = 0; e < 256; ++e) {
                    if (g.lru.slot_map[il][e] == g.lru.empty) l.host_index[e] = cold++;
                }
                GGML_ASSERT(cold == l.cold_count);
                total_cold += (size_t) cold;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const auto * w = l.experts[ip];
                    const size_t bytes = w->nb[2];
                    if (!ggml_is_contiguous(w) || w->ne[2] != 256 || bytes > 1024*1024 || !bytes) {
                        throw std::runtime_error("invalid expert tensor for placement");
                    }
                    if (backing_mode == cold_backing_mode::PIN) {
                        if (cold > 0) {
                            l.backing.emplace_back(ggml_backend_buft_alloc_buffer(buft, cold*bytes));
                            if (!l.backing.back()) throw std::runtime_error("cannot allocate cold expert backing");
                            buf_host_size += ggml_backend_buffer_get_size(l.backing.back().get());
                        }
                        auto * base = l.backing.empty() ? nullptr : (uint8_t *) ggml_backend_buffer_get_base(l.backing.back().get());
                        // The original mapping is lazy. Read ahead in bounded runs during the one-time packing pass.
                        for (int32_t e = 0; e < 256; ++e) {
                            const auto * src = (const uint8_t *) w->data + e*bytes;
                            if (e % 16 == 0) {
                                llama_prefetch({ { src, 16*bytes } });
                            }
                            if (l.host_index[e] >= 0) {
                                std::memcpy(base + l.host_index[e]*bytes, src, bytes);
                            } else {
                                ggml_backend_tensor_set(g.banks[ip], src, g.lru.slot_map[il][e]*bytes, bytes);
                            }
                        }
                    } else {
                        for (int32_t i = 0; i < hot; ++i) {
                            const int32_t e = layout_order[il*256 + i];
                            const auto * src = (const uint8_t *) w->data + e*bytes;
                            ggml_backend_tensor_set(g.banks[ip], src, g.lru.slot_map[il][e]*bytes, bytes);
                        }
                    }
                }
            }
#ifdef GGML_USE_CUDA
            if (device_pull) {
                moe_pull_state state = {};
                state.next = fixed;
                std::fill_n(state.owner, 2560, -1);
                g.directory.reset(ggml_backend_buft_alloc_buffer(d.buft, sizeof(state)));
                if (!g.directory) throw std::runtime_error("cannot allocate expert directory");
                auto * directory = (moe_pull_state *) ggml_backend_buffer_get_base(g.directory.get());
                for (int i = 0; i < 10; ++i) {
                    const int il = g.layers[i];
                    auto & l = layers[il];
                    l.pull = { directory, i, fixed, g.n_slots, {}, {}, {} };
                    for (int ip = 0; ip < 3; ++ip) {
                        void * mapped = nullptr;
                        if (!l.backing.empty()) {
                            void * host = ggml_backend_buffer_get_base(l.backing[ip].get());
                            if (cudaHostGetDevicePointer(&mapped, host, 0) != cudaSuccess) {
                                throw std::runtime_error("expert backing is not mapped");
                            }
                        }
                        l.pull.host[ip] = mapped;
                        l.pull.bank[ip] = g.banks[ip]->data;
                        GGML_ASSERT(g.banks[ip]->nb[2] % 4096 == 0);
                        l.pull.vectors[ip] = g.banks[ip]->nb[2]/16;
                    }
                    for (int e = 0; e < 256; ++e) {
                        state.host[256*i + e] = l.host_index[e];
                        state.slot[256*i + e] = l.host_index[e] < 0 ? g.lru.slot_map[il][e] : -1;
                    }
                    l.dispatch = { moe_pull_launch, &l.pull, true };
                }
                if (cudaMemcpy(directory, &state, sizeof(state), cudaMemcpyHostToDevice) != cudaSuccess) {
                    throw std::runtime_error("cannot initialize expert directory");
                }
            }
#endif
            // Detach permanent slots from the free list.
            GGML_ASSERT(fixed == g.perm_slots);
            g.lru.set_fixed(fixed);
            if (split_banks) {
                for (int32_t il : g.layers) {
                    layer & l = layers[il];
                    std::vector<int32_t> perm_ids(256, g.perm_slots);
                    for (int32_t e = 0; e < 256; ++e) {
                        if (g.lru.slot_map[il][e] < g.perm_slots) {
                            perm_ids[e] = g.lru.slot_map[il][e];
                        }
                    }
                    ggml_backend_tensor_set(l.slot_map_perm, perm_ids.data(), 0, ggml_nbytes(l.slot_map_perm));
                }
            }
            LLAMA_LOG_INFO("%s: layers %d-%d, %d permanent, %d dynamic slots%s\n",
                    __func__, g.layers.front(), g.layers.back(), fixed, g.n_slots - fixed,
                    split_banks ? " (split)" : "");
        }

        if (backing_mode != cold_backing_mode::PIN) {
            const device & d = devices[0];
            auto * buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(d.backend));
            if (!buft) throw std::runtime_error("selective expert backing needs pinned memory");
            const auto & ref = groups[0].ref;
            sel_back.proj_off[0] = 0;
            for (size_t ip = 0; ip < 3; ++ip) {
                sel_back.proj_bytes[ip] = ref[ip]->nb[2];
                if (ip > 0) sel_back.proj_off[ip] = sel_back.proj_off[ip - 1] + sel_back.proj_bytes[ip - 1];
            }
            sel_back.expert_bytes = sel_back.proj_off[2] + sel_back.proj_bytes[2];

            size_t n_stage = 16;
            if (const char * se = std::getenv("BEL_EXPERT_STAGE_SLOTS"); se && *se) {
                n_stage = (size_t) std::clamp(std::atoi(se), 4, 64);
            }
            sel_back.stage_slots = n_stage;
            sel_back.stage_buf.reset(ggml_backend_buft_alloc_buffer(buft, n_stage*sel_back.expert_bytes));
            if (!sel_back.stage_buf) throw std::runtime_error("cannot allocate expert staging buffer");
            sel_back.stage_base = (uint8_t *) ggml_backend_buffer_get_base(sel_back.stage_buf.get());
            buf_host_size += ggml_backend_buffer_get_size(sel_back.stage_buf.get());
            sel_back.stage_ev.assign(n_stage, nullptr);
            sel_back.stage_busy.assign(n_stage, 0);
#ifdef GGML_USE_CUDA
            for (size_t s = 0; s < n_stage; ++s) {
                cudaEvent_t ev = nullptr;
                if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                    throw std::runtime_error("cannot create expert staging event");
                }
                sel_back.stage_ev[s] = ev;
            }
#endif
            if (const char * pe = std::getenv("BEL_EXPERT_FILE_PREAD"); pe && *pe && std::strcmp(pe, "0") != 0) {
                const char * gpath = std::getenv("BEL_EXPERT_GGUF_PATH");
                bool ok = false;
                if (gpath && *gpath) {
                    struct gguf_init_params gp { true, nullptr };
                    struct shard_ent { struct gguf_context * ctx; int fd; int64_t data_off; };
                    std::vector<shard_ent> shards;
                    std::string first = gpath;
                    if (struct gguf_context * c0 = gguf_init_from_file(first.c_str(), gp)) {
                        int n_split = 1;
                        if (const int kid = gguf_find_key(c0, "split.count"); kid >= 0) {
                            n_split = gguf_get_val_u16(c0, kid);
                        }
                        std::vector<std::string> paths = { first };
                        const size_t pos = first.find("-00001-of-");
                        for (int i = 1; i < n_split; ++i) {
                            std::string pth = first;
                            if (pos != std::string::npos) {
                                char num[16];
                                std::snprintf(num, sizeof(num), "-%05d-of-", i + 1);
                                pth.replace(pos, 10, num);
                            }
                            paths.push_back(pth);
                        }
                        ok = true;
                        for (const std::string & pth : paths) {
                            struct gguf_context * ctx = pth == first ? c0 : gguf_init_from_file(pth.c_str(), gp);
#ifndef _WIN32
                            const int fd = ::open(pth.c_str(), O_RDONLY);
#else
                            const int fd = -1;
                            GGML_UNUSED(pth);
#endif
                            if (!ctx || fd < 0) {
                                if (ctx && ctx != c0) gguf_free(ctx);
                                ok = false;
                                break;
                            }
                            shards.push_back({ ctx, fd, (int64_t) gguf_get_data_offset(ctx) });
                            sel_back.pread_fds.push_back(fd);
                        }
                        if (ok) {
                            static const char * role_names[3] = { "gate", "up", "down" };
                            for (int32_t il = 0; il < 40 && ok; ++il) {
                                for (size_t ip = 0; ip < 3; ++ip) {
                                    char name[128];
                                    std::snprintf(name, sizeof(name), "blk.%d.ffn_%s_exps.weight", il, role_names[ip]);
                                    bool found = false;
                                    for (const auto & sh : shards) {
                                        const int64_t tid = gguf_find_tensor(sh.ctx, name);
                                        if (tid < 0) continue;
                                        const int64_t tbytes = (int64_t) gguf_get_tensor_size(sh.ctx, tid);
                                        if (tbytes % 256 != 0 || (size_t) (tbytes/256) != sel_back.proj_bytes[ip]) { ok = false; break; }
                                        sel_back.pread_tab[il][ip] = { sh.fd, (uint64_t) (sh.data_off + gguf_get_tensor_offset(sh.ctx, tid)) };
                                        found = true;
                                        break;
                                    }
                                    if (!found) { ok = false; break; }
                                }
                            }
                        }
                        for (auto & sh : shards) {
                            gguf_free(sh.ctx);
                        }
                    }
                }
                if (ok) {
                    sel_back.file_pread = true;
                    LLAMA_LOG_INFO("%s: buffered pread staging fills enabled (%zu fds)\n", __func__, sel_back.pread_fds.size());
                } else {
                    LLAMA_LOG_WARN("%s: BEL_EXPERT_FILE_PREAD requested but GGUF index init failed; using memcpy fills\n", __func__);
                    sel_back.pread_close();
                }
            }

            if (backing_mode == cold_backing_mode::TIER1) {
                const size_t cap_slots = std::min<size_t>(total_cold, (size_t) ((backing_pin_mib*1048576ULL)/sel_back.expert_bytes));
                if (cap_slots > 0) {
                    sel_back.tier1_slots = cap_slots;
                    sel_back.tier1_buf.reset(ggml_backend_buft_alloc_buffer(buft, cap_slots*sel_back.expert_bytes));
                    if (!sel_back.tier1_buf) throw std::runtime_error("cannot allocate Tier-1 pinned expert cache");
                    sel_back.tier1_base = (uint8_t *) ggml_backend_buffer_get_base(sel_back.tier1_buf.get());
                    buf_host_size += ggml_backend_buffer_get_size(sel_back.tier1_buf.get());
                    sel_back.tier1_slot_of.assign(40*256, -1);
                    sel_back.tier1_key_of.assign(cap_slots, -1);
                    sel_back.tier1_prev.resize(cap_slots);
                    sel_back.tier1_next.resize(cap_slots);
                    sel_back.tier1_ev.assign(cap_slots, nullptr);
                    sel_back.tier1_busy.assign(cap_slots, 0);
                    for (size_t s = 0; s < cap_slots; ++s) {
                        sel_back.tier1_prev[s] = (int32_t) s - 1;
                        sel_back.tier1_next[s] = s + 1 < cap_slots ? (int32_t) s + 1 : -1;
#ifdef GGML_USE_CUDA
                        cudaEvent_t ev = nullptr;
                        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                            throw std::runtime_error("cannot create Tier-1 event");
                        }
                        sel_back.tier1_ev[s] = ev;
#endif
                    }
                    // Segmented Tier-1: a protected static segment seeded by layout rank
                    // (never evicted) plus a probationary LRU segment whose slots are
                    // the only victims. BEL_EXPERT_TIER1_PROTECTED_PCT (default 100:
                    // offline sim and the segmented live run both showed the
                    // probationary segment producing no hits while adding admission
                    // copy cost; set <100 to experiment).
                    int protected_pct = 100;
                    if (const char * pp = std::getenv("BEL_EXPERT_TIER1_PROTECTED_PCT"); pp && *pp) {
                        protected_pct = std::clamp(std::atoi(pp), 0, 100);
                    }
                    if (const char * aa = std::getenv("BEL_EXPERT_TIER1_ADMIT_AFTER"); aa && *aa) {
                        sel_back.tier1_admit_after = std::clamp(std::atoi(aa), 0, 255);
                    }
                    sel_back.tier1_protected = cap_slots*(size_t) protected_pct/100;
                    sel_back.tier1_count.assign(40*256, 0);
                    // build the probationary chain over [protected, cap_slots) only
                    for (size_t s = sel_back.tier1_protected; s < cap_slots; ++s) {
                        sel_back.tier1_prev[s] = s > sel_back.tier1_protected ? (int32_t) s - 1 : -1;
                        sel_back.tier1_next[s] = s + 1 < cap_slots ? (int32_t) s + 1 : -1;
                    }
                    if (sel_back.tier1_protected < cap_slots) {
                        sel_back.tier1_head = (int32_t) sel_back.tier1_protected;
                        sel_back.tier1_tail = (int32_t) cap_slots - 1;
                    } else {
                        sel_back.tier1_head = sel_back.tier1_tail = -1;
                    }

                    // Pre-warm the protected segment with the hottest cold experts by Tier-1 or layout rank.
                    const std::vector<uint8_t> & t1_order = tier1_layout_order.empty() ? layout_order : tier1_layout_order;
                    const int32_t rank_start = tier1_layout_order.empty() ? hot : 0;
                    size_t slot = 0;
                    for (int32_t rank = rank_start; rank < 256 && slot < sel_back.tier1_protected; ++rank) {
                        for (int32_t il = 0; il < 40 && slot < sel_back.tier1_protected; ++il) {
                            const int32_t e = t1_order[il*256 + rank];
                            const layer & l = layers[il];
                            if (l.host_index[e] < 0) {
                                continue;
                            }
                            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                                const size_t bytes = sel_back.proj_bytes[ip];
                                std::memcpy(sel_back.tier1_ptr((int32_t) slot, ip),
                                        (const uint8_t *) l.experts[ip]->data + (size_t) e*bytes, bytes);
                            }
                            const int32_t key = il*256 + e;
                            sel_back.tier1_key_of[slot] = key;
                            sel_back.tier1_slot_of[key] = (int32_t) slot;
                            ++slot;
                        }
                    }
                }
            }
        }

        if (reclaim_enabled()) {
            for (auto & d : devices) {
                ggml_backend_synchronize(d.backend);
            }
            size_t dropped = 0;
            if (backing_mode == cold_backing_mode::PIN) {
#ifdef _POSIX_MAPPED_FILES
                const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
                for (group & g : groups) {
                    for (int32_t il : g.layers) {
                        for (const ggml_tensor * w : layers[il].experts) {
                            const uintptr_t beg = (uintptr_t) w->data & ~(page - 1);
                            const uintptr_t end = ((uintptr_t) w->data + ggml_nbytes(w) + page - 1) & ~(page - 1);
                            if (end > beg && madvise((void *) beg, end - beg, MADV_DONTNEED) == 0) {
                                dropped += end - beg;
                            }
                        }
                    }
                }
#endif
            } else {
                for (const group & g : groups) {
                    for (int32_t il : g.layers) {
                        const layer & l = layers[il];
                        for (int32_t e = 0; e < 256; ++e) {
                            if (l.host_index[e] < 0 || (!sel_back.tier1_slot_of.empty() && sel_back.tier1_slot_of[il*256 + e] >= 0)) {
                                dropped += reclaim_expert_interior(l, e);
                            }
                        }
                    }
                }
            }
            const char * mname = backing_mode == cold_backing_mode::PIN ? "pin" :
                (backing_mode == cold_backing_mode::TIER1 ? "tier1" : "file");
            LLAMA_LOG_INFO("%s: backing=%s, released %.2f MiB of mapped expert pages (tier1=%.2f MiB/%zu slots, staging=%.2f MiB/%zu slots)\n",
                    __func__, mname, dropped/1048576.0,
                    sel_back.tier1_slots*sel_back.expert_bytes/1048576.0, sel_back.tier1_slots,
                    sel_back.stage_slots*sel_back.expert_bytes/1048576.0, sel_back.stage_slots);
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        if (iq2_union_calls) {
            fprintf(stderr, "mixed-prompt: layers=%llu mean=%.2f max=%llu overflow=%llu unique=%llu gpu=%llu host=%llu saves=%llu aligned_read=%llu\n",
                    (unsigned long long) iq2_union_calls, double(iq2_sum_union) / iq2_union_calls,
                    (unsigned long long) iq2_max_union, (unsigned long long) iq2_chunk_overflow_calls,
                    (unsigned long long) iq2_sum_union, (unsigned long long) iq2_hits, (unsigned long long) iq2_host,
                    (unsigned long long) iq2_saves, (unsigned long long) iq2_read);
        }
        wait_pf_worker();
        if (pf_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(pf_mu);
                pf_stop = true;
            }
            pf_cv.notify_one();
            pf_thread.join();
        }
#ifdef GGML_USE_CUDA
        if (device_pull && telemetry_enabled) {
            for (auto & g : groups) {
                if (!g.directory) continue;
                moe_pull_state state;
                if (cudaMemcpy(&state, ggml_backend_buffer_get_base(g.directory.get()), sizeof(state), cudaMemcpyDeviceToHost) != cudaSuccess) continue;
                for (int i = 0; i < 10; ++i) {
                    auto & l = layers[g.layers[i]];
                    l.telemetry_token_refs = state.decode[i];
                    l.telemetry_misses = state.misses[i];
                    l.telemetry_hits = 8*state.decode[i] - state.misses[i];
                    l.telemetry_h2d_bytes = state.misses[i]*g.host_bytes/2560;
                }
            }
        }
#endif
        sel_back.pread_close();
        sel_back.release_events();
        log_stats();
        if (telemetry_enabled) {
            const char * path = std::getenv("BEL_EXEC_TELEMETRY_JSONL");
            FILE * output = path != nullptr ? std::fopen(path, "a") : nullptr;
            if (output != nullptr) {
                std::fprintf(output, "{\"record_type\":\"expert_cache_summary\",\"scope\":\"%s\",\"layers\":[",
                        device_pull ? "single_row_lookups" : "cache_instance");
                bool first = true;
                for (size_t il = 0; il < layers.size(); ++il) {
                    const layer & l = layers[il];
                    if (l.telemetry_token_refs == 0) continue;
                    std::fprintf(output, "%s{\"layer\":%zu,\"token_refs\":%llu,\"hits\":%llu,\"misses\":%llu,\"misses_per_token\":%.9f,\"cpu_misses\":%llu,\"h2d_bytes\":%llu,\"exposed_transfer_wait_us\":%llu}",
                        first ? "" : ",", il,
                        (unsigned long long) l.telemetry_token_refs,
                        (unsigned long long) l.telemetry_hits,
                        (unsigned long long) l.telemetry_misses,
                        (double) l.telemetry_misses / l.telemetry_token_refs,
                        (unsigned long long) l.telemetry_cpu_misses,
                        (unsigned long long) l.telemetry_h2d_bytes,
                        (unsigned long long) l.telemetry_exposed_wait_us);
                    first = false;
                }
                std::fprintf(output, "]}\n");
                std::fclose(output);
            }
        }
        if (trace != nullptr) {
            fclose(trace);
        }
        if (nemo_prof_fp != nullptr) {
            // The per-upload proc sample ends before asynchronous completions. Count successful reads separately.
            uint64_t reads = 0, bytes = 0;
            uint64_t pf_sub = 0, pf_b = 0, pf_h = 0, pf_on = 0, pf_lt = 0, pf_ws = 0;
            int direct = -1;
#if defined(__linux__) && defined(GGML_USE_CUDA)
            for (const auto & g : groups) {
                if (g.mixed_pager) {
                    reads += g.mixed_pager->completed_reads;
                    bytes += g.mixed_pager->completed_bytes;
                    direct = (fcntl(g.mixed_pager->fd, F_GETFL) & O_DIRECT) != 0;
                }
            }
            if (pager) {
                reads = pager->completed_reads;
                bytes = pager->completed_bytes;
                pf_sub = pager->pf_submitted;
                pf_b = pager->pf_bytes;
                pf_h = pager->pf_hits;
                pf_on = pager->pf_ontime;
                pf_lt = pager->pf_late;
                pf_ws = pager->pf_wasted;
                if (pager->pf_slice) {
                    LLAMA_LOG_INFO("Nemo sliced prefetch: wasted_bytes=%llu promoted_tails=%llu\n",
                            (unsigned long long) pager->pf_waste_bytes, (unsigned long long) pager->pf_promoted);
                }
                const int flags = fcntl(pager->use_nss ? pager->nss_fd : pager->fd, F_GETFL);
                if (flags >= 0) {
                    direct = (flags & O_DIRECT) != 0;
                }
            }
#endif
            std::fprintf(nemo_prof_fp,
                "\n],\"summary\":{\"lookups\":%llu,\"hits\":%llu,\"misses\":%llu,"
                "\"h2d_bytes\":%llu,\"phys_read_bytes\":%llu,\"minor_faults\":%llu,\"major_faults\":%llu,"
                "\"uring_reads\":%llu,\"uring_bytes\":%llu,\"direct_io\":%d,"
                "\"pf_submitted\":%llu,\"pf_bytes\":%llu,\"pf_hits\":%llu,\"pf_ontime\":%llu,\"pf_late\":%llu,\"pf_wasted\":%llu,"
                "\"d2h_sync_ms\":%.3f,\"plan_ms\":%.3f,\"fill_upload_ms\":%.3f,\"exposed_wait_ms\":%.3f,\"between_lookups_ms\":%.3f}}\n",
                (unsigned long long) nemo_lookups, (unsigned long long) nemo_hits, (unsigned long long) nemo_misses,
                (unsigned long long) nemo_h2d_bytes, (unsigned long long) nemo_sum_phys_read_bytes,
                (unsigned long long) nemo_sum_minor_faults, (unsigned long long) nemo_sum_major_faults,
                (unsigned long long) reads, (unsigned long long) bytes, direct,
                (unsigned long long) pf_sub, (unsigned long long) pf_b, (unsigned long long) pf_h,
                (unsigned long long) pf_on, (unsigned long long) pf_lt, (unsigned long long) pf_ws,
                nemo_sum_d2h_sync_ns / 1e6, nemo_sum_plan_ns / 1e6, nemo_sum_fill_upload_ns / 1e6,
                nemo_sum_wait_ns / 1e6, nemo_sum_between_ns / 1e6);
            std::fclose(nemo_prof_fp);
            nemo_prof_fp = nullptr;
        }
    }

    void init_oracle(const llama_model & model) {
        if (!overlap_enabled || devices.size() != 1 || groups.empty()) {
            return;
        }
        const char * path = getenv("BEL_QWEN4_ORACLE");
        if (path == nullptr || *path == '\0') {
            return;
        }
        const device & d = devices[0];
        if (d.copy_set == nullptr || d.pf_record == nullptr || d.pf_query == nullptr) {
            return;
        }
        float tau_ov = -1.0f;
        if (const char * t = getenv("BEL_QWEN4_ORACLE_TAU"); t != nullptr && *t != '\0') {
            tau_ov = std::strtof(t, nullptr);
        }
        if (const char * m = getenv("BEL_QWEN4_ORACLE_MIN_TOKENS"); m != nullptr && *m != '\0') {
            oracle_min_tok = std::clamp(std::atoi(m), 1, moe_q4o3_oracle::k_max_tok);
        }
        if (const char * c = getenv("BEL_QWEN4_ORACLE_MAX_PREFETCH"); c != nullptr && *c != '\0') {
            oracle_max_pf = std::clamp(std::atoi(c), 1, 32);
        }
        if (const char * s = getenv("BEL_QWEN4_ORACLE_SYNC"); s != nullptr && *s != '\0') {
            oracle_sync = std::atoi(s) != 0;
        }
        if (!oracle.load(path, tau_ov)) {
            return;
        }
        const group & g0 = groups[0];
        if (oracle.n_expert != g0.ref[0]->ne[2] || oracle.d_in != (int32_t) model.hparams.n_embd) {
            LLAMA_LOG_WARN("%s: Q4O3 shape mismatch (oracle d_in=%d ne=%d vs model d_in=%u ne=%lld)\n",
                    __func__, oracle.d_in, oracle.n_expert, model.hparams.n_embd, (long long) g0.ref[0]->ne[2]);
            return;
        }
        for (size_t hi = 0; hi < oracle.heads.size(); ++hi) {
            const int32_t sil = oracle.heads[hi].src_il;
            const int32_t til = oracle.heads[hi].tgt_il;
            if (sil >= 0 && sil < (int32_t) layers.size() && til >= 0 && til < (int32_t) layers.size() &&
                layers[sil].ig == 0 && layers[til].ig == 0) {
                layers[sil].oracle_head = (int32_t) hi;
                layers[sil].oracle_tgt = til;
            }
        }
        if (auto * hbuft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(d.backend))) {
            const size_t bytes = (size_t) moe_q4o3_oracle::k_max_tok * oracle.d_in * sizeof(float);
            if (auto * b = ggml_backend_buft_alloc_buffer(hbuft, bytes)) {
                buf_cur_pin.reset(b);
                cur_pin = (float *) ggml_backend_buffer_get_base(b);
            }
        }
        if (!cur_pin) {
            return;
        }
        // pre-create CUDA copy stream and prefetch event on main thread before spawning worker
        d.pf_record(d.backend);
        oracle_enabled = true;
        if (!oracle_sync) {
            pf_thread = std::thread([this]() { pf_worker_loop(); });
        }
    }

    void wait_pf_worker() const {
        if (!oracle_enabled || oracle_sync) {
            return;
        }
        std::unique_lock<std::mutex> lk(pf_mu);
        pf_cv.wait(lk, [this]() { return !pf_busy; });
    }

    void run_pf_task(int32_t head_idx, int32_t src_il, int32_t tgt_il, int32_t n_tokens) {
        const auto t0 = std::chrono::steady_clock::now();
        layer & tgt_l = layers[tgt_il];
        group & g = groups[tgt_l.ig];
        const device & d = devices[g.id];

        std::array<float, 512> max_logits;
        GGML_ASSERT(oracle.n_expert <= (int32_t) max_logits.size());
        oracle.predict_max_logits(head_idx, cur_pin, n_tokens, max_logits.data());

        pf_cand.clear();
        const int32_t * tgt_slots = g.lru.slot_map[tgt_il];
        for (int32_t e = 0; e < oracle.n_expert; ++e) {
            if (tgt_slots[e] == g.lru.empty && max_logits[e] >= oracle.logit_tau) {
                pf_cand.emplace_back(max_logits[e], e);
            }
        }
        pf_selected.clear();
        if (!pf_cand.empty()) {
            const size_t keep = std::min<size_t>(pf_cand.size(), (size_t) oracle_max_pf);
            if (pf_cand.size() > keep) {
                std::partial_sort(pf_cand.begin(), pf_cand.begin() + keep, pf_cand.end(),
                    [](const auto & a, const auto & b) { return a.first > b.first; });
            }
            for (size_t i = 0; i < keep; ++i) {
                pf_selected.push_back(pf_cand[i].second);
            }
            std::sort(pf_selected.begin(), pf_selected.end());
            g.lru.prefetch(tgt_il, src_il, pf_selected, pf_fills);
            if (!pf_fills.empty()) {
                const size_t bytes = upload_fill_vec(pf_fills, tgt_il, tgt_l, g, d, true);
                d.pf_record(d.backend);
                tgt_l.pf_inflight = pf_fills;
                stats_oracle.bytes += bytes;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        stats_oracle.calls++;
        stats_oracle.cpu_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    void pf_worker_loop() {
        while (true) {
            int32_t h = -1, sil = -1, til = -1, nt = 0;
            {
                std::unique_lock<std::mutex> lk(pf_mu);
                pf_cv.wait(lk, [this]() { return pf_stop || pf_busy; });
                if (pf_stop) {
                    return;
                }
                h = pf_head;
                sil = pf_src_il;
                til = pf_tgt_il;
                nt = pf_n_tok;
            }
            run_pf_task(h, sil, til, nt);
            {
                std::lock_guard<std::mutex> lk(pf_mu);
                pf_busy = false;
            }
            pf_cv.notify_one();
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];
        const group & g = groups[l.ig];
        const int32_t dyn_slots = g.n_slots - g.perm_slots;
        const int64_t cold_cap  = fixed_layout ? l.cold_count : l.slot_map->ne[1];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        // The Nano pager can stage the union of a whole layer once for grouped MMQ.
        const int64_t limit = nemo_batch ? (iq2_scalable_prefill && std::getenv("BEL_NEMO_IQ2_TILE") ? 4096 : 2048) : max_batch;
        const bool mixed_chunked =
#if defined(__linux__) && defined(GGML_USE_CUDA)
            iq2_scalable_prefill && g.mixed_pager != nullptr && g.n_slots > 0;
#else
            false;
#endif
        if (n_tokens == 0 || (!fixed_layout && n_tokens > limit) || (!mixed_chunked && std::min(n_tokens*n_expert_used, cold_cap) > dyn_slots)) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w, llama_moe_cache_bank bank = LLAMA_MOE_CACHE_BANK_DEFAULT) const {
        const auto it = bindings.find(w);
        if (it == bindings.end()) return nullptr;
        if (bank == LLAMA_MOE_CACHE_BANK_DYN && split_banks) {
            return it->second.dyn_cached;
        }
        return it->second.cached;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, llama_moe_cache_bank bank = LLAMA_MOE_CACHE_BANK_DEFAULT) const {
        const auto it = bindings.find(w);
        if (it == bindings.end()) return nullptr;
        if (bank == LLAMA_MOE_CACHE_BANK_DYN && split_banks) {
            return it->second.dyn_scales[kind];
        }
        return it->second.scales[kind];
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        const bool is_perm = split_banks && slots[e] < g.perm_slots;
        const int32_t seg_end = is_perm ? g.perm_slots : g.n_slots;
        const int32_t base_off = (split_banks && !is_perm) ? g.perm_slots : 0;
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < seg_end && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = (split_banks && !is_perm) ? g.dyn_banks[b.ip] : g.banks[b.ip];
        const int32_t local_slot = slots[e] - base_off;
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], local_slot*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    size_t upload_cold_expert(int32_t il, int32_t expert, int32_t slot, const layer & l, group & g, const device & d, bool use_copy_stream) const {
        auto set_fn = use_copy_stream ? d.copy_set : ggml_backend_tensor_set_async;
        const int32_t target_slot = split_banks ? (slot - g.perm_slots) : slot;
        GGML_ASSERT(target_slot >= 0);
        size_t bytes = 0;
        const bool tm = sel_back.timing;
        long tm_minor0 = 0, tm_major0 = 0;
        if (tm) {
            sel_back.tm_faults(tm_minor0, tm_major0);
            sel_back.tm_fills++;
        }
        auto tm_seg = [&](uint64_t & counter, uint64_t t0) {
            if (tm) counter += sel_back.tm_now_ns() - t0;
        };
        if (backing_mode == cold_backing_mode::TIER1 && sel_back.tier1_slots > 0) {
            const int32_t key = il*256 + expert;
            int32_t ts = sel_back.tier1_slot_of[key];
            if (ts >= 0) {
                sel_back.touch(ts);
                sel_back.tier1_hits++;
                if ((size_t) ts < sel_back.tier1_protected) {
                    sel_back.tier1_protected_hits++;
                }
                const uint64_t te0 = tm ? sel_back.tm_now_ns() : 0;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const size_t esz = sel_back.proj_bytes[ip];
                    ggml_tensor * bank = split_banks ? g.dyn_banks[ip] : g.banks[ip];
                    set_fn(d.backend, bank, sel_back.tier1_ptr(ts, ip), (size_t) target_slot*esz, esz);
                    bytes += esz;
                }
                tm_seg(sel_back.tm_enqueue_ns, te0);
                sel_back.record_slot(d, sel_back.tier1_ev[ts], sel_back.tier1_busy[ts], use_copy_stream);
                goto upload_scales;
            }
            sel_back.tier1_misses++;
            bool admit = false;
            if (use_copy_stream && sel_back.tier1_protected < sel_back.tier1_slots && !sel_back.tier1_count.empty()) {
                uint8_t & cnt = sel_back.tier1_count[key];
                if (cnt < 255) {
                    cnt++;
                }
                admit = sel_back.tier1_admit_after > 0 && cnt >= (uint8_t) sel_back.tier1_admit_after;
                if (admit) {
                    cnt = 0;
                }
            }
            if (admit) {
                ts = sel_back.victim();
                sel_back.tier1_admits++;
                const uint64_t tw0 = tm ? sel_back.tm_now_ns() : 0;
                sel_back.wait_slot(d, sel_back.tier1_ev[ts], sel_back.tier1_busy[ts]);
                tm_seg(sel_back.tm_wait_ns, tw0);
                const int32_t old_key = sel_back.tier1_key_of[ts];
                if (old_key >= 0) {
                    sel_back.tier1_slot_of[old_key] = -1;
                    sel_back.tier1_evicts++;
                }
                const uint64_t tm0 = tm ? sel_back.tm_now_ns() : 0;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const size_t esz = sel_back.proj_bytes[ip];
                    std::memcpy(sel_back.tier1_ptr(ts, ip), (const uint8_t *) l.experts[ip]->data + (size_t) expert*esz, esz);
                    if (tm) sel_back.tm_memcpy_bytes += esz;
                }
                tm_seg(sel_back.tm_memcpy_ns, tm0);
                sel_back.tier1_key_of[ts] = key;
                sel_back.tier1_slot_of[key] = ts;
                sel_back.touch(ts);
                const uint64_t te0 = tm ? sel_back.tm_now_ns() : 0;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const size_t esz = sel_back.proj_bytes[ip];
                    ggml_tensor * bank = split_banks ? g.dyn_banks[ip] : g.banks[ip];
                    set_fn(d.backend, bank, sel_back.tier1_ptr(ts, ip), (size_t) target_slot*esz, esz);
                    bytes += esz;
                }
                tm_seg(sel_back.tm_enqueue_ns, te0);
                sel_back.record_slot(d, sel_back.tier1_ev[ts], sel_back.tier1_busy[ts], use_copy_stream);
                goto upload_scales;
            }
        }
        {
            const size_t ss = sel_back.stage_cursor;
            sel_back.stage_cursor = (ss + 1)%sel_back.stage_slots;
            const uint64_t tw0 = tm ? sel_back.tm_now_ns() : 0;
            sel_back.wait_slot(d, sel_back.stage_ev[ss], sel_back.stage_busy[ss], &sel_back.stage_waits);
            tm_seg(sel_back.tm_wait_ns, tw0);
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const size_t esz = sel_back.proj_bytes[ip];
                ggml_tensor * bank = split_banks ? g.dyn_banks[ip] : g.banks[ip];
                const uint64_t tm0 = tm ? sel_back.tm_now_ns() : 0;
                bool read_ok = false;
                if (sel_back.file_pread && sel_back.pread_tab[il][ip].fd >= 0) {
                    const auto & ps = sel_back.pread_tab[il][ip];
                    read_ok = sel_back.pread_full(ps.fd, sel_back.stage_ptr(ss, ip), esz, ps.base + (uint64_t) expert*esz);
                }
                if (!read_ok) {
                    std::memcpy(sel_back.stage_ptr(ss, ip), (const uint8_t *) l.experts[ip]->data + (size_t) expert*esz, esz);
                }
                tm_seg(sel_back.tm_memcpy_ns, tm0);
                if (tm) sel_back.tm_memcpy_bytes += esz;
                const uint64_t te0 = tm ? sel_back.tm_now_ns() : 0;
                set_fn(d.backend, bank, sel_back.stage_ptr(ss, ip), (size_t) target_slot*esz, esz);
                tm_seg(sel_back.tm_enqueue_ns, te0);
                bytes += esz;
            }
            sel_back.record_slot(d, sel_back.stage_ev[ss], sel_back.stage_busy[ss], use_copy_stream);
            sel_back.stage_copies++;
        }
    upload_scales:
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                ggml_tensor * scale_bank = split_banks ? g.dyn_scale_banks[ip][k] : g.scale_banks[ip][k];
                if (scale_bank != nullptr) {
                    const int64_t rows = g.scale_rows[ip][k];
                    const size_t scale_size = rows*sizeof(float);
                    set_fn(d.backend, scale_bank, l.scales[ip][k].data() + expert*rows, target_slot*scale_size, scale_size);
                    bytes += scale_size;
                }
            }
        }
        if (tm) {
            long tm_minor1 = 0, tm_major1 = 0;
            sel_back.tm_faults(tm_minor1, tm_major1);
            sel_back.tm_minor_faults += (uint64_t) (tm_minor1 - tm_minor0);
            sel_back.tm_major_faults += (uint64_t) (tm_major1 - tm_major0);
        }
        return bytes;
    }

    size_t upload_fill_vec(const std::vector<moe_cache_lru::fill> & fill_vec, int32_t il, const layer & l, group & g, const device & d, bool use_copy_stream) const {
        if (fixed_layout && backing_mode != cold_backing_mode::PIN) {
            size_t bytes = 0;
            for (const auto & f : fill_vec) {
                bytes += upload_cold_expert(il, f.expert, f.slot, l, g, d, use_copy_stream);
            }
            return bytes;
        }
        auto set_fn = use_copy_stream ? d.copy_set : ggml_backend_tensor_set_async;
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = split_banks ? g.dyn_banks[ip] : g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fill_vec.size();) {
                size_t n = 1;
                while (i + n < fill_vec.size() && fill_vec[i + n].expert == fill_vec[i].expert + (int32_t) n && fill_vec[i + n].slot == fill_vec[i].slot + (int32_t) n) {
                    n++;
                }
                const uint8_t * source = (const uint8_t *) w->data + fill_vec[i].expert*expert_size;
                if (fixed_layout) {
                    const int32_t index = l.host_index[fill_vec[i].expert];
                    GGML_ASSERT(index >= 0);
                    source = (const uint8_t *) ggml_backend_buffer_get_base(l.backing[ip].get()) + index*expert_size;
                }
                const int32_t target_slot = split_banks ? (fill_vec[i].slot - g.perm_slots) : fill_vec[i].slot;
                GGML_ASSERT(target_slot >= 0);
                set_fn(d.backend, bank, source, target_slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    ggml_tensor * scale_bank = split_banks ? g.dyn_scale_banks[ip][k] : g.scale_banks[ip][k];
                    if (scale_bank != nullptr) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        set_fn(d.backend, scale_bank, l.scales[ip][k].data() + fill_vec[i].expert*rows, target_slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }
        return bytes;
    }

    size_t upload_fills(int32_t il, layer & l, group & g, const device & d, bool use_copy_stream) {
        return upload_fill_vec(fills, il, l, g, d, use_copy_stream);
    }

    // Reuse the pinned router scratch after the synchronous readback. The next readback on this stream fences its reuse.
    int copy_prefix(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        static const bool enabled = std::getenv("BEL_EXPERT_COMPACT_IDS") && std::atoi(std::getenv("BEL_EXPERT_COMPACT_IDS")) != 0;
        if (!enabled || !vmm_page || !ids_pin || ids_pin_cap < 24 || oracle_enabled || n_zero || ggml_graph_n_nodes(graph) < 8) {
            return 0;
        }
        auto node = [&](int i) { return ggml_graph_node(graph, i); };
        auto * lookup = node(0);
        if (lookup->op != GGML_OP_GET_ROWS || lookup->src[0] != dst || lookup->type != GGML_TYPE_I32 ||
                ggml_nelements(lookup) != 8 || !ggml_is_contiguous(lookup)) {
            return 0;
        }
        auto fill = layer_of_fill.find(src);
        if (fill == layer_of_fill.end()) {
            auto hit = layer_of.find(src);
            if (hit == layer_of.end() || hit->second.second || layers[hit->second.first].n_used != 8 ||
                    layers[hit->second.first].overlap_max_tokens < 1) {
                return 0;
            }
            copy(backend, src, dst, graph, true);
            return 1;
        }
        auto & l = layers[fill->second];
        if (!l.compact_fill) {
            return 0;
        }
        l.compact_fill = false;
        // The fill contributes zeros. Only omit the merge when its result already aliases the resident output.
        static constexpr ggml_op ops[] = { GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_MUL_MAT_ID,
            GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID, GGML_OP_ADD };
        if (!l.has_fills && ggml_backend_sched_can_fuse_prefix(graph, ops, 7) &&
                node(1)->src[0] == lookup && node(2)->src[2] == node(1) && node(3)->src[2] == node(1) &&
                node(4)->src[0] == node(2) && node(4)->src[1] == node(3) &&
                node(5)->src[1] == node(4) && node(5)->src[2] == node(1) &&
                node(6)->src[1] == node(5) && node(6)->data == node(6)->src[0]->data &&
                ggml_are_same_stride(node(6), node(6)->src[0]) && node(7)->op == GGML_OP_MUL && node(7)->src[0] == node(6)) {
            return 7;
        }
        copy(backend, src, dst, graph, true);
        return 1;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, bool compact = false) {
        if (const auto it_fill = layer_of_fill.find(src); it_fill != layer_of_fill.end()) {
            layer & l = layers[it_fill->second];
            const device & d = devices[groups[l.ig].id];
            GGML_ASSERT(backend == d.backend);
#if defined(__linux__) && defined(GGML_USE_CUDA)
            if (nemo_groups && pager->group_decode) {
                d.stream_record(backend, nemo_groups->gate, false);
                if (nemo_ra_on && pager->ra_enabled && it_fill->second >= 0 && (size_t) it_fill->second < nemo_ra_entries.size()) {
                    auto & re = nemo_ra_entries[it_fill->second];
                    if (re.tgt > it_fill->second && re.scores && re.scores->data) {
                        auto rst = pager->ra_stream;
                        auto * ra_h_scores = pager->ra_h_scores;
                        llama_nemo_pager::check(cudaStreamWaitEvent(rst, nemo_groups->gate, 0));
                        llama_nemo_pager::check(cudaMemcpyAsync(ra_h_scores, re.scores->data, 512 * sizeof(float), cudaMemcpyDeviceToHost, rst));
                        llama_nemo_pager::check(cudaStreamSynchronize(rst));
                        pager->ra_submit(re.tgt, groups[l.ig].lru, ra_h_scores, it_fill->second);
                    }
                }
                nemo_groups->issue(*pager, it_fill->second);
                d.wait_event(backend, nemo_groups->done);
            }
            auto * demand = pager ? pager.get() : groups[l.ig].mixed_pager.get();
            if (demand && l.has_fills) {
                const auto start = now_ns();
                demand->finish(d.wait_event, backend);
                nemo_sum_wait_ns += now_ns() - start;
            }
            if (pager && nemo_cpu_oracle) {
                int32_t cp_tgt = -1, cp_n = 0;
                int32_t cp_ids[10] = {};
                float cp_sc[10] = {};
                if (nemo_cpu_oracle->poll_result(cp_tgt, cp_ids, cp_sc, cp_n) && cp_tgt > it_fill->second) {
                    pager->prefetch_submit(it_fill->second, cp_tgt, groups[l.ig].lru, cp_ids, cp_sc, cp_n, nemo_cpu_oracle->tau, nemo_cpu_oracle->budget);
                }
            }
            if (pager && nemo_laplace) {
                drain_laplace(it_fill->second, groups[l.ig].lru);
            }
            if (pager && pager->pf_slice) pager->pump_pf(it_fill->second, groups[l.ig].lru);
            if (!(demand && l.has_fills))
#endif
            if (l.has_fills && d.wait_copy != nullptr) {
                if (telemetry_enabled || nemo_prof_fp != nullptr || bel_nemo_events_enabled()) {
                    const uint64_t wait_t0 = now_ns();
                    d.wait_copy(backend);
                    const uint64_t wait_dt = now_ns() - wait_t0;
                    l.telemetry_exposed_wait_us += wait_dt / 1000;
                    nemo_sum_wait_ns += wait_dt;
                    if (bel_nemo_events_enabled()) {
                        uint32_t sid = 0, rid = 0;
                        bel_nemo_event_ctx(sid, rid);
                        bel_nce1_event ev{};
                        ev.session_id = sid;
                        ev.request_id = rid;
                        ev.layer = it_fill->second;
                        ev.expert_id = 0xffff;
                        ev.evicted_layer = 0xffff;
                        ev.tier = 0;
                        ev.flags = 1u << 2; // overlap_fill wait
                        ev.t_fill_wait_ns = wait_dt;
                        bel_nemo_emit_event(ev);
                    }
                } else {
                    d.wait_copy(backend);
                }
            }
            l.compact_fill = false;
            if (compact) {
                ggml_backend_tensor_set_async(backend, ggml_graph_node(graph, 0), ids_pin + 16, 0, 8*sizeof(int32_t));
            } else {
                ggml_backend_tensor_set_async(backend, dst, l.slot_map_fill->data, 0, ggml_nbytes(l.slot_map_fill));
            }
            return true;
        }
        const auto it_chunk = chunk_of.find(src);
        if (it_chunk != chunk_of.end()) {
#if defined(__linux__) && defined(GGML_USE_CUDA)
            const int32_t il = it_chunk->second.first;
            const int32_t ci = it_chunk->second.second;
            layer & l = layers[il];
            group & g = groups[l.ig];
            ggml_tensor * cmap = l.slot_map_chunks[(size_t) (ci - 1)];
            int32_t * map_ptr = (int32_t *) cmap->data;
            const size_t n_exp = (size_t) cmap->ne[1];
            std::fill(map_ptr, map_ptr + n_exp, -1);
            if (g.mixed_pager && ci < (int32_t) l.chunk_experts.size() && !l.chunk_experts[ci].empty()) {
                // Wait for previous chunk's GPU matmul before reusing/evicting any slot.
                ggml_backend_synchronize(backend);
                std::vector<int32_t> old_keys = g.lru.key_of;
                const auto & ce = l.chunk_experts[ci];
                auto n_cpu_zero = [](size_t) -> size_t { return 0; };
                std::vector<moe_cache_lru::fill> c_fills, c_cpu;
                size_t c_hit = 0;
                if (!g.lru.plan(il, ce.data(), ce.size(), ce.size(), 1, 0, n_cpu_zero, c_fills, c_cpu, c_hit, !nemo_verify_active)) {
                    GGML_ABORT("mixed chunk %d too small for %zu experts in layer %d", ci, ce.size(), il);
                }
                if (!c_fills.empty()) storage(true, false);
                g.mixed_pager->start(il, g.lru, c_fills, old_keys, false, false, false, 0);
                if (!c_fills.empty()) storage(false, false);
                if (!nemo_verify_active) record_union(g, c_hit, false);
                for (int32_t e : ce) {
                    map_ptr[e] = g.lru.slot_map[il][e];
                }
            }
            ggml_backend_tensor_set_async(backend, dst, map_ptr, 0, ggml_nbytes(cmap));
            return true;
#else
            return false;
#endif
        }
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];
        const device & d = devices[g.id];

        GGML_ASSERT(backend == d.backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_elem   = ggml_nelements(sel);
        const int64_t n_tokens = n_elem/n_used;

        wait_pf_worker();

        int32_t * ids_ptr = nullptr;
        if (ids_pin != nullptr && (size_t) n_elem <= ids_pin_cap) {
            ids_ptr = ids_pin;
        } else {
            ids.resize(n_elem);
            ids_ptr = ids.data();
        }
        ggml_backend_tensor_get_async(backend, sel, ids_ptr, 0, ggml_nbytes(sel));
#if defined(__linux__) && defined(GGML_USE_CUDA)
        bool nemo_pred_copied = false;
        int32_t * nemo_pred_ids_dst = (ids_pin && ids_pin_cap >= 160) ? (ids_pin + 100) : nemo_pred_ids_buf.data();
        float * nemo_pred_sc_dst = (ids_pin && ids_pin_cap >= 160) ? reinterpret_cast<float *>(ids_pin + 120) : nemo_pred_sc_buf.data();
        if (nemo_oracle && pager && n_tokens == 1 && l.nemo_pred_tgt >= 0 &&
            l.nemo_pred_ids && l.nemo_pred_scores &&
            l.nemo_pred_ids->buffer && l.nemo_pred_scores->buffer) {
            ggml_backend_tensor_get_async(backend, l.nemo_pred_ids, nemo_pred_ids_dst, 0, 10 * sizeof(int32_t));
            ggml_backend_tensor_get_async(backend, l.nemo_pred_scores, nemo_pred_sc_dst, 0, 10 * sizeof(float));
            nemo_pred_copied = true;
        }
#endif

        const bool overlap = n_tokens <= l.overlap_max_tokens && overlap_enabled && d.copy_set != nullptr;
        bool cur_copied = false;
        if (oracle_enabled && overlap && l.oracle_head >= 0 && n_tokens >= oracle_min_tok && n_tokens <= moe_q4o3_oracle::k_max_tok && cur_pin != nullptr) {
            const auto it_cur = l.cur_of_lookup.find(lookup);
            const ggml_tensor * cur_t = it_cur != l.cur_of_lookup.end() ? it_cur->second : nullptr;
            if (cur_t != nullptr && cur_t->data != nullptr && cur_t->type == GGML_TYPE_F32 &&
                cur_t->ne[0] == oracle.d_in && cur_t->ne[1] == n_tokens && ggml_is_contiguous(cur_t)) {
                ggml_backend_tensor_get_async(backend, cur_t, cur_pin, 0, (size_t) n_tokens * oracle.d_in * sizeof(float));
                cur_copied = true;
            }
        }
#if defined(__linux__) && defined(GGML_USE_CUDA)
        bool nemo_nm_copied = false;
        if (pager && pager->reuse && (pager->reuse->sentinel || pager->reuse->nm_alpha > 0.0f) && n_tokens == 1 &&
            nm_pin && l.nemo_laplace_lg && l.nemo_laplace_lg->buffer &&
            l.nemo_laplace_lg->type == GGML_TYPE_F32 && l.nemo_laplace_lg->ne[0] == 512 &&
            ggml_is_contiguous(l.nemo_laplace_lg)) {
            ggml_backend_tensor_get_async(backend, l.nemo_laplace_lg, nm_pin, 0, 512 * sizeof(float));
            nemo_nm_copied = true;
        }
#endif
        const bool nemo_obs = (nemo_prof_fp != nullptr) || bel_nemo_events_enabled();
        const uint64_t nemo_t0 = nemo_obs ? now_ns() : 0;
        const uint64_t nemo_between = (nemo_obs && nemo_last_copy_end_ns > 0 && nemo_t0 > nemo_last_copy_end_ns) ? (nemo_t0 - nemo_last_copy_end_ns) : 0;
        ggml_backend_synchronize(backend);
        const uint64_t nemo_t_sync = nemo_obs ? now_ns() : 0;
#if defined(__linux__) && defined(GGML_USE_CUDA)
        if (nemo_nm_copied) {
            pager->reuse->observe_logits(il, g.lru.clock[il] + 1, nm_pin, 512);
        }
#endif
#if defined(__linux__) && defined(GGML_USE_CUDA)
        const auto taken = nemo_cpu_oracle && n_tokens == 1 && d.wait_event ?
                nemo_cpu_oracle->capture(il, l.nemo_cpu_cur) : nullptr;
        const auto lp_taken = nemo_laplace && n_tokens == 1 && d.wait_event ?
                nemo_laplace->capture(il, l.nemo_laplace_sc, l.nemo_laplace_lg) : nullptr;
#endif

        if (trace != nullptr) {
            if (ids_ptr != ids.data()) {
                ids.assign(ids_ptr, ids_ptr + n_elem);
            }
            write_trace(il, n_used);
        }

#if defined(__linux__) && defined(GGML_USE_CUDA)
        if (n28_mgr && n28_mgr->mode > 0) {
            if (n28_mgr->mode == 2 && n_tokens == 1 && n_used == 10 && overlap_enabled && nemo_single_pass) {
                const size_t n_exp = (size_t) l.slot_map->ne[1];
                int32_t * fill_ptr = (int32_t *) l.slot_map_fill->data;
                std::fill(fill_ptr, fill_ptr + n_exp, -1);
                for (int ch = 0; ch < 10; ++ch) {
                    fill_ptr[ids_ptr[ch]] = ch;
                }
                const size_t ssd_b = n28_mgr->step(il, g.lru, ids_ptr, (int) n_used);
                l.has_fills = false;
                l.fill_dirty = true;
                if (pager->async_event && pager->done_ev && d.wait_event) {
                    d.wait_event(backend, pager->done_ev);
                }
                nemo_read_bytes = ssd_b;
                ggml_backend_tensor_set_async(backend, dst, l.slot_map_fill->data, 0, ggml_nbytes(l.slot_map_fill));
                return true;
            }
            if (n28_mgr->mode == 2) {
                if (n28_mgr->set_descs) {
                    n28_mgr->set_descs(nullptr, 0);
                }
                if (n28_mgr->adopted) {
                    GGML_ABORT("N28 mode=2 does not yet support n_tokens > 1 after decode adoption");
                }
            }
        }
        // N28 mode=1: keep 100% of B_slow (reuse, loans, async SSD overlap),
        // bypass cold RAM hits directly via mapped pinned host + K15 sparse W_down,
        // and run K11v2 exact sparse W_down on GPU hits.
        bool n28_m1_active = false;
        int32_t n28_m1_orig[10]{};
        int32_t n28_m1_plan[10]{};
        int32_t n28_m1_hslot[10]{};
        uint8_t n28_m1_byp[10]{};
        if (n28_mgr && n28_mgr->mode == 1) {
            pager->n28_pin_n = 0;
            if (n_tokens == 1 && n_used == 10 && overlap_enabled && nemo_single_pass && pager && g.lru.n_filled == g.lru.n_slots) {
                n28_m1_active = true;
                int32_t pad_e = -1;
                int n_keep = 0;
                for (int ch = 0; ch < 10; ++ch) {
                    const int32_t e = ids_ptr[ch];
                    n28_m1_orig[ch] = e;
                    const int32_t s = g.lru.slot_map[il][e];
                    const int32_t key = g.lru.make_key(il, e);
                    const int32_t hsrc = pager->directory[key];
                    if (s < g.lru.n_slots) {
                        n28_m1_byp[ch] = 0;
                        n28_m1_hslot[ch] = -1;
                        n28_m1_plan[n_keep++] = e;
                        pad_e = e;
                        ++n28_mgr->cnt_m1_gpu;
                    } else if (hsrc >= 0) {
                        const uint32_t rh = ++n28_mgr->m1_ram_hits[key];
                        const bool do_byp = n28_mgr->bypass_all || (rh < uint32_t(n28_mgr->promote_hits));
                        if (do_byp) {
                            n28_m1_byp[ch] = 1;
                            n28_m1_hslot[ch] = hsrc;
                            pager->n28_pin_hslot[pager->n28_pin_n++] = hsrc;
                            ++n28_mgr->cnt_m1_byp;
                        } else {
                            n28_m1_byp[ch] = 0;
                            n28_m1_hslot[ch] = -1;
                            n28_m1_plan[n_keep++] = e;
                            pad_e = e;
                            ++n28_mgr->cnt_m1_prom;
                        }
                    } else {
                        n28_m1_byp[ch] = 0;
                        n28_m1_hslot[ch] = -1;
                        n28_m1_plan[n_keep++] = e;
                        pad_e = e;
                        ++n28_mgr->cnt_m1_ssd;
                    }
                }
                if (n_keep == 0) {
                    // All 10 experts bypassed directly from mapped host RAM (0 SSD, 0 H2D, 0 D2H!)
                    for (int ch = 0; ch < 10; ++ch) {
                        const int32_t hsrc = n28_m1_hslot[ch];
                        char * h_up = pager->host(hsrc, 0);
                        char * h_dn = pager->host(hsrc, 1);
                        n28_exp_desc nd{};
                        nd.up_ptr = static_cast<char *>(pager->d_memory) + size_t(h_up - pager->memory);
                        nd.dn_ptr = static_cast<char *>(pager->d_memory) + size_t(h_dn - pager->memory);
                        nd.up_is_gpu = 0;
                        nd.dn_is_gpu = 0;
                        nd.dn_is_col = n28_mgr->raw_only ? 0u : uint32_t(pager->n28_host_is_col[hsrc]);
                        n28_mgr->h_desc_pin[ch] = nd;
                    }
                    cudaMemcpyAsync(n28_mgr->d_desc, n28_mgr->h_desc_pin, 10 * sizeof(n28_exp_desc), cudaMemcpyHostToDevice, pager->stream);
                    n28_mgr->set_descs(n28_mgr->d_desc, 0xffu);
                    if (pager->async_event && pager->done_ev && d.wait_event) {
                        cudaEventRecord(pager->done_ev, pager->stream);
                        d.wait_event(backend, pager->done_ev);
                    }
                    const size_t n_exp = (size_t) l.slot_map->ne[1];
                    int32_t * fill_ptr = (int32_t *) l.slot_map_fill->data;
                    std::fill(fill_ptr, fill_ptr + n_exp, -1);
                    for (int ch = 0; ch < 10; ++ch) fill_ptr[n28_m1_orig[ch]] = ch;
                    l.has_fills = false;
                    l.fill_dirty = true;
                    ggml_backend_tensor_set_async(backend, dst, l.slot_map_fill->data, 0, ggml_nbytes(l.slot_map_fill));
                    return true;
                }
                while (n_keep < 10) {
                    n28_m1_plan[n_keep++] = pad_e;
                }
                ids_ptr = n28_m1_plan;
            } else {
                if (n28_mgr->set_descs) n28_mgr->set_descs(nullptr, 0);
                n28_mgr->revert_mode1_to_raw();
            }
        }
#endif

        // reconcile any speculative prefetches queued during the previous layer
        bool pf_done = true;
        pf_still_copying.clear();
        if (!l.pf_inflight.empty()) {
            pf_done = d.pf_query != nullptr ? d.pf_query(backend) : true;
            stats_oracle.prefetched += l.pf_inflight.size();
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        std::vector<int32_t> nemo_old_keys;
        if (bel_nemo_events_enabled()
#if defined(__linux__) && defined(GGML_USE_CUDA)
                || pager || g.mixed_pager
#endif
        ) {
            nemo_old_keys = g.lru.key_of;
        }
        int64_t plan_tokens = n_tokens;
        bool truncated_layer = false;
#if defined(__linux__) && defined(GGML_USE_CUDA)
        if (nemo_verify_active && (nemo_lt_budget >= 0 || nemo_lt_host_budget >= 0) &&
                n_tokens >= 2 && n_tokens <= 16 && pager && g.lru.n_filled == g.lru.n_slots) {
            const int32_t cap = std::min<int32_t>((int32_t) n_tokens, nemo_vp);
            uint8_t seen_lt[512] = {};
            int32_t spec_ssd = 0;
            int32_t spec_host = 0;
            int32_t keep = 0;
            for (int32_t t = 0; t < cap; ++t) {
                int32_t new_ssd = 0;
                int32_t new_host = 0;
                for (int32_t c = 0; c < n_used; ++c) {
                    const int32_t e = ids_ptr[t * n_used + c];
                    if (e < 0 || e >= 512 || seen_lt[e]) {
                        continue;
                    }
                    if (g.lru.slot_map[il][e] < g.lru.n_slots) {
                        continue;
                    }
                    const int32_t key = g.lru.make_key(il, e);
                    if (pager->directory[key] >= 0) {
                        new_host++;
                    } else {
                        new_ssd++;
                    }
                }
                if (t >= nemo_lt_min_prefix &&
                        ((nemo_lt_budget >= 0 && new_ssd > 0 && spec_ssd + new_ssd > nemo_lt_budget) ||
                         (nemo_lt_host_budget >= 0 && new_host > 0 && spec_host + new_host > nemo_lt_host_budget))) {
                    break;
                }
                for (int32_t c = 0; c < n_used; ++c) {
                    const int32_t e = ids_ptr[t * n_used + c];
                    if (e >= 0 && e < 512) {
                        seen_lt[e] = 1;
                    }
                }
                if (t >= 1) {
                    spec_ssd += new_ssd;
                    spec_host += new_host;
                }
                keep = t + 1;
            }
            if (keep < 1) {
                keep = 1;
            }
            if (keep < nemo_vp) {
                nemo_vp = keep;
            }
            plan_tokens = nemo_vp;
            truncated_layer = (plan_tokens < n_tokens);
        }
#endif
        const size_t plan_elem = (size_t) plan_tokens * (size_t) n_used;
        size_t n_hit = 0;
#if defined(__linux__) && defined(GGML_USE_CUDA)
        if (g.mixed_pager && !recent.empty() && batch_tokens.size() == size_t(n_tokens)) {
            for (int64_t t = 0; t < n_tokens; ++t) {
                const int32_t token = batch_tokens[t];
                auto & row = recent[uint32_t(token) % recent.size()];
                if (row.last != t) continue;
                for (int k = 0; k < n_used; ++k) {
                    const int32_t e = ids_ptr[t*n_used+k];
                    GGML_ASSERT(e >= 0 && e < g.lru.n_expert);
                    row.keys.push_back(g.lru.make_key(il, e));
                }
            }
        }
#endif
        const bool observed = mixed_layout && iq2_scalable_prefill && plan_tokens > 1 && !nemo_verify_active;
        if (observed) {
            g.lru.observe_prompt(il, ids_ptr, plan_tokens, n_used);
        }
        bool iq2_chunked_call = false;
#if defined(__linux__) && defined(GGML_USE_CUDA)
        if (iq2_scalable_prefill && g.mixed_pager && !l.slot_map_chunks.empty() && n_elem > g.n_slots) {
            iq2_chunked_call = true;
            std::vector<uint8_t> mark((size_t) g.lru.n_expert, 0);
            std::vector<int32_t> u_res, u_miss;
            for (size_t i = 0; i < plan_elem; ++i) {
                const int32_t e = ids_ptr[i];
                GGML_ASSERT(e >= 0 && e < g.lru.n_expert);
                if (mark[(size_t) e]) continue;
                mark[(size_t) e] = 1;
                if (g.lru.slot_map[il][e] < g.n_slots) u_res.push_back(e);
                else u_miss.push_back(e);
            }
            u_res.insert(u_res.end(), u_miss.begin(), u_miss.end());
            for (auto & ce : l.chunk_experts) ce.clear();
            const size_t cap = (size_t) g.n_slots;
            for (size_t i = 0; i < u_res.size(); ++i) {
                const size_t ci = i / cap;
                if (ci >= l.chunk_experts.size()) {
                    GGML_ABORT("mixed chunk partition overflow in layer %d (u=%zu cap=%zu)", il, u_res.size(), cap);
                }
                l.chunk_experts[ci].push_back(u_res[i]);
            }
            if (!l.chunk_experts[0].empty()) {
                auto n_cpu_zero = [](size_t) -> size_t { return 0; };
                if (!g.lru.plan(il, l.chunk_experts[0].data(), l.chunk_experts[0].size(), l.chunk_experts[0].size(), 1, 0, n_cpu_zero, fills, cpu, n_hit, observed)) {
                    GGML_ABORT("mixed chunk 0 too small for %zu experts in layer %d", l.chunk_experts[0].size(), il);
                }
            } else {
                fills.clear();
                cpu.clear();
            }
        } else
#endif
        if (!g.lru.plan(il, ids_ptr, plan_elem, plan_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit, observed)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        const uint64_t nemo_t_plan = nemo_obs ? now_ns() : 0;
        if (!l.pf_inflight.empty()) {
            for (const auto & pf : l.pf_inflight) {
                if (pf.expert >= 0 && pf.expert < g.lru.n_expert && g.lru.seen[pf.expert] == g.lru.seen_gen) {
                    stats_oracle.hits++;
                    // in-flight prefetch still transferring on copy stream must wait in split_C via slot_map_fill
                    if (!pf_done && g.lru.slot_map[il][pf.expert] == pf.slot) {
                        pf_still_copying.push_back(pf.expert);
                    }
                }
            }
            l.pf_inflight.clear();
        }
        if (!overlap && oracle_enabled) {
            for (auto & ly : layers) {
                ly.pf_inflight.clear();
            }
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        l.compact_fill = compact;
        l.has_fills = overlap && (!fills.empty() || !pf_still_copying.empty());
        long nemo_min0 = 0, nemo_maj0 = 0, nemo_min1 = 0, nemo_maj1 = 0;
        uint64_t nemo_io0 = 0;
        if (nemo_obs) {
            selective_backing::tm_faults(nemo_min0, nemo_maj0);
            nemo_io0 = read_proc_io_bytes();
        }
        // upload missing demand experts; if in-flight prefetches still run on copy_stream, record copy_event for fill wait
        size_t bytes;
#if defined(__linux__) && defined(GGML_USE_CUDA)
        if (g.mixed_pager) {
            auto & p = *g.mixed_pager;
            if (!fills.empty()) storage(true, false);
            p.start(il, g.lru, fills, nemo_old_keys, overlap, n_tokens == 1, false, (int) plan_tokens);
            if (!fills.empty()) storage(false, false);
            if (observed) {
                record_union(g, n_hit, true);
                size_t count = g.lru.uniq.size();
                if (iq2_chunked_call) {
                    for (size_t i = 1; i < l.chunk_experts.size(); ++i) count += l.chunk_experts[i].size();
                }
                iq2_max_union = std::max<uint64_t>(iq2_max_union, count);
                iq2_chunk_overflow_calls += count > size_t(g.n_slots);
            }
            bytes = fills.size() * p.host_stride;
            nemo_host_hits = p.host_hits;
            nemo_saves = p.saves;
            nemo_read_bytes = p.read_bytes;
        } else if (pager) {
            const bool keep_compact = n_tokens == 1 || (pager->n35_mt && n_tokens <= 16);
            pager->start(il, g.lru, fills, nemo_old_keys, overlap, n_tokens == 1, keep_compact, (int) plan_tokens);
            if (nemo_groups && n_tokens == 1) {
                GGML_ASSERT(n_used == 10);
                nemo_groups->plan(*pager, g.lru.slot_map[il], ids_ptr, fills);
            }
            if (nemo_cpu_oracle) {
                nemo_cpu_oracle->dma_busy.store(pager->host_hits + pager->saves >= 3, std::memory_order_relaxed);
            }
            if (nemo_laplace) {
                nemo_laplace->dma_busy.store(pager->host_hits + pager->saves >= 3, std::memory_order_relaxed);
                if (n_tokens == 1) {
                    nemo_laplace->observe_truth(il, ids_ptr, n_used);
                }
            }
            if (nemo_tokpf.enabled) {
                nemo_tokpf.observe_layer(il, ids_ptr, n_tokens, n_used);
            }
            if (nemo_pred_copied) {
                pager->prefetch_submit(il, l.nemo_pred_tgt, g.lru, nemo_pred_ids_dst,
                        nemo_pred_sc_dst, 10, nemo_oracle_tau, nemo_oracle_budget);
            }
            if (nemo_cpu_oracle) {
                int32_t cp_tgt = -1, cp_n = 0;
                int32_t cp_ids[10] = {};
                float cp_sc[10] = {};
                if (nemo_cpu_oracle->poll_result(cp_tgt, cp_ids, cp_sc, cp_n) && cp_tgt > il) {
                    pager->prefetch_submit(il, cp_tgt, g.lru, cp_ids, cp_sc, cp_n, nemo_cpu_oracle->tau, nemo_cpu_oracle->budget);
                }
            }
            if (nemo_laplace) {
                drain_laplace(il, g.lru);
            }
            if (pager->pf_slice) pager->pump_pf(il, g.lru);
            // Graph scratch can be reused after the device copy, independent of D2H and prediction.
            if (taken && cudaEventQuery(taken) != cudaSuccess) {
                ++nemo_cpu_oracle->pending_captures;
                d.wait_event(backend, taken);
            }
            if (lp_taken && cudaEventQuery(lp_taken) != cudaSuccess) {
                ++nemo_laplace->pending_captures;
                d.wait_event(backend, lp_taken);
            }
            bytes = fills.size() * BEL_NEMO_EXPERT_BYTES;
            nemo_host_hits = pager->host_hits;
            nemo_saves = pager->saves;
            nemo_read_bytes = pager->read_bytes;
        } else
#endif
        {
            bytes = upload_fills(il, l, g, d, overlap && !fills.empty());
            if (overlap && l.has_fills && d.copy_record != nullptr) {
                d.copy_record(backend);
            }
        }
        if (nemo_obs) {
            const uint64_t nemo_t_up = now_ns();
            const uint64_t nemo_phys = read_proc_io_bytes() - nemo_io0;
            selective_backing::tm_faults(nemo_min1, nemo_maj1);
            const uint64_t d_min = (uint64_t) std::max(0L, nemo_min1 - nemo_min0);
            const uint64_t d_maj = (uint64_t) std::max(0L, nemo_maj1 - nemo_maj0);
            nemo_sum_d2h_sync_ns += (nemo_t_sync - nemo_t0);
            nemo_sum_plan_ns += (nemo_t_plan - nemo_t_sync);
            nemo_sum_fill_upload_ns += (nemo_t_up - nemo_t_plan);
            nemo_sum_between_ns += nemo_between;
            nemo_sum_phys_read_bytes += nemo_phys;
            nemo_sum_minor_faults += d_min;
            nemo_sum_major_faults += d_maj;
            nemo_lookups++;
            nemo_hits += n_hit;
            nemo_misses += fills.size() + cpu.size();
            nemo_h2d_bytes += bytes;
            nemo_last_copy_end_ns = nemo_t_up;
            if (nemo_prof_fp != nullptr) {
                size_t host_used = 0, duplicates = 0;
                uint64_t pf_bytes = 0;
#if defined(__linux__) && defined(GGML_USE_CUDA)
                if (g.mixed_pager) {
                    host_used = g.mixed_pager->keys.size() - g.mixed_pager->free_slots.size();
                } else if (pager) {
                    host_used = pager->keys.size() - pager->free_slots.size();
                    duplicates = pager->reuse ? pager->reuse->loans.size() : pager->shadow_count;
                    pf_bytes = pager->pf_bytes;
                }
#endif
                // The fill fence runs after this lookup. Difference the next sample or the final summary.
                std::fprintf(nemo_prof_fp,
                    "%s{\"il\":%d,\"nt\":%lld,\"hits\":%zu,\"misses\":%zu,\"h2d_b\":%zu,\"phys_b\":%llu,"
                    "\"gpu_used\":%d,\"host_used\":%zu,\"duplicates\":%zu,\"pf_total_b\":%llu,\"wait_before_us\":%.3f,"
                    "\"host_hits\":%zu,\"saves\":%zu,\"read_b\":%zu,\"minflt\":%llu,\"majflt\":%llu,\"between_us\":%.1f,\"d2h_sync_us\":%.1f,\"plan_us\":%.1f,\"upload_us\":%.1f}\n",
                    nemo_prof_first ? "" : ",", il, (long long) n_tokens, n_hit, fills.size() + cpu.size(), bytes,
                    (unsigned long long) nemo_phys, g.lru.n_filled, host_used, duplicates, (unsigned long long) pf_bytes, nemo_sum_wait_ns / 1000.0,
                    nemo_host_hits, nemo_saves, nemo_read_bytes, (unsigned long long) d_min, (unsigned long long) d_maj,
                    nemo_between / 1000.0, (nemo_t_sync - nemo_t0) / 1000.0, (nemo_t_plan - nemo_t_sync) / 1000.0, (nemo_t_up - nemo_t_plan) / 1000.0);
                nemo_prof_first = false;
            }
            if (bel_nemo_events_enabled()) {
                uint32_t sid = 0, rid = 0;
                bel_nemo_event_ctx(sid, rid);
                for (int64_t i = 0; i < n_elem; ++i) {
                    const int32_t e = ids_ptr[i];
                    const bool is_fill = std::any_of(fills.begin(), fills.end(), [&](const auto & f) { return f.expert == e; });
                    if (!is_fill) {
                        bel_nce1_event ev{};
                        ev.session_id = sid; ev.request_id = rid; ev.layer = il;
                        ev.expert_id = (uint16_t) e; ev.slot = (uint16_t) g.lru.slot_map[il][e];
                        ev.evicted_layer = 0xffff; ev.tier = 0;
                        ev.t_lookup_start_ns = nemo_t0; ev.t_route_ready_ns = nemo_t_sync;
                        bel_nemo_emit_event(ev);
                    }
                }
                for (const auto & f : fills) {
                    bel_nce1_event ev{};
                    ev.session_id = sid; ev.request_id = rid; ev.layer = il;
                    ev.expert_id = (uint16_t) f.expert; ev.slot = (uint16_t) f.slot;
                    const int32_t oldk = (f.slot >= 0 && (size_t) f.slot < nemo_old_keys.size()) ? nemo_old_keys[f.slot] : -1;
                    ev.evicted_layer = oldk >= 0 ? (uint16_t) g.lru.key_layer(oldk) : 0xffff;
                    ev.evicted_expert = oldk >= 0 ? (uint16_t) g.lru.key_expert(oldk) : 0xffff;
                    ev.tier = (nemo_phys > 0 || d_maj > 0) ? 2u : 1u;
                    ev.flags = 1u | (oldk >= 0 ? 2u : 0u) | (overlap ? 4u : 0u);
                    ev.phys_bytes_read = fills.empty() ? 0 : nemo_phys / fills.size();
                    ev.t_route_ready_ns = nemo_t_sync; ev.t_lookup_start_ns = nemo_t0;
                    ev.t_read_done_ns = nemo_t_up; ev.t_h2d_done_ns = nemo_t_up;
                    ev.minor_faults = fills.empty() ? 0 : d_min / fills.size();
                    ev.major_faults = fills.empty() ? 0 : d_maj / fills.size();
                    bel_nemo_emit_event(ev);
                }
            }
        }

        stats & st = (size_t) n_elem <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;
        if (telemetry_enabled) {
            l.telemetry_token_refs += n_tokens;
            l.telemetry_hits += n_hit;
            l.telemetry_misses += fills.size() + cpu.size();
            l.telemetry_cpu_misses += cpu.size();
            l.telemetry_h2d_bytes += bytes;
        }

        const size_t n_exp = (size_t) l.slot_map->ne[1];
        if (overlap && nemo_single_pass && (n_tokens == 1 || (nemo_mt_overlap && n_tokens <= 16))) {
#if defined(__linux__) && defined(GGML_USE_CUDA)
            if (n28_m1_active) {
                for (const auto & f : fills) {
                    const int key = g.lru.make_key(il, f.expert);
                    n28_mgr->m1_ram_hits[key] = 0;
                }
                // Populate n28_exp_desc[0..9] for the original 10 experts!
                int32_t * fill_ptr = (int32_t *) l.slot_map_fill->data;
                std::fill(fill_ptr, fill_ptr + n_exp, -1);
                for (int ch = 0; ch < 10; ++ch) {
                    const int32_t e = n28_m1_orig[ch];
                    fill_ptr[e] = ch;
                    n28_exp_desc nd{};
                    if (n28_m1_byp[ch]) {
                        const int32_t hsrc = n28_m1_hslot[ch];
                        char * h_up = pager->host(hsrc, 0);
                        char * h_dn = pager->host(hsrc, 1);
                        nd.up_ptr = static_cast<char *>(pager->d_memory) + size_t(h_up - pager->memory);
                        nd.dn_ptr = static_cast<char *>(pager->d_memory) + size_t(h_dn - pager->memory);
                        nd.up_is_gpu = 0;
                        nd.dn_is_gpu = 0;
                        nd.dn_is_col = n28_mgr->raw_only ? 0u : uint32_t(pager->n28_host_is_col[hsrc]);
                    } else {
                        const int32_t s = g.lru.slot_map[il][e];
                        // In-VRAM raw->col conversion on GPU hits (0 extra PCIe bytes, amortized once per expert!)
                        const bool is_fill = std::any_of(fills.begin(), fills.end(), [&](const auto & f) { return f.expert == e; });
                        if (!is_fill && !n28_mgr->raw_only && !pager->n28_gpu_is_col[s]) {
                            char * g_dn = pager->banks[1] + size_t(s) * pager->projection;
                            n28_mgr->raw_to_col(g_dn, n28_mgr->d_tmp_col, pager->stream);
                            cudaMemcpyAsync(g_dn, n28_mgr->d_tmp_col, pager->projection, cudaMemcpyDeviceToDevice, pager->stream);
                            pager->n28_gpu_is_col[s] = 1;
                            ++n28_mgr->cnt_r2c;
                        }
                        nd.up_ptr = pager->banks[0] + size_t(s) * pager->projection;
                        nd.dn_ptr = pager->banks[1] + size_t(s) * pager->projection;
                        nd.up_is_gpu = 1;
                        nd.dn_is_gpu = 1;
                        nd.dn_is_col = n28_mgr->raw_only ? 0u : uint32_t(pager->n28_gpu_is_col[s]);
                    }
                    n28_mgr->h_desc_pin[ch] = nd;
                }
                cudaMemcpyAsync(n28_mgr->d_desc, n28_mgr->h_desc_pin, 10 * sizeof(n28_exp_desc), cudaMemcpyHostToDevice, pager->stream);
                n28_mgr->set_descs(n28_mgr->d_desc, 0xffu);
                if (!l.has_fills && pager->async_event && pager->done_ev && d.wait_event) {
                    cudaEventRecord(pager->done_ev, pager->stream);
                    d.wait_event(backend, pager->done_ev);
                }
                pager->n28_pin_n = 0;
                l.fill_dirty = true;
                ggml_backend_tensor_set_async(backend, dst, l.slot_map_fill->data, 0, ggml_nbytes(l.slot_map_fill));
            } else
#endif
            {
                std::memcpy(l.slot_map_fill->data, g.lru.slot_map[il], ggml_nbytes(l.slot_map_fill));
                if (truncated_layer) {
                    int32_t * fm = (int32_t *) l.slot_map_fill->data;
                    for (size_t e = 0; e < n_exp; ++e) {
                        if (fm[e] >= g.n_slots) {
                            fm[e] = -1;
                        }
                    }
                }
                l.fill_dirty = true;
                ggml_backend_tensor_set_async(backend, dst, l.slot_map_fill->data, 0, ggml_nbytes(l.slot_map_fill));
            }
        } else if (overlap) {
            int32_t * hit_ptr  = (int32_t *) l.slot_map->data;
            int32_t * fill_ptr = (int32_t *) l.slot_map_fill->data;
            std::fill(hit_ptr, hit_ptr + n_exp, -1);
            if (l.fill_dirty || l.has_fills) {
                std::fill(fill_ptr, fill_ptr + n_exp, -1);
                l.fill_dirty = l.has_fills;
            }
            for (int64_t i = 0; i < n_elem; ++i) {
                const int32_t e = ids_ptr[i];
                const int32_t s = g.lru.slot_map[il][e];
                if (split_banks) {
                    if (s >= g.perm_slots && s < g.n_slots) {
                        hit_ptr[e] = s - g.perm_slots;
                    }
                } else if (s < g.n_slots) {
                    hit_ptr[e] = s;
                }
            }
            for (const auto & f : fills) {
                hit_ptr[f.expert]  = -1;
                fill_ptr[f.expert] = split_banks ? (f.slot - g.perm_slots) : f.slot;
            }
            for (int32_t e : pf_still_copying) {
                hit_ptr[e]  = -1;
                const int32_t s = g.lru.slot_map[il][e];
                fill_ptr[e] = split_banks ? (s - g.perm_slots) : s;
            }
            if (compact) {
                for (int i = 0; i < 8; ++i) {
                    ids_pin[8 + i] = hit_ptr[ids_ptr[i]];
                    ids_pin[16 + i] = fill_ptr[ids_ptr[i]];
                }
                ggml_backend_tensor_set_async(backend, ggml_graph_node(graph, 0), ids_pin + 8, 0, 8*sizeof(int32_t));
            } else {
                ggml_backend_tensor_set_async(backend, dst, hit_ptr, 0, ggml_nbytes(l.slot_map));
            }
        } else if (split_banks) {
            int32_t * dst_slots = (int32_t *) l.slot_map->data;
            const int32_t * src_slots = g.lru.slot_map[il];
            for (size_t e = 0; e < n_exp; ++e) {
                const int32_t s = src_slots[e];
                dst_slots[e] = s >= g.perm_slots ? (s - g.perm_slots) : g.dyn_slots;
            }
            ggml_backend_tensor_set_async(backend, dst, dst_slots, 0, ggml_nbytes(l.slot_map));
        } else if (iq2_chunked_call) {
            int32_t * dm = (int32_t *) l.slot_map->data;
            std::fill(dm, dm + n_exp, -1);
            for (int32_t e : l.chunk_experts[0]) {
                dm[e] = g.lru.slot_map[il][e];
            }
            ggml_backend_tensor_set_async(backend, dst, dm, 0, ggml_nbytes(l.slot_map));
        } else {
            std::memcpy(l.slot_map->data, g.lru.slot_map[il], ggml_nbytes(l.slot_map));
            if (truncated_layer) {
                int32_t * dm = (int32_t *) l.slot_map->data;
                for (size_t e = 0; e < n_exp; ++e) {
                    if (dm[e] >= g.n_slots) {
                        dm[e] = -1;
                    }
                }
            }
            ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));
        }

        if (cur_copied) {
            if (oracle_sync) {
                run_pf_task(l.oracle_head, il, l.oracle_tgt, (int32_t) n_tokens);
            } else {
                {
                    std::lock_guard<std::mutex> lk(pf_mu);
                    pf_head   = l.oracle_head;
                    pf_src_il = il;
                    pf_tgt_il = l.oracle_tgt;
                    pf_n_tok  = (int32_t) n_tokens;
                    pf_busy   = true;
                }
                pf_cv.notify_one();
            }
        }

        return true;
    }

    void drain_laplace(int32_t il, moe_cache_lru & lru) {
#if defined(__linux__) && defined(GGML_USE_CUDA)
        if (!pager || !nemo_laplace) return;
        llama_nemo_laplace::pred_result res[8];
        const int n_res = nemo_laplace->drain_results(res, 8);
        for (int ri = 0; ri < n_res; ++ri) {
            const auto & r = res[ri];
            if (r.tgt_blk <= il) continue;
            struct cand { int32_t e; float m; };
            cand cold[10];
            int n_cold = 0;
            for (int i = 0; i < r.n; ++i) {
                const int32_t e = r.ids[i];
                if (e < 0 || e >= lru.n_expert) continue;
                if (r.margins[i] < nemo_laplace->tau) continue;
                if (lru.slot_map[r.tgt_blk][e] < lru.n_slots) continue;
                if (pager->directory[lru.make_key(r.tgt_blk, e)] >= 0) continue;
                cold[n_cold++] = { e, r.margins[i] };
            }
            std::sort(cold, cold + n_cold, [](const cand & a, const cand & b) {
                return a.m > b.m || (a.m == b.m && a.e < b.e);
            });
            const int n_sel = std::min(n_cold, (int) nemo_laplace->budget);
            int32_t sel_ids[10] = {};
            uint8_t sel_cold[10] = {};
            for (int i = 0; i < n_sel; ++i) {
                sel_ids[i] = cold[i].e;
                sel_cold[i] = 1;
            }
            nemo_laplace->record_hint_eval(r, sel_ids, sel_cold, n_sel);
            if (!nemo_laplace->shadow && n_sel > 0) {
                nemo_laplace_pairs.clear();
                for (int i = 0; i < n_sel; ++i) {
                    nemo_laplace_pairs.emplace_back(r.tgt_blk, sel_ids[i]);
                }
                pager->prefetch_submit_pairs(il, lru, nemo_laplace_pairs, nemo_laplace->budget);
            }
        }
#else
        (void) il; (void) lru;
#endif
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
#if defined(__linux__) && defined(GGML_USE_CUDA)
        if (nemo_cpu_oracle) {
            const uint64_t done = nemo_cpu_oracle->jobs_completed.load();
            const uint64_t sub = nemo_cpu_oracle->jobs_submitted.load();
            LLAMA_LOG_INFO("Nemo CPU oracle: submitted = %llu, done = %llu, dropped = %llu, paused_dma = %llu, pending_d2d = %llu, cap_us = %.1f, ready_us = %.1f, pred_us = %.1f\n",
                (unsigned long long) sub,
                (unsigned long long) done,
                (unsigned long long) nemo_cpu_oracle->jobs_dropped.load(),
                (unsigned long long) nemo_cpu_oracle->jobs_paused_dma.load(),
                (unsigned long long) nemo_cpu_oracle->pending_captures,
                sub ? nemo_cpu_oracle->capture_ns.load() / 1000.0 / sub : 0.0,
                done ? nemo_cpu_oracle->ready_wait_ns.load() / 1000.0 / done : 0.0,
                done ? nemo_cpu_oracle->predict_ns.load() / 1000.0 / done : 0.0);
        }
        if (nemo_laplace) {
            const uint64_t sub = nemo_laplace->jobs_submitted.load();
            const uint64_t pdone = nemo_laplace->preds_done.load();
            const uint64_t odone = nemo_laplace->obs_done.load();
            const double r10 = nemo_laplace->eval_rows ? 100.0 * nemo_laplace->eval_r10_hits / (10.0 * nemo_laplace->eval_rows) : 0.0;
            const double hprec = nemo_laplace->eval_hints_issued ? 100.0 * nemo_laplace->eval_hints_useful / nemo_laplace->eval_hints_issued : 0.0;
            const double avg_lead = nemo_laplace->eval_lead_cnt ? nemo_laplace->eval_lead_ns_sum / 1000.0 / nemo_laplace->eval_lead_cnt : 0.0;
            LLAMA_LOG_INFO("Nemo Laplace: mode=%s shadow=%d sub=%llu pred=%llu obs=%llu ostale=%llu drop=%llu paused=%llu pending_d2d=%llu cap_us=%.1f ready_us=%.1f pred_us=%.1f obs_us=%.1f | eval_rows=%llu r@10=%.2f%% cold_iss=%llu cold_hit=%llu cold_ws=%llu prec=%.2f%% lead_us=%.0f\n",
                llama_nemo_laplace::mode_name(nemo_laplace->mode),
                (int) nemo_laplace->shadow,
                (unsigned long long) sub,
                (unsigned long long) pdone,
                (unsigned long long) odone,
                (unsigned long long) nemo_laplace->obs_stale.load(),
                (unsigned long long) nemo_laplace->jobs_dropped.load(),
                (unsigned long long) nemo_laplace->jobs_paused_dma.load(),
                (unsigned long long) nemo_laplace->pending_captures,
                sub ? nemo_laplace->capture_ns.load() / 1000.0 / sub : 0.0,
                sub ? nemo_laplace->ready_wait_ns.load() / 1000.0 / sub : 0.0,
                pdone ? nemo_laplace->predict_ns.load() / 1000.0 / pdone : 0.0,
                odone ? nemo_laplace->observe_ns.load() / 1000.0 / odone : 0.0,
                (unsigned long long) nemo_laplace->eval_rows,
                r10,
                (unsigned long long) nemo_laplace->eval_hints_issued,
                (unsigned long long) nemo_laplace->eval_hints_useful,
                (unsigned long long) nemo_laplace->eval_hints_wasted,
                hprec,
                avg_lead);
        }
        if (n28_mgr) {
            n28_mgr->log_stats();
        }
        if (pager && (pager->async_io || pager->pf_slice || pager->pf_submitted > 0)) {
            LLAMA_LOG_INFO("Nemo pager PF: aio=%d gpool=%d sub=%llu hit=%llu ssd_ot=%llu h2d_ot=%llu p0_ot=%llu late=%llu prom=%llu ws=%llu ws_mb=%.2f q_drop=%llu q_stale=%llu slk_skip=%llu avg_age_us=%.0f avg_sub_us=%.0f avg_ssd_us=%.0f avg_stage_us=%.0f\n",
                (int) pager->async_io, pager->pf_gpu_pool,
                (unsigned long long) pager->pf_submitted,
                (unsigned long long) pager->pf_hits,
                (unsigned long long) pager->pf_ontime,
                (unsigned long long) pager->pf_h2d_ontime,
                (unsigned long long) pager->pf_part0_ontime,
                (unsigned long long) pager->pf_late,
                (unsigned long long) pager->pf_promoted,
                (unsigned long long) pager->pf_wasted,
                pager->pf_waste_bytes / 1e6,
                (unsigned long long) pager->pf_q_dropped,
                (unsigned long long) pager->pf_stale_queued,
                (unsigned long long) pager->pf_slack_skipped,
                pager->pf_life_cnt ? pager->pf_age_ns_sum / 1000.0 / pager->pf_life_cnt : 0.0,
                pager->pf_sub_cnt ? pager->pf_sub_delay_ns_sum / 1000.0 / pager->pf_sub_cnt : 0.0,
                pager->pf_cqe_cnt ? pager->pf_ssd_ns_sum / 1000.0 / pager->pf_cqe_cnt : 0.0,
                pager->pf_life_cnt ? pager->pf_stage_wait_ns_sum / 1000.0 / pager->pf_life_cnt : 0.0);
        }
#endif
        if (stats_oracle.calls > 0) {
            const double prec = stats_oracle.prefetched > 0 ? 100.0 * stats_oracle.hits / stats_oracle.prefetched : 0.0;
            LLAMA_LOG_INFO("llama_moe_cache: oracle prefetch: calls = %zu, issued = %zu, hits = %zu (prec = %.1f%%), uploaded = %.2f MiB, avg_cpu_us = %.1f\n",
                stats_oracle.calls, stats_oracle.prefetched, stats_oracle.hits, prec, stats_oracle.bytes/1024.0/1024.0,
                stats_oracle.cpu_us / stats_oracle.calls);
        }
        if (fixed_layout && backing_mode != cold_backing_mode::PIN) {
            if (backing_mode == cold_backing_mode::TIER1) {
                LLAMA_LOG_INFO("llama_moe_cache: tier1: budget = %.2f MiB (%zu slots), hits = %zu, misses = %zu, evictions = %zu, admits = %zu, protected_hits = %zu, protected_slots = %zu\n",
                    sel_back.tier1_slots*sel_back.expert_bytes/1048576.0, sel_back.tier1_slots,
                    sel_back.tier1_hits, sel_back.tier1_misses, sel_back.tier1_evicts,
                    sel_back.tier1_admits, sel_back.tier1_protected_hits, sel_back.tier1_protected);
            }
            LLAMA_LOG_INFO("llama_moe_cache: staging: slots = %zu (%.2f MiB), copies = %zu, sync_waits = %zu\n",
                sel_back.stage_slots, sel_back.stage_slots*sel_back.expert_bytes/1048576.0,
                sel_back.stage_copies, sel_back.stage_waits);
            if (sel_back.timing) {
                LLAMA_LOG_INFO("llama_moe_cache: backing_timing: fills = %llu, memcpy_us = %.1f, wait_us = %.1f, enqueue_us = %.1f, memcpy_mib = %.1f, minor_faults = %llu, major_faults = %llu\n",
                    (unsigned long long) sel_back.tm_fills,
                    sel_back.tm_memcpy_ns/1000.0, sel_back.tm_wait_ns/1000.0, sel_back.tm_enqueue_ns/1000.0,
                    sel_back.tm_memcpy_bytes/1048576.0,
                    (unsigned long long) sel_back.tm_minor_faults, (unsigned long long) sel_back.tm_major_faults);
            }
        }
    }

    llama_moe_cache_snapshot export_snapshot() const {
        wait_pf_worker();
        llama_moe_cache_snapshot snap;
        snap.groups.resize(groups.size());
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            auto & sg = snap.groups[ig];
            sg.n_slots         = g.n_slots;
            sg.n_filled        = g.lru.n_filled;
            sg.key_of          = g.lru.key_of;
            sg.prev            = g.lru.prev;
            sg.next            = g.lru.next;
            std::copy(std::begin(g.lru.head), std::end(g.lru.head), sg.head.begin());
            std::copy(std::begin(g.lru.tail), std::end(g.lru.tail), sg.tail.begin());
            sg.list_of         = g.lru.list_of;
            sg.crf             = g.lru.crf;
            sg.last_use        = g.lru.last_use;
            sg.seed_until      = g.lru.seed_until;
            sg.pf_count        = g.lru.pf_count;
            sg.clock           = g.lru.clock;
            sg.canonical_slots = g.canonical_slots;
        }
        snap.cpu_acc.resize(layers.size(), 0);
        for (size_t il = 0; il < layers.size(); ++il) {
            snap.cpu_acc[il] = layers[il].cpu_acc;
        }
        return snap;
    }

    void restore_snapshot(const llama_moe_cache_snapshot & snap) {
        wait_pf_worker();
        for (auto & ly : layers) {
            ly.pf_inflight.clear();
        }
        if (snap.groups.size() != groups.size()) {
            return;
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            const auto & sg = snap.groups[ig];
            if (sg.n_slots != g.n_slots || sg.n_filled <= 0 || g.n_slots <= 0) {
                continue;
            }
            const device & d = devices[g.id];
            auto set_fn = d.copy_set ? d.copy_set : ggml_backend_tensor_set_async;

            // upload active experts sorted by layer/expert to coalesce host reads
            struct entry {
                int32_t il;
                int32_t expert;
                int32_t slot;
            };
            std::vector<entry> items;
            items.reserve(sg.n_filled);
            for (int32_t s = 0; s < sg.n_slots; ++s) {
                const int32_t key = sg.key_of[s];
                if (key >= 0) {
                    items.push_back({ g.lru.key_layer(key), g.lru.key_expert(key), s });
                }
            }
            std::sort(items.begin(), items.end(), [](const entry & a, const entry & b) {
                if (a.il != b.il) return a.il < b.il;
                return a.expert < b.expert;
            });

            for (const entry & e : items) {
                const layer & l = layers[e.il];
                // fixed layout: permanent experts were already placed by init_layout
                // of this instance, and cold experts come from selective backing or pinned backing
                const int32_t cold_index = fixed_layout ? l.host_index[e.expert] : e.expert;
                if (cold_index < 0) {
                    continue;
                }
                if (fixed_layout && backing_mode != cold_backing_mode::PIN) {
                    upload_cold_expert(e.il, e.expert, e.slot, l, g, d, d.copy_set != nullptr);
                    continue;
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    ggml_tensor * bank    = split_banks ? g.dyn_banks[ip] : g.banks[ip];
                    const size_t esz      = w->nb[2];
                    const uint8_t * src   = fixed_layout ?
                        (const uint8_t *) ggml_backend_buffer_get_base(l.backing[ip].get()) + cold_index*esz :
                        (const uint8_t *) w->data + e.expert * esz;
                    const int32_t target_slot = split_banks ? (e.slot - g.perm_slots) : e.slot;
                    GGML_ASSERT(target_slot >= 0);
                    set_fn(d.backend, bank, src, target_slot * esz, esz);
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * sbank = split_banks ? g.dyn_scale_banks[ip][k] : g.scale_banks[ip][k];
                        if (sbank != nullptr) {
                            const int64_t rows  = g.scale_rows[ip][k];
                            const size_t  ssize = rows * sizeof(float);
                            set_fn(d.backend, sbank, l.scales[ip][k].data() + e.expert * rows, target_slot * ssize, ssize);
                        }
                    }
                }
            }
            if (d.copy_set && d.copy_record && d.wait_copy) {
                d.copy_record(d.backend);
                d.wait_copy(d.backend);
            }

            g.lru.n_filled = sg.n_filled;
            g.lru.key_of   = sg.key_of;
            g.lru.prev     = sg.prev;
            g.lru.next     = sg.next;
            std::copy(sg.head.begin(), sg.head.end(), std::begin(g.lru.head));
            std::copy(sg.tail.begin(), sg.tail.end(), std::begin(g.lru.tail));
            g.lru.list_of  = sg.list_of;
            g.lru.crf      = sg.crf;
            g.lru.last_use = sg.last_use;
            g.lru.seed_until = sg.seed_until;
            g.lru.pf_count   = sg.pf_count;
            g.lru.clock    = sg.clock;
            g.canonical_slots = sg.canonical_slots;
            for (int32_t il : g.layers) {
                g.lru.slot_map[il] = g.canonical_slots[il].data();
                if (layers[il].slot_map != nullptr && layers[il].slot_map->data != nullptr) {
                    if (split_banks) {
                        int32_t * dst_slots = (int32_t *) layers[il].slot_map->data;
                        const size_t n_exp = (size_t) layers[il].slot_map->ne[1];
                        for (size_t e = 0; e < n_exp; ++e) {
                            const int32_t s = g.canonical_slots[il][e];
                            dst_slots[e] = s >= g.perm_slots ? (s - g.perm_slots) : g.dyn_slots;
                        }
                    } else {
                        std::memcpy(layers[il].slot_map->data, g.canonical_slots[il].data(), ggml_nbytes(layers[il].slot_map));
                    }
                }
            }
        }
        for (size_t il = 0; il < layers.size() && il < snap.cpu_acc.size(); ++il) {
            layers[il].cpu_acc = snap.cpu_acc[il];
        }
    }
    bool rebuild_dynamic_banks(int32_t target_slots, bool allow_fail_hook) {
        std::vector<size_t> n_tensors_dyn(devices.size(), 0);
        for (const group & g : groups) {
            if (g.n_slots == 0) continue;
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors_dyn[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size());
        }
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors_dyn[id] > 0) {
                ggml_init_params params = { n_tensors_dyn[id]*ggml_tensor_overhead(), nullptr, true };
                devices[id].ctx_dyn.reset(ggml_init(params));
                if (!devices[id].ctx_dyn) throw std::runtime_error("failed to resize dynamic MoE cache context");
            }
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) continue;
            g.dyn_slots = target_slots;
            g.n_slots = g.perm_slots + g.dyn_slots;
            ggml_context * ctx_dyn = devices[g.id].ctx_dyn.get();
            const int32_t dyn_bank_slots = g.dyn_slots + n_zero + 2;
            const int32_t dyn_view_slots = g.dyn_slots + n_zero + 1;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * dyn_bank = ggml_new_tensor_3d(ctx_dyn, t->type, t->ne[0], t->ne[1], dyn_bank_slots);
                GGML_ASSERT(dyn_bank->nb[2] == t->nb[2]);
                ggml_format_name(dyn_bank, "moe_cache.dyn.%zu.%s", ig, t->name);
                g.dyn_banks[ip] = dyn_bank;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        ggml_tensor * ds = ggml_new_tensor_2d(ctx_dyn, GGML_TYPE_F32, g.scale_rows[ip][k], dyn_bank_slots);
                        ggml_format_name(ds, "moe_cache.dyn.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                        g.dyn_scale_banks[ip][k] = ds;
                    }
                }
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * dbank = g.dyn_banks[ip];
                    ggml_tensor * dyn_cached = ggml_view_3d(ctx_dyn, dbank, dbank->ne[0], dbank->ne[1], dyn_view_slots, dbank->nb[1], dbank->nb[2], 0);
                    ggml_format_name(dyn_cached, "moe_cache.dyn.%s", l.experts[ip]->name);
                    auto & b = bindings[l.experts[ip]];
                    b.dyn_cached = dyn_cached;
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (g.dyn_scale_banks[ip][k] != nullptr) {
                            const int64_t rows = g.scale_rows[ip][k];
                            ggml_tensor * dsbank = g.dyn_scale_banks[ip][k];
                            b.dyn_scales[k] = rows == 1 ? ggml_view_1d(ctx_dyn, dsbank, dyn_view_slots, 0) :
                                ggml_view_2d(ctx_dyn, dsbank, rows, dyn_view_slots, dsbank->nb[1], 0);
                        }
                    }
                }
            }
        }
        if (allow_fail_hook) {
            if (const char * f = std::getenv("BEL_EXPERT_RESIZE_FAIL_GROW"); f && *f && std::strcmp(f, "0") != 0) {
                throw std::runtime_error("BEL_EXPERT_RESIZE_FAIL_GROW");
            }
        }
        for (device & d : devices) {
            if (!d.ctx_dyn) continue;
            d.buf_dyn = llama_memory_bufs::alloc_buf(d.ctx_dyn.get(), d.buft, false, "MoE cache dyn");
            ggml_backend_buffer_clear(d.buf_dyn.get(), 0);
            ggml_backend_buffer_set_usage(d.buf_dyn.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            d.buf_dyn_size = ggml_backend_buffer_get_size(d.buf_dyn.get());
        }
        for (group & g : groups) {
            if (g.n_slots == 0) continue;
            for (const auto & banks : g.dyn_scale_banks) {
                if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                    const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                    ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                }
            }
            g.lru.resize_dynamic(g.n_slots);
            for (int32_t il : g.layers) {
                if (layers[il].slot_map != nullptr && layers[il].slot_map->data != nullptr) {
                    int32_t * dst_slots = (int32_t *) layers[il].slot_map->data;
                    std::fill(dst_slots, dst_slots + layers[il].slot_map->ne[1], g.dyn_slots);
                }
                if (layers[il].slot_map_fill != nullptr && layers[il].slot_map_fill->data != nullptr) {
                    int32_t * fill_slots = (int32_t *) layers[il].slot_map_fill->data;
                    std::fill(fill_slots, fill_slots + layers[il].slot_map_fill->ne[1], -1);
                }
            }
        }
        return true;
    }

    bool resize_vmm(int32_t slots, int32_t previous) {
        auto & d = devices.front();
        if (d.copy_record && d.wait_copy) {
            d.copy_record(d.backend);
            d.wait_copy(d.backend);
        }
        ggml_backend_synchronize(d.backend);

        // Commit shapes and invalidate the LRU only after all projections have grown.
        const char * fail = std::getenv("BEL_EXPERT_RESIZE_FAIL_GROW");
        for (auto & g : groups) {
            for (auto * bank : g.banks) {
                if (!vmm_resize(bank->buffer, bank_bytes(bank, g.perm_slots + slots + 1)) ||
                        (slots > previous && fail && *fail && std::strcmp(fail, "0") != 0)) {
                    for (const auto & old : groups) {
                        for (auto * w : old.banks) {
                            GGML_ASSERT(vmm_resize(w->buffer, bank_bytes(w, old.n_slots + 1)));
                        }
                    }
                    return false;
                }
            }
        }
        auto resize = [](ggml_tensor * t, int32_t n) {
            t->ne[2] = n;
            t->nb[3] = n*t->nb[2];
        };
        for (auto & g : groups) {
            g.dyn_slots = slots;
            g.n_slots = g.perm_slots + slots;
            g.lru.resize_dynamic(g.n_slots);
            for (auto * bank : g.banks) {
                resize(bank, g.n_slots + 1);
                ggml_backend_tensor_memset(bank, 0, g.n_slots*bank->nb[2], bank->nb[2]);
            }
            for (int32_t il : g.layers) {
                for (auto * w : layers[il].experts) {
                    resize(bindings.at(w).cached, g.n_slots);
                }
            }
        }
        d.buf_dyn_size = estimate_device_dyn_bytes(0, slots);
        return true;
    }

    bool resize_dynamic(int32_t target_dyn_slots) {
        if ((!split_banks && !vmm_page) || no_alloc || groups.empty()) {
            return false;
        }
        const int32_t min_allowed = std::max<int32_t>(1, n_expert_used);
        int32_t clamped = std::max(target_dyn_slots, min_allowed);
        int32_t prev_dyn = 0;
        bool any_change = false;
        for (const group & g : groups) {
            if (g.n_slots == 0) continue;
            clamped = std::min(clamped, g.max_slots - g.perm_slots);
            prev_dyn = g.dyn_slots;
        }
        for (const group & g : groups) {
            if (g.n_slots > 0 && g.dyn_slots != clamped) {
                any_change = true;
                break;
            }
        }
        if (!any_change) {
            return true;
        }
        if (clamped > prev_dyn) {
            for (size_t id = 0; id < devices.size(); ++id) {
                ggml_backend_dev_t dev = ggml_backend_get_device(devices[id].backend);
                if (!dev) continue;
                size_t free_mem = 0, tot_mem = 0;
                ggml_backend_dev_memory(dev, &free_mem, &tot_mem);
                const size_t want_bytes = estimate_device_dyn_bytes(id, clamped);
                if (tot_mem > 0 && free_mem + devices[id].buf_dyn_size < want_bytes) {
                    LLAMA_LOG_WARN("llama_moe_cache: insufficient memory to grow dynamic bank %d -> %d slots (free=%.2f MiB, need=%.2f MiB)\n",
                            prev_dyn, clamped, (free_mem + devices[id].buf_dyn_size)/1048576.0, want_bytes/1048576.0);
                    return false;
                }
            }
        }
        wait_pf_worker();
        for (auto & ly : layers) {
            ly.pf_inflight.clear();
            ly.has_fills = false;
            ly.fill_dirty = true;
            std::fill(ly.cpu_experts.begin(), ly.cpu_experts.end(), -1);
        }
        if (vmm_page) {
            return resize_vmm(clamped, prev_dyn);
        }
        for (device & d : devices) {
            ggml_backend_synchronize(d.backend);
            d.buf_dyn.reset();
            d.ctx_dyn.reset();
            d.buf_dyn_size = 0;
        }
        try {
            rebuild_dynamic_banks(clamped, clamped > prev_dyn);
        } catch (const std::exception & err) {
            LLAMA_LOG_WARN("llama_moe_cache: dynamic bank resize %d -> %d failed (%s), rolling back to %d slots\n",
                    prev_dyn, clamped, err.what(), prev_dyn);
            for (device & d : devices) {
                d.buf_dyn.reset();
                d.ctx_dyn.reset();
                d.buf_dyn_size = 0;
            }
            rebuild_dynamic_banks(prev_dyn, false);
            return false;
        }
        LLAMA_LOG_INFO("llama_moe_cache: resized dynamic bank to %d slots/group (perm=%d untouched, dyn=%.2f MiB)\n",
                clamped, groups.front().perm_slots, devices.front().buf_dyn_size/1048576.0);
        return true;
    }

    size_t estimate_device_dyn_bytes(size_t dev_idx, int32_t dyn_slots_per_group) const {
        size_t total = 0;
        const int32_t extra = split_banks ? 2 : 1;
        for (const group & g : groups) {
            if (g.n_slots == 0 || (size_t) g.id != dev_idx) continue;
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                if (vmm_page) {
                    total += bank_bytes(g.ref[ip], g.perm_slots + dyn_slots_per_group + 1) - bank_bytes(g.ref[ip], g.perm_slots);
                    continue;
                }
                total += GGML_PAD(g.ref[ip]->nb[2]*(dyn_slots_per_group + n_zero + extra), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        total += GGML_PAD(rows*sizeof(float)*(dyn_slots_per_group + n_zero + extra), alignment);
                    }
                }
            }
        }
        return total;
    }

    size_t estimate_dyn_bytes(int32_t dyn_slots_per_group) const {
        size_t total = 0;
        for (size_t id = 0; id < devices.size(); ++id) {
            total += estimate_device_dyn_bytes(id, dyn_slots_per_group);
        }
        return total;
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w, llama_moe_cache_bank bank) const {
    return pimpl->get_experts(w, bank);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
#ifdef GGML_USE_CUDA
    if (pimpl->device_pull) {
        ggml_tensor * args[] = { ids };
        auto * slots = ggml_custom_4d(ctx0, GGML_TYPE_I32, ids->ne[0], ids->ne[1], 1, 1, args, 1,
                [](ggml_tensor *, int, int, void *) { GGML_ABORT("expert pull requires CUDA"); }, 1, nullptr);
        ggml_cuda_custom_dispatch::set(slots, &pimpl->layers[il].dispatch);
        if (!ggml_backend_supports_op(pimpl->backend(il), slots)) throw std::runtime_error("unsupported expert pull backend");
        ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
        g.cb(slots, "ffn_moe_pull", il);
        ggml_build_forward_expand(g.gf, slots);
        return { il, slots, nullptr, nullptr, nullptr, {} };
    }
#endif
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];
    if (pimpl->oracle_enabled && layer.cur != nullptr) {
        if (pimpl->layers[il].cur_of_lookup.size() > 64) {
            pimpl->layers[il].cur_of_lookup.clear();
        }
        pimpl->layers[il].cur_of_lookup[slots] = layer.cur;
    }

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    ggml_tensor * perm_slots = nullptr;
    if (pimpl->split_banks && pimpl->layers[il].slot_map_perm != nullptr) {
        ggml_tensor * ps = ggml_get_rows(ctx0, pimpl->layers[il].slot_map_perm, ids);
        if (ggml_backend_supports_op(pimpl->backend(il), ps)) {
            ggml_backend_sched_set_tensor_backend(g.sched, ps, pimpl->backend(il));
            g.cb(ps, "ffn_moe_perm_slots", il);
            ggml_build_forward_expand(g.gf, ps);
            perm_slots = ggml_reshape_2d(ctx0, ps, selected_experts->ne[0], selected_experts->ne[1]);
        }
    }

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    ggml_tensor * fill_slots = nullptr;
    const auto & dev = pimpl->devices[pimpl->groups[pimpl->layers[il].ig].id];
    int32_t max_overlap = (pimpl->overlap_enabled && dev.copy_set != nullptr) ? 8 : 0;
    if (max_overlap > 0 && dev.overlap_max_batch != nullptr) {
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w != nullptr) {
                max_overlap = std::min(max_overlap, dev.overlap_max_batch(pimpl->backend(il), w->type));
            }
        }
    } else if (max_overlap > 0) {
        max_overlap = 1;
    }
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (pimpl->nemo_mt_overlap && pimpl->nemo_single_pass && pimpl->pager && pimpl->pager->n35_mt && max_overlap > 0) {
        max_overlap = 16;
    }
#endif
    pimpl->layers[il].overlap_max_tokens = max_overlap;
    if (selected_experts->ne[1] <= max_overlap && pimpl->layers[il].slot_map_fill != nullptr) {
        ggml_tensor * fslots = ggml_get_rows(ctx0, pimpl->layers[il].slot_map_fill, ids);
        if (ggml_backend_supports_op(pimpl->backend(il), fslots)) {
            ggml_backend_sched_set_tensor_backend(g.sched, fslots, pimpl->backend(il));
            g.cb(fslots, "ffn_moe_fill_slots", il);
            fill_slots = ggml_reshape_2d(ctx0, fslots, selected_experts->ne[0], selected_experts->ne[1]);
        }
    }

    std::vector<ggml_tensor *> chunk_slots;
#if defined(__linux__) && defined(GGML_USE_CUDA)
    {
        const auto & ly = pimpl->layers[il];
        const auto & grp = pimpl->groups[ly.ig];
        if (pimpl->iq2_scalable_prefill && grp.mixed_pager && !ly.slot_map_chunks.empty() &&
                selected_experts->ne[1] * selected_experts->ne[0] > grp.n_slots) {
            const size_t n_extra = std::min(ly.slot_map_chunks.size(), size_t((ggml_nelements(ids) - 1) / grp.n_slots));
            chunk_slots.reserve(n_extra);
            for (size_t ci = 0; ci < n_extra; ++ci) {
                ggml_tensor * cs = ggml_get_rows(ctx0, ly.slot_map_chunks[ci], ids);
                if (!ggml_backend_supports_op(pimpl->backend(il), cs)) {
                    return {};
                }
                ggml_backend_sched_set_tensor_backend(g.sched, cs, pimpl->backend(il));
                g.cb(cs, "ffn_moe_chunk_slots", il);
                // Expand each map only after the previous chunk has consumed its slots.
                chunk_slots.push_back(ggml_reshape_2d(ctx0, cs, selected_experts->ne[0], selected_experts->ne[1]));
            }
        }
    }
#endif
    slots = ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]);
    if (!chunk_slots.empty()) {
        ggml_moe_set_chunk_ids(slots);
        for (ggml_tensor * cs : chunk_slots) {
            ggml_moe_set_chunk_ids(cs);
        }
    }
    return { il, slots, perm_slots, fill_slots, cpu_ids, std::move(chunk_slots) };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data,
        ggml_tensor * extra_overlap) const {
    GGML_ASSERT(lookup.slots != nullptr);

    // pre-expand cached weight views so gate/up/GLU stay adjacent for CUDA kernel fusion
    static const bool expand_views_first = []() {
        const char * e = getenv("BEL_MOE_PREEXPAND_VIEWS");
        return !e || atoi(e) != 0;
    }();
    const bool split = lookup.perm_slots != nullptr;
    if (expand_views_first) {
        for (const ggml_tensor * w : pimpl->layers[lookup.il].experts) {
            if (split) {
                if (ggml_tensor * perm = pimpl->get_experts(w, LLAMA_MOE_CACHE_BANK_PERM)) {
                    ggml_build_forward_expand(g.gf, perm);
                }
                if (ggml_tensor * dyn = pimpl->get_experts(w, LLAMA_MOE_CACHE_BANK_DYN)) {
                    ggml_build_forward_expand(g.gf, dyn);
                }
            } else if (ggml_tensor * cached = pimpl->get_experts(w)) {
                ggml_build_forward_expand(g.gf, cached);
            }
        }
    }

    const llama_moe_cache_bank slot_bank = split ? LLAMA_MOE_CACHE_BANK_DYN : LLAMA_MOE_CACHE_BANK_DEFAULT;
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (pimpl->nemo_groups && selected_experts->ne[1] == 1 && lookup.fill_slots) {
        auto & n = *pimpl->nemo_groups;
        GGML_ASSERT(cur->type == GGML_TYPE_F32 && ggml_nelements(cur) == 768 && ggml_nelements(lookup.fill_slots) == 10);
        ggml_build_forward_expand(g.gf, ggml_cpy(g.ctx0, cur, n.input));
        if (extra_overlap) {
            ggml_build_forward_expand(g.gf, extra_overlap);
        }
        // The fill callback writes by slot. Gather in the authoritative rank order before weighting.
        return ggml_get_rows(g.ctx0, n.out, lookup.fill_slots);
    }
#endif
    if (pimpl->nemo_single_pass && (selected_experts->ne[1] == 1 || (pimpl->nemo_mt_overlap && selected_experts->ne[1] <= 16)) && lookup.fill_slots) {
        // Launch the mixer and shared FFN before the fence, then evaluate all routed experts together.
        if (extra_overlap) {
            ggml_build_forward_expand(g.gf, extra_overlap);
        }
        return build(cur, selected_experts, lookup.fill_slots, slot_bank, user_data);
    }
    // Each map owns one resident union. Consume every row tile before submitting the next map.
    auto project = [&](ggml_tensor * slots) {
        const char * e = std::getenv("BEL_NEMO_IQ2_TILE");
        const int64_t tile = e ? std::clamp(std::atoi(e), 16, 512) : 512;
        const int64_t rows = selected_experts->ne[1];
        if (!e || !pimpl->mixed_layout || !pimpl->iq2_scalable_prefill || rows <= tile) {
            return build(cur, selected_experts, slots, slot_bank, user_data);
        }
        GGML_ASSERT(cur->ne[2] == rows && slots->ne[1] == rows);
        std::vector<ggml_tensor *> parts;
        for (int64_t r = 0; r < rows; r += tile) {
            const int64_t n = std::min(tile, rows - r);
            auto view = [&](ggml_tensor * t) {
                return ggml_view_2d(g.ctx0, t, t->ne[0], n, t->nb[1], r * t->nb[1]);
            };
            auto * x = ggml_view_3d(g.ctx0, cur, cur->ne[0], cur->ne[1], n, cur->nb[1], cur->nb[2], r * cur->nb[2]);
            auto * tile_slots = view(slots);
            if (ggml_moe_chunk_ids(slots)) {
                tile_slots = ggml_reshape_2d(g.ctx0, tile_slots, slots->ne[0], n);
                ggml_moe_set_chunk_ids(tile_slots);
            }
            auto * y = build(x, view(selected_experts), tile_slots, slot_bank, user_data);
            ggml_build_forward_expand(g.gf, y);
            parts.push_back(y);
        }
        while (parts.size() > 1) {
            size_t n = 0;
            for (size_t i = 0; i < parts.size(); i += 2) {
                parts[n++] = i + 1 < parts.size() ? ggml_concat(g.ctx0, parts[i], parts[i+1], 2) : parts[i];
            }
            parts.resize(n);
        }
        return parts.front();
    };
    ggml_tensor * experts = project(lookup.slots);
    if (split) {
        ggml_tensor * perm_out = build(cur, selected_experts, lookup.perm_slots, LLAMA_MOE_CACHE_BANK_PERM, user_data);
        ggml_build_forward_expand(g.gf, experts);
        ggml_build_forward_expand(g.gf, perm_out);
        experts = ggml_add(g.ctx0, experts, perm_out);
        g.cb(experts, "ffn_moe_perm_merged", lookup.il);
    }
    if (extra_overlap != nullptr) {
        // overlap independent GPU work (e.g. shared expert) alongside resident hits before fill transfers settle
        ggml_build_forward_expand(g.gf, experts);
        ggml_build_forward_expand(g.gf, extra_overlap);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, LLAMA_MOE_CACHE_BANK_OFF, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.fill_slots != nullptr) {
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.fill_slots, slot_bank, user_data));
        g.cb(experts, "ffn_moe_fill_merged", lookup.il);
    }

    if (!lookup.chunk_slots.empty()) {
        for (ggml_tensor * cs : lookup.chunk_slots) {
            ggml_build_forward_expand(g.gf, experts);
            ggml_build_forward_expand(g.gf, cs);
            experts = ggml_add(g.ctx0, experts, project(cs));
            g.cb(experts, "ffn_moe_chunk_merged", lookup.il);
        }
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, llama_moe_cache_bank bank) const {
    return pimpl->get_scales(w, kind, bank);
}

int llama_moe_cache::copy_prefix(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy_prefix(backend, src, dst, graph);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (pimpl->vmm_page) {
            res[d.buft] += d.buf_size + d.buf_dyn_size;
        }
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
        if (d.buf_dyn) {
            res[ggml_backend_buffer_get_type(d.buf_dyn.get())] += d.buf_dyn_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}

bool llama_moe_cache::has_fixed_layout() const {
    return pimpl->fixed_layout;
}

std::vector<llama_moe_prediction> llama_moe_cache::predict_mixed_routes(int32_t token) const {
    std::vector<llama_moe_prediction> result;
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (pimpl->recent.empty()) return result;
    const auto & row = pimpl->recent[uint32_t(token) % pimpl->recent.size()];
    if (row.token != token) return result;
    for (int key : row.keys) {
        const auto & g = pimpl->groups[pimpl->layers[key / 512].ig];
        const auto & p = *g.mixed_pager;
        const bool hit = g.lru.slot_map[key / 512][key % 512] < g.lru.n_slots;
        const auto tier = hit ? llama_moe_prediction::GPU : (p.directory[key] >= 0 ? llama_moe_prediction::HOST : llama_moe_prediction::DISK);
        result.push_back({key, tier, p.host_stride, !hit && g.lru.n_filled == g.lru.n_slots});
    }
#else
    (void) token;
#endif
    return result;
}

bool llama_moe_cache::has_mixed_pager() const {
    return pimpl->mixed_layout;
}

bool llama_moe_cache::has_nemo_pager() const {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    return pimpl->pager != nullptr;
#else
    return false;
#endif
}

size_t llama_moe_cache::host_arena_bytes() const {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    return pimpl->pager ? pimpl->pager->bytes : 0;
#else
    return 0;
#endif
}

double llama_moe_cache::gpu_fill_fraction() const {
    if (pimpl->groups.empty()) return 0.0;
    const auto & lru = pimpl->groups.front().lru;
    return lru.n_slots > 0 ? double(lru.n_filled) / double(lru.n_slots) : 0.0;
}

double llama_moe_cache::host_fill_fraction() const {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (!pimpl->pager || pimpl->pager->keys.empty()) return 0.0;
    const size_t used = pimpl->pager->keys.size() - pimpl->pager->free_slots.size();
    return double(used) / double(pimpl->pager->keys.size());
#else
    return 0.0;
#endif
}

uint64_t llama_moe_cache::total_moe_bytes() const {
    uint64_t total = 0;
    for (const auto & l : pimpl->layers) {
        for (const ggml_tensor * w : l.experts) {
            if (w) total += ggml_nbytes(w);
        }
    }
    return total;
}

bool llama_moe_cache::has_split_banks() const {
    return pimpl->split_banks || pimpl->vmm_page;
}

int32_t llama_moe_cache::perm_slots_per_group() const {
    return pimpl->groups.empty() ? 0 : pimpl->groups.front().perm_slots;
}

int32_t llama_moe_cache::dyn_slots_per_group() const {
    return pimpl->groups.empty() ? 0 : pimpl->groups.front().dyn_slots;
}

int32_t llama_moe_cache::min_prefill_dyn_slots() const {
    int32_t res = 0;
    for (const auto & g : pimpl->groups) {
        if (g.n_slots == 0) continue;
        res = std::max(res, std::max<int32_t>(g.max_cold_layer > 0 ? pimpl->n_expert_used : 0, g.max_cold_layer));
    }
    return res;
}

int32_t llama_moe_cache::min_decode_dyn_slots() const {
    const int32_t prefill_min = min_prefill_dyn_slots();
    if (prefill_min == 0) {
        return 0;
    }
    if (pimpl->decode_min_dyn > 0) {
        const int32_t min_allowed = std::max<int32_t>(1, pimpl->n_expert_used);
        return std::max(min_allowed, std::min(pimpl->decode_min_dyn, prefill_min));
    }
    return prefill_min;
}

size_t llama_moe_cache::perm_bytes() const {
    if (!has_split_banks()) return 0;
    size_t res = 0;
    for (const auto & d : pimpl->devices) {
        res += d.buf_size;
    }
    return res;
}

size_t llama_moe_cache::dyn_bytes() const {
    size_t res = 0;
    for (const auto & d : pimpl->devices) {
        res += has_split_banks() ? d.buf_dyn_size : d.buf_size;
    }
    return res;
}

size_t llama_moe_cache::estimate_dyn_bytes(int32_t dyn_slots_per_group) const {
    return pimpl->estimate_dyn_bytes(dyn_slots_per_group);
}

uint32_t llama_moe_cache::max_safe_prefill_ubatch() const {
    if (!pimpl->fixed_layout || pimpl->groups.empty()) {
        return UINT32_MAX;
    }
    const int32_t d = dyn_slots_per_group();
    if (d >= min_prefill_dyn_slots()) {
        return UINT32_MAX;
    }
    return (uint32_t) std::max<int32_t>(1, d / std::max<int32_t>(1, pimpl->n_expert_used));
}

bool llama_moe_cache::resize_dynamic(int32_t target_dyn_slots_per_group) {
    return pimpl->resize_dynamic(target_dyn_slots_per_group);
}

llama_moe_cache_snapshot llama_moe_cache::export_snapshot() const {
    return pimpl->export_snapshot();
}

void llama_moe_cache::restore_snapshot(const llama_moe_cache_snapshot & snap) {
    pimpl->restore_snapshot(snap);
}

bool llama_moe_cache::nemo_oracle_get(int32_t src_blk, int32_t & tgt_blk,
        ggml_tensor *& scale, ggml_tensor *& bias,
        ggml_tensor *& down, ggml_tensor *& up) const {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (!pimpl->nemo_oracle) return false;
    const auto * e = pimpl->nemo_oracle->for_src_blk(src_blk);
    if (!e) return false;
    if (pimpl->nemo_oracle_filtered && (e->tgt_blk < 0 || e->tgt_blk >= (int32_t) pimpl->nemo_oracle_mask.size() || !pimpl->nemo_oracle_mask[e->tgt_blk])) {
        return false;
    }
    tgt_blk = e->tgt_blk;
    scale = e->scale;
    bias  = e->bias;
    down  = e->down;
    up    = e->up;
    return true;
#else
    (void) src_blk; (void) tgt_blk; (void) scale; (void) bias; (void) down; (void) up;
    return false;
#endif
}

void llama_moe_cache::nemo_oracle_set_pred(int32_t src_blk, int32_t tgt_blk,
        ggml_tensor * pred_ids, ggml_tensor * pred_scores) const {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (src_blk < 0 || src_blk >= (int32_t) pimpl->layers.size()) return;
    pimpl->layers[src_blk].nemo_pred_tgt = tgt_blk;
    pimpl->layers[src_blk].nemo_pred_ids = pred_ids;
    pimpl->layers[src_blk].nemo_pred_scores = pred_scores;
#else
    (void) src_blk; (void) tgt_blk; (void) pred_ids; (void) pred_scores;
#endif
}

bool llama_moe_cache::nemo_cpu_oracle_enabled() const {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    return pimpl->nemo_cpu_oracle && pimpl->nemo_cpu_oracle->enabled;
#else
    return false;
#endif
}

void llama_moe_cache::nemo_cpu_oracle_set_cur(int32_t src_blk, ggml_tensor * cur) const {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (src_blk < 0 || src_blk >= (int32_t) pimpl->layers.size()) return;
    pimpl->layers[src_blk].nemo_cpu_cur = cur;
#else
    (void) src_blk; (void) cur;
#endif
}

bool llama_moe_cache::nemo_laplace_enabled() const {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    return pimpl->nemo_laplace && pimpl->nemo_laplace->enabled;
#else
    return false;
#endif
}

void llama_moe_cache::nemo_laplace_set_tensors(int32_t blk, ggml_tensor * shortcut, ggml_tensor * logits) const {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (blk < 0 || blk >= (int32_t) pimpl->layers.size()) return;
    pimpl->layers[blk].nemo_laplace_sc = shortcut;
    pimpl->layers[blk].nemo_laplace_lg = logits;
#else
    (void) blk; (void) shortcut; (void) logits;
#endif
}

bool llama_moe_cache::nemo_nearmiss_enabled() const {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    return pimpl->pager && pimpl->pager->reuse && (pimpl->pager->reuse->sentinel || pimpl->pager->reuse->nm_alpha > 0.0f);
#else
    return false;
#endif
}

void llama_moe_cache::nemo_nearmiss_set_logits(int32_t blk, ggml_tensor * logits) const {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (blk < 0 || blk >= (int32_t) pimpl->layers.size()) return;
    pimpl->layers[blk].nemo_laplace_lg = logits;
#else
    (void) blk; (void) logits;
#endif
}

bool llama_moe_cache::nemo_ra_enabled() const {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    return pimpl->nemo_ra_on;
#else
    return false;
#endif
}

void llama_moe_cache::nemo_ra_set_tensor(int32_t src_blk, int32_t tgt_blk, ggml_tensor * p_scores) const {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (!pimpl->nemo_ra_on || src_blk < 0 || (size_t) src_blk >= pimpl->nemo_ra_entries.size()) return;
    pimpl->nemo_ra_entries[src_blk] = { tgt_blk, p_scores };
#else
    (void) src_blk; (void) tgt_blk; (void) p_scores;
#endif
}

void llama_moe_cache::nemo_begin_ubatch(const int32_t * tokens, int32_t n_tokens) {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (!pimpl->recent.empty()) {
        pimpl->batch_tokens.clear();
        if (tokens && n_tokens > 0 && n_tokens <= 512) {
            pimpl->batch_tokens.assign(tokens, tokens+n_tokens);
            for (int32_t i = 0; i < n_tokens; ++i) {
                auto & row = pimpl->recent[uint32_t(tokens[i]) % pimpl->recent.size()];
                row.token = tokens[i];
                row.last = i;
                row.keys.clear();
            }
        }
    }
    if (pimpl->nemo_cpu_oracle) ++pimpl->nemo_cpu_oracle->epoch;
    if (pimpl->nemo_laplace) {
        ++pimpl->nemo_laplace->epoch;
        if (n_tokens > 1) pimpl->nemo_laplace->request_reset();
    }
    if (pimpl->pager) pimpl->pager->notify_epoch();
    if (pimpl->pager && pimpl->pager->pf_slice) {
        pimpl->pager->poll_pf_cqes(false);
        pimpl->pager->reclaim_stale_pf(-1, -1, pimpl->groups.front().lru);
    }
    if (!pimpl->pager || !pimpl->nemo_tokpf.enabled || pimpl->groups.empty()) return;
    pimpl->nemo_tokpf.begin_ubatch(tokens, n_tokens);
    if (n_tokens == 1 && !pimpl->nemo_tokpf.prefetched_this_tok) {
        pimpl->nemo_tokpf.prefetched_this_tok = true;
        pimpl->nemo_tokpf.predict(pimpl->nemo_tokpf_cands);
        pimpl->nemo_tokpf_pairs.clear();
        for (const auto & c : pimpl->nemo_tokpf_cands) {
            pimpl->nemo_tokpf_pairs.emplace_back(c.il, c.expert);
        }
        pimpl->pager->prefetch_submit_pairs(-1, pimpl->groups.front().lru, pimpl->nemo_tokpf_pairs, pimpl->nemo_tokpf.budget);
        if (pimpl->pager->pf_slice) pimpl->pager->pump_pf(0, pimpl->groups.front().lru);
    }
#else
    (void) tokens; (void) n_tokens;
#endif
}

void llama_moe_cache::nemo_begin_verify(int32_t n_tokens) {
    pimpl->nemo_verify_active = (n_tokens >= 2 && n_tokens <= 16);
    pimpl->nemo_vp = n_tokens;
    if (pimpl->nemo_verify_active && (pimpl->nemo_lt_budget >= 0 || pimpl->nemo_lt_host_budget >= 0)) {
        pimpl->nemo_lt_rounds++;
        pimpl->nemo_lt_orig += (uint64_t) n_tokens;
    }
}

void llama_moe_cache::nemo_end_verify() {
    if (pimpl->nemo_verify_active && (pimpl->nemo_lt_budget >= 0 || pimpl->nemo_lt_host_budget >= 0)) {
        pimpl->nemo_lt_kept += (uint64_t) pimpl->nemo_vp;
    }
    pimpl->nemo_verify_active = false;
}

int32_t llama_moe_cache::nemo_valid_prefix() const {
    return pimpl->nemo_vp;
}

bool llama_moe_cache::nemo_pager_borrow(nemo_borrow_info & out) const {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (!pimpl->pager || pimpl->groups.empty()) return false;
    const auto & g = pimpl->groups.front();
    auto & p = *pimpl->pager;
    if (g.banks.size() != 2 || !g.banks[0] || !g.banks[1]) return false;
    // Re-canonicalize swapped landing pointers so host(slot, 0) matches linear arena offsets.
    if (p.reuse) {
        const size_t stage_bytes = p.use_nss
                ? (size_t(p.nss_total) + size_t(p.pf_cap)) * BEL_NEMO_EXPERT_BYTES
                : (p.depth + p.pf_experts * 2) * p.stride;
        for (int i = 0; i < p.nss_total; ++i) {
            p.landing[i] = p.memory + size_t(i) * BEL_NEMO_EXPERT_BYTES;
        }
        for (int i = 0; i < (int) p.keys.size(); ++i) {
            p.landing[p.nss_total + i] = p.memory + stage_bytes + size_t(i) * BEL_NEMO_EXPERT_BYTES;
        }
        p.reuse->loans.clear();
        p.exchange.fill(-1);
        p.exchanges = 0;
    }
    out.gguf_fd = p.fd;
    out.nss_fd  = p.use_nss ? p.nss_fd : -1;
    out.gpu_bank0 = g.banks[0]->data;
    out.gpu_bank0_bytes = ggml_nbytes(g.banks[0]);
    out.gpu_bank1 = g.banks[1]->data;
    out.gpu_bank1_bytes = ggml_nbytes(g.banks[1]);
    out.host_arena = p.memory;
    out.host_arena_bytes = p.bytes;
    out.host_slot0 = p.keys.empty() ? nullptr : reinterpret_cast<uint8_t *>(p.host(0, 0));
    out.host_slots = int32_t(p.keys.size());
    return true;
#else
    (void) out;
    return false;
#endif
}

void llama_moe_cache::nemo_pager_invalidate_gpu(nemo_restore_stats * stats) {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (!pimpl->pager || pimpl->groups.empty()) return;
    const int64_t t0 = ggml_time_us();
    auto & g = pimpl->groups.front();
    auto & p = *pimpl->pager;
    g.lru.resize_dynamic(g.lru.n_slots);
    if (p.reuse) {
        p.reuse->loans.clear();
        p.exchange.fill(-1);
        p.exchanges = 0;
    }
    // Reset host victim directory when prefill borrowed pager->memory (RING_SLOTS / h_streams_buf).
    std::fill(p.directory.begin(), p.directory.end(), -1);
    std::fill(p.keys.begin(), p.keys.end(), -1);
    p.free_slots.clear();
    p.free_slots.reserve(p.keys.size());
    for (int i = int(p.keys.size()) - 1; i >= 0; --i) {
        p.free_slots.push_back(i);
    }
    std::fill(p.second_chance.begin(), p.second_chance.end(), 0);
    std::fill(p.shadow.begin(), p.shadow.end(), 0);
    p.shadow_count = 0;
    p.shadow_hand = 0;
    p.hand = 0;
    p.notify_epoch();
    if (stats) {
        stats->gpu_slots = g.lru.n_slots;
        stats->host_slots = int32_t(p.keys.size());
        stats->free_host_slots = int32_t(p.free_slots.size());
        stats->gpu_bytes = ggml_nbytes(g.banks[0]) + ggml_nbytes(g.banks[1]);
        stats->host_bytes = p.bytes;
        stats->transition_ms = (ggml_time_us() - t0) * 1e-3;
    }
#else
    (void) stats;
#endif
}

void llama_moe_cache::nemo_pager_restore_seeded(const void * seed_entries_vec, nemo_restore_stats * stats) {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (!pimpl->pager || pimpl->groups.empty()) return;
    const auto * seeded_ptr = static_cast<const std::vector<nemo_prefill_seed_entry> *>(seed_entries_vec);
    if (!seeded_ptr || seeded_ptr->empty()) {
        nemo_pager_invalidate_gpu(stats);
        return;
    }
    const int64_t t0 = ggml_time_us();
    auto & g = pimpl->groups.front();
    auto & p = *pimpl->pager;
    const auto & seeded = *seeded_ptr;

    g.lru.resize_dynamic(g.lru.n_slots);
    if (p.reuse) {
        p.reuse->loans.clear();
        p.exchange.fill(-1);
        p.exchanges = 0;
    }
    std::fill(p.directory.begin(), p.directory.end(), -1);
    std::fill(p.keys.begin(), p.keys.end(), -1);
    std::fill(p.second_chance.begin(), p.second_chance.end(), 0);
    std::fill(p.shadow.begin(), p.shadow.end(), 0);
    p.shadow_count = 0;
    p.shadow_hand = 0;
    p.hand = 0;

    // Pick GPU-promoted subset (opt-in via BEL_NEMO_PF_SEED_GPU=1; default 0 lets generation fill GPU cleanly while host stays warm!).
    const char * sg_env = std::getenv("BEL_NEMO_PF_SEED_GPU");
    const bool want_gpu_seed = (sg_env && std::atoi(sg_env) != 0);
    const int32_t gpu_cap = want_gpu_seed ? (g.lru.n_slots - g.lru.fixed) : 0;
    const int32_t n_host = int32_t(p.keys.size());
    std::vector<uint8_t> promoted(seeded.size(), 0);
    std::vector<int32_t> layer_gpu_cnt(g.lru.slot_map.size(), 0);
    int32_t gpu_used = 0;

    // Step 1: Register experts already copied D2D into borrowed GPU bank tail slots (zero PCIe copy).
    std::vector<uint8_t> gpu_slot_used(size_t(g.lru.n_slots), 0);
    for (size_t i = 0; i < seeded.size(); ++i) {
        const auto & se = seeded[i];
        if (se.gpu_slot < g.lru.fixed || se.gpu_slot >= g.lru.n_slots) continue;
        if (se.il < 0 || size_t(se.il) >= g.lru.slot_map.size() || !g.lru.slot_map[se.il]) continue;
        if (se.expert < 0 || se.expert >= g.lru.n_expert || gpu_slot_used[size_t(se.gpu_slot)]) continue;
        const int32_t key = g.lru.make_key(se.il, se.expert);
        if (g.lru.slot_map[se.il][se.expert] < g.lru.n_slots) continue;
        const int32_t gs = se.gpu_slot;
        g.lru.slot_map[se.il][se.expert] = gs;
        g.lru.key_of[gs] = key;
        g.lru.crf[key] = std::max(1.0f, std::min(64.0f, se.score));
        g.lru.last_use[key] = g.lru.clock[se.il];
        g.lru.move(gs, g.lru.class_of(key));
        g.lru.n_filled++;
        gpu_slot_used[size_t(gs)] = 1;
        promoted[i] = 1;
        layer_gpu_cnt[se.il]++;
        gpu_used++;
    }
    int32_t next_free_gpu = g.lru.fixed;
    auto alloc_free_gpu = [&]() -> int32_t {
        while (next_free_gpu < g.lru.n_slots && gpu_slot_used[size_t(next_free_gpu)]) next_free_gpu++;
        return next_free_gpu < g.lru.n_slots ? next_free_gpu++ : -1;
    };

    std::vector<int32_t> order(seeded.size());
    for (size_t i = 0; i < seeded.size(); ++i) order[i] = int32_t(i);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        if (seeded[a].score != seeded[b].score) return seeded[a].score > seeded[b].score;
        return seeded[a].il < seeded[b].il;
    });

    const int32_t per_layer_gpu = gpu_cap / std::max<int32_t>(1, int32_t(g.layers.size()));

    auto promote_one = [&](size_t idx) {
        const auto & se = seeded[idx];
        if (se.gpu_slot >= 0) return;
        if (se.il < 0 || size_t(se.il) >= g.lru.slot_map.size() || !g.lru.slot_map[se.il]) return;
        if (se.expert < 0 || se.expert >= g.lru.n_expert || se.host_slot < 0 || se.host_slot >= n_host) return;
        const int32_t key = g.lru.make_key(se.il, se.expert);
        if (g.lru.slot_map[se.il][se.expert] < g.lru.n_slots) return;
        const int32_t gs = alloc_free_gpu();
        if (gs < 0) return;
        g.lru.slot_map[se.il][se.expert] = gs;
        g.lru.key_of[gs] = key;
        g.lru.crf[key] = std::max(1.0f, std::min(64.0f, se.score));
        g.lru.last_use[key] = g.lru.clock[se.il];
        g.lru.move(gs, g.lru.class_of(key));
        g.lru.n_filled++;
        llama_nemo_pager::check(cudaMemcpyAsync(p.banks[0] + size_t(gs) * p.projection, p.host(se.host_slot, 0), p.projection, cudaMemcpyHostToDevice, p.stream));
        llama_nemo_pager::check(cudaMemcpyAsync(p.banks[1] + size_t(gs) * p.projection, p.host(se.host_slot, 1), p.projection, cudaMemcpyHostToDevice, p.stream));
        gpu_slot_used[size_t(gs)] = 1;
        promoted[idx] = 1;
        layer_gpu_cnt[se.il]++;
        gpu_used++;
    };

    int32_t dma_promoted_cap = gpu_cap;
    for (int32_t idx : order) {
        if (gpu_used >= dma_promoted_cap) break;
        const auto & se = seeded[idx];
        if (!promoted[size_t(idx)] && se.il >= 0 && size_t(se.il) < layer_gpu_cnt.size() && layer_gpu_cnt[se.il] < per_layer_gpu) {
            promote_one(size_t(idx));
        }
    }
    for (int32_t idx : order) {
        if (gpu_used >= dma_promoted_cap) break;
        if (!promoted[size_t(idx)]) promote_one(size_t(idx));
    }

    // Disjoint host population: promoted experts free their host slots for new decode misses.
    const char * sr_env = std::getenv("BEL_NEMO_PF_SEED_REUSE");
    const bool seed_reuse = p.reuse && sr_env && std::atoi(sr_env) != 0;
    float max_seed_score = 1.0f;
    if (seed_reuse) {
        for (const auto & se : seeded) {
            if (se.score > max_seed_score) max_seed_score = se.score;
        }
        for (int32_t il : g.layers) {
            p.reuse->seed_epoch(il, g.lru.clock[il]);
        }
    }
    if (seed_reuse) {
        for (size_t i = 0; i < seeded.size(); ++i) {
            if (!promoted[i]) continue;
            const auto & se = seeded[i];
            const int32_t key = g.lru.make_key(se.il, se.expert);
            const float rel = std::max(0.0f, se.score) / max_seed_score;
            p.reuse->seed_key(key, g.lru.clock[se.il], 1.0f + 3.0f * rel);
        }
    }
    std::vector<uint8_t> slot_used(size_t(n_host), 0);
    int32_t host_seeded = 0;
    for (size_t i = 0; i < seeded.size(); ++i) {
        if (promoted[i]) continue;
        const auto & se = seeded[i];
        if (se.il < 0 || size_t(se.il) >= g.lru.slot_map.size() || !g.lru.slot_map[se.il]) continue;
        if (se.expert < 0 || se.expert >= g.lru.n_expert || se.host_slot < 0 || se.host_slot >= n_host) continue;
        const int32_t key = g.lru.make_key(se.il, se.expert);
        if (p.directory[key] >= 0 || slot_used[size_t(se.host_slot)]) continue;
        p.directory[key] = se.host_slot;
        p.keys[size_t(se.host_slot)] = key;
        p.second_chance[size_t(se.host_slot)] = 1;
        if (seed_reuse) {
            const float rel = std::max(0.0f, se.score) / max_seed_score;
            p.reuse->seed_key(key, g.lru.clock[se.il], 1.0f + 3.0f * rel);
        }
        slot_used[size_t(se.host_slot)] = 1;
        host_seeded++;
    }
    p.free_slots.clear();
    p.free_slots.reserve(size_t(n_host));
    for (int32_t i = n_host - 1; i >= 0; --i) {
        if (!slot_used[size_t(i)]) p.free_slots.push_back(i);
    }

    if (gpu_used > 0) {
        llama_nemo_pager::check(cudaStreamSynchronize(p.stream));
    }
    p.notify_epoch();

    if (stats) {
        stats->gpu_slots = g.lru.n_slots;
        stats->host_slots = n_host;
        stats->gpu_seeded = gpu_used;
        stats->host_seeded = host_seeded;
        stats->free_host_slots = int32_t(p.free_slots.size());
        stats->gpu_bytes = ggml_nbytes(g.banks[0]) + ggml_nbytes(g.banks[1]);
        stats->host_bytes = p.bytes;
        stats->transition_ms = (ggml_time_us() - t0) * 1e-3;
    }
#else
    (void) seed_entries_vec;
    (void) stats;
#endif
}

llama_moe_cache::mixed_sample llama_moe_cache::mixed_stats() const {
    mixed_sample s;
#if defined(__linux__) && defined(GGML_USE_CUDA)
    for (const auto & g : pimpl->groups) {
        if (!g.mixed_pager) continue;
        const auto & p = *g.mixed_pager;
        s.gpu_capacity += g.n_slots * p.host_stride;
        s.host_capacity += p.keys.size() * p.host_stride;
        s.gpu += g.lru.n_filled * p.host_stride;
        s.host += (p.keys.size() - p.free_slots.size()) * p.host_stride;
        for (int key : p.keys) {
            if (key >= 0 && size_t(key) < p.directory.size() && p.directory[key] >= 0 &&
                g.lru.slot_map[key / 512][key % 512] < g.n_slots) s.duplicate += p.host_stride;
        }
        s.expert_read += p.completed_bytes;
        s.h2d += (p.tot_host_hits + p.tot_ssd_fills) * p.host_stride;
        s.d2h += p.tot_saves * p.host_stride;
    }
    s.unions = pimpl->iq2_union_calls;
    s.unique = pimpl->iq2_sum_union;
    s.overflow = pimpl->iq2_chunk_overflow_calls;
    s.wait_us = pimpl->nemo_sum_wait_ns / 1000;
#endif
    return s;
}

void llama_moe_cache::nemo_storage(bool start, bool write) {
    pimpl->storage(start, write);
}

void llama_moe_cache::nemo_pager_set_kv_io_busy(bool busy) {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (!pimpl->pager || !pimpl->pager->sched) return;
    pimpl->pager->sched->kv_io_busy.store(busy, std::memory_order_release);
#else
    (void) busy;
#endif
}

bool llama_moe_cache::nemo_lookup_before_latent() const {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    const auto & p = pimpl->pager;
    return p && p->n29 && p->sched && p->sched->mode == fluxaeros_io_sched::MODE_DOORBELL_V3 && !pimpl->oracle_enabled;
#else
    return false;
#endif
}

void llama_moe_cache::nemo_pager_kv_event(int32_t il, int kv_event) {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (!pimpl->pager || !pimpl->pager->sched) return;
    pimpl->pager->sched->notify_kv_event(il, kv_event);
    if (pimpl->pager->sched->mode == fluxaeros_io_sched::MODE_DOORBELL_V3) {
        pimpl->pager->poll_demand();
    }
#else
    (void) il;
    (void) kv_event;
#endif
}

void llama_moe_cache::nemo_pager_register_mqa_ssd_layer(int32_t il, bool enabled) {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (!pimpl->pager || !pimpl->pager->sched) return;
    pimpl->pager->sched->register_mqa_ssd_layer(il, enabled);
#else
    (void) il;
    (void) enabled;
#endif
}

void llama_moe_cache::nemo_pager_log_io_stats(const char * tag) const {
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (!pimpl->pager) return;
    const auto & p = *pimpl->pager;
    fprintf(stderr, "fluxaeros-expert[%s]: ssd_read=%.2f MB completed=%llu host_hits=%zu saves=%zu tot_host=%llu tot_saves=%llu tot_ssd=%llu pf_sub=%llu pf_hit=%llu pf_ot=%llu pf_waste=%llu\n",
        tag ? tag : "summary",
        p.completed_bytes / 1e6,
        (unsigned long long) p.completed_reads,
        p.host_hits, p.saves,
        (unsigned long long) p.tot_host_hits,
        (unsigned long long) p.tot_saves,
        (unsigned long long) p.tot_ssd_fills,
        (unsigned long long) p.pf_submitted,
        (unsigned long long) p.pf_hits,
        (unsigned long long) p.pf_ontime,
        (unsigned long long) p.pf_wasted);
    for (int nt = 1; nt <= 17; ++nt) {
        const auto & b = p.mt_union[nt];
        if (!b.calls) continue;
        fprintf(stderr, "fluxaeros-union[nt=%s]: calls=%llu sel=%.1f uniq=%.1f gpu=%.1f host=%.1f ssd=%.1f ssd_mb=%.2f\n",
            nt == 17 ? "gt16" : std::to_string(nt).c_str(), (unsigned long long) b.calls,
            double(b.total_sel) / b.calls,
            double(b.uniq_sel) / b.calls,
            double(b.gpu_hit) / b.calls,
            double(b.host_fill) / b.calls,
            double(b.ssd_fill) / b.calls,
            b.read_bytes / 1e6);
    }
    if (pimpl->nemo_lt_rounds > 0) {
        fprintf(stderr, "fluxaeros-lazy-tail[%s]: rounds=%llu avg_orig=%.2f avg_kept=%.2f budget=%d host_budget=%d min_prefix=%d\n",
            tag ? tag : "summary",
            (unsigned long long) pimpl->nemo_lt_rounds,
            double(pimpl->nemo_lt_orig) / pimpl->nemo_lt_rounds,
            double(pimpl->nemo_lt_kept) / pimpl->nemo_lt_rounds,
            pimpl->nemo_lt_budget, pimpl->nemo_lt_host_budget, pimpl->nemo_lt_min_prefix);
    }
    if (p.sched) p.sched->log_summary(tag);
    fflush(stderr);
#else
    (void) tag;
#endif
}

namespace {

static constexpr uint32_t BEL_EXP1_MAGIC   = 0x31505845u; // "EXP1"
static constexpr uint32_t BEL_EXP1_VERSION = 1;

struct exp1_header {
    uint32_t magic;
    uint32_t version;
    char     model_fp[64];
    int32_t  n_layer;
    int32_t  n_expert;
    int32_t  gpu_slots;
    int32_t  host_slots;
    int32_t  n_gpu_entries;
    int32_t  n_host_entries;
    uint32_t has_reuse;
    uint32_t n_reuse_keys;
    uint32_t n_reuse_layers;
    uint32_t has_slow;
    uint32_t has_nm;
    uint32_t reserved;
};

struct exp1_gpu_entry {
    int32_t slot;
    int32_t il;
    int32_t expert;
    float   crf;
    int64_t last_use;
    int64_t seed_until;
    int32_t pf_count;
    uint8_t list_of;
    uint8_t pad[3];
};

struct exp1_host_entry {
    int32_t slot;
    int32_t il;
    int32_t expert;
    uint8_t second_chance;
    uint8_t pad[3];
};

struct exp1_reuse_state {
    int64_t last;
    float   recent;
    int32_t feature;
    int32_t pad;
};

struct exp1_reuse_epoch {
    int64_t prompt_end;
    int64_t decode_end;
    int64_t bridge_first;
    int64_t bridge_last;
};

static void append_raw(std::vector<uint8_t> & dst, const void * src, size_t n) {
    if (n == 0) return;
    const uint8_t * p = static_cast<const uint8_t *>(src);
    dst.insert(dst.end(), p, p + n);
}

static bool read_raw(const uint8_t * base, size_t total, size_t & off, void * dst, size_t n) {
    if (n > total - off) return false;
    if (n > 0) std::memcpy(dst, base + off, n);
    off += n;
    return true;
}

#if defined(__linux__) && defined(GGML_USE_CUDA)
static bool pager_pread_exact(int fd, void * buf, size_t len, uint64_t off) {
    uint8_t * p = static_cast<uint8_t *>(buf);
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, p + done, len - done, off_t(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += size_t(r);
    }
    return true;
}
#endif

} // namespace

bool llama_moe_cache::nemo_pager_export_manifest(
        const std::string & model_fingerprint,
        std::vector<uint8_t> & out_bytes,
        std::string & out_err) const {
    out_bytes.clear();
#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (!pimpl->pager || pimpl->groups.empty()) {
        out_err = "nemo pager is not active";
        return false;
    }
    const auto & g = pimpl->groups.front();
    const auto & p = *pimpl->pager;
    const int32_t n_layer = int32_t(g.lru.clock.size());
    const int32_t n_expert = g.lru.n_expert;

    std::vector<exp1_gpu_entry> g_entries;
    g_entries.reserve(size_t(g.lru.n_slots));
    for (int32_t s = g.lru.fixed; s < g.lru.n_slots; ++s) {
        const int32_t key = g.lru.key_of[size_t(s)];
        if (key < 0) continue;
        const int32_t il = g.lru.key_layer(key);
        const int32_t ex = g.lru.key_expert(key);
        if (il < 0 || il >= n_layer || ex < 0 || ex >= n_expert) continue;
        exp1_gpu_entry e{};
        e.slot       = s;
        e.il         = il;
        e.expert     = ex;
        e.crf        = g.lru.crf[size_t(key)];
        e.last_use   = g.lru.last_use[size_t(key)];
        e.seed_until = g.lru.seed_until[size_t(key)];
        e.pf_count   = g.lru.pf_count[size_t(key)];
        e.list_of    = uint8_t(g.lru.list_of[size_t(s)]);
        g_entries.push_back(e);
    }

    std::vector<exp1_host_entry> h_entries;
    h_entries.reserve(p.keys.size());
    for (size_t s = 0; s < p.keys.size(); ++s) {
        const int32_t key = p.keys[s];
        if (key < 0) continue;
        const int32_t il = g.lru.key_layer(key);
        const int32_t ex = g.lru.key_expert(key);
        if (il < 0 || il >= n_layer || ex < 0 || ex >= n_expert) continue;
        exp1_host_entry e{};
        e.slot          = int32_t(s);
        e.il            = il;
        e.expert        = ex;
        e.second_chance = p.second_chance[s];
        h_entries.push_back(e);
    }

    exp1_header hdr{};
    hdr.magic          = BEL_EXP1_MAGIC;
    hdr.version        = BEL_EXP1_VERSION;
    std::memcpy(hdr.model_fp, model_fingerprint.data(), std::min<size_t>(64, model_fingerprint.size()));
    hdr.n_layer        = n_layer;
    hdr.n_expert       = n_expert;
    hdr.gpu_slots      = g.lru.n_slots;
    hdr.host_slots     = int32_t(p.keys.size());
    hdr.n_gpu_entries  = int32_t(g_entries.size());
    hdr.n_host_entries = int32_t(h_entries.size());
    if (p.reuse) {
        hdr.has_reuse      = 1;
        hdr.n_reuse_keys   = uint32_t(p.reuse->state.size());
        hdr.n_reuse_layers = uint32_t(p.reuse->epochs.size());
        hdr.has_slow       = !p.reuse->slow_ema.empty() ? 1u : 0u;
        hdr.has_nm         = !p.reuse->nm_ema.empty() ? 1u : 0u;
    }

    append_raw(out_bytes, &hdr, sizeof(hdr));
    append_raw(out_bytes, g.lru.clock.data(), size_t(n_layer) * sizeof(int64_t));
    append_raw(out_bytes, g_entries.data(), g_entries.size() * sizeof(exp1_gpu_entry));
    append_raw(out_bytes, h_entries.data(), h_entries.size() * sizeof(exp1_host_entry));
    if (p.reuse) {
        for (const auto & rs : p.reuse->state) {
            exp1_reuse_state o{ rs.last, rs.recent, rs.feature, 0 };
            append_raw(out_bytes, &o, sizeof(o));
        }
        for (const auto & ep : p.reuse->epochs) {
            exp1_reuse_epoch o{ ep.prompt_end, ep.decode_end, ep.bridge_first, ep.bridge_last };
            append_raw(out_bytes, &o, sizeof(o));
        }
        if (hdr.has_slow) {
            append_raw(out_bytes, p.reuse->slow_ema.data(), p.reuse->slow_ema.size() * sizeof(float));
            append_raw(out_bytes, p.reuse->slow_last.data(), p.reuse->slow_last.size() * sizeof(int64_t));
        }
        if (hdr.has_nm) {
            append_raw(out_bytes, p.reuse->nm_ema.data(), p.reuse->nm_ema.size() * sizeof(float));
            append_raw(out_bytes, p.reuse->nm_last.data(), p.reuse->nm_last.size() * sizeof(int64_t));
        }
    }
    return true;
#else
    (void) model_fingerprint;
    out_err = "nemo pager export requires Linux CUDA build";
    return false;
#endif
}

bool llama_moe_cache::nemo_pager_import_manifest(
        const std::string & model_fingerprint,
        const uint8_t * data,
        size_t size,
        int mode,
        bool restore_reuse_policy,
        uint64_t * out_ssd_read_bytes,
        uint64_t * out_h2d_bytes,
        int32_t * out_gpu_loaded,
        int32_t * out_host_loaded,
        int32_t * out_gpu_slots,
        int32_t * out_host_slots,
        double * out_restore_ms,
        std::string & out_err) {
    if (out_ssd_read_bytes) *out_ssd_read_bytes = 0;
    if (out_h2d_bytes)      *out_h2d_bytes      = 0;
    if (out_gpu_loaded)     *out_gpu_loaded     = 0;
    if (out_host_loaded)    *out_host_loaded    = 0;
    if (out_gpu_slots)      *out_gpu_slots      = 0;
    if (out_host_slots)     *out_host_slots     = 0;
    if (out_restore_ms)     *out_restore_ms     = 0.0;

#if defined(__linux__) && defined(GGML_USE_CUDA)
    if (!pimpl->pager || pimpl->groups.empty()) {
        out_err = "nemo pager is not active";
        return false;
    }
    const int64_t t0 = ggml_time_us();
    auto & g = pimpl->groups.front();
    auto & p = *pimpl->pager;
    if (out_gpu_slots)  *out_gpu_slots  = g.lru.n_slots;
    if (out_host_slots) *out_host_slots = int32_t(p.keys.size());

    // Mode 3 = PRESERVE: keep live expert cache untouched.
    if (mode == 3) {
        if (out_restore_ms) *out_restore_ms = (ggml_time_us() - t0) * 1e-3;
        return true;
    }

    auto reset_reuse = [&]() {
        if (!p.reuse) return;
        for (auto & rs : p.reuse->state) {
            rs.last = -10000;
            rs.recent = 0.0f;
            rs.feature = 0;
        }
        for (auto & ep : p.reuse->epochs) {
            ep.prompt_end = -1;
            ep.decode_end = -1;
            ep.bridge_first = 0;
            ep.bridge_last = -1;
        }
        std::fill(p.reuse->slow_ema.begin(), p.reuse->slow_ema.end(), 0.0f);
        std::fill(p.reuse->slow_last.begin(), p.reuse->slow_last.end(), -10000);
        std::fill(p.reuse->nm_ema.begin(), p.reuse->nm_ema.end(), 0.0f);
        std::fill(p.reuse->nm_last.begin(), p.reuse->nm_last.end(), -10000);
        if (p.reuse->sentinel) {
            p.reuse->sentinel->reset();
        }
        if (p.reuse->horizon) {
            p.reuse->horizon->prompt();
        }
    };

    // Always clear GPU and host directories first for deterministic residency initialization.
    p.retire_pending();
    if (p.n29) {
        p.n29->reset();
    }
    nemo_pager_invalidate_gpu(nullptr);
    reset_reuse();
    auto & lru = g.lru;
    lru.victim_hand = 0;
    lru.recyclable.clear();
    std::fill(lru.clock.begin(), lru.clock.end(), 0);
    std::fill(lru.crf.begin(), lru.crf.end(), 0.0f);
    std::fill(lru.last_use.begin(), lru.last_use.end(), -1);
    std::fill(lru.seed_until.begin(), lru.seed_until.end(), -1);
    std::fill(lru.pf_count.begin(), lru.pf_count.end(), 0);

    // Mode 0 = EMPTY: context-only restore with empty expert residency.
    if (mode == 0) {
        if (out_restore_ms) *out_restore_ms = (ggml_time_us() - t0) * 1e-3;
        return true;
    }

    // Modes 1 (SEED) and 2 (SAVED): validate and load listed expert identities from NSS/GGUF.
    if (!data || size < sizeof(exp1_header)) {
        out_err = "expert manifest truncated or missing";
        return false;
    }
    size_t off = 0;
    exp1_header hdr{};
    if (!read_raw(data, size, off, &hdr, sizeof(hdr))) {
        out_err = "expert manifest header read failed";
        return false;
    }
    if (hdr.magic != BEL_EXP1_MAGIC || hdr.version != BEL_EXP1_VERSION) {
        out_err = "expert manifest magic or version mismatch";
        return false;
    }
    char expected_fp[64]{};
    std::memcpy(expected_fp, model_fingerprint.data(), std::min<size_t>(64, model_fingerprint.size()));
    if (std::memcmp(hdr.model_fp, expected_fp, 64) != 0) {
        out_err = "expert manifest model fingerprint mismatch";
        return false;
    }
    const int32_t n_layer  = int32_t(g.lru.clock.size());
    const int32_t n_expert = g.lru.n_expert;
    if (hdr.n_layer != n_layer || hdr.n_expert != n_expert || hdr.n_gpu_entries < 0 || hdr.n_host_entries < 0) {
        out_err = "expert manifest geometry mismatch";
        return false;
    }

    std::vector<int64_t> saved_clock(size_t(n_layer), 0);
    std::vector<exp1_gpu_entry> g_entries(size_t(hdr.n_gpu_entries));
    std::vector<exp1_host_entry> h_entries(size_t(hdr.n_host_entries));
    if (!read_raw(data, size, off, saved_clock.data(), saved_clock.size() * sizeof(int64_t)) ||
        !read_raw(data, size, off, g_entries.data(), g_entries.size() * sizeof(exp1_gpu_entry)) ||
        !read_raw(data, size, off, h_entries.data(), h_entries.size() * sizeof(exp1_host_entry))) {
        out_err = "expert manifest entries truncated";
        return false;
    }

    auto read_expert_pair = [&](int il, int expert, char * dst0, char * dst1, uint64_t & charged_ssd) -> bool {
        if (p.packed_nss) {
            if (!pager_pread_exact(p.nss_fd, dst0, p.nss_stride, p.nss_offset(il, expert))) return false;
            charged_ssd += p.nss_stride;
            return true;
        }
        if (p.use_nss) {
            const size_t foff = p.nss_offset(il, expert);
            if (!pager_pread_exact(p.nss_fd, dst0, p.projection, foff) ||
                !pager_pread_exact(p.nss_fd, dst1, p.projection, foff + p.projection)) {
                return false;
            }
            charged_ssd += p.projection * 2;
            return true;
        }
        const int key = g.lru.make_key(il, expert);
        const size_t off0 = p.offsets[size_t(key)][0];
        const size_t off1 = p.offsets[size_t(key)][1];
        const size_t a0 = off0 & ~(size_t(4095));
        const size_t a1 = off1 & ~(size_t(4095));
        const size_t pad0 = off0 - a0;
        const size_t pad1 = off1 - a1;
        const size_t r0 = (pad0 + p.projection + 4095) & ~(size_t(4095));
        const size_t r1 = (pad1 + p.projection + 4095) & ~(size_t(4095));
        char * stg = p.nss_stage(0);
        if (!pager_pread_exact(p.fd, stg, r0, a0)) return false;
        std::memcpy(dst0, stg + pad0, p.projection);
        if (!pager_pread_exact(p.fd, stg, r1, a1)) return false;
        std::memcpy(dst1, stg + pad1, p.projection);
        charged_ssd += r0 + r1;
        return true;
    };

    uint64_t ssd_bytes = 0;
    uint64_t h2d_bytes = 0;
    int32_t gpu_loaded = 0;
    int32_t host_loaded = 0;

    std::vector<uint8_t> gpu_used(size_t(g.lru.n_slots), 0);
    std::vector<uint8_t> host_used(p.keys.size(), 0);
    int32_t next_gs = g.lru.fixed;
    int32_t next_hs = 0;
    char * stage_buf = p.nss_stage(0);
    void * stage_aligned = nullptr;
    if (!stage_buf) {
        if (posix_memalign(&stage_aligned, 4096, BEL_NEMO_EXPERT_BYTES) != 0 || !stage_aligned) {
            out_err = "expert manifest staging alloc failed";
            return false;
        }
        stage_buf = static_cast<char *>(stage_aligned);
    }

    auto free_align = [&]() {
        if (stage_aligned) { free(stage_aligned); stage_aligned = nullptr; }
    };

    for (const auto & e : g_entries) {
        if (e.il < 0 || e.il >= n_layer || e.expert < 0 || e.expert >= n_expert) continue;
        if (!g.lru.slot_map[size_t(e.il)]) continue;
        const int32_t key = g.lru.make_key(e.il, e.expert);
        if (g.lru.slot_map[size_t(e.il)][e.expert] < g.lru.n_slots) continue;
        int32_t gs = (e.slot >= g.lru.fixed && e.slot < g.lru.n_slots && !gpu_used[size_t(e.slot)]) ? e.slot : -1;
        if (gs < 0) {
            while (next_gs < g.lru.n_slots && gpu_used[size_t(next_gs)]) next_gs++;
            if (next_gs >= g.lru.n_slots) continue;
            gs = next_gs++;
        }
        if (!read_expert_pair(e.il, e.expert, stage_buf, stage_buf + p.projection, ssd_bytes)) {
            free_align();
            nemo_pager_invalidate_gpu(nullptr);
            out_err = "failed reading GPU expert pair from backing store";
            return false;
        }
        if (p.packed_nss) {
            p.n29->load(gs, -1, stage_buf, false);
            p.n29->check(cudaStreamSynchronize(p.stream));
            h2d_bytes += ggml_cuda_n29::pair;
        } else {
            llama_nemo_pager::check(cudaMemcpy(p.banks[0] + size_t(gs) * p.projection, stage_buf, p.projection, cudaMemcpyHostToDevice));
            llama_nemo_pager::check(cudaMemcpy(p.banks[1] + size_t(gs) * p.projection, stage_buf + p.projection, p.projection, cudaMemcpyHostToDevice));
            h2d_bytes += p.projection * 2;
        }
        g.lru.slot_map[size_t(e.il)][e.expert] = gs;
        g.lru.key_of[size_t(gs)] = key;
        if (restore_reuse_policy) {
            lru.crf[size_t(key)] = e.crf;
            lru.last_use[size_t(key)] = e.last_use;
            lru.seed_until[size_t(key)] = e.seed_until;
            lru.pf_count[size_t(key)] = e.pf_count;
            lru.move(gs, e.list_of < 8 ? int(e.list_of) : lru.class_of(key));
        } else {
            lru.move(gs, 0);
        }
        g.lru.n_filled++;
        gpu_used[size_t(gs)] = 1;
        gpu_loaded++;
    }

    for (const auto & e : h_entries) {
        if (e.il < 0 || e.il >= n_layer || e.expert < 0 || e.expert >= n_expert) continue;
        if (!g.lru.slot_map[size_t(e.il)]) continue;
        const int32_t key = g.lru.make_key(e.il, e.expert);
        if (g.lru.slot_map[size_t(e.il)][e.expert] < g.lru.n_slots || p.directory[size_t(key)] >= 0) continue;
        int32_t hs = (e.slot >= 0 && size_t(e.slot) < p.keys.size() && !host_used[size_t(e.slot)]) ? e.slot : -1;
        if (hs < 0) {
            while (size_t(next_hs) < p.keys.size() && host_used[size_t(next_hs)]) next_hs++;
            if (size_t(next_hs) >= p.keys.size()) continue;
            hs = next_hs++;
        }
        // N29 slots are smaller than the raw pair. Pack from the mapped NSS landing buffer.
        char * dst = p.n29 && !p.packed_nss ? stage_buf : p.host(hs, 0);
        if (!read_expert_pair(e.il, e.expert, dst, dst + p.projection, ssd_bytes)) {
            free_align();
            nemo_pager_invalidate_gpu(nullptr);
            out_err = "failed reading host expert pair from backing store";
            return false;
        }
        if (p.n29 && !p.packed_nss) {
            auto & codec = *p.n29;
            char * mapped = static_cast<char *>(p.d_memory) + (stage_buf - p.memory);
            codec.api->pack(mapped, mapped + p.projection, codec.tmp, p.stream);
            codec.check(cudaMemcpyAsync(p.host(hs, 0), codec.tmp, ggml_cuda_n29::pair, cudaMemcpyDeviceToHost, p.stream));
            codec.check(cudaStreamSynchronize(p.stream));
            h2d_bytes += p.projection * 2;
        }
        p.directory[size_t(key)] = hs;
        p.keys[size_t(hs)] = key;
        p.second_chance[size_t(hs)] = restore_reuse_policy && e.second_chance;
        host_used[size_t(hs)] = 1;
        host_loaded++;
    }

    free_align();

    p.free_slots.clear();
    p.free_slots.reserve(p.keys.size());
    for (int32_t s = int32_t(p.keys.size()) - 1; s >= 0; --s) {
        if (!host_used[size_t(s)]) p.free_slots.push_back(s);
    }

    if (restore_reuse_policy) {
        lru.clock = saved_clock;
    }
    if (restore_reuse_policy && hdr.has_reuse && p.reuse) {
        if (hdr.n_reuse_keys == p.reuse->state.size()) {
            for (size_t k = 0; k < p.reuse->state.size(); ++k) {
                exp1_reuse_state rs{};
                if (!read_raw(data, size, off, &rs, sizeof(rs))) {
                    out_err = "expert manifest reuse state truncated";
                    return false;
                }
                p.reuse->state[k].last    = rs.last;
                p.reuse->state[k].recent  = rs.recent;
                p.reuse->state[k].feature = rs.feature;
            }
            for (size_t l = 0; l < hdr.n_reuse_layers; ++l) {
                exp1_reuse_epoch ep{};
                if (!read_raw(data, size, off, &ep, sizeof(ep))) {
                    out_err = "expert manifest reuse epochs truncated";
                    return false;
                }
                if (l < p.reuse->epochs.size()) {
                    p.reuse->epochs[l].prompt_end   = ep.prompt_end;
                    p.reuse->epochs[l].decode_end   = ep.decode_end;
                    p.reuse->epochs[l].bridge_first = ep.bridge_first;
                    p.reuse->epochs[l].bridge_last  = ep.bridge_last;
                }
            }
            if (hdr.has_slow && !p.reuse->slow_ema.empty()) {
                if (!read_raw(data, size, off, p.reuse->slow_ema.data(), p.reuse->slow_ema.size() * sizeof(float)) ||
                    !read_raw(data, size, off, p.reuse->slow_last.data(), p.reuse->slow_last.size() * sizeof(int64_t))) {
                    out_err = "expert manifest slow EMA truncated";
                    return false;
                }
            }
            if (hdr.has_nm && !p.reuse->nm_ema.empty()) {
                if (!read_raw(data, size, off, p.reuse->nm_ema.data(), p.reuse->nm_ema.size() * sizeof(float)) ||
                    !read_raw(data, size, off, p.reuse->nm_last.data(), p.reuse->nm_last.size() * sizeof(int64_t))) {
                    out_err = "expert manifest NM EMA truncated";
                    return false;
                }
            }
        }
    }

    p.notify_epoch();

    if (out_ssd_read_bytes) *out_ssd_read_bytes = ssd_bytes;
    if (out_h2d_bytes)      *out_h2d_bytes      = h2d_bytes;
    if (out_gpu_loaded)     *out_gpu_loaded     = gpu_loaded;
    if (out_host_loaded)    *out_host_loaded    = host_loaded;
    if (out_restore_ms)     *out_restore_ms     = (ggml_time_us() - t0) * 1e-3;
    return true;
#else
    (void) model_fingerprint; (void) data; (void) size; (void) mode; (void) restore_reuse_policy;
    out_err = "nemo pager import requires Linux CUDA build";
    return false;
#endif
}
