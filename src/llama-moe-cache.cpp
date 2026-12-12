#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#ifdef GGML_USE_CUDA
#include "moe-pull.h"
#include <cuda_runtime_api.h>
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

#ifdef __has_include
    #if __has_include(<unistd.h>)
        #include <unistd.h>
        #if defined(_POSIX_MAPPED_FILES)
            #include <sys/mman.h>
        #endif
    #endif
#endif

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t fixed = 0; // permanent slots at the start of the bank
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (s >= fixed && !is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                if (slots[e] >= fixed) move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }

    int32_t victim_for_prefetch(int32_t tgt_il, int32_t active_il, const uint8_t * pf_mask) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            int32_t cand_s = -1;
            for (int32_t s = head[c]; s >= 0; s = next[s]) {
                const int32_t key = key_of[s];
                if (key < 0) {
                    return s;
                }
                const int32_t kl = key_layer(key);
                const int32_t ke = key_expert(key);
                // keep active_il selected slots and tgt_il prefetch targets intact while GPU reads them
                if (kl == active_il && seen[ke] == seen_gen) {
                    continue;
                }
                if (kl == tgt_il && pf_mask[ke]) {
                    continue;
                }
                cand_s = s;
                break;
            }
            if (cand_s < 0) {
                continue;
            }
            const int32_t key = key_of[cand_s];
            const int64_t age = clock[key_layer(key)] - last_use[key];
            const double score = std::ldexp((double) age, -c);
            if (score > res_score) {
                res = cand_s;
                res_score = score;
            }
        }
        return res;
    }

    void prefetch(int32_t tgt_il, int32_t active_il, const std::vector<int32_t> & cand, std::vector<fill> & out_fills) {
        out_fills.clear();
        if (cand.empty() || n_slots <= 0) {
            return;
        }
        int32_t * slots = slot_map[tgt_il];
        if (slots == nullptr) {
            return;
        }
        std::vector<uint8_t> pf_mask(n_expert, 0);
        for (int32_t e : cand) {
            if (e >= 0 && e < n_expert) {
                pf_mask[e] = 1;
            }
        }
        for (int32_t e : cand) {
            if (slots[e] < n_slots) {
                continue;
            }
            const int32_t s = victim_for_prefetch(tgt_il, active_il, pf_mask.data());
            if (s < 0) {
                break;
            }
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(tgt_il, e);
            key_of[s] = key;
            slots[e] = s;
            last_use[key] = clock[tgt_il];
            // place at class 0 without incrementing CRF so false positives evict first
            move(s, 0);
            out_fills.push_back({ e, s });
        }
    }
};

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
    using overlap_max_batch_t         = int (*)(ggml_backend_t, ggml_type);
    using copy_stream_record_pf_t     = void (*)(ggml_backend_t);
    using copy_stream_query_pf_t      = bool (*)(ggml_backend_t);

    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        copy_stream_set_t       copy_set          = nullptr;
        copy_stream_record_t    copy_record       = nullptr;
        wait_copy_stream_t      wait_copy         = nullptr;
        overlap_max_batch_t     overlap_max_batch = nullptr;
        copy_stream_record_pf_t pf_record         = nullptr;
        copy_stream_query_pf_t  pf_query          = nullptr;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
#ifdef GGML_USE_CUDA
        ggml_backend_buffer_ptr directory;
#endif
        std::vector<std::vector<int32_t>> canonical_slots;
    };

    struct layer {
        int32_t ig = -1;                      // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;     // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * slot_map_fill = nullptr;// I32 [1, n_expert] fill slots when overlapping hits and transfers
        ggml_tensor * cpu_map  = nullptr;     // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;     // experts set in cpu_map
        bool     has_fills          = false;
        bool     fill_dirty         = true;
        int32_t  overlap_max_tokens = 1;
        uint32_t cpu_acc = 0;                 // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                   // experts selected per token by the graph, set by build_lookup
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
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;
    bool overlap_enabled = true;
    bool fixed_layout = false;
    bool device_pull = false;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part
    std::unordered_map<const ggml_tensor *, int32_t> layer_of_fill;

    std::vector<int32_t> ids;
    ggml_backend_buffer_ptr buf_ids_pin;
    int32_t * ids_pin = nullptr;
    size_t ids_pin_cap = 0;
    ggml_backend_buffer_ptr buf_cur_pin;
    float * cur_pin = nullptr;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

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

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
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
        telemetry_enabled = std::getenv("BEL_EXEC_TELEMETRY_JSONL") != nullptr && *std::getenv("BEL_EXEC_TELEMETRY_JSONL") != '\0';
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
                d.overlap_max_batch = (overlap_max_batch_t)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_cache_overlap_max_batch");
                d.pf_record         = (copy_stream_record_pf_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_copy_stream_record_prefetch");
                d.pf_query          = (copy_stream_query_pf_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_copy_stream_query_prefetch");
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

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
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
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (fixed_layout && g.n_slots < 1256) {
                throw std::runtime_error("expert bank needs 1000 permanent and at least 256 replaceable slots");
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 4 : 2); // slot maps, fill map, and CPU map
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
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                l.slot_map_fill = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map_fill, "moe_cache.slot_map_fill-%d", il);
                layer_of_fill[l.slot_map_fill] = il;
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_fill), alignment_host);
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
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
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
            }
            if (fixed_layout) {
                init_layout(layout);
            }
            init_oracle(model);
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
    }

    // The layout is an expert permutation per layer. It affects placement only.
    void init_layout(const char * path) {
        std::ifstream file(path, std::ios::binary);
        std::array<uint8_t, 40*256> order;
        if (!file.read((char *) order.data(), order.size()) || file.peek() != EOF) {
            throw std::runtime_error("expected 40 x 256 bytes of expert placement data");
        }
        constexpr int32_t hot = 100;
        for (group & g : groups) {
            const device & d = devices[g.id];
            auto * buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(d.backend));
            if (!buft) throw std::runtime_error("expert layout needs pinned memory");
            int32_t fixed = 0;
            for (int32_t il : g.layers) {
                if (il < 0 || il >= 40) throw std::runtime_error("unexpected expert layer");
                auto & l = layers[il];
                l.host_index.assign(256, -1);
                std::array<bool, 256> seen{};
                for (int32_t i = 0; i < 256; ++i) {
                    const int32_t e = order[il*256 + i];
                    if (seen[e]) throw std::runtime_error("duplicate expert in placement");
                    seen[e] = true;
                    if (i < hot) {
                        g.lru.slot_map[il][e] = fixed;
                        g.lru.key_of[fixed++] = g.lru.make_key(il, e);
                    }
                }
                int32_t cold = 0;
                for (int32_t e = 0; e < 256; ++e) {
                    if (g.lru.slot_map[il][e] == g.lru.empty) l.host_index[e] = cold++;
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const auto * w = l.experts[ip];
                    const size_t bytes = w->nb[2];
                    if (!ggml_is_contiguous(w) || w->ne[2] != 256 || bytes > 1024*1024 || !bytes) {
                        throw std::runtime_error("invalid expert tensor for placement");
                    }
                    l.backing.emplace_back(ggml_backend_buft_alloc_buffer(buft, cold*bytes));
                    if (!l.backing.back()) throw std::runtime_error("cannot allocate cold expert backing");
                    buf_host_size += ggml_backend_buffer_get_size(l.backing.back().get());
                    auto * base = (uint8_t *) ggml_backend_buffer_get_base(l.backing.back().get());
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
                        void * host = ggml_backend_buffer_get_base(l.backing[ip].get());
                        void * mapped = nullptr;
                        if (cudaHostGetDevicePointer(&mapped, host, 0) != cudaSuccess) {
                            throw std::runtime_error("expert backing is not mapped");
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
            g.lru.fixed = g.lru.n_filled = fixed;
            g.lru.head[0] = fixed;
            g.lru.prev[fixed] = -1;
            LLAMA_LOG_INFO("%s: layers %d-%d, %d permanent, %d dynamic slots\n",
                    __func__, g.layers.front(), g.layers.back(), fixed, g.n_slots - fixed);
        }
#ifdef _POSIX_MAPPED_FILES
        // Packing copied every expert out of the lazy mapping: permanent experts are
        // on the device and cold experts are in pinned backing, and slot fills read
        // the backing. Release the mapped pages so they do not compete with history
        // growth; the mapping stays valid and any later read refaults from the file.
        const char * reclaim = std::getenv("BEL_EXPERT_LAYOUT_RECLAIM");
        if (!reclaim || std::strcmp(reclaim, "0") != 0) {
            for (auto & d : devices) {
                ggml_backend_synchronize(d.backend);
            }
            const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
            size_t dropped = 0;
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
            LLAMA_LOG_INFO("%s: released %.2f MiB of mapped expert pages\n", __func__, dropped/1048576.0);
        }
#endif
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
                const size_t bytes = upload_fill_vec(pf_fills, tgt_l, g, d, true);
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

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || (!fixed_layout && n_tokens > max_batch) || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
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

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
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
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    size_t upload_fill_vec(const std::vector<moe_cache_lru::fill> & fill_vec, const layer & l, group & g, const device & d, bool use_copy_stream) const {
        auto set_fn = use_copy_stream ? d.copy_set : ggml_backend_tensor_set_async;
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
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
                set_fn(d.backend, bank, source, fill_vec[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        set_fn(d.backend, scale_bank, l.scales[ip][k].data() + fill_vec[i].expert*rows, fill_vec[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }
        return bytes;
    }

    size_t upload_fills(layer & l, group & g, const device & d, bool use_copy_stream) {
        return upload_fill_vec(fills, l, g, d, use_copy_stream);
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        if (const auto it_fill = layer_of_fill.find(src); it_fill != layer_of_fill.end()) {
            layer & l = layers[it_fill->second];
            const device & d = devices[groups[l.ig].id];
            GGML_ASSERT(backend == d.backend);
            if (l.has_fills && d.wait_copy != nullptr) {
                if (telemetry_enabled) {
                    const auto wait_start = std::chrono::steady_clock::now();
                    d.wait_copy(backend);
                    l.telemetry_exposed_wait_us += std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - wait_start).count();
                } else {
                    d.wait_copy(backend);
                }
            }
            ggml_backend_tensor_set_async(backend, dst, l.slot_map_fill->data, 0, ggml_nbytes(l.slot_map_fill));
            return true;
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
        ggml_backend_synchronize(backend);

        if (trace != nullptr) {
            if (ids_ptr != ids.data()) {
                ids.assign(ids_ptr, ids_ptr + n_elem);
            }
            write_trace(il, n_used);
        }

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
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids_ptr, (size_t) n_elem, n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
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

        l.has_fills = overlap && (!fills.empty() || !pf_still_copying.empty());
        // upload missing demand experts; if in-flight prefetches still run on copy_stream, record copy_event for fill wait
        const size_t bytes = upload_fills(l, g, d, overlap && !fills.empty());
        if (overlap && l.has_fills && d.copy_record != nullptr) {
            d.copy_record(backend);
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
        if (overlap) {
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
                if (s < g.n_slots) {
                    hit_ptr[e] = s;
                }
            }
            for (const auto & f : fills) {
                hit_ptr[f.expert]  = -1;
                fill_ptr[f.expert] = f.slot;
            }
            for (int32_t e : pf_still_copying) {
                hit_ptr[e]  = -1;
                fill_ptr[e] = g.lru.slot_map[il][e];
            }
            ggml_backend_tensor_set_async(backend, dst, hit_ptr, 0, ggml_nbytes(l.slot_map));
        } else {
            std::memcpy(l.slot_map->data, g.lru.slot_map[il], ggml_nbytes(l.slot_map));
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
        if (stats_oracle.calls > 0) {
            const double prec = stats_oracle.prefetched > 0 ? 100.0 * stats_oracle.hits / stats_oracle.prefetched : 0.0;
            LLAMA_LOG_INFO("llama_moe_cache: oracle prefetch: calls = %zu, issued = %zu, hits = %zu (prec = %.1f%%), uploaded = %.2f MiB, avg_cpu_us = %.1f\n",
                stats_oracle.calls, stats_oracle.prefetched, stats_oracle.hits, prec, stats_oracle.bytes/1024.0/1024.0,
                stats_oracle.cpu_us / stats_oracle.calls);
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
                // of this instance, and cold experts come from pinned backing
                const int32_t cold_index = fixed_layout ? l.host_index[e.expert] : e.expert;
                if (cold_index < 0) {
                    continue;
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    ggml_tensor * bank    = g.banks[ip];
                    const size_t esz      = w->nb[2];
                    const uint8_t * src   = fixed_layout ?
                        (const uint8_t *) ggml_backend_buffer_get_base(l.backing[ip].get()) + cold_index*esz :
                        (const uint8_t *) w->data + e.expert * esz;
                    set_fn(d.backend, bank, src, e.slot * esz, esz);
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * sbank = g.scale_banks[ip][k]) {
                            const int64_t rows  = g.scale_rows[ip][k];
                            const size_t  ssize = rows * sizeof(float);
                            set_fn(d.backend, sbank, l.scales[ip][k].data() + e.expert * rows, e.slot * ssize, ssize);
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
            g.lru.clock    = sg.clock;
            g.canonical_slots = sg.canonical_slots;
            for (int32_t il : g.layers) {
                g.lru.slot_map[il] = g.canonical_slots[il].data();
                if (layers[il].slot_map != nullptr && layers[il].slot_map->data != nullptr) {
                    std::memcpy(layers[il].slot_map->data, g.canonical_slots[il].data(), ggml_nbytes(layers[il].slot_map));
                }
            }
        }
        for (size_t il = 0; il < layers.size() && il < snap.cpu_acc.size(); ++il) {
            layers[il].cpu_acc = snap.cpu_acc[il];
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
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
        return { il, slots, nullptr, nullptr };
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
    pimpl->layers[il].overlap_max_tokens = max_overlap;
    if (selected_experts->ne[1] <= max_overlap && pimpl->layers[il].slot_map_fill != nullptr) {
        ggml_tensor * fslots = ggml_get_rows(ctx0, pimpl->layers[il].slot_map_fill, ids);
        if (ggml_backend_supports_op(pimpl->backend(il), fslots)) {
            ggml_backend_sched_set_tensor_backend(g.sched, fslots, pimpl->backend(il));
            g.cb(fslots, "ffn_moe_fill_slots", il);
            fill_slots = ggml_reshape_2d(ctx0, fslots, selected_experts->ne[0], selected_experts->ne[1]);
        }
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), fill_slots, cpu_ids };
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
    if (expand_views_first) {
        for (const ggml_tensor * w : pimpl->layers[lookup.il].experts) {
            if (ggml_tensor * cached = pimpl->get_experts(w)) {
                ggml_build_forward_expand(g.gf, cached);
            }
        }
    }

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (extra_overlap != nullptr) {
        // overlap independent GPU work (e.g. shared expert) alongside resident hits before fill transfers settle
        ggml_build_forward_expand(g.gf, experts);
        ggml_build_forward_expand(g.gf, extra_overlap);
    }
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }
    if (lookup.fill_slots != nullptr) {
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.fill_slots, true, user_data));
        g.cb(experts, "ffn_moe_fill_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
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
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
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

llama_moe_cache_snapshot llama_moe_cache::export_snapshot() const {
    return pimpl->export_snapshot();
}

void llama_moe_cache::restore_snapshot(const llama_moe_cache_snapshot & snap) {
    pimpl->restore_snapshot(snap);
}
