#pragma once

// Native CPU MXFP4 execution backend for NemoChonk NB35 experts.
// Operates directly on packed E2M1 codes and E8M0 delta scales without BF16 materialization.
// Supports runtime ISA dispatch across: scalar, SSE4.1 (128-bit), AVX, AVX2+FMA, AVX-VNNI, and AVX-512.
// Preserves exact canonical Q8_1 operand quantization, E8M0 half-scale, tanh(x/16)*16 clamped ReLU^2, and non-finite fallback.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define BEL_NEMO_CPU_X86 1
#else
#define BEL_NEMO_CPU_X86 0
#endif

namespace bel_nemo_cpu {

static constexpr int D_MODEL = 768;
static constexpr int F_DIM   = 4096;
static constexpr int QK      = 32;
static constexpr int NB_UP   = D_MODEL / QK;   // 24
static constexpr int NB_DOWN = F_DIM / QK;     // 128

static constexpr size_t NB35_CODES_BYTES = 98304 * 16;                         // 1,572,864
static constexpr size_t NB35_UP_BYTES    = NB35_CODES_BYTES + 4096 + 4096 * 6; // 1,601,536
static constexpr size_t NB35_DOWN_BYTES  = NB35_CODES_BYTES + 3072 + 384 * 128; // 1,625,088
static constexpr size_t NB35_PAIR_BYTES  = 3227648;                            // 4 KiB padded

static constexpr int8_t  kval_s8[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
// Shifted by +12 so all E2M1 weights are unsigned [0..24] for u8*s8 maddubs/dpbusd.
// sum(w_i * q8_i) = sum((w_i + 12) * q8_i) - 12 * sum(q8_i).
static constexpr uint8_t kval_u8[16] = { 12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0 };

enum class isa_level : int {
    SCALAR      = 0,
    SSE41       = 1,
    AVX         = 2,
    AVX2        = 3,
    AVX_VNNI    = 4,
    AVX512_VNNI = 5,
};

inline const char * isa_name(isa_level lvl) {
    switch (lvl) {
        case isa_level::SCALAR:      return "scalar";
        case isa_level::SSE41:       return "sse4.1";
        case isa_level::AVX:         return "avx";
        case isa_level::AVX2:        return "avx2";
        case isa_level::AVX_VNNI:    return "avx-vnni";
        case isa_level::AVX512_VNNI: return "avx512-vnni";
    }
    return "unknown";
}

inline isa_level detect_isa() {
#if BEL_NEMO_CPU_X86 && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vnni")) {
        return isa_level::AVX512_VNNI;
    }
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("avxvnni")) {
        return isa_level::AVX_VNNI;
    }
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return isa_level::AVX2;
    }
    if (__builtin_cpu_supports("avx")) {
        return isa_level::AVX;
    }
    if (__builtin_cpu_supports("sse4.1") && __builtin_cpu_supports("ssse3")) {
        return isa_level::SSE41;
    }
#endif
    return isa_level::SCALAR;
}

inline float e8m0_to_f32_half(uint8_t e) {
    const uint32_t bits = (e == 0) ? 0x00400000u : (uint32_t(e) << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f * 0.5f;
}

inline uint8_t n35_exp_up(const uint8_t * scale, int row, int b) {
    const uint8_t * bits = scale + 4096 + row * 6 + (b >> 3);
    const int sh = b & 7;
    return uint8_t(scale[row] + ((bits[0] >> sh) & 1) + 2 * ((bits[3] >> sh) & 1));
}

inline uint8_t n35_exp_down(const uint8_t * scale, int row, int b) {
    return uint8_t(scale[(row >> 5) * 128 + b] + ((scale[3072 + (row >> 1) * 128 + b] >> (4 * (row & 1))) & 15));
}

inline float act_relu_sqr_tanh(float sum) {
    const float r = std::max(std::tanh(sum * (1.0f / 16.0f)) * 16.0f, 0.0f);
    return r * r;
}

// Match Q8_1 operand quantization semantics while keeping float scale and int32 block sum.
struct block_q8_1 {
    float   d;
    int32_t s;
    int8_t  qs[32];
};

inline void quantize_q8_1(const float * src, block_q8_1 * dst, int n) {
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        const float * x = src + i * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(x[j]));
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f && std::isfinite(d)) ? (1.0f / d) : 0.0f;
        int32_t sum = 0;
        for (int j = 0; j < 32; ++j) {
            int8_t q = 0;
            if (amax != 0.0f) {
                const float v = x[j] * id;
                q = std::isfinite(v) ? int8_t(std::clamp(std::lrintf(v), -127L, 127L)) : int8_t(0);
            }
            dst[i].qs[j] = q;
            sum += q;
        }
        dst[i].d = d;
        dst[i].s = sum;
    }
}

// Lossless 128-row-striped column-major W_down layout for exact sparse 6-core execution.
// Stripe s covers output rows [s*128, s*128+128); one neuron column is exactly 64 B (1 cache line).
struct col_down_striped {
    alignas(64) uint8_t codes[6][F_DIM][64];     // 1,572,864 B
    alignas(64) uint8_t scales[6][NB_DOWN][128]; //    98,304 B (16 KiB per stripe)
};

inline void pack_col_down_from_nb35(const uint8_t * nb35_down, col_down_striped & out) {
    const uint8_t * sc = nb35_down + NB35_CODES_BYTES;
    for (int s = 0; s < 6; ++s) {
        const int r0 = s * 128;
        for (int b = 0; b < NB_DOWN; ++b) {
            for (int r = 0; r < 128; ++r) {
                out.scales[s][b][r] = n35_exp_down(sc, r0 + r, b);
            }
            for (int k = 0; k < 16; ++k) {
                const int j_lo = b * 32 + k;
                const int j_hi = j_lo + 16;
                for (int rp = 0; rp < 64; ++rp) {
                    const uint8_t b0 = nb35_down[((r0 + 2 * rp) * NB_DOWN + b) * 16 + k];
                    const uint8_t b1 = nb35_down[((r0 + 2 * rp + 1) * NB_DOWN + b) * 16 + k];
                    out.codes[s][j_lo][rp] = uint8_t((b0 & 0x0f) | ((b1 & 0x0f) << 4));
                    out.codes[s][j_hi][rp] = uint8_t((b0 >> 4) | (b1 & 0xf0));
                }
            }
        }
    }
}

inline void unpack_col_down_to_codes(const col_down_striped & col, uint8_t * raw_codes_out, uint8_t * raw_scales_out) {
    for (int s = 0; s < 6; ++s) {
        const int r0 = s * 128;
        for (int b = 0; b < NB_DOWN; ++b) {
            for (int r = 0; r < 128; ++r) {
                raw_scales_out[(r0 + r) * NB_DOWN + b] = col.scales[s][b][r];
            }
            for (int rp = 0; rp < 64; ++rp) {
                uint8_t * d0 = raw_codes_out + ((r0 + 2 * rp) * NB_DOWN + b) * 16;
                uint8_t * d1 = raw_codes_out + ((r0 + 2 * rp + 1) * NB_DOWN + b) * 16;
                for (int k = 0; k < 16; ++k) {
                    const uint8_t p_lo = col.codes[s][b * 32 + k][rp];
                    const uint8_t p_hi = col.codes[s][b * 32 + k + 16][rp];
                    d0[k] = uint8_t((p_lo & 0x0f) | ((p_hi & 0x0f) << 4));
                    d1[k] = uint8_t((p_lo >> 4) | (p_hi & 0xf0));
                }
            }
        }
    }
}

// ---------------- Portable Scalar Kernels ----------------

inline void up_scalar(const uint8_t * nb35_up, const block_q8_1 * x, float * act, int r0, int r1) {
    const uint8_t * sc = nb35_up + NB35_CODES_BYTES;
    for (int r = r0; r < r1; ++r) {
        float sum = 0.0f;
        const uint8_t * row_q = nb35_up + r * NB_UP * 16;
        for (int b = 0; b < NB_UP; ++b) {
            const uint8_t * qs = row_q + b * 16;
            const int8_t * q8 = x[b].qs;
            int32_t sumi = 0;
            for (int j = 0; j < 16; ++j) {
                sumi += kval_s8[qs[j] & 0x0f] * q8[j];
                sumi += kval_s8[qs[j] >> 4]   * q8[j + 16];
            }
            sum += e8m0_to_f32_half(n35_exp_up(sc, r, b)) * x[b].d * float(sumi);
        }
        act[r] = act_relu_sqr_tanh(sum);
    }
}

inline void down_row_scalar(const uint8_t * nb35_down, const block_q8_1 * y, const uint8_t * blk_active, float * out, int r0, int r1) {
    const uint8_t * sc = nb35_down + NB35_CODES_BYTES;
    for (int r = r0; r < r1; ++r) {
        float sum = 0.0f;
        const uint8_t * row_q = nb35_down + r * NB_DOWN * 16;
        for (int b = 0; b < NB_DOWN; ++b) {
            const float yd = y[b].d;
            const bool nonfin = !std::isfinite(yd) || std::signbit(yd);
            if (blk_active && !blk_active[b] && !nonfin) {
                continue;
            }
            const uint8_t * qs = row_q + b * 16;
            const int8_t * q8 = y[b].qs;
            int32_t sumi = 0;
            for (int j = 0; j < 16; ++j) {
                sumi += kval_s8[qs[j] & 0x0f] * q8[j];
                sumi += kval_s8[qs[j] >> 4]   * q8[j + 16];
            }
            sum += e8m0_to_f32_half(n35_exp_down(sc, r, b)) * yd * float(sumi);
        }
        out[r] = sum;
    }
}

inline void down_col_sparse_scalar(const col_down_striped & col, const block_q8_1 * y, const int * act_idx, int n_act, float * out, int s) {
    float acc[128] = {};
    int ai = 0;
    while (ai < n_act) {
        const int b = act_idx[ai] >> 5;
        int32_t iacc[128] = {};
        while (ai < n_act && (act_idx[ai] >> 5) == b) {
            const int j = act_idx[ai++];
            const int32_t qv = int32_t(y[b].qs[j & 31]);
            const uint8_t * c = col.codes[s][j];
            for (int rp = 0; rp < 64; ++rp) {
                iacc[2 * rp]     += int32_t(kval_s8[c[rp] & 0x0f]) * qv;
                iacc[2 * rp + 1] += int32_t(kval_s8[c[rp] >> 4])   * qv;
            }
        }
        const float dy = y[b].d;
        const uint8_t * sc = col.scales[s][b];
        for (int r = 0; r < 128; ++r) {
            acc[r] += e8m0_to_f32_half(sc[r]) * dy * float(iacc[r]);
        }
    }
    for (int r = 0; r < 128; ++r) {
        out[s * 128 + r] = acc[r];
    }
}

#if BEL_NEMO_CPU_X86

// ---------------- 128-bit SSE4.1 Kernels ----------------

__attribute__((target("sse4.1,ssse3")))
inline void up_sse41(const uint8_t * nb35_up, const block_q8_1 * x, float * act, int r0, int r1) {
    const uint8_t * sc = nb35_up + NB35_CODES_BYTES;
    const __m128i lut = _mm_loadu_si128((const __m128i *) kval_u8);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m128i ones = _mm_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t base = sc[r];
        const uint8_t * dlt = sc + 4096 + r * 6;
        const uint32_t m0 = dlt[0] | (uint32_t(dlt[1]) << 8) | (uint32_t(dlt[2]) << 16);
        const uint32_t m1 = dlt[3] | (uint32_t(dlt[4]) << 8) | (uint32_t(dlt[5]) << 16);
        const uint8_t * row_q = nb35_up + r * NB_UP * 16;
        float sum = 0.0f;
        for (int b = 0; b < NB_UP; ++b) {
            const __m128i q4 = _mm_loadu_si128((const __m128i *)(row_q + b * 16));
            const __m128i u_lo = _mm_shuffle_epi8(lut, _mm_and_si128(q4, m4));
            const __m128i u_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q4, 4), m4));
            const __m128i p0 = _mm_madd_epi16(_mm_maddubs_epi16(u_lo, _mm_loadu_si128((const __m128i *) x[b].qs)), ones);
            const __m128i p1 = _mm_madd_epi16(_mm_maddubs_epi16(u_hi, _mm_loadu_si128((const __m128i *)(x[b].qs + 16))), ones);
            __m128i s = _mm_add_epi32(p0, p1);
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            const int32_t sumi = _mm_cvtsi128_si32(s) - 12 * x[b].s;
            const uint8_t e = uint8_t(base + ((m0 >> b) & 1) + 2 * ((m1 >> b) & 1));
            sum += e8m0_to_f32_half(e) * x[b].d * float(sumi);
        }
        act[r] = act_relu_sqr_tanh(sum);
    }
}

__attribute__((target("sse4.1,ssse3")))
inline void down_row_sse41(const uint8_t * nb35_down, const block_q8_1 * y, const uint8_t * blk_active, float * out, int r0, int r1) {
    const uint8_t * sc = nb35_down + NB35_CODES_BYTES;
    const __m128i lut = _mm_loadu_si128((const __m128i *) kval_u8);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m128i ones = _mm_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row_q = nb35_down + r * NB_DOWN * 16;
        const uint8_t * bsc = sc + (r >> 5) * 128;
        const uint8_t * dlt = sc + 3072 + (r >> 1) * 128;
        const int sh = 4 * (r & 1);
        float sum = 0.0f;
        for (int b = 0; b < NB_DOWN; ++b) {
            const float yd = y[b].d;
            if (blk_active && !blk_active[b] && std::isfinite(yd) && !std::signbit(yd)) {
                continue;
            }
            const __m128i q4 = _mm_loadu_si128((const __m128i *)(row_q + b * 16));
            const __m128i u_lo = _mm_shuffle_epi8(lut, _mm_and_si128(q4, m4));
            const __m128i u_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q4, 4), m4));
            const __m128i p0 = _mm_madd_epi16(_mm_maddubs_epi16(u_lo, _mm_loadu_si128((const __m128i *) y[b].qs)), ones);
            const __m128i p1 = _mm_madd_epi16(_mm_maddubs_epi16(u_hi, _mm_loadu_si128((const __m128i *)(y[b].qs + 16))), ones);
            __m128i s = _mm_add_epi32(p0, p1);
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            const int32_t sumi = _mm_cvtsi128_si32(s) - 12 * y[b].s;
            sum += e8m0_to_f32_half(uint8_t(bsc[b] + ((dlt[b] >> sh) & 15))) * yd * float(sumi);
        }
        out[r] = sum;
    }
}

// ---------------- AVX Kernels (128-bit int + 256-bit float) ----------------

__attribute__((target("avx,ssse3")))
inline void up_avx(const uint8_t * nb35_up, const block_q8_1 * x, float * act, int r0, int r1) {
    const uint8_t * sc = nb35_up + NB35_CODES_BYTES;
    const __m128i lut = _mm_loadu_si128((const __m128i *) kval_u8);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m128i ones = _mm_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t base = sc[r];
        const uint8_t * dlt = sc + 4096 + r * 6;
        const uint32_t m0 = dlt[0] | (uint32_t(dlt[1]) << 8) | (uint32_t(dlt[2]) << 16);
        const uint32_t m1 = dlt[3] | (uint32_t(dlt[4]) << 8) | (uint32_t(dlt[5]) << 16);
        const uint8_t * row_q = nb35_up + r * NB_UP * 16;
        __m256 acc = _mm256_setzero_ps();
        float bias = 0.0f;
        for (int b = 0; b < NB_UP; b += 2) {
            const __m128i q4_0 = _mm_loadu_si128((const __m128i *)(row_q + b * 16));
            const __m128i q4_1 = _mm_loadu_si128((const __m128i *)(row_q + (b + 1) * 16));
            const __m128i s0 = _mm_add_epi32(
                _mm_madd_epi16(_mm_maddubs_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(q4_0, m4)), _mm_loadu_si128((const __m128i *) x[b].qs)), ones),
                _mm_madd_epi16(_mm_maddubs_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q4_0, 4), m4)), _mm_loadu_si128((const __m128i *)(x[b].qs + 16))), ones));
            const __m128i s1 = _mm_add_epi32(
                _mm_madd_epi16(_mm_maddubs_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(q4_1, m4)), _mm_loadu_si128((const __m128i *) x[b + 1].qs)), ones),
                _mm_madd_epi16(_mm_maddubs_epi16(_mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q4_1, 4), m4)), _mm_loadu_si128((const __m128i *)(x[b + 1].qs + 16))), ones));
            const float d0 = e8m0_to_f32_half(uint8_t(base + ((m0 >> b) & 1) + 2 * ((m1 >> b) & 1))) * x[b].d;
            const float d1 = e8m0_to_f32_half(uint8_t(base + ((m0 >> (b + 1)) & 1) + 2 * ((m1 >> (b + 1)) & 1))) * x[b + 1].d;
            const __m256 v = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(s0)), _mm_cvtepi32_ps(s1), 1);
            const __m256 ds = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(d0)), _mm_set1_ps(d1), 1);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(v, ds));
            bias += d0 * float(12 * x[b].s) + d1 * float(12 * x[b + 1].s);
        }
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        act[r] = act_relu_sqr_tanh(_mm_cvtss_f32(s) - bias);
    }
}

// ---------------- AVX2 + FMA Kernels ----------------

__attribute__((target("avx2,fma")))
inline void up_avx2(const uint8_t * nb35_up, const block_q8_1 * x, float * act, int r0, int r1) {
    const uint8_t * sc = nb35_up + NB35_CODES_BYTES;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kval_u8));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row_q = nb35_up + r * 384;
        if (r + 2 < r1) {
            const char * pf = (const char *)(row_q + 768);
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 128, _MM_HINT_T0);
            _mm_prefetch(pf + 256, _MM_HINT_T0);
        }
        const uint8_t base = sc[r];
        const float d_tab[4] = {
            e8m0_to_f32_half(base), e8m0_to_f32_half(uint8_t(base + 1)),
            e8m0_to_f32_half(uint8_t(base + 2)), e8m0_to_f32_half(uint8_t(base + 3))
        };
        const uint8_t * dlt = sc + 4096 + r * 6;
        const uint32_t m0 = dlt[0] | (uint32_t(dlt[1]) << 8) | (uint32_t(dlt[2]) << 16);
        const uint32_t m1 = dlt[3] | (uint32_t(dlt[4]) << 8) | (uint32_t(dlt[5]) << 16);
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        float bias = 0.0f;
        for (int b = 0; b < 24; b += 2) {
            const __m128i q4_0 = _mm_loadu_si128((const __m128i *)(row_q + b * 16));
            const __m128i q4_1 = _mm_loadu_si128((const __m128i *)(row_q + (b + 1) * 16));
            const __m256i y0 = _mm256_loadu_si256((const __m256i *) x[b].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i *) x[b + 1].qs);
            const __m256i w0 = _mm256_inserti128_si256(_mm256_castsi128_si256(q4_0), _mm_srli_epi16(q4_0, 4), 1);
            const __m256i w1 = _mm256_inserti128_si256(_mm256_castsi128_si256(q4_1), _mm_srli_epi16(q4_1, 4), 1);
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(w0, m4)), y0), ones);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(w1, m4)), y1), ones);
            const float d0 = d_tab[((m0 >> b) & 1) | (((m1 >> b) & 1) << 1)] * x[b].d;
            const float d1 = d_tab[((m0 >> (b + 1)) & 1) | (((m1 >> (b + 1)) & 1) << 1)] * x[b + 1].d;
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1), acc1);
            bias += d0 * float(12 * x[b].s) + d1 * float(12 * x[b + 1].s);
        }
        __m256 s8 = _mm256_add_ps(acc0, acc1);
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
        act[r] = act_relu_sqr_tanh(_mm_cvtss_f32(s4) - bias);
    }
}

__attribute__((target("avx2,fma")))
inline void down_row_avx2(const uint8_t * nb35_down, const block_q8_1 * y, const uint8_t * blk_active, float * out, int r0, int r1) {
    const uint8_t * sc = nb35_down + NB35_CODES_BYTES;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kval_u8));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row_q = nb35_down + r * NB_DOWN * 16;
        const uint8_t * bsc = sc + (r >> 5) * 128;
        const uint8_t * dlt = sc + 3072 + (r >> 1) * 128;
        const int sh = 4 * (r & 1);
        __m256 acc = _mm256_setzero_ps();
        float bias = 0.0f;
        for (int b = 0; b < NB_DOWN; ++b) {
            const float yd = y[b].d;
            if (blk_active && !blk_active[b] && std::isfinite(yd) && !std::signbit(yd)) {
                continue;
            }
            const __m128i q4 = _mm_loadu_si128((const __m128i *)(row_q + b * 16));
            const __m256i w = _mm256_inserti128_si256(_mm256_castsi128_si256(q4), _mm_srli_epi16(q4, 4), 1);
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(w, m4)), _mm256_loadu_si256((const __m256i *) y[b].qs)), ones);
            const float d = e8m0_to_f32_half(uint8_t(bsc[b] + ((dlt[b] >> sh) & 15))) * yd;
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d), acc);
            bias += d * float(12 * y[b].s);
        }
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
        out[r] = _mm_cvtss_f32(s4) - bias;
    }
}

__attribute__((target("avx2,fma")))
inline void down_col_sparse_avx2(const col_down_striped & col, const block_q8_1 * y, const int * act_idx, int n_act, float * out, int s) {
    alignas(32) float acc[128] = {};
    const __m128i lut = _mm_loadu_si128((const __m128i *) kval_s8);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m256i zero_i = _mm256_setzero_si256();
    const __m256i subnorm = _mm256_set1_epi32(0x00400000);
    int ai = 0;
    while (ai < n_act) {
        const int b = act_idx[ai] >> 5;
        __m256i iacc[16];
        for (int i = 0; i < 16; ++i) {
            iacc[i] = _mm256_setzero_si256();
        }
        while (ai < n_act && (act_idx[ai] >> 5) == b) {
            const int j = act_idx[ai++];
            if (ai + 4 < n_act) {
                _mm_prefetch((const char *) col.codes[s][act_idx[ai + 4]], _MM_HINT_T0);
            }
            const __m256i qv_v = _mm256_set1_epi32(int32_t(y[b].qs[j & 31]));
            const uint8_t * c = col.codes[s][j];
            for (int rp = 0; rp < 64; rp += 8) {
                const __m128i raw8 = _mm_loadl_epi64((const __m128i *)(c + rp));
                const __m128i w_lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw8, m4));
                const __m128i w_hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw8, 4), m4));
                const __m128i w16 = _mm_unpacklo_epi8(w_lo, w_hi);
                const int idx = rp >> 2;
                iacc[idx]     = _mm256_add_epi32(iacc[idx],     _mm256_mullo_epi32(_mm256_cvtepi8_epi32(w16), qv_v));
                iacc[idx + 1] = _mm256_add_epi32(iacc[idx + 1], _mm256_mullo_epi32(_mm256_cvtepi8_epi32(_mm_srli_si128(w16, 8)), qv_v));
            }
        }
        const uint8_t * sc = col.scales[s][b];
        const __m256 dy = _mm256_set1_ps(0.5f * y[b].d);
        for (int i = 0; i < 16; ++i) {
            const __m128i e8 = _mm_loadl_epi64((const __m128i *)(sc + i * 8));
            const __m256i e32 = _mm256_cvtepu8_epi32(e8);
            const __m256i is_zero = _mm256_cmpeq_epi32(e32, zero_i);
            const __m256i ei = _mm256_blendv_epi8(_mm256_slli_epi32(e32, 23), subnorm, is_zero);
            const __m256 sf = _mm256_mul_ps(_mm256_castsi256_ps(ei), dy);
            _mm256_store_ps(acc + i * 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[i]), sf, _mm256_load_ps(acc + i * 8)));
        }
    }
    for (int r = 0; r < 128; r += 8) {
        _mm256_storeu_ps(out + s * 128 + r, _mm256_load_ps(acc + r));
    }
}

// ---------------- AVX-VNNI Kernels (Intel Alder Lake i5-12400) ----------------

__attribute__((target("avx2,fma,avxvnni")))
inline void up_avxvnni(const uint8_t * nb35_up, const block_q8_1 * x, float * act, int r0, int r1) {
    const uint8_t * sc = nb35_up + NB35_CODES_BYTES;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kval_u8));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row_q = nb35_up + r * 384;
        if (r + 3 < r1) {
            const char * pf = (const char *)(row_q + 1152);
            _mm_prefetch(pf, _MM_HINT_T0);
            _mm_prefetch(pf + 128, _MM_HINT_T0);
            _mm_prefetch(pf + 256, _MM_HINT_T0);
        }
        const uint8_t base = sc[r];
        const float d_tab[4] = {
            e8m0_to_f32_half(base), e8m0_to_f32_half(uint8_t(base + 1)),
            e8m0_to_f32_half(uint8_t(base + 2)), e8m0_to_f32_half(uint8_t(base + 3))
        };
        const uint8_t * dlt = sc + 4096 + r * 6;
        const uint32_t m0 = dlt[0] | (uint32_t(dlt[1]) << 8) | (uint32_t(dlt[2]) << 16);
        const uint32_t m1 = dlt[3] | (uint32_t(dlt[4]) << 8) | (uint32_t(dlt[5]) << 16);
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        float bias = 0.0f;
        for (int b = 0; b < 24; b += 2) {
            const __m128i q4_0 = _mm_loadu_si128((const __m128i *)(row_q + b * 16));
            const __m128i q4_1 = _mm_loadu_si128((const __m128i *)(row_q + (b + 1) * 16));
            const __m256i y0 = _mm256_loadu_si256((const __m256i *) x[b].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i *) x[b + 1].qs);
            const __m256i u0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(q4_0), _mm_srli_epi16(q4_0, 4), 1), m4));
            const __m256i u1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(q4_1), _mm_srli_epi16(q4_1, 4), 1), m4));
            const __m256i p0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u0, y0);
            const __m256i p1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u1, y1);
            const float d0 = d_tab[((m0 >> b) & 1) | (((m1 >> b) & 1) << 1)] * x[b].d;
            const float d1 = d_tab[((m0 >> (b + 1)) & 1) | (((m1 >> (b + 1)) & 1) << 1)] * x[b + 1].d;
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d1), acc1);
            bias += d0 * float(12 * x[b].s) + d1 * float(12 * x[b + 1].s);
        }
        __m256 s8 = _mm256_add_ps(acc0, acc1);
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
        act[r] = act_relu_sqr_tanh(_mm_cvtss_f32(s4) - bias);
    }
}

__attribute__((target("avx2,fma,avxvnni")))
inline void down_row_avxvnni(const uint8_t * nb35_down, const block_q8_1 * y, const uint8_t * blk_active, float * out, int r0, int r1) {
    const uint8_t * sc = nb35_down + NB35_CODES_BYTES;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kval_u8));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row_q = nb35_down + r * NB_DOWN * 16;
        const uint8_t * bsc = sc + (r >> 5) * 128;
        const uint8_t * dlt = sc + 3072 + (r >> 1) * 128;
        const int sh = 4 * (r & 1);
        __m256 acc = _mm256_setzero_ps();
        float bias = 0.0f;
        for (int b = 0; b < NB_DOWN; ++b) {
            const float yd = y[b].d;
            if (blk_active && !blk_active[b] && std::isfinite(yd) && !std::signbit(yd)) {
                continue;
            }
            const __m128i q4 = _mm_loadu_si128((const __m128i *)(row_q + b * 16));
            const __m256i u = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(q4), _mm_srli_epi16(q4, 4), 1), m4));
            const __m256i p = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, _mm256_loadu_si256((const __m256i *) y[b].qs));
            const float d = e8m0_to_f32_half(uint8_t(bsc[b] + ((dlt[b] >> sh) & 15))) * yd;
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d), acc);
            bias += d * float(12 * y[b].s);
        }
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
        out[r] = _mm_cvtss_f32(s4) - bias;
    }
}

// ---------------- AVX-512 VNNI Kernels (runtime-gated, not measured on i5-12400) ----------------

__attribute__((target("avx512f,avx512dq,avx512bw,avx512vnni")))
inline void up_avx512vnni(const uint8_t * nb35_up, const block_q8_1 * x, float * act, int r0, int r1) {
    const uint8_t * sc = nb35_up + NB35_CODES_BYTES;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) kval_u8));
    const __m512i m4 = _mm512_set1_epi8(0x0f);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * row_q = nb35_up + r * 384;
        const uint8_t base = sc[r];
        const uint8_t * dlt = sc + 4096 + r * 6;
        const uint32_t m0 = dlt[0] | (uint32_t(dlt[1]) << 8) | (uint32_t(dlt[2]) << 16);
        const uint32_t m1 = dlt[3] | (uint32_t(dlt[4]) << 8) | (uint32_t(dlt[5]) << 16);
        __m512 acc = _mm512_setzero_ps();
        float bias = 0.0f;
        for (int b = 0; b < 24; b += 2) {
            const __m128i q4_0 = _mm_loadu_si128((const __m128i *)(row_q + b * 16));
            const __m128i q4_1 = _mm_loadu_si128((const __m128i *)(row_q + (b + 1) * 16));
            const __m512i w = _mm512_inserti64x2(_mm512_inserti64x2(_mm512_inserti64x2(
                _mm512_castsi128_si512(q4_0), _mm_srli_epi16(q4_0, 4), 1), q4_1, 2), _mm_srli_epi16(q4_1, 4), 3);
            const __m512i u = _mm512_shuffle_epi8(lut, _mm512_and_si512(w, m4));
            const __m512i y = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) x[b].qs)),
                                                 _mm256_loadu_si256((const __m256i *) x[b + 1].qs), 1);
            const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, y);
            const float d0 = e8m0_to_f32_half(uint8_t(base + ((m0 >> b) & 1) + 2 * ((m1 >> b) & 1))) * x[b].d;
            const float d1 = e8m0_to_f32_half(uint8_t(base + ((m0 >> (b + 1)) & 1) + 2 * ((m1 >> (b + 1)) & 1))) * x[b + 1].d;
            const __m512 ds = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d0)), _mm256_set1_ps(d1), 1);
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), ds, acc);
            bias += d0 * float(12 * x[b].s) + d1 * float(12 * x[b + 1].s);
        }
        act[r] = act_relu_sqr_tanh(_mm512_reduce_add_ps(acc) - bias);
    }
}

#endif // BEL_NEMO_CPU_X86

// ---------------- Runtime-Dispatched Wrappers ----------------

inline void dispatch_up(isa_level lvl, const uint8_t * nb35_up, const block_q8_1 * x, float * act, int r0, int r1) {
#if BEL_NEMO_CPU_X86
    switch (lvl) {
        case isa_level::AVX512_VNNI: up_avx512vnni(nb35_up, x, act, r0, r1); return;
        case isa_level::AVX_VNNI:    up_avxvnni(nb35_up, x, act, r0, r1);    return;
        case isa_level::AVX2:        up_avx2(nb35_up, x, act, r0, r1);       return;
        case isa_level::AVX:         up_avx(nb35_up, x, act, r0, r1);        return;
        case isa_level::SSE41:       up_sse41(nb35_up, x, act, r0, r1);      return;
        case isa_level::SCALAR:      break;
    }
#else
    (void) lvl;
#endif
    up_scalar(nb35_up, x, act, r0, r1);
}

inline void dispatch_down_row(isa_level lvl, const uint8_t * nb35_down, const block_q8_1 * y, const uint8_t * blk_active, float * out, int r0, int r1) {
#if BEL_NEMO_CPU_X86
    switch (lvl) {
        case isa_level::AVX512_VNNI:
        case isa_level::AVX_VNNI:    down_row_avxvnni(nb35_down, y, blk_active, out, r0, r1); return;
        case isa_level::AVX2:
        case isa_level::AVX:         down_row_avx2(nb35_down, y, blk_active, out, r0, r1);    return;
        case isa_level::SSE41:       down_row_sse41(nb35_down, y, blk_active, out, r0, r1);   return;
        case isa_level::SCALAR:      break;
    }
#else
    (void) lvl;
#endif
    down_row_scalar(nb35_down, y, blk_active, out, r0, r1);
}

inline void dispatch_down_col_sparse(isa_level lvl, const col_down_striped & col, const block_q8_1 * y, const int * act_idx, int n_act, float * out, int s) {
#if BEL_NEMO_CPU_X86
    if (lvl >= isa_level::AVX2) {
        down_col_sparse_avx2(col, y, act_idx, n_act, out, s);
        return;
    }
#else
    (void) lvl;
#endif
    down_col_sparse_scalar(col, y, act_idx, n_act, out, s);
}

// Persistent low-latency worker pool for single-expert and batched multi-expert execution.
struct worker_pool {
    int n_threads;
    isa_level isa;
    std::vector<std::thread> workers;
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};
    std::mutex park_mu;
    std::condition_variable park_cv;
    void (*fn)(int tid, int nt, void * ctx) = nullptr;
    void * ctx = nullptr;
    int async_nt = 0;

    explicit worker_pool(int nt = 4, isa_level forced_isa = detect_isa(), bool all_workers = false)
        : n_threads(std::max(1, nt)), isa(forced_isa) {
        const int start_i = all_workers ? 0 : 1;
        for (int i = start_i; i < n_threads; ++i) {
            workers.emplace_back([this, i]() {
                uint64_t seen = 0;
                for (;;) {
                    uint64_t e = epoch.load(std::memory_order_acquire);
                    if (e == seen) {
                        for (int s = 0; s < 2000; ++s) {
                            if (stop.load(std::memory_order_relaxed)) {
                                return;
                            }
                            e = epoch.load(std::memory_order_acquire);
                            if (e != seen) {
                                break;
                            }
#if BEL_NEMO_CPU_X86
                            _mm_pause();
#endif
                        }
                    }
                    if (e == seen) {
                        std::unique_lock<std::mutex> lk(park_mu);
                        park_cv.wait(lk, [&]() {
                            return stop.load(std::memory_order_relaxed) || epoch.load(std::memory_order_acquire) != seen;
                        });
                        e = epoch.load(std::memory_order_acquire);
                    }
                    seen = e;
                    if (stop.load(std::memory_order_relaxed)) {
                        return;
                    }
                    fn(i, async_nt > 0 ? async_nt : n_threads, ctx);
                    done.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    ~worker_pool() {
        {
            std::lock_guard<std::mutex> lk(park_mu);
            stop.store(true, std::memory_order_release);
            epoch.fetch_add(1, std::memory_order_release);
        }
        park_cv.notify_all();
        for (auto & t : workers) {
            t.join();
        }
    }

    void submit_async(void (*f)(int, int, void *), void * c) {
        fn = f;
        ctx = c;
        async_nt = int(workers.size());
        done.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(park_mu);
            epoch.fetch_add(1, std::memory_order_release);
        }
        park_cv.notify_all();
    }

    void wait_async() {
        const int target = int(workers.size());
        while (done.load(std::memory_order_acquire) < target) {
#if BEL_NEMO_CPU_X86
            _mm_pause();
#endif
        }
        async_nt = 0;
    }

    void run(void (*f)(int, int, void *), void * c) {
        if (n_threads <= 1) {
            f(0, 1, c);
            return;
        }
        fn = f;
        ctx = c;
        done.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(park_mu);
            epoch.fetch_add(1, std::memory_order_release);
        }
        park_cv.notify_all();
        f(0, n_threads, c);
        while (done.load(std::memory_order_acquire) < n_threads - 1) {
#if BEL_NEMO_CPU_X86
            _mm_pause();
#endif
        }
    }

    struct single_ctx {
        isa_level isa;
        const uint8_t * nb35_up;
        const uint8_t * nb35_down;
        const col_down_striped * col_down;
        const block_q8_1 * x;
        float * act;
        block_q8_1 * y;
        const uint8_t * blk_act;
        const int * act_idx;
        int n_act;
        float * out;
    };

    // Execute one NB35 expert (up -> tanh/ReLU^2 -> Q8_1 -> down). Uses column-sparse down if col_down != nullptr.
    void run_expert(const uint8_t * nb35_up, const uint8_t * nb35_down, const col_down_striped * col_down,
                    const float * x_f32, float * out_f32) {
        alignas(32) block_q8_1 x_q8[NB_UP];
        quantize_q8_1(x_f32, x_q8, D_MODEL);
        run_expert_q8(nb35_up, nb35_down, col_down, x_q8, out_f32);
    }

    void run_expert_q8(const uint8_t * nb35_up, const uint8_t * nb35_down, const col_down_striped * col_down,
                       const block_q8_1 * x_q8, float * out_f32) {
        alignas(32) float act[F_DIM];
        alignas(32) block_q8_1 y_q8[NB_DOWN];
        uint8_t blk_act[NB_DOWN];
        int act_idx[F_DIM];
        single_ctx c{isa, nb35_up, nb35_down, col_down, x_q8, act, y_q8, blk_act, act_idx, 0, out_f32};
        run([](int tid, int nt, void * vp) {
            auto * s = static_cast<single_ctx *>(vp);
            const int ch = F_DIM / nt;
            const int r0 = tid * ch;
            const int r1 = (tid + 1 == nt) ? F_DIM : (r0 + ch);
            dispatch_up(s->isa, s->nb35_up, s->x, s->act, r0, r1);
        }, &c);
        quantize_q8_1(act, y_q8, F_DIM);
        int n_act = 0;
        for (int b = 0; b < NB_DOWN; ++b) {
            const float yd = y_q8[b].d;
            const bool nonfin = !std::isfinite(yd) || std::signbit(yd);
            uint8_t any = nonfin ? 1 : 0;
            for (int j = 0; j < 32; ++j) {
                if (y_q8[b].qs[j] != 0) {
                    act_idx[n_act++] = b * 32 + j;
                    any = 1;
                }
            }
            blk_act[b] = any;
        }
        c.n_act = n_act;
        if (col_down != nullptr) {
            run([](int tid, int nt, void * vp) {
                auto * s = static_cast<single_ctx *>(vp);
                for (int st = tid; st < 6; st += nt) {
                    dispatch_down_col_sparse(s->isa, *s->col_down, s->y, s->act_idx, s->n_act, s->out, st);
                }
            }, &c);
        } else {
            run([](int tid, int nt, void * vp) {
                auto * s = static_cast<single_ctx *>(vp);
                const int ch = D_MODEL / nt;
                const int r0 = tid * ch;
                const int r1 = (tid + 1 == nt) ? D_MODEL : (r0 + ch);
                dispatch_down_row(s->isa, s->nb35_down, s->y, s->blk_act, s->out, r0, r1);
            }, &c);
        }
    }
};

} // namespace bel_nemo_cpu
