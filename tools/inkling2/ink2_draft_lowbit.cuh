#pragma once

// Low-bit DSpark weight quantization, packed multi-vector GEMV kernels, and compressed DraftKV helpers.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

enum DraftWeightDtype {
    DD_BF16 = 0,
    DD_INT8 = 1,
    DD_W8A8 = 2,
    DD_INT4 = 3,
    DD_W4A8 = 4,
};

enum DraftKVDtype {
    DKV_BF16 = 0,
    DKV_INT8 = 1,
    DKV_INT4 = 2,
};

enum DraftW1Placement {
    DW1_GPU_AUTO = 0,
    DW1_GPU_BF16 = 1,
    DW1_GPU_INT8 = 2,
    DW1_GPU_INT4 = 3,
    DW1_HOST_BF16 = 4,
    DW1_HOST_INT8 = 5,
    DW1_HOST_INT4 = 6,
};

struct DraftQuantCfg {
    DraftWeightDtype att = DD_BF16;   // qkv, kvc, o
    DraftWeightDtype mlp = DD_BF16;   // gu, down
    DraftWeightDtype rnn = DD_BF16;   // rsp, rout, rf
    DraftWeightDtype fold = DD_BF16;  // folded Markov table (or hidden_out)
    DraftW1Placement w1 = DW1_GPU_AUTO;
    DraftKVDtype kv = DKV_BF16;
    bool kv_wht = false;
    std::string name = "bf16";
};

inline const char * draft_wt_name(DraftWeightDtype d) {
    switch (d) {
    case DD_INT8: return "int8";
    case DD_W8A8: return "w8a8";
    case DD_INT4: return "int4";
    case DD_W4A8: return "w4a8";
    default: return "bf16";
    }
}

inline const char * draft_kv_name(DraftKVDtype d) {
    switch (d) {
    case DKV_INT8: return "int8";
    case DKV_INT4: return "int4";
    default: return "bf16";
    }
}

inline DraftWeightDtype parse_draft_wt_dtype(const char * s, const char * var) {
    if (std::strcmp(s, "bf16") == 0) return DD_BF16;
    if (std::strcmp(s, "int8") == 0 || std::strcmp(s, "w8") == 0) return DD_INT8;
    if (std::strcmp(s, "w8a8") == 0) return DD_W8A8;
    if (std::strcmp(s, "int4") == 0 || std::strcmp(s, "w4") == 0) return DD_INT4;
    if (std::strcmp(s, "w4a8") == 0) return DD_W4A8;
    throw std::runtime_error(std::string(var) + " expects bf16, int8, w8a8, int4 or w4a8");
}

inline DraftQuantCfg parse_draft_quant_cfg() {
    DraftQuantCfg c;
    if (const char * p = std::getenv("INK2_DRAFT_DTYPE")) {
        c.name = p;
        if (std::strcmp(p, "mixed") == 0) {
            c.att = DD_W8A8;
            c.mlp = DD_W4A8;
            c.rnn = DD_W8A8;
            c.fold = DD_W8A8;
        } else if (std::strcmp(p, "mixed_a32") == 0) {
            c.att = DD_INT8;
            c.mlp = DD_INT4;
            c.rnn = DD_INT8;
            c.fold = DD_INT4;
        } else {
            DraftWeightDtype d = parse_draft_wt_dtype(p, "INK2_DRAFT_DTYPE");
            c.att = c.mlp = c.rnn = c.fold = d;
        }
    }
    if (const char * p = std::getenv("INK2_DRAFT_ATT_DTYPE")) c.att = parse_draft_wt_dtype(p, "INK2_DRAFT_ATT_DTYPE");
    if (const char * p = std::getenv("INK2_DRAFT_MLP_DTYPE")) c.mlp = parse_draft_wt_dtype(p, "INK2_DRAFT_MLP_DTYPE");
    if (const char * p = std::getenv("INK2_DRAFT_RNN_DTYPE")) c.rnn = parse_draft_wt_dtype(p, "INK2_DRAFT_RNN_DTYPE");
    if (const char * p = std::getenv("INK2_DRAFT_MARKOV_DTYPE")) c.fold = parse_draft_wt_dtype(p, "INK2_DRAFT_MARKOV_DTYPE");
    if (const char * p = std::getenv("INK2_DRAFT_W1")) {
        if (std::strcmp(p, "auto") == 0) c.w1 = DW1_GPU_AUTO;
        else if (std::strcmp(p, "bf16") == 0) c.w1 = DW1_GPU_BF16;
        else if (std::strcmp(p, "int8") == 0) c.w1 = DW1_GPU_INT8;
        else if (std::strcmp(p, "int4") == 0) c.w1 = DW1_GPU_INT4;
        else if (std::strcmp(p, "host") == 0 || std::strcmp(p, "host_bf16") == 0) c.w1 = DW1_HOST_BF16;
        else if (std::strcmp(p, "host_i8") == 0) c.w1 = DW1_HOST_INT8;
        else if (std::strcmp(p, "host_i4") == 0) c.w1 = DW1_HOST_INT4;
        else throw std::runtime_error("INK2_DRAFT_W1 expects auto, bf16, int8, int4, host, host_i8 or host_i4");
    }
    if (c.w1 == DW1_GPU_AUTO) {
        if (c.fold == DD_BF16) c.w1 = DW1_GPU_BF16;
        else if (c.fold == DD_INT8 || c.fold == DD_W8A8) c.w1 = DW1_GPU_INT8;
        else c.w1 = DW1_GPU_INT4;
    }
    if (const char * p = std::getenv("INK2_DRAFT_KV")) {
        if (std::strcmp(p, "bf16") == 0) c.kv = DKV_BF16;
        else if (std::strcmp(p, "int8") == 0 || std::strcmp(p, "i8") == 0) c.kv = DKV_INT8;
        else if (std::strcmp(p, "int4") == 0 || std::strcmp(p, "i4") == 0) c.kv = DKV_INT4;
        else throw std::runtime_error("INK2_DRAFT_KV expects bf16, int8 or int4");
    }
    c.kv_wht = c.kv == DKV_INT4;
    if (const char * p = std::getenv("INK2_DRAFT_KV_WHT")) c.kv_wht = std::atoi(p) != 0;
    if (c.kv == DKV_BF16) c.kv_wht = false;
    return c;
}

inline uint16_t host_f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t mant = x & 0x007fffffu;
    int exp = (int) ((x >> 23) & 0xffu) - 127 + 15;
    if (exp >= 31) return (uint16_t) (sign | 0x7bffu);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        const uint32_t m = mant | 0x00800000u;
        const int shift = 14 - exp;
        uint32_t out = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (out & 1u))) ++out;
        return (uint16_t) (sign | out);
    }
    uint32_t out = sign | ((uint32_t) exp << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (out & 1u))) ++out;
    return (uint16_t) out;
}

inline float host_f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            float f = (float) mant * (1.0f / (float) (1 << 24));
            if (sign) f = -f;
            return f;
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

// Quantize BF16 [n][k] rows into G32 INT8 codes [n][k] + fp16 scales [n][k/32].
inline void quantize_bf16_g32_q8(const uint16_t * src, int n, int k, int8_t * dst_q, uint16_t * dst_s) {
    const int ng = k / 32;
    const int n_threads = n >= 256 ? 5 : 1;
    auto worker = [&](int tid) {
        const int r0 = (int) ((size_t) n * tid / n_threads);
        const int r1 = (int) ((size_t) n * (tid + 1) / n_threads);
        for (int r = r0; r < r1; ++r) {
            const uint16_t * row = src + (size_t) r * k;
            int8_t * rq = dst_q + (size_t) r * k;
            uint16_t * rs = dst_s + (size_t) r * ng;
            for (int g = 0; g < ng; ++g) {
                const uint16_t * gp = row + g * 32;
                float vals[32];
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const uint32_t u = (uint32_t) gp[j] << 16;
                    float f = 0.0f;
                    std::memcpy(&f, &u, 4);
                    vals[j] = f;
                    const float af = std::fabs(f);
                    if (af > amax) amax = af;
                }
                const uint16_t sh = host_f32_to_f16_bits(amax / 127.0f);
                rs[g] = sh;
                const float sf = host_f16_bits_to_f32(sh);
                const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
                int8_t * gq = rq + g * 32;
                for (int j = 0; j < 32; ++j) {
                    const long q = std::lrintf(vals[j] * inv);
                    gq[j] = (int8_t) std::clamp<long>(q, -127, 127);
                }
            }
        }
    };
    if (n_threads == 1) { worker(0); return; }
    std::vector<std::thread> ts;
    ts.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
    for (auto & t : ts) t.join();
}

// Quantize BF16 [n][k] rows into G32 packed INT4 (+8 offset, [w0..w3] in low nibbles of bytes 0..3, [w4..w7] in high nibbles).
inline void quantize_bf16_g32_q4(const uint16_t * src, int n, int k, uint32_t * dst_q4, uint16_t * dst_s) {
    const int ng = k / 32;
    const int n_threads = n >= 256 ? 5 : 1;
    auto worker = [&](int tid) {
        const int r0 = (int) ((size_t) n * tid / n_threads);
        const int r1 = (int) ((size_t) n * (tid + 1) / n_threads);
        for (int r = r0; r < r1; ++r) {
            const uint16_t * row = src + (size_t) r * k;
            uint32_t * rq = dst_q4 + (size_t) r * (k / 8);
            uint16_t * rs = dst_s + (size_t) r * ng;
            for (int g = 0; g < ng; ++g) {
                const uint16_t * gp = row + g * 32;
                float vals[32];
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const uint32_t u = (uint32_t) gp[j] << 16;
                    float f = 0.0f;
                    std::memcpy(&f, &u, 4);
                    vals[j] = f;
                    const float af = std::fabs(f);
                    if (af > amax) amax = af;
                }
                const uint16_t sh = host_f32_to_f16_bits(amax / 7.0f);
                rs[g] = sh;
                const float sf = host_f16_bits_to_f32(sh);
                const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
                uint8_t q[32];
                for (int j = 0; j < 32; ++j) {
                    const long qi = std::lrintf(vals[j] * inv);
                    q[j] = (uint8_t) (std::clamp<long>(qi, -7, 7) + 8);
                }
                for (int w = 0; w < 4; ++w) {
                    const uint8_t * s = q + w * 8;
                    uint32_t packed = 0;
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t byte = (uint32_t) s[b] | ((uint32_t) s[4 + b] << 4);
                        packed |= (byte << (8 * b));
                    }
                    rq[g * 4 + w] = packed;
                }
            }
        }
    };
    if (n_threads == 1) { worker(0); return; }
    std::vector<std::thread> ts;
    ts.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) ts.emplace_back(worker, t);
    for (auto & t : ts) t.join();
}

// Quantize float activations X[T][K] (stride ldx) into Xq[T][K] and Xs[T][K/32].
__global__ void kd_quant_act_g32(const float * __restrict__ X, int ldx, int K,
                                 int8_t * __restrict__ Xq, __half * __restrict__ Xs) {
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.y;
    const int ng = K >> 5;
    if (g >= ng) return;
    const float v = __ldg(X + (size_t) t * ldx + g * 32 + lane);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const __half sc = __float2half_rn(amax / 127.0f);
    const float f = __half2float(sc);
    const int q = f > 0.0f ? max(-127, min(127, __float2int_rn(v / f))) : 0;
    Xq[(size_t) t * K + g * 32 + lane] = (int8_t) q;
    if (lane == 0) Xs[(size_t) t * ng + g] = sc;
}

template <int R, int TV>
__global__ void __launch_bounds__(256) k_draft_gemv_q8_multi(const int8_t * __restrict__ Wq, const __half * __restrict__ Ws,
                                                             const float * __restrict__ X, int ldx, float * __restrict__ Y,
                                                             int ldy, int N, int K, int T) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R;
    if (row0 >= N) return;
    const uint4 * w[R];
    const __half * sc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const size_t row = (size_t) min(row0 + r, N - 1);
        w[r] = reinterpret_cast<const uint4 *>(Wq + row * K);
        sc[r] = Ws + row * (K >> 5);
    }
    float acc[R][TV];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TV; ++t) acc[r][t] = 0.0f;
#pragma unroll 2
    for (int i = lane; i < K / 16; i += 32) {
        uint4 v[R];
        float f[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            v[r] = __ldg(w[r] + i);
            f[r] = __half2float(__ldg(sc[r] + (i >> 1)));
        }
#pragma unroll
        for (int t = 0; t < TV; ++t) {
            if (t >= T) break;
            const float4 * x4 = reinterpret_cast<const float4 *>(X + (size_t) t * ldx);
            const float4 a = __ldg(x4 + 4 * i);
            const float4 b = __ldg(x4 + 4 * i + 1);
            const float4 c = __ldg(x4 + 4 * i + 2);
            const float4 d = __ldg(x4 + 4 * i + 3);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const char4 c0 = *reinterpret_cast<const char4 *>(&v[r].x);
                const char4 c1 = *reinterpret_cast<const char4 *>(&v[r].y);
                const char4 c2 = *reinterpret_cast<const char4 *>(&v[r].z);
                const char4 c3 = *reinterpret_cast<const char4 *>(&v[r].w);
                acc[r][t] += f[r] * (c0.x * a.x + c0.y * a.y + c0.z * a.z + c0.w * a.w +
                                     c1.x * b.x + c1.y * b.y + c1.z * b.z + c1.w * b.w +
                                     c2.x * c.x + c2.y * c.y + c2.z * c.z + c2.w * c.w +
                                     c3.x * d.x + c3.y * d.y + c3.z * d.z + c3.w * d.w);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TV; ++t) {
        if (t >= T) break;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float x = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
            if (!lane && row0 + r < N) Y[(size_t) t * ldy + row0 + r] = x;
        }
    }
}

__device__ __forceinline__ int dp4a_s32(uint32_t a, uint32_t b, int c) {
    return __dp4a((int) a, (int) b, c);
}

template <int R, int TV>
__global__ void __launch_bounds__(256) k_draft_gemv_q8a8_multi(const int8_t * __restrict__ Wq, const __half * __restrict__ Ws,
                                                               const int8_t * __restrict__ Xq, const __half * __restrict__ Xs,
                                                               float * __restrict__ Y, int ldy, int N, int K, int T) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R;
    if (row0 >= N) return;
    const int ng = K >> 5;
    const uint4 * w[R];
    const __half * sc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const size_t row = (size_t) min(row0 + r, N - 1);
        w[r] = reinterpret_cast<const uint4 *>(Wq + row * K);
        sc[r] = Ws + row * ng;
    }
    float acc[R][TV];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TV; ++t) acc[r][t] = 0.0f;
#pragma unroll 2
    for (int i = lane; i < K / 16; i += 32) {
        uint4 v[R];
        float f[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            v[r] = __ldg(w[r] + i);
            f[r] = __half2float(__ldg(sc[r] + (i >> 1)));
        }
#pragma unroll
        for (int t = 0; t < TV; ++t) {
            if (t >= T) break;
            const uint4 x = __ldg(reinterpret_cast<const uint4 *>(Xq + (size_t) t * K) + i);
            const float sx = __half2float(__ldg(Xs + (size_t) t * ng + (i >> 1)));
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int dot = dp4a_s32(v[r].x, x.x, 0);
                dot = dp4a_s32(v[r].y, x.y, dot);
                dot = dp4a_s32(v[r].z, x.z, dot);
                dot = dp4a_s32(v[r].w, x.w, dot);
                acc[r][t] += (f[r] * sx) * (float) dot;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TV; ++t) {
        if (t >= T) break;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float x = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
            if (!lane && row0 + r < N) Y[(size_t) t * ldy + row0 + r] = x;
        }
    }
}

__device__ __forceinline__ float dot_u4_f4(uint32_t nibbles4, float4 a) {
    const __half2 bias = __halves2half2(__ushort_as_half(0x6408u), __ushort_as_half(0x6408u));
    const uint32_t h01 = __byte_perm(nibbles4, 0x64u, 0x4140);
    const uint32_t h23 = __byte_perm(nibbles4, 0x64u, 0x4342);
    const float2 f01 = __half22float2(__hsub2(*reinterpret_cast<const __half2 *>(&h01), bias));
    const float2 f23 = __half22float2(__hsub2(*reinterpret_cast<const __half2 *>(&h23), bias));
    return f01.x * a.x + f01.y * a.y + f23.x * a.z + f23.y * a.w;
}

// Each lane processes 32 INT4 weights (one uint4 = one G32 group).
template <int R, int TV>
__global__ void __launch_bounds__(256) k_draft_gemv_q4_multi(const uint32_t * __restrict__ Wq, const __half * __restrict__ Ws,
                                                             const float * __restrict__ X, int ldx, float * __restrict__ Y,
                                                             int ldy, int N, int K, int T) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R;
    if (row0 >= N) return;
    const int ng = K >> 5;
    const uint4 * w[R];
    const __half * sc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const size_t row = (size_t) min(row0 + r, N - 1);
        w[r] = reinterpret_cast<const uint4 *>(Wq + row * (K / 8));
        sc[r] = Ws + row * ng;
    }
    float acc[R][TV];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TV; ++t) acc[r][t] = 0.0f;
    for (int i = lane; i < ng; i += 32) {
        uint4 v[R];
        float f[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            v[r] = __ldg(w[r] + i);
            f[r] = __half2float(__ldg(sc[r] + i));
        }
#pragma unroll
        for (int t = 0; t < TV; ++t) {
            if (t >= T) break;
            const float4 * x4 = reinterpret_cast<const float4 *>(X + (size_t) t * ldx) + 8 * i;
            const float4 x0 = __ldg(x4), x1 = __ldg(x4 + 1), x2 = __ldg(x4 + 2), x3 = __ldg(x4 + 3);
            const float4 x4v = __ldg(x4 + 4), x5 = __ldg(x4 + 5), x6 = __ldg(x4 + 6), x7 = __ldg(x4 + 7);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float d = dot_u4_f4(v[r].x & 0x0f0f0f0fu, x0) + dot_u4_f4((v[r].x >> 4) & 0x0f0f0f0fu, x1) +
                                dot_u4_f4(v[r].y & 0x0f0f0f0fu, x2) + dot_u4_f4((v[r].y >> 4) & 0x0f0f0f0fu, x3) +
                                dot_u4_f4(v[r].z & 0x0f0f0f0fu, x4v) + dot_u4_f4((v[r].z >> 4) & 0x0f0f0f0fu, x5) +
                                dot_u4_f4(v[r].w & 0x0f0f0f0fu, x6) + dot_u4_f4((v[r].w >> 4) & 0x0f0f0f0fu, x7);
                acc[r][t] += f[r] * d;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TV; ++t) {
        if (t >= T) break;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float x = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
            if (!lane && row0 + r < N) Y[(size_t) t * ldy + row0 + r] = x;
        }
    }
}

template <int R, int TV>
__global__ void __launch_bounds__(256) k_draft_gemv_q4a8_multi(const uint32_t * __restrict__ Wq, const __half * __restrict__ Ws,
                                                               const int8_t * __restrict__ Xq, const __half * __restrict__ Xs,
                                                               float * __restrict__ Y, int ldy, int N, int K, int T) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * R;
    if (row0 >= N) return;
    const int ng = K >> 5;
    const uint4 * w[R];
    const __half * sc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const size_t row = (size_t) min(row0 + r, N - 1);
        w[r] = reinterpret_cast<const uint4 *>(Wq + row * (K / 8));
        sc[r] = Ws + row * ng;
    }
    float acc[R][TV];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TV; ++t) acc[r][t] = 0.0f;
    for (int i = lane; i < ng; i += 32) {
        uint4 v[R];
        float f[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            v[r] = __ldg(w[r] + i);
            f[r] = __half2float(__ldg(sc[r] + i));
        }
#pragma unroll
        for (int t = 0; t < TV; ++t) {
            if (t >= T) break;
            const uint4 * x4 = reinterpret_cast<const uint4 *>(Xq + (size_t) t * K) + 2 * i;
            const uint4 xa = __ldg(x4), xb = __ldg(x4 + 1);
            const float sx = __half2float(__ldg(Xs + (size_t) t * ng + i));
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int dot = dp4a_s32(__vsub4(v[r].x & 0x0f0f0f0fu, 0x08080808u), xa.x, 0);
                dot = dp4a_s32(__vsub4((v[r].x >> 4) & 0x0f0f0f0fu, 0x08080808u), xa.y, dot);
                dot = dp4a_s32(__vsub4(v[r].y & 0x0f0f0f0fu, 0x08080808u), xa.z, dot);
                dot = dp4a_s32(__vsub4((v[r].y >> 4) & 0x0f0f0f0fu, 0x08080808u), xa.w, dot);
                dot = dp4a_s32(__vsub4(v[r].z & 0x0f0f0f0fu, 0x08080808u), xb.x, dot);
                dot = dp4a_s32(__vsub4((v[r].z >> 4) & 0x0f0f0f0fu, 0x08080808u), xb.y, dot);
                dot = dp4a_s32(__vsub4(v[r].w & 0x0f0f0f0fu, 0x08080808u), xb.z, dot);
                dot = dp4a_s32(__vsub4((v[r].w >> 4) & 0x0f0f0f0fu, 0x08080808u), xb.w, dot);
                acc[r][t] += (f[r] * sx) * (float) dot;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TV; ++t) {
        if (t >= T) break;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float x = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
            if (!lane && row0 + r < N) Y[(size_t) t * ldy + row0 + r] = x;
        }
    }
}

// Fast single-vector K = 256 kernels for D.fold (MR = 256).
// Q8: 16 lanes/row -> 2 rows/warp (16 rows/block).
__global__ void __launch_bounds__(256) k_draft_fold_q8(const int8_t * __restrict__ Wq, const __half * __restrict__ Ws,
                                                       const float * __restrict__ X, float * __restrict__ Y, int N) {
    __shared__ __align__(16) float xs[256];
    xs[threadIdx.x] = X[threadIdx.x];
    __syncthreads();
    const int lane = threadIdx.x & 31, col = lane & 15, sub = lane >> 4;
    const int row = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2 + sub;
    if (row >= N) return;
    const uint4 v = __ldg(reinterpret_cast<const uint4 *>(Wq + (size_t) row * 256) + col);
    const float sc = __half2float(__ldg(Ws + (size_t) row * 8 + (col >> 1)));
    const float4 * x4 = reinterpret_cast<const float4 *>(xs) + 4 * col;
    const char4 c0 = *reinterpret_cast<const char4 *>(&v.x);
    const char4 c1 = *reinterpret_cast<const char4 *>(&v.y);
    const char4 c2 = *reinterpret_cast<const char4 *>(&v.z);
    const char4 c3 = *reinterpret_cast<const char4 *>(&v.w);
    const float4 a = x4[0], b = x4[1], c = x4[2], d = x4[3];
    float acc = sc * (c0.x * a.x + c0.y * a.y + c0.z * a.z + c0.w * a.w +
                      c1.x * b.x + c1.y * b.y + c1.z * b.z + c1.w * b.w +
                      c2.x * c.x + c2.y * c.y + c2.z * c.z + c2.w * c.w +
                      c3.x * d.x + c3.y * d.y + c3.z * d.z + c3.w * d.w);
    for (int o = 8; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (col == 0) Y[row] = acc;
}

__global__ void __launch_bounds__(256) k_draft_fold_q8a8(const int8_t * __restrict__ Wq, const __half * __restrict__ Ws,
                                                         const int8_t * __restrict__ Xq, const __half * __restrict__ Xs,
                                                         float * __restrict__ Y, int N) {
    __shared__ __align__(16) uint32_t xqs[64];
    __shared__ float xss[8];
    if (threadIdx.x < 64) xqs[threadIdx.x] = reinterpret_cast<const uint32_t *>(Xq)[threadIdx.x];
    if (threadIdx.x < 8) xss[threadIdx.x] = __half2float(Xs[threadIdx.x]);
    __syncthreads();
    const int lane = threadIdx.x & 31, col = lane & 15, sub = lane >> 4;
    const int row = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 2 + sub;
    if (row >= N) return;
    const uint4 v = __ldg(reinterpret_cast<const uint4 *>(Wq + (size_t) row * 256) + col);
    const float sc = __half2float(__ldg(Ws + (size_t) row * 8 + (col >> 1))) * xss[col >> 1];
    const uint4 x = reinterpret_cast<const uint4 *>(xqs)[col];
    int dot = dp4a_s32(v.x, x.x, 0);
    dot = dp4a_s32(v.y, x.y, dot);
    dot = dp4a_s32(v.z, x.z, dot);
    dot = dp4a_s32(v.w, x.w, dot);
    float acc = sc * (float) dot;
    for (int o = 8; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (col == 0) Y[row] = acc;
}

// Q4: 8 lanes/row (1 group of 32 weights per lane) -> 4 rows/warp (32 rows/block).
__global__ void __launch_bounds__(256) k_draft_fold_q4(const uint32_t * __restrict__ Wq, const __half * __restrict__ Ws,
                                                       const float * __restrict__ X, float * __restrict__ Y, int N) {
    __shared__ __align__(16) float xs[256];
    xs[threadIdx.x] = X[threadIdx.x];
    __syncthreads();
    const int lane = threadIdx.x & 31, g = lane & 7, sub = lane >> 3;
    const int row = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 4 + sub;
    if (row >= N) return;
    const uint4 v = __ldg(reinterpret_cast<const uint4 *>(Wq + (size_t) row * 32) + g);
    const float sc = __half2float(__ldg(Ws + (size_t) row * 8 + g));
    const float4 * x4 = reinterpret_cast<const float4 *>(xs) + 8 * g;
    const float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3], x4v = x4[4], x5 = x4[5], x6 = x4[6], x7 = x4[7];
    const float d = dot_u4_f4(v.x & 0x0f0f0f0fu, x0) + dot_u4_f4((v.x >> 4) & 0x0f0f0f0fu, x1) +
                    dot_u4_f4(v.y & 0x0f0f0f0fu, x2) + dot_u4_f4((v.y >> 4) & 0x0f0f0f0fu, x3) +
                    dot_u4_f4(v.z & 0x0f0f0f0fu, x4v) + dot_u4_f4((v.z >> 4) & 0x0f0f0f0fu, x5) +
                    dot_u4_f4(v.w & 0x0f0f0f0fu, x6) + dot_u4_f4((v.w >> 4) & 0x0f0f0f0fu, x7);
    float acc = sc * d;
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (g == 0) Y[row] = acc;
}

__global__ void __launch_bounds__(256) k_draft_fold_q4a8(const uint32_t * __restrict__ Wq, const __half * __restrict__ Ws,
                                                         const int8_t * __restrict__ Xq, const __half * __restrict__ Xs,
                                                         float * __restrict__ Y, int N) {
    __shared__ __align__(16) uint32_t xqs[64];
    __shared__ float xss[8];
    if (threadIdx.x < 64) xqs[threadIdx.x] = reinterpret_cast<const uint32_t *>(Xq)[threadIdx.x];
    if (threadIdx.x < 8) xss[threadIdx.x] = __half2float(Xs[threadIdx.x]);
    __syncthreads();
    const int lane = threadIdx.x & 31, g = lane & 7, sub = lane >> 3;
    const int row = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 4 + sub;
    if (row >= N) return;
    const uint4 v = __ldg(reinterpret_cast<const uint4 *>(Wq + (size_t) row * 32) + g);
    const float sc = __half2float(__ldg(Ws + (size_t) row * 8 + g)) * xss[g];
    const uint4 xa = reinterpret_cast<const uint4 *>(xqs)[2 * g];
    const uint4 xb = reinterpret_cast<const uint4 *>(xqs)[2 * g + 1];
    int dot = dp4a_s32(__vsub4(v.x & 0x0f0f0f0fu, 0x08080808u), xa.x, 0);
    dot = dp4a_s32(__vsub4((v.x >> 4) & 0x0f0f0f0fu, 0x08080808u), xa.y, dot);
    dot = dp4a_s32(__vsub4(v.y & 0x0f0f0f0fu, 0x08080808u), xa.z, dot);
    dot = dp4a_s32(__vsub4((v.y >> 4) & 0x0f0f0f0fu, 0x08080808u), xa.w, dot);
    dot = dp4a_s32(__vsub4(v.z & 0x0f0f0f0fu, 0x08080808u), xb.x, dot);
    dot = dp4a_s32(__vsub4((v.z >> 4) & 0x0f0f0f0fu, 0x08080808u), xb.y, dot);
    dot = dp4a_s32(__vsub4(v.w & 0x0f0f0f0fu, 0x08080808u), xb.z, dot);
    dot = dp4a_s32(__vsub4((v.w >> 4) & 0x0f0f0f0fu, 0x08080808u), xb.w, dot);
    float acc = sc * (float) dot;
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (g == 0) Y[row] = acc;
}

// Compute folded Markov weights directly in register and quantize to Q8/Q4 without keeping BF16 copy.
__global__ void kd_fold_quant(const uint16_t * __restrict__ U, const float * __restrict__ Wh, const float * __restrict__ bh,
                              int8_t * __restrict__ fold_q8, uint32_t * __restrict__ fold_q4, __half * __restrict__ fold_s,
                              float * __restrict__ fold_b) {
    __shared__ float u[2304];
    const size_t v = blockIdx.x;
    for (int i = threadIdx.x; i < 2304; i += blockDim.x) u[i] = __uint_as_float((uint32_t) U[v * 2304 + i] << 16);
    __syncthreads();
    float acc = 0.0f, ab = 0.0f;
    for (int i = 0; i < 2304; ++i) acc += u[i] * Wh[(size_t) i * 256 + threadIdx.x];
    for (int i = threadIdx.x; i < 2304; i += blockDim.x) ab += u[i] * bh[i];
    // block sum for fold_b
    __shared__ float sb[8];
    for (int o = 16; o; o >>= 1) ab += __shfl_xor_sync(0xffffffffu, ab, o);
    if ((threadIdx.x & 31) == 0) sb[threadIdx.x >> 5] = ab;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int w = 0; w < 8; ++w) t += sb[w];
        fold_b[v] = t;
    }
    const int g = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    float amax = fabsf(acc);
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float qmax = fold_q4 ? 7.0f : 127.0f;
    const __half sc = __float2half_rn(amax / qmax);
    const float sf = __half2float(sc);
    const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
    if (lane == 0) fold_s[v * 8 + g] = sc;
    if (fold_q4) {
        const uint32_t qi = (uint32_t) (max(-7, min(7, __float2int_rn(acc * inv))) + 8);
        const uint32_t b = qi | (__shfl_xor_sync(0xffffffffu, qi, 4) << 4);
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, b, 1);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, b, 2);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, b, 3);
        if ((lane & 7) == 0) {
            fold_q4[v * 32 + g * 4 + (lane >> 3)] = (b & 0xffu) | ((b1 & 0xffu) << 8) | ((b2 & 0xffu) << 16) | ((b3 & 0xffu) << 24);
        }
    } else {
        fold_q8[v * 256 + threadIdx.x] = (int8_t) max(-127, min(127, __float2int_rn(acc * inv)));
    }
}
