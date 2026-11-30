#include "ink2_native_lowbit.cuh"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace wmma = nvcuda::wmma;

constexpr int H = 2304, FF = 1152, TOPK = 8, NE = 128;
constexpr float GATE_CAP = 4.0f, UP_CAP = 25.0f;
constexpr int SMALL_T = 8, FM = 64, FN = 64, FKK = 32;
constexpr int TM = 64, TN = 128, TK = 32, TLD = TK + 8;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

__device__ __forceinline__ float bf16lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf16hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ float e4m3_decode(uint32_t v) {
    const int e = (v >> 3) & 15, m = v & 7;
    float r = e == 0 ? (float) m * 0.001953125f : ldexpf(1.0f + (float) m * 0.125f, e - 7);
    if (e == 15 && m == 7) r = __int_as_float(0x7fc00000);
    return (v & 0x80) ? -r : r;
}

__device__ __forceinline__ float e4m3_x16384_alu(uint32_t b) {
    const uint32_t h = ((b & 0x80u) << 8) | ((b & 0x7Fu) << 7);
    return __half2float(*reinterpret_cast<const __half*>(&h)) * 4194304.0f;
}

__device__ __forceinline__ float2 e2m1x2(uint32_t byte) {
    const uint32_t a = (byte & 0xFu) | ((byte & 0xF0u) << 12);
    const uint32_t h = ((a & 0x00080008u) << 12) | ((a & 0x00070007u) << 9);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

__device__ __forceinline__ float2 e4m3x2(uint32_t a) {
    const uint32_t h = ((a & 0x00800080u) << 8) | ((a & 0x007F007Fu) << 7);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

__device__ __forceinline__ float warp_sum(float a) {
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    return a;
}

__device__ __forceinline__ float swiglu1(float g, float u) {
    return (tanhf(g / GATE_CAP) * GATE_CAP) * (1.0f / (1.0f + expf(-g))) * (tanhf(u / UP_CAP) * UP_CAP);
}

// --- Exact copies of ink2_engine.cu kernels ---

template <int R, bool ACT, int WL>
__global__ void __launch_bounds__(128, 8) k_gemv_nvfp4_u2(
    const uint8_t* const* __restrict__ tab, const float* __restrict__ factors,
    const int* __restrict__ ids, const float* __restrict__ x, int x_stride,
    float* __restrict__ y, int N, int K, float* __restrict__ act) {
    const int e = ids[blockIdx.y];
    if (e < 0) return;
    const int row0 = (blockIdx.x * (blockDim.x / WL) + threadIdx.x / WL) * R, lane = threadIdx.x & (WL - 1);
    if (row0 >= N) return;
    const uint8_t* W = tab[e];
    if (!W) return;
    const uint8_t* S = W + (size_t) N * (K / 2);
    const size_t ks = (size_t) K / 16;
    const uint2* w0 = reinterpret_cast<const uint2*>(W);
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) blockIdx.y * x_stride);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
#pragma unroll 1
    for (int i = lane; i < (int) ks; i += WL) {
        uint2 v[R];
        uint8_t sc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t row = min(row0 + r, N - 1);
            v[r] = __ldg(w0 + row * ks + i);
            sc[r] = __ldg(S + row * ks + i);
        }
        const float4 x0 = __ldg(x4 + 4 * i + 0), x1 = __ldg(x4 + 4 * i + 1);
        const float4 x2 = __ldg(x4 + 4 * i + 2), x3 = __ldg(x4 + 4 * i + 3);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 lo = e2m1_half_bytes(v[r].x);
            const float2 p0 = __half22float2(e2m1_half2<0>(lo)), p1 = __half22float2(e2m1_half2<1>(lo));
            const float2 p2 = __half22float2(e2m1_half2<2>(lo)), p3 = __half22float2(e2m1_half2<3>(lo));
            const uint2 hi = e2m1_half_bytes(v[r].y);
            const float2 q0 = __half22float2(e2m1_half2<0>(hi)), q1 = __half22float2(e2m1_half2<1>(hi));
            const float2 q2 = __half22float2(e2m1_half2<2>(hi)), q3 = __half22float2(e2m1_half2<3>(hi));
            const float part = p0.x * x0.x + p0.y * x0.y + p1.x * x0.z + p1.y * x0.w +
                               p2.x * x1.x + p2.y * x1.y + p3.x * x1.z + p3.y * x1.w +
                               q0.x * x2.x + q0.y * x2.y + q1.x * x2.z + q1.y * x2.w +
                               q2.x * x3.x + q2.y * x3.y + q3.x * x3.z + q3.y * x3.w;
            acc[r] += part * e4m3_x16384_alu(sc[r]);
        }
    }
    float t[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float sum = acc[r];
        for (int o = WL / 2; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        t[r] = sum * factors[e];
        if (!ACT && !lane && row0 + r < N) y[(size_t) blockIdx.y * N + row0 + r] = t[r];
    }
    if (ACT && !lane)
#pragma unroll
        for (int r = 0; r < R; r += 2)
            if (row0 + r + 1 < N) act[(size_t) blockIdx.y * (N / 2) + (row0 + r) / 2] = swiglu1(t[r], t[r + 1]);
}

template <int R, bool ACT = false>
__global__ void k_gemv_mxfp8_sel(const uint8_t* const* __restrict__ tab, const int* __restrict__ ids, const float* __restrict__ x, int x_stride,
                                 float* __restrict__ y, int N, int K, float* __restrict__ act = nullptr) {
    const int e = ids[blockIdx.y];
    if (e < 0) return;
    const int row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R, lane = threadIdx.x & 31;
    if (row0 >= N) return;
    const uint8_t* W = tab[e];
    if (!W) return;
    const uint8_t* S = W + (size_t) N * K;
    const uint32_t* w[R];
    const uint8_t* s[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const size_t row = min(row0 + r, N - 1);
        w[r] = reinterpret_cast<const uint32_t*>(W + row * K);
        s[r] = S + row * (K / 32);
    }
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) blockIdx.y * x_stride);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
#pragma unroll 2
    for (int i = lane; i < K / 4; i += 32) {
        uint32_t v[R];
        uint8_t sc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) { v[r] = __ldg(w[r] + i); sc[r] = __ldg(s[r] + (i >> 3)); }
        const float4 a = __ldg(x4 + i);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float2 p01 = e4m3x2((v[r] & 0xffu) | ((v[r] & 0xff00u) << 8));
            const float2 p23 = e4m3x2(((v[r] >> 16) & 0xffu) | ((v[r] & 0xff000000u) >> 8));
            const float part = p01.x * a.x + p01.y * a.y + p23.x * a.z + p23.y * a.w;
            acc[r] += part * exp2f((float) sc[r] - 119.0f);
        }
    }
    float t[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        t[r] = warp_sum(acc[r]);
        if (!ACT && !lane && row0 + r < N) y[(size_t) blockIdx.y * N + row0 + r] = t[r];
    }
    if (ACT && !lane)
#pragma unroll
        for (int r = 0; r < R; r += 2)
            if (row0 + r + 1 < N) act[(size_t) blockIdx.y * (N / 2) + (row0 + r) / 2] = swiglu1(t[r], t[r + 1]);
}

__global__ void kb_moe_plan(const int* __restrict__ ids, int T, int* rows, int* slot, int* tile_e, int* tile_r0,
                            int* ntiles, int* eoff, int* ecnt) {
    __shared__ int cnt[NE], off[NE], cur[NE];
    const int n = T * TOPK;
    for (int e = threadIdx.x; e < NE; e += blockDim.x) { cnt[e] = 0; cur[e] = 0; }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) atomicAdd(&cnt[ids[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int o = 0, nt = 0;
        for (int j = 0; j < NE; ++j) {
            off[j] = o;
            for (int r = 0; r < cnt[j]; r += FM) { tile_e[nt] = j; tile_r0[nt] = o + r; ++nt; }
            o += cnt[j];
        }
        *ntiles = nt;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < NE; e += blockDim.x) { eoff[e] = off[e]; ecnt[e] = cnt[e]; }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int e = ids[i], r = off[e] + atomicAdd(&cur[e], 1);
        rows[r] = i / TOPK;
        slot[i] = r;
    }
}

__global__ void kb_swiglu(const float* gu, float* act, int nr) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) nr * FF) return;
    const size_t k = i / FF, j = i % FF;
    act[i] = swiglu1(gu[k * 2 * FF + 2 * j], gu[k * 2 * FF + 2 * j + 1]);
}

__global__ void kb_swiglu_h(const float* gu, half* act, int nr) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) nr * FF) return;
    const size_t k = i / FF, j = i % FF;
    act[i] = __float2half_rn(swiglu1(gu[k * 2 * FF + 2 * j], gu[k * 2 * FF + 2 * j + 1]));
}

__global__ void kb_gather_h(const float* __restrict__ x, const int* __restrict__ rows, half* __restrict__ ah) {
    const int r = blockIdx.x, src = rows[r];
    for (int k = threadIdx.x * 2; k < H; k += blockDim.x * 2) {
        const float* in = x + (size_t) src * H + k;
        *reinterpret_cast<half2*>(ah + (size_t) r * H + k) = __floats2half2_rn(in[0], in[1]);
    }
}

__global__ void kb_combine(const float* ey, const int* slot, const float* wts, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= H) return;
    float a = 0.0f;
    for (int k = 0; k < TOPK; ++k) {
        const int r = slot ? slot[t * TOPK + k] : t * TOPK + k;
        a += ey[(size_t) r * H + i] * wts[t * TOPK + k];
    }
    out[(size_t) t * H + i] = a;
}

template <bool NV, int R, int TV = SMALL_T, int MINB = 2>
__global__ void __launch_bounds__(256, MINB) k_moe_gemv_grp(
    const float* __restrict__ A, int lda, const int* __restrict__ rows,
    const uint8_t* const* __restrict__ tab, const float* __restrict__ factors,
    const int* __restrict__ tile_e, const int* __restrict__ tile_r0, const int* __restrict__ ntiles,
    const int* __restrict__ eoff, const int* __restrict__ ecnt,
    float* __restrict__ C, int N, int K,
    const uint8_t* resident = nullptr, bool want_hit = false) {
    constexpr int CPW = NV ? 8 : 4;
    __shared__ float e4[256];
    if ((int) blockIdx.y >= *ntiles) return;
    const int e = tile_e[blockIdx.y], r0 = tile_r0[blockIdx.y], nr = min(eoff[e] + ecnt[e] - r0, TV);
    if (resident && (resident[e] != 0) != want_hit) return;
    const uint8_t* W = tab[e];
    if (!W) return;
    const uint8_t* S = W + (size_t) N * (NV ? K / 2 : K);
    if (NV) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) e4[i] = e4m3_decode(i) * 16384.0f;
        __syncthreads();
    }
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
    if (row0 >= N) return;
    const float* xr[TV];
#pragma unroll
    for (int t = 0; t < TV; ++t) xr[t] = A + (size_t) (t < nr ? (rows ? rows[r0 + t] : r0 + t) : 0) * lda;
    const int kw = K / CPW;
    float acc[R][TV];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TV; ++t) acc[r][t] = 0.0f;
#pragma unroll 2
    for (int i = lane; i < kw; i += 32) {
        uint32_t v[R];
        uint8_t sc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t row = row0 + r;
            v[r] = __ldg(reinterpret_cast<const uint32_t*>(W + row * kw * 4) + i);
            sc[r] = NV ? __ldg(S + row * (K / 16) + (i >> 1)) : __ldg(S + row * (K / 32) + (i >> 3));
        }
        if (NV) {
            float wd[R][8], ws[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t vv = v[r];
                const float2 p0 = e2m1x2(vv & 0xff), p1 = e2m1x2((vv >> 8) & 0xff), p2 = e2m1x2((vv >> 16) & 0xff), p3 = e2m1x2(vv >> 24);
                wd[r][0] = p0.x; wd[r][1] = p0.y; wd[r][2] = p1.x; wd[r][3] = p1.y;
                wd[r][4] = p2.x; wd[r][5] = p2.y; wd[r][6] = p3.x; wd[r][7] = p3.y;
                ws[r] = e4[sc[r]];
            }
#pragma unroll
            for (int t = 0; t < TV; ++t) {
                if (t >= nr) break;
                const float4 a = __ldg(reinterpret_cast<const float4*>(xr[t]) + 2 * i),
                             b = __ldg(reinterpret_cast<const float4*>(xr[t]) + 2 * i + 1);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float part = wd[r][0] * a.x + wd[r][1] * a.y + wd[r][2] * a.z + wd[r][3] * a.w + wd[r][4] * b.x +
                                       wd[r][5] * b.y + wd[r][6] * b.z + wd[r][7] * b.w;
                    acc[r][t] += part * ws[r];
                }
            }
        } else {
            float wd[R][4], ws[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t vv = v[r];
                const float2 p01 = e4m3x2((vv & 0xffu) | ((vv & 0xff00u) << 8));
                const float2 p23 = e4m3x2(((vv >> 16) & 0xffu) | ((vv & 0xff000000u) >> 8));
                wd[r][0] = p01.x; wd[r][1] = p01.y; wd[r][2] = p23.x; wd[r][3] = p23.y;
                ws[r] = exp2f((float) sc[r] - 119.0f);
            }
#pragma unroll
            for (int t = 0; t < TV; ++t) {
                if (t >= nr) break;
                const float4 a = __ldg(reinterpret_cast<const float4*>(xr[t]) + i);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float part = wd[r][0] * a.x + wd[r][1] * a.y + wd[r][2] * a.z + wd[r][3] * a.w;
                    acc[r][t] += part * ws[r];
                }
            }
        }
    }
    const float f = NV ? factors[e] : 1.0f;
#pragma unroll
    for (int t = 0; t < TV; ++t) {
        if (t >= nr) break;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float x = warp_sum(acc[r][t]);
            if (!lane) C[(size_t) (r0 + t) * N + row0 + r] = NV ? x * f : x;
        }
    }
}

template <bool NV>
__global__ void __launch_bounds__(256) kb_moe_gemm(const float* __restrict__ A, int lda, const int* __restrict__ rows,
                                                   const uint8_t* const* __restrict__ tab, const float* __restrict__ factors,
                                                   const int* __restrict__ tile_e, const int* __restrict__ tile_r0,
                                                   const int* __restrict__ ntiles, const int* __restrict__ eoff,
                                                   const int* __restrict__ ecnt, float* __restrict__ C, int N, int K) {
    __shared__ __align__(16) float As[FKK][FM + 4], Ws[FKK][FN + 4];
    if ((int) blockIdx.x >= *ntiles) return;
    const int e = tile_e[blockIdx.x], r0 = tile_r0[blockIdx.x], rend = eoff[e] + ecnt[e], n0 = blockIdx.y * FN;
    const uint8_t* W = tab[e];
    if (!W) return;
    const uint8_t* S = W + (size_t) N * (NV ? K / 2 : K);
    const int tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
    const float* asrc[2];
    int arow_l[2], akq[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = tid + 256 * u, row = idx / 8, r = r0 + row;
        arow_l[u] = row; akq[u] = idx % 8;
        asrc[u] = r < rend ? A + (size_t) (rows ? rows[r] : r) * lda + akq[u] * 4 : nullptr;
    }
    const int wn = tid / 4, wq = tid % 4;
    const size_t wrow = (size_t) n0 + wn;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += FKK) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const float4 v = asrc[u] ? *reinterpret_cast<const float4*>(asrc[u] + k0) : make_float4(0, 0, 0, 0);
            const int kk = akq[u] * 4, row = arow_l[u];
            As[kk][row] = v.x; As[kk + 1][row] = v.y; As[kk + 2][row] = v.z; As[kk + 3][row] = v.w;
        }
        const int kc = k0 + wq * 8;
        if (NV) {
            const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(W + wrow * (K / 2) + kc / 2));
            const float sc = e4m3_decode(__ldg(S + wrow * (K / 16) + kc / 16)) * 16384.0f;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float2 p = e2m1x2((v >> (8 * b)) & 0xff);
                Ws[wq * 8 + 2 * b][wn] = p.x * sc; Ws[wq * 8 + 2 * b + 1][wn] = p.y * sc;
            }
        } else {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(W + wrow * K + kc));
            const float sc = exp2f((float) __ldg(S + wrow * (K / 32) + k0 / 32) - 119.0f);
            const uint32_t wd[2] = {v.x, v.y};
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const float2 p01 = e4m3x2((wd[b] & 0xffu) | ((wd[b] & 0xff00u) << 8));
                const float2 p23 = e4m3x2(((wd[b] >> 16) & 0xffu) | ((wd[b] & 0xff000000u) >> 8));
                Ws[wq * 8 + 4 * b][wn] = p01.x * sc; Ws[wq * 8 + 4 * b + 1][wn] = p01.y * sc;
                Ws[wq * 8 + 4 * b + 2][wn] = p23.x * sc; Ws[wq * 8 + 4 * b + 3][wn] = p23.y * sc;
            }
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < FKK; ++kk) {
            const float4 a = *reinterpret_cast<const float4*>(&As[kk][ty * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&Ws[kk][tx * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
        }
        __syncthreads();
    }
    const float f = NV ? factors[e] : 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = r0 + ty * 4 + i;
        if (r < rend)
            *reinterpret_cast<float4*>(C + (size_t) r * N + n0 + tx * 4) =
                make_float4(acc[i][0] * f, acc[i][1] * f, acc[i][2] * f, acc[i][3] * f);
    }
}

template <bool NV, bool PACK = false, int BN = TN, bool FUSED = false>
__global__ void __launch_bounds__(BN * 2) kb_moe_gemm_tc(
    const half* __restrict__ A, int lda, const uint8_t* const* __restrict__ tab, const float* __restrict__ factors,
    const int* __restrict__ tile_e, const int* __restrict__ tile_r0, const int* __restrict__ ntiles,
    const int* __restrict__ eoff, const int* __restrict__ ecnt, float* __restrict__ C, int N, int K) {
    constexpr int NW = BN / 32, NT = BN * 2, LD = BN + 4, AK = 16;
    constexpr int AB = TM * 4 / NT;
    constexpr size_t operand_bytes = (TM + BN) * TLD * sizeof(half);
    constexpr size_t output_bytes = TM * LD * sizeof(float);
    __shared__ __align__(32) unsigned char smraw[operand_bytes > output_bytes ? operand_bytes : output_bytes];
    half* As = reinterpret_cast<half*>(smraw);
    half* Bs = As + TM * TLD;
    float* Cs = reinterpret_cast<float*>(smraw);
    if ((int) blockIdx.x >= *ntiles) return;
    const int e = tile_e[blockIdx.x], r0 = tile_r0[blockIdx.x], rend = eoff[e] + ecnt[e], n0 = blockIdx.y * BN;
    const uint8_t* W = tab[e];
    if (!W) return;
    const uint8_t* S = W + (size_t) N * (NV ? K / 2 : K);
    const int tid = threadIdx.x, warp = tid / 32, wm = warp / NW, wn = warp % NW;
    const half* asrc[AB];
#pragma unroll
    for (int i = 0; i < AB; ++i) {
        const int row = (tid + NT * i) / 4;
        asrc[i] = r0 + row < rend ? A + (size_t) (r0 + row) * lda + (tid % 4) * 8 : nullptr;
    }
    wmma::fragment<wmma::accumulator, 16, 16, AK, float> c[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(c[i][j], 0.0f);
    const bool live[2] = {r0 + wm * 32 < rend, r0 + wm * 32 + 16 < rend};
    uint4 av[AB];
    uint2 wv[2];
    uint8_t sv[2];
    auto gload = [&](int k0) {
#pragma unroll
        for (int i = 0; i < AB; ++i)
            av[i] = asrc[i] ? *reinterpret_cast<const uint4*>(asrc[i] + k0) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + NT * u;
            const size_t wrow = (size_t) n0 + idx / 4;
            const int kc = k0 + (idx % 4) * 8;
            if (NV) {
                wv[u].x = __ldg(reinterpret_cast<const uint32_t*>(W + wrow * (K / 2) + kc / 2));
                sv[u] = __ldg(S + wrow * (K / 16) + kc / 16);
            } else {
                wv[u] = __ldg(reinterpret_cast<const uint2*>(W + wrow * K + kc));
                sv[u] = __ldg(S + wrow * (K / 32) + k0 / 32);
            }
        }
    };
    gload(0);
    for (int k0 = 0; k0 < K; k0 += TK) {
#pragma unroll
        for (int i = 0; i < AB; ++i)
            *reinterpret_cast<uint4*>(As + ((tid + NT * i) / 4) * TLD + (tid % 4) * 8) = av[i];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            half* dst = Bs + ((tid + NT * u) / 4) * TLD + (tid % 4) * 8;
            half2 h[4];
            if constexpr (FUSED && NV) {
                const uint2 lo = e2m1_half_lut_bytes(wv[u].x), hi = e2m1_half_lut_bytes(wv[u].x >> 16);
                const half2 scale = __float2half2_rn(e4m3_scale(sv[u]));
                h[0] = __hmul2(*reinterpret_cast<const half2*>(&lo.x), scale);
                h[1] = __hmul2(*reinterpret_cast<const half2*>(&lo.y), scale);
                h[2] = __hmul2(*reinterpret_cast<const half2*>(&hi.x), scale);
                h[3] = __hmul2(*reinterpret_cast<const half2*>(&hi.y), scale);
            } else if constexpr (FUSED && !NV) {
                const half2 scale = __float2half2_rn(__uint_as_float((sv[u] + 18u) << 23));
                const uint2 lo = e4m3_half_bytes(wv[u].x), hi = e4m3_half_bytes(wv[u].y);
                h[0] = __hmul2(e4m3_half2<0>(lo), scale);
                h[1] = __hmul2(e4m3_half2<1>(lo), scale);
                h[2] = __hmul2(e4m3_half2<0>(hi), scale);
                h[3] = __hmul2(e4m3_half2<1>(hi), scale);
            } else {
                const float sc = NV ? e4m3_decode(sv[u]) * 16384.0f : exp2f((float) sv[u] - 109.0f);
                const uint32_t wd[2] = {wv[u].x, wv[u].y};
                if (NV) {
                    for (int b = 0; b < 4; ++b) {
                        const float2 p = e2m1x2((wd[0] >> (8 * b)) & 0xff);
                        h[b] = __floats2half2_rn(p.x * sc, p.y * sc);
                    }
                } else {
                    for (int b = 0; b < 2; ++b) {
                        const float2 p01 = e4m3x2((wd[b] & 0xffu) | ((wd[b] & 0xff00u) << 8));
                        const float2 p23 = e4m3x2(((wd[b] >> 16) & 0xffu) | ((wd[b] & 0xff000000u) >> 8));
                        h[2 * b] = __floats2half2_rn(p01.x * sc, p01.y * sc);
                        h[2 * b + 1] = __floats2half2_rn(p23.x * sc, p23.y * sc);
                    }
                }
            }
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<uint4*>(h);
        }
        __syncthreads();
        if (k0 + TK < K) gload(k0 + TK);
#pragma unroll
        for (int kk = 0; kk < TK; kk += AK) {
            if (FUSED && !live[0]) continue;
            wmma::fragment<wmma::matrix_a, 16, 16, AK, half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, AK, half, wmma::col_major> b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                if (!FUSED || live[i]) wmma::load_matrix_sync(a[i], As + (wm * 32 + i * 16) * TLD + kk, TLD);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], Bs + (wn * 32 + j * 16) * TLD + kk, TLD);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    if (!FUSED || live[i]) wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            if (!FUSED || live[i]) wmma::store_matrix_sync(Cs + (wm * 32 + i * 16) * LD + wn * 32 + j * 16, c[i][j], LD, wmma::mem_row_major);
    __syncthreads();
    const float f = NV ? factors[e] : 1.0f / 1024.0f;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int idx = tid + NT * u, row = idx / (BN / 4), c4 = idx % (BN / 4), r = r0 + row;
        if (r >= rend) continue;
        const float4 v = *reinterpret_cast<const float4*>(Cs + row * LD + c4 * 4);
        *reinterpret_cast<float4*>(C + (size_t) r * N + n0 + c4 * 4) = make_float4(v.x * f, v.y * f, v.z * f, v.w * f);
    }
}

template <int R>
__global__ void k_gemv_bf16(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N, int K) {
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
    if (row0 >= N) return;
    const size_t ks = (size_t) K / 8;
    const uint4* w0 = reinterpret_cast<const uint4*>(W);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc[R] = {};
#pragma unroll 2
    for (int i = lane; i < K / 8; i += 32) {
        uint4 v[R];
#pragma unroll
        for (int r = 0; r < R; ++r) v[r] = __ldg(w0 + (size_t) min(row0 + r, N - 1) * ks + i);
        const float4 a = __ldg(x4 + 2 * i), b = __ldg(x4 + 2 * i + 1);
#pragma unroll
        for (int r = 0; r < R; ++r)
            acc[r] += bf16lo(v[r].x) * a.x + bf16hi(v[r].x) * a.y + bf16lo(v[r].y) * a.z + bf16hi(v[r].y) * a.w +
                      bf16lo(v[r].z) * b.x + bf16hi(v[r].z) * b.y + bf16lo(v[r].w) * b.z + bf16hi(v[r].w) * b.w;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float t = warp_sum(acc[r]);
        if (!lane && row0 + r < N) y[row0 + r] = t;
    }
}

template <int R, int TV = SMALL_T>
__global__ void __launch_bounds__(256) k_gemv_bf16_multi(const uint16_t* __restrict__ W, const float* __restrict__ X,
                                                         int ldx, float* __restrict__ Y, int ldy, int N, int K, int T) {
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
    if (row0 >= N) return;
    const uint4* w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) w[r] = reinterpret_cast<const uint4*>(W + (size_t) min(row0 + r, N - 1) * K);
    float acc[R][TV];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TV; ++t) acc[r][t] = 0.0f;
#pragma unroll 2
    for (int i = lane; i < K / 8; i += 32) {
        uint4 v[R];
#pragma unroll
        for (int r = 0; r < R; ++r) v[r] = __ldg(w[r] + i);
#pragma unroll
        for (int t = 0; t < TV; ++t) {
            if (t >= T) break;
            const float4* x4 = reinterpret_cast<const float4*>(X + (size_t) t * ldx);
            const float4 a = __ldg(x4 + 2 * i), b = __ldg(x4 + 2 * i + 1);
#pragma unroll
            for (int r = 0; r < R; ++r)
                acc[r][t] += bf16lo(v[r].x) * a.x + bf16hi(v[r].x) * a.y + bf16lo(v[r].y) * a.z + bf16hi(v[r].y) * a.w +
                             bf16lo(v[r].z) * b.x + bf16hi(v[r].z) * b.y + bf16lo(v[r].w) * b.z + bf16hi(v[r].w) * b.w;
        }
    }
#pragma unroll
    for (int t = 0; t < TV; ++t) {
        if (t >= T) break;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float x = warp_sum(acc[r][t]);
            if (!lane && row0 + r < N) Y[(size_t) t * ldy + row0 + r] = x;
        }
    }
}

__global__ void kb_f32_to_f16(const float* x, half* y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(x[i]);
}

template <typename Fn>
void print_attrs(const char* name, Fn fn, int block) {
    cudaFuncAttributes attr{};
    CK(cudaFuncGetAttributes(&attr, fn));
    int active = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, block, 0));
    std::printf("ATTR %-34s regs=%3d smem=%5zuB blk=%3d active_blks_sm=%d occ=%.0f%%\n",
                name, attr.numRegs, attr.sharedSizeBytes, block, active, 100.0 * active * block / 1536.0);
}

template <typename Body>
double bench_us(Body&& body, int warmup = 25, int iters = 150) {
    for (int i = 0; i < warmup; ++i) body();
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) body();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return ms * 1000.0 / iters;
}

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    int memclk = 0;
    CK(cudaDeviceGetAttribute(&memclk, cudaDevAttrMemoryClockRate, 0));
    std::printf("Device: %s SMs=%d peak_mem_GBs~%.1f\n", prop.name, prop.multiProcessorCount,
                2.0 * memclk * (prop.memoryBusWidth / 8) / 1e6);

    print_attrs("k_gemv_nvfp4_u2<2,true,16>", k_gemv_nvfp4_u2<2, true, 16>, 128);
    print_attrs("k_gemv_nvfp4_u2<3,false,8>", k_gemv_nvfp4_u2<3, false, 8>, 128);
    print_attrs("k_gemv_mxfp8_sel<2,true>", k_gemv_mxfp8_sel<2, true>, 256);
    print_attrs("k_gemv_mxfp8_sel<2,false>", k_gemv_mxfp8_sel<2, false>, 256);
    print_attrs("k_moe_gemv_grp<NV=1,R=4,TV=8>", k_moe_gemv_grp<true, 4, 8, 2>, 256);
    print_attrs("k_moe_gemv_grp<NV=1,R=2,TV=8>", k_moe_gemv_grp<true, 2, 8, 2>, 256);
    print_attrs("k_moe_gemv_grp<NV=1,R=4,TV=2>", k_moe_gemv_grp<true, 4, 2, 2>, 256);
    print_attrs("k_moe_gemv_grp<NV=0,R=4,TV=8>", k_moe_gemv_grp<false, 4, 8, 2>, 256);
    print_attrs("k_moe_gemv_grp<NV=0,R=2,TV=8>", k_moe_gemv_grp<false, 2, 8, 2>, 256);
    print_attrs("kb_moe_gemm<NV=1>", kb_moe_gemm<true>, 256);
    print_attrs("kb_moe_gemm<NV=0>", kb_moe_gemm<false>, 256);
    print_attrs("kb_moe_gemm_tc<NV=1,BN=64,FUSED>", kb_moe_gemm_tc<true, true, 64, true>, 128);
    print_attrs("kb_moe_gemm_tc<NV=1,BN=128,BASE>", kb_moe_gemm_tc<true, false, 128, false>, 256);
    print_attrs("kb_moe_gemm_tc<NV=0,BN=64,FUSED>", kb_moe_gemm_tc<false, true, 64, true>, 128);
    print_attrs("k_gemv_bf16<4>", k_gemv_bf16<4>, 128);
    print_attrs("k_gemv_bf16_multi<4,TV=8>", k_gemv_bf16_multi<4, 8>, 256);

    // Allocate 64 NV and 64 MX dummy experts to eliminate artificial L2 aliasing
    constexpr int POOLSZ = 64;
    constexpr size_t NV_A = (size_t) 2 * FF * H / 2 + (size_t) 2 * FF * H / 16;
    constexpr size_t NV_B = (size_t) H * FF / 2 + (size_t) H * FF / 16;
    constexpr size_t MX_A = (size_t) 2 * FF * H + (size_t) 2 * FF * H / 32;
    constexpr size_t MX_B = (size_t) H * FF + (size_t) H * FF / 32;

    uint8_t *pool_nv, *pool_mx;
    CK(cudaMalloc(&pool_nv, (size_t) POOLSZ * (NV_A + NV_B)));
    CK(cudaMalloc(&pool_mx, (size_t) POOLSZ * (MX_A + MX_B)));
    CK(cudaMemset(pool_nv, 0x33, (size_t) POOLSZ * (NV_A + NV_B)));
    CK(cudaMemset(pool_mx, 0x33, (size_t) POOLSZ * (MX_A + MX_B)));

    std::vector<const uint8_t*> htA_nv(NE), htB_nv(NE), htA_mx(NE), htB_mx(NE);
    for (int e = 0; e < NE; ++e) {
        const size_t idx = e % POOLSZ;
        htA_nv[e] = pool_nv + idx * (NV_A + NV_B);
        htB_nv[e] = htA_nv[e] + NV_A;
        htA_mx[e] = pool_mx + idx * (MX_A + MX_B);
        htB_mx[e] = htA_mx[e] + MX_A;
    }
    const uint8_t **tA_nv, **tB_nv, **tA_mx, **tB_mx;
    CK(cudaMalloc(&tA_nv, NE * sizeof(void*))); CK(cudaMalloc(&tB_nv, NE * sizeof(void*)));
    CK(cudaMalloc(&tA_mx, NE * sizeof(void*))); CK(cudaMalloc(&tB_mx, NE * sizeof(void*)));
    CK(cudaMemcpy(tA_nv, htA_nv.data(), NE * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(tB_nv, htB_nv.data(), NE * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(tA_mx, htA_mx.data(), NE * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(tB_mx, htB_mx.data(), NE * sizeof(void*), cudaMemcpyHostToDevice));

    float *factors, *x, *gu, *act, *ey, *moe, *wts;
    half *ah_up, *ah_dn;
    int *ids, *rows, *slot, *tile_e, *tile_r0, *ntiles, *eoff, *ecnt;
    CK(cudaMalloc(&factors, NE * 4)); CK(cudaMemset(factors, 0x3f, NE * 4));
    CK(cudaMalloc(&x, 8 * H * 4)); CK(cudaMalloc(&wts, 8 * TOPK * 4));
    CK(cudaMalloc(&gu, 64 * 2 * FF * 4)); CK(cudaMalloc(&act, 64 * FF * 4));
    CK(cudaMalloc(&ey, 64 * H * 4)); CK(cudaMalloc(&moe, 8 * H * 4));
    CK(cudaMalloc(&ah_up, 64 * H * sizeof(half))); CK(cudaMalloc(&ah_dn, 64 * FF * sizeof(half)));
    CK(cudaMalloc(&ids, 64 * 4)); CK(cudaMalloc(&rows, 64 * 4)); CK(cudaMalloc(&slot, 64 * 4));
    CK(cudaMalloc(&tile_e, 64 * 4)); CK(cudaMalloc(&tile_r0, 64 * 4)); CK(cudaMalloc(&ntiles, 4));
    CK(cudaMalloc(&eoff, NE * 4)); CK(cudaMalloc(&ecnt, NE * 4));

    std::printf("\n=== Fixed U=8 Active Experts, Multiplicity M=1,2,3,4,8 (rows=8*M) ===\n");
    for (int is_nv = 1; is_nv >= 0; --is_nv) {
        const size_t unique_bytes = (is_nv ? (NV_A + NV_B) : (MX_A + MX_B)) * 8;
        std::printf("\n--- %s (8 experts, unique weights = %.2f MB) ---\n", is_nv ? "NVFP4" : "MXFP8", unique_bytes / 1e6);
        for (int M : {1, 2, 3, 4, 8}) {
            const int T = M, nr = 8 * M;
            std::vector<int> h_ids(nr);
            for (int t = 0; t < T; ++t) for (int k = 0; k < TOPK; ++k) h_ids[t * TOPK + k] = k;  // exactly U=8 experts, each mult=M
            CK(cudaMemcpy(ids, h_ids.data(), nr * 4, cudaMemcpyHostToDevice));
            kb_moe_plan<<<1, 128>>>(ids, T, rows, slot, tile_e, tile_r0, ntiles, eoff, ecnt);
            CK(cudaDeviceSynchronize());

            const auto tA = is_nv ? tA_nv : tA_mx;
            const auto tB = is_nv ? tB_nv : tB_mx;

            double t_rep = bench_us([&]() {
                for (int t = 0; t < T; ++t) {
                    if (is_nv) {
                        k_gemv_nvfp4_u2<2, true, 16><<<dim3(2 * FF / 16, TOPK), 128>>>(tA, factors, ids + t * TOPK, x + t * H, 0, gu, 2 * FF, H, act);
                        k_gemv_nvfp4_u2<3, false, 8><<<dim3(H / 48, TOPK), 128>>>(tB, factors, ids + t * TOPK, act, FF, ey + t * TOPK * H, H, FF, nullptr);
                    } else {
                        k_gemv_mxfp8_sel<2, true><<<dim3(2 * FF / 16, TOPK), 256>>>(tA, ids + t * TOPK, x + t * H, 0, gu, 2 * FF, H, act);
                        k_gemv_mxfp8_sel<2, false><<<dim3(H / 16, TOPK), 256>>>(tB, ids + t * TOPK, act, FF, ey + t * TOPK * H, H, FF, nullptr);
                    }
                }
                kb_combine<<<dim3(H / 256, T), 256>>>(ey, nullptr, wts, moe);
            });

            auto run_grp = [&](auto upk, auto dnk, int R) {
                return bench_us([&]() {
                    kb_moe_plan<<<1, 128>>>(ids, T, rows, slot, tile_e, tile_r0, ntiles, eoff, ecnt);
                    upk<<<dim3(2 * FF / (8 * R), nr), 256>>>(x, H, rows, tA, factors, tile_e, tile_r0, ntiles, eoff, ecnt, gu, 2 * FF, H, nullptr, false);
                    kb_swiglu<<<(nr * FF + 255) / 256, 256>>>(gu, act, nr);
                    dnk<<<dim3(H / (8 * R), nr), 256>>>(act, FF, nullptr, tB, factors, tile_e, tile_r0, ntiles, eoff, ecnt, ey, H, FF, nullptr, false);
                    kb_combine<<<dim3(H / 256, T), 256>>>(ey, slot, wts, moe);
                });
            };
            double t_grp_r4 = is_nv ? run_grp(k_moe_gemv_grp<true, 4, 8, 2>, k_moe_gemv_grp<true, 4, 8, 2>, 4)
                                    : run_grp(k_moe_gemv_grp<false, 4, 8, 2>, k_moe_gemv_grp<false, 4, 8, 2>, 4);
            double t_grp_r2 = is_nv ? run_grp(k_moe_gemv_grp<true, 2, 8, 2>, k_moe_gemv_grp<true, 2, 8, 2>, 2)
                                    : run_grp(k_moe_gemv_grp<false, 2, 8, 2>, k_moe_gemv_grp<false, 2, 8, 2>, 2);
            double t_grp_tv2 = (M <= 2) ? (is_nv ? run_grp(k_moe_gemv_grp<true, 4, 2, 2>, k_moe_gemv_grp<true, 4, 2, 2>, 4)
                                                 : run_grp(k_moe_gemv_grp<false, 4, 2, 2>, k_moe_gemv_grp<false, 4, 2, 2>, 4)) : 0.0;

            double t_pf = bench_us([&]() {
                kb_moe_plan<<<1, 128>>>(ids, T, rows, slot, tile_e, tile_r0, ntiles, eoff, ecnt);
                if (is_nv) {
                    kb_moe_gemm<true><<<dim3(nr, 2 * FF / FN), 256>>>(x, H, rows, tA, factors, tile_e, tile_r0, ntiles, eoff, ecnt, gu, 2 * FF, H);
                    kb_swiglu<<<(nr * FF + 255) / 256, 256>>>(gu, act, nr);
                    kb_moe_gemm<true><<<dim3(nr, H / FN), 256>>>(act, FF, nullptr, tB, factors, tile_e, tile_r0, ntiles, eoff, ecnt, ey, H, FF);
                } else {
                    kb_moe_gemm<false><<<dim3(nr, 2 * FF / FN), 256>>>(x, H, rows, tA, factors, tile_e, tile_r0, ntiles, eoff, ecnt, gu, 2 * FF, H);
                    kb_swiglu<<<(nr * FF + 255) / 256, 256>>>(gu, act, nr);
                    kb_moe_gemm<false><<<dim3(nr, H / FN), 256>>>(act, FF, nullptr, tB, factors, tile_e, tile_r0, ntiles, eoff, ecnt, ey, H, FF);
                }
                kb_combine<<<dim3(H / 256, T), 256>>>(ey, slot, wts, moe);
            });

            double t_tc64 = bench_us([&]() {
                kb_moe_plan<<<1, 128>>>(ids, T, rows, slot, tile_e, tile_r0, ntiles, eoff, ecnt);
                kb_gather_h<<<nr, 256>>>(x, rows, ah_up);
                if (is_nv) {
                    kb_moe_gemm_tc<true, true, 64, true><<<dim3(nr, 2 * FF / 64), 128>>>(ah_up, H, tA, factors, tile_e, tile_r0, ntiles, eoff, ecnt, gu, 2 * FF, H);
                    kb_swiglu_h<<<(nr * FF + 255) / 256, 256>>>(gu, ah_dn, nr);
                    kb_moe_gemm_tc<true, true, 64, true><<<dim3(nr, H / 64), 128>>>(ah_dn, FF, tB, factors, tile_e, tile_r0, ntiles, eoff, ecnt, ey, H, FF);
                } else {
                    kb_moe_gemm_tc<false, true, 64, true><<<dim3(nr, 2 * FF / 64), 128>>>(ah_up, H, tA, factors, tile_e, tile_r0, ntiles, eoff, ecnt, gu, 2 * FF, H);
                    kb_swiglu_h<<<(nr * FF + 255) / 256, 256>>>(gu, ah_dn, nr);
                    kb_moe_gemm_tc<false, true, 64, true><<<dim3(nr, H / 64), 128>>>(ah_dn, FF, tB, factors, tile_e, tile_r0, ntiles, eoff, ecnt, ey, H, FF);
                }
                kb_combine<<<dim3(H / 256, T), 256>>>(ey, slot, wts, moe);
            });

            double flops = (double) nr * 2.0 * (2.0 * FF * H + H * FF);
            std::printf("M=%d: rep_decode=%.1fus (phys=%.1fGB/s,log=%.1fGB/s) | grp_r4=%.1fus (log=%.1fGB/s) | grp_r2=%.1fus",
                        M, t_rep, M * unique_bytes / (t_rep * 1e3), unique_bytes / (t_rep * 1e3),
                        t_grp_r4, unique_bytes / (t_grp_r4 * 1e3), t_grp_r2);
            if (M <= 2) std::printf(" | grp_tv2=%.1fus", t_grp_tv2);
            std::printf(" | pf_simt=%.1fus | pf_tc64=%.1fus (%.2f TFLOPS, %.1f%% of 51TF)\n",
                        t_pf, t_tc64, flops / (t_tc64 * 1e6), 100.0 * (flops / (t_tc64 * 1e6)) / 50.9);
        }
    }

    std::printf("\n=== Realistic Multiplicity Distributions (matched to visits.tsv) ===\n");
    struct RealCase { const char* name; int T; int uniq; };
    for (auto rc : std::vector<RealCase>{{"width1 (T=2, U=13)", 2, 13}, {"width3 (T=4, U=19)", 4, 19}, {"width7 (T=8, U=29)", 8, 29}}) {
        const int nr = rc.T * TOPK;
        std::vector<int> h_ids(nr);
        for (int i = 0; i < nr; ++i) h_ids[i] = i % rc.uniq;
        CK(cudaMemcpy(ids, h_ids.data(), nr * 4, cudaMemcpyHostToDevice));
        double t_rep_nv = bench_us([&]() {
            for (int t = 0; t < rc.T; ++t) {
                k_gemv_nvfp4_u2<2, true, 16><<<dim3(2 * FF / 16, TOPK), 128>>>(tA_nv, factors, ids + t * TOPK, x + t * H, 0, gu, 2 * FF, H, act);
                k_gemv_nvfp4_u2<3, false, 8><<<dim3(H / 48, TOPK), 128>>>(tB_nv, factors, ids + t * TOPK, act, FF, ey + t * TOPK * H, H, FF, nullptr);
            }
            kb_combine<<<dim3(H / 256, rc.T), 256>>>(ey, nullptr, wts, moe);
        });
        double t_grp_nv = bench_us([&]() {
            kb_moe_plan<<<1, 128>>>(ids, rc.T, rows, slot, tile_e, tile_r0, ntiles, eoff, ecnt);
            k_moe_gemv_grp<true, 4, 8, 2><<<dim3(2 * FF / 32, nr), 256>>>(x, H, rows, tA_nv, factors, tile_e, tile_r0, ntiles, eoff, ecnt, gu, 2 * FF, H);
            kb_swiglu<<<(nr * FF + 255) / 256, 256>>>(gu, act, nr);
            k_moe_gemv_grp<true, 4, 8, 2><<<dim3(H / 32, nr), 256>>>(act, FF, nullptr, tB_nv, factors, tile_e, tile_r0, ntiles, eoff, ecnt, ey, H, FF);
            kb_combine<<<dim3(H / 256, rc.T), 256>>>(ey, slot, wts, moe);
        });
        double t_tc_nv = bench_us([&]() {
            kb_moe_plan<<<1, 128>>>(ids, rc.T, rows, slot, tile_e, tile_r0, ntiles, eoff, ecnt);
            kb_gather_h<<<nr, 256>>>(x, rows, ah_up);
            kb_moe_gemm_tc<true, true, 64, true><<<dim3(nr, 2 * FF / 64), 128>>>(ah_up, H, tA_nv, factors, tile_e, tile_r0, ntiles, eoff, ecnt, gu, 2 * FF, H);
            kb_swiglu_h<<<(nr * FF + 255) / 256, 256>>>(gu, ah_dn, nr);
            kb_moe_gemm_tc<true, true, 64, true><<<dim3(nr, H / 64), 128>>>(ah_dn, FF, tB_nv, factors, tile_e, tile_r0, ntiles, eoff, ecnt, ey, H, FF);
            kb_combine<<<dim3(H / 256, rc.T), 256>>>(ey, slot, wts, moe);
        });
        const double ubytes = (double) rc.uniq * (NV_A + NV_B);
        std::printf("%-20s NVFP4: rep_decode=%.1fus | grp_r4=%.1fus (log=%.1fGB/s) | tc64=%.1fus (%.2fms/44visits vs %.2fms)\n",
                    rc.name, t_rep_nv, t_grp_nv, ubytes / (t_grp_nv * 1e3), t_tc_nv,
                    44.0 * t_grp_nv / 1e3, 44.0 * t_rep_nv / 1e3);
    }

    std::printf("\n=== Dense BF16: k_gemv_bf16 (repeated) vs k_gemv_bf16_multi vs cublasGemmEx (FP16 TC) ===\n");
    cublasHandle_t cub; cublasCreate(&cub);
    uint16_t *w_bf16; half *w_f16, *x_f16; float *y_dense;
    const int TEST_N = 131072; // large vocab-scale + H=2304 + QKV=7168
    CK(cudaMalloc(&w_bf16, (size_t) TEST_N * H * 2)); CK(cudaMemset(w_bf16, 0x3f, (size_t) TEST_N * H * 2));
    CK(cudaMalloc(&w_f16, (size_t) TEST_N * H * 2));
    CK(cudaMalloc(&x_f16, 8 * H * 2));
    CK(cudaMalloc(&y_dense, (size_t) 8 * TEST_N * 4));
    for (auto shp : std::vector<std::pair<const char*, int>>{{"wo (2304x2304)", 2304}, {"qkv_local (7168x2304)", 7168}, {"unembed (201024x2304 via 131072)", 131072}}) {
        int N = shp.second;
        std::printf("-- %s --\n", shp.first);
        for (int M : {1, 2, 3, 4, 8}) {
            double t_rep = bench_us([&]() {
                for (int t = 0; t < M; ++t) k_gemv_bf16<4><<<(N + 15) / 16, 128>>>(w_bf16, x + t * H, y_dense + t * N, N, H);
            }, 10, 50);
            double t_mul = bench_us([&]() {
                k_gemv_bf16_multi<4, 8><<<(N + 31) / 32, 256>>>(w_bf16, x, H, y_dense, N, N, H, M);
            }, 10, 50);
            float alpha = 1.0f, beta = 0.0f;
            double t_tc = bench_us([&]() {
                kb_f32_to_f16<<<(M * H + 255) / 256, 256>>>(x, x_f16, (size_t) M * H);
                cublasGemmEx(cub, CUBLAS_OP_T, CUBLAS_OP_N, N, M, H, &alpha, w_f16, CUDA_R_16F, H,
                             x_f16, CUDA_R_16F, H, &beta, y_dense, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }, 10, 50);
            const double wbytes = (double) N * H * 2.0;
            std::printf("  M=%d: rep=%.1fus | multi=%.1fus (log=%.1fGB/s) | hgemm_tc=%.1fus (log=%.1fGB/s)\n",
                        M, t_rep, t_mul, wbytes / (t_mul * 1e3), t_tc, wbytes / (t_tc * 1e3));
        }
    }
    return 0;
}
