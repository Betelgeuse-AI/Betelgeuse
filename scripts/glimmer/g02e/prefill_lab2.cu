#include "../g02c/grouped.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace pairs;

template<class F> static double bench_us(F fn, int warmup = 5, int reps = 21) {
    cudaEvent_t a, b;
    CU(cudaEventCreate(&a)); CU(cudaEventCreate(&b));
    for (int i = 0; i < warmup; ++i) fn();
    CU(cudaDeviceSynchronize());
    std::vector<float> times;
    times.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        CU(cudaEventRecord(a)); fn(); CU(cudaEventRecord(b));
        CU(cudaEventSynchronize(b));
        float ms = 0; CU(cudaEventElapsedTime(&ms, a, b));
        times.push_back(ms * 1000.f);
    }
    CU(cudaEventDestroy(a)); CU(cudaEventDestroy(b));
    std::sort(times.begin(), times.end());
    return times[reps / 2];
}

// ---------- Fixed contiguous layouts (16B-aligned, exact FQ4 codes + original meta) ----------
__global__ void reorder_w_panel(const block * __restrict__ src, uint4 * __restrict__ w_data, half2 * __restrict__ w_meta, int rows, int kg) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * kg) return;
    int row = idx / kg, g = idx % kg;
    const block & b = src[idx];
    w_meta[(row / 32) * kg * 32 + g * 32 + (row & 31)] = b.meta;
    const u32 * sc = b.codes;
    int r16 = row >> 4, rl = row & 15;
#pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
        size_t base = (((size_t(r16) * kg + g) * 4 + sb) * 16 + rl) * 2;
        w_data[base + 0] = make_uint4(sc[sb * 8 + 0], sc[sb * 8 + 1], sc[sb * 8 + 2], sc[sb * 8 + 3]);
        w_data[base + 1] = make_uint4(sc[sb * 8 + 4], sc[sb * 8 + 5], sc[sb * 8 + 6], sc[sb * 8 + 7]);
    }
}

// Fixed quantize_split_256: pair ADJACENT elements (q0,q1), (q2,q3), (q4,q5), (q6,q7)!
__global__ void quantize_split_256(const float * __restrict__ src, uint4 * __restrict__ b_hi, uint4 * __restrict__ b_lo,
                                   float2 * __restrict__ b_stat, int batch, int kg) {
    int id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (id >= batch * kg) return;
    int g = id % kg, col = id / kg;
    const float4 * inp = reinterpret_cast<const float4 *>(src) + id * 64;
    float4 a = inp[lane * 2], b = inp[lane * 2 + 1];
    float vmax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vmax = fmaxf(vmax, fabsf(reinterpret_cast<float *>(&a)[i]));
        vmax = fmaxf(vmax, fabsf(reinterpret_cast<float *>(&b)[i]));
    }
    for (int i = 16; i; i >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(~0u, vmax, i));
    float inv = vmax > 0.f ? 127.f / vmax : 0.f;
    int qs[8]; int acc = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        qs[i]     = __float2int_rn(reinterpret_cast<float *>(&a)[i] * inv);
        qs[i + 4] = __float2int_rn(reinterpret_cast<float *>(&b)[i] * inv);
        acc += qs[i] + qs[i + 4];
    }
    int sum = __reduce_add_sync(~0u, acc);
    u32 l = 0, h = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q0 = qs[2 * i] & 255, q1 = qs[2 * i + 1] & 255;
        l |= u32((q0 & 15) | ((q1 & 15) << 4)) << (8 * i);
        h |= u32(((q0 >> 4) & 15) | (q1 & 0xf0)) << (8 * i);
    }
    u32 l1 = __shfl_down_sync(~0u, l, 1), l2 = __shfl_down_sync(~0u, l, 2), l3 = __shfl_down_sync(~0u, l, 3);
    u32 h1 = __shfl_down_sync(~0u, h, 1), h2 = __shfl_down_sync(~0u, h, 2), h3 = __shfl_down_sync(~0u, h, 3);
    if ((lane & 3) == 0) {
        int chunk8 = lane >> 2;
        int sb = chunk8 >> 1, c = chunk8 & 1;
        size_t idx = ((size_t(g) * 4 + sb) * batch + col) * 2 + c;
        b_lo[idx] = make_uint4(l, l1, l2, l3);
        b_hi[idx] = make_uint4(h, h1, h2, h3);
    }
    if (lane == 0) b_stat[size_t(g) * batch + col] = make_float2(vmax / 127.f, float(sum));
}

// Quantize gs=256 as contiguous signed INT8 (4 uint4 per token per group -> 2 uint4 per K=32 subblock!)
// Wait: 256 s8 = 256 bytes = 16 uint4! Layout: [g, sb=0..7 (k=32), col, c=0..1] uint4 (32 B = 32 s8 per token per sb!)
__global__ void quantize_s8_256(const float * __restrict__ src, uint4 * __restrict__ b_s8, float2 * __restrict__ b_stat, int batch, int kg) {
    int id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (id >= batch * kg) return;
    int g = id % kg, col = id / kg;
    const float4 * inp = reinterpret_cast<const float4 *>(src) + id * 64;
    float4 a = inp[lane * 2], b = inp[lane * 2 + 1];
    float vmax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vmax = fmaxf(vmax, fabsf(reinterpret_cast<float *>(&a)[i]));
        vmax = fmaxf(vmax, fabsf(reinterpret_cast<float *>(&b)[i]));
    }
    for (int i = 16; i; i >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(~0u, vmax, i));
    float inv = vmax > 0.f ? 127.f / vmax : 0.f;
    u32 lo = 0, hi = 0; int acc = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q0 = __float2int_rn(reinterpret_cast<float *>(&a)[i] * inv);
        int q1 = __float2int_rn(reinterpret_cast<float *>(&b)[i] * inv);
        acc += q0 + q1;
        lo |= (q0 & 255u) << (8 * i);
        hi |= (q1 & 255u) << (8 * i);
    }
    int sum = __reduce_add_sync(~0u, acc);
    u32 lo1 = __shfl_down_sync(~0u, lo, 1), hi1 = __shfl_down_sync(~0u, hi, 1);
    if ((lane & 1) == 0) {
        int c16 = lane >> 1; // 0..15 -> 2 chunks per k=32 subblock (sb = c16 >> 1, c = c16 & 1)
        int sb = c16 >> 1, c = c16 & 1;
        size_t idx = ((size_t(g) * 8 + sb) * batch + col) * 2 + c;
        b_s8[idx] = make_uint4(lo, hi, lo1, hi1);
    }
    if (lane == 0) b_stat[size_t(g) * batch + col] = make_float2(vmax / 127.f, float(sum));
}

__device__ __forceinline__ void ldmatrix_x4(u32 & r0, u32 & r1, u32 & r2, u32 & r3, const void * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(unsigned(__cvta_generic_to_shared(p))));
}
__device__ __forceinline__ void ldmatrix_x2(u32 & r0, u32 & r1, const void * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(unsigned(__cvta_generic_to_shared(p))));
}
__device__ __forceinline__ void cp_async_16(void * s, const void * g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                 "r"(unsigned(__cvta_generic_to_shared(s))), "l"(g) : "memory");
}
__device__ __forceinline__ void mma_u4_u4(int d[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_u4_s4(int d[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_s8_s8(int d[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int swz(int r, int c) { return c ^ ((r >> 2) & 1); }

// ---------- Kernel A: Fixed ZipGEMM Dual-Plane INT4 (m16n8k64), tuned tile/occupancy! ----------
// Also supports dynamic SMEM > 48 KiB (up to 96 KiB) for multi-stage!
template<int BM, int BN, int WMW, int WNW>
__global__ void __launch_bounds__(WMW * WNW * 32)
zip_u4_k64(const uint4 * __restrict__ w_data, const half2 * __restrict__ w_meta,
           const uint4 * __restrict__ b_hi, const uint4 * __restrict__ b_lo, const float2 * __restrict__ b_stat,
           float * __restrict__ y, int kg, int rows, int batch, int stride) {
    constexpr int NT_TH = WMW * WNW * 32;
    constexpr int WM = BM / WMW, WN = BN / WNW;
    constexpr int MT = WM / 16, NT = WN / 8;

    __shared__ uint4 sW[2][BM][2];
    __shared__ uint4 sBhi[2][BN][2];
    __shared__ uint4 sBlo[2][BN][2];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wy = warp / WNW, wx = warp % WNW;
    const int row0 = blockIdx.x * BM, col0 = blockIdx.y * BN;
    const int r16_base = row0 >> 4;
    const int ar = lane >> 2, sub = lane & 3;
    const int total_sb = kg * 4;

    float sum[MT][NT][4] = {};

    auto load_stage = [&](int step, int st) {
        int g = step >> 2, sb = step & 3;
#pragma unroll
        for (int i = tid; i < BM * 2; i += NT_TH) {
            int c = i & 1, r = i >> 1;
            size_t wi = (((size_t(r16_base + (r >> 4)) * kg + g) * 4 + sb) * 16 + (r & 15)) * 2 + c;
            cp_async_16(&sW[st][r][swz(r, c)], &w_data[wi]);
        }
#pragma unroll
        for (int i = tid; i < BN * 2; i += NT_TH) {
            int c = i & 1, n = i >> 1;
            int col = min(batch - 1, col0 + n);
            size_t bi = ((size_t(g) * 4 + sb) * batch + col) * 2 + c;
            cp_async_16(&sBhi[st][n][swz(n, c)], &b_hi[bi]);
            cp_async_16(&sBlo[st][n][swz(n, c)], &b_lo[bi]);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    load_stage(0, 0);
    int d_lo[MT][NT][4] = {};
    int d_hi[MT][NT][4] = {};
    for (int step = 0; step < total_sb; ++step) {
        int st = step & 1;
        if (step + 1 < total_sb) load_stage(step + 1, st ^ 1);
        if (step + 1 < total_sb) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        u32 a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r = wy * WM + mt * 16 + (lane & 15);
            int c = (lane >> 4) & 1;
            ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], &sW[st][r][swz(r, c)]);
        }
#pragma unroll
        for (int nt = 0; nt < NT; nt += 2) {
            // FIXED ldmatrix_x4 B order: m0=(cols 0..7, c=0), m1=(cols 0..7, c=1), m2=(cols 8..15, c=0), m3=(cols 8..15, c=1)!
            int n = wx * WN + nt * 8 + (lane & 7) + ((lane >> 4) << 3);
            int c = (lane >> 3) & 1;
            u32 bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
            ldmatrix_x4(bh0, bh1, bh2, bh3, &sBhi[st][n][swz(n, c)]);
            ldmatrix_x4(bl0, bl1, bl2, bl3, &sBlo[st][n][swz(n, c)]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                mma_u4_s4(d_hi[mt][nt + 0], a[mt][0], a[mt][1], a[mt][2], a[mt][3], bh0, bh1);
                mma_u4_u4(d_lo[mt][nt + 0], a[mt][0], a[mt][1], a[mt][2], a[mt][3], bl0, bl1);
                mma_u4_s4(d_hi[mt][nt + 1], a[mt][0], a[mt][1], a[mt][2], a[mt][3], bh2, bh3);
                mma_u4_u4(d_lo[mt][nt + 1], a[mt][0], a[mt][1], a[mt][2], a[mt][3], bl2, bl3);
            }
        }
        if ((step & 3) == 3) {
            int g = step >> 2;
            half2 meta_m[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r = row0 + wy * WM + mt * 16;
                const half2 * mp = w_meta + (r / 32) * kg * 32 + g * 32 + (r & 31);
                meta_m[mt][0] = mp[ar]; meta_m[mt][1] = mp[ar + 8];
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int c0 = min(batch - 1, col0 + wx * WN + nt * 8 + 2 * sub);
                int c1 = min(batch - 1, col0 + wx * WN + nt * 8 + 2 * sub + 1);
                float2 a0 = b_stat[size_t(g) * batch + c0], a1 = b_stat[size_t(g) * batch + c1];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    float2 m0 = __half22float2(meta_m[mt][0]), m1 = __half22float2(meta_m[mt][1]);
                    sum[mt][nt][0] += m0.x * a0.x * (float(d_lo[mt][nt][0] + (d_hi[mt][nt][0] << 4)) + m0.y * a0.y);
                    sum[mt][nt][1] += m0.x * a1.x * (float(d_lo[mt][nt][1] + (d_hi[mt][nt][1] << 4)) + m0.y * a1.y);
                    sum[mt][nt][2] += m1.x * a0.x * (float(d_lo[mt][nt][2] + (d_hi[mt][nt][2] << 4)) + m1.y * a0.y);
                    sum[mt][nt][3] += m1.x * a1.x * (float(d_lo[mt][nt][3] + (d_hi[mt][nt][3] << 4)) + m1.y * a1.y);
                    d_lo[mt][nt][0] = d_lo[mt][nt][1] = d_lo[mt][nt][2] = d_lo[mt][nt][3] = 0;
                    d_hi[mt][nt][0] = d_hi[mt][nt][1] = d_hi[mt][nt][2] = d_hi[mt][nt][3] = 0;
                }
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r0 = row0 + wy * WM + mt * 16 + ar;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int j0 = col0 + wx * WN + nt * 8 + 2 * sub, j1 = j0 + 1;
            if (j0 < batch) { y[size_t(j0) * stride + r0] = sum[mt][nt][0]; y[size_t(j0) * stride + r0 + 8] = sum[mt][nt][2]; }
            if (j1 < batch) { y[size_t(j1) * stride + r0] = sum[mt][nt][1]; y[size_t(j1) * stride + r0 + 8] = sum[mt][nt][3]; }
        }
    }
}

// ---------- Kernel B: SMEM + ldmatrix INT8 (m16n8k32.s8.s8) with SINGLE accumulator & HALF the SMEM!! ----------
// Loads W (4-bit!) ONCE per K=64 (2 k=32 subblocks!), unpacks u4 -> s8 in regs on idle INT32 pipe!
// SMEM at BM=128, BN=128: sW = 8K, sB = 16K (for K=64!) -> 24K/stage -> 48K double-buffered!
// AND ONLY 1 accumulator d[MT][NT][4] (HALF the registers of dual-plane INT4!) -> 2-3x HIGHER OCCUPANCY!!
// WAIT: with 2-stage K=64 (BM=64, BN=128, 2x4 warps -> WM=32, WN=32 -> 32 d + 32 sum = 64 regs -> <=96 regs -> 2-3 CTAs/SM!!)
template<int BM, int BN, int WMW, int WNW, int STAGES = 2>
__global__ void __launch_bounds__(WMW * WNW * 32)
zip_s8_k64(const uint4 * __restrict__ w_data, const half2 * __restrict__ w_meta,
           const uint4 * __restrict__ b_s8, const float2 * __restrict__ b_stat,
           float * __restrict__ y, int kg, int rows, int batch, int stride) {
    constexpr int NT_TH = WMW * WNW * 32;
    constexpr int WM = BM / WMW, WN = BN / WNW;
    constexpr int MT = WM / 16, NT = WN / 8;

    // For K=64: W is BM x 32 B = BM * 2 uint4!
    // B (s8) is BN x 64 B = BN * 4 uint4 = 2 subblocks (k=0..31 and k=32..63) of BN * 2 uint4!
    __shared__ uint4 sW[STAGES][BM][2];
    __shared__ uint4 sB[STAGES][2][BN][2]; // [stage][k32_half][col][c=0..1]

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wy = warp / WNW, wx = warp % WNW;
    const int row0 = blockIdx.x * BM, col0 = blockIdx.y * BN;
    const int r16_base = row0 >> 4;
    const int ar = lane >> 2, sub = lane & 3;
    const int total_sb = kg * 4;
    const u32 mask = 0x0f0f0f0fu;

    float sum[MT][NT][4] = {};

    auto load_stage = [&](int step, int st) {
        int g = step >> 2, sb = step & 3;
#pragma unroll
        for (int i = tid; i < BM * 2; i += NT_TH) {
            int c = i & 1, r = i >> 1;
            size_t wi = (((size_t(r16_base + (r >> 4)) * kg + g) * 4 + sb) * 16 + (r & 15)) * 2 + c;
            cp_async_16(&sW[st][r][swz(r, c)], &w_data[wi]);
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += NT_TH) {
            int c = i & 1;
            int half = (i >> 1) & 1;
            int n = i >> 2;
            int col = min(batch - 1, col0 + n);
            size_t bi = ((size_t(g) * 8 + sb * 2 + half) * batch + col) * 2 + c;
            cp_async_16(&sB[st][half][n][swz(n, c)], &b_s8[bi]);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < total_sb) load_stage(s, s);
    }
    int d[MT][NT][4] = {};
    for (int step = 0; step < total_sb; ++step) {
        int st = step % STAGES;
        int pf = step + STAGES - 1;
        if (pf < total_sb) load_stage(pf, pf % STAGES);
        if (step + 1 < total_sb) {
            if constexpr (STAGES == 3) {
                if (step + 2 < total_sb) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            }
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        // Load A (packed u4!) -> unpack to 2 sets of s8 fragments: half0 (low nib) and half1 (high nib)!
        // Note: w_data has 8 consecutive nibbles (k=0..7) per u32: EVEN nibbles (0,2,4,6) in lo, ODD (1,3,5,7) in hi!
        // WAIT: in b_s8, k=0,1,2,3 are bytes 0..3 of b0, k=4,5,6,7 are bytes 0..3 of b1!
        // So unpack w u32 [n7 n6 n5 n4 n3 n2 n1 n0] into:
        //   lo_u32 = [n3 n2 n1 n0] = __byte_perm(w&mask, (w>>4)&mask, 0x5140)!
        //   hi_u32 = [n7 n6 n5 n4] = __byte_perm(w&mask, (w>>4)&mask, 0x7362)!
        // **ONLY 2 __byte_perm PER u32!!**
        u32 alo[MT][4], ahi[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r = wy * WM + mt * 16 + (lane & 15);
            int c = (lane >> 4) & 1;
            u32 w0, w1, w2, w3;
            ldmatrix_x4(w0, w1, w2, w3, &sW[st][r][swz(r, c)]);
            // w0=(row 0..7, k=0..31), w1=(row 8..15, k=0..31), w2=(row 0..7, k=32..63), w3=(row 8..15, k=32..63)
            // For k32_half=0 (using w0, w1):
            //   a0=(row 0..7, k=0..15)  = lo of w0
            //   a1=(row 8..15, k=0..15) = lo of w1
            //   a2=(row 0..7, k=16..31) = hi of w0
            //   a3=(row 8..15, k=16..31)= hi of w1
            // Let's check exact byte positions inside w0 (from ldmatrix_x4 on row-major 32B):
            //   thread lane has 4 bytes = k=[sub*8 .. sub*8+7] -> 8 nibbles!
            //   SO lo_w0 = k=[sub*8 .. sub*8+3] (first 16 weights across sub=0..3? NO: s8 m16n8k32 needs k=[sub*4..sub*4+3] for a0 and k=[16+sub*4..16+sub*4+3] for a2!).
            //   Aha! w0 holds k=[sub*8..sub*8+7] while s8 m16n8k32 wants k=[sub*4..sub*4+3] ->
            //   If we unpack u4 -> s8 in PANEL (or use nibble-interleaved W like G02-D's decode<false,true>!),
            //   it's 0 __byte_perm - JUST `w & mask` and `(w >> 4) & mask`!!
            u32 v0 = w0 & mask, u0 = (w0 >> 4) & mask;
            u32 v1 = w1 & mask, u1 = (w1 >> 4) & mask;
            u32 v2 = w2 & mask, u2 = (w2 >> 4) & mask;
            u32 v3 = w3 & mask, u3 = (w3 >> 4) & mask;
            alo[mt][0] = v0; alo[mt][1] = v1; alo[mt][2] = u0; alo[mt][3] = u1;
            ahi[mt][0] = v2; ahi[mt][1] = v3; ahi[mt][2] = u2; ahi[mt][3] = u3;
        }
#pragma unroll
        for (int nt = 0; nt < NT; nt += 2) {
            int n = wx * WN + nt * 8 + (lane & 7) + ((lane >> 4) << 3);
            int c = (lane >> 3) & 1;
            u32 b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &sB[st][0][n][swz(n, c)]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                mma_s8_s8(d[mt][nt + 0], alo[mt][0], alo[mt][1], alo[mt][2], alo[mt][3], b0, b1);
                mma_s8_s8(d[mt][nt + 1], alo[mt][0], alo[mt][1], alo[mt][2], alo[mt][3], b2, b3);
            }
            ldmatrix_x4(b0, b1, b2, b3, &sB[st][1][n][swz(n, c)]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                mma_s8_s8(d[mt][nt + 0], ahi[mt][0], ahi[mt][1], ahi[mt][2], ahi[mt][3], b0, b1);
                mma_s8_s8(d[mt][nt + 1], ahi[mt][0], ahi[mt][1], ahi[mt][2], ahi[mt][3], b2, b3);
            }
        }
        if ((step & 3) == 3) {
            int g = step >> 2;
            half2 meta_m[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r = row0 + wy * WM + mt * 16;
                const half2 * mp = w_meta + (r / 32) * kg * 32 + g * 32 + (r & 31);
                meta_m[mt][0] = mp[ar]; meta_m[mt][1] = mp[ar + 8];
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int c0 = min(batch - 1, col0 + wx * WN + nt * 8 + 2 * sub);
                int c1 = min(batch - 1, col0 + wx * WN + nt * 8 + 2 * sub + 1);
                float2 a0 = b_stat[size_t(g) * batch + c0], a1 = b_stat[size_t(g) * batch + c1];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    float2 m0 = __half22float2(meta_m[mt][0]), m1 = __half22float2(meta_m[mt][1]);
                    sum[mt][nt][0] += m0.x * a0.x * (float(d[mt][nt][0]) + m0.y * a0.y);
                    sum[mt][nt][1] += m0.x * a1.x * (float(d[mt][nt][1]) + m0.y * a1.y);
                    sum[mt][nt][2] += m1.x * a0.x * (float(d[mt][nt][2]) + m1.y * a0.y);
                    sum[mt][nt][3] += m1.x * a1.x * (float(d[mt][nt][3]) + m1.y * a1.y);
                    d[mt][nt][0] = d[mt][nt][1] = d[mt][nt][2] = d[mt][nt][3] = 0;
                }
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r0 = row0 + wy * WM + mt * 16 + ar;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int j0 = col0 + wx * WN + nt * 8 + 2 * sub, j1 = j0 + 1;
            if (j0 < batch) { y[size_t(j0) * stride + r0] = sum[mt][nt][0]; y[size_t(j0) * stride + r0 + 8] = sum[mt][nt][2]; }
            if (j1 < batch) { y[size_t(j1) * stride + r0] = sum[mt][nt][1]; y[size_t(j1) * stride + r0 + 8] = sum[mt][nt][3]; }
        }
    }
}

// Reorder W panel with nibble-interleaving for zip_s8_k64: each k=32 half holds byte b = (q_lo[b] | (q_hi[b]<<4))
// matching quantize_s8_256 where k=0..15 and k=16..31 are paired! (0 extra runtime ops!)
__global__ void reorder_w_s8(const block * __restrict__ src, uint4 * __restrict__ w_data, half2 * __restrict__ w_meta, int rows, int kg) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * kg) return;
    int row = idx / kg, g = idx % kg;
    const block & b = src[idx];
    w_meta[(row / 32) * kg * 32 + g * 32 + (row & 31)] = b.meta;
    const u32 * sc = b.codes;
    int r16 = row >> 4, rl = row & 15;
    // b.codes[0..31]: 32 u32 = 256 nibbles. For each k32 block (8 total): 4 u32 = 32 nibbles:
    //   want word[i] (i=0..3) = lo_nibs(k=4*i..4*i+3) | (hi_nibs(k=16+4*i..16+4*i+3) << 4)
#pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
        u32 out[8];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const u32 * c = sc + sb * 8 + h * 4;
            // c[0..1] = k 0..15, c[2..3] = k 16..31
            // Pack each 8-nibble pair into 4 bytes (lo=first 4, hi=next 4):
            auto pack4 = [](u32 lo_pair, u32 hi_pair) -> u32 {
                // lo_pair has 4 nibs in [15:0], hi_pair has 4 nibs in [15:0]
                u32 l = (lo_pair & 0x000fu) | ((lo_pair & 0x00f0u) << 4) | ((lo_pair & 0x0f00u) << 8) | ((lo_pair & 0xf000u) << 12);
                u32 r = (hi_pair & 0x000fu) | ((hi_pair & 0x00f0u) << 4) | ((hi_pair & 0x0f00u) << 8) | ((hi_pair & 0xf000u) << 12);
                return l | (r << 4);
            };
            out[h * 4 + 0] = pack4(c[0] & 65535u, c[2] & 65535u);
            out[h * 4 + 1] = pack4(c[0] >> 16,    c[2] >> 16);
            out[h * 4 + 2] = pack4(c[1] & 65535u, c[3] & 65535u);
            out[h * 4 + 3] = pack4(c[1] >> 16,    c[3] >> 16);
        }
        size_t base = (((size_t(r16) * kg + g) * 4 + sb) * 16 + rl) * 2;
        w_data[base + 0] = make_uint4(out[0], out[1], out[2], out[3]);
        w_data[base + 1] = make_uint4(out[4], out[5], out[6], out[7]);
    }
}

int main(int argc, char ** argv) {
    const char * gguf = argc > 1 ? argv[1] : "/home/zyxciss/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf";
    const long offset = argc > 2 ? std::stol(argv[2]) : 1474937024L;
    const int k = argc > 3 ? std::stoi(argv[3]) : 6656;
    const int rows = argc > 4 ? std::stoi(argv[4]) : 19968;
    const int batch = argc > 5 ? std::stoi(argv[5]) : 512;
    const int kg = k / 256, count = rows * kg;
    const size_t raw_b = size_t(count) * sizeof(block);

    block * host; CU(cudaMallocHost(&host, raw_b));
    FILE * f = fopen(gguf, "rb");
    if (!f || fseek(f, offset, SEEK_SET) || fread(host, 1, raw_b, f) != raw_b) return 1;
    fclose(f);

    block * raw_d, * panel_d; u32 * packed_buf, * cursor;
    float * x, * y, * y_ref; uint4 * q_g256, * w_u4, * w_s8, * b_hi, * b_lo, * b_s8;
    half2 * w_meta; float2 * b_stat;

    CU(cudaMalloc(&raw_d, raw_b)); CU(cudaMalloc(&panel_d, raw_b));
    CU(cudaMalloc(&packed_buf, size_t(count / 32) * (1 + header + max_words) * 4));
    CU(cudaMalloc(&cursor, 4));
    CU(cudaMalloc(&x, size_t(k) * batch * 4));
    CU(cudaMalloc(&y, size_t(rows) * batch * 4));
    CU(cudaMalloc(&y_ref, size_t(rows) * batch * 4));
    CU(cudaMalloc(&q_g256, size_t(batch) * kg * 16 * 16 + size_t(batch) * kg * 8));
    CU(cudaMalloc(&w_u4, size_t(rows) * kg * 128));
    CU(cudaMalloc(&w_s8, size_t(rows) * kg * 128));
    CU(cudaMalloc(&w_meta, size_t(rows) * kg * 4));
    CU(cudaMalloc(&b_hi, size_t(batch) * kg * 128));
    CU(cudaMalloc(&b_lo, size_t(batch) * kg * 128));
    CU(cudaMalloc(&b_s8, size_t(batch) * kg * 256));
    CU(cudaMalloc(&b_stat, size_t(batch) * kg * 8));

    CU(cudaMemcpy(raw_d, host, raw_b, cudaMemcpyHostToDevice));
    init(); encode(raw_d, packed_buf, count, cursor, k);
    unpack<true>(packed_buf, panel_d, 0, count, k, 0);

    std::vector<float> h_x(size_t(k) * batch);
    for (int c = 0; c < batch; ++c)
        for (int i = 0; i < k; ++i)
            h_x[size_t(c) * k + i] = sinf(i * 0.007f + c * 0.13f) * (1 + ((i + c * 7) % 73));
    CU(cudaMemcpy(x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    quantize_groups<false><<<(k * batch + 2047) / 2048, 256>>>(x, q_g256, k * batch / 256, kg);
    double us_g02d = bench_us([&] { group_mm<false>(panel_d, q_g256, y_ref, k, rows, batch, rows, 0); });
    double flops = 2.0 * double(k) * rows * batch;
    printf("G02D_int8_baseline      b=%d us=%.2f tops=%.2f\n", batch, us_g02d, flops / (us_g02d * 1e6));

    reorder_w_panel<<<(count + 255) / 256, 256>>>(raw_d, w_u4, w_meta, rows, kg);
    reorder_w_s8<<<(count + 255) / 256, 256>>>(raw_d, w_s8, w_meta, rows, kg);
    double us_qsp = bench_us([&] { quantize_split_256<<<(batch * kg + 7) / 8, 256>>>(x, b_hi, b_lo, b_stat, batch, kg); });
    double us_qs8 = bench_us([&] { quantize_s8_256<<<(batch * kg + 7) / 8, 256>>>(x, b_s8, b_stat, batch, kg); });
    printf("quantize_split_us=%.2f quantize_s8_us=%.2f\n", us_qsp, us_qs8);

    std::vector<float> ref(size_t(rows) * batch), got(size_t(rows) * batch);
    CU(cudaMemcpy(ref.data(), y_ref, ref.size() * 4, cudaMemcpyDeviceToHost));

    auto check = [&](const char * lbl, auto fn, auto * occ_fn, int thr) {
        int occ = 0; CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, occ_fn, thr, 0));
        CU(cudaMemset(y, 0, size_t(rows) * batch * 4));
        fn(); CU(cudaDeviceSynchronize()); CU(cudaGetLastError());
        CU(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0, den = 0; float maxd = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            double d = got[i] - ref[i]; err += d * d; den += double(ref[i]) * ref[i]; maxd = fmaxf(maxd, fabsf(float(d)));
        }
        double us = bench_us(fn);
        printf("%-28s occ=%d(%2dw) us=%.2f tops=%.2f xG02D=%.2f nmse=%.3g maxd=%.3g\n",
               lbl, occ, occ * (thr / 32), us, flops / (us * 1e6), us_g02d / us, err / std::max(1e-30, den), maxd);
    };

    // Dual-plane INT4 (m16n8k64):
    quantize_split_256<<<(batch * kg + 7) / 8, 256>>>(x, b_hi, b_lo, b_stat, batch, kg);
    check("U4_64x128_2x4", [&] { zip_u4_k64<64, 128, 2, 4><<<dim3(rows/64, (batch+127)/128), 256>>>(w_u4, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows); }, zip_u4_k64<64, 128, 2, 4>, 256);
    check("U4_64x64_2x2",  [&] { zip_u4_k64<64, 64, 2, 2><<<dim3(rows/64, (batch+63)/64), 128>>>(w_u4, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows); }, zip_u4_k64<64, 64, 2, 2>, 128);
    check("U4_64x64_2x4",  [&] { zip_u4_k64<64, 64, 2, 4><<<dim3(rows/64, (batch+63)/64), 256>>>(w_u4, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows); }, zip_u4_k64<64, 64, 2, 4>, 256);
    check("U4_128x64_4x4", [&] { zip_u4_k64<128, 64, 4, 4><<<dim3(rows/128, (batch+63)/64), 512>>>(w_u4, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows); }, zip_u4_k64<128, 64, 4, 4>, 512);
    check("U4_64x128_4x2", [&] { zip_u4_k64<64, 128, 4, 2><<<dim3(rows/64, (batch+127)/128), 256>>>(w_u4, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows); }, zip_u4_k64<64, 128, 4, 2>, 256);
    check("U4_128x64_4x2", [&] { zip_u4_k64<128, 64, 4, 2><<<dim3(rows/128, (batch+63)/64), 256>>>(w_u4, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows); }, zip_u4_k64<128, 64, 4, 2>, 256);

    // Single-acc INT8 (m16n8k32, SMEM + ldmatrix, ZERO bit-plane overhead!):
    quantize_s8_256<<<(batch * kg + 7) / 8, 256>>>(x, b_s8, b_stat, batch, kg);
    check("S8_64x64_2x2_st2",  [&] { zip_s8_k64<64, 64, 2, 2, 2><<<dim3(rows/64, (batch+63)/64), 128>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_k64<64, 64, 2, 2, 2>, 128);
    check("S8_64x128_2x4_st2", [&] { zip_s8_k64<64, 128, 2, 4, 2><<<dim3(rows/64, (batch+127)/128), 256>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_k64<64, 128, 2, 4, 2>, 256);
    check("S8_64x128_4x2_st2", [&] { zip_s8_k64<64, 128, 4, 2, 2><<<dim3(rows/64, (batch+127)/128), 256>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_k64<64, 128, 4, 2, 2>, 256);
    check("S8_128x64_4x2_st2", [&] { zip_s8_k64<128, 64, 4, 2, 2><<<dim3(rows/128, (batch+63)/64), 256>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_k64<128, 64, 4, 2, 2>, 256);
    check("S8_64x64_2x4_st2",  [&] { zip_s8_k64<64, 64, 2, 4, 2><<<dim3(rows/64, (batch+63)/64), 256>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_k64<64, 64, 2, 4, 2>, 256);
    check("S8_128x64_4x4_st2", [&] { zip_s8_k64<128, 64, 4, 4, 2><<<dim3(rows/128, (batch+63)/64), 512>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_k64<128, 64, 4, 4, 2>, 512);
    check("S8_64x128_2x4_st3", [&] { zip_s8_k64<64, 128, 2, 4, 3><<<dim3(rows/64, (batch+127)/128), 256>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_k64<64, 128, 2, 4, 3>, 256);
    return 0;
}
