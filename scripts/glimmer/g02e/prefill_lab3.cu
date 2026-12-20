#include "../g02c/grouped.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cublas_v2.h>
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

// Reorder W for S8 (nibble-interleaved k0..15 with k16..31) in [r16, g, sb=0..3, r=0..15, c=0..1] uint4
// Wait: EVEN BETTER layout for pointer-increment cp.async:
//   w_s8[row_tile_BM, g, sb=0..3, row_in_BM, c=0..1] -- or [r16, g, sb=0..3, rl, c]!
//   Actually with [r16, g, sb, rl, c]: stride between consecutive steps (sb -> sb+1) is ONLY 16*2 = 32 uint4 (512 B)!
//   And between r16 tiles at the same step: kg * 4 * 32 uint4!
//   Even simpler: reorder to [r_block_64, g*4+sb, r_in_64, c=0..1] -> stride per step is CONSTANT 128 uint4 = 2 KiB!!
//   AND EVEN BETTER: pack w_s8 in [g*4+sb, r16, rl, c=0..1] -> OR [r_block_128, step, r, c] -> 100% coalesced sequential DRAM stream!
//   Let's use [step, r16, rl, c] -> NO, each CTA owns r_block, so [r16, step, rl, c] has stride=32 u4 (512 B),
//   just precompute 1 ptr per thread per r16 block! For BM=128 (8 r16s) and 512 threads, each thread loads 1 u4 (0 or 1)!
//   Wait: 1 thread per BM*2/NT_TH loads -> ALWAYS <= 2 pointers per thread, incremented by +32 uint4 per step! ZERO IMAD!!
__global__ void reorder_w_s8_flat(const block * __restrict__ src, uint4 * __restrict__ w_data, half2 * __restrict__ w_meta, int rows, int kg) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * kg) return;
    int row = idx / kg, g = idx % kg;
    const block & b = src[idx];
    w_meta[(row / 32) * kg * 32 + g * 32 + (row & 31)] = b.meta;
    const u32 * sc = b.codes;
    int r16 = row >> 4, rl = row & 15;
#pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
        u32 out[8];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const u32 * c = sc + sb * 8 + h * 4;
            auto pack4 = [](u32 lp, u32 hp) -> u32 {
                u32 l = (lp & 0x000fu) | ((lp & 0x00f0u) << 4) | ((lp & 0x0f00u) << 8) | ((lp & 0xf000u) << 12);
                u32 r = (hp & 0x000fu) | ((hp & 0x00f0u) << 4) | ((hp & 0x0f00u) << 8) | ((hp & 0xf000u) << 12);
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

__global__ void reorder_w_u4_flat(const block * __restrict__ src, uint4 * __restrict__ w_data, half2 * __restrict__ w_meta, int rows, int kg) {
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

// Reorder W directly into 64-row major [r64, step, r, c] so even BM=64/128 loads are ONE sequential stream (stride 128 u4)!
// Wait: [r16, step, rl, c] ALREADY has fixed stride=32 u4 when advancing step -> step+1!
// For BM=64/128, precompute r_ptr = w_data + (r16 * total_sb * 32 + rl * 2 + c)!
// Even cleaner for B: quantize_s8 writes [step, half, col, c] -> stride = 4 * batch uint4 per step!
__global__ void quantize_s8_flat(const float * __restrict__ src, uint4 * __restrict__ b_s8, float2 * __restrict__ b_stat, int batch, int kg) {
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
        int c16 = lane >> 1;
        int sb = c16 >> 1, c = c16 & 1;
        size_t idx = ((size_t(g) * 8 + sb) * batch + col) * 2 + c;
        b_s8[idx] = make_uint4(lo, hi, lo1, hi1);
    }
    if (lane == 0) b_stat[size_t(g) * batch + col] = make_float2(vmax / 127.f, float(sum));
}

__global__ void quantize_u4_flat(const float * __restrict__ src, uint4 * __restrict__ b_hi, uint4 * __restrict__ b_lo,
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
        int c8 = lane >> 2;
        size_t idx = ((size_t(g) * 4 + (c8 >> 1)) * batch + col) * 2 + (c8 & 1);
        b_lo[idx] = make_uint4(l, l1, l2, l3);
        b_hi[idx] = make_uint4(h, h1, h2, h3);
    }
    if (lane == 0) b_stat[size_t(g) * batch + col] = make_float2(vmax / 127.f, float(sum));
}

__device__ __forceinline__ void ldmatrix_x4(u32 & r0, u32 & r1, u32 & r2, u32 & r3, const void * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(unsigned(__cvta_generic_to_shared(p))));
}
__device__ __forceinline__ void cp_async_16(void * s, const void * g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                 "r"(unsigned(__cvta_generic_to_shared(s))), "l"(g) : "memory");
}
__device__ __forceinline__ void mma_s8(int d[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_u4u4(int d[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_u4s4(int d[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int swz(int r, int c) { return c ^ ((r >> 2) & 1); }

// ---------- Pointer-increment ZERO-IMAD S8 GEMM (m16n8k32, STAGES=2/3, optional epilogue ablation!) ----------
template<int BM, int BN, int WMW, int WNW, int STAGES, bool DO_EPI = true>
__global__ void __launch_bounds__(WMW * WNW * 32)
zip_s8_fast(const uint4 * __restrict__ w_data, const half2 * __restrict__ w_meta,
            const uint4 * __restrict__ b_s8, const float2 * __restrict__ b_stat,
            float * __restrict__ y, int kg, int rows, int batch, int stride) {
    constexpr int NT_TH = WMW * WNW * 32;
    constexpr int WM = BM / WMW, WN = BN / WNW;
    constexpr int MT = WM / 16, NT = WN / 8;
    constexpr int NW_LOAD = (BM * 2 + NT_TH - 1) / NT_TH;
    constexpr int NB_LOAD = (BN * 4 + NT_TH - 1) / NT_TH;

    __shared__ uint4 sW[STAGES][BM][2];
    __shared__ uint4 sB[STAGES][2][BN][2];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wy = warp / WNW, wx = warp % WNW;
    const int row0 = blockIdx.x * BM, col0 = blockIdx.y * BN;
    const int r16_base = row0 >> 4;
    const int ar = lane >> 2, sub = lane & 3;
    const int total_sb = kg * 4;
    const u32 mask = 0x0f0f0f0fu;

    // Precompute global pointers & SMEM destinations ONCE outside the loop!
    const uint4 * w_src[NW_LOAD];
    uint4 * w_dst_base[NW_LOAD];
#pragma unroll
    for (int k = 0; k < NW_LOAD; ++k) {
        int i = tid + k * NT_TH;
        int c = i & 1, r = i >> 1;
        w_src[k] = w_data + (size_t(r16_base + (r >> 4)) * total_sb * 16 + (r & 15)) * 2 + c;
        w_dst_base[k] = &sW[0][r][swz(r, c)];
    }
    const uint4 * b_src[NB_LOAD];
    uint4 * b_dst_base[NB_LOAD];
#pragma unroll
    for (int k = 0; k < NB_LOAD; ++k) {
        int i = tid + k * NT_TH;
        int c = i & 1, half = (i >> 1) & 1, n = i >> 2;
        int col = min(batch - 1, col0 + n);
        b_src[k] = b_s8 + (size_t(half) * batch + col) * 2 + c;
        b_dst_base[k] = &sB[0][half][n][swz(n, c)];
    }
    const size_t b_step_stride = size_t(4) * batch; // 2 halves * batch * 2 uint4
    constexpr size_t w_stage_elems = BM * 2;
    constexpr size_t b_stage_elems = 2 * BN * 2;

    // Precompute thread SMEM read offsets (in uint4 units) ONCE!
    const int a_smem_off[MT] = {
        (wy * WM + (lane & 15)) * 2 + swz(wy * WM + (lane & 15), (lane >> 4) & 1),
        (MT > 1 ? (wy * WM + 16 + (lane & 15)) * 2 + swz(wy * WM + 16 + (lane & 15), (lane >> 4) & 1) : 0)
    };
    int b_smem_off[NT / 2];
#pragma unroll
    for (int nt = 0; nt < NT; nt += 2) {
        int n = wx * WN + nt * 8 + (lane & 7) + ((lane >> 4) << 3);
        int c = (lane >> 3) & 1;
        b_smem_off[nt >> 1] = n * 2 + swz(n, c);
    }

    // Precompute epilogue pointers!
    const half2 * meta_ptr[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r = row0 + wy * WM + mt * 16;
        meta_ptr[mt] = w_meta + (r / 32) * kg * 32 + (r & 31) + ar;
    }
    const float2 * stat_ptr0[NT];
    const float2 * stat_ptr1[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        stat_ptr0[nt] = b_stat + min(batch - 1, col0 + wx * WN + nt * 8 + 2 * sub);
        stat_ptr1[nt] = b_stat + min(batch - 1, col0 + wx * WN + nt * 8 + 2 * sub + 1);
    }

    auto issue = [&](int step, int st) {
#pragma unroll
        for (int k = 0; k < NW_LOAD; ++k) {
            if (tid + k * NT_TH < BM * 2) {
                cp_async_16(w_dst_base[k] + st * w_stage_elems, w_src[k]);
                w_src[k] += 32;
            }
        }
#pragma unroll
        for (int k = 0; k < NB_LOAD; ++k) {
            if (tid + k * NT_TH < BN * 4) {
                cp_async_16(b_dst_base[k] + st * b_stage_elems, b_src[k]);
                b_src[k] += b_step_stride;
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float sum[MT][NT][4] = {};
    int d[MT][NT][4] = {};

    // Prologue: prefetch STAGES-1 stages!
    issue(0, 0);
    if constexpr (STAGES >= 3) { if (total_sb > 1) issue(1, 1); }

    for (int g = 0; g < kg; ++g) {
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            int step = g * 4 + sb;
            int st = step % STAGES;
            int pf = step + STAGES - 1;
            if (pf < total_sb) issue(pf, pf % STAGES);
            if (pf < total_sb) {
                if constexpr (STAGES == 3) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                else asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();

            const uint4 * swp = &sW[st][0][0];
            const uint4 * sbp0 = &sB[st][0][0][0];
            const uint4 * sbp1 = &sB[st][1][0][0];
            u32 alo[MT][4], ahi[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                u32 w0, w1, w2, w3;
                ldmatrix_x4(w0, w1, w2, w3, swp + a_smem_off[mt]);
                alo[mt][0] = w0 & mask; alo[mt][1] = w1 & mask; alo[mt][2] = (w0 >> 4) & mask; alo[mt][3] = (w1 >> 4) & mask;
                ahi[mt][0] = w2 & mask; ahi[mt][1] = w3 & mask; ahi[mt][2] = (w2 >> 4) & mask; ahi[mt][3] = (w3 >> 4) & mask;
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt += 2) {
                u32 b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, sbp0 + b_smem_off[nt >> 1]);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma_s8(d[mt][nt + 0], alo[mt][0], alo[mt][1], alo[mt][2], alo[mt][3], b0, b1);
                    mma_s8(d[mt][nt + 1], alo[mt][0], alo[mt][1], alo[mt][2], alo[mt][3], b2, b3);
                }
                ldmatrix_x4(b0, b1, b2, b3, sbp1 + b_smem_off[nt >> 1]);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma_s8(d[mt][nt + 0], ahi[mt][0], ahi[mt][1], ahi[mt][2], ahi[mt][3], b0, b1);
                    mma_s8(d[mt][nt + 1], ahi[mt][0], ahi[mt][1], ahi[mt][2], ahi[mt][3], b2, b3);
                }
            }
            if constexpr (STAGES == 2) __syncthreads();
        }
        if constexpr (DO_EPI) {
            float2 m0[MT], m1[MT];
            float mo0[MT], mo1[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                m0[mt] = __half22float2(meta_ptr[mt][0]);
                m1[mt] = __half22float2(meta_ptr[mt][8]);
                mo0[mt] = m0[mt].x * m0[mt].y;
                mo1[mt] = m1[mt].x * m1[mt].y;
                meta_ptr[mt] += 32;
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                float2 a0 = *stat_ptr0[nt], a1 = *stat_ptr1[nt];
                stat_ptr0[nt] += batch;
                stat_ptr1[nt] += batch;
                float s0 = a0.x, s1 = a1.x;
                float p0 = a0.x * a0.y, p1 = a1.x * a1.y;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    sum[mt][nt][0] += s0 * m0[mt].x * float(d[mt][nt][0]) + mo0[mt] * p0;
                    sum[mt][nt][1] += s1 * m0[mt].x * float(d[mt][nt][1]) + mo0[mt] * p1;
                    sum[mt][nt][2] += s0 * m1[mt].x * float(d[mt][nt][2]) + mo1[mt] * p0;
                    sum[mt][nt][3] += s1 * m1[mt].x * float(d[mt][nt][3]) + mo1[mt] * p1;
                    d[mt][nt][0] = d[mt][nt][1] = d[mt][nt][2] = d[mt][nt][3] = 0;
                }
            }
        }
    }
    if constexpr (!DO_EPI) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[mt][nt][i] = float(d[mt][nt][i]);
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

// ---------- Pointer-increment ZERO-IMAD Dual-Plane U4 GEMM (m16n8k64!) ----------
template<int BM, int BN, int WMW, int WNW, int STAGES, bool DO_EPI = true>
__global__ void __launch_bounds__(WMW * WNW * 32)
zip_u4_fast(const uint4 * __restrict__ w_data, const half2 * __restrict__ w_meta,
            const uint4 * __restrict__ b_hi, const uint4 * __restrict__ b_lo, const float2 * __restrict__ b_stat,
            float * __restrict__ y, int kg, int rows, int batch, int stride) {
    constexpr int NT_TH = WMW * WNW * 32;
    constexpr int WM = BM / WMW, WN = BN / WNW;
    constexpr int MT = WM / 16, NT = WN / 8;
    constexpr int NW_LOAD = (BM * 2 + NT_TH - 1) / NT_TH;
    constexpr int NB_LOAD = (BN * 2 + NT_TH - 1) / NT_TH;

    __shared__ uint4 sW[STAGES][BM][2];
    __shared__ uint4 sBhi[STAGES][BN][2];
    __shared__ uint4 sBlo[STAGES][BN][2];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wy = warp / WNW, wx = warp % WNW;
    const int row0 = blockIdx.x * BM, col0 = blockIdx.y * BN;
    const int r16_base = row0 >> 4;
    const int ar = lane >> 2, sub = lane & 3;
    const int total_sb = kg * 4;

    const uint4 * w_src[NW_LOAD];
    uint4 * w_dst_base[NW_LOAD];
#pragma unroll
    for (int k = 0; k < NW_LOAD; ++k) {
        int i = tid + k * NT_TH;
        int c = i & 1, r = i >> 1;
        w_src[k] = w_data + (size_t(r16_base + (r >> 4)) * total_sb * 16 + (r & 15)) * 2 + c;
        w_dst_base[k] = &sW[0][r][swz(r, c)];
    }
    const uint4 * bhi_src[NB_LOAD], * blo_src[NB_LOAD];
    uint4 * bhi_dst_base[NB_LOAD], * blo_dst_base[NB_LOAD];
#pragma unroll
    for (int k = 0; k < NB_LOAD; ++k) {
        int i = tid + k * NT_TH;
        int c = i & 1, n = i >> 1;
        int col = min(batch - 1, col0 + n);
        size_t off = size_t(col) * 2 + c;
        bhi_src[k] = b_hi + off;
        blo_src[k] = b_lo + off;
        bhi_dst_base[k] = &sBhi[0][n][swz(n, c)];
        blo_dst_base[k] = &sBlo[0][n][swz(n, c)];
    }
    const size_t b_step_stride = size_t(2) * batch;
    constexpr size_t w_stage_elems = BM * 2;
    constexpr size_t b_stage_elems = BN * 2;

    int a_smem_off[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r = wy * WM + mt * 16 + (lane & 15);
        a_smem_off[mt] = r * 2 + swz(r, (lane >> 4) & 1);
    }
    int b_smem_off[NT / 2];
#pragma unroll
    for (int nt = 0; nt < NT; nt += 2) {
        int n = wx * WN + nt * 8 + (lane & 7) + ((lane >> 4) << 3);
        b_smem_off[nt >> 1] = n * 2 + swz(n, (lane >> 3) & 1);
    }
    const half2 * meta_ptr[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r = row0 + wy * WM + mt * 16;
        meta_ptr[mt] = w_meta + (r / 32) * kg * 32 + (r & 31) + ar;
    }
    const float2 * stat_ptr0[NT], * stat_ptr1[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        stat_ptr0[nt] = b_stat + min(batch - 1, col0 + wx * WN + nt * 8 + 2 * sub);
        stat_ptr1[nt] = b_stat + min(batch - 1, col0 + wx * WN + nt * 8 + 2 * sub + 1);
    }

    auto issue = [&](int step, int st) {
#pragma unroll
        for (int k = 0; k < NW_LOAD; ++k) {
            if (tid + k * NT_TH < BM * 2) {
                cp_async_16(w_dst_base[k] + st * w_stage_elems, w_src[k]);
                w_src[k] += 32;
            }
        }
#pragma unroll
        for (int k = 0; k < NB_LOAD; ++k) {
            if (tid + k * NT_TH < BN * 2) {
                cp_async_16(bhi_dst_base[k] + st * b_stage_elems, bhi_src[k]);
                cp_async_16(blo_dst_base[k] + st * b_stage_elems, blo_src[k]);
                bhi_src[k] += b_step_stride;
                blo_src[k] += b_step_stride;
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float sum[MT][NT][4] = {};
    int d_lo[MT][NT][4] = {}, d_hi[MT][NT][4] = {};
    issue(0, 0);
    if constexpr (STAGES >= 3) { if (total_sb > 1) issue(1, 1); }

    for (int g = 0; g < kg; ++g) {
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            int step = g * 4 + sb;
            int st = step % STAGES;
            int pf = step + STAGES - 1;
            if (pf < total_sb) issue(pf, pf % STAGES);
            if (pf < total_sb) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();

            const uint4 * swp = &sW[st][0][0];
            const uint4 * shp = &sBhi[st][0][0];
            const uint4 * slp = &sBlo[st][0][0];
            u32 a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], swp + a_smem_off[mt]);
#pragma unroll
            for (int nt = 0; nt < NT; nt += 2) {
                u32 bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
                ldmatrix_x4(bh0, bh1, bh2, bh3, shp + b_smem_off[nt >> 1]);
                ldmatrix_x4(bl0, bl1, bl2, bl3, slp + b_smem_off[nt >> 1]);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma_u4s4(d_hi[mt][nt + 0], a[mt][0], a[mt][1], a[mt][2], a[mt][3], bh0, bh1);
                    mma_u4u4(d_lo[mt][nt + 0], a[mt][0], a[mt][1], a[mt][2], a[mt][3], bl0, bl1);
                    mma_u4s4(d_hi[mt][nt + 1], a[mt][0], a[mt][1], a[mt][2], a[mt][3], bh2, bh3);
                    mma_u4u4(d_lo[mt][nt + 1], a[mt][0], a[mt][1], a[mt][2], a[mt][3], bl2, bl3);
                }
            }
            if constexpr (STAGES == 2) __syncthreads();
        }
        if constexpr (DO_EPI) {
            float2 m0[MT], m1[MT];
            float mo0[MT], mo1[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                m0[mt] = __half22float2(meta_ptr[mt][0]);
                m1[mt] = __half22float2(meta_ptr[mt][8]);
                mo0[mt] = m0[mt].x * m0[mt].y;
                mo1[mt] = m1[mt].x * m1[mt].y;
                meta_ptr[mt] += 32;
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                float2 a0 = *stat_ptr0[nt], a1 = *stat_ptr1[nt];
                stat_ptr0[nt] += batch;
                stat_ptr1[nt] += batch;
                float s0 = a0.x, s1 = a1.x;
                float p0 = a0.x * a0.y, p1 = a1.x * a1.y;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    sum[mt][nt][0] += s0 * m0[mt].x * float(d_lo[mt][nt][0] + (d_hi[mt][nt][0] << 4)) + mo0[mt] * p0;
                    sum[mt][nt][1] += s1 * m0[mt].x * float(d_lo[mt][nt][1] + (d_hi[mt][nt][1] << 4)) + mo0[mt] * p1;
                    sum[mt][nt][2] += s0 * m1[mt].x * float(d_lo[mt][nt][2] + (d_hi[mt][nt][2] << 4)) + mo1[mt] * p0;
                    sum[mt][nt][3] += s1 * m1[mt].x * float(d_lo[mt][nt][3] + (d_hi[mt][nt][3] << 4)) + mo1[mt] * p1;
                    d_lo[mt][nt][0] = d_lo[mt][nt][1] = d_lo[mt][nt][2] = d_lo[mt][nt][3] = 0;
                    d_hi[mt][nt][0] = d_hi[mt][nt][1] = d_hi[mt][nt][2] = d_hi[mt][nt][3] = 0;
                }
            }
        }
    }
    if constexpr (!DO_EPI) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[mt][nt][i] = float(d_lo[mt][nt][i] + (d_hi[mt][nt][i] << 4));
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

int main(int argc, char ** argv) {
    const int k = argc > 1 ? std::stoi(argv[1]) : 6656;
    const int rows = argc > 2 ? std::stoi(argv[2]) : 19968;
    const int batch = argc > 3 ? std::stoi(argv[3]) : 512;
    const long offset = argc > 4 ? std::stol(argv[4]) : 1474937024L;
    const char * gguf = "/home/zyxciss/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf";
    const int kg = k / 256, count = rows * kg;
    const size_t raw_b = size_t(count) * sizeof(block);
    double flops = 2.0 * double(k) * rows * batch;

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

    // cuBLAS dense s8 ceiling right now!
    {
        cublasHandle_t h; cublasCreate(&h);
        int8_t * dw, * da; CU(cudaMalloc(&dw, size_t(rows) * k)); CU(cudaMalloc(&da, size_t(batch) * k));
        CU(cudaMemset(dw, 1, size_t(rows) * k)); CU(cudaMemset(da, 2, size_t(batch) * k));
        int one = 1, zero = 0;
        double us_cb = bench_us([&] {
            cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, batch, k, &one, dw, CUDA_R_8I, k,
                         da, CUDA_R_8I, k, &zero, y, CUDA_R_32I, rows, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }, 5, 15);
        printf("cuBLAS_dense_s8_CEIL    b=%d us=%.2f tops=%.2f\n", batch, us_cb, flops / (us_cb * 1e6));
        CU(cudaFree(dw)); CU(cudaFree(da)); cublasDestroy(h);
    }

    quantize_groups<false><<<(k * batch + 2047) / 2048, 256>>>(x, q_g256, k * batch / 256, kg);
    double us_g02d = bench_us([&] { group_mm<false>(panel_d, q_g256, y_ref, k, rows, batch, rows, 0); });
    printf("G02D_int8_baseline      b=%d us=%.2f tops=%.2f\n", batch, us_g02d, flops / (us_g02d * 1e6));

    reorder_w_u4_flat<<<(count + 255) / 256, 256>>>(raw_d, w_u4, w_meta, rows, kg);
    reorder_w_s8_flat<<<(count + 255) / 256, 256>>>(raw_d, w_s8, w_meta, rows, kg);
    quantize_u4_flat<<<(batch * kg + 7) / 8, 256>>>(x, b_hi, b_lo, b_stat, batch, kg);
    quantize_s8_flat<<<(batch * kg + 7) / 8, 256>>>(x, b_s8, b_stat, batch, kg);

    std::vector<float> ref(size_t(rows) * batch), got(size_t(rows) * batch);
    CU(cudaMemcpy(ref.data(), y_ref, ref.size() * 4, cudaMemcpyDeviceToHost));

    auto run = [&](const char * lbl, auto fn, auto * kern, int thr, bool chk) {
        int occ = 0; CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, thr, 0));
        CU(cudaMemset(y, 0, size_t(rows) * batch * 4));
        fn(); CU(cudaDeviceSynchronize()); CU(cudaGetLastError());
        double err = 0, den = 0;
        if (chk) {
            CU(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < got.size(); ++i) { double d = got[i] - ref[i]; err += d * d; den += double(ref[i]) * ref[i]; }
        }
        double us = bench_us(fn);
        printf("%-30s occ=%d(%2dw) us=%.2f tops=%.2f xG02D=%.2f nmse=%.3g\n",
               lbl, occ, occ * (thr / 32), us, flops / (us * 1e6), us_g02d / us, chk ? err / std::max(1e-30, den) : -1.0);
    };

    run("S8f_128x64_4x2_st2",  [&] { zip_s8_fast<128, 64, 4, 2, 2, true><<<dim3(rows/128, (batch+63)/64), 256>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_fast<128, 64, 4, 2, 2, true>, 256, true);
    run("S8f_128x64_4x2_st3",  [&] { zip_s8_fast<128, 64, 4, 2, 3, true><<<dim3(rows/128, (batch+63)/64), 256>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_fast<128, 64, 4, 2, 3, true>, 256, true);
    run("S8f_128x128_4x4_st2", [&] { zip_s8_fast<128, 128, 4, 4, 2, true><<<dim3(rows/128, (batch+127)/128), 512>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_fast<128, 128, 4, 4, 2, true>, 512, true);
    run("S8f_128x128_4x2_st2", [&] { zip_s8_fast<128, 128, 4, 2, 2, true><<<dim3(rows/128, (batch+127)/128), 256>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_fast<128, 128, 4, 2, 2, true>, 256, true);
    run("S8f_64x128_2x4_st2",  [&] { zip_s8_fast<64, 128, 2, 4, 2, true><<<dim3(rows/64, (batch+127)/128), 256>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_fast<64, 128, 2, 4, 2, true>, 256, true);
    run("S8f_128x128_4x2_NOEPI", [&] { zip_s8_fast<128, 128, 4, 2, 2, false><<<dim3(rows/128, (batch+127)/128), 256>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_fast<128, 128, 4, 2, 2, false>, 256, false);

    run("U4f_128x64_4x2_st2",  [&] { zip_u4_fast<128, 64, 4, 2, 2, true><<<dim3(rows/128, (batch+63)/64), 256>>>(w_u4, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows); }, zip_u4_fast<128, 64, 4, 2, 2, true>, 256, true);
    run("U4f_128x128_4x4_st2", [&] { zip_u4_fast<128, 128, 4, 4, 2, true><<<dim3(rows/128, (batch+127)/128), 512>>>(w_u4, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows); }, zip_u4_fast<128, 128, 4, 4, 2, true>, 512, true);
    run("U4f_64x128_2x4_st2",  [&] { zip_u4_fast<64, 128, 2, 4, 2, true><<<dim3(rows/64, (batch+127)/128), 256>>>(w_u4, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows); }, zip_u4_fast<64, 128, 2, 4, 2, true>, 256, true);
    run("U4f_128x128_4x4_NOEPI", [&] { zip_u4_fast<128, 128, 4, 4, 2, false><<<dim3(rows/128, (batch+127)/128), 512>>>(w_u4, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows); }, zip_u4_fast<128, 128, 4, 4, 2, false>, 512, false);
    return 0;
}
