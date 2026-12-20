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

// Reorder W for S8 (nibble-interleaved k0..15 with k16..31) + separate w_d (scale) and w_do (scale*offset)!
// Wait: keep original half2 w_meta untouched for lossless exactness; compute w_d/w_do in registers OR store fp16 d and fp32 d*o.
// Even better: NO extra memory -> store half2 w_meta[r16*2 -> r32, g, 32] verbatim (exact original bits!)!
// Wait: reorder_w_s8_flat already stores [r32, g, 32] half2!
__global__ void reorder_w_s8_flat(const block * __restrict__ src, uint4 * __restrict__ w_data,
                                  half2 * __restrict__ w_meta, int rows, int kg) {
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

// Quantize gs=256 signed INT8 + store separate b_dx[g, col] (float) and b_vx[g, col] = d_x * sum_q (float)!
__global__ void quantize_s8_splitstat(const float * __restrict__ src, uint4 * __restrict__ b_s8,
                                      float * __restrict__ b_dx, float * __restrict__ b_vx, int batch, int kg) {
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
        size_t idx = ((size_t(g) * 8 + (c16 >> 1)) * batch + col) * 2 + (c16 & 1);
        b_s8[idx] = make_uint4(lo, hi, lo1, hi1);
    }
    if (lane == 0) {
        float dx = vmax / 127.f;
        b_dx[size_t(g) * batch + col] = dx;
        b_vx[size_t(g) * batch + col] = dx * float(sum);
    }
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
__device__ __forceinline__ int swz(int r, int c) { return c ^ ((r >> 2) & 1); }

// ---------- Factored ZipGEMM S8: ----------
// Term 1 inside loop: ONLY dot * (d_w * d_x)  [NO offset arithmetic! NO half2->float2 offset! NO sum_q!]
// Term 2 fused at END of kernel right before STG y: sum += sum_g (d_w*o_w) * (d_x*sum_q) !
// Wait: we can ALSO prefetch d_w(g) and d_x(g) via SMEM or __ldg, AND accumulate Term 2 inside loop OR at the end!
// Notice computing Term 2 at the END uses ZERO extra registers inside the hot K loop, keeping regs <= 128 -> 2x occupancy!
template<int BM, int BN, int WMW, int WNW, int STAGES, bool FUSE_T2 = true, bool USE_INT_D_ONLY = false>
__global__ void __launch_bounds__(WMW * WNW * 32)
zip_s8_factored(const uint4 * __restrict__ w_data, const half2 * __restrict__ w_meta,
                const uint4 * __restrict__ b_s8, const float * __restrict__ b_dx, const float * __restrict__ b_vx,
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

    const uint4 * w_src[NW_LOAD]; uint4 * w_dst_base[NW_LOAD];
#pragma unroll
    for (int k = 0; k < NW_LOAD; ++k) {
        int i = tid + k * NT_TH;
        int c = i & 1, r = i >> 1;
        w_src[k] = w_data + (size_t(r16_base + (r >> 4)) * total_sb * 16 + (r & 15)) * 2 + c;
        w_dst_base[k] = &sW[0][r][swz(r, c)];
    }
    const uint4 * b_src[NB_LOAD]; uint4 * b_dst_base[NB_LOAD];
#pragma unroll
    for (int k = 0; k < NB_LOAD; ++k) {
        int i = tid + k * NT_TH;
        int c = i & 1, half = (i >> 1) & 1, n = i >> 2;
        int col = min(batch - 1, col0 + n);
        b_src[k] = b_s8 + (size_t(half) * batch + col) * 2 + c;
        b_dst_base[k] = &sB[0][half][n][swz(n, c)];
    }
    const size_t b_step_stride = size_t(4) * batch;
    constexpr size_t w_stage_elems = BM * 2;
    constexpr size_t b_stage_elems = 2 * BN * 2;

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

    const half2 * meta_ptr[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r = row0 + wy * WM + mt * 16;
        meta_ptr[mt] = w_meta + (r / 32) * kg * 32 + (r & 31) + ar;
    }
    const float * dx_ptr0[NT], * dx_ptr1[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        dx_ptr0[nt] = b_dx + min(batch - 1, col0 + wx * WN + nt * 8 + 2 * sub);
        dx_ptr1[nt] = b_dx + min(batch - 1, col0 + wx * WN + nt * 8 + 2 * sub + 1);
    }

    float sum[MT][NT][4] = {};
    int d[MT][NT][4] = {};

    issue(0, 0);
    if constexpr (STAGES >= 3) { if (total_sb > 1) issue(1, 1); }

    for (int g = 0; g < kg; ++g) {
        // Prefetch group g's scales (ONLY d_w and d_x - Term 2 moved to final epilogue!) into regs during sb=0..3!
        // Note: __ldg triggers non-blocking read while IMMA executes!
        float mw0[MT], mw1[MT];
        if constexpr (!USE_INT_D_ONLY) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                mw0[mt] = __half2float(__low2half(meta_ptr[mt][0]));
                mw1[mt] = __half2float(__low2half(meta_ptr[mt][8]));
                meta_ptr[mt] += 32;
            }
        }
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
        if constexpr (!USE_INT_D_ONLY) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                float s0 = *dx_ptr0[nt], s1 = *dx_ptr1[nt];
                dx_ptr0[nt] += batch;
                dx_ptr1[nt] += batch;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    float w0s0 = mw0[mt] * s0, w0s1 = mw0[mt] * s1;
                    float w1s0 = mw1[mt] * s0, w1s1 = mw1[mt] * s1;
                    sum[mt][nt][0] = fmaf(w0s0, float(d[mt][nt][0]), sum[mt][nt][0]);
                    sum[mt][nt][1] = fmaf(w0s1, float(d[mt][nt][1]), sum[mt][nt][1]);
                    sum[mt][nt][2] = fmaf(w1s0, float(d[mt][nt][2]), sum[mt][nt][2]);
                    sum[mt][nt][3] = fmaf(w1s1, float(d[mt][nt][3]), sum[mt][nt][3]);
                    d[mt][nt][0] = d[mt][nt][1] = d[mt][nt][2] = d[mt][nt][3] = 0;
                }
            }
        }
    }

    // Fused Term 2 rank-1 offset correction: sum_g (d_w*o_w) * (d_x*sum_q)
    // ZERO overhead inside the IMMA loop! Exact mathematical equivalence!
    if constexpr (FUSE_T2 && !USE_INT_D_ONLY) {
        const half2 * mp_base[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r = row0 + wy * WM + mt * 16;
            mp_base[mt] = w_meta + (r / 32) * kg * 32 + (r & 31) + ar;
        }
        for (int g = 0; g < kg; ++g) {
            float mo0[MT], mo1[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                float2 m0 = __half22float2(mp_base[mt][g * 32]);
                float2 m1 = __half22float2(mp_base[mt][g * 32 + 8]);
                mo0[mt] = m0.x * m0.y; mo1[mt] = m1.x * m1.y;
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int c0 = min(batch - 1, col0 + wx * WN + nt * 8 + 2 * sub);
                int c1 = min(batch - 1, col0 + wx * WN + nt * 8 + 2 * sub + 1);
                float v0 = b_vx[size_t(g) * batch + c0], v1 = b_vx[size_t(g) * batch + c1];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    sum[mt][nt][0] = fmaf(mo0[mt], v0, sum[mt][nt][0]);
                    sum[mt][nt][1] = fmaf(mo0[mt], v1, sum[mt][nt][1]);
                    sum[mt][nt][2] = fmaf(mo1[mt], v0, sum[mt][nt][2]);
                    sum[mt][nt][3] = fmaf(mo1[mt], v1, sum[mt][nt][3]);
                }
            }
        }
    }
    if constexpr (USE_INT_D_ONLY) {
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

// ---------- SEPARATED Term-2 kernel (for tiny overhead + 0 reg bloat in main GEMM!) ----------
// y[j, r] += sum_{g=0..kg-1} (d_w(r,g) * o_w(r,g)) * (d_x(j,g) * sum_q(j,g))
// Wait: even better -> precompute U[rows, kg] (float) or read half2 w_meta[r32, g, 32] straight into SMEM!
__global__ void add_offset_term2(const half2 * __restrict__ w_meta, const float * __restrict__ b_vx,
                                 float * __restrict__ y, int kg, int rows, int batch, int stride) {
    // CTA: 32 rows x 64 cols (128 threads, 4 warps -> 8 rows x 64 cols or 32 rows x 16 cols)
    __shared__ float sU[32][32]; // kg <= 78 -> loop in chunks of 32!
    __shared__ float sV[32][64];
    int tid = threadIdx.x;
    int r0 = blockIdx.x * 32;
    int c0 = blockIdx.y * 64;
    // Each thread handles 4 rows x 4 cols -> 32*64 / 128 = 16 outputs!
    // Thread layout: ry = tid >> 4 (0..7 -> 4 rows each), cx = tid & 15 (0..15 -> 4 cols each)
    int ry = (tid >> 4) * 4, cx = (tid & 15) * 4;
    float acc[4][4] = {};
    for (int g0 = 0; g0 < kg; g0 += 32) {
        int gn = min(32, kg - g0);
        for (int i = tid; i < gn * 32; i += 128) {
            int r = i & 31, g = i >> 5;
            float2 m = __half22float2(w_meta[(r0 / 32) * kg * 32 + (g0 + g) * 32 + r]);
            sU[g][r] = m.x * m.y;
        }
        for (int i = tid; i < gn * 64; i += 128) {
            int c = i & 63, g = i >> 6;
            int col = min(batch - 1, c0 + c);
            sV[g][c] = b_vx[size_t(g0 + g) * batch + col];
        }
        __syncthreads();
        for (int g = 0; g < gn; ++g) {
            float u[4], v[4];
#pragma unroll
            for (int a = 0; a < 4; ++a) { u[a] = sU[g][ry + a]; v[a] = sV[g][cx + a]; }
#pragma unroll
            for (int a = 0; a < 4; ++a)
#pragma unroll
                for (int b = 0; b < 4; ++b) acc[a][b] = fmaf(u[a], v[b], acc[a][b]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        int j = c0 + cx + b;
        if (j < batch) {
#pragma unroll
            for (int a = 0; a < 4; ++a) y[size_t(j) * stride + r0 + ry + a] += acc[a][b];
        }
    }
}

// ---------- AND TRY SMEM-d_w/d_x + 1-group UNROLL inside zip_s8_factored (NO FUSE_T2) + BM=128, BN=64, 4x2! ----------
// ALSO test: put w_meta & b_dx in registers using float4 / non-interleaved!
// AND test: **FUSE_T2=false** + separate `add_offset_term2` (total time = gemm + term2!)!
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
    float * x, * y, * y_ref, * b_dx, * b_vx;
    uint4 * q_g256, * w_s8, * b_s8; half2 * w_meta;
    CU(cudaMalloc(&raw_d, raw_b)); CU(cudaMalloc(&panel_d, raw_b));
    CU(cudaMalloc(&packed_buf, size_t(count / 32) * (1 + header + max_words) * 4));
    CU(cudaMalloc(&cursor, 4));
    CU(cudaMalloc(&x, size_t(k) * batch * 4));
    CU(cudaMalloc(&y, size_t(rows) * batch * 4));
    CU(cudaMalloc(&y_ref, size_t(rows) * batch * 4));
    CU(cudaMalloc(&q_g256, size_t(batch) * kg * 16 * 16 + size_t(batch) * kg * 8));
    CU(cudaMalloc(&w_s8, size_t(rows) * kg * 128));
    CU(cudaMalloc(&w_meta, size_t(rows) * kg * 4));
    CU(cudaMalloc(&b_s8, size_t(batch) * kg * 256));
    CU(cudaMalloc(&b_dx, size_t(batch) * kg * 4));
    CU(cudaMalloc(&b_vx, size_t(batch) * kg * 4));
    CU(cudaMemcpy(raw_d, host, raw_b, cudaMemcpyHostToDevice));
    init(); encode(raw_d, packed_buf, count, cursor, k);
    unpack<true>(packed_buf, panel_d, 0, count, k, 0);

    std::vector<float> h_x(size_t(k) * batch);
    for (int c = 0; c < batch; ++c)
        for (int i = 0; i < k; ++i)
            h_x[size_t(c) * k + i] = sinf(i * 0.007f + c * 0.13f) * (1 + ((i + c * 7) % 73));
    CU(cudaMemcpy(x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    {
        cublasHandle_t h; cublasCreate(&h);
        int8_t * dw, * da; CU(cudaMalloc(&dw, size_t(rows) * k)); CU(cudaMalloc(&da, size_t(batch) * k));
        CU(cudaMemset(dw, 1, size_t(rows) * k)); CU(cudaMemset(da, 2, size_t(batch) * k));
        int one = 1, zero = 0;
        double us_cb = bench_us([&] {
            cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, batch, k, &one, dw, CUDA_R_8I, k,
                         da, CUDA_R_8I, k, &zero, y, CUDA_R_32I, rows, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }, 5, 15);
        printf("cuBLAS_dense_s8_CEIL    N=%d K=%d B=%d us=%.2f tops=%.2f\n", rows, k, batch, us_cb, flops / (us_cb * 1e6));
        CU(cudaFree(dw)); CU(cudaFree(da)); cublasDestroy(h);
    }

    quantize_groups<false><<<(k * batch + 2047) / 2048, 256>>>(x, q_g256, k * batch / 256, kg);
    double us_g02d = bench_us([&] { group_mm<false>(panel_d, q_g256, y_ref, k, rows, batch, rows, 0); });
    printf("G02D_int8_baseline      N=%d K=%d B=%d us=%.2f tops=%.2f\n", rows, k, batch, us_g02d, flops / (us_g02d * 1e6));

    reorder_w_s8_flat<<<(count + 255) / 256, 256>>>(raw_d, w_s8, w_meta, rows, kg);
    double us_q = bench_us([&] { quantize_s8_splitstat<<<(batch * kg + 7) / 8, 256>>>(x, b_s8, b_dx, b_vx, batch, kg); });
    double us_t2 = bench_us([&] { add_offset_term2<<<dim3(rows / 32, (batch + 63) / 64), 128>>>(w_meta, b_vx, y, kg, rows, batch, rows); });
    printf("quantize_s8_us=%.2f add_offset_term2_us=%.2f\n", us_q, us_t2);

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
        printf("%-34s occ=%d(%2dw) us=%.2f tops=%.2f xG02D=%.2f nmse=%.3g\n",
               lbl, occ, occ * (thr / 32), us, flops / (us * 1e6), us_g02d / us, chk ? err / std::max(1e-30, den) : -1.0);
    };

    run("F1_128x64_4x2_st2_fusedT2", [&] { zip_s8_factored<128, 64, 4, 2, 2, true><<<dim3(rows/128, (batch+63)/64), 256>>>(w_s8, w_meta, b_s8, b_dx, b_vx, y, kg, rows, batch, rows); }, zip_s8_factored<128, 64, 4, 2, 2, true>, 256, true);
    run("F2_128x64_4x2_st2_sepT2",   [&] {
        zip_s8_factored<128, 64, 4, 2, 2, false><<<dim3(rows/128, (batch+63)/64), 256>>>(w_s8, w_meta, b_s8, b_dx, b_vx, y, kg, rows, batch, rows);
        add_offset_term2<<<dim3(rows / 32, (batch + 63) / 64), 128>>>(w_meta, b_vx, y, kg, rows, batch, rows);
    }, zip_s8_factored<128, 64, 4, 2, 2, false>, 256, true);
    run("F3_128x64_4x2_st3_fusedT2", [&] { zip_s8_factored<128, 64, 4, 2, 3, true><<<dim3(rows/128, (batch+63)/64), 256>>>(w_s8, w_meta, b_s8, b_dx, b_vx, y, kg, rows, batch, rows); }, zip_s8_factored<128, 64, 4, 2, 3, true>, 256, true);
    run("F4_64x128_2x4_st2_fusedT2", [&] { zip_s8_factored<64, 128, 2, 4, 2, true><<<dim3(rows/64, (batch+127)/128), 256>>>(w_s8, w_meta, b_s8, b_dx, b_vx, y, kg, rows, batch, rows); }, zip_s8_factored<64, 128, 2, 4, 2, true>, 256, true);
    run("F5_64x128_2x4_st2_sepT2",   [&] {
        zip_s8_factored<64, 128, 2, 4, 2, false><<<dim3(rows/64, (batch+127)/128), 256>>>(w_s8, w_meta, b_s8, b_dx, b_vx, y, kg, rows, batch, rows);
        add_offset_term2<<<dim3(rows / 32, (batch + 63) / 64), 128>>>(w_meta, b_vx, y, kg, rows, batch, rows);
    }, zip_s8_factored<64, 128, 2, 4, 2, false>, 256, true);
    run("F6_128x64_4x2_st2_T1_ONLY", [&] { zip_s8_factored<128, 64, 4, 2, 2, false><<<dim3(rows/128, (batch+63)/64), 256>>>(w_s8, w_meta, b_s8, b_dx, b_vx, y, kg, rows, batch, rows); }, zip_s8_factored<128, 64, 4, 2, 2, false>, 256, false);
    run("F7_128x128_4x2_st2_NOEPI",  [&] { zip_s8_factored<128, 128, 4, 2, 2, false, true><<<dim3(rows/128, (batch+127)/128), 256>>>(w_s8, w_meta, b_s8, b_dx, b_vx, y, kg, rows, batch, rows); }, zip_s8_factored<128, 128, 4, 2, 2, false, true>, 256, false);
    run("F8_128x64_4x2_st2_NOEPI",   [&] { zip_s8_factored<128, 64, 4, 2, 2, false, true><<<dim3(rows/128, (batch+63)/64), 256>>>(w_s8, w_meta, b_s8, b_dx, b_vx, y, kg, rows, batch, rows); }, zip_s8_factored<128, 64, 4, 2, 2, false, true>, 256, false);
    run("F9_128x128_4x4_st2_sepT2",  [&] {
        zip_s8_factored<128, 128, 4, 4, 2, false><<<dim3(rows/128, (batch+127)/128), 512>>>(w_s8, w_meta, b_s8, b_dx, b_vx, y, kg, rows, batch, rows);
        add_offset_term2<<<dim3(rows / 32, (batch + 63) / 64), 128>>>(w_meta, b_vx, y, kg, rows, batch, rows);
    }, zip_s8_factored<128, 128, 4, 4, 2, false>, 512, true);
    run("F10_128x128_4x2_st2_sepT2", [&] {
        zip_s8_factored<128, 128, 4, 2, 2, false><<<dim3(rows/128, (batch+127)/128), 256>>>(w_s8, w_meta, b_s8, b_dx, b_vx, y, kg, rows, batch, rows);
        add_offset_term2<<<dim3(rows / 32, (batch + 63) / 64), 128>>>(w_meta, b_vx, y, kg, rows, batch, rows);
    }, zip_s8_factored<128, 128, 4, 2, 2, false>, 256, true);
    return 0;
}
