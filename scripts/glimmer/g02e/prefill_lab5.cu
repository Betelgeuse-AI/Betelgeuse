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
        size_t idx = ((size_t(g) * 8 + (c16 >> 1)) * batch + col) * 2 + (c16 & 1);
        b_s8[idx] = make_uint4(lo, hi, lo1, hi1);
    }
    // Pre-multiply b_stat.y = d_x * sum_q! Saves 1 FMUL per output element!
    if (lane == 0) {
        float dx = vmax / 127.f;
        b_stat[size_t(g) * batch + col] = make_float2(dx, dx * float(sum));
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

// FIXED STAGES=2/3/4 + PREFETCHED w_meta/b_stat (during sb=0..2!) + ZERO-IMAD pointer-increment!
// **PLUS** `DO_K256` option (1 __syncthreads() per 256? Wait: BK=64 with STAGES=3 has wait_group 2!)
// Key fix for STAGES=3:
//   Prologue: issue(0,0), issue(1,1) -> 2 in flight.
//   At step: if (pf = step+2 < total_sb) issue(pf, pf%3) -> 3 in flight -> wait_group 2 (waits only for step!).
//   NO overwrite race because step reads st=step%3 while pf writes (step+2)%3, wait: (step+2)%3 != step%3!
//   Need __syncthreads() before next step? YES, after wait_group 2! AND no trailing __syncthreads() needed if STAGES>=3
//   because step+1 reads (step+1)%3 and issues (step+3)%3 == step%3 -> WAIT! Make sure all warps finished step before step+1 issues (step+3)%3!
//   Easy: put __syncthreads() at END of step (before next step's issue) OR wait_group 2 + __syncthreads() right after wait AND before next issue ->
//   Putting __syncthreads() ONCE at top AND doing `issue` AFTER `wait_group`? No, issue uses `cp.async` into `pf%STAGES`, which was read `STAGES-1` steps ago!
//   At `STAGES=3`, `pf = step+2` writes `step%3`? No, `(step+2)%3` was read at `step-1`! So at `step`, wait_group + __syncthreads() guarantees `step-1` finished reading `(step+2)%3` ONLY if `__syncthreads()` ran AFTER `step-1`'s reads (which happened when `step` hit `__syncthreads()` at its top!).
//   SO issuing `pf` RIGHT AFTER `__syncthreads()` guarantees ZERO race with 1 single `__syncthreads()` per step!!
template<int BM, int BN, int WMW, int WNW, int STAGES>
__global__ void __launch_bounds__(WMW * WNW * 32)
zip_s8_v2(const uint4 * __restrict__ w_data, const half2 * __restrict__ w_meta,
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

    const uint4 * w_src[NW_LOAD]; uint4 * w_dst_base[NW_LOAD];
#pragma unroll
    for (int k = 0; k < NW_LOAD; ++k) {
        int i = tid + k * NT_TH, c = i & 1, r = i >> 1;
        w_src[k] = w_data + (size_t(r16_base + (r >> 4)) * total_sb * 16 + (r & 15)) * 2 + c;
        w_dst_base[k] = &sW[0][r][swz(r, c)];
    }
    const uint4 * b_src[NB_LOAD]; uint4 * b_dst_base[NB_LOAD];
#pragma unroll
    for (int k = 0; k < NB_LOAD; ++k) {
        int i = tid + k * NT_TH, c = i & 1, half = (i >> 1) & 1, n = i >> 2;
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

    auto issue = [&](int st) {
#pragma unroll
        for (int k = 0; k < NW_LOAD; ++k) {
            if (tid + k * NT_TH < BM * 2) { cp_async_16(w_dst_base[k] + st * w_stage_elems, w_src[k]); w_src[k] += 32; }
        }
#pragma unroll
        for (int k = 0; k < NB_LOAD; ++k) {
            if (tid + k * NT_TH < BN * 4) { cp_async_16(b_dst_base[k] + st * b_stage_elems, b_src[k]); b_src[k] += b_step_stride; }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float sum[MT][NT][4] = {};
    int d[MT][NT][4] = {};

    issue(0);
    if constexpr (STAGES >= 3) { if (total_sb > 1) issue(1); }
    if constexpr (STAGES >= 4) { if (total_sb > 2) issue(2); }

    for (int g = 0; g < kg; ++g) {
        // Prefetch group g metadata BEFORE sb=0..3 finishes so zero global stall at epilogue!
        float2 m0[MT], m1[MT];
        float2 a0[NT], a1[NT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            m0[mt] = __half22float2(__ldg(&meta_ptr[mt][0]));
            m1[mt] = __half22float2(__ldg(&meta_ptr[mt][8]));
            meta_ptr[mt] += 32;
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            a0[nt] = __ldg(stat_ptr0[nt]);
            a1[nt] = __ldg(stat_ptr1[nt]);
            stat_ptr0[nt] += batch;
            stat_ptr1[nt] += batch;
        }

#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            int step = g * 4 + sb;
            int st = step % STAGES;
            int rem = total_sb - 1 - step;
            if (rem >= STAGES - 1) {
                if constexpr (STAGES == 2) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                if constexpr (STAGES == 3) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                if constexpr (STAGES == 4) asm volatile("cp.async.wait_group 2;\n" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();
            // Safe to issue step + STAGES - 1 AFTER __syncthreads() only if buffer isn't currently read!
            // At STAGES=3: step reads st=step%3, previous step read (step-1)%3, step+2 writes (step+2)%3 = (step-1)%3!
            // So __syncthreads() above guaranteed all warps exited step-1 -> ZERO race!
            int pf = step + STAGES - 1;
            if constexpr (STAGES >= 3) {
                if (pf < total_sb) issue(pf % STAGES);
            }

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
            if constexpr (STAGES == 2) {
                __syncthreads();
                if (pf < total_sb) issue(pf % 2);
            }
        }
        // Apply scale + offset ONCE per group using already-prefetched regs!
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float mo0 = m0[mt].x * m0[mt].y, mo1 = m1[mt].x * m1[mt].y;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                sum[mt][nt][0] += fmaf(m0[mt].x * a0[nt].x, float(d[mt][nt][0]), mo0 * a0[nt].y);
                sum[mt][nt][1] += fmaf(m0[mt].x * a1[nt].x, float(d[mt][nt][1]), mo0 * a1[nt].y);
                sum[mt][nt][2] += fmaf(m1[mt].x * a0[nt].x, float(d[mt][nt][2]), mo1 * a0[nt].y);
                sum[mt][nt][3] += fmaf(m1[mt].x * a1[nt].x, float(d[mt][nt][3]), mo1 * a1[nt].y);
                d[mt][nt][0] = d[mt][nt][1] = d[mt][nt][2] = d[mt][nt][3] = 0;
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

int main() {
    struct shape { const char * name; long off; int k, rows; };
    const shape tests[] = {
        {"ffn_gate", 1474937024L, 6656, 19968},
        {"ffn_down", 1474937024L, 19968, 6656}, // same raw byte size for timing!
    };
    const char * gguf = "/home/zyxciss/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf";
    for (const auto & t : tests) {
        for (int batch : {512, 1024}) {
            int k = t.k, rows = t.rows, kg = k / 256, count = rows * kg;
            size_t raw_b = size_t(count) * sizeof(block);
            double flops = 2.0 * double(k) * rows * batch;
            block * host; CU(cudaMallocHost(&host, raw_b));
            FILE * f = fopen(gguf, "rb");
            if (!f || fseek(f, t.off, SEEK_SET) || fread(host, 1, raw_b, f) != raw_b) return 1;
            fclose(f);
            block * raw_d, * panel_d; u32 * packed_buf, * cursor;
            float * x, * y, * y_ref; uint4 * q_g256, * w_s8, * b_s8;
            half2 * w_meta; float2 * b_stat;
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
            CU(cudaMalloc(&b_stat, size_t(batch) * kg * 8));
            CU(cudaMemcpy(raw_d, host, raw_b, cudaMemcpyHostToDevice));
            init(); encode(raw_d, packed_buf, count, cursor, k);
            unpack<true>(packed_buf, panel_d, 0, count, k, 0);
            std::vector<float> h_x(size_t(k) * batch);
            for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = sinf(i * 0.007f) * (1 + (i % 73));
            CU(cudaMemcpy(x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
            quantize_groups<false><<<(k * batch + 2047) / 2048, 256>>>(x, q_g256, k * batch / 256, kg);
            double us_g02d = bench_us([&] { group_mm<false>(panel_d, q_g256, y_ref, k, rows, batch, rows, 0); }, 3, 11);
            reorder_w_s8_flat<<<(count + 255) / 256, 256>>>(raw_d, w_s8, w_meta, rows, kg);
            quantize_s8_flat<<<(batch * kg + 7) / 8, 256>>>(x, b_s8, b_stat, batch, kg);
            std::vector<float> ref(size_t(rows) * batch), got(size_t(rows) * batch);
            CU(cudaMemcpy(ref.data(), y_ref, ref.size() * 4, cudaMemcpyDeviceToHost));
            printf("=== %s (N=%d K=%d) B=%d | G02D=%.2f us (%.2f TOPS) ===\n", t.name, rows, k, batch, us_g02d, flops / (us_g02d * 1e6));
            auto run = [&](const char * lbl, auto fn, auto * kern, int thr) {
                int occ = 0; CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, thr, 0));
                CU(cudaMemset(y, 0, size_t(rows) * batch * 4));
                fn(); CU(cudaDeviceSynchronize()); CU(cudaGetLastError());
                CU(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
                double err = 0, den = 0;
                for (size_t i = 0; i < got.size(); ++i) { double d = got[i] - ref[i]; err += d * d; den += double(ref[i]) * ref[i]; }
                double us = bench_us(fn, 3, 13);
                printf("  %-26s occ=%d(%2dw) us=%.2f tops=%.2f xG02D=%.2f nmse=%.3g\n",
                       lbl, occ, occ * (thr / 32), us, flops / (us * 1e6), us_g02d / us, err / std::max(1e-30, den));
            };
            run("S8v2_128x64_4x2_st2",  [&] { zip_s8_v2<128, 64, 4, 2, 2><<<dim3(rows/128, (batch+63)/64), 256>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_v2<128, 64, 4, 2, 2>, 256);
            run("S8v2_128x64_4x2_st3",  [&] { zip_s8_v2<128, 64, 4, 2, 3><<<dim3(rows/128, (batch+63)/64), 256>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_v2<128, 64, 4, 2, 3>, 256);
            run("S8v2_64x128_2x4_st3",  [&] { zip_s8_v2<64, 128, 2, 4, 3><<<dim3(rows/64, (batch+127)/128), 256>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_v2<64, 128, 2, 4, 3>, 256);
            run("S8v2_64x64_2x2_st3",   [&] { zip_s8_v2<64, 64, 2, 2, 3><<<dim3(rows/64, (batch+63)/64), 128>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_v2<64, 64, 2, 2, 3>, 128);
            run("S8v2_128x64_4x4_st3",  [&] { zip_s8_v2<128, 64, 4, 4, 3><<<dim3(rows/128, (batch+63)/64), 512>>>(w_s8, w_meta, b_s8, b_stat, y, kg, rows, batch, rows); }, zip_s8_v2<128, 64, 4, 4, 3>, 512);
            CU(cudaFree(raw_d)); CU(cudaFree(panel_d)); CU(cudaFree(packed_buf)); CU(cudaFree(cursor));
            CU(cudaFree(x)); CU(cudaFree(y)); CU(cudaFree(y_ref)); CU(cudaFree(q_g256));
            CU(cudaFree(w_s8)); CU(cudaFree(w_meta)); CU(cudaFree(b_s8)); CU(cudaFree(b_stat));
            CU(cudaFreeHost(host));
        }
    }
    return 0;
}
