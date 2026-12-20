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

// ---------- ZipGEMM-friendly layout for panel weights & split activations ----------
// Weight panel (unpacked native u4 codes, bit-exact original meta):
//   w_meta[rows * kg] (half2, [row_block, g, row]) or [row, g] -> let's use [row_tile32, g, 32] half2
//   w_data[row / 16, kg, sb=0..3, r=0..15, k_u4_chunk=0..1] uint4 (16 bytes = 32 u4 weights! Each row in sb has 2 uint4 = 64 u4s = 32 B!)
//   NOTE: exact 128 bytes/weight-group (same size as raw codes, ZERO bloat!).
// Activation planes (gs=256, split into contiguous B_hi and B_lo for coalesced 16B cp.async!):
//   b_hi[g, sb=0..3, col, k_chunk=0..1] uint4 (16 bytes = 32 s4 nibbles -> 2 uint4 = 64 s4s per token per sb!)
//   b_lo[g, sb=0..3, col, k_chunk=0..1] uint4 (16 bytes = 32 u4 nibbles)
//   b_stat[g, col] float2 (d_x = vmax/127.f, sum_q)
// WAIT: Also support gs=64 exact variant later using per-sb float2!
__global__ void reorder_w_panel(const block * __restrict__ src, uint4 * __restrict__ w_data, half2 * __restrict__ w_meta, int rows, int kg) {
    // 1 warp per 16 rows x 1 group? Easy: 1 thread per (row, g)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * kg;
    if (idx >= total) return;
    int row = idx / kg, g = idx % kg;
    const block & b = src[idx];
    w_meta[(row / 32) * kg * 32 + g * 32 + (row & 31)] = b.meta;
    // b.codes is 4B-aligned inside 132B block; pack into 16B-aligned uint4 panel rows!
    const u32 * sc = b.codes;
    int r16 = row >> 4, rl = row & 15;
#pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
        size_t base = (((size_t(r16) * kg + g) * 4 + sb) * 16 + rl) * 2;
        w_data[base + 0] = make_uint4(sc[sb * 8 + 0], sc[sb * 8 + 1], sc[sb * 8 + 2], sc[sb * 8 + 3]);
        w_data[base + 1] = make_uint4(sc[sb * 8 + 4], sc[sb * 8 + 5], sc[sb * 8 + 6], sc[sb * 8 + 7]);
    }
}

// Quantize activations for gs=256 into separate contiguous b_hi / b_lo uint4 planes (2 uint4 per token per sb)!
__global__ void quantize_split_256(const float * __restrict__ src, uint4 * __restrict__ b_hi, uint4 * __restrict__ b_lo,
                                   float2 * __restrict__ b_stat, int batch, int kg) {
    // 1 warp per (token, g) = 256 floats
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
    int acc = 0;
    u32 lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q0 = __float2int_rn(reinterpret_cast<float *>(&a)[i] * inv);
        int q1 = __float2int_rn(reinterpret_cast<float *>(&b)[i] * inv);
        acc += q0 + q1;
        lo |= (q0 & 255u) << (i * 8);
        hi |= (q1 & 255u) << (i * 8);
    }
    int sum = __reduce_add_sync(~0u, acc);
    // Split 8 signed bytes (lo, hi) into 4B unsigned low nibbles (l) and 4B signed high nibbles (h)
    u32 l = (lo & 0x0f0f0f0fu) | ((hi & 0x0f0f0f0fu) << 4);
    u32 h = ((lo >> 4) & 0x0f0f0f0fu) | (hi & 0xf0f0f0f0u);
    // Each group of 4 lanes holds 32 weights = 1 uint4!
    // Wait: lane 0..3 -> 32 weights -> 1 u32 each -> pack into uint4 by lane 0 of each quad!
    u32 l0 = l;
    u32 l1 = __shfl_down_sync(~0u, l, 1);
    u32 l2 = __shfl_down_sync(~0u, l, 2);
    u32 l3 = __shfl_down_sync(~0u, l, 3);
    u32 h0 = h;
    u32 h1 = __shfl_down_sync(~0u, h, 1);
    u32 h2 = __shfl_down_sync(~0u, h, 2);
    u32 h3 = __shfl_down_sync(~0u, h, 3);
    if ((lane & 3) == 0) {
        int chunk8 = lane >> 2; // 0..7 -> sb = chunk8 >> 1, c = chunk8 & 1
        int sb = chunk8 >> 1, c = chunk8 & 1;
        size_t idx = ((size_t(g) * 4 + sb) * batch + col) * 2 + c;
        b_lo[idx] = make_uint4(l0, l1, l2, l3);
        b_hi[idx] = make_uint4(h0, h1, h2, h3);
    }
    if (lane == 0) b_stat[size_t(g) * batch + col] = make_float2(vmax / 127.f, float(sum));
}

__device__ __forceinline__ void ldmatrix_x4(u32 & r0, u32 & r1, u32 & r2, u32 & r3, const void * smem_ptr) {
    u32 addr = unsigned(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_u4_u4(int d[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_u4_s4(int d[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async_16(void * smem_ptr, const void * gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::
                 "r"(unsigned(__cvta_generic_to_shared(smem_ptr))), "l"(gmem_ptr) : "memory");
}

// XOR swizzle for 2-uint4 (32 B) row stride to kill ldmatrix bank conflicts!
// Wait: row in 0..15, chunk in 0..1 -> swizzled chunk = chunk ^ ((row >> 2) & 1).
// Actually let's template SWIZZLE!
template<bool SWZ>
__device__ __forceinline__ int swz_c(int r, int c) {
    return SWZ ? (c ^ ((r >> 2) & 1)) : c;
}

// ---------- ZipGEMM Dual-Plane Native INT4 Kernel (SM86 m16n8k64!) ----------
// Key innovations:
//   1. CTA tile BM x BN x BK=256 (full FQ4 group!).
//   2. W loaded ONCE per group into SMEM (double-buffered across g!).
//   3. B_hi streamed sb=0..3 -> SINGLE int32 accumulator -> acc <<= 4 -> B_lo streamed sb=0..3!
//      Halves accumulator register count (ZERO separate high[2][4][4]!) and eliminates 16*high IMAD!
//   4. All operand loads via ldmatrix.sync.aligned.m8n8.x4.shared.b16!
//   5. All global->SMEM loads via cp.async.cg.shared.global 16B double-buffered!
//   6. Exact FQ4 scale + offset applied ONCE per group of K=256!
// Config: BM=64, BN=128, 8 warps (2x4 -> WM=32, WN=32 -> 2x4=8 MMAs -> 32 acc + 32 sum regs!)
//   OR    BM=128, BN=64, 8 warps (4x2 -> WM=32, WN=32 -> 2x4=8 MMAs!)
//   OR    BM=128, BN=128, 8 warps (4x2 -> WM=32, WN=64 -> 2x8=16 MMAs -> 64 acc + 64 sum = 128 regs, check!)
//   Actually check SMEM:
//   BM=64, BN=128: W[2][4*64*2] = 16 KiB, B[2][128*2] = 8 KiB -> total 24 KiB!
//   BM=128, BN=128: W[2][4*128*2] = 32 KiB, B[2][128*2] = 8 KiB -> total 40 KiB! (2 CTAs/SM w/ 100 KiB!)
//   Wait: B tile for 1 sb = BN * 2 uint4 = BN * 32 B.
template<int BM, int BN, int WM_WARPS, int WN_WARPS, bool SWZ = true, bool USE_ACC_SHIFT = true>
__global__ void __launch_bounds__(WM_WARPS * WN_WARPS * 32)
zip_gemm_u4(const uint4 * __restrict__ w_data, const half2 * __restrict__ w_meta,
            const uint4 * __restrict__ b_hi, const uint4 * __restrict__ b_lo, const float2 * __restrict__ b_stat,
            float * __restrict__ y, int kg, int rows, int batch, int stride) {
    constexpr int NWARPS = WM_WARPS * WN_WARPS;
    constexpr int NTHREADS = NWARPS * 32;
    constexpr int WM = BM / WM_WARPS; // rows per warp
    constexpr int WN = BN / WN_WARPS; // cols per warp
    constexpr int MT = WM / 16;
    constexpr int NT = WN / 8;

    // SMEM layout:
    //   sW[2][4][BM][2] uint4  (BM=128 -> 32 KiB, BM=64 -> 16 KiB)
    //   sB[2][BN][2]    uint4  (BN=128 -> 8 KiB,  BN=64 -> 4 KiB)
    // Wait: pack B as 2-stage ring across all 8 sb steps (4 hi + 4 lo) OR load B_hi/B_lo with 2 stages!
    // Even better: double-buffer W across g, double-buffer B across sb (0..3 hi, then 0..3 lo -> 8 steps)!
    __shared__ uint4 sW[2][4][BM][2];
    __shared__ uint4 sB[2][BN][2];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = warp / WN_WARPS; // 0..WM_WARPS-1
    const int wx = warp % WN_WARPS; // 0..WN_WARPS-1
    const int row0 = blockIdx.x * BM;
    const int col0 = blockIdx.y * BN;
    const int r16_base = row0 >> 4;
    const int ar = lane >> 2, sub = lane & 3;

    float sum[MT][NT][4] = {};

    // Helper: issue async load for W group g into stage ws
    auto load_W = [&](int g, int ws) {
        constexpr int total_u4 = 4 * BM * 2;
        for (int i = tid; i < total_u4; i += NTHREADS) {
            int c = i & 1;
            int r = (i >> 1) % BM;
            int sb = i / (BM * 2);
            int r16 = r16_base + (r >> 4), rl = r & 15;
            size_t src_idx = (((size_t(r16) * kg + g) * 4 + sb) * 16 + rl) * 2 + c;
            cp_async_16(&sW[ws][sb][r][swz_c<SWZ>(r, c)], &w_data[src_idx]);
        }
    };

    // Helper: issue async load for B plane (plane=0 -> b_hi, plane=1 -> b_lo), group g, subblock sb into stage bs
    auto load_B = [&](int g, int sb, int plane, int bs) {
        const uint4 * bp = plane ? b_lo : b_hi;
        constexpr int total_u4 = BN * 2;
        for (int i = tid; i < total_u4; i += NTHREADS) {
            int c = i & 1;
            int n = i >> 1;
            int col = min(batch - 1, col0 + n);
            size_t src_idx = ((size_t(g) * 4 + sb) * batch + col) * 2 + c;
            cp_async_16(&sB[bs][n][swz_c<SWZ>(n, c)], &bp[src_idx]);
        }
    };

    // Issue prologue: W(g=0 -> 0), B(g=0, sb=0, hi -> 0)
    load_W(0, 0);
    load_B(0, 0, 0, 0);
    asm volatile("cp.async.commit_group;\n" ::: "memory");

    for (int g = 0; g < kg; ++g) {
        int ws = g & 1;
        int d[MT][NT][4] = {};
        // Prefetch W(g+1) right when entering g? Issue after waiting B(0), or before sb=0!
        // First wait for current group's W + B(0)
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // Issue next W load? Better: keep W(g+1) running in background while we compute ALL 8 B steps!
        // Note: use a separate commit group so we can wait_group 1 for B while W(g+1) stays in flight!
        // Order: commit W(g+1) FIRST, then commit B(next) -> NO, wait_group N waits until at most N groups remain.
        // Simpler: loop 8 steps (step 0..3: plane=0 hi, step 4..7: plane=1 lo).
        // Issue B(next) at top of step, compute step, wait_group 1 (or 0 on last).
        // Wait for exact correctness & simplicity: keep W[2] committed together with B(0) of next g?
        // Actually even better: commit W(g+1) at step=0 (Wait: sB uses 2 stages, so at step 7 load_B(g+1, 0, hi)!).
        // Let's track clean pipeline: wait_all at end of group? No - commit_group per B step!
        auto compute_step = [&](int sb, int plane, int bs) {
            // Load A fragments for all MT tiles (m16 = 2 * m8)
            u32 a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r_base = wy * WM + mt * 16;
                int r = r_base + (lane & 15);
                int c = (lane >> 4) & 1;
                ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], &sW[ws][sb][r][swz_c<SWZ>(r, c)]);
            }
            // Load B fragments for NT tiles (pairs of 8 cols via ldmatrix_x4!)
            u32 b[NT][2];
#pragma unroll
            for (int nt = 0; nt < NT; nt += 2) {
                int n_base = wx * WN + nt * 8;
                int n = n_base + (lane & 15);
                int c = (lane >> 4) & 1;
                ldmatrix_x4(b[nt][0], b[nt][1], b[nt + 1][0], b[nt + 1][1], &sB[bs][n][swz_c<SWZ>(n, c)]);
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (plane == 0) {
                        mma_u4_s4(d[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b[nt][0], b[nt][1]);
                    } else {
                        mma_u4_u4(d[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b[nt][0], b[nt][1]);
                    }
                }
            }
        };

        // Pass 0 (hi, s4) -> 4 subblocks, double-buffered B!
        for (int step = 0; step < 8; ++step) {
            int sb = step & 3;
            int plane = step >> 2;
            int bs = step & 1;
            int next_bs = bs ^ 1;
            if (step < 7) {
                int nstep = step + 1;
                load_B(g, nstep & 3, nstep >> 2, next_bs);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            } else if (g + 1 < kg) {
                load_W(g + 1, ws ^ 1);
                load_B(g + 1, 0, 0, next_bs);
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            }
            compute_step(sb, plane, bs);
            if (step == 3) {
                // Shift high accumulator left by 4 (* 16) in-place!
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                        for (int i = 0; i < 4; ++i) d[mt][nt][i] <<= 4;
            }
            if (step < 7) {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                __syncthreads();
            }
        }

        // Epilogue for group g: apply mo.x * act.x * (dot + mo.y * act.y) ONCE per K=256 group!
        half2 meta_m[MT][2];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r = row0 + wy * WM + mt * 16;
            const half2 * mp = w_meta + (r / 32) * kg * 32 + g * 32 + (r & 31);
            meta_m[mt][0] = mp[ar];
            meta_m[mt][1] = mp[ar + 8];
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int c0 = min(batch - 1, col0 + wx * WN + nt * 8 + 2 * sub);
            int c1 = min(batch - 1, col0 + wx * WN + nt * 8 + 2 * sub + 1);
            float2 a0 = b_stat[size_t(g) * batch + c0];
            float2 a1 = b_stat[size_t(g) * batch + c1];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                float2 m0 = __half22float2(meta_m[mt][0]);
                float2 m1 = __half22float2(meta_m[mt][1]);
                sum[mt][nt][0] += m0.x * a0.x * (float(d[mt][nt][0]) + m0.y * a0.y);
                sum[mt][nt][1] += m0.x * a1.x * (float(d[mt][nt][1]) + m0.y * a1.y);
                sum[mt][nt][2] += m1.x * a0.x * (float(d[mt][nt][2]) + m1.y * a0.y);
                sum[mt][nt][3] += m1.x * a1.x * (float(d[mt][nt][3]) + m1.y * a1.y);
            }
        }
        // NOTE: wait for g+1 W+B(0) happened? Wait: at step=7 we issued W(g+1) & B(g+1,0,hi, next_bs=0),
        // wait: next iteration g+1 waits wait_group 0 and __syncthreads()!
        // Make sure step 0's load_B(next_bs) doesn't overwrite sB[bs] before step 7 finishes!
        // Step 7 has bs=1, next_bs=0 -> writes to sB[0], which step 6 finished? Step 7 IS reading sB[1],
        // so writing sB[0] is 100% safe! And g+1 starts at step=0 reading bs=0 -> matches next_bs=0!
        // WAIT: ensure all warps finished step=7 reading sW[ws] before g+2 overwrites it (safe: wait_group 0 + __syncthreads() at top of g+1!).
    }

    // Store y [batch, stride]
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int r0 = row0 + wy * WM + mt * 16 + ar;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int j0 = col0 + wx * WN + nt * 8 + 2 * sub;
            int j1 = j0 + 1;
            if (j0 < batch) {
                y[size_t(j0) * stride + r0] = sum[mt][nt][0];
                y[size_t(j0) * stride + r0 + 8] = sum[mt][nt][2];
            }
            if (j1 < batch) {
                y[size_t(j1) * stride + r0] = sum[mt][nt][1];
                y[size_t(j1) * stride + r0 + 8] = sum[mt][nt][3];
            }
        }
    }
}

// ---------- ZipGEMM Variant 2: Separate d_hi/d_lo in regs, INTERLEAVED hi+lo per sb (1 W load, ZERO W reload from SMEM!) ----------
// Wait: BM=64, BN=128, 8 warps (2x4), WM=32, WN=32 -> d_lo[2][4][4] + d_hi[2][4][4] = 64 regs -> check reg usage!
// Even better: Variant 3: SINGLE sB_hi + sB_lo? No, check Variant 1 FIRST + Variant 2 + BM=128, BN=64 + BM=128, BN=128!
// Also Variant 2: keep a[MT][4] in registers across BOTH hi and lo MMA for the SAME sb!
template<int BM, int BN, int WM_WARPS, int WN_WARPS, bool SWZ = true>
__global__ void __launch_bounds__(WM_WARPS * WN_WARPS * 32)
zip_gemm_u4_k64(const uint4 * __restrict__ w_data, const half2 * __restrict__ w_meta,
                const uint4 * __restrict__ b_hi, const uint4 * __restrict__ b_lo, const float2 * __restrict__ b_stat,
                float * __restrict__ y, int kg, int rows, int batch, int stride) {
    constexpr int NWARPS = WM_WARPS * WN_WARPS;
    constexpr int NTHREADS = NWARPS * 32;
    constexpr int WM = BM / WM_WARPS;
    constexpr int WN = BN / WN_WARPS;
    constexpr int MT = WM / 16;
    constexpr int NT = WN / 8;

    // 2-stage pipeline of BK=64! SMEM = 2 * (W_sb + B_hi_sb + B_lo_sb)
    // BM=128, BN=128: W=8K, Bhi=8K, Blo=8K -> 24K/stage -> 48K total (2 CTAs/SM w/ 100K!)
    // BM=64, BN=128:  W=4K, Bhi=8K, Blo=8K -> 20K/stage -> 40K total (2 CTAs/SM)
    // BM=128, BN=64:  W=8K, Bhi=4K, Blo=4K -> 16K/stage -> 32K total (3 CTAs/SM!)
    __shared__ uint4 sW[2][BM][2];
    __shared__ uint4 sBhi[2][BN][2];
    __shared__ uint4 sBlo[2][BN][2];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = warp / WN_WARPS;
    const int wx = warp % WN_WARPS;
    const int row0 = blockIdx.x * BM;
    const int col0 = blockIdx.y * BN;
    const int r16_base = row0 >> 4;
    const int ar = lane >> 2, sub = lane & 3;
    const int total_sb = kg * 4;

    float sum[MT][NT][4] = {};

    auto load_stage = [&](int step, int st) {
        int g = step >> 2, sb = step & 3;
        constexpr int nw = BM * 2;
        for (int i = tid; i < nw; i += NTHREADS) {
            int c = i & 1, r = i >> 1;
            int r16 = r16_base + (r >> 4), rl = r & 15;
            size_t wi = (((size_t(r16) * kg + g) * 4 + sb) * 16 + rl) * 2 + c;
            cp_async_16(&sW[st][r][swz_c<SWZ>(r, c)], &w_data[wi]);
        }
        constexpr int nb = BN * 2;
        for (int i = tid; i < nb; i += NTHREADS) {
            int c = i & 1, n = i >> 1;
            int col = min(batch - 1, col0 + n);
            size_t bi = ((size_t(g) * 4 + sb) * batch + col) * 2 + c;
            cp_async_16(&sBhi[st][n][swz_c<SWZ>(n, c)], &b_hi[bi]);
            cp_async_16(&sBlo[st][n][swz_c<SWZ>(n, c)], &b_lo[bi]);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    // NOTE: exact accumulation of hi and lo per sb -> sum_int_lo + 16*sum_int_hi!
    // Wait: both are ints, exact! Just run d_hi and d_lo for the 4 sbs of group g!
    load_stage(0, 0);
    int d_lo[MT][NT][4] = {};
    int d_hi[MT][NT][4] = {};
    for (int step = 0; step < total_sb; ++step) {
        int st = step & 1;
        if (step + 1 < total_sb) load_stage(step + 1, st ^ 1);
        if (step + 1 < total_sb) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // Load A ONCE, reuse across BOTH hi and lo MMAs!
        u32 a[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int r = wy * WM + mt * 16 + (lane & 15);
            int c = (lane >> 4) & 1;
            ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], &sW[st][r][swz_c<SWZ>(r, c)]);
        }
        // Load B_hi and B_lo and issue 2x MMAs back to back!
#pragma unroll
        for (int nt = 0; nt < NT; nt += 2) {
            int n = wx * WN + nt * 8 + (lane & 15);
            int c = (lane >> 4) & 1;
            u32 bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
            ldmatrix_x4(bh0, bh1, bh2, bh3, &sBhi[st][n][swz_c<SWZ>(n, c)]);
            ldmatrix_x4(bl0, bl1, bl2, bl3, &sBlo[st][n][swz_c<SWZ>(n, c)]);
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
                meta_m[mt][0] = mp[ar];
                meta_m[mt][1] = mp[ar + 8];
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int c0 = min(batch - 1, col0 + wx * WN + nt * 8 + 2 * sub);
                int c1 = min(batch - 1, col0 + wx * WN + nt * 8 + 2 * sub + 1);
                float2 a0 = b_stat[size_t(g) * batch + c0];
                float2 a1 = b_stat[size_t(g) * batch + c1];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    float2 m0 = __half22float2(meta_m[mt][0]);
                    float2 m1 = __half22float2(meta_m[mt][1]);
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
            int j0 = col0 + wx * WN + nt * 8 + 2 * sub;
            int j1 = j0 + 1;
            if (j0 < batch) { y[size_t(j0) * stride + r0] = sum[mt][nt][0]; y[size_t(j0) * stride + r0 + 8] = sum[mt][nt][2]; }
            if (j1 < batch) { y[size_t(j1) * stride + r0] = sum[mt][nt][1]; y[size_t(j1) * stride + r0 + 8] = sum[mt][nt][3]; }
        }
    }
}

// ---------- ZipGEMM Variant 3: SINGLE-ACCUMULATOR K64! Load W(sb=0..3) into SMEM, double-buffer W across g,
// Wait - even better: Variant 3 uses TWO-STAGE sB with 3-STAGE pipeline of k64 (NO, Variant 3 = pure INT8 control?
// NO, check pure INT8 WITH group256 + SMEM ldmatrix as well, AND wait: CHECK `quantize_split_256` cost!) ----------
// **WAIT: IN `zip_gemm_u4_k64`, `w_meta` and `b_stat` epilogue ran ONLY once per 4 sbs (per 256 K)!
// What about `zip_gemm_u4_k64` **PER `gs=64`** (zero group-256 degradation check later!)? Just change `(step & 3) == 3` to every step -> measure exact speed too!**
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

    block * raw_d, * panel_d;
    u32 * packed_buf, * cursor;
    float * x, * y, * y_ref;
    uint4 * q_g256, * w_data, * b_hi, * b_lo;
    half2 * w_meta;
    float2 * b_stat;

    CU(cudaMalloc(&raw_d, raw_b));
    CU(cudaMalloc(&panel_d, raw_b));
    CU(cudaMalloc(&packed_buf, size_t(count / 32) * (1 + header + max_words) * 4));
    CU(cudaMalloc(&cursor, 4));
    CU(cudaMalloc(&x, size_t(k) * batch * 4));
    CU(cudaMalloc(&y, size_t(rows) * batch * 4));
    CU(cudaMalloc(&y_ref, size_t(rows) * batch * 4));
    CU(cudaMalloc(&q_g256, size_t(batch) * kg * 16 * 16 + size_t(batch) * kg * 8));
    CU(cudaMalloc(&w_data, size_t(rows) * kg * 128));
    CU(cudaMalloc(&w_meta, size_t(rows) * kg * 4));
    CU(cudaMalloc(&b_hi, size_t(batch) * kg * 128));
    CU(cudaMalloc(&b_lo, size_t(batch) * kg * 128));
    CU(cudaMalloc(&b_stat, size_t(batch) * kg * 8));

    CU(cudaMemcpy(raw_d, host, raw_b, cudaMemcpyHostToDevice));
    init();
    encode(raw_d, packed_buf, count, cursor, k);
    unpack<true>(packed_buf, panel_d, 0, count, k, 0);

    // Deterministic varied activations (not alternating copies!)
    std::vector<float> h_x(size_t(k) * batch);
    for (int c = 0; c < batch; ++c)
        for (int i = 0; i < k; ++i)
            h_x[size_t(c) * k + i] = sinf(i * 0.007f + c * 0.13f) * (1 + ((i + c * 7) % 73));
    CU(cudaMemcpy(x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    // Reference: G02-D group_mm<false> (INT8 gs=256)
    quantize_groups<false><<<(k * batch + 2047) / 2048, 256>>>(x, q_g256, k * batch / 256, kg);
    double us_g02d = bench_us([&] { group_mm<false>(panel_d, q_g256, y_ref, k, rows, batch, rows, 0); });
    double flops = 2.0 * double(k) * rows * batch;
    printf("G02D_int8_baseline      b=%d us=%.2f tops=%.2f\n", batch, us_g02d, flops / (us_g02d * 1e6));

    // Prepare ZipGEMM layouts (also time quantize_split_256 and reorder_w_panel!)
    double us_rw = bench_us([&] { reorder_w_panel<<<(count + 255) / 256, 256>>>(raw_d, w_data, w_meta, rows, kg); });
    double us_qb = bench_us([&] { quantize_split_256<<<(batch * kg + 7) / 8, 256>>>(x, b_hi, b_lo, b_stat, batch, kg); });
    printf("reorder_w_us=%.2f quantize_split_us=%.2f\n", us_rw, us_qb);

    std::vector<float> ref(size_t(rows) * batch), got(size_t(rows) * batch);
    CU(cudaMemcpy(ref.data(), y_ref, ref.size() * 4, cudaMemcpyDeviceToHost));

    auto check = [&](const char * lbl, auto fn) {
        CU(cudaMemset(y, 0, size_t(rows) * batch * 4));
        fn();
        CU(cudaDeviceSynchronize()); CU(cudaGetLastError());
        CU(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
        double err = 0, den = 0; float maxd = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            double d = got[i] - ref[i];
            err += d * d; den += double(ref[i]) * ref[i];
            maxd = fmaxf(maxd, fabsf(float(d)));
        }
        double us = bench_us(fn);
        printf("%-30s us=%.2f tops=%.2f vs_g02d=%.2fx nmse=%.3g maxd=%.3g\n",
               lbl, us, flops / (us * 1e6), us_g02d / us, err / std::max(1e-30, den), maxd);
    };

    // Single-acc K256 variants:
    check("Z1_u4_256_64x128_2x4_swz", [&] {
        zip_gemm_u4<64, 128, 2, 4, true><<<dim3(rows / 64, (batch + 127) / 128), 256>>>(w_data, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows);
    });
    check("Z2_u4_256_64x128_2x4_noswz", [&] {
        zip_gemm_u4<64, 128, 2, 4, false><<<dim3(rows / 64, (batch + 127) / 128), 256>>>(w_data, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows);
    });
    check("Z3_u4_256_128x64_4x2_swz", [&] {
        zip_gemm_u4<128, 64, 4, 2, true><<<dim3(rows / 128, (batch + 63) / 64), 256>>>(w_data, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows);
    });
    check("Z4_u4_256_128x128_4x2_swz", [&] {
        zip_gemm_u4<128, 128, 4, 2, true><<<dim3(rows / 128, (batch + 127) / 128), 256>>>(w_data, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows);
    });
    // Interleaved K64 variants (load W once!):
    check("K1_u4_k64_64x128_2x4_swz", [&] {
        zip_gemm_u4_k64<64, 128, 2, 4, true><<<dim3(rows / 64, (batch + 127) / 128), 256>>>(w_data, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows);
    });
    check("K2_u4_k64_128x64_4x2_swz", [&] {
        zip_gemm_u4_k64<128, 64, 4, 2, true><<<dim3(rows / 128, (batch + 63) / 64), 256>>>(w_data, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows);
    });
    check("K3_u4_k64_128x128_4x2_swz", [&] {
        zip_gemm_u4_k64<128, 128, 4, 2, true><<<dim3(rows / 128, (batch + 127) / 128), 256>>>(w_data, w_meta, b_hi, b_lo, b_stat, y, kg, rows, batch, rows);
    });
    return 0;
}
