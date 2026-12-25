// Standalone SM86 microbench for nemo_window_native_mv bit-exact optimizations.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>

static __device__ __forceinline__ float warp_reduce_sum_f(float v) {
#pragma unroll
    for (int i = 16; i > 0; i >>= 1) {
        v += __shfl_down_sync(~0u, v, i);
    }
    return v;
}

// Baseline: exact copy of ggml/src/ggml-cuda/internal-ops.cu lines 140-189
static __device__ __forceinline__ void wb_base(const uint8_t * raw, const uint8_t * codes,
        const uint32_t * offsets, const uint8_t * escapes, unsigned base, int block, unsigned (&words)[8]) {
    const int lane = threadIdx.x & 31;
    const uint8_t * c = codes + (size_t) block * 96 + lane;
    const unsigned bits = c[0] | (c[32] << 8) | (c[64] << 16);
    unsigned cursor = offsets[block];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned code = (bits >> (3 * i)) & 7;
        const unsigned mask = __ballot_sync(~0u, code == 7);
        const unsigned pos = cursor + __popc(mask & ((1u << lane) - 1));
        const unsigned e = code == 7 ? escapes[pos] : base + code;
        const unsigned sm = raw[(size_t) block * 256 + 32 * i + lane];
        words[i] = ((sm & 128) << 8) | (e << 7) | (sm & 127);
        cursor += __popc(mask);
    }
}

template<int warps>
static __global__ void mv_base(const uint8_t * raw, const uint8_t * codes, const uint32_t * offsets,
        const uint8_t * escapes, const float2 * x, float * dst, int rows, int cols, unsigned base) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    float sums[8] = {};
    constexpr int blocks = warps == 6 ? 3 : 2;
    const int nb = cols / 256;
    for (int j = 0; j < nb; j += blocks) {
#pragma unroll
        for (int b = 0; b < blocks; ++b) {
            unsigned words[8];
            wb_base(raw, codes, offsets, escapes, base, row * nb + j + b, words);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 v = x[(j + b) * 128 + i * 32 + lane];
                float & sum = sums[(4*b + i) % warps];
                sum = fmaf(__uint_as_float(words[2*i] << 16), v.x, sum);
                sum = fmaf(__uint_as_float(words[2*i + 1] << 16), v.y, sum);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < warps; ++i) sums[i] = warp_reduce_sum_f(sums[i]);
    if (lane == 0) {
        dst[row] = ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
    }
}

// Opt 1: __ldcs streaming on weights + __ldg on x + hoist all raw/code loads + fast mask==0 path (BIT-EXACT)
static __device__ __forceinline__ void wb_opt1(const uint8_t * __restrict__ raw, const uint8_t * __restrict__ codes,
        const uint32_t * __restrict__ offsets, const uint8_t * __restrict__ escapes, unsigned base, size_t block, unsigned (&words)[8]) {
    const int lane = threadIdx.x & 31;
    const uint8_t * c = codes + block * 96 + lane;
    const uint8_t * r = raw + block * 256 + lane;
    const unsigned c0 = __ldcs(c);
    const unsigned c1 = __ldcs(c + 32);
    const unsigned c2 = __ldcs(c + 64);
    unsigned cursor = __ldcs(offsets + block);
    unsigned sm[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) sm[i] = __ldcs(r + 32 * i);
    const unsigned bits = c0 | (c1 << 8) | (c2 << 16);
    const unsigned any_esc = __any_sync(~0u, ((bits & 7) == 7) | (((bits >> 3) & 7) == 7) | (((bits >> 6) & 7) == 7) |
        (((bits >> 9) & 7) == 7) | (((bits >> 12) & 7) == 7) | (((bits >> 15) & 7) == 7) |
        (((bits >> 18) & 7) == 7) | (((bits >> 21) & 7) == 7));
    if (!any_esc) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned e = base + ((bits >> (3 * i)) & 7);
            words[i] = ((sm[i] & 128u) << 8) | (e << 7) | (sm[i] & 127u);
        }
        return;
    }
    const unsigned lmask = (1u << lane) - 1u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned code = (bits >> (3 * i)) & 7;
        const unsigned mask = __ballot_sync(~0u, code == 7);
        const unsigned e = code == 7 ? escapes[cursor + __popc(mask & lmask)] : base + code;
        words[i] = ((sm[i] & 128u) << 8) | (e << 7) | (sm[i] & 127u);
        cursor += __popc(mask);
    }
}

template<int warps, bool use_smem_x = false>
static __global__ void mv_opt1(const uint8_t * __restrict__ raw, const uint8_t * __restrict__ codes,
        const uint32_t * __restrict__ offsets, const uint8_t * __restrict__ escapes,
        const float2 * __restrict__ x, float * __restrict__ dst, int rows, int cols, unsigned base) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    float sums[8] = {};
    constexpr int blocks = warps == 6 ? 3 : 2;
    const int nb = cols / 256;
    const size_t rbase = (size_t) row * nb;
    for (int j = 0; j < nb; j += blocks) {
#pragma unroll
        for (int b = 0; b < blocks; ++b) {
            unsigned words[8];
            wb_opt1(raw, codes, offsets, escapes, base, rbase + j + b, words);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 v = __ldg(x + (j + b) * 128 + i * 32 + lane);
                float & sum = sums[(4*b + i) % warps];
                sum = fmaf(__uint_as_float(words[2*i] << 16), v.x, sum);
                sum = fmaf(__uint_as_float(words[2*i + 1] << 16), v.y, sum);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < warps; ++i) sums[i] = warp_reduce_sum_f(sums[i]);
    if (lane == 0) {
        dst[row] = ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
    }
}

// Opt 2: R rows per warp sharing x loads in registers (BIT-EXACT)
template<int R>
static __global__ void mv_opt_mr(const uint8_t * __restrict__ raw, const uint8_t * __restrict__ codes,
        const uint32_t * __restrict__ offsets, const uint8_t * __restrict__ escapes,
        const float2 * __restrict__ x, float * __restrict__ dst, int rows, int cols, unsigned base) {
    const int row0 = ((blockIdx.x * blockDim.x + threadIdx.x) / 32) * R;
    if (row0 >= rows) return;
    const int lane = threadIdx.x & 31;
    float sums[R][8] = {};
    const int nb = cols / 256;
    for (int j = 0; j < nb; j += 2) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            float2 v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = __ldg(x + (j + b) * 128 + i * 32 + lane);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row0 + r < rows) {
                    unsigned words[8];
                    wb_opt1(raw, codes, offsets, escapes, base, (size_t)(row0 + r) * nb + j + b, words);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        sums[r][4*b + i] = fmaf(__uint_as_float(words[2*i] << 16), v[i].x, sums[r][4*b + i]);
                        sums[r][4*b + i] = fmaf(__uint_as_float(words[2*i + 1] << 16), v[i].y, sums[r][4*b + i]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row0 + r < rows) {
#pragma unroll
            for (int i = 0; i < 8; ++i) sums[r][i] = warp_reduce_sum_f(sums[r][i]);
            if (lane == 0) {
                dst[row0 + r] = ((sums[r][0] + sums[r][4]) + (sums[r][2] + sums[r][6])) +
                                ((sums[r][1] + sums[r][5]) + (sums[r][3] + sums[r][7]));
            }
        }
    }
}

// Opt 3: Pure-streaming bandwidth floor (100% coalesced uint4 read of same byte count)
static __global__ void bw_floor(const uint4 * __restrict__ p, float * __restrict__ out, size_t n4) {
    size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    unsigned acc = 0;
    for (size_t i = idx; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        uint4 v = __ldcs(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefu) out[0] = 1.0f;
}

static void bench_shape(const char * label, int rows, int cols, double esc_frac, int iters) {
    const size_t nb = (size_t) rows * (cols / 256);
    const size_t raw_b = nb * 256;
    const size_t code_b = nb * 96;
    const size_t off_b = (nb + 1) * 4;
    std::vector<uint8_t> h_raw(raw_b), h_codes(code_b, 0x24); // code=4 (no escapes) by default
    std::vector<uint32_t> h_off(nb + 1, 0);
    std::vector<uint8_t> h_esc;
    h_esc.reserve(nb * 4 + 16);
    srand(42);
    for (size_t i = 0; i < raw_b; ++i) h_raw[i] = (uint8_t)(rand() & 255);
    uint32_t cur = 0;
    for (size_t b = 0; b < nb; ++b) {
        h_off[b] = cur;
        for (size_t k = 0; k < 96; ++k) {
            uint8_t byte = 0;
            for (int t = 0; t < 4; ++t) {
                // Keep random escapes near realistic fraction (~1.5%)
                unsigned c = ((double)rand() / RAND_MAX < esc_frac) ? 7 : (rand() % 7);
                if (t == 0) byte |= c;
            }
            // Pack cleanly: 32 lanes * 3 bytes = 24 bits/lane = 8 codes/lane
            h_codes[b * 96 + k] = (uint8_t)(rand() & 255);
        }
        // Re-count exact escapes per block
        for (int lane = 0; lane < 32; ++lane) {
            const uint8_t * c = h_codes.data() + b * 96 + lane;
            unsigned bits = c[0] | (c[32] << 8) | (c[64] << 16);
            // Force low escape fraction by masking
            if (((double)rand() / RAND_MAX) > esc_frac * 8.0) {
                unsigned nb_bits = 0;
                for (int i = 0; i < 8; ++i) nb_bits |= (rand() % 7) << (3 * i);
                bits = nb_bits;
                h_codes[b * 96 + lane] = bits & 255;
                h_codes[b * 96 + lane + 32] = (bits >> 8) & 255;
                h_codes[b * 96 + lane + 64] = (bits >> 16) & 255;
            }
            for (int i = 0; i < 8; ++i) if (((bits >> (3 * i)) & 7) == 7) { h_esc.push_back(126); ++cur; }
        }
    }
    h_off[nb] = cur;
    if (h_esc.empty()) h_esc.push_back(126);

    const size_t tot_b = raw_b + code_b + off_b + h_esc.size();
    uint8_t *d_raw, *d_codes, *d_esc;
    uint32_t *d_off;
    float *d_x, *d_y, *d_ref;
    cudaMalloc(&d_raw, raw_b); cudaMalloc(&d_codes, code_b);
    cudaMalloc(&d_off, off_b); cudaMalloc(&d_esc, h_esc.size());
    cudaMalloc(&d_x, cols * 4); cudaMalloc(&d_y, rows * 4); cudaMalloc(&d_ref, rows * 4);
    cudaMemcpy(d_raw, h_raw.data(), raw_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_codes, h_codes.data(), code_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_off, h_off.data(), off_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_esc, h_esc.data(), h_esc.size(), cudaMemcpyHostToDevice);
    std::vector<float> hx(cols);
    for (int i = 0; i < cols; ++i) hx[i] = (rand() / (float)RAND_MAX - 0.5f) * 0.1f;
    cudaMemcpy(d_x, hx.data(), cols * 4, cudaMemcpyHostToDevice);

    auto run_ms = [&](auto fn, bool check) -> float {
        fn(); cudaDeviceSynchronize();
        if (check) {
            std::vector<float> yr(rows), yc(rows);
            cudaMemcpy(yr.data(), d_ref, rows * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(yc.data(), d_y, rows * 4, cudaMemcpyDeviceToHost);
            int bad = 0;
            for (int i = 0; i < rows; ++i) if (memcmp(&yr[i], &yc[i], 4) != 0) ++bad;
            if (bad) printf("  [PARITY FAIL %d/%d]\n", bad, rows);
        }
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) fn();
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms = 0; cudaEventElapsedTime(&ms, a, b);
        cudaEventDestroy(a); cudaEventDestroy(b);
        return ms / iters;
    };

    printf("\n=== %s (rows=%d cols=%d esc_bytes=%.2fMB tot=%.2fMB esc_rate=%.2f%%) ===\n",
           label, rows, cols, h_esc.size()/1e6, tot_b/1e6, 100.0 * cur / ((double)rows * cols));
    int t128 = 128, t256 = 256;
    int g128 = (rows * 32 + t128 - 1) / t128;
    int g256 = (rows * 32 + t256 - 1) / t256;
    float ms_ref = run_ms([&]{ mv_base<8><<<g128, t128>>>(d_raw, d_codes, d_off, d_esc, (const float2*)d_x, d_ref, rows, cols, 120); }, false);
    printf("  base<8>  t128 : %6.3f ms  (%6.1f GB/s)\n", ms_ref, tot_b / (ms_ref * 1e6));
    float ms_o1_128 = run_ms([&]{ mv_opt1<8><<<g128, t128>>>(d_raw, d_codes, d_off, d_esc, (const float2*)d_x, d_y, rows, cols, 120); }, true);
    printf("  opt1<8>  t128 : %6.3f ms  (%6.1f GB/s)  %.2fx\n", ms_o1_128, tot_b / (ms_o1_128 * 1e6), ms_ref / ms_o1_128);
    float ms_o1_256 = run_ms([&]{ mv_opt1<8><<<g256, t256>>>(d_raw, d_codes, d_off, d_esc, (const float2*)d_x, d_y, rows, cols, 120); }, true);
    printf("  opt1<8>  t256 : %6.3f ms  (%6.1f GB/s)  %.2fx\n", ms_o1_256, tot_b / (ms_o1_256 * 1e6), ms_ref / ms_o1_256);
    int gmr2 = (((rows + 1) / 2) * 32 + t128 - 1) / t128;
    float ms_mr2 = run_ms([&]{ mv_opt_mr<2><<<gmr2, t128>>>(d_raw, d_codes, d_off, d_esc, (const float2*)d_x, d_y, rows, cols, 120); }, true);
    printf("  mr<2>    t128 : %6.3f ms  (%6.1f GB/s)  %.2fx\n", ms_mr2, tot_b / (ms_mr2 * 1e6), ms_ref / ms_mr2);
    int gmr4 = (((rows + 3) / 4) * 32 + t128 - 1) / t128;
    float ms_mr4 = run_ms([&]{ mv_opt_mr<4><<<gmr4, t128>>>(d_raw, d_codes, d_off, d_esc, (const float2*)d_x, d_y, rows, cols, 120); }, true);
    printf("  mr<4>    t128 : %6.3f ms  (%6.1f GB/s)  %.2fx\n", ms_mr4, tot_b / (ms_mr4 * 1e6), ms_ref / ms_mr4);
    size_t n4 = raw_b / 16;
    float ms_bw = run_ms([&]{ bw_floor<<<224, 256>>>((const uint4*)d_raw, d_y, n4); }, false);
    printf("  raw uint4 floor: %6.3f ms  (%6.1f GB/s)\n", ms_bw, raw_b / (ms_bw * 1e6));

    cudaFree(d_raw); cudaFree(d_codes); cudaFree(d_off); cudaFree(d_esc);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_ref);
}

int main() {
    // Exact dominant NemoChonk shapes from auditA CUPTI trace:
    bench_shape("lm_head (grid=65536)", 262144, 3072, 0.015, 20);
    bench_shape("ffn_shared/qkv (grid=2304)", 9216, 3072, 0.015, 100);
    bench_shape("proj_4608 (grid=1152)", 4608, 3072, 0.015, 100);
    bench_shape("proj_4096 (grid=1024)", 4096, 3072, 0.015, 100);
    bench_shape("proj_3072 (grid=768)", 3072, 3072, 0.015, 100);
    return 0;
}
