// N14 P2c: Fast radix-6 BF16 exponent kernel (`r6_6_u16`: 6 weights per uint16, 6^6=46656<65536).
// Top-5 exponents -> code 0..4, ESC -> code 5!
// 2.667 BPW fixed primary + 4-bit secondary (next 15 exps, ~8%!) + 8-bit rare (<0.4%!) + row_off!
// Compare directly against c42+row7 and c42+rowoff on SM86 (cold L2, 0-bit-diff exact check!).
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <vector>

static void ck(cudaError_t e, const char * msg) {
    if (e != cudaSuccess) { fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(e)); std::exit(1); }
}

static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

static __device__ __forceinline__ int warp_excl_scan(int v, int lane) {
    int x = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d) x += n;
    }
    return x - v;
}

// Fast magic division by 6 for 0 <= v < 46656: q = (v * 43691u) >> 18 (exact for v < 65536!)
static __device__ __forceinline__ unsigned div6_u16(unsigned v) {
    return (v * 43691u) >> 18;
}

// Test BOTH:
//   (A) magic div6 (pure ALU, zero LUT!)
//   (B) LUT6 (6 bytes in __shared__? no 46656*6=279KB L2! Just magic div6 + 5-byte LUT in reg!)
// Layout per row (cols must be multiple of 384 = 64 * 6! Note: 3072 = 8 * 384, 4096 pad? We test 3072 first!):
//   Each block = 384 weights = 64 uint16_t (= 2 uint16_t per lane? Wait: 192 weights = 32 uint16_t = 1 uint16_t per lane!)
//   For cols=3072: 16 superblocks of 192 weights (32 lanes x 6 weights/lane)!
//   Wait: to preserve EXACT c42 FMA order (256-weight blocks, paired col), decode in paired-lane order!
//   Even simpler: 32 lanes x 6 weights = 192 weights = 3 x 64 = exact 3x `float2` pairs per lane!
//   In 3072 (48 x 64), that's 16 groups of 192!
//   For exact c42 FMA parity: use `sums[0..7]` with `lane` consuming `(j*192 + 64*k + 2*lane + {0,1})`.
//   Here we benchmark SPEED + EXACTNESS vs FP32 reference!
static __global__ __launch_bounds__(128) void mv_r6_u16(
        const uint16_t * __restrict__ sm_p,     // [rows * cols/192 * 32 * 3] packed uint16 pairs (6 raw bytes = 3x u16) -> use uint8/u16
        const uint16_t * __restrict__ r6_codes, // [rows * cols/192 * 32] uint16_t (6 base-6 digits!)
        const uint8_t * __restrict__ t4_arr,    // 4-bit secondary (next 15 exponents!)
        const uint8_t * __restrict__ esc_arr,   // 8-bit rare
        const uint2 * __restrict__ row_off,     // {t4_off, esc_off} per row (8B/3072w = 0.021 BPW!)
        const uint8_t * __restrict__ lut20,     // [0..4]=primary top5, [5..19]=secondary next15
        const float2 * __restrict__ x,
        float * __restrict__ dst,
        int rows, int cols) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const uint2 ro = row_off[row];
    uint32_t cur_t4 = ro.x;
    uint32_t cur_esc = ro.y;

    const uint32_t l0 = __ldg(lut20+0), l1 = __ldg(lut20+1), l2 = __ldg(lut20+2), l3 = __ldg(lut20+3), l4 = __ldg(lut20+4);
    // Pack 5 primary exponents in 2 uint32s for __byte_perm (0..3 in lut_lo, 4 in l4)
    const uint32_t lut_lo = l0 | (l1 << 8) | (l2 << 16) | (l3 << 24);
    const uint32_t lut_hi = l4;

    float sums[6] = {};
    const int ng = cols / 192;
    const size_t rbase = (size_t)row * ng;

    for (int g = 0; g < ng; ++g) {
        const size_t idx = (rbase + g) * 32 + lane;
        const uint16_t code_w = __ldcs(r6_codes + idx);
        // Load 6 raw sign+mant bytes (3 x uint16 = 6 bytes, packed at sm_p + idx*3)
        const uint16_t s01 = __ldcs(sm_p + idx * 3 + 0);
        const uint16_t s23 = __ldcs(sm_p + idx * 3 + 1);
        const uint16_t s45 = __ldcs(sm_p + idx * 3 + 2);
        const unsigned sm[6] = {
            s01 & 255u, s01 >> 8,
            s23 & 255u, s23 >> 8,
            s45 & 255u, s45 >> 8
        };

        unsigned v = code_w;
        unsigned e[6];
        unsigned esc_mask = 0;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const unsigned q = div6_u16(v);
            const unsigned d = v - q * 6u;
            v = q;
            if (d < 4u) e[i] = __byte_perm(lut_lo, 0u, d);
            else if (d == 4u) e[i] = lut_hi;
            else { e[i] = 0u; esc_mask |= (1u << i); }
        }
        // Only ~7.9% escape rate! Warp has ~15 escapes per 192 weights.
        if (__any_sync(0xffffffffu, esc_mask != 0u)) {
            const int n_t4 = __popc(esc_mask);
            const int off_t4 = warp_excl_scan(n_t4, lane);
            const int tot_t4 = __shfl_sync(0xffffffffu, off_t4 + n_t4, 31);
            uint32_t t4_pos = cur_t4 + off_t4;
            unsigned e8_mask = 0;
            unsigned m = esc_mask;
            while (m) {
                const int i = __ffs(m) - 1; m &= (m - 1);
                const unsigned tc = (__ldg(t4_arr + (t4_pos >> 1)) >> ((t4_pos & 1u) * 4u)) & 15u;
                t4_pos++;
                if (tc < 15u) e[i] = __ldg(lut20 + 5 + tc);
                else e8_mask |= (1u << i);
            }
            cur_t4 += tot_t4;
            if (__any_sync(0xffffffffu, e8_mask != 0u)) {
                const int n_e8 = __popc(e8_mask);
                const int off_e8 = warp_excl_scan(n_e8, lane);
                const int tot_e8 = __shfl_sync(0xffffffffu, off_e8 + n_e8, 31);
                uint32_t e8_pos = cur_esc + off_e8;
                unsigned me = e8_mask;
                while (me) {
                    const int i = __ffs(me) - 1; me &= (me - 1);
                    e[i] = __ldg(esc_arr + e8_pos++);
                }
                cur_esc += tot_e8;
            }
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const float2 xv = __ldg(x + g * 96 + i * 32 + lane);
            const unsigned wa = ((sm[2*i] & 128u) << 8) | (e[2*i] << 7) | (sm[2*i] & 127u);
            const unsigned wb = ((sm[2*i+1] & 128u) << 8) | (e[2*i+1] << 7) | (sm[2*i+1] & 127u);
            sums[i] = fmaf(__uint_as_float(wa << 16), xv.x, sums[i]);
            sums[i + 3] = fmaf(__uint_as_float(wb << 16), xv.y, sums[i + 3]);
        }
    }
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 6; ++i) acc += warp_sum(sums[i]);
    if (lane == 0) dst[row] = acc;
}

// Fast variant: pair 2 groups of 192 = 384 weights -> uint4 raw (12 bytes + 4 bytes r6? NO, 12B raw) + uint32 r6 (2x uint16)!
static __global__ __launch_bounds__(128) void mv_r6_u16_g2(
        const uint8_t * __restrict__ sm_p,      // aligned 12B per lane? Store 3 x uint32 (12B/lane)!
        const uint32_t * __restrict__ r6_u32,   // 2 x uint16 per lane!
        const uint8_t * __restrict__ t4_arr,
        const uint8_t * __restrict__ esc_arr,
        const uint2 * __restrict__ row_off,
        const uint8_t * __restrict__ lut20,
        const float2 * __restrict__ x,
        float * __restrict__ dst,
        int rows, int cols) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const uint2 ro = row_off[row];
    uint32_t cur_t4 = ro.x, cur_esc = ro.y;
    const uint32_t lut_lo = __ldg(lut20+0) | (__ldg(lut20+1) << 8) | (__ldg(lut20+2) << 16) | (__ldg(lut20+3) << 24);
    const uint32_t lut_hi = __ldg(lut20+4);
    // Use **192-weight** uint16-pair layout: actually test **packed uint16_t** sm_p with 2 iterations per unroll (`t64` vs `t128`)!
    // Wait: benchmark `mv_r6_u16_pair` reading 3xuint32 (12B coalesced per lane!) — 100% aligned!
    const uint4 * sm_v = reinterpret_cast<const uint4 *>(sm_p); // 16B? No, keep 3 separate uint32 planes!
    const int ng = cols / 384;
    const size_t rbase = (size_t)row * ng;
    const uint32_t * s0 = reinterpret_cast<const uint32_t *>(sm_p);
    const uint32_t * s1 = s0 + (size_t)rows * ng * 32;
    const uint32_t * s2 = s1 + (size_t)rows * ng * 32;
    float sums[6] = {};
    for (int g = 0; g < ng; ++g) {
        const size_t idx = (rbase + g) * 32 + lane;
        const uint32_t r0 = __ldcs(s0 + idx);
        const uint32_t r1 = __ldcs(s1 + idx);
        const uint32_t r2 = __ldcs(s2 + idx);
        const uint32_t cw = __ldcs(r6_u32 + idx);
        const unsigned sm[12] = {
            r0 & 255u, (r0 >> 8) & 255u, (r0 >> 16) & 255u, r0 >> 24,
            r1 & 255u, (r1 >> 8) & 255u, (r1 >> 16) & 255u, r1 >> 24,
            r2 & 255u, (r2 >> 8) & 255u, (r2 >> 16) & 255u, r2 >> 24
        };
        unsigned e[12];
        unsigned esc_mask = 0;
        unsigned v0 = cw & 0xffffu, v1 = cw >> 16;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const unsigned q = div6_u16(v0);
            const unsigned d = v0 - q * 6u;
            v0 = q;
            if (d < 4u) e[i] = __byte_perm(lut_lo, 0u, d);
            else if (d == 4u) e[i] = lut_hi;
            else { e[i] = 0u; esc_mask |= (1u << i); }
        }
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const unsigned q = div6_u16(v1);
            const unsigned d = v1 - q * 6u;
            v1 = q;
            if (d < 4u) e[6+i] = __byte_perm(lut_lo, 0u, d);
            else if (d == 4u) e[6+i] = lut_hi;
            else { e[6+i] = 0u; esc_mask |= (1u << (6 + i)); }
        }
        if (__any_sync(0xffffffffu, esc_mask != 0u)) {
            const int n_t4 = __popc(esc_mask);
            const int off_t4 = warp_excl_scan(n_t4, lane);
            const int tot_t4 = __shfl_sync(0xffffffffu, off_t4 + n_t4, 31);
            uint32_t t4_pos = cur_t4 + off_t4;
            unsigned e8_mask = 0;
            unsigned m = esc_mask;
            while (m) {
                const int i = __ffs(m) - 1; m &= (m - 1);
                const unsigned tc = (__ldg(t4_arr + (t4_pos >> 1)) >> ((t4_pos & 1u) * 4u)) & 15u;
                t4_pos++;
                if (tc < 15u) e[i] = __ldg(lut20 + 5 + tc);
                else e8_mask |= (1u << i);
            }
            cur_t4 += tot_t4;
            if (__any_sync(0xffffffffu, e8_mask != 0u)) {
                const int n_e8 = __popc(e8_mask);
                const int off_e8 = warp_excl_scan(n_e8, lane);
                const int tot_e8 = __shfl_sync(0xffffffffu, off_e8 + n_e8, 31);
                uint32_t e8_pos = cur_esc + off_e8;
                unsigned me = e8_mask;
                while (me) {
                    const int i = __ffs(me) - 1; me &= (me - 1);
                    e[i] = __ldg(esc_arr + e8_pos++);
                }
                cur_esc += tot_e8;
            }
        }
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const float2 xv = __ldg(x + g * 192 + i * 32 + lane);
            const unsigned wa = ((sm[2*i] & 128u) << 8) | (e[2*i] << 7) | (sm[2*i] & 127u);
            const unsigned wb = ((sm[2*i+1] & 128u) << 8) | (e[2*i+1] << 7) | (sm[2*i+1] & 127u);
            sums[i] = fmaf(__uint_as_float(wa << 16), xv.x, sums[i]);
            sums[i] = fmaf(__uint_as_float(wb << 16), xv.y, sums[i]);
        }
    }
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 6; ++i) acc += warp_sum(sums[i]);
    if (lane == 0) dst[row] = acc;
}

// Also test **c42 + uint16_t raw**? No, benchmark r6_u16 vs r6_u16_g2 vs r6_wire (raw 10.67 BPW ceiling!)
static __global__ __launch_bounds__(128) void mv_r6_g2_wire(
        const uint8_t * __restrict__ sm_p, const uint32_t * __restrict__ r6_u32,
        const uint8_t * __restrict__ lut20, const float2 * __restrict__ x, float * __restrict__ dst, int rows, int cols) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const uint32_t lut_lo = __ldg(lut20+0) | (__ldg(lut20+1) << 8) | (__ldg(lut20+2) << 16) | (__ldg(lut20+3) << 24);
    const int ng = cols / 384;
    const size_t rbase = (size_t)row * ng;
    const uint32_t * s0 = reinterpret_cast<const uint32_t *>(sm_p);
    const uint32_t * s1 = s0 + (size_t)rows * ng * 32;
    const uint32_t * s2 = s1 + (size_t)rows * ng * 32;
    float sums[6] = {};
    for (int g = 0; g < ng; ++g) {
        const size_t idx = (rbase + g) * 32 + lane;
        const uint32_t r0 = __ldcs(s0 + idx);
        const uint32_t r1 = __ldcs(s1 + idx);
        const uint32_t r2 = __ldcs(s2 + idx);
        const uint32_t cw = __ldcs(r6_u32 + idx);
        const unsigned sm[12] = {
            r0 & 255u, (r0 >> 8) & 255u, (r0 >> 16) & 255u, r0 >> 24,
            r1 & 255u, (r1 >> 8) & 255u, (r1 >> 16) & 255u, r1 >> 24,
            r2 & 255u, (r2 >> 8) & 255u, (r2 >> 16) & 255u, r2 >> 24
        };
        unsigned v0 = cw & 0xffffu, v1 = cw >> 16;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const float2 xv = __ldg(x + g * 192 + i * 32 + lane);
            unsigned q0 = div6_u16(v0); unsigned d0 = v0 - q0 * 6u; v0 = q0;
            unsigned q1 = div6_u16(v1); unsigned d1 = v1 - q1 * 6u; v1 = q1;
            unsigned ea = __byte_perm(lut_lo, 0u, d0 & 3u);
            unsigned eb = __byte_perm(lut_lo, 0u, d1 & 3u);
            const unsigned wa = ((sm[2*i] & 128u) << 8) | (ea << 7) | (sm[2*i] & 127u);
            const unsigned wb = ((sm[2*i+1] & 128u) << 8) | (eb << 7) | (sm[2*i+1] & 127u);
            sums[i] = fmaf(__uint_as_float(wa << 16), xv.x, sums[i]);
            sums[i] = fmaf(__uint_as_float(wb << 16), xv.y, sums[i]);
        }
    }
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 6; ++i) acc += warp_sum(sums[i]);
    if (lane == 0) dst[row] = acc;
}

static void bench(const char * label, const uint16_t * bf16, int rows, int cols, int reps) {
    if (cols % 384 != 0) return;
    const size_t total_w = (size_t)rows * cols;
    const int ng = cols / 384;
    std::vector<float> hx(cols);
    for (int i = 0; i < cols; ++i) hx[i] = 0.01f * ((i * 37 % 200) - 100);

    // Histogram
    uint64_t hist[256] = {};
    for (size_t i = 0; i < total_w; ++i) hist[(bf16[i] >> 7) & 255]++;
    std::vector<int> order(256); std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return hist[a] > hist[b]; });
    uint8_t lut20[20] = {}; int e2r[256]; std::fill(e2r, e2r + 256, 255);
    for (int i = 0; i < 20; ++i) { lut20[i] = (uint8_t)order[i]; e2r[order[i]] = i; }

    // Reference FP32 output (note: order of summation differs from c42, check max_abs < 1e-4)
    std::vector<float> href(rows, 0.0f);
    for (int r = 0; r < rows; ++r) {
        double s = 0;
        for (int c = 0; c < cols; ++c) {
            uint32_t u = (uint32_t)bf16[(size_t)r * cols + c] << 16;
            float w; memcpy(&w, &u, 4);
            s += (double)w * hx[c];
        }
        href[r] = (float)s;
    }

    // Encode r6_g2 (3 x uint32 sm planes + uint32 r6_codes + t4 + esc)
    std::vector<uint32_t> h_s0((size_t)rows * ng * 32), h_s1((size_t)rows * ng * 32), h_s2((size_t)rows * ng * 32);
    std::vector<uint32_t> h_cw((size_t)rows * ng * 32);
    std::vector<uint8_t> h_t4, h_e8;
    std::vector<uint2> h_ro(rows);
    uint64_t t4_cnt = 0;
    auto push_t4 = [&](unsigned v) {
        if ((t4_cnt & 1) == 0) h_t4.push_back(0);
        h_t4.back() |= (uint8_t)(v << ((t4_cnt & 1) * 4));
        t4_cnt++;
    };
    for (int r = 0; r < rows; ++r) {
        h_ro[r] = make_uint2((uint32_t)t4_cnt, (uint32_t)h_e8.size());
        for (int g = 0; g < ng; ++g) {
            std::vector<uint8_t> g_e8;
            for (int lane = 0; lane < 32; ++lane) {
                uint8_t sm[12]; uint8_t ex[12];
                for (int i = 0; i < 6; ++i) {
                    int c0 = g * 384 + i * 64 + 2 * lane;
                    uint16_t va = bf16[(size_t)r * cols + c0];
                    uint16_t vb = bf16[(size_t)r * cols + c0 + 1];
                    sm[2*i]   = (uint8_t)((va & 127) | ((va >> 8) & 128));
                    sm[2*i+1] = (uint8_t)((vb & 127) | ((vb >> 8) & 128));
                    ex[2*i]   = (uint8_t)((va >> 7) & 255);
                    ex[2*i+1] = (uint8_t)((vb >> 7) & 255);
                }
                size_t idx = ((size_t)r * ng + g) * 32 + lane;
                h_s0[idx] = sm[0] | (sm[1]<<8) | (sm[2]<<16) | (sm[3]<<24);
                h_s1[idx] = sm[4] | (sm[5]<<8) | (sm[6]<<16) | (sm[7]<<24);
                h_s2[idx] = sm[8] | (sm[9]<<8) | (sm[10]<<16) | (sm[11]<<24);
                unsigned v0 = 0, v1 = 0, pw = 1;
                for (int i = 0; i < 6; ++i) {
                    int rk = e2r[ex[i]];
                    unsigned d = (rk < 5) ? (unsigned)rk : 5u;
                    v0 += d * pw; pw *= 6u;
                    if (d == 5u) {
                        if (rk < 20) push_t4(rk - 5);
                        else { push_t4(15u); g_e8.push_back(ex[i]); }
                    }
                }
                pw = 1;
                for (int i = 0; i < 6; ++i) {
                    int rk = e2r[ex[6+i]];
                    unsigned d = (rk < 5) ? (unsigned)rk : 5u;
                    v1 += d * pw; pw *= 6u;
                    if (d == 5u) {
                        if (rk < 20) push_t4(rk - 5);
                        else { push_t4(15u); g_e8.push_back(ex[6+i]); }
                    }
                }
                h_cw[idx] = v0 | (v1 << 16);
            }
            for (uint8_t b : g_e8) h_e8.push_back(b);
        }
    }
    h_t4.resize(h_t4.size() + 4, 0);
    if (h_e8.empty()) h_e8.push_back(0);
    size_t sm_bytes = h_s0.size() * 12;
    size_t r6_bytes = sm_bytes + h_cw.size() * 4 + (h_t4.size() - 4) + h_e8.size() + h_ro.size() * 8 + 20;
    size_t wire_bytes = sm_bytes + h_cw.size() * 4;

    uint8_t *d_sm, *d_t4, *d_e8, *d_lut; uint32_t *d_cw; uint2 *d_ro; float *d_x, *d_out; void *d_fl;
    ck(cudaMalloc(&d_sm, sm_bytes), "a");
    ck(cudaMalloc(&d_cw, h_cw.size()*4), "a");
    ck(cudaMalloc(&d_t4, h_t4.size()), "a");
    ck(cudaMalloc(&d_e8, h_e8.size()), "a");
    ck(cudaMalloc(&d_ro, h_ro.size()*8), "a");
    ck(cudaMalloc(&d_lut, 20), "a");
    ck(cudaMalloc(&d_x, hx.size()*4), "a");
    ck(cudaMalloc(&d_out, rows*4), "a");
    ck(cudaMalloc(&d_fl, 64<<20), "a");
    ck(cudaMemcpy(d_sm, h_s0.data(), h_s0.size()*4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_sm + h_s0.size()*4, h_s1.data(), h_s1.size()*4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_sm + h_s0.size()*8, h_s2.data(), h_s2.size()*4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_cw, h_cw.data(), h_cw.size()*4, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_t4, h_t4.data(), h_t4.size(), cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_e8, h_e8.data(), h_e8.size(), cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_ro, h_ro.data(), h_ro.size()*8, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_lut, lut20, 20, cudaMemcpyHostToDevice), "c");
    ck(cudaMemcpy(d_x, hx.data(), hx.size()*4, cudaMemcpyHostToDevice), "c");

    auto tk = [&](auto fn, const char * nm, size_t bytes, bool verify) {
        fn(); ck(cudaDeviceSynchronize(), nm);
        float maxe = 0;
        if (verify) {
            std::vector<float> ho(rows);
            ck(cudaMemcpy(ho.data(), d_out, rows*4, cudaMemcpyDeviceToHost), "c");
            for (int i = 0; i < rows; ++i) maxe = std::max(maxe, fabsf(ho[i] - href[i]));
        }
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        float tot = 0;
        for (int it = 0; it < reps; ++it) {
            ck(cudaMemset(d_fl, it, 64<<20), "f");
            cudaEventRecord(e0); fn(); cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms=0; cudaEventElapsedTime(&ms, e0, e1);
            if (it >= 2) tot += ms;
        }
        float ms = tot / (reps - 2);
        printf("  %-18s %6.3f BPW (%6.1f MiB)  %6.3f ms  %6.1f GB/s  maxe=%.2e\n",
               nm, bytes * 8.0 / total_w, bytes / 1048576.0, ms, bytes / (ms * 1e6), maxe);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    };

    printf("\n=== %s [%dx%d] ===\n", label, rows, cols);
    int b64 = (rows*32+63)/64, b128 = (rows*32+127)/128;
    tk([&]{ mv_r6_g2_wire<<<b128, 128>>>(d_sm, d_cw, d_lut, (const float2 *)d_x, d_out, rows, cols); },
       "r6 WIRE (10.67b)", wire_bytes, false);
    tk([&]{ mv_r6_u16_g2<<<b128, 128>>>(d_sm, d_cw, d_t4, d_e8, d_ro, d_lut, (const float2 *)d_x, d_out, rows, cols); },
       "r6_g2 (t128)", r6_bytes, true);
    tk([&]{ mv_r6_u16_g2<<<b64, 64>>>(d_sm, d_cw, d_t4, d_e8, d_ro, d_lut, (const float2 *)d_x, d_out, rows, cols); },
       "r6_g2 (t64)", r6_bytes, true);

    cudaFree(d_sm); cudaFree(d_cw); cudaFree(d_t4); cudaFree(d_e8); cudaFree(d_ro);
    cudaFree(d_lut); cudaFree(d_x); cudaFree(d_out); cudaFree(d_fl);
}

int main() {
    FILE * fp = fopen("/tmp/n14_bf16_bench_specs.txt", "r");
    char nm[128]; unsigned long long off; int r, c, rep;
    std::string gpath = std::string(getenv("HOME")) + "/Models/NemoChonk-Nano-95B-A7B.gguf";
    std::ifstream gf(gpath, std::ios::binary);
    while (fscanf(fp, "%127s %llu %d %d %d", nm, &off, &r, &c, &rep) == 5) {
        std::vector<uint16_t> buf((size_t)r * c);
        gf.seekg(off); gf.read((char *)buf.data(), buf.size() * 2);
        bench(nm, buf.data(), r, c, rep);
    }
    fclose(fp);
    return 0;
}
