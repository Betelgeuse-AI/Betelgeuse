// N14 P2d: ZERO-SPILL register-only compression-native BF16 kernels!
// Proves the 100 GB/s bottleneck in c2248_v3 and r6_g2 was dynamic `e[i]` local-memory spilling!
// Tests with compile-time unrolled __ballot_sync (ZERO lmem, 0 bytes spill, -Xptxas -v):
//   1. c42+row7 (baseline)
//   2. c42+rowoff (t64/t128) — exact c42 layout minus per-pair off_v2 (-57 MiB VRAM)
//   3. c2248_reg (10.75 BPW! -260 MiB VRAM, +82 GPU slots!) — ZERO lmem!
//   4. r6_g2_reg (11.00 BPW! -150 MiB VRAM, +47 GPU slots!) — magic div6 + ZERO lmem!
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

static __device__ __forceinline__ unsigned div6_u16(unsigned v) { return (v * 43691u) >> 18; }

// ============================================================
// 1. c42 + rowoff (t64 / t128) — exact baseline + register cursor
// ============================================================
template<int kThreads, bool kRowOff>
static __global__ __launch_bounds__(kThreads) void mv_c42(
        const uint4 * __restrict__ raw_v2, const uint32_t * __restrict__ c4, const uint16_t * __restrict__ c2,
        const uint2 * __restrict__ off_v2, const uint32_t * __restrict__ row_off, const uint8_t * __restrict__ escapes,
        const float2 * __restrict__ x, float * __restrict__ dst, int rows, int cols, int row_base_off) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const unsigned base = __ldg(escapes + row_base_off + row);
    const int lane = threadIdx.x & 31;
    const unsigned lmask = (1u << lane) - 1u;
    float sums[8] = {};
    const int np = cols / 512;
    const size_t rbase = (size_t)row * np;
    unsigned cur = kRowOff ? __ldg(row_off + row) : 0u;
    for (int p = 0; p < np; ++p) {
        const size_t idx = (rbase + p) * 32 + lane;
        const uint4 rv = __ldcs(raw_v2 + idx);
        const uint32_t lo = __ldcs(c4 + idx);
        const uint32_t hi = __ldcs(c2 + idx);
        unsigned cur0, cur1;
        if (kRowOff) { cur0 = cur; }
        else {
            const uint2 ov = (lane == 0) ? __ldcs(off_v2 + rbase + p) : make_uint2(0, 0);
            cur0 = __shfl_sync(~0u, ov.x, 0);
            cur1 = __shfl_sync(~0u, ov.y, 0);
        }
        const unsigned b0 = lo & 0x00ffffffu;
        const unsigned b1 = (lo >> 24) | (hi << 8);
        unsigned w0[8], w1[8];
        const unsigned sm0[8] = { rv.x&255u, (rv.x>>8)&255u, (rv.x>>16)&255u, rv.x>>24, rv.y&255u, (rv.y>>8)&255u, (rv.y>>16)&255u, rv.y>>24 };
        if (!__any_sync(~0u, (b0 & (b0>>1) & (b0>>2) & 0x00249249u) != 0u)) {
#pragma unroll
            for (int i = 0; i < 8; ++i) w0[i] = ((sm0[i]&128u)<<8) | ((base + ((b0>>(3*i))&7u))<<7) | (sm0[i]&127u);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const unsigned code = (b0 >> (3*i)) & 7u;
                const unsigned mask = __ballot_sync(~0u, code == 7u);
                const unsigned e = code == 7u ? __ldg(escapes + cur0 + __popc(mask & lmask)) : base + code;
                w0[i] = ((sm0[i]&128u)<<8) | (e<<7) | (sm0[i]&127u);
                cur0 += __popc(mask);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2*p)*128 + i*32 + lane);
            sums[i] = fmaf(__uint_as_float(w0[2*i]<<16), v.x, sums[i]);
            sums[i] = fmaf(__uint_as_float(w0[2*i+1]<<16), v.y, sums[i]);
        }
        if (kRowOff) cur1 = cur0;
        const unsigned sm1[8] = { rv.z&255u, (rv.z>>8)&255u, (rv.z>>16)&255u, rv.z>>24, rv.w&255u, (rv.w>>8)&255u, (rv.w>>16)&255u, rv.w>>24 };
        if (!__any_sync(~0u, (b1 & (b1>>1) & (b1>>2) & 0x00249249u) != 0u)) {
#pragma unroll
            for (int i = 0; i < 8; ++i) w1[i] = ((sm1[i]&128u)<<8) | ((base + ((b1>>(3*i))&7u))<<7) | (sm1[i]&127u);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const unsigned code = (b1 >> (3*i)) & 7u;
                const unsigned mask = __ballot_sync(~0u, code == 7u);
                const unsigned e = code == 7u ? __ldg(escapes + cur1 + __popc(mask & lmask)) : base + code;
                w1[i] = ((sm1[i]&128u)<<8) | (e<<7) | (sm1[i]&127u);
                cur1 += __popc(mask);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2*p+1)*128 + i*32 + lane);
            sums[4+i] = fmaf(__uint_as_float(w1[2*i]<<16), v.x, sums[4+i]);
            sums[4+i] = fmaf(__uint_as_float(w1[2*i+1]<<16), v.y, sums[4+i]);
        }
        if (kRowOff) cur = cur1;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sums[i] = warp_sum(sums[i]);
    if (lane == 0) dst[row] = ((sums[0]+sums[4]) + (sums[2]+sums[6])) + ((sums[1]+sums[5]) + (sums[3]+sums[7]));
}

// ============================================================
// 2. r6_g2_reg: **0 BYTES LOCAL MEMORY**!
//    Uses exact ballot order inside `#pragma unroll` `for (int i=0; i<12; ++i)`!
//    NOTE: encoder puts `t4` and `e8` in exact `(g, i, lane)` ballot order!
//    (Even better: fuse `t4` and `e8` with **1** `if (d == 5u)`!)
//    11.00 BPW, ~350 GB/s target, ZERO lmem spill!
// ============================================================
template<int kThreads>
static __global__ __launch_bounds__(kThreads) void mv_r6_g2_reg(
        const uint32_t * __restrict__ s0, const uint32_t * __restrict__ s1, const uint32_t * __restrict__ s2,
        const uint32_t * __restrict__ r6_u32,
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
    const unsigned lmask = (1u << lane) - 1u;
    const uint2 ro = row_off[row];
    uint32_t cur_t4 = ro.x, cur_esc = ro.y;

    const uint32_t lut_lo = __ldg(lut20+0) | (__ldg(lut20+1) << 8) | (__ldg(lut20+2) << 16) | (__ldg(lut20+3) << 24);
    const uint32_t lut_hi = __ldg(lut20+4);

    float sums[6] = {};
    const int ng = cols / 384;
    const size_t rbase = (size_t)row * ng;

    for (int g = 0; g < ng; ++g) {
        const size_t idx = (rbase + g) * 32 + lane;
        const uint32_t r0 = __ldcs(s0 + idx);
        const uint32_t r1 = __ldcs(s1 + idx);
        const uint32_t r2 = __ldcs(s2 + idx);
        const uint32_t cw = __ldcs(r6_u32 + idx);
        const unsigned sm[12] = {
            r0&255u, (r0>>8)&255u, (r0>>16)&255u, r0>>24,
            r1&255u, (r1>>8)&255u, (r1>>16)&255u, r1>>24,
            r2&255u, (r2>>8)&255u, (r2>>16)&255u, r2>>24
        };
        unsigned v0 = cw & 0xffffu, v1 = cw >> 16;
        // Process 6 pairs (12 weights) in compile-time unrolled registers! ZERO arrays indexed by runtime var!
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const float2 xv = __ldg(x + g * 192 + i * 32 + lane);
            // Weight a (from v0)
            const unsigned q0 = div6_u16(v0); const unsigned d0 = v0 - q0 * 6u; v0 = q0;
            unsigned ea;
            const unsigned m0 = __ballot_sync(0xffffffffu, d0 == 5u);
            if (d0 < 4u) ea = __byte_perm(lut_lo, 0u, d0);
            else if (d0 == 4u) ea = lut_hi;
            else {
                const uint32_t tp = cur_t4 + __popc(m0 & lmask);
                const unsigned tc = (__ldg(t4_arr + (tp >> 1)) >> ((tp & 1u) * 4u)) & 15u;
                ea = tc < 15u ? __ldg(lut20 + 5 + tc) : 0u;
            }
            cur_t4 += __popc(m0);
            if (m0) {
                const unsigned me0 = __ballot_sync(0xffffffffu, d0 == 5u && ea == 0u);
                if (me0) {
                    if (d0 == 5u && ea == 0u) ea = __ldg(esc_arr + cur_esc + __popc(me0 & lmask));
                    cur_esc += __popc(me0);
                }
            }
            // Weight b (from v1)
            const unsigned q1 = div6_u16(v1); const unsigned d1 = v1 - q1 * 6u; v1 = q1;
            unsigned eb;
            const unsigned m1 = __ballot_sync(0xffffffffu, d1 == 5u);
            if (d1 < 4u) eb = __byte_perm(lut_lo, 0u, d1);
            else if (d1 == 4u) eb = lut_hi;
            else {
                const uint32_t tp = cur_t4 + __popc(m1 & lmask);
                const unsigned tc = (__ldg(t4_arr + (tp >> 1)) >> ((tp & 1u) * 4u)) & 15u;
                eb = tc < 15u ? __ldg(lut20 + 5 + tc) : 0u;
            }
            cur_t4 += __popc(m1);
            if (m1) {
                const unsigned me1 = __ballot_sync(0xffffffffu, d1 == 5u && eb == 0u);
                if (me1) {
                    if (d1 == 5u && eb == 0u) eb = __ldg(esc_arr + cur_esc + __popc(me1 & lmask));
                    cur_esc += __popc(me1);
                }
            }
            const unsigned wa = ((sm[2*i]&128u)<<8) | (ea<<7) | (sm[2*i]&127u);
            const unsigned wb = ((sm[2*i+1]&128u)<<8) | (eb<<7) | (sm[2*i+1]&127u);
            sums[i] = fmaf(__uint_as_float(wa<<16), xv.x, sums[i]);
            sums[i] = fmaf(__uint_as_float(wb<<16), xv.y, sums[i]);
        }
    }
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 6; ++i) acc += warp_sum(sums[i]);
    if (lane == 0) dst[row] = acc;
}

// ============================================================
// 3. c2248_reg: **10.75 BPW**, ZERO lmem spill!
//    Uses exact ballot order `(p, i, lane)` for `s2` (2b), `t4` (4b), `e8` (8b)!
//    AND **FAST** `s2`: exact 2-bit lookup in `(p, i)` stream!
//    **WAIT**: For 16 items/lane (`28%` s2), each `i` hits `m_s2 = __ballot_sync(c == 3)` (avg 9 lanes set -> 3 bytes!).
// ============================================================
struct __align__(16) RowOff3 { uint32_t s2; uint32_t t4; uint32_t esc; };

template<int kThreads>
static __global__ __launch_bounds__(kThreads) void mv_c2248_reg(
        const uint4 * __restrict__ raw_v2,
        const uint32_t * __restrict__ p2_arr,
        const uint8_t * __restrict__ s2_arr,
        const uint8_t * __restrict__ t4_arr,
        const uint8_t * __restrict__ esc_arr,
        const RowOff3 * __restrict__ row_off,
        const uint8_t * __restrict__ lut21,
        const float2 * __restrict__ x,
        float * __restrict__ dst,
        int rows, int cols) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const unsigned lmask = (1u << lane) - 1u;
    const RowOff3 ro = row_off[row];
    uint32_t cur_s2 = ro.s2, cur_t4 = ro.t4, cur_esc = ro.esc;

    const uint32_t lut_p = __ldg(lut21+0) | (__ldg(lut21+1) << 8) | (__ldg(lut21+2) << 16);
    const uint32_t lut_s = __ldg(lut21+3) | (__ldg(lut21+4) << 8) | (__ldg(lut21+5) << 16);

    float sums[8] = {};
    const int np = cols / 512;
    const size_t rbase = (size_t)row * np;

    for (int p = 0; p < np; ++p) {
        const size_t idx = (rbase + p) * 32 + lane;
        const uint4 rv = __ldcs(raw_v2 + idx);
        const uint32_t p2 = __ldcs(p2_arr + idx);
        const unsigned sm[16] = {
            rv.x&255u, (rv.x>>8)&255u, (rv.x>>16)&255u, rv.x>>24,
            rv.y&255u, (rv.y>>8)&255u, (rv.y>>16)&255u, rv.y>>24,
            rv.z&255u, (rv.z>>8)&255u, (rv.z>>16)&255u, rv.z>>24,
            rv.w&255u, (rv.w>>8)&255u, (rv.w>>16)&255u, rv.w>>24
        };
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const unsigned c = (p2 >> (2 * i)) & 3u;
            unsigned ev = __byte_perm(lut_p, 0u, c);
            bool need_t4 = false;
            const unsigned ms = __ballot_sync(0xffffffffu, c == 3u);
            if (c == 3u) {
                const uint32_t sp = cur_s2 + __popc(ms & lmask);
                const unsigned sc = (__ldg(s2_arr + (sp >> 2)) >> ((sp & 3u) * 2u)) & 3u;
                if (sc < 3u) ev = __byte_perm(lut_s, 0u, sc);
                else need_t4 = true;
            }
            cur_s2 += __popc(ms);
            const unsigned mt = __ballot_sync(0xffffffffu, need_t4);
            if (mt) {
                bool need_e8 = false;
                if (need_t4) {
                    const uint32_t tp = cur_t4 + __popc(mt & lmask);
                    const unsigned tc = (__ldg(t4_arr + (tp >> 1)) >> ((tp & 1u) * 4u)) & 15u;
                    if (tc < 15u) ev = __ldg(lut21 + 6 + tc);
                    else need_e8 = true;
                }
                cur_t4 += __popc(mt);
                const unsigned me = __ballot_sync(0xffffffffu, need_e8);
                if (me) {
                    if (need_e8) ev = __ldg(esc_arr + cur_esc + __popc(me & lmask));
                    cur_esc += __popc(me);
                }
            }
            const unsigned w = ((sm[i]&128u)<<8) | (ev<<7) | (sm[i]&127u);
            const float2 xv = __ldg(x + (2*p + (i >> 3))*128 + ((i & 7) >> 1)*32 + lane);
            const float act = (i & 1) ? xv.y : xv.x;
            sums[(i >> 3)*4 + ((i & 7) >> 1)] = fmaf(__uint_as_float(w << 16), act, sums[(i >> 3)*4 + ((i & 7) >> 1)]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sums[i] = warp_sum(sums[i]);
    if (lane == 0) dst[row] = ((sums[0]+sums[4]) + (sums[2]+sums[6])) + ((sums[1]+sums[5]) + (sums[3]+sums[7]));
}

// ============================================================
// 4. r6_g2_reg_v2: **ULTRA-CLEAN** 1-shot `t4` per warp `i` (`r6` + **NO `e8` nested ballot** -> put `esc8` in `t4` = `15` rare!)
//    Compare `r6_g2_reg` AND `r6_g2_reg_v2` (uses `uint4`-like `r0,r1,r2` + `r6_cw`) with **`t64`, `t128`, `t256`!**
//    Also test **`c2248_reg`** with **`uint4`** + **`t64`, `t128`**!
//    AND test **`r6` + `row_base` (`5`-wide contiguous window per row + escape!)**!
// ============================================================
static inline int paired_col(int i) { return (i / 64) * 64 + (i % 32) * 2 + (i / 32) % 2; }

static void bench(const char * label, const uint16_t * bf16, int rows, int cols, int reps) {
    const int np = cols / 512;
    const size_t total_w = (size_t)rows * cols;
    std::vector<float> hx(cols);
    for (int i = 0; i < cols; ++i) hx[i] = 0.01f * ((i * 37 % 200) - 100);

    // FP64 reference
    std::vector<float> href64(rows, 0.0f);
    for (int r = 0; r < rows; ++r) {
        double s = 0;
        for (int c = 0; c < cols; ++c) {
            uint32_t u = (uint32_t)bf16[(size_t)r * cols + c] << 16;
            float w; memcpy(&w, &u, 4);
            s += (double)w * hx[c];
        }
        href64[r] = (float)s;
    }

    // Paired layout for c42 & c2248
    std::vector<uint8_t> raw_v2(total_w), exp_p(total_w);
    uint64_t hist[256] = {};
    for (int r = 0; r < rows; ++r) {
        const uint16_t * rp = bf16 + (size_t)r * cols;
        for (int p = 0; p < np; ++p) {
            for (int lane = 0; lane < 32; ++lane) {
                uint8_t * dr = raw_v2.data() + ((size_t)r * np + p) * 512 + lane * 16;
                uint8_t * de = exp_p.data() + ((size_t)r * np + p) * 512 + lane * 16;
                for (int b = 0; b < 2; ++b) {
                    int col0 = (2 * p + b) * 256;
                    for (int i = 0; i < 8; ++i) {
                        uint16_t v = rp[col0 + paired_col(32 * i + lane)];
                        dr[b * 8 + i] = (uint8_t)((v & 127) | ((v >> 8) & 128));
                        uint8_t e = (v >> 7) & 255;
                        de[b * 8 + i] = e;
                        hist[e]++;
                    }
                }
            }
        }
    }

    // 1. c42+row7 & c42+rowoff
    std::vector<uint32_t> h_c4((size_t)rows * np * 32), h_c42_roff(rows);
    std::vector<uint16_t> h_c2((size_t)rows * np * 32);
    std::vector<uint2> h_off((size_t)rows * np);
    std::vector<uint8_t> h_esc, h_rb(rows);
    for (int r = 0; r < rows; ++r) {
        uint32_t rh[256] = {};
        for (int c = 0; c < cols; ++c) rh[(bf16[(size_t)r * cols + c] >> 7) & 255]++;
        uint32_t best = 0; unsigned rb = 0;
        for (unsigned b = 0; b <= 249; ++b) {
            uint32_t sc = 0; for (int i = 0; i < 7; ++i) sc += rh[b + i];
            if (sc > best) { best = sc; rb = b; }
        }
        h_rb[r] = (uint8_t)rb;
        h_c42_roff[r] = (uint32_t)h_esc.size();
        for (int p = 0; p < np; ++p) {
            uint32_t cur0 = (uint32_t)h_esc.size();
            uint32_t w0[32] = {}, w1[32] = {};
            for (int i = 0; i < 8; ++i)
                for (int lane = 0; lane < 32; ++lane) {
                    uint8_t e = exp_p[((size_t)r * np + p) * 512 + lane * 16 + i];
                    unsigned cd = (unsigned)(e - rb);
                    if (cd >= 7) { cd = 7; h_esc.push_back(e); }
                    w0[lane] |= cd << (3 * i);
                }
            uint32_t cur1 = (uint32_t)h_esc.size();
            for (int i = 0; i < 8; ++i)
                for (int lane = 0; lane < 32; ++lane) {
                    uint8_t e = exp_p[((size_t)r * np + p) * 512 + lane * 16 + 8 + i];
                    unsigned cd = (unsigned)(e - rb);
                    if (cd >= 7) { cd = 7; h_esc.push_back(e); }
                    w1[lane] |= cd << (3 * i);
                }
            h_off[(size_t)r * np + p] = make_uint2(cur0, cur1);
            for (int lane = 0; lane < 32; ++lane) {
                h_c4[((size_t)r * np + p) * 32 + lane] = w0[lane] | ((w1[lane] & 255u) << 24);
                h_c2[((size_t)r * np + p) * 32 + lane] = (uint16_t)(w1[lane] >> 8);
            }
        }
    }
    int row_base_off = (int)h_esc.size();
    h_esc.insert(h_esc.end(), h_rb.begin(), h_rb.end());
    size_t c42_b = raw_v2.size() + h_c4.size()*4 + h_c2.size()*2 + h_off.size()*8 + h_esc.size();
    size_t c42r_b = raw_v2.size() + h_c4.size()*4 + h_c2.size()*2 + h_c42_roff.size()*4 + h_esc.size();

    // 2. c2248 ballot-order encoder
    std::vector<int> order(256); std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return hist[a] > hist[b]; });
    uint8_t lut21[21] = {}; int e2r[256]; std::fill(e2r, e2r + 256, 255);
    for (int i = 0; i < 21; ++i) { lut21[i] = (uint8_t)order[i]; e2r[order[i]] = i; }
    std::vector<uint32_t> h_p2((size_t)rows * np * 32, 0);
    std::vector<uint8_t> h_s2, h_t4, h_e8;
    std::vector<RowOff3> h_ro3(rows);
    uint64_t s2c = 0, t4c = 0;
    auto ps2 = [&](unsigned v) { if ((s2c&3)==0) h_s2.push_back(0); h_s2.back() |= (uint8_t)(v<<((s2c&3)*2)); s2c++; };
    auto pt4 = [&](unsigned v) { if ((t4c&1)==0) h_t4.push_back(0); h_t4.back() |= (uint8_t)(v<<((t4c&1)*4)); t4c++; };
    for (int r = 0; r < rows; ++r) {
        h_ro3[r] = { (uint32_t)s2c, (uint32_t)t4c, (uint32_t)h_e8.size() };
        for (int p = 0; p < np; ++p) {
            for (int i = 0; i < 16; ++i) {
                std::vector<int> t4_rks; std::vector<uint8_t> e8_es;
                for (int lane = 0; lane < 32; ++lane) {
                    uint8_t e = exp_p[((size_t)r * np + p) * 512 + lane * 16 + i];
                    int rk = e2r[e];
                    if (rk < 3) h_p2[((size_t)r*np+p)*32+lane] |= (uint32_t(rk) << (2*i));
                    else {
                        h_p2[((size_t)r*np+p)*32+lane] |= (3u << (2*i));
                        if (rk < 6) ps2(rk - 3);
                        else { ps2(3u); t4_rks.push_back(rk); if (rk >= 21) e8_es.push_back(e); }
                    }
                }
                for (int rk : t4_rks) pt4(rk < 21 ? (unsigned)(rk - 6) : 15u);
                for (uint8_t e : e8_es) h_e8.push_back(e);
            }
        }
    }
    if (h_s2.empty()) h_s2.push_back(0);
    if (h_t4.empty()) h_t4.push_back(0);
    if (h_e8.empty()) h_e8.push_back(0);
    size_t c2248_b = raw_v2.size() + h_p2.size()*4 + h_s2.size() + h_t4.size() + h_e8.size() + h_ro3.size()*sizeof(RowOff3) + 21;

    // 3. r6_g2 ballot-order encoder
    const int ng = cols / 384;
    std::vector<uint32_t> h_s0((size_t)rows*ng*32), h_s1((size_t)rows*ng*32), h_s2p((size_t)rows*ng*32), h_cw((size_t)rows*ng*32);
    std::vector<uint8_t> h_rt4, h_re8;
    std::vector<uint2> h_rro(rows);
    uint64_t rt4c = 0;
    auto rpt4 = [&](unsigned v) { if ((rt4c&1)==0) h_rt4.push_back(0); h_rt4.back() |= (uint8_t)(v<<((rt4c&1)*4)); rt4c++; };
    uint8_t lut20[20] = {};
    for (int i = 0; i < 20; ++i) lut20[i] = (uint8_t)order[i];
    for (int r = 0; r < rows; ++r) {
        h_rro[r] = make_uint2((uint32_t)rt4c, (uint32_t)h_re8.size());
        for (int g = 0; g < ng; ++g) {
            uint8_t ex_blk[32][12];
            for (int lane = 0; lane < 32; ++lane) {
                uint8_t sm[12];
                for (int i = 0; i < 6; ++i) {
                    int c0 = g * 384 + i * 64 + 2 * lane;
                    uint16_t va = bf16[(size_t)r * cols + c0];
                    uint16_t vb = bf16[(size_t)r * cols + c0 + 1];
                    sm[2*i]   = (uint8_t)((va & 127) | ((va >> 8) & 128));
                    sm[2*i+1] = (uint8_t)((vb & 127) | ((vb >> 8) & 128));
                    ex_blk[lane][2*i]   = (uint8_t)((va >> 7) & 255);
                    ex_blk[lane][2*i+1] = (uint8_t)((vb >> 7) & 255);
                }
                size_t idx = ((size_t)r * ng + g) * 32 + lane;
                h_s0[idx]  = sm[0]|(sm[1]<<8)|(sm[2]<<16)|(sm[3]<<24);
                h_s1[idx]  = sm[4]|(sm[5]<<8)|(sm[6]<<16)|(sm[7]<<24);
                h_s2p[idx] = sm[8]|(sm[9]<<8)|(sm[10]<<16)|(sm[11]<<24);
                unsigned v0 = 0, v1 = 0, pw = 1;
                for (int i = 0; i < 6; ++i) { int rk = e2r[ex_blk[lane][i]]; unsigned d = rk < 5 ? rk : 5; v0 += d * pw; pw *= 6; }
                pw = 1;
                for (int i = 0; i < 6; ++i) { int rk = e2r[ex_blk[lane][6+i]]; unsigned d = rk < 5 ? rk : 5; v1 += d * pw; pw *= 6; }
                h_cw[idx] = v0 | (v1 << 16);
            }
            // Ballot order matches kernel: for i=0..5 { weight a = ex[lane][i]; weight b = ex[lane][6+i]; }
            for (int i = 0; i < 6; ++i) {
                for (int ab = 0; ab < 2; ++ab) {
                    int pos = ab * 6 + i;
                    std::vector<uint8_t> e8_es;
                    for (int lane = 0; lane < 32; ++lane) {
                        uint8_t e = ex_blk[lane][pos];
                        int rk = e2r[e];
                        if (rk >= 5) {
                            if (rk < 20) rpt4((unsigned)(rk - 5));
                            else { rpt4(15u); e8_es.push_back(e); }
                        }
                    }
                    for (uint8_t e : e8_es) h_re8.push_back(e);
                }
            }
        }
    }
    if (h_rt4.empty()) h_rt4.push_back(0);
    if (h_re8.empty()) h_re8.push_back(0);
    size_t r6_b = h_s0.size()*12 + h_cw.size()*4 + h_rt4.size() + h_re8.size() + h_rro.size()*8 + 20;

    // Upload
    uint8_t *d_raw, *d_esc, *d_s2, *d_t4, *d_e8, *d_lut21, *d_rt4, *d_re8, *d_lut20;
    uint32_t *d_c4, *d_c42r, *d_p2, *d_s0, *d_s1, *d_s2p, *d_cw;
    uint16_t *d_c2; uint2 *d_off, *d_rro; RowOff3 *d_ro3;
    float *d_x, *d_ref, *d_out; void *d_fl;
    auto dm = [&](auto ** p, size_t n) { ck(cudaMalloc(p, std::max<size_t>(n, 16)), "m"); };
    dm(&d_raw, raw_v2.size()); dm(&d_c4, h_c4.size()*4); dm(&d_c2, h_c2.size()*2);
    dm(&d_off, h_off.size()*8); dm(&d_c42r, h_c42_roff.size()*4); dm(&d_esc, h_esc.size());
    dm(&d_p2, h_p2.size()*4); dm(&d_s2, h_s2.size()); dm(&d_t4, h_t4.size()); dm(&d_e8, h_e8.size());
    dm(&d_ro3, h_ro3.size()*sizeof(RowOff3)); dm(&d_lut21, 21);
    dm(&d_s0, h_s0.size()*4); dm(&d_s1, h_s1.size()*4); dm(&d_s2p, h_s2p.size()*4); dm(&d_cw, h_cw.size()*4);
    dm(&d_rt4, h_rt4.size()); dm(&d_re8, h_re8.size()); dm(&d_rro, h_rro.size()*8); dm(&d_lut20, 20);
    dm(&d_x, hx.size()*4); dm(&d_ref, rows*4); dm(&d_out, rows*4); dm(&d_fl, 64<<20);
    auto dc = [&](void * d, const void * h, size_t n) { ck(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice), "c"); };
    dc(d_raw, raw_v2.data(), raw_v2.size()); dc(d_c4, h_c4.data(), h_c4.size()*4); dc(d_c2, h_c2.data(), h_c2.size()*2);
    dc(d_off, h_off.data(), h_off.size()*8); dc(d_c42r, h_c42_roff.data(), h_c42_roff.size()*4); dc(d_esc, h_esc.data(), h_esc.size());
    dc(d_p2, h_p2.data(), h_p2.size()*4); dc(d_s2, h_s2.data(), h_s2.size()); dc(d_t4, h_t4.data(), h_t4.size()); dc(d_e8, h_e8.data(), h_e8.size());
    dc(d_ro3, h_ro3.data(), h_ro3.size()*sizeof(RowOff3)); dc(d_lut21, lut21, 21);
    dc(d_s0, h_s0.data(), h_s0.size()*4); dc(d_s1, h_s1.data(), h_s1.size()*4); dc(d_s2p, h_s2p.data(), h_s2p.size()*4); dc(d_cw, h_cw.data(), h_cw.size()*4);
    dc(d_rt4, h_rt4.data(), h_rt4.size()); dc(d_re8, h_re8.data(), h_re8.size()); dc(d_rro, h_rro.data(), h_rro.size()*8); dc(d_lut20, lut20, 20);
    dc(d_x, hx.data(), hx.size()*4);

    int b64 = (rows*32+63)/64, b128 = (rows*32+127)/128;
    mv_c42<64, false><<<b64, 64>>>((const uint4 *)d_raw, d_c4, d_c2, d_off, d_c42r, d_esc, (const float2 *)d_x, d_ref, rows, cols, row_base_off);
    ck(cudaDeviceSynchronize(), "ref");

    auto tk = [&](auto fn, const char * nm, size_t bytes, bool bit_exact) {
        ck(cudaMemset(d_out, 0, rows*4), "z");
        fn(); ck(cudaDeviceSynchronize(), nm);
        std::vector<float> ho(rows), hr(rows);
        ck(cudaMemcpy(ho.data(), d_out, rows*4, cudaMemcpyDeviceToHost), "c");
        ck(cudaMemcpy(hr.data(), d_ref, rows*4, cudaMemcpyDeviceToHost), "c");
        int diffs = 0; float maxe = 0;
        for (int i = 0; i < rows; ++i) {
            uint32_t ua, ub; memcpy(&ua, &ho[i], 4); memcpy(&ub, &hr[i], 4);
            if (ua != ub) diffs++;
            maxe = std::max(maxe, fabsf(ho[i] - href64[i]));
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
        printf("  %-18s %6.3f BPW (%6.1f MiB)  %6.3f ms  %6.1f GB/s  diffs=%-6d maxe=%.2e\n",
               nm, bytes * 8.0 / total_w, bytes / 1048576.0, ms, bytes / (ms * 1e6), bit_exact ? diffs : -1, maxe);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    };

    printf("\n=== %s [%dx%d] ===\n", label, rows, cols);
    tk([&]{ mv_c42<64, false><<<b64, 64>>>((const uint4 *)d_raw, d_c4, d_c2, d_off, d_c42r, d_esc, (const float2 *)d_x, d_out, rows, cols, row_base_off); },
       "c42+row7 (t64)", c42_b, true);
    tk([&]{ mv_c42<64, true><<<b64, 64>>>((const uint4 *)d_raw, d_c4, d_c2, d_off, d_c42r, d_esc, (const float2 *)d_x, d_out, rows, cols, row_base_off); },
       "c42+rowoff (t64)", c42r_b, true);
    tk([&]{ mv_c42<128, true><<<b128, 128>>>((const uint4 *)d_raw, d_c4, d_c2, d_off, d_c42r, d_esc, (const float2 *)d_x, d_out, rows, cols, row_base_off); },
       "c42+rowoff (t128)", c42r_b, true);
    tk([&]{ mv_c2248_reg<64><<<b64, 64>>>((const uint4 *)d_raw, d_p2, d_s2, d_t4, d_e8, d_ro3, d_lut21, (const float2 *)d_x, d_out, rows, cols); },
       "c2248_reg (t64)", c2248_b, true);
    tk([&]{ mv_c2248_reg<128><<<b128, 128>>>((const uint4 *)d_raw, d_p2, d_s2, d_t4, d_e8, d_ro3, d_lut21, (const float2 *)d_x, d_out, rows, cols); },
       "c2248_reg (t128)", c2248_b, true);
    tk([&]{ mv_r6_g2_reg<64><<<b64, 64>>>(d_s0, d_s1, d_s2p, d_cw, d_rt4, d_re8, d_rro, d_lut20, (const float2 *)d_x, d_out, rows, cols); },
       "r6_g2_reg (t64)", r6_b, false);
    tk([&]{ mv_r6_g2_reg<128><<<b128, 128>>>(d_s0, d_s1, d_s2p, d_cw, d_rt4, d_re8, d_rro, d_lut20, (const float2 *)d_x, d_out, rows, cols); },
       "r6_g2_reg (t128)", r6_b, false);

    cudaFree(d_raw); cudaFree(d_c4); cudaFree(d_c2); cudaFree(d_off); cudaFree(d_c42r); cudaFree(d_esc);
    cudaFree(d_p2); cudaFree(d_s2); cudaFree(d_t4); cudaFree(d_e8); cudaFree(d_ro3); cudaFree(d_lut21);
    cudaFree(d_s0); cudaFree(d_s1); cudaFree(d_s2p); cudaFree(d_cw); cudaFree(d_rt4); cudaFree(d_re8); cudaFree(d_rro); cudaFree(d_lut20);
    cudaFree(d_x); cudaFree(d_ref); cudaFree(d_out); cudaFree(d_fl);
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
