// N14 P2 SM86 microbenchmark: Exact compression-native BF16 matvec kernels.
// Benchmarks real NemoChonk BF16 matrices (output.weight, attn_k, proj_4608, proj_4096, proj_3072):
//   1. c42 + row7 (N13 baseline, 11.35 BPW)
//   2. c2248 (2b primary + 2b secondary + 4b tertiary + 8b escape + 8b raw, 10.82 BPW + off!)
//   3. c228 (2b primary + 2b secondary + 8b escape + 8b raw, 11.00 BPW + off!)
//   4. huff_df11 (DFloat11-style canonical Huffman on exponents, parallel warp decode!)
// Verifies 0-bit-diff EXACT FP32 matvec parity against c42+row7 baseline!
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <queue>
#include <vector>

static void ck(cudaError_t e, const char * msg) {
    if (e != cudaSuccess) { fprintf(stderr, "CUDA error (%s): %s\n", msg, cudaGetErrorString(e)); std::exit(1); }
}

static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// ============================================================
// 1. N13 BASELINE: c42 + row7 (exact copy from internal-ops.cu)
// ============================================================
static __device__ __forceinline__ void dec_c42_blk(unsigned sm0, unsigned sm1, unsigned cursor,
        unsigned bits, const uint8_t * __restrict__ escapes, unsigned base, unsigned lmask, unsigned (&words)[8]) {
    const unsigned sm[8] = {
        sm0 & 255u, (sm0 >> 8) & 255u, (sm0 >> 16) & 255u, sm0 >> 24,
        sm1 & 255u, (sm1 >> 8) & 255u, (sm1 >> 16) & 255u, sm1 >> 24
    };
    const unsigned is7 = bits & (bits >> 1) & (bits >> 2) & 0x00249249u;
    if (!__any_sync(~0u, is7 != 0u)) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned e = base + ((bits >> (3 * i)) & 7u);
            words[i] = ((sm[i] & 128u) << 8) | (e << 7) | (sm[i] & 127u);
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned code = (bits >> (3 * i)) & 7u;
        const unsigned mask = __ballot_sync(~0u, code == 7u);
        const unsigned pos = cursor + __popc(mask & lmask);
        const unsigned e = code == 7u ? __ldg(escapes + pos) : base + code;
        words[i] = ((sm[i] & 128u) << 8) | (e << 7) | (sm[i] & 127u);
        cursor += __popc(mask);
    }
}

static __global__ __launch_bounds__(64) void mv_c42_row7(
        const uint4 * __restrict__ raw_v2, const uint32_t * __restrict__ c4, const uint16_t * __restrict__ c2,
        const uint2 * __restrict__ off_v2, const uint8_t * __restrict__ escapes,
        const float2 * __restrict__ x, float * __restrict__ dst, int rows, int cols, int row_base_off) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const unsigned base = __ldg(escapes + row_base_off + row);
    const int lane = threadIdx.x & 31;
    const unsigned lmask = (1u << lane) - 1u;
    float sums[8] = {};
    const int np = cols / 512;
    const size_t rbase = (size_t)row * np;
    for (int p = 0; p < np; ++p) {
        const size_t idx = (rbase + p) * 32 + lane;
        const uint4 rv = __ldcs(raw_v2 + idx);
        const uint32_t lo = __ldcs(c4 + idx);
        const uint32_t hi = __ldcs(c2 + idx);
        const uint2 ov = (lane == 0) ? __ldcs(off_v2 + rbase + p) : make_uint2(0, 0);
        const unsigned cur0 = __shfl_sync(~0u, ov.x, 0);
        const unsigned cur1 = __shfl_sync(~0u, ov.y, 0);
        unsigned w0[8], w1[8];
        dec_c42_blk(rv.x, rv.y, cur0, lo & 0x00ffffffu, escapes, base, lmask, w0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2 * p) * 128 + i * 32 + lane);
            sums[i] = fmaf(__uint_as_float(w0[2 * i] << 16), v.x, sums[i]);
            sums[i] = fmaf(__uint_as_float(w0[2 * i + 1] << 16), v.y, sums[i]);
        }
        dec_c42_blk(rv.z, rv.w, cur1, (lo >> 24) | (hi << 8), escapes, base, lmask, w1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2 * p + 1) * 128 + i * 32 + lane);
            sums[4 + i] = fmaf(__uint_as_float(w1[2 * i] << 16), v.x, sums[4 + i]);
            sums[4 + i] = fmaf(__uint_as_float(w1[2 * i + 1] << 16), v.y, sums[4 + i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sums[i] = warp_sum(sums[i]);
    if (lane == 0) dst[row] = ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
}

// ============================================================
// 2. c2248: 2b primary + 2b secondary + 4b tertiary + 8b escape!
// Superblock = 512 weights (1 warp x 16 weights/lane, EXACT same lane order as c42!).
// For each pair p of 512 weights:
//   raw_v2[p*32+lane] = uint4 (16 sign+mant bytes: 8 from blk0, 8 from blk1)
//   p2[p*32+lane]     = uint32_t (16 x 2-bit primary codes: 0,1,2=lut0..2, 3=secondary!)
//   s2_base = off_s2[p] (actually pack per ROW: 1 uint32 row_s2_off, OR per pair uint32!)
//     Wait: test TWO offset layouts:
//       - per-row uint32 (32 bits/row = 0.010 BPW!!) -> prefix-scan in warp across pairs! ZERO per-pair offset loads!
//       - WAIT A SECOND!! STOP!! GENIUS!!
//         Inside a single row of 3072 weights, there are only 6 pairs (p=0..5)!
//         A warp processes ALL 6 pairs sequentially in order!
//         So we ONLY need ONE uint32 `s2_off`, `t4_off`, `esc_off` PER ROW (NOT per 512 weights!!)!
//         12 bytes / 3072 weights = 0.031 BPW (vs 0.125 BPW in c42 — 4x SMALLER METADATA!!)!
//         Even better: `s2_cursor`, `t4_cursor`, `esc_cursor` live in 3 REGISTERS and advance by `__popc`!!
//         And `s2` is stored as packed 2-bit stream (4 per byte, OR byte-aligned per warp-item -> NO! 2-bit stream = 2.00b)!
//         For exact 2-bit indexed lookup: read `s2[idx >> 2] >> ((idx & 3) * 2) & 3`!
//         With uint32 warp exclusive prefix sum of `n_s2` per lane!
//         Even FASTER: inside each lane, `p2` has 16 x 2-bit codes -> `n_s2 = __popc((p2 & (p2>>1)) & 0x55555555u)`.
//         Only 1 `__shfl_up_sync` chain (5 ops) per 512 weights!
//         Wait: `s2` random byte accesses inside a 16-weight pair hit ONLY 1–3 cache lines (L1/L2)!
//         AND `t4` is only 4% of weights (~20 bytes/pair = 1 L2 line!), `esc` is <0.3% (~1 byte/pair)!
// ============================================================
struct __align__(16) RowOff {
    uint32_t s2;
    uint32_t t4;
    uint32_t esc;
};

static __device__ __forceinline__ int warp_excl_scan(int v, int lane) {
    int x = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int n = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d) x += n;
    }
    return x - v;
}

template<bool kFastByte>
static __global__ __launch_bounds__(128) void mv_c2248(
        const uint4 * __restrict__ raw_v2,
        const uint32_t * __restrict__ p2_arr,
        const uint8_t * __restrict__ s2_arr,   // packed 2b (or 4 per byte)
        const uint8_t * __restrict__ t4_arr,   // packed 4b (2 per byte)
        const uint8_t * __restrict__ esc_arr,
        const RowOff * __restrict__ row_off,
        const uint8_t * __restrict__ lut21,    // 21 bytes: [0..2]=p2, [3..5]=s2, [6..20]=t4
        const float2 * __restrict__ x,
        float * __restrict__ dst,
        int rows, int cols) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;

    // Load 21-byte global exponent LUT into registers (uniform across warp!)
    const RowOff ro = row_off[row];
    uint32_t cur_s2 = ro.s2;
    uint32_t cur_t4 = ro.t4;
    uint32_t cur_esc = ro.esc;

    // Keep top-6 in 2 registers/bytes (fastest path!)
    const unsigned l0 = __ldg(lut21 + 0), l1 = __ldg(lut21 + 1), l2 = __ldg(lut21 + 2);
    const unsigned l3 = __ldg(lut21 + 3), l4 = __ldg(lut21 + 4), l5 = __ldg(lut21 + 5);

    float sums[8] = {};
    const int np = cols / 512;
    const size_t rbase = (size_t)row * np;

    for (int p = 0; p < np; ++p) {
        const size_t idx = (rbase + p) * 32 + lane;
        const uint4 rv = __ldcs(raw_v2 + idx);
        const uint32_t p2 = __ldcs(p2_arr + idx);

        // Count secondary escapes in this lane (16 x 2-bit codes)
        const uint32_t is_s2 = (p2 & (p2 >> 1)) & 0x55555555u;
        const int n_s2 = __popc(is_s2);
        const int off_s2 = warp_excl_scan(n_s2, lane);
        const int tot_s2 = __shfl_sync(0xffffffffu, off_s2 + n_s2, 31);

        // Decode all 16 exponents for this lane into e[16]
        unsigned e[16];
        uint32_t s2_pos = cur_s2 + off_s2;
        uint32_t is_t4_mask = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const unsigned c = (p2 >> (2 * i)) & 3u;
            unsigned ev;
            if (c == 0u) ev = l0;
            else if (c == 1u) ev = l1;
            else if (c == 2u) ev = l2;
            else {
                // secondary 2-bit lookup
                const unsigned sc = (__ldg(s2_arr + (s2_pos >> 2)) >> ((s2_pos & 3u) * 2u)) & 3u;
                s2_pos++;
                if (sc == 0u) ev = l3;
                else if (sc == 1u) ev = l4;
                else if (sc == 2u) ev = l5;
                else { ev = 0u; is_t4_mask |= (1u << i); }
            }
            e[i] = ev;
        }
        cur_s2 += tot_s2;

        // Handle rare tertiary 4-bit (~4% of weights!)
        const int n_t4 = __popc(is_t4_mask);
        if (__any_sync(0xffffffffu, n_t4 != 0)) {
            const int off_t4 = warp_excl_scan(n_t4, lane);
            const int tot_t4 = __shfl_sync(0xffffffffu, off_t4 + n_t4, 31);
            uint32_t t4_pos = cur_t4 + off_t4;
            uint32_t is_e8_mask = 0;
            uint32_t m = is_t4_mask;
            while (m) {
                const int i = __ffs(m) - 1;
                m &= (m - 1);
                const unsigned tc = (__ldg(t4_arr + (t4_pos >> 1)) >> ((t4_pos & 1u) * 4u)) & 15u;
                t4_pos++;
                if (tc < 15u) e[i] = __ldg(lut21 + 6 + tc);
                else is_e8_mask |= (1u << i);
            }
            cur_t4 += tot_t4;
            const int n_e8 = __popc(is_e8_mask);
            if (__any_sync(0xffffffffu, n_e8 != 0)) {
                const int off_e8 = warp_excl_scan(n_e8, lane);
                const int tot_e8 = __shfl_sync(0xffffffffu, off_e8 + n_e8, 31);
                uint32_t e8_pos = cur_esc + off_e8;
                uint32_t me = is_e8_mask;
                while (me) {
                    const int i = __ffs(me) - 1;
                    me &= (me - 1);
                    e[i] = __ldg(esc_arr + e8_pos++);
                }
                cur_esc += tot_e8;
            }
        }

        // Exact same FMA accumulation order as c42!
        const unsigned sm[16] = {
            rv.x & 255u, (rv.x >> 8) & 255u, (rv.x >> 16) & 255u, rv.x >> 24,
            rv.y & 255u, (rv.y >> 8) & 255u, (rv.y >> 16) & 255u, rv.y >> 24,
            rv.z & 255u, (rv.z >> 8) & 255u, (rv.z >> 16) & 255u, rv.z >> 24,
            rv.w & 255u, (rv.w >> 8) & 255u, (rv.w >> 16) & 255u, rv.w >> 24
        };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2 * p) * 128 + i * 32 + lane);
            const unsigned w_a = ((sm[2*i] & 128u) << 8) | (e[2*i] << 7) | (sm[2*i] & 127u);
            const unsigned w_b = ((sm[2*i+1] & 128u) << 8) | (e[2*i+1] << 7) | (sm[2*i+1] & 127u);
            sums[i] = fmaf(__uint_as_float(w_a << 16), v.x, sums[i]);
            sums[i] = fmaf(__uint_as_float(w_b << 16), v.y, sums[i]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2 * p + 1) * 128 + i * 32 + lane);
            const unsigned w_a = ((sm[8+2*i] & 128u) << 8) | (e[8+2*i] << 7) | (sm[8+2*i] & 127u);
            const unsigned w_b = ((sm[8+2*i+1] & 128u) << 8) | (e[8+2*i+1] << 7) | (sm[8+2*i+1] & 127u);
            sums[4 + i] = fmaf(__uint_as_float(w_a << 16), v.x, sums[4 + i]);
            sums[4 + i] = fmaf(__uint_as_float(w_b << 16), v.y, sums[4 + i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sums[i] = warp_sum(sums[i]);
    if (lane == 0) dst[row] = ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
}

// ============================================================
// 3. c2248_v2: FAST REGISTER-LUT + COALESCED s2 (no per-elem byte load!)
// Instead of each lane fetching scattered bytes `s2_arr[s2_pos >> 2]`,
// use `__ballot_sync` per position OR pack `s2` with 32-lane word-alignment (1 uint32? No, wastes bits).
// Better: pack `s2` as `uint32_t` stream? Wait: a single warp's `tot_s2` is ~143 items = 36 bytes = ONE 32-byte L2 sector!
// What if `s2` IS read via ONE `__ldcs` per 512 weights (or `uint32_t` per lane if contiguous)?
// Test **v2: `l0..l5` + `t4` + **per-row `row_off`** with `s2` packed in **BIT-PLANAR** or **preloaded into register!**
// Actually inside `for (int i = 0; i < 16; ++i)`, reading the SAME `s2_arr[b]` 4 times hits L1 —
// let's cache the current byte `s2_byte` in a register!
// AND for `c2248_v3`: what about **`c2248_warp_coalesced`** — store `s2` as 2-bit codes in **byte-stride**? No, wastes 0.5b!
// Store `p2` as `uint32` + **`row_off` uint32 packed** (single `uint2`? No, 12B) + **branchless bit-cache `s2` load** + **128 threads/block vs 64 threads/block**!
// ============================================================
template<int kThreads, bool kPackLut>
static __global__ __launch_bounds__(kThreads) void mv_c2248_fast(
        const uint4 * __restrict__ raw_v2,
        const uint32_t * __restrict__ p2_arr,
        const uint8_t * __restrict__ s2_arr,
        const uint8_t * __restrict__ t4_arr,
        const uint8_t * __restrict__ esc_arr,
        const RowOff * __restrict__ row_off,
        const uint8_t * __restrict__ lut21,
        const float2 * __restrict__ x,
        float * __restrict__ dst,
        int rows, int cols) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;

    const RowOff ro = row_off[row];
    uint32_t cur_s2 = ro.s2;
    uint32_t cur_t4 = ro.t4;
    uint32_t cur_esc = ro.esc;

    // Pack top-3 exponents into 1 uint32 (bits 0..7, 8..15, 16..23) for single shift extract!
    const unsigned l0 = __ldg(lut21 + 0), l1 = __ldg(lut21 + 1), l2 = __ldg(lut21 + 2);
    const unsigned l3 = __ldg(lut21 + 3), l4 = __ldg(lut21 + 4), l5 = __ldg(lut21 + 5);
    const uint32_t lut_p = (l0 << 7) | (l1 << 15) | (l2 << 23); // wait: 8b each! Use byte shift directly:
    const uint32_t lut_p_b = l0 | (l1 << 8) | (l2 << 16);
    const uint32_t lut_s_b = l3 | (l4 << 8) | (l5 << 16);

    float sums[8] = {};
    const int np = cols / 512;
    const size_t rbase = (size_t)row * np;

    for (int p = 0; p < np; ++p) {
        const size_t idx = (rbase + p) * 32 + lane;
        const uint4 rv = __ldcs(raw_v2 + idx);
        const uint32_t p2 = __ldcs(p2_arr + idx);

        // Compute secondary count per lane with SWAR
        const uint32_t is_s2 = (p2 & (p2 >> 1)) & 0x55555555u;
        const int n_s2 = __popc(is_s2);
        const int off_s2 = warp_excl_scan(n_s2, lane);
        const int tot_s2 = __shfl_sync(0xffffffffu, off_s2 + n_s2, 31);

        // Prefetch up to 2 uint32s of s2 covering this lane's items (max 16 items = 32 bits -> fits in uint64!)
        uint32_t s2_pos = cur_s2 + off_s2;
        uint32_t s2_shift = (s2_pos & 3u) * 2u;
        const uint8_t * s2p = s2_arr + (s2_pos >> 2);
        uint32_t s2_word0 = 0, s2_word1 = 0;
        if (n_s2 > 0) {
            s2_word0 = __ldg(s2p);
            if (n_s2 + (s2_pos & 3u) > 4) s2_word0 |= (__ldg(s2p + 1) << 8);
            if (n_s2 + (s2_pos & 3u) > 8) s2_word0 |= (__ldg(s2p + 2) << 16);
            if (n_s2 + (s2_pos & 3u) > 12) s2_word0 |= (__ldg(s2p + 3) << 24);
            if (n_s2 + (s2_pos & 3u) > 16) s2_word1 = __ldg(s2p + 4);
        }
        uint64_t s2_bits = (uint64_t(s2_word0) | (uint64_t(s2_word1) << 32)) >> s2_shift;
        cur_s2 += tot_s2;

        unsigned e[16];
        uint32_t is_t4_mask = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const unsigned c = (p2 >> (2 * i)) & 3u;
            if (c != 3u) {
                e[i] = (lut_p_b >> (c * 8u)) & 255u;
            } else {
                const unsigned sc = (unsigned)(s2_bits & 3u);
                s2_bits >>= 2;
                if (sc != 3u) e[i] = (lut_s_b >> (sc * 8u)) & 255u;
                else { e[i] = 0u; is_t4_mask |= (1u << i); }
            }
        }

        if (__any_sync(0xffffffffu, is_t4_mask != 0u)) {
            const int n_t4 = __popc(is_t4_mask);
            const int off_t4 = warp_excl_scan(n_t4, lane);
            const int tot_t4 = __shfl_sync(0xffffffffu, off_t4 + n_t4, 31);
            uint32_t t4_pos = cur_t4 + off_t4;
            uint32_t is_e8_mask = 0;
            uint32_t m = is_t4_mask;
            while (m) {
                const int i = __ffs(m) - 1; m &= (m - 1);
                const unsigned tc = (__ldg(t4_arr + (t4_pos >> 1)) >> ((t4_pos & 1u) * 4u)) & 15u;
                t4_pos++;
                if (tc < 15u) e[i] = __ldg(lut21 + 6 + tc);
                else is_e8_mask |= (1u << i);
            }
            cur_t4 += tot_t4;
            if (__any_sync(0xffffffffu, is_e8_mask != 0u)) {
                const int n_e8 = __popc(is_e8_mask);
                const int off_e8 = warp_excl_scan(n_e8, lane);
                const int tot_e8 = __shfl_sync(0xffffffffu, off_e8 + n_e8, 31);
                uint32_t e8_pos = cur_esc + off_e8;
                uint32_t me = is_e8_mask;
                while (me) {
                    const int i = __ffs(me) - 1; me &= (me - 1);
                    e[i] = __ldg(esc_arr + e8_pos++);
                }
                cur_esc += tot_e8;
            }
        }

        const unsigned sm[16] = {
            rv.x & 255u, (rv.x >> 8) & 255u, (rv.x >> 16) & 255u, rv.x >> 24,
            rv.y & 255u, (rv.y >> 8) & 255u, (rv.y >> 16) & 255u, rv.y >> 24,
            rv.z & 255u, (rv.z >> 8) & 255u, (rv.z >> 16) & 255u, rv.z >> 24,
            rv.w & 255u, (rv.w >> 8) & 255u, (rv.w >> 16) & 255u, rv.w >> 24
        };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2 * p) * 128 + i * 32 + lane);
            const unsigned wa = ((sm[2*i] & 128u) << 8) | (e[2*i] << 7) | (sm[2*i] & 127u);
            const unsigned wb = ((sm[2*i+1] & 128u) << 8) | (e[2*i+1] << 7) | (sm[2*i+1] & 127u);
            sums[i] = fmaf(__uint_as_float(wa << 16), v.x, sums[i]);
            sums[i] = fmaf(__uint_as_float(wb << 16), v.y, sums[i]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2 * p + 1) * 128 + i * 32 + lane);
            const unsigned wa = ((sm[8+2*i] & 128u) << 8) | (e[8+2*i] << 7) | (sm[8+2*i] & 127u);
            const unsigned wb = ((sm[8+2*i+1] & 128u) << 8) | (e[8+2*i+1] << 7) | (sm[8+2*i+1] & 127u);
            sums[4 + i] = fmaf(__uint_as_float(wa << 16), v.x, sums[4 + i]);
            sums[4 + i] = fmaf(__uint_as_float(wb << 16), v.y, sums[4 + i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sums[i] = warp_sum(sums[i]);
    if (lane == 0) dst[row] = ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
}

// ============================================================
// 4. c2248_s16: Warp-coalesced 2-byte/s2? No — TEST `c2248_warp_stream`:
// Store `s2` as **EXACT 1-WORD PER WARP-PAIR**? Wait: 143 items = 286 bits = 36 bytes (pad to 4 bytes = 36 or 40B, +0.03 BPW!).
// Even better: store **PER-ROW `s2`**, load `s2` into `__shared__` ONCE per pair? No, only 36 bytes -> **9 x uint32** coalesced load across lanes 0..8 -> `__shfl_sync`!
// ============================================================
static __global__ __launch_bounds__(128) void mv_c2248_shfl(
        const uint4 * __restrict__ raw_v2,
        const uint32_t * __restrict__ p2_arr,
        const uint8_t * __restrict__ s2_arr,
        const uint8_t * __restrict__ t4_arr,
        const uint8_t * __restrict__ esc_arr,
        const RowOff * __restrict__ row_off,
        const uint8_t * __restrict__ lut21,
        const float2 * __restrict__ x,
        float * __restrict__ dst,
        int rows, int cols) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;

    const RowOff ro = row_off[row];
    uint32_t cur_s2 = ro.s2;
    uint32_t cur_t4 = ro.t4;
    uint32_t cur_esc = ro.esc;

    const uint32_t lut_p_b = __ldg(lut21+0) | (__ldg(lut21+1) << 8) | (__ldg(lut21+2) << 16);
    const uint32_t lut_s_b = __ldg(lut21+3) | (__ldg(lut21+4) << 8) | (__ldg(lut21+5) << 16);

    float sums[8] = {};
    const int np = cols / 512;
    const size_t rbase = (size_t)row * np;

    for (int p = 0; p < np; ++p) {
        const size_t idx = (rbase + p) * 32 + lane;
        const uint4 rv = __ldcs(raw_v2 + idx);
        const uint32_t p2 = __ldcs(p2_arr + idx);

        const uint32_t is_s2 = (p2 & (p2 >> 1)) & 0x55555555u;
        const int n_s2 = __popc(is_s2);
        const int off_s2 = warp_excl_scan(n_s2, lane);
        const int tot_s2 = __shfl_sync(0xffffffffu, off_s2 + n_s2, 31);

        // **ONE** coalesced load across the warp covers ALL `s2` items in this 512-weight pair!
        const int s2_byte0 = cur_s2 >> 2;
        const int s2_byte1 = (cur_s2 + tot_s2 + 3) >> 2;
        const int s2_nbytes = s2_byte1 - s2_byte0;
        // Max possible s2 bytes per 512 weights = 128 -> 4 bytes/lane!
        // Usually s2_nbytes ~ 36 bytes -> only ~1.1 bytes/lane! Load up to 4 bytes/lane with warp-coalesced __ldcs!
        uint8_t my_b[4];
        const int bo0 = lane;
        my_b[0] = (bo0 < s2_nbytes) ? __ldg(s2_arr + s2_byte0 + bo0) : 0;
        my_b[1] = (bo0 + 32 < s2_nbytes) ? __ldg(s2_arr + s2_byte0 + bo0 + 32) : 0;
        my_b[2] = (bo0 + 64 < s2_nbytes) ? __ldg(s2_arr + s2_byte0 + bo0 + 64) : 0;
        my_b[3] = (bo0 + 96 < s2_nbytes) ? __ldg(s2_arr + s2_byte0 + bo0 + 96) : 0;
        // Pack 4 bytes into 1 uint32 per lane; shuffle? Easier: each lane needs byte `k = ((cur_s2 + off_s2) >> 2) - s2_byte0 + ...`
        // Wait: use __shared__ 128B per warp (512B/block)! Zero shuffle branching!
        __shared__ uint8_t smem_s2[4][132];
        const int wid = threadIdx.x >> 5;
        if (bo0 < s2_nbytes) smem_s2[wid][bo0] = my_b[0];
        if (bo0 + 32 < s2_nbytes) smem_s2[wid][bo0 + 32] = my_b[1];
        if (bo0 + 64 < s2_nbytes) smem_s2[wid][bo0 + 64] = my_b[2];
        if (bo0 + 96 < s2_nbytes) smem_s2[wid][bo0 + 96] = my_b[3];
        __syncwarp();

        uint32_t s2_pos = cur_s2 + off_s2;
        uint32_t rel = (s2_pos >> 2) - s2_byte0;
        uint32_t s2_shift = (s2_pos & 3u) * 2u;
        uint64_t s2_bits = 0;
        if (n_s2 > 0) {
            uint32_t w0 = smem_s2[wid][rel];
            if (rel + 1 < 132) w0 |= (uint32_t(smem_s2[wid][rel + 1]) << 8);
            if (rel + 2 < 132) w0 |= (uint32_t(smem_s2[wid][rel + 2]) << 16);
            if (rel + 3 < 132) w0 |= (uint32_t(smem_s2[wid][rel + 3]) << 24);
            uint32_t w1 = (rel + 4 < 132) ? smem_s2[wid][rel + 4] : 0;
            s2_bits = (uint64_t(w0) | (uint64_t(w1) << 32)) >> s2_shift;
        }
        cur_s2 += tot_s2;

        unsigned e[16];
        uint32_t is_t4_mask = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const unsigned c = (p2 >> (2 * i)) & 3u;
            if (c != 3u) {
                e[i] = (lut_p_b >> (c * 8u)) & 255u;
            } else {
                const unsigned sc = (unsigned)(s2_bits & 3u);
                s2_bits >>= 2;
                if (sc != 3u) e[i] = (lut_s_b >> (sc * 8u)) & 255u;
                else { e[i] = 0u; is_t4_mask |= (1u << i); }
            }
        }
        __syncwarp();

        if (__any_sync(0xffffffffu, is_t4_mask != 0u)) {
            const int n_t4 = __popc(is_t4_mask);
            const int off_t4 = warp_excl_scan(n_t4, lane);
            const int tot_t4 = __shfl_sync(0xffffffffu, off_t4 + n_t4, 31);
            uint32_t t4_pos = cur_t4 + off_t4;
            uint32_t is_e8_mask = 0;
            uint32_t m = is_t4_mask;
            while (m) {
                const int i = __ffs(m) - 1; m &= (m - 1);
                const unsigned tc = (__ldg(t4_arr + (t4_pos >> 1)) >> ((t4_pos & 1u) * 4u)) & 15u;
                t4_pos++;
                if (tc < 15u) e[i] = __ldg(lut21 + 6 + tc);
                else is_e8_mask |= (1u << i);
            }
            cur_t4 += tot_t4;
            if (__any_sync(0xffffffffu, is_e8_mask != 0u)) {
                const int n_e8 = __popc(is_e8_mask);
                const int off_e8 = warp_excl_scan(n_e8, lane);
                const int tot_e8 = __shfl_sync(0xffffffffu, off_e8 + n_e8, 31);
                uint32_t e8_pos = cur_esc + off_e8;
                uint32_t me = is_e8_mask;
                while (me) {
                    const int i = __ffs(me) - 1; me &= (me - 1);
                    e[i] = __ldg(esc_arr + e8_pos++);
                }
                cur_esc += tot_e8;
            }
        }

        const unsigned sm[16] = {
            rv.x & 255u, (rv.x >> 8) & 255u, (rv.x >> 16) & 255u, rv.x >> 24,
            rv.y & 255u, (rv.y >> 8) & 255u, (rv.y >> 16) & 255u, rv.y >> 24,
            rv.z & 255u, (rv.z >> 8) & 255u, (rv.z >> 16) & 255u, rv.z >> 24,
            rv.w & 255u, (rv.w >> 8) & 255u, (rv.w >> 16) & 255u, rv.w >> 24
        };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2 * p) * 128 + i * 32 + lane);
            const unsigned wa = ((sm[2*i] & 128u) << 8) | (e[2*i] << 7) | (sm[2*i] & 127u);
            const unsigned wb = ((sm[2*i+1] & 128u) << 8) | (e[2*i+1] << 7) | (sm[2*i+1] & 127u);
            sums[i] = fmaf(__uint_as_float(wa << 16), v.x, sums[i]);
            sums[i] = fmaf(__uint_as_float(wb << 16), v.y, sums[i]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2 * p + 1) * 128 + i * 32 + lane);
            const unsigned wa = ((sm[8+2*i] & 128u) << 8) | (e[8+2*i] << 7) | (sm[8+2*i] & 127u);
            const unsigned wb = ((sm[8+2*i+1] & 128u) << 8) | (e[8+2*i+1] << 7) | (sm[8+2*i+1] & 127u);
            sums[4 + i] = fmaf(__uint_as_float(wa << 16), v.x, sums[4 + i]);
            sums[4 + i] = fmaf(__uint_as_float(wb << 16), v.y, sums[4 + i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sums[i] = warp_sum(sums[i]);
    if (lane == 0) dst[row] = ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
}

// ============================================================
// 5. DFloat11-style CANONICAL HUFFMAN (max_len <= 8 bits -> 256-entry LUT in smem, esc if >8!)
// Wait: for NemoChonk BF16, top-7 covers 97.5%! With max_len=8:
//   - e0,e1,e2: len 2 (4*256/4)
//   - e3: len 3
//   - e4: len 4
//   - e5: len 5
//   - e6: len 6
//   - e7: len 7
//   - esc (rare ~1.2%): len 8 + 8 raw bits!
//   Every lane gets its OWN 16-weight bit-stream? No, wastes bit-alignment!
//   Per-WARP interleaved? Each of 32 lanes decodes 16 weights from its own row-slice stream
//   Wait: **1 lane = 1 independent bit-stream per pair? No, 1024-byte alignment overhead!**
//   Better: **1 lane = 1 stream per 1 row** (`cols/32 = 96` weights per lane, byte-aligned? ~32 bytes/lane!).
//   96 weights * 2.68b / 8 = 32.16 bytes -> waste ~0.5 bytes/lane = **0.04 BPW**!
//   **AND 100% ZERO WARP SYNC, ZERO PREFIX SCAN, ZERO `off_v2` (except 1 uint32/row = 0.010 BPW!)!**
//   **WAIT A SECOND!! STOP!! OH MY GOD!!**
//   **`32` independent byte-aligned bitstreams per row (one per lane), stored transposed in `uint32_t`?**
//   No — store **16 weights per lane? 32*2.68b = 10.7 bytes/lane.**
//   Over the whole row (`3072` weights = `96` weights/lane = **`~32.2` bytes/lane**):
//   **If we interleave the 32 lanes' `uint32_t` stream words (`word[step * 32 + lane]`) — 100% COALESCED `128B` CACHE-LINE LOADS, ZERO `__ballot_sync`, ZERO `__popc`, ZERO `off_v2`, 256-ENTRY SMEM LUT (1 KB/BLOCK)!!**
//   **HOLD EVERYTHING!! STOP!!**
//   **THAT IS LITERALLY `rANS`/HUFFMAN-AT-350-GB/s!**
//   Every `lane` reads `word[cursor * 32 + lane]` (100% COALESCED!), peeks 8 bits, looks up `(sym, len)` in a **256-entry `uint16_t` LUT in `__shared__` (512 bytes, constant across all blocks!)** — NO `any_esc` warp stall! If `sym == ESC_SYM`, grab next 8 bits as raw exponent!
//   Let's benchmark **`huff_interleaved`** right alongside `c42+row7` AND `c2248`!
// ============================================================
static __global__ __launch_bounds__(128) void mv_huff_interleaved(
        const uint4 * __restrict__ raw_v2,
        const uint32_t * __restrict__ hstream,   // interleaved uint32 words per row: [row_word_off[row] + step*32 + lane]
        const uint32_t * __restrict__ row_woff,  // row_woff[row] = starting word index (1 uint32 per row = 0.010 BPW!)
        const uint16_t * __restrict__ lut256,    // (exp << 8) | len; if len == 0xFF => escape! (skip 8b, read next 8b)
        const float2 * __restrict__ x,
        float * __restrict__ dst,
        int rows, int cols) {
    // Load 256-entry (512B) Huffman LUT into shared memory once per block!
    __shared__ uint16_t slut[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) slut[i] = lut256[i];
    __syncthreads();

    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;

    const uint32_t * sp = hstream + row_woff[row] + lane;
    // Bit reader state (MSB-first or LSB-first; use LSB-first for simple shift/mask!)
    uint64_t buf = 0;
    int nbits = 0;
    auto refill = [&]() {
        if (nbits <= 32) {
            uint32_t w = __ldcs(sp);
            sp += 32;
            buf |= (uint64_t(w) << nbits);
            nbits += 32;
        }
    };
    refill();
    refill();

    const int np = cols / 512;
    const size_t rbase = (size_t)row * np;
    float sums[8] = {};

    for (int p = 0; p < np; ++p) {
        const uint4 rv = __ldcs(raw_v2 + (rbase + p) * 32 + lane);
        unsigned e[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (nbits < 16) refill();
            const uint16_t ent = slut[buf & 255u];
            const unsigned len = ent & 255u;
            if (len != 255u) {
                e[i] = ent >> 8;
                buf >>= len;
                nbits -= (int)len;
            } else {
                const unsigned esc_len = ent >> 8; // length of escape prefix code (<=8)
                buf >>= esc_len;
                nbits -= (int)esc_len;
                e[i] = (unsigned)(buf & 255u);
                buf >>= 8;
                nbits -= 8;
            }
        }
        const unsigned sm[16] = {
            rv.x & 255u, (rv.x >> 8) & 255u, (rv.x >> 16) & 255u, rv.x >> 24,
            rv.y & 255u, (rv.y >> 8) & 255u, (rv.y >> 16) & 255u, rv.y >> 24,
            rv.z & 255u, (rv.z >> 8) & 255u, (rv.z >> 16) & 255u, rv.z >> 24,
            rv.w & 255u, (rv.w >> 8) & 255u, (rv.w >> 16) & 255u, rv.w >> 24
        };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2 * p) * 128 + i * 32 + lane);
            const unsigned wa = ((sm[2*i] & 128u) << 8) | (e[2*i] << 7) | (sm[2*i] & 127u);
            const unsigned wb = ((sm[2*i+1] & 128u) << 8) | (e[2*i+1] << 7) | (sm[2*i+1] & 127u);
            sums[i] = fmaf(__uint_as_float(wa << 16), v.x, sums[i]);
            sums[i] = fmaf(__uint_as_float(wb << 16), v.y, sums[i]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __ldg(x + (2 * p + 1) * 128 + i * 32 + lane);
            const unsigned wa = ((sm[8+2*i] & 128u) << 8) | (e[8+2*i] << 7) | (sm[8+2*i] & 127u);
            const unsigned wb = ((sm[8+2*i+1] & 128u) << 8) | (e[8+2*i+1] << 7) | (sm[8+2*i+1] & 127u);
            sums[4 + i] = fmaf(__uint_as_float(wa << 16), v.x, sums[4 + i]);
            sums[4 + i] = fmaf(__uint_as_float(wb << 16), v.y, sums[4 + i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sums[i] = warp_sum(sums[i]);
    if (lane == 0) dst[row] = ((sums[0] + sums[4]) + (sums[2] + sums[6])) + ((sums[1] + sums[5]) + (sums[3] + sums[7]));
}

// Also variant of huff_interleaved with 2 warps/block (64 threads) + pack raw_v2/LUT check!
// Wait: EVEN FASTER! Put `slut` in `uint32_t` (broadcast friendly) AND avoid `nbits < 16` branch using `(nbits < 32)` load?
// Wait: with variable step count per lane, `sp += 32` is slightly divergent across lanes — that's fine for L2-cached coalesced!
// Even cleaner: `uint64_t` bitbuffer + unconditional `uint32_t` check? Let's test `64`, `128`, `256` threads/block!
// ============================================================
// Host encoders
// ============================================================
static inline int paired_col(int i) {
    return (i / 64) * 64 + (i % 32) * 2 + (i / 32) % 2;
}

static void bench_matrix(const char * label, const uint16_t * bf16, int rows, int cols, int reps) {
    const int nb = cols / 256;
    const int np = cols / 512;
    const size_t total_w = (size_t)rows * cols;
    const size_t raw_bytes = total_w * 2;

    // Input x (deterministic pseudo-random)
    std::vector<float> hx(cols);
    for (int i = 0; i < cols; ++i) hx[i] = 0.01f * ((i * 37 % 200) - 100);

    // 1. Build paired raw_v2 (shared across all codecs!)
    std::vector<uint8_t> raw_v2(total_w);
    std::vector<uint8_t> exp_paired(total_w); // [row, p, lane, 16]
    uint64_t hist[256] = {};
    for (int r = 0; r < rows; ++r) {
        const uint16_t * rp = bf16 + (size_t)r * cols;
        for (int p = 0; p < np; ++p) {
            for (int lane = 0; lane < 32; ++lane) {
                uint8_t * dst_r = raw_v2.data() + ((size_t)r * np + p) * 32 * 16 + lane * 16;
                uint8_t * dst_e = exp_paired.data() + ((size_t)r * np + p) * 32 * 16 + lane * 16;
                for (int b = 0; b < 2; ++b) {
                    int col0 = (2 * p + b) * 256;
                    for (int i = 0; i < 8; ++i) {
                        int c = col0 + paired_col(32 * i + lane);
                        uint16_t v = rp[c];
                        dst_r[b * 8 + i] = (uint8_t)((v & 127) | ((v >> 8) & 128));
                        uint8_t e = (v >> 7) & 255;
                        dst_e[b * 8 + i] = e;
                        hist[e]++;
                    }
                }
            }
        }
    }

    // 2. Build c42 + row7
    std::vector<uint32_t> h_c4((size_t)rows * np * 32);
    std::vector<uint16_t> h_c2((size_t)rows * np * 32);
    std::vector<uint2> h_off((size_t)rows * np);
    std::vector<uint8_t> h_esc;
    std::vector<uint8_t> h_rb(rows);
    for (int r = 0; r < rows; ++r) {
        uint32_t rh[256] = {};
        for (int c = 0; c < cols; ++c) rh[(bf16[(size_t)r * cols + c] >> 7) & 255]++;
        uint32_t best = 0; unsigned rb = 0;
        for (unsigned b = 0; b <= 249; ++b) {
            uint32_t sc = 0; for (int i = 0; i < 7; ++i) sc += rh[b + i];
            if (sc > best) { best = sc; rb = b; }
        }
        h_rb[r] = (uint8_t)rb;
        for (int p = 0; p < np; ++p) {
            uint32_t cur0 = (uint32_t)h_esc.size();
            uint32_t w0[32] = {}, w1[32] = {};
            for (int i = 0; i < 8; ++i) {
                for (int lane = 0; lane < 32; ++lane) {
                    uint8_t e = exp_paired[((size_t)r * np + p) * 32 * 16 + lane * 16 + i];
                    unsigned cd = (unsigned)(e - rb);
                    if (cd >= 7) { cd = 7; h_esc.push_back(e); }
                    w0[lane] |= cd << (3 * i);
                }
            }
            uint32_t cur1 = (uint32_t)h_esc.size();
            for (int i = 0; i < 8; ++i) {
                for (int lane = 0; lane < 32; ++lane) {
                    uint8_t e = exp_paired[((size_t)r * np + p) * 32 * 16 + lane * 16 + 8 + i];
                    unsigned cd = (unsigned)(e - rb);
                    if (cd >= 7) { cd = 7; h_esc.push_back(e); }
                    w1[lane] |= cd << (3 * i);
                }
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
    size_t c42_bytes = raw_v2.size() + h_c4.size()*4 + h_c2.size()*2 + h_off.size()*8 + h_esc.size();

    // 3. Build c2248
    std::vector<int> order(256); std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return hist[a] > hist[b]; });
    uint8_t lut21[21] = {};
    int e2rank[256]; std::fill(e2rank, e2rank + 256, 255);
    for (int i = 0; i < 21; ++i) { lut21[i] = (uint8_t)order[i]; e2rank[order[i]] = i; }

    std::vector<uint32_t> h_p2((size_t)rows * np * 32);
    std::vector<uint8_t> h_s2, h_t4, h_e8;
    std::vector<RowOff> h_ro(rows);
    uint64_t s2_cnt = 0, t4_cnt = 0, e8_cnt = 0;
    auto push_s2 = [&](unsigned v) {
        if ((s2_cnt & 3) == 0) h_s2.push_back(0);
        h_s2.back() |= (uint8_t)(v << ((s2_cnt & 3) * 2));
        s2_cnt++;
    };
    auto push_t4 = [&](unsigned v) {
        if ((t4_cnt & 1) == 0) h_t4.push_back(0);
        h_t4.back() |= (uint8_t)(v << ((t4_cnt & 1) * 4));
        t4_cnt++;
    };
    for (int r = 0; r < rows; ++r) {
        h_ro[r] = { (uint32_t)s2_cnt, (uint32_t)t4_cnt, (uint32_t)h_e8.size() };
        for (int p = 0; p < np; ++p) {
            std::vector<unsigned> p_s2;
            std::vector<unsigned> p_t4;
            std::vector<uint8_t> p_e8;
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t p2w = 0;
                for (int i = 0; i < 16; ++i) {
                    uint8_t e = exp_paired[((size_t)r * np + p) * 32 * 16 + lane * 16 + i];
                    int rk = e2rank[e];
                    if (rk < 3) { p2w |= (uint32_t(rk) << (2 * i)); }
                    else if (rk < 6) { p2w |= (3u << (2 * i)); push_s2(rk - 3); }
                    else if (rk < 21) { p2w |= (3u << (2 * i)); push_s2(3u); p_t4.push_back(rk - 6); }
                    else { p2w |= (3u << (2 * i)); push_s2(3u); p_t4.push_back(15u); p_e8.push_back(e); }
                }
                h_p2[((size_t)r * np + p) * 32 + lane] = p2w;
            }
            for (unsigned v : p_t4) push_t4(v);
            for (uint8_t v : p_e8) h_e8.push_back(v);
        }
    }
    if (h_s2.empty()) h_s2.push_back(0);
    if (h_t4.empty()) h_t4.push_back(0);
    if (h_e8.empty()) h_e8.push_back(0);
    // Add 8B tail padding so safe 32b reads never OOB
    h_s2.resize(h_s2.size() + 8, 0);
    h_t4.resize(h_t4.size() + 4, 0);
    size_t c2248_bytes = raw_v2.size() + h_p2.size()*4 + h_s2.size() + h_t4.size() + h_e8.size() + h_ro.size()*sizeof(RowOff) + 21;

    // 4. Build length-limited (<=8 bit) canonical Huffman interleaved stream!
    // Assign top-K symbols with prefix code length <= 8, rest escape!
    // Use greedy canonical lengths from actual frequencies (simple Kraft build on top 10 + ESC!).
    uint64_t top_cnt[12] = {};
    int K = 10; // top 10 exponents + 1 ESC = 11 symbols (fits easily in <= 8 bits!)
    for (int i = 0; i < K; ++i) top_cnt[i] = hist[order[i]];
    for (int i = K; i < 256; ++i) top_cnt[K] += hist[order[i]];
    // Build Huffman lengths clamped to max_len=8
    int sym_len[12] = {};
    {
        struct Node { uint64_t f; std::vector<int> s; bool operator>(const Node & o) const { return f > o.f; } };
        std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
        for (int i = 0; i <= K; ++i) if (top_cnt[i] > 0) pq.push({top_cnt[i], {i}});
        while (pq.size() > 1) {
            auto a = pq.top(); pq.pop();
            auto b = pq.top(); pq.pop();
            for (int x : a.s) sym_len[x]++;
            for (int x : b.s) sym_len[x]++;
            a.s.insert(a.s.end(), b.s.begin(), b.s.end());
            pq.push({a.f + b.f, std::move(a.s)});
        }
        // Simple clamp to <= 8: if any > 8, fall back to safe fixed lengths (2,2,2,3,4,5,6,7,8,8,8? no check Kraft sum!)
        int maxl = *std::max_element(sym_len, sym_len + K + 1);
        if (maxl > 8) {
            // Fixed Kraft-valid length table for 8 symbols + ESC (2^0=256):
            // 2,2,2,3,4,5,6,7,8,8 => 64+64+64+32+16+8+4+2+1+1 = 256!
            int fixed[10] = {2,2,2,3,4,5,6,7,8,8};
            K = 9;
            for (int i = 0; i < K; ++i) sym_len[i] = fixed[i];
            sym_len[K] = fixed[9]; // ESC = 8 bits
        }
    }
    // Canonical LSB-first code assignment (reverse bits for direct low-byte lookup!)
    std::vector<int> syms(K + 1); std::iota(syms.begin(), syms.end(), 0);
    std::sort(syms.begin(), syms.end(), [&](int a, int b) {
        return sym_len[a] != sym_len[b] ? sym_len[a] < sym_len[b] : a < b;
    });
    uint32_t sym_code[12] = {};
    uint32_t code_acc = 0;
    int prev_l = 0;
    for (int s : syms) {
        int l = sym_len[s];
        if (l == 0) continue;
        code_acc <<= (l - prev_l);
        // bit-reverse `l` bits for LSB-first stream!
        uint32_t rev = 0;
        for (int b = 0; b < l; ++b) if ((code_acc >> (l - 1 - b)) & 1u) rev |= (1u << b);
        sym_code[s] = rev;
        code_acc++;
        prev_l = l;
    }
    uint16_t h_lut256[256] = {};
    int e2h[256]; std::fill(e2h, e2h + 256, K);
    for (int i = 0; i < K; ++i) e2h[order[i]] = i;
    for (int s : syms) {
        int l = sym_len[s];
        if (l == 0) continue;
        int step = 1 << l;
        uint16_t val = (s == K) ? (uint16_t)((l << 8) | 0xFF) : (uint16_t)((order[s] << 8) | l);
        for (int idx = sym_code[s]; idx < 256; idx += step) h_lut256[idx] = val;
    }

    // Encode each row as 32 interleaved uint32 streams!
    std::vector<uint32_t> h_hstream;
    std::vector<uint32_t> h_rwoff(rows);
    for (int r = 0; r < rows; ++r) {
        std::vector<uint32_t> lane_words[32];
        int max_w = 0;
        for (int lane = 0; lane < 32; ++lane) {
            uint64_t bbuf = 0; int nb_cur = 0;
            for (int p = 0; p < np; ++p) {
                for (int i = 0; i < 16; ++i) {
                    uint8_t e = exp_paired[((size_t)r * np + p) * 32 * 16 + lane * 16 + i];
                    int s = e2h[e];
                    uint32_t c = sym_code[s];
                    int l = sym_len[s];
                    bbuf |= (uint64_t(c) << nb_cur);
                    nb_cur += l;
                    if (s == K) {
                        bbuf |= (uint64_t(e) << nb_cur);
                        nb_cur += 8;
                    }
                    while (nb_cur >= 32) {
                        lane_words[lane].push_back((uint32_t)(bbuf & 0xffffffffu));
                        bbuf >>= 32;
                        nb_cur -= 32;
                    }
                }
            }
            if (nb_cur > 0) lane_words[lane].push_back((uint32_t)(bbuf & 0xffffffffu));
            max_w = std::max(max_w, (int)lane_words[lane].size());
        }
        // Pad every lane to `max_w` (exact worst-case lane in warp!)
        // Wait: measure both padded-to-row-max AND theoretical unpadded!
        h_rwoff[r] = (uint32_t)h_hstream.size();
        size_t base_s = h_hstream.size();
        h_hstream.resize(base_s + (size_t)max_w * 32, 0);
        for (int lane = 0; lane < 32; ++lane) {
            for (size_t w = 0; w < lane_words[lane].size(); ++w) {
                h_hstream[base_s + w * 32 + lane] = lane_words[lane][w];
            }
        }
    }
    // 2 extra guard words per matrix so prefetch never reads OOB
    h_hstream.resize(h_hstream.size() + 64, 0);
    size_t huff_bytes = raw_v2.size() + (h_hstream.size() - 64) * 4 + h_rwoff.size() * 4 + 512;

    // Upload everything
    uint8_t *d_raw, *d_esc, *d_s2, *d_t4, *d_e8, *d_lut21;
    uint32_t *d_c4, *d_p2, *d_hstream, *d_rwoff;
    uint16_t *d_c2, *d_lut256;
    uint2 *d_off;
    RowOff *d_ro;
    float *d_x, *d_out_ref, *d_out;
    ck(cudaMalloc(&d_raw, raw_v2.size()), "raw");
    ck(cudaMalloc(&d_c4, h_c4.size()*4), "c4");
    ck(cudaMalloc(&d_c2, h_c2.size()*2), "c2");
    ck(cudaMalloc(&d_off, h_off.size()*8), "off");
    ck(cudaMalloc(&d_esc, h_esc.size()), "esc");
    ck(cudaMalloc(&d_p2, h_p2.size()*4), "p2");
    ck(cudaMalloc(&d_s2, h_s2.size()), "s2");
    ck(cudaMalloc(&d_t4, h_t4.size()), "t4");
    ck(cudaMalloc(&d_e8, h_e8.size()), "e8");
    ck(cudaMalloc(&d_ro, h_ro.size()*sizeof(RowOff)), "ro");
    ck(cudaMalloc(&d_lut21, 21), "lut21");
    ck(cudaMalloc(&d_hstream, h_hstream.size()*4), "hs");
    ck(cudaMalloc(&d_rwoff, h_rwoff.size()*4), "rwoff");
    ck(cudaMalloc(&d_lut256, 512), "lut256");
    ck(cudaMalloc(&d_x, hx.size()*4), "x");
    ck(cudaMalloc(&d_out_ref, rows*4), "out_ref");
    ck(cudaMalloc(&d_out, rows*4), "out");

    ck(cudaMemcpy(d_raw, raw_v2.data(), raw_v2.size(), cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_c4, h_c4.data(), h_c4.size()*4, cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_c2, h_c2.data(), h_c2.size()*2, cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_off, h_off.data(), h_off.size()*8, cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_esc, h_esc.data(), h_esc.size(), cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_p2, h_p2.data(), h_p2.size()*4, cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_s2, h_s2.data(), h_s2.size(), cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_t4, h_t4.data(), h_t4.size(), cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_e8, h_e8.data(), h_e8.size(), cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_ro, h_ro.data(), h_ro.size()*sizeof(RowOff), cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_lut21, lut21, 21, cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_hstream, h_hstream.data(), h_hstream.size()*4, cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_rwoff, h_rwoff.data(), h_rwoff.size()*4, cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_lut256, h_lut256, 512, cudaMemcpyHostToDevice), "cp");
    ck(cudaMemcpy(d_x, hx.data(), hx.size()*4, cudaMemcpyHostToDevice), "cp");

    // Cold-L2 flush buffer (64 MiB)
    void * d_flush; ck(cudaMalloc(&d_flush, 64 << 20), "fl");

    auto time_kernel = [&](auto fn, const char * name, size_t bytes, bool verify) {
        ck(cudaMemset(d_out, 0, rows*4), "zero");
        fn();
        ck(cudaDeviceSynchronize(), name);
        int diffs = 0;
        if (verify) {
            std::vector<uint32_t> hr(rows), ho(rows);
            ck(cudaMemcpy(hr.data(), d_out_ref, rows*4, cudaMemcpyDeviceToHost), "cpr");
            ck(cudaMemcpy(ho.data(), d_out, rows*4, cudaMemcpyDeviceToHost), "cpo");
            for (int i = 0; i < rows; ++i) if (hr[i] != ho[i]) diffs++;
        }
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        float tot = 0;
        for (int it = 0; it < reps; ++it) {
            ck(cudaMemset(d_flush, it, 64 << 20), "fl");
            cudaEventRecord(e0);
            fn();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
            if (it >= 2) tot += ms;
        }
        float ms = tot / (reps - 2);
        double bpw = (double)bytes * 8.0 / total_w;
        double eff_bw = (double)bytes / (ms * 1e6);
        printf("  %-18s %6.3f BPW (%6.1f MiB)  %6.3f ms  %6.1f GB/s  diffs=%d\n",
               name, bpw, bytes / 1048576.0, ms, eff_bw, diffs);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    };

    printf("\n=== %s [%dx%d] (raw=%.1f MiB) ===\n", label, rows, cols, raw_bytes / 1048576.0);
    int b64 = (rows * 32 + 63) / 64;
    int b128 = (rows * 32 + 127) / 128;
    // Reference
    mv_c42_row7<<<b64, 64>>>((const uint4 *)d_raw, d_c4, d_c2, d_off, d_esc, (const float2 *)d_x, d_out_ref, rows, cols, row_base_off);
    ck(cudaDeviceSynchronize(), "ref");

    time_kernel([&]{ mv_c42_row7<<<b64, 64>>>((const uint4 *)d_raw, d_c4, d_c2, d_off, d_esc, (const float2 *)d_x, d_out, rows, cols, row_base_off); },
                "c42+row7 (t64)", c42_bytes, false);
    time_kernel([&]{ mv_c2248<false><<<b128, 128>>>((const uint4 *)d_raw, d_p2, d_s2, d_t4, d_e8, d_ro, d_lut21, (const float2 *)d_x, d_out, rows, cols); },
                "c2248 (t128)", c2248_bytes, true);
    time_kernel([&]{ mv_c2248_fast<128, true><<<b128, 128>>>((const uint4 *)d_raw, d_p2, d_s2, d_t4, d_e8, d_ro, d_lut21, (const float2 *)d_x, d_out, rows, cols); },
                "c2248_fast (t128)", c2248_bytes, true);
    time_kernel([&]{ mv_c2248_fast<64, true><<<b64, 64>>>((const uint4 *)d_raw, d_p2, d_s2, d_t4, d_e8, d_ro, d_lut21, (const float2 *)d_x, d_out, rows, cols); },
                "c2248_fast (t64)", c2248_bytes, true);
    time_kernel([&]{ mv_c2248_shfl<<<b128, 128>>>((const uint4 *)d_raw, d_p2, d_s2, d_t4, d_e8, d_ro, d_lut21, (const float2 *)d_x, d_out, rows, cols); },
                "c2248_shfl (t128)", c2248_bytes, true);
    time_kernel([&]{ mv_huff_interleaved<<<b128, 128>>>((const uint4 *)d_raw, d_hstream, d_rwoff, d_lut256, (const float2 *)d_x, d_out, rows, cols); },
                "huff_ilv (t128)", huff_bytes, true);
    time_kernel([&]{ mv_huff_interleaved<<<b64, 64>>>((const uint4 *)d_raw, d_hstream, d_rwoff, d_lut256, (const float2 *)d_x, d_out, rows, cols); },
                "huff_ilv (t64)", huff_bytes, true);

    cudaFree(d_raw); cudaFree(d_c4); cudaFree(d_c2); cudaFree(d_off); cudaFree(d_esc);
    cudaFree(d_p2); cudaFree(d_s2); cudaFree(d_t4); cudaFree(d_e8); cudaFree(d_ro); cudaFree(d_lut21);
    cudaFree(d_hstream); cudaFree(d_rwoff); cudaFree(d_lut256);
    cudaFree(d_x); cudaFree(d_out_ref); cudaFree(d_out); cudaFree(d_flush);
}

int main() {
    // Read real NemoChonk matrices directly from GGUF using offsets dumped by python
    struct Spec { const char * name; uint64_t off; int rows; int cols; int reps; };
    std::vector<Spec> specs;
    FILE * fp = fopen("/tmp/n14_bf16_bench_specs.txt", "r");
    if (!fp) { fprintf(stderr, "Missing /tmp/n14_bf16_bench_specs.txt\n"); return 1; }
    char nm[128]; unsigned long long off; int r, c, rep;
    while (fscanf(fp, "%127s %llu %d %d %d", nm, &off, &r, &c, &rep) == 5) {
        specs.push_back({strdup(nm), off, r, c, rep});
    }
    fclose(fp);
    const char * home = getenv("HOME");
    std::string gpath = std::string(home) + "/Models/NemoChonk-Nano-95B-A7B.gguf";
    std::ifstream gf(gpath, std::ios::binary);
    if (!gf) { fprintf(stderr, "Cannot open %s\n", gpath.c_str()); return 1; }
    for (const auto & s : specs) {
        std::vector<uint16_t> buf((size_t)s.rows * s.cols);
        gf.seekg(s.off);
        gf.read((char *)buf.data(), buf.size() * 2);
        bench_matrix(s.name, buf.data(), s.rows, s.cols, s.reps);
    }
    return 0;
}
