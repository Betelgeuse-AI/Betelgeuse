#include "../g02c/pairs.cuh"
#include "../g02c/staging.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace pairs;

template<class F> static double bench_ms_us(F fn, int warmup = 5, int reps = 31) {
    cudaEvent_t a, b;
    CU(cudaEventCreate(&a));
    CU(cudaEventCreate(&b));
    for (int i = 0; i < warmup; ++i) { fn(); }
    CU(cudaDeviceSynchronize());
    std::vector<float> times;
    times.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        CU(cudaEventRecord(a));
        fn();
        CU(cudaEventRecord(b));
        CU(cudaEventSynchronize(b));
        float ms = 0;
        CU(cudaEventElapsedTime(&ms, a, b));
        times.push_back(ms * 1000.f);
    }
    CU(cudaEventDestroy(a));
    CU(cudaEventDestroy(b));
    std::sort(times.begin(), times.end());
    return times[reps / 2];
}

// ---------- V1: G02-D pairs WITHOUT shared payload staging (direct L1 global reads) ----------
template<int warps = 4, bool pack16_lut = false>
__global__ void decode_pairs_noscratch(const u32 * __restrict__ packed, int first, const activation * __restrict__ x, int groups, float * __restrict__ partial) {
    __shared__ u32 lut32[slots];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tile_id = blockIdx.x * warps + warp;
    const u32 entry = packed[first + tile_id];
    const bool compact = entry >> 31;
    const u32 * tile = packed + (entry & 0x7fffffff);
    u32 raw = tile[lane];
    int size = compact ? (raw >> 24) : reinterpret_cast<const uint8_t *>(tile + 40)[lane];
    int other = reinterpret_cast<const uint8_t *>(tile + 32)[lane];
    if (compact) { raw = ((raw & 4095) + 4608) | ((((raw >> 12) & 4095) + 48128) << 16); }
    half2 meta = __halves2half2(__ushort_as_half(raw & 65535), __ushort_as_half(raw >> 16));
    int split = (size + 160) * 2;
    size = split + (other + 160) * 2;
    int end = size;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
        int add = __shfl_up_sync(~0u, end, i);
        if (lane >= i) { end += add; }
    }
    int start = end - size;
    const u32 * data = tile + (compact ? 40 : header);
    for (int j = threadIdx.x; j < slots; j += warps * 32) { lut32[j] = dec[j]; }
    __syncthreads();
    int g = tile_id * 32 + lane;
    u32 p = start, r = -start - split, p2 = start + split, r2 = -end;
    float2 mo = __half22float2(meta);
    u32 bias = ((-__float2int_rn(mo.y + 7.5f)) & 15) * 0x01010101u;
    float acc = 0;
    const int k = tile_id % groups;
#pragma unroll 4
    for (int i = 0; i < 2; ++i) {
        int sa[4] = {};
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            int a[4], b[4];
            next8<false>(data, lut32, p, bias, a[0], b[0]);
            next8<true >(data, lut32, r, bias, a[1], b[1]);
            next8<false>(data, lut32, p2, bias, a[2], b[2]);
            next8<true >(data, lut32, r2, bias, a[3], b[3]);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                sa[h] = __dp4a(a[h], x[k * 8 + i + 2 * h].q[j], sa[h]);
                sa[h] = __dp4a(b[h], x[k * 8 + i + 2 * h].q[j + 1], sa[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float2 act = __half22float2(x[k * 8 + i + 2 * h].ds);
            acc += act.x * sa[h] + mo.y * act.y;
        }
    }
    partial[g] = acc * mo.x;
}

// ---------- V2: Sign (fixed 1b) + Magnitude pair canonical prefix (max 8b = 256-entry 512B LUT!) ----------
// 64 symbols (m0, m1) in 0..7. Using canonical length-limited code <= 8 bits (or 9 bits).
constexpr int m_bits = 9;
constexpr int m_slots = 1 << m_bits;
__device__ u32 m_enc[64];
__device__ uint16_t m_dec16[m_slots]; // [15:12]=m1, [11:8]=m0, [7:0]=len
__device__ u32 m_dec32[m_slots];      // [27:24]=m1, [19:16]=m0, [7:0]=len (wait: byte-aligned [31:24]=m1, [23:16]=m0)

static int init_mpair(const block * host, int count) {
    // Compute actual magnitude-pair histogram from matrix sample
    std::vector<uint64_t> hist(64, 1);
    int step = std::max(1, count / 16384);
    for (int i = 0; i < count; i += step) {
        float o = __half2float(host[i].meta.y);
        int shift = (int)std::rint(o + 7.5f);
        const uint8_t * c = reinterpret_cast<const uint8_t *>(host[i].codes);
        for (int j = 0; j < 128; ++j) {
            int q0 = ((c[j] & 15) + shift) & 15;
            int q1 = ((c[j] >> 4) + shift) & 15;
            int m0 = q0 >= 8 ? q0 - 8 : 7 - q0;
            int m1 = q1 >= 8 ? q1 - 8 : 7 - q1;
            hist[(m0 << 3) | m1]++;
        }
    }
    // Length-limited optimal (or greedy package-merge / simple sort with exact Kraft counts)
    // Use standard counts matching length-limited <= 9 bits for 64 symbols
    // Build Huffman tree first, clamp depth to m_bits by redistributing counts
    std::vector<int> order(64);
    for (int i = 0; i < 64; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return hist[a] > hist[b]; });
    // Exact canonical counts: find best valid length assignment <= 9 bits via Kraft DP / fixed tuned
    // Try lengths computed from -log2(p), clamped to [4, 9], then adjust to Kraft sum == 512.
    double total = 0;
    for (auto v : hist) total += v;
    int len[64];
    int kraft = 0;
    for (int r = 0; r < 64; ++r) {
        double p = hist[order[r]] / total;
        int L = (int)std::round(-std::log2(p));
        L = std::max(4, std::min(m_bits, L));
        len[r] = L;
        kraft += 1 << (m_bits - L);
    }
    while (kraft > m_slots) {
        // Lengthen the symbol with smallest marginal loss (increase len[r] by 1 from bottom up)
        int best = -1; double best_d = 1e30;
        for (int r = 0; r < 64; ++r) {
            if (len[r] < m_bits) {
                double p = hist[order[r]] / total;
                if (p < best_d) { best_d = p; best = r; }
            }
        }
        kraft -= 1 << (m_bits - len[best] - 1);
        len[best]++;
    }
    while (kraft < m_slots) {
        // Shorten the highest-prob symbol that fits
        int best = -1; double best_p = -1;
        for (int r = 0; r < 64; ++r) {
            int save = 1 << (m_bits - len[r]);
            if (len[r] > 3 && kraft + save <= m_slots) {
                double p = hist[order[r]] / total;
                if (p > best_p) { best_p = p; best = r; }
            }
        }
        if (best < 0) break;
        kraft += 1 << (m_bits - len[best]);
        len[best]--;
    }
    // Sort by length then symbol probability
    int counts[m_bits + 1] = {};
    for (int r = 0; r < 64; ++r) counts[len[r]]++;
    u32 enc_h[64];
    uint16_t dec16_h[m_slots];
    u32 dec32_h[m_slots];
    int rank = 0, prefix = 0;
    double avg = 0;
    for (int L = 1; L <= m_bits; ++L) {
        prefix *= 2;
        for (int j = 0; j < counts[L]; ++j, ++prefix) {
            int sym = order[rank++];
            avg += L * (hist[sym] / total);
            int code = 0;
            for (int i = 0; i < L; ++i) code = code * 2 + ((prefix >> i) & 1);
            enc_h[sym] = (code << 8) | L;
            int m0 = sym >> 3, m1 = sym & 7;
            for (int i = code; i < m_slots; i += (1 << L)) {
                dec16_h[i] = uint16_t((m1 << 12) | (m0 << 8) | L);
                dec32_h[i] = u32((m1 << 24) | (m0 << 16) | L);
            }
        }
    }
    if (rank != 64 || prefix != m_slots) { fprintf(stderr, "bad mpair tree %d %d\n", rank, prefix); exit(1); }
    CU(cudaMemcpyToSymbol(m_enc, enc_h, sizeof(enc_h)));
    CU(cudaMemcpyToSymbol(m_dec16, dec16_h, sizeof(dec16_h)));
    CU(cudaMemcpyToSymbol(m_dec32, dec32_h, sizeof(dec32_h)));
    printf("mpair_code avg_bits_per_pair=%.4f payload_bpw=%.4f (with_sign=%.4f)\n", avg, avg / 2.0, 1.0 + avg / 2.0);
    return 0;
}

// Each tile: 32 rows, 1 K group (256 weights/row).
// Stored layout (FLUTE-style coalesced SoA per tile!):
//   meta[32] (half2, 32 words)
//   signs[8][32] (256 words: 1 u32 = 32 signs per 32-weight subblock, coalesced across lanes!)
//   len_bytes[32] (8 words: u16 bit length of mag stream for each lane, or u8 byte length) -> 16 words (u16)
//   mag_stream[] (variable length, word-aligned)
// Using 4 independent mag streams per lane (64 weights = 32 pairs per stream), packed sequentially in 4 sub-arrays
// actually: pack 4 streams of lane l sequentially with 1 u16 length total? Wait: 2 pairs of opposite-growing streams!
// Stream 0 forward + Stream 1 backward in half0; Stream 2 forward + Stream 3 backward in half1.
// Only need 2 bytes per lane (split_h0 / 2 - 128, tot_h1 / 2 - 128 -> fits u8 if in [256..766] bits, wait: 128 weights * 2.4 = 307 bits, so split in [160..415]!).
// Simpler for bench: store u16 len0, len1 per lane (32 words header).
struct mpair_tile_hdr {
    half2 meta[32];
    u32 signs[8][32];
    u32 lens[32]; // [15:0]=len_half0_bits (even), [31:16]=len_tot_bits (even)
};

__global__ void pack_mpair(const block * src, u32 * dst, u32 * cursor, int groups) {
    __shared__ u32 table[64], ends[32], split_s[32], base, s_signs[8][32];
    int t = threadIdx.x, lane = t & 31, g = t / 8, part = t % 8;
    if (t < 64) table[t] = m_enc[t];
    __syncthreads();
    const block & b = src[(blockIdx.x / groups * 32 + g) * groups + blockIdx.x % groups];
    int shift = __float2int_rn(__high2float(b.meta) + 7.5f);
    u32 code[16];
    int n = 0;
    u32 sgn_word = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int q = reinterpret_cast<const uint8_t *>(b.codes)[16 * part + i];
        int q0 = ((q & 15) + shift) & 15;
        int q1 = ((q >> 4) + shift) & 15;
        int s0 = q0 >= 8; int m0 = s0 ? q0 - 8 : 7 - q0;
        int s1 = q1 >= 8; int m1 = s1 ? q1 - 8 : 7 - q1;
        sgn_word |= u32(s0) << (2 * i);
        sgn_word |= u32(s1) << (2 * i + 1);
        code[i] = table[(m0 << 3) | m1];
        n += code[i] & 255;
    }
    s_signs[part][g] = sgn_word;
    int end = n;
    for (int i = 1; i < 8; i *= 2) {
        int add = __shfl_up_sync(~0u, end, i, 8);
        if (part >= i) end += add;
    }
    int left = __shfl_sync(~0u, end, 3, 8);
    if (part == 7) {
        split_s[g] = (left + 1) & ~1;
        ends[g] = split_s[g] + ((end - left + 1) & ~1);
    }
    __syncthreads();
    if (t < 32) {
        int sum = ends[lane];
        for (int i = 1; i < 32; i *= 2) {
            int add = __shfl_up_sync(~0u, sum, i);
            if (lane >= i) sum += add;
        }
        ends[t] = sum;
        if (t == 31) {
            base = atomicAdd(cursor, (32 + 256 + 32) + (sum + 31) / 32);
            dst[blockIdx.x] = base;
        }
        __syncwarp();
        u32 * tile = dst + base;
        tile[t] = *reinterpret_cast<const u32 *>(&src[(blockIdx.x / groups * 32 + t) * groups + blockIdx.x % groups].meta);
        tile[32 + 256 + t] = split_s[t] | ((t ? (ends[t] - ends[t - 1]) : ends[0]) << 16);
    }
    __syncthreads();
    u32 * tile = dst + base;
    tile[32 + part * 32 + g] = sgn_word;
    int start = g ? ends[g - 1] : 0;
    const bool rev = part & 2;
    int mid = __shfl_sync(~0u, end, 1, 4);
    int limit = part < 4 ? start + split_s[g] : int(ends[g]);
    if (part >= 4) start += split_s[g] - left;
    int pos = rev ? limit - (end - n - mid) : start + end - n;
    u32 * stream = tile + (32 + 256 + 32);
    u32 word = 0;
#pragma unroll 4
    for (int i = 0; i < 16; ++i) {
        int len = code[i] & 255;
        u32 v = code[i] >> 8;
        int offset = (rev ? -pos : pos) & 31;
        int index = (rev ? pos - 1 : pos) >> 5;
        word |= v << offset;
        if (offset + len >= 32 || i == 15) {
            atomicOr(stream + index, rev ? __brev(word) : word);
            word = offset ? v >> (32 - offset) : 0;
            if (i == 15 && offset + len > 32) {
                atomicOr(stream + index + (rev ? -1 : 1), rev ? __brev(word) : word);
            }
        }
        pos += rev ? -len : len;
    }
}

template<bool reverse>
__device__ __forceinline__ void next4m(const u32 * data, const u32 * lut, u32 & p, u32 & w0, u32 & w1) {
    // 4 pairs = 8 magnitudes max 36 bits -> 2 u32 words sufficient when shifted? Use 3 words safely.
    int index = ((reverse ? ~p : p) & 65535) >> 5;
    const int step = reverse ? -1 : 1;
    u32 lo = data[index], hi = data[index + step], top = data[index + 2 * step];
    u32 first = reverse ? __brev(__funnelshift_l(hi, lo, p)) : __funnelshift_r(lo, hi, p);
    u32 second = reverse ? __brev(__funnelshift_l(top, hi, p)) : __funnelshift_r(hi, top, p);
    u32 e0 = lut[first & (m_slots - 1)];
    u32 e1 = lut[__funnelshift_r(first, first, e0) & (m_slots - 1)];
    u32 word = __funnelshift_r(first, second, e0 + e1 - 2);
    u32 e2 = lut[(word >> 2) & (m_slots - 1)];
    u32 e3 = lut[(__funnelshift_r(word, word, e2) >> 2) & (m_slots - 1)];
    p += e0 + e1 + e2 + e3;
    // e = (m1 << 24) | (m0 << 16) | len. Assemble 4 bytes per u32: [m3, m2, m1, m0] -> byte lanes of w0, w1
    w0 = __byte_perm(e0, e1, 0x7632); // low bytes: m0_0, m1_0, m0_1, m1_1
    w1 = __byte_perm(e2, e3, 0x7632);
}

template<int warps = 4, bool use_scratch = false>
__global__ void decode_mpair_dot(const u32 * __restrict__ packed, const activation * __restrict__ x, int groups, float * __restrict__ partial) {
    __shared__ u32 lut[m_slots]; // ONLY 2 KiB!
    __shared__ __align__(16) u32 scratch[use_scratch ? warps : 1][use_scratch ? 768 : 1];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tile_id = blockIdx.x * warps + warp;
    const u32 * tile = packed + packed[tile_id];
    half2 meta = *reinterpret_cast<const half2 *>(&tile[lane]);
    u32 ls = tile[32 + 256 + lane];
    int split = ls & 65535;
    int size = ls >> 16;
    int end = size;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
        int add = __shfl_up_sync(~0u, end, i);
        if (lane >= i) end += add;
    }
    int start = end - size;
    int words = (__shfl_sync(~0u, end, 31) + 31) >> 5;
    const u32 * payload = tile + (32 + 256 + 32);
    const u32 * data = payload;
    if (use_scratch && words <= 768) {
        for (int j = lane; j < words; j += 32) scratch[warp][j] = payload[j];
        data = scratch[warp];
    }
    for (int j = threadIdx.x; j < m_slots; j += warps * 32) lut[j] = m_dec32[j];
    __syncthreads();
    u32 p = start, r = -start - split, p2 = start + split, r2 = -end;
    float2 mo = __half22float2(meta);
    u32 bias = ((-__float2int_rn(mo.y + 7.5f)) & 15) * 0x01010101u;
    float acc = 0;
    const int k = tile_id % groups;
    // Sign layout: tile[32 + part*32 + lane], part = 0..7 corresponds to i + 2*h!
    // Map sign bits to byte positions {0,8,16,24}: for 4 consecutive weights, extract 4 bits and expand to 0x01010101!
    auto apply_sign = [&](u32 m4, u32 s4, u32 bias4) -> int {
        // s4 has 4 bits at positions [3:0] for the 4 lanes
        u32 sb = ((s4 & 1u)) | ((s4 & 2u) << 7) | ((s4 & 4u) << 14) | ((s4 & 8u) << 21);
        u32 qrot = m4 ^ (0x07070707u + sb);
        return int((qrot + bias4) & 0x0f0f0f0fu);
    };
#pragma unroll 4
    for (int i = 0; i < 2; ++i) {
        int sa[4] = {};
        u32 sw[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) sw[h] = tile[32 + (i + 2 * h) * 32 + lane];
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            u32 a[4], b[4];
            next4m<false>(data, lut, p, a[0], b[0]);
            next4m<true >(data, lut, r, a[1], b[1]);
            next4m<false>(data, lut, p2, a[2], b[2]);
            next4m<true >(data, lut, r2, a[3], b[3]);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                int qa = apply_sign(a[h], sw[h] >> (j * 4), bias);
                int qb = apply_sign(b[h], sw[h] >> (j * 4 + 4), bias);
                sa[h] = __dp4a(qa, x[k * 8 + i + 2 * h].q[j], sa[h]);
                sa[h] = __dp4a(qb, x[k * 8 + i + 2 * h].q[j + 1], sa[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float2 act = __half22float2(x[k * 8 + i + 2 * h].ds);
            acc += act.x * sa[h] + mo.y * act.y;
        }
    }
    partial[tile_id * 32 + lane] = acc * mo.x;
}

__global__ void unpack_mpair(const u32 * __restrict__ packed, block * __restrict__ out, int groups) {
    __shared__ u32 lut[m_slots];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tile_id = blockIdx.x * 4 + warp;
    const u32 * tile = packed + packed[tile_id];
    half2 meta = *reinterpret_cast<const half2 *>(&tile[lane]);
    u32 ls = tile[32 + 256 + lane];
    int split = ls & 65535, size = ls >> 16, end = size;
    for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, end, i); if (lane >= i) end += add; }
    int start = end - size;
    const u32 * data = tile + (32 + 256 + 32);
    for (int j = threadIdx.x; j < m_slots; j += 128) lut[j] = m_dec32[j];
    __syncthreads();
    u32 p = start, r = -start - split, p2 = start + split, r2 = -end;
    float2 mo = __half22float2(meta);
    u32 bias = ((-__float2int_rn(mo.y + 7.5f)) & 15) * 0x01010101u;
    const int k = tile_id % groups;
    const int group = (tile_id / groups * 32 + lane) * groups + k;
    out[group].meta = meta;
    auto apply_sign = [&](u32 m4, u32 s4) -> u32 {
        u32 sb = ((s4 & 1u)) | ((s4 & 2u) << 7) | ((s4 & 4u) << 14) | ((s4 & 8u) << 21);
        return ((m4 ^ (0x07070707u + sb)) + bias) & 0x0f0f0f0fu;
    };
    for (int i = 0; i < 2; ++i) {
        u32 sw[4];
        for (int h = 0; h < 4; ++h) sw[h] = tile[32 + (i + 2 * h) * 32 + lane];
        for (int j = 0; j < 8; j += 2) {
            u32 a[4], b[4];
            next4m<false>(data, lut, p, a[0], b[0]);
            next4m<true >(data, lut, r, a[1], b[1]);
            next4m<false>(data, lut, p2, a[2], b[2]);
            next4m<true >(data, lut, r2, a[3], b[3]);
            for (int h = 0; h < 4; ++h) {
                u32 qa = apply_sign(a[h], sw[h] >> (j * 4));
                u32 qb = apply_sign(b[h], sw[h] >> (j * 4 + 4));
                int o = (i + 2 * h) * 4 + j / 2;
                out[group].codes[o] = __byte_perm(qa, qb, 0x6420) | (__byte_perm(qa, qb, 0x7531) << 4);
            }
        }
    }
}

// ---------- V3: ZipServ TCA-TBE adapted to INT4 (fixed 3.0 bpw planes + compact tail) ----------
// Layout per tile (32 rows x 256 cols = 8 subblocks of 32 weights):
//   meta[32] (32 words)
//   signs[8][32] (256 words)  - bit 0..31 = sign (qrot >= 8)
//   b0[8][32]    (256 words)  - bit 0..31 = low bit of min(m, 3)
//   b1[8][32]    (256 words)  - bit 0..31 = high bit of min(m, 3)
//   tail_len_bits[32] (32 words packed as u16? 16 words!) -- only tail words needed!
//   tail[] (r1, r2, r3, r4 packed consecutively per lane!)
// Total fixed header = 32 + 768 + 16 = 816 words = 3264 B = 3.1875 bpw (+ ~0.42 tail = ~3.61 raw meta; compact meta saves 0.05!)
// Key insight: Zero LUT, Zero SMEM, Zero cp.async, Zero __syncthreads(), 100% coalesced!
// Unpack helper: parallel bit deposit pdep32 (branchless, constant-time, 0 memory!)
__device__ __forceinline__ u32 pdep32_sw(u32 x, u32 m) {
    u32 res = 0;
    u32 m0 = m;
    u32 mk = ~m << 1;
    u32 array[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        u32 mp = mk ^ (mk << 1);
        mp ^= mp << 2;
        mp ^= mp << 4;
        mp ^= mp << 8;
        mp ^= mp << 16;
        u32 mv = mp & m;
        array[i] = mv;
        m = (m ^ mv) | (mv >> (1 << i));
        mk &= ~mp;
    }
#pragma unroll
    for (int i = 4; i >= 0; --i) {
        u32 mv = array[i];
        u32 t = x << (1 << i);
        x = (x & ~mv) | (t & mv);
    }
    return x & m0;
}

__device__ __forceinline__ u32 read_bits_adv(const u32 * data, u32 & pos, int n) {
    if (n == 0) return 0;
    int idx = pos >> 5;
    int off = pos & 31;
    u32 lo = data[idx];
    u32 hi = (off + n > 32) ? data[idx + 1] : 0;
    u32 v = __funnelshift_r(lo, hi, off);
    pos += n;
    return n == 32 ? v : (v & ((1u << n) - 1u));
}

// Compute exact dot of 32 weights from (sign, b0, b1, e1, e2, e3, e4) in bitplane form!
// Wait: test BOTH (A) bitplane-to-dp4a AND (B) direct masked pop/add OR m3 base3-only ceiling!
__global__ void pack_tca(const block * src, u32 * dst, u32 * cursor, int groups) {
    __shared__ u32 ends[32], base;
    int lane = threadIdx.x; // 32 threads per tile!
    int tile_id = blockIdx.x;
    const block & b = src[(tile_id / groups * 32 + lane) * groups + tile_id % groups];
    int shift = __float2int_rn(__high2float(b.meta) + 7.5f);
    u32 sgn[8], b0[8], b1[8], r1[8], r2[8], r3[8], r4[8];
    int nr1[8], nr2[8], nr3[8], nr4[8];
    int tbits = 0;
    for (int sb = 0; sb < 8; ++sb) {
        u32 sw = 0, w0 = 0, w1 = 0, x1 = 0, x2 = 0, x3 = 0, x4 = 0;
        int c1 = 0, c2 = 0, c3 = 0, c4 = 0;
        for (int i = 0; i < 32; ++i) {
            int nib = (b.codes[sb * 4 + i / 8] >> (4 * (i & 7))) & 15;
            int qr = (nib + shift) & 15;
            int s = qr >= 8;
            int m = s ? (qr - 8) : (7 - qr);
            int mb = m > 3 ? 3 : m;
            sw |= u32(s) << i;
            w0 |= u32(mb & 1) << i;
            w1 |= u32(mb >> 1) << i;
            if (m >= 3) {
                if (m >= 4) {
                    x1 |= 1u << c1;
                    if (m >= 5) {
                        x2 |= 1u << c2;
                        if (m >= 6) {
                            x3 |= 1u << c3;
                            if (m >= 7) x4 |= 1u << c4;
                            c4++;
                        }
                        c3++;
                    }
                    c2++;
                }
                c1++;
            }
        }
        sgn[sb] = sw; b0[sb] = w0; b1[sb] = w1;
        r1[sb] = x1; r2[sb] = x2; r3[sb] = x3; r4[sb] = x4;
        nr1[sb] = c1; nr2[sb] = c2; nr3[sb] = c3; nr4[sb] = c4;
        tbits += c1 + c2 + c3 + c4;
    }
    int sum = tbits;
    for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, sum, i); if (lane >= i) sum += add; }
    ends[lane] = sum;
    if (lane == 31) {
        base = atomicAdd(cursor, 32 + 768 + (sum + 31) / 32);
        dst[tile_id] = base;
    }
    __syncwarp();
    u32 * tile = dst + base;
    tile[lane] = *reinterpret_cast<const u32 *>(&b.meta);
    for (int sb = 0; sb < 8; ++sb) {
        tile[32 + sb * 32 + lane] = sgn[sb];
        tile[32 + 256 + sb * 32 + lane] = b0[sb];
        tile[32 + 512 + sb * 32 + lane] = b1[sb];
    }
    int pos = lane ? ends[lane - 1] : 0;
    u32 * tail = tile + (32 + 768);
    auto emit = [&](u32 val, int n) {
        if (!n) return;
        int idx = pos >> 5, off = pos & 31;
        atomicOr(tail + idx, val << off);
        if (off + n > 32) atomicOr(tail + idx + 1, val >> (32 - off));
        pos += n;
    };
    for (int sb = 0; sb < 8; ++sb) {
        emit(r1[sb], nr1[sb]);
        emit(r2[sb], nr2[sb]);
        emit(r3[sb], nr3[sb]);
        emit(r4[sb], nr4[sb]);
    }
}

// Note: store starts? We can recompute exact start of each lane by warp scan of __popc? No! Just add 16 words for tbits!
__global__ void pack_tca_v2(const block * src, u32 * dst, u32 * cursor, int groups) {
    __shared__ u32 ends[32], base;
    int lane = threadIdx.x;
    int tile_id = blockIdx.x;
    const block & b = src[(tile_id / groups * 32 + lane) * groups + tile_id % groups];
    int shift = __float2int_rn(__high2float(b.meta) + 7.5f);
    u32 sgn[8], b0[8], b1[8], r1[8], r2[8], r3[8], r4[8];
    int nr1[8], nr2[8], nr3[8], nr4[8];
    int tbits = 0;
    for (int sb = 0; sb < 8; ++sb) {
        u32 sw = 0, w0 = 0, w1 = 0, x1 = 0, x2 = 0, x3 = 0, x4 = 0;
        int c1 = 0, c2 = 0, c3 = 0, c4 = 0;
        for (int i = 0; i < 32; ++i) {
            int nib = (b.codes[sb * 4 + i / 8] >> (4 * (i & 7))) & 15;
            int qr = (nib + shift) & 15;
            int s = qr >= 8;
            int m = s ? (qr - 8) : (7 - qr);
            int mb = m > 3 ? 3 : m;
            sw |= u32(s) << i;
            w0 |= u32(mb & 1) << i;
            w1 |= u32(mb >> 1) << i;
            if (m >= 3) {
                if (m >= 4) {
                    x1 |= 1u << c1;
                    if (m >= 5) {
                        x2 |= 1u << c2;
                        if (m >= 6) {
                            x3 |= 1u << c3;
                            if (m >= 7) x4 |= 1u << c4;
                            c4++;
                        }
                        c3++;
                    }
                    c2++;
                }
                c1++;
            }
        }
        sgn[sb] = sw; b0[sb] = w0; b1[sb] = w1;
        r1[sb] = x1; r2[sb] = x2; r3[sb] = x3; r4[sb] = x4;
        nr1[sb] = c1; nr2[sb] = c2; nr3[sb] = c3; nr4[sb] = c4;
        tbits += c1 + c2 + c3 + c4;
    }
    int sum = tbits;
    for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, sum, i); if (lane >= i) sum += add; }
    ends[lane] = sum;
    if (lane == 31) {
        base = atomicAdd(cursor, 32 + 16 + 768 + (sum + 31) / 32);
        dst[tile_id] = base;
    }
    __syncwarp();
    u32 * tile = dst + base;
    tile[lane] = *reinterpret_cast<const u32 *>(&b.meta);
    if (lane < 16) {
        int a = lane * 2 ? ends[lane * 2 - 1] : 0;
        int c = ends[lane * 2];
        tile[32 + lane] = u32(a) | (u32(c) << 16);
    }
    for (int sb = 0; sb < 8; ++sb) {
        tile[48 + sb * 32 + lane] = sgn[sb];
        tile[48 + 256 + sb * 32 + lane] = b0[sb];
        tile[48 + 512 + sb * 32 + lane] = b1[sb];
    }
    int pos = lane ? ends[lane - 1] : 0;
    u32 * tail = tile + (48 + 768);
    auto emit = [&](u32 val, int n) {
        if (!n) return;
        int idx = pos >> 5, off = pos & 31;
        atomicOr(tail + idx, val << off);
        if (off + n > 32) atomicOr(tail + idx + 1, val >> (32 - off));
        pos += n;
    };
    for (int sb = 0; sb < 8; ++sb) {
        emit(r1[sb], nr1[sb]);
        emit(r2[sb], nr2[sb]);
        emit(r3[sb], nr3[sb]);
        emit(r4[sb], nr4[sb]);
    }
}

// Fast 4-weight bit-extract to byte lanes: bit k in [0..3] -> byte k LSB
__device__ __forceinline__ u32 b4_to_bytes(u32 bits4) {
    return (bits4 & 1u) | ((bits4 & 2u) << 7) | ((bits4 & 4u) << 14) | ((bits4 & 8u) << 21);
}

// Decode TCA-TBE: mode 0 = full pdep32 (exact), mode 1 = base3-only [CEILING], mode 2 = pdep32(r1) + sparse loop(e1..e4)!
template<int mode, int warps = 4>
__global__ void decode_tca_dot(const u32 * __restrict__ packed, const activation * __restrict__ x, int groups, float * __restrict__ partial) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tile_id = blockIdx.x * warps + warp;
    const u32 * tile = packed + packed[tile_id];
    half2 meta = *reinterpret_cast<const half2 *>(&tile[lane]);
    u32 pos = reinterpret_cast<const uint16_t *>(tile + 32)[lane];
    const u32 * tail = tile + (48 + 768);
    float2 mo = __half22float2(meta);
    u32 bias = ((-__float2int_rn(mo.y + 7.5f)) & 15) * 0x01010101u;
    const int k = tile_id % groups;
    float acc = 0;
#pragma unroll
    for (int sb = 0; sb < 8; ++sb) {
        u32 sw = tile[48 + sb * 32 + lane];
        u32 w0 = tile[48 + 256 + sb * 32 + lane];
        u32 w1 = tile[48 + 512 + sb * 32 + lane];
        u32 e1 = 0, e2 = 0, e3 = 0, e4 = 0;
        if (mode == 0) {
            u32 m3 = w0 & w1;
            int n1 = __popc(m3);
            u32 r1 = read_bits_adv(tail, pos, n1);
            e1 = pdep32_sw(r1, m3);
            int n2 = __popc(e1);
            u32 r2 = read_bits_adv(tail, pos, n2);
            e2 = pdep32_sw(r2, e1);
            int n3 = __popc(e2);
            u32 r3 = read_bits_adv(tail, pos, n3);
            e3 = pdep32_sw(r3, e2);
            int n4 = __popc(e3);
            u32 r4 = read_bits_adv(tail, pos, n4);
            e4 = pdep32_sw(r4, e3);
        } else if (mode == 2) {
            u32 m3 = w0 & w1;
            int n1 = __popc(m3);
            u32 r1 = read_bits_adv(tail, pos, n1);
            e1 = pdep32_sw(r1, m3);
            int n2 = __popc(e1);
            u32 r2 = read_bits_adv(tail, pos, n2);
            // Sparse loop ONLY over set bits of e1 (avg 3.68!)
            u32 tmp = e1;
            int j2 = 0;
            while (tmp) {
                int bit = __ffs(tmp) - 1;
                tmp &= tmp - 1;
                if ((r2 >> j2) & 1u) e2 |= 1u << bit;
                j2++;
            }
            int n3 = __popc(e2);
            u32 r3 = read_bits_adv(tail, pos, n3);
            tmp = e2; int j3 = 0;
            while (tmp) {
                int bit = __ffs(tmp) - 1;
                tmp &= tmp - 1;
                if ((r3 >> j3) & 1u) e3 |= 1u << bit;
                j3++;
            }
            int n4 = __popc(e3);
            u32 r4 = read_bits_adv(tail, pos, n4);
            tmp = e3; int j4 = 0;
            while (tmp) {
                int bit = __ffs(tmp) - 1;
                tmp &= tmp - 1;
                if ((r4 >> j4) & 1u) e4 |= 1u << bit;
                j4++;
            }
        }
        int sa = 0;
        const activation & act = x[k * 8 + sb];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            u32 bs = b4_to_bytes(sw >> (4 * j));
            u32 bb = b4_to_bytes(w0 >> (4 * j)) | (b4_to_bytes(w1 >> (4 * j)) << 1);
            if (mode != 1) {
                bb += b4_to_bytes(e1 >> (4 * j)) + b4_to_bytes(e2 >> (4 * j)) + b4_to_bytes(e3 >> (4 * j)) + b4_to_bytes(e4 >> (4 * j));
            }
            u32 q = ((bb ^ (0x07070707u + bs)) + bias) & 0x0f0f0f0fu;
            sa = __dp4a(int(q), act.q[j], sa);
        }
        float2 ds = __half22float2(act.ds);
        acc += ds.x * sa + mo.y * ds.y;
    }
    partial[tile_id * 32 + lane] = acc * mo.x;
}

__global__ void unpack_tca(const u32 * __restrict__ packed, block * __restrict__ out, int groups) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tile_id = blockIdx.x * 4 + warp;
    const u32 * tile = packed + packed[tile_id];
    half2 meta = *reinterpret_cast<const half2 *>(&tile[lane]);
    u32 pos = reinterpret_cast<const uint16_t *>(tile + 32)[lane];
    const u32 * tail = tile + (48 + 768);
    int shift = __float2int_rn(__high2float(meta) + 7.5f);
    int bias = (-shift) & 15;
    const int k = tile_id % groups;
    const int group = (tile_id / groups * 32 + lane) * groups + k;
    out[group].meta = meta;
    for (int sb = 0; sb < 8; ++sb) {
        u32 sw = tile[48 + sb * 32 + lane];
        u32 w0 = tile[48 + 256 + sb * 32 + lane];
        u32 w1 = tile[48 + 512 + sb * 32 + lane];
        u32 m3 = w0 & w1;
        u32 e1 = pdep32_sw(read_bits_adv(tail, pos, __popc(m3)), m3);
        u32 e2 = pdep32_sw(read_bits_adv(tail, pos, __popc(e1)), e1);
        u32 e3 = pdep32_sw(read_bits_adv(tail, pos, __popc(e2)), e2);
        u32 e4 = pdep32_sw(read_bits_adv(tail, pos, __popc(e3)), e3);
        for (int j = 0; j < 4; ++j) {
            u32 word = 0;
            for (int i = 0; i < 8; ++i) {
                int idx = j * 8 + i;
                int s = (sw >> idx) & 1;
                int m = ((w0 >> idx) & 1) + 2 * ((w1 >> idx) & 1) + ((e1 >> idx) & 1) + ((e2 >> idx) & 1) + ((e3 >> idx) & 1) + ((e4 >> idx) & 1);
                int qr = s ? (8 + m) : (7 - m);
                int q = (qr + bias) & 15;
                word |= u32(q) << (4 * i);
            }
            out[group].codes[sb * 4 + j] = word;
        }
    }
}

// ---------- V4: Zero-LUT, Zero-SMEM 8-stream unary CLZ ----------
// Fixed signs[8][32] + 8 independent MSB-first streams of m (00,01,10,110,1110,11110,111110,111111)
// Pack all 8 streams of lane l sequentially with u16 start in tile[32..47]
__global__ void pack_clz(const block * src, u32 * dst, u32 * cursor, int groups) {
    __shared__ u32 ends[32], base;
    int lane = threadIdx.x;
    int tile_id = blockIdx.x;
    const block & b = src[(tile_id / groups * 32 + lane) * groups + tile_id % groups];
    int shift = __float2int_rn(__high2float(b.meta) + 7.5f);
    u32 sgn[8];
    int total_bits = 0;
    uint8_t ms[256];
    const int lens[8] = {2, 2, 2, 3, 4, 5, 6, 6};
    const u32 codes[8] = {0, 1, 2, 6, 14, 30, 62, 63};
    for (int sb = 0; sb < 8; ++sb) {
        u32 sw = 0;
        for (int i = 0; i < 32; ++i) {
            int nib = (b.codes[sb * 4 + i / 8] >> (4 * (i & 7))) & 15;
            int qr = (nib + shift) & 15;
            int s = qr >= 8;
            int m = s ? (qr - 8) : (7 - qr);
            sw |= u32(s) << i;
            ms[sb * 32 + i] = m;
            total_bits += lens[m];
        }
        sgn[sb] = sw;
    }
    int sum = total_bits;
    for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, sum, i); if (lane >= i) sum += add; }
    ends[lane] = sum;
    if (lane == 31) {
        base = atomicAdd(cursor, 32 + 16 + 256 + (sum + 31) / 32);
        dst[tile_id] = base;
    }
    __syncwarp();
    u32 * tile = dst + base;
    tile[lane] = *reinterpret_cast<const u32 *>(&b.meta);
    if (lane < 16) {
        int a = lane * 2 ? ends[lane * 2 - 1] : 0;
        int c = ends[lane * 2];
        tile[32 + lane] = u32(a) | (u32(c) << 16);
    }
    for (int sb = 0; sb < 8; ++sb) tile[48 + sb * 32 + lane] = sgn[sb];
    int pos = lane ? ends[lane - 1] : 0;
    u32 * stream = tile + (48 + 256);
    // Write MSB-first into bit positions pos..pos+total_bits-1 (within each u32, bit 31 = first bit)
    for (int i = 0; i < 256; ++i) {
        int m = ms[i];
        int L = lens[m];
        u32 v = codes[m];
        int idx = pos >> 5, off = pos & 31;
        // Place L-bit v at bit [31-off .. 31-off-L+1]
        if (off + L <= 32) {
            atomicOr(stream + idx, v << (32 - off - L));
        } else {
            int hi_n = 32 - off;
            atomicOr(stream + idx, v >> (L - hi_n));
            atomicOr(stream + idx + 1, v << (32 - (L - hi_n)));
        }
        pos += L;
    }
}

__device__ __forceinline__ int next_m_clz(const u32 * stream, u32 & pos) {
    int idx = pos >> 5, off = pos & 31;
    u32 w = __funnelshift_l(stream[idx + 1], stream[idx], off);
    int c = __clz(~w);
    if (c < 2) { pos += 2; return w >> 30; }
    int L = min(c + 1, 6);
    pos += L;
    return min(c + 1, 7);
}

template<int warps = 4>
__global__ void decode_clz_dot(const u32 * __restrict__ packed, const activation * __restrict__ x, int groups, float * __restrict__ partial) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tile_id = blockIdx.x * warps + warp;
    const u32 * tile = packed + packed[tile_id];
    half2 meta = *reinterpret_cast<const half2 *>(&tile[lane]);
    u32 pos = reinterpret_cast<const uint16_t *>(tile + 32)[lane];
    const u32 * stream = tile + (48 + 256);
    float2 mo = __half22float2(meta);
    u32 bias = ((-__float2int_rn(mo.y + 7.5f)) & 15) * 0x01010101u;
    const int k = tile_id % groups;
    float acc = 0;
#pragma unroll
    for (int sb = 0; sb < 8; ++sb) {
        u32 sw = tile[48 + sb * 32 + lane];
        const activation & act = x[k * 8 + sb];
        int sa = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int m0 = next_m_clz(stream, pos);
            int m1 = next_m_clz(stream, pos);
            int m2 = next_m_clz(stream, pos);
            int m3 = next_m_clz(stream, pos);
            u32 m4 = u32(m0) | (u32(m1) << 8) | (u32(m2) << 16) | (u32(m3) << 24);
            u32 bs = b4_to_bytes(sw >> (4 * j));
            u32 q = ((m4 ^ (0x07070707u + bs)) + bias) & 0x0f0f0f0fu;
            sa = __dp4a(int(q), act.q[j], sa);
        }
        float2 ds = __half22float2(act.ds);
        acc += ds.x * sa + mo.y * ds.y;
    }
    partial[tile_id * 32 + lane] = acc * mo.x;
}

__global__ void unpack_clz(const u32 * __restrict__ packed, block * __restrict__ out, int groups) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tile_id = blockIdx.x * 4 + warp;
    const u32 * tile = packed + packed[tile_id];
    half2 meta = *reinterpret_cast<const half2 *>(&tile[lane]);
    u32 pos = reinterpret_cast<const uint16_t *>(tile + 32)[lane];
    const u32 * stream = tile + (48 + 256);
    int shift = __float2int_rn(__high2float(meta) + 7.5f);
    int bias = (-shift) & 15;
    const int k = tile_id % groups;
    const int group = (tile_id / groups * 32 + lane) * groups + k;
    out[group].meta = meta;
    for (int sb = 0; sb < 8; ++sb) {
        u32 sw = tile[48 + sb * 32 + lane];
        for (int j = 0; j < 4; ++j) {
            u32 word = 0;
            for (int i = 0; i < 8; ++i) {
                int idx = j * 8 + i;
                int s = (sw >> idx) & 1;
                int m = next_m_clz(stream, pos);
                int qr = s ? (8 + m) : (7 - m);
                word |= u32((qr + bias) & 15) << (4 * i);
            }
            out[group].codes[sb * 4 + j] = word;
        }
    }
}

// ---------- V5: 32-bit parallel TCA-TBE? Also pack mpair with 4-bit-sign-plane! ----------
// Wait: check if G02-D pairs with raised SMEM carveout helps!
static void verify_and_score(const char * label, const block * host, const block * rt, const float * y_d, const std::vector<float> & ref,
                             int count, int rows, int k, size_t stored_bytes, size_t raw_bytes, double us, double reduce_us = 0, bool check_rt = true) {
    if (check_rt) {
        std::vector<block> back(count);
        CU(cudaMemcpy(back.data(), rt, raw_bytes, cudaMemcpyDeviceToHost));
        if (memcmp(host, back.data(), raw_bytes)) {
            for (size_t i = 0; i < raw_bytes; ++i) {
                if (((const uint8_t *)host)[i] != ((const uint8_t *)back.data())[i]) {
                    printf("FAIL %s byte %zu: got %02x exp %02x\n", label, i, ((const uint8_t *)back.data())[i], ((const uint8_t *)host)[i]);
                    return;
                }
            }
        }
    }
    std::vector<float> got(rows);
    CU(cudaMemcpy(got.data(), y_d, rows * 4, cudaMemcpyDeviceToHost));
    double err = 0, den = 0;
    for (int i = 0; i < rows; ++i) {
        double d = got[i] - ref[i];
        err += d * d;
        den += double(ref[i]) * ref[i];
    }
    double bpw = stored_bytes * 8.0 / (double(rows) * k);
    printf("%-28s bpw=%.5f us=%.2f (red=%.2f) phys_GBs=%.2f eq_GBs=%.2f nmse=%.3g\n",
           label, bpw, us, reduce_us, stored_bytes / us * 0.001, raw_bytes / us * 0.001, err / std::max(1e-30, den));
}

int main(int argc, char ** argv) {
    const char * gguf = argc > 1 ? argv[1] : "/home/zyxciss/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf";
    const long offset = argc > 2 ? std::stol(argv[2]) : 1474937024L;
    const int k = argc > 3 ? std::stoi(argv[3]) : 6656;
    const int rows = argc > 4 ? std::stoi(argv[4]) : 19968;
    const int kg = k / 256, count = rows * kg, tiles = count / 32;
    const size_t raw_bytes = size_t(count) * sizeof(block);

    block * host;
    CU(cudaMallocHost(&host, raw_bytes));
    FILE * f = fopen(gguf, "rb");
    if (!f || fseek(f, offset, SEEK_SET) || fread(host, 1, raw_bytes, f) != raw_bytes) { fprintf(stderr, "read failed\n"); return 1; }
    fclose(f);

    init();
    init_mpair(host, count);

    block * raw, * rt, * panel_d;
    u32 * buf, * cursor;
    float * x, * y, * partial;
    activation * q;
    CU(cudaMalloc(&raw, raw_bytes));
    CU(cudaMalloc(&rt, raw_bytes));
    CU(cudaMalloc(&panel_d, raw_bytes));
    CU(cudaMalloc(&buf, size_t(tiles) * (1 + 816 + 1024) * 4));
    CU(cudaMalloc(&cursor, 4));
    CU(cudaMalloc(&partial, size_t(count) * 4));
    CU(cudaMalloc(&x, size_t(k) * 4));
    CU(cudaMalloc(&y, size_t(rows) * 4));
    CU(cudaMalloc(&q, size_t(k / 32) * sizeof(activation)));
    CU(cudaMemcpy(raw, host, raw_bytes, cudaMemcpyHostToDevice));

    std::vector<float> input(k);
    for (int i = 0; i < k; ++i) input[i] = sinf(i * 0.007f) * (1 + (i % 73));
    CU(cudaMemcpy(x, input.data(), k * 4, cudaMemcpyHostToDevice));
    quantize<<<k / 256, 256>>>(x, q, k);

    // Reference from G02-D pairs
    size_t n_pairs = encode(raw, buf, count, cursor, k);
    std::vector<float> ref(rows);
    double red_us = bench_ms_us([&] { reduce<<<rows / 64, 64>>>(partial, kg, y); });
    double us_pairs = bench_ms_us([&] { gemv(buf, q, y, partial, rows, k, 0); });
    CU(cudaMemcpy(ref.data(), y, rows * 4, cudaMemcpyDeviceToHost));
    unpack(buf, rt, 0, count, k, 0);
    verify_and_score("V0_g02d_pairs_w4_scr", host, rt, y, ref, count, rows, k, n_pairs, raw_bytes, us_pairs, red_us);

    // Pure uncompressed panel DRAM ceiling
    unpack<true>(buf, panel_d, 0, count, k, 0);
    double us_panel = bench_ms_us([&] {
        panel_dot<<<count / 128, 128>>>(reinterpret_cast<const u32 *>(panel_d), q, partial, kg);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    verify_and_score("V5_native_fq4_panel_ceil", host, rt, y, ref, count, rows, k, raw_bytes, raw_bytes, us_panel, red_us, false);

    // V0b: check occupancy + raised SMEM carveout on pairs::decode
    int blk_def = 0, blk_100 = 0;
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blk_def, decode<true, false, 4>, 128, 0));
    CU(cudaFuncSetAttribute(decode<true, false, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blk_100, decode<true, false, 4>, 128, 0));
    printf("pairs_decode_w4 occupancy: default=%d carveout100=%d CTAs/SM\n", blk_def, blk_100);
    double us_pairs_100 = bench_ms_us([&] { gemv(buf, q, y, partial, rows, k, 0); });
    verify_and_score("V0b_pairs_w4_carveout100", host, rt, y, ref, count, rows, k, n_pairs, raw_bytes, us_pairs_100, red_us, false);

    // V1: pairs WITHOUT scratch staging (warps = 2, 4, 8)
    auto run_v1 = [&](auto tag, const char * lbl) {
        constexpr int W = decltype(tag)::value;
        int bsm = 0;
        CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bsm, decode_pairs_noscratch<W, false>, W * 32, 0));
        double us = bench_ms_us([&] {
            decode_pairs_noscratch<W, false><<<tiles / W, W * 32>>>(buf, 0, q, kg, partial);
            reduce<<<rows / 64, 64>>>(partial, kg, y);
        });
        printf("  %s occupancy=%d CTAs/SM (%d warps/SM)\n", lbl, bsm, bsm * W);
        verify_and_score(lbl, host, rt, y, ref, count, rows, k, n_pairs, raw_bytes, us, red_us, false);
    };
    run_v1(std::integral_constant<int, 2>{}, "V1_pairs_noscr_w2");
    run_v1(std::integral_constant<int, 4>{}, "V1_pairs_noscr_w4");
    run_v1(std::integral_constant<int, 8>{}, "V1_pairs_noscr_w8");

    // V2: sign (fixed 1b) + m_pair (9b, 2 KiB LUT)
    CU(cudaMemset(buf, 0, size_t(tiles) * (1 + 320 + 768) * 4));
    u32 init_c = tiles;
    CU(cudaMemcpy(cursor, &init_c, 4, cudaMemcpyHostToDevice));
    pack_mpair<<<tiles, 256>>>(raw, buf, cursor, kg);
    u32 n_mp = 0;
    CU(cudaMemcpy(&n_mp, cursor, 4, cudaMemcpyDeviceToHost));
    size_t b_mp = size_t(n_mp) * 4;
    unpack_mpair<<<tiles / 4, 128>>>(buf, rt, kg);
    int bsm2 = 0;
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bsm2, decode_mpair_dot<4, false>, 128, 0));
    double us_mp4 = bench_ms_us([&] {
        decode_mpair_dot<4, false><<<tiles / 4, 128>>>(buf, q, kg, partial);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    printf("  V2_mpair_w4_noscr occ=%d CTAs/SM\n", bsm2);
    verify_and_score("V2_mpair_w4_noscr", host, rt, y, ref, count, rows, k, b_mp, raw_bytes, us_mp4, red_us);
    double us_mp8 = bench_ms_us([&] {
        decode_mpair_dot<8, false><<<tiles / 8, 256>>>(buf, q, kg, partial);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    verify_and_score("V2_mpair_w8_noscr", host, rt, y, ref, count, rows, k, b_mp, raw_bytes, us_mp8, red_us, false);
    double us_mp4s = bench_ms_us([&] {
        decode_mpair_dot<4, true><<<tiles / 4, 128>>>(buf, q, kg, partial);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    verify_and_score("V2_mpair_w4_scr", host, rt, y, ref, count, rows, k, b_mp, raw_bytes, us_mp4s, red_us, false);

    // V3: ZipServ TCA-TBE adapted to INT4 (fixed 3.0 bpw planes + compact tail)
    CU(cudaMemset(buf, 0, size_t(tiles) * (1 + 816 + 512) * 4));
    CU(cudaMemcpy(cursor, &init_c, 4, cudaMemcpyHostToDevice));
    pack_tca_v2<<<tiles, 32>>>(raw, buf, cursor, kg);
    u32 n_tca = 0;
    CU(cudaMemcpy(&n_tca, cursor, 4, cudaMemcpyDeviceToHost));
    size_t b_tca = size_t(n_tca) * 4;
    unpack_tca<<<tiles / 4, 128>>>(buf, rt, kg);
    double us_tca0 = bench_ms_us([&] {
        decode_tca_dot<0, 4><<<tiles / 4, 128>>>(buf, q, kg, partial);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    verify_and_score("V3_tca_pdep4_w4", host, rt, y, ref, count, rows, k, b_tca, raw_bytes, us_tca0, red_us);
    double us_tca2 = bench_ms_us([&] {
        decode_tca_dot<2, 4><<<tiles / 4, 128>>>(buf, q, kg, partial);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    verify_and_score("V3_tca_pdep1_loop_w4", host, rt, y, ref, count, rows, k, b_tca, raw_bytes, us_tca2, red_us, false);
    double us_tca1 = bench_ms_us([&] {
        decode_tca_dot<1, 4><<<tiles / 4, 128>>>(buf, q, kg, partial);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    verify_and_score("V3_tca_BASE3_CEIL_w4", host, rt, y, ref, count, rows, k, size_t(tiles) * 800 * 4, raw_bytes, us_tca1, red_us, false);

    // V4: Zero-LUT, Zero-SMEM unary CLZ
    CU(cudaMemset(buf, 0, size_t(tiles) * (1 + 304 + 512) * 4));
    CU(cudaMemcpy(cursor, &init_c, 4, cudaMemcpyHostToDevice));
    pack_clz<<<tiles, 32>>>(raw, buf, cursor, kg);
    u32 n_clz = 0;
    CU(cudaMemcpy(&n_clz, cursor, 4, cudaMemcpyDeviceToHost));
    size_t b_clz = size_t(n_clz) * 4;
    unpack_clz<<<tiles / 4, 128>>>(buf, rt, kg);
    double us_clz4 = bench_ms_us([&] {
        decode_clz_dot<4><<<tiles / 4, 128>>>(buf, q, kg, partial);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    verify_and_score("V4_clz_unary_w4", host, rt, y, ref, count, rows, k, b_clz, raw_bytes, us_clz4, red_us);
    double us_clz8 = bench_ms_us([&] {
        decode_clz_dot<8><<<tiles / 8, 256>>>(buf, q, kg, partial);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    verify_and_score("V4_clz_unary_w8", host, rt, y, ref, count, rows, k, b_clz, raw_bytes, us_clz8, red_us, false);

    return 0;
}
