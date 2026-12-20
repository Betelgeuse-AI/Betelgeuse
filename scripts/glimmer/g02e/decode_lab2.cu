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

template<class F> static double bench_us(F fn, int warmup = 10, int reps = 41) {
    cudaEvent_t a, b;
    CU(cudaEventCreate(&a));
    CU(cudaEventCreate(&b));
    for (int i = 0; i < warmup; ++i) fn();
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

// ---------- Length-limited canonical prefix builder (generic over N symbols) ----------
static double build_canonical(const std::vector<uint64_t> & hist, int max_bits, int min_len,
                              std::vector<u32> & enc_out, std::vector<int> & sym_len, std::vector<int> & sym_code) {
    int nsym = int(hist.size());
    int slots_n = 1 << max_bits;
    std::vector<int> order(nsym);
    for (int i = 0; i < nsym; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return hist[a] > hist[b]; });
    double total = 0;
    for (auto v : hist) total += double(v);
    std::vector<int> len(nsym);
    int kraft = 0;
    for (int r = 0; r < nsym; ++r) {
        double p = hist[order[r]] / total;
        int L = (int)std::round(-std::log2(p));
        L = std::max(min_len, std::min(max_bits, L));
        len[r] = L;
        kraft += 1 << (max_bits - L);
    }
    while (kraft > slots_n) {
        int best = -1; double best_cost = 1e30;
        for (int r = 0; r < nsym; ++r) {
            if (len[r] < max_bits) {
                double p = hist[order[r]] / total;
                if (p < best_cost) { best_cost = p; best = r; }
            }
        }
        kraft -= 1 << (max_bits - len[best] - 1);
        len[best]++;
    }
    while (kraft < slots_n) {
        int best = -1; double best_gain = -1;
        for (int r = 0; r < nsym; ++r) {
            int add = 1 << (max_bits - len[r]);
            if (len[r] > min_len && kraft + add <= slots_n) {
                double p = hist[order[r]] / total;
                if (p > best_gain) { best_gain = p; best = r; }
            }
        }
        if (best < 0) break;
        kraft += 1 << (max_bits - len[best]);
        len[best]--;
    }
    std::vector<int> counts(max_bits + 1, 0);
    for (int r = 0; r < nsym; ++r) counts[len[r]]++;
    enc_out.assign(nsym, 0);
    sym_len.assign(nsym, 0);
    sym_code.assign(nsym, 0);
    int rank = 0, prefix = 0;
    double avg = 0;
    for (int L = 1; L <= max_bits; ++L) {
        prefix *= 2;
        for (int j = 0; j < counts[L]; ++j, ++prefix) {
            int sym = order[rank++];
            avg += L * (hist[sym] / total);
            int code = 0;
            for (int i = 0; i < L; ++i) code = code * 2 + ((prefix >> i) & 1);
            enc_out[sym] = (code << 8) | L;
            sym_len[sym] = L;
            sym_code[sym] = code;
        }
    }
    if (rank != nsym || prefix != slots_n) { fprintf(stderr, "bad tree %d %d\n", rank, prefix); exit(1); }
    return avg;
}

// ---------- A: Optimized m_pair (1b fixed pre-interleaved sign + 2-mag canonical <=9b, compact header, cp.async!) ----------
// Per tile (32 rows x 256 cols):
//   meta[32]: compact 12+12+8(size0_half-100) OR full raw[32]+size0[8w] -> header 40 (compact) or 48 (full) words!
//   Wait: size1 = tot_bits - size0. Both fit u8 if halved - 100 (100..355 * 2 = 200..710 bits; 128 mags * 2.43 = 311 bits!)
//   signs[8][32] (256 words, FLUTE pre-interleaved: bit j+0 -> w[4*j+0], bit j+8 -> w[4*j+1], bit j+16 -> w[4*j+2], bit j+24 -> w[4*j+3]!)
//   payload[] (4 streams per lane: 2 opposite-growing halves!)
constexpr int mp_bits = 9;
constexpr int mp_slots = 1 << mp_bits;
__device__ u32 mp_enc[64];
__device__ u32 mp_dec[mp_slots]; // [31:24]=m1, [23:16]=m0, [15:0]=len (for packed cursor accumulation!)

static void init_mp(const block * host, int count) {
    std::vector<uint64_t> hist(64, 1);
    int step = std::max(1, count / 32768);
    for (int i = 0; i < count; i += step) {
        int shift = (int)std::rint(__half2float(host[i].meta.y) + 7.5f);
        const uint8_t * c = reinterpret_cast<const uint8_t *>(host[i].codes);
        for (int j = 0; j < 128; ++j) {
            int q0 = ((c[j] & 15) + shift) & 15;
            int q1 = ((c[j] >> 4) + shift) & 15;
            int m0 = q0 >= 8 ? q0 - 8 : 7 - q0;
            int m1 = q1 >= 8 ? q1 - 8 : 7 - q1;
            hist[(m0 << 3) | m1]++;
        }
    }
    std::vector<u32> enc_h; std::vector<int> sl, sc;
    double avg = build_canonical(hist, mp_bits, 4, enc_h, sl, sc);
    std::vector<u32> dec_h(mp_slots);
    for (int sym = 0; sym < 64; ++sym) {
        int L = sl[sym], code = sc[sym];
        int m0 = sym >> 3, m1 = sym & 7;
        for (int i = code; i < mp_slots; i += (1 << L)) {
            dec_h[i] = u32(L) | (u32(m0) << 16) | (u32(m1) << 24);
        }
    }
    CU(cudaMemcpyToSymbol(mp_enc, enc_h.data(), sizeof(mp_enc)));
    CU(cudaMemcpyToSymbol(mp_dec, dec_h.data(), sizeof(mp_dec)));
    printf("mp_pair(9b) avg_bits/pair=%.4f payload_bpw=%.4f (with_sign=%.4f)\n", avg, avg / 2.0, 1.0 + avg / 2.0);
}

// Note: use 1 byte per half stream length using bias 100*2=200 (fits 200..710 bits!). Check overflow and fallback if needed.
__global__ void pack_mp_opt(const block * src, u32 * dst, u32 * cursor, int groups) {
    __shared__ u32 table[64], ends[32], split_s[32], base, compact;
    int t = threadIdx.x, lane = t & 31, g = t / 8, part = t % 8;
    if (t < 64) table[t] = mp_enc[t];
    __syncthreads();
    const block & b = src[(blockIdx.x / groups * 32 + g) * groups + blockIdx.x % groups];
    int shift = __float2int_rn(__high2float(b.meta) + 7.5f);
    u32 code[16];
    int n = 0;
    u32 sgn_inter = 0;
    // part = 0..7 is subblock index (32 weights = 8 dp4a words of 4 weights)
    // FLUTE interleave: weight (4*j + c) goes to bit (8*c + j)!
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int q = reinterpret_cast<const uint8_t *>(b.codes)[16 * part + i];
        int q0 = ((q & 15) + shift) & 15;
        int q1 = ((q >> 4) + shift) & 15;
        int s0 = q0 >= 8; int m0 = s0 ? q0 - 8 : 7 - q0;
        int s1 = q1 >= 8; int m1 = s1 ? q1 - 8 : 7 - q1;
        int w0 = 2 * i, w1 = 2 * i + 1;
        sgn_inter |= u32(s0) << ((w0 & 3) * 8 + (w0 >> 2));
        sgn_inter |= u32(s1) << ((w1 & 3) * 8 + (w1 >> 2));
        code[i] = table[(m0 << 3) | m1];
        n += code[i] & 255;
    }
    int end = n;
    for (int i = 1; i < 8; i *= 2) { int add = __shfl_up_sync(~0u, end, i, 8); if (part >= i) end += add; }
    int left = __shfl_sync(~0u, end, 3, 8);
    if (part == 7) {
        split_s[g] = (left + 1) & ~1;
        ends[g] = split_s[g] + ((end - left + 1) & ~1);
    }
    __syncthreads();
    if (t < 32) {
        u32 meta = *reinterpret_cast<const u32 *>(&src[(blockIdx.x / groups * 32 + t) * groups + blockIdx.x % groups].meta);
        u32 d = (meta & 65535) - 4608, o = (meta >> 16) - 48128;
        int sum = ends[lane];
        int s0_enc = int(split_s[t]) / 2 - 100;
        int s1_enc = (sum - int(split_s[t])) / 2 - 100;
        bool small = __all_sync(~0u, d < 4096 && o < 4096 && s0_enc >= 0 && s0_enc < 256 && s1_enc >= 0 && s1_enc < 256);
        for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, sum, i); if (lane >= i) sum += add; }
        ends[t] = sum;
        if (t == 31) {
            compact = small;
            base = atomicAdd(cursor, (small ? 40 : 48) + 256 + (sum + 31) / 32);
            dst[blockIdx.x] = base | (u32(small) << 31);
        }
        __syncwarp();
        u32 * tile = dst + base;
        if (small) {
            tile[t] = d | (o << 12) | (u32(s0_enc) << 24);
            reinterpret_cast<uint8_t *>(tile + 32)[t] = uint8_t(s1_enc);
        } else {
            tile[t] = meta;
            // Fallback raw u16 lengths in words 32..47 (64 bytes = 16 words)
            reinterpret_cast<uint16_t *>(tile + 32)[t] = uint16_t(split_s[t]);
            reinterpret_cast<uint16_t *>(tile + 40)[t] = uint16_t(t ? (ends[t] - ends[t - 1]) : ends[0]);
        }
    }
    __syncthreads();
    u32 * tile = dst + base;
    int hdr = compact ? 40 : 48;
    tile[hdr + part * 32 + g] = sgn_inter;
    int start = g ? ends[g - 1] : 0;
    const bool rev = part & 2;
    int mid = __shfl_sync(~0u, end, 1, 4);
    int limit = part < 4 ? start + split_s[g] : int(ends[g]);
    if (part >= 4) start += split_s[g] - left;
    int pos = rev ? limit - (end - n - mid) : start + end - n;
    u32 * stream = tile + hdr + 256;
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
__device__ __forceinline__ void next8m_opt(const u32 * data, const u32 * lut, u32 & p, u32 & a, u32 & b) {
    int index = ((reverse ? ~p : p) & 65535) >> 5;
    const int step = reverse ? -1 : 1;
    u32 lo = data[index], hi = data[index + step], top = data[index + 2 * step];
    u32 first = reverse ? __brev(__funnelshift_l(hi, lo, p)) : __funnelshift_r(lo, hi, p);
    u32 second = reverse ? __brev(__funnelshift_l(top, hi, p)) : __funnelshift_r(hi, top, p);
    u32 e0 = lut[first & (mp_slots - 1)];
    u32 e1 = lut[__funnelshift_r(first, first, e0) & (mp_slots - 1)];
    u32 word = __funnelshift_r(first, second, e0 + e1 - 2);
    u32 e2 = lut[(word >> 2) & (mp_slots - 1)];
    u32 e3 = lut[(__funnelshift_r(word, word, e2) >> 2) & (mp_slots - 1)];
    p += e0 + e1 + e2 + e3;
    a = __byte_perm(e0, e1, 0x7632);
    b = __byte_perm(e2, e3, 0x7632);
}

template<int warps = 4, bool use_cp_async = true, bool dot = true>
__global__ void decode_mp_opt(const u32 * __restrict__ packed, const activation * __restrict__ x, int groups, float * __restrict__ partial, block * __restrict__ out) {
    __shared__ u32 lut[mp_slots];
    __shared__ __align__(16) u32 scratch[warps][768];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tile_id = blockIdx.x * warps + warp;
    const u32 entry = packed[tile_id];
    const bool compact = entry >> 31;
    const u32 * tile = packed + (entry & 0x7fffffff);
    u32 raw = tile[lane];
    int split, size;
    if (compact) {
        int s0_e = raw >> 24;
        int s1_e = reinterpret_cast<const uint8_t *>(tile + 32)[lane];
        raw = ((raw & 4095) + 4608) | ((((raw >> 12) & 4095) + 48128) << 16);
        split = (s0_e + 100) * 2;
        size = split + (s1_e + 100) * 2;
    } else {
        split = reinterpret_cast<const uint16_t *>(tile + 32)[lane];
        size = reinterpret_cast<const uint16_t *>(tile + 40)[lane];
    }
    half2 meta = __halves2half2(__ushort_as_half(raw & 65535), __ushort_as_half(raw >> 16));
    int end = size;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, end, i); if (lane >= i) end += add; }
    int start = end - size;
    int words = (__shfl_sync(~0u, end, 31) + 31) >> 5;
    const u32 * sgn_ptr = tile + (compact ? 40 : 48);
    const u32 * payload = sgn_ptr + 256;
    int skip = (uintptr_t(payload) / 4) & 3;
    bool local = words + skip <= 768;
    const u32 * data = local ? scratch[warp] + skip : payload;
    if (local) {
        if (use_cp_async) {
            for (int j = lane * 4; j < words + skip; j += 128) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                    "r"(unsigned(__cvta_generic_to_shared(&scratch[warp][j]))),
                    "l"(payload - skip + j),
                    "r"(min(16, (words + skip - j) * 4)) : "memory");
            }
        } else {
            for (int j = lane; j < words; j += 32) scratch[warp][skip + j] = payload[j];
        }
    }
    for (int j = threadIdx.x; j < mp_slots; j += warps * 32) lut[j] = mp_dec[j];
    if (use_cp_async) asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    u32 p = start, r = -start - split, p2 = start + split, r2 = -end;
    float2 mo = __half22float2(meta);
    u32 bias = ((-__float2int_rn(mo.y + 7.5f)) & 15) * 0x01010101u;
    float acc = 0;
    const int k = tile_id % groups;
    const int group = (tile_id / groups * 32 + lane) * groups + k;
    if (!dot) out[group].meta = meta;
#pragma unroll 4
    for (int i = 0; i < 2; ++i) {
        int sa[4] = {};
        u32 sw[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) sw[h] = sgn_ptr[(i + 2 * h) * 32 + lane];
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            u32 a[4], b[4];
            next8m_opt<false>(data, lut, p, a[0], b[0]);
            next8m_opt<true >(data, lut, r, a[1], b[1]);
            next8m_opt<false>(data, lut, p2, a[2], b[2]);
            next8m_opt<true >(data, lut, r2, a[3], b[3]);
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                u32 qa = ((a[h] ^ (0x07070707u + ((sw[h] >> j) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
                u32 qb = ((b[h] ^ (0x07070707u + ((sw[h] >> (j + 1)) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
                if (dot) {
                    sa[h] = __dp4a(int(qa), x[k * 8 + i + 2 * h].q[j], sa[h]);
                    sa[h] = __dp4a(int(qb), x[k * 8 + i + 2 * h].q[j + 1], sa[h]);
                } else {
                    int o = (i + 2 * h) * 4 + j / 2;
                    out[group].codes[o] = __byte_perm(qa, qb, 0x6420) | (__byte_perm(qa, qb, 0x7531) << 4);
                }
            }
        }
        if (dot) {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float2 act = __half22float2(x[k * 8 + i + 2 * h].ds);
                acc += act.x * sa[h] + mo.y * act.y;
            }
        }
    }
    if (dot) partial[tile_id * 32 + lane] = acc * mo.x;
}

// ---------- B: m_triple (1b fixed pre-interleaved sign + 3-mag canonical <=10b or 11b!) ----------
// 512 symbols (m0,m1,m2) in 0..7!
// 4 streams per lane x 64 weights = 256 weights.
// Each 64-weight stream = 21 triples (63 weights) + 1 single weight (stored in 3 bits -> 4*3 = 12 bits per lane in header!)
// WAIT: 21 triples = 63 weights: encode 4 triples at a time = 12 weights = 3 full dp4a words!
// 5 iterations * 12 = 60 weights (15 dp4a words) + 1 triple + 1 header mag = 4 weights (1 dp4a word)!
// TOTAL: ONLY 84 LDS per 256 weights (vs 128 in G02-D pairs -> 34% FEWER LDS!!)!
template<int TBITS> struct mt_tables {
    static constexpr int slots_n = 1 << TBITS;
};
constexpr int mt_bits = 11;
constexpr int mt_slots = 1 << mt_bits;
__device__ u32 mt_enc[512];
__device__ uint16_t mt_dec16[mt_slots]; // [15:12]=len, [8:6]=m2, [5:3]=m1, [2:0]=m0
// Wait: [15:12]=len (max 11 fits 4 bits!), [11:9]=m2, [8:6]=m1, [5:3]=m0 -> no, [15:12]=m2? Wait: use u32 too!
__device__ u32 mt_dec32[mt_slots]; // [31:24]=m2, [23:16]=m1, [15:8]=m0? Wait: [3:0]=len, [15:8]=m0, [23:16]=m1, [31:24]=m2!

static void init_mt(const block * host, int count) {
    std::vector<uint64_t> hist(512, 1);
    int step = std::max(1, count / 65536);
    for (int i = 0; i < count; i += step) {
        int shift = (int)std::rint(__half2float(host[i].meta.y) + 7.5f);
        const uint8_t * c = reinterpret_cast<const uint8_t *>(host[i].codes);
        uint8_t m[256];
        for (int j = 0; j < 128; ++j) {
            int q0 = ((c[j] & 15) + shift) & 15;
            int q1 = ((c[j] >> 4) + shift) & 15;
            m[2 * j] = q0 >= 8 ? q0 - 8 : 7 - q0;
            m[2 * j + 1] = q1 >= 8 ? q1 - 8 : 7 - q1;
        }
        for (int s = 0; s < 4; ++s) {
            for (int t = 0; t < 21; ++t) {
                int p = s * 64 + t * 3;
                hist[(m[p] << 6) | (m[p + 1] << 3) | m[p + 2]]++;
            }
        }
    }
    std::vector<u32> enc_h; std::vector<int> sl, sc;
    double avg = build_canonical(hist, mt_bits, 6, enc_h, sl, sc);
    std::vector<uint16_t> d16(mt_slots);
    std::vector<u32> d32(mt_slots);
    for (int sym = 0; sym < 512; ++sym) {
        int L = sl[sym], code = sc[sym];
        int m0 = (sym >> 6) & 7, m1 = (sym >> 3) & 7, m2 = sym & 7;
        for (int i = code; i < mt_slots; i += (1 << L)) {
            d16[i] = uint16_t(L | (m0 << 4) | (m1 << 7) | (m2 << 10));
            d32[i] = u32(L) | (u32(m0) << 8) | (u32(m1) << 16) | (u32(m2) << 24);
        }
    }
    CU(cudaMemcpyToSymbol(mt_enc, enc_h.data(), sizeof(mt_enc)));
    CU(cudaMemcpyToSymbol(mt_dec16, d16.data(), sizeof(mt_dec16)));
    CU(cudaMemcpyToSymbol(mt_dec32, d32.data(), sizeof(mt_dec32)));
    printf("mt_triple(%db) avg_bits/triple=%.4f payload_bpw=%.4f (with_sign=%.4f)\n", mt_bits, avg, avg / 3.0, 1.0 + avg / 3.0);
}

// Header per tile (32 rows x 256 cols):
//   meta[32] (32 words) - compact d(12b) | o(12b) | tail0(3b) | tail1(3b) | tail2_lo(2b)
//   wait: keep it clean first!
//   meta[32] (32 words: compact d(12b)|o(12b)|pad) OR full meta[32] + tails[32] (12b per lane packed in 16 words) + lens[32] (16+16=32 words, or 8+8=16 words compact!)
//   total header = 32 + 16 + 16 = 64 words (or compact: 40 + 16 = 56 words -> 0.219 bpw? No: tail 12b + lens 16b = 28b/lane -> 1 word/lane! Total = 32 (meta) + 32 (lens+tails) + 256 (signs) = 320 words -> meta+hdr = 0.25 bpw; compact meta = 24b/lane + 16b lens + 12b tails = 52b/lane = 52 words -> 0.20 bpw; 3.41+0.15 = 3.56 bpw!)
// Let's pack compact:
//   tile[0..31]: d(12) | o(12) | s0_enc(8)  (s0_enc = split/2 - 100)
//   tile[32..39]: s1_enc (u8 per lane, 32 bytes = 8 words)
//   tile[40..55]: tails (u16 per lane, 12 bits: m_s0 | m_s1<<3 | m_s2<<6 | m_s3<<9 -> 16 words)
//   Actually if compact == 0: meta[32], split/tot[32] (u16+u16), tails[16], signs[256]
__global__ void pack_mt(const block * src, u32 * dst, u32 * cursor, int groups) {
    __shared__ u32 ends[32], split_s[32], base, compact;
    int lane = threadIdx.x; // 32 threads per tile!
    int tile_id = blockIdx.x;
    const block & b = src[(tile_id / groups * 32 + lane) * groups + tile_id % groups];
    int shift = __float2int_rn(__high2float(b.meta) + 7.5f);
    u32 sgn[8];
    uint8_t m[256];
    for (int sb = 0; sb < 8; ++sb) {
        u32 si = 0;
        for (int i = 0; i < 32; ++i) {
            int nib = (b.codes[sb * 4 + i / 8] >> (4 * (i & 7))) & 15;
            int qr = (nib + shift) & 15;
            int s = qr >= 8;
            m[sb * 32 + i] = s ? (qr - 8) : (7 - qr);
            si |= u32(s) << ((i & 3) * 8 + (i >> 2));
        }
        sgn[sb] = si;
    }
    u32 codes[4][21];
    int slen[4] = {};
    u32 tail12 = 0;
    for (int s = 0; s < 4; ++s) {
        for (int t = 0; t < 21; ++t) {
            int p = s * 64 + t * 3;
            u32 c = mt_enc[(m[p] << 6) | (m[p + 1] << 3) | m[p + 2]];
            codes[s][t] = c;
            slen[s] += c & 255;
        }
        tail12 |= u32(m[s * 64 + 63]) << (s * 3);
    }
    int left = slen[0] + slen[1];
    int right = slen[2] + slen[3];
    int sp = (left + 1) & ~1;
    int tot = sp + ((right + 1) & ~1);
    split_s[lane] = sp;
    int sum = tot;
    for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, sum, i); if (lane >= i) sum += add; }
    ends[lane] = sum;
    u32 meta = *reinterpret_cast<const u32 *>(&b.meta);
    u32 d = (meta & 65535) - 4608, o = (meta >> 16) - 48128;
    int s0_enc = sp / 2 - 100, s1_enc = (tot - sp) / 2 - 100;
    bool small = __all_sync(~0u, d < 4096 && o < 4096 && s0_enc >= 0 && s0_enc < 256 && s1_enc >= 0 && s1_enc < 256);
    if (lane == 31) {
        compact = small;
        base = atomicAdd(cursor, (small ? 56 : 80) + 256 + (sum + 31) / 32);
        dst[tile_id] = base | (u32(small) << 31);
    }
    __syncwarp();
    u32 * tile = dst + base;
    int hdr = small ? 56 : 80;
    if (small) {
        tile[lane] = d | (o << 12) | (u32(s0_enc) << 24);
        reinterpret_cast<uint8_t *>(tile + 32)[lane] = uint8_t(s1_enc);
        reinterpret_cast<uint16_t *>(tile + 40)[lane] = uint16_t(tail12);
    } else {
        tile[lane] = meta;
        reinterpret_cast<uint16_t *>(tile + 32)[lane] = uint16_t(sp);
        reinterpret_cast<uint16_t *>(tile + 48)[lane] = uint16_t(tot);
        reinterpret_cast<uint16_t *>(tile + 64)[lane] = uint16_t(tail12);
    }
    for (int sb = 0; sb < 8; ++sb) tile[hdr + sb * 32 + lane] = sgn[sb];
    int base_bit = lane ? ends[lane - 1] : 0;
    u32 * stream = tile + hdr + 256;
    auto emit_stream = [&](int s, int start_pos, bool rev) {
        int pos = start_pos;
        u32 word = 0;
        for (int t = 0; t < 21; ++t) {
            int L = codes[s][t] & 255;
            u32 v = codes[s][t] >> 8;
            int offset = (rev ? -pos : pos) & 31;
            int index = (rev ? pos - 1 : pos) >> 5;
            word |= v << offset;
            if (offset + L >= 32 || t == 20) {
                atomicOr(stream + index, rev ? __brev(word) : word);
                word = offset ? v >> (32 - offset) : 0;
                if (t == 20 && offset + L > 32) {
                    atomicOr(stream + index + (rev ? -1 : 1), rev ? __brev(word) : word);
                }
            }
            pos += rev ? -L : L;
        }
    };
    emit_stream(0, base_bit, false);
    emit_stream(1, base_bit + sp, true);
    emit_stream(2, base_bit + sp, false);
    emit_stream(3, base_bit + tot, true);
}

// Decode 4 triples = 12 magnitudes packed into 3 dp4a words (w0, w1, w2)!
// Using u32 lut: e = len | (m0<<8) | (m1<<16) | (m2<<24).
template<bool reverse, bool use16>
__device__ __forceinline__ void next12m(const u32 * data, const void * lut, u32 & p, u32 & w0, u32 & w1, u32 & w2) {
    int index = ((reverse ? ~p : p) & 65535) >> 5;
    const int step = reverse ? -1 : 1;
    u32 lo = data[index], hi = data[index + step], top = data[index + 2 * step];
    u32 first = reverse ? __brev(__funnelshift_l(hi, lo, p)) : __funnelshift_r(lo, hi, p);
    u32 second = reverse ? __brev(__funnelshift_l(top, hi, p)) : __funnelshift_r(hi, top, p);
    auto lk = [&](u32 bits) -> u32 {
        if constexpr (use16) {
            u32 v = reinterpret_cast<const uint16_t *>(lut)[bits & (mt_slots - 1)];
            // v: [3:0]=len, [6:4]=m0, [9:7]=m1, [12:10]=m2
            return (v & 15u) | (((v >> 4) & 7u) << 8) | (((v >> 7) & 7u) << 16) | (((v >> 10) & 7u) << 24);
        } else {
            return reinterpret_cast<const u32 *>(lut)[bits & (mt_slots - 1)];
        }
    };
    u32 e0 = lk(first);
    u32 e1 = lk(__funnelshift_r(first, second, e0));
    u32 sh2 = (e0 + e1) & 63u;
    u32 mid = __funnelshift_r(first, second, sh2);
    u32 e2 = lk(mid);
    u32 word2 = __funnelshift_r(second, top, sh2);
    u32 e3_safe = lk(__funnelshift_r(mid, word2, e2));
    p += (sh2 + e2 + e3_safe) & 63u;
    // Assemble 12 bytes: e0=[m0,m1,m2], e1=[m3,m4,m5], e2=[m6,m7,m8], e3=[m9,m10,m11]
    // w0 = [m0, m1, m2, m3]
    // w1 = [m4, m5, m6, m7]
    // w2 = [m8, m9, m10, m11]
    // Note byte indices: e0 bytes {1,2,3}, e1 bytes {1,2,3}, e2 bytes {1,2,3}, e3 bytes {1,2,3}
    w0 = __byte_perm(e0, e1, 0x5321); // b0=e0.1, b1=e0.2, b2=e0.3, b3=e1.1
    w1 = __byte_perm(e1, e2, 0x6532); // b0=e1.2, b1=e1.3, b2=e2.1, b3=e2.2
    w2 = __byte_perm(e2, e3_safe, 0x7653); // b0=e2.3, b1=e3.1, b2=e3.2, b3=e3.3
}

template<bool reverse, bool use16>
__device__ __forceinline__ void next3m(const u32 * data, const void * lut, u32 & p, u32 & m0, u32 & m1, u32 & m2) {
    int index = ((reverse ? ~p : p) & 65535) >> 5;
    const int step = reverse ? -1 : 1;
    u32 lo = data[index], hi = data[index + step];
    u32 first = reverse ? __brev(__funnelshift_l(hi, lo, p)) : __funnelshift_r(lo, hi, p);
    u32 e;
    if constexpr (use16) {
        u32 v = reinterpret_cast<const uint16_t *>(lut)[first & (mt_slots - 1)];
        e = (v & 15u) | (((v >> 4) & 7u) << 8) | (((v >> 7) & 7u) << 16) | (((v >> 10) & 7u) << 24);
    } else {
        e = reinterpret_cast<const u32 *>(lut)[first & (mt_slots - 1)];
    }
    p += e & 15u;
    m0 = (e >> 8) & 7u; m1 = (e >> 16) & 7u; m2 = (e >> 24) & 7u;
}

template<int warps = 4, bool use16 = true, bool dot = true>
__global__ void decode_mt(const u32 * __restrict__ packed, const activation * __restrict__ x, int groups, float * __restrict__ partial, block * __restrict__ out) {
    __shared__ uint16_t lut16[use16 ? mt_slots : 1];
    __shared__ u32 lut32[use16 ? 1 : mt_slots];
    __shared__ __align__(16) u32 scratch[warps][768];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tile_id = blockIdx.x * warps + warp;
    const u32 entry = packed[tile_id];
    const bool compact = entry >> 31;
    const u32 * tile = packed + (entry & 0x7fffffff);
    u32 raw = tile[lane];
    int split, size;
    u32 tail12;
    if (compact) {
        int s0_e = raw >> 24;
        int s1_e = reinterpret_cast<const uint8_t *>(tile + 32)[lane];
        tail12 = reinterpret_cast<const uint16_t *>(tile + 40)[lane];
        raw = ((raw & 4095) + 4608) | ((((raw >> 12) & 4095) + 48128) << 16);
        split = (s0_e + 100) * 2;
        size = split + (s1_e + 100) * 2;
    } else {
        split = reinterpret_cast<const uint16_t *>(tile + 32)[lane];
        size = reinterpret_cast<const uint16_t *>(tile + 48)[lane];
        tail12 = reinterpret_cast<const uint16_t *>(tile + 64)[lane];
    }
    half2 meta = __halves2half2(__ushort_as_half(raw & 65535), __ushort_as_half(raw >> 16));
    int end = size;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, end, i); if (lane >= i) end += add; }
    int start = end - size;
    int words = (__shfl_sync(~0u, end, 31) + 31) >> 5;
    const u32 * sgn_ptr = tile + (compact ? 56 : 80);
    const u32 * payload = sgn_ptr + 256;
    int skip = (uintptr_t(payload) / 4) & 3;
    bool local = words + skip <= 768;
    const u32 * data = local ? scratch[warp] + skip : payload;
    if (local) {
        for (int j = lane * 4; j < words + skip; j += 128) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                "r"(unsigned(__cvta_generic_to_shared(&scratch[warp][j]))),
                "l"(payload - skip + j),
                "r"(min(16, (words + skip - j) * 4)) : "memory");
        }
    }
    if constexpr (use16) {
        for (int j = threadIdx.x; j < mt_slots; j += warps * 32) lut16[j] = mt_dec16[j];
    } else {
        for (int j = threadIdx.x; j < mt_slots; j += warps * 32) lut32[j] = mt_dec32[j];
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    const void * lut = use16 ? (const void *)lut16 : (const void *)lut32;
    u32 ps[4] = { u32(start), u32(-start - split), u32(start + split), u32(-end) };
    float2 mo = __half22float2(meta);
    u32 bias = ((-__float2int_rn(mo.y + 7.5f)) & 15) * 0x01010101u;
    const int k = tile_id % groups;
    const int group = (tile_id / groups * 32 + lane) * groups + k;
    if (!dot) out[group].meta = meta;
    float acc = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        // Stream s owns subblocks (2*s) and (2*s + 1) -> 64 weights = 16 dp4a words!
        int sb0 = 2 * s, sb1 = 2 * s + 1;
        u32 sw0 = sgn_ptr[sb0 * 32 + lane];
        u32 sw1 = sgn_ptr[sb1 * 32 + lane];
        int sa0 = 0, sa1 = 0;
        u32 w[16];
#pragma unroll
        for (int g4 = 0; g4 < 5; ++g4) {
            if (s & 1) next12m<true, use16>(data, lut, ps[s], w[3 * g4], w[3 * g4 + 1], w[3 * g4 + 2]);
            else       next12m<false, use16>(data, lut, ps[s], w[3 * g4], w[3 * g4 + 1], w[3 * g4 + 2]);
        }
        u32 m0, m1, m2;
        if (s & 1) next3m<true, use16>(data, lut, ps[s], m0, m1, m2);
        else       next3m<false, use16>(data, lut, ps[s], m0, m1, m2);
        u32 m3 = (tail12 >> (s * 3)) & 7u;
        w[15] = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
        if constexpr (dot) {
            const activation & a0 = x[k * 8 + sb0];
            const activation & a1 = x[k * 8 + sb1];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                u32 q0 = ((w[j] ^ (0x07070707u + ((sw0 >> j) & 0x01010101u))) + bias) & 0x0f0f0f0fu; if (!dot && tile_id == 0 && lane == 0 && s == 0 && j == 0) printf("DBG w0=%08x sw0=%08x q0=%08x\n", w[0], sw0, q0);
                sa0 = __dp4a(int(q0), a0.q[j], sa0);
                u32 q1 = ((w[8 + j] ^ (0x07070707u + ((sw1 >> j) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
                sa1 = __dp4a(int(q1), a1.q[j], sa1);
            }
            float2 d0 = __half22float2(a0.ds), d1 = __half22float2(a1.ds);
            acc += d0.x * sa0 + mo.y * d0.y;
            acc += d1.x * sa1 + mo.y * d1.y;
        } else {
            for (int j = 0; j < 8; j += 2) {
                u32 qa0 = ((w[j] ^ (0x07070707u + ((sw0 >> j) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
                u32 qb0 = ((w[j + 1] ^ (0x07070707u + ((sw0 >> (j + 1)) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
                out[group].codes[sb0 * 4 + j / 2] = __byte_perm(qa0, qb0, 0x6420) | (__byte_perm(qa0, qb0, 0x7531) << 4);
                u32 qa1 = ((w[8 + j] ^ (0x07070707u + ((sw1 >> j) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
                u32 qb1 = ((w[8 + j + 1] ^ (0x07070707u + ((sw1 >> (j + 1)) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
                out[group].codes[sb1 * 4 + j / 2] = __byte_perm(qa1, qb1, 0x6420) | (__byte_perm(qa1, qb1, 0x7531) << 4);
            }
        }
    }
    if constexpr (dot) partial[tile_id * 32 + lane] = acc * mo.x;
}

// ---------- C: INTERLEAVED m_triple across 4 streams (ILP=4!) so 4 LDS chains overlap simultaneously! ----------
template<int warps = 4, bool use16 = false>
__global__ void decode_mt_ilp(const u32 * __restrict__ packed, const activation * __restrict__ x, int groups, float * __restrict__ partial) {
    __shared__ uint16_t lut16[use16 ? mt_slots : 1];
    __shared__ u32 lut32[use16 ? 1 : mt_slots];
    __shared__ __align__(16) u32 scratch[warps][768];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tile_id = blockIdx.x * warps + warp;
    const u32 entry = packed[tile_id];
    const bool compact = entry >> 31;
    const u32 * tile = packed + (entry & 0x7fffffff);
    u32 raw = tile[lane];
    int split, size;
    u32 tail12;
    if (compact) {
        int s0_e = raw >> 24;
        int s1_e = reinterpret_cast<const uint8_t *>(tile + 32)[lane];
        tail12 = reinterpret_cast<const uint16_t *>(tile + 40)[lane];
        raw = ((raw & 4095) + 4608) | ((((raw >> 12) & 4095) + 48128) << 16);
        split = (s0_e + 100) * 2;
        size = split + (s1_e + 100) * 2;
    } else {
        split = reinterpret_cast<const uint16_t *>(tile + 32)[lane];
        size = reinterpret_cast<const uint16_t *>(tile + 48)[lane];
        tail12 = reinterpret_cast<const uint16_t *>(tile + 64)[lane];
    }
    half2 meta = __halves2half2(__ushort_as_half(raw & 65535), __ushort_as_half(raw >> 16));
    int end = size;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, end, i); if (lane >= i) end += add; }
    int start = end - size;
    int words = (__shfl_sync(~0u, end, 31) + 31) >> 5;
    const u32 * sgn_ptr = tile + (compact ? 56 : 80);
    const u32 * payload = sgn_ptr + 256;
    int skip = (uintptr_t(payload) / 4) & 3;
    bool local = words + skip <= 768;
    const u32 * data = local ? scratch[warp] + skip : payload;
    if (local) {
        for (int j = lane * 4; j < words + skip; j += 128) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                "r"(unsigned(__cvta_generic_to_shared(&scratch[warp][j]))),
                "l"(payload - skip + j),
                "r"(min(16, (words + skip - j) * 4)) : "memory");
        }
    }
    if constexpr (use16) {
        for (int j = threadIdx.x; j < mt_slots; j += warps * 32) lut16[j] = mt_dec16[j];
    } else {
        for (int j = threadIdx.x; j < mt_slots; j += warps * 32) lut32[j] = mt_dec32[j];
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    const void * lut = use16 ? (const void *)lut16 : (const void *)lut32;
    u32 p0 = start, p1 = -start - split, p2 = start + split, p3 = -end;
    float2 mo = __half22float2(meta);
    u32 bias = ((-__float2int_rn(mo.y + 7.5f)) & 15) * 0x01010101u;
    const int k = tile_id % groups;
    int sa[8] = {};
    u32 sw[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) sw[s] = sgn_ptr[s * 32 + lane];
    // 5 iterations of 4 triples (12 weights = 3 dp4a words) in parallel across ALL 4 streams!
#pragma unroll
    for (int g4 = 0; g4 < 5; ++g4) {
        u32 w[4][3];
        next12m<false, use16>(data, lut, p0, w[0][0], w[0][1], w[0][2]);
        next12m<true,  use16>(data, lut, p1, w[1][0], w[1][1], w[1][2]);
        next12m<false, use16>(data, lut, p2, w[2][0], w[2][1], w[2][2]);
        next12m<true,  use16>(data, lut, p3, w[3][0], w[3][1], w[3][2]);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                int wi = g4 * 3 + r; // 0..14 within stream s (subblock 2*s + (wi>>3), word wi&7)
                int sb = 2 * s + (wi >> 3), j = wi & 7;
                u32 q = ((w[s][r] ^ (0x07070707u + ((sw[sb] >> j) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
                sa[sb] = __dp4a(int(q), x[k * 8 + sb].q[j], sa[sb]);
            }
        }
    }
    // Last 1 triple + 1 header mag per stream (word j=7 of subblock 2*s+1)!
    u32 m0[4], m1[4], m2[4];
    next3m<false, use16>(data, lut, p0, m0[0], m1[0], m2[0]);
    next3m<true,  use16>(data, lut, p1, m0[1], m1[1], m2[1]);
    next3m<false, use16>(data, lut, p2, m0[2], m1[2], m2[2]);
    next3m<true,  use16>(data, lut, p3, m0[3], m1[3], m2[3]);
    float acc = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        u32 m3 = (tail12 >> (s * 3)) & 7u;
        u32 wf = m0[s] | (m1[s] << 8) | (m2[s] << 16) | (m3 << 24);
        int sb0 = 2 * s, sb1 = 2 * s + 1;
        u32 q = ((wf ^ (0x07070707u + ((sw[sb1] >> 7) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
        sa[sb1] = __dp4a(int(q), x[k * 8 + sb1].q[7], sa[sb1]);
        float2 d0 = __half22float2(x[k * 8 + sb0].ds), d1 = __half22float2(x[k * 8 + sb1].ds);
        acc += d0.x * sa[sb0] + mo.y * d0.y;
        acc += d1.x * sa[sb1] + mo.y * d1.y;
    }
    partial[tile_id * 32 + lane] = acc * mo.x;
}

static void score(const char * lbl, const block * host, const block * rt, const float * yd, const std::vector<float> & ref,
                  int count, int rows, int k, size_t stored, size_t raw_b, double us, bool chk_rt) {
    if (chk_rt) {
        std::vector<block> back(count);
        CU(cudaMemcpy(back.data(), rt, raw_b, cudaMemcpyDeviceToHost));
        if (memcmp(host, back.data(), raw_b)) {
            for (size_t i = 0; i < raw_b; ++i) {
                if (((const uint8_t *)host)[i] != ((const uint8_t *)back.data())[i]) {
                    printf("FAIL %s byte %zu: got %02x exp %02x\n", lbl, i, ((const uint8_t *)back.data())[i], ((const uint8_t *)host)[i]);
                    return;
                }
            }
        }
    }
    std::vector<float> got(rows);
    CU(cudaMemcpy(got.data(), yd, rows * 4, cudaMemcpyDeviceToHost));
    double err = 0, den = 0;
    for (int i = 0; i < rows; ++i) { double d = got[i] - ref[i]; err += d * d; den += double(ref[i]) * ref[i]; }
    printf("%-28s bpw=%.5f us=%.2f phys_GBs=%.2f eq_GBs=%.2f nmse=%.3g\n",
           lbl, stored * 8.0 / (double(rows) * k), us, stored / us * 0.001, raw_b / us * 0.001, err / std::max(1e-30, den));
}

int main(int argc, char ** argv) {
    const char * gguf = argc > 1 ? argv[1] : "/home/zyxciss/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf";
    const long offset = argc > 2 ? std::stol(argv[2]) : 1474937024L;
    const int k = argc > 3 ? std::stoi(argv[3]) : 6656;
    const int rows = argc > 4 ? std::stoi(argv[4]) : 19968;
    const int kg = k / 256, count = rows * kg, tiles = count / 32;
    const size_t raw_b = size_t(count) * sizeof(block);

    block * host; CU(cudaMallocHost(&host, raw_b));
    FILE * f = fopen(gguf, "rb");
    if (!f || fseek(f, offset, SEEK_SET) || fread(host, 1, raw_b, f) != raw_b) return 1;
    fclose(f);

    init(); init_mp(host, count); init_mt(host, count);

    block * raw, * rt, * panel_d; u32 * buf, * cursor; float * x, * y, * partial; activation * q;
    CU(cudaMalloc(&raw, raw_b)); CU(cudaMalloc(&rt, raw_b)); CU(cudaMalloc(&panel_d, raw_b));
    CU(cudaMalloc(&buf, size_t(tiles) * (1 + header + max_words) * 4));
    CU(cudaMalloc(&cursor, 4)); CU(cudaMalloc(&partial, size_t(count) * 4));
    CU(cudaMalloc(&x, size_t(k) * 4)); CU(cudaMalloc(&y, size_t(rows) * 4));
    CU(cudaMalloc(&q, size_t(k / 32) * sizeof(activation)));
    CU(cudaMemcpy(raw, host, raw_b, cudaMemcpyHostToDevice));
    std::vector<float> input(k);
    for (int i = 0; i < k; ++i) input[i] = sinf(i * 0.007f) * (1 + (i % 73));
    CU(cudaMemcpy(x, input.data(), k * 4, cudaMemcpyHostToDevice));
    quantize<<<k / 256, 256>>>(x, q, k);

    size_t n_pairs = encode(raw, buf, count, cursor, k);
    double us_p = bench_us([&] { gemv(buf, q, y, partial, rows, k, 0); });
    std::vector<float> ref(rows);
    CU(cudaMemcpy(ref.data(), y, rows * 4, cudaMemcpyDeviceToHost));
    score("G02D_pairs_baseline", host, rt, y, ref, count, rows, k, n_pairs, raw_b, us_p, false);

    unpack<true>(buf, panel_d, 0, count, k, 0);
    double us_nat = bench_us([&] {
        panel_dot<<<count / 128, 128>>>(reinterpret_cast<const u32 *>(panel_d), q, partial, kg);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("native_fq4_panel_ceil", host, rt, y, ref, count, rows, k, raw_b, raw_b, us_nat, false);

    // A: optimized m_pair (9b, FLUTE pre-interleaved sign, compact hdr, cp.async)
    CU(cudaMemset(buf, 0, size_t(tiles) * (1 + 310 + 768) * 4));
    u32 c0 = tiles; CU(cudaMemcpy(cursor, &c0, 4, cudaMemcpyHostToDevice));
    pack_mp_opt<<<tiles, 256>>>(raw, buf, cursor, kg);
    u32 n_mp = 0; CU(cudaMemcpy(&n_mp, cursor, 4, cudaMemcpyDeviceToHost));
    size_t b_mp = size_t(n_mp) * 4;
    decode_mp_opt<4, true, false><<<tiles / 4, 128>>>(buf, nullptr, kg, nullptr, rt);
    double us_mp_cp = bench_us([&] {
        decode_mp_opt<4, true, true><<<tiles / 4, 128>>>(buf, q, kg, partial, nullptr);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    int o_mp4 = 0, o_mp8 = 0;
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_mp4, decode_mp_opt<4, true, true>, 128, 0));
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_mp8, decode_mp_opt<8, true, true>, 256, 0));
    printf("  mp_opt occ: w4=%d (%dw), w8=%d (%dw)\n", o_mp4, o_mp4 * 4, o_mp8, o_mp8 * 8);
    score("A1_mpair_opt_w4_cpasync", host, rt, y, ref, count, rows, k, b_mp, raw_b, us_mp_cp, true);
    double us_mp_nocp = bench_us([&] {
        decode_mp_opt<4, false, true><<<tiles / 4, 128>>>(buf, q, kg, partial, nullptr);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("A2_mpair_opt_w4_sync", host, rt, y, ref, count, rows, k, b_mp, raw_b, us_mp_nocp, false);
    double us_mp_w2 = bench_us([&] {
        decode_mp_opt<2, true, true><<<tiles / 2, 64>>>(buf, q, kg, partial, nullptr);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("A3_mpair_opt_w2_cpasync", host, rt, y, ref, count, rows, k, b_mp, raw_b, us_mp_w2, false);

    // B: m_triple (11b, 84 LDS per 256 weights!)
    CU(cudaMemset(buf, 0, size_t(tiles) * (1 + 340 + 768) * 4));
    CU(cudaMemcpy(cursor, &c0, 4, cudaMemcpyHostToDevice));
    pack_mt<<<tiles, 32>>>(raw, buf, cursor, kg);
    CU(cudaDeviceSynchronize()); CU(cudaGetLastError());
    u32 n_mt = 0; CU(cudaMemcpy(&n_mt, cursor, 4, cudaMemcpyDeviceToHost));
    printf("n_mt=%u (bpw=%.5f)\n", n_mt, double(n_mt)*32.0/(double(rows)*k));
    size_t b_mt = size_t(n_mt) * 4;
    decode_mt<4, false, false><<<tiles / 4, 128>>>(buf, nullptr, kg, nullptr, rt);
    CU(cudaDeviceSynchronize()); CU(cudaGetLastError());
    double us_mt32 = bench_us([&] {
        decode_mt<4, false, true><<<tiles / 4, 128>>>(buf, q, kg, partial, nullptr);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("B1_mtriple_u32_seq_w4", host, rt, y, ref, count, rows, k, b_mt, raw_b, us_mt32, true);
    double us_mt16 = bench_us([&] {
        decode_mt<4, true, true><<<tiles / 4, 128>>>(buf, q, kg, partial, nullptr);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("B2_mtriple_u16_seq_w4", host, rt, y, ref, count, rows, k, b_mt, raw_b, us_mt16, false);
    double us_mt_ilp32 = bench_us([&] {
        decode_mt_ilp<4, false><<<tiles / 4, 128>>>(buf, q, kg, partial);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("B3_mtriple_u32_ilp4_w4", host, rt, y, ref, count, rows, k, b_mt, raw_b, us_mt_ilp32, false);
    double us_mt_ilp16 = bench_us([&] {
        decode_mt_ilp<4, true><<<tiles / 4, 128>>>(buf, q, kg, partial);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("B4_mtriple_u16_ilp4_w4", host, rt, y, ref, count, rows, k, b_mt, raw_b, us_mt_ilp16, false);
    int o_mt32 = 0, o_mt16 = 0;
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_mt32, decode_mt_ilp<4, false>, 128, 0));
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o_mt16, decode_mt_ilp<4, true>, 128, 0));
    printf("  mt_ilp occ: u32=%d CTAs (%dw), u16=%d CTAs (%dw)\n", o_mt32, o_mt32 * 4, o_mt16, o_mt16 * 4);
    double us_mt_ilp16_w2 = bench_us([&] {
        decode_mt_ilp<2, true><<<tiles / 2, 64>>>(buf, q, kg, partial);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("B5_mtriple_u16_ilp4_w2", host, rt, y, ref, count, rows, k, b_mt, raw_b, us_mt_ilp16_w2, false);
    double us_mt_ilp32_w2 = bench_us([&] {
        decode_mt_ilp<2, false><<<tiles / 2, 64>>>(buf, q, kg, partial);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("B6_mtriple_u32_ilp4_w2", host, rt, y, ref, count, rows, k, b_mt, raw_b, us_mt_ilp32_w2, false);

    return 0;
}
