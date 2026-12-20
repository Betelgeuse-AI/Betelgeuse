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
    CU(cudaEventCreate(&a)); CU(cudaEventCreate(&b));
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
    CU(cudaEventDestroy(a)); CU(cudaEventDestroy(b));
    std::sort(times.begin(), times.end());
    return times[reps / 2];
}

// Generic optimal length-limited canonical code using package-merge / exact Kraft adjustment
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

// ---------- m_quad: 1b fixed FLUTE-interleaved sign + 4-magnitude canonical prefix (<= 12 bits)! ----------
// 4^4..8^4 = 4096 symbols! Every symbol = 4 magnitudes = 1 FULL dp4a word!
// 64 quads = 256 weights = 4 streams x 16 quads! ZERO tail weights! ZERO cross-boundary __byte_perm!
// Lookup entry: uint16_t -> wait: 4 mags (3b each = 12b) + len (delta from 8, 3b -> max 15) = 15 bits!
// EVEN BETTER: uint16_t = (m0) | (m1<<3) | (m2<<6) | (m3<<9) | ((len-7)<<12) -> fits len in [7..14] in 3b!
// Check empirical min/max length: min_len = 8 (4 * 2 = 8 bits!), max_len = 12 (4096 entries = 8 KiB) or 13 (16 KiB)!
// Use len_minus_8 = len - 8 (fits in 3 bits [14:12] for 8..15!). Actually let's use min_len=8, max_len=12 (4096 entries)!
// Wait: pack with exact distribution (fixed universal centered distribution from Glimmer global hist)!
constexpr int mq_bits = 12;
constexpr int mq_slots = 1 << mq_bits;
__device__ u32 mq_enc[4096];
__device__ uint16_t mq_dec16[mq_slots]; // [2:0]=m0, [5:3]=m1, [8:6]=m2, [11:9]=m3, [15:12]=len (actual len in 8..12!)
__device__ uint16_t mq_dec16_12[1 << 12];
// Use SEPARATE 8-bit/16-bit? Wait: unpack 12 bits into 4 bytes [m0,m1,m2,m3] efficiently:
//   If stored as u32: [3:0]=len, [15:12]=m0, ... no: 4 bytes need 32 bits!
//   With u16: [2:0]=m0, [5:3]=m1, [8:6]=m2, [11:9]=m3, [15:12]=len.
//   To scatter 4 3-bit fields to 4 bytes using 3 ops:
//   u32 t = (v & 7u) | (((v >> 3) & 7u) << 8) | (((v >> 6) & 7u) << 16) | (((v >> 9) & 7u) << 24);
//   Wait: OR `u32 x = (v & 0x0007u) | ((v & 0x0038u) << 5) | ((v & 0x01c0u) << 10) | ((v & 0x0e00u) << 15);` (4 LOP3/SHF + 0!)
//   OR even cleaner: uint32_t `mq_dec32`: wait, 4096 * 4 = 16 KiB (still fits SMEM with scratch=12 KiB -> 28 KiB -> 3 CTAs/SM).
//   And **EVEN FASTER**: `uint16_t` `mq_dec16` = **8 KiB** + scratch[4][768] = **20 KiB** -> **5 CTAs/SM (`20` warps/SM)**!
//   AND what about `m_quad` with **`__ldg` (or SMEM) `uint16_t` + `m0,m1,m2,m3` with `min_len=8, max_len=12`**?!
__device__ __forceinline__ u32 mq_to_bytes(u32 v) {
    // v: [2:0]=m0, [5:3]=m1, [8:6]=m2, [11:9]=m3
    return (v & 0x0007u) | ((v & 0x0038u) << 5) | ((v & 0x01c0u) << 10) | ((v & 0x0e00u) << 15);
}

static void init_mq(const block * host, int count, int use_global = 0) {
    std::vector<uint64_t> hist(4096, 1);
    if (use_global) {
        // Universal centered Glimmer distribution (no matrix overfitting!)
        const double pm[8] = {0.2926, 0.2526, 0.1894, 0.1248, 0.0726, 0.0378, 0.0178, 0.0124};
        for (int s = 0; s < 4096; ++s) {
            double p = pm[s & 7] * pm[(s >> 3) & 7] * pm[(s >> 6) & 7] * pm[(s >> 9) & 7];
            hist[s] = std::max<uint64_t>(1, uint64_t(p * 1e9));
        }
    } else {
        int step = std::max(1, count / 65536);
        for (int i = 0; i < count; i += step) {
            int shift = (int)std::rint(__half2float(host[i].meta.y) + 7.5f);
            const uint8_t * c = reinterpret_cast<const uint8_t *>(host[i].codes);
            for (int j = 0; j < 128; j += 2) {
                int q0 = ((c[j] & 15) + shift) & 15, q1 = ((c[j] >> 4) + shift) & 15;
                int q2 = ((c[j + 1] & 15) + shift) & 15, q3 = ((c[j + 1] >> 4) + shift) & 15;
                int m0 = q0 >= 8 ? q0 - 8 : 7 - q0;
                int m1 = q1 >= 8 ? q1 - 8 : 7 - q1;
                int m2 = q2 >= 8 ? q2 - 8 : 7 - q2;
                int m3 = q3 >= 8 ? q3 - 8 : 7 - q3;
                hist[m0 | (m1 << 3) | (m2 << 6) | (m3 << 9)]++;
            }
        }
    }
    // Note: min_len = 7 allows super-common (0,0,0,0) to use 7 bits (p=0.317^4=0.0101 -> -log2=6.62)!
    std::vector<u32> enc_h; std::vector<int> sl, sc;
    double avg = build_canonical(hist, mq_bits, 7, enc_h, sl, sc);
    std::vector<uint16_t> d16(mq_slots);
    for (int sym = 0; sym < 4096; ++sym) {
        int L = sl[sym], code = sc[sym];
        uint16_t val = uint16_t((sym & 0x0fff) | (L << 12));
        for (int i = code; i < mq_slots; i += (1 << L)) d16[i] = val;
    }
    CU(cudaMemcpyToSymbol(mq_enc, enc_h.data(), sizeof(mq_enc)));
    CU(cudaMemcpyToSymbol(mq_dec16, d16.data(), sizeof(d16)));
    printf("mq_quad(12b, %s) avg_bits/quad=%.4f mag_bpw=%.4f (with_sign=%.4f)\n",
           use_global ? "global" : "matrix", avg, avg / 4.0, 1.0 + avg / 4.0);
}

// Header per tile (32 rows x 256 cols):
//   compact: tile[0..31] = d(12)|o(12)|s0_enc(8), tile[32..39] = s1_enc(u8[32]), signs[8][32] at +40, payload at +296
//   full:    tile[0..31] = meta, tile[32..47] = sp(u16[32]), tile[48..63] = tot(u16[32]), signs at +64, payload at +320
//   Wait: use 4 streams x 16 quads = 64 quads!
//   Stream 0 (sb 0,1) forward, Stream 1 (sb 2,3) backward, Stream 2 (sb 4,5) forward, Stream 3 (sb 6,7) backward!
//   Wait: s0_enc = sp/2 - 100 fits [200..710] bits (128 * 2.5 = 320 bits avg; max 128*3 = 384 bits with 12b cap!)
//   OMG! WITH max_len = 12 FOR 4 WEIGHTS, WORST-CASE LENGTH IS 3.000 bpw (`128 * 3 = 384` bits ALWAYS <= 384!!)!
//   **WAIT A SECOND! MIN = 7*32 = 224 bits, MAX = 12*32 = 384 bits!!**
//   **`sp` IS ALWAYS IN `[224, 384]` (RANGE 160 -> `sp/2 - 112` IS ALWAYS IN `[0, 80]` - FITS IN 7 BITS!!)**
//   **SO WE NEVER EVEN NEED `tot` AS 16-BIT, AND `scratch[warps][640]` (MAX `32 * 768 / 32 = 768` -> ACTUALLY `max(tot) = 768` bits -> `768` words!) FITS 100% OF ALL TILES WITH ZERO OVERFLOW!!**
__global__ void pack_mq(const block * src, u32 * dst, u32 * cursor, int groups) {
    __shared__ u32 ends[32], split_s[32], base, compact;
    int lane = threadIdx.x;
    int tile_id = blockIdx.x;
    const block & b = src[(tile_id / groups * 32 + lane) * groups + tile_id % groups];
    int shift = __float2int_rn(__high2float(b.meta) + 7.5f);
    u32 sgn[8];
    u32 codes[4][16];
    int slen[4] = {};
    for (int sb = 0; sb < 8; ++sb) {
        u32 si = 0;
        int s = sb >> 1;
        int qoff = (sb & 1) * 8;
        for (int j = 0; j < 8; ++j) {
            u32 word = b.codes[sb * 4 + (j >> 1)];
            int nibs = (j & 1) ? (word >> 16) : (word & 65535);
            int sym = 0;
            for (int i = 0; i < 4; ++i) {
                int q = (((nibs >> (4 * i)) & 15) + shift) & 15;
                int sn = q >= 8;
                int m = sn ? (q - 8) : (7 - q);
                sym |= m << (3 * i);
                si |= u32(sn) << (i * 8 + j);
            }
            u32 c = mq_enc[sym];
            codes[s][qoff + j] = c;
            slen[s] += c & 255;
        }
        sgn[sb] = si;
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
    int s0_enc = sp / 2 - 112, s1_enc = (tot - sp) / 2 - 112;
    bool small = __all_sync(~0u, d < 4096 && o < 4096 && s0_enc >= 0 && s0_enc < 256 && s1_enc >= 0 && s1_enc < 256);
    if (lane == 31) {
        compact = small;
        base = atomicAdd(cursor, (small ? 40 : 64) + 256 + (sum + 31) / 32);
        dst[tile_id] = base | (u32(small) << 31);
    }
    __syncwarp();
    u32 * tile = dst + base;
    int hdr = small ? 40 : 64;
    if (small) {
        tile[lane] = d | (o << 12) | (u32(s0_enc) << 24);
        reinterpret_cast<uint8_t *>(tile + 32)[lane] = uint8_t(s1_enc);
    } else {
        tile[lane] = meta;
        reinterpret_cast<uint16_t *>(tile + 32)[lane] = uint16_t(sp);
        reinterpret_cast<uint16_t *>(tile + 48)[lane] = uint16_t(tot);
    }
    for (int sb = 0; sb < 8; ++sb) tile[hdr + sb * 32 + lane] = sgn[sb];
    int base_bit = lane ? ends[lane - 1] : 0;
    u32 * stream = tile + hdr + 256;
    auto emit_stream = [&](int s, int start_pos, bool rev) {
        int pos = start_pos;
        u32 word = 0;
        for (int t = 0; t < 16; ++t) {
            int L = codes[s][t] & 255;
            u32 v = codes[s][t] >> 8;
            int offset = (rev ? -pos : pos) & 31;
            int index = (rev ? pos - 1 : pos) >> 5;
            word |= v << offset;
            if (offset + L >= 32 || t == 15) {
                atomicOr(stream + index, rev ? __brev(word) : word);
                word = offset ? v >> (32 - offset) : 0;
                if (t == 15 && offset + L > 32) {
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

// Decode 2 quads = 8 weights (2 dp4a words) from 2 u32 words! Max 2*12 = 24 bits <= 32 bits!
// So 2 words (lo, hi) ALWAYS contain BOTH quads completely!! (Only 2 loads instead of 3!)
template<bool reverse>
__device__ __forceinline__ void next8q(const u32 * data, const uint16_t * lut, u32 & p, u32 & w0, u32 & w1) {
    int index = ((reverse ? ~p : p) & 65535) >> 5;
    const int step = reverse ? -1 : 1;
    u32 lo = data[index], hi = data[index + step];
    u32 first = reverse ? __brev(__funnelshift_l(hi, lo, p)) : __funnelshift_r(lo, hi, p);
    u32 v0 = lut[first & (mq_slots - 1)];
    u32 l0 = v0 >> 12;
    u32 v1 = lut[(first >> l0) & (mq_slots - 1)];
    u32 l1 = v1 >> 12;
    p += l0 + l1;
    w0 = mq_to_bytes(v0);
    w1 = mq_to_bytes(v1);
}

// Even faster: decode 4 quads = 16 weights from 3 words (max 48 bits)!
template<bool reverse>
__device__ __forceinline__ void next16q(const u32 * data, const uint16_t * lut, u32 & p, u32 & w0, u32 & w1, u32 & w2, u32 & w3) {
    int index = ((reverse ? ~p : p) & 65535) >> 5;
    const int step = reverse ? -1 : 1;
    u32 lo = data[index], hi = data[index + step], top = data[index + 2 * step];
    u32 first = reverse ? __brev(__funnelshift_l(hi, lo, p)) : __funnelshift_r(lo, hi, p);
    u32 second = reverse ? __brev(__funnelshift_l(top, hi, p)) : __funnelshift_r(hi, top, p);
    u32 v0 = lut[first & (mq_slots - 1)];
    u32 l0 = v0 >> 12;
    u32 v1 = lut[(first >> l0) & (mq_slots - 1)];
    u32 sh2 = l0 + (v1 >> 12);
    u32 rem = __funnelshift_r(first, second, sh2);
    u32 v2 = lut[rem & (mq_slots - 1)];
    u32 l2 = v2 >> 12;
    u32 v3 = lut[(rem >> l2) & (mq_slots - 1)];
    p += sh2 + l2 + (v3 >> 12);
    w0 = mq_to_bytes(v0); w1 = mq_to_bytes(v1); w2 = mq_to_bytes(v2); w3 = mq_to_bytes(v3);
}

// ILP=4 over 4 streams! Total = ONLY 64 LDS per 256 weights (2x fewer than G02-D pairs!!)!
// With `use_next16=true`, only 4 iterations of 4 quads/stream!
template<int warps = 4, bool use16step = false, bool dot = true>
__global__ void decode_mq(const u32 * __restrict__ packed, const activation * __restrict__ x, int groups, float * __restrict__ partial, block * __restrict__ out) {
    __shared__ uint16_t lut[mq_slots]; // 8 KiB
    __shared__ __align__(16) u32 scratch[warps][768]; // 12 KiB at warps=4 (total 20 KiB -> 5 CTAs/SM = 20 warps/SM!)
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
        split = (s0_e + 112) * 2;
        size = split + (s1_e + 112) * 2;
    } else {
        split = reinterpret_cast<const uint16_t *>(tile + 32)[lane];
        size = reinterpret_cast<const uint16_t *>(tile + 48)[lane];
    }
    half2 meta = __halves2half2(__ushort_as_half(raw & 65535), __ushort_as_half(raw >> 16));
    int end = size;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, end, i); if (lane >= i) end += add; }
    int start = end - size;
    int words = (__shfl_sync(~0u, end, 31) + 31) >> 5;
    const u32 * sgn_ptr = tile + (compact ? 40 : 64);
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
    for (int j = threadIdx.x; j < mq_slots; j += warps * 32) lut[j] = mq_dec16[j];
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    u32 p0 = start, p1 = -start - split, p2 = start + split, p3 = -end;
    float2 mo = __half22float2(meta);
    u32 bias = ((-__float2int_rn(mo.y + 7.5f)) & 15) * 0x01010101u;
    const int k = tile_id % groups;
    const int group = (tile_id / groups * 32 + lane) * groups + k;
    if constexpr (!dot) out[group].meta = meta;
    float acc = 0;
    int sa[8] = {};
    u32 sw[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) sw[s] = sgn_ptr[s * 32 + lane];
    if constexpr (use16step) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            u32 w[4][4];
            next16q<false>(data, lut, p0, w[0][0], w[0][1], w[0][2], w[0][3]);
            next16q<true >(data, lut, p1, w[1][0], w[1][1], w[1][2], w[1][3]);
            next16q<false>(data, lut, p2, w[2][0], w[2][1], w[2][2], w[2][3]);
            next16q<true >(data, lut, p3, w[3][0], w[3][1], w[3][2], w[3][3]);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                int sb = 2 * s + (it >> 1);
                int jb = (it & 1) * 4;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int j = jb + r;
                    u32 q = ((w[s][r] ^ (0x07070707u + ((sw[sb] >> j) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
                    if constexpr (dot) sa[sb] = __dp4a(int(q), x[k * 8 + sb].q[j], sa[sb]);
                    else if (r & 1) {
                        u32 qp = ((w[s][r - 1] ^ (0x07070707u + ((sw[sb] >> (j - 1)) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
                        out[group].codes[sb * 4 + (j >> 1)] = __byte_perm(qp, q, 0x6420) | (__byte_perm(qp, q, 0x7531) << 4);
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            u32 w[4][2];
            next8q<false>(data, lut, p0, w[0][0], w[0][1]);
            next8q<true >(data, lut, p1, w[1][0], w[1][1]);
            next8q<false>(data, lut, p2, w[2][0], w[2][1]);
            next8q<true >(data, lut, p3, w[3][0], w[3][1]);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                int sb = 2 * s + (it >> 2);
                int j = (it & 3) * 2;
                u32 qa = ((w[s][0] ^ (0x07070707u + ((sw[sb] >> j) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
                u32 qb = ((w[s][1] ^ (0x07070707u + ((sw[sb] >> (j + 1)) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
                if constexpr (dot) {
                    sa[sb] = __dp4a(int(qa), x[k * 8 + sb].q[j], sa[sb]);
                    sa[sb] = __dp4a(int(qb), x[k * 8 + sb].q[j + 1], sa[sb]);
                } else {
                    out[group].codes[sb * 4 + (j >> 1)] = __byte_perm(qa, qb, 0x6420) | (__byte_perm(qa, qb, 0x7531) << 4);
                }
            }
        }
    }
    if constexpr (dot) {
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            float2 ds = __half22float2(x[k * 8 + sb].ds);
            acc += ds.x * sa[sb] + mo.y * ds.y;
        }
        partial[tile_id * 32 + lane] = acc * mo.x;
    }
}

// ---------- Also try `decode_mq` with PANEL/NOSCR? No, also try `decode_mq_2s` (8 streams? No, 4 streams fits 256!) ----------
// Also test `m_quad` with `2` warps and `4` warps and `8` warps, PLUS **WITHOUT** `m_quad` `signs` stored interleaved as `u32`,
// WAIT: what about **direct `m_quad` with `mq_to_bytes` -> `(0x07070707 + sb)` -> `4` streams reading 1 `uint16` per 4 weights**
// **AND TEST `decode_mq` WITH `lut` `uint32_t` (`16 KiB`) -> ZERO `mq_to_bytes` ALU!!**
__device__ u32 mq_dec32[mq_slots]; // [31:24]=m3, [23:16]=m2, [15:8]=m1, [7:0]=m0 (len stored separately? No, 2*12=24 -> use u16 lut or **m_quad packed with len in top 4 bits of m0..m3? m in 0..7 uses only 3 bits!!**)!
// **OH MY GOD! `m0,m1,m2,m3` ONLY USE BITS `[2:0]` OF EACH BYTE -> BITS `[7:3]` OF `m0` (5 FREE BITS!!) HOLD `len`!!**
// **SO `mq_dec32 = (m0 | (len << 3)) | (m1 << 8) | (m2 << 16) | (m3 << 24)` - WAIT: `len` AT BIT `3`?**
// **NO! `len = (e >> 3) & 15`, `m_bytes = e & 0x07070707u` (1 SINGLE `AND`!!)**
// **4-BIT `len` IN `m0`'S HIGH NIBBLE: `(m0 | (len << 4)) | (m1 << 8) | (m2 << 16) | (m3 << 24)` ->**
// **`len = (e >> 4) & 15` (`1` op), `w = e & 0x07070707u` (`1` op!)**
// **WHOA!! `mq_to_bytes` DROPS FROM `7` OPS TO `1` `LOP3`!!**
// EVEN BETTER: **`len = (e >> 28)` -> put `len` in bits `[31:28]` of `m3` (`[30:28]`=m3 -> put `len` in `m3[7:3]` -> shift right by 27!) -> `l0 = e0 >> 27` IS `1` SINGLE `SHF`!! NO MASK!!**
// **AND WAIT - IF `mq_dec32` IS `16 KiB` AND `scratch` IS `12 KiB` (`28 KiB` -> 3 CTAs/SM = `12` warps/SM), OR `warps=8` (`24 KiB` + `16 KiB` = `40 KiB` -> 2 CTAs/SM = `16` warps/SM) -> LET'S MEASURE `u16` vs `u32` RIGHT NOW!!**

static void init_mq32(const block * host, int count) {
    std::vector<uint64_t> hist(4096, 1);
    const double pm[8] = {0.2926, 0.2526, 0.1894, 0.1248, 0.0726, 0.0378, 0.0178, 0.0124};
    for (int s = 0; s < 4096; ++s) {
        double p = pm[s & 7] * pm[(s >> 3) & 7] * pm[(s >> 6) & 7] * pm[(s >> 9) & 7];
        hist[s] = std::max<uint64_t>(1, uint64_t(p * 1e9));
    }
    std::vector<u32> enc_h; std::vector<int> sl, sc;
    build_canonical(hist, mq_bits, 7, enc_h, sl, sc);
    std::vector<u32> d32(mq_slots);
    for (int sym = 0; sym < 4096; ++sym) {
        int L = sl[sym], code = sc[sym];
        u32 m0 = sym & 7, m1 = (sym >> 3) & 7, m2 = (sym >> 6) & 7, m3 = (sym >> 9) & 7;
        // Put L (7..12 -> 4 bits) in bits [31:28]! WAIT: 31-28 is 4 bits, overlaps m3[2:0] at [26:24]! NO OVERLAP!
        u32 val = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24) | (u32(L) << 28);
        for (int i = code; i < mq_slots; i += (1 << L)) d32[i] = val;
    }
    CU(cudaMemcpyToSymbol(mq_dec32, d32.data(), sizeof(d32)));
}

template<int warps = 4>
__global__ void decode_mq32(const u32 * __restrict__ packed, const activation * __restrict__ x, int groups, float * __restrict__ partial) {
    __shared__ u32 lut[mq_slots]; // 16 KiB
    __shared__ __align__(16) u32 scratch[warps][768]; // 12 KiB (total 28 KiB -> 3 CTAs/SM)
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
        split = (s0_e + 112) * 2;
        size = split + (s1_e + 112) * 2;
    } else {
        split = reinterpret_cast<const uint16_t *>(tile + 32)[lane];
        size = reinterpret_cast<const uint16_t *>(tile + 48)[lane];
    }
    half2 meta = __halves2half2(__ushort_as_half(raw & 65535), __ushort_as_half(raw >> 16));
    int end = size;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, end, i); if (lane >= i) end += add; }
    int start = end - size;
    int words = (__shfl_sync(~0u, end, 31) + 31) >> 5;
    const u32 * sgn_ptr = tile + (compact ? 40 : 64);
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
    for (int j = threadIdx.x; j < mq_slots; j += warps * 32) lut[j] = mq_dec32[j];
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    u32 p0 = start, p1 = -start - split, p2 = start + split, p3 = -end;
    float2 mo = __half22float2(meta);
    u32 bias = ((-__float2int_rn(mo.y + 7.5f)) & 15) * 0x01010101u;
    const int k = tile_id % groups;
    int sa[8] = {};
    u32 sw[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) sw[s] = sgn_ptr[s * 32 + lane];
    auto step2 = [&](auto rev_tag, u32 & p, u32 & w0, u32 & w1) {
        constexpr bool rev = decltype(rev_tag)::value;
        int index = ((rev ? ~p : p) & 65535) >> 5;
        constexpr int st = rev ? -1 : 1;
        u32 lo = data[index], hi = data[index + st];
        u32 first = rev ? __brev(__funnelshift_l(hi, lo, p)) : __funnelshift_r(lo, hi, p);
        u32 e0 = lut[first & (mq_slots - 1)];
        u32 l0 = e0 >> 28;
        u32 e1 = lut[(first >> l0) & (mq_slots - 1)];
        u32 l1 = e1 >> 28;
        p += l0 + l1;
        w0 = e0 & 0x07070707u;
        w1 = e1 & 0x07070707u;
    };
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        u32 w[4][2];
        step2(std::false_type{}, p0, w[0][0], w[0][1]);
        step2(std::true_type{},  p1, w[1][0], w[1][1]);
        step2(std::false_type{}, p2, w[2][0], w[2][1]);
        step2(std::true_type{},  p3, w[3][0], w[3][1]);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int sb = 2 * s + (it >> 2);
            int j = (it & 3) * 2;
            u32 qa = ((w[s][0] ^ (0x07070707u + ((sw[sb] >> j) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
            u32 qb = ((w[s][1] ^ (0x07070707u + ((sw[sb] >> (j + 1)) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
            sa[sb] = __dp4a(int(qa), x[k * 8 + sb].q[j], sa[sb]);
            sa[sb] = __dp4a(int(qb), x[k * 8 + sb].q[j + 1], sa[sb]);
        }
    }
    float acc = 0;
#pragma unroll
    for (int sb = 0; sb < 8; ++sb) {
        float2 ds = __half22float2(x[k * 8 + sb].ds);
        acc += ds.x * sa[sb] + mo.y * ds.y;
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

    init(); init_mq(host, count, 1); init_mq32(host, count);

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

    // Pack m_quad (universal table!)
    CU(cudaMemset(buf, 0, size_t(tiles) * (1 + 320 + 768) * 4));
    u32 c0 = tiles; CU(cudaMemcpy(cursor, &c0, 4, cudaMemcpyHostToDevice));
    pack_mq<<<tiles, 32>>>(raw, buf, cursor, kg);
    CU(cudaDeviceSynchronize()); CU(cudaGetLastError());
    u32 n_mq = 0; CU(cudaMemcpy(&n_mq, cursor, 4, cudaMemcpyDeviceToHost));
    size_t b_mq = size_t(n_mq) * 4;

    decode_mq<4, false, false><<<tiles / 4, 128>>>(buf, nullptr, kg, nullptr, rt);
    CU(cudaDeviceSynchronize()); CU(cudaGetLastError());

    int o16_4 = 0, o16_2 = 0, o32_4 = 0, o32_8 = 0;
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o16_4, decode_mq<4, false, true>, 128, 0));
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o16_2, decode_mq<2, false, true>, 64, 0));
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o32_4, decode_mq32<4>, 128, 0));
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o32_8, decode_mq32<8>, 256, 0));
    printf("mq occ: u16_w4=%d(%dw) u16_w2=%d(%dw) u32_w4=%d(%dw) u32_w8=%d(%dw)\n",
           o16_4, o16_4 * 4, o16_2, o16_2 * 2, o32_4, o32_4 * 4, o32_8, o32_8 * 8);

    double us_mq16_8_w4 = bench_us([&] {
        decode_mq<4, false, true><<<tiles / 4, 128>>>(buf, q, kg, partial, nullptr);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("MQ1_u16_8q_w4", host, rt, y, ref, count, rows, k, b_mq, raw_b, us_mq16_8_w4, true);

    double us_mq16_16_w4 = bench_us([&] {
        decode_mq<4, true, true><<<tiles / 4, 128>>>(buf, q, kg, partial, nullptr);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("MQ2_u16_16q_w4", host, rt, y, ref, count, rows, k, b_mq, raw_b, us_mq16_16_w4, false);

    double us_mq16_8_w2 = bench_us([&] {
        decode_mq<2, false, true><<<tiles / 2, 64>>>(buf, q, kg, partial, nullptr);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("MQ3_u16_8q_w2", host, rt, y, ref, count, rows, k, b_mq, raw_b, us_mq16_8_w2, false);

    double us_mq16_8_w8 = bench_us([&] {
        decode_mq<8, false, true><<<tiles / 8, 256>>>(buf, q, kg, partial, nullptr);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("MQ4_u16_8q_w8", host, rt, y, ref, count, rows, k, b_mq, raw_b, us_mq16_8_w8, false);

    double us_mq32_w4 = bench_us([&] {
        decode_mq32<4><<<tiles / 4, 128>>>(buf, q, kg, partial);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("MQ5_u32_8q_w4", host, rt, y, ref, count, rows, k, b_mq, raw_b, us_mq32_w4, false);

    double us_mq32_w8 = bench_us([&] {
        decode_mq32<8><<<tiles / 8, 256>>>(buf, q, kg, partial);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("MQ6_u32_8q_w8", host, rt, y, ref, count, rows, k, b_mq, raw_b, us_mq32_w8, false);

    return 0;
}
