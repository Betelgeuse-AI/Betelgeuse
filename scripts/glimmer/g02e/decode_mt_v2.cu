#include "../g02c/pairs.cuh"
#include "../g02c/staging.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <queue>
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

// Optimal length-limited Huffman via Boundary Package-Merge!
static double build_llh(const std::vector<uint64_t> & hist, int max_bits, int min_len,
                        std::vector<u32> & enc_out, std::vector<int> & sym_len, std::vector<int> & sym_code) {
    int n = int(hist.size());
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return hist[a] > hist[b]; });
    // Sort ascending for package-merge
    std::vector<int> asc(order.rbegin(), order.rend());
    std::vector<double> w(n);
    double tot = 0;
    for (int i = 0; i < n; ++i) { w[i] = double(hist[asc[i]]); tot += w[i]; }
    // Standard package-merge (L rows, each row holds items = (weight, count_of_original_coins))
    struct item { double wt; int orig_count; };
    std::vector<item> list;
    for (int i = 0; i < n; ++i) list.push_back({w[i], i + 1});
    for (int row = 1; row < max_bits; ++row) {
        // Pair adjacent items from list, merge with singletons
        std::vector<item> merged;
        merged.reserve(n + list.size() / 2);
        size_t p = 0;
        int s = 0;
        while (s < n || p + 1 < list.size()) {
            double ps = p + 1 < list.size() ? list[p].wt + list[p + 1].wt : 1e300;
            double ss = s < n ? w[s] : 1e300;
            if (ss <= ps) { merged.push_back({ss, s + 1}); s++; }
            else { merged.push_back({ps, -int(p)}); p += 2; }
        }
        //Wait: simpler exact tracking using chains of vectors (max_bits <= 13, n <= 4096 -> tiny!)
        break;
    }
    // Full package-merge with explicit coin counts (n<=512 is instant; for n=4096 use compact coin array with prev index!)
    struct node { double wt; int a; int b; int is_leaf; int row; }; // a=sym_idx if leaf else prev_list_idx0, b=prev_list_idx1
    std::vector<std::vector<node>> rows(max_bits);
    for (int i = 0; i < n; ++i) rows[0].push_back({w[i], i, -1, 1, 0});
    for (int r = 1; r < max_bits; ++r) {
        const auto & prev = rows[r - 1];
        size_t p = 0; int s = 0;
        while (s < n || p + 1 < prev.size()) {
            double ps = p + 1 < prev.size() ? prev[p].wt + prev[p + 1].wt : 1e300;
            double ss = s < n ? w[s] : 1e300;
            if (ss <= ps) { rows[r].push_back({ss, s, -1, 1, r}); s++; }
            else { rows[r].push_back({ps, int(p), int(p + 1), 0, r}); p += 2; }
        }
    }
    std::vector<int> len_asc(n, 0);
    // Walk top 2*n - 2 nodes of rows[max_bits - 1]
    std::vector<std::pair<int, int>> stack;
    for (int i = 0; i < 2 * n - 2; ++i) stack.push_back({max_bits - 1, i});
    while (!stack.empty()) {
        auto [r, idx] = stack.back(); stack.pop_back();
        const node & nd = rows[r][idx];
        if (nd.is_leaf) len_asc[nd.a]++;
        else { stack.push_back({r - 1, nd.a}); stack.push_back({r - 1, nd.b}); }
    }
    std::vector<int> len(n);
    for (int i = 0; i < n; ++i) len[i] = len_asc[n - 1 - i];
    // Respect min_len if needed (rarely violated for mt/mq)
    int slots_n = 1 << max_bits;
    int kraft = 0;
    for (int i = 0; i < n; ++i) { len[i] = std::max(min_len, len[i]); kraft += 1 << (max_bits - len[i]); }
    while (kraft > slots_n) {
        for (int i = n - 1; i >= 0; --i) {
            if (len[i] < max_bits) { kraft -= 1 << (max_bits - len[i] - 1); len[i]++; break; }
        }
    }
    std::vector<int> counts(max_bits + 1, 0);
    for (int r = 0; r < n; ++r) counts[len[r]]++;
    enc_out.assign(n, 0); sym_len.assign(n, 0); sym_code.assign(n, 0);
    int rank = 0, prefix = 0; double avg = 0;
    for (int L = 1; L <= max_bits; ++L) {
        prefix *= 2;
        for (int j = 0; j < counts[L]; ++j, ++prefix) {
            int sym = order[rank++];
            avg += L * (double(hist[sym]) / tot);
            int code = 0;
            for (int i = 0; i < L; ++i) code = code * 2 + ((prefix >> i) & 1);
            enc_out[sym] = (code << 8) | L;
            sym_len[sym] = L;
            sym_code[sym] = code;
        }
    }
    if (rank != n || prefix != slots_n) { fprintf(stderr, "bad llh %d %d\n", rank, prefix); exit(1); }
    return avg;
}

// ---------- m_triple NIBBLE-ALIGNED u16 (10b=2KiB, 11b=4KiB, 12b=8KiB!) ----------
// v = len | (m0<<4) | (m1<<8) | (m2<<12)  --> ZERO bit extraction shifts except 1 mask!
// Note: len in [1..12] fits 4 bits!
template<int TBITS>
struct mt_spec {
    static constexpr int bits = TBITS;
    static constexpr int slots_n = 1 << TBITS;
    static constexpr int max_words = 768;
};

__device__ u32 mt_enc_11[512];
__device__ uint16_t mt_dec_11[1 << 11]; // 4 KiB: [3:0]=len, [7:4]=m0, [11:8]=m1, [15:12]=m2
__device__ u32 mt_enc_10[512];
__device__ uint16_t mt_dec_10[1 << 10]; // 2 KiB
__device__ u32 mt_enc_12[512];
__device__ uint16_t mt_dec_12[1 << 12]; // 8 KiB

// m_quad (13b = 16 KiB u16! 4 mags + len-7 in 3 bits -> 64 LDS per 256 weights!)
__device__ u32 mq13_enc[4096];
__device__ uint16_t mq13_dec[1 << 13]; // [2:0]=m0, [5:3]=m1, [8:6]=m2, [11:9]=m3, [15:12]=len

// Pre-computed universal Glimmer centered magnitude distribution from entropy_audit.json!
static const double GLOBAL_PM[8] = {0.2926, 0.2526, 0.1894, 0.1248, 0.0726, 0.0378, 0.0178, 0.0124};

static void init_all_tables() {
    // 1. mt 10, 11, 12
    std::vector<uint64_t> h3(512);
    for (int s = 0; s < 512; ++s) {
        double p = GLOBAL_PM[s & 7] * GLOBAL_PM[(s >> 3) & 7] * GLOBAL_PM[(s >> 6) & 7];
        h3[s] = std::max<uint64_t>(1, uint64_t(p * 1e9));
    }
    auto fill_mt = [&](int bits, auto * enc_sym, auto * dec_sym) {
        std::vector<u32> eh; std::vector<int> sl, sc;
        double avg = build_llh(h3, bits, 1, eh, sl, sc);
        std::vector<uint16_t> dh(1 << bits);
        for (int sym = 0; sym < 512; ++sym) {
            int L = sl[sym], code = sc[sym];
            int m0 = (sym >> 6) & 7, m1 = (sym >> 3) & 7, m2 = sym & 7;
            uint16_t v = uint16_t(L | (m0 << 4) | (m1 << 8) | (m2 << 12));
            for (int i = code; i < (1 << bits); i += (1 << L)) dh[i] = v;
        }
        CU(cudaMemcpyToSymbol(*enc_sym, eh.data(), eh.size() * 4));
        CU(cudaMemcpyToSymbol(*dec_sym, dh.data(), dh.size() * 2));
        printf("mt(%db, global) avg/triple=%.4f payload_bpw=%.4f (+1 sign=%.4f)\n", bits, avg, avg / 3.0, 1.0 + avg / 3.0);
    };
    fill_mt(10, &mt_enc_10, &mt_dec_10);
    fill_mt(11, &mt_enc_11, &mt_dec_11);
    fill_mt(12, &mt_enc_12, &mt_dec_12);

    // 2. mq 13 (global)
    std::vector<uint64_t> h4(4096);
    for (int s = 0; s < 4096; ++s) {
        double p = GLOBAL_PM[s & 7] * GLOBAL_PM[(s >> 3) & 7] * GLOBAL_PM[(s >> 6) & 7] * GLOBAL_PM[(s >> 9) & 7];
        h4[s] = std::max<uint64_t>(1, uint64_t(p * 1e9));
    }
    std::vector<u32> eh4; std::vector<int> sl4, sc4;
    double avg4 = build_llh(h4, 13, 1, eh4, sl4, sc4);
    std::vector<uint16_t> dh4(1 << 13);
    for (int sym = 0; sym < 4096; ++sym) {
        int L = sl4[sym], code = sc4[sym];
        uint16_t v = uint16_t((sym & 0x0fff) | (L << 12));
        for (int i = code; i < (1 << 13); i += (1 << L)) dh4[i] = v;
    }
    CU(cudaMemcpyToSymbol(mq13_enc, eh4.data(), eh4.size() * 4));
    CU(cudaMemcpyToSymbol(mq13_dec, dh4.data(), dh4.size() * 2));
    printf("mq(13b, global) avg/quad=%.4f payload_bpw=%.4f (+1 sign=%.4f)\n", avg4, avg4 / 4.0, 1.0 + avg4 / 4.0);
}

template<int TBITS>
__global__ void pack_mt_nib(const block * src, u32 * dst, u32 * cursor, int groups) {
    __shared__ u32 ends[32], base;
    int lane = threadIdx.x, tile_id = blockIdx.x;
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
    const u32 * enc_t = TBITS == 10 ? mt_enc_10 : (TBITS == 11 ? mt_enc_11 : mt_enc_12);
    u32 codes[4][21];
    int slen[4] = {};
    u32 tail12 = 0;
    for (int s = 0; s < 4; ++s) {
        for (int t = 0; t < 21; ++t) {
            int p = s * 64 + t * 3;
            u32 c = enc_t[(m[p] << 6) | (m[p + 1] << 3) | m[p + 2]];
            codes[s][t] = c;
            slen[s] += c & 255;
        }
        tail12 |= u32(m[s * 64 + 63]) << (s * 3);
    }
    int left = slen[0] + slen[1], right = slen[2] + slen[3];
    int sp = (left + 1) & ~1, tot = sp + ((right + 1) & ~1);
    int sum = tot;
    for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, sum, i); if (lane >= i) sum += add; }
    ends[lane] = sum;
    u32 meta = *reinterpret_cast<const u32 *>(&b.meta);
    u32 d = (meta & 65535) - 4608, o = (meta >> 16) - 48128;
    int s0_e = sp / 2 - 100, s1_e = (tot - sp) / 2 - 100;
    bool small = __all_sync(~0u, d < 4096 && o < 4096 && s0_e >= 0 && s0_e < 256 && s1_e >= 0 && s1_e < 256);
    if (lane == 31) {
        base = atomicAdd(cursor, (small ? 56 : 80) + 256 + (sum + 31) / 32);
        dst[tile_id] = base | (u32(small) << 31);
    }
    __syncwarp();
    u32 * tile = dst + base;
    int hdr = small ? 56 : 80;
    if (small) {
        tile[lane] = d | (o << 12) | (u32(s0_e) << 24);
        reinterpret_cast<uint8_t *>(tile + 32)[lane] = uint8_t(s1_e);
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
        int pos = start_pos; u32 word = 0;
        for (int t = 0; t < 21; ++t) {
            int L = codes[s][t] & 255; u32 v = codes[s][t] >> 8;
            int offset = (rev ? -pos : pos) & 31, index = (rev ? pos - 1 : pos) >> 5;
            word |= v << offset;
            if (offset + L >= 32 || t == 20) {
                atomicOr(stream + index, rev ? __brev(word) : word);
                word = offset ? v >> (32 - offset) : 0;
                if (t == 20 && offset + L > 32) atomicOr(stream + index + (rev ? -1 : 1), rev ? __brev(word) : word);
            }
            pos += rev ? -L : L;
        }
    };
    emit_stream(0, base_bit, false);
    emit_stream(1, base_bit + sp, true);
    emit_stream(2, base_bit + sp, false);
    emit_stream(3, base_bit + tot, true);
}

// Fast nibble-aligned triple unpack: v = len | (m0<<4) | (m1<<8) | (m2<<12)
// Pack into 3 bytes (e = (m0) | (m1<<8) | (m2<<16)): ONLY 2 shifts + 1 mask!
// Even better: v_hi = (v & 0x00f0u) | ((v & 0x0f00u) << 4) | ((v & 0xf000u) << 8) -> then >> 4!
// Wait: (v >> 4) has m0 in [3:0], m1 in [7:4], m2 in [11:8]!
// Pack directly using __byte_perm on raw shifted uint16_t pairs!
// Let t0 = v0 >> 4, t1 = v1 >> 4 -> no: v0 = len | (m0<<4) | (m1<<8) | (m2<<12)!
// Using a tiny macro returning (m0<<8 | m1<<16 | m2<<24):
__device__ __forceinline__ u32 nib3_to_u32(u32 v) {
    u32 t = v & 0x00f0u; // m0 at [7:4]
    u32 u = (v & 0x0f00u) << 4; // m1 at [15:12]
    u32 w = (v & 0xf000u) << 8; // m2 at [23:20]
    return (t | u | w) >> 4; // [m0, m1, m2] at bytes 0, 1, 2!
}

template<bool reverse, int TBITS>
__device__ __forceinline__ void next12m_nib(const u32 * data, const uint16_t * lut, u32 & p, u32 & w0, u32 & w1, u32 & w2) {
    constexpr int mask = (1 << TBITS) - 1;
    int index = ((reverse ? ~p : p) & 65535) >> 5;
    const int step = reverse ? -1 : 1;
    u32 lo = data[index], hi = data[index + step], top = data[index + 2 * step];
    u32 first = reverse ? __brev(__funnelshift_l(hi, lo, p)) : __funnelshift_r(lo, hi, p);
    u32 second = reverse ? __brev(__funnelshift_l(top, hi, p)) : __funnelshift_r(hi, top, p);
    u32 v0 = lut[first & mask];
    u32 l0 = v0 & 15u;
    u32 v1 = lut[__funnelshift_r(first, second, l0) & mask];
    u32 sh2 = l0 + (v1 & 15u);
    u32 mid = __funnelshift_r(first, second, sh2);
    u32 v2 = lut[mid & mask];
    u32 l2 = v2 & 15u;
    u32 w2_hi = __funnelshift_r(second, top, sh2);
    u32 v3 = lut[__funnelshift_r(mid, w2_hi, l2) & mask];
    p += sh2 + l2 + (v3 & 15u);
    u32 e0 = nib3_to_u32(v0), e1 = nib3_to_u32(v1), e2 = nib3_to_u32(v2), e3 = nib3_to_u32(v3);
    // bytes 0,1,2 hold m0,m1,m2!
    w0 = __byte_perm(e0, e1, 0x4210); // e0.0, e0.1, e0.2, e1.0
    w1 = __byte_perm(e1, e2, 0x5421); // e1.1, e1.2, e2.0, e2.1
    w2 = __byte_perm(e2, e3, 0x6542); // e2.2, e3.0, e3.1, e3.2
}

template<int warps, int TBITS, bool dot = true>
__global__ void decode_mt_nib(const u32 * __restrict__ packed, const activation * __restrict__ x, int groups, float * __restrict__ partial, block * __restrict__ out) {
    constexpr int mask = (1 << TBITS) - 1;
    __shared__ uint16_t lut[1 << TBITS];
    __shared__ __align__(16) u32 scratch[warps][768];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tile_id = blockIdx.x * warps + warp;
    const u32 entry = packed[tile_id];
    const bool compact = entry >> 31;
    const u32 * tile = packed + (entry & 0x7fffffff);
    u32 raw = tile[lane];
    int split, size; u32 tail12;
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
    const uint16_t * src_lut = TBITS == 10 ? mt_dec_10 : (TBITS == 11 ? mt_dec_11 : mt_dec_12);
    for (int j = threadIdx.x; j < (1 << TBITS); j += warps * 32) lut[j] = src_lut[j];
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    u32 p0 = start, p1 = -start - split, p2 = start + split, p3 = -end;
    float2 mo = __half22float2(meta);
    u32 bias = ((-__float2int_rn(mo.y + 7.5f)) & 15) * 0x01010101u;
    const int k = tile_id % groups;
    const int group = (tile_id / groups * 32 + lane) * groups + k;
    if constexpr (!dot) out[group].meta = meta;
    int sa[8] = {};
    u32 sw[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) sw[s] = sgn_ptr[s * 32 + lane];
    u32 prev_q[4] = {};
#pragma unroll
    for (int g4 = 0; g4 < 5; ++g4) {
        u32 w[4][3];
        next12m_nib<false, TBITS>(data, lut, p0, w[0][0], w[0][1], w[0][2]);
        next12m_nib<true,  TBITS>(data, lut, p1, w[1][0], w[1][1], w[1][2]);
        next12m_nib<false, TBITS>(data, lut, p2, w[2][0], w[2][1], w[2][2]);
        next12m_nib<true,  TBITS>(data, lut, p3, w[3][0], w[3][1], w[3][2]);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                int wi = g4 * 3 + r;
                int sb = 2 * s + (wi >> 3), j = wi & 7;
                u32 q = ((w[s][r] ^ (0x07070707u + ((sw[sb] >> j) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
                if constexpr (dot) sa[sb] = __dp4a(int(q), x[k * 8 + sb].q[j], sa[sb]);
                else {
                    if (j & 1) out[group].codes[sb * 4 + (j >> 1)] = __byte_perm(prev_q[s], q, 0x6420) | (__byte_perm(prev_q[s], q, 0x7531) << 4);
                    prev_q[s] = q;
                }
            }
        }
    }
    auto last3 = [&](auto rev_t, u32 & p) -> u32 {
        constexpr bool rev = decltype(rev_t)::value;
        int idx = ((rev ? ~p : p) & 65535) >> 5;
        constexpr int st = rev ? -1 : 1;
        u32 lo = data[idx], hi = data[idx + st];
        u32 bits = rev ? __brev(__funnelshift_l(hi, lo, p)) : __funnelshift_r(lo, hi, p);
        u32 v = lut[bits & mask];
        p += v & 15u;
        return nib3_to_u32(v);
    };
    u32 e3s[4];
    e3s[0] = last3(std::false_type{}, p0);
    e3s[1] = last3(std::true_type{},  p1);
    e3s[2] = last3(std::false_type{}, p2);
    e3s[3] = last3(std::true_type{},  p3);
    float acc = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        u32 m3 = (tail12 >> (s * 3)) & 7u;
        u32 wf = e3s[s] | (m3 << 24);
        int sb0 = 2 * s, sb1 = 2 * s + 1;
        u32 q = ((wf ^ (0x07070707u + ((sw[sb1] >> 7) & 0x01010101u))) + bias) & 0x0f0f0f0fu;
        if constexpr (dot) {
            sa[sb1] = __dp4a(int(q), x[k * 8 + sb1].q[7], sa[sb1]);
            float2 d0 = __half22float2(x[k * 8 + sb0].ds), d1 = __half22float2(x[k * 8 + sb1].ds);
            acc += d0.x * sa[sb0] + mo.y * d0.y;
            acc += d1.x * sa[sb1] + mo.y * d1.y;
        } else {
            out[group].codes[sb1 * 4 + 3] = __byte_perm(prev_q[s], q, 0x6420) | (__byte_perm(prev_q[s], q, 0x7531) << 4);
        }
    }
    if constexpr (dot) partial[tile_id * 32 + lane] = acc * mo.x;
}

// ---------- m_quad 13-bit (16 KiB u16, 64 LDS per 256 weights = 2x fewer than G02-D!) ----------
__global__ void pack_mq13(const block * src, u32 * dst, u32 * cursor, int groups) {
    __shared__ u32 ends[32], base;
    int lane = threadIdx.x, tile_id = blockIdx.x;
    const block & b = src[(tile_id / groups * 32 + lane) * groups + tile_id % groups];
    int shift = __float2int_rn(__high2float(b.meta) + 7.5f);
    u32 sgn[8], codes[4][16];
    int slen[4] = {};
    for (int sb = 0; sb < 8; ++sb) {
        u32 si = 0; int s = sb >> 1, qoff = (sb & 1) * 8;
        for (int j = 0; j < 8; ++j) {
            u32 word = b.codes[sb * 4 + (j >> 1)];
            int nibs = (j & 1) ? (word >> 16) : (word & 65535);
            int sym = 0;
            for (int i = 0; i < 4; ++i) {
                int q = (((nibs >> (4 * i)) & 15) + shift) & 15;
                int sn = q >= 8;
                sym |= (sn ? (q - 8) : (7 - q)) << (3 * i);
                si |= u32(sn) << (i * 8 + j);
            }
            u32 c = mq13_enc[sym];
            codes[s][qoff + j] = c;
            slen[s] += c & 255;
        }
        sgn[sb] = si;
    }
    int left = slen[0] + slen[1], right = slen[2] + slen[3];
    int sp = (left + 1) & ~1, tot = sp + ((right + 1) & ~1);
    int sum = tot;
    for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, sum, i); if (lane >= i) sum += add; }
    ends[lane] = sum;
    u32 meta = *reinterpret_cast<const u32 *>(&b.meta);
    u32 d = (meta & 65535) - 4608, o = (meta >> 16) - 48128;
    int s0_e = sp / 2 - 100, s1_e = (tot - sp) / 2 - 100;
    bool small = __all_sync(~0u, d < 4096 && o < 4096 && s0_e >= 0 && s0_e < 256 && s1_e >= 0 && s1_e < 256);
    if (lane == 31) {
        base = atomicAdd(cursor, (small ? 40 : 64) + 256 + (sum + 31) / 32);
        dst[tile_id] = base | (u32(small) << 31);
    }
    __syncwarp();
    u32 * tile = dst + base;
    int hdr = small ? 40 : 64;
    if (small) {
        tile[lane] = d | (o << 12) | (u32(s0_e) << 24);
        reinterpret_cast<uint8_t *>(tile + 32)[lane] = uint8_t(s1_e);
    } else {
        tile[lane] = meta;
        reinterpret_cast<uint16_t *>(tile + 32)[lane] = uint16_t(sp);
        reinterpret_cast<uint16_t *>(tile + 48)[lane] = uint16_t(tot);
    }
    for (int sb = 0; sb < 8; ++sb) tile[hdr + sb * 32 + lane] = sgn[sb];
    int base_bit = lane ? ends[lane - 1] : 0;
    u32 * stream = tile + hdr + 256;
    auto emit_stream = [&](int s, int start_pos, bool rev) {
        int pos = start_pos; u32 word = 0;
        for (int t = 0; t < 16; ++t) {
            int L = codes[s][t] & 255; u32 v = codes[s][t] >> 8;
            int offset = (rev ? -pos : pos) & 31, index = (rev ? pos - 1 : pos) >> 5;
            word |= v << offset;
            if (offset + L >= 32 || t == 15) {
                atomicOr(stream + index, rev ? __brev(word) : word);
                word = offset ? v >> (32 - offset) : 0;
                if (t == 15 && offset + L > 32) atomicOr(stream + index + (rev ? -1 : 1), rev ? __brev(word) : word);
            }
            pos += rev ? -L : L;
        }
    };
    emit_stream(0, base_bit, false);
    emit_stream(1, base_bit + sp, true);
    emit_stream(2, base_bit + sp, false);
    emit_stream(3, base_bit + tot, true);
}

__device__ __forceinline__ u32 mq_to_bytes(u32 v) {
    return (v & 0x0007u) | ((v & 0x0038u) << 5) | ((v & 0x01c0u) << 10) | ((v & 0x0e00u) << 15);
}

template<int warps, bool dot = true>
__global__ void decode_mq13(const u32 * __restrict__ packed, const activation * __restrict__ x, int groups, float * __restrict__ partial, block * __restrict__ out) {
    constexpr int mask = (1 << 13) - 1;
    __shared__ uint16_t lut[1 << 13]; // 16 KiB
    __shared__ __align__(16) u32 scratch[warps][768]; // 12 KiB -> 28 KiB -> 3 CTAs/SM (12w)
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
    for (int j = threadIdx.x; j < (1 << 13); j += warps * 32) lut[j] = mq13_dec[j];
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    u32 p0 = start, p1 = -start - split, p2 = start + split, p3 = -end;
    float2 mo = __half22float2(meta);
    u32 bias = ((-__float2int_rn(mo.y + 7.5f)) & 15) * 0x01010101u;
    const int k = tile_id % groups;
    const int group = (tile_id / groups * 32 + lane) * groups + k;
    if constexpr (!dot) out[group].meta = meta;
    int sa[8] = {};
    u32 sw[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) sw[s] = sgn_ptr[s * 32 + lane];
    auto step2 = [&](auto rev_t, u32 & p, u32 & w0, u32 & w1) {
        constexpr bool rev = decltype(rev_t)::value;
        int idx = ((rev ? ~p : p) & 65535) >> 5;
        constexpr int st = rev ? -1 : 1;
        u32 lo = data[idx], hi = data[idx + st];
        u32 first = rev ? __brev(__funnelshift_l(hi, lo, p)) : __funnelshift_r(lo, hi, p);
        u32 v0 = lut[first & mask];
        u32 l0 = v0 >> 12;
        u32 v1 = lut[(first >> l0) & mask];
        p += l0 + (v1 >> 12);
        w0 = mq_to_bytes(v0);
        w1 = mq_to_bytes(v1);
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
            if constexpr (dot) {
                sa[sb] = __dp4a(int(qa), x[k * 8 + sb].q[j], sa[sb]);
                sa[sb] = __dp4a(int(qb), x[k * 8 + sb].q[j + 1], sa[sb]);
            } else {
                out[group].codes[sb * 4 + (j >> 1)] = __byte_perm(qa, qb, 0x6420) | (__byte_perm(qa, qb, 0x7531) << 4);
            }
        }
    }
    if constexpr (dot) {
        float acc = 0;
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            float2 ds = __half22float2(x[k * 8 + sb].ds);
            acc += ds.x * sa[sb] + mo.y * ds.y;
        }
        partial[tile_id * 32 + lane] = acc * mo.x;
    }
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

    init(); init_all_tables();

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

    auto test_mt = [&](auto btag, const char * tag) {
        constexpr int TB = decltype(btag)::value;
        CU(cudaMemset(buf, 0, size_t(tiles) * (1 + 340 + 768) * 4));
        u32 c0 = tiles; CU(cudaMemcpy(cursor, &c0, 4, cudaMemcpyHostToDevice));
        pack_mt_nib<TB><<<tiles, 32>>>(raw, buf, cursor, kg);
        CU(cudaDeviceSynchronize()); CU(cudaGetLastError());
        u32 n_w = 0; CU(cudaMemcpy(&n_w, cursor, 4, cudaMemcpyDeviceToHost));
        size_t bytes = size_t(n_w) * 4;
        decode_mt_nib<4, TB, false><<<tiles / 4, 128>>>(buf, nullptr, kg, nullptr, rt);
        CU(cudaDeviceSynchronize()); CU(cudaGetLastError());
        int o4 = 0, o8 = 0;
        CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o4, decode_mt_nib<4, TB, true>, 128, 0));
        CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o8, decode_mt_nib<8, TB, true>, 256, 0));
        printf("  %s occ: w4=%d(%dw) w8=%d(%dw)\n", tag, o4, o4 * 4, o8, o8 * 8);
        double u4 = bench_us([&] {
            decode_mt_nib<4, TB, true><<<tiles / 4, 128>>>(buf, q, kg, partial, nullptr);
            reduce<<<rows / 64, 64>>>(partial, kg, y);
        });
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "%s_w4", tag);
        score(lbl, host, rt, y, ref, count, rows, k, bytes, raw_b, u4, true);
        double u8 = bench_us([&] {
            decode_mt_nib<8, TB, true><<<tiles / 8, 256>>>(buf, q, kg, partial, nullptr);
            reduce<<<rows / 64, 64>>>(partial, kg, y);
        });
        snprintf(lbl, sizeof(lbl), "%s_w8", tag);
        score(lbl, host, rt, y, ref, count, rows, k, bytes, raw_b, u8, false);
    };
    test_mt(std::integral_constant<int, 10>{}, "MT10_nib_2K");
    test_mt(std::integral_constant<int, 11>{}, "MT11_nib_4K");
    test_mt(std::integral_constant<int, 12>{}, "MT12_nib_8K");

    // mq13
    CU(cudaMemset(buf, 0, size_t(tiles) * (1 + 320 + 768) * 4));
    u32 c0 = tiles; CU(cudaMemcpy(cursor, &c0, 4, cudaMemcpyHostToDevice));
    pack_mq13<<<tiles, 32>>>(raw, buf, cursor, kg);
    CU(cudaDeviceSynchronize()); CU(cudaGetLastError());
    u32 n_mq = 0; CU(cudaMemcpy(&n_mq, cursor, 4, cudaMemcpyDeviceToHost));
    size_t b_mq = size_t(n_mq) * 4;
    decode_mq13<4, false><<<tiles / 4, 128>>>(buf, nullptr, kg, nullptr, rt);
    CU(cudaDeviceSynchronize()); CU(cudaGetLastError());
    int om4 = 0, om8 = 0;
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&om4, decode_mq13<4, true>, 128, 0));
    CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&om8, decode_mq13<8, true>, 256, 0));
    printf("  MQ13_16K occ: w4=%d(%dw) w8=%d(%dw)\n", om4, om4 * 4, om8, om8 * 8);
    double um4 = bench_us([&] {
        decode_mq13<4, true><<<tiles / 4, 128>>>(buf, q, kg, partial, nullptr);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("MQ13_64LDS_w4", host, rt, y, ref, count, rows, k, b_mq, raw_b, um4, true);
    double um8 = bench_us([&] {
        decode_mq13<8, true><<<tiles / 8, 256>>>(buf, q, kg, partial, nullptr);
        reduce<<<rows / 64, 64>>>(partial, kg, y);
    });
    score("MQ13_64LDS_w8", host, rt, y, ref, count, rows, k, b_mq, raw_b, um8, false);
    return 0;
}
