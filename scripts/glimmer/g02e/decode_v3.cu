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
        CU(cudaEventRecord(a)); fn(); CU(cudaEventRecord(b));
        CU(cudaEventSynchronize(b));
        float ms = 0; CU(cudaEventElapsedTime(&ms, a, b));
        times.push_back(ms * 1000.f);
    }
    CU(cudaEventDestroy(a)); CU(cudaEventDestroy(b));
    std::sort(times.begin(), times.end());
    return times[reps / 2];
}

// ---------- Test 1: G02-D pairs with uint16_t LUT (4 KiB vs 8 KiB) + warps=8 -> 24 warps/SM! ----------
__device__ uint16_t p_dec16[slots]; // [15:12]=len, [11:8]=q1, [7:4]=q0, [3:0]=len? Wait: [3:0]=len, [7:4]=q0, [11:8]=q1! (12 bits!)
__device__ u32 p_dec10_enc[256];
__device__ uint16_t p_dec10[1024]; // 2 KiB! [3:0]=len(<=10), [7:4]=q0, [11:8]=q1

static void init_pairs_u16() {
    const int freq[] = { 5, 8, 16, 32, 58, 93, 131, 157, 157, 131, 93, 58, 32, 16, 8, 5 };
    const int counts[] = { 0, 0, 0, 0, 0, 4, 28, 20, 34, 30, 44, 96 };
    std::vector<int> order(256);
    for (int i = 0; i < 256; ++i) order[i] = i;
    auto prob = [&](int i) { return freq[i >> 4] * freq[i & 15]; };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return prob(a) > prob(b); });
    uint16_t d16[slots];
    int rank = 0, prefix = 0;
    for (int len = 1; len <= bits; ++len) {
        prefix *= 2;
        for (int j = 0; j < counts[len]; ++j, ++prefix) {
            int sym = order[rank++];
            int code = 0;
            for (int i = 0; i < len; ++i) code = code * 2 + ((prefix >> i) & 1);
            uint16_t v = uint16_t(len | ((sym & 15) << 4) | ((sym >> 4) << 8));
            for (int i = code; i < slots; i += (1 << len)) d16[i] = v;
        }
    }
    CU(cudaMemcpyToSymbol(p_dec16, d16, sizeof(d16)));
}

// Fast 10-bit pair (<=10b = 2 KiB u16!)
static double init_pairs_10(const block * host, int count) {
    // Package-merge exact LLH for 256 pair symbols <= 10 bits!
    std::vector<uint64_t> hist(256, 1);
    int step = std::max(1, count / 65536);
    for (int i = 0; i < count; i += step) {
        int shift = (int)std::rint(__half2float(host[i].meta.y) + 7.5f);
        const uint8_t * c = reinterpret_cast<const uint8_t *>(host[i].codes);
        for (int j = 0; j < 128; ++j) {
            int q0 = ((c[j] & 15) + shift) & 15;
            int q1 = ((c[j] >> 4) + shift) & 15;
            hist[q0 | (q1 << 4)]++;
        }
    }
    const int n = 256, Lmax = 10;
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return hist[a] > hist[b]; });
    std::vector<double> w(n);
    double tot = 0;
    for (int i = 0; i < n; ++i) { w[i] = double(hist[order[n - 1 - i]]); tot += w[i]; }
    struct node { double wt; int a, b, is_leaf; };
    std::vector<std::vector<node>> rows(Lmax);
    for (int i = 0; i < n; ++i) rows[0].push_back({w[i], i, -1, 1});
    for (int r = 1; r < Lmax; ++r) {
        const auto & prev = rows[r - 1];
        size_t p = 0; int s = 0;
        while (s < n || p + 1 < prev.size()) {
            double ps = p + 1 < prev.size() ? prev[p].wt + prev[p + 1].wt : 1e300;
            double ss = s < n ? w[s] : 1e300;
            if (ss <= ps) rows[r].push_back({ss, s++, -1, 1});
            else { rows[r].push_back({ps, int(p), int(p + 1), 0}); p += 2; }
        }
    }
    std::vector<int> len_asc(n, 0);
    std::vector<std::pair<int, int>> st;
    for (int i = 0; i < 2 * n - 2; ++i) st.push_back({Lmax - 1, i});
    while (!st.empty()) {
        auto [r, idx] = st.back(); st.pop_back();
        const node & nd = rows[r][idx];
        if (nd.is_leaf) len_asc[nd.a]++;
        else { st.push_back({r - 1, nd.a}); st.push_back({r - 1, nd.b}); }
    }
    std::vector<int> counts(Lmax + 1, 0);
    for (int i = 0; i < n; ++i) counts[len_asc[n - 1 - i]]++;
    u32 eh[256]; uint16_t dh[1024];
    int rank = 0, prefix = 0; double avg = 0;
    for (int L = 1; L <= Lmax; ++L) {
        prefix *= 2;
        for (int j = 0; j < counts[L]; ++j, ++prefix) {
            int sym = order[rank++];
            avg += L * (double(hist[sym]) / tot);
            int code = 0;
            for (int i = 0; i < L; ++i) code = code * 2 + ((prefix >> i) & 1);
            eh[sym] = (code << 8) | L;
            uint16_t v = uint16_t(L | ((sym & 15) << 4) | ((sym >> 4) << 8));
            for (int i = code; i < 1024; i += (1 << L)) dh[i] = v;
        }
    }
    CU(cudaMemcpyToSymbol(p_dec10_enc, eh, sizeof(eh)));
    CU(cudaMemcpyToSymbol(p_dec10, dh, sizeof(dh)));
    printf("pairs10(2KiB) avg/pair=%.4f payload_bpw=%.4f\n", avg, avg / 2.0);
    return avg / 2.0;
}

template<bool reverse, int PBITS>
__device__ __forceinline__ void next8_u16(const u32 * data, const uint16_t * lut, u32 & p, u32 bias, int & a, int & b) {
    constexpr int mask = (1 << PBITS) - 1;
    int index = ((reverse ? ~p : p) & 65535) >> 5;
    const int step = reverse ? -1 : 1;
    u32 lo = data[index], hi = data[index + step], top = data[index + 2 * step];
    u32 first = reverse ? __brev(__funnelshift_l(hi, lo, p)) : __funnelshift_r(lo, hi, p);
    u32 second = reverse ? __brev(__funnelshift_l(top, hi, p)) : __funnelshift_r(hi, top, p);
    u32 e0 = lut[first & mask];
    u32 l0 = e0 & 15u;
    u32 e1 = lut[__funnelshift_r(first, second, l0) & mask];
    u32 sh2 = l0 + (e1 & 15u);
    u32 mid = __funnelshift_r(first, second, sh2);
    u32 e2 = lut[mid & mask];
    u32 l2 = e2 & 15u;
    u32 e3 = lut[__funnelshift_r(mid, __funnelshift_r(second, top, sh2), l2) & mask];
    p += sh2 + l2 + (e3 & 15u);
    // e = len | (q0<<4) | (q1<<8). Pack into 4 bytes:
    u32 q01 = ((e0 & 0x00f0u) >> 4) | (e0 & 0x0f00u) | ((e1 & 0x00f0u) << 12) | ((e1 & 0x0f00u) << 16);
    u32 q23 = ((e2 & 0x00f0u) >> 4) | (e2 & 0x0f00u) | ((e3 & 0x00f0u) << 12) | ((e3 & 0x0f00u) << 16);
    a = int((q01 + bias) & 0x0f0f0f0fu);
    b = int((q23 + bias) & 0x0f0f0f0fu);
}

// High-occupancy pairs decoder (u16 LUT, warps=4/8, bounded scratch!)
template<int warps, int SCR, int PBITS>
__global__ void decode_pairs_hiocc(const u32 * __restrict__ packed, const activation * __restrict__ x, int groups, float * __restrict__ partial) {
    __shared__ uint16_t lut[1 << PBITS];
    __shared__ __align__(16) u32 scratch[warps][SCR];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tile_id = blockIdx.x * warps + warp;
    const u32 entry = packed[tile_id];
    const bool compact = entry >> 31;
    const u32 * tile = packed + (entry & 0x7fffffff);
    u32 raw = tile[lane];
    int size = compact ? (raw >> 24) : reinterpret_cast<const uint8_t *>(tile + 40)[lane];
    int other = reinterpret_cast<const uint8_t *>(tile + 32)[lane];
    if (compact) raw = ((raw & 4095) + 4608) | ((((raw >> 12) & 4095) + 48128) << 16);
    half2 meta = __halves2half2(__ushort_as_half(raw & 65535), __ushort_as_half(raw >> 16));
    int split = (size + 160) * 2;
    size = split + (other + 160) * 2;
    int end = size;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, end, i); if (lane >= i) end += add; }
    int start = end - size;
    int words = (__shfl_sync(~0u, end, 31) + 31) >> 5;
    const u32 * payload = tile + (compact ? 40 : header);
    int skip = (uintptr_t(payload) / 4) & 3;
    bool local = words + skip <= SCR;
    const u32 * data = local ? scratch[warp] + skip : payload;
    if (local) {
        for (int j = lane * 4; j < words + skip; j += 128) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                "r"(unsigned(__cvta_generic_to_shared(&scratch[warp][j]))),
                "l"(payload - skip + j),
                "r"(min(16, (words + skip - j) * 4)) : "memory");
        }
    }
    const uint16_t * src_lut = PBITS == 11 ? p_dec16 : p_dec10;
    for (int j = threadIdx.x; j < (1 << PBITS); j += warps * 32) lut[j] = src_lut[j];
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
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
            next8_u16<false, PBITS>(data, lut, p, bias, a[0], b[0]);
            next8_u16<true,  PBITS>(data, lut, r, bias, a[1], b[1]);
            next8_u16<false, PBITS>(data, lut, p2, bias, a[2], b[2]);
            next8_u16<true,  PBITS>(data, lut, r2, bias, a[3], b[3]);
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
    partial[tile_id * 32 + lane] = acc * mo.x;
}

// High-occupancy original pairs (32-bit LUT, warps=4/8, smaller SCR=960 -> 20/34 KiB!)
template<int warps, int SCR>
__global__ void decode_pairs_u32_hi(const u32 * __restrict__ packed, const activation * __restrict__ x, int groups, float * __restrict__ partial) {
    __shared__ u32 lut[slots];
    __shared__ __align__(16) u32 scratch[warps][SCR];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int tile_id = blockIdx.x * warps + warp;
    const u32 entry = packed[tile_id];
    const bool compact = entry >> 31;
    const u32 * tile = packed + (entry & 0x7fffffff);
    u32 raw = tile[lane];
    int size = compact ? (raw >> 24) : reinterpret_cast<const uint8_t *>(tile + 40)[lane];
    int other = reinterpret_cast<const uint8_t *>(tile + 32)[lane];
    if (compact) raw = ((raw & 4095) + 4608) | ((((raw >> 12) & 4095) + 48128) << 16);
    half2 meta = __halves2half2(__ushort_as_half(raw & 65535), __ushort_as_half(raw >> 16));
    int split = (size + 160) * 2;
    size = split + (other + 160) * 2;
    int end = size;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, end, i); if (lane >= i) end += add; }
    int start = end - size;
    int words = (__shfl_sync(~0u, end, 31) + 31) >> 5;
    const u32 * payload = tile + (compact ? 40 : header);
    int skip = (uintptr_t(payload) / 4) & 3;
    bool local = words + skip <= SCR;
    const u32 * data = local ? scratch[warp] + skip : payload;
    if (local) {
        for (int j = lane * 4; j < words + skip; j += 128) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                "r"(unsigned(__cvta_generic_to_shared(&scratch[warp][j]))),
                "l"(payload - skip + j),
                "r"(min(16, (words + skip - j) * 4)) : "memory");
        }
    }
    for (int j = threadIdx.x; j < slots; j += warps * 32) lut[j] = dec[j];
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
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
            next8<false>(data, lut, p, bias, a[0], b[0]);
            next8<true >(data, lut, r, bias, a[1], b[1]);
            next8<false>(data, lut, p2, bias, a[2], b[2]);
            next8<true >(data, lut, r2, bias, a[3], b[3]);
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
    partial[tile_id * 32 + lane] = acc * mo.x;
}

// ---------- Test 2: pairs10 pack (EXACT same header as G02-D, max_bits=10 -> 2 KiB LUT -> 32 warps/SM!!) ----------
__global__ void pack_p10(const block * src, u32 * dst, u32 * cursor, int groups) {
    __shared__ u32 table[256], ends[32], split[32], base, compact;
    int t = threadIdx.x, lane = t & 31, g = t / 8, part = t % 8;
    table[t] = p_dec10_enc[t];
    __syncthreads();
    const block & b = src[(blockIdx.x / groups * 32 + g) * groups + blockIdx.x % groups];
    int shift = __float2int_rn(__high2float(b.meta) + 7.5f);
    u32 code[16]; int n = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int q = reinterpret_cast<const uint8_t *>(b.codes)[16 * part + i];
        int pair = ((q + shift) & 15) | ((((q >> 4) + shift) & 15) << 4);
        code[i] = table[pair];
        n += code[i] & 255;
    }
    int end = n;
    for (int i = 1; i < 8; i *= 2) { int add = __shfl_up_sync(~0u, end, i, 8); if (part >= i) end += add; }
    int left = __shfl_sync(~0u, end, 3, 8);
    if (part == 7) { split[g] = (left + 1) & ~1; ends[g] = split[g] + ((end - left + 1) & ~1); }
    __syncthreads();
    if (t < 32) {
        u32 meta = *reinterpret_cast<const u32 *>(&src[(blockIdx.x / groups * 32 + t) * groups + blockIdx.x % groups].meta);
        u32 d = (meta & 65535) - 4608, o = (meta >> 16) - 48128;
        int sum = ends[lane];
        int s1 = int(split[t]) / 2 - 160, s2 = (sum - int(split[t])) / 2 - 160;
        bool small = __all_sync(~0u, d < 4096 && o < 4096 && s1 >= 0 && s1 < 256 && s2 >= 0 && s2 < 256);
        for (int i = 1; i < 32; i *= 2) { int add = __shfl_up_sync(~0u, sum, i); if (lane >= i) sum += add; }
        ends[t] = sum;
        if (t == 31) {
            compact = small;
            base = atomicAdd(cursor, (small ? 40 : header) + (sum + 31) / 32);
            dst[blockIdx.x] = base | (u32(small) << 31);
        }
        __syncwarp();
        u32 * tile = dst + base;
        tile[t] = small ? d | (o << 12) | (u32(s1) << 24) : meta;
        reinterpret_cast<uint8_t *>(tile + 32)[t] = uint8_t(s2);
        if (!small) reinterpret_cast<uint8_t *>(tile + 40)[t] = uint8_t(s1);
    }
    __syncthreads();
    u32 * tile = dst + base;
    int start = g ? ends[g - 1] : 0;
    const bool rev = part & 2;
    int mid = __shfl_sync(~0u, end, 1, 4);
    int limit = part < 4 ? start + split[g] : int(ends[g]);
    if (part >= 4) start += split[g] - left;
    int pos = rev ? limit - (end - n - mid) : start + end - n;
    u32 * stream = tile + (compact ? 40 : header);
    u32 word = 0;
#pragma unroll 4
    for (int i = 0; i < 16; ++i) {
        int len = code[i] & 255; u32 v = code[i] >> 8;
        int offset = (rev ? -pos : pos) & 31, index = (rev ? pos - 1 : pos) >> 5;
        word |= v << offset;
        if (offset + len >= 32 || i == 15) {
            atomicOr(stream + index, rev ? __brev(word) : word);
            word = offset ? v >> (32 - offset) : 0;
            if (i == 15 && offset + len > 32) atomicOr(stream + index + (rev ? -1 : 1), rev ? __brev(word) : word);
        }
        pos += rev ? -len : len;
    }
}

static void show(const char * lbl, const float * yd, const std::vector<float> & ref, int rows, int k, size_t stored, size_t raw_b, double us) {
    std::vector<float> got(rows);
    CU(cudaMemcpy(got.data(), yd, rows * 4, cudaMemcpyDeviceToHost));
    double err = 0, den = 0;
    for (int i = 0; i < rows; ++i) { double d = got[i] - ref[i]; err += d * d; den += double(ref[i]) * ref[i]; }
    printf("%-30s bpw=%.5f us=%.2f phys_GBs=%.2f eq_GBs=%.2f nmse=%.3g\n",
           lbl, stored * 8.0 / (double(rows) * k), us, stored / us * 0.001, raw_b / us * 0.001, err / std::max(1e-30, den));
}

int main() {
    const char * gguf = "/home/zyxciss/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf";
    const long offset = 1474937024L;
    const int k = 6656, rows = 19968, kg = k / 256, count = rows * kg, tiles = count / 32;
    const size_t raw_b = size_t(count) * sizeof(block);
    block * host; CU(cudaMallocHost(&host, raw_b));
    FILE * f = fopen(gguf, "rb");
    if (!f || fseek(f, offset, SEEK_SET) || fread(host, 1, raw_b, f) != raw_b) return 1;
    fclose(f);
    init(); init_pairs_u16(); init_pairs_10(host, count);
    block * raw, * panel_d; u32 * buf, * buf10, * cursor; float * x, * y, * partial; activation * q;
    CU(cudaMalloc(&raw, raw_b)); CU(cudaMalloc(&panel_d, raw_b));
    CU(cudaMalloc(&buf, size_t(tiles) * (1 + header + max_words) * 4));
    CU(cudaMalloc(&buf10, size_t(tiles) * (1 + header + max_words) * 4));
    CU(cudaMalloc(&cursor, 4)); CU(cudaMalloc(&partial, size_t(count) * 4));
    CU(cudaMalloc(&x, size_t(k) * 4)); CU(cudaMalloc(&y, size_t(rows) * 4));
    CU(cudaMalloc(&q, size_t(k / 32) * sizeof(activation)));
    CU(cudaMemcpy(raw, host, raw_b, cudaMemcpyHostToDevice));
    std::vector<float> input(k);
    for (int i = 0; i < k; ++i) input[i] = sinf(i * 0.007f) * (1 + (i % 73));
    CU(cudaMemcpy(x, input.data(), k * 4, cudaMemcpyHostToDevice));
    quantize<<<k / 256, 256>>>(x, q, k);

    size_t n_p = encode(raw, buf, count, cursor, k);
    double u0 = bench_us([&] { gemv(buf, q, y, partial, rows, k, 0); });
    std::vector<float> ref(rows); CU(cudaMemcpy(ref.data(), y, rows * 4, cudaMemcpyDeviceToHost));
    show("G02D_pairs11_u32_w4_s1024", y, ref, rows, k, n_p, raw_b, u0);

    unpack<true>(buf, panel_d, 0, count, k, 0);
    double un = bench_us([&] { panel_dot<<<count/128,128>>>((const u32*)panel_d, q, partial, kg); reduce<<<rows/64,64>>>(partial, kg, y); });
    show("native_fq4_panel_ceil", y, ref, rows, k, raw_b, raw_b, un);

    auto run_u32 = [&](auto wt, auto st, const char * lbl) {
        constexpr int W = decltype(wt)::value, S = decltype(st)::value;
        int occ = 0; CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, decode_pairs_u32_hi<W, S>, W * 32, 0));
        double us = bench_us([&] { decode_pairs_u32_hi<W, S><<<tiles / W, W * 32>>>(buf, q, kg, partial); reduce<<<rows/64,64>>>(partial, kg, y); });
        printf("  occ=%d CTAs (%dw)\n", occ, occ * W);
        show(lbl, y, ref, rows, k, n_p, raw_b, us);
    };
    run_u32(std::integral_constant<int, 8>{}, std::integral_constant<int, 960>{}, "pairs11_u32_w8_s960");
    run_u32(std::integral_constant<int, 4>{}, std::integral_constant<int, 960>{}, "pairs11_u32_w4_s960");
    run_u32(std::integral_constant<int, 2>{}, std::integral_constant<int, 960>{}, "pairs11_u32_w2_s960");
    run_u32(std::integral_constant<int, 1>{}, std::integral_constant<int, 960>{}, "pairs11_u32_w1_s960");

    auto run_u16 = [&](auto wt, auto st, auto bt, const u32 * bptr, size_t nbytes, const char * lbl) {
        constexpr int W = decltype(wt)::value, S = decltype(st)::value, B = decltype(bt)::value;
        int occ = 0; CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, decode_pairs_hiocc<W, S, B>, W * 32, 0));
        double us = bench_us([&] { decode_pairs_hiocc<W, S, B><<<tiles / W, W * 32>>>(bptr, q, kg, partial); reduce<<<rows/64,64>>>(partial, kg, y); });
        printf("  occ=%d CTAs (%dw)\n", occ, occ * W);
        show(lbl, y, ref, rows, k, nbytes, raw_b, us);
    };
    run_u16(std::integral_constant<int, 4>{}, std::integral_constant<int, 960>{}, std::integral_constant<int, 11>{}, buf, n_p, "pairs11_u16_w4_s960");
    run_u16(std::integral_constant<int, 8>{}, std::integral_constant<int, 960>{}, std::integral_constant<int, 11>{}, buf, n_p, "pairs11_u16_w8_s960");
    run_u16(std::integral_constant<int, 8>{}, std::integral_constant<int, 896>{}, std::integral_constant<int, 11>{}, buf, n_p, "pairs11_u16_w8_s896");

    // Pack pairs10 (2 KiB LUT -> 32 warps/SM AND 0 extra sign header!)
    CU(cudaMemset(buf10, 0, size_t(tiles) * (1 + header + max_words) * 4));
    u32 c0 = tiles; CU(cudaMemcpy(cursor, &c0, 4, cudaMemcpyHostToDevice));
    pack_p10<<<tiles, 256>>>(raw, buf10, cursor, kg);
    CU(cudaDeviceSynchronize()); CU(cudaGetLastError());
    u32 n10w = 0; CU(cudaMemcpy(&n10w, cursor, 4, cudaMemcpyDeviceToHost));
    size_t n10 = size_t(n10w) * 4;
    run_u16(std::integral_constant<int, 8>{}, std::integral_constant<int, 960>{}, std::integral_constant<int, 10>{}, buf10, n10, "pairs10_u16_w8_s960");
    run_u16(std::integral_constant<int, 4>{}, std::integral_constant<int, 960>{}, std::integral_constant<int, 10>{}, buf10, n10, "pairs10_u16_w4_s960");
    return 0;
}
