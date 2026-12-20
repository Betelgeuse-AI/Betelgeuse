#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CU(expr) do { cudaError_t e_ = (expr); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

namespace pairs {
using u32 = uint32_t;
struct block {
    half2 meta;
    u32 codes[32];
};
static_assert(sizeof(block) == 132);

constexpr int bits = 11;
constexpr int slots = 1 << bits;
constexpr int tile_groups = 32;
constexpr int max_words = tile_groups * 128 * bits / 32;
constexpr int header = 32 + 16;
__device__ u32 enc[256];
__device__ u32 dec[slots];

// Canonical length-limited pair code. The shortest codes go to the most frequent centered pairs.
static void init() {
    const int freq[] = { 5, 8, 16, 32, 58, 93, 131, 157, 157, 131, 93, 58, 32, 16, 8, 5 };
    const int counts[] = { 0, 0, 0, 0, 0, 4, 28, 20, 34, 30, 44, 96 };
    std::vector<int> order;
    for (int i = 0; i < 256; ++i) {
        order.push_back(i);
    }
    auto prob = [&](int i) { return freq[i >> 4] * freq[i & 15]; };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return prob(a) > prob(b); });
    u32 encode[256], decode[slots];
    int rank = 0, prefix = 0;
    for (int len = 1; len <= bits; ++len) {
        prefix *= 2;
        for (int j = 0; j < counts[len]; ++j, ++prefix) {
            int sym = order[rank++];
            int code = 0;
            for (int i = 0; i < len; ++i) {
                code = code * 2 + ((prefix >> i) & 1);
            }
            encode[sym] = (code << 8) | len;
            for (int i = code; i < slots; i += 1 << len) {
                decode[i] = ((sym & 15) << 16) | ((sym >> 4) << 24) | len;
            }
        }
    }
    if (rank != 256 || prefix != slots) {
        abort();
    }
    CU(cudaMemcpyToSymbol(enc, encode, sizeof(encode)));
    CU(cudaMemcpyToSymbol(dec, decode, sizeof(decode)));
}

// Each tile owns 32 groups. The two halves of each group meet at an implicit boundary.
__global__ void pack(const block * src, u32 * dst, u32 * cursor, int groups) {
    __shared__ u32 table[256], ends[32], split[32], base, compact;
    int t = threadIdx.x, lane = t & 31, g = t / 8, part = t % 8;
    table[t] = enc[t];
    __syncthreads();
    const block & b = src[(blockIdx.x / groups * 32 + g) * groups + blockIdx.x % groups];
    int shift = __float2int_rn(__high2float(b.meta) + 7.5f);
    u32 code[16];
    int n = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int q = reinterpret_cast<const uint8_t *>(b.codes)[16 * part + i];
        int pair = ((q + shift) & 15) | ((((q >> 4) + shift) & 15) << 4);
        code[i] = table[pair];
        n += code[i] & 255;
    }
    int end = n;
    for (int i = 1; i < 8; i *= 2) {
        int add = __shfl_up_sync(~0u, end, i, 8);
        if (part >= i) { end += add; }
    }
    int left = __shfl_sync(~0u, end, 3, 8);
    if (part == 7) {
        split[g] = (left + 1) & ~1;
        ends[g] = split[g] + ((end - left + 1) & ~1);
    }
    __syncthreads();
    if (t < 32) {
        u32 meta = *reinterpret_cast<const u32 *>(&src[(blockIdx.x / groups * 32 + t) * groups + blockIdx.x % groups].meta);
        u32 d = (meta & 65535) - 4608, o = (meta >> 16) - 48128;
        bool small = __all_sync(~0u, d < 4096 && o < 4096);
        int sum = ends[lane];
        u32 size = split[t] / 2 - 160;
        u32 size2 = (sum - split[t]) / 2 - 160;
        for (int i = 1; i < 32; i *= 2) {
            int add = __shfl_up_sync(~0u, sum, i);
            if (lane >= i) { sum += add; }
        }
        ends[t] = sum;
        if (t == 31) {
            compact = small;
            base = atomicAdd(cursor, (small ? 40 : header) + (sum + 31) / 32);
            dst[blockIdx.x] = base | (u32(small) << 31);
        }
        __syncwarp();
        u32 * tile = dst + base;
        tile[t] = small ? d | (o << 12) | (size << 24) : meta;
        reinterpret_cast<uint8_t *>(tile + 32)[t] = size2;
        if (!small) { reinterpret_cast<uint8_t *>(tile + 40)[t] = size; }
    }
    __syncthreads();
    u32 * tile = dst + base;
    int start = g ? ends[g - 1] : 0;
    const bool rev = part & 2;
    int mid = __shfl_sync(~0u, end, 1, 4);
    int limit = part < 4 ? start + split[g] : int(ends[g]);
    if (part >= 4) { start += split[g] - left; }
    int pos = rev ? limit - (end - n - mid) : start + end - n;
    u32 * stream = tile + (compact ? 40 : header);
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

struct activation {
    int q[8];
    half2 ds;
};

__global__ void quantize(const float * x, activation * out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) { return; }
    float a = x[i], vmax = fabsf(a);
    for (int s = 16; s; s >>= 1) {
        vmax = fmaxf(vmax, __shfl_xor_sync(~0u, vmax, s));
    }
    float d = vmax / 127.f;
    int q = vmax == 0 ? 0 : (int) roundf(a / d);
    activation & v = out[i / 32];
    reinterpret_cast<int8_t *>(v.q)[i & 31] = q;
    int sum = __reduce_add_sync(~0u, q);
    if ((i & 31) == 0) { v.ds = __floats2half2_rn(d, d * sum); }
}

// Only the low 16 cursor bits address the stream. The packed symbols do not affect the low five funnel-shift bits.
template<bool reverse>
__device__ __forceinline__ void next8(const u32 * data, const u32 * lut, u32 & p, u32 bias, int & a, int & b) {
    int index = ((reverse ? ~p : p) & 65535) >> 5;
    const int step = reverse ? -1 : 1;
    u32 lo = data[index], hi = data[index + step], top = data[index + 2*step];
    u32 first = reverse ? __brev(__funnelshift_l(hi, lo, p)) : __funnelshift_r(lo, hi, p);
    u32 second = reverse ? __brev(__funnelshift_l(top, hi, p)) : __funnelshift_r(hi, top, p);
    u32 e0 = lut[first & (slots - 1)];
    u32 e1 = lut[__funnelshift_r(first, first, e0) & (slots - 1)];
    // Leave two low bits for the aligned table byte address.
    u32 word = __funnelshift_r(first, second, e0 + e1 - 2);
    u32 e2 = lut[(word >> 2) & (slots - 1)];
    u32 e3 = lut[(__funnelshift_r(word, word, e2) >> 2) & (slots - 1)];
    p += e0 + e1 + e2 + e3;
    a = (__byte_perm(e0, e1, 0x7632) + bias) & 0x0f0f0f0f;
    b = (__byte_perm(e2, e3, 0x7632) + bias) & 0x0f0f0f0f;
}

// Read a tile once. Each lane decodes a whole group from both ends.
template<bool dot, bool panel = false, int warps = 4>
__global__ void decode(const u32 * packed, int first, const activation * x, int groups, float * partial, block * out) {
    __shared__ u32 lut[slots];
    __shared__ __align__(16) u32 scratch[warps][1024];
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    int tile_id = blockIdx.x * warps + warp;
    const u32 entry = packed[first + tile_id];
    const bool compact = entry >> 31;
    const u32 * tile = packed + (entry & 0x7fffffff);
    u32 raw = tile[lane];
    int size = compact ? raw >> 24 : reinterpret_cast<const uint8_t *>(tile + 40)[lane];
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
    int words = (__shfl_sync(~0u, end, 31) + 31) >> 5;
    const u32 * payload = tile + (compact ? 40 : header);
    // Align down into the local header. Zero fill the tail instead of reading beyond the tile.
    int skip = (uintptr_t(payload) / 4) & 3;
    bool local = words + skip <= 1024;
    const u32 * data = local ? scratch[warp] + skip : payload;
    if (local) {
        for (int j = lane*4; j < words+skip; j += 128) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
                    "r"(unsigned(__cvta_generic_to_shared(&scratch[warp][j]))), "l"(payload - skip + j), "r"(min(16, (words + skip - j)*4)) : "memory");
        }
    }
    for (int j = threadIdx.x; j < slots; j += warps * 32) { lut[j] = dec[j]; }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    int g = tile_id * 32 + lane;
    u32 p = start, r = -start - split, p2 = start + split, r2 = -end;
    float2 mo = __half22float2(meta);
    u32 bias = ((-__float2int_rn(mo.y + 7.5f)) & 15) * 0x01010101u;
    float acc = 0;
    const int k = tile_id % groups;
    const int group = (tile_id / groups * 32 + lane) * groups + k;
    u32 * stage = panel ? reinterpret_cast<u32 *>(out) + tile_id * (33 * 32) + lane : nullptr;
    if (!dot) {
        if (panel) { *reinterpret_cast<half2 *>(stage) = meta; }
        else { out[group].meta = meta; }
    }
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
                int o = (i + 2*h)*4 + j/2;
                if (dot) {
                    sa[h] = __dp4a(a[h], x[k * 8 + i + 2*h].q[j], sa[h]);
                    sa[h] = __dp4a(b[h], x[k * 8 + i + 2*h].q[j+1], sa[h]);
                } else if (panel) {
                    stage[(1 + o) * 32] = a[h] | (b[h] << 4);
                } else {
                    out[group].codes[o] = __byte_perm(a[h], b[h], 0x6420) | (__byte_perm(a[h], b[h], 0x7531) << 4);
                }
            }
        }
        if (dot) {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float2 a = __half22float2(x[k * 8 + i + 2*h].ds);
                acc += a.x * sa[h] + mo.y * a.y;
            }
        }
    }
    if (dot) { partial[g] = acc * mo.x; }
}

__global__ void reduce(const float * partial, int groups, float * y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0;
    for (int i = 0; i < groups; ++i) { v += partial[(row / 32 * groups + i) * 32 + row % 32]; }
    y[row] = v;
}

static void gemv(const u32 * packed, const activation * x, float * y, float * partial, int rows, int k, cudaStream_t stream) {
    decode<true><<<rows * (k / 256) / 128, 128, 0, stream>>>(packed, 0, x, k / 256, partial, nullptr);
    reduce<<<rows / 64, 64, 0, stream>>>(partial, k / 256, y);
}

template<bool panel = false>
static void unpack(const u32 * packed, block * out, int first, int count, int k, cudaStream_t stream) {
    decode<false, panel><<<count / 128, 128, 0, stream>>>(packed, first / 32, nullptr, k / 256, nullptr, out);
}

// A chunk contains a multiple of 128 groups. All offsets are relative to its first word.
static size_t encode(const block * src, u32 * dst, int count, u32 * cursor, int k) {
    int tiles = count / 32;
    CU(cudaMemcpy(cursor, &tiles, 4, cudaMemcpyHostToDevice));
    CU(cudaMemset(dst, 0, size_t(tiles) * (1 + header + max_words) * 4));
    pack<<<tiles, 256>>>(src, dst, cursor, k / 256);
    u32 n;
    CU(cudaMemcpy(&n, cursor, 4, cudaMemcpyDeviceToHost));
    return size_t(n) * 4;
}
}
