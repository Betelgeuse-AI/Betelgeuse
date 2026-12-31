// Offline MXFP4 -> IQ2 expert projection. One warp owns one 256-weight superblock.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <cstdio>

namespace {
constexpr int neighbors = 16;
constexpr int cells = 6561; // 3^8 unsigned magnitude vectors
constexpr unsigned mask = 0xffffffffu;

template<int N> __device__ uint64_t grid(int k) {
    if (N == 256) return iq2xxs_grid[k];
    if (N == 512) return iq2xs_grid[k];
    return iq2s_grid[k];
}

template<int N> __global__ void make_table(uint16_t * table) {
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cells) return;
    int v[8], cost[neighbors];
    int index = cell;
    for (int j = 0; j < 8; ++j) {
        int digit = index % 3;
        v[j] = digit == 0 ? 8 : digit == 1 ? 25 : 43;
        index /= 3;
    }
    for (int & c : cost) c = 0x7fffffff;
    for (int k = 0; k < N; ++k) {
        uint64_t g = grid<N>(k);
        int d = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int diff = v[j] - int((g >> (8*j)) & 255);
            d += diff*diff;
        }
        // Sort by distance and then grid index for deterministic tie breaking.
        int val = (d << 10) | k;
        #pragma unroll
        for (int j = 0; j < neighbors; ++j) {
            int old = cost[j];
            cost[j] = min(old, val);
            val = max(old, val);
        }
    }
    for (int j = 0; j < neighbors; ++j) table[cell*neighbors+j] = cost[j] & 1023;
}

template<int N> __global__ void encode(const uint8_t * src, const float * importance, uint8_t * dst,
                                       int blocks_per_row, int rows, const uint16_t * table) {
    constexpr int group = N == 256 ? 4 : 2;
    constexpr int bytes = N == 256 ? 66 : N == 512 ? 74 : 82;
    const int lane = threadIdx.x & 31;
    const int b = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int expert = b / (rows * blocks_per_row);
    const uint8_t * mx = src + (b*8 + lane/4)*17;
    const float scale = __uint_as_float(mx[0] < 2 ? 0x00200000u << mx[0] : unsigned(mx[0]-1) << 23);
    const float * imp = importance + (expert*blocks_per_row + b%blocks_per_row)*256 + lane*8;
    float x[8], w[8], energy = 0, peak = 0;
    unsigned signs = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int code = (mx[1 + (lane%2)*8 + j] >> ((lane%4)/2*4)) & 15;
        const float value = scale * kvalues_fp4[code];
        signs |= unsigned(value < 0) << j;
        x[j] = fabsf(value);
        energy += value*value;
        peak = fmaxf(peak, x[j]);
    }
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        energy += __shfl_xor_sync(mask, energy, step);
        if (step < group) peak = fmaxf(peak, __shfl_xor_sync(mask, peak, step));
    }
    int flip = 0;
    float least = 1e30f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        w[j] = imp[j] * sqrtf(energy / 256 + x[j]*x[j]);
        if (w[j]*x[j] < least) {
            flip = j;
            least = w[j]*x[j];
        }
    }
    if (N != 1024 && (__popc(signs) & 1)) {
        signs ^= 1u << flip;
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (flip == j) x[j] = -x[j];
    }
    float score = -1, best_scale = 0;
    int best = 0;
    // Search around the group maximum, then refit the scale by weighted least squares.
    for (int trial = 0; trial < 8; ++trial) {
        const float s = trial < 6 ? peak / (26 + trial*5) : best_scale;
        int cell = 0;
        #pragma unroll
        for (int j = 7; j >= 0; --j) cell = 3*cell + (x[j] > 16.5f*s) + (x[j] > 34.0f*s);
        float loss = 1e30f, dot = 0, norm = 0;
        int code = 0;
        for (int k = 0; k < neighbors; ++k) {
            int idx = table[cell*neighbors + k];
            uint64_t g = grid<N>(idx);
            float a = 0, c = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float q = (g >> (8*j)) & 255;
                float z = w[j]*q;
                a += z*x[j];
                c += z*q;
            }
            float err = s*c - 2*a;
            if (err < loss) {
                loss = err;
                code = idx;
                dot = a;
                norm = c;
            }
        }
        #pragma unroll
        for (int step = 1; step < group; step *= 2) {
            dot += __shfl_xor_sync(mask, dot, step);
            norm += __shfl_xor_sync(mask, norm, step);
        }
        float fit = norm > 0 ? fmaxf(0, dot / norm) : 0;
        if (fit*dot > score) {
            score = fit*dot;
            best_scale = fit;
            best = code;
        }
    }
    float max_scale = best_scale;
    #pragma unroll
    for (int step = group; step < 32; step *= 2) max_scale = fmaxf(max_scale, __shfl_xor_sync(mask, max_scale, step));
    uint8_t * out = dst + size_t(b)*bytes;
    if (lane == 0) *reinterpret_cast<half *>(out) = __float2half(max_scale * (4.0f / 15.5f));
    int l = max_scale > 0 ? min(15, int(15.5f * best_scale / max_scale)) : 0;
    int next_l = __shfl_xor_sync(mask, l, 2);
    if (N == 256) {
        out[2 + (lane/4)*8 + lane%4] = best;
        unsigned bits = (signs & 127) << (7*(lane%4));
        bits |= __shfl_xor_sync(mask, bits, 1);
        bits |= __shfl_xor_sync(mask, bits, 2);
        bits |= unsigned(l) << 28;
        out[6 + (lane/4)*8 + lane%4] = bits >> (8*(lane%4));
    } else {
        if (N == 512) {
            reinterpret_cast<uint16_t *>(out+2)[lane] = best | ((signs & 127) << 9);
        } else {
            out[2 + lane] = best;
            out[34 + lane] = signs;
            unsigned high = (best >> 8) << (2*(lane%4));
            high |= __shfl_xor_sync(mask, high, 1);
            high |= __shfl_xor_sync(mask, high, 2);
            if (lane%4 == 0) out[66 + lane/4] = high;
        }
        if (lane%4 == 0) out[bytes-8 + lane/4] = l | (next_l << 4);
    }
}
} // namespace

#define TRY(call) do { cudaError_t e = (call); if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); return 1; } } while (0)

extern "C" int encode_iq2(int n, const uint8_t * src, const float * imp, uint8_t * dst, int cols, int rows, int experts) {
    if ((n != 256 && n != 512 && n != 1024) || (cols != 4096 && cols != 768) || cols*int64_t(rows) != 4096*768 || experts < 1 || experts > 512) return 1;
    const int blocks = cols/256*rows*experts;
    const size_t in_bytes = size_t(blocks)*136;
    const size_t out_bytes = size_t(blocks)*(n == 256 ? 66 : n == 512 ? 74 : 82);
    uint8_t * x;
    uint8_t * y;
    float * w;
    uint16_t * table;
    TRY(cudaMalloc(&x, in_bytes));
    TRY(cudaMalloc(&y, out_bytes));
    TRY(cudaMalloc(&w, sizeof(float)*cols*experts));
    TRY(cudaMalloc(&table, cells*neighbors*sizeof(uint16_t)));
    TRY(cudaMemcpy(x, src, in_bytes, cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(w, imp, sizeof(float)*cols*experts, cudaMemcpyHostToDevice));
    #define ENCODE(N) if (n == N) { \
        make_table<N><<<(cells+127)/128, 128>>>(table); \
        encode<N><<<blocks/4, 128>>>(x, w, y, cols/256, rows, table); \
    }
    ENCODE(256)
    ENCODE(512)
    ENCODE(1024)
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(dst, y, out_bytes, cudaMemcpyDeviceToHost));
    TRY(cudaFree(table));
    TRY(cudaFree(w));
    TRY(cudaFree(y));
    TRY(cudaFree(x));
    return 0;
}
