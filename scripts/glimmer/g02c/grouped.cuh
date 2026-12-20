#pragma once
#include "pairs.cuh"

namespace pairs {
// The workspace holds [group, 4, token, 4] vectors followed by [group, token] scale and sum.
static_assert(16*sizeof(uint4) + sizeof(float2) <= 8*sizeof(activation));

template<bool split>
__global__ void quantize_groups(const float * src, uint4 * dst, int count, int kg) {
    const int lane = threadIdx.x & 31;
    const int id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (id >= count) { return; }
    auto * input = reinterpret_cast<const float4 *>(src) + id * 64;
    float4 a = input[lane*2], b = input[lane*2+1];
    float vmax = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vmax = fmaxf(vmax, fabsf(reinterpret_cast<float *>(&a)[i]));
        vmax = fmaxf(vmax, fabsf(reinterpret_cast<float *>(&b)[i]));
    }
    for (int i = 16; i; i >>= 1) { vmax = fmaxf(vmax, __shfl_xor_sync(~0u, vmax, i)); }
    float inv = vmax > 0 ? 127.f / vmax : 0.f;
    int acc = 0;
    u32 lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int x = __float2int_rn(reinterpret_cast<float *>(&a)[i] * inv);
        int y = __float2int_rn(reinterpret_cast<float *>(&b)[i] * inv);
        acc += x + y;
        lo |= (x & 255u) << (i*8);
        hi |= (y & 255u) << (i*8);
    }
    int sum = __reduce_add_sync(~0u, acc);
    u32 l = split ? (lo & 0x0f0f0f0f) | ((hi & 0x0f0f0f0f) << 4) : lo;
    u32 h = split ? ((lo >> 4) & 0x0f0f0f0f) | (hi & 0xf0f0f0f0) : hi;
    u32 l2 = __shfl_down_sync(~0u, l, 4), h2 = __shfl_down_sync(~0u, h, 4);
    int group = id % kg;
    int token = id / kg;
    int n = count / kg;
    uint4 * packed = dst;
    if (!(lane & 4)) { packed[(group*4 + lane/8)*n*4 + token*4 + lane%4] = make_uint4(l,h,l2,h2); }
    if (lane == 0) {
        reinterpret_cast<float2 *>(packed + 16*count)[group*n + token] = make_float2(vmax/127.f, sum);
    }
}

#define GROUP_MMA(types, d, a, b, c, e, f, g) \
    asm("mma.sync.aligned.m16n8" types " {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) \
        : "r"(a), "r"(b), "r"(c), "r"(e), "r"(f), "r"(g))

template<bool split, int width>
__global__ void grouped(const u32 * w, const uint4 * x, float * y, int kg, int batch, int stride) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 32;
    int col = (blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32) * width;
    if (col >= batch) { return; }
    constexpr int nc = width / 8;
    float sum[2][nc][4] = {};
    const int ar = lane >> 2, sub = lane & 3;
    const u32 mask = 0x0f0f0f0f;
    for (int g = 0; g < kg; ++g) {
        const u32 * tile = w + (blockIdx.x * kg + g) * 1056;
        int d[2][nc][4] = {}, high[2][nc][4] = {};
#pragma unroll 2
        for (int sb = 0; sb < 4; ++sb) {
            u32 av[8];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    av[h*4+r] = tile[(1 + 8*sb + h*4 + sub)*32 + r*8 + ar];
                }
            }
#pragma unroll
            for (int c = 0; c < nc; ++c) {
                int bx = min(batch - 1, col + 8*c + ar);
                uint4 b = x[(g*4 + sb)*batch*4 + bx*4 + sub];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    u32 v = av[2*a], u = av[2*a+1], v2 = av[2*a+4], u2 = av[2*a+5];
                    // Signed Q8 = unsigned low nibble + 16 * signed high nibble.
                    if (split) {
                        GROUP_MMA("k64.row.col.s32.u4.u4.s32", d[a][c], v, u, v2, u2, b.x, b.z);
                        GROUP_MMA("k64.row.col.s32.u4.s4.s32", high[a][c], v, u, v2, u2, b.y, b.w);
                    } else {
                        GROUP_MMA("k32.row.col.s32.s8.s8.s32", d[a][c], v & mask, u & mask, (v >> 4) & mask, (u >> 4) & mask, b.x, b.y);
                        GROUP_MMA("k32.row.col.s32.s8.s8.s32", d[a][c], v2 & mask, u2 & mask, (v2 >> 4) & mask, (u2 >> 4) & mask, b.z, b.w);
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < nc; ++c) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int bx = min(batch - 1, col + 8*c + 2*sub + i%2);
                float2 act = reinterpret_cast<const float2 *>(x + 16*kg*batch)[g*batch + bx];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    float2 mo = __half22float2(reinterpret_cast<const half2 *>(tile)[ar+16*a+(i/2)*8]);
                    int dot = d[a][c][i] + 16*high[a][c][i];
                    sum[a][c][i] += mo.x * act.x * (dot + mo.y * act.y);
                }
            }
        }
    }
#pragma unroll
    for (int a = 0; a < 2; ++a) {
#pragma unroll
        for (int c = 0; c < nc; ++c) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int j = col + c*8 + 2*sub + i%2;
                if (j < batch) { y[j * stride + row + a*16 + ar + (i/2)*8] = sum[a][c][i]; }
            }
        }
    }
}
#undef GROUP_MMA

template<bool split, int width = 32>
static void group_mm(const block * panel, const uint4 * q, float * y, int k, int rows, int batch, int stride, cudaStream_t stream) {
    grouped<split, width><<<dim3(rows / 32, (batch + 4*width - 1) / (4*width)), 128, 0, stream>>>(reinterpret_cast<const u32 *>(panel), q, y, k/256, batch, stride);
}
}
