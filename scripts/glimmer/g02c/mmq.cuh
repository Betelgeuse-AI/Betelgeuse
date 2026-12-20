#pragma once
#include "pairs.cuh"

namespace pairs {
// A panel is [32-row tile, K group, 33 words, row]. Keep the half offset separate until accumulation.
template<int width>
__global__ void mmq(const u32 * w, const activation * x, float * y, int k, int rows, int batch, int stride) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 32;
    int col = (blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32) * width;
    if (col >= batch) { return; }
    float sum[2][width / 8][4] = {};
    const int kg = k / 256;
    const int arow = lane >> 2;
    const int bcol = (lane & 3) * 2;
    for (int g = 0; g < kg; ++g) {
        const u32 * tile = w + (blockIdx.x * kg + g) * 1056;
        float2 meta[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            meta[r] = __half22float2(reinterpret_cast<const half2 *>(tile)[arow + 8*r]);
        }
#pragma unroll 2
        for (int sb = 0; sb < 8; ++sb) {
            const u32 * pw = tile + (1 + 4 * sb + (lane >> 3)) * 32;
            u32 av[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                u32 word = pw[r*8 + (lane & 7)];
                // Coalesced groups of 8 rows are needed by each MMA operand.
                av[r] = __shfl_sync(~0u, word, (lane & 3)*8 + arow);
            }
#pragma unroll
            for (int c = 0; c < width / 8; ++c) {
                int bx = min(batch - 1, col + 8*c + arow);
                const activation & act = x[(bx * kg + g) * 8 + sb];
                int lo = act.q[bcol], hi = act.q[bcol + 1];
                float2 ds[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int j = min(batch - 1, col + 8*c + bcol + h);
                    ds[h] = __half22float2(x[(j * kg + g)*8 + sb].ds);
                }
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    int d[4];
                    u32 v = av[2*a], u = av[2*a+1];
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
                        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                        : "r"(v & 0x0f0f0f0f), "r"(u & 0x0f0f0f0f), "r"((v >> 4) & 0x0f0f0f0f), "r"((u >> 4) & 0x0f0f0f0f), "r"(lo), "r"(hi));
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 mo = meta[2*a + i/2];
                        float2 ac = ds[i%2];
                        sum[a][c][i] += mo.x * (ac.x * d[i] + mo.y * ac.y);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int a = 0; a < 2; ++a) {
#pragma unroll
        for (int c = 0; c < width/8; ++c) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int j = col + c*8 + bcol + i%2;
                if (j < batch) { y[j * stride + row + a*16 + arow + (i/2)*8] = sum[a][c][i]; }
            }
        }
    }
}

static void gemm(const block * panel, const activation * q, float * y, int k, int rows, int batch, int stride, cudaStream_t stream) {
    mmq<32><<<dim3(rows / 32, (batch + 127) / 128), 128, 0, stream>>>(reinterpret_cast<const u32 *>(panel), q, y, k, rows, batch, stride);
}
}
