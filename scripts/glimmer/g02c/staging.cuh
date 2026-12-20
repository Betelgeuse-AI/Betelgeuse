#pragma once
#include "grouped.cuh"

namespace pairs {
// The same nibble-interleaved panel as MMQ, but consumed by a single vector.
__global__ void panel_dot(const u32 * w, const activation * x, float * y, int kg) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = g & 31;
    int tile = g / 32;
    const u32 * data = w + tile * 1056 + lane;
    float2 mo = __half22float2(*reinterpret_cast<const half2 *>(data));
    float acc = 0;
#pragma unroll
    for (int sb = 0; sb < 8; ++sb) {
        int sum = 0;
        const activation & a = x[(tile % kg)*8 + sb];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            u32 v = data[(1 + sb*4 + j)*32];
            sum = __dp4a(int(v & 0x0f0f0f0f), a.q[2*j], sum);
            sum = __dp4a(int((v >> 4) & 0x0f0f0f0f), a.q[2*j+1], sum);
        }
        float2 ds = __half22float2(a.ds);
        acc += ds.x * sum + mo.y * ds.y;
    }
    y[g] = mo.x * acc;
}

// Test the cost of making a decoded panel visible to a separate consumer.
struct staging {
    cudaStream_t producer;
    cudaEvent_t start, ready[2], consumed[2];
    block * slots[2];
    int height;
    staging(int k, int rows) : height(rows) {
        CU(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
        CU(cudaEventCreateWithFlags(&start, cudaEventDisableTiming));
        for (int i = 0; i < 2; ++i) {
            CU(cudaMalloc(&slots[i], sizeof(block)*height*(k/256)));
            CU(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming));
            CU(cudaEventCreateWithFlags(&consumed[i], cudaEventDisableTiming));
        }
    }
    ~staging() {
        for (int i = 0; i < 2; ++i) {
            CU(cudaFree(slots[i]));
            CU(cudaEventDestroy(ready[i]));
            CU(cudaEventDestroy(consumed[i]));
        }
        CU(cudaEventDestroy(start));
        CU(cudaStreamDestroy(producer));
    }
    void run(const u32 * packed, const block * pinned, const void * x, float * y, float * partial, int rows, int k, int b, bool overlap) {
        const int kg = k / 256;
        cudaStream_t prod = overlap ? producer : nullptr;
        if (overlap) {
            CU(cudaEventRecord(start));
            CU(cudaStreamWaitEvent(prod, start));
        }
        for (int i = 0; i < rows; i += height) {
            const int index = (i / height) % 2;
            int n = std::min(height, rows-i);
            block * panel = slots[index];
            if (overlap && i >= height*2) { CU(cudaStreamWaitEvent(prod, consumed[index])); }
            if (pinned) {
                CU(cudaMemcpyAsync(panel, pinned + i*kg, sizeof(block)*n*kg, cudaMemcpyHostToDevice, prod));
            } else {
                unpack<true>(packed, panel, i*kg, n*kg, k, prod);
            }
            if (overlap) {
                CU(cudaEventRecord(ready[index], prod));
                CU(cudaStreamWaitEvent(nullptr, ready[index]));
            }
            if (b == 1) {
                panel_dot<<<n*kg / 128, 128>>>(reinterpret_cast<const u32 *>(panel), static_cast<const activation *>(x), partial + i*kg, kg);
            } else {
                group_mm<false>(panel, static_cast<const uint4 *>(x), y + i, k, n, b, rows, 0);
            }
            if (overlap) { CU(cudaEventRecord(consumed[index])); }
        }
        if (b == 1) { reduce<<<rows/64,64>>>(partial, kg, y); }
    }
};
}
