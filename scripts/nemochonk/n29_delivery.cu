// Standalone SM86 audit. Use a private NNS1 file, N27A captures and an idle GPU.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <nvml.h>

#include <algorithm>
#include <array>
#ifdef NDEBUG
#error "This diagnostic requires assertions"
#endif
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

struct block_q8_1 { half2 ds; int8_t qs[32]; };
struct block_mxfp4 { uint8_t e, qs[16]; };
#include "n28-sparse.cuh"
#include "n29.cuh"

constexpr size_t proj = 1671168;
constexpr int k = 10;
constexpr int layers = 28;
static nvmlDevice_t gpu;

static void ck(cudaError_t rc) {
    if (rc != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(rc));
        exit(1);
    }
}

static std::array<unsigned, 2> counts() {
    nvmlFieldValue_t f[2]{};
    f[0].fieldId = NVML_FI_DEV_PCIE_COUNT_RX_BYTES;
    f[1].fieldId = NVML_FI_DEV_PCIE_COUNT_TX_BYTES;
    assert(nvmlDeviceGetFieldValues(gpu, 2, f) == NVML_SUCCESS);
    for (auto x : f) assert(x.nvmlReturn == NVML_SUCCESS && x.valueType == NVML_VALUE_TYPE_UNSIGNED_INT);
    return { f[0].value.uiVal, f[1].value.uiVal };
}

template<class F>
static void measure(const char * name, F fn) {
    constexpr int reps = 5; // A dense sweep stays below 2^32 bytes.
    fn(0);
    ck(cudaDeviceSynchronize());
    const auto a = counts();
    const auto t = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        for (int l = 0; l < layers; ++l) fn(l);
    }
    ck(cudaDeviceSynchronize());
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
    const auto b = counts();
    const double n = layers * reps;
    printf("%s rx=%.0f tx=%.0f us=%.2f\n", name, (b[0] - a[0])/n, (b[1] - a[1])/n, us/n);
}

static __global__ void compare(const unsigned * a, const unsigned * b, unsigned * bad) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (a[i] != b[i]) atomicExch(bad, 1u);
}

int main(int argc, char ** argv) {
    assert(argc >= 3 && nvmlInit_v2() == NVML_SUCCESS && nvmlDeviceGetHandleByIndex_v2(0, &gpu) == NVML_SUCCESS);
    const int fd = open(argv[1], O_RDONLY | O_DIRECT);
    alignas(4096) uint8_t header[4096];
    assert(pread(fd, header, 4096, 0) == 4096 && !memcmp(header, "NNS1", 4));
    const auto * api = ggml_cuda_n29_get();
    uint8_t * buf, * src, * tmp, * dst, * mapped, * cols;
    ck(cudaMallocHost(&buf, k * 2 * proj));
    ck(cudaMalloc(&src, k * 2 * proj));
    ck(cudaMalloc(&dst, k * 2 * proj));
    ck(cudaMalloc(&tmp, k * api->pair));
    ck(cudaHostAlloc(&mapped, k * api->pair, cudaHostAllocMapped));
    ck(cudaHostAlloc(&cols, k * proj, cudaHostAllocMapped));
    const uint8_t ** slots;
    int * ids;
    ck(cudaMalloc(&slots, k * sizeof(*slots)));
    ck(cudaMalloc(&ids, k * sizeof(int)));
    n28_exp_desc * desc;
    ck(cudaMalloc(&desc, k * sizeof(*desc)));
    float * result;
    ck(cudaMalloc(&result, k * 768 * sizeof(float)));
    const bool all = !strcmp(argv[2], "--all");
    const int pairs = all ? 28 * 512 : k;
    // Compare the entire reconstructed bank on device; only an error flag returns to the CPU.
    unsigned * bad;
    ck(cudaMalloc(&bad, sizeof(unsigned)));
    ck(cudaMemset(bad, 0, sizeof(unsigned)));
    for (int first = 0; first < pairs; first += k) {
        const size_t n = std::min(k, pairs - first) * 2 * proj;
        assert(pread(fd, buf, n, 4096 + size_t(first) * 2 * proj) == ssize_t(n));
        ck(cudaMemcpy(src, buf, n, cudaMemcpyHostToDevice));
        for (int i = 0; i < k && first + i < pairs; ++i) {
            auto * in = src + 2 * i * proj;
            auto * out = dst + 2 * i * proj;
            api->pack(in, in + proj, tmp + i * api->pair, nullptr);
            api->unpack(out, out + proj, tmp + i * api->pair, nullptr);
        }
        compare<<<n / 1024, 256>>>((const unsigned *) src, (const unsigned *) dst, bad);
        ck(cudaDeviceSynchronize());
    }
    close(fd);
    unsigned mismatch;
    ck(cudaMemcpy(&mismatch, bad, 4, cudaMemcpyDeviceToHost));
    printf("roundtrip pairs=%d bytes=%zu mismatch=%u\n", pairs, pairs * 2 * proj, mismatch);
    assert(mismatch == 0);
    if (all) return 0;
    ck(cudaMemcpy(mapped, tmp, k * api->pair, cudaMemcpyDeviceToHost));
    for (int i = 0; i < k; ++i) {
        n28_k_raw_to_col<<<dim3(128, 24), 32>>>((block_mxfp4 *) (src + (2 * i + 1) * proj), dst + i * proj);
        n28_exp_desc d{nullptr, cols + i * proj, 0, 1, 1, 0};
        ck(cudaMemcpy(desc + i, &d, sizeof(d), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(ids + i, &i, sizeof(i), cudaMemcpyHostToDevice));
        const uint8_t * ptr = mapped + i * api->pair + api->up;
        ck(cudaMemcpy(slots + i, &ptr, sizeof(ptr), cudaMemcpyHostToDevice));
    }
    ck(cudaMemcpy(cols, dst, k * proj, cudaMemcpyDeviceToHost));
    measure("dma", [&](int) { ck(cudaMemcpyAsync(dst, cols, k * proj, cudaMemcpyHostToDevice)); });
    block_q8_1 * y;
    std::vector<block_q8_1> masks(layers * k * 128);
    ck(cudaMalloc(&y, masks.size() * sizeof(*y)));
    for (int a = 2; a < argc; ++a) {
        FILE * f = fopen(argv[a], "rb");
        uint32_t hdr[8];
        assert(f && fread(hdr, 32, 1, f) == 1 && !memcmp(hdr, "N27A", 4) && hdr[2] == 10312);
        int live = 0;
        for (int l = 0; l < layers; ++l) {
            uint8_t r[10312];
            assert(fread(r, sizeof(r), 1, f) == 1);
            for (int i = 0; i < k * 4096; ++i) {
                auto & q = masks[l * k * 128 + i / 32];
                q.ds = __floats2half2_rn(1, 0);
                live += q.qs[i % 32] = (r[72 + 5120 + i / 8] >> (i % 8)) & 1;
            }
        }
        fclose(f);
        ck(cudaMemcpy(y, masks.data(), masks.size() * sizeof(*y), cudaMemcpyHostToDevice));
        printf("mask=%d columns=%.1f code_bytes=%.0f\n", a - 2, live / 28., live * 384. / 28);
        measure("K15", [&](int l) {
            n28_k_wdown_col_exact_ptrs<16, 32, false><<<dim3(3, k), dim3(32, 16)>>>(desc, y + l * k * 128, result);
        });
        measure("N29", [&](int l) {
            n29_down<true><<<dim3(32, 3, k), 256>>>((block_mxfp4 *) dst, nullptr, slots, ids, y + l * k * 128);
        });
    }
}
