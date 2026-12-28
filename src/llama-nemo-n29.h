#pragma once

#include "ggml-cuda-n29.h"
#include "llama-nemochonk-trace.h"

#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

// The pager stream owns the packed scratch pair. SSD landing pages always remain NNS1.
struct llama_nemo_n29 {
    static constexpr size_t raw = BEL_NEMO_EXPERT_BYTES / 2;
    const ggml_cuda_n29 * api = nullptr;
    cudaStream_t stream = nullptr;
    char * gpu[2]{};
    char * tmp = nullptr;
    const uint8_t ** slots = nullptr;
    const uint8_t ** addresses = nullptr;
    std::vector<int> backing;
    std::vector<uint8_t> pinned;
    std::vector<std::pair<int, int>> arrivals;
    size_t packs = 0, promotions = 0, loans = 0, ssd_loans = 0;

    static void check(cudaError_t rc) {
        if (rc != cudaSuccess) GGML_ABORT("N29: %s", cudaGetErrorString(rc));
    }

    void init(const ggml_cuda_n29 * codec, cudaStream_t st, char * up, char * down, int g, int h, size_t offset, size_t stride, void * dev) {
        if (!codec) throw std::runtime_error("N29 requires CUDA codec support");
        api = codec;
        stream = st;
        gpu[0] = up;
        gpu[1] = down;
        check(cudaMallocHost(reinterpret_cast<void **>(&addresses), h * sizeof(*addresses)));
        for (int i = 0; i < h; ++i) {
            addresses[i] = static_cast<const uint8_t *>(dev) + offset + i * stride + ggml_cuda_n29::up;
        }
        backing.assign(g, -1);
        pinned.resize(h);
        check(cudaMalloc(reinterpret_cast<void **>(&tmp), ggml_cuda_n29::pair));
        check(cudaMalloc(reinterpret_cast<void **>(&slots), g * sizeof(*slots)));
        reset();
        if (!api->bind(down, slots)) throw std::runtime_error("N29 requires exclusive GPU ownership");
    }

    ~llama_nemo_n29() {
        if (api) api->bind(gpu[1], nullptr);
        if (slots) cudaFree(slots);
        if (tmp) cudaFree(tmp);
        if (addresses) cudaFreeHost(addresses);
        fprintf(stderr, "n29[teardown]: gpu=%zu host=%zu pair=%zu packs=%zu promotions=%zu mapped=%zu ssd_loans=%zu partial=%zu\n",
                backing.size(), pinned.size(), ggml_cuda_n29::pair, packs, promotions, loans, ssd_loans, size_t(std::count(pinned.begin(), pinned.end(), 1)));
        if (samples) {
            fprintf(stderr, "n29[residency]: plans=%zu unique=%.3f loans=%.3f partial=%.3f\n", samples, double(unique)/samples, double(duplicates)/samples, double(partial)/samples);
        }
    }

    size_t samples = 0, unique = 0, duplicates = 0, partial = 0;

    void observe(size_t gpu_used, size_t host_used, size_t copies) {
        ++samples;
        unique += gpu_used + host_used - copies;
        duplicates += copies;
        partial += std::count(pinned.begin(), pinned.end(), 1);
    }

    void reset() {
        std::fill(pinned.begin(), pinned.end(), 0);
        std::fill(backing.begin(), backing.end(), -1);
        check(cudaMemsetAsync(slots, 0, backing.size() * sizeof(*slots), stream));
        check(cudaStreamSynchronize(stream));
    }

    void save(int g, char * dest) {
        api->pack(gpu[0] + g * raw, gpu[1] + g * raw, tmp, stream);
        check(cudaMemcpyAsync(dest, tmp, ggml_cuda_n29::pair, cudaMemcpyDeviceToHost, stream));
        ++packs;
    }

    void release(int g) {
        const int h = backing[g];
        if (h < 0) return;
        pinned[h] = 0;
        backing[g] = -1;
        check(cudaMemsetAsync(slots + g, 0, sizeof(*slots), stream));
    }

    void load(int g, int h, char * src, bool borrow) {
        const size_t bytes = borrow ? ggml_cuda_n29::up : ggml_cuda_n29::pair;
        check(cudaMemcpyAsync(tmp, src, bytes, cudaMemcpyHostToDevice, stream));
        api->unpack(gpu[0] + g * raw, borrow ? nullptr : gpu[1] + g * raw, tmp, stream);
        if (borrow) {
            check(cudaMemcpyAsync(slots + g, addresses + h, sizeof(*slots), cudaMemcpyHostToDevice, stream));
            backing[g] = h;
            pinned[h] = 1;
            ++loans;
        } else {
            ++promotions;
        }
    }

    // Multi-token prompt kernels need every down column, even in borrowed slots.
    void restore(const std::vector<char *> & landing, int first) {
        bool any = false;
        for (size_t g = 0; g < backing.size(); ++g) {
            const int h = backing[g];
            if (h < 0) continue;
            check(cudaMemcpyAsync(tmp + ggml_cuda_n29::up, landing[first + h] + ggml_cuda_n29::up, ggml_cuda_n29::down, cudaMemcpyHostToDevice, stream));
            api->unpack(nullptr, gpu[1] + g * raw, tmp, stream);
            release(g);
            any = true;
        }
        if (any) check(cudaStreamSynchronize(stream));
    }
};
