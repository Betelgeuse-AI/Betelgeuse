#pragma once

#include "ggml-cuda-n29.h"
#include "llama-nemochonk-trace.h"

#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

// The pager stream owns the packed scratch pair.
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
    bool rows = false;
    bool compact = false;
    bool sparse_down = false;
    void (*pack_col_fn)(void *, const void *, void *) = nullptr;
    void (*unpack_col_fn)(void *, const void *, void *) = nullptr;
    void (*set_sparse_fn)(int) = nullptr;
    size_t packs = 0, promotions = 0, loans = 0, ssd_loans = 0;

    void set_col_ops(void (*pack_fn)(void *, const void *, void *),
                     void (*unpack_fn)(void *, const void *, void *),
                     void (*set_fn)(int), bool on) {
        pack_col_fn = pack_fn;
        unpack_col_fn = unpack_fn;
        set_sparse_fn = set_fn;
        sparse_down = on && pack_fn && unpack_fn;
        if (set_sparse_fn) set_sparse_fn(sparse_down ? 1 : 0);
    }

    void pack_col(const void * src_nb35, void * dst_col) const {
        pack_col_fn(stream, src_nb35, dst_col);
    }

    void unpack_col(const void * src_col, void * dst_nb35) const {
        unpack_col_fn(stream, src_col, dst_nb35);
    }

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
        if (!api->bind(down, slots, rows ? up : nullptr)) throw std::runtime_error("N29 requires exclusive GPU ownership");
    }

    ~llama_nemo_n29() {
        if (set_sparse_fn) set_sparse_fn(0);
        if (api) api->bind(gpu[1], nullptr, nullptr);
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
        compact = rows;
        std::fill(pinned.begin(), pinned.end(), 0);
        std::fill(backing.begin(), backing.end(), -1);
        check(cudaMemsetAsync(slots, 0, backing.size() * sizeof(*slots), stream));
        check(cudaStreamSynchronize(stream));
    }

    void copy_rows(int g, char * pair, cudaMemcpyKind kind) {
        for (int i = 0; i < 2; ++i) {
            char * bank = gpu[i] + g * raw;
            char * data = pair + (i ? ggml_cuda_n29::up : 0);
            const size_t bytes = i ? ggml_cuda_n29::down : ggml_cuda_n29::up;
            if (kind == cudaMemcpyHostToDevice) {
                if (i == 1 && sparse_down && compact) {
                    check(cudaMemcpyAsync(tmp + ggml_cuda_n29::up, data, bytes, kind, stream));
                    pack_col(tmp + ggml_cuda_n29::up, bank);
                } else {
                    check(cudaMemcpyAsync(bank, data, bytes, kind, stream));
                }
            } else {
                if (i == 1 && sparse_down && compact) {
                    unpack_col(bank, tmp + ggml_cuda_n29::up);
                    check(cudaMemcpyAsync(data, tmp + ggml_cuda_n29::up, bytes, kind, stream));
                } else {
                    check(cudaMemcpyAsync(data, bank, bytes, kind, stream));
                }
            }
        }
    }

    // Multi-token kernels use native banks. Change format only at a batch boundary.
    void set_decode(const std::vector<int32_t> & previous, bool decode) {
        if (decode == compact) return;
        for (size_t g = 0; g < previous.size(); ++g) {
            if (previous[g] < 0) continue;
            char * up = gpu[0] + g * raw;
            char * down = gpu[1] + g * raw;
            if (decode) {
                api->pack_rows(up, down, tmp, stream);
                check(cudaMemcpyAsync(up, tmp, ggml_cuda_n29::up, cudaMemcpyDeviceToDevice, stream));
                if (sparse_down) {
                    pack_col(tmp + ggml_cuda_n29::up, down);
                } else {
                    check(cudaMemcpyAsync(down, tmp + ggml_cuda_n29::up, ggml_cuda_n29::down, cudaMemcpyDeviceToDevice, stream));
                }
            } else {
                check(cudaMemcpyAsync(tmp, up, ggml_cuda_n29::up, cudaMemcpyDeviceToDevice, stream));
                if (sparse_down) {
                    unpack_col(down, tmp + ggml_cuda_n29::up);
                } else {
                    check(cudaMemcpyAsync(tmp + ggml_cuda_n29::up, down, ggml_cuda_n29::down, cudaMemcpyDeviceToDevice, stream));
                }
                api->unpack_rows(up, down, tmp, stream);
            }
        }
        check(cudaStreamSynchronize(stream));
        compact = decode;
    }

    void save(int g, char * dest) {
        if (compact) {
            copy_rows(g, dest, cudaMemcpyDeviceToHost);
            return;
        }
        (rows ? api->pack_rows : api->pack)(gpu[0] + g * raw, gpu[1] + g * raw, tmp, stream);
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
        if (rows) {
            if (compact) {
                copy_rows(g, src, cudaMemcpyHostToDevice);
            } else {
                check(cudaMemcpyAsync(tmp, src, ggml_cuda_n29::pair, cudaMemcpyHostToDevice, stream));
                api->unpack_rows(gpu[0] + g * raw, gpu[1] + g * raw, tmp, stream);
            }
            ++promotions;
            return;
        }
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
