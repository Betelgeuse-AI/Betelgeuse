#pragma once

#include "ggml-cuda-n29.h"

#include <atomic>

static __device__ unsigned n29_min(unsigned e) {
#pragma unroll
    for (int d = 16; d; d /= 2) e = min(e, __shfl_xor_sync(0xffffffff, e, d));
    return e;
}

// One warp owns a whole row. A different scale distribution must not silently truncate.
template<bool pack>
static __global__ void n29_up(block_mxfp4 * raw, uint8_t * packed) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    const int lane = threadIdx.x;
    const int i = row * 24 + lane;
    auto * codes = (uint4 *) packed;
    auto * base = packed + ggml_cuda_n29::codes;
    auto * delta = base + 4096 + row * 6;
    if (pack) {
        const unsigned e = lane < 24 ? raw[i].e : 255;
        const unsigned lo = n29_min(e);
        if (lane < 24 && e - lo > 3) asm("trap;");
        if (!lane) base[row] = lo;
        const unsigned a = __ballot_sync(0xffffffff, (e - lo) & 1);
        const unsigned b = __ballot_sync(0xffffffff, (e - lo) & 2);
        if (lane < 3) {
            delta[lane] = a >> (lane * 8);
            delta[3 + lane] = b >> (lane * 8);
        }
        if (lane < 24) memcpy(codes + i, raw[i].qs, 16);
    } else if (lane < 24) {
        const int shift = lane & 7;
        raw[i].e = base[row] + ((delta[lane / 8] >> shift) & 1) + 2 * ((delta[3 + lane / 8] >> shift) & 1);
        memcpy(raw[i].qs, codes + i, 16);
    }
}

template<bool direct>
static __global__ void n29_pack_down(const block_mxfp4 * raw, uint8_t * packed) {
    const int b = blockIdx.x;
    const int row = blockIdx.y * 32 + threadIdx.x;
    const int lane = threadIdx.x;
    const auto & x = raw[row * 128 + b];
    const unsigned lo = n29_min(x.e);
    const unsigned diff = x.e - lo;
    if (diff > 15) asm("trap;");
    const int group = direct ? blockIdx.y * 128 + b : b * 24 + blockIdx.y;
    auto * scale = packed + ggml_cuda_n29::codes;
    if (!lane) scale[group] = lo;
    const unsigned other = __shfl_xor_sync(0xffffffff, diff, 1);
    if (direct) {
        if (!(lane & 1)) scale[3072 + (row / 2) * 128 + b] = diff | (other << 4);
        memcpy((uint4 *) packed + row * 128 + b, x.qs, 16);
        return;
    }
    if (!(lane & 1)) scale[3072 + group * 16 + lane / 2] = diff | (other << 4);

    __shared__ uint8_t rows[32][16];
    memcpy(rows[lane], x.qs, 16);
    __syncwarp();
    uint4 out{};
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        ((uint32_t *) &out)[i / 8] |= uint32_t((rows[i][lane & 15] >> (lane < 16 ? 0 : 4)) & 15) << (4 * (i % 8));
    }
    ((uint4 *) packed)[(b * 32 + lane) * 24 + blockIdx.y] = out;
}

// A warp reads one aligned 128-byte sector of a selected column. Keep all scales, including for zero dot products.
template<bool sparse>
static __global__ void n29_down(block_mxfp4 * raw, const uint8_t * packed, const uint8_t * const * slots,
                               const int32_t * ids, const block_q8_1 * y) {
    const int ch = blockIdx.z;
    if (sparse) {
        const int slot = ids[ch];
        if (slot < 0 || !(packed = slots[slot])) return;
        raw += size_t(slot) * 768 * 128;
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    const int row = blockIdx.y * 256 + threadIdx.x;
    const int first = blockIdx.x * 4;
    __shared__ uint32_t tile[128][32];
    __shared__ uint32_t rows[256][17];
#pragma unroll
    for (int c = warp; c < 128; c += 8) {
        const int b = first + c / 32;
        const bool active = !sparse || y[ch * 128 + b].qs[c % 32] != 0;
        const int idx = (first * 32 + c) * 96 + blockIdx.y * 32 + lane;
        tile[c][lane] = active ? ((const uint32_t *) packed)[idx] : 0;
    }
    __syncthreads();
    const auto * scale = packed + ggml_cuda_n29::codes;
    const int shift = (row & 7) * 4;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int group = (first + k) * 24 + row / 32;
        auto * x = (block_mxfp4 *) rows[threadIdx.x] + k;
        x->e = scale[group] + ((scale[3072 + group * 16 + lane / 2] >> (4 * (lane & 1))) & 15);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int i = threadIdx.x / 8;
            x->qs[j] = ((tile[k * 32 + j][i] >> shift) & 15) | ((tile[k * 32 + j + 16][i] >> shift) << 4);
        }
    }
    __syncthreads();
    // Flush four adjacent 17-byte blocks per row instead of 17 strided byte stores.
    for (int i = threadIdx.x; i < 256 * 17; i += 256) {
        const int r = i / 17;
        ((uint32_t *) (raw + (blockIdx.y * 256 + r) * 128 + first))[i % 17] = rows[r][i % 17];
    }
}

// NB35 keeps the codes and exponent differences in dot-product order.
static __device__ __forceinline__ uint8_t n35_exponent(const uint8_t * scale, int i, bool up) {
    if (up) {
        const int row = i / 24;
        const int lane = i % 24;
        const uint8_t * bits = scale + 4096 + row * 6 + lane / 8;
        return scale[row] + ((bits[0] >> (lane & 7)) & 1) + 2 * ((bits[3] >> (lane & 7)) & 1);
    }
    const int row = i / 128;
    const int b = i % 128;
    return scale[(row / 32) * 128 + b] + ((scale[3072 + (row / 2) * 128 + b] >> (4 * (row & 1))) & 15);
}

static __global__ void n35_expand_down(block_mxfp4 * raw, const uint8_t * packed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    raw[i].e = n35_exponent(packed + ggml_cuda_n29::codes, i, false);
    memcpy(raw[i].qs, (const uint4 *) packed + i, 16);
}

static std::atomic<void *> n35_up_bank{nullptr};
static std::atomic<void *> n29_bank{nullptr};
static const uint8_t ** n29_slots = nullptr;

extern "C" const ggml_cuda_n29 * ggml_cuda_n29_get();
extern "C" const ggml_cuda_n29 * ggml_cuda_n29_get() {
    static const ggml_cuda_n29 api = {
        [](void * up, void * down, void * pair, void * st) {
            n29_up<true><<<1024, dim3(32, 4), 0, (cudaStream_t) st>>>((block_mxfp4 *) up, (uint8_t *) pair);
            n29_pack_down<false><<<dim3(128, 24), 32, 0, (cudaStream_t) st>>>((block_mxfp4 *) down, (uint8_t *) pair + ggml_cuda_n29::up);
        },
        [](void * up, void * down, void * pair, void * st) {
            if (up) n29_up<false><<<1024, dim3(32, 4), 0, (cudaStream_t) st>>>((block_mxfp4 *) up, (uint8_t *) pair);
            if (down) n29_down<false><<<dim3(32, 3), 256, 0, (cudaStream_t) st>>>((block_mxfp4 *) down, (uint8_t *) pair + ggml_cuda_n29::up, nullptr, nullptr, nullptr);
        },
        [](void * bank, const uint8_t ** slots, void * compact_up) {
            if (slots) {
                if (n29_bank.load()) return false;
                n29_slots = slots;
                n35_up_bank.store(compact_up);
                n29_bank.store(bank);
            } else if (bank == n29_bank.load()) {
                n29_bank.store(nullptr);
                n35_up_bank.store(nullptr);
            }
            return true;
        },
        [](void * up, void * down, void * pair, void * st) {
            n29_up<true><<<1024, dim3(32, 4), 0, (cudaStream_t) st>>>((block_mxfp4 *) up, (uint8_t *) pair);
            n29_pack_down<true><<<dim3(128, 24), 32, 0, (cudaStream_t) st>>>((block_mxfp4 *) down, (uint8_t *) pair + ggml_cuda_n29::up);
        },
        [](void * up, void * down, void * pair, void * st) {
            n29_up<false><<<1024, dim3(32, 4), 0, (cudaStream_t) st>>>((block_mxfp4 *) up, (uint8_t *) pair);
            n35_expand_down<<<384, 256, 0, (cudaStream_t) st>>>((block_mxfp4 *) down, (uint8_t *) pair + ggml_cuda_n29::up);
        },
    };
    return &api;
}
