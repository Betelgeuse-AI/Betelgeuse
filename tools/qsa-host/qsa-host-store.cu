#include "qsa-host-store.h"
#include "ggml.h"
#include "../../ggml/src/ggml-cuda/custom-dispatch.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cuda.h>
#define QSA_HAS_CUDA_DRIVER_VMM 1
#else
#define QSA_HAS_CUDA_DRIVER_VMM 0
#endif
#include <math_constants.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <sys/stat.h>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#else
#include <io.h>
#include <intrin.h>
#include <malloc.h>
#endif

inline int qsa_ctz(uint32_t x) {
#ifdef _WIN32
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return (int) idx;
#else
    return __builtin_ctz(x);
#endif
}
#ifdef __linux__
#include <linux/falloc.h>
#endif

namespace qsa_host {
namespace {

void cu(cudaError_t e) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("QSA host CUDA: ") + cudaGetErrorString(e));
    }
}

size_t mul(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max()/b) {
        throw std::invalid_argument("QSA host size overflow");
    }
    return a*b;
}

size_t add(size_t a, size_t b) {
    if (a > std::numeric_limits<size_t>::max() - b) {
        throw std::invalid_argument("QSA host size overflow");
    }
    return a + b;
}

uint64_t fingerprint(const unsigned char * data, size_t bytes) {
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0; i < bytes; ++i) {
        hash = (hash ^ data[i])*1099511628211ull;
    }
    return hash;
}

struct device_buffer {
    void * p = nullptr;
    void allocate(size_t n) { reset(); if (n) cu(cudaMalloc(&p, n)); }
    void reset() { if (p) cudaFree(p); p = nullptr; }
    ~device_buffer() { reset(); }
};

#if QSA_HAS_CUDA_DRIVER_VMM
struct vmm_driver_api {
    bool probed = false;
    bool available = false;
    decltype(&cuDeviceGet) dev_get = nullptr;
    decltype(&cuDeviceGetAttribute) dev_attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) mem_gran = nullptr;
    decltype(&cuMemAddressReserve) mem_reserve = nullptr;
    decltype(&cuMemAddressFree) mem_free = nullptr;
    decltype(&cuMemCreate) mem_create = nullptr;
    decltype(&cuMemRelease) mem_release = nullptr;
    decltype(&cuMemMap) mem_map = nullptr;
    decltype(&cuMemUnmap) mem_unmap = nullptr;
    decltype(&cuMemSetAccess) mem_set_access = nullptr;

    static vmm_driver_api & instance() {
        static vmm_driver_api api;
        return api;
    }

    template <typename Fn>
    static bool resolve(const char * name, Fn & out) {
        void * fn = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
        const cudaError_t err = cudaGetDriverEntryPointByVersion(name, &fn, CUDA_VERSION, cudaEnableDefault, nullptr);
#elif defined(CUDART_VERSION) && CUDART_VERSION >= 11030
        const cudaError_t err = cudaGetDriverEntryPoint(name, &fn, cudaEnableDefault, nullptr);
#else
        const cudaError_t err = cudaErrorNotSupported;
#endif
        if (err != cudaSuccess || !fn) {
            return false;
        }
        out = reinterpret_cast<Fn>(fn);
        return true;
    }

    bool init(int device_ordinal, size_t * gran_out) {
        if (!probed) {
            probed = true;
            const char * vmm_env = std::getenv("BEL_QSA_VMM");
            if (!vmm_env || std::strcmp(vmm_env, "0") != 0) {
                cudaFree(0);
                available =
                    resolve("cuDeviceGet", dev_get) &&
                    resolve("cuDeviceGetAttribute", dev_attr) &&
                    resolve("cuMemGetAllocationGranularity", mem_gran) &&
                    resolve("cuMemAddressReserve", mem_reserve) &&
                    resolve("cuMemAddressFree", mem_free) &&
                    resolve("cuMemCreate", mem_create) &&
                    resolve("cuMemRelease", mem_release) &&
                    resolve("cuMemMap", mem_map) &&
                    resolve("cuMemUnmap", mem_unmap) &&
                    resolve("cuMemSetAccess", mem_set_access);
            }
        }
        if (!available) return false;
        CUdevice cu_dev = 0;
        int supported = 0;
        if (dev_get(&cu_dev, device_ordinal) != CUDA_SUCCESS ||
                dev_attr(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev) != CUDA_SUCCESS ||
                !supported) {
            return false;
        }
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = cu_dev;
        size_t gran = 0;
        if (mem_gran(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS || gran == 0) {
            return false;
        }
        if (gran_out) *gran_out = gran;
        return true;
    }
};
#endif

struct direct_kv_storage {
    struct vmm_chunk {
        uintptr_t ptr = 0;
        size_t bytes = 0;
    };
    bool use_vmm = false;
    int device_ordinal = 0;
    uint32_t layers = 0;
    uint32_t max_cells = 0;
    uint32_t mapped_cells = 0;
    size_t row_bytes = 576;
    size_t gran = 0;
    size_t layer_va_stride = 0;
    size_t mapped_layer_bytes = 0;
    uintptr_t va_base = 0;
    size_t va_bytes = 0;
    std::vector<vmm_chunk> chunks;
    uint8_t * realloc_buf = nullptr;
    size_t realloc_layer_bytes = 0;

    static size_t round_up_gran(size_t x, size_t g) {
        return g ? ((x + g - 1)/g)*g : x;
    }

    uint8_t * layer_ptr(uint32_t layer) const {
        if (use_vmm) {
            return reinterpret_cast<uint8_t *>(va_base) + size_t(layer)*layer_va_stride;
        }
        return realloc_buf ? realloc_buf + size_t(layer)*realloc_layer_bytes : nullptr;
    }

    size_t mapped_bytes() const {
        return use_vmm ? mapped_layer_bytes*layers : realloc_layer_bytes*layers;
    }

    size_t reserved_bytes() const {
        return use_vmm ? va_bytes : realloc_layer_bytes*layers;
    }

    size_t estimate_grow_bytes(uint32_t target_cells) const {
        if (target_cells <= mapped_cells) return 0;
        const uint32_t clamped = std::min(target_cells, max_cells);
        const size_t target_lb = size_t(clamped)*row_bytes;
        if (use_vmm) {
            const size_t new_lb = round_up_gran(target_lb, gran);
            return new_lb > mapped_layer_bytes ? (new_lb - mapped_layer_bytes)*layers : 0;
        }
        return target_lb*layers;
    }

    void reset() {
#if QSA_HAS_CUDA_DRIVER_VMM
        if (use_vmm && va_base) {
            auto & api = vmm_driver_api::instance();
            for (const auto & ch : chunks) {
                api.mem_unmap(static_cast<CUdeviceptr>(ch.ptr), ch.bytes);
            }
            chunks.clear();
            api.mem_free(static_cast<CUdeviceptr>(va_base), va_bytes);
            va_base = 0;
            va_bytes = 0;
            mapped_layer_bytes = 0;
        }
#endif
        if (realloc_buf) {
            cudaFree(realloc_buf);
            realloc_buf = nullptr;
            realloc_layer_bytes = 0;
        }
        use_vmm = false;
        mapped_cells = 0;
    }

    ~direct_kv_storage() { reset(); }

    void init(int dev, uint32_t n_layers, uint32_t n_max_cells, uint32_t n_init_cells, size_t bytes_per_row) {
        reset();
        device_ordinal = dev;
        layers = n_layers;
        max_cells = n_max_cells;
        row_bytes = bytes_per_row;
        const uint32_t init_c = std::max<uint32_t>(1, std::min(n_init_cells ? n_init_cells : n_max_cells, n_max_cells));
#if QSA_HAS_CUDA_DRIVER_VMM
        auto & api = vmm_driver_api::instance();
        size_t g = 0;
        if (api.init(dev, &g)) {
            gran = g;
            layer_va_stride = round_up_gran(size_t(max_cells)*row_bytes, gran);
            va_bytes = layer_va_stride*layers;
            CUdeviceptr reserved = 0;
            if (api.mem_reserve(&reserved, va_bytes, gran, 0, 0) == CUDA_SUCCESS && reserved != 0) {
                use_vmm = true;
                va_base = static_cast<uintptr_t>(reserved);
                try {
                    grow(init_c, nullptr);
                    cu(cudaDeviceSynchronize());
                    return;
                } catch (...) {
                    reset();
                }
            }
        }
#endif
        use_vmm = false;
        const size_t lb = size_t(init_c)*row_bytes;
        cu(cudaMalloc(&realloc_buf, lb*layers));
        cu(cudaMemset(realloc_buf, 0, lb*layers));
        cu(cudaDeviceSynchronize());
        realloc_layer_bytes = lb;
        mapped_cells = init_c;
    }

    // Returns true iff base virtual addresses of existing layers moved.
    bool grow(uint32_t target_cells, cudaStream_t stream) {
        const uint32_t next_cells = std::min(target_cells, max_cells);
        if (next_cells <= mapped_cells) return false;
#if QSA_HAS_CUDA_DRIVER_VMM
        if (use_vmm) {
            auto & api = vmm_driver_api::instance();
            const size_t new_lb = round_up_gran(size_t(next_cells)*row_bytes, gran);
            if (new_lb > mapped_layer_bytes) {
                const size_t delta = new_lb - mapped_layer_bytes;
                CUdevice cu_dev = 0;
                if (api.dev_get(&cu_dev, device_ordinal) != CUDA_SUCCESS) {
                    throw std::runtime_error("QSA VMM device lookup failed");
                }
                CUmemAllocationProp prop = {};
                prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
                prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                prop.location.id = cu_dev;
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = cu_dev;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                std::vector<vmm_chunk> added;
                added.reserve(layers);
                for (uint32_t l = 0; l < layers; ++l) {
                    CUmemGenericAllocationHandle handle = 0;
                    const CUresult cr = api.mem_create(&handle, delta, &prop, 0);
                    if (cr != CUDA_SUCCESS) {
                        for (const auto & ch : added) api.mem_unmap(static_cast<CUdeviceptr>(ch.ptr), ch.bytes);
                        throw std::runtime_error("QSA VMM cuMemCreate out of memory");
                    }
                    const CUdeviceptr ptr = static_cast<CUdeviceptr>(va_base + size_t(l)*layer_va_stride + mapped_layer_bytes);
                    const CUresult mr = api.mem_map(ptr, delta, 0, handle, 0);
                    api.mem_release(handle);
                    if (mr != CUDA_SUCCESS || api.mem_set_access(ptr, delta, &access, 1) != CUDA_SUCCESS) {
                        if (mr == CUDA_SUCCESS) api.mem_unmap(ptr, delta);
                        for (const auto & ch : added) api.mem_unmap(static_cast<CUdeviceptr>(ch.ptr), ch.bytes);
                        throw std::runtime_error("QSA VMM map/access failed");
                    }
                    added.push_back({ static_cast<uintptr_t>(ptr), delta });
                    if (stream) {
                        cu(cudaMemsetAsync(reinterpret_cast<void *>(ptr), 0, delta, stream));
                    } else {
                        cu(cudaMemset(reinterpret_cast<void *>(ptr), 0, delta));
                    }
                }
                chunks.insert(chunks.end(), added.begin(), added.end());
                mapped_layer_bytes = new_lb;
            }
            mapped_cells = next_cells;
            return false;
        }
#endif
        const size_t new_lb = size_t(next_cells)*row_bytes;
        uint8_t * next_buf = nullptr;
        cu(cudaMalloc(&next_buf, new_lb*layers));
        try {
            if (stream) {
                cu(cudaMemsetAsync(next_buf, 0, new_lb*layers, stream));
                for (uint32_t l = 0; l < layers; ++l) {
                    if (realloc_buf && realloc_layer_bytes > 0) {
                        cu(cudaMemcpyAsync(next_buf + size_t(l)*new_lb, realloc_buf + size_t(l)*realloc_layer_bytes,
                                realloc_layer_bytes, cudaMemcpyDeviceToDevice, stream));
                    }
                }
                cu(cudaStreamSynchronize(stream));
            } else {
                cu(cudaMemset(next_buf, 0, new_lb*layers));
                for (uint32_t l = 0; l < layers; ++l) {
                    if (realloc_buf && realloc_layer_bytes > 0) {
                        cu(cudaMemcpy(next_buf + size_t(l)*new_lb, realloc_buf + size_t(l)*realloc_layer_bytes,
                                realloc_layer_bytes, cudaMemcpyDeviceToDevice));
                    }
                }
            }
        } catch (...) {
            cudaFree(next_buf);
            throw;
        }
        if (realloc_buf) cudaFree(realloc_buf);
        realloc_buf = next_buf;
        realloc_layer_bytes = new_lb;
        mapped_cells = next_cells;
        return true;
    }
};

struct pinned_buffer {
    void * p = nullptr;
    void allocate(size_t n, unsigned flags = cudaHostAllocDefault) { reset(); if (n) cu(cudaHostAlloc(&p, n, flags)); }
    void reset() { if (p) cudaFreeHost(p); p = nullptr; }
    ~pinned_buffer() { reset(); }
};

struct anon_mmap {
    unsigned char * p = nullptr;
    size_t size = 0;
    void allocate(size_t n) {
        reset();
#ifndef _WIN32
        int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
        flags |= MAP_NORESERVE;
#endif
        void * value = mmap(nullptr, n, PROT_READ | PROT_WRITE, flags, -1, 0);
        if (value == MAP_FAILED) throw std::bad_alloc();
        p = static_cast<unsigned char *>(value);
        size = n;
#else
        GGML_UNUSED(n);
        throw std::bad_alloc();
#endif
    }
    void reset() {
#ifndef _WIN32
        if (p) munmap(p, size);
#endif
        p = nullptr;
        size = 0;
    }
    ~anon_mmap() { reset(); }
};

struct aligned_buffer {
    unsigned char * p = nullptr;
    size_t size = 0;
    void allocate(size_t n) {
        void * value = nullptr;
#ifdef _WIN32
        value = _aligned_malloc(n, 4096);
        if (value == nullptr) throw std::bad_alloc();
#else
        if (posix_memalign(&value, 4096, n) != 0) throw std::bad_alloc();
#endif
        p = static_cast<unsigned char *>(value);
        size = n;
        std::memset(p, 0, n);
    }
    ~aligned_buffer() {
#ifdef _WIN32
        _aligned_free(p);
#else
        std::free(p);
#endif
    }
};

inline int qsa_close_fd(int fd) {
#ifdef _WIN32
    return _close(fd);
#else
    return close(fd);
#endif
}

struct file_descriptor {
    int value = -1;
    void reset(int fd) { if (value >= 0) qsa_close_fd(value); value = fd; }
    ~file_descriptor() { if (value >= 0) qsa_close_fd(value); }
};

struct events {
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;
    cudaEvent_t done = nullptr;
    void allocate() {
        cu(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        cu(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        cu(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    }
    ~events() {
        if (done) cudaEventDestroy(done);
        if (ready) cudaEventDestroy(ready);
        if (stream) cudaStreamDestroy(stream);
    }
};

// One warp per selected row, adapted from BasinKV's QSA hot/UVA gather; copy raw bytes instead of dequantizing.
__global__ void pack(const unsigned char * const * src, unsigned char * dst, size_t row_bytes, uint32_t n) {
    const uint32_t row = blockIdx.x*4 + threadIdx.x/32;
    const uint32_t lane = threadIdx.x%32;
    if (row >= n) return;
    const auto * from = reinterpret_cast<const uint32_t *>(src[row]);
    auto * to = reinterpret_cast<uint32_t *>(dst + row*row_bytes);
    for (size_t i = lane; i < row_bytes/4; i += 32) to[i] = from[i];
}

__global__ void scatter(const unsigned char * src, unsigned char * dst, const uint32_t * offsets, size_t row_bytes, uint32_t n) {
    const uint32_t row = blockIdx.x*4 + threadIdx.x/32;
    const uint32_t lane = threadIdx.x%32;
    if (row >= n) return;
    const auto * from = reinterpret_cast<const uint32_t *>(src + row*row_bytes);
    auto * to = reinterpret_cast<uint32_t *>(dst + offsets[row]);
    for (size_t i = lane; i < row_bytes/4; i += 32) to[i] = from[i];
}

__global__ void fill_half(uint16_t * dst, size_t n, uint16_t value) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n) dst[i] = value;
}

__global__ void scatter_q4_rows(const unsigned char * src, const uint32_t * cells,
        unsigned char * dst, uint32_t n, uint32_t cap) {
    const uint32_t row = blockIdx.x;
    if (row >= n) return;
    const uint32_t cell = cells[row];
    if (cell >= cap) return;
    const auto * from = src + size_t(row)*576;
    for (uint32_t i = threadIdx.x; i < 288; i += blockDim.x) {
        dst[size_t(cell)*288 + i] = from[i];
        dst[size_t(cap)*288 + size_t(cell)*288 + i] = from[288 + i];
    }
}

__global__ void scatter_q4_compact_rows(const unsigned char * src, unsigned char * dst,
        uint32_t n, uint32_t cap) {
    const uint32_t row = blockIdx.x;
    if (row >= n || row >= cap) return;
    const auto * from = src + size_t(row)*576;
    for (uint32_t i = threadIdx.x; i < 288; i += blockDim.x) {
        dst[size_t(row)*288 + i] = from[i];
        dst[size_t(cap)*288 + size_t(row)*288 + i] = from[288 + i];
    }
}

__global__ void set_mask_from_ids(const int32_t * ids, __half * mask, uint32_t stride,
        uint32_t width, uint32_t cells, uint32_t cap) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const size_t total = size_t(stride)*width;
    if (i < total) {
        const int32_t cell = ids[i];
        if (cell >= 0 && uint32_t(cell) < cells) mask[(i/stride)*cap + cell] = __float2half(0.0f);
    }
}

// Device twins of the CPU NVFP4 helpers in qsa-host-store.h. Keep in sync;
// test-qsa-nvfp4 compares CUDA and CPU bytes on edge-case inputs.
__device__ __forceinline__ uint8_t nvfp4_e4m3_encode_dev(float v) {
    if (isnan(v)) return 0x7f;
    const uint8_t sign = signbit(v) ? 0x80 : 0x00;
    const float ax = fabsf(v);
    if (!(ax > 0.0f)) return sign;
    if (ax >= 448.0f) return sign | 0x7e;
    auto round_even = [](float x) {
        const float lo = floorf(x);
        const float frac = x - lo;
        int r = (int) lo;
        if (frac > 0.5f || (frac == 0.5f && (r & 1))) ++r;
        return r;
    };
    int e = 0;
    const float f = frexpf(ax, &e);
    int exp_unb = e - 1;
    if (exp_unb < -6) {
        const int m = round_even(ax*512.0f);
        if (m >= 8) return sign | 0x08;
        return sign | (uint8_t) m;
    }
    int m = round_even((2.0f*f - 1.0f)*8.0f);
    if (m == 8) { m = 0; ++exp_unb; }
    if (exp_unb > 8) return sign | 0x7e;
    return sign | (uint8_t) ((exp_unb + 7) << 3 | m);
}

__device__ __forceinline__ float nvfp4_e4m3_decode_dev(uint8_t b) {
    const int e = (b >> 3) & 0xf;
    const int m = b & 0x7;
    float v;
    if (e == 15 && m == 7) {
        v = nanf("");
    } else if (e == 0) {
        v = ldexpf((float) m, -9);
    } else {
        v = ldexpf((float) (8 + m), e - 10);
    }
    return (b >> 7) ? -v : v;
}

__device__ __forceinline__ float nvfp4_load(const void * src, uint32_t kind, size_t byte_off) {
    if (kind == 0) return reinterpret_cast<const float *>(src)[byte_off/4];
    if (kind == 1) return __half2float(reinterpret_cast<const __half *>(src)[byte_off/2]);
    const uint16_t h = reinterpret_cast<const uint16_t *>(src)[byte_off/2];
    return __int_as_float((int) ((uint32_t) h << 16));
}

// One block quantizes one 256-wide head row (256 threads).
__global__ void quantize_nvfp4_head_rows(const void * src, uint32_t kind, uint32_t rows,
        size_t src_stride, void * dst) {
    const uint32_t row = blockIdx.x/2;
    const uint32_t head = blockIdx.x % 2;
    if (row >= rows) return;
    const uint32_t t = threadIdx.x;
    const size_t elem_bytes = kind == 0 ? 4 : 2;
    const size_t base = size_t(row)*src_stride + size_t(head)*256*elem_bytes;
    __shared__ float vals[256];
    __shared__ uint8_t codes[256];
    __shared__ float scales[16];
    __shared__ uint8_t scale_bytes[16];
    vals[t] = nvfp4_load(src, kind, base + size_t(t)*elem_bytes);
    __syncthreads();
    if (t < 16) {
        float amax = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float v = vals[t*16 + j];
            amax = isnan(v) ? CUDART_INF_F : fmaxf(amax, fabsf(v));
        }
        float scaled = amax*(1.0f/6.0f);
        if (scaled < 0x1p-9f) scaled = 0x1p-9f;
        if (scaled > 448.0f) scaled = 448.0f;
        const uint8_t enc = nvfp4_e4m3_encode_dev(scaled);
        scale_bytes[t] = (amax < CUDART_INF_F) ? enc : 0x7f;
        scales[t] = nvfp4_e4m3_decode_dev(enc);
    }
    __syncthreads();
    const float v = vals[t];
    const float ax = fabsf(v);
    const float s = scales[t/16];
    uint32_t mag = 0;
    mag += (ax > 0.25f*s);
    mag += (ax >= 0.75f*s);
    mag += (ax > 1.25f*s);
    mag += (ax >= 1.75f*s);
    mag += (ax > 2.5f*s);
    mag += (ax >= 3.5f*s);
    mag += (ax > 5.0f*s);
    codes[t] = (uint8_t) (mag | (signbit(v) ? 8u : 0u));
    __syncthreads();
    auto * out = static_cast<uint8_t *>(dst) + size_t(row)*288 + size_t(head)*144;
    if ((t & 1) == 0) out[t/2] = (uint8_t) (codes[t] | (codes[t + 1] << 4));
    if (t < 16) out[128 + t] = scale_bytes[t];
}

__global__ void mark_selected_cells(const int32_t * ids, uint32_t * bitmap,
        uint32_t * invalid, size_t count, uint32_t cells) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int32_t cell = ids[i];
    if (cell < 0) return;
    if (uint32_t(cell) >= cells) {
        atomicOr(invalid, 1u);
        return;
    }
    atomicOr(bitmap + uint32_t(cell)/32, 1u << (uint32_t(cell)%32));
}

__global__ void popcount_words(const uint32_t * bitmap, uint32_t * counts, uint32_t words) {
    const uint32_t w = blockIdx.x*blockDim.x + threadIdx.x;
    if (w < words) counts[w] = (uint32_t) __popc(bitmap[w]);
}

// Exclusive offsets per word, followed by the total selected cell count.
__global__ void scan_word_prefix(uint32_t * prefix, uint32_t words) {
    const uint32_t lane = threadIdx.x;
    uint32_t running = 0;
    for (uint32_t base = 0; base < words; base += warpSize) {
        const uint32_t w = base + lane;
        const uint32_t count = w < words ? prefix[w] : 0;
        uint32_t sum = count;
        for (uint32_t d = 1; d < warpSize; d *= 2) {
            const uint32_t v = __shfl_up_sync(0xffffffff, sum, d);
            if (lane >= d) sum += v;
        }
        if (w < words) prefix[w] = running + sum - count;
        running += __shfl_sync(0xffffffff, sum, warpSize - 1);
    }
    if (lane == 0) prefix[words] = running;
}

__global__ void set_mask_from_bitmap(const int32_t * ids, const uint32_t * bitmap,
        const uint32_t * prefix, uint16_t * mask, size_t stride, size_t width,
        uint32_t cells, uint32_t cap) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= stride*width) return;
    const int32_t cell = ids[i];
    if (cell < 0 || uint32_t(cell) >= cells) return;
    const uint32_t word = uint32_t(cell)/32;
    const uint32_t bit = uint32_t(cell)%32;
    const uint32_t below = bit ? ((1u << bit) - 1u) : 0u;
    const uint32_t local = prefix[word] + (uint32_t) __popc(bitmap[word] & below);
    mask[(i/stride)*cap + local] = 0;
}

// Expand a cell bitmap into the sorted union list using word prefixes.
__global__ void expand_bitmap(const uint32_t * bitmap, const uint32_t * prefix, uint32_t * cells, uint32_t words, uint32_t cap = 0) {
    const uint32_t w = blockIdx.x;
    if (w >= words) return;
    if (cap && prefix[words] > cap) {
        if (w == 0) __trap();
        return;
    }
    uint32_t bits = bitmap[w];
    uint32_t pos = prefix[w];
    while (bits) {
        const uint32_t b = (uint32_t) __ffs((int) bits) - 1;
        cells[pos++] = w*32 + b;
        bits &= bits - 1;
    }
}

// Copy fresh K/V scratch rows into their physical cells of a layer buffer.
__global__ void append_rows_kernel(const uint8_t * kk, const uint8_t * vv, const int64_t * cells,
        uint8_t * buf, uint32_t rows, uint32_t limit, const int64_t * v_cells = nullptr,
        uint32_t * valid_bits = nullptr) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    if (uint64_t(cells[row]) >= limit || (v_cells && cells[row] != v_cells[row])) {
        __trap();
        return;
    }
    const uint32_t cell = uint32_t(cells[row]);
    if (threadIdx.x == 0 && valid_bits) {
        atomicOr(valid_bits + cell/32, 1u << (cell % 32));
    }
    uint8_t * dst = buf + size_t(cell)*576;
    const auto * krow = kk + size_t(row)*288;
    const auto * vrow = vv + size_t(row)*288;
    for (uint32_t i = threadIdx.x; i < 288; i += blockDim.x) {
        dst[i] = krow[i];
        dst[288 + i] = vrow[i];
    }
}

// Per-query local indices into the union + mask values, from the bitmap.
__global__ void remap_layer_rows(const int32_t * ids, const uint32_t * bitmap, const uint32_t * prefix,
        int32_t * kv_rows, uint16_t * mask, size_t stride, size_t width, uint32_t cells, uint32_t sel_len) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= stride*width) return;
    const int32_t cell = ids[i];
    const size_t out_idx = (i/stride)*sel_len + (i % stride);
    if (cell < 0 || uint32_t(cell) >= cells) {
        if (kv_rows) kv_rows[out_idx] = -1;
        if (mask) mask[out_idx] = 0xfc00;
        return;
    }
    const uint32_t word = uint32_t(cell)/32;
    const uint32_t bit = uint32_t(cell)%32;
    const uint32_t below = bit ? ((1u << bit) - 1u) : 0u;
    if (kv_rows) kv_rows[out_idx] = (int32_t) (prefix[word] + (uint32_t) __popc(bitmap[word] & below));
    if (mask) mask[out_idx] = 0;
}

#if QSA_HAS_CUDA_DRIVER_VMM
// One thread expands two adjacent E2M1 values. Both magnitudes and the E4M3 scale are exactly representable in FP16.
__global__ void unpack_direct_nvfp4(const uint8_t * packed, half2 * dst, uint32_t cap, uint32_t cells, const uint32_t * selected) {
    const uint32_t row = blockIdx.x;
    const uint32_t side = blockIdx.y;
    const uint32_t t = threadIdx.x;
    if (selected[(cells + 31)/32]) __trap();
    half2 out = __float2half2_rn(0.0f);
    if (row < cells && (selected[row/32] & (1u << (row%32)))) {
        const uint8_t * head = packed + size_t(row)*576 + side*288 + (t/128)*144;
        const uint32_t codes = head[t%128];
        const float scale = nvfp4_e4m3_decode_dev(head[128 + (t%128)/8]);
        // The table contains the high bytes of 0, 0.5, 1, 1.5, 2, 3, 4 and 6 in FP16.
        const uint32_t mag = __byte_perm(0x3e3c3800, 0x46444240, codes & 0x77);
        const half lo = __ushort_as_half(((mag & 255) << 8) | ((codes & 8) << 12));
        const half hi = __ushort_as_half((mag & 0xff00) | ((codes & 128) << 8));
        out = __hmul2(__halves2half2(lo, hi), __float2half2_rn(scale));
    }
    dst[(size_t(side)*cap + row)*256 + t] = out;
}
#endif

// One block dequantizes one stored cell side (K or V); 256 threads = 256 dims.
// cells == nullptr writes compact rows; otherwise rows land at physical cells.
__device__ __forceinline__ void unpack_nvfp4_row(const uint8_t * packed, uint16_t * dst, uint32_t cap,
        uint32_t src_row, uint32_t dst_row, uint32_t side) {
    const uint32_t t = threadIdx.x;
    static constexpr float mag_val[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const uint8_t * src = packed + size_t(src_row)*576 + size_t(side)*288;
    uint16_t * plane = dst + size_t(side)*cap*512 + size_t(dst_row)*512;
    for (uint32_t head = 0; head < 2; ++head) {
        const uint8_t * hsrc = src + size_t(head)*144;
        const float s = nvfp4_e4m3_decode_dev(hsrc[128 + t/16]);
        const uint8_t byte = hsrc[t/2];
        const uint8_t code = (t & 1) ? (uint8_t) (byte >> 4) : (uint8_t) (byte & 0xf);
        float v = mag_val[code & 0x7]*s;
        if (code >> 3) v = -v;
        reinterpret_cast<__half *>(plane)[size_t(head)*256 + t] = __float2half_rn(v);
    }
}

// Indexed attention reads only the sorted union. Do not unpack or clear the unused tail.
__global__ void unpack_indexed_nvfp4(const uint8_t * packed, uint16_t * dst, uint32_t cap,
        const uint32_t * ids, const uint32_t * count, uint32_t cells) {
    const uint32_t n = min(*count, cap);
    for (uint32_t row = blockIdx.x / 2; row < n; row += gridDim.x / 2) {
        const uint32_t cell = ids[row];
        if (cell < cells) unpack_nvfp4_row(packed, dst, cap, cell, row, blockIdx.x % 2);
    }
}

__global__ void dequantize_nvfp4_cells(const uint8_t * packed, uint16_t * dst,
        uint32_t rows, uint32_t cap, const uint32_t * dst_cells,
        const uint32_t * src_cells = nullptr, uint32_t cell_limit = 0,
        const uint32_t * selected = nullptr,
        const uint32_t * compact_count = nullptr,
        const uint32_t * invalid_flag = nullptr) {
    const uint32_t row = blockIdx.x/2;
    const uint32_t side = blockIdx.x % 2; // 0 = K, 1 = V
    if (row >= rows) return;
    const uint32_t t = threadIdx.x;
    if (invalid_flag && *invalid_flag) __trap();
    if (compact_count) {
        const uint32_t n_valid = *compact_count;
        if (n_valid > rows) __trap();
        if (row >= n_valid) {
            uint16_t * plane0 = dst + size_t(side)*cap*512 + size_t(row)*512;
            reinterpret_cast<half *>(plane0)[t] = __float2half(0.0f);
            reinterpret_cast<half *>(plane0)[256 + t] = __float2half(0.0f);
            return;
        }
    }
    const uint32_t dst_row = dst_cells ? dst_cells[row] : row;
    const uint32_t src_row = src_cells ? src_cells[row] : row;
    if (selected && selected[(cell_limit + 31)/32]) __trap();
    if ((cell_limit && src_row >= cell_limit) || (selected && !(selected[src_row/32] & (1u << (src_row%32))))) {
        // Stale union entry beyond the current tile count: never referenced
        // by kv_rows, but must not read out of bounds. Emit zeros.
        uint16_t * plane0 = dst + size_t(side)*cap*512 + size_t(dst_row)*512;
        reinterpret_cast<half *>(plane0)[t] = __float2half(0.0f);
        reinterpret_cast<half *>(plane0)[256 + t] = __float2half(0.0f);
        return;
    }
    unpack_nvfp4_row(packed, dst, cap, src_row, dst_row, side);
}

} // namespace

selection plan(const int32_t * ids, size_t count, uint32_t cells, uint32_t tile_rows) {
    if (count && !ids) throw std::invalid_argument("missing QSA selection");
    if (!tile_rows || tile_rows > INT32_MAX || count > 32u*2304u) {
        throw std::invalid_argument("QSA selection exceeds the configured tile");
    }
    selection out;
    out.cells.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] < 0) continue;
        if (uint32_t(ids[i]) >= cells) throw std::out_of_range("QSA selected cell");
        out.cells.push_back(ids[i]);
    }
    std::sort(out.cells.begin(), out.cells.end());
    out.cells.erase(std::unique(out.cells.begin(), out.cells.end()), out.cells.end());
    if (out.cells.size() > tile_rows) throw std::invalid_argument("QSA selection exceeds the configured tile");
    out.local.resize(count, -1);
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] >= 0) {
            out.local[i] = std::lower_bound(out.cells.begin(), out.cells.end(), uint32_t(ids[i])) - out.cells.begin();
        }
    }
    return out;
}

struct store::impl {
    static constexpr size_t absent = SIZE_MAX;

    struct block {
        size_t slot = absent;
        uint64_t generation = 0;
        size_t history_slot = absent;
        bool history_dirty = false;
        bool disk_valid = false;
    };
    struct slot {
        size_t block_id = absent;
        uint64_t generation = 0;
        uint64_t last_use = 0;
        uint64_t dirty_rows = 0;
        bool leased = false;
    };

    struct history_slot {
        size_t block_id = absent;
        uint64_t last_use = 0;
    };

    struct disk_read {
        size_t block_id;
        unsigned char * dst;
        std::mutex mutex;
        std::condition_variable complete;
        bool done = false;
        int64_t result = -1;
        int error = 0;
    };

    struct trace_event {
        uint8_t kind;
        uint8_t reserved[3];
        uint32_t layer;
        uint32_t count;
        uint32_t p0;
        uint32_t p1;
    };

    config cfg;
    uint32_t max_write_rows = 0;
    size_t blocks_per_layer;
    size_t block_bytes;
    size_t stage_bytes;
    size_t disk_stride = 0;
    size_t ptr_bytes;
    size_t device_ptr_bytes;
    size_t selector_bytes;
    // Last select_union_cuda result, reused by build_compact_mask_cuda for the
    // same tile (mask node depends on the kv node in the graph). Key includes
    // the ids device pointer; mutations invalidate. Single owner thread only.
    const int32_t * sel_cache_ids = nullptr;
    size_t sel_cache_count = 0;
    uint32_t sel_cache_cells = 0;
    bool sel_cache_valid = false;
    std::vector<uint32_t> sel_cache_selected;
    std::vector<int32_t> sel_cache_host_ids;
    int device;
    std::vector<block> directory;
    std::vector<slot> slots;
    std::vector<uint8_t> cell_state;
    std::vector<uint64_t> cell_hash;
    std::vector<unsigned char> history;
    anon_mmap history_mmap;
    std::vector<history_slot> history_slots;
    aligned_buffer history_ram;
    aligned_buffer io_staging;
    size_t last_read_block = absent;
    file_descriptor nvme_fd;
    std::mutex io_mutex;
    std::condition_variable io_ready;
    std::deque<disk_read *> io_queue;
    std::thread io_thread;
    bool io_stopping = false;
    pinned_buffer history_pin, stage, ptrs, writeback, q4_cells;
    device_buffer hot, packed, device_stage, device_ptrs, device_write, direct_valid;
    size_t direct_valid_words = 0;
    std::vector<uint32_t> direct_removed;
    direct_kv_storage hot_direct;
    uint32_t * direct_valid_layer(uint32_t layer) {
        return static_cast<uint32_t *>(direct_valid.p) + size_t(layer)*direct_valid_words;
    }
    const uint32_t * direct_valid_layer(uint32_t layer) const {
        return static_cast<const uint32_t *>(direct_valid.p) + size_t(layer)*direct_valid_words;
    }
    void direct_mark_removed(uint32_t layer, uint32_t cell) {
        direct_removed[size_t(layer)*direct_valid_words + cell/32] |= (1u << (cell % 32));
    }
    void direct_clear_removed(uint32_t layer, uint32_t cell) {
        direct_removed[size_t(layer)*direct_valid_words + cell/32] &= ~(1u << (cell % 32));
    }
    bool direct_test_removed(uint32_t layer, uint32_t cell) const {
        const size_t idx = size_t(layer)*direct_valid_words + cell/32;
        return idx < direct_removed.size() && ((direct_removed[idx] >> (cell % 32)) & 1u) != 0;
    }
    device_buffer layer_bufs[2];
    bool layer_bufs_ready = false;
    uint32_t layer_counter = 0;
    uint32_t layer_slot = 0;
    // GPU-resident prefill: one persistent buffer per store layer.
    std::vector<std::unique_ptr<device_buffer>> resident_bufs;
    std::vector<uint32_t> resident_upto; // leading cells authoritative on GPU
    std::vector<uint32_t> host_upto;     // leading cells known written to host
    bool resident_ready = false;
    bool resident_active = false;
    bool resident_flushing = false;
    uint32_t resident_layer = 0;
    uint32_t resident_first = 0;
    std::function<void()> resident_flush_hook;
    bool resident_dirty() const {
        if (!resident_active) return false;
        for (size_t i = 0; i < resident_upto.size(); ++i) {
            if (resident_upto[i] > host_upto[i]) return true;
        }
        return false;
    }
    unsigned char * active_layer_buf() {
        return resident_active ? static_cast<unsigned char *>((*resident_bufs[resident_layer]).p)
                               : static_cast<unsigned char *>(layer_bufs[layer_slot].p);
    }
    events sync;
    ggml_cuda_custom_dispatch append_dispatch{};
    ggml_cuda_custom_dispatch gather_dispatch{};
    ggml_cuda_custom_dispatch quantize_dispatch{};
    ggml_cuda_custom_dispatch layer_dispatch{};
    unsigned char * host = nullptr;
    unsigned char * host_uva = nullptr;
    bool history_allocated = false;
    stats metrics;
    FILE * trace_fp = nullptr;
    uint64_t epoch = 0;
    bool live = false;
    bool pending = false;
    bool failed = false;

    explicit impl(const config & c) : cfg(c) {
        const bool use_nvme = c.nvme_path && *c.nvme_path;
        if (!c.layers || !c.cells || !c.block_rows || c.block_rows > 64 || !c.hot_blocks || c.tile_rows < c.block_rows ||
                c.tile_rows > INT32_MAX || (c.write_rows && c.write_rows > c.tile_rows) ||
                !c.row_bytes || c.row_bytes%4 || c.admit_rows > c.block_rows ||
                (use_nvme != (c.nvme_budget != 0)) || (use_nvme && c.uva)) {
            throw std::invalid_argument("invalid QSA host geometry");
        }
        max_write_rows = c.write_rows ? c.write_rows : c.tile_rows;
        blocks_per_layer = (size_t(c.cells) + c.block_rows - 1)/c.block_rows;
        const size_t blocks = mul(blocks_per_layer, c.layers);
        block_bytes = mul(c.block_rows, c.row_bytes);
        disk_stride = add(block_bytes, 4095) & ~size_t(4095);
        metrics.history_bytes = mul(block_bytes, blocks);
        metrics.host_metadata_bytes = add(mul(blocks, sizeof(block)), add(mul(c.hot_blocks, sizeof(slot)),
                mul(mul(c.cells, c.layers), sizeof(uint8_t) + sizeof(uint64_t))));
        if (use_nvme) {
            if (metrics.host_metadata_bytes >= c.history_budget) throw std::invalid_argument("QSA host metadata exceeds the RAM history budget");
            const size_t slot_bytes = add(disk_stride, sizeof(history_slot));
            const size_t ram_slots_count = std::min(blocks, (c.history_budget - metrics.host_metadata_bytes)/slot_bytes);
            if (!ram_slots_count) throw std::invalid_argument("QSA RAM history budget cannot hold one block");
            metrics.host_metadata_bytes = add(metrics.host_metadata_bytes, mul(ram_slots_count, sizeof(history_slot)));
            metrics.ram_history_bytes = mul(ram_slots_count, disk_stride);
            metrics.nvme_capacity_bytes = c.nvme_budget;
            const size_t disk_required = mul(blocks - ram_slots_count, disk_stride);
            if (disk_required > c.nvme_budget) throw std::invalid_argument("QSA NVMe budget cannot hold the historical overflow");
            if (blocks > std::numeric_limits<int64_t>::max()/disk_stride) throw std::invalid_argument("QSA NVMe file size overflow");
        } else {
            metrics.ram_history_bytes = metrics.history_bytes;
            if (add(metrics.history_bytes, metrics.host_metadata_bytes) > c.history_budget) {
                throw std::invalid_argument("QSA host history budget exceeded");
            }
        }
        if (c.direct && (c.kv_format != KV_NVFP4 || c.row_bytes != 576 || c.hot_blocks != blocks ||
                c.block_rows != 16 || c.uva || use_nvme || (c.cells <= 32768 && c.tile_rows < c.cells))) {
            throw std::invalid_argument("invalid direct NVFP4 geometry");
        }
        const size_t rows_bytes = mul(c.row_bytes, c.tile_rows);
        const size_t write_bytes = mul(c.row_bytes, max_write_rows);
        const size_t words = (size_t(c.cells) + 31)/32;
        const size_t bitmap_work_bytes = mul(add(add(mul(words, 2), 2), c.tile_rows), sizeof(uint32_t));
        device_ptr_bytes = std::max(mul(c.tile_rows, sizeof(void *)), bitmap_work_bytes);
        selector_bytes = std::max(device_ptr_bytes, mul(c.selector_ids, sizeof(int32_t)));
        ptr_bytes = selector_bytes;
        const size_t max_tile_stage_bytes = mul(size_t(c.tile_rows)/std::max<uint32_t>(1u, c.admit_rows) + 1, block_bytes);
        stage_bytes = c.uva ? rows_bytes : add(rows_bytes, std::min(mul(c.hot_blocks, block_bytes), max_tile_stage_bytes));
        metrics.gpu_hot_bytes = mul(c.hot_blocks, block_bytes);
        metrics.pinned_bytes = add(add(add(stage_bytes, ptr_bytes), mul(c.tile_rows, sizeof(uint32_t))),
                add(block_bytes, c.uva ? metrics.history_bytes : 0));
        if (!c.direct && metrics.pinned_bytes > c.pin_budget) throw std::invalid_argument("QSA host pin budget exceeded");
        metrics.gpu_work_bytes = add(add(add(rows_bytes, device_ptr_bytes), write_bytes), c.uva ? 0 : rows_bytes);
        cu(cudaGetDevice(&device));
        if (c.uva) {
            int mapped = 0;
            cu(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device));
            if (!mapped) throw std::runtime_error("QSA host UVA unavailable");
        }
        if (c.direct) {
            metrics.ram_history_bytes = metrics.host_metadata_bytes = metrics.pinned_bytes = 0;
            const uint32_t init_cells = c.direct_init_cells ? std::min(c.direct_init_cells, c.cells) : c.cells;
            hot_direct.init(device, c.layers, c.cells, init_cells, c.row_bytes);
            direct_valid_words = (c.cells + 31)/32;
            const size_t dv_bytes = mul(mul(c.layers, direct_valid_words), sizeof(uint32_t));
            direct_valid.allocate(dv_bytes);
            cu(cudaMemset(direct_valid.p, 0, dv_bytes));
            cu(cudaDeviceSynchronize());
            direct_removed.assign(mul(c.layers, direct_valid_words), 0);
            metrics.gpu_work_bytes = add(device_ptr_bytes, dv_bytes);
            device_ptrs.allocate(device_ptr_bytes);
            metrics.gpu_hot_bytes = hot_direct.mapped_bytes();
            metrics.gpu_hot_reserved_bytes = hot_direct.reserved_bytes();
            metrics.direct_mapped_cells = hot_direct.mapped_cells;
            metrics.direct_vmm = hot_direct.use_vmm;
            return;
        }
        sync.allocate();
        directory.resize(blocks);
        slots.resize(c.hot_blocks);
        cell_state.resize(mul(c.cells, c.layers), 0);
        cell_hash.resize(mul(c.cells, c.layers), 0);
        if (use_nvme) {
            const size_t count = metrics.ram_history_bytes/disk_stride;
            history_slots.resize(count);
            history_ram.allocate(metrics.ram_history_bytes);
            io_staging.allocate(disk_stride);
#ifdef _WIN32
            throw std::invalid_argument("QSA NVMe overflow is not supported on Windows");
#else
            const size_t file_bytes = mul(blocks, disk_stride);
            const size_t path_len = std::strlen(c.nvme_path);
            std::string pattern(c.nvme_path, path_len);
            if (!pattern.empty() && pattern.back() != '/') pattern.push_back('/');
            pattern += "qsa-host-XXXXXX";
            std::vector<char> path(pattern.begin(), pattern.end());
            path.push_back('\0');
            const int create_fd = mkstemp(path.data());
            if (create_fd < 0) throw std::runtime_error("QSA NVMe temporary file creation failed");
            close(create_fd);
#ifdef O_DIRECT
            const int direct_fd = open(path.data(), O_RDWR | O_DIRECT | O_CLOEXEC);
#else
            const int direct_fd = -1;
            errno = ENOTSUP;
#endif
            const int open_error = errno;
            unlink(path.data());
            if (direct_fd < 0) throw std::runtime_error(std::string("QSA NVMe O_DIRECT open failed: ") + std::strerror(open_error));
            if (ftruncate(direct_fd, file_bytes) != 0) {
                const int error = errno;
                close(direct_fd);
                throw std::runtime_error(std::string("QSA NVMe file sizing failed: ") + std::strerror(error));
            }
            nvme_fd.reset(direct_fd);
#endif
        }
        // DMA/UVA history backing: allocated lazily by ensure_history().
        stage.allocate(stage_bytes);
        ptrs.allocate(ptr_bytes);
        q4_cells.allocate(mul(c.tile_rows, sizeof(uint32_t)));
        writeback.allocate(block_bytes);
        hot.allocate(metrics.gpu_hot_bytes);
        packed.allocate(rows_bytes);
        device_write.allocate(write_bytes);
        device_ptrs.allocate(device_ptr_bytes);
        if (!c.uva) device_stage.allocate(rows_bytes);
        if (const char * path = std::getenv("BEL_QSA_TRACE")) {
            if (*path) {
                trace_fp = std::fopen(path, "wb");
                if (!trace_fp) throw std::runtime_error(std::string("failed to open QSA trace: ") + path);
                const char magic[4] = {'Q', 'S', 'T', '1'};
                const uint32_t version = 1;
                if (std::fwrite(magic, sizeof(magic), 1, trace_fp) != 1 ||
                        std::fwrite(&version, sizeof(version), 1, trace_fp) != 1) {
                    throw std::runtime_error("failed to write QSA trace header");
                }
            }
        }
        if (use_nvme) io_thread = std::thread([this] { io_loop(); });
    }

    ~impl() {
        cudaSetDevice(device);
        if (pending) cudaEventSynchronize(sync.done);
        if (sync.stream) cudaStreamSynchronize(sync.stream);
        if (io_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lock(io_mutex);
                io_stopping = true;
            }
            io_ready.notify_one();
            io_thread.join();
        }
        if (trace_fp) std::fclose(trace_fp);
    }

    unsigned char * slot_ptr(size_t s) { return static_cast<unsigned char *>(hot.p) + s*block_bytes; }
    // Host history backing is allocated lazily at the first host-side
    // touch, so a GPU-authoritative resident prefill session carries no
    // duplicate host copy in RAM. NVMe mode allocates at construction.
    void ensure_history() {
        if (history_allocated) return;
        history_allocated = true;
        if (cfg.nvme_path && *cfg.nvme_path) return;
        if (cfg.uva) {
            history_pin.allocate(metrics.history_bytes, cudaHostAllocMapped);
            host = static_cast<unsigned char *>(history_pin.p);
            cu(cudaHostGetDevicePointer(reinterpret_cast<void **>(&host_uva), host, 0));
            std::memset(host, 0, metrics.history_bytes);
        } else {
            const char * lazy_env = std::getenv("BEL_QSA_LAZY_HISTORY");
            const bool use_lazy = !lazy_env || std::strcmp(lazy_env, "0") != 0;
#ifndef _WIN32
            if (use_lazy && metrics.history_bytes > 0) {
                history_mmap.allocate(metrics.history_bytes);
                host = history_mmap.p;
            } else
#endif
            {
                history.assign(metrics.history_bytes, 0);
                host = history.data();
            }
        }
        metrics.history_live = true;
    }
    unsigned char * host_ptr(size_t b) { ensure_history(); return host + b*block_bytes; }
    unsigned char * history_ptr(size_t s) { return history_ram.p + s*disk_stride; }
    size_t id(uint32_t layer, uint32_t cell) const {
        if (layer >= cfg.layers || cell >= cfg.cells) throw std::out_of_range("QSA host cell");
        return size_t(layer)*blocks_per_layer + cell/cfg.block_rows;
    }
    size_t offset(uint32_t cell) const { return (cell%cfg.block_rows)*cfg.row_bytes; }
    size_t cell_id(uint32_t layer, uint32_t cell) const { return size_t(layer)*cfg.cells + cell; }

    void io_loop() {
        while (true) {
            disk_read * request = nullptr;
            {
                std::unique_lock<std::mutex> lock(io_mutex);
                io_ready.wait(lock, [&] { return io_stopping || !io_queue.empty(); });
                if (io_stopping && io_queue.empty()) return;
                request = io_queue.front();
                io_queue.pop_front();
            }
            size_t done = 0;
            int error = 0;
#ifdef _WIN32
            error = EINVAL;
#else
            while (done < disk_stride) {
                const off_t offset = off_t(request->block_id*disk_stride + done);
                const ssize_t result = pread(nvme_fd.value, request->dst + done, disk_stride - done, offset);
                if (result < 0 && errno == EINTR) continue;
                if (result <= 0) {
                    error = result < 0 ? errno : EIO;
                    break;
                }
                done += size_t(result);
            }
#endif
            {
                std::lock_guard<std::mutex> lock(request->mutex);
                request->result = int64_t(done);
                request->error = error;
                request->done = true;
            }
            request->complete.notify_one();
        }
    }

    void read_disk_block(size_t b, unsigned char * dst) {
        disk_read request{b, dst};
        const auto start = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(io_mutex);
            io_queue.push_back(&request);
        }
        io_ready.notify_one();
        {
            std::unique_lock<std::mutex> lock(request.mutex);
            request.complete.wait(lock, [&] { return request.done; });
        }
        metrics.nvme_read_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count();
        if (request.result != int64_t(disk_stride)) {
            throw std::runtime_error(std::string("QSA NVMe read failed: ") + std::strerror(request.error));
        }
        metrics.nvme_read_bytes += disk_stride;
        ++metrics.nvme_read_ops;
    }

    void write_disk_block(size_t b, const unsigned char * src) {
#ifdef _WIN32
        (void) b; (void) src;
        throw std::runtime_error("QSA NVMe overflow is not supported on Windows");
#else
        size_t done = 0;
        const auto start = std::chrono::steady_clock::now();
        while (done < disk_stride) {
            const off_t offset = off_t(b*disk_stride + done);
            const ssize_t result = pwrite(nvme_fd.value, src + done, disk_stride - done, offset);
            if (result < 0 && errno == EINTR) continue;
            if (result <= 0) throw std::runtime_error(std::string("QSA NVMe write failed: ") + std::strerror(errno));
            done += size_t(result);
        }
        metrics.nvme_write_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count();
        metrics.nvme_write_bytes += disk_stride;
        ++metrics.nvme_write_ops;
        if (last_read_block == b) last_read_block = absent;
#endif
    }

    void punch_disk_block(size_t b) {
#ifdef __linux__
        const off_t offset = off_t(b*disk_stride);
        if (fallocate(nvme_fd.value, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, offset, disk_stride) != 0) {
            throw std::runtime_error(std::string("QSA NVMe hole punch failed: ") + std::strerror(errno));
        }
        if (last_read_block == b) last_read_block = absent;
#else
        GGML_UNUSED(b);
        throw std::runtime_error("QSA NVMe overflow requires Linux hole punching");
#endif
    }

    void evict_history_slot(size_t s) {
        auto & entry = history_slots[s];
        if (entry.block_id == absent) return;
        auto & block = directory[entry.block_id];
        if (block.history_dirty || !block.disk_valid) {
            if (!block.disk_valid && add(metrics.nvme_resident_bytes, disk_stride) > cfg.nvme_budget) {
                throw std::runtime_error("QSA NVMe overflow budget exhausted");
            }
            write_disk_block(entry.block_id, history_ptr(s));
            if (!block.disk_valid) metrics.nvme_resident_bytes += disk_stride;
            block.disk_valid = true;
            block.history_dirty = false;
        }
        block.history_slot = absent;
        entry = {};
    }

    size_t history_slot_for(size_t b) {
        auto & block = directory[b];
        if (block.history_slot != absent) {
            auto & entry = history_slots[block.history_slot];
            if (entry.block_id == b) {
                entry.last_use = ++epoch;
                ++metrics.ram_history_hits;
                return block.history_slot;
            }
            block.history_slot = absent;
        }
        ++metrics.ram_history_misses;
        const bool from_disk = block.disk_valid;
        if (from_disk) {
            if (last_read_block != b) {
                read_disk_block(b, io_staging.p);
                last_read_block = b;
            }
            punch_disk_block(b);
            block.disk_valid = false;
            metrics.nvme_resident_bytes -= disk_stride;
        }
        size_t victim = absent;
        for (size_t s = 0; s < history_slots.size(); ++s) {
            if (history_slots[s].block_id == absent) { victim = s; break; }
            if (victim == absent || history_slots[s].last_use < history_slots[victim].last_use) victim = s;
        }
        if (victim == absent) throw std::logic_error("QSA RAM history has no evictable block");
        evict_history_slot(victim);
        auto & entry = history_slots[victim];
        entry.block_id = b;
        entry.last_use = ++epoch;
        block.history_slot = victim;
        if (from_disk) {
            std::memcpy(history_ptr(victim), io_staging.p, disk_stride);
        } else {
            std::memset(history_ptr(victim), 0, disk_stride);
        }
        return victim;
    }

    void read_history(size_t b, size_t offset, void * dst, size_t bytes) {
        if (cfg.nvme_path && *cfg.nvme_path) {
            auto & block = directory[b];
            if (block.history_slot != absent && history_slots[block.history_slot].block_id == b) {
                history_slots[block.history_slot].last_use = ++epoch;
                ++metrics.ram_history_hits;
                std::memcpy(dst, history_ptr(block.history_slot) + offset, bytes);
            } else if (block.disk_valid) {
                ++metrics.ram_history_misses;
                if (last_read_block != b) {
                    read_disk_block(b, io_staging.p);
                    last_read_block = b;
                }
                std::memcpy(dst, io_staging.p + offset, bytes);
            } else {
                ++metrics.ram_history_misses;
                std::memset(dst, 0, bytes);
            }
        } else {
            std::memcpy(dst, host_ptr(b) + offset, bytes);
        }
    }

    void write_history(size_t b, size_t offset, const void * src, size_t bytes) {
        if (cfg.nvme_path && *cfg.nvme_path) {
            const size_t s = history_slot_for(b);
            auto & block = directory[b];
            if (block.disk_valid) {
                punch_disk_block(b);
                block.disk_valid = false;
                metrics.nvme_resident_bytes -= disk_stride;
            }
            std::memcpy(history_ptr(s) + offset, src, bytes);
            block.history_dirty = true;
        } else {
            std::memcpy(host_ptr(b) + offset, src, bytes);
        }
    }

    void record(uint8_t kind, uint32_t layer, const uint32_t * cells, size_t count, uint32_t p0 = 0, uint32_t p1 = 0) {
        if (!trace_fp) return;
        const trace_event event{kind, {}, layer, (uint32_t) count, p0, p1};
        std::fwrite(&event, sizeof(event), 1, trace_fp);
        if (count) std::fwrite(cells, sizeof(uint32_t), count, trace_fp);
    }

    uint8_t * direct_layer(uint32_t layer) {
        if (!cfg.direct || layer >= cfg.layers) throw std::out_of_range("direct NVFP4 layer");
        return hot_direct.layer_ptr(layer);
    }

    void prepare() {
        if (cfg.direct) throw std::logic_error("host paging is unavailable for direct NVFP4");
        cu(cudaSetDevice(device));
        if (failed) throw std::runtime_error("QSA host store failed");
        if (live) throw std::logic_error("QSA host tile still leased");
        if (!resident_flushing && resident_flush_hook && resident_dirty()) resident_flush_hook();
        if (pending) {
            const auto start = std::chrono::steady_clock::now();
            cu(cudaEventSynchronize(sync.done));
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
            metrics.lease_wait_ns += elapsed;
            metrics.sync_wait_ns += elapsed;
            pending = false;
        }
        for (auto & s : slots) s.leased = false;
    }

    void sync_stream(cudaStream_t stream) {
        const auto start = std::chrono::steady_clock::now();
        cu(cudaStreamSynchronize(stream));
        metrics.sync_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    }

    void flush_slot(size_t s) {
        auto & entry = slots[s];
        if (!entry.dirty_rows) return;
        size_t bytes = 0;
        for (uint32_t row = 0; row < cfg.block_rows;) {
            if (!(entry.dirty_rows & (1ull << row))) {
                ++row;
                continue;
            }
            const uint32_t first = row;
            while (row < cfg.block_rows && (entry.dirty_rows & (1ull << row))) ++row;
            const size_t offset = size_t(first)*cfg.row_bytes;
            const size_t span = size_t(row - first)*cfg.row_bytes;
            cu(cudaMemcpyAsync(static_cast<unsigned char *>(writeback.p) + offset, slot_ptr(s) + offset,
                    span, cudaMemcpyDeviceToHost, sync.stream));
            bytes += span;
        }
        sync_stream(sync.stream);
        for (uint32_t row = 0; row < cfg.block_rows;) {
            if (!(entry.dirty_rows & (1ull << row))) {
                ++row;
                continue;
            }
            const uint32_t first = row;
            while (row < cfg.block_rows && (entry.dirty_rows & (1ull << row))) ++row;
            const size_t offset = size_t(first)*cfg.row_bytes;
            const size_t span = size_t(row - first)*cfg.row_bytes;
            write_history(entry.block_id, offset, static_cast<unsigned char *>(writeback.p) + offset, span);
        }
        entry.dirty_rows = 0;
        ++metrics.writebacks;
        metrics.d2h_bytes += bytes;
        metrics.d2h_writeback_bytes += bytes;
    }

    size_t hit(size_t b) const {
        const auto & info = directory[b];
        const size_t s = info.slot;
        if (s != absent && slots[s].block_id == b && slots[s].generation == info.generation) return s;
        return absent;
    }

    size_t admit(size_t b) {
        size_t victim = absent;
        for (size_t s = 0; s < slots.size(); ++s) {
            if (slots[s].leased) continue;
            if (slots[s].block_id == absent) { victim = s; break; }
            if (victim == absent || slots[s].last_use < slots[victim].last_use) victim = s;
        }
        if (victim == absent) return absent;
        const bool dirty_victim = slots[victim].dirty_rows != 0;
        flush_slot(victim);
        auto & entry = slots[victim];
        if (entry.block_id != absent) {
            directory[entry.block_id].slot = absent;
            ++metrics.evictions;
            if (dirty_victim) ++metrics.dirty_evictions;
            else ++metrics.clean_evictions;
        }
        auto & block = directory[b];
        block.slot = victim;
        entry = {b, block.generation, ++epoch, 0, true};
        return victim;
    }

    void release(cudaStream_t stream) noexcept {
        const auto status = cudaSetDevice(device);
        if (status == cudaSuccess && cudaEventRecord(sync.done, stream) == cudaSuccess) {
            pending = true;
        } else {
            cudaDeviceSynchronize();
            failed = true;
        }
        live = false;
    }
};

store::store(const config & cfg) : pool(std::make_shared<impl>(cfg)) {
    pool->resident_flush_hook = [this] { flush_resident(); };
}
store::~store() = default;
store::tile::tile(std::shared_ptr<impl> p) : pool(std::move(p)) {}
store::tile::tile(tile && other) noexcept = default;
store::tile::~tile() {
    if (pool) pool->release(consuming ? consumer : pool->sync.stream);
}
const void * store::tile::data(cudaStream_t stream) {
    if (!pool || (consuming && stream != consumer)) throw std::logic_error("invalid QSA host tile consumer");
    cu(cudaSetDevice(pool->device));
    cu(cudaStreamWaitEvent(stream, pool->sync.ready, 0));
    consumer = stream;
    consuming = true;
    return pool->packed.p;
}

void store::tile::copy_to_host(void * dst, size_t bytes) {
    if (!pool || !dst || bytes > pool->cfg.tile_rows*pool->cfg.row_bytes) throw std::invalid_argument("invalid QSA host tile copy");
    auto * src = static_cast<const unsigned char *>(data(nullptr));
    const auto start = std::chrono::steady_clock::now();
    cu(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, nullptr));
    pool->sync_stream(nullptr);
    pool->metrics.d2h_bytes += bytes;
    pool->metrics.d2h_gather_bytes += bytes;
    pool->metrics.copy_to_host_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
}

void store::tile::copy_q4(void * dst, const uint32_t * cells, size_t rows,
        uint32_t active_cells, uint32_t cap, cudaStream_t stream) {
    if (!pool || !dst || !cells || !rows || rows > pool->cfg.tile_rows ||
            active_cells > pool->cfg.cells || cap < active_cells) {
        throw std::invalid_argument("invalid QSA host Q4 tile copy");
    }
    if (pool->cfg.row_bytes != 576) throw std::invalid_argument("QSA host Q4 tile copy requires 576-byte rows");
    auto * p = pool.get();
    for (size_t i = 0; i < rows; ++i) {
        if (cells[i] >= active_cells) throw std::invalid_argument("QSA host Q4 cell exceeds active context");
    }
    const auto * packed = static_cast<const unsigned char *>(data(stream));
    const size_t map_bytes = rows*sizeof(uint32_t);
    std::memcpy(p->q4_cells.p, cells, map_bytes);
    cu(cudaMemcpyAsync(p->device_ptrs.p, p->q4_cells.p, map_bytes, cudaMemcpyHostToDevice, stream));
    p->metrics.h2d_metadata_bytes += map_bytes;
    cu(cudaMemsetAsync(dst, 0, size_t(cap)*576, stream));
    scatter_q4_rows<<<rows, 128, 0, stream>>>(packed, static_cast<const uint32_t *>(p->device_ptrs.p),
            static_cast<unsigned char *>(dst), rows, cap);
    cu(cudaGetLastError());
}

void store::tile::copy_q4_compact(void * dst, size_t rows, uint32_t cap, cudaStream_t stream) {
    if (!pool || !dst || !rows || rows > pool->cfg.tile_rows || rows > cap || pool->cfg.row_bytes != 576) {
        throw std::invalid_argument("invalid QSA compact Q4 tile copy");
    }
    auto * p = pool.get();
    const auto * packed = static_cast<const unsigned char *>(data(stream));
    cu(cudaMemsetAsync(dst, 0, size_t(cap)*576, stream));
    scatter_q4_compact_rows<<<rows, 128, 0, stream>>>(packed, static_cast<unsigned char *>(dst), rows, cap);
    cu(cudaGetLastError());
}

void store::tile::copy_nvfp4_f16_compact(void * dst, size_t rows, uint32_t cap, cudaStream_t stream) {
    if (!pool || !dst || !rows || rows > pool->cfg.tile_rows || rows > cap || pool->cfg.row_bytes != 576) {
        throw std::invalid_argument("invalid QSA compact NVFP4 tile copy");
    }
    const auto * packed = static_cast<const uint8_t *>(data(stream));
    cu(cudaMemsetAsync(dst, 0, size_t(cap)*2048, stream));
    dequantize_nvfp4_cells<<<(uint32_t) rows*2, 256, 0, stream>>>(packed,
            static_cast<uint16_t *>(dst), (uint32_t) rows, cap, nullptr);
    cu(cudaGetLastError());
}

void store::tile::copy_nvfp4_f16_dense(void * dst, const uint32_t * cells, size_t rows,
        uint32_t active_cells, uint32_t cap, cudaStream_t stream) {
    if (!pool || !dst || !cells || !rows || rows > pool->cfg.tile_rows ||
            active_cells > pool->cfg.cells || cap < active_cells) {
        throw std::invalid_argument("invalid QSA NVFP4 dense tile copy");
    }
    if (pool->cfg.row_bytes != 576) throw std::invalid_argument("QSA NVFP4 dense tile copy requires 576-byte rows");
    auto * p = pool.get();
    for (size_t i = 0; i < rows; ++i) {
        if (cells[i] >= active_cells) throw std::invalid_argument("QSA host NVFP4 cell exceeds active context");
    }
    const auto * packed = static_cast<const uint8_t *>(data(stream));
    const size_t map_bytes = rows*sizeof(uint32_t);
    if (map_bytes > p->device_ptr_bytes) throw std::invalid_argument("QSA NVFP4 cell map exceeds workspace");
    std::memcpy(p->q4_cells.p, cells, map_bytes);
    cu(cudaMemcpyAsync(p->device_ptrs.p, p->q4_cells.p, map_bytes, cudaMemcpyHostToDevice, stream));
    p->metrics.h2d_metadata_bytes += map_bytes;
    cu(cudaMemsetAsync(dst, 0, size_t(cap)*2048, stream));
    dequantize_nvfp4_cells<<<(uint32_t) rows*2, 256, 0, stream>>>(packed,
            static_cast<uint16_t *>(dst), (uint32_t) rows, cap,
            static_cast<const uint32_t *>(p->device_ptrs.p));
    cu(cudaGetLastError());
}

bool store::ensure_layer_buffers() {
    auto & p = *pool;
    if (p.cfg.direct) return false;
    // At large contexts the whole-layer buffers (2 x cells x row_bytes) can exceed
    // the free device memory next to the expert banks; the DMA staging path below
    // remains correct without them.
    if (const char * gate = std::getenv("BEL_QSA_NO_LAYER_BUFS")) {
        if (gate[0] == '1' && gate[1] == '\0') return false;
    }
    if (p.layer_bufs_ready || p.resident_ready) return true;
    if (p.cfg.gpu_resident) {
        const size_t bytes = mul(p.cfg.cells, p.cfg.row_bytes);
        try {
            p.resident_bufs.clear();
            for (uint32_t i = 0; i < p.cfg.layers; ++i) {
                p.resident_bufs.push_back(std::make_unique<device_buffer>());
                p.resident_bufs.back()->allocate(bytes);
            }
        } catch (...) {
            p.resident_bufs.clear();
            p.resident_active = false;
            goto fallback;
        }
        p.resident_upto.assign(p.cfg.layers, 0);
        if (p.host_upto.size() != p.cfg.layers) p.host_upto.assign(p.cfg.layers, 0);
        p.resident_active = true;
        p.resident_ready = true;
        p.metrics.gpu_resident_bytes = mul(size_t(p.cfg.layers), bytes);
        return true;
    }
fallback:
    const size_t bytes = mul(p.cfg.cells, p.cfg.row_bytes);
    try {
        p.layer_bufs[0].allocate(bytes);
        p.layer_bufs[1].allocate(bytes);
    } catch (...) {
        if (p.layer_bufs[0].p) { cudaFree(p.layer_bufs[0].p); p.layer_bufs[0].p = nullptr; }
        if (p.layer_bufs[1].p) { cudaFree(p.layer_bufs[1].p); p.layer_bufs[1].p = nullptr; }
        return false;
    }
    p.layer_bufs_ready = true;
    return true;
}

void store::flush_resident() {
    auto & p = *pool;
    if (!p.resident_active || p.resident_flushing) return;
    if (!p.resident_dirty()) {
        // No ownership transfer pending; still release the GPU buffers.
        // The device sync drains any queued kernels referencing them
        // (resident graphs carry custom ops, so no CUDA graph can hold
        // these pointers).
        cu(cudaDeviceSynchronize());
        p.resident_bufs.clear();
        p.resident_active = false;
        p.resident_ready = false;
        p.metrics.gpu_resident_bytes = 0;
        for (auto & u : p.resident_upto) u = 0;
        return;
    }
    p.resident_flushing = true;
    try {
        cu(cudaDeviceSynchronize());
        std::vector<uint32_t> cells;
        for (uint32_t layer = 0; layer < p.cfg.layers; ++layer) {
            uint32_t from = p.host_upto[layer];
            const uint32_t to = p.resident_upto[layer];
            auto * dev = static_cast<unsigned char *>((*p.resident_bufs[layer]).p);
            while (from < to) {
                const uint32_t n = std::min<uint32_t>(p.max_write_rows, to - from);
                cu(cudaMemcpyAsync(p.stage.p, dev + size_t(from)*p.cfg.row_bytes,
                        size_t(n)*p.cfg.row_bytes, cudaMemcpyDeviceToHost, p.sync.stream));
                cu(cudaStreamSynchronize(p.sync.stream));
                cells.resize(n);
                for (uint32_t i = 0; i < n; ++i) cells[i] = from + i;
                write_rows(layer, cells.data(), p.stage.p, n);
                p.metrics.d2h_bytes += size_t(n)*p.cfg.row_bytes;
                p.metrics.d2h_writeback_bytes += size_t(n)*p.cfg.row_bytes;
                from += n;
            }
            p.host_upto[layer] = to;
            p.resident_upto[layer] = 0;
        }
    } catch (...) {
        p.resident_flushing = false;
        p.failed = true;
        throw;
    }
    p.resident_flushing = false;
    // Ownership transferred to the host store: release the GPU buffers so
    // decode placement reclaims the VRAM. The next resident session
    // reallocates via ensure_layer_buffers() (graph-build gate).
    p.resident_bufs.clear();
    p.resident_active = false;
    p.resident_ready = false;
    p.metrics.gpu_resident_bytes = 0;
}

uint32_t store::load_layer(uint32_t layer, uint32_t first_cell, cudaStream_t consumer) {
    auto & p = *pool;
    (void) consumer;
    if (p.resident_active) {
        p.resident_flushing = true;
        p.prepare();
        p.resident_flushing = false;
        p.resident_layer = layer;
        p.resident_first = first_cell;
        if (first_cell > p.resident_upto[layer]) {
            auto * dev = static_cast<unsigned char *>((*p.resident_bufs[layer]).p);
            const uint32_t chunk_rows = (uint32_t) std::max<size_t>(p.cfg.block_rows,
                    (p.stage_bytes / p.cfg.row_bytes / p.cfg.block_rows) * p.cfg.block_rows);
            for (uint32_t base = p.resident_upto[layer]; base < first_cell; base += chunk_rows) {
                const uint32_t rows = std::min(chunk_rows, first_cell - base);
                for (uint32_t off = 0; off < rows; ) {
                    const uint32_t cell = base + off;
                    const uint32_t rows_in_block = std::min<uint32_t>(p.cfg.block_rows - cell % p.cfg.block_rows, rows - off);
                    p.read_history(p.id(layer, cell), p.offset(cell),
                            static_cast<unsigned char *>(p.stage.p) + size_t(off)*p.cfg.row_bytes,
                            size_t(rows_in_block)*p.cfg.row_bytes);
                    off += rows_in_block;
                }
                cu(cudaMemcpyAsync(dev + size_t(base)*p.cfg.row_bytes, p.stage.p,
                        size_t(rows)*p.cfg.row_bytes, cudaMemcpyHostToDevice, p.sync.stream));
                cu(cudaStreamSynchronize(p.sync.stream));
                p.metrics.h2d_bytes += size_t(rows)*p.cfg.row_bytes;
                p.metrics.h2d_gather_row_bytes += size_t(rows)*p.cfg.row_bytes;
            }
            p.resident_upto[layer] = first_cell;
        }
        cu(cudaEventRecord(p.sync.ready, p.sync.stream));
        return layer;
    }
    if (!p.layer_bufs_ready) throw std::logic_error("QSA layer buffers not allocated");
    p.prepare();
    const uint32_t slot = p.layer_counter++ % 2;
    p.layer_slot = slot;
    if (first_cell) {
        auto * dev = static_cast<unsigned char *>(p.layer_bufs[slot].p);
        const uint32_t chunk_rows = (uint32_t) std::max<size_t>(p.cfg.block_rows,
                (p.stage_bytes / p.cfg.row_bytes / p.cfg.block_rows) * p.cfg.block_rows);
        for (uint32_t base = 0; base < first_cell; base += chunk_rows) {
            const uint32_t rows = std::min(chunk_rows, first_cell - base);
            for (uint32_t off = 0; off < rows; ) {
                const uint32_t cell = base + off;
                const uint32_t rows_in_block = std::min<uint32_t>(p.cfg.block_rows - cell % p.cfg.block_rows, rows - off);
                p.read_history(p.id(layer, cell), p.offset(cell),
                        static_cast<unsigned char *>(p.stage.p) + size_t(off)*p.cfg.row_bytes,
                        size_t(rows_in_block)*p.cfg.row_bytes);
                off += rows_in_block;
            }
            cu(cudaMemcpyAsync(dev + size_t(base)*p.cfg.row_bytes, p.stage.p,
                    size_t(rows)*p.cfg.row_bytes, cudaMemcpyHostToDevice, p.sync.stream));
            cu(cudaStreamSynchronize(p.sync.stream));
            p.metrics.h2d_bytes += size_t(rows)*p.cfg.row_bytes;
            p.metrics.h2d_gather_row_bytes += size_t(rows)*p.cfg.row_bytes;
        }
    }
    cu(cudaEventRecord(p.sync.ready, p.sync.stream));
    return slot;
}

void store::append_layer_rows(const void * kk, const void * vv, const int64_t * cells,
        uint32_t rows, cudaStream_t stream) {
    auto & p = *pool;
    if (!(p.layer_bufs_ready || p.resident_active) || !kk || !vv || !cells || !rows) {
        throw std::invalid_argument("invalid QSA layer append");
    }
    const cudaStream_t s = stream ? stream : p.sync.stream;
    cu(cudaStreamWaitEvent(s, p.sync.ready, 0));
    append_rows_kernel<<<(rows), 256, 0, s>>>(
        static_cast<const uint8_t *>(kk), static_cast<const uint8_t *>(vv), cells,
        p.active_layer_buf(), rows, p.cfg.cells);
    cu(cudaGetLastError());
    if (!stream) cu(cudaStreamSynchronize(s));
    if (p.resident_active) {
        uint32_t & up = p.resident_upto[p.resident_layer];
        up = std::max(up, p.resident_first + rows);
    }
}

void store::dequant_layer_tiles(const int32_t * ids, size_t stride, size_t width,
        uint32_t cap, uint32_t sel_len, void * dst_f16, int32_t * kv_rows,
        uint16_t * mask, cudaStream_t stream) {
    layer_tiles_impl(ids, stride, width, cap, sel_len, dst_f16, kv_rows, mask, stream, 7);
}

void store::remap_layer_tiles(const int32_t * ids, size_t stride, size_t width,
        uint32_t sel_len, int32_t * kv_rows, uint16_t * mask, cudaStream_t stream) {
    layer_tiles_impl(ids, stride, width, 0, sel_len, nullptr, kv_rows, mask, stream, 6);
}

void store::mask_layer_tiles(const int32_t * ids, size_t stride, size_t width,
        uint32_t sel_len, uint16_t * mask, cudaStream_t stream) {
    layer_tiles_impl(ids, stride, width, 0, sel_len, nullptr, nullptr, mask, stream, 4);
}

void store::layer_tiles_impl(const int32_t * ids, size_t stride, size_t width,
        uint32_t cap, uint32_t sel_len, void * dst_f16, int32_t * kv_rows,
        uint16_t * mask, cudaStream_t stream, int mode) {
    auto & p = *pool;
    const cudaStream_t s = stream ? stream : p.sync.stream;
    if (!(p.layer_bufs_ready || p.resident_active) || !ids || !stride || !width) {
        throw std::invalid_argument("invalid QSA layer tiles");
    }
    const uint32_t words = (p.cfg.cells + 31)/32;
    const size_t bitmap_off = 0;
    const size_t invalid_off = size_t(words)*4;
    const size_t prefix_off = invalid_off + 4;
    const size_t union_off = prefix_off + size_t(words + 1)*4;
    if (union_off + size_t(p.cfg.tile_rows)*4 > p.device_ptr_bytes) {
        throw std::invalid_argument("QSA layer bitmap workspace exceeds buffers");
    }
    auto * base = static_cast<uint8_t *>(p.device_ptrs.p);
    auto * bitmap = reinterpret_cast<uint32_t *>(base + bitmap_off);
    auto * invalid = reinterpret_cast<uint32_t *>(base + invalid_off);
    auto * prefix = reinterpret_cast<uint32_t *>(base + prefix_off);
    auto * union_cells = reinterpret_cast<uint32_t *>(base + union_off);
    const size_t total = stride*width;
    if (mode == 4 && !kv_rows) {
        remap_layer_rows<<<(unsigned int)((total + 255)/256), 256, 0, s>>>(
            ids, nullptr, nullptr, nullptr, mask, stride, width, p.cfg.cells, sel_len);
        cu(cudaGetLastError());
        if (!stream) cu(cudaStreamSynchronize(s));
        return;
    }
    cu(cudaMemsetAsync(bitmap, 0, (size_t(words)*4 + 4), s));
    mark_selected_cells<<<(unsigned int)((total + 255)/256), 256, 0, s>>>(ids, bitmap, invalid, total, p.cfg.cells);
    popcount_words<<<(words + 255)/256, 256, 0, s>>>(bitmap, prefix, words);
    scan_word_prefix<<<1, 32, 0, s>>>(prefix, words);
    if (mode & 1) {
        expand_bitmap<<<words, 1, 0, s>>>(bitmap, prefix, union_cells, words, cap);
        unpack_indexed_nvfp4<<<std::min(cap, 2048u)*2, 256, 0, s>>>(p.active_layer_buf(),
            static_cast<uint16_t *>(dst_f16), cap, union_cells, prefix + words, p.cfg.cells);
    }
    if ((mode & 6) && (kv_rows || mask)) {
        remap_layer_rows<<<(unsigned int)((total + 255)/256), 256, 0, s>>>(
            ids, bitmap, prefix, kv_rows, mask, stride, width, p.cfg.cells, sel_len);
    }
    cu(cudaGetLastError());
    if (!stream) cu(cudaStreamSynchronize(s));
}

void store::writeback_layer_rows(uint32_t layer, const int64_t * cells, uint32_t rows,
        cudaStream_t stream) {
    auto & p = *pool;
    if (!rows) return;
    if (p.resident_active) {
        // Rows stay on the GPU; flush_resident() copies them to the host at
        // the next host-side operation. Verify the sequential-append
        // contract the range tracking relies on; widen conservatively.
        bool sequential = layer == p.resident_layer && cells[0] == p.resident_first;
        uint32_t max_cell = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            sequential = sequential && cells[r] == cells[0] + int64_t(r);
            max_cell = std::max(max_cell, (uint32_t) cells[r] + 1);
        }
        if (!sequential) {
            if (cells[0] < int64_t(p.host_upto[layer])) p.host_upto[layer] = 0;
            p.resident_upto[layer] = std::max(p.resident_upto[layer], max_cell);
        }
        return;
    }
    if (!p.layer_bufs_ready || !cells) {
        throw std::invalid_argument("invalid QSA layer writeback");
    }
    cu(cudaEventRecord(p.sync.done, stream));
    p.pending = true;
    cu(cudaStreamWaitEvent(p.sync.stream, p.sync.done, 0));
    const auto * dev = static_cast<const unsigned char *>(p.layer_bufs[p.layer_slot].p);
    const size_t chunk_rows = std::max<size_t>(1, p.stage_bytes / p.cfg.row_bytes);
    std::vector<uint32_t> cell_ids;
    cell_ids.reserve(rows);
    for (uint32_t r = 0; r < rows; ++r) cell_ids.push_back((uint32_t) cells[r]);
    for (uint32_t base = 0; base < rows; base += (uint32_t) chunk_rows) {
        const uint32_t n = std::min<uint32_t>((uint32_t) chunk_rows, rows - base);
        bool contiguous = true;
        for (uint32_t r = 1; r < n; ++r) {
            if (cells[base + r] != cells[base] + r) { contiguous = false; break; }
        }
        if (contiguous) {
            cu(cudaMemcpyAsync(p.stage.p, dev + size_t(cells[base])*p.cfg.row_bytes,
                    size_t(n)*p.cfg.row_bytes, cudaMemcpyDeviceToHost, p.sync.stream));
            cu(cudaStreamSynchronize(p.sync.stream));
            write_rows(layer, cell_ids.data() + base, p.stage.p, n);
        } else {
            for (uint32_t r = 0; r < n; ++r) {
                cu(cudaMemcpyAsync(p.stage.p, dev + size_t(cells[base + r])*p.cfg.row_bytes,
                        p.cfg.row_bytes, cudaMemcpyDeviceToHost, p.sync.stream));
                cu(cudaStreamSynchronize(p.sync.stream));
                write_rows(layer, cell_ids.data() + base + r, p.stage.p, 1);
            }
        }
        p.metrics.d2h_bytes += size_t(n)*p.cfg.row_bytes;
        p.metrics.d2h_writeback_bytes += size_t(n)*p.cfg.row_bytes;
    }
    p.live = false;
    cu(cudaEventRecord(p.sync.ready, p.sync.stream));
}

void quantize_nvfp4_cuda(const void * src, uint32_t src_kind, uint32_t rows,
        size_t src_stride, void * dst, cudaStream_t stream) {
    if (!src || !dst || !rows || src_kind > 2) throw std::invalid_argument("invalid NVFP4 quantize arguments");
    quantize_nvfp4_head_rows<<<rows*2, 256, 0, stream>>>(src, src_kind, rows, src_stride, dst);
    cu(cudaGetLastError());
}

const void * store::history_prefix(uint32_t layer, uint32_t cells) {
    auto & p = *pool;
    if (!cells || cells > p.cfg.cells || layer >= p.cfg.layers || p.cfg.row_bytes != 576 || p.cfg.direct || (p.cfg.nvme_path && *p.cfg.nvme_path)) {
        throw std::invalid_argument("expected RAM-backed QSA prefix");
    }
    flush();
    return p.host_ptr(p.id(layer, 0));
}

void store::seed(uint32_t layer, const void * rows, size_t bytes) {
    auto & p = *pool;
    p.sel_cache_valid = false;
    const size_t first = p.id(layer, 0);
    if (!rows || bytes != mul(p.cfg.cells, p.cfg.row_bytes)) throw std::invalid_argument("QSA host layer byte count");
    p.prepare();
    if (p.resident_active) { p.resident_upto[layer] = 0; p.host_upto[layer] = 0; }
    for (size_t b = first; b < first + p.blocks_per_layer; ++b) {
        const size_t s = p.hit(b);
        if (s != impl::absent) p.slots[s] = {};
        p.directory[b].slot = impl::absent;
        ++p.directory[b].generation;
        if (p.cfg.nvme_path && *p.cfg.nvme_path) {
            auto & block = p.directory[b];
            if (block.history_slot != impl::absent) p.history_slots[block.history_slot] = {};
            if (block.disk_valid) {
                p.punch_disk_block(b);
                p.metrics.nvme_resident_bytes -= p.disk_stride;
            }
            block.history_slot = impl::absent;
            block.history_dirty = false;
            block.disk_valid = false;
        }
    }
    const auto * data = static_cast<const unsigned char *>(rows);
    if (p.cfg.nvme_path && *p.cfg.nvme_path) {
        for (size_t b = first; b < first + p.blocks_per_layer; ++b) {
            const size_t s = p.history_slot_for(b);
            std::memset(p.history_ptr(s), 0, p.disk_stride);
            const uint32_t first_cell = (b - first)*p.cfg.block_rows;
            const uint32_t count = std::min<uint32_t>(p.cfg.block_rows, p.cfg.cells - first_cell);
            std::memcpy(p.history_ptr(s), data + size_t(first_cell)*p.cfg.row_bytes,
                    size_t(count)*p.cfg.row_bytes);
            p.directory[b].history_dirty = true;
        }
    } else {
        std::memcpy(p.host_ptr(first), rows, bytes);
    }
    for (uint32_t cell = 0; cell < p.cfg.cells; ++cell) {
        p.cell_hash[p.cell_id(layer, cell)] = fingerprint(data + size_t(cell)*p.cfg.row_bytes, p.cfg.row_bytes);
    }
    std::fill(p.cell_state.begin() + size_t(layer)*p.cfg.cells,
            p.cell_state.begin() + size_t(layer + 1)*p.cfg.cells, 1);
}

void store::seq_rm(uint32_t layer, uint32_t p0, uint32_t p1) {
    auto & p = *pool;
    p.sel_cache_valid = false;
    if (layer >= p.cfg.layers || p0 > p1 || p1 > p.cfg.cells) throw std::out_of_range("QSA host cell");
    if (p0 == p1) return;
    if (p.cfg.direct) {
        const uint32_t end = std::min(p1, p.hot_direct.mapped_cells);
        if (p0 < end) {
            cu(cudaSetDevice(p.device));
            cu(cudaDeviceSynchronize());
            cu(cudaMemset(p.direct_layer(layer) + size_t(p0)*576, 0, size_t(end - p0)*576));
            const size_t w0 = p0/32;
            const size_t w1 = (end - 1)/32;
            const size_t nw = w1 - w0 + 1;
            std::vector<uint32_t> words(nw);
            cu(cudaMemcpy(words.data(), p.direct_valid_layer(layer) + w0, nw*sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (uint32_t cell = p0; cell < end; ++cell) {
                uint32_t & w = words[cell/32 - w0];
                const uint32_t mask = 1u << (cell % 32);
                if (w & mask) {
                    p.direct_mark_removed(layer, cell);
                    w &= ~mask;
                    ++p.metrics.ownership_invalidations;
                }
            }
            cu(cudaMemcpy(p.direct_valid_layer(layer) + w0, words.data(), nw*sizeof(uint32_t), cudaMemcpyHostToDevice));
            cu(cudaDeviceSynchronize());
        }
        return;
    }
    p.prepare(); // waits for the released consumer event, refuses a live tile
    if (p.resident_active) { p.resident_upto[layer] = 0; p.host_upto[layer] = 0; }
    p.record('R', layer, nullptr, 0, p0, p1);
    const size_t first = p.id(layer, p0);
    const size_t last  = p.id(layer, p1 - 1);
    for (size_t b = first; b <= last; ++b) {
        const size_t s = p.hit(b);
        if (s != impl::absent) {
            p.flush_slot(s); // exact bytes back to history before invalidation
            p.slots[s] = {};
            ++p.metrics.evictions;
            ++p.metrics.ownership_invalidations;
        }
        p.directory[b].slot = impl::absent;
        ++p.directory[b].generation;
    }
    for (uint32_t cell = p0; cell < p1; ++cell) {
        auto & state = p.cell_state[p.cell_id(layer, cell)];
        if (state == 1) {
            state = 2;
            p.cell_hash[p.cell_id(layer, cell)] = 0;
        }
    }
}

void store::prepare_seq_rm(uint32_t layer, uint32_t p0, uint32_t p1) {
    auto & p = *pool;
    if (layer >= p.cfg.layers || p0 > p1 || p1 > p.cfg.cells) throw std::out_of_range("QSA host cell");
    if (p0 == p1 || p.cfg.direct) return;
    p.prepare();
    const size_t first = p.id(layer, p0);
    const size_t last = p.id(layer, p1 - 1);
    for (size_t b = first; b <= last; ++b) {
        const size_t s = p.hit(b);
        if (s != impl::absent) p.flush_slot(s);
    }
}

void store::seq_cp(uint32_t layer, uint32_t p0, uint32_t p1, uint32_t dst0) {
    auto & p = *pool;
    p.sel_cache_valid = false;
    if (layer >= p.cfg.layers || p0 > p1 || p1 > p.cfg.cells || dst0 > p.cfg.cells - (p1 - p0)) {
        throw std::out_of_range("QSA host cell");
    }
    if (p0 == p1 || p0 == dst0) return;
    if (p.cfg.direct) {
        const uint32_t count = p1 - p0;
        if (dst0 + count > p.hot_direct.mapped_cells) {
            p.hot_direct.grow(dst0 + count, nullptr);
            p.metrics.gpu_hot_bytes = p.hot_direct.mapped_bytes();
            p.metrics.direct_mapped_cells = p.hot_direct.mapped_cells;
        }
        cu(cudaSetDevice(p.device));
        cu(cudaDeviceSynchronize());
        uint8_t * base = p.direct_layer(layer);
        const size_t bytes = size_t(count)*576;
        if (dst0 + count > p0 && p0 + count > dst0) {
            device_buffer tmp;
            tmp.allocate(bytes);
            cu(cudaMemcpy(tmp.p, base + size_t(p0)*576, bytes, cudaMemcpyDeviceToDevice));
            cu(cudaMemcpy(base + size_t(dst0)*576, tmp.p, bytes, cudaMemcpyDeviceToDevice));
        } else {
            cu(cudaMemcpy(base + size_t(dst0)*576, base + size_t(p0)*576, bytes, cudaMemcpyDeviceToDevice));
        }
        cu(cudaDeviceSynchronize());
        std::vector<uint32_t> words(p.direct_valid_words);
        cu(cudaMemcpy(words.data(), p.direct_valid_layer(layer), words.size()*sizeof(uint32_t), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> src_bits(count, 0);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t sc = p0 + i;
            src_bits[i] = (uint8_t) ((words[sc/32] >> (sc % 32)) & 1u);
        }
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t dc = dst0 + i;
            uint32_t & dw = words[dc/32];
            const uint32_t mask = 1u << (dc % 32);
            if (src_bits[i]) {
                dw |= mask;
                p.direct_clear_removed(layer, dc);
            } else {
                if (dw & mask) p.direct_mark_removed(layer, dc);
                dw &= ~mask;
            }
        }
        cu(cudaMemcpy(p.direct_valid_layer(layer), words.data(), words.size()*sizeof(uint32_t), cudaMemcpyHostToDevice));
        cu(cudaDeviceSynchronize());
        return;
    }
    p.prepare();
    if (p.resident_active) { p.resident_upto[layer] = 0; p.host_upto[layer] = 0; }
    // the source must be exact in history before it is copied
    for (size_t b = p.id(layer, p0); b <= p.id(layer, p1 - 1); ++b) {
        const size_t s = p.hit(b);
        if (s != impl::absent) p.flush_slot(s);
    }
    // destination bytes are preserved before being replaced, then invalidated
    for (size_t b = p.id(layer, dst0); b <= p.id(layer, dst0 + (p1 - p0) - 1); ++b) {
        const size_t s = p.hit(b);
        if (s != impl::absent) {
            p.flush_slot(s);
            p.slots[s] = {};
            ++p.metrics.evictions;
            ++p.metrics.ownership_invalidations;
        }
        p.directory[b].slot = impl::absent;
        ++p.directory[b].generation;
    }
    auto * row = static_cast<unsigned char *>(p.stage.p);
    const uint32_t count = p1 - p0;
    const bool backward = dst0 > p0 && dst0 < p1;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t offset = backward ? count - 1 - i : i;
        p.read_history(p.id(layer, p0 + offset), p.offset(p0 + offset), row, p.cfg.row_bytes);
        p.write_history(p.id(layer, dst0 + offset), p.offset(dst0 + offset), row, p.cfg.row_bytes);
        p.cell_hash[p.cell_id(layer, dst0 + offset)] = fingerprint(row, p.cfg.row_bytes);
    }
    std::fill(p.cell_state.begin() + size_t(layer)*p.cfg.cells + dst0,
            p.cell_state.begin() + size_t(layer)*p.cfg.cells + dst0 + count, 1);
}

void store::seq_add(uint32_t, uint32_t, uint32_t, int32_t) {
    throw std::logic_error("QSA host store context shift is not implemented");
}

void store::state_save(std::vector<unsigned char> &) const {
    throw std::logic_error("QSA host store state save is not implemented");
}

void store::state_restore(const std::vector<unsigned char> &) {
    throw std::logic_error("QSA host store state restore is not implemented");
}

void store::write(uint32_t layer, uint32_t cell, const void * row) {
    auto & p = *pool;
    p.sel_cache_valid = false;
    const size_t b = p.id(layer, cell);
    if (!row) throw std::invalid_argument("missing QSA host write row");
    p.prepare();
    const auto start = std::chrono::steady_clock::now();
    try {
        p.record('W', layer, &cell, 1);
        size_t s = p.hit(b);
        const size_t off = p.offset(cell);
        const uint64_t hash = fingerprint(static_cast<const unsigned char *>(row), p.cfg.row_bytes);
        const size_t cid = p.cell_id(layer, cell);
        auto & cell_state = p.cell_state[cid];
        if (cell_state == 1) {
            if (p.cell_hash[cid] == hash) ++p.metrics.repeated_write_same_hash;
            else ++p.metrics.repeated_write_changed_hash;
        }
        if (s == impl::absent) {
            s = p.admit(b);
            if (s == impl::absent) throw std::logic_error("QSA host write has no evictable block");
            p.read_history(b, 0, p.stage.p, p.block_bytes);
            std::memcpy(static_cast<unsigned char *>(p.stage.p) + off, row, p.cfg.row_bytes);
            cu(cudaMemcpyAsync(p.slot_ptr(s), p.stage.p, p.block_bytes, cudaMemcpyHostToDevice, p.sync.stream));
            p.metrics.h2d_bytes += p.block_bytes;
            p.metrics.h2d_write_block_load_bytes += p.block_bytes;
        } else {
            std::memcpy(p.stage.p, row, p.cfg.row_bytes);
            cu(cudaMemcpyAsync(p.slot_ptr(s) + off, p.stage.p, p.cfg.row_bytes, cudaMemcpyHostToDevice, p.sync.stream));
            p.metrics.h2d_bytes += p.cfg.row_bytes;
        }
        p.slots[s].generation = ++p.directory[b].generation;
        p.slots[s].dirty_rows |= 1ull << (cell % p.cfg.block_rows);
        p.slots[s].last_use = ++p.epoch;
        if (cell_state == 2) ++p.metrics.cell_reuses;
        cell_state = 1;
        p.cell_hash[cid] = hash;
        p.metrics.h2d_write_input_bytes += p.cfg.row_bytes;
        p.sync_stream(p.sync.stream);
        p.metrics.write_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    } catch (...) {
        p.failed = true;
        throw;
    }
}

void store::write_rows(uint32_t layer, const uint32_t * cells, const void * rows, size_t count) {
    auto & p = *pool;
    p.sel_cache_valid = false;
    if (layer >= p.cfg.layers || (count && (!cells || !rows)) || count > p.max_write_rows) {
        throw std::invalid_argument("invalid QSA host write batch");
    }
    if (!count) return;
    p.prepare();
    const auto start = std::chrono::steady_clock::now();
    try {
        std::vector<size_t> order(count);
        for (size_t i = 0; i < count; ++i) {
            p.id(layer, cells[i]);
            order[i] = i;
        }
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return cells[a] < cells[b]; });
        for (size_t i = 1; i < count; ++i) {
            if (cells[order[i - 1]] == cells[order[i]]) throw std::invalid_argument("duplicate QSA host write cell");
        }
        if (p.trace_fp) {
            std::vector<uint32_t> trace_cells(count);
            for (size_t i = 0; i < count; ++i) trace_cells[i] = cells[order[i]];
            p.record('W', layer, trace_cells.data(), trace_cells.size());
        }

        auto * staged = static_cast<unsigned char *>(p.stage.p);
        auto * offsets = static_cast<uint32_t *>(p.ptrs.p);
        const auto * src = static_cast<const unsigned char *>(rows);
        for (size_t i = 0; i < count; ++i) {
            const uint32_t cell = cells[order[i]];
            std::memcpy(staged + i*p.cfg.row_bytes, src + order[i]*p.cfg.row_bytes, p.cfg.row_bytes);
            offsets[i] = p.offset(cell);
        }

        const size_t data_bytes = count*p.cfg.row_bytes;
        cu(cudaMemcpyAsync(p.device_write.p, staged, data_bytes, cudaMemcpyHostToDevice, p.sync.stream));
        cu(cudaMemcpyAsync(p.device_ptrs.p, offsets, count*sizeof(uint32_t), cudaMemcpyHostToDevice, p.sync.stream));
        auto * device_offsets = static_cast<const uint32_t *>(p.device_ptrs.p);
        auto * device_rows = static_cast<const unsigned char *>(p.device_write.p);

        for (size_t i = 0; i < count;) {
            const size_t b = p.id(layer, cells[order[i]]);
            size_t end = i + 1;
            while (end < count && p.id(layer, cells[order[end]]) == b) ++end;
            const uint32_t block_first = (cells[order[i]]/p.cfg.block_rows)*p.cfg.block_rows;
            const uint32_t block_end = std::min<uint32_t>(block_first + p.cfg.block_rows, p.cfg.cells);
            const bool replaces_block = cells[order[i]] == block_first && cells[order[end - 1]] + 1 == block_end && end - i == block_end - block_first;
            size_t s = p.hit(b);
            if (s == impl::absent) {
                s = p.admit(b);
                if (s == impl::absent) throw std::logic_error("QSA host write has no evictable block");
                if (!replaces_block) {
                    if (p.cfg.nvme_path && *p.cfg.nvme_path) {
                        p.read_history(b, 0, p.writeback.p, p.block_bytes);
                        cu(cudaMemcpyAsync(p.slot_ptr(s), p.writeback.p, p.block_bytes, cudaMemcpyHostToDevice, p.sync.stream));
                        p.sync_stream(p.sync.stream);
                    } else {
                        cu(cudaMemcpyAsync(p.slot_ptr(s), p.host_ptr(b), p.block_bytes, cudaMemcpyHostToDevice, p.sync.stream));
                    }
                    p.metrics.h2d_bytes += p.block_bytes;
                    p.metrics.h2d_write_block_load_bytes += p.block_bytes;
                }
            }
            scatter<<<(end - i + 3)/4, 128, 0, p.sync.stream>>>(device_rows + i*p.cfg.row_bytes,
                    p.slot_ptr(s), device_offsets + i, p.cfg.row_bytes, end - i);
            cu(cudaGetLastError());
            auto & slot = p.slots[s];
            for (size_t j = i; j < end; ++j) {
                slot.generation = ++p.directory[b].generation;
                const uint32_t cell = cells[order[j]];
                const size_t cid = p.cell_id(layer, cell);
                const unsigned char * input = src + order[j]*p.cfg.row_bytes;
                const uint64_t hash = fingerprint(input, p.cfg.row_bytes);
                auto & cell_state = p.cell_state[cid];
                if (cell_state == 1) {
                    if (p.cell_hash[cid] == hash) ++p.metrics.repeated_write_same_hash;
                    else ++p.metrics.repeated_write_changed_hash;
                }
                if (cell_state == 2) ++p.metrics.cell_reuses;
                cell_state = 1;
                p.cell_hash[cid] = hash;
                slot.dirty_rows |= 1ull << (cell % p.cfg.block_rows);
            }
            slot.last_use = ++p.epoch;
            slot.leased = false;
            i = end;
        }
        p.metrics.h2d_bytes += data_bytes;
        p.metrics.h2d_write_input_bytes += data_bytes;
        p.metrics.h2d_metadata_bytes += count*sizeof(uint32_t);
        p.sync_stream(p.sync.stream);
        p.metrics.write_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
    } catch (...) {
        p.failed = true;
        throw;
    }
}

void store::read(uint32_t layer, uint32_t cell, void * row) {
    auto & p = *pool;
    const size_t b = p.id(layer, cell);
    if (!row) throw std::invalid_argument("missing QSA host read row");
    if (p.cfg.direct) {
        if (cell >= p.hot_direct.mapped_cells) {
            std::memset(row, 0, 576);
            return;
        }
        cu(cudaSetDevice(p.device));
        cu(cudaDeviceSynchronize());
        cu(cudaMemcpy(row, p.direct_layer(layer) + size_t(cell)*576, 576, cudaMemcpyDeviceToHost));
        return;
    }
    p.prepare();
    try {
        if (const size_t s = p.hit(b); s != impl::absent) p.flush_slot(s);
        p.read_history(b, p.offset(cell), row, p.cfg.row_bytes);
    } catch (...) {
        p.failed = true;
        throw;
    }
}

void store::flush() {
    auto & p = *pool;
    p.prepare();
    try {
        for (size_t s = 0; s < p.slots.size(); ++s) p.flush_slot(s);
    } catch (...) {
        p.failed = true;
        throw;
    }
}

store::tile store::gather(uint32_t layer, const std::vector<uint32_t> & sorted_cells) {
    auto & p = *pool;
    if (layer >= p.cfg.layers || sorted_cells.empty() || sorted_cells.size() > p.cfg.tile_rows ||
            sorted_cells.back() >= p.cfg.cells || !std::is_sorted(sorted_cells.begin(), sorted_cells.end()) ||
            std::adjacent_find(sorted_cells.begin(), sorted_cells.end()) != sorted_cells.end()) {
        throw std::invalid_argument("invalid QSA host gather cells");
    }
    p.prepare();
    p.record('G', layer, sorted_cells.data(), sorted_cells.size());
    auto * staged = static_cast<unsigned char *>(p.stage.p);
    auto * dev_staged = static_cast<unsigned char *>(p.device_stage.p);
    auto ** ptr = static_cast<const unsigned char **>(p.ptrs.p);
    size_t staged_bytes = 0;
    size_t cold_bytes = 0;
    const size_t cold_base = p.metrics.gpu_hot_bytes;
    try {
        // Protect all hits before admitting any misses for this tile.
        for (const auto cell : sorted_cells) {
            if (const size_t s = p.hit(p.id(layer, cell)); s != impl::absent) p.slots[s].leased = true;
        }
        for (size_t i = 0; i < sorted_cells.size();) {
            const size_t b = p.id(layer, sorted_cells[i]);
            size_t end = i + 1;
            while (end < sorted_cells.size() && p.id(layer, sorted_cells[end]) == b) ++end;
            size_t s = p.hit(b);
            if (s != impl::absent) {
                ++p.metrics.block_hits;
                p.slots[s].last_use = ++p.epoch;
            } else {
                ++p.metrics.block_misses;
                if (end - i >= p.cfg.admit_rows && p.cfg.admit_rows) {
                    s = p.admit(b);
                    if (s != impl::absent) {
                        if (p.cfg.uva) {
                            cu(cudaMemcpyAsync(p.slot_ptr(s), p.host_ptr(b), p.block_bytes, cudaMemcpyHostToDevice, p.sync.stream));
                        } else {
                            p.read_history(b, 0, staged + staged_bytes, p.block_bytes);
                            cu(cudaMemcpyAsync(p.slot_ptr(s), staged + staged_bytes, p.block_bytes, cudaMemcpyHostToDevice, p.sync.stream));
                            staged_bytes += p.block_bytes;
                        }
                        p.metrics.h2d_bytes += p.block_bytes;
                        p.metrics.h2d_gather_block_bytes += p.block_bytes;
                    }
                }
            }
            for (; i < end; ++i) {
                const size_t off = p.offset(sorted_cells[i]);
                if (s != impl::absent) {
                    ptr[i] = p.slot_ptr(s) + off;
                } else if (p.cfg.uva) {
                    ptr[i] = (p.ensure_history(), p.host_uva) + b*p.block_bytes + off;
                    p.metrics.uva_bytes += p.cfg.row_bytes;
                } else {
                    p.read_history(b, off, staged + cold_base + cold_bytes, p.cfg.row_bytes);
                    ptr[i] = dev_staged + cold_bytes;
                    cold_bytes += p.cfg.row_bytes;
                }
            }
        }
        if (cold_bytes) {
            cu(cudaMemcpyAsync(dev_staged, staged + cold_base, cold_bytes, cudaMemcpyHostToDevice, p.sync.stream));
            p.metrics.h2d_bytes += cold_bytes;
            p.metrics.h2d_gather_row_bytes += cold_bytes;
        }
        cu(cudaMemcpyAsync(p.device_ptrs.p, p.ptrs.p, sorted_cells.size()*sizeof(void *), cudaMemcpyHostToDevice, p.sync.stream));
        p.metrics.h2d_metadata_bytes += sorted_cells.size()*sizeof(void *);
        pack<<<(sorted_cells.size() + 3)/4, 128, 0, p.sync.stream>>>(static_cast<const unsigned char * const *>(p.device_ptrs.p),
            static_cast<unsigned char *>(p.packed.p), p.cfg.row_bytes, sorted_cells.size());
        cu(cudaGetLastError());
        cu(cudaEventRecord(p.sync.ready, p.sync.stream));
        p.live = true;
        return tile(pool);
    } catch (...) {
        p.failed = true;
        throw;
    }
}

stats store::statistics() const {
    stats result = pool->metrics;
#ifndef _WIN32
    if (pool->nvme_fd.value >= 0) {
        struct stat info = {};
        if (fstat(pool->nvme_fd.value, &info) == 0 && info.st_blocks > 0) {
            result.nvme_allocated_bytes = size_t(info.st_blocks)*512;
        }
    }
#endif
    return result;
}

void store::record_gather_time(uint64_t nanoseconds) {
    pool->metrics.gather_ns += nanoseconds;
}

void store::select_union_cuda(const int32_t * ids, size_t count, uint32_t cells,
        cudaStream_t stream, std::vector<uint32_t> & selected) {
    auto & p = *pool;
    if (!ids || !count || !cells || cells > p.cfg.cells || count > UINT32_MAX ||
            count > p.selector_bytes/sizeof(int32_t)) {
        throw std::invalid_argument("invalid QSA device selector list");
    }
    p.prepare();
    const auto start = std::chrono::steady_clock::now();
    const size_t bytes = count*sizeof(int32_t);
    cu(cudaMemcpyAsync(p.ptrs.p, ids, bytes, cudaMemcpyDeviceToHost, stream));
    p.sync_stream(stream);
    p.metrics.d2h_selector_bytes += bytes;
    p.metrics.selector_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count();
    const auto * host_ids = static_cast<const int32_t *>(p.ptrs.p);
    selected.clear();
    selected.reserve(std::min<size_t>(cells, count));
    for (size_t i = 0; i < count; ++i) {
        if (host_ids[i] < 0) continue;
        if (uint32_t(host_ids[i]) >= cells) throw std::out_of_range("QSA selector cell exceeds active context");
        selected.push_back(uint32_t(host_ids[i]));
    }
    std::sort(selected.begin(), selected.end());
    selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
    if (selected.size() > p.cfg.tile_rows) throw std::invalid_argument("QSA selector union exceeds tile workspace");
    p.sel_cache_ids = ids;
    p.sel_cache_count = count;
    p.sel_cache_cells = cells;
    p.sel_cache_selected = selected;
    p.sel_cache_host_ids.assign(host_ids, host_ids + count);
    p.sel_cache_valid = true;
}

void store::select_union_bitmap_cuda(const int32_t * ids, size_t count, uint32_t cells,
        cudaStream_t stream, std::vector<uint32_t> & selected) {
    auto & p = *pool;
    if (!ids || !count || !cells || cells > p.cfg.cells || count > UINT32_MAX) {
        throw std::invalid_argument("invalid QSA device selector list");
    }
    p.prepare();
    const size_t words = (size_t(cells) + 31)/32;
    const size_t bytes = (words + 1)*sizeof(uint32_t);
    if (bytes > p.selector_bytes || bytes > p.device_ptr_bytes) throw std::invalid_argument("QSA selector bitmap exceeds workspace");
    auto * bitmap = static_cast<uint32_t *>(p.device_ptrs.p);
    auto * invalid = bitmap + words;
    cu(cudaMemsetAsync(bitmap, 0, bytes, stream));
    mark_selected_cells<<<(count + 255)/256, 256, 0, stream>>>(ids, bitmap, invalid, count, cells);
    cu(cudaGetLastError());
    const auto start = std::chrono::steady_clock::now();
    cu(cudaMemcpyAsync(p.ptrs.p, bitmap, bytes, cudaMemcpyDeviceToHost, stream));
    p.sync_stream(stream);
    p.metrics.d2h_selector_bytes += bytes;
    p.metrics.selector_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count();
    const auto * host_words = static_cast<const uint32_t *>(p.ptrs.p);
    if (host_words[words]) throw std::out_of_range("QSA selector cell exceeds active context");
    selected.clear();
    selected.reserve(std::min<size_t>(cells, count));
    for (uint32_t cell = 0; cell < cells;) {
        const uint32_t word = host_words[cell/32];
        uint32_t bits = word & (UINT32_MAX << (cell%32));
        if (!bits) {
            cell = (cell/32 + 1)*32;
            continue;
        }
        const uint32_t bit = (uint32_t) qsa_ctz(bits);
        cell = (cell/32)*32 + bit;
        if (cell >= cells) break;
        selected.push_back(cell++);
    }
    if (selected.size() > p.cfg.tile_rows) throw std::invalid_argument("QSA selector union exceeds tile workspace");
}

void store::clear_q4_cuda(void * dst, uint32_t active_cells, uint32_t cap, cudaStream_t stream) {
    if (!dst || active_cells > pool->cfg.cells || cap > pool->cfg.tile_rows || pool->cfg.row_bytes != 576) {
        throw std::invalid_argument("invalid QSA host Q4 output");
    }
    cu(cudaMemsetAsync(dst, 0, size_t(cap)*576, stream));
}

void store::build_mask_cuda(const int32_t * ids, size_t stride, size_t width,
        uint32_t cells, uint32_t cap, void * dst, cudaStream_t stream) {
    if (!ids || !stride || !width || width > 512 || !dst || cells > pool->cfg.cells || cap < cells) {
        throw std::invalid_argument("invalid QSA host mask output");
    }
    auto * mask = static_cast<__half *>(dst);
    const size_t mask_values = size_t(cap)*width;
    fill_half<<<(mask_values + 255)/256, 256, 0, stream>>>(reinterpret_cast<uint16_t *>(mask), mask_values, 0xfc00);
    cu(cudaGetLastError());
    const size_t selected = stride*width;
    set_mask_from_ids<<<(selected + 255)/256, 256, 0, stream>>>(ids, mask, stride, width, cells, cap);
    cu(cudaGetLastError());
}

void store::build_compact_mask_cuda(const int32_t * ids, size_t stride, size_t width,
        uint32_t cells, uint32_t cap, void * dst, cudaStream_t stream) {
    auto & p = *pool;
    if (!ids || !stride || !width || width > 256 || !dst || cells > p.cfg.cells ||
            stride*width > p.selector_bytes/sizeof(int32_t) || cap > p.cfg.tile_rows) {
        throw std::invalid_argument("invalid QSA compact mask output");
    }
    const auto start = std::chrono::steady_clock::now();
    std::vector<uint32_t> selected;
    const int32_t * host_ids;
    const bool cache_hit = p.sel_cache_valid && p.sel_cache_ids == ids &&
            p.sel_cache_count == stride*width && p.sel_cache_cells == cells;
    if (cache_hit) {
        p.prepare(); // same lease wait select_union_cuda would do before stage reuse
        selected = p.sel_cache_selected;
        host_ids = p.sel_cache_host_ids.data();
    } else {
        select_union_cuda(ids, stride*width, cells, stream, selected);
        host_ids = static_cast<const int32_t *>(p.ptrs.p);
    }
    if (selected.size() > cap) throw std::invalid_argument("QSA compact mask capacity exceeded");
    auto * host_mask = static_cast<uint16_t *>(p.stage.p);
    const size_t values = size_t(cap)*width;
    if (values > SIZE_MAX/sizeof(uint16_t) || values*sizeof(uint16_t) > p.stage_bytes) {
        throw std::invalid_argument("QSA compact mask staging exceeds pin budget");
    }
    std::fill(host_mask, host_mask + values, uint16_t(0xfc00));
    for (size_t i = 0; i < stride*width; ++i) {
        if (host_ids[i] < 0) continue;
        const auto it = std::lower_bound(selected.begin(), selected.end(), uint32_t(host_ids[i]));
        if (it == selected.end() || *it != uint32_t(host_ids[i])) throw std::logic_error("QSA selector remap failed");
        host_mask[(i/stride)*cap + size_t(it - selected.begin())] = 0;
    }
    cu(cudaMemcpyAsync(dst, host_mask, values*sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
    p.sync_stream(stream);
    p.metrics.selector_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count();
}

void store::build_compact_mask_bitmap_cuda(const int32_t * ids, size_t stride, size_t width,
        uint32_t cells, uint32_t cap, void * dst, cudaStream_t stream) {
    auto & p = *pool;
    const size_t words = (size_t(cells) + 31)/32;
    const size_t bytes = (2*words + 2)*sizeof(uint32_t);
    if (!ids || !stride || !width || width > 256 || !dst || cells > p.cfg.cells ||
            bytes > p.device_ptr_bytes || cap > p.cfg.tile_rows) {
        throw std::invalid_argument("invalid QSA compact bitmap mask output");
    }
    auto * bitmap = static_cast<uint32_t *>(p.device_ptrs.p);
    auto * invalid = bitmap + words;
    auto * prefix = bitmap + words + 1;
    const size_t total = stride*width;
    cu(cudaMemsetAsync(bitmap, 0, bytes, stream));
    mark_selected_cells<<<(total + 255)/256, 256, 0, stream>>>(ids, bitmap, invalid, total, cells);
    popcount_words<<<(uint32_t(words) + 255)/256, 256, 0, stream>>>(bitmap, prefix, (uint32_t) words);
    scan_word_prefix<<<1, 32, 0, stream>>>(prefix, (uint32_t) words);
    auto * mask = reinterpret_cast<uint16_t *>(dst);
    const size_t values = size_t(cap)*width;
    fill_half<<<(values + 255)/256, 256, 0, stream>>>(mask, values, 0xfc00);
    set_mask_from_bitmap<<<(total + 255)/256, 256, 0, stream>>>(ids, bitmap, prefix, mask,
            stride, width, cells, cap);
    cu(cudaGetLastError());
}

bool store::direct() const {
    return pool->cfg.direct;
}

uint32_t store::direct_mapped_cells() const {
    return pool->cfg.direct ? pool->hot_direct.mapped_cells : 0;
}

uint32_t store::direct_max_cells() const {
    return pool->cfg.cells;
}

bool store::direct_uses_vmm() const {
    return pool->cfg.direct && pool->hot_direct.use_vmm;
}

size_t store::estimate_grow_direct_bytes(uint32_t target_cells) const {
    if (!pool->cfg.direct) return 0;
    return pool->hot_direct.estimate_grow_bytes(target_cells);
}

size_t store::estimate_overflow_work_bytes() const {
    const auto & p = *pool;
    const size_t rows_bytes = mul(p.cfg.row_bytes, p.cfg.tile_rows);
    const size_t write_bytes = mul(p.cfg.row_bytes, p.max_write_rows);
    return add(add(mul(rows_bytes, 2), write_bytes), p.block_bytes);
}

bool store::grow_direct(uint32_t target_cells, cudaStream_t stream) {
    auto & p = *pool;
    if (!p.cfg.direct) throw std::logic_error("grow_direct called outside direct mode");
    cu(cudaSetDevice(p.device));
    const bool addr_changed = p.hot_direct.grow(target_cells, stream);
    p.metrics.gpu_hot_bytes = p.hot_direct.mapped_bytes();
    p.metrics.direct_mapped_cells = p.hot_direct.mapped_cells;
    return addr_changed;
}

void store::transition_direct_to_host(size_t hot_vram_budget, uint32_t populated_cells,
        const uint8_t * authoritative_valid, size_t authoritative_len) {
    auto & p = *pool;
    if (!p.cfg.direct) return;
    cu(cudaSetDevice(p.device));
    cu(cudaDeviceSynchronize());

    const size_t blocks = mul(p.blocks_per_layer, p.cfg.layers);
    const size_t rows_bytes = mul(p.cfg.row_bytes, p.cfg.tile_rows);
    const size_t write_bytes = mul(p.cfg.row_bytes, p.max_write_rows);
    const size_t target_hot_blocks = std::max<size_t>(1, std::min(blocks, hot_vram_budget/p.block_bytes));

    std::vector<uint32_t> valid_bits(mul(p.cfg.layers, p.direct_valid_words), 0);
    if (!valid_bits.empty()) {
        cu(cudaMemcpy(valid_bits.data(), p.direct_valid.p, valid_bits.size()*sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }

    p.sync.allocate();
    p.directory.assign(blocks, {});
    p.slots.assign(target_hot_blocks, {});
    p.cell_state.assign(mul(p.cfg.cells, p.cfg.layers), 0);
    p.cell_hash.assign(mul(p.cfg.cells, p.cfg.layers), 0);
    for (uint32_t l = 0; l < p.cfg.layers; ++l) {
        for (uint32_t cell = 0; cell < p.cfg.cells; ++cell) {
            if (p.direct_test_removed(l, cell)) {
                p.cell_state[p.cell_id(l, cell)] = 2;
            }
        }
    }
    p.ensure_history();

    const uint32_t copy_cells = std::min(populated_cells, p.hot_direct.mapped_cells);
    auto is_cell_valid = [&](uint32_t layer, uint32_t cell) -> bool {
        if (authoritative_valid && (size_t(cell) >= authoritative_len || authoritative_valid[cell] == 0)) {
            return false;
        }
        const size_t idx = size_t(layer)*p.direct_valid_words + cell/32;
        return idx < valid_bits.size() && ((valid_bits[idx] >> (cell % 32)) & 1u) != 0;
    };

    if (copy_cells > 0) {
        const uint32_t chunk_cells = std::min<uint32_t>(8192, copy_cells);
        pinned_buffer bounce;
        bounce.allocate(size_t(chunk_cells)*p.cfg.row_bytes);
        auto * hbuf = static_cast<const uint8_t *>(bounce.p);
        for (uint32_t l = 0; l < p.cfg.layers; ++l) {
            const uint8_t * dev_layer = p.direct_layer(l);
            for (uint32_t off = 0; off < copy_cells; off += chunk_cells) {
                const uint32_t n = std::min(chunk_cells, copy_cells - off);
                cu(cudaMemcpy(bounce.p, dev_layer + size_t(off)*p.cfg.row_bytes, size_t(n)*p.cfg.row_bytes, cudaMemcpyDeviceToHost));
                for (uint32_t c = 0; c < n; c += p.cfg.block_rows) {
                    const uint32_t bn = std::min(p.cfg.block_rows, n - c);
                    const uint32_t cell_abs = off + c;
                    uint32_t valid_cnt = 0;
                    uint8_t row_valid[64] = {};
                    for (uint32_t r = 0; r < bn; ++r) {
                        if (is_cell_valid(l, cell_abs + r)) {
                            row_valid[r] = 1;
                            ++valid_cnt;
                        }
                    }
                    if (!valid_cnt) continue;
                    const uint8_t * src = hbuf + size_t(c)*p.cfg.row_bytes;
                    const size_t nbytes = size_t(bn)*p.cfg.row_bytes;
                    const size_t b = p.id(l, cell_abs);
                    uint8_t * dst_blk = p.host_ptr(b) + p.offset(cell_abs);
                    if (valid_cnt == bn && bn == p.cfg.block_rows) {
                        std::memcpy(dst_blk, src, nbytes);
                    } else {
                        ++p.metrics.migrated_partial_blocks;
                        for (uint32_t r = 0; r < bn; ++r) {
                            if (row_valid[r]) {
                                std::memcpy(dst_blk + size_t(r)*p.cfg.row_bytes, src + size_t(r)*p.cfg.row_bytes, p.cfg.row_bytes);
                            } else {
                                std::memset(dst_blk + size_t(r)*p.cfg.row_bytes, 0, p.cfg.row_bytes);
                            }
                        }
                    }
                    for (uint32_t r = 0; r < bn; ++r) {
                        const uint32_t cell = cell_abs + r;
                        const size_t cid = p.cell_id(l, cell);
                        if (row_valid[r]) {
                            p.cell_state[cid] = 1;
                            p.cell_hash[cid] = fingerprint(src + size_t(r)*p.cfg.row_bytes, p.cfg.row_bytes);
                            ++p.metrics.migrated_valid_cells;
                        } else {
                            p.cell_state[cid] = p.direct_test_removed(l, cell) ? 2 : 0;
                            p.cell_hash[cid] = 0;
                        }
                    }
                }
            }
        }
    }

    p.direct_valid.reset();
    p.direct_removed.clear();
    p.direct_valid_words = 0;
    p.hot_direct.reset();

    p.cfg.direct = false;
    p.cfg.hot_blocks = (uint32_t) target_hot_blocks;
    const size_t gpu_hot_bytes = mul(target_hot_blocks, p.block_bytes);
    const size_t max_tile_stage_bytes = mul(size_t(p.cfg.tile_rows)/std::max<uint32_t>(1u, p.cfg.admit_rows) + 1, p.block_bytes);
    p.stage_bytes = add(rows_bytes, std::min(gpu_hot_bytes, max_tile_stage_bytes));

    p.stage.allocate(p.stage_bytes);
    p.ptrs.allocate(p.ptr_bytes);
    p.q4_cells.allocate(mul(p.cfg.tile_rows, sizeof(uint32_t)));
    p.writeback.allocate(p.block_bytes);
    p.hot.allocate(gpu_hot_bytes);
    p.packed.allocate(rows_bytes);
    p.device_stage.allocate(rows_bytes);
    p.device_write.allocate(write_bytes);

    p.metrics.ram_history_bytes = p.metrics.history_bytes;
    p.metrics.host_metadata_bytes = add(mul(blocks, sizeof(impl::block)), add(mul(target_hot_blocks, sizeof(impl::slot)),
            mul(mul(p.cfg.cells, p.cfg.layers), sizeof(uint8_t) + sizeof(uint64_t))));
    p.metrics.pinned_bytes = add(add(add(p.stage_bytes, p.ptr_bytes), mul(p.cfg.tile_rows, sizeof(uint32_t))), p.block_bytes);
    p.metrics.gpu_hot_bytes = gpu_hot_bytes;
    p.metrics.gpu_hot_reserved_bytes = 0;
    p.metrics.direct_mapped_cells = 0;
    p.metrics.direct_vmm = false;
    p.metrics.overflowed = true;
    p.metrics.gpu_work_bytes = add(add(add(rows_bytes, p.device_ptr_bytes), write_bytes), rows_bytes);

    p.gather_dispatch.graph_safe = false;
    p.quantize_dispatch.graph_safe = false;
    p.append_dispatch = {};
}

uint8_t store::cell_state(uint32_t layer, uint32_t cell) const {
    const auto & p = *pool;
    if (layer >= p.cfg.layers || cell >= p.cfg.cells) throw std::out_of_range("QSA host cell");
    if (p.cfg.direct) {
        if (cell < p.hot_direct.mapped_cells) {
            cu(cudaSetDevice(p.device));
            cu(cudaDeviceSynchronize());
            uint32_t word = 0;
            cu(cudaMemcpy(&word, p.direct_valid_layer(layer) + cell/32, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if ((word >> (cell % 32)) & 1u) return 1;
        }
        return p.direct_test_removed(layer, cell) ? 2 : 0;
    }
    return p.cell_state[p.cell_id(layer, cell)];
}

uint64_t store::cell_hash(uint32_t layer, uint32_t cell) const {
    const auto & p = *pool;
    if (layer >= p.cfg.layers || cell >= p.cfg.cells) throw std::out_of_range("QSA host cell");
    if (p.cfg.direct) return 0;
    return p.cell_hash[p.cell_id(layer, cell)];
}

void store::append_direct(uint32_t layer, const void * k, const void * v, const int64_t * ki, const int64_t * vi,
        uint32_t rows, cudaStream_t stream) {
    auto & p = *pool;
    if (!p.cfg.direct || !k || !v || !ki || !vi || !rows || rows > p.hot_direct.mapped_cells) {
        throw std::invalid_argument("invalid direct NVFP4 append");
    }
    auto * base = p.direct_layer(layer);
    append_rows_kernel<<<rows, 256, 0, stream>>>(static_cast<const uint8_t *>(k), static_cast<const uint8_t *>(v),
            ki, base, rows, p.hot_direct.mapped_cells, vi, p.direct_valid_layer(layer));
    cu(cudaGetLastError());
}

void store::gather_direct(uint32_t layer, const int32_t * ids, size_t count, uint32_t cells, uint32_t cap,
        void * dst, cudaStream_t stream, bool compact) {
    auto & p = *pool;
    if (!p.cfg.direct || !ids || !count || count > INT32_MAX || !dst || !cells ||
            cells > p.hot_direct.mapped_cells || cap > p.cfg.tile_rows || (!compact && cap < cells)) {
        throw std::invalid_argument("invalid direct NVFP4 gather");
    }
    auto * base = p.direct_layer(layer);
    const uint32_t words = (cells + 31)/32;
    if (!compact) {
        auto * bitmap = static_cast<uint32_t *>(p.device_ptrs.p);
        cu(cudaMemsetAsync(bitmap, 0, (words + 1)*sizeof(uint32_t), stream));
        mark_selected_cells<<<(count + 255)/256, 256, 0, stream>>>(ids, bitmap, bitmap + words, count, cells);
#if QSA_HAS_CUDA_DRIVER_VMM
        unpack_direct_nvfp4<<<dim3(cap, 2), 256, 0, stream>>>(base, static_cast<half2 *>(dst), cap, cells, bitmap);
#else
        dequantize_nvfp4_cells<<<cap*2, 256, 0, stream>>>(base, static_cast<uint16_t *>(dst), cap, cap, nullptr, nullptr, cells, bitmap);
#endif
        cu(cudaGetLastError());
        return;
    }
    auto * ws = static_cast<uint32_t *>(p.device_ptrs.p);
    auto * bitmap = ws;
    auto * invalid = bitmap + words;
    auto * prefix = invalid + 1;
    auto * union_cells = prefix + words + 1;
    cu(cudaMemsetAsync(bitmap, 0, (2*words + 2)*sizeof(uint32_t), stream));
    mark_selected_cells<<<(count + 255)/256, 256, 0, stream>>>(ids, bitmap, invalid, count, cells);
    popcount_words<<<(words + 255)/256, 256, 0, stream>>>(bitmap, prefix, words);
    scan_word_prefix<<<1, 32, 0, stream>>>(prefix, words);
    expand_bitmap<<<words, 1, 0, stream>>>(bitmap, prefix, union_cells, words, cap);
    dequantize_nvfp4_cells<<<cap*2, 256, 0, stream>>>(
        base, static_cast<uint16_t *>(dst), cap, cap, nullptr, union_cells, cells, nullptr, prefix + words, invalid);
    cu(cudaGetLastError());
}

void store::set_cuda_append_callback(cuda_callback callback) {
    if (!direct() || !callback) throw std::invalid_argument("invalid direct NVFP4 append callback");
    pool->append_dispatch = {callback, this, true};
}

ggml_cuda_custom_dispatch * store::cuda_append_dispatch() {
    return &pool->append_dispatch;
}

void store::set_cuda_gather_callback(cuda_callback callback) {
    if (!callback) throw std::invalid_argument("missing QSA host CUDA gather callback");
    pool->gather_dispatch = {callback, this, direct()};
}

ggml_cuda_custom_dispatch * store::cuda_gather_dispatch() {
    return &pool->gather_dispatch;
}

void store::set_cuda_quantize_callback(cuda_callback callback) {
    if (!callback) throw std::invalid_argument("missing QSA host CUDA quantize callback");
    pool->quantize_dispatch = {callback, this, direct()};
}

ggml_cuda_custom_dispatch * store::cuda_quantize_dispatch() {
    return &pool->quantize_dispatch;
}

uint32_t store::kv_format() const {
    return pool ? pool->cfg.kv_format : KV_Q4_0;
}

void store::set_cuda_layer_callback(cuda_callback callback) {
    if (!callback) throw std::invalid_argument("missing QSA host CUDA layer callback");
    pool->layer_dispatch = {callback, this, false};
}

ggml_cuda_custom_dispatch * store::cuda_layer_dispatch() {
    return &pool->layer_dispatch;
}

} // namespace qsa_host
