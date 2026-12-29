// Convert the private Nano NNS1 bank to page-aligned N29 records. Run under the same limits as bel-server.
#include "ggml-cuda-n29.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

extern "C" const ggml_cuda_n29 * ggml_cuda_n29_get();

static constexpr size_t page = 4096;
static constexpr size_t raw = 3342336;
static constexpr size_t stride = (ggml_cuda_n29::pair + page - 1) & ~(page - 1);
static constexpr size_t count = 28 * 512;
static constexpr size_t batch = 8;

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
}

int main(int argc, char ** argv) try {
    const bool rows = argc == 4 && !std::strcmp(argv[3], "--rows");
    if (argc != 3 && !rows) {
        std::fprintf(stderr, "usage: n33-pack input.nss new-output [--rows]\n");
        return 2;
    }
    const int in = open(argv[1], O_RDONLY | O_DIRECT);
    struct stat st{};
    alignas(page) unsigned char header[page];
    const uint64_t geometry[] = {raw/2, raw, page};
    const uint32_t dims[] = {1, 28, 512};
    if (in < 0 || fstat(in, &st) || uint64_t(st.st_size) != page + count*raw ||
            pread(in, header, page, 0) != page || std::memcmp(header, "NNS1", 4) ||
            std::memcmp(header + 4, dims, sizeof(dims)) || std::memcmp(header + 16, geometry, sizeof(geometry))) {
        throw std::runtime_error("expected a complete Nano NNS1 file");
    }
    const int out = open(argv[2], O_WRONLY | O_DIRECT | O_CREAT | O_EXCL, 0600);
    if (out < 0) {
        throw std::runtime_error("cannot create new output");
    }
    struct statvfs info{};
    if (fstatvfs(out, &info) || !info.f_frsize || info.f_bavail < (count*stride + (8ULL << 30))/info.f_frsize + 1) {
        throw std::runtime_error("not enough disk space");
    }

    const auto * codec = ggml_cuda_n29_get();
    auto * src = static_cast<char *>(std::aligned_alloc(page, batch*raw));
    auto * dst = static_cast<char *>(std::aligned_alloc(page, batch*stride));
    auto * test = static_cast<char *>(std::aligned_alloc(page, batch*raw));
    if (!codec || !src || !dst || !test) {
        throw std::runtime_error("codec or host buffers unavailable");
    }
    char * input = nullptr;
    char * compact = nullptr;
    char * decoded = nullptr;
    check(cudaMalloc(&input, batch*raw));
    check(cudaMalloc(&compact, batch*stride));
    check(cudaMalloc(&decoded, batch*raw));
    check(cudaMemset(compact, 0, batch*stride));
    for (size_t i = 0; i < count; i += batch) {
        if (pread(in, src, batch*raw, page + i*raw) != batch*raw) {
            throw std::runtime_error("short NNS1 read");
        }
        check(cudaMemcpy(input, src, batch*raw, cudaMemcpyHostToDevice));
        for (size_t j = 0; j < batch; ++j) {
            (rows ? codec->pack_rows : codec->pack)(input + j*raw, input + j*raw + raw/2, compact + j*stride, nullptr);
            (rows ? codec->unpack_rows : codec->unpack)(decoded + j*raw, decoded + j*raw + raw/2, compact + j*stride, nullptr);
        }
        check(cudaMemcpy(test, decoded, batch*raw, cudaMemcpyDeviceToHost));
        if (std::memcmp(test, src, batch*raw)) {
            throw std::runtime_error("native round trip failed");
        }
        check(cudaMemcpy(dst, compact, batch*stride, cudaMemcpyDeviceToHost));
        if (pwrite(out, dst, batch*stride, page + i*stride) != batch*stride) {
            throw std::runtime_error("short compact write");
        }
    }
    // The header retains the source geometry, layer order and source checksum. Publish the magic last.
    std::memcpy(header, rows ? "NB35" : "NB33", 4);
    if (fsync(out) || pwrite(out, header, page, 0) != page || fsync(out) || close(out)) {
        throw std::runtime_error("cannot publish compact header");
    }
    close(in);
    check(cudaFree(decoded));
    check(cudaFree(compact));
    check(cudaFree(input));
    std::free(test);
    std::free(dst);
    std::free(src);
    std::printf("%zu pairs verified, %zu bytes per record\n", count, stride);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "n33-pack: %s\n", e.what());
    return 1;
}
