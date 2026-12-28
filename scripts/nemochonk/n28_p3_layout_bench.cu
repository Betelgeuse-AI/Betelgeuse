// N28 P3: Lossless W_down layout conversion benchmark (raw MXFP4 <-> scales_col + cols)
// and alternative physical layout audit (grouped columns, block-local scales).
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

static constexpr int F_DIM = 4096;
static constexpr int D_DIM = 768;
static constexpr int N_BLK = F_DIM / 32; // 128
static constexpr int RAW_BYTES = D_DIM * N_BLK * 17;    // 1,671,168
static constexpr int SCALES_BYTES = D_DIM * N_BLK;      // 98,304
static constexpr int COLS_BYTES = F_DIM * (D_DIM / 2);  // 1,572,864
static constexpr int COL_B = D_DIM / 2;                 // 384

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#pragma pack(push, 1)
struct block_mxfp4 { uint8_t e; uint8_t qs[16]; };
#pragma pack(pop)

// Fast GPU forward transpose: raw block_mxfp4[768][128] -> (scales_col[128][768], cols[4096][384]).
// Grid: (128, D_DIM/32 = 24), Block: (32, 1) -> each block handles 1 MXFP4 block b and 32 rows d..d+31!
// Shared memory stages 32 x 16 bytes qs, then writes 32 coalesced columns x 16 bytes (packed 2 rows/byte)!
// Total: 100% coalesced writes, zero atomics, zero extra DRAM, exact original bytes!
static __global__ void k_raw_to_col(
        const block_mxfp4 * __restrict__ raw,
        uint8_t * __restrict__ scales_col,
        uint8_t * __restrict__ cols) {
    const int b = blockIdx.x;
    const int d0 = blockIdx.y * 32;
    const int lane = threadIdx.x; // 0..31 -> row d0+lane during load, col r during store

    __shared__ uint8_t s_qs[32][16];
    const block_mxfp4 & blk = raw[size_t(d0 + lane) * N_BLK + b];
    scales_col[size_t(b) * D_DIM + d0 + lane] = blk.e;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        s_qs[lane][i] = blk.qs[i];
    }
    __syncthreads();

    // Now each thread owns column r = lane in [0..31] for this block b!
    // r in [0..15] -> low nibble of qs[r]; r in [16..31] -> high nibble of qs[r-16].
    const int qs_idx = lane & 15;
    const int shift = (lane < 16) ? 0 : 4;
    const int f = (b << 5) + lane;
    uint8_t * dst = cols + size_t(f) * COL_B + (d0 >> 1);
    uint32_t out4[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t word = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r2 = g * 8 + k * 2;
            const uint8_t n0 = (s_qs[r2 + 0][qs_idx] >> shift) & 0x0fu;
            const uint8_t n1 = (s_qs[r2 + 1][qs_idx] >> shift) & 0x0fu;
            word |= uint32_t(n0 | (n1 << 4)) << (k * 8);
        }
        out4[g] = word;
    }
    uint4 * dst4 = (uint4 *) dst;
    *dst4 = make_uint4(out4[0], out4[1], out4[2], out4[3]);
}

// Fast GPU inverse transpose: (scales_col, cols) -> raw block_mxfp4[768][128].
static __global__ void k_col_to_raw(
        const uint8_t * __restrict__ scales_col,
        const uint8_t * __restrict__ cols,
        block_mxfp4 * __restrict__ raw) {
    const int b = blockIdx.x;
    const int d0 = blockIdx.y * 32;
    const int lane = threadIdx.x;

    __shared__ uint8_t s_col[32][16]; // [r][d_byte_in_tile]
    const int f = (b << 5) + lane;
    const uint4 in4 = *(const uint4 *) (cols + size_t(f) * COL_B + (d0 >> 1));
    uint32_t * sc32 = (uint32_t *) s_col[lane];
    sc32[0] = in4.x; sc32[1] = in4.y; sc32[2] = in4.z; sc32[3] = in4.w;
    __syncthreads();

    block_mxfp4 out;
    out.e = scales_col[size_t(b) * D_DIM + d0 + lane];
    const int d_byte = lane >> 1;
    const int d_shift = (lane & 1) ? 4 : 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint8_t lo = (s_col[i][d_byte] >> d_shift) & 0x0fu;
        const uint8_t hi = (s_col[i + 16][d_byte] >> d_shift) & 0x0fu;
        out.qs[i] = uint8_t(lo | (hi << 4));
    }
    raw[size_t(d0 + lane) * N_BLK + b] = out;
}

// Grouped-column layout (G=4 or G=16? Actually test P3 physical SSD vs PCIe trade-off offline):
// Also benchmark multi-expert batched raw->col (e.g., 10 experts arriving from SSD per layer).
int main(int argc, char ** argv) {
    const char * nss_path = argc > 1 ? argv[1] : "/home/zyxciss/bench/n10c/nemochonk_experts.nss";
    const int N_EXP = 16;
    int fd = open(nss_path, O_RDONLY);
    struct { char m[4]; uint32_t v, nm, ne; uint64_t pb, eb, doff, cs; int32_t mb[28]; } hdr{};
    if (pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t) sizeof(hdr)) return 1;
    std::vector<block_mxfp4> h_raw(size_t(N_EXP) * D_DIM * N_BLK);
    for (int i = 0; i < N_EXP; ++i) {
        int m = (i * 2) % 28, e = (i * 41 + 7) % 512;
        uint64_t off = hdr.doff + (uint64_t(m) * hdr.ne + uint64_t(e)) * hdr.eb + hdr.pb;
        if (pread(fd, h_raw.data() + size_t(i) * D_DIM * N_BLK, RAW_BYTES, off) != RAW_BYTES) return 1;
    }
    close(fd);

    block_mxfp4 * d_raw = nullptr, * d_rt = nullptr;
    uint8_t * d_sc = nullptr, * d_cols = nullptr;
    CK(cudaMalloc(&d_raw, size_t(N_EXP) * RAW_BYTES));
    CK(cudaMalloc(&d_rt, size_t(N_EXP) * RAW_BYTES));
    CK(cudaMalloc(&d_sc, size_t(N_EXP) * SCALES_BYTES));
    CK(cudaMalloc(&d_cols, size_t(N_EXP) * COLS_BYTES));
    CK(cudaMemcpy(d_raw, h_raw.data(), size_t(N_EXP) * RAW_BYTES, cudaMemcpyHostToDevice));

    // Verify byte-exact roundtrip on all 16 real experts!
    for (int i = 0; i < N_EXP; ++i) {
        k_raw_to_col<<<dim3(N_BLK, D_DIM / 32), 32>>>(
            d_raw + size_t(i) * D_DIM * N_BLK, d_sc + size_t(i) * SCALES_BYTES, d_cols + size_t(i) * COLS_BYTES);
        k_col_to_raw<<<dim3(N_BLK, D_DIM / 32), 32>>>(
            d_sc + size_t(i) * SCALES_BYTES, d_cols + size_t(i) * COLS_BYTES, d_rt + size_t(i) * D_DIM * N_BLK);
    }
    std::vector<block_mxfp4> h_rt(h_raw.size());
    CK(cudaMemcpy(h_rt.data(), d_rt, size_t(N_EXP) * RAW_BYTES, cudaMemcpyDeviceToHost));
    const bool exact = (std::memcmp(h_raw.data(), h_rt.data(), size_t(N_EXP) * RAW_BYTES) == 0);
    std::printf("GPU raw<->col byte-exact roundtrip (16 real experts, 26.7 MiB): %s\n", exact ? "PASS" : "FAIL");
    if (!exact) return 1;

    // Benchmark forward raw->col (1 expert cold-L2 rotating across 16 experts)
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const int REPS = 200;
    for (int r = 0; r < 10; ++r) {
        int i = r & 15;
        k_raw_to_col<<<dim3(N_BLK, D_DIM / 32), 32>>>(
            d_raw + size_t(i) * D_DIM * N_BLK, d_sc + size_t(i) * SCALES_BYTES, d_cols + size_t(i) * COLS_BYTES);
    }
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0));
    for (int r = 0; r < REPS; ++r) {
        int i = r & 15;
        k_raw_to_col<<<dim3(N_BLK, D_DIM / 32), 32>>>(
            d_raw + size_t(i) * D_DIM * N_BLK, d_sc + size_t(i) * SCALES_BYTES, d_cols + size_t(i) * COLS_BYTES);
    }
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
    double us = double(ms) * 1000.0 / REPS;
    std::printf("GPU k_raw_to_col: %.2f us/exp (%.1f GB/s R+W) -> %.2f%% of 1.95 ms SSD read!\n",
                us, (2.0 * RAW_BYTES / 1e9) / (us / 1e6), 100.0 * us / 1950.0);

    // Also measure CPU scalar raw->col on 16 experts (if done on arrival before pinning)
    std::vector<uint8_t> h_sc(SCALES_BYTES), h_cols(COLS_BYTES);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N_EXP; ++i) {
        const block_mxfp4 * raw = h_raw.data() + size_t(i) * D_DIM * N_BLK;
        for (int b = 0; b < N_BLK; ++b)
            for (int d = 0; d < D_DIM; ++d)
                h_sc[size_t(b) * D_DIM + d] = raw[d * N_BLK + b].e;
        for (int b = 0; b < N_BLK; ++b) {
            for (int r = 0; r < 16; ++r) {
                uint8_t * col_lo = h_cols.data() + size_t((b << 5) + r) * COL_B;
                uint8_t * col_hi = h_cols.data() + size_t((b << 5) + r + 16) * COL_B;
                for (int d = 0; d < D_DIM; d += 2) {
                    const uint8_t a0 = raw[d * N_BLK + b].qs[r];
                    const uint8_t a1 = raw[(d + 1) * N_BLK + b].qs[r];
                    col_lo[d >> 1] = uint8_t((a0 & 0x0fu) | ((a1 & 0x0fu) << 4));
                    col_hi[d >> 1] = uint8_t((a0 >> 4) | (a1 & 0xf0u));
                }
            }
        }
    }
    double cpu_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N_EXP;
    std::printf("CPU scalar raw->col (single-thread): %.1f us/exp (%.2f GB/s R+W)\n",
                cpu_us, (2.0 * RAW_BYTES / 1e9) / (cpu_us / 1e6));
    return 0;
}
