// Standalone SM86 prototype: lossless tile-level 16-symbol rANS compressed FQ4_G256 fused GEMV.
// Benchmarks actual Muse-Glimmer-1.5-30B-INT4 layer 0 mlp.gate_proj [19968, 6656].
// Verifies 100% bit-exact lossless round-trip of all packed codes, scales, and offsets,
// zero global-memory decompressed weight materialization, and real SM86 throughput vs FQ4_G256.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

static constexpr int PROB_BITS = 12;
static constexpr uint32_t PROB_SCALE = 1u << PROB_BITS; // 4096
static constexpr uint32_t RANS_L = 1u << 15; // 16-bit word renorm: state in [2^15, 2^31)
static constexpr int K_GROUP = 256;

struct rans_sym_info {
    uint16_t start;
    uint16_t freq;
};

// Encodes rows in reverse order so decoder reads forward (1 stream per row, SoA uint16 words across 32-row warps?
// Simple per-row contiguous byte stream or interleaved uint16 across 32-row tile for coalesced GPU loads).
static void build_freq_table(const uint64_t hist[16], uint16_t freq[16], uint16_t start[16], uint8_t slot2sym[PROB_SCALE]) {
    uint64_t total = 0;
    for (int i = 0; i < 16; ++i) total += hist[i];
    uint32_t sum = 0;
    double rem[16];
    for (int i = 0; i < 16; ++i) {
        double exact = (double) hist[i] * PROB_SCALE / (double) total;
        uint32_t f = (uint32_t) floor(exact);
        if (f == 0 && hist[i] > 0) f = 1;
        freq[i] = (uint16_t) f;
        rem[i] = exact - floor(exact);
        sum += f;
    }
    while (sum < PROB_SCALE) {
        int best = 0;
        for (int i = 1; i < 16; ++i) if (rem[i] > rem[best]) best = i;
        freq[best]++;
        rem[best] = -1.0;
        sum++;
    }
    while (sum > PROB_SCALE) {
        int best = -1;
        for (int i = 0; i < 16; ++i) {
            if (freq[i] > 1 && (best < 0 || rem[i] < rem[best])) best = i;
        }
        freq[best]--;
        rem[best] = 2.0;
        sum--;
    }
    uint16_t cur = 0;
    for (int i = 0; i < 16; ++i) {
        start[i] = cur;
        for (uint16_t j = 0; j < freq[i]; ++j) slot2sym[cur + j] = (uint8_t) i;
        cur += freq[i];
    }
}

static void rans_encode_row(const uint8_t * syms, int K, const uint16_t freq[16], const uint16_t start[16],
                            uint32_t & init_state, std::vector<uint16_t> & out_words) {
    uint32_t x = RANS_L;
    std::vector<uint16_t> rev;
    rev.reserve(K / 4 + 16);
    for (int i = K - 1; i >= 0; --i) {
        const uint8_t s = syms[i];
        const uint32_t f = freq[s];
        const uint32_t x_max = ((RANS_L >> PROB_BITS) << 16) * f;
        if (x >= x_max) {
            rev.push_back((uint16_t) (x & 0xFFFFu));
            x >>= 16;
        }
        x = ((x / f) << PROB_BITS) + (x % f) + start[s];
    }
    init_state = x;
    out_words.resize(rev.size());
    for (size_t i = 0; i < rev.size(); ++i) out_words[i] = rev[rev.size() - 1 - i];
}

__constant__ uint32_t c_lut[PROB_SCALE]; // packs: sym[0..3] | (freq << 4) | (start << 16)

// Uncompressed FQ4_G256 baseline GEMV (1 warp per row, 32 threads * 256-weight blocks).
__global__ void kernel_fq4_g256_gemv(
    const uint8_t * __restrict__ packed, // [N, K/2]
    const half    * __restrict__ scales, // [N, K/256]
    const half    * __restrict__ offs,   // [N, K/256]
    const float   * __restrict__ x,      // [K]
    float         * __restrict__ y,      // [N]
    int N, int K) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const int lane = threadIdx.x;
    const int nb = K / K_GROUP;
    const uint8_t * prow = packed + (size_t) row * (K / 2);
    const half * srow = scales + (size_t) row * nb;
    const half * orow = offs + (size_t) row * nb;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const float d = __half2float(srow[b]);
        const float o = __half2float(orow[b]);
        const uint32_t v = ((const uint32_t *) (prow + b * 128))[lane];
        const int xbase = b * K_GROUP + lane * 8;
        float bsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t byte = (v >> (8 * j)) & 0xFFu;
            const float q0 = (float) (byte & 0x0Fu);
            const float q1 = (float) (byte >> 4);
            bsum += (q0 + o) * x[xbase + 2 * j + 0] + (q1 + o) * x[xbase + 2 * j + 1];
        }
        acc += d * bsum;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) y[row] = acc;
}

// Lossless rANS fused GEMV: 1 lane owns 1 row, 32-row tile stored word-interleaved for coalesced loads!
// Zero global decompressed weight buffer; LUT lives in shared memory for 1-cycle bank-friendly lookup.
__global__ void kernel_rans_fq4_gemv(
    const uint16_t * __restrict__ tile_words,   // interleaved [tile_word_off + w * 32 + lane]
    const uint32_t * __restrict__ tile_offsets, // [n_tiles] word offset into tile_words (already *32)
    const uint32_t * __restrict__ init_states,  // [N]
    const half     * __restrict__ scales,       // [N, nb]
    const half     * __restrict__ offs,         // [N, nb]
    const float    * __restrict__ x,            // [K]
    float          * __restrict__ y,            // [N]
    int N, int K) {
    __shared__ uint32_t sm_lut[PROB_SCALE];
    for (int i = threadIdx.x; i < (int) PROB_SCALE; i += blockDim.x) {
        sm_lut[i] = c_lut[i];
    }
    __syncthreads();

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const int tile = row >> 5;
    const int lane = row & 31;
    const uint16_t * ptr = tile_words + (size_t) tile_offsets[tile] + lane;
    uint32_t state = init_states[row];

    const int nb = K / K_GROUP;
    const half * srow = scales + (size_t) row * nb;
    const half * orow = offs + (size_t) row * nb;

    float acc = 0.0f;
    int col = 0;
    for (int b = 0; b < nb; ++b) {
        const float d = __half2float(srow[b]);
        const float o = __half2float(orow[b]);
        float bsum = 0.0f;
        float xsum = 0.0f;
#pragma unroll 4
        for (int j = 0; j < K_GROUP; ++j) {
            const uint32_t slot = state & (PROB_SCALE - 1u);
            const uint32_t e = sm_lut[slot];
            const uint32_t sym = e & 0xFu;
            const uint32_t freq = (e >> 4) & 0xFFFu;
            const uint32_t st = e >> 16;
            state = freq * (state >> PROB_BITS) + slot - st;
            if (state < RANS_L) {
                state = (state << 16) | (uint32_t) (*ptr);
                ptr += 32;
            }
            const float xv = x[col++];
            bsum = fmaf((float) sym, xv, bsum);
            xsum += xv;
        }
        acc += d * (bsum + o * xsum);
    }
    y[row] = acc;
}

// Round-trip verification kernel: decodes every nibble back to uint8 packed buffer.
__global__ void kernel_rans_decode_verify(
    const uint16_t * __restrict__ tile_words,
    const uint32_t * __restrict__ tile_offsets,
    const uint32_t * __restrict__ init_states,
    uint8_t        * __restrict__ out_packed,
    int N, int K) {
    __shared__ uint32_t sm_lut[PROB_SCALE];
    for (int i = threadIdx.x; i < (int) PROB_SCALE; i += blockDim.x) sm_lut[i] = c_lut[i];
    __syncthreads();
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const int tile = row >> 5;
    const int lane = row & 31;
    const uint16_t * ptr = tile_words + (size_t) tile_offsets[tile] + lane;
    uint32_t state = init_states[row];
    uint8_t * dst = out_packed + (size_t) row * (K / 2);
    for (int j = 0; j < K / 2; ++j) {
        uint32_t slot = state & (PROB_SCALE - 1u);
        uint32_t e = sm_lut[slot];
        uint32_t s0 = e & 0xFu;
        state = ((e >> 4) & 0xFFFu) * (state >> PROB_BITS) + slot - (e >> 16);
        if (state < RANS_L) { state = (state << 16) | (uint32_t) (*ptr); ptr += 32; }
        slot = state & (PROB_SCALE - 1u);
        e = sm_lut[slot];
        uint32_t s1 = e & 0xFu;
        state = ((e >> 4) & 0xFFFu) * (state >> PROB_BITS) + slot - (e >> 16);
        if (state < RANS_L) { state = (state << 16) | (uint32_t) (*ptr); ptr += 32; }
        dst[j] = (uint8_t) (s0 | (s1 << 4));
    }
}

static std::vector<uint8_t> read_file_slice(const std::string & path, uint64_t off, uint64_t len) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    f.seekg((std::streamoff) off);
    std::vector<uint8_t> buf(len);
    f.read((char *) buf.data(), (std::streamsize) len);
    return buf;
}

int main(int argc, char ** argv) {
    if (argc < 8) {
        fprintf(stderr, "Usage: %s <shard_path> <pk_off> <sc_off> <of_off> <N> <K> <out_json>\n", argv[0]);
        return 1;
    }
    std::string shard = argv[1];
    uint64_t pk_off = std::stoull(argv[2]);
    uint64_t sc_off = std::stoull(argv[3]);
    uint64_t of_off = std::stoull(argv[4]);
    int N = std::stoi(argv[5]);
    int K = std::stoi(argv[6]);
    std::string out_json = argv[7];

    int nb = K / K_GROUP;
    auto h_pk = read_file_slice(shard, pk_off, (uint64_t) N * (K / 2));
    auto h_sc_b = read_file_slice(shard, sc_off, (uint64_t) N * nb * 2);
    auto h_of_b = read_file_slice(shard, of_off, (uint64_t) N * nb * 2);

    uint64_t hist[16] = {};
    for (uint8_t b : h_pk) {
        hist[b & 0x0Fu]++;
        hist[b >> 4]++;
    }
    uint16_t freq[16], start[16];
    uint8_t slot2sym[PROB_SCALE];
    build_freq_table(hist, freq, start, slot2sym);

    std::vector<uint32_t> h_lut(PROB_SCALE);
    for (uint32_t i = 0; i < PROB_SCALE; ++i) {
        uint8_t s = slot2sym[i];
        h_lut[i] = (uint32_t) s | ((uint32_t) freq[s] << 4) | ((uint32_t) start[s] << 16);
    }

    int n_tiles = (N + 31) / 32;
    std::vector<uint32_t> h_init(N, 0), h_tile_off(n_tiles, 0);
    std::vector<uint16_t> h_tile_words;
    std::vector<uint8_t> row_syms(K);
    std::vector<std::vector<uint16_t>> tile_rows(32);
    size_t raw_stream_words = 0;

    for (int t = 0; t < n_tiles; ++t) {
        int max_w = 0;
        for (int l = 0; l < 32; ++l) {
            int r = t * 32 + l;
            tile_rows[l].clear();
            if (r >= N) continue;
            const uint8_t * pr = h_pk.data() + (size_t) r * (K / 2);
            for (int j = 0; j < K / 2; ++j) {
                row_syms[2 * j + 0] = pr[j] & 0x0Fu;
                row_syms[2 * j + 1] = pr[j] >> 4;
            }
            rans_encode_row(row_syms.data(), K, freq, start, h_init[r], tile_rows[l]);
            raw_stream_words += tile_rows[l].size();
            max_w = std::max(max_w, (int) tile_rows[l].size());
        }
        h_tile_off[t] = (uint32_t) h_tile_words.size();
        size_t base = h_tile_words.size();
        h_tile_words.resize(base + (size_t) max_w * 32, 0);
        for (int l = 0; l < 32; ++l) {
            for (size_t w = 0; w < tile_rows[l].size(); ++w) {
                h_tile_words[base + w * 32 + l] = tile_rows[l][w];
            }
        }
    }

    const double total_w = (double) N * K;
    const double uncomp_bytes = (double) h_pk.size() + h_sc_b.size() + h_of_b.size();
    const double comp_stream_bytes = (double) h_tile_words.size() * 2.0;
    const double comp_raw_stream_bytes = (double) raw_stream_words * 2.0;
    const double comp_total_bytes = comp_stream_bytes + h_init.size() * 4.0 + h_tile_off.size() * 4.0 + sizeof(h_lut[0]) * PROB_SCALE + h_sc_b.size() + h_of_b.size();
    const double pad_overhead_pct = 100.0 * (comp_stream_bytes - comp_raw_stream_bytes) / comp_raw_stream_bytes;
    printf("Tensor [%d x %d]: raw=%.2f MiB (%.4f bpw), rANS_stream=%.4f bpw (pad=%.2f%%), rANS+states+meta=%.2f MiB (%.4f bpw), ratio=%.3fx\n",
           N, K, uncomp_bytes / 1048576.0, uncomp_bytes * 8.0 / total_w,
           comp_raw_stream_bytes * 8.0 / total_w, pad_overhead_pct,
           comp_total_bytes / 1048576.0, comp_total_bytes * 8.0 / total_w,
           uncomp_bytes / comp_total_bytes);

    // Upload to GPU
    CHECK_CUDA(cudaMemcpyToSymbol(c_lut, h_lut.data(), sizeof(uint32_t) * PROB_SCALE));
    uint8_t *d_pk, *d_rt;
    uint16_t *d_tw;
    uint32_t *d_to, *d_is;
    half *d_sc, *d_of;
    float *d_x, *d_y0, *d_y1;
    CHECK_CUDA(cudaMalloc(&d_pk, h_pk.size()));
    CHECK_CUDA(cudaMalloc(&d_rt, h_pk.size()));
    CHECK_CUDA(cudaMalloc(&d_tw, h_tile_words.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_to, h_tile_off.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_is, h_init.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_sc, h_sc_b.size()));
    CHECK_CUDA(cudaMalloc(&d_of, h_of_b.size()));
    CHECK_CUDA(cudaMalloc(&d_x, (size_t) K * 4));
    CHECK_CUDA(cudaMalloc(&d_y0, (size_t) N * 4));
    CHECK_CUDA(cudaMalloc(&d_y1, (size_t) N * 4));

    std::vector<float> h_x(K);
    for (int i = 0; i < K; ++i) h_x[i] = sinf(0.13f * i) * 0.5f;
    CHECK_CUDA(cudaMemcpy(d_pk, h_pk.data(), h_pk.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tw, h_tile_words.data(), h_tile_words.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_to, h_tile_off.data(), h_tile_off.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_is, h_init.data(), h_init.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sc, h_sc_b.data(), h_sc_b.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_of, h_of_b.data(), h_of_b.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), (size_t) K * 4, cudaMemcpyHostToDevice));

    // Bit-exact round-trip verification of every packed byte.
    kernel_rans_decode_verify<<<n_tiles, 32>>>(d_tw, d_to, d_is, d_rt, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> h_rt(h_pk.size());
    CHECK_CUDA(cudaMemcpy(h_rt.data(), d_rt, h_pk.size(), cudaMemcpyDeviceToHost));
    size_t mismatches = 0;
    for (size_t i = 0; i < h_pk.size(); ++i) if (h_rt[i] != h_pk[i]) mismatches++;
    printf("Round-trip byte mismatches: %zu / %zu\n", mismatches, h_pk.size());

    // Numerical GEMV parity check.
    dim3 b0(32, 4);
    int g0 = (N + 3) / 4;
    kernel_fq4_g256_gemv<<<g0, b0>>>(d_pk, d_sc, d_of, d_x, d_y0, N, K);
    kernel_rans_fq4_gemv<<<(N + 127) / 128, 128>>>(d_tw, d_to, d_is, d_sc, d_of, d_x, d_y1, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> y0(N), y1(N);
    CHECK_CUDA(cudaMemcpy(y0.data(), d_y0, (size_t) N * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(y1.data(), d_y1, (size_t) N * 4, cudaMemcpyDeviceToHost));
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (int i = 0; i < N; ++i) {
        double d = (double) y0[i] - y1[i];
        max_abs = std::max(max_abs, fabs(d));
        num += d * d; den += (double) y0[i] * y0[i];
    }
    double nmse = num / std::max(den, 1e-30);
    printf("GEMV parity: max_abs=%.3e nmse=%.3e\n", max_abs, nmse);

    auto bench = [&](auto fn, int reps) {
        for (int i = 0; i < 5; ++i) fn();
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> ms(reps);
        cudaEvent_t e0, e1;
        CHECK_CUDA(cudaEventCreate(&e0));
        CHECK_CUDA(cudaEventCreate(&e1));
        for (int i = 0; i < reps; ++i) {
            CHECK_CUDA(cudaEventRecord(e0));
            fn();
            CHECK_CUDA(cudaEventRecord(e1));
            CHECK_CUDA(cudaEventSynchronize(e1));
            CHECK_CUDA(cudaEventElapsedTime(&ms[i], e0, e1));
        }
        std::sort(ms.begin(), ms.end());
        CHECK_CUDA(cudaEventDestroy(e0));
        CHECK_CUDA(cudaEventDestroy(e1));
        return std::pair<double, double>{ ms[reps / 2] * 1000.0, ms[(int) (reps * 0.95)] * 1000.0 };
    };

    auto [u_med, u_p95] = bench([&]() { kernel_fq4_g256_gemv<<<g0, b0>>>(d_pk, d_sc, d_of, d_x, d_y0, N, K); }, 50);
    auto [r_med, r_p95] = bench([&]() { kernel_rans_fq4_gemv<<<(N + 127) / 128, 128>>>(d_tw, d_to, d_is, d_sc, d_of, d_x, d_y1, N, K); }, 50);

    double u_phys_gbs = uncomp_bytes / (u_med * 1e3);
    double r_phys_gbs = comp_total_bytes / (r_med * 1e3);
    double r_eff_gbs = uncomp_bytes / (r_med * 1e3);
    printf("Uncompressed FQ4_G256 GEMV: med=%.1f us p95=%.1f us phys=%.1f GB/s\n", u_med, u_p95, u_phys_gbs);
    printf("Fused rANS-FQ4 GEMV:        med=%.1f us p95=%.1f us phys=%.1f GB/s equiv_uncomp=%.1f GB/s (%.2fx vs raw)\n",
           r_med, r_p95, r_phys_gbs, r_eff_gbs, u_med / r_med);

    FILE * jf = fopen(out_json.c_str(), "w");
    fprintf(jf,
        "{\n"
        "  \"shape\": [%d, %d],\n"
        "  \"uncompressed_bytes\": %.0f,\n"
        "  \"compressed_raw_stream_bytes\": %.0f,\n"
        "  \"compressed_padded_stream_bytes\": %.0f,\n"
        "  \"compressed_total_bytes\": %.0f,\n"
        "  \"raw_bpw\": %.4f,\n"
        "  \"rans_stream_bpw\": %.4f,\n"
        "  \"rans_total_bpw\": %.4f,\n"
        "  \"warp_pad_overhead_pct\": %.3f,\n"
        "  \"compression_ratio\": %.4f,\n"
        "  \"roundtrip_byte_mismatches\": %zu,\n"
        "  \"roundtrip_total_bytes\": %zu,\n"
        "  \"gemv_parity_max_abs\": %.6e,\n"
        "  \"gemv_parity_nmse\": %.6e,\n"
        "  \"uncompressed_gemv_med_us\": %.2f,\n"
        "  \"uncompressed_gemv_p95_us\": %.2f,\n"
        "  \"uncompressed_phys_gb_s\": %.2f,\n"
        "  \"rans_fused_gemv_med_us\": %.2f,\n"
        "  \"rans_fused_gemv_p95_us\": %.2f,\n"
        "  \"rans_phys_gb_s\": %.2f,\n"
        "  \"rans_equiv_uncomp_gb_s\": %.2f,\n"
        "  \"speedup_vs_raw\": %.3f\n"
        "}\n",
        N, K, uncomp_bytes, comp_raw_stream_bytes, comp_stream_bytes, comp_total_bytes,
        uncomp_bytes * 8.0 / total_w, comp_raw_stream_bytes * 8.0 / total_w, comp_total_bytes * 8.0 / total_w,
        pad_overhead_pct, uncomp_bytes / comp_total_bytes, mismatches, h_pk.size(), max_abs, nmse,
        u_med, u_p95, u_phys_gbs, r_med, r_p95, r_phys_gbs, r_eff_gbs, u_med / r_med);
    fclose(jf);
    return mismatches == 0 ? 0 : 2;
}
