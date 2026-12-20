// SM86 v2 prototype: 4-way ILP interleaved lossless rANS + SMEM Q8_1 + __dp4a fused GEMV.
// Also benchmarks a properly tuned uncompressed FQ4_G256 + SMEM Q8_1 + __dp4a baseline
// on actual Muse-Glimmer-1.5-30B-INT4 layer 0 mlp.gate_proj [19968, 6656].

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

static constexpr int PROB_BITS = 10;
static constexpr uint32_t PROB_SCALE = 1u << PROB_BITS; // 1024 (4 KB LUT)
static constexpr uint32_t RANS_L = 1u << 15;            // 16-bit word renorm
static constexpr int K_GROUP = 256;
static constexpr int N_STREAMS = 4;                     // 4-way ILP per row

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
        freq[best]++; rem[best] = -1.0; sum++;
    }
    while (sum > PROB_SCALE) {
        int best = -1;
        for (int i = 0; i < 16; ++i) if (freq[i] > 1 && (best < 0 || rem[i] < rem[best])) best = i;
        freq[best]--; rem[best] = 2.0; sum--;
    }
    uint16_t cur = 0;
    for (int i = 0; i < 16; ++i) {
        start[i] = cur;
        for (uint16_t j = 0; j < freq[i]; ++j) slot2sym[cur + j] = (uint8_t) i;
        cur += freq[i];
    }
}

// Encodes 4 interleaved rANS streams per row sharing one word stream (emitted in exact reverse decode order!).
static void rans_encode_row_ilp4(const uint8_t * syms, int K, const uint16_t freq[16], const uint16_t start[16],
                                 uint32_t init_states[4], std::vector<uint16_t> & out_words) {
    uint32_t x[4] = { RANS_L, RANS_L, RANS_L, RANS_L };
    std::vector<uint16_t> rev;
    rev.reserve(K / 4 + 32);
    for (int i = K - 4; i >= 0; i -= 4) {
        // Decoder pops st=0,1,2,3 in order; encoder must push st=3,2,1,0!
        for (int st = 3; st >= 0; --st) {
            const uint8_t s = syms[i + st];
            const uint32_t f = freq[s];
            const uint32_t x_max = ((RANS_L >> PROB_BITS) << 16) * f;
            if (x[st] >= x_max) {
                rev.push_back((uint16_t) (x[st] & 0xFFFFu));
                x[st] >>= 16;
            }
            x[st] = ((x[st] / f) << PROB_BITS) + (x[st] % f) + start[s];
        }
    }
    for (int st = 0; st < 4; ++st) init_states[st] = x[st];
    out_words.resize(rev.size());
    for (size_t i = 0; i < rev.size(); ++i) out_words[i] = rev[rev.size() - 1 - i];
}

// Tuned uncompressed baseline: FQ4_G256 + SMEM Q8_1 + dp4a (1 warp per row).
__global__ void kernel_fq4_dp4a_gemv(
    const uint8_t * __restrict__ packed, // [N, K/2]
    const half    * __restrict__ scales, // [N, K/256]
    const half    * __restrict__ offs,   // [N, K/256]
    const int8_t  * __restrict__ x_q8,   // [K]
    const float   * __restrict__ x_d,    // [K/32]
    const float   * __restrict__ x_s,    // [K/32] (already scaled sum d*sum(q))
    float         * __restrict__ y,
    int N, int K) {
    extern __shared__ int8_t smem[];
    int8_t * sx = smem;
    for (int i = threadIdx.x + threadIdx.y * blockDim.x; i < K; i += blockDim.x * blockDim.y) {
        sx[i] = x_q8[i];
    }
    __syncthreads();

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
        const int sb = lane >> 2;
        const int sub = lane & 3;
        const int v = ((const int *) (prow + b * 128))[lane];
        const int * q8 = (const int *) (sx + b * K_GROUP + sb * 32) + 2 * sub;
        const int u0 = q8[0];
        const int u1 = q8[1];
        const int ue = __byte_perm(u0, u1, 0x6420);
        const int uo = __byte_perm(u0, u1, 0x7531);
        int sumi = __dp4a((v >> 0) & 0x0F0F0F0F, ue, 0);
        sumi     = __dp4a((v >> 4) & 0x0F0F0F0F, uo, sumi);
        const int gsb = b * 8 + sb;
        acc += d * (x_d[gsb] * (float) sumi + (sub == 0 ? o * x_s[gsb] : 0.0f));
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) y[row] = acc;
}

__constant__ uint32_t c_lut10[PROB_SCALE]; // sym[0..3] | freq[4..15] | start[16..27]

// 4-way ILP rANS + SMEM LUT (4 KB) + SMEM Q8_1 x + __dp4a!
// Each thread owns 1 row, 32 rows per warp share word-interleaved stream for coalesced 16-bit loads.
// Notice: zero branch divergence inside 4-way decode step except rare per-lane refill!
template <int K_CONST>
__global__ void kernel_rans_ilp4_dp4a_gemv(
    const uint16_t * __restrict__ tile_words,
    const uint32_t * __restrict__ tile_offsets,
    const uint32_t * __restrict__ init_states, // [N * 4]
    const half     * __restrict__ scales,
    const half     * __restrict__ offs,
    const int8_t   * __restrict__ x_q8,
    const float    * __restrict__ x_d,
    const float    * __restrict__ x_s,
    float          * __restrict__ y,
    int N) {
    __shared__ uint32_t sm_lut[PROB_SCALE];
    __shared__ int8_t sm_x[K_CONST];
    __shared__ float sm_xd[K_CONST / 32];
    __shared__ float sm_xs[K_CONST / 32];
    for (int i = threadIdx.x; i < (int) PROB_SCALE; i += blockDim.x) sm_lut[i] = c_lut10[i];
    for (int i = threadIdx.x; i < K_CONST; i += blockDim.x) sm_x[i] = x_q8[i];
    for (int i = threadIdx.x; i < K_CONST / 32; i += blockDim.x) { sm_xd[i] = x_d[i]; sm_xs[i] = x_s[i]; }
    __syncthreads();

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const int tile = row >> 5;
    const int lane = row & 31;
    const uint16_t * ptr = tile_words + (size_t) tile_offsets[tile] + lane;

    uint32_t s0 = init_states[(size_t) row * 4 + 0];
    uint32_t s1 = init_states[(size_t) row * 4 + 1];
    uint32_t s2 = init_states[(size_t) row * 4 + 2];
    uint32_t s3 = init_states[(size_t) row * 4 + 3];

    constexpr int NB = K_CONST / K_GROUP;
    const half * srow = scales + (size_t) row * NB;
    const half * orow = offs + (size_t) row * NB;
    const int * x4 = (const int *) sm_x;

    float acc = 0.0f;
    int col4 = 0;
    int gsb = 0;
    for (int b = 0; b < NB; ++b) {
        const float d = __half2float(srow[b]);
        const float o = __half2float(orow[b]);
        float bsum = 0.0f;
        float ssum = 0.0f;
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t p0 = s0 & (PROB_SCALE - 1u);
                uint32_t p1 = s1 & (PROB_SCALE - 1u);
                uint32_t p2 = s2 & (PROB_SCALE - 1u);
                uint32_t p3 = s3 & (PROB_SCALE - 1u);
                uint32_t e0 = sm_lut[p0];
                uint32_t e1 = sm_lut[p1];
                uint32_t e2 = sm_lut[p2];
                uint32_t e3 = sm_lut[p3];
                s0 = ((e0 >> 4) & 0xFFFu) * (s0 >> PROB_BITS) + p0 - (e0 >> 16);
                s1 = ((e1 >> 4) & 0xFFFu) * (s1 >> PROB_BITS) + p1 - (e1 >> 16);
                s2 = ((e2 >> 4) & 0xFFFu) * (s2 >> PROB_BITS) + p2 - (e2 >> 16);
                s3 = ((e3 >> 4) & 0xFFFu) * (s3 >> PROB_BITS) + p3 - (e3 >> 16);
                if (s0 < RANS_L) { s0 = (s0 << 16) | (uint32_t) (*ptr); ptr += 32; }
                if (s1 < RANS_L) { s1 = (s1 << 16) | (uint32_t) (*ptr); ptr += 32; }
                if (s2 < RANS_L) { s2 = (s2 << 16) | (uint32_t) (*ptr); ptr += 32; }
                if (s3 < RANS_L) { s3 = (s3 << 16) | (uint32_t) (*ptr); ptr += 32; }
                const int qvec = (int) ((e0 & 0xFu) | ((e1 & 0xFu) << 8) | ((e2 & 0xFu) << 16) | ((e3 & 0xFu) << 24));
                sumi = __dp4a(qvec, x4[col4++], sumi);
            }
            bsum = fmaf(sm_xd[gsb], (float) sumi, bsum);
            ssum += sm_xs[gsb];
            gsb++;
        }
        acc = fmaf(d, fmaf(o, ssum, bsum), acc);
    }
    y[row] = acc;
}

__global__ void kernel_rans_ilp4_verify(
    const uint16_t * __restrict__ tile_words,
    const uint32_t * __restrict__ tile_offsets,
    const uint32_t * __restrict__ init_states,
    uint8_t        * __restrict__ out_packed,
    int N, int K) {
    __shared__ uint32_t sm_lut[PROB_SCALE];
    for (int i = threadIdx.x; i < (int) PROB_SCALE; i += blockDim.x) sm_lut[i] = c_lut10[i];
    __syncthreads();
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const int tile = row >> 5;
    const int lane = row & 31;
    const uint16_t * ptr = tile_words + (size_t) tile_offsets[tile] + lane;
    uint32_t s0 = init_states[(size_t) row * 4 + 0];
    uint32_t s1 = init_states[(size_t) row * 4 + 1];
    uint32_t s2 = init_states[(size_t) row * 4 + 2];
    uint32_t s3 = init_states[(size_t) row * 4 + 3];
    uint8_t * dst = out_packed + (size_t) row * (K / 2);
    for (int j = 0; j < K / 4; ++j) {
        uint32_t p0 = s0 & (PROB_SCALE - 1u), p1 = s1 & (PROB_SCALE - 1u);
        uint32_t p2 = s2 & (PROB_SCALE - 1u), p3 = s3 & (PROB_SCALE - 1u);
        uint32_t e0 = sm_lut[p0], e1 = sm_lut[p1], e2 = sm_lut[p2], e3 = sm_lut[p3];
        s0 = ((e0 >> 4) & 0xFFFu) * (s0 >> PROB_BITS) + p0 - (e0 >> 16);
        s1 = ((e1 >> 4) & 0xFFFu) * (s1 >> PROB_BITS) + p1 - (e1 >> 16);
        s2 = ((e2 >> 4) & 0xFFFu) * (s2 >> PROB_BITS) + p2 - (e2 >> 16);
        s3 = ((e3 >> 4) & 0xFFFu) * (s3 >> PROB_BITS) + p3 - (e3 >> 16);
        if (s0 < RANS_L) { s0 = (s0 << 16) | (uint32_t) (*ptr); ptr += 32; }
        if (s1 < RANS_L) { s1 = (s1 << 16) | (uint32_t) (*ptr); ptr += 32; }
        if (s2 < RANS_L) { s2 = (s2 << 16) | (uint32_t) (*ptr); ptr += 32; }
        if (s3 < RANS_L) { s3 = (s3 << 16) | (uint32_t) (*ptr); ptr += 32; }
        dst[2 * j + 0] = (uint8_t) ((e0 & 0xFu) | ((e1 & 0xFu) << 4));
        dst[2 * j + 1] = (uint8_t) ((e2 & 0xFu) | ((e3 & 0xFu) << 4));
    }
}

static std::vector<uint8_t> read_slice(const std::string & path, uint64_t off, uint64_t len) {
    std::ifstream f(path, std::ios::binary);
    f.seekg((std::streamoff) off);
    std::vector<uint8_t> b(len);
    f.read((char *) b.data(), (std::streamsize) len);
    return b;
}

int main(int argc, char ** argv) {
    if (argc < 8) { fprintf(stderr, "Usage: %s shard pk_off sc_off of_off N K out_json\n", argv[0]); return 1; }
    std::string shard = argv[1], out_json = argv[7];
    uint64_t pk_off = std::stoull(argv[2]), sc_off = std::stoull(argv[3]), of_off = std::stoull(argv[4]);
    int N = std::stoi(argv[5]), K = std::stoi(argv[6]);
    if (K != 6656) { fprintf(stderr, "K must be 6656\n"); return 1; }
    int nb = K / K_GROUP;
    auto h_pk = read_slice(shard, pk_off, (uint64_t) N * (K / 2));
    auto h_sc = read_slice(shard, sc_off, (uint64_t) N * nb * 2);
    auto h_of = read_slice(shard, of_off, (uint64_t) N * nb * 2);

    uint64_t hist[16] = {};
    for (uint8_t b : h_pk) { hist[b & 15]++; hist[b >> 4]++; }
    uint16_t freq[16], start[16];
    uint8_t s2s[PROB_SCALE];
    build_freq_table(hist, freq, start, s2s);
    std::vector<uint32_t> h_lut(PROB_SCALE);
    for (uint32_t i = 0; i < PROB_SCALE; ++i) h_lut[i] = (uint32_t) s2s[i] | ((uint32_t) freq[s2s[i]] << 4) | ((uint32_t) start[s2s[i]] << 16);

    int n_tiles = (N + 31) / 32;
    std::vector<uint32_t> h_init((size_t) N * 4, 0), h_toff(n_tiles, 0);
    std::vector<uint16_t> h_tw;
    std::vector<uint8_t> rsym(K);
    std::vector<std::vector<uint16_t>> tr(32);
    size_t raw_words = 0;
    for (int t = 0; t < n_tiles; ++t) {
        int mw = 0;
        for (int l = 0; l < 32; ++l) {
            int r = t * 32 + l;
            tr[l].clear();
            if (r >= N) continue;
            const uint8_t * pr = h_pk.data() + (size_t) r * (K / 2);
            for (int j = 0; j < K / 2; ++j) { rsym[2 * j] = pr[j] & 15; rsym[2 * j + 1] = pr[j] >> 4; }
            rans_encode_row_ilp4(rsym.data(), K, freq, start, &h_init[(size_t) r * 4], tr[l]);
            raw_words += tr[l].size();
            mw = std::max(mw, (int) tr[l].size());
        }
        h_toff[t] = (uint32_t) h_tw.size();
        size_t base = h_tw.size();
        h_tw.resize(base + (size_t) mw * 32, 0);
        for (int l = 0; l < 32; ++l) for (size_t w = 0; w < tr[l].size(); ++w) h_tw[base + w * 32 + l] = tr[l][w];
    }

    // Build deterministic Q8_1 activations
    std::vector<int8_t> h_xq(K);
    std::vector<float> h_xd(K / 32), h_xs(K / 32);
    for (int g = 0; g < K / 32; ++g) {
        float d = 0.01f;
        int sumq = 0;
        for (int j = 0; j < 32; ++j) {
            int8_t q = (int8_t) ((int) ((g * 13 + j * 7) % 121) - 60);
            h_xq[g * 32 + j] = q;
            sumq += q;
        }
        h_xd[g] = d;
        h_xs[g] = d * (float) sumq;
    }

    CHECK_CUDA(cudaMemcpyToSymbol(c_lut10, h_lut.data(), sizeof(uint32_t) * PROB_SCALE));
    uint8_t *d_pk, *d_rt; uint16_t *d_tw; uint32_t *d_to, *d_is; half *d_sc, *d_of;
    int8_t *d_xq; float *d_xd, *d_xs, *d_y0, *d_y1;
    CHECK_CUDA(cudaMalloc(&d_pk, h_pk.size())); CHECK_CUDA(cudaMalloc(&d_rt, h_pk.size()));
    CHECK_CUDA(cudaMalloc(&d_tw, h_tw.size() * 2)); CHECK_CUDA(cudaMalloc(&d_to, h_toff.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_is, h_init.size() * 4)); CHECK_CUDA(cudaMalloc(&d_sc, h_sc.size()));
    CHECK_CUDA(cudaMalloc(&d_of, h_of.size())); CHECK_CUDA(cudaMalloc(&d_xq, K));
    CHECK_CUDA(cudaMalloc(&d_xd, (K / 32) * 4)); CHECK_CUDA(cudaMalloc(&d_xs, (K / 32) * 4));
    CHECK_CUDA(cudaMalloc(&d_y0, N * 4)); CHECK_CUDA(cudaMalloc(&d_y1, N * 4));
    CHECK_CUDA(cudaMemcpy(d_pk, h_pk.data(), h_pk.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tw, h_tw.data(), h_tw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_to, h_toff.data(), h_toff.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_is, h_init.data(), h_init.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_of, h_of.data(), h_of.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xq, h_xq.data(), K, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xd, h_xd.data(), (K / 32) * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xs, h_xs.data(), (K / 32) * 4, cudaMemcpyHostToDevice));

    kernel_rans_ilp4_verify<<<n_tiles, 32>>>(d_tw, d_to, d_is, d_rt, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> h_rt(h_pk.size());
    CHECK_CUDA(cudaMemcpy(h_rt.data(), d_rt, h_pk.size(), cudaMemcpyDeviceToHost));
    size_t mis = 0;
    for (size_t i = 0; i < h_pk.size(); ++i) if (h_rt[i] != h_pk[i]) mis++;

    dim3 b0(32, 4); int g0 = (N + 3) / 4;
    kernel_fq4_dp4a_gemv<<<g0, b0, K>>>(d_pk, d_sc, d_of, d_xq, d_xd, d_xs, d_y0, N, K);
    kernel_rans_ilp4_dp4a_gemv<6656><<<(N + 127) / 128, 128>>>(d_tw, d_to, d_is, d_sc, d_of, d_xq, d_xd, d_xs, d_y1, N);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> y0(N), y1(N);
    CHECK_CUDA(cudaMemcpy(y0.data(), d_y0, N * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(y1.data(), d_y1, N * 4, cudaMemcpyDeviceToHost));
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (int i = 0; i < N; ++i) {
        double d = (double) y0[i] - y1[i];
        max_abs = std::max(max_abs, fabs(d)); num += d * d; den += (double) y0[i] * y0[i];
    }
    double nmse = num / std::max(den, 1e-30);

    auto bench = [&](auto fn, int reps) {
        for (int i = 0; i < 8; ++i) fn();
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> ms(reps);
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int i = 0; i < reps; ++i) {
            cudaEventRecord(e0); fn(); cudaEventRecord(e1); cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms[i], e0, e1);
        }
        std::sort(ms.begin(), ms.end());
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        return std::pair<double, double>{ ms[reps / 2] * 1000.0, ms[(int) (reps * 0.95)] * 1000.0 };
    };
    auto [u_med, u_p95] = bench([&]() { kernel_fq4_dp4a_gemv<<<g0, b0, K>>>(d_pk, d_sc, d_of, d_xq, d_xd, d_xs, d_y0, N, K); }, 60);
    auto [r_med, r_p95] = bench([&]() { kernel_rans_ilp4_dp4a_gemv<6656><<<(N + 127) / 128, 128>>>(d_tw, d_to, d_is, d_sc, d_of, d_xq, d_xd, d_xs, d_y1, N); }, 60);

    double total_w = (double) N * K;
    double uncomp_b = (double) h_pk.size() + h_sc.size() + h_of.size();
    double comp_b = (double) h_tw.size() * 2.0 + h_init.size() * 4.0 + h_toff.size() * 4.0 + PROB_SCALE * 4.0 + h_sc.size() + h_of.size();
    double pad_pct = 100.0 * ((double) h_tw.size() - raw_words) / (double) raw_words;
    printf("v2 [%dx%d]: raw=%.2f MiB (%.4f bpw), rANS_ilp4=%.2f MiB (%.4f bpw, stream=%.4f, pad=%.2f%%), ratio=%.3fx\n",
           N, K, uncomp_b / 1048576.0, uncomp_b * 8.0 / total_w,
           comp_b / 1048576.0, comp_b * 8.0 / total_w, (double) raw_words * 16.0 / total_w, pad_pct, uncomp_b / comp_b);
    printf("v2 round-trip mismatches: %zu / %zu | parity max_abs=%.3e nmse=%.3e\n", mis, h_pk.size(), max_abs, nmse);
    printf("Uncompressed dp4a GEMV:  med=%.1f us p95=%.1f us phys=%.1f GB/s\n", u_med, u_p95, uncomp_b / (u_med * 1e3));
    printf("rANS ILP4 dp4a GEMV:     med=%.1f us p95=%.1f us phys=%.1f GB/s equiv_uncomp=%.1f GB/s (%.2fx vs raw dp4a)\n",
           r_med, r_p95, comp_b / (r_med * 1e3), uncomp_b / (r_med * 1e3), u_med / r_med);

    FILE * jf = fopen(out_json.c_str(), "w");
    fprintf(jf,
        "{\n  \"variant\": \"ilp4_prob10_smem_dp4a\",\n  \"shape\": [%d, %d],\n"
        "  \"uncompressed_bytes\": %.0f,\n  \"compressed_total_bytes\": %.0f,\n"
        "  \"raw_bpw\": %.4f,\n  \"rans_stream_bpw\": %.4f,\n  \"rans_total_bpw\": %.4f,\n"
        "  \"warp_pad_pct\": %.3f,\n  \"compression_ratio\": %.4f,\n"
        "  \"roundtrip_mismatches\": %zu,\n  \"gemv_max_abs\": %.6e,\n  \"gemv_nmse\": %.6e,\n"
        "  \"uncomp_dp4a_med_us\": %.2f,\n  \"uncomp_dp4a_p95_us\": %.2f,\n  \"uncomp_dp4a_phys_gb_s\": %.2f,\n"
        "  \"rans_ilp4_med_us\": %.2f,\n  \"rans_ilp4_p95_us\": %.2f,\n  \"rans_ilp4_phys_gb_s\": %.2f,\n"
        "  \"rans_ilp4_equiv_uncomp_gb_s\": %.2f,\n  \"speedup_vs_raw_dp4a\": %.3f\n}\n",
        N, K, uncomp_b, comp_b, uncomp_b * 8.0 / total_w, (double) raw_words * 16.0 / total_w,
        comp_b * 8.0 / total_w, pad_pct, uncomp_b / comp_b, mis, max_abs, nmse,
        u_med, u_p95, uncomp_b / (u_med * 1e3), r_med, r_p95, comp_b / (r_med * 1e3),
        uncomp_b / (r_med * 1e3), u_med / r_med);
    fclose(jf);
    return mis == 0 ? 0 : 2;
}
