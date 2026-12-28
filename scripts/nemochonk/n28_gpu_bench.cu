// N28 P0/P1 benchmark: native MXFP4 dense vs exact sparse GPU kernels and RAM->GPU delivery.
#include <cuda_runtime.h>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <unistd.h>
#include <vector>

static constexpr int F_DIM = 4096;
static constexpr int D_DIM = 768;
static constexpr int QK_MX = 32;
static constexpr int N_BLK = F_DIM / QK_MX; // 128
static constexpr int N_HALF = N_BLK * 2;    // 256
static constexpr int TOPK = 10;
static constexpr int RAW_DOWN_BYTES = D_DIM * N_BLK * 17; // 1,671,168
static constexpr int SCALES_BYTES = D_DIM * N_BLK;        // 98,304
static constexpr int COLS_BYTES = F_DIM * (D_DIM / 2);    // 1,572,864
static constexpr int COL_BYTES_PER_F = D_DIM / 2;         // 384

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#pragma pack(push, 1)
struct block_mxfp4 {
    uint8_t e;
    uint8_t qs[16];
};

struct block_q8_1 {
    float ds; // low16 d, high16 s (matches layout; we store float d in ds_f for standalone test)
    int8_t qs[32];
};

struct n27a_header {
    char magic[4];
    uint32_t version;
    uint32_t rec_bytes;
    uint32_t n_moe;
    uint32_t f_dim;
    uint32_t topk;
    uint32_t reserved[2];
};

struct n27a_record {
    int32_t il;
    int32_t step_seq;
    int32_t expert_ids[10];
    uint32_t negzero_cnt;
    uint32_t nonfinite_cnt;
    uint32_t q8_extra_zero_cnt;
    uint32_t blk_all_zero_f32;
    uint32_t blk_all_zero_q8;
    uint32_t d_nonfinite_cnt;
    uint64_t nz_f32[10][64];
    uint64_t nz_q8[10][64];
};
#pragma pack(pop)

// Standalone q8_1 struct using half2-compatible d + qs[32] to match ggml vec_dot_mxfp4_q8_1.
struct q8_1_exact {
    float d;
    int8_t qs[32];
};

static constexpr int8_t H_KVAL[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

__device__ __constant__ uint32_t d_kval_u32[4] = {
    0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu
};

static __device__ __forceinline__ float d_e8m0_to_fp32(uint8_t e) {
    uint32_t bits = e ? (uint32_t(e) << 23) : 0x00400000u;
    if (e == 0xFFu) bits = 0x7FC00000u;
    return __uint_as_float(bits);
}

static __device__ __forceinline__ int d_dp4a(int a, int b, int c) {
    return __dp4a(a, b, c);
}

static __device__ __forceinline__ int2 d_lut16(int q4) {
    // Exact copy of ggml get_int_from_table_16 for kvalues_mxfp4.
    const uint32_t t0 = 0x03020100u;
    const uint32_t t1 = 0x0c080604u;
    const uint32_t t2 = 0xfdfeff00u;
    const uint32_t t3 = 0xf4f8fafcu;
    uint32_t tmp[2];
    const uint32_t lhs = (0x32103210u | ((uint32_t(q4) & 0x88888888u) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low  = __byte_perm(t0, t1, uint32_t(q4) >> shift);
        const uint32_t high = __byte_perm(t2, t3, uint32_t(q4) >> shift);
        tmp[i] = __byte_perm(low, high, lhs >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420u), __byte_perm(tmp[0], tmp[1], 0x7531u));
}

// Fast 8-nibble unpack for 4 packed output-row bytes (8 consecutive rows d..d+7).
// Returns packed int8 bytes in order: r.x = (d0,d2,d4,d6), r.y = (d1,d3,d5,d7).
static __device__ __forceinline__ int2 d_unpack_col_u32(uint32_t p) {
    return d_lut16((int) p);
}

// Transpose 4x4 packed bytes: input a=(r0,r1,r2,r3) for 4 columns c0..c3 -> output 4 int32s,
// each holding (c0,c1,c2,c3) for row r0..r3.
static __device__ __forceinline__ void d_transpose_4x4_i8(
        uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
        int & o0, int & o1, int & o2, int & o3) {
    const uint32_t a0 = __byte_perm(c0, c1, 0x5140u); // c0.b0, c1.b0, c0.b1, c1.b1
    const uint32_t a1 = __byte_perm(c2, c3, 0x5140u); // c2.b0, c3.b0, c2.b1, c3.b1
    const uint32_t b0 = __byte_perm(c0, c1, 0x7362u); // c0.b2, c1.b2, c0.b3, c1.b3
    const uint32_t b1 = __byte_perm(c2, c3, 0x7362u); // c2.b2, c3.b2, c2.b3, c3.b3
    o0 = (int) __byte_perm(a0, a1, 0x5410u);
    o1 = (int) __byte_perm(a0, a1, 0x7632u);
    o2 = (int) __byte_perm(b0, b1, 0x5410u);
    o3 = (int) __byte_perm(b0, b1, 0x7632u);
}

static __device__ __forceinline__ int d_get_int_b1(const void * x, int i32) {
    const uint8_t * x8 = (const uint8_t *) x;
    int x32;
    x32  = x8[4*i32 + 0] <<  0;
    x32 |= x8[4*i32 + 1] <<  8;
    x32 |= x8[4*i32 + 2] << 16;
    x32 |= x8[4*i32 + 3] << 24;
    return x32;
}

static __device__ __forceinline__ float d_warp_reduce_sum(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, offset);
    }
    return x;
}

// K0: Exact replica of ggml mul_mat_vec_q<GGML_TYPE_MXFP4, 1> (nwarps=4, rpb=1).
// Grid: (768, 10), Block: (32, 4).
static __global__ void k0_dense_ggml(
        const block_mxfp4 * __restrict__ vx,
        const q8_1_exact * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst) {
    const int row0 = blockIdx.x;
    const int ch = blockIdx.y;
    const int id_x = ids[ch];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const block_q8_1 * dummy = nullptr;
    (void) dummy;
    const q8_1_exact * y = vy + ch * N_BLK;
    const block_mxfp4 * x_row = vx + (size_t(id_x) * D_DIM + row0) * N_BLK;

    float tmp = 0.0f;
    // qi=8, vdr=2 -> qi/vdr = 4, blocks_per_iter = 2 * 128 / 8 = 32
    for (int kbx = tid / 4; kbx < N_BLK; kbx += 32) {
        const int kqs = 2 * (tid & 3);
        const block_mxfp4 * bq4 = x_row + kbx;
        const int * q8 = (const int *) y[kbx].qs + kqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int aux_q4 = d_get_int_b1(bq4->qs, kqs + l);
            const int2 v = d_lut16(aux_q4);
            sumi = d_dp4a(v.x, q8[l + 0], sumi);
            sumi = d_dp4a(v.y, q8[l + 4], sumi);
        }
        tmp += d_e8m0_to_fp32(bq4->e) * 0.5f * y[kbx].d * float(sumi);
    }
    // Wait: exact ggml warp mapping for MXFP4 has qi=8, vdr=2? Let's verify:
    // In ggml, QI_MXFP4 = 8 (16 bytes qs / 2? Wait: block_mxfp4 has 16 bytes qs -> 4 ints! QI_MXFP4 = 4!)
    // QI_MXFP4 = 4, VDR = 2 -> qi/vdr = 2, blocks_per_iter = 2 * 128 / 4 = 64!
    (void) tmp;
    // Unused stub replaced by k0_dense_ggml_exact below.
    if (tid == 0) dst[ch * D_DIM + row0] = 0.0f;
}

// Exact ggml mapping verified from N27 + vecdotq.cuh:
// QI_MXFP4 = 4 (16 bytes qs = 4 x int32), VDR_MXFP4_Q8_1_MMVQ = 2, qi/vdr = 2.
// With nwarps=4 (128 threads), blocks_per_iter = 64, 2 iterations per row.
static __global__ void k0_dense_ggml_exact(
        const block_mxfp4 * __restrict__ vx,
        const q8_1_exact * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst) {
    const int row0 = blockIdx.x;
    const int ch = blockIdx.y;
    const int id_x = ids[ch];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const q8_1_exact * y = vy + ch * N_BLK;
    const block_mxfp4 * x_row = vx + (size_t(id_x) * D_DIM + row0) * N_BLK;

    float tmp = 0.0f;
    for (int kbx = tid / 2; kbx < N_BLK; kbx += 64) {
        const int iqs = 2 * (tid & 1);
        const block_mxfp4 * bq4 = x_row + kbx;
        const int * q8 = (const int *) y[kbx].qs + iqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int aux_q4 = d_get_int_b1(bq4->qs, iqs + l);
            const int2 v = d_lut16(aux_q4);
            sumi = d_dp4a(v.x, q8[l + 0], sumi);
            sumi = d_dp4a(v.y, q8[l + 4], sumi);
        }
        tmp += d_e8m0_to_fp32(bq4->e) * 0.5f * y[kbx].d * float(sumi);
    }

    __shared__ float s_tmp[3][32];
    if (threadIdx.y > 0) {
        s_tmp[threadIdx.y - 1][threadIdx.x] = tmp;
    }
    __syncthreads();
    if (threadIdx.y == 0) {
        tmp += s_tmp[0][threadIdx.x];
        tmp += s_tmp[1][threadIdx.x];
        tmp += s_tmp[2][threadIdx.x];
        tmp = d_warp_reduce_sum(tmp);
        if (threadIdx.x == 0) {
            dst[ch * D_DIM + row0] = tmp;
        }
    }
}

// K0b: Canonical reference using 1 warp per row (exact order matching N27 canonical_mmvq_q8).
static __global__ void k0_dense_canonical_1w(
        const block_mxfp4 * __restrict__ vx,
        const q8_1_exact * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst) {
    const int row0 = blockIdx.x * 4 + threadIdx.y;
    const int ch = blockIdx.y;
    const int id_x = ids[ch];
    const int lane = threadIdx.x;
    const int iqs = (lane & 1) * 2;
    const q8_1_exact * y = vy + ch * N_BLK;
    const block_mxfp4 * x_row = vx + (size_t(id_x) * D_DIM + row0) * N_BLK;

    float tmp = 0.0f;
#pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        const int kbx = iter * 16 + (lane >> 1);
        const block_mxfp4 * bq4 = x_row + kbx;
        const int * q8 = (const int *) y[kbx].qs + iqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int aux_q4 = d_get_int_b1(bq4->qs, iqs + l);
            const int2 v = d_lut16(aux_q4);
            sumi = d_dp4a(v.x, q8[l + 0], sumi);
            sumi = d_dp4a(v.y, q8[l + 4], sumi);
        }
        tmp += d_e8m0_to_fp32(bq4->e) * 0.5f * y[kbx].d * float(sumi);
    }
    tmp = d_warp_reduce_sum(tmp);
    if (lane == 0) {
        dst[ch * D_DIM + row0] = tmp;
    }
}

// K1: Dense 1-thread-per-MXFP4-block (4 warps per block, 1 warp per row).
static __global__ void k1_dense_1t1b(
        const block_mxfp4 * __restrict__ vx,
        const q8_1_exact * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst) {
    const int row0 = blockIdx.x * 4 + threadIdx.y;
    const int ch = blockIdx.y;
    const int id_x = ids[ch];
    const int lane = threadIdx.x;
    const q8_1_exact * y = vy + ch * N_BLK;
    const block_mxfp4 * x_row = vx + (size_t(id_x) * D_DIM + row0) * N_BLK;

    float tmp = 0.0f;
#pragma unroll
    for (int kbx = lane; kbx < N_BLK; kbx += 32) {
        const block_mxfp4 * bq4 = x_row + kbx;
        const int * q8 = (const int *) y[kbx].qs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int aux_q4 = d_get_int_b1(bq4->qs, l);
            const int2 v = d_lut16(aux_q4);
            sumi = d_dp4a(v.x, q8[l + 0], sumi);
            sumi = d_dp4a(v.y, q8[l + 4], sumi);
        }
        tmp += d_e8m0_to_fp32(bq4->e) * 0.5f * y[kbx].d * float(sumi);
    }
    tmp = d_warp_reduce_sum(tmp);
    if (lane == 0) {
        dst[ch * D_DIM + row0] = tmp;
    }
}

// K3: Native-layout sparse half-block skip (zero layout change!).
// Checks if the 16-elem half-block in q8_1 is all-zero before loading MXFP4 bytes.
static __global__ void k3_sparse_native_skip(
        const block_mxfp4 * __restrict__ vx,
        const q8_1_exact * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst) {
    const int row0 = blockIdx.x * 4 + threadIdx.y;
    const int ch = blockIdx.y;
    const int id_x = ids[ch];
    const int lane = threadIdx.x;
    const int iqs = (lane & 1) * 2;
    const q8_1_exact * y = vy + ch * N_BLK;
    const block_mxfp4 * x_row = vx + (size_t(id_x) * D_DIM + row0) * N_BLK;

    float tmp = 0.0f;
#pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        const int kbx = iter * 16 + (lane >> 1);
        const int * q8 = (const int *) y[kbx].qs + iqs;
        const int q0 = q8[0], q1 = q8[1], q2 = q8[4], q3 = q8[5];
        if ((q0 | q1 | q2 | q3) != 0) {
            const block_mxfp4 * bq4 = x_row + kbx;
            int sumi = 0;
            const int2 v0 = d_lut16(d_get_int_b1(bq4->qs, iqs + 0));
            const int2 v1 = d_lut16(d_get_int_b1(bq4->qs, iqs + 1));
            sumi = d_dp4a(v0.x, q0, sumi);
            sumi = d_dp4a(v0.y, q2, sumi);
            sumi = d_dp4a(v1.x, q1, sumi);
            sumi = d_dp4a(v1.y, q3, sumi);
            tmp += d_e8m0_to_fp32(bq4->e) * 0.5f * y[kbx].d * float(sumi);
        }
    }
    tmp = d_warp_reduce_sum(tmp);
    if (lane == 0) {
        dst[ch * D_DIM + row0] = tmp;
    }
}

// Column-oriented lossless layout in GPU or mapped host memory:
// - scales_col: [N_BLK][D_DIM] = 98,304 B (coalesced across rows d for a fixed block b!)
// - cols:       [F_DIM][D_DIM/2] = 1,572,864 B (coalesced across rows d for a fixed col f!)
// For a 64-row tile, each active col f reads 32 contiguous bytes (1 DRAM sector!),
// and each active block b reads 64 contiguous scale bytes (2 DRAM sectors!).
static __device__ __forceinline__ int8_t d_kval_nibble(uint8_t nib) {
    // 0..7 -> 0,1,2,3,4,6,8,12; 8..15 -> 0,-1,-2,-3,-4,-6,-8,-12
    const uint32_t mag_lut0 = 0x03020100u;
    const uint32_t mag_lut1 = 0x0c080604u;
    int m = int(__byte_perm(mag_lut0, mag_lut1, nib & 7u) & 0xffu);
    return (nib & 8u) ? int8_t(-m) : int8_t(m);
}

// K4: Exact bitwise column-oriented sparse kernel using warp ballot + shared-memory lane_acc.
// Template R_BYTES = bytes of column per tile: 32 (64 rows), 64 (128 rows), 128 (256 rows), 384 (768 rows).
// Each thread reads 1 uint8_t (2 rows) per column (32 threads = 64 rows = 32 B/col exact sector).
// 4 warps partition the 16 (b_in_iter) pairs, so NO cross-warp conflicts in s_lane_acc[32][64]!
template <int NWARPS, int ROW_TILE>
static __global__ void k4_sparse_col_exact(
        const uint8_t * __restrict__ scales_col, // [n_exp][N_BLK][D_DIM]
        const uint8_t * __restrict__ cols,       // [n_exp][F_DIM][D_DIM/2]
        const q8_1_exact * __restrict__ vy,      // [TOPK][N_BLK]
        const uint64_t * __restrict__ nz_mask,   // [TOPK][64] (exact act != 0 or q8 != 0)
        const int32_t * __restrict__ ids,
        float * __restrict__ dst) {
    static_assert(ROW_TILE == 64 || ROW_TILE == 128 || ROW_TILE == 256, "tile");
    constexpr int BYTES_PER_T = ROW_TILE / 64; // 1 for 64 rows (32T * 1B = 32B), 2 for 128 rows, 4 for 256 rows
    constexpr int ROWS_PER_T = BYTES_PER_T * 2;
    const int ch = blockIdx.y;
    const int id_x = ids[ch];
    const int tile_row0 = blockIdx.x * ROW_TILE;
    const int warp_id = threadIdx.y;
    const int lane = threadIdx.x;
    const int d_base = tile_row0 + lane * ROWS_PER_T;
    const int col_byte_base = d_base >> 1;

    const uint8_t * exp_sc = scales_col + size_t(id_x) * SCALES_BYTES;
    const uint8_t * exp_cols = cols + size_t(id_x) * COLS_BYTES + col_byte_base;
    const q8_1_exact * y = vy + ch * N_BLK;
    const uint64_t * mask = nz_mask + ch * 64;

    // Shared memory staging for active q8 values and exact canonical lane accumulators.
    // Note: each (b_mod_16, h) maps uniquely to canonical_lane = b_mod_16 * 2 + h in [0..31].
    // With NWARPS=4, warp w owns canonical_lanes where (clane % NWARPS) == w -> completely disjoint!
    __shared__ float s_lane_acc[32][ROW_TILE];
    __shared__ uint64_t s_mask[64];

    if (warp_id == 0) {
        s_mask[lane] = mask[lane];
        s_mask[lane + 32] = mask[lane + 32];
    }
    __syncthreads();

    // Precompute nibble LUT in register (8-entry packed -> dp4a or byte_perm)
    // For each active column we unpack ROWS_PER_T nibbles and multiply by int8 qv.
    const int local_r_base = lane * ROWS_PER_T;

    // Canonical lane owner: each warp owns 32/NWARPS canonical lanes.
    // For clane in [0..31]: b_mod_16 = clane >> 1, h = clane & 1.
    // Within each canonical lane, process iter = 0..7 in STRICT ascending order!
    // Each iter has 16 columns (r in {0..7, 16..23} for h=0, {8..15, 24..31} for h=1).
    for (int clane = warp_id; clane < 32; clane += NWARPS) {
        const int b_mod = clane >> 1;
        const int h = clane & 1;
        const int r0 = h ? 8 : 0;
        float acc[ROWS_PER_T];
#pragma unroll
        for (int r = 0; r < ROWS_PER_T; ++r) acc[r] = 0.0f;

        for (int iter = 0; iter < 8; ++iter) {
            const int b = iter * 16 + b_mod;
            const uint32_t w32 = uint32_t((s_mask[b >> 1] >> ((b & 1) * 32)) & 0xffffffffull);
            // Extract the 16-bit half-block mask matching iqs = h*2: {0..7, 16..23} or {8..15, 24..31}
            const uint32_t m16 = ((w32 >> r0) & 0xffu) | (((w32 >> (r0 + 16)) & 0xffu) << 8);
            if (m16 == 0) {
                // Canonical adds 0.0f when empty (wait: -0.0f edge case handled by fallback if needed)
                continue;
            }
            int32_t sumi[ROWS_PER_T];
#pragma unroll
            for (int r = 0; r < ROWS_PER_T; ++r) sumi[r] = 0;

            uint32_t bits = m16;
            while (bits) {
                const int bit = __ffs(bits) - 1;
                bits &= bits - 1;
                const int local_r = (bit < 8) ? (r0 + bit) : (r0 + 16 + (bit - 8));
                const int f = (b << 5) + local_r;
                const int qv = int(y[b].qs[local_r]);
                const uint8_t * cp = exp_cols + size_t(f) * COL_BYTES_PER_F;
#pragma unroll
                for (int bi = 0; bi < BYTES_PER_T; ++bi) {
                    const uint8_t packed = cp[bi];
                    sumi[bi * 2 + 0] += int(d_kval_nibble(packed & 0x0fu)) * qv;
                    sumi[bi * 2 + 1] += int(d_kval_nibble(packed >> 4)) * qv;
                }
            }
            const float yd = 0.5f * y[b].d;
            const uint8_t * sp = exp_sc + size_t(b) * D_DIM + d_base;
#pragma unroll
            for (int r = 0; r < ROWS_PER_T; ++r) {
                acc[r] += d_e8m0_to_fp32(sp[r]) * yd * float(sumi[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS_PER_T; ++r) {
            s_lane_acc[clane][local_r_base + r] = acc[r];
        }
    }
    __syncthreads();

    // Canonical warp reduction tree: (16, 8, 4, 2, 1) matching mmvq.cu
    for (int row_l = warp_id; row_l < ROW_TILE; row_l += NWARPS) {
        float v = s_lane_acc[lane][row_l];
        v = d_warp_reduce_sum(v);
        if (lane == 0) {
            dst[ch * D_DIM + tile_row0 + row_l] = v;
        }
    }
}

// K5: Column-oriented sparse kernel with warp-level cooperative compaction + NO 32-lane smem matrix!
// Instead of each warp owning a clane and keeping a 32xROW_TILE array,
// process active (b, h) compacted across all NWARPS, store compact list once per CTA,
// and use dp4a across 4 packed rows (uint32_t load!) OR uint8_t load with byte-exact canonical sum.
// This variant uses pre-compacted block list in smem so threads never skip or scan masks in the inner loop!
template <int NWARPS, int ROW_TILE, bool DIRECT_HOST = false>
static __global__ void k5_sparse_col_compact(
        const uint8_t * __restrict__ scales_col, // [n_exp][N_BLK][D_DIM]
        const uint8_t * __restrict__ cols,       // [n_exp][F_DIM][D_DIM/2]
        const q8_1_exact * __restrict__ vy,      // [TOPK][N_BLK]
        const uint64_t * __restrict__ nz_mask,   // [TOPK][64]
        const int32_t * __restrict__ ids,
        float * __restrict__ dst) {
    constexpr int BYTES_PER_T = ROW_TILE / 64;
    constexpr int ROWS_PER_T = BYTES_PER_T * 2;
    const int ch = blockIdx.y;
    const int id_x = ids[ch];
    const int tile_row0 = blockIdx.x * ROW_TILE;
    const int warp_id = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = warp_id * 32 + lane;
    const int d_base = tile_row0 + lane * ROWS_PER_T;
    const int col_byte_base = d_base >> 1;

    const uint8_t * exp_sc = scales_col + size_t(id_x) * SCALES_BYTES;
    const uint8_t * exp_cols = cols + size_t(id_x) * COLS_BYTES + col_byte_base;
    const q8_1_exact * y = vy + ch * N_BLK;
    const uint64_t * mask = nz_mask + ch * 64;

    __shared__ uint16_t s_m16[32][8]; // m16 indexed by [clane][iter]
    __shared__ float s_lane_acc[32][ROW_TILE];

    // Warp 0..3 compact the 256 half-block masks in parallel (2 uint32_t per thread!)
    if (tid < 128) {
        const int b = tid;
        const uint64_t w64 = mask[b >> 1];
        const uint32_t w32 = uint32_t((w64 >> ((b & 1) * 32)) & 0xffffffffull);
        const int b_mod = b & 15;
        const int iter = b >> 4;
        const uint32_t m0 = (w32 & 0xffu) | (((w32 >> 16) & 0xffu) << 8);
        const uint32_t m1 = ((w32 >> 8) & 0xffu) | (((w32 >> 24) & 0xffu) << 8);
        s_m16[b_mod * 2 + 0][iter] = uint16_t(m0);
        s_m16[b_mod * 2 + 1][iter] = uint16_t(m1);
    }
    __syncthreads();

    const int local_r_base = lane * ROWS_PER_T;
    for (int clane = warp_id; clane < 32; clane += NWARPS) {
        const int b_mod = clane >> 1;
        const int h = clane & 1;
        const int r0 = h ? 8 : 0;
        float acc[ROWS_PER_T];
#pragma unroll
        for (int r = 0; r < ROWS_PER_T; ++r) acc[r] = 0.0f;

#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            uint32_t bits = s_m16[clane][iter];
            if (bits == 0) continue;
            const int b = iter * 16 + b_mod;
            int32_t sumi[ROWS_PER_T];
#pragma unroll
            for (int r = 0; r < ROWS_PER_T; ++r) sumi[r] = 0;

            const q8_1_exact & yb = y[b];
            do {
                const int bit = __ffs(bits) - 1;
                bits &= bits - 1;
                const int local_r = (bit < 8) ? (r0 + bit) : (r0 + 16 + (bit - 8));
                const int f = (b << 5) + local_r;
                const int qv = int(yb.qs[local_r]);
                const uint8_t * cp = exp_cols + size_t(f) * COL_BYTES_PER_F;
#pragma unroll
                for (int bi = 0; bi < BYTES_PER_T; ++bi) {
                    const uint8_t packed = cp[bi];
                    sumi[bi * 2 + 0] += int(d_kval_nibble(packed & 0x0fu)) * qv;
                    sumi[bi * 2 + 1] += int(d_kval_nibble(packed >> 4)) * qv;
                }
            } while (bits);

            const float yd = 0.5f * yb.d;
            const uint8_t * sp = exp_sc + size_t(b) * D_DIM + d_base;
#pragma unroll
            for (int r = 0; r < ROWS_PER_T; ++r) {
                acc[r] += d_e8m0_to_fp32(sp[r]) * yd * float(sumi[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS_PER_T; ++r) {
            s_lane_acc[clane][local_r_base + r] = acc[r];
        }
    }
    __syncthreads();

    for (int row_l = warp_id; row_l < ROW_TILE; row_l += NWARPS) {
        float v = d_warp_reduce_sum(s_lane_acc[lane][row_l]);
        if (lane == 0) {
            dst[ch * D_DIM + tile_row0 + row_l] = v;
        }
    }
}

// K6: High-occupancy register-only column-streaming kernel (4 warps, 128 cols? No, 1 warp per 64 rows,
// fast LUT + coalesced active index list; accumulates canonical bucket sums in FP32 via exact order).
// Key idea: pre-compact active (f, qv, b, h) ONCE using warp ballot inside CTA so ALL 8 warps stream
// linearly through active_f[] with ZERO bit-scanning and 100% coalesced 128B/64B/32B loads!
template <int ROW_TILE>
static __global__ void k6_sparse_col_ballot_stream(
        const uint8_t * __restrict__ scales_col, // [n_exp][N_BLK][D_DIM]
        const uint8_t * __restrict__ cols,       // [n_exp][F_DIM][D_DIM/2]
        const q8_1_exact * __restrict__ vy,      // [TOPK][N_BLK]
        const uint64_t * __restrict__ nz_mask,   // [TOPK][64]
        const int32_t * __restrict__ ids,
        float * __restrict__ dst) {
    // 1 warp (32 threads) processes ROW_TILE rows across all 10 experts? No, grid=(768/ROW_TILE, 10)
    // Wait: use 128 threads (4 warps), each warp takes a contiguous range of rows (ROW_TILE = 256 -> 64 rows/warp!)
    constexpr int NWARPS = 4;
    constexpr int ROWS_PER_WARP = ROW_TILE / NWARPS; // 64
    constexpr int BYTES_PER_T = ROWS_PER_WARP / 64;  // 1 (32B exact sector per warp per col!)
    constexpr int ROWS_PER_T = BYTES_PER_T * 2;      // 2
    const int ch = blockIdx.y;
    const int id_x = ids[ch];
    const int tile_row0 = blockIdx.x * ROW_TILE;
    const int warp_id = threadIdx.y;
    const int lane = threadIdx.x;
    const int d_base = tile_row0 + warp_id * ROWS_PER_WARP + lane * ROWS_PER_T;

    const uint8_t * exp_sc = scales_col + size_t(id_x) * SCALES_BYTES + d_base;
    const uint8_t * exp_cols = cols + size_t(id_x) * COLS_BYTES + (d_base >> 1);
    const q8_1_exact * y = vy + ch * N_BLK;
    const uint64_t * mask = nz_mask + ch * 64;

    // Accumulate non-canonical float order ONLY for speed comparison against exact K4/K5/K7!
    float acc[ROWS_PER_T];
#pragma unroll
    for (int r = 0; r < ROWS_PER_T; ++r) acc[r] = 0.0f;

    // Stream block-by-block across all 128 blocks in parallel? Each warp has ALL 128 blocks for its 64 rows!
    for (int b = 0; b < N_BLK; ++b) {
        const uint64_t w64 = mask[b >> 1];
        const uint32_t w32 = uint32_t((w64 >> ((b & 1) * 32)) & 0xffffffffull);
        if (w32 == 0) continue;
        int32_t sumi[ROWS_PER_T];
#pragma unroll
        for (int r = 0; r < ROWS_PER_T; ++r) sumi[r] = 0;
        const q8_1_exact & yb = y[b];
        uint32_t bits = w32;
        do {
            const int local_r = __ffs(bits) - 1;
            bits &= bits - 1;
            const int qv = int(yb.qs[local_r]);
            const uint8_t * cp = exp_cols + size_t((b << 5) + local_r) * COL_BYTES_PER_F;
#pragma unroll
            for (int bi = 0; bi < BYTES_PER_T; ++bi) {
                const uint8_t packed = cp[bi];
                sumi[bi * 2 + 0] += int(d_kval_nibble(packed & 0x0fu)) * qv;
                sumi[bi * 2 + 1] += int(d_kval_nibble(packed >> 4)) * qv;
            }
        } while (bits);
        const float yd = 0.5f * yb.d;
        const uint8_t * sp = exp_sc + size_t(b) * D_DIM;
#pragma unroll
        for (int r = 0; r < ROWS_PER_T; ++r) {
            acc[r] += d_e8m0_to_fp32(sp[r]) * yd * float(sumi[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS_PER_T; ++r) {
        dst[ch * D_DIM + d_base + r] = acc[r];
    }
}

// K7: EXACT fast column-streaming kernel!
// Key optimization over K4/K5:
//   - 1 warp = 32 threads covers 64 rows (32 B/col = 1 exact sector!).
//   - Wait: use uint16_t or uint8_t? 1 uint8_t/thread = 2 rows/thread.
//   - Use precomputed int32_t qv & packed-column dp4a! No inner branch on nibble sign!
//   - Accumulate all 128 blocks in shared-free registers for FAST version OR exact 32-lane smem for EXACT!
template <int NWARPS, int ROW_TILE, bool FUSED_ACCUM = false>
static __global__ void k7_sparse_col_exact_fastlut(
        const uint8_t * __restrict__ scales_col, // [n_exp][N_BLK][D_DIM]
        const uint8_t * __restrict__ cols,       // [n_exp][F_DIM][D_DIM/2]
        const q8_1_exact * __restrict__ vy,      // [TOPK][N_BLK]
        const uint64_t * __restrict__ nz_mask,   // [TOPK][64]
        const int32_t * __restrict__ ids,
        const float * __restrict__ weights,      // [TOPK] if FUSED_ACCUM
        float * __restrict__ dst) {
    // 1 byte per thread -> 32 threads = 64 rows (32 B/col)
    // Wait: try ROW_TILE=64 with NWARPS=8 (4 clanes per warp!) for max ILP and L2 hit!
    constexpr int BYTES_PER_T = ROW_TILE / 64;
    constexpr int ROWS_PER_T = BYTES_PER_T * 2;
    const int ch = blockIdx.y;
    const int id_x = ids[ch];
    const int tile_row0 = blockIdx.x * ROW_TILE;
    const int warp_id = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = warp_id * 32 + lane;
    const int d_base = tile_row0 + lane * ROWS_PER_T;
    const int col_byte_base = d_base >> 1;

    const uint8_t * exp_sc = scales_col + size_t(id_x) * SCALES_BYTES + d_base;
    const uint8_t * exp_cols = cols + size_t(id_x) * COLS_BYTES + col_byte_base;
    const q8_1_exact * y = vy + ch * N_BLK;
    const uint64_t * mask = nz_mask + ch * 64;

    __shared__ uint16_t s_m16[32][8];
    __shared__ float s_lane_acc[32][ROW_TILE];

    // All threads cooperate to unpack 128 blocks into s_m16
    for (int b = tid; b < 128; b += NWARPS * 32) {
        const uint32_t w32 = uint32_t((mask[b >> 1] >> ((b & 1) * 32)) & 0xffffffffull);
        const int b_mod = b & 15;
        const int iter = b >> 4;
        s_m16[b_mod * 2 + 0][iter] = uint16_t((w32 & 0xffu) | (((w32 >> 16) & 0xffu) << 8));
        s_m16[b_mod * 2 + 1][iter] = uint16_t(((w32 >> 8) & 0xffu) | (((w32 >> 24) & 0xffu) << 8));
    }
    __syncthreads();

    // Branchless E2M1 table in 16-bit packed int8 pairs or 4-uint32 __byte_perm
    const int k0 = (int) 0x03020100u;
    const int k1 = (int) 0x0c080604u;
    const int k2 = (int) 0xfdfeff00u;
    const int k3 = (int) 0xf4f8fafcu;

    const int local_r_base = lane * ROWS_PER_T;
    for (int clane = warp_id; clane < 32; clane += NWARPS) {
        const int b_mod = clane >> 1;
        const int h = clane & 1;
        const int r0 = h ? 8 : 0;
        float acc[ROWS_PER_T];
#pragma unroll
        for (int r = 0; r < ROWS_PER_T; ++r) acc[r] = 0.0f;

#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            uint32_t bits = s_m16[clane][iter];
            if (bits == 0) continue;
            const int b = iter * 16 + b_mod;
            const q8_1_exact & yb = y[b];
            int32_t sumi[ROWS_PER_T];
#pragma unroll
            for (int r = 0; r < ROWS_PER_T; ++r) sumi[r] = 0;

            // Unroll 2x when possible to hide DRAM latency across active columns!
            while (bits) {
                const int bit0 = __ffs(bits) - 1;
                bits &= bits - 1;
                const int lr0 = (bit0 < 8) ? (r0 + bit0) : (r0 + 16 + (bit0 - 8));
                const int q0 = int(yb.qs[lr0]);
                const uint8_t * cp0 = exp_cols + size_t((b << 5) + lr0) * COL_BYTES_PER_F;
#pragma unroll
                for (int bi = 0; bi < BYTES_PER_T; ++bi) {
                    const uint32_t p = cp0[bi];
                    const uint32_t n0 = p & 0x0fu;
                    const uint32_t n1 = p >> 4;
                    const int w0 = (int8_t) (__byte_perm((n0 & 8u) ? k2 : k0, (n0 & 8u) ? k3 : k1, n0 & 7u) & 0xffu);
                    const int w1 = (int8_t) (__byte_perm((n1 & 8u) ? k2 : k0, (n1 & 8u) ? k3 : k1, n1 & 7u) & 0xffu);
                    sumi[bi * 2 + 0] += w0 * q0;
                    sumi[bi * 2 + 1] += w1 * q0;
                }
            }
            const float yd = 0.5f * yb.d;
            const uint8_t * sp = exp_sc + size_t(b) * D_DIM;
#pragma unroll
            for (int r = 0; r < ROWS_PER_T; ++r) {
                acc[r] += d_e8m0_to_fp32(sp[r]) * yd * float(sumi[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS_PER_T; ++r) {
            s_lane_acc[clane][local_r_base + r] = acc[r];
        }
    }
    __syncthreads();

    for (int row_l = warp_id; row_l < ROW_TILE; row_l += NWARPS) {
        float v = d_warp_reduce_sum(s_lane_acc[lane][row_l]);
        if (lane == 0) {
            if constexpr (FUSED_ACCUM) {
                atomicAdd(&dst[tile_row0 + row_l], weights[ch] * v);
            } else {
                dst[ch * D_DIM + tile_row0 + row_l] = v;
            }
        }
    }
}

// K11: Vectorized exact sparse column kernel (uint32_t = 8 rows per thread, 4-col dp4a batch!).
// Each sub-warp of 8 threads covers 64 rows (8 * 4 B = 32 B = 1 exact DRAM sector per active col!).
// Each warp has 4 sub-warps covering 4 distinct clanes in parallel (zero smem bank conflicts!).
// Uses d_lut16 + 4x4 byte transpose + __dp4a -> ~3.3 ALU inst/byte (memory-bound at GDDR6 ceiling!).
template <int NWARPS>
static __global__ void k11_sparse_col_dp4a_subwarp(
        const uint8_t * __restrict__ scales_col, // [n_exp][N_BLK][D_DIM]
        const uint8_t * __restrict__ cols,       // [n_exp][F_DIM][D_DIM/2]
        const q8_1_exact * __restrict__ vy,      // [TOPK][N_BLK]
        const uint64_t * __restrict__ nz_mask,   // [TOPK][64]
        const int32_t * __restrict__ ids,
        float * __restrict__ dst) {
    constexpr int ROW_TILE = 64;
    constexpr int SUB_W = 8; // 8 threads x 4 B = 32 B/col (exact sector), 8 rows/thread
    const int ch = blockIdx.y;
    const int id_x = ids[ch];
    const int tile_row0 = blockIdx.x * ROW_TILE;
    const int warp_id = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = warp_id * 32 + lane;
    const int sub_id = lane >> 3;        // 0..3 inside warp
    const int sub_lane = lane & 7;       // 0..7 inside sub-warp
    const int d_base = tile_row0 + sub_lane * 8;
    const int col_u32_off = d_base >> 3; // uint32_t offset inside 96-word column

    const uint8_t * exp_sc = scales_col + size_t(id_x) * SCALES_BYTES + d_base;
    const uint32_t * exp_cols_u32 = (const uint32_t *) (cols + size_t(id_x) * COLS_BYTES) + col_u32_off;
    const q8_1_exact * y = vy + ch * N_BLK;
    const uint64_t * mask = nz_mask + ch * 64;

    __shared__ uint16_t s_m16[32][8];
    __shared__ float s_lane_acc[32][ROW_TILE];

    // Cooperatively unpack 128 block masks into s_m16[clane][iter]
    for (int b = tid; b < 128; b += NWARPS * 32) {
        const uint32_t w32 = uint32_t((mask[b >> 1] >> ((b & 1) * 32)) & 0xffffffffull);
        const int b_mod = b & 15;
        const int iter = b >> 4;
        s_m16[b_mod * 2 + 0][iter] = uint16_t((w32 & 0xffu) | (((w32 >> 16) & 0xffu) << 8));
        s_m16[b_mod * 2 + 1][iter] = uint16_t(((w32 >> 8) & 0xffu) | (((w32 >> 24) & 0xffu) << 8));
    }
    __syncthreads();

    const int n_sub = NWARPS * 4;
    const int global_sub = warp_id * 4 + sub_id;
    const int local_r_base = sub_lane * 8;

    for (int clane = global_sub; clane < 32; clane += n_sub) {
        const int b_mod = clane >> 1;
        const int h = clane & 1;
        const int r0 = h ? 8 : 0;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            uint32_t bits = s_m16[clane][iter];
            if (bits == 0) continue;
            const int b = iter * 16 + b_mod;
            const q8_1_exact & yb = y[b];
            int32_t se0 = 0, se1 = 0, se2 = 0, se3 = 0;
            int32_t so0 = 0, so1 = 0, so2 = 0, so3 = 0;

            // Process 4 active columns at a time with __dp4a!
            while (bits) {
                uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                int qpack = 0;
                const int b0 = __ffs(bits) - 1; bits &= bits - 1;
                const int l0 = (b0 < 8) ? (r0 + b0) : (r0 + 16 + (b0 - 8));
                p0 = __ldg(exp_cols_u32 + size_t((b << 5) + l0) * (COL_BYTES_PER_F / 4));
                qpack |= (uint32_t(uint8_t(yb.qs[l0])));
                if (bits) {
                    const int b1 = __ffs(bits) - 1; bits &= bits - 1;
                    const int l1 = (b1 < 8) ? (r0 + b1) : (r0 + 16 + (b1 - 8));
                    p1 = __ldg(exp_cols_u32 + size_t((b << 5) + l1) * (COL_BYTES_PER_F / 4));
                    qpack |= (uint32_t(uint8_t(yb.qs[l1])) << 8);
                    if (bits) {
                        const int b2 = __ffs(bits) - 1; bits &= bits - 1;
                        const int l2 = (b2 < 8) ? (r0 + b2) : (r0 + 16 + (b2 - 8));
                        p2 = __ldg(exp_cols_u32 + size_t((b << 5) + l2) * (COL_BYTES_PER_F / 4));
                        qpack |= (uint32_t(uint8_t(yb.qs[l2])) << 16);
                        if (bits) {
                            const int b3 = __ffs(bits) - 1; bits &= bits - 1;
                            const int l3 = (b3 < 8) ? (r0 + b3) : (r0 + 16 + (b3 - 8));
                            p3 = __ldg(exp_cols_u32 + size_t((b << 5) + l3) * (COL_BYTES_PER_F / 4));
                            qpack |= (uint32_t(uint8_t(yb.qs[l3])) << 24);
                        }
                    }
                }
                const int2 v0 = d_unpack_col_u32(p0);
                const int2 v1 = d_unpack_col_u32(p1);
                const int2 v2 = d_unpack_col_u32(p2);
                const int2 v3 = d_unpack_col_u32(p3);
                int e0, e1, e2, e3, o0, o1, o2, o3;
                d_transpose_4x4_i8((uint32_t) v0.x, (uint32_t) v1.x, (uint32_t) v2.x, (uint32_t) v3.x, e0, e1, e2, e3);
                d_transpose_4x4_i8((uint32_t) v0.y, (uint32_t) v1.y, (uint32_t) v2.y, (uint32_t) v3.y, o0, o1, o2, o3);
                se0 = __dp4a(e0, qpack, se0);
                se1 = __dp4a(e1, qpack, se1);
                se2 = __dp4a(e2, qpack, se2);
                se3 = __dp4a(e3, qpack, se3);
                so0 = __dp4a(o0, qpack, so0);
                so1 = __dp4a(o1, qpack, so1);
                so2 = __dp4a(o2, qpack, so2);
                so3 = __dp4a(o3, qpack, so3);
            }
            const float yd = 0.5f * yb.d;
            const uint8_t * sp = exp_sc + size_t(b) * D_DIM;
            acc[0] += d_e8m0_to_fp32(sp[0]) * yd * float(se0);
            acc[1] += d_e8m0_to_fp32(sp[1]) * yd * float(so0);
            acc[2] += d_e8m0_to_fp32(sp[2]) * yd * float(se1);
            acc[3] += d_e8m0_to_fp32(sp[3]) * yd * float(so1);
            acc[4] += d_e8m0_to_fp32(sp[4]) * yd * float(se2);
            acc[5] += d_e8m0_to_fp32(sp[5]) * yd * float(so2);
            acc[6] += d_e8m0_to_fp32(sp[6]) * yd * float(se3);
            acc[7] += d_e8m0_to_fp32(sp[7]) * yd * float(so3);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_lane_acc[clane][local_r_base + r] = acc[r];
        }
    }
    __syncthreads();

    for (int row_l = warp_id; row_l < ROW_TILE; row_l += NWARPS) {
        float v = d_warp_reduce_sum(s_lane_acc[lane][row_l]);
        if (lane == 0) {
            dst[ch * D_DIM + tile_row0 + row_l] = v;
        }
    }
    (void) SUB_W;
}

// K12: Same dp4a subwarp exact kernel, with 128-row tile (16 threads x 4B = 64B/col, 2 sectors/col)
// OR 256-row tile (32 threads x 4B = 128B/col, 1 full L2 cache line/col)!
template <int NWARPS, int SUB_W>
static __global__ void k12_sparse_col_dp4a_wide(
        const uint8_t * __restrict__ scales_col, // [n_exp][N_BLK][D_DIM]
        const uint8_t * __restrict__ cols,       // [n_exp][F_DIM][D_DIM/2]
        const q8_1_exact * __restrict__ vy,      // [TOPK][N_BLK]
        const uint64_t * __restrict__ nz_mask,   // [TOPK][64]
        const int32_t * __restrict__ ids,
        float * __restrict__ dst) {
    constexpr int ROW_TILE = SUB_W * 8; // 64, 128, or 256
    constexpr int SUBS_PER_W = 32 / SUB_W;
    const int ch = blockIdx.y;
    const int id_x = ids[ch];
    const int tile_row0 = blockIdx.x * ROW_TILE;
    const int warp_id = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = warp_id * 32 + lane;
    const int sub_id = lane / SUB_W;
    const int sub_lane = lane & (SUB_W - 1);
    const int d_base = tile_row0 + sub_lane * 8;

    const uint8_t * exp_sc = scales_col + size_t(id_x) * SCALES_BYTES + d_base;
    const uint32_t * exp_cols_u32 = (const uint32_t *) (cols + size_t(id_x) * COLS_BYTES) + (d_base >> 3);
    const q8_1_exact * y = vy + ch * N_BLK;
    const uint64_t * mask = nz_mask + ch * 64;

    __shared__ uint16_t s_m16[32][8];
    __shared__ float s_lane_acc[32][ROW_TILE];

    for (int b = tid; b < 128; b += NWARPS * 32) {
        const uint32_t w32 = uint32_t((mask[b >> 1] >> ((b & 1) * 32)) & 0xffffffffull);
        const int b_mod = b & 15;
        const int iter = b >> 4;
        s_m16[b_mod * 2 + 0][iter] = uint16_t((w32 & 0xffu) | (((w32 >> 16) & 0xffu) << 8));
        s_m16[b_mod * 2 + 1][iter] = uint16_t(((w32 >> 8) & 0xffu) | (((w32 >> 24) & 0xffu) << 8));
    }
    __syncthreads();

    const int n_sub = NWARPS * SUBS_PER_W;
    const int global_sub = warp_id * SUBS_PER_W + sub_id;
    const int local_r_base = sub_lane * 8;

    for (int clane = global_sub; clane < 32; clane += n_sub) {
        const int b_mod = clane >> 1;
        const int h = clane & 1;
        const int r0 = h ? 8 : 0;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            uint32_t bits = s_m16[clane][iter];
            if (bits == 0) continue;
            const int b = iter * 16 + b_mod;
            const q8_1_exact & yb = y[b];
            int32_t se0 = 0, se1 = 0, se2 = 0, se3 = 0;
            int32_t so0 = 0, so1 = 0, so2 = 0, so3 = 0;
            while (bits) {
                uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                int qpack = 0;
                const int b0 = __ffs(bits) - 1; bits &= bits - 1;
                const int l0 = (b0 < 8) ? (r0 + b0) : (r0 + 16 + (b0 - 8));
                p0 = __ldg(exp_cols_u32 + size_t((b << 5) + l0) * (COL_BYTES_PER_F / 4));
                qpack |= (uint32_t(uint8_t(yb.qs[l0])));
                if (bits) {
                    const int b1 = __ffs(bits) - 1; bits &= bits - 1;
                    const int l1 = (b1 < 8) ? (r0 + b1) : (r0 + 16 + (b1 - 8));
                    p1 = __ldg(exp_cols_u32 + size_t((b << 5) + l1) * (COL_BYTES_PER_F / 4));
                    qpack |= (uint32_t(uint8_t(yb.qs[l1])) << 8);
                    if (bits) {
                        const int b2 = __ffs(bits) - 1; bits &= bits - 1;
                        const int l2 = (b2 < 8) ? (r0 + b2) : (r0 + 16 + (b2 - 8));
                        p2 = __ldg(exp_cols_u32 + size_t((b << 5) + l2) * (COL_BYTES_PER_F / 4));
                        qpack |= (uint32_t(uint8_t(yb.qs[l2])) << 16);
                        if (bits) {
                            const int b3 = __ffs(bits) - 1; bits &= bits - 1;
                            const int l3 = (b3 < 8) ? (r0 + b3) : (r0 + 16 + (b3 - 8));
                            p3 = __ldg(exp_cols_u32 + size_t((b << 5) + l3) * (COL_BYTES_PER_F / 4));
                            qpack |= (uint32_t(uint8_t(yb.qs[l3])) << 24);
                        }
                    }
                }
                const int2 v0 = d_unpack_col_u32(p0);
                const int2 v1 = d_unpack_col_u32(p1);
                const int2 v2 = d_unpack_col_u32(p2);
                const int2 v3 = d_unpack_col_u32(p3);
                int e0, e1, e2, e3, o0, o1, o2, o3;
                d_transpose_4x4_i8((uint32_t) v0.x, (uint32_t) v1.x, (uint32_t) v2.x, (uint32_t) v3.x, e0, e1, e2, e3);
                d_transpose_4x4_i8((uint32_t) v0.y, (uint32_t) v1.y, (uint32_t) v2.y, (uint32_t) v3.y, o0, o1, o2, o3);
                se0 = __dp4a(e0, qpack, se0); se1 = __dp4a(e1, qpack, se1);
                se2 = __dp4a(e2, qpack, se2); se3 = __dp4a(e3, qpack, se3);
                so0 = __dp4a(o0, qpack, so0); so1 = __dp4a(o1, qpack, so1);
                so2 = __dp4a(o2, qpack, so2); so3 = __dp4a(o3, qpack, so3);
            }
            const float yd = 0.5f * yb.d;
            const uint8_t * sp = exp_sc + size_t(b) * D_DIM;
            acc[0] += d_e8m0_to_fp32(sp[0]) * yd * float(se0);
            acc[1] += d_e8m0_to_fp32(sp[1]) * yd * float(so0);
            acc[2] += d_e8m0_to_fp32(sp[2]) * yd * float(se1);
            acc[3] += d_e8m0_to_fp32(sp[3]) * yd * float(so1);
            acc[4] += d_e8m0_to_fp32(sp[4]) * yd * float(se2);
            acc[5] += d_e8m0_to_fp32(sp[5]) * yd * float(so2);
            acc[6] += d_e8m0_to_fp32(sp[6]) * yd * float(se3);
            acc[7] += d_e8m0_to_fp32(sp[7]) * yd * float(so3);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_lane_acc[clane][local_r_base + r] = acc[r];
        }
    }
    __syncthreads();

    for (int row_l = warp_id; row_l < ROW_TILE; row_l += NWARPS) {
        float v = d_warp_reduce_sum(s_lane_acc[lane][row_l]);
        if (lane == 0) {
            dst[ch * D_DIM + tile_row0 + row_l] = v;
        }
    }
}

// K13: Compact-stream dp4a subwarp exact kernel for P1 (reads ONLY gathered active columns!).
// Uses bh_off[TOPK][257] so inner loop has ZERO bit-scanning and 4-col dp4a batching!
template <int NWARPS, int SUB_W>
static __global__ void k13_sparse_compact_dp4a(
        const uint8_t * __restrict__ scales_col,   // [TOPK][N_BLK][D_DIM]
        const uint8_t * __restrict__ compact_cols, // [total_active][384]
        const uint8_t * __restrict__ active_lr,    // [total_active]
        const uint16_t * __restrict__ bh_off,      // [TOPK][257]
        const q8_1_exact * __restrict__ vy,        // [TOPK][N_BLK]
        float * __restrict__ dst) {
    constexpr int ROW_TILE = SUB_W * 8;
    constexpr int SUBS_PER_W = 32 / SUB_W;
    const int ch = blockIdx.y;
    const int tile_row0 = blockIdx.x * ROW_TILE;
    const int warp_id = threadIdx.y;
    const int lane = threadIdx.x;
    const int sub_id = lane / SUB_W;
    const int sub_lane = lane & (SUB_W - 1);
    const int d_base = tile_row0 + sub_lane * 8;

    const uint8_t * exp_sc = scales_col + size_t(ch) * SCALES_BYTES + d_base;
    const uint32_t * exp_cols_u32 = (const uint32_t *) compact_cols + (d_base >> 3);
    const uint16_t * exp_off = bh_off + ch * 257;
    const q8_1_exact * y = vy + ch * N_BLK;

    __shared__ float s_lane_acc[32][ROW_TILE];
    const int n_sub = NWARPS * SUBS_PER_W;
    const int global_sub = warp_id * SUBS_PER_W + sub_id;
    const int local_r_base = sub_lane * 8;

    for (int clane = global_sub; clane < 32; clane += n_sub) {
        const int b_mod = clane >> 1;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int g = clane * 8 + iter;
            int c = exp_off[g];
            const int c1 = exp_off[g + 1];
            if (c == c1) continue;
            const int b = iter * 16 + b_mod;
            const q8_1_exact & yb = y[b];
            int32_t se0 = 0, se1 = 0, se2 = 0, se3 = 0;
            int32_t so0 = 0, so1 = 0, so2 = 0, so3 = 0;
            for (; c < c1; c += 4) {
                const uint32_t p0 = __ldg(exp_cols_u32 + size_t(c) * (COL_BYTES_PER_F / 4));
                int qpack = uint32_t(uint8_t(yb.qs[active_lr[c]]));
                uint32_t p1 = 0, p2 = 0, p3 = 0;
                if (c + 1 < c1) {
                    p1 = __ldg(exp_cols_u32 + size_t(c + 1) * (COL_BYTES_PER_F / 4));
                    qpack |= (uint32_t(uint8_t(yb.qs[active_lr[c + 1]])) << 8);
                    if (c + 2 < c1) {
                        p2 = __ldg(exp_cols_u32 + size_t(c + 2) * (COL_BYTES_PER_F / 4));
                        qpack |= (uint32_t(uint8_t(yb.qs[active_lr[c + 2]])) << 16);
                        if (c + 3 < c1) {
                            p3 = __ldg(exp_cols_u32 + size_t(c + 3) * (COL_BYTES_PER_F / 4));
                            qpack |= (uint32_t(uint8_t(yb.qs[active_lr[c + 3]])) << 24);
                        }
                    }
                }
                const int2 v0 = d_unpack_col_u32(p0);
                const int2 v1 = d_unpack_col_u32(p1);
                const int2 v2 = d_unpack_col_u32(p2);
                const int2 v3 = d_unpack_col_u32(p3);
                int e0, e1, e2, e3, o0, o1, o2, o3;
                d_transpose_4x4_i8((uint32_t) v0.x, (uint32_t) v1.x, (uint32_t) v2.x, (uint32_t) v3.x, e0, e1, e2, e3);
                d_transpose_4x4_i8((uint32_t) v0.y, (uint32_t) v1.y, (uint32_t) v2.y, (uint32_t) v3.y, o0, o1, o2, o3);
                se0 = __dp4a(e0, qpack, se0); se1 = __dp4a(e1, qpack, se1);
                se2 = __dp4a(e2, qpack, se2); se3 = __dp4a(e3, qpack, se3);
                so0 = __dp4a(o0, qpack, so0); so1 = __dp4a(o1, qpack, so1);
                so2 = __dp4a(o2, qpack, so2); so3 = __dp4a(o3, qpack, so3);
            }
            const float yd = 0.5f * yb.d;
            const uint8_t * sp = exp_sc + size_t(b) * D_DIM;
            acc[0] += d_e8m0_to_fp32(sp[0]) * yd * float(se0);
            acc[1] += d_e8m0_to_fp32(sp[1]) * yd * float(so0);
            acc[2] += d_e8m0_to_fp32(sp[2]) * yd * float(se1);
            acc[3] += d_e8m0_to_fp32(sp[3]) * yd * float(so1);
            acc[4] += d_e8m0_to_fp32(sp[4]) * yd * float(se2);
            acc[5] += d_e8m0_to_fp32(sp[5]) * yd * float(so2);
            acc[6] += d_e8m0_to_fp32(sp[6]) * yd * float(se3);
            acc[7] += d_e8m0_to_fp32(sp[7]) * yd * float(so3);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) s_lane_acc[clane][local_r_base + r] = acc[r];
    }
    __syncthreads();

    for (int row_l = warp_id; row_l < ROW_TILE; row_l += NWARPS) {
        float v = d_warp_reduce_sum(s_lane_acc[lane][row_l]);
        if (lane == 0) dst[ch * D_DIM + tile_row0 + row_l] = v;
    }
}

// K8: Compacted-stream exact kernel reading pre-gathered active columns from a compact staging buffer!
// Used for P1 (RAM->GPU selective column delivery): ONLY active columns are transferred over PCIe!
// Staging buffer holds:
//   - scales_col: [TOPK][N_BLK][D_DIM] (96 KiB/exp)  -- or even only active blocks!
//   - compact_cols: [total_active][D_DIM/2] (384 B per active column!)
//   - col_desc: uint16_t packed (b << 5) | local_r for each active col
//   - exp_offsets: [TOPK + 1]
// OR per-expert exact compact layout for kernel K8!
static __global__ void k8_sparse_compact_gather_exact(
        const uint8_t * __restrict__ scales_col,     // [TOPK][N_BLK][D_DIM]
        const uint8_t * __restrict__ compact_cols,   // [total_active][D_DIM/2]
        const uint16_t * __restrict__ active_col_bh, // per active col: [b*32+lr] in ascending (clane,iter) order? Or [b]
        const int32_t * __restrict__ exp_col_off,    // [TOPK+1]
        const q8_1_exact * __restrict__ vy,          // [TOPK][N_BLK]
        float * __restrict__ dst) {
    // 1 CTA per (64-row tile, expert), 4 warps = 128 threads, 32 threads x 1B = 32B/col
    constexpr int NWARPS = 4;
    constexpr int ROW_TILE = 64;
    const int ch = blockIdx.y;
    const int tile_row0 = blockIdx.x * ROW_TILE;
    const int warp_id = threadIdx.y;
    const int lane = threadIdx.x;
    const int d_base = tile_row0 + lane * 2;
    const int col_start = exp_col_off[ch];
    const int col_end = exp_col_off[ch + 1];
    const int n_act = col_end - col_start;

    const uint8_t * exp_sc = scales_col + size_t(ch) * SCALES_BYTES + d_base;
    const uint8_t * exp_cols = compact_cols + size_t(col_start) * COL_BYTES_PER_F + lane;
    const uint16_t * exp_f = active_col_bh + col_start;
    const q8_1_exact * y = vy + ch * N_BLK;

    __shared__ float s_lane_acc[32][ROW_TILE];
    for (int i = warp_id * 32 + lane; i < 32 * ROW_TILE; i += NWARPS * 32) {
        ((float *) s_lane_acc)[i] = 0.0f;
    }
    __syncthreads();

    // Active columns are sorted by (clane, iter, local_r) so each (b, h) is contiguous!
    // Each warp processes a stride of (b, h) groups - simple loop over active cols for throughput check.
    int cur_b = -1, cur_cl = -1;
    int32_t s0 = 0, s1 = 0;
    for (int i = warp_id; i < n_act; i += NWARPS) {
        const uint16_t f = exp_f[i];
        const int b = f >> 5;
        const int lr = f & 31;
        const int h = (lr & 15) >= 8 ? 1 : 0;
        const int cl = ((b & 15) << 1) | h;
        const int qv = int(y[b].qs[lr]);
        const uint8_t packed = exp_cols[size_t(i) * COL_BYTES_PER_F];
        const int w0 = int(d_kval_nibble(packed & 0x0fu));
        const int w1 = int(d_kval_nibble(packed >> 4));
        const float sc0 = d_e8m0_to_fp32(exp_sc[size_t(b) * D_DIM + 0]) * (0.5f * y[b].d);
        const float sc1 = d_e8m0_to_fp32(exp_sc[size_t(b) * D_DIM + 1]) * (0.5f * y[b].d);
        (void) cur_b; (void) cur_cl; (void) s0; (void) s1;
        atomicAdd(&s_lane_acc[cl][lane * 2 + 0], sc0 * float(w0 * qv));
        atomicAdd(&s_lane_acc[cl][lane * 2 + 1], sc1 * float(w1 * qv));
    }
    __syncthreads();

    for (int row_l = warp_id; row_l < ROW_TILE; row_l += NWARPS) {
        float v = d_warp_reduce_sum(s_lane_acc[lane][row_l]);
        if (lane == 0) {
            dst[ch * D_DIM + tile_row0 + row_l] = v;
        }
    }
}

// K8b: Exact zero-atomic compact-column kernel (uses per-half-block ranges!).
// Host/GPU provides half_off[TOPK][257] so each warp owns disjoint clane and sums EXACT int32 sumi
// in ascending iter=0..7 order -> 100% bitwise identical to ggml!
template <int NWARPS, int ROW_TILE>
static __global__ void k8b_sparse_compact_exact(
        const uint8_t * __restrict__ scales_col,   // [TOPK][N_BLK][D_DIM]
        const uint8_t * __restrict__ compact_cols, // [total_active][D_DIM/2]
        const uint8_t * __restrict__ active_lr,    // [total_active] local_r in 0..31
        const uint16_t * __restrict__ bh_off,      // [TOPK][257] offsets in (clane, iter) order!
        const q8_1_exact * __restrict__ vy,        // [TOPK][N_BLK]
        float * __restrict__ dst) {
    constexpr int BYTES_PER_T = ROW_TILE / 64;
    constexpr int ROWS_PER_T = BYTES_PER_T * 2;
    const int ch = blockIdx.y;
    const int tile_row0 = blockIdx.x * ROW_TILE;
    const int warp_id = threadIdx.y;
    const int lane = threadIdx.x;
    const int d_base = tile_row0 + lane * ROWS_PER_T;

    const uint8_t * exp_sc = scales_col + size_t(ch) * SCALES_BYTES + d_base;
    const uint8_t * exp_cols = compact_cols + (d_base >> 1);
    const uint16_t * exp_off = bh_off + ch * 257;
    const q8_1_exact * y = vy + ch * N_BLK;

    __shared__ float s_lane_acc[32][ROW_TILE];
    const int local_r_base = lane * ROWS_PER_T;

    const int k0 = (int) 0x03020100u;
    const int k1 = (int) 0x0c080604u;
    const int k2 = (int) 0xfdfeff00u;
    const int k3 = (int) 0xf4f8fafcu;

    for (int clane = warp_id; clane < 32; clane += NWARPS) {
        const int b_mod = clane >> 1;
        float acc[ROWS_PER_T];
#pragma unroll
        for (int r = 0; r < ROWS_PER_T; ++r) acc[r] = 0.0f;

#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int g = clane * 8 + iter;
            const int c0 = exp_off[g];
            const int c1 = exp_off[g + 1];
            if (c0 == c1) continue;
            const int b = iter * 16 + b_mod;
            const q8_1_exact & yb = y[b];
            int32_t sumi[ROWS_PER_T];
#pragma unroll
            for (int r = 0; r < ROWS_PER_T; ++r) sumi[r] = 0;

            for (int c = c0; c < c1; ++c) {
                const int qv = int(yb.qs[active_lr[c]]);
                const uint8_t * cp = exp_cols + size_t(c) * COL_BYTES_PER_F;
#pragma unroll
                for (int bi = 0; bi < BYTES_PER_T; ++bi) {
                    const uint32_t p = cp[bi];
                    const uint32_t n0 = p & 0x0fu;
                    const uint32_t n1 = p >> 4;
                    const int w0 = (int8_t) (__byte_perm((n0 & 8u) ? k2 : k0, (n0 & 8u) ? k3 : k1, n0 & 7u) & 0xffu);
                    const int w1 = (int8_t) (__byte_perm((n1 & 8u) ? k2 : k0, (n1 & 8u) ? k3 : k1, n1 & 7u) & 0xffu);
                    sumi[bi * 2 + 0] += w0 * qv;
                    sumi[bi * 2 + 1] += w1 * qv;
                }
            }
            const float yd = 0.5f * yb.d;
            const uint8_t * sp = exp_sc + size_t(b) * D_DIM;
#pragma unroll
            for (int r = 0; r < ROWS_PER_T; ++r) {
                acc[r] += d_e8m0_to_fp32(sp[r]) * yd * float(sumi[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS_PER_T; ++r) {
            s_lane_acc[clane][local_r_base + r] = acc[r];
        }
    }
    __syncthreads();

    for (int row_l = warp_id; row_l < ROW_TILE; row_l += NWARPS) {
        float v = d_warp_reduce_sum(s_lane_acc[lane][row_l]);
        if (lane == 0) {
            dst[ch * D_DIM + tile_row0 + row_l] = v;
        }
    }
}

// K9: Simple streaming bandwidth probe kernel (reads 468 MB of float4 to measure GDDR6 ceiling).
static __global__ void bw_probe(const float4 * __restrict__ src, size_t n, float * __restrict__ out) {
    float4 acc = make_float4(0, 0, 0, 0);
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        float4 v = src[i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0 && acc.x == 123456789.0f) out[0] = acc.x + acc.y + acc.z + acc.w;
}

// K10: GPU-side mapped-host gather kernel: copies only active columns from mapped host to GPU staging!
static __global__ void k10_gpu_gather_active_cols(
        const uint8_t * __restrict__ host_cols,  // [n_exp][F_DIM][384] mapped host
        uint8_t * __restrict__ dev_compact,      // [total_active][384] device staging
        const int32_t * __restrict__ src_exp_id, // [total_active]
        const uint16_t * __restrict__ src_f,     // [total_active]
        int total_active) {
    // 1 warp (32 threads) copies 1 column (384 bytes = 96 uint32_t -> 3 uint32_t per thread!)
    const int col_idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (col_idx >= total_active) return;
    const int lane = threadIdx.x;
    const int eid = src_exp_id[col_idx];
    const int f = src_f[col_idx];
    const uint32_t * src = (const uint32_t *) (host_cols + (size_t(eid) * F_DIM + f) * COL_BYTES_PER_F);
    uint32_t * dst = (uint32_t *) (dev_compact + size_t(col_idx) * COL_BYTES_PER_F);
    dst[lane]      = src[lane];
    dst[lane + 32] = src[lane + 32];
    dst[lane + 64] = src[lane + 64];
}

// Host helpers
static uint8_t get_nibble(const block_mxfp4 & b, int r) {
    return (r < 16) ? (b.qs[r] & 0x0fu) : ((b.qs[r - 16] >> 4) & 0x0fu);
}

static void convert_to_col_layout(const block_mxfp4 * raw, uint8_t * scales_col, uint8_t * cols) {
    for (int d = 0; d < D_DIM; ++d) {
        for (int b = 0; b < N_BLK; ++b) {
            scales_col[size_t(b) * D_DIM + d] = raw[d * N_BLK + b].e;
        }
    }
    for (int f = 0; f < F_DIM; ++f) {
        const int b = f >> 5;
        const int r = f & 31;
        uint8_t * dst_col = cols + size_t(f) * COL_BYTES_PER_F;
        for (int d = 0; d < D_DIM; d += 2) {
            const uint8_t n0 = get_nibble(raw[d * N_BLK + b], r);
            const uint8_t n1 = get_nibble(raw[(d + 1) * N_BLK + b], r);
            dst_col[d >> 1] = uint8_t(n0 | (n1 << 4));
        }
    }
}

static bool verify_bitwise(const float * a, const float * b, int n, int & first_diff) {
    for (int i = 0; i < n; ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            first_diff = i;
            return false;
        }
    }
    return true;
}

static void gather_cols_scalar(const uint8_t * src_cols, const uint16_t * act_f, int n_act, uint8_t * dst) {
    for (int i = 0; i < n_act; ++i) {
        std::memcpy(dst + size_t(i) * COL_BYTES_PER_F, src_cols + size_t(act_f[i]) * COL_BYTES_PER_F, COL_BYTES_PER_F);
    }
}

static void gather_cols_avx2(const uint8_t * src_cols, const uint16_t * act_f, int n_act, uint8_t * dst) {
    for (int i = 0; i < n_act; ++i) {
        const uint8_t * s = src_cols + size_t(act_f[i]) * COL_BYTES_PER_F;
        uint8_t * d = dst + size_t(i) * COL_BYTES_PER_F;
#pragma GCC unroll 12
        for (int off = 0; off < COL_BYTES_PER_F; off += 32) {
            __m256i v = _mm256_loadu_si256((const __m256i *) (s + off));
            _mm256_storeu_si256((__m256i *) (d + off), v);
        }
    }
}

int main(int argc, char ** argv) {
    const char * nss_path = argc > 1 ? argv[1] : "/home/zyxciss/bench/n10c/nemochonk_experts.nss";
    const char * act_path = argc > 2 ? argv[2] : "/home/zyxciss/bench/n27/act/128k.n27a";
    const char * act_path2 = argc > 3 ? argv[3] : "/home/zyxciss/bench/n27/act/code.n27a";

    // Print device info
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs, L2 %.1f MiB, mem %.0f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.l2CacheSize / (1024.0 * 1024.0), prop.totalGlobalMem / (1024.0 * 1024.0));

    // Read 40 real experts (64 MiB > L2 cache) from NNS1!
    const int N_EXP = 40;
    int fd = open(nss_path, O_RDONLY);
    if (fd < 0) {
        std::perror("open nss");
        return 1;
    }
    struct nns1_hdr {
        char magic[4]; uint32_t version, n_moe, n_expert;
        uint64_t proj_bytes, expert_bytes, data_offset, checksum;
        int32_t moe_blocks[28];
    } hdr{};
    if (pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t) sizeof(hdr) || std::memcmp(hdr.magic, "NNS1", 4) != 0) {
        std::fprintf(stderr, "Bad NNS1 header\n");
        return 1;
    }
    std::vector<block_mxfp4> h_raw(size_t(N_EXP) * D_DIM * N_BLK);
    std::vector<uint8_t> h_scales_col(size_t(N_EXP) * SCALES_BYTES);
    std::vector<uint8_t> h_cols(size_t(N_EXP) * COLS_BYTES);
    for (int i = 0; i < N_EXP; ++i) {
        int m = i % 28;
        int e = (i * 37 + 11) % 512;
        uint64_t off = hdr.data_offset + (uint64_t(m) * hdr.n_expert + uint64_t(e)) * hdr.expert_bytes + hdr.proj_bytes;
        ssize_t r = pread(fd, h_raw.data() + size_t(i) * D_DIM * N_BLK, RAW_DOWN_BYTES, off);
        if (r != RAW_DOWN_BYTES) {
            std::fprintf(stderr, "Short pread\n");
            return 1;
        }
        convert_to_col_layout(h_raw.data() + size_t(i) * D_DIM * N_BLK,
                              h_scales_col.data() + size_t(i) * SCALES_BYTES,
                              h_cols.data() + size_t(i) * COLS_BYTES);
    }
    close(fd);
    std::printf("Loaded %d real NNS1 W_down matrices (%.1f MiB raw)\n",
                N_EXP, double(N_EXP) * RAW_DOWN_BYTES / (1024.0 * 1024.0));

    // Load real captured activation masks from .n27a
    auto load_masks = [](const char * path, int max_recs) {
        std::vector<n27a_record> recs;
        FILE * f = std::fopen(path, "rb");
        if (!f) return recs;
        n27a_header ah{};
        if (std::fread(&ah, sizeof(ah), 1, f) != 1 || std::memcmp(ah.magic, "N27A", 4) != 0) {
            std::fclose(f);
            return recs;
        }
        recs.resize(max_recs);
        size_t got = std::fread(recs.data(), sizeof(n27a_record), max_recs, f);
        recs.resize(got);
        std::fclose(f);
        return recs;
    };
    auto masks_128k = load_masks(act_path, 280);
    auto masks_code = load_masks(act_path2, 280);
    std::printf("Loaded %zu 128k masks, %zu code masks\n", masks_128k.size(), masks_code.size());

    // Allocate device buffers
    block_mxfp4 * d_raw = nullptr;
    uint8_t * d_scales_col = nullptr;
    uint8_t * d_cols = nullptr;
    q8_1_exact * d_vy = nullptr;
    uint64_t * d_mask = nullptr;
    int32_t * d_ids = nullptr;
    float * d_ref = nullptr;
    float * d_out = nullptr;
    float * d_weights = nullptr;
    CK(cudaMalloc(&d_raw, size_t(N_EXP) * RAW_DOWN_BYTES));
    CK(cudaMalloc(&d_scales_col, size_t(N_EXP) * SCALES_BYTES));
    CK(cudaMalloc(&d_cols, size_t(N_EXP) * COLS_BYTES));
    CK(cudaMalloc(&d_vy, size_t(TOPK) * N_BLK * sizeof(q8_1_exact)));
    CK(cudaMalloc(&d_mask, size_t(TOPK) * 64 * sizeof(uint64_t)));
    CK(cudaMalloc(&d_ids, TOPK * sizeof(int32_t)));
    CK(cudaMalloc(&d_ref, TOPK * D_DIM * sizeof(float)));
    CK(cudaMalloc(&d_out, TOPK * D_DIM * sizeof(float)));
    CK(cudaMalloc(&d_weights, TOPK * sizeof(float)));
    CK(cudaMemcpy(d_raw, h_raw.data(), size_t(N_EXP) * RAW_DOWN_BYTES, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_scales_col, h_scales_col.data(), size_t(N_EXP) * SCALES_BYTES, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cols, h_cols.data(), size_t(N_EXP) * COLS_BYTES, cudaMemcpyHostToDevice));

    // Also allocate L2 flush buffer (64 MiB)
    void * d_flush = nullptr;
    CK(cudaMalloc(&d_flush, 64 * 1024 * 1024));

    // Bandwidth probe (468 MB = 28 * 10 * 1.67 MB)
    {
        float * d_dummy = nullptr;
        CK(cudaMalloc(&d_dummy, 16));
        const size_t n4 = size_t(N_EXP) * RAW_DOWN_BYTES / 16;
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        bw_probe<<<256, 256>>>((const float4 *) d_raw, n4, d_dummy);
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        for (int it = 0; it < 20; ++it) bw_probe<<<256, 256>>>((const float4 *) d_raw, n4, d_dummy);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
        double gbs = (double(n4) * 16.0 * 20.0 / 1e9) / (ms / 1e3);
        std::printf("GDDR6 read ceiling (%.1f MiB): %.1f GB/s (468 MB equiv = %.3f ms/tok)\n",
                    double(n4) * 16.0 / (1024.0 * 1024.0), gbs, 467.927 / gbs);
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1)); CK(cudaFree(d_dummy));
    }

    // Build synthetic activation vector matching a real mask
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.01f, 4.0f);
    std::vector<q8_1_exact> h_vy(TOPK * N_BLK);
    std::vector<uint64_t> h_mask(TOPK * 64);
    std::vector<int32_t> h_ids(TOPK);
    std::vector<float> h_weights(TOPK, 0.1f);
    std::vector<float> h_ref(TOPK * D_DIM), h_out(TOPK * D_DIM);

    auto setup_from_record = [&](const n27a_record & rec, int exp_base, bool use_q8_mask) {
        int total_act = 0;
        for (int ch = 0; ch < TOPK; ++ch) {
            h_ids[ch] = (exp_base + ch) % N_EXP;
            const uint64_t * src_m = use_q8_mask ? rec.nz_q8[ch] : rec.nz_f32[ch];
            for (int w = 0; w < 64; ++w) {
                h_mask[ch * 64 + w] = src_m[w];
                total_act += __builtin_popcountll(src_m[w]);
            }
            for (int b = 0; b < N_BLK; ++b) {
                float amax = 0.0f;
                float vals[32];
                for (int r = 0; r < 32; ++r) {
                    const int f = b * 32 + r;
                    const bool nz = (src_m[f >> 6] >> (f & 63)) & 1ull;
                    vals[r] = nz ? dist(rng) : 0.0f;
                    if (vals[r] > amax) amax = vals[r];
                }
                const float d = amax / 127.0f;
                h_vy[ch * N_BLK + b].d = d;
                for (int r = 0; r < 32; ++r) {
                    h_vy[ch * N_BLK + b].qs[r] = (amax == 0.0f) ? int8_t(0) : int8_t(std::round(vals[r] / d));
                }
            }
        }
        CK(cudaMemcpy(d_vy, h_vy.data(), h_vy.size() * sizeof(q8_1_exact), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ids, h_ids.data(), TOPK * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_weights, h_weights.data(), TOPK * sizeof(float), cudaMemcpyHostToDevice));
        return total_act;
    };

    auto make_synth_record = [&](double sparsity) {
        n27a_record rec{};
        std::uniform_real_distribution<double> u(0.0, 1.0);
        for (int ch = 0; ch < TOPK; ++ch) {
            for (int f = 0; f < F_DIM; ++f) {
                if (u(rng) >= sparsity) {
                    rec.nz_f32[ch][f >> 6] |= (1ull << (f & 63));
                    rec.nz_q8[ch][f >> 6] |= (1ull << (f & 63));
                }
            }
        }
        return rec;
    };

    // Correctness check on real 128k mask (mid-stream layer)
    int ref_idx = std::min(140, int(masks_128k.size()) - 1);
    int tot_act = setup_from_record(masks_128k[ref_idx], 0, false);
    std::printf("\n=== P0 Correctness check (real 128k record #%d, active=%d/%d = %.2f%% sparse) ===\n",
                ref_idx, tot_act, TOPK * F_DIM, 100.0 * (1.0 - double(tot_act) / (TOPK * F_DIM)));

    k0_dense_canonical_1w<<<dim3(D_DIM / 4, TOPK), dim3(32, 4)>>>(d_raw, d_vy, d_ids, d_ref);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    auto check_kernel = [&](const char * name, auto fn, bool expect_exact) {
        CK(cudaMemset(d_out, 0xA5, h_out.size() * sizeof(float)));
        fn();
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        int diff = -1;
        bool ok = verify_bitwise(h_ref.data(), h_out.data(), int(h_ref.size()), diff);
        float max_abs = 0.0f;
        for (size_t i = 0; i < h_ref.size(); ++i) max_abs = std::max(max_abs, std::fabs(h_ref[i] - h_out[i]));
        std::printf("  %-28s: %s (max_abs=%.3e%s)\n", name, ok ? "BITWISE_OK" : (expect_exact ? "FAIL!" : "FP_DIFF"),
                    max_abs, ok ? "" : (std::string(", first=") + std::to_string(diff)).c_str());
        if (expect_exact && !ok) {
            std::fprintf(stderr, "Exactness failure in %s at %d: ref=%f got=%f\n", name, diff, h_ref[diff], h_out[diff]);
        }
    };

    check_kernel("K0_dense_ggml_exact", [&]{ k0_dense_ggml_exact<<<dim3(D_DIM, TOPK), dim3(32, 4)>>>(d_raw, d_vy, d_ids, d_out); }, false);
    check_kernel("K1_dense_1t1b",       [&]{ k1_dense_1t1b<<<dim3(D_DIM/4, TOPK), dim3(32, 4)>>>(d_raw, d_vy, d_ids, d_out); }, false);
    check_kernel("K3_sparse_native_skip",[&]{ k3_sparse_native_skip<<<dim3(D_DIM/4, TOPK), dim3(32, 4)>>>(d_raw, d_vy, d_ids, d_out); }, true);
    check_kernel("K4_col_exact_4w_64",  [&]{ k4_sparse_col_exact<4, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 4)>>>(d_scales_col, d_cols, d_vy, d_mask, d_ids, d_out); }, true);
    check_kernel("K5_col_cmpct_4w_64",  [&]{ k5_sparse_col_compact<4, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 4)>>>(d_scales_col, d_cols, d_vy, d_mask, d_ids, d_out); }, true);
    check_kernel("K5_col_cmpct_8w_64",  [&]{ k5_sparse_col_compact<8, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_scales_col, d_cols, d_vy, d_mask, d_ids, d_out); }, true);
    check_kernel("K5_col_cmpct_4w_128", [&]{ k5_sparse_col_compact<4, 128><<<dim3(D_DIM/128, TOPK), dim3(32, 4)>>>(d_scales_col, d_cols, d_vy, d_mask, d_ids, d_out); }, true);
    check_kernel("K7_col_fastlut_4w_64",[&]{ k7_sparse_col_exact_fastlut<4, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 4)>>>(d_scales_col, d_cols, d_vy, d_mask, d_ids, nullptr, d_out); }, true);
    check_kernel("K7_col_fastlut_8w_64",[&]{ k7_sparse_col_exact_fastlut<8, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_scales_col, d_cols, d_vy, d_mask, d_ids, nullptr, d_out); }, true);
    check_kernel("K7_col_fastlut_8w_128",[&]{ k7_sparse_col_exact_fastlut<8, 128><<<dim3(D_DIM/128, TOPK), dim3(32, 8)>>>(d_scales_col, d_cols, d_vy, d_mask, d_ids, nullptr, d_out); }, true);
    check_kernel("K11_dp4a_sub_4w_64",  [&]{ k11_sparse_col_dp4a_subwarp<4><<<dim3(D_DIM/64, TOPK), dim3(32, 4)>>>(d_scales_col, d_cols, d_vy, d_mask, d_ids, d_out); }, true);
    check_kernel("K11_dp4a_sub_8w_64",  [&]{ k11_sparse_col_dp4a_subwarp<8><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_scales_col, d_cols, d_vy, d_mask, d_ids, d_out); }, true);
    check_kernel("K12_dp4a_4w_128",     [&]{ k12_sparse_col_dp4a_wide<4, 16><<<dim3(D_DIM/128, TOPK), dim3(32, 4)>>>(d_scales_col, d_cols, d_vy, d_mask, d_ids, d_out); }, true);
    check_kernel("K12_dp4a_8w_128",     [&]{ k12_sparse_col_dp4a_wide<8, 16><<<dim3(D_DIM/128, TOPK), dim3(32, 8)>>>(d_scales_col, d_cols, d_vy, d_mask, d_ids, d_out); }, true);
    check_kernel("K12_dp4a_8w_256",     [&]{ k12_sparse_col_dp4a_wide<8, 32><<<dim3(D_DIM/256, TOPK), dim3(32, 8)>>>(d_scales_col, d_cols, d_vy, d_mask, d_ids, d_out); }, true);
    check_kernel("K6_col_noncanon_256", [&]{ k6_sparse_col_ballot_stream<256><<<dim3(D_DIM/256, TOPK), dim3(32, 4)>>>(d_scales_col, d_cols, d_vy, d_mask, d_ids, d_out); }, false);

    // Performance benchmark: cold L2 (rotate across N_EXP=40 experts = 64 MiB > 3 MiB L2)
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    // Pre-create 4 distinct expert-ID sets to bust L2 between launches
    std::vector<int32_t *> d_id_sets(4);
    for (int s = 0; s < 4; ++s) {
        std::vector<int32_t> tmp(TOPK);
        for (int k = 0; k < TOPK; ++k) tmp[k] = (s * TOPK + k) % N_EXP;
        CK(cudaMalloc(&d_id_sets[s], TOPK * sizeof(int32_t)));
        CK(cudaMemcpy(d_id_sets[s], tmp.data(), TOPK * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    auto bench_k = [&](const char * name, int active_tot, auto fn) {
        // Warmup
        for (int it = 0; it < 8; ++it) fn(d_id_sets[it & 3]);
        CK(cudaDeviceSynchronize());
        const int ITERS = 100;
        CK(cudaEventRecord(e0));
        for (int it = 0; it < ITERS; ++it) fn(d_id_sets[it & 3]);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
        double us_per_layer = (ms * 1000.0) / ITERS;
        double ms_per_tok = us_per_layer * 28.0 / 1000.0;
        double eff_dense_gbs = (double(TOPK) * RAW_DOWN_BYTES / 1e9) / (us_per_layer / 1e6);
        double min_sparse_b = double(active_tot) * COL_BYTES_PER_F + double(TOPK) * SCALES_BYTES;
        double eff_sparse_gbs = (min_sparse_b / 1e9) / (us_per_layer / 1e6);
        std::printf("  %-24s: %6.2f us/lyr  %5.3f ms/tok(28L)  dense_eq=%5.1f GB/s  sp_bw=%5.1f GB/s\n",
                    name, us_per_layer, ms_per_tok, eff_dense_gbs, eff_sparse_gbs);
    };

    auto run_suite = [&](const char * label, const n27a_record & rec, bool use_q8) {
        int act = setup_from_record(rec, 0, use_q8);
        std::printf("\n=== P0 Cold-L2 Kernel Suite: %s (active=%d/%d = %.2f%% sparse) ===\n",
                    label, act, TOPK * F_DIM, 100.0 * (1.0 - double(act) / (TOPK * F_DIM)));
        bench_k("K0_dense_ggml_exact", act, [&](int32_t * ids){ k0_dense_ggml_exact<<<dim3(D_DIM, TOPK), dim3(32, 4)>>>(d_raw, d_vy, ids, d_out); });
        bench_k("K0_dense_canon_1w",   act, [&](int32_t * ids){ k0_dense_canonical_1w<<<dim3(D_DIM/4, TOPK), dim3(32, 4)>>>(d_raw, d_vy, ids, d_out); });
        bench_k("K1_dense_1t1b",       act, [&](int32_t * ids){ k1_dense_1t1b<<<dim3(D_DIM/4, TOPK), dim3(32, 4)>>>(d_raw, d_vy, ids, d_out); });
        bench_k("K3_sparse_native_skip",act,[&](int32_t * ids){ k3_sparse_native_skip<<<dim3(D_DIM/4, TOPK), dim3(32, 4)>>>(d_raw, d_vy, ids, d_out); });
        bench_k("K4_col_exact_4w_64",  act, [&](int32_t * ids){ k4_sparse_col_exact<4, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 4)>>>(d_scales_col, d_cols, d_vy, d_mask, ids, d_out); });
        bench_k("K5_col_cmpct_4w_64",  act, [&](int32_t * ids){ k5_sparse_col_compact<4, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 4)>>>(d_scales_col, d_cols, d_vy, d_mask, ids, d_out); });
        bench_k("K5_col_cmpct_8w_64",  act, [&](int32_t * ids){ k5_sparse_col_compact<8, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_scales_col, d_cols, d_vy, d_mask, ids, d_out); });
        bench_k("K5_col_cmpct_4w_128", act, [&](int32_t * ids){ k5_sparse_col_compact<4, 128><<<dim3(D_DIM/128, TOPK), dim3(32, 4)>>>(d_scales_col, d_cols, d_vy, d_mask, ids, d_out); });
        bench_k("K7_col_fastlut_4w_64",act, [&](int32_t * ids){ k7_sparse_col_exact_fastlut<4, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 4)>>>(d_scales_col, d_cols, d_vy, d_mask, ids, nullptr, d_out); });
        bench_k("K7_col_fastlut_8w_64",act, [&](int32_t * ids){ k7_sparse_col_exact_fastlut<8, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_scales_col, d_cols, d_vy, d_mask, ids, nullptr, d_out); });
        bench_k("K7_col_fastlut_8w_128",act,[&](int32_t * ids){ k7_sparse_col_exact_fastlut<8, 128><<<dim3(D_DIM/128, TOPK), dim3(32, 8)>>>(d_scales_col, d_cols, d_vy, d_mask, ids, nullptr, d_out); });
        bench_k("K7_col_fused_8w_64",  act, [&](int32_t * ids){ k7_sparse_col_exact_fastlut<8, 64, true><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_scales_col, d_cols, d_vy, d_mask, ids, d_weights, d_out); });
        bench_k("K11_dp4a_sub_4w_64",  act, [&](int32_t * ids){ k11_sparse_col_dp4a_subwarp<4><<<dim3(D_DIM/64, TOPK), dim3(32, 4)>>>(d_scales_col, d_cols, d_vy, d_mask, ids, d_out); });
        bench_k("K11_dp4a_sub_8w_64",  act, [&](int32_t * ids){ k11_sparse_col_dp4a_subwarp<8><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_scales_col, d_cols, d_vy, d_mask, ids, d_out); });
        bench_k("K12_dp4a_4w_128",     act, [&](int32_t * ids){ k12_sparse_col_dp4a_wide<4, 16><<<dim3(D_DIM/128, TOPK), dim3(32, 4)>>>(d_scales_col, d_cols, d_vy, d_mask, ids, d_out); });
        bench_k("K12_dp4a_8w_128",     act, [&](int32_t * ids){ k12_sparse_col_dp4a_wide<8, 16><<<dim3(D_DIM/128, TOPK), dim3(32, 8)>>>(d_scales_col, d_cols, d_vy, d_mask, ids, d_out); });
        bench_k("K12_dp4a_8w_256",     act, [&](int32_t * ids){ k12_sparse_col_dp4a_wide<8, 32><<<dim3(D_DIM/256, TOPK), dim3(32, 8)>>>(d_scales_col, d_cols, d_vy, d_mask, ids, d_out); });
        bench_k("K6_col_noncanon_256", act, [&](int32_t * ids){ k6_sparse_col_ballot_stream<256><<<dim3(D_DIM/256, TOPK), dim3(32, 4)>>>(d_scales_col, d_cols, d_vy, d_mask, ids, d_out); });
    };

    if (!masks_code.empty()) run_suite("real_code_f32_mid", masks_code[std::min(140, int(masks_code.size())-1)], false);
    if (!masks_128k.empty()) run_suite("real_128k_f32_mid", masks_128k[std::min(140, int(masks_128k.size())-1)], false);
    if (!masks_128k.empty()) run_suite("real_128k_q8_mid",  masks_128k[std::min(140, int(masks_128k.size())-1)], true);
    if (!masks_128k.empty()) run_suite("real_128k_f32_blk4",masks_128k[1], false);
    if (!masks_128k.empty()) run_suite("real_128k_f32_blk34",masks_128k[25], false);
    run_suite("synth_0pct_dense", make_synth_record(0.0), false);
    run_suite("synth_50pct", make_synth_record(0.50), false);
    run_suite("synth_70pct", make_synth_record(0.70), false);
    run_suite("synth_82pct", make_synth_record(0.82), false);
    run_suite("synth_90pct", make_synth_record(0.90), false);

    // =========================================================================
    // P1: RAM-resident selective expert delivery benchmark (PCIe + mapped host)
    // =========================================================================
    std::printf("\n=== P1 RAM-resident Selective Delivery Benchmark (10 experts, real 128k mask) ===\n");
    // Allocate mapped pinned host buffers for 40 experts!
    block_mxfp4 * h_pin_raw = nullptr, * d_map_raw = nullptr;
    uint8_t * h_pin_sc = nullptr, * d_map_sc = nullptr;
    uint8_t * h_pin_cols = nullptr, * d_map_cols = nullptr;
    CK(cudaHostAlloc(&h_pin_raw, size_t(N_EXP) * RAW_DOWN_BYTES, cudaHostAllocMapped));
    CK(cudaHostAlloc(&h_pin_sc, size_t(N_EXP) * SCALES_BYTES, cudaHostAllocMapped));
    CK(cudaHostAlloc(&h_pin_cols, size_t(N_EXP) * COLS_BYTES, cudaHostAllocMapped));
    std::memcpy(h_pin_raw, h_raw.data(), size_t(N_EXP) * RAW_DOWN_BYTES);
    std::memcpy(h_pin_sc, h_scales_col.data(), size_t(N_EXP) * SCALES_BYTES);
    std::memcpy(h_pin_cols, h_cols.data(), size_t(N_EXP) * COLS_BYTES);
    CK(cudaHostGetDevicePointer(&d_map_raw, h_pin_raw, 0));
    CK(cudaHostGetDevicePointer(&d_map_sc, h_pin_sc, 0));
    CK(cudaHostGetDevicePointer(&d_map_cols, h_pin_cols, 0));

    // Pinned staging buffers for gathered compact cols + metadata
    uint8_t * h_stage_cols = nullptr, * h_stage_sc = nullptr;
    uint8_t * h_stage_lr = nullptr;
    uint16_t * h_stage_bh_off = nullptr;
    uint16_t * h_stage_f = nullptr;
    int32_t * h_stage_eid = nullptr;
    uint64_t * h_mask_rb = nullptr;
    CK(cudaHostAlloc(&h_stage_cols, size_t(TOPK) * COLS_BYTES, cudaHostAllocDefault));
    CK(cudaHostAlloc(&h_stage_sc, size_t(TOPK) * SCALES_BYTES, cudaHostAllocDefault));
    CK(cudaHostAlloc(&h_stage_lr, TOPK * F_DIM, cudaHostAllocDefault));
    CK(cudaHostAlloc(&h_stage_bh_off, TOPK * 257 * sizeof(uint16_t), cudaHostAllocDefault));
    CK(cudaHostAlloc(&h_stage_f, TOPK * F_DIM * sizeof(uint16_t), cudaHostAllocDefault));
    CK(cudaHostAlloc(&h_stage_eid, TOPK * sizeof(int32_t), cudaHostAllocDefault));
    CK(cudaHostAlloc(&h_mask_rb, TOPK * 64 * sizeof(uint64_t), cudaHostAllocDefault));

    uint8_t * d_stage_cols = nullptr, * d_stage_sc = nullptr, * d_stage_lr = nullptr;
    uint16_t * d_stage_bh_off = nullptr, * d_stage_f = nullptr;
    int32_t * d_stage_eid = nullptr;
    block_mxfp4 * d_stage_raw = nullptr;
    CK(cudaMalloc(&d_stage_cols, size_t(TOPK) * COLS_BYTES));
    CK(cudaMalloc(&d_stage_sc, size_t(TOPK) * SCALES_BYTES));
    CK(cudaMalloc(&d_stage_lr, TOPK * F_DIM));
    CK(cudaMalloc(&d_stage_bh_off, TOPK * 257 * sizeof(uint16_t)));
    CK(cudaMalloc(&d_stage_f, TOPK * F_DIM * sizeof(uint16_t)));
    CK(cudaMalloc(&d_stage_eid, TOPK * sizeof(int32_t)));
    CK(cudaMalloc(&d_stage_raw, size_t(TOPK) * RAW_DOWN_BYTES));

    // Also test PCIe H2D raw bandwidth across transfer sizes
    {
        std::vector<size_t> sizes = {4096, 16384, 65536, 262144, 393216, RAW_DOWN_BYTES, 2 * RAW_DOWN_BYTES};
        std::printf("  PCIe H2D bandwidth (pinned->device):\n");
        for (size_t sz : sizes) {
            int reps = sz >= 1024*1024 ? 50 : 200;
            CK(cudaMemcpyAsync(d_stage_cols, h_pin_cols, sz, cudaMemcpyHostToDevice, 0));
            CK(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) CK(cudaMemcpyAsync(d_stage_cols, h_pin_cols, sz, cudaMemcpyHostToDevice, 0));
            CK(cudaDeviceSynchronize());
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
            std::printf("    size=%7zu B: %6.2f us  (%5.2f GB/s)\n", sz, us, (sz / 1e9) / (us / 1e6));
        }
    }

    // Use real 128k record #140
    const n27a_record & rec = masks_128k[std::min(140, int(masks_128k.size()) - 1)];
    int p1_act = setup_from_record(rec, 0, false);
    std::vector<int32_t> linear_ids(TOPK);
    for (int k = 0; k < TOPK; ++k) linear_ids[k] = k;
    CK(cudaMemcpy(d_ids, linear_ids.data(), TOPK * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Precompute sorted active columns for exact compact kernel K8b
    auto build_compact_plan = [&](const uint64_t * masks, bool use_avx2) {
        int pos = 0;
        for (int ch = 0; ch < TOPK; ++ch) {
            const int eid = h_ids[ch];
            const uint8_t * sc_src = h_pin_sc + size_t(eid) * SCALES_BYTES;
            std::memcpy(h_stage_sc + size_t(ch) * SCALES_BYTES, sc_src, SCALES_BYTES);
            const uint64_t * m = masks + ch * 64;
            uint16_t * off = h_stage_bh_off + ch * 257;
            const uint8_t * c_src = h_pin_cols + size_t(eid) * COLS_BYTES;
            int ch_pos = 0;
            for (int cl = 0; cl < 32; ++cl) {
                const int b_mod = cl >> 1;
                const int h = cl & 1;
                const int r0 = h ? 8 : 0;
                for (int iter = 0; iter < 8; ++iter) {
                    off[cl * 8 + iter] = uint16_t(pos);
                    const int b = iter * 16 + b_mod;
                    const uint32_t w32 = uint32_t((m[b >> 1] >> ((b & 1) * 32)) & 0xffffffffull);
                    uint32_t m16 = ((w32 >> r0) & 0xffu) | (((w32 >> (r0 + 16)) & 0xffu) << 8);
                    while (m16) {
                        const int bit = __builtin_ctz(m16);
                        m16 &= m16 - 1;
                        const int lr = (bit < 8) ? (r0 + bit) : (r0 + 16 + (bit - 8));
                        const uint16_t f = uint16_t((b << 5) + lr);
                        h_stage_lr[pos] = uint8_t(lr);
                        h_stage_f[pos] = f;
                        h_stage_eid[pos] = eid;
                        ++pos; ++ch_pos;
                    }
                }
            }
            off[256] = uint16_t(pos);
            (void) ch_pos;
        }
        // Gather columns from host RAM -> pinned staging
        int base = 0;
        for (int ch = 0; ch < TOPK; ++ch) {
            const int eid = h_ids[ch];
            const int c0 = h_stage_bh_off[ch * 257];
            const int c1 = h_stage_bh_off[ch * 257 + 256];
            if (use_avx2) {
                gather_cols_avx2(h_pin_cols + size_t(eid) * COLS_BYTES, h_stage_f + c0, c1 - c0, h_stage_cols + size_t(base) * COL_BYTES_PER_F);
            } else {
                gather_cols_scalar(h_pin_cols + size_t(eid) * COLS_BYTES, h_stage_f + c0, c1 - c0, h_stage_cols + size_t(base) * COL_BYTES_PER_F);
            }
            base += (c1 - c0);
        }
        return pos;
    };

    // Verify K8b bitwise parity first
    int n_packed = build_compact_plan(h_mask.data(), true);
    CK(cudaMemcpy(d_stage_sc, h_stage_sc, size_t(TOPK) * SCALES_BYTES, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_stage_cols, h_stage_cols, size_t(n_packed) * COL_BYTES_PER_F, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_stage_lr, h_stage_lr, n_packed, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_stage_bh_off, h_stage_bh_off, TOPK * 257 * sizeof(uint16_t), cudaMemcpyHostToDevice));
    k0_dense_canonical_1w<<<dim3(D_DIM / 4, TOPK), dim3(32, 4)>>>(d_raw, d_vy, d_ids, d_ref);
    CK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check_kernel("K8b_compact_exact_4w_64", [&]{
        k8b_sparse_compact_exact<4, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 4)>>>(d_stage_sc, d_stage_cols, d_stage_lr, d_stage_bh_off, d_vy, d_out);
    }, true);
    check_kernel("K8b_compact_exact_8w_64", [&]{
        k8b_sparse_compact_exact<8, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_stage_sc, d_stage_cols, d_stage_lr, d_stage_bh_off, d_vy, d_out);
    }, true);
    check_kernel("K7_mapped_host_exact", [&]{
        k7_sparse_col_exact_fastlut<8, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_map_sc, d_map_cols, d_vy, d_mask, d_ids, nullptr, d_out);
    }, true);

    std::printf("\n  Full critical path for 10 RAM-resident W_down experts (active=%d/%d = %.2f%% sparse, %.2f MiB compact vs %.2f MiB dense):\n",
                p1_act, TOPK * F_DIM, 100.0 * (1.0 - double(p1_act) / (TOPK * F_DIM)),
                double(n_packed * COL_BYTES_PER_F + TOPK * SCALES_BYTES) / (1024.0 * 1024.0),
                double(TOPK) * RAW_DOWN_BYTES / (1024.0 * 1024.0));

    auto bench_p1 = [&](const char * name, double bytes_tx, auto fn) {
        for (int r = 0; r < 5; ++r) fn(r);
        CK(cudaDeviceSynchronize());
        const int REPS = 40;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < REPS; ++r) fn(r);
        CK(cudaDeviceSynchronize());
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / REPS;
        std::printf("  %-34s: %7.1f us/10exp  (%6.1f us/exp)  tx=%.2f MiB  eff=%5.2f GB/s\n",
                    name, us, us / TOPK, bytes_tx / (1024.0 * 1024.0), (bytes_tx / 1e9) / (us / 1e6));
    };

    // Rotate host source expert IDs to avoid CPU L3 cache hiding real RAM gather cost
    std::vector<int32_t *> d_p1_ids(4);
    std::vector<std::vector<int32_t>> h_p1_ids(4, std::vector<int32_t>(TOPK));
    for (int s = 0; s < 4; ++s) {
        for (int k = 0; k < TOPK; ++k) h_p1_ids[s][k] = (s * TOPK + k) % N_EXP;
        CK(cudaMalloc(&d_p1_ids[s], TOPK * sizeof(int32_t)));
        CK(cudaMemcpy(d_p1_ids[s], h_p1_ids[s].data(), TOPK * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    // 1. Baseline: Contiguous full W_pair H2D (W_up + W_down)
    bench_p1("full_pair_H2D_only (2x1.59M)", 2.0 * TOPK * RAW_DOWN_BYTES, [&](int r) {
        int s = r & 3;
        for (int k = 0; k < TOPK; ++k) {
            CK(cudaMemcpyAsync(d_stage_raw + size_t(k) * D_DIM * N_BLK, h_pin_raw + size_t(h_p1_ids[s][k]) * D_DIM * N_BLK, RAW_DOWN_BYTES, cudaMemcpyHostToDevice, 0));
            CK(cudaMemcpyAsync(d_stage_cols + size_t(k) * COLS_BYTES, h_pin_cols + size_t(h_p1_ids[s][k]) * COLS_BYTES, COLS_BYTES, cudaMemcpyHostToDevice, 0));
        }
    });

    // 1b. Baseline: Contiguous full W_pair H2D + D2H eviction (unshadowed!)
    bench_p1("full_pair_D2H+H2D (unshadowed)", 4.0 * TOPK * RAW_DOWN_BYTES, [&](int r) {
        int s = r & 3;
        for (int k = 0; k < TOPK; ++k) {
            CK(cudaMemcpyAsync(h_stage_cols + size_t(k) * COLS_BYTES, d_stage_cols + size_t(k) * COLS_BYTES, COLS_BYTES, cudaMemcpyDeviceToHost, 0));
            CK(cudaMemcpyAsync(h_stage_sc, d_stage_raw + size_t(k) * D_DIM * N_BLK, SCALES_BYTES, cudaMemcpyDeviceToHost, 0));
            CK(cudaMemcpyAsync(d_stage_raw + size_t(k) * D_DIM * N_BLK, h_pin_raw + size_t(h_p1_ids[s][k]) * D_DIM * N_BLK, RAW_DOWN_BYTES, cudaMemcpyHostToDevice, 0));
            CK(cudaMemcpyAsync(d_stage_cols + size_t(k) * COLS_BYTES, h_pin_cols + size_t(h_p1_ids[s][k]) * COLS_BYTES, COLS_BYTES, cudaMemcpyHostToDevice, 0));
        }
    });

    // 2. Baseline: Contiguous full W_down H2D + dense kernel
    bench_p1("full_down_H2D + K0_dense", double(TOPK) * RAW_DOWN_BYTES, [&](int r) {
        int s = r & 3;
        for (int k = 0; k < TOPK; ++k) {
            CK(cudaMemcpyAsync(d_stage_raw + size_t(k) * D_DIM * N_BLK, h_pin_raw + size_t(h_p1_ids[s][k]) * D_DIM * N_BLK, RAW_DOWN_BYTES, cudaMemcpyHostToDevice, 0));
        }
        k0_dense_ggml_exact<<<dim3(D_DIM, TOPK), dim3(32, 4)>>>(d_stage_raw, d_vy, d_ids, d_out);
    });

    // 3. Full W_down H2D + K7 sparse (tests pure H2D vs compute trade)
    bench_p1("full_down_H2D + K7_sparse", double(TOPK) * RAW_DOWN_BYTES, [&](int r) {
        int s = r & 3;
        for (int k = 0; k < TOPK; ++k) {
            CK(cudaMemcpyAsync(d_stage_sc + size_t(k) * SCALES_BYTES, h_pin_sc + size_t(h_p1_ids[s][k]) * SCALES_BYTES, SCALES_BYTES, cudaMemcpyHostToDevice, 0));
            CK(cudaMemcpyAsync(d_stage_cols + size_t(k) * COLS_BYTES, h_pin_cols + size_t(h_p1_ids[s][k]) * COLS_BYTES, COLS_BYTES, cudaMemcpyHostToDevice, 0));
        }
        k7_sparse_col_exact_fastlut<8, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_stage_sc, d_stage_cols, d_vy, d_mask, d_ids, nullptr, d_out);
    });

    // 4. CPU scalar gather + H2D + K8b exact (includes D2H mask readback + sync!)
    double compact_bytes = double(n_packed) * COL_BYTES_PER_F + double(TOPK) * SCALES_BYTES;
    bench_p1("cpu_scalar_gather + H2D + K8b", compact_bytes, [&](int r) {
        int s = r & 3;
        CK(cudaMemcpyAsync(h_mask_rb, d_mask, TOPK * 64 * sizeof(uint64_t), cudaMemcpyDeviceToHost, 0));
        CK(cudaStreamSynchronize(0));
        h_ids = h_p1_ids[s];
        int na = build_compact_plan(h_mask_rb, false);
        CK(cudaMemcpyAsync(d_stage_sc, h_stage_sc, size_t(TOPK) * SCALES_BYTES, cudaMemcpyHostToDevice, 0));
        CK(cudaMemcpyAsync(d_stage_cols, h_stage_cols, size_t(na) * COL_BYTES_PER_F, cudaMemcpyHostToDevice, 0));
        CK(cudaMemcpyAsync(d_stage_lr, h_stage_lr, na, cudaMemcpyHostToDevice, 0));
        CK(cudaMemcpyAsync(d_stage_bh_off, h_stage_bh_off, TOPK * 257 * sizeof(uint16_t), cudaMemcpyHostToDevice, 0));
        k8b_sparse_compact_exact<8, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_stage_sc, d_stage_cols, d_stage_lr, d_stage_bh_off, d_vy, d_out);
    });

    // 5. CPU AVX2 gather + H2D + K8b exact (includes D2H mask readback + sync!)
    bench_p1("cpu_avx2_gather + H2D + K8b", compact_bytes, [&](int r) {
        int s = r & 3;
        CK(cudaMemcpyAsync(h_mask_rb, d_mask, TOPK * 64 * sizeof(uint64_t), cudaMemcpyDeviceToHost, 0));
        CK(cudaStreamSynchronize(0));
        h_ids = h_p1_ids[s];
        int na = build_compact_plan(h_mask_rb, true);
        CK(cudaMemcpyAsync(d_stage_sc, h_stage_sc, size_t(TOPK) * SCALES_BYTES, cudaMemcpyHostToDevice, 0));
        CK(cudaMemcpyAsync(d_stage_cols, h_stage_cols, size_t(na) * COL_BYTES_PER_F, cudaMemcpyHostToDevice, 0));
        CK(cudaMemcpyAsync(d_stage_lr, h_stage_lr, na, cudaMemcpyHostToDevice, 0));
        CK(cudaMemcpyAsync(d_stage_bh_off, h_stage_bh_off, TOPK * 257 * sizeof(uint16_t), cudaMemcpyHostToDevice, 0));
        k8b_sparse_compact_exact<8, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_stage_sc, d_stage_cols, d_stage_lr, d_stage_bh_off, d_vy, d_out);
    });

    // 6. GPU mapped-host direct consumption (dense K0)
    bench_p1("gpu_mapped_host dense K0", double(TOPK) * RAW_DOWN_BYTES, [&](int r) {
        k0_dense_ggml_exact<<<dim3(D_DIM, TOPK), dim3(32, 4)>>>(d_map_raw, d_vy, d_p1_ids[r & 3], d_out);
    });

    // 7. GPU mapped-host direct consumption (sparse exact K7 + K11 dp4a!) - NO CPU, NO readback, NO staging!
    bench_p1("gpu_mapped_host sparse K7_8w_64", compact_bytes, [&](int r) {
        k7_sparse_col_exact_fastlut<8, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_map_sc, d_map_cols, d_vy, d_mask, d_p1_ids[r & 3], nullptr, d_out);
    });
    bench_p1("gpu_mapped_host sparse K11_4w_64", compact_bytes, [&](int r) {
        k11_sparse_col_dp4a_subwarp<4><<<dim3(D_DIM/64, TOPK), dim3(32, 4)>>>(d_map_sc, d_map_cols, d_vy, d_mask, d_p1_ids[r & 3], d_out);
    });
    bench_p1("gpu_mapped_host sparse K11_8w_64", compact_bytes, [&](int r) {
        k11_sparse_col_dp4a_subwarp<8><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_map_sc, d_map_cols, d_vy, d_mask, d_p1_ids[r & 3], d_out);
    });
    bench_p1("gpu_mapped_host sparse K12_8w_128", compact_bytes, [&](int r) {
        k12_sparse_col_dp4a_wide<8, 16><<<dim3(D_DIM/128, TOPK), dim3(32, 8)>>>(d_map_sc, d_map_cols, d_vy, d_mask, d_p1_ids[r & 3], d_out);
    });
    bench_p1("gpu_mapped_host sparse K12_8w_256", compact_bytes, [&](int r) {
        k12_sparse_col_dp4a_wide<8, 32><<<dim3(D_DIM/256, TOPK), dim3(32, 8)>>>(d_map_sc, d_map_cols, d_vy, d_mask, d_p1_ids[r & 3], d_out);
    });
    bench_p1("gpu_avx2_gather + H2D + K13_dp4a", compact_bytes, [&](int r) {
        int s = r & 3;
        CK(cudaMemcpyAsync(h_mask_rb, d_mask, TOPK * 64 * sizeof(uint64_t), cudaMemcpyDeviceToHost, 0));
        CK(cudaStreamSynchronize(0));
        h_ids = h_p1_ids[s];
        int na = build_compact_plan(h_mask_rb, true);
        CK(cudaMemcpyAsync(d_stage_sc, h_stage_sc, size_t(TOPK) * SCALES_BYTES, cudaMemcpyHostToDevice, 0));
        CK(cudaMemcpyAsync(d_stage_cols, h_stage_cols, size_t(na) * COL_BYTES_PER_F, cudaMemcpyHostToDevice, 0));
        CK(cudaMemcpyAsync(d_stage_lr, h_stage_lr, na, cudaMemcpyHostToDevice, 0));
        CK(cudaMemcpyAsync(d_stage_bh_off, h_stage_bh_off, TOPK * 257 * sizeof(uint16_t), cudaMemcpyHostToDevice, 0));
        k13_sparse_compact_dp4a<8, 8><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_stage_sc, d_stage_cols, d_stage_lr, d_stage_bh_off, d_vy, d_out);
    });

    bench_p1("gpu_mapped_host sparse K7_8w_128", compact_bytes, [&](int r) {
        k7_sparse_col_exact_fastlut<8, 128><<<dim3(D_DIM/128, TOPK), dim3(32, 8)>>>(d_map_sc, d_map_cols, d_vy, d_mask, d_p1_ids[r & 3], nullptr, d_out);
    });

    bench_p1("gpu_mapped_host sparse K6_256", compact_bytes, [&](int r) {
        k6_sparse_col_ballot_stream<256><<<dim3(D_DIM/256, TOPK), dim3(32, 4)>>>(d_map_sc, d_map_cols, d_vy, d_mask, d_p1_ids[r & 3], d_out);
    });

    // 8. GPU mapped-host gather active cols -> VRAM + K8b exact (includes D2H mask + descriptor H2D!)
    bench_p1("gpu_map_gather + K8b (w/ mask RB)", compact_bytes, [&](int r) {
        int s = r & 3;
        CK(cudaMemcpyAsync(h_mask_rb, d_mask, TOPK * 64 * sizeof(uint64_t), cudaMemcpyDeviceToHost, 0));
        CK(cudaStreamSynchronize(0));
        h_ids = h_p1_ids[s];
        int pos = 0;
        for (int ch = 0; ch < TOPK; ++ch) {
            const int eid = h_ids[ch];
            const uint64_t * m = h_mask_rb + ch * 64;
            uint16_t * off = h_stage_bh_off + ch * 257;
            for (int cl = 0; cl < 32; ++cl) {
                const int b_mod = cl >> 1, h = cl & 1, r0 = h ? 8 : 0;
                for (int iter = 0; iter < 8; ++iter) {
                    off[cl * 8 + iter] = uint16_t(pos);
                    const int b = iter * 16 + b_mod;
                    const uint32_t w32 = uint32_t((m[b >> 1] >> ((b & 1) * 32)) & 0xffffffffull);
                    uint32_t m16 = ((w32 >> r0) & 0xffu) | (((w32 >> (r0 + 16)) & 0xffu) << 8);
                    while (m16) {
                        const int bit = __builtin_ctz(m16); m16 &= m16 - 1;
                        const int lr = (bit < 8) ? (r0 + bit) : (r0 + 16 + (bit - 8));
                        h_stage_lr[pos] = uint8_t(lr);
                        h_stage_f[pos] = uint16_t((b << 5) + lr);
                        h_stage_eid[pos] = eid;
                        ++pos;
                    }
                }
            }
            off[256] = uint16_t(pos);
        }
        CK(cudaMemcpyAsync(d_stage_lr, h_stage_lr, pos, cudaMemcpyHostToDevice, 0));
        CK(cudaMemcpyAsync(d_stage_f, h_stage_f, pos * sizeof(uint16_t), cudaMemcpyHostToDevice, 0));
        CK(cudaMemcpyAsync(d_stage_eid, h_stage_eid, pos * sizeof(int32_t), cudaMemcpyHostToDevice, 0));
        CK(cudaMemcpyAsync(d_stage_bh_off, h_stage_bh_off, TOPK * 257 * sizeof(uint16_t), cudaMemcpyHostToDevice, 0));
        k10_gpu_gather_active_cols<<<(pos + 7) / 8, dim3(32, 8)>>>(d_map_cols, d_stage_cols, d_stage_eid, d_stage_f, pos);
        k8b_sparse_compact_exact<8, 64><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_map_sc, d_stage_cols, d_stage_lr, d_stage_bh_off, d_vy, d_out);
    });

    // 9. GPU mapped-host native skip (zero layout change!)
    bench_p1("gpu_mapped_host native K3_skip", double(TOPK) * RAW_DOWN_BYTES, [&](int r) {
        k3_sparse_native_skip<<<dim3(D_DIM/4, TOPK), dim3(32, 4)>>>(d_map_raw, d_vy, d_p1_ids[r & 3], d_out);
    });

    return 0;
}
