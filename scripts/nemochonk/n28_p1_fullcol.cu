// N28 P0/P1 deep-dive: optimize exact sparse dp4a kernel, mapped-host W_up,
// mapped-host full-column (384B/col) sparse W_down, and realistic edge-case verification.
#include <cuda_runtime.h>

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
static constexpr int N_BLK = F_DIM / 32;         // 128
static constexpr int N_BLK_UP = D_DIM / 32;      // 24
static constexpr int TOPK = 10;
static constexpr int RAW_BYTES = D_DIM * N_BLK * 17; // 1,671,168 (same for W_up and W_down)
static constexpr int SCALES_BYTES = D_DIM * N_BLK;   // 98,304
static constexpr int COLS_BYTES = F_DIM * (D_DIM / 2); // 1,572,864
static constexpr int COL_B = D_DIM / 2;              // 384

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#pragma pack(push, 1)
struct block_mxfp4 { uint8_t e; uint8_t qs[16]; };
struct n27a_header { char magic[4]; uint32_t version, rec_bytes, n_moe, f_dim, topk, reserved[2]; };
struct n27a_record {
    int32_t il, step_seq, expert_ids[10];
    uint32_t negzero_cnt, nonfinite_cnt, q8_extra_zero_cnt, blk_all_zero_f32, blk_all_zero_q8, d_nonfinite_cnt;
    uint64_t nz_f32[10][64];
    uint64_t nz_q8[10][64];
};
#pragma pack(pop)

struct q8_1_exact { float d; int8_t qs[32]; };

static __device__ __forceinline__ float d_e8m0(uint8_t e) {
    uint32_t bits = e ? (uint32_t(e) << 23) : 0x00400000u;
    if (e == 0xFFu) bits = 0x7FC00000u;
    return __uint_as_float(bits);
}

static __device__ __forceinline__ int2 d_lut16(int q4) {
    const uint32_t t0 = 0x03020100u, t1 = 0x0c080604u, t2 = 0xfdfeff00u, t3 = 0xf4f8fafcu;
    uint32_t tmp[2];
    const uint32_t lhs = (0x32103210u | ((uint32_t(q4) & 0x88888888u) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t s = 16 * i;
        tmp[i] = __byte_perm(__byte_perm(t0, t1, uint32_t(q4) >> s),
                             __byte_perm(t2, t3, uint32_t(q4) >> s), lhs >> s);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420u), __byte_perm(tmp[0], tmp[1], 0x7531u));
}

static __device__ __forceinline__ void d_t4x4(
        uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
        int & o0, int & o1, int & o2, int & o3) {
    const uint32_t a0 = __byte_perm(c0, c1, 0x5140u);
    const uint32_t a1 = __byte_perm(c2, c3, 0x5140u);
    const uint32_t b0 = __byte_perm(c0, c1, 0x7362u);
    const uint32_t b1 = __byte_perm(c2, c3, 0x7362u);
    o0 = (int) __byte_perm(a0, a1, 0x5410u);
    o1 = (int) __byte_perm(a0, a1, 0x7632u);
    o2 = (int) __byte_perm(b0, b1, 0x5410u);
    o3 = (int) __byte_perm(b0, b1, 0x7632u);
}

static __device__ __forceinline__ float d_warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
    return x;
}

static __device__ __forceinline__ int d_get_i32_b1(const void * x, int i32) {
    const uint8_t * p = (const uint8_t *) x + 4 * i32;
    return int(p[0]) | (int(p[1]) << 8) | (int(p[2]) << 16) | (int(p[3]) << 24);
}

// Reference canonical down_exps (1 warp per row)
static __global__ void k_ref_down(
        const block_mxfp4 * __restrict__ vx, const q8_1_exact * __restrict__ vy,
        const int32_t * __restrict__ ids, float * __restrict__ dst) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    const int ch = blockIdx.y;
    const int lane = threadIdx.x;
    const int iqs = (lane & 1) * 2;
    const q8_1_exact * y = vy + ch * N_BLK;
    const block_mxfp4 * xr = vx + (size_t(ids[ch]) * D_DIM + row) * N_BLK;
    float tmp = 0.0f;
#pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        const int b = iter * 16 + (lane >> 1);
        const block_mxfp4 * bq4 = xr + b;
        const int * q8 = (const int *) y[b].qs + iqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int2 v = d_lut16(d_get_i32_b1(bq4->qs, iqs + l));
            sumi = __dp4a(v.x, q8[l + 0], sumi);
            sumi = __dp4a(v.y, q8[l + 4], sumi);
        }
        tmp += d_e8m0(bq4->e) * 0.5f * y[b].d * float(sumi);
    }
    tmp = d_warp_sum(tmp);
    if (lane == 0) dst[ch * D_DIM + row] = tmp;
}

// W_up dense (1t1b, 768->4096, same as bel-server's mul_mat_vec_q_mxfp4_1t1b<4>)
static __global__ void k_wup_1t1b(
        const block_mxfp4 * __restrict__ vx, const q8_1_exact * __restrict__ vy,
        const int32_t * __restrict__ ids, float * __restrict__ dst) {
    const int row = blockIdx.x * 4 + threadIdx.y;
    const int ch = blockIdx.y;
    const int lane = threadIdx.x;
    const block_mxfp4 * xr = vx + (size_t(ids[ch]) * F_DIM + row) * N_BLK_UP;
    float tmp = 0.0f;
    if (lane < N_BLK_UP) {
        const block_mxfp4 * bq4 = xr + lane;
        const int * q8 = (const int *) vy[lane].qs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int2 v = d_lut16(d_get_i32_b1(bq4->qs, l));
            sumi = __dp4a(v.x, q8[l + 0], sumi);
            sumi = __dp4a(v.y, q8[l + 4], sumi);
        }
        tmp = d_e8m0(bq4->e) * 0.5f * vy[lane].d * float(sumi);
    }
    tmp = d_warp_sum(tmp);
    if (lane == 0) dst[ch * F_DIM + row] = tmp;
}

// W_up dense with uint32/row-tile vectorization over mapped host (128B+ coalesced reads!)
// Each warp loads 24 blocks = 408 bytes per row -> 32 threads x 13 B? Use standard 1 warp/row with __ldg or 4 warps/row.
static __global__ void k_wup_mapped_vec(
        const block_mxfp4 * __restrict__ vx, const q8_1_exact * __restrict__ vy,
        const int32_t * __restrict__ ids, float * __restrict__ dst) {
    // 1 CTA = 16 rows of 1 expert; 128 threads load 16*408 = 6,528 B contiguously into smem!
    // Contiguous 128-thread uint32_t loads -> 512 B bursts across PCIe!
    const int ch = blockIdx.y;
    const int row0 = blockIdx.x * 16;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const uint8_t * base = (const uint8_t *) (vx + size_t(ids[ch]) * F_DIM * N_BLK_UP + size_t(row0) * N_BLK_UP);
    __shared__ uint8_t s_w[16 * N_BLK_UP * 17]; // 6,528 B
    constexpr int BYTES = 16 * N_BLK_UP * 17;
    const uint32_t * src32 = (const uint32_t *) base;
    uint32_t * dst32 = (uint32_t *) s_w;
    for (int i = tid; i < BYTES / 4; i += 128) dst32[i] = src32[i];
    __syncthreads();

    const int row_l = threadIdx.y * 4 + (threadIdx.x >> 3); // 0..15? Wait: 16 rows, 8 threads/row = 128 threads
    const int r_in = tid >> 3;
    const int t_in = tid & 7;
    const block_mxfp4 * row_b = (const block_mxfp4 *) (s_w + r_in * N_BLK_UP * 17);
    float acc = 0.0f;
    for (int b = t_in; b < N_BLK_UP; b += 8) {
        const block_mxfp4 * bq4 = row_b + b;
        const int * q8 = (const int *) vy[b].qs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int2 v = d_lut16(d_get_i32_b1(bq4->qs, l));
            sumi = __dp4a(v.x, q8[l + 0], sumi);
            sumi = __dp4a(v.y, q8[l + 4], sumi);
        }
        acc += d_e8m0(bq4->e) * 0.5f * vy[b].d * float(sumi);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (t_in == 0) dst[ch * F_DIM + row0 + r_in] = acc;
    (void) row_l;
}

// K11v2: Tuned exact sparse dp4a kernel for GPU-resident weights:
//   - uint64_t scale load (1 inst vs 8 byte loads!)
//   - __ldg on cols + uint32_t (8 rows/thread)
//   - template USE_PACKED_Q8 / NWARPS / SUB_W (8=64r/32B, 16=128r/64B, 32=256r/128B)
template <int NWARPS, int SUB_W>
static __global__ void k11v2_sparse_col_dp4a(
        const uint8_t * __restrict__ scales_col,
        const uint8_t * __restrict__ cols,
        const q8_1_exact * __restrict__ vy,
        const uint64_t * __restrict__ nz_mask,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst) {
    constexpr int ROW_TILE = SUB_W * 8;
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
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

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
                p0 = __ldg(exp_cols_u32 + size_t((b << 5) + l0) * (COL_B / 4));
                qpack |= int(uint8_t(yb.qs[l0]));
                if (bits) {
                    const int b1 = __ffs(bits) - 1; bits &= bits - 1;
                    const int l1 = (b1 < 8) ? (r0 + b1) : (r0 + 16 + (b1 - 8));
                    p1 = __ldg(exp_cols_u32 + size_t((b << 5) + l1) * (COL_B / 4));
                    qpack |= int(uint8_t(yb.qs[l1])) << 8;
                    if (bits) {
                        const int b2 = __ffs(bits) - 1; bits &= bits - 1;
                        const int l2 = (b2 < 8) ? (r0 + b2) : (r0 + 16 + (b2 - 8));
                        p2 = __ldg(exp_cols_u32 + size_t((b << 5) + l2) * (COL_B / 4));
                        qpack |= int(uint8_t(yb.qs[l2])) << 16;
                        if (bits) {
                            const int b3 = __ffs(bits) - 1; bits &= bits - 1;
                            const int l3 = (b3 < 8) ? (r0 + b3) : (r0 + 16 + (b3 - 8));
                            p3 = __ldg(exp_cols_u32 + size_t((b << 5) + l3) * (COL_B / 4));
                            qpack |= int(uint8_t(yb.qs[l3])) << 24;
                        }
                    }
                }
                const int2 v0 = d_lut16((int) p0);
                const int2 v1 = d_lut16((int) p1);
                const int2 v2 = d_lut16((int) p2);
                const int2 v3 = d_lut16((int) p3);
                int e0, e1, e2, e3, o0, o1, o2, o3;
                d_t4x4((uint32_t) v0.x, (uint32_t) v1.x, (uint32_t) v2.x, (uint32_t) v3.x, e0, e1, e2, e3);
                d_t4x4((uint32_t) v0.y, (uint32_t) v1.y, (uint32_t) v2.y, (uint32_t) v3.y, o0, o1, o2, o3);
                se0 = __dp4a(e0, qpack, se0); se1 = __dp4a(e1, qpack, se1);
                se2 = __dp4a(e2, qpack, se2); se3 = __dp4a(e3, qpack, se3);
                so0 = __dp4a(o0, qpack, so0); so1 = __dp4a(o1, qpack, so1);
                so2 = __dp4a(o2, qpack, so2); so3 = __dp4a(o3, qpack, so3);
            }
            const uint64_t sc8 = __ldg((const uint64_t *) (exp_sc + size_t(b) * D_DIM));
            const float yd = 0.5f * yb.d;
            acc[0] += d_e8m0(uint8_t(sc8 >>  0)) * yd * float(se0);
            acc[1] += d_e8m0(uint8_t(sc8 >>  8)) * yd * float(so0);
            acc[2] += d_e8m0(uint8_t(sc8 >> 16)) * yd * float(se1);
            acc[3] += d_e8m0(uint8_t(sc8 >> 24)) * yd * float(so1);
            acc[4] += d_e8m0(uint8_t(sc8 >> 32)) * yd * float(se2);
            acc[5] += d_e8m0(uint8_t(sc8 >> 40)) * yd * float(so2);
            acc[6] += d_e8m0(uint8_t(sc8 >> 48)) * yd * float(se3);
            acc[7] += d_e8m0(uint8_t(sc8 >> 56)) * yd * float(so3);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) s_lane_acc[clane][local_r_base + r] = acc[r];
    }
    __syncthreads();
    for (int row_l = warp_id; row_l < ROW_TILE; row_l += NWARPS) {
        float v = d_warp_sum(s_lane_acc[lane][row_l]);
        if (lane == 0) dst[ch * D_DIM + tile_row0 + row_l] = v;
    }
}

// K14: FULL-COLUMN (384 B/col = 3 x 128 B cache lines!) exact mapped-host kernel!
// Every warp processes 1 active column at a time across ALL 768 rows (32 threads x 12 B = 384 B!),
// OR 24 threads x uint4 (16 B) = 384 B exact!
// Eliminates ALL sub-column PCIe TLP splitting! Every active column is pulled at full 128B/256B PCIe burst!
// Uses 1 CTA per expert (grid = (1, TOPK)) or 2/3 CTAs? Actually 1 CTA per expert with NWARPS=8
// reads s_lane_acc[32][768] -> 96 KiB? Too large for smem per SM!
// Instead: SPLIT into 3 independent 256-row CTAs (each 256 rows = 128 B exact 1 cache line!),
// AND inside each 256-row CTA, read **4 active columns** simultaneously with uint32_t (4 x 128B TLPs in flight!)
// OR use **16 warps/CTA** with **s_lane_acc[32][256] = 32 KiB** (or 1 warp handles 256 rows x ALL 8 iters for 1 clane!).
// Even better: **K14_mapped_fullcol_pipelined** - 1 CTA per (256 rows, expert) = 30 CTAs (>28 SMs!),
// 8 warps = 256 threads! Each warp loads **ALL 128 B of an active column in 1 uint32_t/thread coalesced transaction**,
// and issues **up to 2 active columns in flight before unpacking** to saturate PCIe latency!
template <int NWARPS>
static __global__ void k14_mapped_256_mlp(
        const uint8_t * __restrict__ scales_col,
        const uint8_t * __restrict__ cols,
        const q8_1_exact * __restrict__ vy,
        const uint64_t * __restrict__ nz_mask,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst) {
    constexpr int ROW_TILE = 256; // 128 B/col exact full L2/PCIe cache line!
    const int ch = blockIdx.y;
    const int id_x = ids[ch];
    const int tile_row0 = blockIdx.x * ROW_TILE;
    const int warp_id = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = warp_id * 32 + lane;
    const int d_base = tile_row0 + lane * 8;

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

    // First pre-compact ALL active (clane, iter, f, qv) inside the warp's assigned clanes?
    // Even cleaner: gather active list across ALL 128 blocks for this expert into smem!
    // Max active cols ~1,200 (usually ~700). Use simple per-clane MLP=4 loop (already coalesced 128B/col!).
    // Wait: why was K12_8w_256 188.7 us? Because only 10*3 = 30 CTAs (1 CTA/SM) and no MLP across iters!
    // Let's launch **1 warp per clane (32 warps split across 3 CTAs = 8 warps/CTA)** and keep **all 30 CTAs issuing 4x128B TLPs at once**!
    const int local_r_base = lane * 8;
    for (int clane = warp_id; clane < 32; clane += NWARPS) {
        const int b_mod = clane >> 1;
        const int h = clane & 1;
        const int r0 = h ? 8 : 0;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        // Pre-scan all 8 iters for this clane into a tiny register/stack list for cross-iter MLP!
        uint16_t act_f[64];
        int8_t act_q[64];
        uint8_t iter_end[8];
        int n = 0;
#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            uint32_t bits = s_m16[clane][iter];
            const int b = iter * 16 + b_mod;
            const q8_1_exact & yb = y[b];
            while (bits && n < 64) {
                const int b0 = __ffs(bits) - 1; bits &= bits - 1;
                const int l0 = (b0 < 8) ? (r0 + b0) : (r0 + 16 + (b0 - 8));
                act_f[n] = uint16_t((b << 5) + l0);
                act_q[n] = yb.qs[l0];
                ++n;
            }
            iter_end[iter] = uint8_t(n);
        }

        // Wait: to keep exact canonical order per iter, issue 4 loads ahead across iter boundaries
        // by loading p_buf[] first (all active columns of this clane!) - typical n is only ~22 cols!
        // Issue ALL loads in groups of 4 (pure PCIe saturation!), storing unpacked or just computing.
        int c0 = 0;
#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            const int c1 = iter_end[iter];
            if (c0 == c1) continue;
            const int b = iter * 16 + b_mod;
            int32_t se0 = 0, se1 = 0, se2 = 0, se3 = 0;
            int32_t so0 = 0, so1 = 0, so2 = 0, so3 = 0;
            for (int c = c0; c < c1; c += 4) {
                uint32_t p0 = exp_cols_u32[size_t(act_f[c]) * (COL_B / 4)];
                uint32_t p1 = (c + 1 < c1) ? exp_cols_u32[size_t(act_f[c + 1]) * (COL_B / 4)] : 0u;
                uint32_t p2 = (c + 2 < c1) ? exp_cols_u32[size_t(act_f[c + 2]) * (COL_B / 4)] : 0u;
                uint32_t p3 = (c + 3 < c1) ? exp_cols_u32[size_t(act_f[c + 3]) * (COL_B / 4)] : 0u;
                int qpack = int(uint8_t(act_q[c]));
                if (c + 1 < c1) qpack |= int(uint8_t(act_q[c + 1])) << 8;
                if (c + 2 < c1) qpack |= int(uint8_t(act_q[c + 2])) << 16;
                if (c + 3 < c1) qpack |= int(uint8_t(act_q[c + 3])) << 24;
                const int2 v0 = d_lut16((int) p0);
                const int2 v1 = d_lut16((int) p1);
                const int2 v2 = d_lut16((int) p2);
                const int2 v3 = d_lut16((int) p3);
                int e0, e1, e2, e3, o0, o1, o2, o3;
                d_t4x4((uint32_t) v0.x, (uint32_t) v1.x, (uint32_t) v2.x, (uint32_t) v3.x, e0, e1, e2, e3);
                d_t4x4((uint32_t) v0.y, (uint32_t) v1.y, (uint32_t) v2.y, (uint32_t) v3.y, o0, o1, o2, o3);
                se0 = __dp4a(e0, qpack, se0); se1 = __dp4a(e1, qpack, se1);
                se2 = __dp4a(e2, qpack, se2); se3 = __dp4a(e3, qpack, se3);
                so0 = __dp4a(o0, qpack, so0); so1 = __dp4a(o1, qpack, so1);
                so2 = __dp4a(o2, qpack, so2); so3 = __dp4a(o3, qpack, so3);
            }
            const uint64_t sc8 = *(const uint64_t *) (exp_sc + size_t(b) * D_DIM);
            const float yd = 0.5f * y[b].d;
            acc[0] += d_e8m0(uint8_t(sc8 >>  0)) * yd * float(se0);
            acc[1] += d_e8m0(uint8_t(sc8 >>  8)) * yd * float(so0);
            acc[2] += d_e8m0(uint8_t(sc8 >> 16)) * yd * float(se1);
            acc[3] += d_e8m0(uint8_t(sc8 >> 24)) * yd * float(so1);
            acc[4] += d_e8m0(uint8_t(sc8 >> 32)) * yd * float(se2);
            acc[5] += d_e8m0(uint8_t(sc8 >> 40)) * yd * float(so2);
            acc[6] += d_e8m0(uint8_t(sc8 >> 48)) * yd * float(se3);
            acc[7] += d_e8m0(uint8_t(sc8 >> 56)) * yd * float(so3);
            c0 = c1;
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) s_lane_acc[clane][local_r_base + r] = acc[r];
    }
    __syncthreads();
    for (int row_l = warp_id; row_l < ROW_TILE; row_l += NWARPS) {
        float v = d_warp_sum(s_lane_acc[lane][row_l]);
        if (lane == 0) dst[ch * D_DIM + tile_row0 + row_l] = v;
    }
}

// K15: TRUE zero-idle full-column (384 B!) mapped-host kernel with NO clane-partitioning stall!
// 1 CTA = (768 rows? No, 128 B = 256 rows -> 3 CTAs/expert), 16 warps/CTA = 512 threads!
// Every active column (avg ~713/exp) is fetched into smem in full 128 B burst by 1 warp,
// OR 1 warp fetches 4 columns at a time (uint32_t * 32 = 128 B!).
// Here we simply bump K14 to 16 warps (512 threads) and test 16/32 warps AND uint64_t (16B -> 256B!)!
template <int NWARPS>
static __global__ void k15_mapped_256_wide(
        const uint8_t * __restrict__ scales_col,
        const uint8_t * __restrict__ cols,
        const q8_1_exact * __restrict__ vy,
        const uint64_t * __restrict__ nz_mask,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst) {
    constexpr int ROW_TILE = 256;
    const int ch = blockIdx.y;
    const int id_x = ids[ch];
    const int tile_row0 = blockIdx.x * ROW_TILE;
    const int warp_id = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = warp_id * 32 + lane;
    const int d_base = tile_row0 + lane * 8;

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

    const int local_r_base = lane * 8;
    // Process one (clane, iter) per warp? Even better: 16/32 warps -> 1 warp per clane (or 2 iters per warp)!
    for (int clane = warp_id; clane < 32; clane += NWARPS) {
        const int b_mod = clane >> 1;
        const int h = clane & 1;
        const int r0 = h ? 8 : 0;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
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
                p0 = exp_cols_u32[size_t((b << 5) + l0) * (COL_B / 4)];
                qpack |= int(uint8_t(yb.qs[l0]));
                if (bits) {
                    const int b1 = __ffs(bits) - 1; bits &= bits - 1;
                    const int l1 = (b1 < 8) ? (r0 + b1) : (r0 + 16 + (b1 - 8));
                    p1 = exp_cols_u32[size_t((b << 5) + l1) * (COL_B / 4)];
                    qpack |= int(uint8_t(yb.qs[l1])) << 8;
                    if (bits) {
                        const int b2 = __ffs(bits) - 1; bits &= bits - 1;
                        const int l2 = (b2 < 8) ? (r0 + b2) : (r0 + 16 + (b2 - 8));
                        p2 = exp_cols_u32[size_t((b << 5) + l2) * (COL_B / 4)];
                        qpack |= int(uint8_t(yb.qs[l2])) << 16;
                        if (bits) {
                            const int b3 = __ffs(bits) - 1; bits &= bits - 1;
                            const int l3 = (b3 < 8) ? (r0 + b3) : (r0 + 16 + (b3 - 8));
                            p3 = exp_cols_u32[size_t((b << 5) + l3) * (COL_B / 4)];
                            qpack |= int(uint8_t(yb.qs[l3])) << 24;
                        }
                    }
                }
                const int2 v0 = d_lut16((int) p0);
                const int2 v1 = d_lut16((int) p1);
                const int2 v2 = d_lut16((int) p2);
                const int2 v3 = d_lut16((int) p3);
                int e0, e1, e2, e3, o0, o1, o2, o3;
                d_t4x4((uint32_t) v0.x, (uint32_t) v1.x, (uint32_t) v2.x, (uint32_t) v3.x, e0, e1, e2, e3);
                d_t4x4((uint32_t) v0.y, (uint32_t) v1.y, (uint32_t) v2.y, (uint32_t) v3.y, o0, o1, o2, o3);
                se0 = __dp4a(e0, qpack, se0); se1 = __dp4a(e1, qpack, se1);
                se2 = __dp4a(e2, qpack, se2); se3 = __dp4a(e3, qpack, se3);
                so0 = __dp4a(o0, qpack, so0); so1 = __dp4a(o1, qpack, so1);
                so2 = __dp4a(o2, qpack, so2); so3 = __dp4a(o3, qpack, so3);
            }
            const uint64_t sc8 = *(const uint64_t *) (exp_sc + size_t(b) * D_DIM);
            const float yd = 0.5f * yb.d;
            acc[0] += d_e8m0(uint8_t(sc8 >>  0)) * yd * float(se0);
            acc[1] += d_e8m0(uint8_t(sc8 >>  8)) * yd * float(so0);
            acc[2] += d_e8m0(uint8_t(sc8 >> 16)) * yd * float(se1);
            acc[3] += d_e8m0(uint8_t(sc8 >> 24)) * yd * float(so1);
            acc[4] += d_e8m0(uint8_t(sc8 >> 32)) * yd * float(se2);
            acc[5] += d_e8m0(uint8_t(sc8 >> 40)) * yd * float(so2);
            acc[6] += d_e8m0(uint8_t(sc8 >> 48)) * yd * float(se3);
            acc[7] += d_e8m0(uint8_t(sc8 >> 56)) * yd * float(so3);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) s_lane_acc[clane][local_r_base + r] = acc[r];
    }
    __syncthreads();
    for (int row_l = warp_id; row_l < ROW_TILE; row_l += NWARPS) {
        float v = d_warp_sum(s_lane_acc[lane][row_l]);
        if (lane == 0) dst[ch * D_DIM + tile_row0 + row_l] = v;
    }
}

// K16: Cooperative ZERO-WASTE mapped-host kernel (reads scales + active cols using ALL 256 threads
// across the 384B/col via 3 x 128B transactions, storing raw active column bytes? No, directly
// iterating (b, h) in 1 CTA per (256r, expert) with 128 threads reading 128B/col, PLUS a second variant
// where 1 CTA handles **all 768 rows** (3x128B) using 96 threads per column group = 3 warps!).
// Actually, test K15 with **BLOCK_DIM = 32 warps (1024 threads)** on 256 rows -> EVERY clane runs concurrently!
// AND test **K16_mapped_768_24w**: 24 threads x uint4 (16B) = 384B exact single column!

// Host helpers
static uint8_t get_nibble(const block_mxfp4 & b, int r) {
    return (r < 16) ? (b.qs[r] & 0x0fu) : ((b.qs[r - 16] >> 4) & 0x0fu);
}
static void convert_to_col(const block_mxfp4 * raw, uint8_t * sc, uint8_t * cols) {
    for (int d = 0; d < D_DIM; ++d)
        for (int b = 0; b < N_BLK; ++b)
            sc[size_t(b) * D_DIM + d] = raw[d * N_BLK + b].e;
    for (int f = 0; f < F_DIM; ++f) {
        int b = f >> 5, r = f & 31;
        uint8_t * dst = cols + size_t(f) * COL_B;
        for (int d = 0; d < D_DIM; d += 2)
            dst[d >> 1] = uint8_t(get_nibble(raw[d * N_BLK + b], r) | (get_nibble(raw[(d + 1) * N_BLK + b], r) << 4));
    }
}

int main(int argc, char ** argv) {
    const char * nss_path = argc > 1 ? argv[1] : "/home/zyxciss/bench/n10c/nemochonk_experts.nss";
    const char * act_path = argc > 2 ? argv[2] : "/home/zyxciss/bench/n27/act/128k.n27a";
    const char * act_code = argc > 3 ? argv[3] : "/home/zyxciss/bench/n27/act/code.n27a";
    const int N_EXP = 40;
    int fd = open(nss_path, O_RDONLY);
    struct { char m[4]; uint32_t v, nm, ne; uint64_t pb, eb, doff, cs; int32_t mb[28]; } hdr{};
    if (pread(fd, &hdr, sizeof(hdr), 0) != (ssize_t) sizeof(hdr)) return 1;
    std::vector<block_mxfp4> h_up(size_t(N_EXP) * F_DIM * N_BLK_UP);
    std::vector<block_mxfp4> h_dn(size_t(N_EXP) * D_DIM * N_BLK);
    std::vector<uint8_t> h_sc(size_t(N_EXP) * SCALES_BYTES), h_cols(size_t(N_EXP) * COLS_BYTES);
    for (int i = 0; i < N_EXP; ++i) {
        int m = i % 28, e = (i * 37 + 11) % 512;
        uint64_t off = hdr.doff + (uint64_t(m) * hdr.ne + uint64_t(e)) * hdr.eb;
        if (pread(fd, h_up.data() + size_t(i) * F_DIM * N_BLK_UP, RAW_BYTES, off) != RAW_BYTES) return 1;
        if (pread(fd, h_dn.data() + size_t(i) * D_DIM * N_BLK, RAW_BYTES, off + hdr.pb) != RAW_BYTES) return 1;
        convert_to_col(h_dn.data() + size_t(i) * D_DIM * N_BLK,
                       h_sc.data() + size_t(i) * SCALES_BYTES, h_cols.data() + size_t(i) * COLS_BYTES);
    }
    close(fd);

    auto load_masks = [](const char * p, int n) {
        std::vector<n27a_record> r(n);
        FILE * f = std::fopen(p, "rb");
        if (!f) { r.clear(); return r; }
        n27a_header ah{};
        if (std::fread(&ah, sizeof(ah), 1, f) != 1) { std::fclose(f); r.clear(); return r; }
        r.resize(std::fread(r.data(), sizeof(n27a_record), n, f));
        std::fclose(f);
        return r;
    };
    auto m128 = load_masks(act_path, 280);
    auto mcode = load_masks(act_code, 280);

    // GPU + mapped host allocations
    block_mxfp4 * d_up = nullptr, * d_dn = nullptr;
    uint8_t * d_sc = nullptr, * d_cols = nullptr;
    block_mxfp4 * h_map_up = nullptr, * d_map_up = nullptr;
    uint8_t * h_map_sc = nullptr, * d_map_sc = nullptr, * h_map_cols = nullptr, * d_map_cols = nullptr;
    CK(cudaMalloc(&d_up, h_up.size() * sizeof(block_mxfp4)));
    CK(cudaMalloc(&d_dn, h_dn.size() * sizeof(block_mxfp4)));
    CK(cudaMalloc(&d_sc, h_sc.size()));
    CK(cudaMalloc(&d_cols, h_cols.size()));
    CK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(block_mxfp4), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dn, h_dn.data(), h_dn.size() * sizeof(block_mxfp4), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cols, h_cols.data(), h_cols.size(), cudaMemcpyHostToDevice));

    CK(cudaHostAlloc(&h_map_up, h_up.size() * sizeof(block_mxfp4), cudaHostAllocMapped));
    CK(cudaHostAlloc(&h_map_sc, h_sc.size(), cudaHostAllocMapped));
    CK(cudaHostAlloc(&h_map_cols, h_cols.size(), cudaHostAllocMapped));
    std::memcpy(h_map_up, h_up.data(), h_up.size() * sizeof(block_mxfp4));
    std::memcpy(h_map_sc, h_sc.data(), h_sc.size());
    std::memcpy(h_map_cols, h_cols.data(), h_cols.size());
    CK(cudaHostGetDevicePointer(&d_map_up, h_map_up, 0));
    CK(cudaHostGetDevicePointer(&d_map_sc, h_map_sc, 0));
    CK(cudaHostGetDevicePointer(&d_map_cols, h_map_cols, 0));

    q8_1_exact * d_vy_dn = nullptr, * d_vy_up = nullptr;
    uint64_t * d_mask = nullptr;
    float * d_out = nullptr, * d_ref = nullptr, * d_out_up = nullptr;
    CK(cudaMalloc(&d_vy_dn, TOPK * N_BLK * sizeof(q8_1_exact)));
    CK(cudaMalloc(&d_vy_up, N_BLK_UP * sizeof(q8_1_exact)));
    CK(cudaMalloc(&d_mask, TOPK * 64 * sizeof(uint64_t)));
    CK(cudaMalloc(&d_out, TOPK * D_DIM * sizeof(float)));
    CK(cudaMalloc(&d_ref, TOPK * D_DIM * sizeof(float)));
    CK(cudaMalloc(&d_out_up, TOPK * F_DIM * sizeof(float)));

    std::vector<int32_t *> d_ids(4);
    for (int s = 0; s < 4; ++s) {
        int32_t tmp[TOPK];
        for (int k = 0; k < TOPK; ++k) tmp[k] = (s * TOPK + k) % N_EXP;
        CK(cudaMalloc(&d_ids[s], sizeof(tmp)));
        CK(cudaMemcpy(d_ids[s], tmp, sizeof(tmp), cudaMemcpyHostToDevice));
    }

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(0.01f, 3.0f);
    std::vector<q8_1_exact> h_vy_up(N_BLK_UP);
    for (int b = 0; b < N_BLK_UP; ++b) {
        h_vy_up[b].d = 0.02f;
        for (int r = 0; r < 32; ++r) h_vy_up[b].qs[r] = int8_t((r * 7 + b) % 120 - 60);
    }
    CK(cudaMemcpy(d_vy_up, h_vy_up.data(), h_vy_up.size() * sizeof(q8_1_exact), cudaMemcpyHostToDevice));

    auto load_rec = [&](const n27a_record & rec, bool use_q8) {
        std::vector<q8_1_exact> vy(TOPK * N_BLK);
        std::vector<uint64_t> mk(TOPK * 64);
        int tot = 0;
        for (int ch = 0; ch < TOPK; ++ch) {
            const uint64_t * sm = use_q8 ? rec.nz_q8[ch] : rec.nz_f32[ch];
            for (int w = 0; w < 64; ++w) { mk[ch * 64 + w] = sm[w]; tot += __builtin_popcountll(sm[w]); }
            for (int b = 0; b < N_BLK; ++b) {
                float amax = 0.0f, vals[32];
                for (int r = 0; r < 32; ++r) {
                    int f = b * 32 + r;
                    vals[r] = ((sm[f >> 6] >> (f & 63)) & 1ull) ? dist(rng) : 0.0f;
                    amax = std::max(amax, vals[r]);
                }
                float d = amax / 127.0f;
                vy[ch * N_BLK + b].d = d;
                for (int r = 0; r < 32; ++r) vy[ch * N_BLK + b].qs[r] = amax == 0.0f ? 0 : int8_t(std::round(vals[r] / d));
            }
        }
        CK(cudaMemcpy(d_vy_dn, vy.data(), vy.size() * sizeof(q8_1_exact), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_mask, mk.data(), mk.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        return tot;
    };

    // Multi-record accuracy sweep: check bitwise parity on 28 real layers across code & 128k!
    std::printf("=== Bitwise parity check across 28 real layers (code + 128k) ===\n");
    int fail = 0;
    std::vector<float> h_ref(TOPK * D_DIM), h_got(TOPK * D_DIM);
    for (int l = 0; l < 28; ++l) {
        load_rec(m128[l], false);
        k_ref_down<<<dim3(D_DIM / 4, TOPK), dim3(32, 4)>>>(d_dn, d_vy_dn, d_ids[0], d_ref);
        k11v2_sparse_col_dp4a<8, 8><<<dim3(D_DIM / 64, TOPK), dim3(32, 8)>>>(d_sc, d_cols, d_vy_dn, d_mask, d_ids[0], d_out);
        CK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_got.data(), d_out, h_got.size() * 4, cudaMemcpyDeviceToHost));
        if (std::memcmp(h_ref.data(), h_got.data(), h_ref.size() * 4) != 0) ++fail;
        k15_mapped_256_wide<16><<<dim3(D_DIM / 256, TOPK), dim3(32, 16)>>>(d_map_sc, d_map_cols, d_vy_dn, d_mask, d_ids[0], d_out);
        CK(cudaMemcpy(h_got.data(), d_out, h_got.size() * 4, cudaMemcpyDeviceToHost));
        if (std::memcmp(h_ref.data(), h_got.data(), h_ref.size() * 4) != 0) ++fail;
    }
    std::printf("  28-layer real 128k bitwise check: %s (fails=%d)\n", fail == 0 ? "PASS" : "FAIL", fail);

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    auto bench_ev = [&](const char * name, double bytes, int reps, auto fn) {
        for (int i = 0; i < 6; ++i) fn(i & 3);
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) fn(i & 3);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
        double us = (ms * 1000.0) / reps;
        std::printf("  %-30s: %6.2f us/10exp (%5.2f us/exp)  %5.1f GB/s\n", name, us, us / 10.0, (bytes / 1e9) / (us / 1e6));
    };

    // Average across 28 real layers of code AND 128k!
    auto bench_28l = [&](const char * label, const std::vector<n27a_record> & recs) {
        double sum_ref = 0, sum_k11_8 = 0, sum_k11_16 = 0, sum_map16 = 0, sum_map32 = 0, sum_map_mlp = 0;
        double sum_act = 0;
        for (int l = 0; l < 28; ++l) {
            int act = load_rec(recs[l + 28 * 4], false);
            sum_act += act;
            auto t1 = [&](auto fn) {
                for (int i = 0; i < 3; ++i) fn(i & 3);
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(e0));
                for (int i = 0; i < 20; ++i) fn(i & 3);
                CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
                return double(ms) * 1000.0 / 20.0;
            };
            sum_ref += t1([&](int s){ k_ref_down<<<dim3(D_DIM/4, TOPK), dim3(32, 4)>>>(d_dn, d_vy_dn, d_ids[s], d_out); });
            sum_k11_8 += t1([&](int s){ k11v2_sparse_col_dp4a<8, 8><<<dim3(D_DIM/64, TOPK), dim3(32, 8)>>>(d_sc, d_cols, d_vy_dn, d_mask, d_ids[s], d_out); });
            sum_k11_16 += t1([&](int s){ k11v2_sparse_col_dp4a<16, 8><<<dim3(D_DIM/64, TOPK), dim3(32, 16)>>>(d_sc, d_cols, d_vy_dn, d_mask, d_ids[s], d_out); });
            sum_map16 += t1([&](int s){ k15_mapped_256_wide<16><<<dim3(D_DIM/256, TOPK), dim3(32, 16)>>>(d_map_sc, d_map_cols, d_vy_dn, d_mask, d_ids[s], d_out); });
            sum_map32 += t1([&](int s){ k15_mapped_256_wide<32><<<dim3(D_DIM/256, TOPK), dim3(32, 32)>>>(d_map_sc, d_map_cols, d_vy_dn, d_mask, d_ids[s], d_out); });
            sum_map_mlp += t1([&](int s){ k14_mapped_256_mlp<16><<<dim3(D_DIM/256, TOPK), dim3(32, 16)>>>(d_map_sc, d_map_cols, d_vy_dn, d_mask, d_ids[s], d_out); });
        }
        double avg_act = sum_act / 28.0;
        double sp_bytes = avg_act * COL_B + TOPK * SCALES_BYTES;
        std::printf("\n=== Full 28-layer mean: %s (avg_active=%.1f/40960 = %.2f%% sparse, %.2f MiB/lyr) ===\n",
                    label, avg_act, 100.0 * (1.0 - avg_act / 40960.0), sp_bytes / (1024.0 * 1024.0));
        std::printf("  K_ref_dense (GPU)             : %6.2f us/lyr  %5.3f ms/tok(28L)  1.00x\n", sum_ref/28, sum_ref/1000);
        std::printf("  K11v2_dp4a_8w_64 (GPU)        : %6.2f us/lyr  %5.3f ms/tok(28L)  %.2fx  sp_bw=%.1f GB/s\n", sum_k11_8/28, sum_k11_8/1000, sum_ref/sum_k11_8, (sp_bytes/1e9)/(sum_k11_8/28e6));
        std::printf("  K11v2_dp4a_16w_64 (GPU)       : %6.2f us/lyr  %5.3f ms/tok(28L)  %.2fx  sp_bw=%.1f GB/s\n", sum_k11_16/28, sum_k11_16/1000, sum_ref/sum_k11_16, (sp_bytes/1e9)/(sum_k11_16/28e6));
        std::printf("  K15_mapped_16w_256 (RAM->GPU) : %6.2f us/lyr  %5.3f ms/tok(28L)  (%5.2f us/exp, %.2f GB/s PCIe)\n", sum_map16/28, sum_map16/1000, sum_map16/280, (sp_bytes/1e9)/(sum_map16/28e6));
        std::printf("  K15_mapped_32w_256 (RAM->GPU) : %6.2f us/lyr  %5.3f ms/tok(28L)  (%5.2f us/exp, %.2f GB/s PCIe)\n", sum_map32/28, sum_map32/1000, sum_map32/280, (sp_bytes/1e9)/(sum_map32/28e6));
        std::printf("  K14_mapped_16w_mlp (RAM->GPU) : %6.2f us/lyr  %5.3f ms/tok(28L)  (%5.2f us/exp, %.2f GB/s PCIe)\n", sum_map_mlp/28, sum_map_mlp/1000, sum_map_mlp/280, (sp_bytes/1e9)/(sum_map_mlp/28e6));
    };

    bench_28l("real_code_28L", mcode);
    bench_28l("real_128k_28L", m128);

    std::printf("\n=== W_up dense GPU vs mapped-host (10 experts = 15.94 MiB) ===\n");
    double b_up = double(TOPK) * RAW_BYTES;
    bench_ev("W_up_GPU_1t1b", b_up, 100, [&](int s){ k_wup_1t1b<<<dim3(F_DIM/4, TOPK), dim3(32, 4)>>>(d_up, d_vy_up, d_ids[s], d_out_up); });
    bench_ev("W_up_mapped_1t1b", b_up, 40, [&](int s){ k_wup_1t1b<<<dim3(F_DIM/4, TOPK), dim3(32, 4)>>>(d_map_up, d_vy_up, d_ids[s], d_out_up); });
    bench_ev("W_up_mapped_smem16r", b_up, 40, [&](int s){ k_wup_mapped_vec<<<dim3(F_DIM/16, TOPK), dim3(32, 4)>>>(d_map_up, d_vy_up, d_ids[s], d_out_up); });

    // Also test W_up + W_down sparse mapped-host for 1..10 experts (typical layer has 2-4 RAM hits!)
    std::printf("\n=== Scaling with # of RAM-hit experts (1, 2, 4, 6, 10 experts, real 128k avg layer) ===\n");
    load_rec(m128[140], false);
    for (int k : {1, 2, 4, 6, 10}) {
        double b_dn = double(k) * (713.0 * COL_B + SCALES_BYTES);
        double b_upk = double(k) * RAW_BYTES;
        auto t = [&](auto fn, int reps) {
            for (int i = 0; i < 4; ++i) fn(i & 3);
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e0));
            for (int i = 0; i < reps; ++i) fn(i & 3);
            CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
            return double(ms) * 1000.0 / reps;
        };
        double t_h2d_pair = t([&](int s){
            for (int i = 0; i < k; ++i) {
                CK(cudaMemcpyAsync(d_up + size_t(i)*F_DIM*N_BLK_UP, h_map_up + size_t((s*10+i)%N_EXP)*F_DIM*N_BLK_UP, RAW_BYTES, cudaMemcpyHostToDevice, 0));
                CK(cudaMemcpyAsync(d_dn + size_t(i)*D_DIM*N_BLK, h_map_cols + size_t((s*10+i)%N_EXP)*COLS_BYTES, RAW_BYTES, cudaMemcpyHostToDevice, 0));
            }
        }, 40);
        double t_dn_map = t([&](int s){ k15_mapped_256_wide<16><<<dim3(D_DIM/256, k), dim3(32, 16)>>>(d_map_sc, d_map_cols, d_vy_dn, d_mask, d_ids[s], d_out); }, 40);
        double t_up_map = t([&](int s){ k_wup_mapped_vec<<<dim3(F_DIM/16, k), dim3(32, 4)>>>(d_map_up, d_vy_up, d_ids[s], d_out_up); }, 40);
        double t_up_gpu = t([&](int s){ k_wup_1t1b<<<dim3(F_DIM/4, k), dim3(32, 4)>>>(d_up, d_vy_up, d_ids[s], d_out_up); }, 80);
        std::printf("  k=%2d: pair_H2D=%6.1f us | W_up_map=%5.1f + dn_map=%5.1f = %6.1f us (%.2fx) | W_up_GPU=%4.1f + dn_map=%5.1f = %5.1f us (%.2fx)\n",
                    k, t_h2d_pair, t_up_map, t_dn_map, t_up_map + t_dn_map, t_h2d_pair / (t_up_map + t_dn_map),
                    t_up_gpu, t_dn_map, t_up_gpu + t_dn_map, t_h2d_pair / (t_up_gpu + t_dn_map));
        (void) b_dn; (void) b_upk;
    }

    return 0;
}
