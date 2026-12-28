#pragma once

// N28 opt-in native MXFP4 exact sparse + split W_up/W_down mapped-host kernels.
// Preserves canonical ggml vec_dot_mxfp4_q8_1 accumulation order (bitwise identical).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

struct n28_exp_desc {
    const void * up_ptr;
    const void * dn_ptr;
    uint32_t dn_is_gpu; // 1 = VRAM, 0 = mapped pinned host
    uint32_t dn_is_col; // 1 = lossless (scales_col[128][768], cols[4096][384]), 0 = raw block_mxfp4
    uint32_t up_is_gpu; // 1 = VRAM, 0 = mapped pinned host
    uint32_t pad;
};

static_assert(sizeof(n28_exp_desc) == 32, "n28_exp_desc size");

static constexpr int N28_F_DIM = 4096;
static constexpr int N28_D_DIM = 768;
static constexpr int N28_N_BLK = N28_F_DIM / 32;    // 128
static constexpr int N28_N_BLK_UP = N28_D_DIM / 32; // 24
static constexpr int N28_TOPK = 10;
static constexpr int N28_SCALES_BYTES = N28_D_DIM * N28_N_BLK;        // 98,304
static constexpr int N28_COLS_BYTES = N28_F_DIM * (N28_D_DIM / 2);    // 1,572,864
static constexpr int N28_COL_B = N28_D_DIM / 2;                       // 384

static __device__ __forceinline__ float n28_e8m0_to_fp32(uint8_t e) {
    uint32_t bits = e ? (uint32_t(e) << 23) : 0x00400000u;
    if (e == 0xFFu) bits = 0x7FC00000u;
    return __uint_as_float(bits);
}

static __device__ __forceinline__ int2 n28_lut16(int q4) {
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

static __device__ __forceinline__ void n28_t4x4(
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

static __device__ __forceinline__ float n28_warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, off);
    }
    return x;
}

static __device__ __forceinline__ int n28_get_i32_b1(const void * x, int i32) {
    const uint8_t * p = (const uint8_t *) x + 4 * i32;
    return int(p[0]) | (int(p[1]) << 8) | (int(p[2]) << 16) | (int(p[3]) << 24);
}

// Compute 16-bit half-block non-zero masks from block_q8_1 qs[32] matching iqs=0 and iqs=2.
// Returns m0 (r in {0..7, 16..23}) and m1 (r in {8..15, 24..31}).
// Also returns nonzero count in pop_out.
static __device__ __forceinline__ void n28_q8_nz_masks(
        const int8_t * qs, uint16_t & m0, uint16_t & m1, int & pop_out) {
    uint32_t z0 = 0, z1 = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (qs[r +  0] != 0) z0 |= (1u << r);
        if (qs[r + 16] != 0) z0 |= (1u << (r + 8));
        if (qs[r +  8] != 0) z1 |= (1u << r);
        if (qs[r + 24] != 0) z1 |= (1u << (r + 8));
    }
    m0 = uint16_t(z0);
    m1 = uint16_t(z1);
    pop_out = __popc(z0) + __popc(z1);
}

// Multi-tier W_up kernel reading each of the 10 experts from its own up_ptr (VRAM or mapped host).
// Uses 1t1b for GPU-resident experts and 16-row smem-buffered contiguous reads for mapped-host experts.
static __global__ void n28_k_wup_gpu_ptrs(
        const n28_exp_desc * __restrict__ descs,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst) {
    const int ch = blockIdx.y;
    const n28_exp_desc d = descs[ch];
    if (!d.up_is_gpu) return;
    const int row = blockIdx.x * 4 + threadIdx.y;
    const int lane = threadIdx.x;
    const block_mxfp4 * xr = (const block_mxfp4 *) d.up_ptr + size_t(row) * N28_N_BLK_UP;
    float tmp = 0.0f;
    if (lane < N28_N_BLK_UP) {
        const block_mxfp4 * bq4 = xr + lane;
        const int * q8 = (const int *) vy[lane].qs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int2 v = n28_lut16(n28_get_i32_b1(bq4->qs, l));
            sumi = __dp4a(v.x, q8[l + 0], sumi);
            sumi = __dp4a(v.y, q8[l + 4], sumi);
        }
        tmp = n28_e8m0_to_fp32(bq4->e) * 0.5f * __low2float(vy[lane].ds) * float(sumi);
    }
    tmp = n28_warp_sum(tmp);
    if (lane == 0) {
        dst[ch * N28_F_DIM + row] = tmp;
    }
}

// Contiguous 16-row smem-buffered mapped-host W_up (20.9 GB/s PCIe Gen4 x16).
static __global__ void n28_k_wup_map_ptrs(
        const n28_exp_desc * __restrict__ descs,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst) {
    const int ch = blockIdx.y;
    const n28_exp_desc d = descs[ch];
    if (d.up_is_gpu) return;
    const int row0 = blockIdx.x * 16;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const uint8_t * base = (const uint8_t *) d.up_ptr + size_t(row0) * N28_N_BLK_UP * 17;
    constexpr int BYTES = 16 * N28_N_BLK_UP * 17; // 6,528 B
    __shared__ uint8_t s_w[BYTES];
    const uint32_t * src32 = (const uint32_t *) base;
    uint32_t * dst32 = (uint32_t *) s_w;
    for (int i = tid; i < BYTES / 4; i += 128) {
        dst32[i] = src32[i];
    }
    __syncthreads();

    const int r_in = tid >> 3;
    const int t_in = tid & 7;
    const block_mxfp4 * row_b = (const block_mxfp4 *) (s_w + r_in * N28_N_BLK_UP * 17);
    float acc = 0.0f;
    for (int b = t_in; b < N28_N_BLK_UP; b += 8) {
        const block_mxfp4 * bq4 = row_b + b;
        const int * q8 = (const int *) vy[b].qs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int2 v = n28_lut16(n28_get_i32_b1(bq4->qs, l));
            sumi = __dp4a(v.x, q8[l + 0], sumi);
            sumi = __dp4a(v.y, q8[l + 4], sumi);
        }
        acc += n28_e8m0_to_fp32(bq4->e) * 0.5f * __low2float(vy[b].ds) * float(sumi);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (t_in == 0) {
        dst[ch * N28_F_DIM + row0 + r_in] = acc;
    }
}

// Canonical raw W_down kernel (fallback when dn_is_col == 0, or dense > 50% active).
static __global__ void n28_k_wdown_raw_ptrs(
        const n28_exp_desc * __restrict__ descs,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst) {
    const int ch = blockIdx.y;
    const n28_exp_desc d = descs[ch];
    if (d.dn_is_col) return;
    const int row = blockIdx.x * 4 + threadIdx.y;
    const int lane = threadIdx.x;
    const int iqs = (lane & 1) * 2;
    const block_q8_1 * y = vy + ch * N28_N_BLK;
    const block_mxfp4 * xr = (const block_mxfp4 *) d.dn_ptr + size_t(row) * N28_N_BLK;
    float tmp = 0.0f;
#pragma unroll
    for (int iter = 0; iter < 8; ++iter) {
        const int b = iter * 16 + (lane >> 1);
        const block_mxfp4 * bq4 = xr + b;
        const int * q8 = (const int *) y[b].qs + iqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int2 v = n28_lut16(n28_get_i32_b1(bq4->qs, iqs + l));
            sumi = __dp4a(v.x, q8[l + 0], sumi);
            sumi = __dp4a(v.y, q8[l + 4], sumi);
        }
        tmp += n28_e8m0_to_fp32(bq4->e) * 0.5f * __low2float(y[b].ds) * float(sumi);
    }
    tmp = n28_warp_sum(tmp);
    if (lane == 0) {
        dst[ch * N28_D_DIM + row] = tmp;
    }
}

// Shared exact column-sparse dp4a body for both GPU (SUB_W=8, 64 rows, 8 warps)
// and mapped-host (SUB_W=32, 256 rows, 16 warps).
// Bitwise identical to canonical vec_dot_mxfp4_q8_1 including NaN/Inf/-0.0f handling.
template <int NWARPS, int SUB_W, bool IS_GPU>
static __global__ void n28_k_wdown_col_exact_ptrs(
        const n28_exp_desc * __restrict__ descs,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst) {
    constexpr int ROW_TILE = SUB_W * 8;
    constexpr int SUBS_PER_W = 32 / SUB_W;
    const int ch = blockIdx.y;
    const n28_exp_desc d = descs[ch];
    if (!d.dn_is_col || (d.dn_is_gpu != (IS_GPU ? 1u : 0u))) return;

    const int tile_row0 = blockIdx.x * ROW_TILE;
    const int warp_id = threadIdx.y;
    const int lane = threadIdx.x;
    const int tid = warp_id * 32 + lane;
    const int sub_id = lane / SUB_W;
    const int sub_lane = lane & (SUB_W - 1);
    const int d_base = tile_row0 + sub_lane * 8;

    const uint8_t * exp_sc = (const uint8_t *) d.dn_ptr + d_base;
    const uint32_t * exp_cols_u32 = (const uint32_t *) ((const uint8_t *) d.dn_ptr + N28_SCALES_BYTES) + (d_base >> 3);
    const block_q8_1 * y = vy + ch * N28_N_BLK;

    __shared__ uint16_t s_m16[32][8];
    __shared__ float s_lane_acc[32][ROW_TILE];
    __shared__ int s_nonfin;

    if (tid == 0) s_nonfin = 0;
    __syncthreads();

    int my_nf = 0;
    for (int b = tid; b < N28_N_BLK; b += NWARPS * 32) {
        const float yd = __low2float(y[b].ds);
        if (!isfinite(yd) || (yd == 0.0f && signbit(yd))) {
            my_nf = 1;
        }
        uint16_t m0 = 0, m1 = 0;
        int pop = 0;
        n28_q8_nz_masks(y[b].qs, m0, m1, pop);
        (void) pop;
        const int b_mod = b & 15;
        const int iter = b >> 4;
        s_m16[b_mod * 2 + 0][iter] = m0;
        s_m16[b_mod * 2 + 1][iter] = m1;
    }
    if (my_nf) atomicExch(&s_nonfin, 1);
    __syncthreads();

    const int n_sub = NWARPS * SUBS_PER_W;
    const int global_sub = warp_id * SUBS_PER_W + sub_id;
    const int local_r_base = sub_lane * 8;
    const bool safe_skip = (s_nonfin == 0);

    for (int clane = global_sub; clane < 32; clane += n_sub) {
        const int b_mod = clane >> 1;
        const int h = clane & 1;
        const int r0 = h ? 8 : 0;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
        for (int iter = 0; iter < 8; ++iter) {
            uint32_t bits = s_m16[clane][iter];
            const int b = iter * 16 + b_mod;
            const block_q8_1 & yb = y[b];
            if (bits == 0 && safe_skip) {
                continue;
            }
            int32_t se0 = 0, se1 = 0, se2 = 0, se3 = 0;
            int32_t so0 = 0, so1 = 0, so2 = 0, so3 = 0;
            while (bits) {
                uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                int qpack = 0;
                const int b0 = __ffs(bits) - 1; bits &= bits - 1;
                const int l0 = (b0 < 8) ? (r0 + b0) : (r0 + 16 + (b0 - 8));
                p0 = IS_GPU ? __ldg(exp_cols_u32 + size_t((b << 5) + l0) * (N28_COL_B / 4))
                            : exp_cols_u32[size_t((b << 5) + l0) * (N28_COL_B / 4)];
                qpack |= int(uint8_t(yb.qs[l0]));
                if (bits) {
                    const int b1 = __ffs(bits) - 1; bits &= bits - 1;
                    const int l1 = (b1 < 8) ? (r0 + b1) : (r0 + 16 + (b1 - 8));
                    p1 = IS_GPU ? __ldg(exp_cols_u32 + size_t((b << 5) + l1) * (N28_COL_B / 4))
                                : exp_cols_u32[size_t((b << 5) + l1) * (N28_COL_B / 4)];
                    qpack |= int(uint8_t(yb.qs[l1])) << 8;
                    if (bits) {
                        const int b2 = __ffs(bits) - 1; bits &= bits - 1;
                        const int l2 = (b2 < 8) ? (r0 + b2) : (r0 + 16 + (b2 - 8));
                        p2 = IS_GPU ? __ldg(exp_cols_u32 + size_t((b << 5) + l2) * (N28_COL_B / 4))
                                    : exp_cols_u32[size_t((b << 5) + l2) * (N28_COL_B / 4)];
                        qpack |= int(uint8_t(yb.qs[l2])) << 16;
                        if (bits) {
                            const int b3 = __ffs(bits) - 1; bits &= bits - 1;
                            const int l3 = (b3 < 8) ? (r0 + b3) : (r0 + 16 + (b3 - 8));
                            p3 = IS_GPU ? __ldg(exp_cols_u32 + size_t((b << 5) + l3) * (N28_COL_B / 4))
                                        : exp_cols_u32[size_t((b << 5) + l3) * (N28_COL_B / 4)];
                            qpack |= int(uint8_t(yb.qs[l3])) << 24;
                        }
                    }
                }
                const int2 v0 = n28_lut16((int) p0);
                const int2 v1 = n28_lut16((int) p1);
                const int2 v2 = n28_lut16((int) p2);
                const int2 v3 = n28_lut16((int) p3);
                int e0, e1, e2, e3, o0, o1, o2, o3;
                n28_t4x4((uint32_t) v0.x, (uint32_t) v1.x, (uint32_t) v2.x, (uint32_t) v3.x, e0, e1, e2, e3);
                n28_t4x4((uint32_t) v0.y, (uint32_t) v1.y, (uint32_t) v2.y, (uint32_t) v3.y, o0, o1, o2, o3);
                se0 = __dp4a(e0, qpack, se0); se1 = __dp4a(e1, qpack, se1);
                se2 = __dp4a(e2, qpack, se2); se3 = __dp4a(e3, qpack, se3);
                so0 = __dp4a(o0, qpack, so0); so1 = __dp4a(o1, qpack, so1);
                so2 = __dp4a(o2, qpack, so2); so3 = __dp4a(o3, qpack, so3);
            }
            const uint64_t sc8 = IS_GPU ? __ldg((const uint64_t *) (exp_sc + size_t(b) * N28_D_DIM))
                                        : *(const uint64_t *) (exp_sc + size_t(b) * N28_D_DIM);
            const float yd = 0.5f * __low2float(yb.ds);
            acc[0] += n28_e8m0_to_fp32(uint8_t(sc8 >>  0)) * yd * float(se0);
            acc[1] += n28_e8m0_to_fp32(uint8_t(sc8 >>  8)) * yd * float(so0);
            acc[2] += n28_e8m0_to_fp32(uint8_t(sc8 >> 16)) * yd * float(se1);
            acc[3] += n28_e8m0_to_fp32(uint8_t(sc8 >> 24)) * yd * float(so1);
            acc[4] += n28_e8m0_to_fp32(uint8_t(sc8 >> 32)) * yd * float(se2);
            acc[5] += n28_e8m0_to_fp32(uint8_t(sc8 >> 40)) * yd * float(so2);
            acc[6] += n28_e8m0_to_fp32(uint8_t(sc8 >> 48)) * yd * float(se3);
            acc[7] += n28_e8m0_to_fp32(uint8_t(sc8 >> 56)) * yd * float(so3);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_lane_acc[clane][local_r_base + r] = acc[r];
        }
    }
    __syncthreads();

    for (int row_l = warp_id; row_l < ROW_TILE; row_l += NWARPS) {
        float v = n28_warp_sum(s_lane_acc[lane][row_l]);
        if (lane == 0) {
            dst[ch * N28_D_DIM + tile_row0 + row_l] = v;
        }
    }
}

// Fast lossless raw -> (scales_col, cols) conversion kernel (1,671,168 B exact in/out).
static __global__ void n28_k_raw_to_col(
        const block_mxfp4 * __restrict__ raw,
        uint8_t * __restrict__ col_dst) {
    const int b = blockIdx.x;
    const int d0 = blockIdx.y * 32;
    const int lane = threadIdx.x;

    uint8_t * scales_col = col_dst;
    uint8_t * cols = col_dst + N28_SCALES_BYTES;

    __shared__ uint8_t s_qs[32][16];
    const block_mxfp4 & blk = raw[size_t(d0 + lane) * N28_N_BLK + b];
    scales_col[size_t(b) * N28_D_DIM + d0 + lane] = blk.e;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        s_qs[lane][i] = blk.qs[i];
    }
    __syncthreads();

    const int qs_idx = lane & 15;
    const int shift = (lane < 16) ? 0 : 4;
    const int f = (b << 5) + lane;
    uint8_t * dst = cols + size_t(f) * N28_COL_B + (d0 >> 1);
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
    *(uint4 *) dst = make_uint4(out4[0], out4[1], out4[2], out4[3]);
}

static __global__ void n28_k_col_to_raw(
        const uint8_t * __restrict__ col_src,
        block_mxfp4 * __restrict__ raw) {
    const int b = blockIdx.x;
    const int d0 = blockIdx.y * 32;
    const int lane = threadIdx.x;

    const uint8_t * scales_col = col_src;
    const uint8_t * cols = col_src + N28_SCALES_BYTES;

    __shared__ uint8_t s_col[32][16];
    const int f = (b << 5) + lane;
    const uint4 in4 = *(const uint4 *) (cols + size_t(f) * N28_COL_B + (d0 >> 1));
    uint32_t * sc32 = (uint32_t *) s_col[lane];
    sc32[0] = in4.x; sc32[1] = in4.y; sc32[2] = in4.z; sc32[3] = in4.w;
    __syncthreads();

    block_mxfp4 out;
    out.e = scales_col[size_t(b) * N28_D_DIM + d0 + lane];
    const int d_byte = lane >> 1;
    const int d_shift = (lane & 1) ? 4 : 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint8_t lo = (s_col[i][d_byte] >> d_shift) & 0x0fu;
        const uint8_t hi = (s_col[i + 16][d_byte] >> d_shift) & 0x0fu;
        out.qs[i] = uint8_t(lo | (hi << 4));
    }
    raw[size_t(d0 + lane) * N28_N_BLK + b] = out;
}
