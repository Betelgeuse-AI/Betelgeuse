#include "mmvq.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"
#include "n28-sparse.cuh"
#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "n29.cuh"

static __device__ __forceinline__ float n35_dot(const void * bank, const block_q8_1 * y, int slot, int i, int iqs, bool up) {
    const uint8_t * data = (const uint8_t *) bank + size_t(slot) * 98304 * sizeof(block_mxfp4);
    const int2 codes = ((const int2 *) data)[2 * i + iqs / 2];
    const uint8_t e = n35_exponent(data + ggml_cuda_n29::codes, i, up);
    const int * q8 = (const int *) y->qs + iqs;
    const int2 a = get_int_from_table_16(codes.x, kvalues_mxfp4);
    const int2 b = get_int_from_table_16(codes.y, kvalues_mxfp4);
    int sumi = ggml_cuda_dp4a(a.x, q8[0], 0);
    sumi = ggml_cuda_dp4a(a.y, q8[4], sumi);
    sumi = ggml_cuda_dp4a(b.x, q8[1], sumi);
    sumi = ggml_cuda_dp4a(b.y, q8[5], sumi);
    const float d = ggml_cuda_e8m0_to_fp32(e) * 0.5f * __low2float(y->ds);
    return d * sumi;
}

static __device__ __forceinline__ float n35_up_sum(const void * bank, const block_q8_1 * activation, int slot, int row, int lane) {
    constexpr int width = ggml_cuda_get_physical_warp_size() / 2;
    const int i = lane / 2;
    const int iqs = 2 * (lane & 1);
    float sum = 0.0f;
    if (slot >= 0) {
        // Match the MMVQ inter-warp add before its first XOR shuffle. Do not contract these products into FMAs.
        const float a = n35_dot(bank, activation + i, slot, row * 24 + i, iqs, true);
        const float b = n35_dot(bank, activation + i + 16, slot, row * 24 + i + 16, iqs, true);
        const float c = n35_dot(bank, activation + i + 8, slot, row * 24 + i + 8, iqs, true);
        sum = warp_reduce_sum<width>(__fadd_rn(__fadd_rn(a, b), c));
    }
    return sum;
}

static __global__ void n35_up_mv(const void * bank, const block_q8_1 * activation, const int32_t * ids, float * dst) {
    constexpr int width = ggml_cuda_get_physical_warp_size() / 2;
    const int rank = blockIdx.y;
    const int slot = ids[rank];
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / width;
    const int lane = threadIdx.x % width;
    const float sum = n35_up_sum(bank, activation, slot, row, lane);
    if (lane == 0) {
        dst[rank * 4096 + row] = sum;
    }
}

struct n35_jobs {
    int32_t slots[10];
};

struct n35_scratch {
    block_q8_1 x[32];
    float hidden[10 * 4096];
    block_q8_1 y[10 * 128];
};

static __global__ void n35_group_up(const void * bank, const block_q8_1 * activation, n35_jobs jobs, float * dst) {
    constexpr int width = ggml_cuda_get_physical_warp_size() / 2;
    const int rank = blockIdx.y;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / width;
    const int lane = threadIdx.x % width;
    const float sum = n35_up_sum(bank, activation, jobs.slots[rank], row, lane);
    if (lane == 0) {
        const float r = fmaxf(tanhf(sum * (1.0f / 16.0f)) * 16.0f, 0.0f);
        dst[rank * 4096 + row] = r * r;
    }
}

static __global__ void n35_group_down(const void * bank, const block_q8_1 * activation, n35_jobs jobs, float * dst) {
    constexpr int width = ggml_cuda_get_physical_warp_size();
    __shared__ float partial[3][width];
    const int rank = blockIdx.y;
    const int slot = jobs.slots[rank];
    const int row = blockIdx.x;
    const int lane = threadIdx.x % width;
    const int warp = threadIdx.x / width;
    const int i = threadIdx.x / 2;
    const int iqs = 2 * (lane & 1);
    float sum = 0.0f;
    if (slot >= 0) {
        activation += rank * 128;
        sum = n35_dot(bank, activation + i, slot, row * 128 + i, iqs, false);
        sum += n35_dot(bank, activation + i + 64, slot, row * 128 + i + 64, iqs, false);
        if (warp != 0) {
            partial[warp - 1][lane] = sum;
        }
        __syncthreads();
        if (warp != 0) {
            return;
        }
        sum += partial[0][lane];
        sum += partial[1][lane];
        sum += partial[2][lane];
        sum = warp_reduce_sum<width>(sum);
    }
    if (threadIdx.x == 0) {
        dst[slot * 768 + row] = sum;
    }
}

static __device__ __forceinline__ int2 n35_lut16_fast(uint32_t x) {
    static constexpr uint32_t lut0 = 0x03020100u;
    static constexpr uint32_t lut1 = 0x0c080604u;
    static constexpr uint32_t nlut0 = 0xfdfeff00u;
    static constexpr uint32_t nlut1 = 0xf4f8fafcu;
    auto map4 = [](uint32_t v) -> int {
        const uint32_t sel = (v & 7u) | (((v >> 8) & 7u) << 4) | (((v >> 16) & 7u) << 8) | (((v >> 24) & 7u) << 12);
        const uint32_t pos = __byte_perm(lut0, lut1, sel);
        const uint32_t neg = __byte_perm(nlut0, nlut1, sel);
        const uint32_t m = __vcmpne4(v & 0x08080808u, 0u);
        return int((pos & ~m) | (neg & m));
    };
    return make_int2(map4(x & 0x0f0f0f0fu), map4((x >> 4) & 0x0f0f0f0fu));
}

static __device__ __forceinline__ void n35_t4x4(int a, int b, int c, int d, int & o0, int & o1, int & o2, int & o3) {
    const int t0 = __byte_perm(a, b, 0x5140);
    const int t1 = __byte_perm(a, b, 0x7362);
    const int t2 = __byte_perm(c, d, 0x5140);
    const int t3 = __byte_perm(c, d, 0x7362);
    o0 = __byte_perm(t0, t2, 0x5410);
    o1 = __byte_perm(t0, t2, 0x7632);
    o2 = __byte_perm(t1, t3, 0x5410);
    o3 = __byte_perm(t1, t3, 0x7632);
}

// Exact lossless 128B-sector sparse DP4A W_down (skip zero Q8 activations; exact 1e-7 parity vs dense).
template<int WARPS_CTA, bool SCATTER, bool USE_IDS>
static __global__ void n35_sparse_down_dp4a(const uint8_t * __restrict__ col_bank,
                                            const block_q8_1 * __restrict__ activation,
                                            n35_jobs jobs,
                                            const int32_t * __restrict__ ids,
                                            int rank_base,
                                            float * __restrict__ dst) {
    const int rank = blockIdx.y;
    const int slot = USE_IDS ? ids[rank] : jobs.slots[rank];
    const int sec = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = sec * 256 + lane * 8;
    const int dst_row = (SCATTER ? slot : rank) * 768 + row0;

    if (slot < 0) {
        if (!SCATTER && warp == 0) {
            reinterpret_cast<float4 *>(dst + dst_row)[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            reinterpret_cast<float4 *>(dst + dst_row)[1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }

    const uint32_t * codes = reinterpret_cast<const uint32_t *>(col_bank + size_t(slot) * N35_COL_BYTES);
    const uint8_t * scales = col_bank + size_t(slot) * N35_COL_BYTES + 1572864u;
    const block_q8_1 * y = activation + (rank_base + rank) * 128;

    float facc[8] = {};
    for (int b = warp; b < 128; b += WARPS_CTA) {
        const float yd = __low2float(y[b].ds);
        const bool nonfin = !isfinite(yd) || signbit(yd);
        const int8_t qv = y[b].qs[lane];
        unsigned m = __ballot_sync(0xffffffffu, (qv != 0) || nonfin);
        if (m == 0u) continue;
        int iacc[8] = {};
        const uint32_t * bcodes = codes + b * 32 * 96 + sec * 32 + lane;
        while (m) {
            const int l0 = __ffs(m) - 1; m &= m - 1;
            const int l1 = m ? (__ffs(m) - 1) : -1; if (l1 >= 0) m &= m - 1;
            const int l2 = m ? (__ffs(m) - 1) : -1; if (l2 >= 0) m &= m - 1;
            const int l3 = m ? (__ffs(m) - 1) : -1; if (l3 >= 0) m &= m - 1;
            const int q0 = __shfl_sync(0xffffffffu, int(uint8_t(qv)), l0);
            const int q1 = l1 >= 0 ? __shfl_sync(0xffffffffu, int(uint8_t(qv)), l1) : 0;
            const int q2 = l2 >= 0 ? __shfl_sync(0xffffffffu, int(uint8_t(qv)), l2) : 0;
            const int q3 = l3 >= 0 ? __shfl_sync(0xffffffffu, int(uint8_t(qv)), l3) : 0;
            const int q4 = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            const int2 w0 = n35_lut16_fast(__ldg(bcodes + l0 * 96));
            const int2 w1 = l1 >= 0 ? n35_lut16_fast(__ldg(bcodes + l1 * 96)) : make_int2(0, 0);
            const int2 w2 = l2 >= 0 ? n35_lut16_fast(__ldg(bcodes + l2 * 96)) : make_int2(0, 0);
            const int2 w3 = l3 >= 0 ? n35_lut16_fast(__ldg(bcodes + l3 * 96)) : make_int2(0, 0);
            int r0, r2, r4, r6, r1, r3, r5, r7;
            n35_t4x4(w0.x, w1.x, w2.x, w3.x, r0, r2, r4, r6);
            n35_t4x4(w0.y, w1.y, w2.y, w3.y, r1, r3, r5, r7);
            iacc[0] = __dp4a(r0, q4, iacc[0]);
            iacc[1] = __dp4a(r1, q4, iacc[1]);
            iacc[2] = __dp4a(r2, q4, iacc[2]);
            iacc[3] = __dp4a(r3, q4, iacc[3]);
            iacc[4] = __dp4a(r4, q4, iacc[4]);
            iacc[5] = __dp4a(r5, q4, iacc[5]);
            iacc[6] = __dp4a(r6, q4, iacc[6]);
            iacc[7] = __dp4a(r7, q4, iacc[7]);
        }
        const uint8_t * sb = scales + b * 768 + row0;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            facc[r] = fmaf(float(iacc[r]), ggml_cuda_e8m0_to_fp32(__ldg(sb + r)) * 0.5f * yd, facc[r]);
        }
    }

    __shared__ float sm[WARPS_CTA][256];
#pragma unroll
    for (int r = 0; r < 8; ++r) sm[warp][lane * 8 + r] = facc[r];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int w = 1; w < WARPS_CTA; ++w) {
#pragma unroll
            for (int r = 0; r < 8; ++r) facc[r] += sm[w][lane * 8 + r];
        }
        reinterpret_cast<float4 *>(dst + dst_row)[0] = make_float4(facc[0], facc[1], facc[2], facc[3]);
        reinterpret_cast<float4 *>(dst + dst_row)[1] = make_float4(facc[4], facc[5], facc[6], facc[7]);
    }
}

extern "C" void ggml_cuda_n35_issue_ex(void * stream, const void * up, const void * down, const float * input, float * out, void * temp, int count, const int32_t * slots, int mode, int rank_base) {
    static_assert(sizeof(n35_scratch) <= 256 * 1024);
    auto * buf = static_cast<n35_scratch *>(temp);
    auto st = static_cast<cudaStream_t>(stream);
    GGML_ASSERT(count > 0 && count <= 10 && rank_base >= 0 && rank_base + count <= 10);
    n35_jobs jobs{};
    std::copy_n(slots, count, jobs.slots);
    const bool sparse_down = (mode & 1) != 0;
    const bool up_only     = (mode & 2) != 0;
    const bool down_only   = (mode & 4) != 0;
    if (input) {
        quantize_row_q8_1_cuda(input, GGML_TYPE_F32, buf->x, 768, 768, 768, 768, 1024, 1, 1, 1, st);
    }
    if (!down_only) {
        n35_group_up<<<dim3(512, count), 128, 0, st>>>(up, buf->x, jobs, buf->hidden + rank_base * 4096);
        quantize_row_q8_1_cuda(buf->hidden + rank_base * 4096, GGML_TYPE_F32, buf->y + rank_base * 128, 4096, 4096, count * 4096, count * 4096, 4096, count, 1, 1, st);
    }
    if (!up_only) {
        if (sparse_down) {
            n35_sparse_down_dp4a<16, true, false><<<dim3(3, count), 512, 0, st>>>((const uint8_t *) down, buf->y, jobs, nullptr, rank_base, out);
        } else {
            n35_group_down<<<dim3(768, count), 128, 0, st>>>(down, buf->y + rank_base * 128, jobs, out);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

extern "C" void ggml_cuda_n35_issue(void * stream, const void * up, const void * down, const float * input, float * out, void * temp, int count, const int32_t * slots) {
    ggml_cuda_n35_issue_ex(stream, up, down, input, out, temp, count, slots, 0, 0);
}

struct n35_group_ws {
    int32_t n_groups;
    int32_t g_slot[160];
    int32_t g_off[161];
    int32_t pair_tok[160];
    int32_t pair_ch[160];
};

static __global__ void n35_group_ids_kernel(
        const int32_t * __restrict__ ids, int32_t ids_stride, int32_t n_tok, n35_group_ws * __restrict__ ws) {
    __shared__ int16_t bhead[512];
    __shared__ int16_t bnext[160];
    __shared__ int16_t g_head[160];
    __shared__ int16_t g_tail[160];
    __shared__ int16_t p_next[160];
    __shared__ int32_t g_slot_s[160];
    const int lane = threadIdx.x;
    for (int i = lane; i < 512; i += 32) {
        bhead[i] = -1;
    }
    __syncwarp();
    if (lane != 0) {
        return;
    }
    int n_g = 0;
    int neg_head = -1, neg_tail = -1;
    const int m = n_tok * 10;
    for (int p = 0; p < m; ++p) {
        const int tok = p / 10;
        const int ch  = p - tok * 10;
        const int32_t slot = ids[tok * ids_stride + ch];
        p_next[p] = -1;
        if (slot < 0) {
            if (neg_head < 0) {
                neg_head = neg_tail = p;
            } else {
                p_next[neg_tail] = (int16_t) p;
                neg_tail = p;
            }
            continue;
        }
        const uint32_t h = (uint32_t(slot) * 2654435761u) & 511u;
        int g = bhead[h];
        while (g >= 0 && g_slot_s[g] != slot) {
            g = bnext[g];
        }
        if (g < 0) {
            g = n_g++;
            g_slot_s[g] = slot;
            g_head[g] = g_tail[g] = (int16_t) p;
            bnext[g] = bhead[h];
            bhead[h] = (int16_t) g;
        } else {
            p_next[g_tail[g]] = (int16_t) p;
            g_tail[g] = (int16_t) p;
        }
    }
    int out = 0;
    for (int g = 0; g < n_g; ++g) {
        ws->g_slot[g] = g_slot_s[g];
        ws->g_off[g] = out;
        for (int p = g_head[g]; p >= 0; p = p_next[p]) {
            const int tok = p / 10;
            ws->pair_tok[out] = tok;
            ws->pair_ch[out]  = p - tok * 10;
            ++out;
        }
    }
    if (neg_head >= 0) {
        ws->g_slot[n_g] = -1;
        ws->g_off[n_g] = out;
        for (int p = neg_head; p >= 0; p = p_next[p]) {
            const int tok = p / 10;
            ws->pair_tok[out] = tok;
            ws->pair_ch[out]  = p - tok * 10;
            ++out;
        }
        ++n_g;
    }
    ws->g_off[n_g] = out;
    ws->n_groups = n_g;
}

template <bool UP, int NWARPS = 4, int TILE = 8>
static __global__ __launch_bounds__(NWARPS * 32) void n35_grouped_mxfp4_kernel(
        const void * __restrict__ bank, const block_q8_1 * __restrict__ q8,
        const n35_group_ws * __restrict__ ws, float * __restrict__ dst,
        int32_t stride_ch_y, int32_t stride_col_y, int32_t stride_ch_dst, int32_t stride_col_dst) {
    const int g = blockIdx.y;
    if (g >= ws->n_groups) {
        return;
    }
    const int lane = threadIdx.x;
    const int row  = blockIdx.x * NWARPS + threadIdx.y;
    const int32_t slot = ws->g_slot[g];
    const int beg = ws->g_off[g];
    const int end = ws->g_off[g + 1];
    const int cnt = end - beg;
    if (slot < 0) {
        if (lane == 0) {
            for (int c = 0; c < cnt; ++c) {
                const int tok = ws->pair_tok[beg + c];
                const int ch  = ws->pair_ch[beg + c];
                dst[size_t(tok) * stride_col_dst + size_t(ch) * stride_ch_dst + row] = 0.0f;
            }
        }
        return;
    }
    static_assert(sizeof(block_mxfp4) == 17);
    const uint8_t * data  = (const uint8_t *) bank + size_t(slot) * 98304 * sizeof(block_mxfp4);
    const uint8_t * scale = data + ggml_cuda_n29::codes;
    const uint4 * codes_p = (const uint4 *) data;
    constexpr int NB = UP ? 24 : 128;

    for (int c0 = 0; c0 < cnt; c0 += TILE) {
        const int tn = min(TILE, cnt - c0);
        int32_t y_off[TILE];
        int32_t d_off[TILE];
        float acc[TILE];
#pragma unroll
        for (int c = 0; c < TILE; ++c) {
            acc[c] = 0.0f;
            if (c < tn) {
                const int tok = ws->pair_tok[beg + c0 + c];
                const int ch  = ws->pair_ch[beg + c0 + c];
                y_off[c] = tok * stride_col_y + (UP ? 0 : ch * stride_ch_y);
                d_off[c] = tok * stride_col_dst + ch * stride_ch_dst + row;
            } else {
                y_off[c] = 0;
                d_off[c] = 0;
            }
        }
        for (int kbx = lane; kbx < NB; kbx += 32) {
            const int bi = row * NB + kbx;
            const uint4 cv = codes_p[bi];
            const uint8_t e = n35_exponent(scale, bi, UP);
            const float dw = ggml_cuda_e8m0_to_fp32(e) * 0.5f;
            const int2 a0 = get_int_from_table_16((int) cv.x, kvalues_mxfp4);
            const int2 b0 = get_int_from_table_16((int) cv.y, kvalues_mxfp4);
            const int2 a1 = get_int_from_table_16((int) cv.z, kvalues_mxfp4);
            const int2 b1 = get_int_from_table_16((int) cv.w, kvalues_mxfp4);
#pragma unroll
            for (int c = 0; c < TILE; ++c) {
                if (c < tn) {
                    const block_q8_1 * y = q8 + y_off[c] + kbx;
                    const int * q = (const int *) y->qs;
                    int sumi = ggml_cuda_dp4a(a0.x, q[0], 0);
                    sumi = ggml_cuda_dp4a(a0.y, q[4], sumi);
                    sumi = ggml_cuda_dp4a(b0.x, q[1], sumi);
                    sumi = ggml_cuda_dp4a(b0.y, q[5], sumi);
                    sumi = ggml_cuda_dp4a(a1.x, q[2], sumi);
                    sumi = ggml_cuda_dp4a(a1.y, q[6], sumi);
                    sumi = ggml_cuda_dp4a(b1.x, q[3], sumi);
                    sumi = ggml_cuda_dp4a(b1.y, q[7], sumi);
                    acc[c] += (dw * __low2float(y->ds)) * float(sumi);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < TILE; ++c) {
            if (c < tn) {
                const float s = warp_reduce_sum<32>(acc[c]);
                if (lane == 0) {
                    dst[d_off[c]] = s;
                }
            }
        }
    }
}

static bool n35_mt_env_enabled() {
    static const bool on = []() {
        const char * e = getenv("BEL_NEMO_N35_MT");
        return !e || atoi(e) != 0;
    }();
    return on;
}

bool ggml_cuda_n35_mt_supported(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    if (!n35_mt_env_enabled() || n35_sparse_down_flag.load() || !src0 || !src1 || !ids || !dst) {
        return false;
    }
    const void * up = n35_up_bank.load();
    if (!up || (src0->data != up && src0->data != n29_bank.load())) {
        return false;
    }
    if (src0->type != GGML_TYPE_MXFP4 || dst->type != GGML_TYPE_F32 ||
            (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
            ids->type != GGML_TYPE_I32) {
        return false;
    }
    const bool is_up = (src0->data == up);
    const int64_t ne2 = dst->ne[2];
    if (ne2 < 2 || ne2 > 16 || ids->ne[0] != 10 || ids->ne[1] != ne2 || dst->ne[1] != 10 ||
            src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1 || src1->ne[2] != ne2 ||
            ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }
    if (src0->nb[2] / ggml_type_size(src0->type) != 98304) {
        return false;
    }
    return is_up
        ? (src0->ne[0] == 768 && src0->ne[1] == 4096 && src1->ne[0] == 768 && src1->ne[1] == 1 && dst->ne[0] == 4096)
        : (src0->ne[0] == 4096 && src0->ne[1] == 768 && src1->ne[0] == 4096 && src1->ne[1] == 10 && dst->ne[0] == 768);
}

void ggml_cuda_n35_mt_mul_mat_id(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    const bool is_up = (src0->data == n35_up_bank.load());
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), ne13 * ne12 * ne11 * ne10_padded * sizeof(block_q8_1) / QK8_1);
    quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10,
            src1->nb[1] / ts_src1, src1->nb[2] / ts_src1, src1->nb[3] / ts_src1,
            ne10_padded, ne11, ne12, ne13, stream);

    ggml_cuda_pool_alloc<n35_group_ws> ws(ctx.pool(), 1);
    const int32_t ids_stride = (int32_t) (ids->nb[1] / sizeof(int32_t));
    const int32_t n_tok = (int32_t) dst->ne[2];
    n35_group_ids_kernel<<<1, 32, 0, stream>>>((const int32_t *) ids->data, ids_stride, n_tok, ws.get());

    const int32_t s11 = (int32_t) (ne10_padded / QK8_1);
    const int32_t s12 = (int32_t) (ne11 * s11);
    const int32_t s1  = (int32_t) (dst->nb[1] / ts_dst);
    const int32_t s2  = (int32_t) (dst->nb[2] / ts_dst);
    const int32_t max_g = n_tok * 10;
    const dim3 block(32, 4);
    if (is_up) {
        const dim3 grid(4096 / 4, max_g);
        n35_grouped_mxfp4_kernel<true, 4, 8><<<grid, block, 0, stream>>>(
            src0->data, (const block_q8_1 *) src1_q8_1.get(), ws.get(), (float *) dst->data,
            s11, s12, s1, s2);
    } else {
        const dim3 grid(768 / 4, max_g);
        n35_grouped_mxfp4_kernel<false, 4, 8><<<grid, block, 0, stream>>>(
            src0->data, (const block_q8_1 *) src1_q8_1.get(), ws.get(), (float *) dst->data,
            s11, s12, s1, s2);
    }
}
#endif

#include <atomic>
#include <cstdint>
#include <type_traits>

static std::atomic<const n28_exp_desc *> g_n28_descs{nullptr};
static std::atomic<uint32_t> g_n28_flags{0};

extern "C" void ggml_cuda_n28_set_descs(const void * d_descs, uint32_t flags);
extern "C" void ggml_cuda_n28_raw_to_col(const void * raw_src, void * col_dst, void * stream_void);
extern "C" void ggml_cuda_n28_col_to_raw(const void * col_src, void * raw_dst, void * stream_void);

extern "C" void ggml_cuda_n28_set_descs(const void * d_descs, uint32_t flags) {
    g_n28_descs.store((const n28_exp_desc *) d_descs, std::memory_order_release);
    g_n28_flags.store(flags, std::memory_order_release);
}

extern "C" void ggml_cuda_n28_raw_to_col(const void * raw_src, void * col_dst, void * stream_void) {
    cudaStream_t stream = (cudaStream_t) stream_void;
    n28_k_raw_to_col<<<dim3(N28_N_BLK, N28_D_DIM / 32), 32, 0, stream>>>(
        (const block_mxfp4 *) raw_src, (uint8_t *) col_dst);
}

extern "C" void ggml_cuda_n28_col_to_raw(const void * col_src, void * raw_dst, void * stream_void) {
    cudaStream_t stream = (cudaStream_t) stream_void;
    n28_k_col_to_raw<<<dim3(N28_N_BLK, N28_D_DIM / 32), 32, 0, stream>>>(
        (const uint8_t *) col_src, (block_mxfp4 *) raw_dst);
}

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_FQ4_G256: return vec_dot_fq4_g256_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_FQ4_G256: return VDR_FQ4_G256_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2) || defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 0; // Q3.23: few-row MMQ from ncols=1 (fused path coherent in server); ncols 2..6 blocked by guard in mmq-few.cu (few kernel corrupts UP there, bench-diverge vs CPU)
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    if (type == GGML_TYPE_IQ3_S) {
        static const int ov = []() { const char * e = getenv("GSQ_IQ3S_MAXBATCH"); return e ? atoi(e) : -1; }();
        if (ov >= 0) {
            return ov;
        }
    }
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_K:
                return ne11 <= 7;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_FQ4_G256:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, bool compact = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    const uint32_t sample_dst = blockIdx.z;

    ggml_cuda_pdl_sync();
    if (!shared_expert && ncols_dst == 1 && ids) {
        const int32_t id_x = ids[channel_dst];
        if (id_x < 0) {
            if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block &&
                (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
                dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x] = 0.0f;
            }
            return;
        }
        channel_x = (uint32_t) id_x;
    } else {
        channel_x = shared_expert ? 0 : fastdiv(channel_dst, channel_ratio);
    }
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                if constexpr (compact) {
                    tmp[j][i] += n35_dot(vx, &y[kby], channel_x, (row0 + i)*stride_row_x + kbx, kqs, ncols_x == 768);
                } else
#endif
                {
                    tmp[j][i] += vec_dot_q_cuda(vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }

            tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }

            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < stride_col_dst)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    result += x_biases[j];
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block, bool has_fusion = false>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int32_t id_x = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    if (id_x < 0) {
        ggml_cuda_pdl_lc();
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    const uint32_t channel_x = (uint32_t) id_x;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

// Sparse-ID MoE kernel for MoE cache fill lookups: packs active (slot, token) pairs per block across 8 warps.
template <ggml_type type, int c_rows_per_block, bool has_fusion = false>
__launch_bounds__(8 * 32, 1)
static __global__ void mul_mat_vec_q_moe_sparse(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t nchannels_dst, const uint3 nchannels_dst_fd, const uint32_t ncols_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = 32;
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        x_scale    = (const float *) fusion.x_scale;
        gate_scale = (const float *) fusion.gate_scale;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
    }

    const int row0 = c_rows_per_block * blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    __shared__ uint8_t  s_ch[64];
    __shared__ uint8_t  s_tok[64];
    __shared__ int32_t  s_id[64];
    __shared__ uint32_t s_inact_lo;
    __shared__ uint32_t s_inact_hi;
    __shared__ int      s_count;

    const uint32_t total_pairs = nchannels_dst * ncols_dst;

    ggml_cuda_pdl_sync();
    if (threadIdx.y == 0) {
        const uint32_t p0 = threadIdx.x;
        const uint32_t p1 = threadIdx.x + 32;
        const uint32_t tok0 = fastdiv(p0, nchannels_dst_fd);
        const uint32_t ch0  = p0 - tok0 * nchannels_dst;
        const uint32_t tok1 = fastdiv(p1, nchannels_dst_fd);
        const uint32_t ch1  = p1 - tok1 * nchannels_dst;
        const int32_t id0 = p0 < total_pairs ? ids[ch0 + tok0 * ids_stride] : -1;
        const int32_t id1 = p1 < total_pairs ? ids[ch1 + tok1 * ids_stride] : -1;
        const uint32_t m0 = __ballot_sync(0xffffffffu, id0 >= 0);
        const uint32_t m1 = __ballot_sync(0xffffffffu, id1 >= 0);
        const int c0 = __popc(m0);
        const int c1 = __popc(m1);
        if (id0 >= 0) {
            const int idx = __popc(m0 & ((1u << threadIdx.x) - 1));
            s_ch[idx]  = (uint8_t) ch0;
            s_tok[idx] = (uint8_t) tok0;
            s_id[idx]  = id0;
        }
        if (id1 >= 0) {
            const int idx = c0 + __popc(m1 & ((1u << threadIdx.x) - 1));
            s_ch[idx]  = (uint8_t) ch1;
            s_tok[idx] = (uint8_t) tok1;
            s_id[idx]  = id1;
        }
        if (threadIdx.x == 0) {
            s_count = c0 + c1;
            const uint32_t v0 = total_pairs >= 32 ? 0xffffffffu : ((1u << total_pairs) - 1u);
            const uint32_t v1 = total_pairs > 32 ? (total_pairs == 64 ? 0xffffffffu : ((1u << (total_pairs - 32)) - 1u)) : 0u;
            s_inact_lo = (~m0) & v0;
            s_inact_hi = (~m1) & v1;
        }
    }
    __syncthreads();
    ggml_cuda_pdl_lc();

    const uint32_t tid = threadIdx.y * warp_size + threadIdx.x;
    if (tid < total_pairs) {
        const bool is_inact = (tid < 32) ? ((s_inact_lo >> tid) & 1u) : ((s_inact_hi >> (tid - 32)) & 1u);
        if (is_inact) {
            const uint32_t tok = fastdiv(tid, nchannels_dst_fd);
            const uint32_t ch  = tid - tok * nchannels_dst;
#pragma unroll
            for (int r = 0; r < c_rows_per_block; ++r) {
                if (c_rows_per_block == 1 || uint32_t(row0 + r) < nrows_x) {
                    dst[ch * stride_channel_dst + tok * stride_col_dst + row0 + r] = 0.0f;
                }
            }
        }
    }

    const int n_active = s_count;
    for (int idx = threadIdx.y; idx < n_active; idx += blockDim.y) {
        const uint32_t channel_dst = s_ch[idx];
        const uint32_t token_idx   = s_tok[idx];
        const uint32_t channel_x   = (uint32_t) s_id[idx];
        const uint32_t channel_y   = fastmodulo(channel_dst, nchannels_y);

        const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
        const int kbx_offset = channel_x*stride_channel_x + row0*stride_row_x;

        float tmp[c_rows_per_block] = {0.0f};
        float tmp_gate[c_rows_per_block] = {0.0f};

        for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp_gate[i]) : warp_reduce_sum<warp_size>(tmp_gate[i]);
                }
            }
        }

        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            float result = tmp[threadIdx.x];
            if constexpr (has_fusion) {
                const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (x_scale) {
                        result *= x_scale[channel_x];
                    }
                }
                if (x_bias) {
                    result += x_bias[bias_idx];
                }
                if (use_gate) {
                    float gate_value = tmp_gate[threadIdx.x];
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        if (gate_scale) {
                            gate_value *= gate_scale[channel_x];
                        }
                    }
                    if (gate_bias) {
                        gate_value += gate_bias[bias_idx];
                    }
                    switch (active_glu) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                            break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                            break;
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

template <ggml_type type>
static void mul_mat_vec_q_moe_sparse_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int nchannels_dst, cudaStream_t stream) {
    constexpr int rows_per_block = 2;
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, 1);
    const dim3 block_dims(32, 8);
    const uint3 nchannels_dst_fd = init_fastdiv_values(nchannels_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if (has_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_sparse<type, rows_per_block, true>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            nchannels_dst, nchannels_dst_fd, ncols_dst, ids_stride);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_sparse<type, rows_per_block, false>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            nchannels_dst, nchannels_dst_fd, ncols_dst, ids_stride);
    }
}

static bool mul_mat_vec_q_moe_sparse_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int ids_stride, cudaStream_t stream) {
    const uint3 nchannels_y_fd = init_fastdiv_values(nchannels_y);
    switch (type_x) {
        case GGML_TYPE_Q4_0:    mul_mat_vec_q_moe_sparse_launch<GGML_TYPE_Q4_0>   (vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, nchannels_dst, stream); return true;
        case GGML_TYPE_Q4_1:    mul_mat_vec_q_moe_sparse_launch<GGML_TYPE_Q4_1>   (vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, nchannels_dst, stream); return true;
        case GGML_TYPE_Q5_0:    mul_mat_vec_q_moe_sparse_launch<GGML_TYPE_Q5_0>   (vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, nchannels_dst, stream); return true;
        case GGML_TYPE_Q5_1:    mul_mat_vec_q_moe_sparse_launch<GGML_TYPE_Q5_1>   (vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, nchannels_dst, stream); return true;
        case GGML_TYPE_Q8_0:    mul_mat_vec_q_moe_sparse_launch<GGML_TYPE_Q8_0>   (vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, nchannels_dst, stream); return true;
        case GGML_TYPE_MXFP4:   mul_mat_vec_q_moe_sparse_launch<GGML_TYPE_MXFP4>  (vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, nchannels_dst, stream); return true;
        case GGML_TYPE_NVFP4:   mul_mat_vec_q_moe_sparse_launch<GGML_TYPE_NVFP4>  (vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, nchannels_dst, stream); return true;
        case GGML_TYPE_Q4_K:    mul_mat_vec_q_moe_sparse_launch<GGML_TYPE_Q4_K>   (vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, nchannels_dst, stream); return true;
        case GGML_TYPE_Q5_K:    mul_mat_vec_q_moe_sparse_launch<GGML_TYPE_Q5_K>   (vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, nchannels_dst, stream); return true;
        case GGML_TYPE_Q6_K:    mul_mat_vec_q_moe_sparse_launch<GGML_TYPE_Q6_K>   (vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, nchannels_dst, stream); return true;
        case GGML_TYPE_IQ4_NL:  mul_mat_vec_q_moe_sparse_launch<GGML_TYPE_IQ4_NL> (vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, nchannels_dst, stream); return true;
        case GGML_TYPE_IQ4_XS:  mul_mat_vec_q_moe_sparse_launch<GGML_TYPE_IQ4_XS> (vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, nchannels_dst, stream); return true;
        default: return false;
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (c_ncols_dst == 1) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
#if defined(__linux__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (type == GGML_TYPE_MXFP4 && c_ncols_dst == 1) {
        const void * up = n35_up_bank.load();
        if (up && ids && (vx == up || vx == n29_bank.load())) {
            GGML_ASSERT(stride_channel_x == 98304 && stride_row_x == ncols_x/32 && ncols_x == (vx == up ? 768 : 4096));
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, true>, launch_params,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }
#endif
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

    if (has_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, true>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    }
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            };

            if (should_use_small_k(c_ncols_dst)) {
                launch(std::true_type{},  std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_FQ4_G256:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_FQ4_G256>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// A single Q6_K block needs only 16 lanes. The original width-32 tree adds 16 zero lanes first.
static __global__ void mul_mat_vec_q_hc_up(const void * x, const block_q8_1 * y, float * dst) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    float v = vec_dot_q6_K_q8_1(x, y, row, 2*threadIdx.x);
    v = warp_reduce_sum<16>(__fadd_rn(v, 0.0f));
    if (threadIdx.x == 0) {
        dst[row] = v;
    }
}

// The 512-wide down projection has one active warp per row. The 2048-wide gate and up have two.
// Fold the two partials in registers before the original XOR tree.
template<bool gate_up>
static __global__ void mul_mat_vec_q_short_expert(
        const void * x, const void * gate, const block_q8_1 * y, const int32_t * ids, float * dst,
        int stride_x, int stride_y, int stride_dst, float limit, bool clamp) {
    const int ch = blockIdx.y;
    const int slot = ids[ch];
    const int row0 = blockIdx.x*blockDim.y;
    dst += ch*stride_dst + row0;
    if (slot < 0) {
        if (threadIdx.y == 0 && threadIdx.x < blockDim.y) {
            dst[threadIdx.x] = 0.0f;
        }
        return;
    }
    const int lane = threadIdx.x;
    const int row = row0 + threadIdx.y;
    float up, g;
    if constexpr (gate_up) {
        const int b = slot*stride_x + row*8 + lane/8;
        const int q = (lane%8)*4;
        y += (lane/8)*8;
        up = __fadd_rn(vec_dot_iq4_xs_q8_1(x, y, b, q), vec_dot_iq4_xs_q8_1(x, y + 32, b + 4, q));
        g = __fadd_rn(vec_dot_iq4_xs_q8_1(gate, y, b, q), vec_dot_iq4_xs_q8_1(gate, y + 32, b + 4, q));
        g = warp_reduce_sum<32>(g);
    } else {
        const int b = slot*stride_x + row*2 + lane/16;
        y += ch*stride_y + (lane/16)*8;
        up = vec_dot_q4_K_q8_1(x, y, b, (lane%16)*2);
    }
    up = warp_reduce_sum<32>(up);
    if (lane == 0) {
        if constexpr (gate_up) {
            up = clamp ? ggml_cuda_op_swiglu_clamp_single(g, up, limit) : up*ggml_cuda_op_silu_single(g);
        }
        dst[threadIdx.y] = up;
    }
}

// One thread per MXFP4 block (one warp per row), avoiding shared-mem sync on short-K experts.
template<int NWARPS>
static __global__ void mul_mat_vec_q_mxfp4_1t1b(
        const void * __restrict__ vx, const block_q8_1 * __restrict__ vy, const int32_t * __restrict__ ids,
        float * __restrict__ dst, int ncols_x, int nrows_x, int stride_row_x,
        int stride_channel_x, int stride_channel_dst) {
    const int ch = blockIdx.y;
    const int id_x = ids[ch];
    const int row = blockIdx.x * NWARPS + threadIdx.y;
    if (row >= nrows_x) {
        return;
    }
    if (id_x < 0) {
        if (threadIdx.x == 0) {
            dst[ch * stride_channel_dst + row] = 0.0f;
        }
        return;
    }
    const int nb = ncols_x / QK_MXFP4;
    const int lane = threadIdx.x;
    const int kbx_base = id_x * stride_channel_x + row * stride_row_x;
    float sum = 0.0f;
    for (int kbx = lane; kbx < nb; kbx += 32) {
        const block_mxfp4 * bq4 = (const block_mxfp4 *) vx + kbx_base + kbx;
        const block_q8_1 * bq8 = vy + kbx;
        const int * q8 = (const int *) bq8->qs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int aux_q4 = get_int_b1(bq4->qs, l);
            const int2 v = get_int_from_table_16(aux_q4, kvalues_mxfp4);
            sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
            sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
        }
        sum += ggml_cuda_e8m0_to_fp32(bq4->e) * 0.5f * __low2float(bq8->ds) * sumi;
    }
    sum = warp_reduce_sum<32>(sum);
    if (lane == 0) {
        dst[ch * stride_channel_dst + row] = sum;
    }
}
#endif

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = (float *) fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);
    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#if defined(__linux__)
    const void * compact_up = n35_up_bank.load();
    const bool compact = compact_up && (src0->data == compact_up || src0->data == n29_bank.load());
    if (compact && ncols_dst == 1) {
        GGML_ASSERT(ids && !fusion && ne03 == 1 && ne3 == 1 && nchannels_dst == 10 && src0->type == GGML_TYPE_MXFP4);
        if (src0->data == compact_up && ne00 == 768 && ne01 == 4096 && ne10 == 768 && nchannels_y == 1 &&
                s01 == 24 && s02 == 98304 && stride_channel_dst == 4096 && ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_AMPERE_GA10X) {
            n35_up_mv<<<dim3(512, 10), 128, 0, stream>>>(src0->data, (const block_q8_1 *) src1_q8_1.get(), ids_d, dst_d);
            return;
        }
        if (n35_sparse_down_flag.load() && src0->data == n29_bank.load() && ne00 == 4096 && ne01 == 768 && ne10 == 4096 &&
                nchannels_y == 10 && s11 == 128 && stride_channel_dst == 768 &&
                ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_AMPERE_GA10X) {
            n35_sparse_down_dp4a<16, false, true><<<dim3(3, 10), 512, 0, stream>>>(
                (const uint8_t *) src0->data, (const block_q8_1 *) src1_q8_1.get(), n35_jobs{}, ids_d, 0, dst_d);
            return;
        }
    }
    if (!compact && src0->data == n29_bank.load() && ids && ncols_dst == 1) {
        GGML_ASSERT(ne00 == 4096 && ne01 == 768 && nchannels_y == 10 && nchannels_dst == 10 && ne3 == 1 && s11 == 128 && src0->type == GGML_TYPE_MXFP4);
        n29_down<true><<<dim3(32, 3, 10), 256, 0, stream>>>((block_mxfp4 *) src0->data, nullptr, n29_slots, ids_d, (const block_q8_1 *) src1_q8_1.get());
    }
#endif
    static const bool hc_up = getenv("BEL_CUDA_HC_UP") && atoi(getenv("BEL_CUDA_HC_UP")) != 0;
    if (hc_up && !ids && !fusion && src0->type == GGML_TYPE_Q6_K && ne00 == 256 && ne01 == 8192 &&
            s01 == 1 && ne02 == 1 && ne03 == 1 && ne1 == 1 && ne2 == 1 && ne3 == 1 &&
            ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_AMPERE_GA10X) {
        mul_mat_vec_q_hc_up<<<ne01/16, dim3(16, 16), 0, stream>>>(
                src0->data, reinterpret_cast<const block_q8_1 *>(src1_q8_1.get()), dst_d);
        return;
    }

    static const int short_experts = getenv("BEL_EXPERT_SHORT_MMVQ") ? atoi(getenv("BEL_EXPERT_SHORT_MMVQ")) : 0;
    if (short_experts && ids && ncols_dst == 1 && ne03 == 1 && ne13 == 1 && ne3 == 1 &&
            nchannels_dst == 8 && ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_AMPERE_GA10X &&
            !fusion_local.shared_up && !fusion_local.x_bias && !fusion_local.gate_bias) {
        const auto * y = reinterpret_cast<const block_q8_1 *>(src1_q8_1.get());
        const dim3 block(32, 8);
        if ((short_experts & 1) && src0->type == GGML_TYPE_IQ4_XS && ne00 == 2048 && ne01 == 512 &&
                s01 == 8 && nchannels_y == 1 && fusion_local.gate &&
                (fusion_local.glu_op == GGML_GLU_OP_SWIGLU || fusion_local.glu_op == GGML_GLU_OP_SWIGLU_CLAMP)) {
            mul_mat_vec_q_short_expert<true><<<dim3(ne01/8, 8), block, 0, stream>>>(
                src0->data, fusion_local.gate, y, ids_d, dst_d, s02, stride_channel_y, stride_channel_dst,
                fusion_local.glu_limit, fusion_local.glu_op == GGML_GLU_OP_SWIGLU_CLAMP);
            return;
        }
        if ((short_experts & 2) && src0->type == GGML_TYPE_Q4_K && ne00 == 512 && ne01 == 2048 &&
                s01 == 2 && nchannels_y == 8 && !fusion) {
            mul_mat_vec_q_short_expert<false><<<dim3(ne01/8, 8), block, 0, stream>>>(
                src0->data, nullptr, y, ids_d, dst_d, s02, stride_channel_y, stride_channel_dst, 0.0f, false);
            return;
        }
    }

    if (const n28_exp_desc * n28_d = g_n28_descs.load(std::memory_order_acquire);
            n28_d != nullptr && ids && ncols_dst == 1 && ne03 == 1 && ne13 == 1 && ne3 == 1 &&
            nchannels_dst == N28_TOPK && src0->type == GGML_TYPE_MXFP4 && !fusion) {
        const auto * y = reinterpret_cast<const block_q8_1 *>(src1_q8_1.get());
        // Always launch all tier kernels when CUDA graphs may capture this call;
        // each kernel reads d_desc dynamically and exits immediately for non-matching experts.
        if (ne00 == N28_D_DIM && ne01 == N28_F_DIM && nchannels_y == 1 && stride_channel_dst == N28_F_DIM) {
            n28_k_wup_gpu_ptrs<<<dim3(N28_F_DIM / 4, N28_TOPK), dim3(32, 4), 0, stream>>>(n28_d, y, dst_d);
            n28_k_wup_map_ptrs<<<dim3(N28_F_DIM / 16, N28_TOPK), dim3(32, 4), 0, stream>>>(n28_d, y, dst_d);
            return;
        }
        if (ne00 == N28_F_DIM && ne01 == N28_D_DIM && nchannels_y == N28_TOPK && stride_channel_dst == N28_D_DIM) {
            n28_k_wdown_col_exact_ptrs<8, 8, true><<<dim3(N28_D_DIM / 64, N28_TOPK), dim3(32, 8), 0, stream>>>(n28_d, y, dst_d);
            n28_k_wdown_col_exact_ptrs<16, 32, false><<<dim3(N28_D_DIM / 256, N28_TOPK), dim3(32, 16), 0, stream>>>(n28_d, y, dst_d);
            n28_k_wdown_raw_ptrs<<<dim3(N28_D_DIM / 4, N28_TOPK), dim3(32, 4), 0, stream>>>(n28_d, y, dst_d);
            return;
        }
    }

    static const bool nemo_mxfp4_fast = []() {
        const char * e = getenv("BEL_NEMO_MXFP4_FAST");
        return !e || atoi(e) != 0;
    }();
#if defined(__linux__)
    GGML_ASSERT(!compact || !nemo_mxfp4_fast);
#endif
    if (nemo_mxfp4_fast && ids && ncols_dst == 1 && ne03 == 1 && ne13 == 1 && ne3 == 1 &&
            src0->type == GGML_TYPE_MXFP4 && ne00 % QK_MXFP4 == 0 && ne00 <= 1024 && !fusion &&
            ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_AMPERE_GA10X &&
            nchannels_y == 1) {
        const dim3 grid((ne01 + 3) / 4, nchannels_dst);
        const dim3 block(32, 4);
        mul_mat_vec_q_mxfp4_1t1b<4><<<grid, block, 0, stream>>>(
            src0->data, reinterpret_cast<const block_q8_1 *>(src1_q8_1.get()), ids_d, dst_d,
            (int) ne00, (int) ne01, (int) s01, (int) s02, (int) stride_channel_dst);
        return;
    }
#endif

    static const bool sparse_fill_enabled = []() {
        const char * e = getenv("BEL_MOE_SPARSE_FILL");
        return !e || atoi(e) != 0;
    }();
    const ggml_tensor * ids_base = ids && ids->view_src ? ids->view_src : ids;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    if (sparse_fill_enabled && ids_base != nullptr && fusion_local.shared_up == nullptr &&
            warp_size == 32 && ne03 == 1 && ne3 == 1 && ncols_dst > 1 &&
            nchannels_dst > 0 && nchannels_dst * ncols_dst <= 64 &&
            ids_base->src[0] != nullptr && strstr(ids_base->src[0]->name, "moe_cache.slot_map_fill-") != nullptr &&
            mul_mat_vec_q_moe_sparse_switch_type(
                src0->data, src0->type, src1_q8_1.get(), ids_d, fusion_local, dst_d, ne00,
                ne01, ncols_dst, s01, stride_col_y, stride_col_dst,
                nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ids_stride, stream)) {
        return;
    }

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1.get(), ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
