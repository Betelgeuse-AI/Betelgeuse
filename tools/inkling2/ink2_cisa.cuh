#pragma once

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

// Chunk-Indexed Sparse Attention (CISA) for the 8 global attention visits.
// Supports both standalone raw KV (--kv f32/f16/i8/i8r/k8v4/k8v8) and combined Latent+CISA.
struct Ink2Cisa {
    static constexpr int NV = 8;
    static constexpr int CISA_BLK = 64;
    static constexpr int MAX_TOPK = 64;
    static constexpr int MAX_SEL = 1 + MAX_TOPK;   // anchor chunk 0 + top-K selected chunks
    static constexpr int SUBBLOCKS = 4;
    static constexpr int SCORE_TILE = 16;
    static constexpr int MAX_SHORTLIST = 1 + 2 * MAX_TOPK;

    enum Mode { MODE_PER_HEAD = 0, MODE_QSHARE = 1, MODE_GQA_MAX = 2 };

    bool active = false;
    bool all = false;
    bool exact = false;
    bool hierarchical = false;
    bool sparse_prefill = false;
    bool sort_shortlist = false;
    bool fused = false;
    bool reuse_logits = false;
    bool grouped_rerank = false;
    unsigned mask = 0xff;
    int win = 1024;
    int topk = 32;
    int mode = MODE_PER_HEAD;
    int max_chunks = 0;
    int max_sum_dim = 0;
    int n_sparse_blks = 0;
    int n_win_blks = 0;

    // Chunk summary vectors [max_chunks][sum_dim] in FP16 for each global visit
    half* d_sum[NV] = {};
    int sum_dim[NV] = {};

    // Decode scratch for CUDA Graph replay.
    float* d_dec_scores = nullptr;   // [NQ][max_chunks]
    int* d_dec_sel = nullptr;        // [NQ][MAX_SEL]
    int* d_dec_nsel = nullptr;       // [NQ]
    half* d_dec_q = nullptr;
    int* d_shortlist = nullptr;
    int* d_shortlist_count = nullptr;
    float* d_exact_logits = nullptr;
    int* d_union = nullptr;
    int* d_union_sizes = nullptr;
    int* d_fused_parts = nullptr;
    float *d_fused_m = nullptr, *d_fused_l = nullptr, *d_fused_o = nullptr;
    static constexpr int TRACE_TOKENS = 128;
    static constexpr int TRACE_ROW = 3 + MAX_SHORTLIST + MAX_SEL;
    int* d_candidate_trace = nullptr;

    // Prefill scratch (VMM-managed for large arrays)
    float* d_pf_qeff = nullptr;      // [NKV][NREP * T][max_sum_dim_per_group_or_r]
    float* d_pf_sumf = nullptr;      // [max_chunks * max_sum_dim]
    float* d_pf_scores = nullptr;    // [NREP * T * max_chunks]
    int* d_pf_sel = nullptr;         // [(PF.TP + 15) / 16][NQ][MAX_SEL]
    int* d_pf_nsel = nullptr;        // [(PF.TP + 15) / 16][NQ]

    static int visit_idx(int slot) { return Ink2Latent::visit_idx(slot); }

    bool visit_enabled(int vi) const { return active && vi >= 0 && (mask & (1u << vi)); }

    void init_from_env() {
        const char* p = std::getenv("INK2_CISA");
        if (!p || std::atoi(p) == 0) return;
        active = true;
        all = std::strcmp(p, "2") == 0;
        exact = std::strcmp(p, "3") == 0;
        hierarchical = std::strcmp(p, "4") == 0;
        if (const char* f = std::getenv("INK2_CISA_PREFILL")) sparse_prefill = std::atoi(f) != 0;
        if (const char* f = std::getenv("INK2_CISA_SORT_SHORTLIST")) sort_shortlist = std::atoi(f) != 0;
        if (const char* f = std::getenv("INK2_CISA_FUSED")) fused = std::atoi(f) != 0;
        if (const char* f = std::getenv("INK2_CISA_REUSE_LOGITS")) reuse_logits = std::atoi(f) != 0;
        if (const char* f = std::getenv("INK2_CISA_GROUP_RERANK")) grouped_rerank = std::atoi(f) != 0;
        if (const char* m = std::getenv("INK2_CISA_MASK")) {
            char* end = nullptr;
            const unsigned long value = std::strtoul(m, &end, 16);
            if (end == m || *end || value == 0 || value > 0xff) {
                std::fprintf(stderr, "cisa: INK2_CISA_MASK expects a nonzero hex mask up to ff\n");
                std::exit(1);
            }
            mask = (unsigned) value;
        }
        if ((exact || hierarchical) && sparse_prefill) {
            std::fprintf(stderr, "cisa: exact and hierarchical selection require dense prefill\n");
            std::exit(1);
        }
        if (const char* w = std::getenv("INK2_CISA_WIN")) {
            const long n = std::clamp(std::strtol(w, nullptr, 10), (long) CISA_BLK, 262144L);
            win = (int) (n / CISA_BLK * CISA_BLK);
        }
        if (const char* k = std::getenv("INK2_CISA_TOPK")) topk = std::max(1, std::min(MAX_TOPK, std::atoi(k)));
        if (fused && (!hierarchical || win > 4096 || !g_latent.max_r)) {
            std::fprintf(stderr, "cisa: fused attention needs hierarchical selection, latent visits and a window up to 4096\n");
            std::exit(1);
        }
        if (reuse_logits && (!hierarchical || fused || !g_latent.max_r)) {
            std::fprintf(stderr, "cisa: exact logit reuse needs hierarchical latent attention\n");
            std::exit(1);
        }
        if (grouped_rerank && !reuse_logits) {
            std::fprintf(stderr, "cisa: grouped rerank needs exact logit reuse\n");
            std::exit(1);
        }
        if (const char* r = std::getenv("INK2_CISA_RAW_IDX"); r && std::atoi(r) != 0) {
            std::fprintf(stderr, "cisa: raw-key summaries for the latent cache are unavailable\n");
            std::exit(1);
        }
        if (const char* m = std::getenv("INK2_CISA_MODE")) {
            std::string ms(m);
            if (ms == "0" || ms == "per_head") mode = MODE_PER_HEAD;
            else if (ms == "1" || ms == "qshare") mode = MODE_QSHARE;
            else if (ms == "2" || ms == "gqa_max") mode = MODE_GQA_MAX;
            else { std::fprintf(stderr, "cisa: unknown INK2_CISA_MODE=%s\n", m); std::exit(1); }
        }
        n_sparse_blks = (1 + topk + 3) / 4;
        n_win_blks = (win + CISA_BLK - 1 + CHUNK - 1) / CHUNK;
    }

    int decode_nch() const { return active && !all ? n_sparse_blks + n_win_blks : 0; }
    int fused_old() const { return 2 * topk + 1; }
    int fused_recent() const { return win / CISA_BLK + 1; }
    int fused_stride() const { return fused_old() + fused_recent(); }

    void alloc_decode(int ctx) {
        if (!active || all) return;
        max_chunks = (ctx + CISA_BLK - 1) / CISA_BLK;
        size_t tot_bytes = 0;
        size_t query_elems = 0;
        for (int vi = 0; vi < NV && !exact; ++vi) {
            if (!visit_enabled(vi)) continue;
            const int slot = Ink2Latent::FULL_SLOTS[vi];
            const bool is_lat = lat_direct_slot(slot);
            sum_dim[vi] = is_lat ? g_latent.v[vi].rank : KVD;
            max_sum_dim = std::max(max_sum_dim, sum_dim[vi]);
            query_elems = std::max(query_elems, (size_t) SCORE_TILE * (is_lat ? 2 * sum_dim[vi] : NKV * HD));
            const int rows = hierarchical ? ((max_chunks + SCORE_TILE - 1) / SCORE_TILE) * SCORE_TILE * SUBBLOCKS : max_chunks;
            const size_t bytes = (size_t) rows * sum_dim[vi] * sizeof(half);
            d_sum[vi] = (half*) dalloc(bytes);
            tot_bytes += bytes;
        }
        d_dec_scores = dfloats((size_t) NQ * max_chunks);
        d_dec_sel = (int*) dalloc((size_t) NQ * MAX_SEL * sizeof(int));
        d_dec_nsel = (int*) dalloc((size_t) NQ * sizeof(int));
        if (hierarchical) {
            d_dec_q = (half*) dalloc(query_elems * sizeof(half));
            d_shortlist = (int*) dalloc(NQ * MAX_SHORTLIST * sizeof(int));
            d_shortlist_count = (int*) dalloc(NQ * sizeof(int));
            if (std::getenv("INK2_SERVER_ATTENTION_AUDIT") && std::getenv("INK2_CISA_CANDIDATE_TRACE")) {
                d_candidate_trace = (int*) dalloc((size_t) TRACE_TOKENS * NV * NQ * TRACE_ROW * sizeof(int));
            }
        }
        if (reuse_logits) d_exact_logits = dfloats((size_t) NQ * MAX_SHORTLIST * CISA_BLK);
        if (fused || grouped_rerank) {
            d_union = (int*) dalloc((size_t) NKV * NREP * fused_old() * (1 + NREP) * sizeof(int));
            d_union_sizes = (int*) dalloc(NKV * sizeof(int));
        }
        if (fused) {
            const size_t parts = NQ * fused_stride();
            d_fused_parts = (int*) dalloc(parts * sizeof(int));
            d_fused_m = dfloats(parts);
            d_fused_l = dfloats(parts);
            d_fused_o = dfloats(parts * g_latent.max_r);
        }
        const char* mname = mode == MODE_PER_HEAD ? "per_head" : mode == MODE_QSHARE ? "qshare" : "gqa_max";
        std::fprintf(stderr, "cisa: blk=%d win=%d topk=%d mode=%s mask=0x%02x max_chunks=%d index=%.1f MiB (nch=%d)\n",
                     CISA_BLK, win, topk, exact ? "exact_mass" : hierarchical ? "hierarchical" : mname, mask,
                     max_chunks, tot_bytes / 1048576.0, decode_nch());
    }

    void alloc_prefill_vmm(size_t T) {
        if (!active || all || !sparse_prefill) return;
        const size_t nqb = (T + 15) / 16;
        d_pf_sumf = pf_floats((size_t) max_chunks * max_sum_dim, 1);
        d_pf_scores = pf_floats((size_t) NREP * T * max_chunks);
        d_pf_qeff = pf_floats((size_t) NQ * T * max_sum_dim);
        d_pf_sel = (int*) dalloc(nqb * NQ * MAX_SEL * sizeof(int));
        d_pf_nsel = (int*) dalloc(nqb * NQ * sizeof(int));
    }
};

Ink2Cisa g_cisa;

bool cisa_slot_enabled(int slot) { return g_cisa.visit_enabled(Ink2Cisa::visit_idx(slot)); }
int cisa_min_nch() { return g_cisa.decode_nch(); }
bool cisa_covers_all_visits() { return g_cisa.active && g_cisa.mask == 0xff; }
void cisa_alloc_decode(int ctx) { g_cisa.alloc_decode(ctx); }
void cisa_alloc_prefill_vmm(size_t T) { g_cisa.alloc_prefill_vmm(T); }

// ---------------------------------------------------------------------------------------------------------------------
// Chunk summary kernels (64 tokens -> FP16 mean vector)

__global__ void kb_cisa_build_chunk(const void* __restrict__ K, const __half* __restrict__ ksc, int cap,
                                    int j_first, int sum_dim, int fmt_or_raw, bool is_lat,
                                    half* __restrict__ dst_sum) {
    const int j = j_first + blockIdx.x;
    const int base_pos = j * Ink2Cisa::CISA_BLK;
    const float inv_n = 1.0f / (float) Ink2Cisa::CISA_BLK;
    half* out = dst_sum + (size_t) j * sum_dim;
    for (int d4 = 4 * threadIdx.x; d4 < sum_dim; d4 += blockDim.x * 4) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < Ink2Cisa::CISA_BLK; ++k) {
            const size_t row = (size_t) ((base_pos + k) % cap);
            const float4 v = is_lat ? lat_ld4(K, ksc, row, sum_dim, d4, fmt_or_raw)
                                    : kv_ld4<false>(K, ksc, row, d4);
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        const half2 a[2] = {__floats2half2_rn(acc.x * inv_n, acc.y * inv_n),
                            __floats2half2_rn(acc.z * inv_n, acc.w * inv_n)};
        *reinterpret_cast<uint2*>(out + d4) = *reinterpret_cast<const uint2*>(a);
    }
}

__global__ void k_cisa_build_chunk_1(const void* __restrict__ K, const __half* __restrict__ ksc, int cap,
                                     const int* __restrict__ d_pos, int sum_dim, int fmt_or_raw, bool is_lat,
                                     half* __restrict__ dst_sum) {
    const int p = *d_pos;
    if ((p + 1) % Ink2Cisa::CISA_BLK != 0) return;
    const int j = p / Ink2Cisa::CISA_BLK;
    const int base_pos = j * Ink2Cisa::CISA_BLK;
    const float inv_n = 1.0f / (float) Ink2Cisa::CISA_BLK;
    half* out = dst_sum + (size_t) j * sum_dim;
    for (int d4 = 4 * threadIdx.x; d4 < sum_dim; d4 += blockDim.x * 4) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < Ink2Cisa::CISA_BLK; ++k) {
            const size_t row = (size_t) ((base_pos + k) % cap);
            const float4 v = is_lat ? lat_ld4(K, ksc, row, sum_dim, d4, fmt_or_raw)
                                    : kv_ld4<false>(K, ksc, row, d4);
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        const half2 a[2] = {__floats2half2_rn(acc.x * inv_n, acc.y * inv_n),
                            __floats2half2_rn(acc.z * inv_n, acc.w * inv_n)};
        *reinterpret_cast<uint2*>(out + d4) = *reinterpret_cast<const uint2*>(a);
    }
}

__global__ void k_cisa_build_subblocks(const void* __restrict__ C, const __half* __restrict__ sc, int dim, int fmt, bool is_lat,
                                      int first, const int* __restrict__ pos, half* __restrict__ means) {
    constexpr int B = Ink2Cisa::CISA_BLK, SUB = Ink2Cisa::SUBBLOCKS, ROWS = B / SUB;
    if (pos && (*pos + 1) % B != 0) return;
    const int chunk = pos ? *pos / B : first + blockIdx.x;
    const int sub = blockIdx.y, start = chunk * B + sub * ROWS;
    half* out = means + ((size_t) chunk * SUB + sub) * dim;
    for (int d = 4 * threadIdx.x; d < dim; d += 4 * blockDim.x) {
        float4 a = make_float4(0, 0, 0, 0);
        for (int k = 0; k < ROWS; ++k) {
            const size_t row = (size_t) (start + k);
            const float4 v = is_lat ? lat_ld4(C, sc, row, dim, d, fmt) : kv_ld4<false>(C, sc, row, d);
            a.x += v.x;
            a.y += v.y;
            a.z += v.z;
            a.w += v.w;
        }
        half2 values[2] = { __floats2half2_rn(a.x / ROWS, a.y / ROWS), __floats2half2_rn(a.z / ROWS, a.w / ROWS) };
        *reinterpret_cast<uint2*>(out + d) = *reinterpret_cast<const uint2*>(values);
    }
}

void cisa_index_chunks(int vi, const Slot& S, int first, int count, bool is_lat) {
    const int dim = g_cisa.sum_dim[vi];
    if (g_cisa.hierarchical) {
        k_cisa_build_subblocks<<<dim3(count, Ink2Cisa::SUBBLOCKS), 128>>>(S.K, S.ksc, dim, g_latent.v[vi].fmt, is_lat, first, nullptr,
                                                                       g_cisa.d_sum[vi]);
    } else {
        kb_cisa_build_chunk<<<count, 256>>>(S.K, S.ksc, S.cap, first, dim, g_latent.v[vi].fmt, is_lat, g_cisa.d_sum[vi]);
    }
}

void cisa_reindex(int tokens) {
    const int chunks = tokens / Ink2Cisa::CISA_BLK;
    if (!g_cisa.active || g_cisa.all || g_cisa.exact || chunks == 0) return;
    for (int vi = 0; vi < Ink2Cisa::NV; ++vi) {
        if (!g_cisa.visit_enabled(vi)) continue;
        const int slot = Ink2Latent::FULL_SLOTS[vi];
        cisa_index_chunks(vi, E.S[slot], 0, chunks, lat_direct_slot(slot));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Decode CISA selection & sparse partial attention (CUDA-graph capturable)

__global__ void k_cisa_select_1(const float* __restrict__ q, const half* __restrict__ sum_idx,
                                const int* __restrict__ d_pos, int win, int topk, int mode, int sum_dim, bool is_lat,
                                int max_chunks, float* __restrict__ scores, int* __restrict__ sel, int* __restrict__ nsel,
                                int sel_stride = Ink2Cisa::MAX_SEL, const int* __restrict__ shortlist = nullptr,
                                const int* __restrict__ shortlist_count = nullptr) {
    __shared__ __align__(16) float qs[NREP * Ink2Latent::MAX_R];
    __shared__ float sm_val[8];
    __shared__ int sm_idx[8];
    const int h = blockIdx.x, g = h / NREP, tid = threadIdx.x;
    const int p = *d_pos;
    const int local_start = (max(0, p - win + 1) / Ink2Cisa::CISA_BLK) * Ink2Cisa::CISA_BLK;
    const int j_avail = shortlist ? shortlist_count[h] : local_start / Ink2Cisa::CISA_BLK;
    const int* candidates = shortlist ? shortlist + (size_t) h * Ink2Cisa::MAX_SHORTLIST : nullptr;
    int* h_sel = sel + (size_t) h * sel_stride;
    if (j_avail <= 1 + topk) {
        for (int j = tid; j < j_avail; j += blockDim.x) h_sel[j] = candidates ? candidates[j] : j;
        if (tid == 0) nsel[h] = j_avail;
        return;
    }
    const int qdim = is_lat ? sum_dim : HD;
    const int qoff = is_lat ? 0 : g * HD;
    const float qscale = is_lat ? 1.0f : rsqrtf((float) HD);
    if (sum_idx && mode == Ink2Cisa::MODE_PER_HEAD) {
        for (int d = tid; d < qdim; d += blockDim.x) qs[d] = q[(size_t) h * qdim + d] * qscale;
    } else if (sum_idx && mode == Ink2Cisa::MODE_QSHARE) {
        for (int d = tid; d < qdim; d += blockDim.x) {
            float a = 0.0f;
            for (int ri = 0; ri < NREP; ++ri) a += q[(size_t) (g * NREP + ri) * qdim + d];
            qs[d] = (a * (1.0f / NREP)) * qscale;
        }
    } else if (sum_idx) {
        for (int ri = 0; ri < NREP; ++ri)
            for (int d = tid; d < qdim; d += blockDim.x)
                qs[ri * qdim + d] = q[(size_t) (g * NREP + ri) * qdim + d] * qscale;
    }
    __syncthreads();

    // The exact selector fills scores before this launch.
    float* h_sc = scores + (size_t) h * max_chunks;
    for (int j = 1 + tid; sum_idx && j < j_avail; j += blockDim.x) {
        const half* m = sum_idx + (size_t) j * sum_dim + qoff;
        if (mode == Ink2Cisa::MODE_GQA_MAX) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            for (int d = 0; d < qdim; d += 4) {
                const uint2 u = *reinterpret_cast<const uint2*>(m + d);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                const float4 q0 = *reinterpret_cast<const float4*>(&qs[0 * qdim + d]);
                const float4 q1 = *reinterpret_cast<const float4*>(&qs[1 * qdim + d]);
                const float4 q2 = *reinterpret_cast<const float4*>(&qs[2 * qdim + d]);
                a0 += q0.x * f0.x + q0.y * f0.y + q0.z * f1.x + q0.w * f1.y;
                a1 += q1.x * f0.x + q1.y * f0.y + q1.z * f1.x + q1.w * f1.y;
                a2 += q2.x * f0.x + q2.y * f0.y + q2.z * f1.x + q2.w * f1.y;
            }
            const float score = fmaxf(a0, fmaxf(a1, a2));
            h_sc[j] = isfinite(score) ? score : -FLT_MAX;
        } else {
            float a = 0.0f;
            for (int d = 0; d < qdim; d += 4) {
                const uint2 u = *reinterpret_cast<const uint2*>(m + d);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                const float4 qv = *reinterpret_cast<const float4*>(&qs[d]);
                a += qv.x * f0.x + qv.y * f0.y + qv.z * f1.x + qv.w * f1.y;
            }
            h_sc[j] = isfinite(a) ? a : -FLT_MAX;
        }
    }
    __syncthreads();

    if (tid == 0) h_sel[0] = 0;
    const int wp = tid >> 5, lane = tid & 31;
    for (int pick = 0; pick < topk; ++pick) {
        float lv = -INFINITY;
        int li = -1;
        for (int j = 1 + tid; j < j_avail; j += blockDim.x) {
            const float v = h_sc[j];
            if (v > lv) { lv = v; li = j; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, lv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, li, off);
            if (ov > lv) { lv = ov; li = oi; }
        }
        if (lane == 0) { sm_val[wp] = lv; sm_idx[wp] = li; }
        __syncthreads();
        if (tid == 0) {
            float bv = -INFINITY;
            int bi = 1;
            for (int w = 0; w < 8; ++w) {
                if (sm_val[w] > bv) { bv = sm_val[w]; bi = sm_idx[w]; }
            }
            h_sel[1 + pick] = candidates ? candidates[bi] : bi;
            h_sc[bi] = -INFINITY;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int ns = 1 + topk;
        nsel[h] = ns;
        for (int i = 2; i < ns; ++i) {
            const int v = h_sel[i];
            int k = i - 1;
            while (k >= 1 && h_sel[k] > v) { h_sel[k + 1] = h_sel[k]; --k; }
            h_sel[k + 1] = v;
        }
    }
}

template <int ITEMS>
__global__ void k_cisa_sort_shortlist(const float* __restrict__ scores, const int* __restrict__ pos,
                                      int win, int topk, int max_chunks, int* __restrict__ shortlist,
                                      int* __restrict__ counts) {
    constexpr int THREADS = 256, POS_BITS = 12, POS_MASK = (1 << POS_BITS) - 1;
    using Sort = cub::BlockRadixSort<uint64_t, THREADS, ITEMS>;
    __shared__ typename Sort::TempStorage temp;
    __shared__ int selected[Ink2Cisa::MAX_SHORTLIST];
    const int h = blockIdx.x, tid = threadIdx.x;
    const int older = max(0, *pos - win + 1) / Ink2Cisa::CISA_BLK;
    int* out = shortlist + (size_t) h * Ink2Cisa::MAX_SHORTLIST;
    if (older <= topk + 1) {
        if (tid < older) out[tid] = tid;
        if (tid == 0) counts[h] = older;
        return;
    }

    uint64_t keys[ITEMS];
    // Match the scan's tie order: warp, butterfly lane order, then row within the lane.
    const unsigned lane_order = __brev(tid & 31) >> 27;
    for (int i = 0; i < ITEMS; ++i) {
        const int j = 1 + tid + i * THREADS;
        keys[i] = 0;
        if (j < older) {
            const float s = scores[(size_t) h * max_chunks + j];
            const uint32_t bits = s == 0.0f ? 0 : __float_as_uint(s);
            const uint32_t ordered = bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
            const unsigned order = ((tid / 32) * 32 + lane_order) * 16 + i;
            keys[i] = ((uint64_t) ordered << POS_BITS) | (POS_MASK - order);
        }
    }
    Sort(temp).SortDescending(keys, 0, 32 + POS_BITS);
    for (int i = 0; i < ITEMS; ++i) {
        const int index = tid * ITEMS + i;
        if (index < topk) {
            const unsigned order = POS_MASK - (keys[i] & POS_MASK);
            const unsigned lane = __brev((order / 16) & 31) >> 27;
            selected[index] = 1 + (order / 512) * 32 + lane + (order % 16) * THREADS;
        }
    }
    __syncthreads();
    if (tid < topk) {
        const int value = selected[tid];
        int rank = 1;
        for (int i = 0; i < topk; ++i) rank += selected[i] < value;
        out[rank] = value;
    }
    if (tid == 0) {
        out[0] = 0;
        counts[h] = topk + 1;
    }
}

void cisa_shortlist_sort(const float* scores, const int* pos, int win, int topk, int chunks,
                         int* shortlist, int* counts) {
    if (chunks <= 1024) {
        k_cisa_sort_shortlist<4><<<NQ, 256>>>(scores, pos, win, topk, chunks, shortlist, counts);
    } else {
        k_cisa_sort_shortlist<16><<<NQ, 256>>>(scores, pos, win, topk, chunks, shortlist, counts);
    }
}

__global__ void k_cisa_decode_partial_raw(const float* __restrict__ q, const void* __restrict__ K,
                                          const void* __restrict__ V, const __half* __restrict__ ksc,
                                          const __half* __restrict__ vsc, const float* __restrict__ rel, int cap,
                                          const int* __restrict__ d_pos, int win, int n_sparse_blks,
                                          const int* __restrict__ sel, const int* __restrict__ nsel,
                                          float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ po) {
    __shared__ __align__(16) float qs[HD];
    __shared__ float lg[CHUNK];
    __shared__ int pos_of[CHUNK];
    __shared__ float4 red[4][HD / 4];
    const int h = blockIdx.x, b = blockIdx.y, g = h / NREP, tid = threadIdx.x, lane = tid & 31, wp = tid / 32;
    const size_t nch = gridDim.y;
    const size_t part = (size_t) h * nch + b;
    const int p = *d_pos;
    const int local_start = sel ? (max(0, p - win + 1) / Ink2Cisa::CISA_BLK) * Ink2Cisa::CISA_BLK : 0;
    const int ns = nsel ? nsel[h] : 0;

    int n = 0;
    if (b < n_sparse_blks) {
        const int c0 = b * 4;
        const int nc_blk = min(4, max(0, ns - c0));
        n = nc_blk * Ink2Cisa::CISA_BLK;
        for (int k = tid; k < n; k += blockDim.x) {
            const int ch = sel[(size_t) h * Ink2Cisa::MAX_SEL + c0 + (k / Ink2Cisa::CISA_BLK)];
            pos_of[k] = ch * Ink2Cisa::CISA_BLK + (k & (Ink2Cisa::CISA_BLK - 1));
        }
    } else {
        const int wb = b - n_sparse_blks;
        const int w0 = local_start + wb * CHUNK;
        n = max(0, min(CHUNK, (p + 1) - w0));
        for (int k = tid; k < n; k += blockDim.x) pos_of[k] = w0 + k;
    }
    if (n <= 0) {
        if (!tid) { pm[part] = -INFINITY; pl[part] = 0.0f; }
        po[part * HD + tid] = 0.0f;
        return;
    }
    qs[tid] = q[h * HD + tid];
    __syncthreads();

    const float scale = rsqrtf((float) HD);
    const float4* q4 = reinterpret_cast<const float4*>(qs);
    {
        const int sub = lane & 7;
        for (int k0 = wp * 4; k0 < n; k0 += 16) {
            const int k = k0 + (lane >> 3);
            float a = 0.0f;
            if (k < n) {
                const int row = pos_of[k] % cap;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float4 kv = kv_ld4<false>(K, ksc, (size_t) row, g * HD + 4 * (sub + 8 * u));
                    const float4 qv = q4[sub + 8 * u];
                    a += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
                }
            }
            a += __shfl_xor_sync(0xffffffffu, a, 4);
            a += __shfl_xor_sync(0xffffffffu, a, 2);
            a += __shfl_xor_sync(0xffffffffu, a, 1);
            if (!sub && k < n) {
                const int dist = p - pos_of[k];
                lg[k] = a * scale + (dist < EXTENT ? rel[h * EXTENT + dist] : 0.0f);
            }
        }
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int k = tid; k < n; k += blockDim.x) mx = fmaxf(mx, lg[k]);
    mx = block_max(mx);
    float s = 0.0f;
    for (int k = tid; k < n; k += blockDim.x) {
        lg[k] = expf(lg[k] - mx);
        s += lg[k];
    }
    s = block_sum(s);
    __syncthreads();

    float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int ve = g * HD + 4 * lane;
    if (c_kvm == 4) {
        for (int k = wp; k < n; k += 4) {
            const int row = pos_of[k] % cap;
            const float4 v = kv_ld4<true>(V, vsc, (size_t) row, ve);
            const float pk = lg[k];
            o4.x += pk * v.x; o4.y += pk * v.y; o4.z += pk * v.z; o4.w += pk * v.w;
        }
    } else {
        for (int k = wp; k < n; k += 4) {
            const int row = pos_of[k] % cap;
            const float4 v = kv_ld4<false>(V, vsc, (size_t) row, ve);
            const float pk = lg[k];
            o4.x += pk * v.x; o4.y += pk * v.y; o4.z += pk * v.z; o4.w += pk * v.w;
        }
    }
    red[wp][lane] = o4;
    __syncthreads();
    const float* rf = reinterpret_cast<const float*>(red);
    const float o = rf[tid] + rf[HD + tid] + rf[2 * HD + tid] + rf[3 * HD + tid];
    if (!tid) { pm[part] = mx; pl[part] = s; }
    po[part * HD + tid] = o;
}

__global__ void k_cisa_decode_partial_lat(const float* __restrict__ lat_q, const void* __restrict__ C,
                                          const __half* __restrict__ ksc, const float* __restrict__ rel, int cap,
                                          const int* __restrict__ d_pos, int r, int fmt, int win, int n_sparse_blks,
                                          const int* __restrict__ sel, const int* __restrict__ nsel,
                                          float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ po_lat,
                                          const float* __restrict__ exact_logits = nullptr,
                                          const int* __restrict__ shortlist = nullptr, const int* __restrict__ shortlist_count = nullptr) {
    extern __shared__ float qs[];
    __shared__ float lg[CHUNK];
    __shared__ int pos_of[CHUNK];
    __shared__ int saved_block[4];
    __shared__ float4 red[4][HD / 4];
    const int h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wp = tid / 32;
    const size_t nch = gridDim.y;
    const size_t part = (size_t) h * nch + b;
    const int p = *d_pos;
    const int local_start = sel ? (max(0, p - win + 1) / Ink2Cisa::CISA_BLK) * Ink2Cisa::CISA_BLK : 0;
    const int ns = nsel ? nsel[h] : 0;

    int n = 0;
    if (b < n_sparse_blks) {
        const int c0 = b * 4;
        const int nc_blk = min(4, max(0, ns - c0));
        n = nc_blk * Ink2Cisa::CISA_BLK;
        if (exact_logits && tid < nc_blk) {
            const int* list = shortlist + (size_t) h * Ink2Cisa::MAX_SHORTLIST;
            const int target = sel[(size_t) h * Ink2Cisa::MAX_SEL + c0 + tid];
            int lo = 0, hi = shortlist_count[h];
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (list[mid] < target) lo = mid + 1;
                else hi = mid;
            }
            saved_block[tid] = lo;
        }
        for (int k = tid; k < n; k += blockDim.x) {
            const int ch = sel[(size_t) h * Ink2Cisa::MAX_SEL + c0 + (k / Ink2Cisa::CISA_BLK)];
            pos_of[k] = ch * Ink2Cisa::CISA_BLK + (k & (Ink2Cisa::CISA_BLK - 1));
        }
    } else {
        const int wb = b - n_sparse_blks;
        const int w0 = local_start + wb * CHUNK;
        n = max(0, min(CHUNK, (p + 1) - w0));
        for (int k = tid; k < n; k += blockDim.x) pos_of[k] = w0 + k;
    }
    if (n <= 0) {
        if (!tid) { pm[part] = -INFINITY; pl[part] = 0.0f; }
        for (int base = 0; base < r; base += 128)
            if (base + tid < r) po_lat[part * r + base + tid] = 0.0f;
        return;
    }
    const bool reuse = exact_logits && b < n_sparse_blks;
    if (!reuse) for (int d = tid; d < r; d += 128) qs[d] = lat_q[(size_t) h * r + d];
    __syncthreads();

    if (reuse) {
        constexpr int B = Ink2Cisa::CISA_BLK;
        for (int k = tid; k < n; k += blockDim.x) {
            const size_t i = (size_t) h * Ink2Cisa::MAX_SHORTLIST + saved_block[k / B];
            lg[k] = exact_logits[i * B + k % B];
        }
    } else {
        const int sub = lane & 7;
        for (int k0 = wp * 4; k0 < n; k0 += 16) {
            const int k = k0 + (lane >> 3);
            float a = 0.0f;
            if (k < n) {
                const int row = pos_of[k] % cap;
                for (int d = 4 * sub; d < r; d += 32) {
                    const float4 cv = lat_ld4(C, ksc, (size_t) row, r, d, fmt);
                    const float4 qv = *reinterpret_cast<const float4*>(&qs[d]);
                    a += qv.x * cv.x + qv.y * cv.y + qv.z * cv.z + qv.w * cv.w;
                }
            }
            a += __shfl_xor_sync(0xffffffffu, a, 4);
            a += __shfl_xor_sync(0xffffffffu, a, 2);
            a += __shfl_xor_sync(0xffffffffu, a, 1);
            if (!sub && k < n) {
                const int dist = p - pos_of[k];
                lg[k] = a + (dist < EXTENT ? rel[h * EXTENT + dist] : 0.0f);
            }
        }
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int k = tid; k < n; k += blockDim.x) mx = fmaxf(mx, lg[k]);
    mx = block_max(mx);
    float s = 0.0f;
    for (int k = tid; k < n; k += blockDim.x) {
        lg[k] = expf(lg[k] - mx);
        s += lg[k];
    }
    s = block_sum(s);
    __syncthreads();

    for (int db = 0; db < r; db += 128) {
        float4 o4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int dc = db + 4 * lane;
        for (int k = wp; k < n; k += 4) {
            const int row = pos_of[k] % cap;
            const float4 v = dc < r ? lat_ld4(C, ksc, (size_t) row, r, dc, fmt) : make_float4(0, 0, 0, 0);
            const float pk = lg[k];
            o4.x += pk * v.x; o4.y += pk * v.y; o4.z += pk * v.z; o4.w += pk * v.w;
        }
        red[wp][lane] = o4;
        __syncthreads();
        const float* rf = reinterpret_cast<const float*>(red);
        const float o = rf[tid] + rf[HD + tid] + rf[2 * HD + tid] + rf[3 * HD + tid];
        if (!tid && db == 0) { pm[part] = mx; pl[part] = s; }
        if (db + tid < r) po_lat[part * r + db + tid] = o;
        __syncthreads();
    }
}

template <bool LATENT>
__global__ void k_cisa_pack_query(const float* __restrict__ q, int dim, half* __restrict__ out) {
    constexpr int M = Ink2Cisa::SCORE_TILE;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (LATENT ? 2 : NKV) * M * dim) return;
    if constexpr (LATENT) {
        out[i] = __float2half_rn(i < NQ * dim ? q[i] : 0.0f);
    } else {
        const int row = i / HD, group = row / M, head = row % M;
        out[i] = __float2half_rn(head < NREP ? q[(group * NREP + head) * HD + i % HD] * rsqrtf((float) HD) : 0.0f);
    }
}

template <bool LATENT>
__global__ void k_cisa_coarse_scores(const half* __restrict__ q, const half* __restrict__ means,
                                     const float* __restrict__ rel, const int* __restrict__ pos, int dim, int win,
                                     int max_chunks, float* __restrict__ scores) {
    constexpr int M = Ink2Cisa::SCORE_TILE, SUB = Ink2Cisa::SUBBLOCKS, B = Ink2Cisa::CISA_BLK;
    constexpr int WARPS = 4, BLOCKS_WARP = M / SUB;
    const int p = *pos, older = max(0, p - win + 1) / B;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int first = blockIdx.x * WARPS * BLOCKS_WARP + warp * BLOCKS_WARP;
    if (first >= older) return;
    __shared__ __align__(32) float tile[WARPS][M * M];
    const int head0 = blockIdx.y * (LATENT ? M : NREP);
    const int head_count = LATENT ? min(M, NQ - head0) : NREP;
    const int mean_stride = LATENT ? dim : KVD;
    const half* query = q + (size_t) blockIdx.y * M * dim;
    const half* keys = means + (size_t) first * SUB * mean_stride + (LATENT ? 0 : blockIdx.y * HD);
    wmma::fragment<wmma::accumulator, M, M, M, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int d = 0; d < dim; d += M) {
        wmma::fragment<wmma::matrix_a, M, M, M, half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, M, M, M, half, wmma::col_major> b;
        wmma::load_matrix_sync(a, query + d, dim);
        wmma::load_matrix_sync(b, keys + d, mean_stride);
        wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(tile[warp], acc, M, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < head_count * BLOCKS_WARP; i += 32) {
        const int h = head0 + i / BLOCKS_WARP, j = first + i % BLOCKS_WARP;
        if (j >= older) continue;
        float mx = -INFINITY;
        for (int s = 0; s < SUB; ++s) {
            const int d = p - (j * B + s * (B / SUB) + (B / SUB) / 2);
            const float bias = d < EXTENT ? rel[h * EXTENT + d] : 0.0f;
            mx = fmaxf(mx, tile[warp][(i / BLOCKS_WARP) * M + (i % BLOCKS_WARP) * SUB + s] + bias);
        }
        scores[(size_t) h * max_chunks + j] = isfinite(mx) ? mx : -FLT_MAX;
    }
}

// A block's log-sum-exp orders it by retained attention mass.
template <bool LATENT>
__global__ void k_cisa_exact_mass(const float* __restrict__ q, const void* __restrict__ C, const __half* __restrict__ sc,
                                  const float* __restrict__ rel, const int* __restrict__ pos, int r, int fmt,
                                  int win, int max_chunks, float* __restrict__ scores,
                                  const int* __restrict__ shortlist = nullptr, const int* __restrict__ shortlist_count = nullptr,
                                  float* __restrict__ exact_logits = nullptr) {
    constexpr int N = Ink2Cisa::CISA_BLK;
    const int i = blockIdx.x, h = blockIdx.y, p = *pos, tid = threadIdx.x;
    const int older = max(0, p - win + 1) / N;
    if ((!exact_logits && i == 0) || i >= (shortlist ? shortlist_count[h] : older)) return;
    const int j = shortlist ? shortlist[(size_t) h * Ink2Cisa::MAX_SHORTLIST + i] : i;
    __shared__ float logits[N];
    const int sub = tid % 8;
    for (int k = tid / 8; k < N; k += blockDim.x / 8) {
        const int key = j * N + k;
        float s = 0.0f;
        for (int d = sub * 4; d < r; d += 32) {
            const float4 a = LATENT ? lat_ld4(C, sc, (size_t) key, r, d, fmt)
                                    : kv_ld4<false>(C, sc, (size_t) key, (h / NREP) * HD + d);
            const float4 b = *reinterpret_cast<const float4*>(q + (size_t) h * r + d);
            s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        for (int offset = 4; offset > 0; offset >>= 1) {
            s += __shfl_xor_sync(0xffffffffu, s, offset, 8);
        }
        if (sub == 0) {
            const int dist = p - key;
            logits[k] = (LATENT ? s : s * rsqrtf((float) HD)) + (dist < EXTENT ? rel[h * EXTENT + dist] : 0.0f);
        }
    }
    __syncthreads();
    if (exact_logits && tid < N) exact_logits[((size_t) h * Ink2Cisa::MAX_SHORTLIST + i) * N + tid] = logits[tid];
    const float s = tid < N ? logits[tid] : -INFINITY;
    const float m = block_max(s);
    const float mass = block_sum(s == -INFINITY ? 0.0f : expf(s - m));
    if (tid == 0) {
        const float score = m + logf(mass);
        scores[(size_t) h * max_chunks + i] = isfinite(score) ? score : -FLT_MAX;
    }
}

template <bool LATENT>
void cisa_make_shortlist(const float* q, const float* rel, const int* pos, int dim, const half* means) {
    constexpr int M = Ink2Cisa::SCORE_TILE;
    const int win = g_cisa.win, topk = g_cisa.topk, chunks = g_cisa.max_chunks;
    float* scores = g_cisa.d_dec_scores;
    constexpr int groups = LATENT ? (NQ + M - 1) / M : NKV;
    k_cisa_pack_query<LATENT><<<(groups * M * dim + 255) / 256, 256>>>(q, dim, g_cisa.d_dec_q);
    k_cisa_coarse_scores<LATENT><<<dim3((chunks + M - 1) / M, groups), 128>>>(
        g_cisa.d_dec_q, means, rel, pos, dim, win, chunks, scores);
    if (g_cisa.sort_shortlist) {
        cisa_shortlist_sort(scores, pos, win, 2 * topk, chunks, g_cisa.d_shortlist, g_cisa.d_shortlist_count);
    } else {
        k_cisa_select_1<<<NQ, 256>>>(nullptr, nullptr, pos, win, 2 * topk, Ink2Cisa::MODE_PER_HEAD, dim, LATENT, chunks,
                                     scores, g_cisa.d_shortlist, g_cisa.d_shortlist_count, Ink2Cisa::MAX_SHORTLIST);
    }
}

#include "ink2_cisa_fused.cuh"

__global__ void k_cisa_group_rerank(const float* q, const void* C, const half* sc, const float* rel, const int* pos,
                                    int rank, int fmt, int max_chunks, const int4* blocks, const int* size, int bound,
                                    float* scores, float* exact) {
    const int g = blockIdx.y, i = blockIdx.x, tid = threadIdx.x;
    if (i >= size[g]) return;
    constexpr int B = Ink2Cisa::CISA_BLK;
    const int4 b = blocks[(size_t) g * bound + i];
    const int slots[NREP] = {b.y, b.z, b.w}, first = b.x * B, p = *pos;
    __shared__ float logits[NREP][B];
    for (int k = tid / 8; k < B; k += HD / 8) {
        float dot[NREP] = {};
        for (int d = (tid % 8) * 4; d < rank; d += 32) {
            const float4 x = lat_ld4(C, sc, (size_t) first + k, rank, d, fmt);
#pragma unroll
            for (int h = 0; h < NREP; ++h) if (slots[h] >= 0) {
                const float4 y = *reinterpret_cast<const float4*>(q + (size_t) (g * NREP + h) * rank + d);
                dot[h] += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
            }
        }
#pragma unroll
        for (int h = 0; h < NREP; ++h) if (slots[h] >= 0) {
            for (int step = 4; step; step /= 2) dot[h] += __shfl_xor_sync(0xffffffffu, dot[h], step, 8);
            if (tid % 8 == 0) {
                const int head = g * NREP + h, dist = p - first - k;
                logits[h][k] = dot[h] + (dist < EXTENT ? rel[head * EXTENT + dist] : 0.0f);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < NREP; ++h) if (slots[h] >= 0) {
        const int head = g * NREP + h, slot = slots[h];
        const float s = tid < B ? logits[h][tid] : -INFINITY;
        if (tid < B) exact[((size_t) head * Ink2Cisa::MAX_SHORTLIST + slot) * B + tid] = s;
        const float m = block_max(s);
        const float mass = block_sum(s == -INFINITY ? 0.0f : expf(s - m));
        if (tid == 0) {
            const float score = m + logf(mass);
            scores[(size_t) head * max_chunks + slot] = isfinite(score) ? score : -FLT_MAX;
        }
    }
}

template <bool LATENT>
void cisa_rerank(const Slot& S, const float* q, const float* rel, const int* pos, int dim, int fmt) {
    const int win = g_cisa.win, topk = g_cisa.topk, chunks = g_cisa.max_chunks;
    if (LATENT && g_cisa.grouped_rerank) {
        const int bound = NREP * (2 * topk + 1);
        auto* blocks = reinterpret_cast<int4*>(g_cisa.d_union);
        k_cisa_union<<<NKV, 1>>>(g_cisa.d_shortlist, g_cisa.d_shortlist_count, blocks, bound, g_cisa.d_union_sizes);
        k_cisa_group_rerank<<<dim3(bound, NKV), HD>>>(q, S.K, S.ksc, rel, pos, dim, fmt, chunks, blocks,
            g_cisa.d_union_sizes, bound, g_cisa.d_dec_scores, g_cisa.d_exact_logits);
    } else {
        k_cisa_exact_mass<LATENT><<<dim3(std::min(chunks, 2 * topk + 1), NQ), HD>>>(
            q, S.K, S.ksc, rel, pos, dim, fmt, win, chunks, g_cisa.d_dec_scores,
            g_cisa.d_shortlist, g_cisa.d_shortlist_count, LATENT ? g_cisa.d_exact_logits : nullptr);
    }
}

template <bool LATENT>
void cisa_select_hierarchical(const Slot& S, const float* q, const float* rel, const int* pos, int dim,
                              int fmt, const half* means) {
    const int win = g_cisa.win, topk = g_cisa.topk, chunks = g_cisa.max_chunks;
    float* scores = g_cisa.d_dec_scores;
    cisa_make_shortlist<LATENT>(q, rel, pos, dim, means);
    cisa_rerank<LATENT>(S, q, rel, pos, dim, fmt);
    k_cisa_select_1<<<NQ, 256>>>(nullptr, nullptr, pos, win, topk, Ink2Cisa::MODE_PER_HEAD, dim, LATENT, chunks,
                                 scores, g_cisa.d_dec_sel, g_cisa.d_dec_nsel, Ink2Cisa::MAX_SEL,
                                 g_cisa.d_shortlist, g_cisa.d_shortlist_count);
}

__global__ void k_cisa_trace_candidates(const int* position, int visit, const int* shortlist, const int* nshort,
                                       const int* selected, const int* nsel, int* trace) {
    const int head = blockIdx.x, i = threadIdx.x, p = *position;
    int* row = trace + (((size_t) (p % Ink2Cisa::TRACE_TOKENS) * Ink2Cisa::NV + visit) * NQ + head) * Ink2Cisa::TRACE_ROW;
    if (i == 0) { row[0] = p; row[1] = nshort[head]; row[2] = nsel[head]; }
    if (i < nshort[head]) row[3 + i] = shortlist[(size_t) head * Ink2Cisa::MAX_SHORTLIST + i];
    if (i < nsel[head]) row[3 + Ink2Cisa::MAX_SHORTLIST + i] = selected[(size_t) head * Ink2Cisa::MAX_SEL + i];
}

void cisa_trace_candidates(int visit) {
    if (g_cisa.d_candidate_trace) {
        k_cisa_trace_candidates<<<NQ, 160>>>(E.d_pos, visit, g_cisa.d_shortlist, g_cisa.d_shortlist_count,
                                             g_cisa.d_dec_sel, g_cisa.d_dec_nsel, g_cisa.d_candidate_trace);
    }
}

template <int RANK>
void cisa_fused_lat(const Slot& S, int vi, float* P, const Ink2Latent::Visit& V) {
    const int old = g_cisa.fused_old(), recent = g_cisa.fused_recent(), stride = old + recent;
    const int win = g_cisa.win, topk = g_cisa.topk, chunks = g_cisa.max_chunks;
    constexpr size_t smem = (NREP * RANK + 16 * (RANK + 4)) * sizeof(float);
    auto* un = reinterpret_cast<int4*>(g_cisa.d_union);
    k_cisa_build_subblocks<<<dim3(1, Ink2Cisa::SUBBLOCKS), 128>>>(S.K, S.ksc, RANK, V.fmt, true, 0, E.d_pos, g_cisa.d_sum[vi]);
    cisa_make_shortlist<true>(g_latent.d_q, E.rel, E.d_pos, RANK, g_cisa.d_sum[vi]);
    k_cisa_union<<<NKV, 1>>>(g_cisa.d_shortlist, g_cisa.d_shortlist_count, un, NREP * old, g_cisa.d_union_sizes);
    k_cisa_fused_blocks<RANK><<<dim3(NREP * old + recent, NKV), HD, smem>>>(
        g_latent.d_q, S.K, S.ksc, E.rel, E.d_pos, V.fmt, win, un, g_cisa.d_union_sizes, old, recent, chunks,
        g_cisa.d_dec_scores, g_cisa.d_fused_m, g_cisa.d_fused_l, g_cisa.d_fused_o);
    k_cisa_select_1<<<NQ, 256>>>(nullptr, nullptr, E.d_pos, win, topk, Ink2Cisa::MODE_PER_HEAD, RANK, true, chunks,
                                 g_cisa.d_dec_scores, g_cisa.d_dec_sel, g_cisa.d_dec_nsel, Ink2Cisa::MAX_SEL,
                                 g_cisa.d_shortlist, g_cisa.d_shortlist_count);
    k_cisa_fused_parts<<<NQ, 128>>>(E.d_pos, win, g_cisa.d_shortlist, g_cisa.d_shortlist_count, g_cisa.d_dec_sel,
                                    g_cisa.d_dec_nsel, old, stride, g_cisa.d_fused_parts);
    cisa_trace_candidates(vi);
    k_lat_attn_merge<<<NQ, HD, stride * sizeof(float)>>>(
        g_cisa.d_fused_m, g_cisa.d_fused_l, g_cisa.d_fused_o, stride, g_latent.d_sink, P + OFF_GATE,
        V.d_mu, V.d_Rvt, E.att, RANK, g_cisa.d_fused_parts);
}

template <bool LATENT>
void cisa_select_decode(int vi, const Slot& S, const float* q, int dim, int fmt) {
    if (g_cisa.all) return;
    const int sum_dim = LATENT ? dim : KVD;
    half* means = g_cisa.d_sum[vi];
    if (g_cisa.hierarchical) {
        k_cisa_build_subblocks<<<dim3(1, Ink2Cisa::SUBBLOCKS), 128>>>(S.K, S.ksc, sum_dim, fmt, LATENT, 0, E.d_pos, means);
        cisa_select_hierarchical<LATENT>(S, q, E.rel, E.d_pos, dim, fmt, means);
        cisa_trace_candidates(vi);
        return;
    }
    if (g_cisa.exact) {
        k_cisa_exact_mass<LATENT><<<dim3(g_cisa.max_chunks, NQ), HD>>>(q, S.K, S.ksc, E.rel, E.d_pos, dim, fmt,
                                                                       g_cisa.win, g_cisa.max_chunks, g_cisa.d_dec_scores);
    } else {
        k_cisa_build_chunk_1<<<1, 256>>>(S.K, S.ksc, S.cap, E.d_pos, sum_dim, fmt, LATENT, means);
    }
    k_cisa_select_1<<<NQ, 256>>>(q, means, E.d_pos, g_cisa.win, g_cisa.topk, g_cisa.mode, sum_dim, LATENT,
                                 g_cisa.max_chunks, g_cisa.d_dec_scores, g_cisa.d_dec_sel, g_cisa.d_dec_nsel);
}

void cisa_decode_raw(int slot, const Layer& Y, Slot& S, float* P) {
    float *q = P, *k = P + Y.off_k, *v = P + Y.off_v;
    k_attn_prep<true><<<2 * NQ + NKV, 128>>>(q, Y.q_scale, P + OFF_REL, Y.rel_scale, Y.rel_proj, E.rel, 1,
                                            k, v, S.khist, S.vhist, Y.k_static, Y.v_static, S.K, S.V, S.ksc, S.vsc,
                                            S.cap, E.d_pos);
    cisa_select_decode<false>(Ink2Cisa::visit_idx(slot), S, q, HD, 0);
    const int nch = g_cisa.all ? E.nchunk_full : g_cisa.decode_nch();
    k_cisa_decode_partial_raw<<<dim3(NQ, nch), 128>>>(q, S.K, S.V, S.ksc, S.vsc, E.rel, S.cap, E.d_pos, g_cisa.win,
                                                      g_cisa.all ? 0 : g_cisa.n_sparse_blks, g_cisa.d_dec_sel, g_cisa.d_dec_nsel,
                                                      E.pm, E.pl, E.po);
    k_attn_merge<><<<NQ, HD>>>(E.pm, E.pl, E.po, nch, P + OFF_SINK, P + OFF_GATE, E.att);
}

void cisa_decode_lat(int slot, const Layer& Y, Slot& S, float* P) {
    const int vi = Ink2Cisa::visit_idx(slot);
    const Ink2Latent::Visit& V = g_latent.v[vi];
    lat_prepare_decode(V, Y, S, P);
    if (g_cisa.fused) {
        switch (V.rank) {
            case 256: cisa_fused_lat<256>(S, vi, P, V); return;
            case 384: cisa_fused_lat<384>(S, vi, P, V); return;
            case 512: cisa_fused_lat<512>(S, vi, P, V); return;
        }
    }
    cisa_select_decode<true>(vi, S, g_latent.d_q, V.rank, V.fmt);
    const int nch = g_cisa.all ? E.nchunk_full : g_cisa.decode_nch();
    k_cisa_decode_partial_lat<<<dim3(NQ, nch), 128, (size_t) V.rank * sizeof(float)>>>(
        g_latent.d_q, S.K, S.ksc, E.rel, S.cap, E.d_pos, V.rank, V.fmt, g_cisa.win, g_cisa.all ? 0 : g_cisa.n_sparse_blks,
        g_cisa.d_dec_sel, g_cisa.d_dec_nsel, E.pm, E.pl, g_latent.d_po,
        g_cisa.d_exact_logits, g_cisa.d_shortlist, g_cisa.d_shortlist_count);
    k_lat_attn_merge<<<NQ, HD, nch * sizeof(float)>>>(E.pm, E.pl, g_latent.d_po, nch, g_latent.d_sink, P + OFF_GATE,
                                                    V.d_mu, V.d_Rvt, E.att, V.rank);
}

// ---------------------------------------------------------------------------------------------------------------------
// Prefill CISA selection & sparse attention

__global__ void kb_cisa_unpack_sumf(const half* __restrict__ sum_idx, int n_chunks, int sum_dim, float* __restrict__ dst) {
    const int j = blockIdx.x;
    if (j >= n_chunks) return;
    const half* src = sum_idx + (size_t) j * sum_dim;
    float* out = dst + (size_t) j * sum_dim;
    for (int d2 = 2 * threadIdx.x; d2 < sum_dim; d2 += blockDim.x * 2) {
        const float2 v = __half22float2(*reinterpret_cast<const __half2*>(src + d2));
        out[d2] = v.x;
        out[d2 + 1] = v.y;
    }
}

__global__ void kb_cisa_pack_qeff_pf(const float* __restrict__ q, int sq, int T, int mode, int qdim, bool is_lat,
                                     float* __restrict__ qeff) {
    const int t = blockIdx.x, h = blockIdx.y, g = h / NREP, ri = h % NREP;
    const int stride_in = is_lat ? (NQ * qdim) : sq;
    const float qscale = is_lat ? 1.0f : rsqrtf((float) HD);
    float* dst = qeff + ((size_t) g * (NREP * T) + (size_t) t * NREP + ri) * qdim;
    if (mode == Ink2Cisa::MODE_QSHARE) {
        for (int d = threadIdx.x; d < qdim; d += blockDim.x) {
            float a = 0.0f;
            for (int r2 = 0; r2 < NREP; ++r2) a += q[(size_t) t * stride_in + (g * NREP + r2) * qdim + d];
            dst[d] = (a * (1.0f / NREP)) * qscale;
        }
    } else {
        const float* src = q + (size_t) t * stride_in + h * qdim;
        for (int d = threadIdx.x; d < qdim; d += blockDim.x) dst[d] = src[d] * qscale;
    }
}

// Per 16-query block & head: pool max over queries, then select anchor 0 + topk chunks
__global__ void kb_cisa_pf_max_select(const float* __restrict__ sc_g, int g, int max_javail, int pos0, int T, int win,
                                      int topk, int mode, int* __restrict__ qb_sel, int* __restrict__ qb_nsel) {
    __shared__ float block_sc[4096];   // up to max_javail <= 4096 (262K); fallback clamp
    __shared__ float sm_val[8];
    __shared__ int sm_idx[8];
    const int qb = blockIdx.x, ri = blockIdx.y, h = g * NREP + ri, tid = threadIdx.x;
    const int t0 = qb * 16, nq = min(16, T - t0);
    const int pa = pos0 + t0;
    const int local_start = (max(0, pa - win + 1) / Ink2Cisa::CISA_BLK) * Ink2Cisa::CISA_BLK;
    const int j_avail = min(local_start / Ink2Cisa::CISA_BLK, max_javail);
    int* out_sel = qb_sel + ((size_t) qb * NQ + h) * Ink2Cisa::MAX_SEL;
    if (j_avail <= 1 + topk) {
        for (int j = tid; j < j_avail; j += blockDim.x) out_sel[j] = j;
        if (tid == 0) qb_nsel[(size_t) qb * NQ + h] = j_avail;
        return;
    }
    for (int j = 1 + tid; j < j_avail; j += blockDim.x) {
        float mx = -INFINITY;
        for (int k = 0; k < nq; ++k) {
            if (mode == Ink2Cisa::MODE_GQA_MAX) {
                for (int r2 = 0; r2 < NREP; ++r2)
                    mx = fmaxf(mx, sc_g[(size_t) ((t0 + k) * NREP + r2) * max_javail + j]);
            } else {
                mx = fmaxf(mx, sc_g[(size_t) ((t0 + k) * NREP + ri) * max_javail + j]);
            }
        }
        if (j < 4096) block_sc[j] = isfinite(mx) ? mx : -FLT_MAX;
    }
    __syncthreads();
    if (tid == 0) out_sel[0] = 0;
    const int wp = tid >> 5, lane = tid & 31, lim = min(j_avail, 4096);
    for (int pick = 0; pick < topk; ++pick) {
        float lv = -INFINITY;
        int li = -1;
        for (int j = 1 + tid; j < lim; j += blockDim.x) {
            const float v = block_sc[j];
            if (v > lv) { lv = v; li = j; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, lv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, li, off);
            if (ov > lv) { lv = ov; li = oi; }
        }
        if (lane == 0) { sm_val[wp] = lv; sm_idx[wp] = li; }
        __syncthreads();
        if (tid == 0) {
            float bv = -INFINITY;
            int bi = 1;
            for (int w = 0; w < 8; ++w) {
                if (sm_val[w] > bv) { bv = sm_val[w]; bi = sm_idx[w]; }
            }
            out_sel[1 + pick] = bi;
            block_sc[bi] = -INFINITY;
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int ns = 1 + topk;
        qb_nsel[(size_t) qb * NQ + h] = ns;
        for (int i = 2; i < ns; ++i) {
            const int v = out_sel[i];
            int k = i - 1;
            while (k >= 1 && out_sel[k] > v) { out_sel[k + 1] = out_sel[k]; --k; }
            out_sel[k + 1] = v;
        }
    }
}

__global__ void __launch_bounds__(256) kb_cisa_pf_attn_raw(
    const float* __restrict__ P, int sp, const void* __restrict__ K, const void* __restrict__ V,
    const __half* __restrict__ ksc, const __half* __restrict__ vsc, const float* __restrict__ rel, int cap,
    int pos0, int T, int win, const int* __restrict__ qb_sel, const int* __restrict__ qb_nsel,
    float* __restrict__ out) {
    __shared__ float Qs[16][HD + 1];
    __shared__ float KVs[64][HD + 1];
    __shared__ float Ps[16][65];
    const int qb = blockIdx.x, h = blockIdx.y, g = h / NREP, tid = threadIdx.x, qy = tid >> 4, qx = tid & 15;
    const int t0 = qb * 16, nq = min(16, T - t0);
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 16 * HD; i += 256) {
        const int r = i / HD, d = i % HD;
        Qs[r][d] = r < nq ? P[(size_t) (t0 + r) * sp + h * HD + d] : 0.0f;
    }
    float m = qy < nq ? P[(size_t) (t0 + qy) * sp + OFF_SINK + h] : 0.0f, l = 1.0f;
    float o[8] = {};
    const int pa = pos0 + t0, pb = pos0 + t0 + nq - 1;
    const int local_start = (max(0, pa - win + 1) / Ink2Cisa::CISA_BLK) * Ink2Cisa::CISA_BLK;
    const int ns = qb_nsel[(size_t) qb * NQ + h];
    const int* sel = qb_sel + ((size_t) qb * NQ + h) * Ink2Cisa::MAX_SEL;
    const int n_win_tiles = (pb - local_start + 1 + 63) / 64;
    const int total_tiles = ns + n_win_tiles;

    for (int it = 0; it < total_tiles; ++it) {
        const bool is_sparse = it < ns;
        const int k0 = is_sparse ? sel[it] * 64 : (local_start + (it - ns) * 64);
        const int kn = is_sparse ? 64 : min(64, pb - k0 + 1);
        __syncthreads();
        for (int i = tid; i < 64 * HD; i += 256) {
            const int kr = i / HD, dd = i % HD, j = k0 + kr;
            KVs[kr][dd] = (kr < kn && j <= pb) ? kv_ld1<false>(K, ksc, (size_t) (j % cap), g * HD + dd) : 0.0f;
        }
        __syncthreads();
        float s[4] = {};
        for (int dd = 0; dd < HD; ++dd) {
            const float qv = Qs[qy][dd];
#pragma unroll
            for (int c = 0; c < 4; ++c) s[c] += qv * KVs[qx + 16 * c][dd];
        }
        const int p = pos0 + t0 + qy;
        float mx = -INFINITY;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int kc = qx + 16 * c, j = k0 + kc, dist = p - j;
            const bool ok = qy < nq && kc < kn && j <= p;
            s[c] = ok ? s[c] * scale + (dist < EXTENT ? rel[((size_t) (t0 + qy) * NQ + h) * EXTENT + dist] : 0.0f) : -INFINITY;
            mx = fmaxf(mx, s[c]);
        }
        for (int w = 8; w; w >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, w));
        const float mn = fmaxf(m, mx), f = m == -INFINITY ? 0.0f : expf(m - mn);
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float e = s[c] == -INFINITY ? 0.0f : expf(s[c] - mn);
            Ps[qy][qx + 16 * c] = e;
            sum += e;
        }
        for (int w = 8; w; w >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, w);
        l = l * f + sum;
        m = mn;
#pragma unroll
        for (int u = 0; u < 8; ++u) o[u] *= f;
        __syncthreads();
        for (int i = tid; i < 64 * HD; i += 256) {
            const int kr = i / HD, dd = i % HD, j = k0 + kr;
            KVs[kr][dd] = (kr < kn && j <= pb) ? kv_ld1<true>(V, vsc, (size_t) (j % cap), g * HD + dd) : 0.0f;
        }
        __syncthreads();
        for (int k = 0; k < kn; ++k) {
            const float pw = Ps[qy][k];
#pragma unroll
            for (int u = 0; u < 8; ++u) o[u] += pw * KVs[k][qx + 16 * u];
        }
    }
    if (qy < nq) {
        const float il = 1.0f / l;
#pragma unroll
        for (int u = 0; u < 8; ++u) out[(size_t) (t0 + qy) * QD + h * HD + qx + 16 * u] = o[u] * il;
    }
}

__global__ void __launch_bounds__(256) kb_cisa_pf_attn_lat(
    const float* __restrict__ lat_q, const void* __restrict__ C, const __half* __restrict__ ksc,
    const float* __restrict__ rel, const float* __restrict__ lat_sink, int cap, int pos0, int T, int r, int fmt,
    int win, const int* __restrict__ qb_sel, const int* __restrict__ qb_nsel,
    float* __restrict__ lat_o, float* __restrict__ lat_wns) {
    __shared__ float Qs[16][65];
    __shared__ float Cs[64][65];
    __shared__ float Ps[16][65];
    const int qb = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, qy = tid >> 4, qx = tid & 15;
    const int t0 = qb * 16, nq = min(16, T - t0), nb = r / 64;
    const float sk = qy < nq ? lat_sink[(size_t) (t0 + qy) * NQ + h] : 0.0f;
    float m = sk, l = 0.0f;
    float o[64];
    for (int u = 0; u < 4 * nb; ++u) o[u] = 0.0f;
    const int pa = pos0 + t0, pb = pos0 + t0 + nq - 1;
    const int local_start = (max(0, pa - win + 1) / Ink2Cisa::CISA_BLK) * Ink2Cisa::CISA_BLK;
    const int ns = qb_nsel[(size_t) qb * NQ + h];
    const int* sel = qb_sel + ((size_t) qb * NQ + h) * Ink2Cisa::MAX_SEL;
    const int n_win_tiles = (pb - local_start + 1 + 63) / 64;
    const int total_tiles = ns + n_win_tiles;

    for (int it = 0; it < total_tiles; ++it) {
        const bool is_sparse = it < ns;
        const int k0 = is_sparse ? sel[it] * 64 : (local_start + (it - ns) * 64);
        const int kn = is_sparse ? 64 : min(64, pb - k0 + 1);
        float s[4] = {};
        for (int b = 0; b < nb; ++b) {
            const int d0 = b * 64;
            for (int i = tid; i < 16 * 64; i += 256) {
                const int qr = i >> 6, dd = i & 63;
                Qs[qr][dd] = qr < nq ? lat_q[((size_t) (t0 + qr) * NQ + h) * r + d0 + dd] : 0.0f;
            }
            for (int i = tid; i < 64 * 16; i += 256) {
                const int kr = i >> 4, dd4 = (i & 15) * 4, j = k0 + kr;
                const float4 cv = (kr < kn && j <= pb) ? lat_ld4(C, ksc, (size_t) (j % cap), r, d0 + dd4, fmt) : make_float4(0, 0, 0, 0);
                Cs[kr][dd4 + 0] = cv.x; Cs[kr][dd4 + 1] = cv.y; Cs[kr][dd4 + 2] = cv.z; Cs[kr][dd4 + 3] = cv.w;
            }
            __syncthreads();
#pragma unroll 4
            for (int dd = 0; dd < 64; ++dd) {
                const float qv = Qs[qy][dd];
#pragma unroll
                for (int c = 0; c < 4; ++c) s[c] += qv * Cs[qx + 16 * c][dd];
            }
            __syncthreads();
        }
        const int p = pos0 + t0 + qy;
        float mx = -INFINITY;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int kc = qx + 16 * c, j = k0 + kc, dist = p - j;
            const bool ok = qy < nq && kc < kn && j <= p;
            s[c] = ok ? s[c] + (dist < EXTENT ? rel[((size_t) (t0 + qy) * NQ + h) * EXTENT + dist] : 0.0f) : -INFINITY;
            mx = fmaxf(mx, s[c]);
        }
        for (int w = 8; w; w >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, w));
        const float mn = fmaxf(m, mx), f = m == -INFINITY ? 0.0f : expf(m - mn);
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float e = s[c] == -INFINITY ? 0.0f : expf(s[c] - mn);
            Ps[qy][qx + 16 * c] = e;
            sum += e;
        }
        for (int w = 8; w; w >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, w);
        l = l * f + sum;
        m = mn;
        for (int u = 0; u < 4 * nb; ++u) o[u] *= f;
        __syncthreads();
        for (int b = 0; b < nb; ++b) {
            const int d0 = b * 64;
            for (int i = tid; i < 64 * 16; i += 256) {
                const int kr = i >> 4, dd4 = (i & 15) * 4, j = k0 + kr;
                const float4 cv = (kr < kn && j <= pb) ? lat_ld4(C, ksc, (size_t) (j % cap), r, d0 + dd4, fmt) : make_float4(0, 0, 0, 0);
                Cs[kr][dd4 + 0] = cv.x; Cs[kr][dd4 + 1] = cv.y; Cs[kr][dd4 + 2] = cv.z; Cs[kr][dd4 + 3] = cv.w;
            }
            __syncthreads();
            for (int k = 0; k < kn; ++k) {
                const float pw = Ps[qy][k];
#pragma unroll
                for (int u = 0; u < 4; ++u) o[b * 4 + u] += pw * Cs[k][qx + 16 * u];
            }
            __syncthreads();
        }
    }
    if (qy < nq) {
        const float il = 1.0f / (l + (sk == -INFINITY ? 0.0f : expf(sk - m)));
        for (int b = 0; b < nb; ++b) {
#pragma unroll
            for (int u = 0; u < 4; ++u)
                lat_o[((size_t) (t0 + qy) * NQ + h) * r + b * 64 + qx + 16 * u] = o[b * 4 + u] * il;
        }
        if (qx == 0) lat_wns[(size_t) (t0 + qy) * NQ + h] = l * il;
    }
}

void cisa_prefill_build_and_select(cublasHandle_t cb, int slot, Slot& S, const float* q_ptr, int sq, int T, int pos0,
                                   bool is_lat, bool& use_sparse_out) {
    use_sparse_out = false;
    if (!g_cisa.active || g_cisa.all || g_cisa.exact || pos0 < 0) return;
    const int vi = Ink2Cisa::visit_idx(slot);
    if (!g_cisa.visit_enabled(vi)) return;
    const int sum_dim = g_cisa.sum_dim[vi];
    const int j_first = pos0 / Ink2Cisa::CISA_BLK;
    const int j_last = (pos0 + T) / Ink2Cisa::CISA_BLK - 1;
    if (j_last >= j_first) {
        cisa_index_chunks(vi, S, j_first, j_last - j_first + 1, is_lat);
    }
    if (!g_cisa.sparse_prefill) return;

    const int max_local = (std::max(0, pos0 + T - 1 - g_cisa.win + 1) / Ink2Cisa::CISA_BLK) * Ink2Cisa::CISA_BLK;
    const int max_javail = max_local / Ink2Cisa::CISA_BLK;
    if (max_javail <= 1 + g_cisa.topk) return;   // short context: run dense exact path

    use_sparse_out = true;
    const int qdim = is_lat ? sum_dim : HD;
    kb_cisa_unpack_sumf<<<max_javail, 256>>>(g_cisa.d_sum[vi], max_javail, sum_dim, g_cisa.d_pf_sumf);
    kb_cisa_pack_qeff_pf<<<dim3(T, NQ), 128>>>(q_ptr, sq, T, g_cisa.mode, qdim, is_lat, g_cisa.d_pf_qeff);
    const float one = 1.0f, zero = 0.0f;
    const int nqg = NREP * T, nqb = (T + 15) / 16;
    for (int g = 0; g < NKV; ++g) {
        const float* Qg = g_cisa.d_pf_qeff + (size_t) g * nqg * qdim;
        const float* Mg = g_cisa.d_pf_sumf + (is_lat ? 0 : g * HD);
        if (cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, max_javail, nqg, qdim, &one, Mg, CUDA_R_32F, sum_dim, Qg,
                         CUDA_R_32F, qdim, &zero, g_cisa.d_pf_scores, CUDA_R_32F, max_javail,
                         CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "cisa: prefill score gemm failed\n");
            std::exit(1);
        }
        kb_cisa_pf_max_select<<<dim3(nqb, NREP), 256>>>(g_cisa.d_pf_scores, g, max_javail, pos0, T, g_cisa.win,
                                                         g_cisa.topk, g_cisa.mode, g_cisa.d_pf_sel, g_cisa.d_pf_nsel);
    }
}

bool cisa_prefill_raw(cublasHandle_t cb, int slot, Slot& S, const float* P, int np, const float* rel, int T, int pos0,
                      float* att) {
    bool use_sparse = false;
    cisa_prefill_build_and_select(cb, slot, S, P, np, T, pos0, false, use_sparse);
    if (!use_sparse) return false;
    kb_cisa_pf_attn_raw<<<dim3((T + 15) / 16, NQ), 256>>>(P, np, S.K, S.V, S.ksc, S.vsc, rel, S.cap, pos0, T,
                                                          g_cisa.win, g_cisa.d_pf_sel, g_cisa.d_pf_nsel, att);
    return true;
}

bool cisa_prefill_lat(cublasHandle_t cb, int slot, Slot& S, int np, const float* lat_q,
                      const float* lat_sink, const float* rel, const float* gate, const float* mu, const float* Rvt,
                      int T, int pos0, int rank, int fmt, float* att) {
    bool use_sparse = false;
    cisa_prefill_build_and_select(cb, slot, S, lat_q, rank, T, pos0, true, use_sparse);
    if (!use_sparse) return false;
    kb_cisa_pf_attn_lat<<<dim3((T + 15) / 16, NQ), 256>>>(lat_q, S.K, S.ksc, rel, lat_sink, S.cap, pos0, T, rank, fmt,
                                                          g_cisa.win, g_cisa.d_pf_sel, g_cisa.d_pf_nsel,
                                                          g_latent.d_pf_o, g_latent.d_pf_wns);
    kb_lat_v_recon<<<dim3((T + 15) / 16, NQ), 128>>>(g_latent.d_pf_o, g_latent.d_pf_wns, gate, np, mu, Rvt, att, T, rank);
    return true;
}
