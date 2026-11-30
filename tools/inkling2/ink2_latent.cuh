#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct Ink2Latent {
    static constexpr int NV = 8;
    static constexpr int D = 2 * KVD;
    static constexpr int LAT_G = 64;
    static constexpr int MAX_R = 1024;
    static constexpr uint64_t MAGIC = 0x3254414C324B4E49ULL;   // "INK2LAT2"

    enum Fmt { FMT_F32 = 0, FMT_BF16 = 1, FMT_FP8 = 2, FMT_I8 = 3, FMT_I4 = 4 };
    static constexpr const char* FORMAT_NAMES[] = {"f32", "bf16", "fp8", "i8", "i4"};

    struct Visit {
        int rank = 0;
        int fmt = FMT_F32;
        float* d_mu = nullptr;    // [2048]
        float* d_P = nullptr;     // [rank, 2048]
        float* d_Rk = nullptr;    // [1024, rank]
        float* d_Rvt = nullptr;   // [8, rank, 128] (transposed per KV group for coalesced reads)
    };

    static constexpr int FULL_SLOTS[NV] = {5, 11, 17, 29, 35, 41, 47, 23};

    bool active = false;
    bool tiled_decode = false;
    bool share_prefill = false;
    int fmt = FMT_F32;
    unsigned mask = 0xffu;
    int max_r = 0;
    Visit v[NV];

    static constexpr int KS_TC = 1024;
    static constexpr int TILE_DECODE = 8;
    float *d_xc = nullptr, *d_c = nullptr, *d_q = nullptr, *d_sink = nullptr, *d_po = nullptr;
    float *d_pf_xc = nullptr, *d_pf_c = nullptr, *d_pf_q = nullptr, *d_pf_sink = nullptr, *d_pf_o = nullptr, *d_pf_wns = nullptr;
    float *d_pf_qg = nullptr, *d_pf_cf = nullptr, *d_pf_ph = nullptr;
    float *d_pf_s = nullptr, *d_pf_do = nullptr, *d_pf_og = nullptr, *d_pf_mlf = nullptr;
    static constexpr int visit_idx(int slot) {
        for (int vi = 0; vi < NV; ++vi) {
            if (FULL_SLOTS[vi] == slot) return vi;
        }
        return -1;
    }

    bool visit_enabled(int vi) const { return active && vi >= 0 && vi < NV && ((mask >> vi) & 1u) != 0; }
    bool slot_enabled(int slot) const { return visit_enabled(visit_idx(slot)); }

    static int parse_fmt(const std::string& format) {
        if (format == "fp32") return FMT_F32;
        if (format == "e4m3") return FMT_FP8;
        for (int i = FMT_F32; i <= FMT_I4; ++i) if (format == FORMAT_NAMES[i]) return i;
        std::fprintf(stderr, "latent: unknown format %s\n", format.c_str());
        std::exit(1);
    }

    void init_from_env() {
        const char* p = std::getenv("INK2_KV_LATENT");
        if (!p || !p[0]) return;
        active = true;
        if (const char* f = std::getenv("INK2_LATENT_SHARE_PREFILL")) share_prefill = std::atoi(f) != 0;
        if (const char* d = std::getenv("INK2_LATENT_DIRECT"); d && std::atoi(d) == 0) {
            std::fprintf(stderr, "latent: the runtime supports direct latent attention only\n");
            std::exit(1);
        }
        if (const char* f = std::getenv("INK2_LATENT_FMT")) fmt = parse_fmt(f);
        for (auto& visit : v) visit.fmt = fmt;
        if (const char* f = std::getenv("INK2_LATENT_FORMATS")) {
            const std::string formats(f);
            size_t start = 0;
            for (int i = 0; i < NV; ++i) {
                const size_t end = formats.find(',', start);
                if ((end == std::string::npos) != (i == NV - 1)) {
                    std::fprintf(stderr, "latent: INK2_LATENT_FORMATS needs eight comma-separated formats\n");
                    std::exit(1);
                }
                v[i].fmt = parse_fmt(formats.substr(start, end - start));
                start = end + 1;
            }
        }
        if (const char* k = std::getenv("INK2_LATENT_DECODE")) {
            if (std::strcmp(k, "tiled") == 0) tiled_decode = true;
            else if (std::strcmp(k, "legacy") != 0) {
                std::fprintf(stderr, "latent: INK2_LATENT_DECODE expects legacy or tiled\n");
                std::exit(1);
            }
        }
        if (const char* m = std::getenv("INK2_LATENT_MASK")) mask = (unsigned) std::strtoul(m, nullptr, 16);

        FILE* f = std::fopen(p, "rb");
        if (!f) { std::fprintf(stderr, "latent: cannot open %s\n", p); std::exit(1); }
        uint64_t mg = 0;
        int nv = 0, dim = 0;
        int ranks[NV] = {};
        bool ok = std::fread(&mg, 8, 1, f) == 1 && mg == MAGIC
               && std::fread(&nv, 4, 1, f) == 1 && nv == NV
               && std::fread(&dim, 4, 1, f) == 1 && dim == D
               && std::fread(ranks, 4, NV, f) == NV;
        if (!ok) { std::fprintf(stderr, "latent: invalid INK2LAT2 header in %s\n", p); std::exit(1); }

        size_t weight_bytes = 0;
        for (int i = 0; i < NV; ++i) {
            const int r = ranks[i];
            if (r <= 0 || r > MAX_R || r % LAT_G != 0) {
                std::fprintf(stderr, "latent: visit %d rank %d must be multiple of %d <= %d\n", i, r, LAT_G, MAX_R);
                std::exit(1);
            }
            std::vector<float> mu(D), P((size_t) r * D), R((size_t) D * r);
            ok = std::fread(mu.data(), 4, mu.size(), f) == mu.size()
              && std::fread(P.data(), 4, P.size(), f) == P.size()
              && std::fread(R.data(), 4, R.size(), f) == R.size();
            if (!ok) { std::fprintf(stderr, "latent: truncated file %s at visit %d\n", p, i); std::exit(1); }
            if (!visit_enabled(i)) continue;
            Visit& vi = v[i];
            vi.rank = r;
            max_r = std::max(max_r, r);
            vi.d_mu = dfloats(mu.size());
            vi.d_P = dfloats(P.size());
            CK(cudaMemcpy(vi.d_mu, mu.data(), mu.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(vi.d_P, P.data(), P.size() * 4, cudaMemcpyHostToDevice));
            weight_bytes += (mu.size() + P.size()) * 4;
            vi.d_Rk = dfloats((size_t) KVD * r);
            vi.d_Rvt = dfloats((size_t) KVD * r);
            CK(cudaMemcpy(vi.d_Rk, R.data(), (size_t) KVD * r * 4, cudaMemcpyHostToDevice));
            std::vector<float> Rvt((size_t) KVD * r);
            for (int g = 0; g < NKV; ++g)
                for (int row = 0; row < HD; ++row)
                    for (int col = 0; col < r; ++col)
                        Rvt[((size_t) g * r + col) * HD + row] = R[(size_t) (KVD + g * HD + row) * r + col];
            CK(cudaMemcpy(vi.d_Rvt, Rvt.data(), Rvt.size() * 4, cudaMemcpyHostToDevice));
            weight_bytes += (size_t) D * r * 4;
        }
        std::fclose(f);
        std::fprintf(stderr, "latent: %s fmt=%s decode=%s mask=0x%02x ranks=[", p, FORMAT_NAMES[fmt],
                     tiled_decode ? "tiled" : "legacy", mask);
        for (int i = 0; i < NV; ++i) std::fprintf(stderr, "%s%d", i ? "," : "", visit_enabled(i) ? v[i].rank : 0);
        std::fprintf(stderr, "] visit_formats=[");
        for (int i = 0; i < NV; ++i) std::fprintf(stderr, "%s%s", i ? "," : "", FORMAT_NAMES[v[i].fmt]);
        std::fprintf(stderr, "] weights=%.1f MiB\n", weight_bytes / 1048576.0);
    }

    void alloc_decode_scratch(int nc) {
        if (!active || max_r <= 0) return;
        d_xc = dfloats(D);
        d_c = dfloats(max_r);
        d_q = dfloats((size_t) NQ * max_r);
        d_sink = dfloats(NQ);
        d_po = dfloats((size_t) NQ * nc * max_r);
    }

    size_t cell_bytes(int slot, int a) const {
        const int vi = visit_idx(slot);
        if (!visit_enabled(vi)) return 0;
        const int r = v[vi].rank, fmt = v[vi].fmt;
        const size_t eb = fmt == FMT_F32 ? 4 : fmt == FMT_BF16 ? 2 : 1;
        switch (a) {
        case 0: return fmt == FMT_I4 ? (size_t) r / 2 : (size_t) r * eb;
        case 1: return 0;
        case 2: return fmt >= FMT_FP8 ? (size_t) (r / (fmt == FMT_I4 ? 32 : LAT_G)) * 2 : 0;
        default: return 0;
        }
    }

};

Ink2Latent g_latent;

bool lat_direct_slot(int slot) { return g_latent.slot_enabled(slot); }
size_t lat_slot_cell_bytes(int slot, int a) {
    return lat_direct_slot(slot) ? g_latent.cell_bytes(slot, a) : kv_cell_bytes(a);
}

// ---------------------------------------------------------------------------------------------------------------------
// Latent load / quantize helpers (block 64 = LAT_G for store)

__device__ __forceinline__ float2 lat_fp8_pair(uint32_t bytes) {
    // The FP16 bit pattern has the same mantissa and a bias larger by eight.
    const uint32_t bits = ((bytes & 0x007f007fu) << 7) | ((bytes & 0x00800080u) << 8);
    return __half22float2(*reinterpret_cast<const __half2*>(&bits));
}

__device__ __forceinline__ float4 lat_fp8_unpack(uint32_t packed, float scale) {
    const uint32_t magnitude = packed & 0x7f7f7f7fu;
    const uint32_t nonfinite = (magnitude + 0x01010101u) & 0x80808080u;
    if (nonfinite != 0) {
        const __half2_raw lo = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) packed, __NV_E4M3);
        const __half2_raw hi = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (packed >> 16), __NV_E4M3);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&lo));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&hi));
        return make_float4(a.x * scale, a.y * scale, b.x * scale, b.y * scale);
    }
    const float factor = scale * 256.0f;
    const float2 a = lat_fp8_pair(__byte_perm(packed, 0, 0x5140));
    const float2 b = lat_fp8_pair(__byte_perm(packed, 0, 0x5342));
    return make_float4(a.x * factor, a.y * factor, b.x * factor, b.y * factor);
}

__device__ __forceinline__ float4 lat_ld4(const void* C, const __half* sc, size_t row, int r, int d, int fmt) {
    if (fmt == 0) return *reinterpret_cast<const float4*>(static_cast<const float*>(C) + row * r + d);
    if (fmt == 1) {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(C) + row * r + d);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        return make_float4(a.x, a.y, b.x, b.y);
    }
    if (fmt == Ink2Latent::FMT_I4) {
        const unsigned codes = *reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(C) + row * (r / 2) + d / 2);
        const float f = __half2float(sc[row * (r / 32) + d / 32]);
        return make_float4((int(codes & 15) - 8) * f, (int((codes >> 4) & 15) - 8) * f,
                           (int((codes >> 8) & 15) - 8) * f, (int(codes >> 12) - 8) * f);
    }
    const uint32_t u = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(C) + row * r + d);
    const float f = __half2float(sc[row * (r / Ink2Latent::LAT_G) + (d / Ink2Latent::LAT_G)]);
    if (fmt == Ink2Latent::FMT_I8) {
        return make_float4(static_cast<int8_t>(u) * f, static_cast<int8_t>(u >> 8) * f,
                           static_cast<int8_t>(u >> 16) * f, static_cast<int8_t>(u >> 24) * f);
    }
    return lat_fp8_unpack(u, f);
}

__global__ void kb_lat_store(const float* __restrict__ src, int r, void* __restrict__ K, __half* __restrict__ ksc,
                             int cap, int pos0, const int* __restrict__ d_pos, int fmt) {
    const int p0 = d_pos ? *d_pos : VPOS(pos0);
    const int g = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int d = g * Ink2Latent::LAT_G + i;
    const size_t row = (size_t) ((p0 + t) % cap);
    const float x = src[(size_t) t * r + d];
    if (fmt == 0) {
        static_cast<float*>(K)[row * r + d] = x;
        return;
    }
    if (fmt == 1) {
        static_cast<__nv_bfloat16*>(K)[row * r + d] = __float2bfloat16_rn(x);
        return;
    }
    if (fmt == Ink2Latent::FMT_I4) {
        const float peak = warp_max(fabsf(x));
        float best_error = INFINITY;
        __half scale = __float2half_rn(0.0f);
        int code = 8;
        // Fit a separate scale per warp. Try two clips when a large value dominates the group's range.
#pragma unroll
        for (int attempt = 0; attempt < 3; ++attempt) {
            const float clip = 1.0f - 0.15f * attempt;
            const __half candidate = __float2half_rn(peak * (clip / 7.0f));
            const float f = __half2float(candidate);
            const int q = f > 0.0f ? max(-7, min(7, __float2int_rn(x / f))) : 0;
            const float e = x - q * f;
            const float err = __shfl_sync(0xffffffffu, warp_sum(e * e), 0);
            if (err < best_error) { best_error = err; scale = candidate; code = q + 8; }
        }
        const int next = __shfl_down_sync(0xffffffffu, code, 1);
        if (!(i & 1)) static_cast<uint8_t*>(K)[row * (r / 2) + d / 2] = (uint8_t) (code | (next << 4));
        if (!(i & 31)) ksc[row * (r / 32) + d / 32] = scale;
        return;
    }
    __shared__ float wm[2];
    const float m = warp_max(fabsf(x));
    if (!(i & 31)) wm[i >> 5] = m;
    __syncthreads();
    const bool i8 = fmt == Ink2Latent::FMT_I8;
    const __half sh = __float2half_rn(fmaxf(wm[0], wm[1]) / (i8 ? 127.0f : 448.0f));
    const float f = __half2float(sh);
    uint8_t q = 0;
    if (f > 0.0f) {
        q = i8 ? (uint8_t) max(-127, min(127, __float2int_rn(x / f)))
               : (uint8_t) __nv_cvt_float_to_fp8(x / f, __NV_SATFINITE, __NV_E4M3);
    }
    static_cast<uint8_t*>(K)[row * r + d] = q;
    if (i == 0) ksc[row * (r / Ink2Latent::LAT_G) + g] = sh;
}

__global__ void k_lat_gemv_1(const float* __restrict__ x, const float* __restrict__ W, float* __restrict__ y, int m, int n) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= m) return;
    const int lane = threadIdx.x & 31;
    const float* wr = W + (size_t) row * n;
    float a = 0.0f;
    for (int i = 4 * lane; i < n; i += 128) {
        const float4 xv = *reinterpret_cast<const float4*>(x + i);
        const float4 wv = *reinterpret_cast<const float4*>(wr + i);
        a += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
    }
    a = warp_sum(a);
    if (lane == 0) y[row] = a;
}

__global__ void k_attn_prep_lat(float* q, const float* q_scale, float* rs, const float* rel_scale, const float* rel_proj,
                                float* rel, const float* k, const float* v, float* khist, float* vhist,
                                const float* kw, const float* vw, const float* mu, float* xc, const int* d_pos) {
    const int b = blockIdx.x;
    if (b < NQ) {
        head_clip1(q, q_scale, HD, QK_CLIP, 1, *d_pos, b);
    } else if (b < 2 * NQ) {
        const int h = b - NQ;
        head_clip1(rs, rel_scale, DREL, REL_CLIP, 1, *d_pos, h);
        __syncthreads();
        for (int d = threadIdx.x; d < EXTENT; d += blockDim.x) {
            float a = 0.0f;
#pragma unroll
            for (int r = 0; r < DREL; ++r) a += rs[h * DREL + r] * rel_proj[r * EXTENT + d];
            rel[h * EXTENT + d] = a;
        }
    } else {
        const int g = b - 2 * NQ, i = threadIdx.x, c = g * HD + i, p = *d_pos;
        const float kv = dyn_conv1(k[c], k + KVD, khist, kw, KVD, c, p);
        const float vv = dyn_conv1(v[c], v + KVD, vhist, vw, KVD, c, p);
        const float kn = sqrtf(block_sum(kv * kv));
        const float vr = rsqrtf(block_sum(vv * vv) / HD + EPS);
        xc[c] = kv * fminf(QK_CLIP / (kn + 1e-6f), 1.0f) - mu[c];
        xc[KVD + c] = vv * vr - mu[KVD + c];
    }
}

__global__ void kb_kv_norm_pack(const float* __restrict__ kc, const float* __restrict__ vc, const float* __restrict__ mu,
                                float* __restrict__ xc) {
    const int g = blockIdx.x, t = blockIdx.y, i = threadIdx.x, c = g * HD + i;
    const float kv = kc[(size_t) t * KVD + c], vv = vc[(size_t) t * KVD + c];
    const float kn = sqrtf(block_sum(kv * kv));
    const float vr = rsqrtf(block_sum(vv * vv) / HD + EPS);
    float* o = xc + (size_t) t * (2 * KVD);
    o[c] = kv * fminf(QK_CLIP / (kn + 1e-6f), 1.0f) - mu[c];
    o[KVD + c] = vv * vr - mu[KVD + c];
}

// Query absorption for T tokens (or T=1): grid ((T + 15) / 16, NQ), block 128
template <int TILE_Q = 16>
__global__ void kb_lat_q_absorb(const float* __restrict__ P, int sp, const float* __restrict__ mu,
                                const float* __restrict__ Rk, float* __restrict__ lat_q, float* __restrict__ lat_sink,
                                int T, int r) {
    __shared__ float qs[TILE_Q][HD];
    const int t0 = blockIdx.x * TILE_Q, h = blockIdx.y, g = h / NREP, tid = threadIdx.x;
    const int nq = TILE_Q == 1 ? 1 : min(TILE_Q, T - t0);
    const float scale = rsqrtf((float) HD);
    const float muk = mu[g * HD + tid];
    for (int k = 0; k < nq; ++k) {
        const float qv = P[(size_t) (t0 + k) * sp + h * HD + tid];
        qs[k][tid] = qv;
        const float b = block_sum(qv * muk) * scale;
        if (tid == 0) lat_sink[(size_t) (t0 + k) * NQ + h] = P[(size_t) (t0 + k) * sp + OFF_SINK + h] - b;
    }
    __syncthreads();
    const float* Rkg = Rk + (size_t) g * HD * r;
    for (int d = tid; d < r; d += 128) {
        float acc[TILE_Q];
#pragma unroll
        for (int k = 0; k < TILE_Q; ++k) acc[k] = 0.0f;
        for (int i = 0; i < HD; ++i) {
            const float rv = Rkg[(size_t) i * r + d];
            for (int k = 0; k < nq; ++k) acc[k] += qs[k][i] * rv;
        }
        for (int k = 0; k < nq; ++k) lat_q[((size_t) (t0 + k) * NQ + h) * r + d] = acc[k] * scale;
    }
}

// Decode partial latent attention: grid (NKV, nch), block 128
template <int MAX_DB, bool TIMED = false>
__global__ void k_lat_attn_partial_gqa(const float* __restrict__ lat_q, const void* __restrict__ C,
                                       const __half* __restrict__ ksc, const float* __restrict__ rel, int cap,
                                       const int* __restrict__ d_pos, int r, int fmt, float* __restrict__ pm,
                                       float* __restrict__ pl, float* __restrict__ po_lat, unsigned long long* times = nullptr) {
    extern __shared__ float sm[];
    float* qs = sm;   // [NREP * r]
    __shared__ float lg[NREP][CHUNK];
    __shared__ float4 red[NREP][4][HD / 4];
    const int g = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wp = tid / 32;
    const int h0 = g * NREP;
    const int pos = *d_pos;
    const int span = pos + 1;
    const int d0 = c * CHUNK, n = min(CHUNK, span - d0);
    const size_t nch = gridDim.y;
    if (n <= 0) {
        if (!tid)
#pragma unroll
            for (int ri = 0; ri < NREP; ++ri) {
                const size_t part = (size_t) (h0 + ri) * nch + c;
                pm[part] = -INFINITY;
                pl[part] = 0.0f;
            }
        for (int base = 0; base < r; base += 128)
#pragma unroll
            for (int ri = 0; ri < NREP; ++ri)
                if (base + tid < r) po_lat[((size_t) (h0 + ri) * nch + c) * r + base + tid] = 0.0f;
        return;
    }
    for (int d = tid; d < r; d += 128)
#pragma unroll
        for (int ri = 0; ri < NREP; ++ri) qs[ri * r + d] = lat_q[(h0 + ri) * r + d];
    __syncthreads();
    const unsigned long long score_start = TIMED ? clock64() : 0;
    const int r0 = (pos - d0) % cap;
    {
        const int sub = lane & 7;
        for (int k0 = wp * 4; k0 < n; k0 += 16) {
            const int k = k0 + (lane >> 3);
            float a[NREP] = {};
            if (k < n) {
                const int row = r0 - k < 0 ? r0 - k + cap : r0 - k;
                for (int d = 4 * sub; d < r; d += 32) {
                    const float4 cv = lat_ld4(C, ksc, (size_t) row, r, d, fmt);
#pragma unroll
                    for (int ri = 0; ri < NREP; ++ri) {
                        const float4 qv = *reinterpret_cast<const float4*>(&qs[ri * r + d]);
                        a[ri] += qv.x * cv.x + qv.y * cv.y + qv.z * cv.z + qv.w * cv.w;
                    }
                }
            }
#pragma unroll
            for (int ri = 0; ri < NREP; ++ri) {
                a[ri] += __shfl_xor_sync(0xffffffffu, a[ri], 4);
                a[ri] += __shfl_xor_sync(0xffffffffu, a[ri], 2);
                a[ri] += __shfl_xor_sync(0xffffffffu, a[ri], 1);
            }
            const int dist = d0 + k;
            if (!sub && k < n) {
#pragma unroll
                for (int ri = 0; ri < NREP; ++ri)
                    lg[ri][k] = a[ri] + (!TIMED && dist < EXTENT ? rel[(h0 + ri) * EXTENT + dist] : 0.0f);
            }
        }
    }
    __syncthreads();
    const unsigned long long bias_start = TIMED ? clock64() : 0;
    if constexpr (TIMED) {
        for (int k = tid; k < n && d0 + k < EXTENT; k += HD) {
            for (int ri = 0; ri < NREP; ++ri) lg[ri][k] += rel[(h0 + ri) * EXTENT + d0 + k];
        }
        __syncthreads();
    }
    const unsigned long long softmax_start = TIMED ? clock64() : 0;
    float mx[NREP], s[NREP];
#pragma unroll
    for (int ri = 0; ri < NREP; ++ri) {
        mx[ri] = -INFINITY;
        for (int k = tid; k < n; k += blockDim.x) mx[ri] = fmaxf(mx[ri], lg[ri][k]);
        mx[ri] = block_max(mx[ri]);
        s[ri] = 0.0f;
        for (int k = tid; k < n; k += blockDim.x) {
            lg[ri][k] = expf(lg[ri][k] - mx[ri]);
            s[ri] += lg[ri][k];
        }
        s[ri] = block_sum(s[ri]);
    }
    __syncthreads();
    const unsigned long long value_start = TIMED ? clock64() : 0;
    const int ndb = (r + 127) / 128;
    float4 o4[NREP][MAX_DB];
    for (int ri = 0; ri < NREP; ++ri)
        for (int b = 0; b < MAX_DB; ++b) o4[ri][b] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = wp; k < n; k += 4) {
        const int row = r0 - k < 0 ? r0 - k + cap : r0 - k;
        float pk[NREP];
#pragma unroll
        for (int ri = 0; ri < NREP; ++ri) pk[ri] = lg[ri][k];
#pragma unroll
        for (int b = 0; b < MAX_DB; ++b) {
            if (b >= ndb) break;
            const int dc = b * 128 + 4 * lane;
            const float4 v = dc < r ? lat_ld4(C, ksc, (size_t) row, r, dc, fmt) : make_float4(0, 0, 0, 0);
#pragma unroll
            for (int ri = 0; ri < NREP; ++ri) {
                o4[ri][b].x += pk[ri] * v.x;
                o4[ri][b].y += pk[ri] * v.y;
                o4[ri][b].z += pk[ri] * v.z;
                o4[ri][b].w += pk[ri] * v.w;
            }
        }
    }
    for (int b = 0; b < ndb; ++b) {
        const int db = b * 128;
#pragma unroll
        for (int ri = 0; ri < NREP; ++ri) red[ri][wp][lane] = o4[ri][b];
        __syncthreads();
        const float* rf = reinterpret_cast<const float*>(red);
#pragma unroll
        for (int ri = 0; ri < NREP; ++ri) {
            const size_t part = (size_t) (h0 + ri) * nch + c;
            const int base = ri * 4 * HD;
            const float o = rf[base + tid] + rf[base + HD + tid] + rf[base + 2 * HD + tid] + rf[base + 3 * HD + tid];
            if (!tid && b == 0) { pm[part] = mx[ri]; pl[part] = s[ri]; }
            if (db + tid < r) po_lat[part * r + db + tid] = o;
        }
        __syncthreads();
    }
    if constexpr (TIMED) {
        if (tid == 0) {
            const size_t i = ((size_t) g * nch + c) * 4;
            times[i] = bias_start - score_start;
            times[i + 1] = softmax_start - bias_start;
            times[i + 2] = value_start - softmax_start;
            times[i + 3] = clock64() - value_start;
        }
    }
}

// Keep each latent tile on chip for both the grouped scores and the weighted sum.
template <int RANK>
__global__ void k_lat_attn_tiled(const float* __restrict__ q, const void* __restrict__ C, const __half* __restrict__ sc,
                                const float* __restrict__ rel, const int* __restrict__ d_pos, int fmt,
                                float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ po) {
    constexpr int TILE = Ink2Latent::TILE_DECODE, LD = RANK + 4;
    extern __shared__ __align__(16) float storage[];
    float* qs = storage;
    float* tile = qs + NREP * RANK;
    __shared__ float scores[NREP][TILE];
    __shared__ float m[NREP], l[NREP], rescale[NREP];
    const int tid = threadIdx.x, sub = tid % 16, row = tid / 16;
    const int h0 = blockIdx.x * NREP, part = blockIdx.y, nch = gridDim.y;
    const int p = *d_pos, first = part * CHUNK;
    const int n = min(CHUNK, p + 1 - first);
    if (n <= 0) {
        if (tid < NREP) {
            pm[(size_t) (h0 + tid) * nch + part] = -INFINITY;
            pl[(size_t) (h0 + tid) * nch + part] = 0.0f;
        }
        return;
    }
    for (int i = tid; i < NREP * RANK; i += HD) qs[i] = q[(size_t) h0 * RANK + i];
    if (tid < NREP) {
        m[tid] = -INFINITY;
        l[tid] = 0.0f;
    }
    float o[NREP][(RANK + HD - 1) / HD] = {};
    for (int k0 = 0; k0 < n; k0 += TILE) {
        const int count = min(TILE, n - k0);
        for (int i = tid; i < TILE * RANK / 4; i += HD) {
            const int k = i / (RANK / 4), d = i % (RANK / 4) * 4;
            float4 x = make_float4(0, 0, 0, 0);
            if (k < count) x = lat_ld4(C, sc, (size_t) (p - first - k0 - k), RANK, d, fmt);
            *reinterpret_cast<float4*>(tile + k * LD + d) = x;
        }
        __syncthreads();
        float dot[NREP] = {};
        for (int d = sub * 4; d < RANK; d += 64) {
            const float4 x = *reinterpret_cast<const float4*>(tile + row * LD + d);
#pragma unroll
            for (int h = 0; h < NREP; ++h) {
                const float4 y = *reinterpret_cast<const float4*>(qs + h * RANK + d);
                dot[h] += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
            }
        }
#pragma unroll
        for (int h = 0; h < NREP; ++h) {
            for (int offset = 8; offset > 0; offset >>= 1) {
                dot[h] += __shfl_xor_sync(0xffffffffu, dot[h], offset, 16);
            }
            const int dist = first + k0 + row;
            if (sub == 0) {
                scores[h][row] = row < count ? dot[h] + (dist < EXTENT ? rel[(h0 + h) * EXTENT + dist] : 0.0f)
                                             : -INFINITY;
            }
        }
        __syncthreads();
        if (tid < 32) {
            const int h = tid / TILE, k = tid % TILE;
            const float score = h < NREP ? scores[h][k] : -INFINITY;
            float mx = score;
            for (int offset = TILE / 2; offset > 0; offset >>= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, offset, TILE));
            }
            const float old_m = h < NREP ? m[h] : 0.0f;
            const float new_m = fmaxf(old_m, mx);
            const float w = score == -INFINITY ? 0.0f : expf(score - new_m);
            const float f = old_m == -INFINITY ? 0.0f : expf(old_m - new_m);
            float sum = w;
            for (int offset = TILE / 2; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset, TILE);
            }
            if (h < NREP) {
                scores[h][k] = w;
                if (k == 0) {
                    m[h] = new_m;
                    l[h] = l[h] * f + sum;
                    rescale[h] = f;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int d = 0; d < (RANK + HD - 1) / HD; ++d) {
            if (d * HD + tid < RANK) {
#pragma unroll
                for (int h = 0; h < NREP; ++h) o[h][d] *= rescale[h];
                for (int k = 0; k < count; ++k) {
                    const float x = tile[k * LD + d * HD + tid];
#pragma unroll
                    for (int h = 0; h < NREP; ++h) o[h][d] += x * scores[h][k];
                }
            }
        }
        __syncthreads();
    }
    for (int h = 0; h < NREP; ++h) {
        const size_t i = (size_t) (h0 + h) * nch + part;
        if (tid == 0) {
            pm[i] = m[h];
            pl[i] = l[h];
        }
#pragma unroll
        for (int d = 0; d < (RANK + HD - 1) / HD; ++d) {
            if (d * HD + tid < RANK) po[i * RANK + d * HD + tid] = o[h][d];
        }
    }
}

// Decode merge + post-attention value reconstruction + output gate: grid NQ, block HD (128)
__global__ void k_lat_attn_merge(const float* __restrict__ pm, const float* __restrict__ pl,
                                 const float* __restrict__ po_lat, int nchunk, const float* __restrict__ lat_sink,
                                 const float* __restrict__ gate, const float* __restrict__ mu,
                                 const float* __restrict__ Rvt, float* __restrict__ out, int r,
                                 const int* __restrict__ parts = nullptr) {
    extern __shared__ float weights[];
    __shared__ float os[HD];
    const int h = blockIdx.x, g = h / NREP, tid = threadIdx.x;
    const float sk = lat_sink[h];
    const size_t base = (size_t) h * nchunk;
    float M = sk;
    for (int c = tid; c < nchunk; c += HD) {
        const int j = parts ? parts[base + c] : c;
        if (j >= 0) M = fmaxf(M, pm[base + j]);
    }
    M = block_max(M);
    float mass = 0.0f;
    int last = -1;
    for (int c = tid; c < nchunk; c += HD) {
        const int j = parts ? parts[base + c] : c;
        const float m = j < 0 ? -INFINITY : pm[base + j];
        const float w = m == -INFINITY ? 0.0f : expf(m - M);
        weights[c] = w;
        if (j >= 0) mass += w * pl[base + j];
        if (w != 0.0f) last = c;
    }
    mass = block_sum(mass);
    const int end = (int) block_max((float) last) + 1;
    const float total = mass + (sk == -INFINITY ? 0.0f : expf(sk - M));
    const float inv = total > 0.0f ? 1.0f / total : 0.0f;
    float acc = mass * inv * mu[KVD + g * HD + tid];
    const float* Rg = Rvt + (size_t) g * r * HD;
    for (int db = 0; db < r; db += HD) {
        float o = 0.0f;
        if (db + tid < r) {
            for (int c = 0; c < end; ++c) {
                if (weights[c] != 0.0f) {
                    const int j = parts ? parts[base + c] : c;
                    o += weights[c] * po_lat[(base + j) * r + db + tid];
                }
            }
        }
        os[tid] = o * inv;
        __syncthreads();
        const int klim = min(HD, r - db);
        for (int k = 0; k < klim; ++k) acc += os[k] * Rg[(size_t) (db + k) * HD + tid];
        __syncthreads();
    }
    out[h * HD + tid] = acc * (1.0f / (1.0f + expf(-gate[h * HD + tid])));
}

// Prefill tiled causal latent attention: grid ((T + 15) / 16, NQ), block 256
__global__ void __launch_bounds__(256) kb_lat_attn(const float* __restrict__ lat_q, const void* __restrict__ C,
                                                   const __half* __restrict__ ksc, const float* __restrict__ rel,
                                                   const float* __restrict__ lat_sink, int cap, int pos0, int T, int r,
                                                   int fmt, float* __restrict__ lat_o, float* __restrict__ lat_wns) {
    pos0 = VPOS(pos0);
    __shared__ float Qs[16][65];
    __shared__ float Cs[64][65];
    __shared__ float Ps[16][65];
    const int t0 = blockIdx.x * 16, h = blockIdx.y, tid = threadIdx.x, qy = tid >> 4, qx = tid & 15;
    const int nq = min(16, T - t0), nb = r / 64;
    const float sk = qy < nq ? lat_sink[(size_t) (t0 + qy) * NQ + h] : 0.0f;
    float m = sk, l = 0.0f;
    float o[64];
    for (int u = 0; u < 4 * nb; ++u) o[u] = 0.0f;
    const int pb = pos0 + t0 + nq - 1;
    for (int k0 = 0; k0 <= pb; k0 += 64) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < nb; ++b) {
            const int d0 = b * 64;
            for (int i = tid; i < 16 * 64; i += 256) {
                const int qr = i >> 6, dd = i & 63;
                Qs[qr][dd] = qr < nq ? lat_q[((size_t) (t0 + qr) * NQ + h) * r + d0 + dd] : 0.0f;
            }
            for (int i = tid; i < 64 * 16; i += 256) {
                const int kr = i >> 4, dd4 = (i & 15) * 4, j = k0 + kr;
                const float4 cv = j <= pb ? lat_ld4(C, ksc, (size_t) (j % cap), r, d0 + dd4, fmt) : make_float4(0, 0, 0, 0);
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
            const int j = k0 + qx + 16 * c, dist = p - j;
            const bool ok = qy < nq && j <= p;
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
        const int kn = min(64, pb - k0 + 1);
        for (int b = 0; b < nb; ++b) {
            const int d0 = b * 64;
            for (int i = tid; i < 64 * 16; i += 256) {
                const int kr = i >> 4, dd4 = (i & 15) * 4, j = k0 + kr;
                const float4 cv = j <= pb ? lat_ld4(C, ksc, (size_t) (j % cap), r, d0 + dd4, fmt) : make_float4(0, 0, 0, 0);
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

// Post-attention latent value reconstruction + sigmoid gate for prefill: grid ((T + 15) / 16, NQ), block 128
__global__ void kb_lat_v_recon(const float* __restrict__ lat_o, const float* __restrict__ lat_wns,
                               const float* __restrict__ gate, int sg, const float* __restrict__ mu,
                               const float* __restrict__ Rvt, float* __restrict__ att, int T, int r) {
    __shared__ float os[16][64];
    const int t0 = blockIdx.x * 16, h = blockIdx.y, g = h / NREP, tid = threadIdx.x;
    const int nq = min(16, T - t0);
    const float muv = mu[KVD + g * HD + tid];
    float acc[16];
    for (int k = 0; k < nq; ++k) acc[k] = lat_wns[(size_t) (t0 + k) * NQ + h] * muv;
    const float* Rg = Rvt + (size_t) g * r * HD;
    for (int d0 = 0; d0 < r; d0 += 64) {
        for (int i = tid; i < 16 * 64; i += 128) {
            const int kr = i >> 6, dd = i & 63;
            os[kr][dd] = kr < nq ? lat_o[((size_t) (t0 + kr) * NQ + h) * r + d0 + dd] : 0.0f;
        }
        __syncthreads();
        for (int dd = 0; dd < 64; ++dd) {
            const float rv = Rg[(size_t) (d0 + dd) * HD + tid];
            for (int k = 0; k < nq; ++k) acc[k] += os[k][dd] * rv;
        }
        __syncthreads();
    }
    for (int k = 0; k < nq; ++k) {
        const float gv = 1.0f / (1.0f + expf(-gate[(size_t) (t0 + k) * sg + h * HD + tid]));
        att[(size_t) (t0 + k) * QD + h * HD + tid] = acc[k] * gv;
    }
}

// Fast Tensor-Core (TF32) prefill helpers (T > 8, --tc 1)

__global__ void kb_lat_pack_qg_gqa(const float* __restrict__ lat_q, float* __restrict__ qg, int T, int r) {
    const int t = blockIdx.x, h = blockIdx.y, g = h / NREP, ri = h % NREP;
    const float* src = lat_q + ((size_t) t * NQ + h) * r;
    float* dst = qg + ((size_t) g * (NREP * T) + (size_t) t * NREP + ri) * r;
    for (int d = threadIdx.x; d < r; d += blockDim.x) dst[d] = src[d];
}

__global__ void kb_lat_unpack_cf(const void* __restrict__ C, const __half* __restrict__ ksc, int k0, int kn, int cap,
                                 int r, int fmt, float* __restrict__ Cf) {
    const int j = blockIdx.x;
    if (j >= kn) return;
    const size_t row = (size_t) ((k0 + j) % cap);
    float* dst = Cf + (size_t) j * r;
    for (int d = 4 * threadIdx.x; d < r; d += blockDim.x * 4)
        *reinterpret_cast<float4*>(dst + d) = lat_ld4(C, ksc, row, r, d, fmt);
}

__global__ void kb_lat_tc_softmax(const float* __restrict__ S, const float* __restrict__ rel,
                                  const float* __restrict__ lat_sink, int g, int k0, int kn, int pos0, int T,
                                  float* __restrict__ m_arr, float* __restrict__ l_arr, float* __restrict__ f_arr,
                                  float* __restrict__ Ph) {
    const int qr = blockIdx.x, t = qr / NREP, ri = qr % NREP, h = g * NREP + ri, tid = threadIdx.x;
    const int p = pos0 + t;
    const float mo = k0 == 0 ? lat_sink[(size_t) t * NQ + h] : m_arr[qr];
    const float lo = k0 == 0 ? 0.0f : l_arr[qr];
    float sv[4];
    float mx = -INFINITY;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int j = tid + u * 256;
        if (j < kn && k0 + j <= p) {
            const int dist = p - (k0 + j);
            const float rb = dist < EXTENT ? rel[((size_t) t * NQ + h) * EXTENT + dist] : 0.0f;
            sv[u] = S[(size_t) qr * kn + j] + rb;
            mx = fmaxf(mx, sv[u]);
        } else {
            sv[u] = -INFINITY;
        }
    }
    mx = block_max(mx);
    const float mn = fmaxf(mo, mx);
    const float f = mn == -INFINITY ? 1.0f : expf(mo - mn);
    float sum = 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int j = tid + u * 256;
        if (j < kn) {
            const float e = (sv[u] == -INFINITY || mn == -INFINITY) ? 0.0f : expf(sv[u] - mn);
            Ph[(size_t) qr * kn + j] = e;
            sum += e;
        }
    }
    sum = block_sum(sum);
    if (tid == 0) {
        m_arr[qr] = mn;
        l_arr[qr] = lo * f + sum;
        f_arr[qr] = f;
    }
}

__global__ void kb_lat_tc_accum(const float* __restrict__ dO, const float* __restrict__ f_arr,
                                float* __restrict__ og, int r, int k0) {
    const int qr = blockIdx.x;
    const float f = k0 == 0 ? 0.0f : f_arr[qr];
    const float* src = dO + (size_t) qr * r;
    float* dst = og + (size_t) qr * r;
    if (k0 == 0) {
        for (int d = threadIdx.x; d < r; d += blockDim.x) dst[d] = src[d];
    } else {
        for (int d = threadIdx.x; d < r; d += blockDim.x) dst[d] = dst[d] * f + src[d];
    }
}

__global__ void kb_lat_tc_v_recon(const float* __restrict__ og, const float* __restrict__ m_arr,
                                  const float* __restrict__ l_arr, const float* __restrict__ lat_sink,
                                  const float* __restrict__ gate, int sg, const float* __restrict__ mu,
                                  const float* __restrict__ Rvt, float* __restrict__ att, int T, int r, int g) {
    __shared__ float os[16][64];
    const int t0 = blockIdx.x * 16, ri = blockIdx.y, h = g * NREP + ri, tid = threadIdx.x;
    const int nq = min(16, T - t0);
    const float muv = mu[KVD + g * HD + tid];
    float il_arr[16], acc[16];
    for (int k = 0; k < nq; ++k) {
        const int qr = (t0 + k) * NREP + ri;
        const float sk = lat_sink[(size_t) (t0 + k) * NQ + h];
        const float m = m_arr[qr], l = l_arr[qr];
        il_arr[k] = 1.0f / (l + (sk == -INFINITY ? 0.0f : expf(sk - m)));
        const float w_ns = l * il_arr[k];
        acc[k] = w_ns * muv;
    }
    const float* Rg = Rvt + (size_t) g * r * HD;
    for (int d0 = 0; d0 < r; d0 += 64) {
        for (int i = tid; i < 16 * 64; i += 128) {
            const int kr = i >> 6, dd = i & 63;
            os[kr][dd] = kr < nq ? og[((size_t) (t0 + kr) * NREP + ri) * r + d0 + dd] * il_arr[kr] : 0.0f;
        }
        __syncthreads();
        for (int dd = 0; dd < 64; ++dd) {
            const float rv = Rg[(size_t) (d0 + dd) * HD + tid];
            for (int k = 0; k < nq; ++k) acc[k] += os[k][dd] * rv;
        }
        __syncthreads();
    }
    for (int k = 0; k < nq; ++k) {
        const float gv = 1.0f / (1.0f + expf(-gate[(size_t) (t0 + k) * sg + h * HD + tid]));
        att[(size_t) (t0 + k) * QD + h * HD + tid] = acc[k] * gv;
    }
}

void lat_alloc_decode(int nc) { g_latent.alloc_decode_scratch(nc); }

void lat_alloc_prefill_vmm(size_t T) {
    if (g_latent.max_r <= 0) return;
    g_latent.d_pf_xc = pf_floats(T * Ink2Latent::D);
    g_latent.d_pf_c = pf_floats(T * g_latent.max_r);
    g_latent.d_pf_q = pf_floats(T * NQ * g_latent.max_r);
    g_latent.d_pf_sink = pf_floats(T * NQ);
    g_latent.d_pf_o = pf_floats(T * NQ * g_latent.max_r);
    g_latent.d_pf_wns = pf_floats(T * NQ);
    if (!PF.tc || T <= 8) return;
    g_latent.d_pf_qg = g_latent.d_pf_o;
    g_latent.d_pf_cf = pf_floats((size_t) Ink2Latent::KS_TC * g_latent.max_r, 1);
    g_latent.d_pf_s = pf_floats(NREP * T * Ink2Latent::KS_TC);
    g_latent.d_pf_ph = pf_floats(NREP * T * Ink2Latent::KS_TC);
    g_latent.d_pf_do = pf_floats(NREP * T * g_latent.max_r);
    g_latent.d_pf_og = g_latent.share_prefill ? g_latent.d_pf_q : pf_floats(NREP * T * g_latent.max_r);
    g_latent.d_pf_mlf = dfloats(3 * NREP * T * (g_latent.share_prefill ? NKV : 1));
}

template <int RANK>
void lat_tiled_partial(const float* q, const Slot& S, int nch, int fmt) {
    constexpr size_t bytes = (NREP * RANK + Ink2Latent::TILE_DECODE * (RANK + 4)) * sizeof(float);
    k_lat_attn_tiled<RANK><<<dim3(NKV, nch), HD, bytes>>>(q, S.K, S.ksc, E.rel, E.d_pos, fmt,
                                                        E.pm, E.pl, g_latent.d_po);
}

void lat_legacy_partial(const float* q, const Slot& S, int nch, int rank, int fmt) {
    const size_t qsm = (size_t) NREP * rank * sizeof(float);
    if (rank <= 512) {
        k_lat_attn_partial_gqa<4><<<dim3(NKV, nch), HD, qsm>>>(q, S.K, S.ksc, E.rel, S.cap, E.d_pos, rank, fmt,
                                                             E.pm, E.pl, g_latent.d_po);
    } else {
        k_lat_attn_partial_gqa<8><<<dim3(NKV, nch), HD, qsm>>>(q, S.K, S.ksc, E.rel, S.cap, E.d_pos, rank, fmt,
                                                             E.pm, E.pl, g_latent.d_po);
    }
}

void lat_decode_partial(const float* q, const Slot& S, int nch, int rank, int fmt) {
    if (g_latent.tiled_decode) {
        switch (rank) {
            case 256:  lat_tiled_partial<256>(q, S, nch, fmt); return;
            case 384:  lat_tiled_partial<384>(q, S, nch, fmt); return;
            case 512:  lat_tiled_partial<512>(q, S, nch, fmt); return;
            case 768:  lat_tiled_partial<768>(q, S, nch, fmt); return;
            case 1024: lat_tiled_partial<1024>(q, S, nch, fmt); return;
        }
    }
    lat_legacy_partial(q, S, nch, rank, fmt);
}

void lat_prepare_decode(const Ink2Latent::Visit& V, const Layer& Y, Slot& S, float* P) {
    float *q = P, *k = P + Y.off_k, *v = P + Y.off_v;
    float* rs = P + OFF_REL;
    k_attn_prep_lat<<<2 * NQ + NKV, 128>>>(q, Y.q_scale, rs, Y.rel_scale, Y.rel_proj, E.rel, k, v, S.khist, S.vhist,
                                           Y.k_static, Y.v_static, V.d_mu, g_latent.d_xc, E.d_pos);
    kb_lat_q_absorb<1><<<dim3(1, NQ), 128>>>(q, QD, V.d_mu, V.d_Rk, g_latent.d_q, g_latent.d_sink, 1, V.rank);
    k_lat_gemv_1<<<(V.rank + 7) / 8, 256>>>(g_latent.d_xc, V.d_P, g_latent.d_c, V.rank, Ink2Latent::D);
    kb_lat_store<<<dim3(V.rank / Ink2Latent::LAT_G, 1), Ink2Latent::LAT_G>>>(g_latent.d_c, V.rank, S.K, S.ksc, S.cap, 0,
                                                                            E.d_pos, V.fmt);
}

void lat_decode_attn(int slot, const Layer& Y, Slot& S, float* P, int nch) {
    const Ink2Latent::Visit& V = g_latent.v[Ink2Latent::visit_idx(slot)];
    lat_prepare_decode(V, Y, S, P);
    lat_decode_partial(g_latent.d_q, S, nch, V.rank, V.fmt);
    k_lat_attn_merge<<<NQ, HD, nch * sizeof(float)>>>(E.pm, E.pl, g_latent.d_po, nch, g_latent.d_sink, P + OFF_GATE,
                                                    V.d_mu, V.d_Rvt, E.att, V.rank);
}

bool cisa_prefill_lat(cublasHandle_t cb, int slot, Slot& S, int np, const float* lat_q,
                      const float* lat_sink, const float* rel, const float* gate, const float* mu, const float* Rvt,
                      int T, int pos0, int rank, int fmt, float* att);

void lat_prefill_attn(cublasHandle_t cb, int slot, Slot& S, const float* P, int np, const float* kc, const float* vc,
                      const float* rel, int T, int pos0, float* att) {
    const int vi = Ink2Latent::visit_idx(slot);
    const Ink2Latent::Visit& V = g_latent.v[vi];
    constexpr int D = Ink2Latent::D;
    kb_kv_norm_pack<<<dim3(NKV, T), HD>>>(kc, vc, V.d_mu, g_latent.d_pf_xc);
    const float one = 1.0f, zero = 0.0f;
    if (T <= 8) {
        for (int t = 0; t < T; ++t)
            k_lat_gemv_1<<<(V.rank + 7) / 8, 256>>>(g_latent.d_pf_xc + (size_t) t * D, V.d_P,
                                                    g_latent.d_pf_c + (size_t) t * V.rank, V.rank, D);
    } else if (cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, V.rank, T, D, &one, V.d_P, D, g_latent.d_pf_xc, D, &zero,
                           g_latent.d_pf_c, V.rank) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "latent: prefill encode sgemm failed\n");
        std::exit(1);
    }
    kb_lat_store<<<dim3(V.rank / Ink2Latent::LAT_G, T), Ink2Latent::LAT_G>>>(g_latent.d_pf_c, V.rank, S.K, S.ksc, S.cap,
                                                                            pos0, nullptr, V.fmt);
    kb_lat_q_absorb<<<dim3((T + 15) / 16, NQ), 128>>>(P, np, V.d_mu, V.d_Rk, g_latent.d_pf_q, g_latent.d_pf_sink, T, V.rank);
    if (cisa_prefill_lat(PF.cbh ? PF.cbh : cb, slot, S, np, g_latent.d_pf_q, g_latent.d_pf_sink, rel, P + OFF_GATE,
                         V.d_mu, V.d_Rvt, T, pos0, V.rank, V.fmt, att)) {
        return;
    }
    if (PF.tc && T > 8 && pos0 >= 0) {
        const int nqg = NREP * T, kend = pos0 + T;
        kb_lat_pack_qg_gqa<<<dim3(T, NQ), 256>>>(g_latent.d_pf_q, g_latent.d_pf_qg, T, V.rank);
        const auto attend_tile = [&](int g, int k0, int kn) {
            const int slot = g_latent.share_prefill ? g : 0;
            float *m_arr = g_latent.d_pf_mlf + (size_t) slot * 3 * nqg, *l_arr = m_arr + nqg, *f_arr = l_arr + nqg;
            float* og = g_latent.d_pf_og + (size_t) slot * nqg * V.rank;
            const float* Qg = g_latent.d_pf_qg + (size_t) g * nqg * V.rank;
                if (cublasGemmEx(PF.cbh, CUBLAS_OP_T, CUBLAS_OP_N, kn, nqg, V.rank, &one, g_latent.d_pf_cf, CUDA_R_32F,
                                 V.rank, Qg, CUDA_R_32F, V.rank, &zero, g_latent.d_pf_s, CUDA_R_32F, kn,
                                 CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                    std::fprintf(stderr, "latent: tc Q*C gemm failed\n");
                    std::exit(1);
                }
                kb_lat_tc_softmax<<<nqg, 256>>>(g_latent.d_pf_s, rel, g_latent.d_pf_sink, g, k0, kn, pos0, T,
                                                m_arr, l_arr, f_arr, g_latent.d_pf_ph);
                if (cublasGemmEx(PF.cbh, CUBLAS_OP_N, CUBLAS_OP_N, V.rank, nqg, kn, &one, g_latent.d_pf_cf, CUDA_R_32F,
                                 V.rank, g_latent.d_pf_ph, CUDA_R_32F, kn, &zero, g_latent.d_pf_do, CUDA_R_32F, V.rank,
                                 CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                    std::fprintf(stderr, "latent: tc P*C gemm failed\n");
                    std::exit(1);
                }
            kb_lat_tc_accum<<<nqg, 256>>>(g_latent.d_pf_do, f_arr, og, V.rank, k0);
        };
        const auto recon = [&](int g) {
            const int slot = g_latent.share_prefill ? g : 0;
            const float* m_arr = g_latent.d_pf_mlf + (size_t) slot * 3 * nqg;
            const float* og = g_latent.d_pf_og + (size_t) slot * nqg * V.rank;
            kb_lat_tc_v_recon<<<dim3((T + 15) / 16, NREP), 128>>>(og, m_arr, m_arr + nqg, g_latent.d_pf_sink,
                                                                 P + OFF_GATE, np, V.d_mu, V.d_Rvt, att, T, V.rank, g);
        };
        if (g_latent.share_prefill) {
            for (int k0 = 0; k0 < kend; k0 += Ink2Latent::KS_TC) {
                const int kn = std::min(Ink2Latent::KS_TC, kend - k0);
                kb_lat_unpack_cf<<<kn, 256>>>(S.K, S.ksc, k0, kn, S.cap, V.rank, V.fmt, g_latent.d_pf_cf);
                for (int g = 0; g < NKV; ++g) attend_tile(g, k0, kn);
            }
            for (int g = 0; g < NKV; ++g) recon(g);
        } else {
            for (int g = 0; g < NKV; ++g) {
                for (int k0 = 0; k0 < kend; k0 += Ink2Latent::KS_TC) {
                    const int kn = std::min(Ink2Latent::KS_TC, kend - k0);
                    kb_lat_unpack_cf<<<kn, 256>>>(S.K, S.ksc, k0, kn, S.cap, V.rank, V.fmt, g_latent.d_pf_cf);
                    attend_tile(g, k0, kn);
                }
                recon(g);
            }
        }
        return;
    }
    kb_lat_attn<<<dim3((T + 15) / 16, NQ), 256>>>(g_latent.d_pf_q, S.K, S.ksc, rel, g_latent.d_pf_sink, S.cap, pos0, T,
                                                  V.rank, V.fmt, g_latent.d_pf_o, g_latent.d_pf_wns);
    kb_lat_v_recon<<<dim3((T + 15) / 16, NQ), 128>>>(g_latent.d_pf_o, g_latent.d_pf_wns, P + OFF_GATE, np, V.d_mu, V.d_Rvt,
                                                     att, T, V.rank);
}
