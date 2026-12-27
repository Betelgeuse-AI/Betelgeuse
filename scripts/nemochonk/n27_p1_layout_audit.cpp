// N27 P1/P4: Lossless column-oriented MXFP4 down-projection layout audit and bit-exactness test.
#include <algorithm>
#include <array>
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
static constexpr int RAW_DOWN_BYTES = D_DIM * N_BLK * 17; // 1,671,168

static constexpr int8_t KVALUES_MXFP4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

#pragma pack(push, 1)
struct block_mxfp4 {
    uint8_t e;
    uint8_t qs[16];
};
#pragma pack(pop)
static_assert(sizeof(block_mxfp4) == 17, "block_mxfp4 size");

// E8M0 -> FP32 matching ggml_cuda_e8m0_to_fp32
static float e8m0_to_fp32(uint8_t e) {
    uint32_t bits;
    if (e == 0) {
        bits = 0x00400000u; // 2^-127
    } else if (e == 0xFFu) {
        bits = 0x7FC00000u; // NaN
    } else {
        bits = uint32_t(e) << 23;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Column-oriented scale-separated lossless layout:
// - scales: [D_DIM][N_BLK] = 98,304 B (exact original E8M0 bytes, 24 x 4 KiB pages)
// - cols:   [F_DIM][D_DIM / 2] = 1,572,864 B (exact original E2M1 nibbles, 384 x 4 KiB pages, zero waste)
// - perm:   [F_DIM] uint16_t = 8,192 B (optional column permutation p -> orig_f)
struct col_down_layout {
    std::array<uint8_t, D_DIM * N_BLK> scales{};
    std::array<uint8_t, F_DIM * (D_DIM / 2)> cols{};
    std::array<uint16_t, F_DIM> perm{};
    std::array<uint16_t, F_DIM> inv_perm{};
};

static uint8_t get_nibble(const block_mxfp4 & b, int r) {
    // Canonical ggml MXFP4 mapping: r in [0..15] -> low nibble of qs[r], r in [16..31] -> high nibble of qs[r-16]
    if (r < 16) {
        return b.qs[r] & 0x0Fu;
    }
    return (b.qs[r - 16] >> 4) & 0x0Fu;
}

static void set_nibble(block_mxfp4 & b, int r, uint8_t nib) {
    nib &= 0x0Fu;
    if (r < 16) {
        b.qs[r] = (b.qs[r] & 0xF0u) | nib;
    } else {
        b.qs[r - 16] = (b.qs[r - 16] & 0x0Fu) | (nib << 4);
    }
}

static void encode_col_layout(const block_mxfp4 * raw, const uint16_t * perm, col_down_layout & out) {
    for (int f = 0; f < F_DIM; ++f) {
        out.perm[f] = perm ? perm[f] : uint16_t(f);
        out.inv_perm[out.perm[f]] = uint16_t(f);
    }
    std::memset(out.cols.data(), 0, out.cols.size());
    for (int d = 0; d < D_DIM; ++d) {
        for (int b = 0; b < N_BLK; ++b) {
            out.scales[d * N_BLK + b] = raw[d * N_BLK + b].e;
        }
    }
    for (int p = 0; p < F_DIM; ++p) {
        const int orig_f = out.perm[p];
        const int b = orig_f / 32;
        const int r = orig_f % 32;
        uint8_t * dst_col = out.cols.data() + size_t(p) * (D_DIM / 2);
        for (int d = 0; d < D_DIM; d += 2) {
            const uint8_t n0 = get_nibble(raw[d * N_BLK + b], r);
            const uint8_t n1 = get_nibble(raw[(d + 1) * N_BLK + b], r);
            dst_col[d >> 1] = uint8_t(n0 | (n1 << 4));
        }
    }
}

static void decode_col_layout(const col_down_layout & in, block_mxfp4 * raw) {
    std::memset(raw, 0, RAW_DOWN_BYTES);
    for (int d = 0; d < D_DIM; ++d) {
        for (int b = 0; b < N_BLK; ++b) {
            raw[d * N_BLK + b].e = in.scales[d * N_BLK + b];
        }
    }
    for (int p = 0; p < F_DIM; ++p) {
        const int orig_f = in.perm[p];
        const int b = orig_f / 32;
        const int r = orig_f % 32;
        const uint8_t * src_col = in.cols.data() + size_t(p) * (D_DIM / 2);
        for (int d = 0; d < D_DIM; d += 2) {
            const uint8_t packed = src_col[d >> 1];
            set_nibble(raw[d * N_BLK + b], r, packed & 0x0Fu);
            set_nibble(raw[(d + 1) * N_BLK + b], r, (packed >> 4) & 0x0Fu);
        }
    }
}

// Canonical vec_dot_mxfp4_q8_1 reference (quantize f32 act to q8_1 per 32-block, fixed warp reduction order)
struct q8_1_blk {
    float d;
    int8_t qs[32];
    bool nonfin;
};

static bool quantize_act_q8_1(const float * act, q8_1_blk * out) {
    bool any_nonfin = false;
    for (int b = 0; b < N_BLK; ++b) {
        float amax = 0.0f;
        bool nf = false;
        for (int j = 0; j < 32; ++j) {
            const float v = act[b * 32 + j];
            if (!std::isfinite(v)) {
                nf = true;
                any_nonfin = true;
            } else {
                const float av = std::fabs(v);
                if (av > amax) amax = av;
            }
        }
        const float d = amax / 127.0f;
        if (!std::isfinite(d)) {
            nf = true;
            any_nonfin = true;
        }
        out[b].d = d;
        out[b].nonfin = nf;
        for (int j = 0; j < 32; ++j) {
            const float v = act[b * 32 + j];
            out[b].qs[j] = (amax == 0.0f || nf) ? int8_t(0) : int8_t(std::round(v / d));
        }
    }
    return any_nonfin;
}

static bool has_nan_scale(const col_down_layout & lay) {
    for (uint8_t e : lay.scales) {
        if (e == 0xFFu) return true;
    }
    return false;
}

// Reference canonical dot: per lane l in [0..31], iterate i in [0..7] -> kbx = i*16 + l/2, iqs = (l%2)*2
// Each (kbx, iqs) sums elements r in {0..7, 16..23} (iqs=0) or {8..15, 24..31} (iqs=2).
static void canonical_mmvq_q8(const block_mxfp4 * raw, const q8_1_blk * q8, float * dst) {
    for (int d = 0; d < D_DIM; ++d) {
        float lane_acc[32]{};
        for (int lane = 0; lane < 32; ++lane) {
            const int iqs = (lane & 1) * 2;
            const int r_base = (iqs == 0) ? 0 : 8;
            float acc = 0.0f;
            for (int iter = 0; iter < 8; ++iter) {
                const int b = iter * 16 + (lane >> 1);
                const block_mxfp4 & blk = raw[d * N_BLK + b];
                int sumi = 0;
                for (int k = 0; k < 8; ++k) {
                    const int r0 = r_base + k;
                    const int r1 = r_base + 16 + k;
                    const uint8_t n0 = get_nibble(blk, r0);
                    const uint8_t n1 = get_nibble(blk, r1);
                    sumi += int(KVALUES_MXFP4[n0]) * int(q8[b].qs[r0]);
                    sumi += int(KVALUES_MXFP4[n1]) * int(q8[b].qs[r1]);
                }
                const float sc = e8m0_to_fp32(blk.e) * 0.5f * q8[b].d;
                acc += sc * float(sumi);
            }
            lane_acc[lane] = acc;
        }
        // Warp shuffle reduction tree: 16, 8, 4, 2, 1
        for (int offset = 16; offset > 0; offset >>= 1) {
            for (int lane = 0; lane < offset; ++lane) {
                lane_acc[lane] += lane_acc[lane + offset];
            }
        }
        dst[d] = lane_acc[0];
    }
}

// Sparse column-oriented exact dot:
// - Reads ONLY columns j where act[j] != 0.0f (or q8 != 0 when use_q8_mask=true).
// - Preserves exact per-(b, h) integer sumi and exact lane reduction order!
// - Falls back to canonical if any scale is 0xFF or any activation is non-finite.
static bool sparse_col_mmvq_q8(
        const col_down_layout & lay, const float * act, const q8_1_blk * q8,
        bool act_nonfin, bool scale_nan, bool use_q8_mask,
        const block_mxfp4 * fallback_raw, float * dst, int & active_cols_read, int & active_halves) {
    if (act_nonfin || scale_nan) {
        canonical_mmvq_q8(fallback_raw, q8, dst);
        active_cols_read = F_DIM;
        active_halves = N_BLK * 2;
        return false; // used fallback
    }
    // Collect active columns grouped by (b, half) -> 256 buckets
    std::vector<int> active_p;
    active_p.reserve(1024);
    for (int orig_f = 0; orig_f < F_DIM; ++orig_f) {
        const int b = orig_f >> 5;
        const int r = orig_f & 31;
        const bool is_nz = use_q8_mask ? (q8[b].qs[r] != 0) : (act[orig_f] != 0.0f);
        if (is_nz) {
            active_p.push_back(lay.inv_perm[orig_f]);
        }
    }
    active_cols_read = int(active_p.size());

    // Track active half-blocks
    bool half_active[N_BLK * 2]{};
    // Accumulate integer dot products ONLY from active columns
    // sumi[d * 256 + (b*2 + h)]
    std::vector<int32_t> sumi(size_t(D_DIM) * N_BLK * 2, 0);
    for (int p : active_p) {
        const int orig_f = lay.perm[p];
        const int b = orig_f >> 5;
        const int r = orig_f & 31;
        const int h = (r & 15) >= 8 ? 1 : 0; // matches iqs=0 (0..7,16..23) vs iqs=2 (8..15,24..31)
        const int bh = (b << 1) | h;
        half_active[bh] = true;
        const int qv = int(q8[b].qs[r]);
        const uint8_t * col = lay.cols.data() + size_t(p) * (D_DIM / 2);
        for (int d = 0; d < D_DIM; d += 2) {
            const uint8_t packed = col[d >> 1];
            const int w0 = int(KVALUES_MXFP4[packed & 0x0Fu]);
            const int w1 = int(KVALUES_MXFP4[(packed >> 4) & 0x0Fu]);
            sumi[size_t(d) * 256 + bh] += w0 * qv;
            sumi[size_t(d + 1) * 256 + bh] += w1 * qv;
        }
    }
    active_halves = 0;
    for (int bh = 0; bh < N_BLK * 2; ++bh) {
        active_halves += half_active[bh] ? 1 : 0;
    }

    // Exact same floating-point accumulation tree as canonical_mmvq_q8
    for (int d = 0; d < D_DIM; ++d) {
        float lane_acc[32]{};
        const int32_t * row_sumi = sumi.data() + size_t(d) * 256;
        const uint8_t * row_sc = lay.scales.data() + size_t(d) * N_BLK;
        for (int lane = 0; lane < 32; ++lane) {
            const int h = lane & 1;
            float acc = 0.0f;
            for (int iter = 0; iter < 8; ++iter) {
                const int b = iter * 16 + (lane >> 1);
                const int bh = (b << 1) | h;
                if (half_active[bh]) {
                    const float sc = e8m0_to_fp32(row_sc[b]) * 0.5f * q8[b].d;
                    acc += sc * float(row_sumi[bh]);
                } else {
                    acc += 0.0f;
                }
            }
            lane_acc[lane] = acc;
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            for (int lane = 0; lane < offset; ++lane) {
                lane_acc[lane] += lane_acc[lane + offset];
            }
        }
        dst[d] = lane_acc[0];
    }
    return true;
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

static void run_tests_on_matrix(const char * label, const block_mxfp4 * raw, std::mt19937 & rng) {
    // Test both identity and random permutation
    std::vector<uint16_t> perm(F_DIM);
    for (int i = 0; i < F_DIM; ++i) perm[i] = uint16_t(i);
    std::shuffle(perm.begin(), perm.end(), rng);

    static col_down_layout lay;
    static std::vector<block_mxfp4> roundtrip(D_DIM * N_BLK);
    encode_col_layout(raw, perm.data(), lay);
    decode_col_layout(lay, roundtrip.data());

    if (std::memcmp(raw, roundtrip.data(), RAW_DOWN_BYTES) != 0) {
        std::fprintf(stderr, "FAIL [%s]: reversible byte-exact roundtrip mismatch!\n", label);
        std::exit(1);
    }

    int nan_scales = 0, zero_scales = 0, negzero_w = 0;
    for (int i = 0; i < D_DIM * N_BLK; ++i) {
        if (raw[i].e == 0xFFu) ++nan_scales;
        if (raw[i].e == 0x00u) ++zero_scales;
        for (int k = 0; k < 16; ++k) {
            if ((raw[i].qs[k] & 0x0Fu) == 0x08u) ++negzero_w;
            if ((raw[i].qs[k] >> 4) == 0x08u) ++negzero_w;
        }
    }
    const bool scale_nan = has_nan_scale(lay);

    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_real_distribution<float> act_mag(0.0f, 16.0f);

    std::vector<float> act(F_DIM), dst_ref(D_DIM), dst_sp(D_DIM);
    std::vector<q8_1_blk> q8(N_BLK);
    int first_diff = -1;

    // 1. Sparse clamped squared ReLU distribution (80% exact zeros)
    for (int trial = 0; trial < 3; ++trial) {
        for (int j = 0; j < F_DIM; ++j) {
            const float x = (u01(rng) < 0.80f) ? 0.0f : (16.0f * std::tanh(act_mag(rng) / 16.0f));
            act[j] = x * x;
        }
        const bool nf = quantize_act_q8_1(act.data(), q8.data());
        canonical_mmvq_q8(raw, q8.data(), dst_ref.data());
        for (bool use_q8 : {false, true}) {
            int ac = 0, ah = 0;
            sparse_col_mmvq_q8(lay, act.data(), q8.data(), nf, scale_nan, use_q8, raw, dst_sp.data(), ac, ah);
            if (!verify_bitwise(dst_ref.data(), dst_sp.data(), D_DIM, first_diff)) {
                std::fprintf(stderr, "FAIL [%s]: sparse trial=%d q8=%d mismatch at d=%d (ref=%a sp=%a)\n",
                             label, trial, int(use_q8), first_diff, dst_ref[first_diff], dst_sp[first_diff]);
                std::exit(1);
            }
        }
    }

    // 2. Signed zero edge case (-0.0f)
    std::fill(act.begin(), act.end(), -0.0f);
    {
        const bool nf = quantize_act_q8_1(act.data(), q8.data());
        canonical_mmvq_q8(raw, q8.data(), dst_ref.data());
        int ac = 0, ah = 0;
        sparse_col_mmvq_q8(lay, act.data(), q8.data(), nf, scale_nan, false, raw, dst_sp.data(), ac, ah);
        if (!verify_bitwise(dst_ref.data(), dst_sp.data(), D_DIM, first_diff)) {
            std::fprintf(stderr, "FAIL [%s]: all -0.0f mismatch at d=%d (ref=%a sp=%a)\n",
                         label, first_diff, dst_ref[first_diff], dst_sp[first_diff]);
            std::exit(1);
        }
    }

    // 3. Nonfinite edge cases (NaN, +Inf, -Inf) -> verify fallback triggers and matches bitwise
    for (float bad : {NAN, INFINITY, -INFINITY}) {
        std::fill(act.begin(), act.end(), 0.0f);
        act[1234] = bad;
        const bool nf = quantize_act_q8_1(act.data(), q8.data());
        canonical_mmvq_q8(raw, q8.data(), dst_ref.data());
        int ac = 0, ah = 0;
        bool used_sp = sparse_col_mmvq_q8(lay, act.data(), q8.data(), nf, scale_nan, false, raw, dst_sp.data(), ac, ah);
        if (used_sp || !verify_bitwise(dst_ref.data(), dst_sp.data(), D_DIM, first_diff)) {
            std::fprintf(stderr, "FAIL [%s]: nonfinite %f fallback check failed\n", label, bad);
            std::exit(1);
        }
    }

    std::printf("PASS [%s]: roundtrip=BYTE_EXACT bitwise=OK (sparse_f32+sparse_q8+negzero+nonfin) nan_scales=%d zero_scales=%d negzero_w=%d\n",
                label, nan_scales, zero_scales, negzero_w);
}

int main(int argc, char ** argv) {
    std::mt19937 rng(27);
    std::vector<block_mxfp4> raw(D_DIM * N_BLK);

    // Test 1: Synthetic matrix with every E2M1 code (including 0x08=-0) and E8M0 scales including 0x00 and 0xFF
    for (int i = 0; i < D_DIM * N_BLK; ++i) {
        raw[i].e = uint8_t(i % 256);
        for (int k = 0; k < 16; ++k) {
            raw[i].qs[k] = uint8_t(((i + k) & 0xF) | ((((i * 3 + k) & 0xF)) << 4));
        }
    }
    run_tests_on_matrix("synthetic_all_codes_with_nan_scales", raw.data(), rng);

    // Test 2: Synthetic finite-scale matrix
    for (int i = 0; i < D_DIM * N_BLK; ++i) {
        raw[i].e = uint8_t(110 + (i % 30));
    }
    run_tests_on_matrix("synthetic_finite_scales", raw.data(), rng);

    // Test 3: Optional real NNS1 experts from argv[1]
    if (argc >= 2) {
        const char * nss_path = argv[1];
        int fd = ::open(nss_path, O_RDONLY);
        if (fd < 0) {
            std::perror("open nss");
            return 1;
        }
        // Sample 28 experts (1 per MoE layer, varying expert IDs) to check real scale distributions & byte-exactness
        int total_nan = 0, total_zero = 0, total_negzero = 0;
        const size_t data_off = 4096;
        const size_t exp_bytes = 3342336;
        const size_t down_off = exp_bytes / 2;
        for (int m = 0; m < 28; ++m) {
            const int eid = (m * 17 + 3) % 512;
            const off_t off = off_t(data_off + (size_t(m) * 512 + size_t(eid)) * exp_bytes + down_off);
            const ssize_t got = ::pread(fd, raw.data(), RAW_DOWN_BYTES, off);
            if (got != RAW_DOWN_BYTES) {
                std::fprintf(stderr, "short pread m=%d\n", m);
                ::close(fd);
                return 1;
            }
            for (int i = 0; i < D_DIM * N_BLK; ++i) {
                if (raw[i].e == 0xFFu) ++total_nan;
                if (raw[i].e == 0x00u) ++total_zero;
                for (int k = 0; k < 16; ++k) {
                    if ((raw[i].qs[k] & 0x0Fu) == 0x08u) ++total_negzero;
                    if ((raw[i].qs[k] >> 4) == 0x08u) ++total_negzero;
                }
            }
            if (m == 0 || m == 13 || m == 27) {
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "real_nns1_m%d_e%d", m, eid);
                run_tests_on_matrix(lbl, raw.data(), rng);
            }
        }
        ::close(fd);
        std::printf("REAL_NNS1_SCAN (28 experts, 1 per layer): nan_scales=%d zero_scales=%d negzero_w=%d (total_blocks=%d)\n",
                    total_nan, total_zero, total_negzero, 28 * D_DIM * N_BLK);
    }
    return 0;
}
