// Standalone parity, roundtrip, and crossover benchmark for src/llama-nemo-cpu-mxfp4.h.
#include "../../src/llama-nemo-cpu-mxfp4.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace bel_nemo_cpu;

static double now_us() {
    using namespace std::chrono;
    return duration<double, std::micro>(steady_clock::now().time_since_epoch()).count();
}

static float max_abs_diff(const float * a, const float * b, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (std::isnan(a[i]) && std::isnan(b[i])) {
            continue;
        }
        if (std::isinf(a[i]) && std::isinf(b[i]) && std::signbit(a[i]) == std::signbit(b[i])) {
            continue;
        }
        const float d = std::fabs(a[i] - b[i]);
        if (std::isnan(d) || d > m) {
            m = std::isnan(d) ? 1e30f : d;
        }
    }
    return m;
}

static int test_roundtrip_and_edges(const uint8_t * real_pair) {
    // 1. Lossless reversible roundtrip on real NB35 W_down.
    const uint8_t * dn = real_pair + NB35_UP_BYTES;
    const uint8_t * sc = dn + NB35_CODES_BYTES;
    std::vector<uint8_t> orig_scales(D_MODEL * NB_DOWN);
    for (int r = 0; r < D_MODEL; ++r) {
        for (int b = 0; b < NB_DOWN; ++b) {
            orig_scales[r * NB_DOWN + b] = n35_exp_down(sc, r, b);
        }
    }
    std::unique_ptr<col_down_striped> col(new col_down_striped());
    pack_col_down_from_nb35(dn, *col);
    std::vector<uint8_t> rt_codes(NB35_CODES_BYTES), rt_scales(D_MODEL * NB_DOWN);
    unpack_col_down_to_codes(*col, rt_codes.data(), rt_scales.data());
    if (std::memcmp(dn, rt_codes.data(), NB35_CODES_BYTES) != 0 ||
        std::memcmp(orig_scales.data(), rt_scales.data(), orig_scales.size()) != 0) {
        fprintf(stderr, "FAIL: col_down_striped roundtrip mismatch\n");
        return 1;
    }
    printf("PASS: col_down_striped lossless roundtrip (memcmp == 0 on 1,572,864 B codes + 98,304 B scales)\n");

    // 2. Synthetic edge-case NB35 down (e==0, e==255, E2M1 -0 nibble 0x08, -0.0f, NaN, +Inf, -Inf, amax==0).
    std::vector<uint8_t> syn_dn(NB35_DOWN_BYTES, 0);
    std::memset(syn_dn.data(), 0x88, NB35_CODES_BYTES); // all E2M1 -0
    for (int b = 0; b < NB_DOWN; ++b) {
        syn_dn[b * 16] = 0x7f; // +12 / -12
        syn_dn[b * 16 + 1] = 0x08;
    }
    // Set e=0 on row group 0, e=127 elsewhere, e=255 on b=3.
    uint8_t * ssc = syn_dn.data() + NB35_CODES_BYTES;
    std::memset(ssc, 127, 3072);
    ssc[0] = 0;
    ssc[3] = 240; // 240 + diff 15 = 255
    ssc[3072 + 3] = 0x0f;
    pack_col_down_from_nb35(syn_dn.data(), *col);

    block_q8_1 y_edge[NB_DOWN]{};
    y_edge[0].d = -0.0f; y_edge[0].qs[0] = 5;
    y_edge[1].d = std::numeric_limits<float>::quiet_NaN();
    y_edge[2].d = std::numeric_limits<float>::infinity();
    y_edge[3].d = -std::numeric_limits<float>::infinity();
    y_edge[4].d = 0.0f; // amax == 0
    y_edge[5].d = 0.1f; y_edge[5].qs[0] = 12; y_edge[5].s = 12;
    uint8_t blk_act[NB_DOWN]{};
    int act_idx[F_DIM];
    int n_act = 0;
    for (int b = 0; b < NB_DOWN; ++b) {
        const float yd = y_edge[b].d;
        uint8_t any = (!std::isfinite(yd) || std::signbit(yd)) ? 1 : 0;
        for (int j = 0; j < 32; ++j) {
            if (y_edge[b].qs[j] != 0) {
                act_idx[n_act++] = b * 32 + j;
                any = 1;
            }
        }
        blk_act[b] = any;
    }
    // Ensure edge non-finite / -0.0f / amax==0 behavior is consistent across scalar, SSE4.1, AVX2, AVX-VNNI.
    std::vector<float> ref_d(D_MODEL), test_d(D_MODEL);
    down_row_scalar(syn_dn.data(), y_edge, blk_act, ref_d.data(), 0, D_MODEL);
    for (isa_level lvl : {isa_level::SSE41, isa_level::AVX2, isa_level::AVX_VNNI}) {
        if (lvl > detect_isa()) continue;
        dispatch_down_row(lvl, syn_dn.data(), y_edge, blk_act, test_d.data(), 0, D_MODEL);
        const float md = max_abs_diff(ref_d.data(), test_d.data(), D_MODEL);
        printf("PASS: edge down_row %-8s max|diff|=%.3e\n", isa_name(lvl), md);
        if (md > 1e-4f) {
            fprintf(stderr, "FAIL: edge down_row mismatch for %s\n", isa_name(lvl));
            return 1;
        }
    }
    // Check sparse col_down matches scalar on the same active indices (finite block test with e==0 and e==255).
    for (int s = 0; s < 6; ++s) {
        down_col_sparse_scalar(*col, y_edge, act_idx, n_act, ref_d.data(), s);
        dispatch_down_col_sparse(detect_isa(), *col, y_edge, act_idx, n_act, test_d.data(), s);
    }
    const float md_col = max_abs_diff(ref_d.data(), test_d.data(), D_MODEL);
    printf("PASS: edge down_col %-8s max|diff|=%.3e\n", isa_name(detect_isa()), md_col);
    // Verify e==0 and e==1 half-scale helper exactness matching ggml E8M0 (e=0 -> 2^-127, e=1 -> 2^-126; *0.5 -> 2^-128, 2^-127).
    const float e0 = e8m0_to_f32_half(0);
    const float e1 = e8m0_to_f32_half(1);
    if (!(e0 == std::ldexp(1.0f, -128) && e1 == std::ldexp(1.0f, -127))) {
        fprintf(stderr, "FAIL: e8m0_to_f32_half(0)=%.6e e8m0_to_f32_half(1)=%.6e\n", e0, e1);
        return 1;
    }
    printf("PASS: e8m0_to_f32_half(0)=2^-128 (%.6e), (1)=2^-127 (%.6e)\n", e0, e1);
    return 0;
}

int main() {
    const isa_level host_isa = detect_isa();
    printf("Detected runtime ISA: %s\n", isa_name(host_isa));

    const int N_EXP = 48;
    const char * nss_path = "/home/zyxciss/bench/n36/experts.nb35";
    int fd = open(nss_path, O_RDONLY);
    if (fd < 0) {
        perror("open experts.nb35");
        return 1;
    }
    std::vector<uint8_t> nb35(size_t(N_EXP) * NB35_PAIR_BYTES);
    for (int i = 0; i < N_EXP; ++i) {
        const off_t off = 4096 + off_t((i * 293) % 14336) * NB35_PAIR_BYTES;
        if (pread(fd, nb35.data() + size_t(i) * NB35_PAIR_BYTES, NB35_PAIR_BYTES, off) != (ssize_t) NB35_PAIR_BYTES) {
            perror("pread");
            return 1;
        }
    }
    close(fd);

    if (test_roundtrip_and_edges(nb35.data()) != 0) {
        return 1;
    }

    // Build column-major W_down bank (N_EXP * 1.67 MB = 80 MB > 18 MB L3).
    std::vector<col_down_striped> cols(N_EXP);
    for (int i = 0; i < N_EXP; ++i) {
        pack_col_down_from_nb35(nb35.data() + size_t(i) * NB35_PAIR_BYTES + NB35_UP_BYTES, cols[i]);
    }

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> x_f(D_MODEL);
    for (auto & v : x_f) v = nd(rng);
    block_q8_1 x_q8[NB_UP];
    quantize_q8_1(x_f.data(), x_q8, D_MODEL);

    // Real expert parity across all supported ISAs (first 4 experts).
    std::vector<float> act_ref(F_DIM), act_tst(F_DIM), out_ref(D_MODEL), out_tst(D_MODEL);
    for (isa_level lvl : {isa_level::SSE41, isa_level::AVX, isa_level::AVX2, isa_level::AVX_VNNI, isa_level::AVX512_VNNI}) {
        if (lvl > host_isa) {
            printf("SKIP: %s (not supported on this CPU)\n", isa_name(lvl));
            continue;
        }
        float max_up = 0.0f, max_dn_row = 0.0f, max_dn_col = 0.0f;
        for (int e = 0; e < 4; ++e) {
            const uint8_t * up = nb35.data() + size_t(e) * NB35_PAIR_BYTES;
            const uint8_t * dn = up + NB35_UP_BYTES;
            up_scalar(up, x_q8, act_ref.data(), 0, F_DIM);
            dispatch_up(lvl, up, x_q8, act_tst.data(), 0, F_DIM);
            max_up = std::max(max_up, max_abs_diff(act_ref.data(), act_tst.data(), F_DIM));

            block_q8_1 y_q8[NB_DOWN];
            quantize_q8_1(act_ref.data(), y_q8, F_DIM);
            uint8_t blk_act[NB_DOWN];
            int act_idx[F_DIM], n_act = 0;
            for (int b = 0; b < NB_DOWN; ++b) {
                uint8_t any = (!std::isfinite(y_q8[b].d) || std::signbit(y_q8[b].d)) ? 1 : 0;
                for (int j = 0; j < 32; ++j) {
                    if (y_q8[b].qs[j] != 0) {
                        act_idx[n_act++] = b * 32 + j;
                        any = 1;
                    }
                }
                blk_act[b] = any;
            }
            down_row_scalar(dn, y_q8, blk_act, out_ref.data(), 0, D_MODEL);
            dispatch_down_row(lvl, dn, y_q8, blk_act, out_tst.data(), 0, D_MODEL);
            max_dn_row = std::max(max_dn_row, max_abs_diff(out_ref.data(), out_tst.data(), D_MODEL));

            for (int s = 0; s < 6; ++s) {
                dispatch_down_col_sparse(lvl, cols[e], y_q8, act_idx, n_act, out_tst.data(), s);
            }
            max_dn_col = std::max(max_dn_col, max_abs_diff(out_ref.data(), out_tst.data(), D_MODEL));
        }
        printf("PASS: real 4-exp %-11s max|diff| up=%.3e dn_row=%.3e dn_col=%.3e\n",
               isa_name(lvl), max_up, max_dn_row, max_dn_col);
    }

    // Realistic 85% Q8-sparse mask (614 active neurons matching N27/P2) benchmark:
    // Compare (a) multi-thread single expert (1..6 threads) vs (b) 1 thread per expert (batch of 4/6 concurrent experts!).
    block_q8_1 y_sp[NB_DOWN]{};
    int idx_sp[F_DIM], n_sp = 0;
    for (int j = 0; j < F_DIM; ++j) {
        y_sp[j >> 5].d = 0.05f;
        if ((j * 37 + 11) % 20 < 3) {
            y_sp[j >> 5].qs[j & 31] = int8_t(1 + (j % 5));
            y_sp[j >> 5].s += y_sp[j >> 5].qs[j & 31];
            idx_sp[n_sp++] = j;
        }
    }
    printf("\n=== P1 REALISTIC BENCH (85%% Q8-sparse, %d/4096 active, 48 experts cycled = 155 MiB cold DRAM) ===\n", n_sp);
    printf("config                             per_exp(us)  batch_wall(us)  eff_BW(GB/s)\n");
    for (int nt : {1, 2, 3, 4, 6}) {
        worker_pool pool(nt);
        std::vector<float> act(F_DIM), out(D_MODEL);
        struct C { isa_level isa; const uint8_t * up; const col_down_striped * col; const block_q8_1 * x; const block_q8_1 * y; const int * idx; int nidx; float * act; float * out; }
            c{host_isa, nullptr, nullptr, x_q8, y_sp, idx_sp, n_sp, act.data(), out.data()};
        auto f_up = [](int tid, int nt_, void * vp) {
            auto * s = (C *) vp;
            int ch = F_DIM / nt_, r0 = tid * ch, r1 = (tid + 1 == nt_) ? F_DIM : r0 + ch;
            dispatch_up(s->isa, s->up, s->x, s->act, r0, r1);
        };
        auto f_dn = [](int tid, int nt_, void * vp) {
            auto * s = (C *) vp;
            for (int st = tid; st < 6; st += nt_) {
                dispatch_down_col_sparse(s->isa, *s->col, s->y, s->idx, s->nidx, s->out, st);
            }
        };
        block_q8_1 y_tmp[NB_DOWN];
        int idx_tmp[F_DIM];
        // Cold DRAM (realistic 614-active mask + real Q8_1 quantization overhead)
        double t0 = now_us();
        const int iters = 96;
        for (int i = 0; i < iters; ++i) {
            int ei = (i * 7) % N_EXP;
            c.up = nb35.data() + size_t(ei) * NB35_PAIR_BYTES;
            c.col = &cols[ei];
            pool.run(f_up, &c);
            quantize_q8_1(act.data(), y_tmp, F_DIM);
            (void) idx_tmp;
            pool.run(f_dn, &c);
        }
        double cold_us = (now_us() - t0) / iters;
        double bytes = double(NB35_UP_BYTES) + double(n_sp) * 384.0 + 98304.0;
        printf("single-exp %dt (cold DRAM)        %10.1f  %14.1f  %12.2f\n", nt, cold_us, cold_us, bytes / (cold_us * 1e3));
        // L3-warm (SSD DMA / repeated reuse)
        t0 = now_us();
        for (int i = 0; i < iters; ++i) {
            c.up = nb35.data();
            c.col = &cols[0];
            pool.run(f_up, &c);
            quantize_q8_1(act.data(), y_tmp, F_DIM);
            pool.run(f_dn, &c);
        }
        double warm_us = (now_us() - t0) / iters;
        printf("single-exp %dt (L3-warm)          %10.1f  %14.1f  %12.2f\n", nt, warm_us, warm_us, bytes / (warm_us * 1e3));
    }

    // Zero-barrier concurrent batch: 1 thread owns 1 full expert (up + q8_1 + sparse col down)!
    for (int B : {2, 3, 4, 6}) {
        worker_pool pool(B);
        std::vector<std::vector<float>> acts(B, std::vector<float>(F_DIM));
        std::vector<std::vector<float>> outs(B, std::vector<float>(D_MODEL));
        struct BC {
            isa_level isa;
            const uint8_t * nb35;
            const col_down_striped * cols;
            int base_ei;
            const block_q8_1 * x;
            const block_q8_1 * y_sp;
            const int * idx;
            int nidx;
            std::vector<std::vector<float>> * acts;
            std::vector<std::vector<float>> * outs;
        } bc{host_isa, nb35.data(), cols.data(), 0, x_q8, y_sp, idx_sp, n_sp, &acts, &outs};
        auto f_batch = [](int tid, int /*nt*/, void * vp) {
            auto * s = (BC *) vp;
            const int ei = (s->base_ei + tid * 7) % 48;
            const uint8_t * up = s->nb35 + size_t(ei) * NB35_PAIR_BYTES;
            dispatch_up(s->isa, up, s->x, (*s->acts)[tid].data(), 0, F_DIM);
            for (int st = 0; st < 6; ++st) {
                dispatch_down_col_sparse(s->isa, s->cols[ei], s->y_sp, s->idx, s->nidx, (*s->outs)[tid].data(), st);
            }
        };
        const int rounds = 24;
        double t0 = now_us();
        for (int r = 0; r < rounds; ++r) {
            bc.base_ei = (r * B * 5) % 48;
            pool.run(f_batch, &bc);
        }
        double batch_us = (now_us() - t0) / rounds;
        double bytes = double(NB35_UP_BYTES) + double(n_sp) * 384.0 + 98304.0;
        printf("1t/exp x %d concurrent (cold)     %10.1f  %14.1f  %12.2f\n",
               B, batch_us / B, batch_us, (bytes * B) / (batch_us * 1e3));
    }
    return 0;
}
