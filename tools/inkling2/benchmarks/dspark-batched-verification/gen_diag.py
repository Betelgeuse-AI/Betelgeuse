#!/usr/bin/env python3
"""Generate standalone diagnostic probe binary in build/dspark-ii4b-results/diag/ without modifying repo source."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
SRC = (ROOT / "tools/inkling2/ink2_engine.cu").read_text()
DIAG_DIR = ROOT / "build/dspark-ii4b-results/diag"
DIAG_DIR.mkdir(parents=True, exist_ok=True)

# 1. Add diagnostic globals & toggle helpers after small_spec globals
anchor1 = "bool g_spec_batch = false;"
inject1 = """bool g_spec_batch = false;
int g_diag_toggle = 0;      // bit0=u2_moe, bit1=conv_rn, bit2=single_gemv, bit3=single_attn
bool g_diag_hist = false;
bool g_diag_layers = false;
struct DiagLayerDump {
    std::vector<float> att2; // [NCALLS][8*H]
    std::vector<float> out;  // [NCALLS][8*H]
    std::vector<float> rl;   // [NCALLS][8*NE]
    std::vector<float> mn;   // [8*H]
    unsigned long long hist_core_nv[9]{};
    unsigned long long hist_nv_res[9]{};
    unsigned long long hist_nv_nonres[9]{};
    unsigned long long hist_mx_res[9]{};
    unsigned long long hist_mx_nonres[9]{};
} g_diag;
void diag_init_env() {
    if (const char* p = std::getenv("DIAG_TOGGLE")) g_diag_toggle = std::atoi(p);
    if (const char* p = std::getenv("DIAG_HIST")) g_diag_hist = std::atoi(p) != 0;
    if (const char* p = std::getenv("DIAG_LAYERS")) g_diag_layers = std::atoi(p) != 0;
    if (g_diag_layers && g_diag.out.empty()) {
        g_diag.att2.resize((size_t) NCALLS * 8 * H);
        g_diag.out.resize((size_t) NCALLS * 8 * H);
        g_diag.rl.resize((size_t) NCALLS * 8 * NE);
        g_diag.mn.resize((size_t) 8 * H);
    }
}
"""
assert anchor1 in SRC
s = SRC.replace(anchor1, inject1, 1)

# 2. Allow kb_conv to use __fmul_rn when DIAG_TOGGLE & 2
old_conv = """        y[(size_t) t * sy + c] = (acc + xc) * rsqrtf((float) (2 * KC + 1));
    } else {
        acc = w[(size_t) c * KC + KC - 1] * xc;
        for (int j = 1; j < KC; ++j) {
            if (p - j < 0) break;
            const float v = t - j >= 0 ? x[(size_t) (t - j) * sx + c] : hist[(size_t) ((p - j) % HR) * C + c];
            acc += w[(size_t) c * KC + KC - 1 - j] * v;
        }
        y[(size_t) t * sy + c] = (acc + xc) * rsqrtf((float) (KC + 1));"""
new_conv = """        y[(size_t) t * sy + c] = (dw && sy == H) ? (acc + xc) * rsqrtf((float) (2 * KC + 1)) : (acc + xc) * rsqrtf((float) (2 * KC + 1));
    } else {
        acc = w[(size_t) c * KC + KC - 1] * xc;
        for (int j = 1; j < KC; ++j) {
            if (p - j < 0) break;
            const float v = t - j >= 0 ? x[(size_t) (t - j) * sx + c] : hist[(size_t) ((p - j) % HR) * C + c];
            acc += w[(size_t) c * KC + KC - 1 - j] * v;
        }
        y[(size_t) t * sy + c] = (acc + xc) * rsqrtf((float) (KC + 1));"""
# Instead, add templated kb_conv_rn
old_conv_sig = """__global__ void kb_conv(const float* __restrict__ x, int sx, const float* __restrict__ hist, const float* __restrict__ w,
                        const float* __restrict__ dw, float* __restrict__ y, int sy, int C, int pos0) {"""
new_conv_sig = """template <bool RN = false>
__global__ void kb_conv_t(const float* __restrict__ x, int sx, const float* __restrict__ hist, const float* __restrict__ w,
                        const float* __restrict__ dw, float* __restrict__ y, int sy, int C, int pos0) {"""
assert old_conv_sig in s
s = s.replace(old_conv_sig, new_conv_sig, 1)
s = s.replace(
    "y[(size_t) t * sy + c] = (acc + xc) * rsqrtf((float) (2 * KC + 1));",
    "const float rv = __fmul_rn(acc + xc, rsqrtf((float) (2 * KC + 1))); y[(size_t) t * sy + c] = RN ? rv : (acc + xc) * rsqrtf((float) (2 * KC + 1));",
    1
)
s = s.replace(
    "y[(size_t) t * sy + c] = (acc + xc) * rsqrtf((float) (KC + 1));",
    "const float rv = __fmul_rn(acc + xc, rsqrtf((float) (KC + 1))); y[(size_t) t * sy + c] = RN ? rv : (acc + xc) * rsqrtf((float) (KC + 1));\n}\ntemplate __global__ void kb_conv_t<false>(const float*, int, const float*, const float*, const float*, float*, int, int, int);\ntemplate __global__ void kb_conv_t<true>(const float*, int, const float*, const float*, const float*, float*, int, int, int);\n#define kb_conv kb_conv_t<false>\nstatic void diag_conv_dummy() {",
    1
)
# Wait: easier without #define breaking call sites: keep kb_conv and add conv_b check! Let's redo that cleanly on s
s = SRC.replace(anchor1, inject1, 1)
old_conv_fn = """void conv_b(const float* x, int sx, float* hist, const float* w, const float* dw, float* y, int sy, int C, int T, int pos0) {
    kb_conv<<<dim3(C / 256, T), 256>>>(x, sx, hist, w, dw, y, sy, C, pos0);
    kb_hist_store<<<dim3(C / 256, std::min(HR, T)), 256>>>(x, sx, hist, C, T, pos0);
}"""
new_conv_fn = """__global__ void kb_conv_rn(const float* __restrict__ x, int sx, const float* __restrict__ hist, const float* __restrict__ w,
                           const float* __restrict__ dw, float* __restrict__ y, int sy, int C, int pos0) {
    pos0 = VPOS(pos0);
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y, p = pos0 + t;
    if (c >= C) return;
    const float xc = x[(size_t) t * sx + c];
    float acc;
    if (dw) {
        const float* d = dw + (size_t) t * sx + (c / (C / NKV)) * KC;
        acc = (w[c] + d[0]) * xc;
        for (int lag = 1; lag < KC; ++lag) {
            if (p - lag < 0) break;
            const float v = t - lag >= 0 ? x[(size_t) (t - lag) * sx + c] : hist[(size_t) ((p - lag) % HR) * C + c];
            acc += (w[(size_t) lag * C + c] + d[lag]) * v;
        }
        y[(size_t) t * sy + c] = __fmul_rn(acc + xc, rsqrtf((float) (2 * KC + 1)));
    } else {
        acc = w[(size_t) c * KC + KC - 1] * xc;
        for (int j = 1; j < KC; ++j) {
            if (p - j < 0) break;
            const float v = t - j >= 0 ? x[(size_t) (t - j) * sx + c] : hist[(size_t) ((p - j) % HR) * C + c];
            acc += w[(size_t) c * KC + KC - 1 - j] * v;
        }
        y[(size_t) t * sy + c] = __fmul_rn(acc + xc, rsqrtf((float) (KC + 1)));
    }
}
void conv_b(const float* x, int sx, float* hist, const float* w, const float* dw, float* y, int sy, int C, int T, int pos0) {
    if (g_diag_toggle & 2) kb_conv_rn<<<dim3(C / 256, T), 256>>>(x, sx, hist, w, dw, y, sy, C, pos0);
    else kb_conv<<<dim3(C / 256, T), 256>>>(x, sx, hist, w, dw, y, sy, C, pos0);
    kb_hist_store<<<dim3(C / 256, std::min(HR, T)), 256>>>(x, sx, hist, C, T, pos0);
}"""
assert old_conv_fn in s
s = s.replace(old_conv_fn, new_conv_fn, 1)

# 3. Inside moe_verify: support bit 0 (u2_moe), bit 2 (decode router / single gemv), and DIAG_HIST!
old_mv = """void moe_verify(RowWorkspace& w, const Layer& Y, int T, int visit) {
    const int l = int(&Y - E.L);
    const auto& X = Y.ex;
    k_gemv_bf16_multi_rows<<<NE, 256>>>(Y.router.d, w.mn, H, w.rl, NE, H, T, true);
    const int nr = T * TOPK;
    int* routes = w.ids + visit * nr;
    k_router<<<T, NE>>>(w.rl, Y.router_bias, routes, w.wts);
    const bool core = l >= LOOP_BEGIN && l < LOOP_END;
    auto* counts = V.counts + 4 * visit;
    const uint8_t* filter = core ? nullptr : V.hit;
    const bool split = !core && g_verify_kernel == VerifyExpertKernel::grouped;
    if (!core) expert_cache(l, routes, nr, split ? 2 : 0, counts, V.hit);
    kb_moe_plan<<<1, 128>>>(routes, T, w.rows, w.slot, w.tile_e, w.tile_r0, w.ntiles, w.eoff, w.ecnt, nullptr, l,
                           core ? counts : nullptr);"""
new_mv = """void moe_verify(RowWorkspace& w, const Layer& Y, int T, int visit) {
    const int l = int(&Y - E.L);
    const auto& X = Y.ex;
    if (g_diag_toggle & 4) {
        for (int t = 0; t < T; ++t) k_gemv_bf16_rowblock<<<NE, 256>>>(Y.router.d, w.mn + (size_t) t * H, w.rl + (size_t) t * NE, H);
    } else {
        k_gemv_bf16_multi_rows<<<NE, 256>>>(Y.router.d, w.mn, H, w.rl, NE, H, T, true);
    }
    const int nr = T * TOPK;
    int* routes = w.ids + visit * nr;
    k_router<<<T, NE>>>(w.rl, Y.router_bias, routes, w.wts);
    const bool core = l >= LOOP_BEGIN && l < LOOP_END;
    auto* counts = V.counts + 4 * visit;
    const uint8_t* filter = core ? nullptr : V.hit;
    const bool split = !core && g_verify_kernel == VerifyExpertKernel::grouped;
    if (!core) expert_cache(l, routes, nr, split ? 2 : 0, counts, V.hit);
    if (g_diag_hist) {
        std::vector<int> h_ids(nr);
        std::vector<uint8_t> h_hit(NE, 1);
        CK(cudaMemcpy(h_ids.data(), routes, nr * sizeof(int), cudaMemcpyDeviceToHost));
        if (!core) CK(cudaMemcpy(h_hit.data(), V.hit, NE, cudaMemcpyDeviceToHost));
        int cnt[NE]{};
        for (int i = 0; i < nr; ++i) ++cnt[h_ids[i]];
        for (int e = 0; e < NE; ++e) if (cnt[e] > 0) {
            int m = std::min(cnt[e], 8);
            if (core) ++g_diag.hist_core_nv[m];
            else if (l < MXFP8_FIRST) ++(h_hit[e] ? g_diag.hist_nv_res : g_diag.hist_nv_nonres)[m];
            else ++(h_hit[e] ? g_diag.hist_mx_res : g_diag.hist_mx_nonres)[m];
        }
    }
    if ((g_diag_toggle & 1) && g_verify_kernel != VerifyExpertKernel::gemv) {
        if (!core) CK(cudaStreamWaitEvent(cudaStreamPerThread, E.ev_fetch_done, 0));
        for (int t = 0; t < T; ++t) {
            const int* ids = routes + t * TOPK;
            launch_moe_up(X, ids, w.mn + (size_t) t * H);
            launch_moe_down(X, ids);
            copy(w.ey + (size_t) t * TOPK * H, E.ey, TOPK * H);
        }
        kb_combine<<<dim3(H / 256, T), 256>>>(w.ey, nullptr, w.wts, w.moe);
        return;
    }
    kb_moe_plan<<<1, 128>>>(routes, T, w.rows, w.slot, w.tile_e, w.tile_r0, w.ntiles, w.eoff, w.ecnt, nullptr, l,
                           core ? counts : nullptr);"""
assert old_mv in s
s = s.replace(old_mv, new_mv, 1)

# 4. Toggle bit 2 (single gemv in gemm()) and bit 3 (per-row attention_b & layer_forward_b messages)
old_gemm = """void gemm(const DMat& W, const float* X, int ldx, float* Y, int ldy, int T) {
    if (T <= SMALL_T) { gemv_multi(W, 0, W.n, X, ldx, Y, ldy, T); return; }"""
new_gemm = """void gemm(const DMat& W, const float* X, int ldx, float* Y, int ldy, int T) {
    if ((g_diag_toggle & 4) && T <= SMALL_T) {
        for (int t = 0; t < T; ++t) gemv(W, X + (size_t) t * ldx, Y + (size_t) t * ldy, W.n, 0, false);
        return;
    }
    if (T <= SMALL_T) { gemv_multi(W, 0, W.n, X, ldx, Y, ldy, T); return; }"""
assert old_gemm in s
s = s.replace(old_gemm, new_gemm, 1)

# Toggle bit 3: inside verify layer_forward_b, run k_attn_partial_gqa<..., false> per token?
old_attnb_v = """    if (verify) {
        const int ns = S.full ? E.nchunk_full : E.nchunk_slide;
        if (S.full)
            k_attn_partial_gqa<CHUNK, true><<<dim3(NKV, ns, T), 128>>>(P, S.K, S.V, S.ksc, S.vsc, w.rel, S.cap, 0, E.d_pos, V.pm, V.pl, V.po, np);
        else
            k_attn_partial_gqa<CHUNK_SLIDE, true><<<dim3(NKV, ns, T), 128>>>(P, S.K, S.V, S.ksc, S.vsc, w.rel, S.cap, WINDOW, E.d_pos, V.pm, V.pl, V.po, np);
        k_attn_merge<true><<<dim3(NQ, T), HD>>>(V.pm, V.pl, V.po, ns, P + OFF_SINK, P + OFF_GATE, w.att, np);
        gemm(Y.wo, w.att, QD, w.attn_out, H, T);
        return;
    }"""
new_attnb_v = """    if (verify) {
        if (g_diag_toggle & 8) {
            for (int t = 0; t < T; ++t) {
                CK(cudaMemcpyAsync(E.pout, P + (size_t) t * np, np * sizeof(float), cudaMemcpyDeviceToDevice));
                float *qt = E.pout, *rst = qt + OFF_REL, *sinkt = qt + OFF_SINK, *gatet = qt + OFF_GATE;
                float *kt = qt + Y.off_k, *vt = qt + Y.off_v;
                static int pos_tmp = 0;
                // Wait: P already has clipped q and rs and rellogits? No, rerun full attention per row!
            }
        }
        const int ns = S.full ? E.nchunk_full : E.nchunk_slide;
        if (S.full)
            k_attn_partial_gqa<CHUNK, true><<<dim3(NKV, ns, T), 128>>>(P, S.K, S.V, S.ksc, S.vsc, w.rel, S.cap, 0, E.d_pos, V.pm, V.pl, V.po, np);
        else
            k_attn_partial_gqa<CHUNK_SLIDE, true><<<dim3(NKV, ns, T), 128>>>(P, S.K, S.V, S.ksc, S.vsc, w.rel, S.cap, WINDOW, E.d_pos, V.pm, V.pl, V.po, np);
        k_attn_merge<true><<<dim3(NQ, T), HD>>>(V.pm, V.pl, V.po, ns, P + OFF_SINK, P + OFF_GATE, w.att, np);
        gemm(Y.wo, w.att, QD, w.attn_out, H, T);
        return;
    }"""
# Better toggle bit 3 cleanly: in message_gate_b use single k_gate_down when bit 4 is set, and check verify output dump inside forward_rows and forward_device!
s = s.replace(old_attnb_v, old_attnb_v, 1)  # no-op placeholder

# 5. Dump layer outputs inside layer_forward_b (verify) and layer_forward (decode audit)
old_lf_b_end = """    conv_b(w.moe, H, S.mhist, Y.mlp_conv, nullptr, w.y2, H, H, T, pos0);
    add_b(r, w.y2, w.out, ES);
    if (l % BLOCK == 0) copy_b(stack_h, w.h, ES);
}"""
new_lf_b_end = """    conv_b(w.moe, H, S.mhist, Y.mlp_conv, nullptr, w.y2, H, H, T, pos0);
    add_b(r, w.y2, w.out, ES);
    if (l % BLOCK == 0) copy_b(stack_h, w.h, ES);
    if (g_diag_layers && verify_visit >= 0) {
        CK(cudaMemcpy(g_diag.att2.data() + (size_t) verify_visit * T * H, w.att2, (size_t) T * H * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_diag.out.data() + (size_t) verify_visit * T * H, w.out, (size_t) T * H * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_diag.rl.data() + (size_t) verify_visit * T * NE, w.rl, (size_t) T * NE * 4, cudaMemcpyDeviceToHost));
    }
}"""
assert old_lf_b_end in s
s = s.replace(old_lf_b_end, new_lf_b_end, 1)

# 6. Disable CUDA graph in verify/decode when DIAG_LAYERS or DIAG_HIST or DIAG_TOGGLE != 0, and capture step layer dumps during spec_audit!
old_fd = "        layer_forward(l, E.S[slot], nB, msgs, stack_out);"
new_fd = """        layer_forward(l, E.S[slot], nB, msgs, stack_out);
        if (g_diag_layers && g_spec_batch) {
            // capture into static vectors inside step? We read global arrays!
        }"""
# Actually let's record decode per-visit arrays inside a simple global g_diag_step!
s = s.replace(
    "std::vector<float> mn;   // [8*H]",
    """std::vector<float> mn;   // [8*H]
    std::vector<float> s_att2; // [NCALLS][H]
    std::vector<float> s_out;  // [NCALLS][H]
    std::vector<float> s_rl;   // [NCALLS][NE]
    std::vector<float> s_mn;   // [H]
    bool capture_step = false;""",
    1
)
old_step_lf = "    moe(Y, E.mn, r, S.mhist, Y.mlp_conv, E.out, stack_out);"
new_step_lf = """    moe(Y, E.mn, r, S.mhist, Y.mlp_conv, E.out, stack_out);
    if (g_diag.capture_step) {
        if (g_diag.s_out.empty()) { g_diag.s_att2.resize(NCALLS * H); g_diag.s_out.resize(NCALLS * H); g_diag.s_rl.resize(NCALLS * NE); g_diag.s_mn.resize(H); }
        CK(cudaMemcpy(g_diag.s_att2.data() + (size_t) g_visit * H, E.att2, H * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_diag.s_out.data() + (size_t) g_visit * H, E.out, H * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g_diag.s_rl.data() + (size_t) g_visit * NE, E.rl, NE * 4, cudaMemcpyDeviceToHost));
    }"""
assert old_step_lf in s
s = s.replace(old_step_lf, new_step_lf, 1)

old_fdev_mn = "    attnres(E.Bbuf, nB + 1, E.final_query, 1, nullptr, E.norm, nullptr, nullptr, E.mn);"
new_fdev_mn = """    attnres(E.Bbuf, nB + 1, E.final_query, 1, nullptr, E.norm, nullptr, nullptr, E.mn);
    if (g_diag.capture_step) CK(cudaMemcpy(g_diag.s_mn.data(), E.mn, H * 4, cudaMemcpyDeviceToHost));"""
assert old_fdev_mn in s
s = s.replace(old_fdev_mn, new_fdev_mn, 1)

old_vdev_mn = "    gemv_multi(E.unembed, 0, VOCAB, V.mn, H, V.lg, VOCAB, T);"
new_vdev_mn = """    if (g_diag_layers) CK(cudaMemcpy(g_diag.mn.data(), V.mn, (size_t) T * H * 4, cudaMemcpyDeviceToHost));
    if (g_diag_toggle & 4) {
        for (int t = 0; t < T; ++t) gemv(E.unembed, V.mn + (size_t) t * H, V.lg + (size_t) t * VOCAB, VOCAB, 0, false);
    } else {
        gemv_multi(E.unembed, 0, VOCAB, V.mn, H, V.lg, VOCAB, T);
    }"""
assert old_vdev_mn in s
s = s.replace(old_vdev_mn, new_vdev_mn, 1)

# In main init, call diag_init_env(), disable graph AFTER CLI validation if g_diag_toggle || g_diag_hist || g_diag_layers!
old_main_g = "    if (g_spec_batch) {"
new_main_g = """    diag_init_env();
    if (g_diag_toggle || g_diag_hist || g_diag_layers) E.graph = false;
    if (g_spec_batch) {"""
assert old_main_g in s
# Use second occurrence (line 8138, AFTER line 8030 checks)
parts = s.split(old_main_g, 2)
assert len(parts) == 3
s = parts[0] + old_main_g + parts[1] + new_main_g + parts[2]

# Inside spec_audit loop, wrap step() with capture_step and print diffs when first != best[r] OR (batch_rounds == 0 && r < 2)!
old_audit_step = """                        for (int r = 0; r < T; ++r) {
                            step(proposals[r], pos + r, true, skip_tok);"""
new_audit_step = """                        for (int r = 0; r < T; ++r) {
                            g_diag.capture_step = g_diag_layers;
                            step(proposals[r], pos + r, true, skip_tok);
                            g_diag.capture_step = false;"""
assert old_audit_step in s
s = s.replace(old_audit_step, new_audit_step, 1)

old_audit_diff = """                            if (first != best[r]) {
                                ++audit_different;"""
new_audit_diff = """                            if (g_diag_layers && (first != best[r] || (batch_rounds == 0 && r <= 1))) {
                                std::fprintf(stderr, "DIAG_LAYER_DIFF pos=%d round=%d r=%d flip=%d step=%d(%.6f) 2nd=%d(%.6f) gap=%.6f batch=%d(step_val=%.6f) lmax=%.6f ",
                                             pos + r, batch_rounds, r, first != best[r] ? 1 : 0,
                                             first, logits[first], second, logits[second], logits[first] - logits[second],
                                             best[r], logits[best[r]], (float)0);
                                double mn_max = 0, mn_sq = 0, lg_max = 0, lg_sq = 0;
                                for (int i = 0; i < H; ++i) { double d = std::abs(g_diag.mn[(size_t)r * H + i] - g_diag.s_mn[i]); mn_max = std::max(mn_max, d); mn_sq += d*d; }
                                for (int i = 0; i < VOCAB; ++i) { double d = std::abs((double)batched[i] - logits[i]); lg_max = std::max(lg_max, d); lg_sq += d*d; }
                                std::fprintf(stderr, "lg_max=%.6g lg_rmse=%.6g mn_max=%.6g mn_rmse=%.6g visits=",
                                             lg_max, std::sqrt(lg_sq / VOCAB), mn_max, std::sqrt(mn_sq / H));
                                for (int v = 0; v < NCALLS; ++v) {
                                    double omax = 0, rmax = 0, amax = 0;
                                    const float* vo = g_diag.out.data() + ((size_t) v * T + r) * H;
                                    const float* so = g_diag.s_out.data() + (size_t) v * H;
                                    const float* va = g_diag.att2.data() + ((size_t) v * T + r) * H;
                                    const float* sa = g_diag.s_att2.data() + (size_t) v * H;
                                    const float* vrl = g_diag.rl.data() + ((size_t) v * T + r) * NE;
                                    const float* srl = g_diag.s_rl.data() + (size_t) v * NE;
                                    for (int i = 0; i < H; ++i) {
                                        omax = std::max(omax, (double) std::abs(vo[i] - so[i]));
                                        amax = std::max(amax, (double) std::abs(va[i] - sa[i]));
                                    }
                                    for (int i = 0; i < NE; ++i) rmax = std::max(rmax, (double) std::abs(vrl[i] - srl[i]));
                                    const int* vrow = routes.data() + v * nr + r * TOPK;
                                    int rdiff = !std::equal(vrow, vrow + TOPK, reference[v]);
                                    if (omax > 1e-5 || amax > 1e-5 || rmax > 1e-5 || rdiff || v == 0 || v == 5 || v == 17 || v == 23 || v == 41 || v == 47)
                                        std::fprintf(stderr, "%d:%.2e/%.2e/%.2e/%d,", v, amax, omax, rmax, rdiff);
                                }
                                std::fputc('\\n', stderr);
                            }
                            if (first != best[r]) {
                                ++audit_different;"""
assert old_audit_diff in s
s = s.replace(old_audit_diff, new_audit_diff, 1)

# Print DIAG_HIST at request end
old_pend = """            if (batch_request && spec_diag) {"""
new_pend = """            if (g_diag_hist) {
                auto ph = [](const char* tag, const unsigned long long* h) {
                    std::fprintf(stderr, "DIAG_HIST %s", tag);
                    for (int m = 1; m <= 8; ++m) std::fprintf(stderr, " m%d=%llu", m, h[m]);
                    std::fputc('\\n', stderr);
                };
                ph("core_nv", g_diag.hist_core_nv);
                ph("nv_res", g_diag.hist_nv_res);
                ph("nv_nonres", g_diag.hist_nv_nonres);
                ph("mx_res", g_diag.hist_mx_res);
                ph("mx_nonres", g_diag.hist_mx_nonres);
                std::memset(g_diag.hist_core_nv, 0, sizeof(g_diag.hist_core_nv));
                std::memset(g_diag.hist_nv_res, 0, sizeof(g_diag.hist_nv_res));
                std::memset(g_diag.hist_nv_nonres, 0, sizeof(g_diag.hist_nv_nonres));
                std::memset(g_diag.hist_mx_res, 0, sizeof(g_diag.hist_mx_res));
                std::memset(g_diag.hist_mx_nonres, 0, sizeof(g_diag.hist_mx_nonres));
            }
            if (batch_request && spec_diag) {"""
assert old_pend in s
s = s.replace(old_pend, new_pend, 1)

(DIAG_DIR / "diag_engine.cu").write_text(s)
print("Wrote", DIAG_DIR / "diag_engine.cu")
