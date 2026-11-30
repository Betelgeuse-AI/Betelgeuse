#include "ink2_engine.cu"

__global__ void write_codes(uint8_t* out, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        uint32_t x = (uint32_t) i * 0x7feb352du + 697u;
        x ^= x >> 16;
        out[i] = (uint8_t) (x & 0xf7);
    }
}

int main(int argc, char** argv) {
    const int r = argc > 1 ? std::atoi(argv[1]) : 512;
    const int fmt = argc > 2 ? std::atoi(argv[2]) : Ink2Latent::FMT_FP8;
    if ((r != 256 && r != 384 && r != 512) || (fmt != Ink2Latent::FMT_FP8 && fmt != Ink2Latent::FMT_I4)) return 2;
    const int cap = argc > 3 ? std::atoi(argv[3]) : 262144;
    const char* trace = argc > 4 ? argv[4] : nullptr;
    const int pos_trace = argc > 5 ? std::atoi(argv[5]) : 8191;
    const int visit = argc > 6 ? std::atoi(argv[6]) : 0;
    constexpr int topk = 32, win = 1024;
    if (cap != 262144 && cap != 1048576) return 2;
    g_latent.active = true;
    g_latent.mask = 1;
    g_latent.max_r = r;
    auto& V = g_latent.v[0];
    V.rank = r; V.fmt = fmt;
    g_cisa.active = g_cisa.hierarchical = g_cisa.reuse_logits = g_cisa.grouped_rerank = true;
    g_cisa.sort_shortlist = cap == 262144;
    g_cisa.mask = 1; g_cisa.topk = topk; g_cisa.win = win;
    g_cisa.n_sparse_blks = 9; g_cisa.n_win_blks = 5;
    g_cisa.alloc_decode(cap);
    std::mt19937 rng(317);
    auto fill = [&](size_t n, float mag) {
        vec v(n);
        std::uniform_real_distribution<float> noise(-mag, mag);
        for (auto& t : v) t = noise(rng);
        return dvec(v);
    };
    Slot S{};
    S.cap = cap;
    const int slot = Ink2Latent::FULL_SLOTS[0];
    const size_t code_bytes = g_latent.cell_bytes(slot, 0) * cap;
    S.K = dalloc(code_bytes);
    write_codes<<<512, 256>>>(static_cast<uint8_t*>(S.K), code_bytes);
    const size_t scale_count = g_latent.cell_bytes(slot, 2) * cap / sizeof(half);
    std::vector<half> scales(scale_count, __float2half(fmt == Ink2Latent::FMT_I4 ? 0.12f : 0.005f));
    S.ksc = (half*) upload(scales.data(), scales.size() * sizeof(half));
    cisa_index_chunks(0, S, 0, g_cisa.max_chunks, true);
    g_latent.d_q = fill(NQ * r, 0.25f);
    g_latent.d_sink = fill(NQ, 0.8f);
    V.d_mu = fill(2 * KVD, 0.05f);
    V.d_Rvt = fill(KVD * r, 0.08f);
    float* P = fill(OFF_GATE + QD, 0.25f);
    E.d_pos = (int*) dalloc(sizeof(int));
    E.rel = fill(NQ * EXTENT, 0.15f);
    E.att = dfloats(QD);
    int nch = g_cisa.decode_nch();
    E.pm = dfloats((size_t) NQ * nch); E.pl = dfloats((size_t) NQ * nch);
    g_latent.d_po = dfloats((size_t) NQ * nch * r);
    auto gather = [&] {
        k_cisa_decode_partial_lat<<<dim3(NQ, nch), HD, r * sizeof(float)>>>(g_latent.d_q, S.K, S.ksc, E.rel,
            cap, E.d_pos, r, fmt, win, g_cisa.n_sparse_blks, g_cisa.d_dec_sel, g_cisa.d_dec_nsel, E.pm, E.pl, g_latent.d_po, g_cisa.d_exact_logits, g_cisa.d_shortlist, g_cisa.d_shortlist_count);
    };
    auto merge = [&] {
        k_lat_attn_merge<<<NQ, HD, nch * sizeof(float)>>>(E.pm, E.pl, g_latent.d_po, nch, g_latent.d_sink,
            P + OFF_GATE, V.d_mu, V.d_Rvt, E.att, r);
    };
    auto selector = [&] { cisa_select_hierarchical<true>(S, g_latent.d_q, E.rel, E.d_pos, r, fmt, g_cisa.d_sum[0]); };
    float* saved = g_cisa.d_exact_logits;
    auto mode = [&](int m) {
        g_cisa.d_exact_logits = m ? saved : nullptr;
        g_cisa.grouped_rerank = m == 2;
    };
    auto run = [&] { selector(); gather(); merge(); };
    vec a(QD), b(QD);
    for (int pos : {0, 1090, 4095, 65534, cap - 129, cap - 1}) {
        CK(cudaMemcpy(E.d_pos, &pos, 4, cudaMemcpyHostToDevice));
        mode(0); run();
        CK(cudaMemcpy(a.data(), E.att, QD * sizeof(float), cudaMemcpyDeviceToHost));
        for (int m : {1, 2}) {
            mode(m); run();
            CK(cudaMemcpy(b.data(), E.att, QD * sizeof(float), cudaMemcpyDeviceToHost));
            float error = 0;
            for (int i = 0; i < QD; ++i) {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1;
                error = std::max(error, std::abs(a[i] - b[i]));
            }
            std::printf("rank=%d fmt=%d pos=%d mode=%d max_abs=%.9g\n", r, fmt, pos, m, error);
            if (error > 3e-5) return 1;
        }
    }
    auto ms = [&](auto fn) {
        cudaGraph_t graph; cudaGraphExec_t exec; cudaEvent_t start, stop;
        CK(cudaEventCreate(&start)); CK(cudaEventCreate(&stop));
        CK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeRelaxed));
        fn();
        CK(cudaStreamEndCapture(cudaStreamPerThread, &graph)); CK(cudaGraphInstantiate(&exec, graph, 0));
        for (int i = 0; i < 6; ++i) CK(cudaGraphLaunch(exec, cudaStreamPerThread));
        CK(cudaEventRecord(start));
        for (int i = 0; i < 60; ++i) CK(cudaGraphLaunch(exec, cudaStreamPerThread));
        CK(cudaEventRecord(stop)); CK(cudaEventSynchronize(stop));
        float result; CK(cudaEventElapsedTime(&result, start, stop));
        CK(cudaEventDestroy(start)); CK(cudaEventDestroy(stop)); CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(graph));
        return result * 1000 / 60;
    };
    if (trace) {
        if (pos_trace < win || pos_trace >= cap || visit < 0 || visit >= Ink2Cisa::NV) return 2;
        std::ifstream stream(trace, std::ios::binary);
        const size_t offset = ((pos_trace % Ink2Cisa::TRACE_TOKENS) * Ink2Cisa::NV + visit) *
            NQ * Ink2Cisa::TRACE_ROW * sizeof(int);
        stream.seekg(offset);
        std::vector<int> rows(NQ * Ink2Cisa::TRACE_ROW);
        if (!stream.read(reinterpret_cast<char*>(rows.data()), rows.size() * sizeof(int))) return 2;
        std::vector<int> shortlists(NQ * Ink2Cisa::MAX_SHORTLIST), selected(NQ * Ink2Cisa::MAX_SEL);
        std::vector<int> nshort(NQ), nsel(NQ);
        const int old = (pos_trace - win + 1) / Ink2Cisa::CISA_BLK;
        for (int h = 0; h < NQ; ++h) {
            const int* row = rows.data() + h * Ink2Cisa::TRACE_ROW;
            if (row[0] != pos_trace || row[1] <= 0 || row[1] > 2 * topk + 1 || row[2] <= 0 || row[2] > topk + 1) return 2;
            nshort[h] = row[1]; nsel[h] = row[2];
            const int* shortlist = row + 3;
            const int* final = shortlist + Ink2Cisa::MAX_SHORTLIST;
            if (!std::is_sorted(shortlist, shortlist + row[1]) || shortlist[0] < 0 || shortlist[row[1] - 1] >= old ||
                !std::includes(shortlist, shortlist + row[1], final, final + row[2])) return 2;
            std::copy_n(shortlist, row[1], shortlists.data() + h * Ink2Cisa::MAX_SHORTLIST);
            std::copy_n(final, row[2], selected.data() + h * Ink2Cisa::MAX_SEL);
        }
        CK(cudaMemcpy(E.d_pos, &pos_trace, sizeof(int), cudaMemcpyHostToDevice));
        auto copy = [](int* dst, const std::vector<int>& src) {
            CK(cudaMemcpy(dst, src.data(), src.size() * sizeof(int), cudaMemcpyHostToDevice));
        };
        copy(g_cisa.d_shortlist, shortlists); copy(g_cisa.d_shortlist_count, nshort);
        copy(g_cisa.d_dec_sel, selected); copy(g_cisa.d_dec_nsel, nsel);
        auto rerank = [&] { cisa_rerank<true>(S, g_latent.d_q, E.rel, E.d_pos, r, fmt); };
        for (int m : {0, 1, 2}) {
            mode(m); rerank(); gather(); merge();
            CK(cudaMemcpy(b.data(), E.att, QD * sizeof(float), cudaMemcpyDeviceToHost));
            float error = 0;
            if (m == 0) a = b;
            for (int i = 0; i < QD; ++i) {
                if (!std::isfinite(b[i])) return 1;
                error = std::max(error, std::abs(a[i] - b[i]));
            }
            if (error > 3e-5) return 1;
            const float rerank_us = ms(rerank);
            const float gather_us = ms(gather);
            std::printf("trace_pos=%d visit=%d rank=%d fmt=%d mode=%d rerank_us=%.3f gather_us=%.3f max_abs=%.9g\n",
                        pos_trace, visit, r, fmt, m, rerank_us, gather_us, error);
        }
        return 0;
    }
    for (int m : {0, 1, 2}) {
        mode(m); run();
        const float full = ms(run);
        const float select = ms(selector);
        const float gather_us = ms(gather);
        const float merge_us = ms(merge);
        const float coarse = ms([&] { cisa_make_shortlist<true>(g_latent.d_q, E.rel, E.d_pos, r, g_cisa.d_sum[0]); });
        const float rerank = ms([&] { cisa_rerank<true>(S, g_latent.d_q, E.rel, E.d_pos, r, fmt); });
        std::printf("cap=%d rank=%d fmt=%d mode=%d total_us=%.3f selector_us=%.3f coarse_us=%.3f rerank_us=%.3f gather_us=%.3f merge_us=%.3f\n",
                    cap, r, fmt, m, full, select, coarse, rerank, gather_us, merge_us);
    }
}
