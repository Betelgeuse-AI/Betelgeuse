// N14 P3: Fast C++ exact causal residency tournament (combined + two-tier GPU/Host).
// Reads flat trace files dumped by python: [n_reqs, (p_len, p_keys..., d_len, d_keys...)...]
// All keys are dense: il_dense * 512 + expert (0..14335).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <string>
#include <vector>

static constexpr int N_LAYERS = 28;
static constexpr int N_EXPERT = 512;
static constexpr int N_KEYS = N_LAYERS * N_EXPERT;
static constexpr double EXPERT_MB = 3342336.0 / 1e6;

struct Req {
    std::vector<int32_t> prompt;
    std::vector<int32_t> decode;
};

struct Trace {
    std::string name;
    int cap;
    int gpu_cap;
    std::vector<Req> reqs;
    double belady_mb = 0.0;
};

static Trace load_trace(const char * path, const char * name, int cap, int gpu_cap) {
    Trace tr{name, cap, gpu_cap, {}};
    std::ifstream in(path, std::ios::binary);
    if (!in) { fprintf(stderr, "Failed to open %s\n", path); std::exit(1); }
    int32_t n_reqs = 0;
    in.read((char *)&n_reqs, 4);
    tr.reqs.resize(n_reqs);
    for (int i = 0; i < n_reqs; ++i) {
        int32_t plen = 0, dlen = 0;
        in.read((char *)&plen, 4);
        tr.reqs[i].prompt.resize(plen);
        in.read((char *)tr.reqs[i].prompt.data(), plen * 4);
        in.read((char *)&dlen, 4);
        tr.reqs[i].decode.resize(dlen);
        in.read((char *)tr.reqs[i].decode.data(), dlen * 4);
    }
    return tr;
}

static double run_belady(const Trace & tr) {
    // Flatten sequence with decode mask
    std::vector<int32_t> seq;
    std::vector<uint8_t> is_dec;
    size_t n_tok = 0;
    for (const auto & r : tr.reqs) {
        for (int32_t k : r.prompt) { seq.push_back(k); is_dec.push_back(0); }
        for (int32_t k : r.decode) { seq.push_back(k); is_dec.push_back(1); }
        n_tok += r.decode.size() / 280;
    }
    const size_t n = seq.size();
    std::vector<int32_t> next_pos(n, std::numeric_limits<int32_t>::max());
    std::vector<int32_t> last(N_KEYS, std::numeric_limits<int32_t>::max());
    for (size_t i = n; i-- > 0;) {
        next_pos[i] = last[seq[i]];
        last[seq[i]] = (int32_t)i;
    }
    std::vector<uint8_t> in_c(N_KEYS, 0);
    std::vector<int32_t> cur_next(N_KEYS, -1);
    using P = std::pair<int32_t, int32_t>;
    std::priority_queue<P> pq;
    int used = 0;
    size_t dec_miss = 0;
    for (size_t i = 0; i < n; ++i) {
        int32_t k = seq[i];
        if (in_c[k]) {
            cur_next[k] = next_pos[i];
            pq.push({next_pos[i], k});
            continue;
        }
        if (is_dec[i]) dec_miss++;
        if (used < tr.cap) {
            in_c[k] = 1;
            cur_next[k] = next_pos[i];
            pq.push({next_pos[i], k});
            used++;
        } else {
            // Belady with bypass if new key's next use is strictly farther than farthest resident
            while (!pq.empty()) {
                auto [np, vk] = pq.top();
                if (!in_c[vk] || cur_next[vk] != np) { pq.pop(); continue; }
                if (np <= next_pos[i]) {
                    // bypass incoming key
                    goto done_step;
                }
                pq.pop();
                in_c[vk] = 0;
                break;
            }
            in_c[k] = 1;
            cur_next[k] = next_pos[i];
            pq.push({next_pos[i], k});
        }
    done_step: ;
    }
    return dec_miss * EXPERT_MB / n_tok;
}

struct N11RData {
    uint8_t prior[40 * 512];
    uint8_t rates[10 * 24 * 8];
    int moe_blocks[28] = {3,4,5,7,8,9,10,12,13,14,15,17,18,19,20,22,23,24,25,27,28,29,30,32,33,34,36,37};
    bool ok = false;
    void load(const char * path) {
        std::ifstream in(path, std::ios::binary);
        char m[4];
        if (!in.read(m, 4) || std::memcmp(m, "N11R", 4) != 0) return;
        if (!in.read((char *)prior, sizeof(prior))) return;
        if (!in.read((char *)rates, sizeof(rates))) return;
        ok = true;
    }
    uint8_t get_prior(int dense_key) const {
        return prior[moe_blocks[dense_key / 512] * 512 + (dense_key % 512)];
    }
};

struct Policy {
    std::string name;
    int kind;
    // 0=lru, 1=clock, 2=lru2, 3=lirs, 4=edt, 5=crf, 6=bypass_aged, 7=n11r, 8=n11r_ext, 9=srrip, 10=clock_crf, 11=lrfu_hybrid, 12=lecar, 13=hawkeye_like, 14=s3fifo
    double p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0;
    int sample_n = 0; // 0 = full scan
};

static double run_policy(const Trace & tr, const Policy & pol, const N11RData & n11r,
                         const std::vector<double> * layer_wt = nullptr, bool verbose_miss = false) {
    const int cap = tr.cap;
    std::vector<uint8_t> in_c(N_KEYS, 0);
    std::vector<int32_t> slot_of(N_KEYS, -1);
    std::vector<int32_t> keys; keys.reserve(cap);
    std::vector<int32_t> last_use(N_KEYS, -1);
    std::vector<int32_t> prev_use(N_KEYS, -1);
    std::vector<int32_t> uses(N_KEYS, 0);
    std::vector<int32_t> dec_uses(N_KEYS, 0);
    std::vector<double> crf(N_KEYS, 0.0);
    std::vector<double> recent16(N_KEYS, 0.0);
    std::vector<int> feat(N_KEYS, 0);
    std::vector<double> ema_gap(N_KEYS, 64.0);
    std::vector<int32_t> lclock(N_LAYERS, 0);
    std::vector<uint8_t> second(cap, 0);
    std::vector<int8_t> rrpv(cap, 3);
    std::vector<uint8_t> sel(N_KEYS, 0);
    std::vector<double> layer_ws(N_LAYERS, 256.0);
    std::vector<int> layer_miss_ema(N_LAYERS, 0);
    // S3-FIFO state (small FIFO + main FIFO + ghost)
    std::vector<uint8_t> in_small(cap, 0);
    std::vector<uint8_t> freq_bit(cap, 0);
    std::vector<uint8_t> ghost(N_KEYS, 0);
    std::vector<int32_t> small_q, main_q, ghost_q;
    const int small_cap = std::max(1, (int)(cap * (pol.p1 > 0 ? pol.p1 : 0.10)));
    // Hawkeye-like: per-key learned cache-friendly counter (-4..+4) based on last reuse gap vs adaptive threshold
    std::vector<int> opt_cnt(N_KEYS, 0);
    double adapt_gap_thresh = 160.0;
    // Track per-layer miss breakdown for diagnostics
    std::vector<size_t> miss_by_layer(N_LAYERS, 0);
    std::vector<size_t> miss_first(N_LAYERS, 0);
    std::vector<size_t> miss_single_evicted(N_LAYERS, 0);
    std::vector<uint8_t> was_evicted_single(N_KEYS, 0);
    // Exact per-key global token clock
    int64_t tok_now = 0;
    std::vector<int64_t> last_tok(N_KEYS, -10000);
    std::vector<int64_t> prev_tok(N_KEYS, -10000);
    // Last-eviction timestamp for LeCaR / ghost regret
    std::vector<int8_t> last_ev_pol(N_KEYS, 0); // 1=lru, 2=lfu
    double w_lru = 0.5;
    // For full-scan speed on large traces, use rotating sample or direct scan
    int hand = 0;
    size_t dec_miss = 0, dec_tok = 0;
    std::vector<int32_t> cur_sel;

    auto score_cand = [&](int32_t c, int s_idx) -> double {
        const int il = c >> 9;
        const double age = std::max(1.0, (double)(lclock[il] - last_use[c]));
        const double lb = layer_wt ? (*layer_wt)[il] : (pol.p3 != 0.0 ? std::pow((il + 1.0) / 14.5, pol.p3) : 1.0);
        switch (pol.kind) {
            case 0: return age * lb; // lru (with optional layer bias)
            case 2: { // lru2
                if (prev_use[c] < 0) return 1e9 + age;
                return (double)(lclock[il] - prev_use[c]);
            }
            case 3: { // lirs-approx
                const double thresh = pol.p1;
                const double gap = prev_use[c] >= 0 ? (double)(last_use[c] - prev_use[c]) : 1e6;
                if (gap > thresh) return 1e9 + age + std::min(gap, 5000.0);
                return age * (1.0 + gap / thresh) * lb;
            }
            case 4: { // edt (Mockingjay)
                const double g0 = pol.p1, age_w = pol.p2, over_w = pol.p4;
                if (uses[c] <= 1) return g0 + age * age_w;
                const double est = ema_gap[c];
                return (age <= est) ? (est - age) : (age - est) * over_w;
            }
            case 5: { // crf: (age + b0) * lb / (1 + crf_dec)^alpha
                const double hl = pol.p1, alpha = pol.p2, b0 = pol.p4;
                const double cd = crf[c] * std::exp2(-age / hl);
                return (age + b0) * lb / std::pow(1.0 + cd, alpha);
            }
            case 6: { // bypass_aged: single-use gets grace period p4, then evicted before multi-use
                const double hl = pol.p1, alpha = pol.p2, grace = pol.p4;
                if (uses[c] == 1 && age >= grace) return 1e7 + age;
                if (uses[c] == 1) return age * 0.25;
                const double cd = crf[c] * std::exp2(-age / hl);
                return (age + 4.0) * lb / std::pow(1.0 + cd, alpha);
            }
            case 7: { // exact N11R score
                const int ia = std::max(1, lclock[il] - last_use[c]);
                const int bin = 1 + (ia >= 2) + (ia >= 4) + (ia >= 8) + (ia >= 16) + (ia >= 32) + (ia >= 48) + (ia >= 64) + (ia >= 96);
                const double wt = 1.0 + n11r.rates[bin * 24 * 8 + feat[c]] / 32.0;
                return (ia + 8.0) * lb / (wt * wt * wt * wt);
            }
            case 8: { // N11R extended: tunable pow (p1), b0 (p2), lpow (p3), crf_mix (p4)
                const int ia = std::max(1, lclock[il] - last_use[c]);
                const int bin = 1 + (ia >= 2) + (ia >= 4) + (ia >= 8) + (ia >= 16) + (ia >= 32) + (ia >= 48) + (ia >= 64) + (ia >= 96);
                const double wt = 1.0 + n11r.rates[bin * 24 * 8 + feat[c]] / 32.0;
                double sc = (ia + pol.p2) * lb / std::pow(wt, pol.p1);
                if (pol.p4 > 0.0) {
                    const double cd = crf[c] * std::exp2(-ia / 64.0);
                    sc /= std::pow(1.0 + cd, pol.p4);
                }
                // Extra penalty if single-use and past grace (p5)
                if (pol.p5 > 0.0 && uses[c] == 1 && ia >= pol.p5) sc *= 4.0;
                return sc;
            }
            case 9: { // SRRIP
                return (double)rrpv[s_idx] * 1000.0 + age * 0.01;
            }
            case 11: { // hybrid LRFU + burst + depth: (age + b0)^beta * lb / (1 + crf)^alpha
                const double hl = pol.p1, alpha = pol.p2, b0 = pol.p4, g_pen = pol.p5;
                const double cd = crf[c] * std::exp2(-age / hl);
                double sc = (age + b0) * lb / std::pow(1.0 + cd, alpha);
                if (g_pen > 0.0 && prev_use[c] >= 0) {
                    const double g = std::max(1.0, (double)(last_use[c] - prev_use[c]));
                    sc *= (1.0 + g_pen * g / (g + 32.0));
                }
                return sc;
            }
            case 12: { // LeCaR-style online LRU vs CRF
                const double hl = pol.p1;
                const double cd = crf[c] * std::exp2(-age / hl);
                return (age + 4.0) / std::pow(1.0 + cd, 1.0 - w_lru);
            }
            case 13: { // Hawkeye-like: evict cache-averse (low opt_cnt) first, then oldest!
                const double bonus = (opt_cnt[c] > 0) ? pol.p2 : 1.0;
                return age * lb / bonus;
            }
            default: return age;
        }
    };

    auto batch = [&](int il, const int32_t * arr, int len, bool count_miss) {
        cur_sel.assign(arr, arr + len);
        for (int32_t k : cur_sel) sel[k] = 1;
        const int32_t t = lclock[il]++;
        for (int i = 0; i < len; ++i) {
            const int32_t k = arr[i];
            if (!in_c[k]) {
                if (count_miss) {
                    dec_miss++;
                    miss_by_layer[il]++;
                    if (uses[k] == 0) miss_first[il]++;
                    else if (was_evicted_single[k]) miss_single_evicted[il]++;
                }
                // LeCaR ghost hit adjustment
                if (pol.kind == 12 && last_ev_pol[k] != 0) {
                    const double lr = 0.05;
                    const double reward = std::exp(-std::min(100.0, (double)(tok_now - last_tok[k])) / 64.0);
                    if (last_ev_pol[k] == 1) w_lru = std::min(0.95, w_lru * std::exp(lr * reward));
                    else w_lru = std::max(0.05, w_lru * std::exp(-lr * reward));
                    const double s = w_lru + (1.0 - w_lru);
                    w_lru /= s;
                }
                int s_idx = -1;
                if ((int)keys.size() < cap) {
                    s_idx = (int)keys.size();
                    keys.push_back(k);
                } else {
                    if (pol.kind == 1 || pol.kind == 10) {
                        for (;;) {
                            int idx = hand;
                            hand = (hand + 1) % cap;
                            int32_t c = keys[idx];
                            if (sel[c]) continue;
                            if (second[idx]) { second[idx]--; continue; }
                            s_idx = idx;
                            break;
                        }
                    } else if (pol.kind == 14) {
                        // S3-FIFO simple
                        while (s_idx < 0) {
                            if ((int)small_q.size() >= small_cap && !small_q.empty()) {
                                int idx = small_q.front(); small_q.erase(small_q.begin());
                                if (sel[keys[idx]]) { small_q.push_back(idx); continue; }
                                if (freq_bit[idx] > 0) {
                                    freq_bit[idx] = 0; in_small[idx] = 0; main_q.push_back(idx);
                                } else {
                                    s_idx = idx;
                                    ghost[keys[idx]] = 1;
                                }
                            } else if (!main_q.empty()) {
                                int idx = main_q.front(); main_q.erase(main_q.begin());
                                if (sel[keys[idx]]) { main_q.push_back(idx); continue; }
                                if (freq_bit[idx] > 0) { freq_bit[idx]--; main_q.push_back(idx); }
                                else s_idx = idx;
                            } else {
                                s_idx = hand; hand = (hand + 1) % cap;
                            }
                        }
                    } else if (pol.sample_n > 0) {
                        double worst = -1e18;
                        for (int p = 0; p < pol.sample_n || s_idx < 0; ++p) {
                            int idx = hand;
                            hand = (hand + 1) % cap;
                            int32_t c = keys[idx];
                            if (sel[c]) continue;
                            double sc = score_cand(c, idx);
                            if (sc > worst) { worst = sc; s_idx = idx; }
                        }
                    } else {
                        double worst = -1e18;
                        for (int idx = 0; idx < cap; ++idx) {
                            int32_t c = keys[idx];
                            if (sel[c]) continue;
                            double sc = score_cand(c, idx);
                            if (sc > worst) { worst = sc; s_idx = idx; }
                        }
                    }
                    int32_t ev = keys[s_idx];
                    if (pol.kind == 12) {
                        const double age = std::max(1.0, (double)(lclock[ev >> 9] - last_use[ev]));
                        const double cd = crf[ev] * std::exp2(-age / pol.p1);
                        last_ev_pol[ev] = (cd < 1.5) ? 1 : 2;
                    }
                    if (uses[ev] == 1) was_evicted_single[ev] = 1;
                    in_c[ev] = 0;
                    slot_of[ev] = -1;
                    keys[s_idx] = k;
                }
                in_c[k] = 1;
                slot_of[k] = s_idx;
                if (pol.kind == 1) second[s_idx] = (uses[k] >= 1) ? 1 : 0;
                else if (pol.kind == 10) second[s_idx] = std::min((int)pol.p1, (uses[k] >= 1) + (uses[k] >= 3));
                else if (pol.kind == 9) rrpv[s_idx] = ghost[k] ? 1 : 2;
                else if (pol.kind == 14) {
                    freq_bit[s_idx] = 0;
                    if (ghost[k]) { in_small[s_idx] = 0; main_q.push_back(s_idx); ghost[k] = 0; }
                    else { in_small[s_idx] = 1; small_q.push_back(s_idx); }
                }
            } else {
                int s_idx = slot_of[k];
                if (pol.kind == 1) second[s_idx] = 1;
                else if (pol.kind == 10) second[s_idx] = std::min((int)pol.p1, second[s_idx] + 1);
                else if (pol.kind == 9) rrpv[s_idx] = 0;
                else if (pol.kind == 14) freq_bit[s_idx] = std::min<uint8_t>(3, freq_bit[s_idx] + 1);
            }
            if (last_use[k] >= 0) {
                int gap = std::max(1, t - last_use[k]);
                ema_gap[k] = (uses[k] == 1) ? (double)gap : (0.5 * ema_gap[k] + 0.5 * gap);
                prev_use[k] = last_use[k];
                if (pol.kind == 13) {
                    if (gap <= pol.p1) opt_cnt[k] = std::min(4, opt_cnt[k] + 1);
                    else opt_cnt[k] = std::max(-4, opt_cnt[k] - 1);
                }
            }
            // Update N11R recent
            const double v = 1.0 + recent16[k] * std::exp2((last_use[k] >= 0 ? (last_use[k] - t) : -10000) / 16.0);
            recent16[k] = v;
            feat[k] = n11r.get_prior(k) * 8 + (v >= 1.01f) + (v >= 1.25f) + (v >= 1.6f) + (v >= 2) + (v >= 2.75f) + (v >= 4) + (v >= 7);
            // Update CRF (hl defaults to 128 for non-CRF policies)
            const double hl = (pol.kind == 5 || pol.kind == 6 || pol.kind == 11 || pol.kind == 12) ? pol.p1 : 128.0;
            const double dt = last_use[k] >= 0 ? std::max(0.0, (double)(t - last_use[k])) : 10000.0;
            crf[k] = crf[k] * std::exp2(-dt / hl) + 1.0;
            last_use[k] = t;
            last_tok[k] = tok_now;
            uses[k]++;
        }
        for (int32_t k : cur_sel) sel[k] = 0;
    };

    for (const auto & r : tr.reqs) {
        size_t i = 0;
        while (i < r.prompt.size()) {
            int il = r.prompt[i] >> 9;
            size_t j = i + 1;
            while (j < r.prompt.size() && (r.prompt[j] >> 9) == il) j++;
            batch(il, r.prompt.data() + i, (int)(j - i), false);
            i = j;
        }
        for (size_t t0 = 0; t0 < r.decode.size(); t0 += 280) {
            dec_tok++;
            tok_now++;
            for (int il = 0; il < 28; ++il) {
                batch(il, r.decode.data() + t0 + il * 10, 10, true);
            }
        }
    }
    if (verbose_miss) {
        size_t tf = 0, ts = 0, tot = 0;
        for (int il = 0; il < 28; ++il) { tf += miss_first[il]; ts += miss_single_evicted[il]; tot += miss_by_layer[il]; }
        printf("  [diag %s] total=%.2f MB/t  compulsory=%.2f (%.1f%%)  evicted_single_revisit=%.2f (%.1f%%)  multi_cap=%.2f (%.1f%%)\n",
               tr.name.c_str(), tot * EXPERT_MB / dec_tok,
               tf * EXPERT_MB / dec_tok, 100.0 * tf / tot,
               ts * EXPERT_MB / dec_tok, 100.0 * ts / tot,
               (tot - tf - ts) * EXPERT_MB / dec_tok, 100.0 * (tot - tf - ts) / tot);
        printf("  early(0..5)=%.1f%%  mid(6..16)=%.1f%%  late(17..27)=%.1f%%\n",
               100.0 * (miss_by_layer[0]+miss_by_layer[1]+miss_by_layer[2]+miss_by_layer[3]+miss_by_layer[4]+miss_by_layer[5]) / tot,
               100.0 * ([&]{ size_t s=0; for(int i=6;i<=16;i++) s+=miss_by_layer[i]; return s; }()) / tot,
               100.0 * ([&]{ size_t s=0; for(int i=17;i<=27;i++) s+=miss_by_layer[i]; return s; }()) / tot);
    }
    return dec_miss * EXPERT_MB / dec_tok;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <fit.bin>\n", argv[0]); return 1; }
    N11RData n11r;
    n11r.load(argv[1]);
    printf("N11R loaded: %d\n", (int)n11r.ok);

    std::vector<Trace> traces;
    traces.push_back(load_trace("/tmp/n14_held_fast.bin", "held_f", 5708, 1725));
    traces.push_back(load_trace("/tmp/n14_held_exact.bin", "held_e", 5708, 1725));
    traces.push_back(load_trace("/tmp/n14_v2_ha.bin", "v2_ha", 5548, 1725));
    traces.push_back(load_trace("/tmp/n14_v2_de.bin", "v2_de", 5548, 1725));
    double bel_mean = 0;
    for (auto & t : traces) {
        t.belady_mb = run_belady(t);
        bel_mean += t.belady_mb;
        printf("Trace %-8s cap=%d Belady_MIN=%.2f MB/tok\n", t.name.c_str(), t.cap, t.belady_mb);
    }
    bel_mean /= traces.size();

    // Diagnostics under LRU
    for (const auto & t : traces) {
        Policy lru{"lru", 0};
        run_policy(t, lru, n11r, nullptr, true);
    }

    std::vector<Policy> pols = {
        {"lru",                0, 0, 0, 0, 0, 0, 0},
        {"lru_lp-0.5",         0, 0, 0, -0.5, 0, 0, 0},
        {"lru_lp-1.0",         0, 0, 0, -1.0, 0, 0, 0},
        {"clock",              1, 0, 0, 0, 0, 0, 0},
        {"clock_crf(2)",      10, 2, 0, 0, 0, 0, 0},
        {"clock_crf(3)",      10, 3, 0, 0, 0, 0, 0},
        {"lru2",               2, 0, 0, 0, 0, 0, 0},
        {"lirs(t=64)",         3, 64, 0, 0, 0, 0, 0},
        {"lirs(t=128)",        3, 128, 0, 0, 0, 0, 0},
        {"lirs(t=256)",        3, 256, 0, 0, 0, 0, 0},
        {"lirs(t=512)",        3, 512, 0, 0, 0, 0, 0},
        {"edt(200,1,2)",       4, 200, 1, 0, 2, 0, 0},
        {"edt(400,2,1.5)",     4, 400, 2, 0, 1.5, 0, 0},
        {"edt(600,1,1)",       4, 600, 1, 0, 1, 0, 0},
        {"srrip",              9, 0, 0, 0, 0, 0, 0},
        {"s3fifo(0.10)",      14, 0.10, 0, 0, 0, 0, 0},
        {"s3fifo(0.20)",      14, 0.20, 0, 0, 0, 0, 0},
        {"lecar(h64)",        12, 64, 0, 0, 0, 0, 0},
        {"lecar(h128)",       12, 128, 0, 0, 0, 0, 0},
        {"hawkeye(g=64,b=4)", 13, 64, 4, 0, 0, 0, 0},
        {"hawkeye(g=128,b=2)",13, 128, 2, 0, 0, 0, 0},
        {"hawkeye(g=128,b=4)",13, 128, 4, 0, 0, 0, 0},
        {"bypass_aged(g=4)",   6, 64, 1.0, 0, 4, 0, 0},
        {"bypass_aged(g=8)",   6, 64, 1.0, 0, 8, 0, 0},
        {"bypass_aged(g=16)",  6, 64, 1.0, 0, 16, 0, 0},
        {"bypass_aged(g=32)",  6, 64, 1.0, 0, 32, 0, 0},
        {"bypass_aged(g=16h128)", 6, 128, 0.5, 0, 16, 0, 0},
        {"crf(h32,a0.5)",      5, 32, 0.5, 0, 0, 0, 0},
        {"crf(h64,a0.5)",      5, 64, 0.5, 0, 0, 0, 0},
        {"crf(h64,a1.0)",      5, 64, 1.0, 0, 0, 0, 0},
        {"crf(h128,a0.5)",     5, 128, 0.5, 0, 0, 0, 0},
        {"crf(h128,a1.0)",     5, 128, 1.0, 0, 0, 0, 0},
        {"crf(h128,a0.5,lp-.5)",5, 128, 0.5, -0.5, 0, 0, 0},
        {"crf(h128,a0.5,lp-1)",5, 128, 0.5, -1.0, 0, 0, 0},
        {"crf(h64,a0.5,lp-.5)",5, 64, 0.5, -0.5, 0, 0, 0},
        {"crf(h64,a0.5,b8)",   5, 64, 0.5, 0, 8, 0, 0},
        {"crf(h64,a0.5,b8lp-.5)",5, 64, 0.5, -0.5, 8, 0, 0},
        {"lrfu(h64,a1,b4,g1)",11, 64, 1.0, 0, 4, 1.0, 0},
        {"lrfu(h64,a1,b4,g2)",11, 64, 1.0, 0, 4, 2.0, 0},
        {"n11r_cur(full)",     7, 0, 0, 0, 0, 0, 0},
        {"n11r_cur(s=64)",     7, 0, 0, 0, 0, 0, 64},
        {"n11r_cur(s=128)",    7, 0, 0, 0, 0, 0, 128},
        {"n11r_p4_b8_lp-.5",   8, 4.0, 8.0, -0.5, 0, 0, 0},
        {"n11r_p3_b8",         8, 3.0, 8.0, 0, 0, 0, 0},
        {"n11r_p5_b8",         8, 5.0, 8.0, 0, 0, 0, 0},
        {"n11r_p6_b8",         8, 6.0, 8.0, 0, 0, 0, 0},
        {"n11r_p4_b0",         8, 4.0, 0.0, 0, 0, 0, 0},
        {"n11r_p4_b16",        8, 4.0, 16.0, 0, 0, 0, 0},
        {"n11r_p4_b8_crf0.5",  8, 4.0, 8.0, 0, 0.5, 0, 0},
        {"n11r_p4_b8_sg8",     8, 4.0, 8.0, 0, 0, 8.0, 0},
        {"n11r_p4_b8_sg16",    8, 4.0, 8.0, 0, 0, 16.0, 0},
        {"n11r_p2_b4_crf0.5",  8, 2.0, 4.0, 0, 0.5, 0, 0},
        {"n11r_p2_b4_lp-.5",   8, 2.0, 4.0, -0.5, 0, 0, 0},
        {"n11r_p3_b4_lp-.8",   8, 3.0, 4.0, -0.8, 0, 0, 0},
    };

    printf("\n%-24s %7s %7s %7s %7s %7s %9s\n", "policy", "held_f", "held_e", "v2_ha", "v2_de", "mean", "gap_cls");
    double lru_mean = 0;
    for (size_t i = 0; i < pols.size(); ++i) {
        double v[4], m = 0;
        for (int j = 0; j < 4; ++j) {
            v[j] = run_policy(traces[j], pols[i], n11r);
            m += v[j];
        }
        m /= 4.0;
        if (i == 0) lru_mean = m;
        double gc = (lru_mean - m) / (lru_mean - bel_mean) * 100.0;
        printf("%-24s %7.2f %7.2f %7.2f %7.2f %7.2f %+8.1f%%\n",
               pols[i].name.c_str(), v[0], v[1], v[2], v[3], m, gc);
    }
    printf("%-24s %7.2f %7.2f %7.2f %7.2f %7.2f %9s\n",
           "BELADY MIN", traces[0].belady_mb, traces[1].belady_mb, traces[2].belady_mb, traces[3].belady_mb, bel_mean, "+100.0%");
    return 0;
}
