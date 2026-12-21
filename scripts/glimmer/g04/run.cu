#include "verify.cuh"
#include "dflash.h"
#include "../g03/basin.cuh"
#include <chrono>
#include <array>
#include <sstream>
#include <sys/resource.h>

using namespace g02e;
using namespace g03;
using namespace g04;
using tokens = std::vector<llama_token>;
constexpr int mask = 201818;
static double now() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static tokens tokenize(const llama_vocab * v, const std::string & s, bool bos = false) {
    tokens t(s.size() + 32);
    int n = llama_tokenize(v, s.c_str(), s.size(), t.data(), t.size(), bos, true);
    GGML_ASSERT(n > 0);
    t.resize(n);
    return t;
}

static tokens prompt(const llama_vocab * v, int pp, const std::string & task) {
    std::string question;
    if (task == "math") question = "\nQuestion: Solve 3x + 7 = 28. Show the calculation.\nAnswer:";
    else if (task == "code") question = "\nImplement binary search in Python.\n```python\ndef binary_search(arr, target):\n    low, high =";
    else if (task == "key") question = "\nQuestion: What is the secret passkey?\nAnswer: The secret passkey is";
    else if (task == "qa") question = "\nQuestion: What is the capital of France? Answer:";
    else if (task == "prose") question = "\nWrite a concise technical explanation of how virtual memory paging works.\nExplanation:";
    else GGML_ABORT("unknown task");
    tokens result;
    for (int i = 0; int(result.size()) < pp; ++i) {
        auto line = tokenize(v, "Record " + std::to_string(i) + ": A scheduler batches queued tokens into contiguous segments while preserving strict causal dependencies across attention windows.\n", i == 0);
        result.insert(result.end(), line.begin(), line.end());
    }
    result.resize(pp);
    if (task == "key") {
        auto needle = tokenize(v, "\nRemember this: the secret passkey is 724913.\n");
        std::copy(needle.begin(), needle.end(), result.begin() + pp / 4);
    }
    auto tail = tokenize(v, question);
    std::copy(tail.begin(), tail.end(), result.end() - tail.size());
    return result;
}

// Qwen4 be41e92d7 adaptive controller: expected committed prefix per ms, measured cost EMA, switching penalty.
struct controller {
    static constexpr int widths[] = {1, 2, 4, 6, 8, 10, 12, 15};
    double cost[16] = {}, survival[16] = {}, switch_ms = 0;
    int last = -1, cooldown = 0;
    void update(int width, int accepted, double ms) {
        if (!cost[width]) cost[width] = ms;
        else if (last == width) cost[width] = .92 * cost[width] + .08 * ms;
        else switch_ms = .92 * switch_ms + .08 * std::max(0., ms - cost[width]);
        for (int k = 1; k <= width; ++k) survival[k] = .8 * survival[k] + .2 * (k <= accepted);
        last = width;
    }
    int choose_dflash(const double * p) const {
        if (!cost[15]) return 15;
        double expected = 1., prod = 1., best = cost[0] ? 1. / cost[0] : 0.;
        int selected = cost[0] ? 0 : 15;
        for (int k = 1; k <= 15; ++k) {
            prod *= p[k];
            expected += prod;
            if (!cost[k]) continue;
            double rate = expected / (cost[k] + (last == k ? 0. : .8 * switch_ms));
            if (rate > best) { selected = k; best = rate; }
        }
        return selected;
    }
    int choose_dflash_margin(const double * p, double thresh) const {
        // Sunk proposal cost: only truncate to a smaller width if expected prefix survival drops below thresh
        // so we hit ZipVerify's faster COLS=8 kernel (B<=8) instead of COLS=16 (B=9..16)!
        double prod = 1.;
        int keep = 0;
        for (int k = 1; k <= 15; ++k) {
            prod *= p[k];
            if (prod >= thresh) keep = k;
        }
        if (keep <= 7) return 7; // B = 8 hits ZipVerify COLS=8!
        return 15;               // B = 16 hits ZipVerify COLS=16!
    }
    int choose() {
        if (cooldown > 0) { --cooldown; return 0; }
        int best = 0;
        double best_rate = 1.0 / (cost[0] + (last > 0 ? .8 * switch_ms : 0.));
        for (int w : widths) {
            if (!cost[w]) continue;
            double expected = 1.;
            for (int k = 1; k <= w; ++k) expected += survival[k];
            double rate = expected / (cost[w] + (w == last ? 0. : .8 * switch_ms));
            if (rate > best_rate) { best = w; best_rate = rate; }
        }
        if (!best) cooldown = 2;
        return best;
    }
};

struct session {
    llama_context * ctx;
    const llama_vocab * vocab;
    llama_adapter_lora * adapter;
    llama_batch_ext * b;
    int nv;
    controller policy;
    g04_assistant dft;
    double adapt_thresh = 0.0;
    bool gpu_pick = false;

    void submit(int pos, const tokens & ids, int depth = 0, bool draft = false) {
        llama_batch_ext_clear(b);
        for (int i = 0; i < int(ids.size()); ++i) {
            int p = pos + i;
            GGML_ASSERT(llama_batch_ext_add_token(b, 0, ids[i]) == i);
            GGML_ASSERT(llama_batch_ext_set_pos(b, i, &p));
            GGML_ASSERT(llama_batch_ext_set_output_logits(b, i, true));
        }
        int rc = depth ? llama_decode_solospec(ctx, b, adapter, depth, draft) :
                 llama_process(ctx, ids.size() > 1 ? LLAMA_PROCESS_TYPE_VERIFY : LLAMA_PROCESS_TYPE_DECODE, b);
        GGML_ASSERT(rc == 0);
        llama_synchronize(ctx);
    }

    llama_token pick(int row, bool proposal = false) {
        if (gpu_pick) {
            const auto id = llama_get_sampled_token_ith(ctx, row);
            GGML_ASSERT(!proposal && id >= 0 && id < nv);
            return id;
        }
        auto * logits = llama_get_logits_ith(ctx, row);
        GGML_ASSERT(logits);
        auto * top = std::max_element(logits, logits + nv);
        if (proposal && top - logits == mask) {
            auto * left = std::max_element(logits, logits + mask);
            auto * right = std::max_element(logits + mask + 1, logits + nv);
            top = *left >= *right ? left : right;
        }
        GGML_ASSERT(std::isfinite(*top));
        return top - logits;
    }

    void rollback(int end) {
        auto mem = llama_get_memory(ctx);
        GGML_ASSERT(llama_memory_seq_rm(mem, 0, end, -1));
        GGML_ASSERT(llama_memory_seq_pos_max(mem, 0) == end - 1);
    }

    tokens run(tokens & input, int limit, const std::string & mode, const tokens & reference) {
        const bool adaptive = mode == "adaptive" || mode == "da" || mode == "da2";
        const bool two = mode[0] == 't';
        const bool df = mode[0] == 'd';
        if (df) llama_memory_clear(llama_get_memory(dft.ctx), true);
        int fixed = adaptive || mode == "base" ? 0 : std::stoi(mode.substr(1));
        GGML_ASSERT((adaptive || mode == "base" || fixed > 0) && fixed <= 15);
        llama_memory_clear(llama_get_memory(ctx), true);
        basin.reset();
        const int pp = input.size();
        double t0 = now();
        for (int i = 0; i < pp; i += gws.ubatch) {
            llama_batch batch = {};
            batch.token = input.data() + i;
            batch.n_tokens = std::min(gws.ubatch, pp - i);
            basin.begin(i, batch.n_tokens, true);
            GGML_ASSERT(llama_decode(ctx, batch) == 0);
            if (basin.pending) {
                llama_synchronize(ctx);
                basin.finish(batch.n_tokens);
            }
            if (df) dft.inject(i, batch.n_tokens, std::max(0, pp - 2048 - i));
        }
        llama_synchronize(ctx);
        GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == pp - 1);
        double t1 = now();
        llama_token anchor = pick(-1);
        tokens result, next;
        int rounds = 0, offered = 0, rows = 0, matches = 0;
        int hist[16] = {}, used[16] = {};
        double draft_ms = 0, verify_ms = 0, prop_ms = 0, inj_ms = 0, pick_ms = 0, rb_ms = 0, basin_ms = 0;
        while (int(result.size()) < limit) {
            const int pos = pp + result.size();
            int w = adaptive ? (df ? 15 : policy.choose()) : fixed;
            const double start = now();
            tokens ids(1, anchor);
            if (df) {
                dft.propose(pos, w, ids);
                if (mode == "da") {
                    w = policy.choose_dflash(dft.confidence);
                    ids.resize(w + 1);
                } else if (mode == "da2") {
                    w = policy.choose_dflash_margin(dft.confidence, adapt_thresh > 0 ? adapt_thresh : 0.25);
                    ids.resize(w + 1);
                }
            } else if (two) {
                ids.resize(w + 1, mask);
                submit(pos, ids, w, true);
                rollback(pos);
                for (int k = 1; k <= w; ++k) ids[k] = pick(k, true);
            } else if (w) {
                next.resize(w, mask);
                ids.insert(ids.end(), next.begin(), next.end());
                ids.resize(3 * w + 2, mask);
            }
            double verify = now();
            if (two || df) { draft_ms += verify - start; prop_ms += verify - start; }
            basin.begin(pos, ids.size(), false);
            submit(pos, ids, two || df ? 0 : w);
            double post_v = now();
            verify_ms += post_v - verify;
            rows += ids.size();
            offered += w;
            result.push_back(anchor);
            int accepted = 0;
            while (true) {
                anchor = pick(accepted);
                if (!gpu_pick && result.size() == 39 && getenv("G05_TRACE_MARGIN")) {
                    auto * logits = llama_get_logits_ith(ctx, accepted);
                    int second = anchor ? 0 : 1;
                    for (int i = 0; i < nv; ++i) if (i != anchor && logits[i] > logits[second]) second = i;
                    printf("margin mode=%s index=%zu batch=%zu row=%d top=%d:%.8f next=%d:%.8f\n", mode.c_str(), result.size(), ids.size(), accepted, anchor, logits[anchor], second, logits[second]);
                }
                if (accepted == w || anchor != ids[accepted + 1] || int(result.size()) >= limit || llama_vocab_is_eog(vocab, result.back())) break;
                ++accepted;
                result.push_back(anchor);
            }
            double post_p = now();
            pick_ms += post_p - post_v;
            if (w) rollback(pos + 1 + accepted);
            double post_r = now();
            rb_ms += post_r - post_p;
            basin.finish(accepted + 1);
            double post_b = now();
            basin_ms += post_b - post_r;
            next.clear();
            if (df) {
                const double inject_start = now();
                policy.update(w, accepted, post_v - verify);
                dft.inject(pos, accepted + 1);
                double dt = now() - inject_start;
                draft_ms += dt;
                inj_ms += dt;
            } else if (!two) {
                for (int k = 0; k < w; ++k) next.push_back(pick(w + 2 + accepted + k, true));
                policy.update(w, accepted, now() - start);
            }
            ++rounds;
            ++hist[accepted];
            ++used[w];
            if (llama_vocab_is_eog(vocab, result.back())) break;
        }
        double total = now() - t1;
        for (size_t i = 0; i < std::min(result.size(), reference.size()); ++i) matches += result[i] == reference[i];
        size_t prefix = 0;
        while (prefix < std::min(reference.size(), result.size()) && reference[prefix] == result[prefix]) ++prefix;
        std::vector<char> text(16384);
        int n = llama_detokenize(vocab, result.data(), result.size(), text.data(), text.size(), false, true);
        GGML_ASSERT(n >= 0);
        printf("mode=%s pp=%d pp_ms=%.3f pp_tps=%.3f emitted=%zu ms=%.3f tps=%.3f rounds=%d proposed=%d accepted=%zu commit=%.3f draft_ms=%.3f prop_ms=%.3f inj_ms=%.3f verify_ms=%.3f pick_ms=%.3f rb_ms=%.3f basin_ms=%.3f rows=%d matches=%d/%zu exact=%d hist=",
            mode.c_str(), pp, t1 - t0, pp * 1e3 / (t1 - t0), result.size(), total, result.size() * 1e3 / total, rounds, offered, result.size() - rounds,
            double(result.size()) / rounds, draft_ms, prop_ms, inj_ms, verify_ms, pick_ms, rb_ms, basin_ms, rows, matches, reference.size(), reference.empty() ? -1 : int(reference == result));
        for (int i = 0; i <= 15; ++i) if (hist[i]) printf("%d:%d,", i, hist[i]);
        printf(" widths=");
        for (int i = 0; i <= 15; ++i) if (used[i]) printf("%d:%d,", i, used[i]);
        printf(" prefix=%zu", prefix);
        if (prefix < std::min(reference.size(), result.size())) printf(" mismatch=%d/%d", reference[prefix], result[prefix]);
        printf("\ntext=%.*s\n", n, text.data());
        memory("post");
        return result;
    }
};

int main(int argc, char ** argv) {
    if (argc != 9 && argc != 10) {
        fprintf(stderr, "usage: run target.gguf adapter.gguf|draft.gguf|- pp tg task modes spill ubatch [draft_ngl]\n");
        return 1;
    }
    setbuf(stdout, nullptr);
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 1);
    setenv("BEL_GRAPH_CACHE_SLOTS", "4", 0);
    int pp = std::stoi(argv[3]), tg = std::stoi(argv[4]);
    gws.gate_spill = getenv("G05_GATE_SPILL") != nullptr;
    gws.offload = std::stoi(argv[7]);
    gws.ubatch = std::stoi(argv[8]);
    GGML_ASSERT(pp >= 64 && pp <= 262144 && tg > 0 && tg <= 2048 && gws.offload >= 0 && gws.offload <= 156 && gws.ubatch >= 64 && gws.ubatch <= 2048);
    auto * model = open_model(argv[1], false, false);
    auto * vocab = llama_model_get_vocab(model);
    GGML_ASSERT(llama_vocab_n_tokens(vocab) == 202048 && !strcmp(llama_vocab_get_text(vocab, mask), "<|reserved_special_token_1818|>"));
    memory("model");
    residency data;
    double capacity = 11445. - 11.30 * std::min(104, gws.offload) - (gws.gate_spill ? 11. : 55.) * std::max(0, gws.offload - 104);
    if (const char * cap_s = getenv("G04_ARENA_MIB")) capacity = atof(cap_s);
    data.load(model, false, g04_matmul, size_t(capacity * mib), g04_place);
    gws.init(data);
    memory("packed");
    const bool df = argc == 10;
    const bool solo = !df && strcmp(argv[2], "-");
    auto * adapter = solo ? llama_adapter_lora_init(model, argv[2]) : nullptr;
    GGML_ASSERT(!solo || adapter);
    memory("adapter");
    auto cp = llama_context_default_params();
    cp.n_ctx = std::max(4096, pp + tg + 48);
    cp.swa_full = false;
    cp.n_batch = cp.n_ubatch = gws.ubatch;
    cp.n_threads = cp.n_threads_batch = 6;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = solo ? 47 : df ? 16 : 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_Q4_0;
    if (const char * bits = getenv("G03_BASIN")) {
        GGML_ASSERT(!solo);
        basin.init(model, cp.n_ctx, std::stoi(bits), stage_kv);
        memory("basin");
    }
    llama_sampler_seq_config greedy = {};
    if (!solo && getenv("G05_GPU_PICK")) {
        greedy.sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(greedy.sampler, llama_sampler_init_greedy());
        cp.samplers = &greedy;
        cp.n_samplers = 1;
    }
    auto * ctx = llama_init_from_model(model, cp);
    GGML_ASSERT(ctx);
    memory("context");
    session s{ctx, vocab, adapter, llama_batch_ext_init(ctx), llama_vocab_n_tokens(vocab), {}, {}, 0.0};
    s.gpu_pick = greedy.sampler != nullptr;
    printf("gpu_pick=%d gate_spill=%d ubatch=%d\n", s.gpu_pick, gws.gate_spill, gws.ubatch);
    if (const char * th = getenv("G04_ADAPT_THRESH")) s.adapt_thresh = atof(th);
    if (df) {
        s.dft.init(argv[2], ctx, std::stoi(argv[9]));
        memory("draft");
    }
    auto warm = prompt(vocab, 64, "qa");
    s.run(warm, 3, "base", {});
    if (df && getenv("G04_WARM_DF")) s.run(warm, 3, "d15", {});
    std::stringstream tasks(argv[5]);
    std::string task;
    while (std::getline(tasks, task, ',')) {
        auto input = prompt(vocab, pp, task);
        tokens reference;
        printf("task=%s\n", task.c_str());
        std::stringstream modes(argv[6]);
        std::string mode;
        while (std::getline(modes, mode, ',')) {
            GGML_ASSERT(mode == "base" || (df && mode[0] == 'd') || (solo && (mode == "adaptive" || mode[0] == 'o' || mode[0] == 't')));
            auto output = s.run(input, tg, mode, reference);
            if (mode == "base") reference = output;
        }
    }
    s.dft.release();
    llama_batch_ext_free(s.b);
    llama_free(ctx);
    if (greedy.sampler) llama_sampler_free(greedy.sampler);
    if (adapter) llama_adapter_lora_free(adapter);
    basin.release();
    gws.release();
    llama_model_free(model);
    llama_backend_free();
    rusage r{};
    getrusage(RUSAGE_SELF, &r);
    printf("peak_rss_mib=%.2f\n", r.ru_maxrss / 1024.);
}
