#include "glimmer.h"
#include "ngram-map.h"
#include "phases.h"
#include "gguf.h"
#include "g04/verify.cuh"
#include "g04/dflash.h"
#include "g06/basin.cuh"
#include <chrono>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>

using namespace g02e;
using namespace g03;
using namespace g04;
using namespace g06;
using tokens = std::vector<llama_token>;
void llama_internal_glimmer_reserve(llama_context * ctx, uint32_t rows);
constexpr int mask = 201818;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Qwen4 be41e92d7 adaptive controller: expected committed prefix per ms, measured cost EMA, switching penalty.
struct controller {
    double cost[16] = {}, switch_ms = 0;
    int last = -1;
    void update(int width, double ms) {
        if (!cost[width]) cost[width] = ms;
        else if (last == width) cost[width] = .92 * cost[width] + .08 * ms;
        else switch_ms = .92 * switch_ms + .08 * std::max(0., ms - cost[width]);
        last = width;
    }
    int choose_dflash(const double * p) const {
        if (!cost[15]) return 15;
        if (!cost[7]) return 7;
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
        double prod = 1.;
        int keep = 0;
        for (int k = 1; k <= 15; ++k) {
            prod *= p[k];
            if (prod >= thresh) keep = k;
        }
        return keep <= 7 ? 7 : 15;
    }
};

namespace {
// The MT12 kernels and BasinKV callbacks share device workspace.
std::mutex workspace_mutex;

std::string setting(const char * name) {
    const char * value = getenv(name);
    return value ? value : "";
}

void check_file(const std::string & path, int64_t bytes, const char * description) {
    struct stat st{};
    if (stat(path.c_str(), &st) || st.st_size != bytes) {
        throw std::runtime_error(std::string("expected ") + description + ": " + path);
    }
}

void save_state(llama_context * ctx, std::vector<uint8_t> & data) {
    data.resize(llama_state_seq_get_size(ctx, 0));
    GGML_ASSERT(llama_state_seq_get_data(ctx, data.data(), data.size(), 0) == data.size());
}

void restore_state(llama_context * ctx, const std::vector<uint8_t> & data) {
    GGML_ASSERT(llama_state_seq_set_data(ctx, data.data(), data.size(), 0) == data.size());
}
} // namespace

struct glimmer_engine::impl {
    std::unique_lock<std::mutex> owner{workspace_mutex, std::try_to_lock};
    residency data;
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_adapter_lora * adapter = nullptr;
    llama_batch_ext * b = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_sampler_seq_config greedy = {};
    g04_assistant dft;
    int nv = 202048;
    int capacity = 0;
    std::string mode;
    bool df = false;
    bool gpu_pick = false;
    bool cached_greedy = false;
    bool workspace = false;
    bool split = false;
    u32 * extra = nullptr;
    static constexpr int small_batch = 64;
    tokens prefix, continuation;
    llama_token first = LLAMA_TOKEN_NULL;
    std::vector<uint8_t> target_state, draft_state;

    ~impl() {
        if (!owner.owns_lock()) return;
        if (g6basin.pending) g6basin.check(g6basin.pool.sync_background());
        dft.release();
        if (b) llama_batch_ext_free(b);
        if (ctx) llama_free(ctx);
        if (greedy.sampler) llama_sampler_free(greedy.sampler);
        if (adapter) llama_adapter_lora_free(adapter);
        g6basin.release();
        if (extra) CU(cudaFree(extra));
        if (workspace) {
            gws.release();
            gws = g04_workspace{};
        }
        if (model) llama_model_free(model);
    }

    void init(const std::string & path, int capacity, const std::string & requested) {
        if (!owner.owns_lock()) throw std::runtime_error("only one Glimmer engine is supported");
        mode = requested;
        this->capacity = capacity;
        const bool solo = mode == "solo";
        df = mode == "da" || mode == "da2" || mode == "agent";
        if (!df && !solo && mode != "base") throw std::runtime_error("invalid BEL_GLIMMER mode");
        if (capacity < 256 || capacity > 1056768) throw std::runtime_error("Glimmer needs -c 256..1056768");
        const auto draft = setting("BEL_GLIMMER_DRAFT");
        const auto basin = setting("BEL_GLIMMER_BASIN");
        if (basin != "" && basin != "4" && basin != "8") throw std::runtime_error("BEL_GLIMMER_BASIN must be 4 or 8");
        const bool cold = capacity > 4096 || !basin.empty();
        const int bits = basin == "4" ? 4 : 8;
        const auto lora = setting("BEL_GLIMMER_SOLO");
        if (solo) check_file(lora, 235297504, "BEL_GLIMMER_SOLO=SoloSpec-F16.gguf");
        check_file(path, 14381453504LL, "Muse Glimmer 1.5 30B FQ4-G256");
        bool mix = false;
        if (df) {
            struct stat st{};
            mix = !stat(draft.c_str(), &st) && st.st_size == 1109625280;
            const bool edge_q3 = mode == "agent" && st.st_size == 1190615488;
            if (!mix && !edge_q3) check_file(draft, 1337020864, "BEL_GLIMMER_DRAFT=43224.gguf or mix.gguf (agent also accepts 32223.gguf)");
        }
        if (df) {
            std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(gguf_init_from_file(draft.c_str(), {true, nullptr}), gguf_free);
            if (!meta || gguf_find_tensor(meta.get(), "fc.weight") < 0) throw std::runtime_error("invalid DFlash draft");
            for (int64_t i = 0; i < gguf_get_n_tensors(meta.get()); ++i) {
                if (gguf_get_tensor_type(meta.get(), i) == GGML_TYPE_FQ4_G256) throw std::runtime_error("DFlash requires a native MMQ draft");
            }
        }
        size_t free_b, total_b;
        CU(cudaMemGetInfo(&free_b, &total_b));
        int device = 0;
        CU(cudaGetDevice(&device));
        cudaDeviceProp prop{};
        CU(cudaGetDeviceProperties(&prop, device));
        if (prop.major != 8 || prop.minor != 6 || free_b < 11600 * mib) {
            throw std::runtime_error("Glimmer requires an idle 12 GiB SM86 device");
        }
        std::ifstream info("/proc/meminfo");
        std::string line;
        while (std::getline(info, line)) {
            long available;
            if (sscanf(line.c_str(), "MemAvailable: %ld", &available) == 1) {
                const double kv = cold ? double(std::max(capacity, 8448)) * (bits == 8 ? 6864 : 3536) / mib : 0;
                if (available / 1024. < kv + 1828 + 1024 + 2560) throw std::runtime_error("insufficient host memory for Glimmer and KV reserve");
                break;
            }
        }
        setenv("BEL_GRAPH_CACHE_SLOTS", "4", 0);
        gws.gate_spill = true;
        gws.offload = cold ? 156 : df ? 121 : solo ? 52 : 24;
        gws.ubatch = cold ? (mix ? 512 : 256) : df || solo ? 128 : 512;
        double arena = cold ? 9625 : df ? 10040 : solo ? 10870 : 11174;
        if (mode == "agent") {
            if (capacity <= 4096 || capacity > 262144 || bits != 8) {
                throw std::runtime_error("BEL_GLIMMER=agent needs 4097..262144 positions and INT8 BasinKV; use da2 for other profiles");
            }
            split = true;
            gws.wide_zip = true;
            gws.ubatch = 512;
        }
        if (cold && solo) {
            gws.offload = 72;
            arena = 10620;
        }
        model = open_model(path.c_str(), false, false);
        if (!model || llama_model_n_layer(model) != 52 || llama_model_n_embd(model) != 6656) throw std::runtime_error("invalid Glimmer model");
        vocab = llama_model_get_vocab(model);
        if (llama_vocab_n_tokens(vocab) != nv || strcmp(llama_vocab_get_text(vocab, mask), "<|reserved_special_token_1818|>")) {
            throw std::runtime_error("wrong Glimmer vocabulary");
        }
        int projections = 0;
        for (const auto & item : llama_internal_get_tensor_map(model)) {
            if (item.second->type == GGML_TYPE_FQ4_G256) ++projections;
        }
        if (projections != 418) throw std::runtime_error("expected the native FQ4_G256 target");
        data.load(model, false, g04_matmul, size_t(arena * mib), g04_place);
        gws.init(data);
        workspace = true;
        if (solo) {
            adapter = llama_adapter_lora_init(model, lora.c_str());
            if (!adapter) throw std::runtime_error("cannot load SoloSpec adapter");
        }
        auto cp = llama_context_default_params();
        cp.n_ctx = std::max(4096, capacity);
        cp.swa_full = false;
        cp.n_batch = cp.n_ubatch = gws.ubatch;
        cp.n_threads = cp.n_threads_batch = 6;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = df || solo ? 16 : 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = GGML_TYPE_Q4_0;
        if (cold) {
            g6basin.async_decode = true;
            g6basin.init(model, cp.n_ctx, bits, g6_stage_kv);
        }
        gpu_pick = !solo;
        if (gpu_pick) {
            greedy.sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(greedy.sampler, llama_sampler_init_greedy());
            cp.samplers = &greedy;
            cp.n_samplers = 1;
        }
        ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("cannot create packed target context");
        b = llama_batch_ext_init(ctx);
        if (df) dft.init(draft.c_str(), ctx, 6, GGML_TYPE_Q4_0);
        fprintf(stderr, "glimmer: MT12 mode=%s context=%d batch=%d basin=%d DMA=%d ZipVerify=%d\n", mode.c_str(), capacity, gws.ubatch, cold ? bits : 0, gws.n_slots, gws.use_zv);
    }

    void submit(int pos, const tokens & ids, int depth) {
        llama_batch_ext_clear(b);
        for (int i = 0; i < int(ids.size()); ++i) {
            int p = pos + i;
            GGML_ASSERT(llama_batch_ext_add_token(b, 0, ids[i]) == i);
            GGML_ASSERT(llama_batch_ext_set_pos(b, i, &p));
            GGML_ASSERT(llama_batch_ext_set_output_logits(b, i, true));
        }
        int rc = depth ? llama_decode_solospec(ctx, b, adapter, depth, false) :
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

    void set_phase(bool decode) {
        const int rows = decode ? small_batch : gws.ubatch;
        if (!split || int(llama_n_ubatch(ctx)) == rows) return;
        const double start = now_ms();
        llama_synchronize(ctx);
        CU(cudaStreamSynchronize(gws.dma));
        if (extra) {
            CU(cudaFree(extra));
            extra = nullptr;
            std::fill_n(gws.promoted, 4 * 52, nullptr);
        }
        llama_internal_glimmer_reserve(ctx, rows);
        size_t free_b, total_b;
        CU(cudaMemGetInfo(&free_b, &total_b));
        int count = 0;
        if (decode && free_b > 192 * mib) {
            // All 52 attention gates are pinned. Distribute the remaining DMA across layers.
            count = std::min(52, int((free_b - 192 * mib) / gws.largest));
            if (count && cudaMalloc(&extra, count * gws.largest) != cudaSuccess) {
                cudaGetLastError();
                count = 0;
            }
            for (int i = 0; i < count; ++i) {
                const int id = 4 * (i * 52 / count) + 1;
                const auto & h = gws.host.at(id);
                auto * dst = extra + i * (gws.largest / sizeof(u32));
                CU(cudaMemcpyAsync(dst, h.pinned, h.bytes, cudaMemcpyHostToDevice, gws.dma));
                gws.promoted[id] = dst;
            }
        }
        gws.ring_head = 0;
        gws.ring_enq = -1;
        for (int i = 0; i < gws.n_slots; ++i) {
            gws.ring_enq = gws.next_after(gws.ring_enq);
            gws.prefetch_into(i, gws.ring_enq);
        }
        CU(cudaStreamSynchronize(gws.dma));
        if (setting("BEL_GLIMMER_TRACE") == "1") fprintf(stderr, "glimmer_phase: rows=%d promoted=%d free_before=%.2f ms=%.2f\n", rows, count, free_b / mib, now_ms() - start);
    }

    int reuse_continuation(const tokens & input) {
        const int start = int(prefix.size());
        int end = start;
        // Leave one token to produce fresh next-token logits.
        while (end + 1 < int(input.size()) && end - start < int(continuation.size()) &&
               input[end] == continuation[end - start]) ++end;
        if (end == start) return 0;
        auto covers = [&](llama_context * context, int window) {
            const auto mem = llama_get_memory(context);
            const auto first_pos = llama_memory_seq_pos_min(mem, 0);
            return first_pos >= 0 && first_pos <= std::max(0, end - window) &&
                   llama_memory_seq_pos_max(mem, 0) == start + int(continuation.size()) - 1;
        };
        if (!covers(ctx, llama_model_n_swa(model)) || !covers(dft.ctx, 2048)) return 0;
        if (end < start + int(continuation.size())) {
            g6basin.truncate(end);
            rollback(end);
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(dft.ctx), 0, end, -1));
        }
        return end;
    }

    bool prefill(const tokens & input, int start, const std::function<bool()> & cancelled) {
        const int end = int(input.size());
        const llama_token * data = input.data();
        if (df && end - start >= 2048) llama_memory_clear(llama_get_memory(dft.ctx), true);
        for (int i = start; i < end; i += gws.ubatch) {
            if (cancelled()) return false;
            int n = std::min(gws.ubatch, end - i);
            llama_batch_ext_clear(b);
            for (int j = 0; j < n; ++j) {
                int p = i + j;
                GGML_ASSERT(llama_batch_ext_add_token(b, 0, data[p]) == j);
                GGML_ASSERT(llama_batch_ext_set_pos(b, j, &p));
                GGML_ASSERT(llama_batch_ext_set_output_logits(b, j, i + n == end && j == n - 1));
            }
            g6basin.begin(i, n, true);
            GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0);
            if (g6basin.pending) {
                llama_synchronize(ctx);
                g6basin.finish(n);
            }
            if (df) {
                int skip = std::max(0, end - 2048 - i);
                if (skip < n) dft.inject(i, n, skip);
            }
        }
        llama_synchronize(ctx);
        return true;
    }
};

glimmer_engine::glimmer_engine(const std::string & path, int capacity, const std::string & mode) : state(new impl) {
    state->init(path, capacity, mode);
}

glimmer_engine::~glimmer_engine() = default;
llama_model * glimmer_engine::model() const { return state->model; }
llama_context * glimmer_engine::context() const { return state->ctx; }

glimmer_stats glimmer_engine::generate(const tokens & prompt, int limit, bool cache,
                                        const std::function<bool(llama_token)> & emit, const std::function<bool()> & cancelled,
                                        const std::function<llama_token(int)> & sample) {
    auto & s = *state;
    glimmer_stats stats;
    if (prompt.empty() || limit <= 0) return stats;
    const double start = now_ms();
    const bool gpu = !sample && !s.adapter;
    if (gpu != s.gpu_pick) {
        if (gpu) {
            llama_sampler_free(s.greedy.sampler);
            s.greedy.sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(s.greedy.sampler, llama_sampler_init_greedy());
        }
        GGML_ASSERT(llama_set_sampler(s.ctx, 0, gpu ? s.greedy.sampler : nullptr));
        s.gpu_pick = gpu;
    }
    auto target_pick = [&](int row) { return sample ? sample(row) : s.pick(row); };
    const int pp = int(prompt.size());
    const bool reusable = prompt.size() > s.prefix.size() || (prompt.size() == s.prefix.size() && s.cached_greedy && !sample);
    if (cache && reusable && !s.prefix.empty() && std::equal(s.prefix.begin(), s.prefix.end(), prompt.begin())) {
        if (s.split) stats.cached = s.reuse_continuation(prompt);
        if (!stats.cached) {
            stats.cached = int(s.prefix.size());
            g6basin.truncate(stats.cached);
            restore_state(s.ctx, s.target_state);
            if (s.df) restore_state(s.dft.ctx, s.draft_state);
        }
    } else {
        s.prefix.clear();
        g6basin.reset();
        llama_memory_clear(llama_get_memory(s.ctx), true);
        if (s.df) llama_memory_clear(llama_get_memory(s.dft.ctx), true);
    }
    s.continuation.clear();
    if (stats.cached < pp) {
        if (pp - stats.cached > s.small_batch) s.set_phase(false);
        if (!s.prefill(prompt, stats.cached, cancelled)) {
            s.prefix.clear();
            llama_synchronize(s.ctx);
            return stats;
        }
        s.first = target_pick(-1);
        s.cached_greedy = !sample;
        if (cache) {
            save_state(s.ctx, s.target_state);
            if (s.df) save_state(s.dft.ctx, s.draft_state);
            s.prefix = prompt;
        }
    }
    s.set_phase(true);
    const double begin = now_ms();
    stats.prompt_ms = begin - start;
    const bool trace = setting("BEL_GLIMMER_TRACE") == "1";
    const bool lookup = s.split && setting("BEL_GLIMMER_NGRAM") == "1";
    glimmer_phases phases;
    if (trace || lookup) {
        for (int i = std::max(0, pp - 64); i < pp; ++i) phases.observe(s.vocab, prompt[i]);
    }
    tokens history;
    if (lookup) history.assign(prompt.end() - std::min(pp, 16384), prompt.end());
    int retry = 0;
    controller policy;
    int emitted = 0;
    tokens next;
    auto anchor = s.first;
    while (emitted < limit && !cancelled()) {
        const int pos = pp + emitted;
        const int room = s.capacity - pos;
        const double t = now_ms();
        tokens ids(1, anchor);
        bool copied = false;
        constexpr int depth = 4;
        const bool joint = s.adapter && room >= 3 * depth + 2;
        if (joint) {
            ids.insert(ids.end(), next.begin(), next.end());
            ids.resize(depth + 1, mask);
        } else if (s.df && room >= 16) {
            if (lookup && phases.code && !retry) {
                const auto match = common_ngram_simple_draft({12, 15}, history, anchor);
                // Never copy through a Glimmer recipient or turn delimiter.
                if (match.size() == 15 && std::none_of(match.begin(), match.end(), [](llama_token id) { return id >= 200000; })) {
                    ids.insert(ids.end(), match.begin(), match.end());
                    copied = true;
                }
            }
            if (!copied) {
                s.dft.propose(pos, 15, ids);
                const int width = s.mode == "da" ? policy.choose_dflash(s.dft.confidence) : policy.choose_dflash_margin(s.dft.confidence, 0.25);
                ids.resize(width + 1);
            }
        }
        const int width = int(ids.size()) - 1;
        if (joint) {
            ids.resize(3 * depth + 2, mask);
        }
        const double verify = now_ms();
        stats.proposal_ms += verify - t;
        g6basin.begin(pos, int(ids.size()), false, joint ? depth : 0);
        s.submit(pos, ids, joint ? depth : 0);
        const double elapsed = now_ms() - verify;
        stats.verify_ms += elapsed;
        stats.proposed += width;
        ++stats.rounds;
        auto phase = glimmer_phases::transition;
        int committed = 0;
        bool stop = false;
        do {
            if (trace || lookup) {
                const auto current = phases.observe(s.vocab, anchor);
                if (!committed) phase = current;
                else if (phase != current) phase = glimmer_phases::transition;
            }
            if (cache && s.split) s.continuation.push_back(anchor);
            ++committed;
            ++emitted;
            stop = !emit(anchor) || llama_vocab_is_eog(s.vocab, anchor) || emitted == limit;
            if (!stop) anchor = target_pick(committed - 1);
        } while (!stop && committed <= width && anchor == ids[committed]);
        stats.accepted += committed - 1;
        next.clear();
        // Only the causal prefix enters KV. Mask rows predict candidates for the next round.
        if (joint && !stop) {
            for (int k = 0; k < depth; ++k) next.push_back(s.pick(depth + 1 + committed + k, true));
        }
        if (committed < int(ids.size())) s.rollback(pos + committed);
        g6basin.finish(committed);
        if (s.df) {
            policy.update(width, elapsed);
            s.dft.inject(pos, committed);
        }
        if (lookup) {
            history.insert(history.end(), ids.begin(), ids.begin() + committed);
            if (history.size() > 32768) history.erase(history.begin(), history.begin() + 16384);
            if (retry) --retry;
            if (copied && committed < 8) retry = 4;
        }
        if (trace) {
            const double ms = now_ms() - t;
            fprintf(stderr, "glimmer_round: phase=%s drafter=%s pos=%d width=%d rows=%zu committed=%d accepted=%d acceptance=%.5f proposal_ms=%.3f verify_ms=%.3f total_ms=%.3f tps=%.2f\n",
                    phases.name(phase), joint ? "solo" : copied ? "ngram" : width ? "dflash" : "base", pos, width, ids.size(), committed, committed - 1,
                    width ? double(committed - 1) / width : 0., verify - t, elapsed, ms, committed * 1000. / ms);
        }
        if (stop) break;
    }
    stats.decode_ms = now_ms() - begin;
    const int rounds = std::max(1, stats.rounds);
    size_t free_b, total_b;
    CU(cudaMemGetInfo(&free_b, &total_b));
    fprintf(stderr, "glimmer: mode=%s pp=%d cached=%d pp_ms=%.2f emitted=%d rounds=%d commit=%.3f proposal_ms/rd=%.3f verify_ms/rd=%.3f decode_ms=%.2f free_mib=%.2f\n",
            s.mode.c_str(), pp, stats.cached, stats.prompt_ms, emitted, stats.rounds, double(emitted) / rounds,
            stats.proposal_ms / rounds, stats.verify_ms / rounds, stats.decode_ms, free_b / mib);
    return stats;
}
