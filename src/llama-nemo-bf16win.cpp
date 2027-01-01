#include "llama-nemo-bf16win.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "nemochonk-bf16win.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

static bool enabled(const char * name) {
    const char * value = std::getenv(name);
    return value && std::atoi(value) != 0;
}

struct llama_nemo_bf16win::impl {
    struct device_store {
        ggml_backend_buffer_type_t buft = nullptr;
        ggml_context_ptr           ctx;
        ggml_backend_buffer_ptr    buf;
    };

    struct planned_matrix {
        ggml_tensor *            w = nullptr;
        nemo_bf16win_info        info;
        llama_nemo_bf16win_entry e;
    };

    std::unordered_map<ggml_backend_dev_t, device_store> by_device;
    std::unordered_map<const ggml_tensor *, llama_nemo_bf16win_entry> entries;
    std::vector<planned_matrix> planned;
    size_t packed = 0;
    size_t saved  = 0;

    static bool kernel_eligible(ggml_tensor * w) {
        if (w == nullptr || w->type != GGML_TYPE_BF16 || !ggml_is_contiguous(w) || !w->buffer || !w->data) {
            return false;
        }
        const int64_t cols   = w->ne[0];
        const int64_t rows   = w->ne[1];
        if (cols <= 0 || cols > INT32_MAX || rows <= 0) {
            return false;
        }
        const int64_t padded = ((cols + 255) / 256) * 256;
        return rows <= INT32_MAX / padded;
    }

    static const uint16_t * tensor_host_view(ggml_tensor * w, std::vector<uint16_t> & scratch) {
        if (w->type == GGML_TYPE_F32) {
            const size_t n = (size_t) (w->ne[0] * w->ne[1]);
            const uint32_t * src32 = nullptr;
            std::vector<uint32_t> tmp32;
            if (ggml_backend_buffer_is_host(w->buffer)) {
                src32 = (const uint32_t *) w->data;
            } else {
                tmp32.resize(n);
                ggml_backend_tensor_get(w, tmp32.data(), 0, n * sizeof(uint32_t));
                src32 = tmp32.data();
            }
            scratch.resize(n);
            for (size_t i = 0; i < n; ++i) {
                if ((src32[i] & 0xffffu) != 0u) {
                    throw std::runtime_error("nemo_bf16win: F32 tensor is not exact BF16: " + std::string(w->name));
                }
                scratch[i] = (uint16_t) (src32[i] >> 16);
            }
            return scratch.data();
        }
        if (ggml_backend_buffer_is_host(w->buffer)) {
            return (const uint16_t *) w->data;
        }
        const size_t n = (size_t) (w->ne[0] * w->ne[1]);
        scratch.resize(n);
        ggml_backend_tensor_get(w, scratch.data(), 0, n * sizeof(uint16_t));
        return scratch.data();
    }

    static void release_mmap_pages(ggml_tensor * w) {
#if defined(__linux__)
        if (!ggml_backend_buffer_is_host(w->buffer)) {
            return;
        }
        const size_t page = (size_t) sysconf(_SC_PAGESIZE);
        const uintptr_t addr = (uintptr_t) w->data;
        const size_t nbytes = ggml_nbytes(w);
        const uintptr_t start = (addr + page - 1) & ~(page - 1);
        const uintptr_t end = (addr + nbytes) & ~(page - 1);
        if (end > start) {
            madvise((void *) start, end - start, MADV_DONTNEED);
        }
#else
        (void) w;
#endif
    }

    static unsigned group_peak(const uint16_t * src, int group) {
        unsigned peak = 0;
        for (int j = 0; j < group; ++j) {
            peak = std::max(peak, src[j] & 0x7fffu);
        }
        return peak;
    }

    void plan_i8(ggml_tensor * w, device_store & ds) {
        if (!ggml_backend_buffer_is_host(w->buffer) || w->ne[0] % 128 || !ggml_is_matrix(w)) {
            throw std::runtime_error("N09 needs host-mapped, aligned matrices: " + std::string(w->name));
        }
        const auto * src = (const uint16_t *) w->data;
        const int n = ggml_nelements(w);
        llama_nemo_bf16win_entry e;
        e.group = enabled("BEL_NEMO_I8_ROW") ? w->ne[0] : 32;
        e.dp4a = enabled("BEL_NEMO_I8_DP4A");
        unsigned lo = 0x7fff, hi = 0;
        for (int i = 0; i < n; i += e.group) {
            const unsigned peak = group_peak(src + i, e.group);
            if (peak) {
                lo = std::min(lo, peak);
                hi = std::max(hi, peak);
            }
        }
        if (hi >= 0x7f80 || (hi && lo < 0x0800)) {
            throw std::runtime_error("N09 unsupported weight range: " + std::string(w->name));
        }
        e.bits = 16;
        if (enabled("BEL_NEMO_I8_PULSAR")) {
            e.base = hi ? lo - 1 : 0;
            e.bits = 1;
            while ((1u << e.bits) <= hi - e.base) {
                ++e.bits;
            }
        }
        const int words = ((n / e.group) * e.bits + 31) / 32 + 1;
        e.raw = ggml_new_tensor_1d(ds.ctx.get(), GGML_TYPE_I8, n);
        e.codes = ggml_new_tensor_1d(ds.ctx.get(), GGML_TYPE_I32, words);
        ggml_set_name(e.raw, (std::string(w->name) + ".i8").c_str());
        ggml_set_name(e.codes, (std::string(w->name) + ".peaks").c_str());
        planned.push_back({w, {}, e});
        entries[w] = e;
        packed += n + words * sizeof(uint32_t);
        saved += n - words * sizeof(uint32_t);
        LLAMA_LOG_INFO("N09 %s n=%d group=%d bits=%d words=%d dp4a=%d\n", w->name, n, e.group, e.bits, words, e.dp4a);
    }

    static void upload_i8(const planned_matrix & pm, const uint16_t * src) {
        const auto & e = pm.e;
        const int n = ggml_nelements(e.raw);
        std::vector<int8_t> q(n);
        std::vector<uint32_t> data(ggml_nelements(e.codes));
        for (int i = 0; i < n; i += e.group) {
            const unsigned peak = group_peak(src + i, e.group);
            const float inv = peak ? 127.0f / ggml_bf16_to_fp32({(uint16_t) peak}) : 0.0f;
            for (int j = 0; j < e.group; ++j) {
                q[i + j] = (int8_t) std::nearbyint(ggml_bf16_to_fp32({src[i + j]}) * inv);
            }
            const unsigned bit = (i / e.group) * e.bits;
            const uint64_t pair = uint64_t(peak ? peak - e.base : 0) << (bit % 32);
            data[bit / 32] |= uint32_t(pair);
            data[bit / 32 + 1] |= uint32_t(pair >> 32);
        }
        // Verify the completed stream, including fields that straddle two words.
        for (int i = 0; i < n; i += e.group) {
            const unsigned bit = (i / e.group) * e.bits;
            const uint64_t pair = data[bit / 32] | (uint64_t(data[bit / 32 + 1]) << 32);
            const unsigned code = (pair >> (bit % 32)) & ((1u << e.bits) - 1);
            if ((code ? e.base + code : 0u) != group_peak(src + i, e.group)) {
                throw std::runtime_error("N09 scale mismatch");
            }
        }
        ggml_backend_tensor_set(e.raw, q.data(), 0, q.size());
        ggml_backend_tensor_set(e.codes, data.data(), 0, data.size() * sizeof(uint32_t));
    }

    void plan_router_bf16(ggml_tensor * w, device_store & ds) {
        const int64_t cols = w->ne[0];
        const int64_t rows = w->ne[1];
        const uint64_t packed_bytes = (uint64_t) rows * (uint64_t) cols * sizeof(uint16_t);
        llama_nemo_bf16win_entry e;
        e.padded = cols;
        e.raw = ggml_new_tensor_2d(ds.ctx.get(), GGML_TYPE_BF16, cols, rows);
        ggml_set_name(e.raw, (std::string(w->name) + ".bf16").c_str());
        planned.push_back({ w, {}, e });
        entries[w] = e;
        packed += packed_bytes;
        saved += (size_t) ((uint64_t) rows * (uint64_t) cols * 4 - packed_bytes);
        LLAMA_LOG_INFO("%s: %s cols=%lld rows=%lld native BF16 packed=%.1f MiB (raw %.1f MiB)\n",
                       __func__, w->name, (long long) cols, (long long) rows,
                       packed_bytes / 1048576.0, rows * cols * 4 / 1048576.0);
    }

    void plan_one(ggml_tensor * w, device_store & ds) {
        const int64_t cols = w->ne[0];
        const int64_t rows = w->ne[1];

        std::vector<uint16_t> scratch;
        const uint16_t * src = tensor_host_view(w, scratch);

        const char * c42_env = std::getenv("BEL_NEMO_BF16_C42");
        const char * r7_env  = std::getenv("BEL_NEMO_BF16_ROW7");
        const char * ro_env  = std::getenv("BEL_NEMO_BF16_ROWOFF");
        const char * c768_env = std::getenv("BEL_NEMO_BF16_768");
        const bool want_c42  = !c42_env || std::atoi(c42_env) != 0;
        const bool col_ok    = (cols % 512 == 0) || (c768_env && std::atoi(c768_env) != 0 && cols == 768);
        const bool want_r7   = (!r7_env || std::atoi(r7_env) != 0) && want_c42 && enabled("BEL_NEMO_BF16_EXACT") && col_ok;
        const bool want_ro   = (ro_env && std::atoi(ro_env) != 0) && want_c42 && enabled("BEL_NEMO_BF16_EXACT") && col_ok;
        nemo_bf16win_info info;
        if (!nemo_bf16win_probe(src, rows, cols, info, want_r7)) {
            throw std::runtime_error("nemo_bf16win: probe failed for " + std::string(w->name));
        }

        const int64_t total = info.rows * info.padded;
        const uint64_t raw_bytes     = (uint64_t) total;
        const uint64_t codes_bytes   = (uint64_t) (total / 8 * 3);
        const bool use_ro            = want_ro && info.padded == cols;
        const uint64_t offsets_elems = use_ro ? (uint64_t) rows : (uint64_t) (total / 256);
        const uint64_t esc_bytes     = info.escapes;

        llama_nemo_bf16win_entry e;
        e.base    = info.base;
        e.padded  = info.padded;
        e.paired  = enabled("BEL_NEMO_BF16_EXACT");
        e.c42     = want_c42 && e.paired && info.padded == cols && col_ok;
        e.row_off = e.c42 && use_ro;
        e.row_base_off = (e.c42 && info.row_base) ? (int32_t) info.esc_data_bytes : -1;
        e.raw     = ggml_new_tensor_1d(ds.ctx.get(), GGML_TYPE_I8, (int64_t) raw_bytes);
        e.codes   = ggml_new_tensor_1d(ds.ctx.get(), GGML_TYPE_I8, (int64_t) codes_bytes);
        e.offsets = ggml_new_tensor_1d(ds.ctx.get(), GGML_TYPE_I32, (int64_t) offsets_elems);
        e.escapes = ggml_new_tensor_1d(ds.ctx.get(), GGML_TYPE_I8, (int64_t) std::max<uint64_t>(esc_bytes, 1));
        ggml_set_name(e.raw, (std::string(w->name) + ".bf16win_raw").c_str());
        ggml_set_name(e.codes, (std::string(w->name) + ".bf16win_codes").c_str());
        ggml_set_name(e.offsets, (std::string(w->name) + ".bf16win_offsets").c_str());
        ggml_set_name(e.escapes, (std::string(w->name) + ".bf16win_escapes").c_str());

        const uint64_t packed_bytes = raw_bytes + codes_bytes + esc_bytes + offsets_elems * sizeof(uint32_t);
        planned.push_back({ w, info, e });
        entries[w] = e;
        packed += packed_bytes;
        const uint64_t orig_bytes = w->type == GGML_TYPE_F32 ? (uint64_t) rows * cols * 4 : (uint64_t) rows * cols * 2;
        saved  += (size_t) orig_bytes - (size_t) packed_bytes;
        LLAMA_LOG_INFO("%s: %s cols=%lld rows=%lld base=%u packed=%.1f MiB (raw %.1f MiB)\n",
                       __func__, w->name, (long long) cols, (long long) rows, info.base,
                       packed_bytes / 1048576.0, orig_bytes / 1048576.0);
    }

    // encode, verify, upload, and release one matrix at a time to bound transient RAM
    void upload_streaming() {
        for (const auto & pm : planned) {
            std::vector<uint16_t> scratch;
            const uint16_t * src = tensor_host_view(pm.w, scratch);

            if (pm.e.group) {
                upload_i8(pm, src);
                release_mmap_pages(pm.w);
                continue;
            }
            if (pm.e.raw && pm.e.raw->type == GGML_TYPE_BF16) {
                ggml_backend_tensor_set(pm.e.raw, src, 0, (size_t) pm.w->ne[0] * (size_t) pm.w->ne[1] * sizeof(uint16_t));
                release_mmap_pages(pm.w);
                continue;
            }
            nemo_bf16win_packed p;
            if (!nemo_bf16win_encode(src, pm.info.rows, pm.info.cols, p, pm.e.paired, pm.e.c42, pm.e.row_base_off >= 0) || !nemo_bf16win_verify(p, src)) {
                throw std::runtime_error("nemo_bf16win: exact reconstruction failed for " + std::string(pm.w->name));
            }
            if (p.base != pm.info.base || p.escapes.size() != pm.info.escapes) {
                throw std::runtime_error("nemo_bf16win: probe mismatch for " + std::string(pm.w->name));
            }

            ggml_backend_tensor_set(pm.e.raw, p.raw.data(), 0, p.raw.size());
            ggml_backend_tensor_set(pm.e.codes, p.codes.data(), 0, p.codes.size());
            if (pm.e.row_off) {
                const int64_t bpr = p.padded / 256;
                std::vector<uint32_t> ro((size_t) p.rows);
                for (int64_t r = 0; r < p.rows; ++r) {
                    ro[(size_t) r] = p.offsets[(size_t) (r * bpr)];
                }
                ggml_backend_tensor_set(pm.e.offsets, ro.data(), 0, ro.size() * sizeof(uint32_t));
            } else {
                ggml_backend_tensor_set(pm.e.offsets, p.offsets.data(), 0, p.offsets.size() * sizeof(uint32_t));
            }
            if (!p.escapes.empty()) {
                ggml_backend_tensor_set(pm.e.escapes, p.escapes.data(), 0, p.escapes.size());
            }
            release_mmap_pages(pm.w);
        }
        planned.clear();
        planned.shrink_to_fit();
    }
};

llama_nemo_bf16win::llama_nemo_bf16win(const llama_model & model,
                                       const std::vector<ggml_backend_t> & backends,
                                       const std::vector<ggml_backend_buffer_type_t> & bufts,
                                       bool pack_head, bool pack_dense, bool no_alloc) : pimpl(std::make_unique<impl>()) {
    if (no_alloc) {
        return; // memory-fit probe contexts carry dummy buffers; packing is a no-op there
    }
    const char * env = std::getenv("BEL_NEMO_INT8");
    const std::string mode = env ? env : "";
    const bool full = mode == "full";
    const bool late = mode == "late";
    if (!mode.empty() && !full && !late && mode != "dense" && mode != "head") {
        throw std::runtime_error("BEL_NEMO_INT8: expected full, late, dense or head");
    }
    struct target { ggml_tensor * w; ggml_backend_dev_t dev; bool i8; };
    std::vector<target> targets;
    if (pack_head && impl::kernel_eligible(model.output)) {
        targets.push_back({ model.output, model.dev_output(), !mode.empty() });
    }
    const size_t first = late ? model.layers.size() / 2 : 0;
    if (pack_dense || late) {
        for (size_t il = pack_dense ? 0 : first; il < model.layers.size(); ++il) {
            const auto & l = model.layers[il];
            for (ggml_tensor * w : { l.ffn_up_shexp, l.ffn_down_shexp, l.ffn_latent_down,
                                     l.ffn_latent_up, l.ffn_up, l.ffn_down }) {
                if (impl::kernel_eligible(w)) {
                    targets.push_back({ w, model.dev_layer((int) il), full || (late && il >= first) || mode == "dense" });
                }
            }
        }
    }
    const bool projections = enabled("BEL_NEMO_BF16_PROJECTIONS");
    if (projections && !enabled("BEL_NEMO_BF16_EXACT")) {
        throw std::runtime_error("BEL_NEMO_BF16_PROJECTIONS needs BEL_NEMO_BF16_EXACT");
    }
    if (projections || full || late) {
        for (size_t il = projections ? 0 : first; il < model.layers.size(); ++il) {
            const auto & l = model.layers[il];
            for (ggml_tensor * w : { l.wq, l.wk, l.wv, l.wo, l.wg }) {
                if (impl::kernel_eligible(w)) {
                    if (!ggml_backend_buffer_is_host(w->buffer)) {
                        throw std::runtime_error("Map projection to CPU before packing: " + std::string(w->name));
                    }
                    targets.push_back({ w, model.dev_layer((int) il), full || (late && il >= first) });
                }
            }
        }
    }
    if (enabled("BEL_NEMO_ROUTER_BF16") && enabled("BEL_NEMO_BF16_EXACT")) {
        for (size_t il = 0; il < model.layers.size(); ++il) {
            ggml_tensor * w = model.layers[il].ffn_gate_inp;
            if (w && w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && w->buffer && w->data &&
                w->ne[0] % 512 == 0 && w->ne[1] > 0) {
                targets.push_back({ w, model.dev_layer((int) il), false });
            }
        }
    }
    if (targets.empty()) {
        return;
    }

    // one tensor context + buffer per target device
    std::unordered_map<ggml_backend_dev_t, size_t> count;
    for (const auto & t : targets) {
        count[t.dev]++;
    }
    for (const auto & [dev, n] : count) {
        ggml_backend_buffer_type_t buft = nullptr;
        for (size_t i = 0; i < backends.size(); ++i) {
            if (ggml_backend_get_device(backends[i]) == dev) {
                buft = bufts[i];
                break;
            }
        }
        if (!buft) {
            throw std::runtime_error("nemo_bf16win: no backend for target device");
        }
        auto & ds = pimpl->by_device[dev];
        ds.buft = buft;
        ggml_init_params params = { n * 4 * ggml_tensor_overhead(), nullptr, true };
        ds.ctx.reset(ggml_init(params));
        if (!ds.ctx) {
            throw std::runtime_error("nemo_bf16win: failed to create tensor context");
        }
    }

    for (const auto & t : targets) {
        if ((t.i8 || enabled("BEL_NEMO_BF16_EXACT")) && std::strcmp(ggml_backend_dev_name(t.dev), "CUDA0") != 0) {
            throw std::runtime_error("N09 requires CUDA0");
        }
        if (t.i8) {
            pimpl->plan_i8(t.w, pimpl->by_device[t.dev]);
        } else if (t.w->type == GGML_TYPE_F32 && std::getenv("BEL_NEMO_ROUTER_BF16") && std::atoi(std::getenv("BEL_NEMO_ROUTER_BF16")) == 2) {
            pimpl->plan_router_bf16(t.w, pimpl->by_device[t.dev]);
        } else {
            pimpl->plan_one(t.w, pimpl->by_device[t.dev]);
        }
    }
    for (auto & [dev, ds] : pimpl->by_device) {
        (void) dev;
        ds.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ds.ctx.get(), ds.buft));
        if (!ds.buf) {
            throw std::runtime_error("nemo_bf16win: buffer allocation failed");
        }
    }
    pimpl->upload_streaming();
    if (!mode.empty()) {
        for (const auto & item : pimpl->by_device) {
            LLAMA_LOG_INFO("N09 allocated=%zu payload=%zu source=%zu matrices=%zu\n", ggml_backend_buffer_get_size(item.second.buf.get()),
                           pimpl->packed, pimpl->packed + pimpl->saved, targets.size());
        }
    }
    LLAMA_LOG_INFO("%s: packed %zu matrices, %.1f MiB packed (saved %.1f MiB vs BF16)\n",
                   __func__, targets.size(), pimpl->packed / 1048576.0, pimpl->saved / 1048576.0);
}

llama_nemo_bf16win::~llama_nemo_bf16win() = default;

const llama_nemo_bf16win_entry * llama_nemo_bf16win::get(const ggml_tensor * w) const {
    const auto it = pimpl->entries.find(w);
    return it == pimpl->entries.end() ? nullptr : &it->second;
}

size_t llama_nemo_bf16win::packed_bytes() const { return pimpl->packed; }
size_t llama_nemo_bf16win::saved_bytes()  const { return pimpl->saved; }
