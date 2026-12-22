#include "llama-nemo-bf16win.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "nemochonk-bf16win.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

struct llama_nemo_bf16win::impl {
    struct device_store {
        ggml_backend_buffer_type_t buft = nullptr;
        ggml_context_ptr           ctx;
        ggml_backend_buffer_ptr    buf;
    };

    std::unordered_map<ggml_backend_dev_t, device_store> by_device;
    std::unordered_map<const ggml_tensor *, llama_nemo_bf16win_entry> entries;
    size_t packed = 0;
    size_t saved  = 0;

    static bool kernel_eligible(ggml_tensor * w) {
        if (w == nullptr || w->type != GGML_TYPE_BF16 || !ggml_is_contiguous(w) || !w->buffer || !w->data) {
            return false;
        }
        const int64_t cols   = w->ne[0];
        const int64_t rows   = w->ne[1];
        const int64_t padded = ((cols + 255) / 256) * 256;
        return cols > 0 && rows > 0 && cols <= INT32_MAX && rows * padded <= INT32_MAX &&
               rows * (padded / 256) <= INT32_MAX;
    }

    void pack_one(ggml_tensor * w, ggml_backend_dev_t dev, device_store & ds) {
        const int64_t cols = w->ne[0];
        const int64_t rows = w->ne[1];

        std::vector<uint16_t> host((size_t) (rows * cols));
        ggml_backend_tensor_get(w, host.data(), 0, host.size() * sizeof(uint16_t));

        nemo_bf16win_packed p;
        if (!nemo_bf16win_encode(host.data(), rows, cols, p) || !nemo_bf16win_verify(p, host.data())) {
            throw std::runtime_error("nemo_bf16win: exact reconstruction failed for " + std::string(w->name));
        }

        llama_nemo_bf16win_entry e;
        e.base   = p.base;
        e.padded = p.padded;
        e.raw     = ggml_new_tensor_1d(ds.ctx.get(), GGML_TYPE_I8, (int64_t) p.raw.size());
        e.codes   = ggml_new_tensor_1d(ds.ctx.get(), GGML_TYPE_I8, (int64_t) p.codes.size());
        e.offsets = ggml_new_tensor_1d(ds.ctx.get(), GGML_TYPE_I32, (int64_t) p.offsets.size());
        e.escapes = ggml_new_tensor_1d(ds.ctx.get(), GGML_TYPE_I8, (int64_t) std::max<size_t>(p.escapes.size(), 1));
        ggml_set_name(e.raw, (std::string(w->name) + ".bf16win_raw").c_str());
        ggml_set_name(e.codes, (std::string(w->name) + ".bf16win_codes").c_str());
        ggml_set_name(e.offsets, (std::string(w->name) + ".bf16win_offsets").c_str());
        ggml_set_name(e.escapes, (std::string(w->name) + ".bf16win_escapes").c_str());

        const uint64_t packed_bytes = p.bytes();
        const uint32_t base = p.base;
        pending.push_back({ w, std::move(p), e });
        entries[w] = e;
        packed += packed_bytes;
        saved  += (size_t) (rows * cols * 2) - (size_t) packed_bytes;
        LLAMA_LOG_INFO("%s: %s cols=%lld rows=%lld base=%u packed=%.1f MiB (raw %.1f MiB)\n",
                       __func__, w->name, (long long) cols, (long long) rows, base,
                       packed_bytes / 1048576.0, rows * cols * 2 / 1048576.0);
        (void) dev;
    }

    struct pending_upload {
        ggml_tensor * w;
        nemo_bf16win_packed p;
        llama_nemo_bf16win_entry e;
    };
    std::vector<pending_upload> pending;

    void finish_uploads() {
        for (auto & pu : pending) {
            ggml_backend_tensor_set(pu.e.raw, pu.p.raw.data(), 0, pu.p.raw.size());
            ggml_backend_tensor_set(pu.e.codes, pu.p.codes.data(), 0, pu.p.codes.size());
            ggml_backend_tensor_set(pu.e.offsets, pu.p.offsets.data(), 0, pu.p.offsets.size() * sizeof(uint32_t));
            if (!pu.p.escapes.empty()) {
                ggml_backend_tensor_set(pu.e.escapes, pu.p.escapes.data(), 0, pu.p.escapes.size());
            }
        }
        pending.clear();
    }
};

llama_nemo_bf16win::llama_nemo_bf16win(const llama_model & model,
                                       const std::vector<ggml_backend_t> & backends,
                                       const std::vector<ggml_backend_buffer_type_t> & bufts,
                                       bool pack_head, bool pack_dense, bool no_alloc) : pimpl(std::make_unique<impl>()) {
    if (no_alloc) {
        return; // memory-fit probe contexts carry dummy buffers; packing is a no-op there
    }
    struct target { ggml_tensor * w; ggml_backend_dev_t dev; };
    std::vector<target> targets;
    if (pack_head && impl::kernel_eligible(model.output)) {
        targets.push_back({ model.output, model.dev_output() });
    }
    if (pack_dense) {
        for (size_t il = 0; il < model.layers.size(); ++il) {
            const auto & l = model.layers[il];
            for (ggml_tensor * w : { l.ffn_up_shexp, l.ffn_down_shexp, l.ffn_latent_down,
                                     l.ffn_latent_up, l.ffn_up, l.ffn_down }) {
                if (impl::kernel_eligible(w)) {
                    targets.push_back({ w, model.dev_layer((int) il) });
                }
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
        pimpl->pack_one(t.w, t.dev, pimpl->by_device[t.dev]);
    }
    for (auto & [dev, ds] : pimpl->by_device) {
        (void) dev;
        ds.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ds.ctx.get(), ds.buft));
        if (!ds.buf) {
            throw std::runtime_error("nemo_bf16win: buffer allocation failed");
        }
    }
    pimpl->finish_uploads();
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
