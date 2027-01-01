#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#ifdef GGML_USE_CUDA
#include "qsa-host-store.h"
#endif
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <type_traits>

#ifndef _WIN32
#include <sys/mman.h>
#endif

namespace {

struct compact_mmap {
    uint8_t * p = nullptr;
    size_t size = 0;

    void allocate(size_t n) {
        reset();
        if (n == 0) {
            return;
        }
#ifndef _WIN32
        int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_NORESERVE
        flags |= MAP_NORESERVE;
#endif
        void * ptr = mmap(nullptr, n, PROT_READ | PROT_WRITE, flags, -1, 0);
        if (ptr == MAP_FAILED) {
            throw std::bad_alloc();
        }
        p = static_cast<uint8_t *>(ptr);
        size = n;
#else
        p = static_cast<uint8_t *>(std::calloc(1, n));
        if (!p) {
            throw std::bad_alloc();
        }
        size = n;
#endif
    }

    void reset() {
        if (p) {
#ifndef _WIN32
            munmap(p, size);
#else
            std::free(p);
#endif
        }
        p = nullptr;
        size = 0;
    }

    ~compact_mmap() { reset(); }
};

bool compact_idx_enabled(const llama_model & model, ggml_type type_k, const llama_memory_i::layer_filter_cb & filter_idx) {
    if (!filter_idx || model.arch != LLM_ARCH_QWEN4EXP) {
        return false;
    }
    if (model.hparams.indexer_kpool != 4 || model.hparams.indexer_head_size != 128 || type_k != GGML_TYPE_Q4_0) {
        return false;
    }
    const char * env = std::getenv("BEL_QSA_COMPACT_IDX");
    return !env || std::strcmp(env, "0") != 0;
}

} // namespace

struct llama_memory_hybrid_idx::compact_store {
    static constexpr uint32_t pad_pool_slots = 1024;

    struct layer_entry {
        int32_t il = -1;
        ggml_backend_buffer_type_t buft = nullptr;
        ggml_tensor * pooled = nullptr;
        ggml_tensor * raw    = nullptr;
        compact_mmap  raw_host;
    };

    const uint32_t kpool;
    const int64_t  idx_dim;
    const size_t   row_bytes;
    const uint32_t kv_size;
    const uint32_t n_stream;
    const uint32_t n_cells;
    const uint32_t n_pool_max;
    const uint32_t dummy_pool_slot;
    const uint32_t n_pool_cap;
    const bool     no_alloc;

    std::vector<layer_entry> layers;
    std::unordered_map<int32_t, size_t> il_to_layer;

    std::unique_ptr<llama_memory_bufs> pooled_bufs;
    std::unique_ptr<llama_memory_bufs> raw_bufs;

    uint32_t raw_data_cap = 0;
    uint32_t raw_cap      = 0;
    uint32_t raw_version  = 1;

    // persistent pooled slot ownership keyed by global representative cell
    std::vector<int32_t>  rep_to_slot;
    std::vector<uint32_t> live_reps;
    std::vector<uint32_t> rep_mark;
    uint32_t              rep_mark_gen = 0;
    std::vector<int32_t>  free_pool_slots;

    // bounded GPU raw ring + lazy host mirror
    std::vector<int32_t>  cell_to_raw;
    std::vector<int32_t>  raw_to_cell;
    std::vector<uint8_t>  raw_dirty;
    std::vector<uint32_t> raw_pin_gen;
    std::vector<uint32_t> in_cell_gen;
    uint32_t              in_cell_cur = 0;
    uint32_t              raw_pin_cur = 0;
    uint32_t              raw_cursor  = 0;
    uint32_t              n_dirty     = 0;

    std::vector<uint8_t> d2h_buf;
    std::vector<uint8_t> h2d_buf;

    compact_store(
            const llama_model & model,
            const llama_hparams & hparams_idx,
            bool no_alloc,
            uint32_t kv_size,
            uint32_t n_stream,
            bool offload,
            const layer_filter_cb & filter_idx) :
        kpool(model.hparams.indexer_kpool),
        idx_dim(model.hparams.indexer_head_size),
        row_bytes(ggml_row_size(GGML_TYPE_Q4_0, idx_dim)),
        kv_size(kv_size),
        n_stream(n_stream),
        n_cells(kv_size*n_stream),
        n_pool_max((kv_size/kpool)*n_stream),
        dummy_pool_slot(n_pool_max + pad_pool_slots),
        n_pool_cap(dummy_pool_slot + 1),
        no_alloc(no_alloc),
        pooled_bufs(std::make_unique<llama_memory_bufs>(no_alloc)) {
        const uint32_t n_layer = hparams_idx.n_layer_all;
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (!hparams_idx.has_kv(il) || (filter_idx && !filter_idx(il))) {
                continue;
            }
            ggml_backend_buffer_type_t buft = offload
                ? ggml_backend_dev_buffer_type(model.dev_layer(il))
                : ggml_backend_cpu_buffer_type();
            il_to_layer[(int32_t) il] = layers.size();
            layers.push_back({ (int32_t) il, buft, nullptr, nullptr, {} });
        }

        alloc_pooled();
        alloc_raw(std::min<uint32_t>(n_cells, 4096));

        if (!no_alloc) {
            for (auto & l : layers) {
                l.raw_host.allocate((size_t) n_cells*row_bytes);
            }
        }

        rep_to_slot.assign(n_cells, -1);
        rep_mark.assign(n_cells, 0);
        free_pool_slots.resize(n_pool_max);
        for (uint32_t i = 0; i < n_pool_max; ++i) {
            free_pool_slots[i] = (int32_t) (n_pool_max - 1 - i);
        }
        in_cell_gen.assign(n_cells, 0);

        double pooled_mib = 0.0;
        for (const auto & item : pooled_bufs->memory_breakdown()) {
            pooled_mib += item.second / 1048576.0;
        }
        double raw_mib = 0.0;
        for (const auto & item : raw_bufs->memory_breakdown()) {
            raw_mib += item.second / 1048576.0;
        }
        const double host_mib = (double) layers.size() * n_cells * row_bytes / 1048576.0;
        LLAMA_LOG_INFO("%s: compact pooled indexer: GPU = %.2f MiB (pooled %.2f + raw ring %.2f), host raw = %.2f MiB (lazy)\n",
                __func__, pooled_mib + raw_mib, pooled_mib, raw_mib, host_mib);
    }

    void alloc_pooled() {
        std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
        auto ctx_for = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
            auto it = ctx_map.find(buft);
            if (it == ctx_map.end()) {
                ggml_init_params params = {
                    /*.mem_size   =*/ (size_t) layers.size()*2*ggml_tensor_overhead(),
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ggml_context * ctx = ggml_init(params);
                if (!ctx) throw std::runtime_error("failed to create compact pooled indexer ctx");
                ctx_map.emplace(buft, ctx);
                return ctx;
            }
            return it->second.get();
        };
        for (auto & l : layers) {
            l.pooled = ggml_new_tensor_2d(ctx_for(l.buft), GGML_TYPE_Q4_0, idx_dim, n_pool_cap);
            ggml_format_name(l.pooled, "compact_idx_pooled_l%d", l.il);
        }
        for (auto & [buft, ctx] : ctx_map) {
            ggml_backend_buffer_t buf = pooled_bufs->emplace(std::move(ctx), buft, "QSA pooled idx");
            if (!no_alloc) {
                ggml_backend_buffer_clear(buf, 0);
            }
        }
    }

    void alloc_raw(uint32_t new_data_cap) {
        raw_data_cap = std::max<uint32_t>(new_data_cap, 1);
        raw_cap      = raw_data_cap + 1; // last slot stays zeroed for padded gathers
        raw_bufs     = std::make_unique<llama_memory_bufs>(no_alloc);

        std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
        auto ctx_for = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
            auto it = ctx_map.find(buft);
            if (it == ctx_map.end()) {
                ggml_init_params params = {
                    /*.mem_size   =*/ (size_t) layers.size()*2*ggml_tensor_overhead(),
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ggml_context * ctx = ggml_init(params);
                if (!ctx) throw std::runtime_error("failed to create compact raw indexer ctx");
                ctx_map.emplace(buft, ctx);
                return ctx;
            }
            return it->second.get();
        };
        for (auto & l : layers) {
            l.raw = ggml_new_tensor_2d(ctx_for(l.buft), GGML_TYPE_Q4_0, idx_dim, raw_cap);
            ggml_format_name(l.raw, "compact_idx_raw_l%d", l.il);
        }
        for (auto & [buft, ctx] : ctx_map) {
            ggml_backend_buffer_t buf = raw_bufs->emplace(std::move(ctx), buft, "QSA raw idx ring");
            if (!no_alloc) {
                ggml_backend_buffer_clear(buf, 0);
            }
        }

        cell_to_raw.assign(n_cells, -1);
        raw_to_cell.assign(raw_data_cap, -1);
        raw_dirty.assign(raw_data_cap, 0);
        raw_pin_gen.assign(raw_data_cap, 0);
        raw_pin_cur = 0;
        raw_cursor  = 0;
        n_dirty     = 0;
        ++raw_version;
    }

    void flush_dirty_raw() {
        if (n_dirty == 0 || no_alloc) {
            n_dirty = 0;
            return;
        }
        uint32_t min_d = raw_data_cap;
        uint32_t max_d = 0;
        for (uint32_t r = 0; r < raw_data_cap; ++r) {
            if (raw_dirty[r]) {
                if (r < min_d) min_d = r;
                if (r > max_d) max_d = r;
            }
        }
        if (min_d > max_d) {
            n_dirty = 0;
            return;
        }
        const uint32_t count = max_d - min_d + 1;
        d2h_buf.resize((size_t) count*row_bytes);
        for (auto & l : layers) {
            ggml_backend_tensor_get(l.raw, d2h_buf.data(), (size_t) min_d*row_bytes, (size_t) count*row_bytes);
            for (uint32_t r = min_d; r <= max_d; ++r) {
                if (!raw_dirty[r]) continue;
                const int32_t c = raw_to_cell[r];
                if (c >= 0) {
                    std::memcpy(l.raw_host.p + (size_t) c*row_bytes,
                            d2h_buf.data() + (size_t) (r - min_d)*row_bytes, row_bytes);
                }
            }
        }
        std::fill(raw_dirty.begin() + min_d, raw_dirty.begin() + max_d + 1, 0);
        n_dirty = 0;
    }

    void grow_raw(uint32_t need) {
        flush_dirty_raw();
        const uint32_t grown = std::min(n_cells, std::max(need, raw_data_cap*2));
        alloc_raw(grown);
    }

    uint32_t alloc_raw_slot() {
        for (uint32_t step = 0; step < raw_data_cap; ++step) {
            const uint32_t r = (raw_cursor + step) % raw_data_cap;
            if (raw_pin_gen[r] == raw_pin_cur) {
                continue;
            }
            if (raw_dirty[r]) {
                flush_dirty_raw();
            }
            if (raw_to_cell[r] >= 0) {
                cell_to_raw[raw_to_cell[r]] = -1;
                raw_to_cell[r] = -1;
            }
            raw_cursor = (r + 1) % raw_data_cap;
            return r;
        }
        GGML_ABORT("compact raw indexer ring exhausted");
    }

    void clear(bool data) {
        std::fill(rep_to_slot.begin(), rep_to_slot.end(), -1);
        live_reps.clear();
        free_pool_slots.resize(n_pool_max);
        for (uint32_t i = 0; i < n_pool_max; ++i) {
            free_pool_slots[i] = (int32_t) (n_pool_max - 1 - i);
        }
        std::fill(cell_to_raw.begin(), cell_to_raw.end(), -1);
        std::fill(raw_to_cell.begin(), raw_to_cell.end(), -1);
        std::fill(raw_dirty.begin(), raw_dirty.end(), 0);
        raw_cursor = 0;
        n_dirty = 0;
        if (data && !no_alloc) {
            for (const auto & [ctx, buf] : *pooled_bufs) {
                GGML_UNUSED(ctx);
                ggml_backend_buffer_clear(buf.get(), 0);
            }
            for (const auto & [ctx, buf] : *raw_bufs) {
                GGML_UNUSED(ctx);
                ggml_backend_buffer_clear(buf.get(), 0);
            }
        }
    }

    void sync_pools(const kpool_layout & lay);
};

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx,
                     bool   host_attn,
                   size_t   host_budget,
                     bool   host_uva,
                 uint32_t   host_write_rows,
                 uint32_t   host_kv_format,
                 int32_t    kv_hot_mib,
                 int32_t    kv_gpu_resident,
                     bool   dummy_attn,
                     bool   dummy_idx) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr, host_attn, host_budget, host_uva, host_write_rows, host_kv_format, kv_hot_mib, kv_gpu_resident, dummy_attn),
    host_attn(host_attn),
    dummy_attn(dummy_attn),
    dummy_idx(dummy_idx),
    compact_idx(compact_idx_enabled(model, type_k, filter_idx)),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows and the pooled key side by side
        // (glm5-next: key | gate | pooled, qwen4exp: key | pooled)
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells%s\n", __func__, kv_size,
            dummy_idx ? " (dummy Infinity placeholder)" : (compact_idx ? " (compact pooled)" : ""));

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, type_k, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_", false, false, compact_idx || dummy_idx);
    }()),
    compact(compact_idx ? std::make_unique<compact_store>(
        model, hparams_idx, no_alloc, kv_size, mem_idx->get_n_stream(), offload, filter_idx) : nullptr) {}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;
                const uint32_t keep_tail = (n_rs_seq > 0 && n_ubatch > n_rs_seq + 1) ? n_rs_seq + 1 : 0;

                ubatch = balloc.split_equal(n_ubatch, !unified, keep_tail);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
    }
    if (compact) {
        compact->clear(data);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can
    // refuse, so try it before any host-store mutation
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }
    prepare_host_seq_rm(seq_id, p0, p1);

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

bool llama_memory_hybrid_idx::seq_rm_attn_only(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    prepare_host_seq_rm(seq_id, p0, p1);

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    if (host_attn && (p0 > 0 || p1 >= 0)) {
        throw std::logic_error("QSA host-backed partial sequence copy is not implemented");
    }
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (host_attn) throw std::logic_error("QSA host-backed KV context shift is not implemented");
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (host_attn) throw std::logic_error("QSA host-backed KV context shift is not implemented");
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (compact) {
        for (const auto & buft_size : compact->pooled_bufs->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
        for (const auto & buft_size : compact->raw_bufs->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    } else if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    const bool partial_non_swa = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && get_mem_attn()->get_swa_type() == LLAMA_SWA_TYPE_NONE;
    if (host_attn && !partial_non_swa) throw std::logic_error("QSA host-backed KV state save is not implemented");
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    const bool partial_non_swa = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && get_mem_attn()->get_swa_type() == LLAMA_SWA_TYPE_NONE;
    if (host_attn && !partial_non_swa) throw std::logic_error("QSA host-backed KV state restore is not implemented");
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            // a restore that rewrites cells does it behind the pool layout's back
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_write_attn_meta(llama_io_write_i & io, llama_seq_id seq_id) const {
    get_mem_attn()->state_write_meta_only(io, seq_id);
}

void llama_memory_hybrid_idx::state_write_attn_full(llama_io_write_i & io, llama_seq_id seq_id) const {
    if (host_attn) {
        throw std::logic_error("QSA host-backed KV state save is not implemented");
    }
    get_mem_attn()->state_write(io, seq_id, 0);
}

void llama_memory_hybrid_idx::state_write_recr(llama_io_write_i & io, llama_seq_id seq_id) const {
    get_mem_recr()->state_write(io, seq_id, 0);
}

void llama_memory_hybrid_idx::state_write_idx(llama_io_write_i & io, llama_seq_id seq_id) const {
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, 0);
    }
}

void llama_memory_hybrid_idx::state_read_components(
        llama_io_read_i * attn_io, bool attn_meta_only,
        llama_io_read_i * recr_io, llama_io_read_i * idx_io,
        llama_seq_id seq_id) {
    if (host_attn) {
        throw std::logic_error("QSA host-backed KV state restore is not implemented");
    }
    llama_kv_cache::slot_info_vec_t sinfos_attn;
    try {
        if (attn_io) {
            if (attn_meta_only) {
                get_mem_attn()->state_read_meta_only(*attn_io, seq_id, mem_idx ? &sinfos_attn : nullptr);
            } else {
                get_mem_attn()->state_read_sinfo(*attn_io, seq_id, 0, mem_idx ? &sinfos_attn : nullptr, nullptr);
            }
        }
        if (recr_io) {
            get_mem_recr()->state_read(*recr_io, seq_id, 0);
        }
        if (idx_io && mem_idx) {
            if (mem_idx->is_dummy_storage()) {
                mem_idx->state_read_meta_only(*idx_io, seq_id, nullptr);
            } else {
                mem_idx->state_read_sinfo(*idx_io, seq_id, 0, nullptr, attn_io ? &sinfos_attn : nullptr);
            }
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }
    } catch (...) {
        state_drop(seq_id);
        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

uint32_t llama_memory_hybrid_idx::get_raw_version() const {
    return compact ? compact->raw_version : 0;
}

ggml_tensor * llama_memory_hybrid_idx::compact_get_raw(int32_t il) const {
    GGML_ASSERT(compact != nullptr);
    return compact->layers[compact->il_to_layer.at(il)].raw;
}

ggml_tensor * llama_memory_hybrid_idx::compact_get_pooled(int32_t il) const {
    GGML_ASSERT(compact != nullptr);
    return compact->layers[compact->il_to_layer.at(il)].pooled;
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;
};

void llama_memory_hybrid_idx::compact_store::sync_pools(const kpool_layout & lay) {
    if (++rep_mark_gen == 0) {
        std::fill(rep_mark.begin(), rep_mark.end(), 0);
        rep_mark_gen = 1;
    }
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        const uint32_t base = sq.strm*kv_size;
        for (uint32_t j : sq.pools) {
            const uint32_t rep = base + sq.cells[j + kpool - 1].second;
            rep_mark[rep] = rep_mark_gen;
        }
    }
    size_t keep = 0;
    for (size_t i = 0; i < live_reps.size(); ++i) {
        const uint32_t rep = live_reps[i];
        if (rep_mark[rep] == rep_mark_gen) {
            live_reps[keep++] = rep;
        } else {
            const int32_t slot = rep_to_slot[rep];
            if (slot >= 0) {
                free_pool_slots.push_back(slot);
                rep_to_slot[rep] = -1;
            }
        }
    }
    live_reps.resize(keep);

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        const uint32_t base = sq.strm*kv_size;
        for (uint32_t j : sq.pools) {
            const uint32_t rep = base + sq.cells[j + kpool - 1].second;
            if (rep_to_slot[rep] < 0) {
                GGML_ASSERT(!free_pool_slots.empty());
                const int32_t slot = free_pool_slots.back();
                free_pool_slots.pop_back();
                rep_to_slot[rep] = slot;
                live_reps.push_back(rep);
            }
        }
    }
}

void llama_memory_hybrid_idx::continuum_write_host(llama_io_write_i & io, size_t count) {
#ifdef GGML_USE_CUDA
    auto * store = get_host_store();
    if (!compact || !store || store->direct() || !count || count > compact->kv_size || compact->n_stream != 1) {
        throw std::runtime_error("expected a single RAM-backed QSA sequence with a compact index");
    }
    for (const auto * kv : {get_mem_attn(), get_mem_idx()}) {
        const auto & cells = kv->get_cells(0).seq_pos_get(0);
        if (cells.size() != count) {
            throw std::runtime_error("QSA checkpoint length mismatch");
        }
        uint32_t i = 0;
        for (const auto & cell : cells) {
            if (cell.first != int32_t(i) || cell.second != i) {
                throw std::runtime_error("QSA checkpoint requires contiguous text positions");
            }
            ++i;
        }
    }
    const uint32_t format = store->kv_format();
    io.write(&format, sizeof(format));
    get_mem_attn()->state_write_meta_only(io, 0);
    get_mem_idx()->state_write_meta_only(io, 0);
    get_mem_recr()->state_write(io, 0, 0);
    store->flush_resident();
    compact->flush_dirty_raw();
    const size_t np = count / compact->kpool;
    const size_t stride = compact->row_bytes;
    std::vector<uint8_t> packed(np * stride);
    std::vector<uint8_t> pooled(compact->n_pool_max * stride);
    for (auto & layer : compact->layers) {
        io.write(store->history_prefix(get_host_store_layer(layer.il), count), count * 576);
        io.write(layer.raw_host.p, count * stride);
        // The next process may assign different physical pool slots.
        ggml_backend_tensor_get(layer.pooled, pooled.data(), 0, pooled.size());
        for (size_t i = 0; i < np; ++i) {
            const int32_t slot = compact->rep_to_slot[(i + 1) * compact->kpool - 1];
            if (slot < 0 || uint32_t(slot) >= compact->n_pool_max) {
                throw std::runtime_error("missing QSA checkpoint pool");
            }
            std::memcpy(packed.data() + i * stride, pooled.data() + slot * stride, stride);
        }
        if (np) io.write(packed.data(), packed.size());
    }
#else
    GGML_UNUSED(io); GGML_UNUSED(count);
    throw std::runtime_error("QSA checkpoints require CUDA");
#endif
}

void llama_memory_hybrid_idx::continuum_read_host(llama_io_read_i & io, size_t count) {
#ifdef GGML_USE_CUDA
    auto * store = get_host_store();
    if (!compact || !store || store->direct() || !count || count > compact->kv_size || compact->n_stream != 1) {
        throw std::runtime_error("expected a single RAM-backed QSA sequence with a compact index");
    }
    uint32_t format = 0;
    io.read(&format, sizeof(format));
    if (format != store->kv_format()) {
        throw std::runtime_error("QSA checkpoint KV format mismatch");
    }
    store->flush_resident();
    clear(false);
    // Restore the token IDs used by PLE as well as M-RoPE positions.
    get_mem_attn()->state_read_meta_only(io, 0);
    get_mem_idx()->state_read_meta_only(io, 0);
    if (get_mem_attn()->get_used_max_p1() != count || get_mem_idx()->get_used_max_p1() != count) {
        throw std::runtime_error("QSA checkpoint cell count mismatch");
    }
    get_mem_recr()->state_read(io, 0, 0);
    compact->sync_pools(kpool_layout_update());
    const size_t np = count / compact->kpool;
    for (size_t i = 0; i < np; ++i) {
        if (compact->rep_to_slot[(i + 1) * compact->kpool - 1] != int32_t(i)) {
            throw std::runtime_error("unexpected QSA pool layout");
        }
    }
    std::vector<uint32_t> cells(256);
    std::vector<uint8_t> rows(cells.size() * 576);
    for (auto & layer : compact->layers) {
        const uint32_t il = get_host_store_layer(layer.il);
        for (size_t off = 0; off < count; off += cells.size()) {
            const size_t n = std::min(cells.size(), count - off);
            for (size_t i = 0; i < n; ++i) cells[i] = off + i;
            io.read(rows.data(), n * 576);
            store->write_rows(il, cells.data(), rows.data(), n);
        }
        io.read(layer.raw_host.p, count * compact->row_bytes);
        if (np) io.read_tensor(layer.pooled, 0, np * compact->row_bytes);
    }
    store->flush();
    mem_idx_stale_clear();
#else
    GGML_UNUSED(io); GGML_UNUSED(count);
    throw std::runtime_error("QSA checkpoints require CUDA");
#endif
}

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
};

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            for (; it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp.size();
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            sq.j_next  = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    return lay;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        const auto * idx = mem->get_mem_idx();
        const uint64_t n_pool_max = uint64_t(idx->get_size() / mem->get_kpool()) * idx->get_n_seq_max();
        GGML_ASSERT(n_pool_max <= UINT32_MAX - 64);
        st.n_pool_real = std::max(st.n_pool_real, uint32_t(n_pool_max));
        st.n_pool_ub   = st.n_pool_real;
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() = default;

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        mem->kpool_layout_update();
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        kpool_build_state(get_ubatch());
        i_kpool  = i_cur;

        if (mem->compact != nullptr) {
            auto & cmp = *mem->compact;
            cmp.sync_pools(mem->kpool_layout_get());
            const uint32_t need = get_ubatch().n_tokens + mem->get_kpool()*kpool_cur().n_new + 64;
            if (need > cmp.raw_data_cap && need <= cmp.n_cells) {
                cmp.grow_raw(need);
            }
        }
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

qsa_host::store * llama_memory_hybrid_idx_context::get_host_store() const {
    return mem ? mem->get_host_store() : nullptr;
}

uint32_t llama_memory_hybrid_idx_context::get_host_store_layer(int32_t il) const {
    if (!mem) throw std::logic_error("QSA host store is unavailable");
    return mem->get_host_store_layer(il);
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd) : ctx(ctx) {
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(
        ggml_context * ctx, ggml_tensor * raw, ggml_tensor * pooled) :
    ctx(ctx), key_gate(raw), pooled(pooled) {}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::store_raw_k(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, key_gate, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    if (mem->is_compact_idx()) {
        return kpool_access(ctx, mem->compact_get_raw(il), mem->compact_get_pooled(il));
    }
    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd);
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);
    st.rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
        if (st.rep_gen[rep] != st.generation) {
            st.rep_gen[rep] = st.generation;
            st.is_new[pool_start[s] + k] = st.generation;
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    st.n_pool_ub = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool_ub += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const uint32_t n_pool_max = kv_size / kpool * idx->get_n_seq_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_ub);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos, ggml_tensor * pool_visible,
        const ggml_tensor * k_idxs, ggml_tensor * raw_k_idxs) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT((pool_mask == nullptr) != (pool_visible == nullptr));
    GGML_ASSERT(ggml_backend_buffer_is_host((pool_mask ? pool_mask : pool_visible)->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_ub));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    if (pool_mask) {
        GGML_ASSERT(pool_mask->ne[0] == (int64_t) n_pool && pool_mask->ne[1] == (int64_t) n_tokens);
    } else {
        GGML_ASSERT(pool_visible->type == GGML_TYPE_I32 && pool_visible->ne[0] == 2 && pool_visible->ne[1] == n_tokens);
        GGML_ASSERT(sel_mask == nullptr);
    }
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // Sequences present in this ubatch, only their pools are scored.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    pool_end.reserve(n_pool);

    int32_t * pcell = (int32_t *) pool_cells->data;
    int32_t * pidx  = (int32_t *) pool_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // the reps of all pools, the padded new entries must not write them
    auto * cmp = mem->compact.get();
    const int64_t n_cells = (int64_t) kv_size*n_stream_kv;
    std::vector<uint8_t> is_rep(cmp == nullptr && n_new_g > n_new ? n_cells : 0, 0);

    std::vector<uint32_t> pending_dirty;
    std::vector<std::pair<int32_t, int32_t>> raw_reloads; // {global_cell, raw_slot}
    if (cmp != nullptr) {
        GGML_ASSERT(k_idxs != nullptr && raw_k_idxs != nullptr);
        GGML_ASSERT(ggml_backend_buffer_is_host(k_idxs->buffer) && ggml_backend_buffer_is_host(raw_k_idxs->buffer));
        GGML_ASSERT(k_idxs->ne[0] == (int64_t) n_tokens && raw_k_idxs->ne[0] == (int64_t) n_tokens);
        cmp->sync_pools(lay);

        if (++cmp->raw_pin_cur == 0) {
            std::fill(cmp->raw_pin_gen.begin(), cmp->raw_pin_gen.end(), 0);
            cmp->raw_pin_cur = 1;
        }
        if (++cmp->in_cell_cur == 0) {
            std::fill(cmp->in_cell_gen.begin(), cmp->in_cell_gen.end(), 0);
            cmp->in_cell_cur = 1;
        }

        const int64_t * in_cells = (const int64_t *) k_idxs->data;
        for (uint32_t t = 0; t < n_tokens; ++t) {
            GGML_ASSERT(in_cells[t] >= 0 && in_cells[t] < n_cells);
            cmp->in_cell_gen[(uint32_t) in_cells[t]] = cmp->in_cell_cur;
        }
        // Pin existing raw ring entries needed by new pools before allocating incoming slots.
        uint32_t ip_scan = 0;
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            const auto & sq = lay.seqs[s];
            for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_scan) {
                if (st.is_new[ip_scan] != st.generation) continue;
                const uint32_t j = sq.pools[pi];
                for (uint32_t k = 0; k < kpool; ++k) {
                    const uint32_t m = (uint32_t) gcell(sq, sq.cells[j + k].second);
                    if (cmp->in_cell_gen[m] != cmp->in_cell_cur) {
                        const int32_t r = cmp->cell_to_raw[m];
                        if (r >= 0) cmp->raw_pin_gen[r] = cmp->raw_pin_cur;
                    }
                }
            }
        }
        int64_t * raw_out = (int64_t *) raw_k_idxs->data;
        pending_dirty.reserve(n_tokens);
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const uint32_t c = (uint32_t) in_cells[t];
            const int32_t old_r = cmp->cell_to_raw[c];
            if (old_r >= 0) {
                if (cmp->raw_dirty[old_r]) {
                    cmp->raw_dirty[old_r] = 0;
                    --cmp->n_dirty;
                }
                cmp->raw_to_cell[old_r] = -1;
                cmp->cell_to_raw[c] = -1;
            }
            const uint32_t r_t = cmp->alloc_raw_slot();
            cmp->cell_to_raw[c] = (int32_t) r_t;
            cmp->raw_to_cell[r_t] = (int32_t) c;
            cmp->raw_pin_gen[r_t] = cmp->raw_pin_cur;
            pending_dirty.push_back(r_t);
            raw_out[t] = (int64_t) r_t;
        }
    }

    uint32_t i_new  = 0;
    uint32_t ip_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_all) {
            const uint32_t j = sq.pools[pi];

            // The pooled key lives in the last member's row.
            const uint32_t rep = sq.cells[j + kpool - 1].second;
            const int64_t grep = gcell(sq, rep);
            if (!is_rep.empty()) {
                is_rep[grep] = 1;
            }

            if (st.is_new[ip_all] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                if (cmp != nullptr) {
                    for (uint32_t k = 0; k < kpool; ++k) {
                        const uint32_t m = (uint32_t) gcell(sq, sq.cells[j + k].second);
                        int32_t r_m = cmp->cell_to_raw[m];
                        if (r_m < 0) {
                            r_m = (int32_t) cmp->alloc_raw_slot();
                            cmp->cell_to_raw[m] = r_m;
                            cmp->raw_to_cell[r_m] = (int32_t) m;
                            cmp->raw_pin_gen[r_m] = cmp->raw_pin_cur;
                            raw_reloads.emplace_back((int32_t) m, r_m);
                        }
                        nidx[(size_t) i_new*kpool + k] = r_m;
                    }
                    nrep[i_new] = cmp->rep_to_slot[grep];
                    GGML_ASSERT(nrep[i_new] >= 0);
                } else {
                    for (uint32_t k = 0; k < kpool; ++k) {
                        nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
                    }
                    nrep[i_new] = grep;
                }
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member
                    const uint32_t c = sq.cells[j].second;
                    const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
                    npos[0*n_new_g + i_new] = sq.cells[j].first;
                    npos[1*n_new_g + i_new] = e.y;
                    npos[2*n_new_g + i_new] = e.x;
                    npos[3*n_new_g + i_new] = sq.cells[j].first;
                }
                ++i_new;
            }

            if (!seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(ip + 1 < n_pool);

            if (cmp != nullptr) {
                pcell[ip] = cmp->rep_to_slot[grep];
                GGML_ASSERT(pcell[ip] >= 0);
            } else {
                pcell[ip] = (int32_t) grep;
            }
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = (int32_t) sq.cells[j + k].second;
            }

            pool_end.push_back(sq.cells[j + kpool - 1].first);
        }
    }
    GGML_ASSERT(i_new == n_new);
    GGML_ASSERT(ip_all == st.n_pool_real && pool_end.size() == st.n_pool_ub);

    if (cmp != nullptr && !raw_reloads.empty() && !cmp->no_alloc) {
        std::sort(raw_reloads.begin(), raw_reloads.end(),
            [](const auto & a, const auto & b) { return a.second < b.second; });
        cmp->h2d_buf.resize(raw_reloads.size()*cmp->row_bytes);
        for (auto & l : cmp->layers) {
            for (size_t i = 0; i < raw_reloads.size(); ++i) {
                std::memcpy(cmp->h2d_buf.data() + i*cmp->row_bytes,
                        l.raw_host.p + (size_t) raw_reloads[i].first*cmp->row_bytes, cmp->row_bytes);
            }
            for (size_t i = 0; i < raw_reloads.size(); ) {
                size_t j = i + 1;
                while (j < raw_reloads.size() && raw_reloads[j].second == raw_reloads[j - 1].second + 1) ++j;
                ggml_backend_tensor_set(l.raw, cmp->h2d_buf.data() + i*cmp->row_bytes,
                        (size_t) raw_reloads[i].second*cmp->row_bytes, (j - i)*cmp->row_bytes);
                i = j;
            }
        }
    }
    if (cmp != nullptr) {
        for (uint32_t r : pending_dirty) {
            if (!cmp->raw_dirty[r]) {
                cmp->raw_dirty[r] = 1;
                ++cmp->n_dirty;
            }
        }
    }

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    if (n_new_g > n_new) {
        if (cmp != nullptr) {
            GGML_ASSERT(n_new_g - n_new <= cmp->pad_pool_slots);
            for (uint32_t i = n_new; i < n_new_g; ++i) {
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i*kpool + k] = (int32_t) cmp->raw_data_cap;
                }
                nrep[i] = (int64_t) (cmp->n_pool_max + (i - n_new));
            }
        } else {
            int64_t pad_cell = 0;
            for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
                while (pad_cell < n_cells && is_rep[pad_cell]) {
                    ++pad_cell;
                }
                GGML_ASSERT(pad_cell < n_cells);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
                }
                nrep[i] = pad_cell;
            }
        }
    }

    const uint32_t n_pool_real = (uint32_t) pool_end.size();
    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = cmp != nullptr ? (int32_t) cmp->dummy_pool_slot : (int32_t) dummy_cell; // pool_cells always addresses valid storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // A query sees a prefix of the pools listed for its sequence.
    auto visible = [&](uint32_t i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const uint32_t p0 = seq_pool_start[s];
        const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
        const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
            (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, ubatch->pos[i]) - (pool_end.begin() + p0));
        return std::make_pair(p0, p0 + nv);
    };
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const auto [begin, end] = visible(i);
            T * row = data + (size_t) i*n_pool;
            std::fill(row, row + begin, drop);
            std::fill(row + begin, row + end, keep);
            std::fill(row + end, row + n_pool, drop);

            if (gm != nullptr) {
                const uint32_t nvc = std::min(end - begin, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (!pool_mask) {
        auto * spans = (int32_t *) pool_visible->data;
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const auto [begin, end] = visible(i);
            spans[2*i + 0] = begin;
            spans[2*i + 1] = end;
        }
    } else if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}
