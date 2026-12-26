#pragma once
#include "oasiskv_ggml.h"

namespace g06 {
using namespace oasiskv;

// Extend the assembled hot prefix with the current causal prefill chunk.
__global__ void add_chunk(half * out, const float * k, const float * v, int hot, int len, int n) {
    int i = blockIdx.x, lane = threadIdx.x;
    int dst = ((lane / 128) * len + hot + i) * 128 + lane % 128;
    out[dst] = __float2half(k[i * 256 + lane]);
    out[dst + 256 * len] = __float2half(v[i * 256 + lane]);
    half * mask = out + 512 * len;
    for (int j = lane; j < len; j += 256) {
        if (j >= hot) mask[i * len + j] = __float2half(j <= hot + i ? 0.f : -INFINITY);
        else if (i) mask[i * len + j] = mask[j];
    }
}

// SoloSpec draft queries see the whole provisional block. Target rows stay causal.
__global__ void solo_tail_mask(half * mask, int hot, int len, int count, int first) {
    const int q = first + threadIdx.y;
    const int k = threadIdx.x;
    if (q < count && k > q && k < count) mask[q * len + hot + k] = __float2half(0.f);
}

struct g06_basin_cache {
    static constexpr int layers = 13, max_verify = 16, pitch = max_verify * 4608;
    OasisGgmlMultiSlotPool pool;
    OasisGgmlConfig cfg;
    ggml_cuda_custom_dispatch ops[layers];
    int indices[layers];
    float * pending = nullptr; // one block per slot: a commit may still read it in the background
    int slots = 1, slot = 0; // slot: the conversation of the current batch
    int pos = 0, count = 0, visited = 0;
    bool prefill = false;
    int solo_depth = 0;
    bool async_decode = getenv("G06_ASYNC_BASIN") != nullptr;

    void check(OasisGgmlStatus rc) {
        if (rc != OasisGgmlStatus::OK) GGML_ABORT("BasinKV %d: %s", int(rc), pool.last_error().c_str());
    }

    float * saved(int l) const { return pending + (slot * layers + l) * pitch; }

    static OasisGgmlConfig config(int capacity, int bits) {
        GGML_ASSERT(bits == 4 || bits == 8);
        OasisGgmlConfig cfg;
        cfg.n_full_layers = layers;
        cfg.n_head_q = 32;
        cfg.n_head_kv = 2;
        cfg.head_dim = 128;
        cfg.rope_dim = 0;
        cfg.sparse_blocks = 496;
        cfg.max_seq_len = std::max(capacity, 8448);
        cfg.index_mode = OasisIndexMode::SPHERE_INT4;
        cfg.host_quant = bits == 4 ? OasisHostQuantMode::WHT_INT4 : OasisHostQuantMode::INT8;
        return cfg;
    }

    void init(llama_model * model, int capacity, int bits, ggml_cuda_custom_dispatch::callback callback, int n_slots = 1) {
        cfg = config(capacity, bits);
        slots = n_slots;
        const auto est = OasisGgmlPool::estimate_memory_footprint(cfg);
        printf("basin_est gpu_hot_mib=%.2f gpu_index_mib=%.2f gpu_meta_mib=%.2f gpu_total_mib=%.2f host_pinned_mib=%.2f max_blocks=%d\n",
               est.gpu_hot_kv_bytes / 1048576.0, est.gpu_index_bytes / 1048576.0,
               est.gpu_metadata_bytes / 1048576.0, est.gpu_total_bytes / 1048576.0,
               est.host_pinned_kv_bytes / 1048576.0, cfg.max_blocks());
        check(pool.init(cfg, slots));
        // Allocate every slot now: a failure later would end the running conversations.
        for (int i = 0; i < slots; ++i) check(pool.ensure_slot(i));
        CU(cudaMalloc(&pending, sizeof(float) * slots * layers * pitch));
        int found = 0;
        for (const auto & item : llama_internal_get_tensor_map(model)) {
            int il;
            char name[48] = {};
            if (sscanf(item.first.c_str(), "blk.%d.%47s", &il, name) != 2 || strcmp(name, "attn_k_norm.weight") || il % 4 != 3) continue;
            int l = il / 4;
            auto * t = item.second;
            GGML_ASSERT(l >= 0 && l < layers && !t->extra);
            indices[l] = l;
            ops[l] = {callback, &indices[l], false};
            t->extra = &ops[l];
            t->op_params[0] = 0x47303342;
            t->op_params[1] = cfg.hot_kv_len();
            ++found;
        }
        GGML_ASSERT(found == layers);
        printf("basin layers=%d host_bits=%d hot=%d capacity=%d index=sphere4\n", found, bits, cfg.hot_kv_len(), cfg.max_seq_len);
    }

    void reset(int id = 0) {
        if (pending) {
            check(pool.sync_background());
            check(pool.reset_slot(id));
        }
    }

    void truncate(int new_len, int id = 0) {
        if (!pending) return;
        check(pool.sync_background());
        check(pool.slot_pool(id)->truncate_all(new_len));
        for (int l = 0; l < layers; ++l) {
            GGML_ASSERT(pool.slot_pool(id)->layer_state(l).seq_len == new_len);
        }
    }

    void begin(int start, int n, bool pp, int depth = 0, int id = 0) {
        if (!pending) return;
        GGML_ASSERT(id >= 0 && id < slots);
        slot = id;
        GGML_ASSERT(pp || n <= max_verify);
        GGML_ASSERT(!depth || (!pp && n == 3 * depth + 2));
        solo_depth = depth;
        pos = start;
        count = n;
        visited = 0;
        prefill = pp;
    }

    void stage(int l, ggml_tensor * dst, cudaStream_t stream) {
        GGML_ASSERT(!(visited & (1 << l)) && dst->ne[1] == 512 + count);
        visited |= 1 << l;
        for (int i = 0; i < 3; ++i) {
            auto * t = dst->src[i];
            GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == count * (i == 0 ? 4096 : 256));
        }
        auto * q = static_cast<float *>(dst->src[0]->data);
        auto * k = static_cast<float *>(dst->src[1]->data);
        auto * v = static_cast<float *>(dst->src[2]->data);
        auto * out = static_cast<half *>(dst->data);
        const int len = dst->ne[0];
        check(pool.verify_prepare_batch_f32(l, &slot, &pos, 1, prefill ? 1 : count, len, true, k, v,
                out, out + 256 * len, out + 512 * len, nullptr, stream));
        if (prefill) {
            add_chunk<<<count, 256, 0, stream>>>(out, k, v, cfg.hot_kv_len(), len, count);
            check(pool.append_prefill_chunk_slot_f32(slot, l, k, v, pos, count, OasisGgmlLayout::GGML_NHD, stream));
            check(pool.submit_lookahead_slot_f32(slot, l, q + (count - 1) * 4096, stream));
        } else {
            if (solo_depth) {
                solo_tail_mask<<<1, dim3(max_verify, max_verify), 0, stream>>>(out + 512 * len, cfg.hot_kv_len(), len, count, solo_depth + 1);
                CU(cudaGetLastError());
            }
            float * save = saved(l);
            CU(cudaMemcpyAsync(save, q, count * 4096 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CU(cudaMemcpyAsync(save + 4096 * count, k, count * 256 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CU(cudaMemcpyAsync(save + 4352 * count, v, count * 256 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
    }

    // Never write a rejected query or KV into the cold tier, hot ring or lookahead index.
    void finish(int committed) {
        if (!pending) return;
        GGML_ASSERT(!solo_depth || committed <= solo_depth + 1);
        GGML_ASSERT(visited == (1 << layers) - 1 && committed > 0 && committed <= count);
        for (int l = 0; l < layers; ++l) {
            if (!prefill) {
                float * save = saved(l);
                check(pool.verify_commit_batch_f32(l, &slot, &pos, 1, committed, save, save + 4096 * count, save + 4352 * count));
            }
            GGML_ASSERT(pool.slot_pool(slot)->layer_state(l).seq_len == pos + committed);
        }
        if (prefill || !async_decode) check(pool.sync_background());
    }

    void release() {
        if (pending) {
            pool.destroy();
            CU(cudaFree(pending));
            pending = nullptr;
        }
    }
};

static g06_basin_cache g6basin;
static void g6_stage_kv(ggml_tensor * dst, void * stream, void * data) {
    g6basin.stage(*static_cast<int *>(data), dst, reinterpret_cast<cudaStream_t>(stream));
}

} // namespace g06
