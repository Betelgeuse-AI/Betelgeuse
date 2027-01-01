#pragma once
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

struct g04_assistant {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_context * target = nullptr;
    llama_batch_ext * batch = nullptr;
    const int32_t * taps = nullptr;
    std::vector<float> features;
    bool device = false;
    double confidence[16] = {};
    static constexpr int hidden = 6656, inputs = hidden * 5, top = 16;

    void init(const char * path, llama_context * tgt, int layers, ggml_type kv_type = GGML_TYPE_COUNT, int n_seq = 1) {
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = layers;
        model = llama_model_load_from_file(path, mp);
        GGML_ASSERT(model && llama_model_dflash_variant(model) == LLAMA_DFLASH_VARIANT_DFLASH2);
        GGML_ASSERT(llama_model_n_embd(model) == hidden && llama_model_target_layer_ids_n(model) == 5);
        GGML_ASSERT(llama_model_dflash_selector_top_k(model) == top);
        GGML_ASSERT(llama_vocab_n_tokens(llama_model_get_vocab(model)) == 202048);
        taps = llama_model_target_layer_ids(model);
        target = tgt;
        auto cp = llama_context_default_params();
        cp.ctx_other = target;
        cp.n_ctx = 2304 * n_seq;
        cp.n_seq_max = n_seq;
        cp.kv_unified = false;
        cp.swa_full = false;
        cp.n_batch = cp.n_ubatch = 64;
        cp.n_threads = cp.n_threads_batch = 6;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = 16;
        cp.offload_kqv = cp.op_offload = layers > 0;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        if (kv_type != GGML_TYPE_COUNT) {
            cp.type_k = cp.type_v = kv_type;
        } else if (const char * kv = getenv("G04_DRAFT_KV")) {
            if (!strcmp(kv, "q8_0")) cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
            else if (!strcmp(kv, "q4_0")) cp.type_k = cp.type_v = GGML_TYPE_Q4_0;
        }
        ctx = llama_init_from_model(model, cp);
        GGML_ASSERT(ctx);
        batch = llama_batch_ext_init(ctx);
        for (int i = 0; i < 5; ++i) {
            GGML_ASSERT(taps[i] == 2 + 12 * i);
            llama_set_embeddings_layer_inp(target, taps[i], true);
        }
        if (layers > 0) {
            llama_set_embeddings_layer_inp_dev(target, true);
            device = llama_supports_embd_row(ctx);
            if (!device) llama_set_embeddings_layer_inp_dev(target, false);
        }
        if (!device) features.resize(64 * inputs);
        llama_set_embeddings_nextn(ctx, true, false);
        llama_set_causal_attn(ctx, false);
        printf("dflash ngl=%d device_features=%d draft_ctx=%d draft_kv=%s\n",
               layers, device, llama_n_ctx(ctx), ggml_type_name(cp.type_k));
    }

    void inject(int pos, int count, int skip = 0, int seq = 0) {
        for (int start = skip; start < count; start += 64) {
            if (pos + start > 2048) GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx), seq, 0, pos + start - 2048));
            int rows = std::min(64, count - start);
            llama_batch_ext_clear(batch);
            if (!device) {
                for (int j = 0; j < 5; ++j) {
                    auto * src = llama_get_embeddings_layer_inp(target, taps[j]);
                    GGML_ASSERT(src);
                    for (int i = 0; i < rows; ++i) {
                        std::copy_n(src + (start + i) * hidden, hidden, features.data() + i * inputs + j * hidden);
                    }
                }
            }
            for (int i = 0; i < rows; ++i) {
                int idx = device ? llama_batch_ext_add_embd_row(batch, seq, start + i) :
                    llama_batch_ext_add_embd(batch, seq, {features.data() + i * inputs, 1, inputs});
                int p = pos + start + i;
                GGML_ASSERT(idx == i && llama_batch_ext_set_pos(batch, idx, &p));
                GGML_ASSERT(llama_batch_ext_set_output_logits(batch, idx, false));
            }
            GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
        }
        llama_synchronize(ctx);
    }

    void propose(int pos, int width, std::vector<llama_token> & ids, int seq = 0) {
        llama_batch_ext_clear(batch);
        for (int i = 0; i <= width; ++i) {
            int p = pos + i;
            GGML_ASSERT(llama_batch_ext_add_token(batch, seq, i ? 201818 : ids.front()) == i);
            GGML_ASSERT(llama_batch_ext_set_pos(batch, i, &p));
            GGML_ASSERT(llama_batch_ext_set_output_logits(batch, i, false));
        }
        GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
        auto * lattice = llama_get_embeddings_nextn(ctx);
        GGML_ASSERT(lattice);
        int prev = 0;
        for (int i = 1; i <= width; ++i) {
            auto * row = lattice + i * hidden;
            auto * scores = row + top + prev * top;
            prev = std::max_element(scores, scores + top) - scores;
            GGML_ASSERT(std::isfinite(scores[prev]) && row[prev] >= 0 && row[prev] < 202048);
            double sum = 0.;
            for (int k = 0; k < top; ++k) sum += std::exp(scores[k] - scores[prev]);
            confidence[i] = 1. / sum;
            ids.push_back(llama_token(row[prev]));
        }
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx), seq, pos, -1));
        GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx), seq) == pos - 1);
    }

    void release() {
        if (!ctx) return;
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
    }
};
