#include "models.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-nemo-bf16win.h"
#include "llama-basinkv.h"
#include "llama-idx-infinity.h"

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn != 0 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
    output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
    hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);

    for (int i = 0; i < n_layer_all; ++i) {
        auto & l = layers[i];

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
        l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
        l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, 0);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, 0);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, 0);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, 0);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, 0);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, 0);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, 0);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, 0);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, 0);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, 0);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, 0);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, 0);
        l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
        l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
        l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, 0);
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, 0);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, 0);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, 0);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, 0);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, 0);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, 0);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, 0);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        throw std::runtime_error("NemoChonk supports text decoding only");
    }
    auto * inp = build_inp_mem_hybrid();
    auto * ids = build_inp_out_ids();
    auto * x = build_trunk(inp);
    if (ids) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    res->t_logits = mm_bf16win(model.output, x);
    cb(res->t_logits, "result_output", -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    auto * x = build_inp_embd(model.tok_embd);

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, build_lora_mm(mix, streams), build_lora_mm(w, u));
    };

    const auto tap_mode = []() {
        const char * e = std::getenv("BEL_NEMO_TAP_MODE");
        return e ? std::atoi(e) : 0;
    }();
    auto emit_tap = [&](int tap_il, ggml_tensor * pre_cur, ggml_tensor * next_read_w, ggml_tensor * next_norm_w, ggml_tensor * read_out) {
        if ((size_t) tap_il >= cparams.embeddings_layer_inp.size() || !cparams.embeddings_layer_inp[tap_il]) {
            return;
        }
        ggml_tensor * tap = nullptr;
        switch (tap_mode) {
            case 0: // post-block readout with next layer's hc_attn_read + attn_norm (final: hc_head_read + output_norm)
                tap = read_out;
                break;
            case 1: // unnormalized post-block readout with next layer's hc_attn_read (final: hc_head_read)
                tap = ggml_reshape_2d(ctx0, build_lora_mm(next_read_w, streams), n_embd, n_tokens);
                break;
            case 2: // unnormalized hc_head_read across all taps
                tap = ggml_reshape_2d(ctx0, build_lora_mm(model.hc_head_read, streams), n_embd, n_tokens);
                break;
            case 3: // hc_head_read + output_norm across all taps
                tap = read(model.hc_head_read, model.output_norm, -1);
                break;
            case 4: { // mean of hyper-connection streams
                auto * s3 = ggml_reshape_3d(ctx0, streams, n_stream, n_embd, n_tokens);
                auto * mean_w = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_stream), 1.0f / float(n_stream));
                tap = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, mean_w, s3), n_embd, n_tokens);
                break;
            }
            case 5: // RMS-normed post-block readout without norm weight
                tap = ggml_rms_norm(ctx0, ggml_reshape_2d(ctx0, build_lora_mm(next_read_w, streams), n_embd, n_tokens), hparams.f_norm_rms_eps);
                break;
            case 6: { // sum of hyper-connection streams
                auto * s3 = ggml_reshape_3d(ctx0, streams, n_stream, n_embd, n_tokens);
                auto * sum_w = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_stream), 1.0f);
                tap = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, sum_w, s3), n_embd, n_tokens);
                break;
            }
            case 7: // RMS-normed mean of hyper-connection streams
                tap = ggml_rms_norm(ctx0, ggml_reshape_2d(ctx0,
                        ggml_mul_mat(ctx0, ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_stream), 1.0f / float(n_stream)),
                            ggml_reshape_3d(ctx0, streams, n_stream, n_embd, n_tokens)),
                        n_embd, n_tokens), hparams.f_norm_rms_eps);
                break;
            case 8: // pre-block normalized readout (input to block tap_il - 1)
                tap = pre_cur;
                break;
            case 9: // hc_head_read + next_norm_w
                tap = build_norm(ggml_reshape_2d(ctx0, build_lora_mm(model.hc_head_read, streams), n_embd, n_tokens), next_norm_w, nullptr, LLM_NORM_RMS, -1);
                break;
            default:
                tap = read_out;
                break;
        }
        res->t_layer_inp[tap_il] = tap;
        cb(tap, "layer_inp", tap_il);
        ggml_build_forward_expand(gf, tap);
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        if (il > 0) {
            emit_tap(il, cur, l.hc_attn_read, l.attn_norm, cur);
        }
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        // opt-in: build router logits from the shortcut stream before the mixer
        // so topk/slot-lookup nodes can be scheduled (and fills issued) early
        static const bool early_route = []() {
            const char * e = std::getenv("BEL_NEMO_EARLY_ROUTE");
            return e && std::atoi(e) != 0;
        }();
        ggml_tensor * shortcut_logits = nullptr;
        if (early_route && shortcut) {
            shortcut_logits = mm_bf16win(l.ffn_gate_inp, shortcut);
            cb(shortcut_logits, "ffn_moe_logits", il);
            ggml_build_forward_expand(gf, shortcut_logits);
            if (moe_cache && n_tokens == 1) {
                if (moe_cache->nemo_cpu_oracle_enabled()) {
                    ggml_build_forward_expand(gf, cur);
                    moe_cache->nemo_cpu_oracle_set_cur(il, cur);
                }
                if (moe_cache->nemo_laplace_enabled()) {
                    ggml_build_forward_expand(gf, shortcut);
                    moe_cache->nemo_laplace_set_tensors(il, shortcut, shortcut_logits);
                } else if (moe_cache->nemo_nearmiss_enabled()) {
                    moe_cache->nemo_nearmiss_set_logits(il, shortcut_logits);
                }
                int32_t tgt_blk = -1;
                ggml_tensor * o_scale = nullptr, * o_bias = nullptr, * o_down = nullptr, * o_up = nullptr;
                if (moe_cache->nemo_oracle_get(il, tgt_blk, o_scale, o_bias, o_down, o_up) &&
                    tgt_blk > il && tgt_blk < n_layer && model.layers[tgt_blk].ffn_gate_inp) {
                    const auto & lt = model.layers[tgt_blk];
                    auto * h_hat = ggml_add(ctx0, ggml_mul(ctx0, cur, o_scale), o_bias);
                    if (o_down && o_up) {
                        h_hat = ggml_add(ctx0, h_hat, ggml_mul_mat(ctx0, o_up, ggml_mul_mat(ctx0, o_down, cur)));
                    }
                    auto * o_logits = mm_bf16win(lt.ffn_gate_inp, h_hat);
                    auto * o_scores = ggml_add(ctx0, ggml_sigmoid(ctx0, o_logits), lt.ffn_exp_probs_b);
                    auto * o_topk   = ggml_top_k(ctx0, o_scores, hparams.n_expert_used(tgt_blk));
                    auto * o_topk_s = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, o_scores, 1, hparams.n_expert), o_topk);
                    ggml_build_forward_expand(gf, o_topk);
                    ggml_build_forward_expand(gf, o_topk_s);
                    moe_cache->nemo_oracle_set_pred(il, tgt_blk, o_topk, o_topk_s);
                } else {
                    moe_cache->nemo_oracle_set_pred(il, -1, nullptr, nullptr);
                }
            }
        }
        auto mixer = [&]() {
            cb(cur, "attn_norm", il);
            ggml_build_forward_expand(gf, cur);
            auto * mix = hparams.is_recr(il) ? build_gdp(inp->get_recr(), cur, il) : build_mqa(inp, cur, il);
            cb(mix, "mix_out", il);
            write(l.hc_attn_mix, l.hc_attn_write, mix);
            ra_mix_streams = streams;
            return l.ffn_norm ? read(l.hc_ffn_read, l.ffn_norm, il) : nullptr;
        };
        if (l.ffn_norm) {
            if (shortcut) {
                cur = build_moe(mixer, shortcut, il, shortcut_logits);
            } else {
                cur = mixer();
                auto * ffn_win = build_ffn_bf16win(cur, l.ffn_up, l.ffn_down, il);
                cur = ffn_win ? ffn_win : build_ffn(cur,
                        l.ffn_up,   nullptr,
                        nullptr,    nullptr,
                        l.ffn_down, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        } else {
            mixer();
        }
        cb(streams, "l_out", il);
    }
    auto * final_out = read(model.hc_head_read, model.output_norm, -1);
    emit_tap(n_layer, final_out, model.hc_head_read, model.output_norm, final_out);
    return final_out;
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    auto * q = ggml_reshape_3d(ctx0, mm_bf16win(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, mm_bf16win(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, mm_bf16win(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    const auto * hyb_ctx = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);
    static const int32_t bkv_mt_max = []() {
        const char * e = std::getenv("BEL_NEMO_IQ2_SCALABLE_PREFILL");
        if (!e || std::atoi(e) != 1) return 16;
        return std::getenv("BEL_NEMO_IQ2_TILE") ? 4096 : 512;
    }();
    const bool bkv_mt_ok = nemo_basinkv && n_tokens >= 2 && n_tokens <= bkv_mt_max &&
            (nemo_basinkv->zc_layer_dev_ptr(il) != 0 || nemo_basinkv->is_sub_zc_enabled());
    if (hyb_ctx && hyb_ctx->has_dummy_attn() && !(nemo_basinkv && (n_tokens == 1 || bkv_mt_ok))) {
        // Reserve/no_alloc graph path or multi-token fallback: do not view 1-cell dummy KV storage.
        auto * out = ggml_reshape_2d(ctx0, ggml_cont(ctx0, q), n_embd_head_v * n_head, n_tokens);
        return mm_bf16win(l.wo, out);
    }
    if (nemo_basinkv && (n_tokens == 1 || bkv_mt_ok) && nemo_basinkv->is_layer_managed(il)) {
        const auto * idx_cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
        const auto * attn = inp->get_attn();
        GGML_ASSERT(idx_cache && hyb_ctx && hyb_ctx->get_n_stream() == 1);
        GGML_ASSERT(attn->self_attn_mask.rows == nullptr && attn->self_attn_mask.raw != nullptr);
        GGML_ASSERT(attn->self_attn_mask.raw->ne[3] == 1);
        const int64_t dim = hparams.indexer_head_size;
        const int64_t heads = hparams.indexer_n_head;
        auto * k_idxs = attn->get_k_idxs();
        auto * ik = build_lora_mm(l.indexer_attn_k, x);
        ik = build_norm(ik, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
        ik = ggml_reshape_3d(ctx0, ik, dim, 1, n_tokens);
        const int32_t n_kv = int32_t(idx_cache->get_n_kv());
        const int32_t topk = int32_t(hparams.indexer_top_k);
        auto * mask_raw = attn->self_attn_mask.raw;
        auto * mask_f16 = mask_raw->type == GGML_TYPE_F16 ? mask_raw : ggml_cast(ctx0, mask_raw, GGML_TYPE_F16);
        ggml_tensor * indices = nullptr;
        if (nemo_idx_inf && nemo_idx_inf->is_layer_managed(il)) {
            auto * iq = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
            iq = n_tokens == 1
                ? ggml_reshape_2d(ctx0, build_lora_mm(l.indexer_attn_q_b, iq), dim, heads)
                : ggml_reshape_3d(ctx0, build_lora_mm(l.indexer_attn_q_b, iq), dim, heads, n_tokens);
            auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f / sqrtf(float(dim * heads)));
            weights = n_tokens == 1
                ? ggml_reshape_1d(ctx0, weights, heads)
                : ggml_reshape_2d(ctx0, weights, heads, n_tokens);
            auto * ik1 = n_tokens == 1
                ? ggml_reshape_1d(ctx0, ggml_cont(ctx0, ik), dim)
                : ggml_reshape_2d(ctx0, ggml_cont(ctx0, ik), dim, n_tokens);
            ggml_tensor * idx_args[5] = { ggml_cont(ctx0, iq), ggml_cont(ctx0, weights), ik1, k_idxs, mask_f16 };
            static char idx_inf_op_id[] = "nemo_idx_inf_topk";
            indices = ggml_custom_4d(ctx0, GGML_TYPE_I32, topk, n_tokens, 1, 1, idx_args, 5, nullptr, 1, idx_inf_op_id);
            int32_t * ip = indices->op_params + GGML_INTERNAL_OP_PARAMS;
            uint64_t cbs_u  = reinterpret_cast<uint64_t>(llama_idx_infinity::get_op_cbs());
            uint64_t self_u = reinterpret_cast<uint64_t>(nemo_idx_inf);
            std::memcpy(ip + 0, &cbs_u,  sizeof(uint64_t));
            std::memcpy(ip + 2, &self_u, sizeof(uint64_t));
            ip[4] = il;
            ip[5] = n_kv;
            ip[6] = topk;
            ip[7] = nemo_idx_inf->tiled_exact() ? 2 : nemo_idx_inf->has_f16_keys();
            ggml_build_forward_expand(gf, indices);
            cb(indices, "indexer_top_k", il);
            if (n_kv <= topk) {
                indices = nullptr;
            }
        } else {
            ggml_build_forward_expand(gf, idx_cache->cpy_k(ctx0, ik, k_idxs, il));
            if (n_kv > topk) {
                auto * keys = idx_cache->get_k(ctx0, il);
                const int64_t streams = keys->ne[3];
                const int64_t tokens = n_tokens / streams;
                auto * iq = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
                iq = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, iq), dim, heads, tokens, streams);
                auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f / sqrtf(float(dim * heads)));
                weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);
                auto * scores = ggml_lightning_indexer(ctx0, iq, keys, weights, mask_f16);
                cb(scores, "indexer_score", il);
                indices = ggml_top_k(ctx0, scores, topk);
                cb(indices, "indexer_top_k", il);
            }
        }
        ggml_tensor * qc = ggml_cont(ctx0, q);
        ggml_tensor * kc = ggml_cont(ctx0, k);
        ggml_tensor * vc = ggml_cont(ctx0, v);
        ggml_tensor * args[6] = { qc, kc, vc, k_idxs, mask_f16, indices };
        const int n_args = indices ? 6 : 5;
        const uint64_t zc_layer_ptr = nemo_basinkv->zc_layer_dev_ptr(il);
        ggml_tensor * out = nullptr;
        if (n_kv <= nemo_basinkv->hot_rows()) {
            static char hot_id[] = "nemo_basinkv_mqa_hot";
            out = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd_head_v, n_head, n_tokens, 1, args, n_args, nullptr, 1, hot_id);
            int32_t * p = out->op_params + GGML_INTERNAL_OP_PARAMS;
            const uint64_t fn = reinterpret_cast<uint64_t>(&llama_basinkv::append_hot);
            const uint64_t self = reinterpret_cast<uint64_t>(nemo_basinkv);
            std::memcpy(p, &fn, sizeof(fn));
            std::memcpy(p + 2, &self, sizeof(self));
            p[4] = il;
            p[5] = n_kv;
            p[6] = topk;
            p[7] = nemo_basinkv->hot_rows();
        } else if (zc_layer_ptr != 0) {
            static char bkv_zc_op_id[] = "nemo_basinkv_mqa_zc";
            out = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd_head_v, n_head, n_tokens, 1, args, n_args, nullptr, 1, bkv_zc_op_id);
            int32_t * p = out->op_params + GGML_INTERNAL_OP_PARAMS;
            std::memcpy(p + 0, &zc_layer_ptr, sizeof(uint64_t));
            p[2] = n_kv;
            p[3] = topk;
            p[4] = nemo_basinkv->n_pages_per_layer();
            p[5] = nemo_basinkv->n_ctx();
        } else if (nemo_basinkv->is_sub_zc_enabled()) {
            if (n_tokens == 1) {
                static char bkv_sub_zc_op_id[] = "nemo_basinkv_mqa_sub_zc";
                out = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd_head_v, n_head, 1, 1, args, n_args, nullptr, 1, bkv_sub_zc_op_id);
                int32_t * p = out->op_params + GGML_INTERNAL_OP_PARAMS;
                uint64_t fn_u = reinterpret_cast<uint64_t>(&llama_basinkv::decode_append_gather_sub_zc_cb);
                uint64_t ctx_u = reinterpret_cast<uint64_t>(nemo_basinkv);
                std::memcpy(p + 0, &fn_u, sizeof(uint64_t));
                std::memcpy(p + 2, &ctx_u, sizeof(uint64_t));
                p[4] = il;
                p[5] = n_kv;
                p[6] = topk;
            } else {
                static char bkv_sub_zc_mt_op_id[] = "nemo_basinkv_mqa_sub_zc_mt";
                out = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd_head_v, n_head, n_tokens, 1, args, n_args, nullptr, 1, bkv_sub_zc_mt_op_id);
                int32_t * p = out->op_params + GGML_INTERNAL_OP_PARAMS;
                uint64_t cbs_u = reinterpret_cast<uint64_t>(llama_basinkv::get_sub_zc_mt_cbs());
                uint64_t ctx_u = reinterpret_cast<uint64_t>(nemo_basinkv);
                std::memcpy(p + 0, &cbs_u, sizeof(uint64_t));
                std::memcpy(p + 2, &ctx_u, sizeof(uint64_t));
                p[4] = il;
                p[5] = n_kv;
                p[6] = topk;
                p[7] = (int32_t) n_tokens;
            }
        } else {
            static char bkv_op_id[] = "nemo_basinkv_mqa";
            out = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd_head_v, n_head, 1, 1, args, n_args, nullptr, 1, bkv_op_id);
            int32_t * p = out->op_params + GGML_INTERNAL_OP_PARAMS;
            uint64_t fn_u = reinterpret_cast<uint64_t>(&llama_basinkv::decode_append_gather_cb);
            uint64_t ctx_u = reinterpret_cast<uint64_t>(nemo_basinkv);
            std::memcpy(p + 0, &fn_u, sizeof(uint64_t));
            std::memcpy(p + 2, &ctx_u, sizeof(uint64_t));
            p[4] = il;
            p[5] = n_kv;
            p[6] = topk;
        }
        out = ggml_reshape_2d(ctx0, out, n_embd_head_v * n_head, n_tokens);
        return mm_bf16win(l.wo, out);
    }
    auto * mask = build_indexer_mask(inp, x, il);
    auto * out = build_attn(inp->get_attn(), nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), il, mask);
    return mm_bf16win(l.wo, out);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(const std::function<ggml_tensor *()> & mixer, ggml_tensor * routed, int il, ggml_tensor * probs_in) {
    const auto & l = model.layers[il];
    static const bool mt_overlap = []() {
        const char * e = std::getenv("BEL_NEMO_MT_OVERLAP");
        return !e || std::atoi(e) != 0;
    }();
    const bool overlap = probs_in && moe_cache && (n_tokens == 1 || (mt_overlap && n_tokens <= 16));
    auto * x = overlap ? nullptr : mixer();
    ggml_tensor * shared = nullptr;
    auto build_shared = [&](ggml_tensor * x) {
        auto * shared_win = build_ffn_bf16win(x, l.ffn_up_shexp, l.ffn_down_shexp, il);
        return shared_win ? shared_win : build_ffn(x,
                l.ffn_up_shexp,   nullptr,
                nullptr,          nullptr,
                l.ffn_down_shexp, nullptr,
                nullptr,
                LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    };
    std::function<ggml_tensor *()> deferred;
    if (overlap) {
        deferred = [&]() {
            shared = build_shared(mixer());
            if (moe_cache->nemo_ra_enabled() && n_tokens == 1 && ra_mix_streams) {
                int tgt_il = -1;
                for (int j = il + 1; j < n_layer; ++j) {
                    if (model.layers[j].ffn_norm && model.layers[j].hc_moe_read && model.layers[j].ffn_gate_inp) {
                        tgt_il = j;
                        break;
                    }
                }
                if (tgt_il > il) {
                    const auto & lt = model.layers[tgt_il];
                    const int64_t n_stream = hparams.dsv4_hc_mult;
                    auto * w = ggml_reshape_2d(ctx0, l.hc_ffn_write, 1, n_stream);
                    auto * u = ggml_reshape_2d(ctx0, shared, 1, n_embd);
                    auto * ps = ggml_add(ctx0, build_lora_mm(l.hc_ffn_mix, ra_mix_streams), build_lora_mm(w, u));
                    auto * p_sc = build_norm(ggml_reshape_2d(ctx0, build_lora_mm(lt.hc_moe_read, ps), n_embd, 1), lt.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, tgt_il);
                    auto * p_logits = mm_bf16win(lt.ffn_gate_inp, p_sc);
                    auto * p_scores = ggml_add(ctx0, ggml_sigmoid(ctx0, p_logits), lt.ffn_exp_probs_b);
                    ggml_set_output(p_scores);
                    ggml_build_forward_expand(gf, p_scores);
                    moe_cache->nemo_ra_set_tensor(il, tgt_il, p_scores);
                }
            }
            return shared;
        };
    }
    auto * logits = probs_in ? probs_in : mm_bf16win(l.ffn_gate_inp, routed);
    auto * latent = mm_bf16win(l.ffn_latent_down, routed);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits, nullptr, nullptr, nullptr, 1e-5f, nullptr, nullptr, nullptr, nullptr, deferred);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    if (!shared) {
        shared = build_shared(x);
    }
    return ggml_add(ctx0, shared, mm_bf16win(l.ffn_latent_up, latent));
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_mask(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), il));

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = n_tokens / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    auto * mask = attn->self_attn_mask.raw;
    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights,
            mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(indices, "indexer_top_k", il);
    return build_top_k_mask(mask, indices, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    auto * qkv = ggml_concat(ctx0, mm_bf16win(l.wq, x), mm_bf16win(l.wk, x), 0);
    qkv = ggml_concat(ctx0, qkv, mm_bf16win(l.wv, x), 0);
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);
    auto * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    // decay on the first update, read on the last one
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta-net kernel expects a square state
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
    auto * states = inp->mctx->get_s_l(il);
    auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
    auto * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, mm_bf16win(l.wg, x)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return mm_bf16win(l.wo, out);
}

ggml_tensor * llama_model_nemochonk::graph::mm_bf16win(ggml_tensor * w, ggml_tensor * x) {
    const llama_nemo_bf16win_entry * e = nullptr;
    if (nemo_bf16win != nullptr && loras->empty() && x->type == GGML_TYPE_F32) {
        e = nemo_bf16win->get(w);
    }
    if (e == nullptr) {
        return build_lora_mm(w, x);
    }
    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(ctx0, x);
    }
    if (e->raw && e->raw->type == GGML_TYPE_BF16) {
        ggml_tensor * rw = x->ne[1] > 1 ? ggml_cast(ctx0, e->raw, GGML_TYPE_F32) : e->raw;
        return ggml_mul_mat(ctx0, rw, x);
    }
    ggml_tensor * args[5] = { x, e->raw, e->codes, e->offsets, e->escapes };
    static char native[] = "nemo_bf16win_native";
    static char regular[] = "nemo_bf16win_mm";
    char * op_id = e->paired ? native : regular;
    auto * dst = ggml_custom_4d(ctx0, GGML_TYPE_F32, w->ne[1], x->ne[1], 1, 1, args, 5, nullptr, 1, op_id);
    dst->op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) e->base;
    dst->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) e->padded;
    dst->op_params[GGML_INTERNAL_OP_PARAMS + 2] = e->c42 ? 1 : 0;
    dst->op_params[GGML_INTERNAL_OP_PARAMS + 3] = e->row_base_off;
    dst->op_params[GGML_INTERNAL_OP_PARAMS + 4] = e->row_off ? 1 : 0;
    return dst;
}

// relu-sqr FFN via the window op; nullptr when neither projection is packed
ggml_tensor * llama_model_nemochonk::graph::build_ffn_bf16win(ggml_tensor * x, ggml_tensor * up, ggml_tensor * down, int il) {
    const bool packed = nemo_bf16win != nullptr && loras->empty() &&
        (nemo_bf16win->get(up) != nullptr || nemo_bf16win->get(down) != nullptr);
    if (!packed) {
        return nullptr;
    }
    auto * tmp = mm_bf16win(up, x);
    cb(tmp, "ffn_up", il);
    auto * act = tmp;
    if (hparams.relu_clamp > 0) {
        act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, act, 1.0f / hparams.relu_clamp)), hparams.relu_clamp);
    }
    act = ggml_relu(ctx0, act);
    cb(act, "ffn_relu", il);
    act = ggml_sqr(ctx0, act);
    cb(act, "ffn_sqr(relu)", il);
    auto * out = mm_bf16win(down, act);
    cb(out, "ffn_down", il);
    return out;
}
