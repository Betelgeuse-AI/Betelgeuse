#pragma once

#include <cstddef>
#include <cstdint>

struct nemo_bf16win_desc {
    const void * raw = nullptr;
    const void * codes = nullptr;
    const void * offsets = nullptr;
    const void * escapes = nullptr;
    uint32_t base = 0;
    int64_t  rows = 0;
    int64_t  cols = 0;
    int64_t  padded = 0;
    int32_t  row_base_off = -1;
    int32_t  flags = 0; // bit 0: paired, bit 1: c42, bit 2: row_off
};

struct nemo_prefill_layer {
    int32_t il = -1;
    int32_t is_recr = 0;
    int32_t is_moe = 0;
    int32_t is_dense_ffn = 0;
    int32_t moe_idx = -1; // 0..27

    // Hyper-connection & norm weights (all F32 on GPU)
    const float * attn_norm = nullptr;
    const float * hc_attn_read = nullptr;
    const float * hc_attn_write = nullptr;
    const float * hc_attn_mix = nullptr;

    const float * ffn_norm = nullptr;
    const float * hc_ffn_read = nullptr;
    const float * hc_ffn_write = nullptr;
    const float * hc_ffn_mix = nullptr;

    const float * hc_moe_read = nullptr;
    const float * ffn_pre_exp_norm = nullptr;

    // Attention or GDP weights (BF16 on GPU unless *_is_f32)
    const void * wq = nullptr;
    const void * wk = nullptr;
    const void * wv = nullptr;
    const void * wo = nullptr;
    const void * wg = nullptr; // GDP only

    // GDP params (F32 on GPU)
    const float * ssm_conv1d = nullptr;
    const void  * ssm_alpha = nullptr;
    const void  * ssm_beta = nullptr;
    const float * ssm_a = nullptr;
    const float * ssm_dt_b = nullptr;
    const float * ssm_norm = nullptr;

    // GDP live state pointers (F32 on GPU, read & updated in-place)
    float * r_state = nullptr; // [3 * 16896]
    float * s_state = nullptr; // [128 * 128 * 24]

    // MQA indexer weights
    const float * indexer_q_norm = nullptr;
    const float * indexer_q_norm_b = nullptr;
    const float * indexer_k_norm = nullptr;
    const float * indexer_k_norm_b = nullptr;
    const void  * indexer_attn_q_b = nullptr;
    const void  * indexer_attn_k = nullptr;
    const void  * indexer_proj = nullptr;

    // MQA live KV & indexer cache pointers (F16 or F32 on GPU)
    void * kv_k = nullptr;
    void * kv_v = nullptr;
    void * idx_k = nullptr;
    int32_t kv_is_f32 = 0;
    int32_t idx_is_f32 = 0;
    int64_t kv_cap = 0;

    // Dense FFN (layers 0, 1, 38, 39)
    const void * ffn_up = nullptr;
    const void * ffn_down = nullptr;

    // MoE non-routed weights
    const void  * ffn_gate_inp = nullptr;
    int32_t       gate_inp_is_f32 = 0;
    const float * ffn_exp_probs_b = nullptr;
    const void  * ffn_latent_down = nullptr;
    const void  * ffn_latent_up = nullptr;
    const float * ffn_routed_norm = nullptr;
    const void  * ffn_up_shexp = nullptr;
    const void  * ffn_down_shexp = nullptr;

    // Pointer flags (1 = F32, 0 = BF16) for projections
    int32_t wq_f32 = 0, wk_f32 = 0, wv_f32 = 0, wo_f32 = 0, wg_f32 = 0;
    int32_t ssm_alpha_f32 = 0, ssm_beta_f32 = 0;
    int32_t idx_qb_f32 = 0, idx_k_f32 = 0, idx_proj_f32 = 0;
    int32_t ffn_up_f32 = 0, ffn_down_f32 = 0;
    int32_t lat_down_f32 = 0, lat_up_f32 = 0;
    int32_t sh_up_f32 = 0, sh_down_f32 = 0;
    // Bitmask for host-resident BF16 weights (BEL_NEMO_BF16_WINDOW/DENSE/PROJECTIONS=1):
    // bit 0: ffn_up, 1: ffn_down, 2: sh_up, 3: sh_down, 4: lat_down, 5: lat_up
    // bit 6: wq, 7: wk, 8: wv, 9: wg, 10: wo, 11: ffn_gate_inp
    uint32_t host_mask = 0;
    // Optional GPU-resident lossless packed BF16 copies matching host_mask bits 0..11.
    nemo_bf16win_desc win[12];
};

struct nemo_prefill_slab_req {
    int32_t moe_idx;
    int32_t exp_start;
    int32_t exp_count;
    // Returns host pointer to packed MXFP4 pairs (exp_count * 3,342,336 B), up then down per expert (NSS)
    // or separate up/down slabs (GGUF). Returns nullptr on error.
    const void * up_host;
    const void * down_host;
    int32_t interleaved; // 1 = NSS [up0, down0, up1, down1, ...], 0 = separate up/down arrays
    int32_t ring_slot;
};

using nemo_prefill_begin_layer_fn = void (*)(void * user, int32_t moe_idx, const uint8_t * active_mask, int32_t chunk_idx);
using nemo_prefill_get_slab_fn    = int  (*)(void * user, int32_t moe_idx, int32_t exp_start, int32_t exp_count, nemo_prefill_slab_req * out);
using nemo_prefill_rel_slab_fn    = void (*)(void * user, int32_t ring_slot);

struct nemo_prefill_stats {
    double total_ms = 0.0;
    double trunk_ms = 0.0;
    double moe_wait_ssd_ms = 0.0;
    double moe_h2d_ms = 0.0;
    double moe_dequant_ms = 0.0;
    double moe_gemm_ms = 0.0;
    double moe_misc_ms = 0.0;
    double mqa_idx_ms = 0.0;
    double mqa_attn_ms = 0.0;
    double gdp_ms = 0.0;
    double head_ms = 0.0;
    uint64_t experts_loaded = 0;
    uint64_t experts_skipped = 0;
    uint64_t ssd_bytes_read = 0;
    uint64_t h2d_bytes = 0;
    int32_t n_chunks = 0;
};

#include <array>
#include <vector>

struct nemo_prefill_seed_entry {
    int32_t il = -1;
    int32_t expert = -1;
    int32_t host_slot = -1;
    float   score = 0.0f;
    int32_t gpu_slot = -1; // >= 0 when already copied D2D into banks[0..1][gpu_slot]
};

struct nemo_prefill_desc {
    int32_t n_layer = 40;
    int32_t n_moe = 28;
    int32_t n_embd = 3072;
    int32_t n_stream = 3;
    int32_t n_vocab = 262144;
    int32_t n_head = 16;
    int32_t n_head_kv = 1;
    int32_t head_dim = 256;
    int32_t idx_n_head = 4;
    int32_t idx_head_dim = 128;
    int32_t idx_top_k = 2048;
    int32_t ssm_n_group = 24;
    int32_t ssm_d_state = 128;
    int32_t ssm_d_inner = 1536;
    int32_t ssm_d_conv = 4;
    int32_t ssm_householder = 3;
    float   ssm_decay_min = 0.0f;
    float   rms_eps = 1e-5f;
    float   ln_eps = 1e-6f;
    float   relu_clamp = 16.0f;
    int32_t n_expert = 512;
    int32_t n_expert_used = 10;
    int32_t moe_latent_size = 768;
    int32_t n_ff_exp = 4096;
    int32_t n_ff_dense = 12288;
    float   expert_weights_scale = 3.16f;
    int32_t expert_weights_norm = 1;

    const nemo_prefill_layer * layers = nullptr;
    const float * output_norm = nullptr;
    const float * hc_head_read = nullptr;
    const void  * output_weight = nullptr;
    int32_t       output_f32 = 0;
    int32_t       output_host = 0;
    nemo_bf16win_desc output_win;

    // Input tokens & positions
    const float * tok_embd_host = nullptr; // [n_tokens, n_embd] F32 (or nullptr if caller provides tok_ids + bf16 table)
    const uint16_t * tok_embd_bf16_table = nullptr;
    const int32_t  * tok_ids = nullptr;
    int32_t n_tokens = 0;
    int32_t p0 = 0;
    int32_t chunk_tokens = 65536;
    int32_t slab_experts = 64;
    int32_t tile_tokens = 2048;
    int32_t fp16_fast = 0; // 0 = exact BF16+F32acc, 1 = opt-in FP16+F16acc (benchmark only)

    // Output logits (at least one token: last token if n_out == 1)
    const int32_t * out_tok_idxs = nullptr;
    int32_t n_out = 0;
    float * logits_out = nullptr; // [n_out, n_vocab] F32

    // Optional borrowed GPU scratch pool (e.g. pager->banks[0..1])
    void * borrow_gpu0 = nullptr;
    size_t borrow_gpu0_bytes = 0;
    void * borrow_gpu1 = nullptr;
    size_t borrow_gpu1_bytes = 0;

    // Optional borrowed pinned host arena (e.g. pager->memory) for RING_SLOTS & host stream tail.
    void * borrow_host = nullptr;
    size_t borrow_host_bytes = 0;

    // Optional layer-major seeding into unborrowed host victim slots (zero extra SSD reads).
    uint8_t * seed_host_base = nullptr;      // pointer to pager->host(0, 0)
    int32_t   seed_host_total_slots = 0;     // total slots in host victim arena
    size_t    seed_protected_end = 0;        // updated internally with end of ring + h_streams_buf
    std::vector<nemo_prefill_seed_entry> * seed_out = nullptr;

    // Optional lossless F16 BasinKV store (direct page construction during prefill).
    void * basinkv = nullptr;
    int (*basinkv_write_layer)(void * bkv, int32_t il, int32_t p0, int32_t n_tokens,
                               const uint16_t * k_f16, const uint16_t * v_f16) = nullptr;
    int (*basinkv_read_layer)(void * bkv, int32_t il, int32_t p0, int32_t n_tokens,
                              uint16_t * k_f16, uint16_t * v_f16) = nullptr;

    // Optional Lightning Indexer Infinity store (exact F16 prefix/chunk I/O during prefill).
    void * idx_inf = nullptr;
    int (*idx_inf_write_layer)(void * inf, int32_t il, int32_t p0, int32_t n_tokens,
                               const uint16_t * k_f16) = nullptr;
    int (*idx_inf_read_layer)(void * inf, int32_t il, int32_t p0, int32_t n_tokens,
                              uint16_t * k_f16) = nullptr;

    // SSD slab provider callbacks
    void * slab_user = nullptr;
    nemo_prefill_begin_layer_fn begin_layer = nullptr;
    nemo_prefill_get_slab_fn    get_slab = nullptr;
    nemo_prefill_rel_slab_fn    rel_slab = nullptr;

    nemo_prefill_stats * stats = nullptr;
};

using ggml_backend_cuda_nemo_prefill_fn = int (*)(void * backend, const nemo_prefill_desc * desc);

int llama_nemo_prefill_exec(
        ggml_backend_cuda_nemo_prefill_fn cuda_fn,
        void * cuda_backend,
        nemo_prefill_desc & desc,
        int ext_nss_fd,
        const char * nss_path,
        int ext_gguf_fd,
        const std::vector<std::array<size_t, 2>> & gguf_offsets);
