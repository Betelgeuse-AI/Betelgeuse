// Quantize a NemoChonk DFlash2 GGUF draft model for lower VRAM displacement and faster SM86 execution.
// Preserves 1D norms and 3D conv base kernels in F32; supports independent precision per tensor group.
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static enum ggml_type parse_type(const char * s) {
    if (!std::strcmp(s, "keep"))    return GGML_TYPE_COUNT;
    if (!std::strcmp(s, "bf16"))    return GGML_TYPE_BF16;
    if (!std::strcmp(s, "f16"))     return GGML_TYPE_F16;
    if (!std::strcmp(s, "q8_0"))    return GGML_TYPE_Q8_0;
    if (!std::strcmp(s, "q6_k"))    return GGML_TYPE_Q6_K;
    if (!std::strcmp(s, "q5_k"))    return GGML_TYPE_Q5_K;
    if (!std::strcmp(s, "q4_k"))    return GGML_TYPE_Q4_K;
    if (!std::strcmp(s, "q4_0"))    return GGML_TYPE_Q4_0;
    if (!std::strcmp(s, "iq4_xs"))  return GGML_TYPE_IQ4_XS;
    if (!std::strcmp(s, "iq4_nl"))  return GGML_TYPE_IQ4_NL;
    if (!std::strcmp(s, "q3_k"))    return GGML_TYPE_Q3_K;
    if (!std::strcmp(s, "q2_k"))    return GGML_TYPE_Q2_K;
    std::fprintf(stderr, "unknown type: %s\n", s);
    std::exit(1);
}

static bool is_selector_codebook(const char * name) {
    return std::strstr(name, "selector_predecessor") || std::strstr(name, "selector_successor");
}

static bool is_selector_hidden(const char * name) {
    return std::strstr(name, "selector_hidden") != nullptr;
}

static bool is_fc(const char * name) {
    return std::strcmp(name, "fc.weight") == 0;
}

static bool is_conv_proj(const char * name) {
    return std::strstr(name, "conv_proj.weight") != nullptr;
}

static bool is_attn(const char * name) {
    return std::strstr(name, ".attn_q.") || std::strstr(name, ".attn_k.") ||
           std::strstr(name, ".attn_v.") || std::strstr(name, ".attn_output.");
}

static bool is_ffn(const char * name) {
    return std::strstr(name, ".ffn_gate.") || std::strstr(name, ".ffn_up.") || std::strstr(name, ".ffn_down.");
}

static void dequant_to_f32(enum ggml_type type, const void * src, float * dst, int64_t n) {
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) n * sizeof(float));
        return;
    }
    const auto * traits = ggml_get_type_traits(type);
    GGML_ASSERT(traits && traits->to_float);
    traits->to_float(src, dst, n);
}

int main(int argc, char ** argv) {
    // usage: quant_draft in.gguf out.gguf attn_type ffn_type fc_type conv_type sel_codebook_type [sel_hidden_type]
    if (argc < 8 || argc > 9) {
        std::fprintf(stderr,
            "usage: %s in.gguf out.gguf attn_type ffn_type fc_type conv_type sel_cb_type [sel_hid_type]\n",
            argv[0]);
        return 1;
    }
    const char * in_path  = argv[1];
    const char * out_path = argv[2];
    const auto t_attn = parse_type(argv[3]);
    const auto t_ffn  = parse_type(argv[4]);
    const auto t_fc   = parse_type(argv[5]);
    const auto t_conv = parse_type(argv[6]);
    const auto t_sel  = parse_type(argv[7]);
    const auto t_selh = argc == 9 ? parse_type(argv[8]) : t_conv;

    struct ggml_context * src_ctx = nullptr;
    struct gguf_init_params gp = { false, &src_ctx };
    struct gguf_context * in_gguf = gguf_init_from_file(in_path, gp);
    GGML_ASSERT(in_gguf && src_ctx);

    struct gguf_context * out_gguf = gguf_init_empty();
    gguf_set_kv(out_gguf, in_gguf);

    const int64_t n_tensors = gguf_get_n_tensors(in_gguf);
    std::vector<std::vector<uint8_t>> bufs(n_tensors);
    struct ggml_init_params mp = { ggml_tensor_overhead() * size_t(n_tensors + 16), nullptr, true };
    struct ggml_context * meta_ctx = ggml_init(mp);
    GGML_ASSERT(meta_ctx);

    size_t raw_bytes = 0, out_bytes = 0;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(in_gguf, i);
        struct ggml_tensor * t = ggml_get_tensor(src_ctx, name);
        GGML_ASSERT(t);
        raw_bytes += ggml_nbytes(t);

        enum ggml_type dst_type = t->type;
        if (ggml_n_dims(t) == 2) {
            enum ggml_type pick = GGML_TYPE_COUNT;
            if (is_attn(name)) pick = t_attn;
            else if (is_ffn(name)) pick = t_ffn;
            else if (is_fc(name)) pick = t_fc;
            else if (is_conv_proj(name)) pick = t_conv;
            else if (is_selector_codebook(name)) pick = t_sel;
            else if (is_selector_hidden(name)) pick = t_selh;
            if (pick != GGML_TYPE_COUNT) {
                dst_type = pick;
            }
        }

        // Check block alignment for quantized types
        if (ggml_is_quantized(dst_type) && (t->ne[0] % ggml_blck_size(dst_type) != 0)) {
            std::fprintf(stderr, "skipping quant of %s (ne0=%lld not divisible by %lld)\n",
                         name, (long long) t->ne[0], (long long) ggml_blck_size(dst_type));
            dst_type = t->type;
        }

        struct ggml_tensor * ot = ggml_new_tensor(meta_ctx, dst_type, ggml_n_dims(t), t->ne);
        ggml_set_name(ot, name);

        if (dst_type == t->type) {
            const size_t nb = ggml_nbytes(t);
            bufs[i].resize(nb);
            std::memcpy(bufs[i].data(), t->data, nb);
        } else {
            const int64_t nrows = ggml_nrows(t);
            const int64_t npr = t->ne[0];
            const size_t row_bytes = ggml_row_size(dst_type, npr);
            bufs[i].resize(row_bytes * (size_t) nrows);
            const size_t src_row_bytes = ggml_row_size(t->type, npr);
            const int64_t chunk_rows = 64;
            std::vector<float> f32((size_t) npr * chunk_rows);
            for (int64_t r = 0; r < nrows; r += chunk_rows) {
                const int64_t nr = std::min<int64_t>(chunk_rows, nrows - r);
                dequant_to_f32(t->type, (const uint8_t *) t->data + r * src_row_bytes, f32.data(), nr * npr);
                if (dst_type == GGML_TYPE_BF16) {
                    ggml_fp32_to_bf16_row(f32.data(), (ggml_bf16_t *) (bufs[i].data() + r * row_bytes), nr * npr);
                } else if (dst_type == GGML_TYPE_F16) {
                    ggml_fp32_to_fp16_row(f32.data(), (ggml_fp16_t *) (bufs[i].data() + r * row_bytes), nr * npr);
                } else {
                    const size_t got = ggml_quantize_chunk(dst_type, f32.data(), bufs[i].data() + r * row_bytes, 0, nr, npr, nullptr);
                    GGML_ASSERT(got == (size_t) nr * row_bytes);
                }
            }
        }
        ot->data = bufs[i].data();
        gguf_add_tensor(out_gguf, ot);
        out_bytes += ggml_nbytes(ot);
        if (dst_type != t->type) {
            std::printf("  %-36s %s -> %s (%.2f -> %.2f MiB)\n",
                        name, ggml_type_name(t->type), ggml_type_name(dst_type),
                        ggml_nbytes(t) / 1048576.0, ggml_nbytes(ot) / 1048576.0);
        }
    }

    ggml_quantize_free();
    const bool ok = gguf_write_to_file(out_gguf, out_path, false);
    GGML_ASSERT(ok);
    std::printf("wrote %s: tensors=%lld raw=%.2f MiB out=%.2f MiB delta=%.2f MiB\n",
                out_path, (long long) n_tensors, raw_bytes / 1048576.0, out_bytes / 1048576.0,
                (double(out_bytes) - double(raw_bytes)) / 1048576.0);

    gguf_free(out_gguf);
    ggml_free(meta_ctx);
    gguf_free(in_gguf);
    ggml_free(src_ctx);
    return 0;
}
