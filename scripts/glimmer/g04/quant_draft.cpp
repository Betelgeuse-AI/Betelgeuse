// Repack and optionally quantize a DFlash2 GGUF draft model for lower VRAM and native MMQ speed.
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static enum ggml_type parse_type(const char * s) {
    if (!strcmp(s, "keep"))    return GGML_TYPE_COUNT;
    if (!strcmp(s, "bf16"))    return GGML_TYPE_BF16;
    if (!strcmp(s, "f16"))     return GGML_TYPE_F16;
    if (!strcmp(s, "q8_0"))    return GGML_TYPE_Q8_0;
    if (!strcmp(s, "q4_0"))    return GGML_TYPE_Q4_0;
    if (!strcmp(s, "q4_k"))    return GGML_TYPE_Q4_K;
    if (!strcmp(s, "iq4_xs"))  return GGML_TYPE_IQ4_XS;
    if (!strcmp(s, "iq4_nl"))  return GGML_TYPE_IQ4_NL;
    if (!strcmp(s, "q3_k"))    return GGML_TYPE_Q3_K;
    if (!strcmp(s, "iq3_xxs")) return GGML_TYPE_IQ3_XXS;
    if (!strcmp(s, "iq3_s"))   return GGML_TYPE_IQ3_S;
    if (!strcmp(s, "q2_k"))    return GGML_TYPE_Q2_K;
    fprintf(stderr, "unknown type: %s\n", s);
    exit(1);
}

static bool is_selector(const char * name) {
    return strstr(name, "selector_predecessor") || strstr(name, "selector_successor");
}

static bool is_conv_proj(const char * name) {
    return strstr(name, "conv_proj.weight") != nullptr;
}

static void dequant_to_f32(enum ggml_type type, const void * src, float * dst, int64_t n) {
    if (type == GGML_TYPE_F32) {
        memcpy(dst, src, n * sizeof(float));
        return;
    }
    const auto * traits = ggml_get_type_traits(type);
    GGML_ASSERT(traits && traits->to_float);
    traits->to_float(src, dst, n);
}

static bool is_ffn(const char * name) {
    return strstr(name, ".ffn_gate.") || strstr(name, ".ffn_up.") || strstr(name, ".ffn_down.");
}

int main(int argc, char ** argv) {
    if (argc != 6 && argc != 7 && argc != 11) {
        fprintf(stderr, "usage: quant_draft in.gguf out.gguf fq4_type conv_type selector_type [ffn_type | ffn0 ffn1 ffn2 ffn3 ffn4]\n");
        return 1;
    }
    const char * in_path = argv[1];
    const char * out_path = argv[2];
    const auto t_fq4 = parse_type(argv[3]);
    const auto t_conv = parse_type(argv[4]);
    const auto t_sel = parse_type(argv[5]);
    ggml_type ffn[5];
    for (int l = 0; l < 5; ++l) {
        ffn[l] = argc == 6 ? t_fq4 : parse_type(argv[argc == 7 ? 6 : 6 + l]);
    }

    struct ggml_context * src_ctx = nullptr;
    struct gguf_init_params gp = { false, &src_ctx };
    struct gguf_context * in_gguf = gguf_init_from_file(in_path, gp);
    GGML_ASSERT(in_gguf && src_ctx);

    struct gguf_context * out_gguf = gguf_init_empty();
    gguf_set_kv(out_gguf, in_gguf);

    const int64_t n_tensors = gguf_get_n_tensors(in_gguf);
    std::vector<std::vector<uint8_t>> bufs(n_tensors);
    std::vector<struct ggml_tensor *> out_tensors(n_tensors);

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
        if (t->type == GGML_TYPE_FQ4_G256) {
            auto kind = t_fq4;
            if (is_ffn(name)) {
                int layer = -1;
                if (sscanf(name, "blk.%1d.", &layer) != 1 || layer < 0 || layer >= 5 || name[5] != '.') {
                    fprintf(stderr, "invalid draft layer: %s\n", name);
                    return 1;
                }
                kind = ffn[layer];
            }
            if (kind != GGML_TYPE_COUNT) dst_type = kind;
        } else if (is_conv_proj(name) && t_conv != GGML_TYPE_COUNT) dst_type = t_conv;
        else if (is_selector(name) && t_sel != GGML_TYPE_COUNT) dst_type = t_sel;

        struct ggml_tensor * ot = ggml_new_tensor(meta_ctx, dst_type, ggml_n_dims(t), t->ne);
        ggml_set_name(ot, name);

        if (dst_type == t->type) {
            size_t nb = ggml_nbytes(t);
            bufs[i].resize(nb);
            memcpy(bufs[i].data(), t->data, nb);
        } else {
            const int64_t nrows = ggml_nrows(t);
            const int64_t npr = t->ne[0];
            GGML_ASSERT(npr % ggml_blck_size(dst_type) == 0);
            const size_t row_bytes = ggml_row_size(dst_type, npr);
            bufs[i].resize(row_bytes * nrows);
            std::vector<float> f32(size_t(npr) * 16);
            const size_t src_row_bytes = ggml_row_size(t->type, npr);
            for (int64_t r = 0; r < nrows; r += 16) {
                int64_t nr = std::min<int64_t>(16, nrows - r);
                dequant_to_f32(t->type, (const uint8_t *) t->data + r * src_row_bytes, f32.data(), nr * npr);
                if (dst_type == GGML_TYPE_BF16 || dst_type == GGML_TYPE_F16) {
                    if (dst_type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(f32.data(), (ggml_fp16_t *) (bufs[i].data() + r * row_bytes), nr * npr);
                    else ggml_fp32_to_bf16_row(f32.data(), (ggml_bf16_t *) (bufs[i].data() + r * row_bytes), nr * npr);
                } else {
                    size_t got = ggml_quantize_chunk(dst_type, f32.data(), bufs[i].data() + r * row_bytes, 0, nr, npr, nullptr);
                    GGML_ASSERT(got == size_t(nr) * row_bytes);
                }
            }
        }
        ot->data = bufs[i].data();
        out_tensors[i] = ot;
        gguf_add_tensor(out_gguf, ot);
        out_bytes += ggml_nbytes(ot);
        if (dst_type != t->type) {
            printf("  %s: %s -> %s (%.2f -> %.2f MiB)\n", name, ggml_type_name(t->type), ggml_type_name(dst_type),
                   ggml_nbytes(t) / 1048576.0, ggml_nbytes(ot) / 1048576.0);
        }
    }

    ggml_quantize_free();
    bool ok = gguf_write_to_file(out_gguf, out_path, false);
    GGML_ASSERT(ok);
    printf("wrote %s: tensors=%lld raw=%.2f MiB out=%.2f MiB delta=%.2f MiB\n",
           out_path, (long long) n_tensors, raw_bytes / 1048576.0, out_bytes / 1048576.0,
           (double(out_bytes) - double(raw_bytes)) / 1048576.0);

    gguf_free(out_gguf);
    ggml_free(meta_ctx);
    gguf_free(in_gguf);
    ggml_free(src_ctx);
    return 0;
}
