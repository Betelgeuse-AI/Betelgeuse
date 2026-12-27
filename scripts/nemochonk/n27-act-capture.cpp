// Diagnostic only. Capture exact activation zero bitmasks at the input to down_exps.
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

#pragma pack(push, 1)
struct n27a_header {
    char magic[4];      // "N27A"
    uint32_t version;   // 1
    uint32_t rec_bytes; // sizeof(n27a_record)
    uint32_t n_moe;     // 28
    uint32_t f_dim;     // 4096
    uint32_t topk;      // 10
    uint32_t reserved[2];
};

struct n27a_record {
    int32_t il;
    int32_t step_seq;
    int32_t expert_ids[10];
    uint32_t negzero_cnt;
    uint32_t nonfinite_cnt;
    uint32_t q8_extra_zero_cnt;
    uint32_t blk_all_zero_f32;
    uint32_t blk_all_zero_q8;
    uint32_t d_nonfinite_cnt;
    uint64_t nz_f32[10][64];
    uint64_t nz_q8[10][64];
};
#pragma pack(pop)

static_assert(sizeof(n27a_header) == 32, "header size");
static_assert(sizeof(n27a_record) == 10312, "record size");

static ggml_backend_sched_eval_callback original = nullptr;
static void * original_data = nullptr;
static FILE * g_out = nullptr;
static int32_t g_last_ids[64][10];
static bool g_have_ids[64];
static int32_t g_step_seq = 0;
static int32_t g_max_records = 0;
static int32_t g_written = 0;
static bool g_header_written = false;

static int parse_il(const char * name, const char * prefix) {
    const size_t n = std::strlen(prefix);
    if (std::strncmp(name, prefix, n) != 0) {
        return -1;
    }
    const char * p = name + n;
    char * end = nullptr;
    const long v = std::strtol(p, &end, 10);
    if (end == p || v < 0 || v >= 64) {
        return -1;
    }
    return int(v);
}

static void init_out() {
    if (g_out) {
        return;
    }
    const char * path = std::getenv("N27_ACT_OUT");
    if (!path || !*path) {
        return;
    }
    if (const char * mr = std::getenv("N27_MAX_RECORDS")) {
        g_max_records = std::atoi(mr);
    }
    g_out = std::fopen(path, "wb");
    if (!g_out) {
        std::perror("n27-act-capture: fopen");
        std::abort();
    }
    if (!g_header_written) {
        n27a_header hdr{};
        std::memcpy(hdr.magic, "N27A", 4);
        hdr.version = 1;
        hdr.rec_bytes = uint32_t(sizeof(n27a_record));
        hdr.n_moe = 28;
        hdr.f_dim = 4096;
        hdr.topk = 10;
        std::fwrite(&hdr, sizeof(hdr), 1, g_out);
        g_header_written = true;
    }
}

static bool observe(ggml_tensor * t, bool ask, void *) {
    const bool pass = original && original(t, true, original_data);
    const int il_topk = parse_il(t->name, "ffn_moe_topk-");
    const int il_act = parse_il(t->name, "ffn_moe_relu_sqr-");
    const bool cap_topk = il_topk >= 0 && t->ne[0] == 10 && t->ne[1] == 1 && t->ne[2] == 1 && t->type == GGML_TYPE_I32;
    const bool cap_act = il_act >= 0 && t->ne[0] == 4096 && t->ne[1] == 10 && t->ne[2] == 1 && t->type == GGML_TYPE_F32;
    if (ask) {
        return pass || cap_topk || cap_act;
    }
    if (cap_topk) {
        ggml_backend_tensor_get(t, g_last_ids[il_topk], 0, 10 * sizeof(int32_t));
        g_have_ids[il_topk] = true;
    }
    if (cap_act) {
        init_out();
        if (g_out && (g_max_records <= 0 || g_written < g_max_records)) {
            if (!ggml_is_contiguous(t)) {
                std::abort();
            }
            static std::vector<float> data;
            data.resize(40960);
            ggml_backend_tensor_get(t, data.data(), 0, 40960 * sizeof(float));

            n27a_record rec{};
            rec.il = il_act;
            rec.step_seq = g_step_seq++;
            for (int e = 0; e < 10; ++e) {
                rec.expert_ids[e] = g_have_ids[il_act] ? g_last_ids[il_act][e] : -1;
            }
            for (int e = 0; e < 10; ++e) {
                const float * row = data.data() + e * 4096;
                for (int b = 0; b < 128; ++b) {
                    const float * blk = row + b * 32;
                    float amax = 0.0f;
                    bool blk_nz_f32 = false;
                    bool blk_nonfin = false;
                    for (int j = 0; j < 32; ++j) {
                        const float v = blk[j];
                        if (!std::isfinite(v)) {
                            ++rec.nonfinite_cnt;
                            blk_nonfin = true;
                            blk_nz_f32 = true;
                        } else if (v == 0.0f) {
                            if (std::signbit(v)) {
                                ++rec.negzero_cnt;
                            }
                        } else {
                            blk_nz_f32 = true;
                            const float av = std::fabs(v);
                            if (av > amax) {
                                amax = av;
                            }
                        }
                    }
                    const float d = amax / 127.0f;
                    if (!std::isfinite(d)) {
                        ++rec.d_nonfinite_cnt;
                    }
                    bool blk_nz_q8 = blk_nonfin;
                    for (int j = 0; j < 32; ++j) {
                        const float v = blk[j];
                        const int idx = b * 32 + j;
                        const bool is_nz_f32 = !std::isfinite(v) || v != 0.0f;
                        if (is_nz_f32) {
                            rec.nz_f32[e][idx >> 6] |= (uint64_t(1) << (idx & 63));
                        }
                        bool is_nz_q8 = false;
                        if (!std::isfinite(v) || blk_nonfin) {
                            is_nz_q8 = true;
                        } else if (amax > 0.0f && v != 0.0f) {
                            const float qf = std::round(v / d);
                            if (qf != 0.0f) {
                                is_nz_q8 = true;
                            } else {
                                ++rec.q8_extra_zero_cnt;
                            }
                        }
                        if (is_nz_q8) {
                            rec.nz_q8[e][idx >> 6] |= (uint64_t(1) << (idx & 63));
                            blk_nz_q8 = true;
                        }
                    }
                    if (!blk_nz_f32) {
                        ++rec.blk_all_zero_f32;
                    }
                    if (!blk_nz_q8) {
                        ++rec.blk_all_zero_q8;
                    }
                }
            }
            if (std::fwrite(&rec, sizeof(rec), 1, g_out) != 1) {
                std::abort();
            }
            ++g_written;
            if ((g_written % 280) == 0) {
                std::fflush(g_out);
            }
        }
    }
    return !pass || original(t, false, original_data);
}

extern "C" void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback cb, void * data) {
    static auto set = reinterpret_cast<decltype(&ggml_backend_sched_set_eval_callback)>(
        dlsym(RTLD_NEXT, "ggml_backend_sched_set_eval_callback"));
    original = cb;
    original_data = data;
    set(sched, observe, nullptr);
}
