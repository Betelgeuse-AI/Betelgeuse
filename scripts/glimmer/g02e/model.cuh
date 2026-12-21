#pragma once
#include "mt_codec.cuh"
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cuda/custom-dispatch.h"
#include <cstring>
#include <memory>
#include <string>
#include <utility>

const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model);

namespace g02e {
constexpr int chunk_rows = 2048;
constexpr int max_groups = chunk_rows * 78;
constexpr double mib = 1048576.;

// Same 11432 MiB ceiling as G02-C/D; assert actual stored size fits!
constexpr size_t default_capacity = size_t(11432 * mib);

__global__ void rebase(const u32 * src, u32 * dst, int tiles, u32 delta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tiles) dst[i] = src[i] + delta;
}

struct projection {
    int k, rows;
    size_t offset;
    ggml_cuda_custom_dispatch dispatch;
};

static void memory(const char * name) {
    size_t free_b, total_b;
    CU(cudaMemGetInfo(&free_b, &total_b));
    printf("%s used_mib=%.2f free_mib=%.2f\n", name, (total_b - free_b) / mib, free_b / mib);
}

struct residency {
    std::vector<std::unique_ptr<projection>> weights;
    size_t stored = 0;
    size_t logical = 0;
    size_t capacity = default_capacity;
    u32 * device = nullptr;
    ~residency() { if (device) CU(cudaFree(device)); }

    using place_fn = bool (*)(projection &, ggml_tensor &, const u32 *, size_t);

    void load(llama_model * model, bool audit, ggml_cuda_custom_dispatch::callback fn, size_t cap_override = 0, place_fn place = nullptr) {
        if (cap_override) capacity = cap_override;
        init_mt_codec();
        block * raw, * check;
        u32 * scratch, * cursor;
        CU(cudaMalloc(&raw, max_groups * sizeof(block)));
        check = nullptr;
        if (audit) CU(cudaMalloc(&check, max_groups * sizeof(block)));
        else CU(cudaMalloc(&device, capacity));
        CU(cudaMalloc(&scratch, size_t(max_groups / 32) * (1 + MT::hdr_f + 256 + MT::max_words) * 4));
        CU(cudaMalloc(&cursor, 4));
        std::vector<block> copy(audit ? max_groups : 0);
        size_t tested = 0, norms = 0;
        int num = 0;
        for (const auto & item : llama_internal_get_tensor_map(model)) {
            ggml_tensor * t = item.second;
            if (t->type != GGML_TYPE_FQ4_G256) { norms += ggml_nbytes(t); continue; }
            const bool keep = item.first != "token_embd.weight";
            if (!keep && !audit) continue;
            GGML_ASSERT(ggml_is_matrix(t) && ggml_is_contiguous(t) && t->data && !t->extra);
            GGML_ASSERT(ggml_backend_buffer_is_host(t->buffer));
            GGML_ASSERT(t->ne[0] == 6656 || t->ne[0] == 19968 || t->ne[0] == 4096);
            GGML_ASSERT(t->ne[1] > 0 && t->ne[1] <= 202048 && t->ne[1] % 64 == 0);
            auto w = std::make_unique<projection>();
            w->rows = int(t->ne[1]);
            w->k = int(t->ne[0]);
            w->offset = stored / 4;
            size_t begin = stored;
            if (keep) stored += (w->rows / 32) * (w->k / 256) * sizeof(u32);
            for (int i = 0; i < w->rows; i += chunk_rows) {
                int n = std::min(chunk_rows, w->rows - i);
                int count = n * (w->k / 256);
                auto src = static_cast<const block *>(t->data) + i * (w->k / 256);
                size_t bytes = size_t(count) * sizeof(block);
                CU(cudaMemcpy(raw, src, bytes, cudaMemcpyHostToDevice));
                size_t size = encode_mt(raw, scratch, count, cursor, w->k);
                if (audit) {
                    unpack_mt_audit(scratch, check, 0, count, w->k, 0);
                    CU(cudaMemcpy(copy.data(), check, bytes, cudaMemcpyDeviceToHost));
                    if (memcmp(copy.data(), src, bytes)) {
                        fprintf(stderr, "FAIL %s row %d\n", t->name, i);
                        exit(2);
                    }
                    tested += bytes;
                }
                if (keep) {
                    const int tiles = count / 32;
                    size -= tiles * sizeof(u32);
                    if (!audit) {
                        if (stored + size > capacity) {
                            fprintf(stderr, "OOM arena at %s: need %zu > cap %zu\n", t->name, stored + size, capacity);
                            exit(3);
                        }
                        u32 * index = device + w->offset + i / 32 * (w->k / 256);
                        rebase<<<(tiles + 127) / 128, 128>>>(scratch, index, tiles, stored / 4 - w->offset - tiles);
                        CU(cudaMemcpy(device + stored / 4, scratch + tiles, size, cudaMemcpyDeviceToDevice));
                    }
                    stored += size;
                    logical += bytes;
                }
            }
            stored = (stored + 127) & ~size_t(127);
            if (audit) {
                printf("tensor=%s raw=%zu resident=%zu\n", t->name, ggml_nbytes(t), stored - begin);
            } else {
                w->dispatch = {fn, w.get(), true};
                if (place && place(*w, *t, device + w->offset, stored - begin)) {
                    stored = begin;
                    w->dispatch.graph_safe = false;
                }
                t->extra = &w->dispatch;
                t->op_params[0] = 0x47303243;
            }
            ++num;
            weights.push_back(std::move(w));
        }
        CU(cudaFree(raw));
        CU(cudaFree(check));
        CU(cudaFree(scratch));
        CU(cudaFree(cursor));
        printf("codec=MT%d tensors=%d tested=%zu raw=%zu stored=%zu bpw=%.6f norms=%zu resident_mib=%.3f\n",
               TBITS, num, tested, logical, stored, 4.125 * stored / logical, norms, (stored + norms + sizeof(mt_enc) + sizeof(mt_dec)) / mib);
        GGML_ASSERT(num == (audit ? 418 : 417));
    }
};

static llama_model * open_model(const char * path, bool reference, bool populate = true) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    llama_model_tensor_buft_override rules[] = {
        {"^token_embd\\.weight$", ggml_backend_cpu_buffer_type()},
        {"^(output|blk\\.[0-9]+\\.(ffn_(gate|up|down)|attn_(q|k|v|gate|output)))\\.weight$", ggml_backend_cpu_buffer_type()},
        {nullptr, nullptr}
    };
    if (reference) rules[1] = {};
    mp.tensor_buft_overrides = rules;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.moe_direct_io = !populate; // suppress MAP_POPULATE in init_mappings
    mp.n_gpu_layers = reference ? 44 : 53;
    auto * model = llama_model_load_from_file(path, mp);
    GGML_ASSERT(model);
    return model;
}
}
