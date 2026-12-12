#include "moe-pull.h"
#include <cuda_runtime.h>

// One ordered stream owns the directory. A fill cannot evict another rank in this batch.
static __global__ void plan_experts(moe_pull_state * state, int layer, int fixed, int capacity,
        const int32_t * ids, int32_t * slots, int count) {
    __shared__ int selected[256];
    __shared__ int mapping[256];
    const int t = threadIdx.x;
    const int base = layer*256;
    selected[t] = 0;
    mapping[t] = state->slot[base + t];
    __syncthreads();
    for (int i = t; i < count; i += blockDim.x) {
        const unsigned e = ids[i];
        if (e >= 256) __trap();
        atomicExch(&selected[e], 1);
    }
    __syncthreads();
    if (t == 0) {
        int next = state->next;
        int n = 0;
        for (int i = 0; i < (count == 8 ? 8 : 256); ++i) {
            const int e = count == 8 ? ids[i] : i;
            if (!selected[e] || mapping[e] >= 0) continue;
            int victim;
            int previous;
            do {
                victim = next++;
                if (next == capacity) next = fixed;
                previous = state->owner[victim];
            } while (previous >= base && previous < base + 256 && selected[previous - base]);
            if (previous >= 0) state->slot[previous] = -1;
            const int key = base + e;
            state->src[n] = state->host[key];
            state->dst[n++] = victim;
            state->slot[key] = mapping[e] = victim;
            state->owner[victim] = key;
        }
        state->next = next;
        state->count = n;
        if (count == 8) {
            state->decode[layer]++;
            state->misses[layer] += n;
        }
    }
    __syncthreads();
    for (int i = t; i < count; i += blockDim.x) slots[i] = mapping[ids[i]];
}

static __global__ void pull_experts(moe_pull_layer layer) {
    const int n = layer.state->count;
    const int width = layer.vectors[0] + layer.vectors[1] + layer.vectors[2];
    for (int i = blockIdx.x*blockDim.x; i < n*width; i += gridDim.x*blockDim.x) {
        const int miss = i/width;
        int offset = i - miss*width;
        int p = 0;
        if (offset >= layer.vectors[0]) {
            offset -= layer.vectors[0];
            p = 1;
            if (offset >= layer.vectors[1]) {
                offset -= layer.vectors[1];
                p = 2;
            }
        }
        const int stride = layer.vectors[p];
        const auto * src = static_cast<const uint4 *>(layer.host[p]);
        auto * dst = static_cast<uint4 *>(layer.bank[p]);
        const int from = layer.state->src[miss];
        const int to = layer.state->dst[miss];
        dst[to*stride + offset + threadIdx.x] = src[from*stride + offset + threadIdx.x];
    }
}

void moe_pull_launch(ggml_tensor * dst, void * stream, void * userdata) {
    const auto & layer = *static_cast<const moe_pull_layer *>(userdata);
    auto s = static_cast<cudaStream_t>(stream);
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_I32 && ggml_is_contiguous(dst->src[0]));
    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(dst->src[0]) && ggml_nelements(dst) <= INT32_MAX);
    plan_experts<<<1, 256, 0, s>>>(layer.state, layer.layer, layer.fixed, layer.capacity,
            static_cast<const int32_t *>(dst->src[0]->data), static_cast<int32_t *>(dst->data), ggml_nelements(dst));
    pull_experts<<<256, 256, 0, s>>>(layer);
    GGML_ASSERT(cudaGetLastError() == cudaSuccess);
}
