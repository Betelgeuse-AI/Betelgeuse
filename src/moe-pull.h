#pragma once

#include "../ggml/src/ggml-cuda/custom-dispatch.h"

struct moe_pull_state {
    int slot[10*256];
    int owner[10*256];
    int host[10*256];
    int next;
    int count;
    int src[256];
    int dst[256];
    uint64_t decode[10];
    uint64_t misses[10];
};

struct moe_pull_layer {
    moe_pull_state * state;
    int layer;
    int fixed;
    int capacity;
    void * bank[3];
    const void * host[3];
    int vectors[3];
};

void moe_pull_launch(ggml_tensor * dst, void * stream, void * userdata);
