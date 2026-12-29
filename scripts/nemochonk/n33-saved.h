#pragma once

#include "n24-replay.h"

#include <cstdio>

namespace n33 {
static int32_t word(FILE * f) {
    int32_t x;
    if (fread(&x, sizeof(x), 1, f) != 1) {
        throw std::runtime_error("truncated input");
    }
    return x;
}

static void require(bool ok) {
    if (!ok) {
        throw std::runtime_error("invalid Nano checkpoint or continuation input");
    }
}

static void seed(FILE * f, n24_cache & c) {
    require(word(f) == 0x31505845 && word(f) == 1 && !fseek(f, 72, SEEK_SET));
    require(word(f) == 40 && word(f) == 512 && word(f) == gpu_slots && word(f) == 3202);
    require(word(f) == gpu_slots && word(f) == 1590 && !fseek(f, 120 + 40*8, SEEK_SET));
    for (int i = 0; i < gpu_slots + 1590; ++i) {
        const int slot = word(f);
        const int il = word(f);
        const int expert = word(f);
        require(il >= 0 && il < 40 && expert >= 0 && expert < 512 && slot >= 0);
        const int key = il*512 + expert;
        require(c.slots[key] == gpu_slots && c.directory[key] == -1);
        if (i < gpu_slots) {
            require(slot < gpu_slots && c.lru.key_of[slot] < 0);
            c.slots[key] = slot;
            c.lru.key_of[slot] = key;
            c.lru.move(slot, 0);
            ++c.lru.n_filled;
            require(!fseek(f, 28, SEEK_CUR));
        } else {
            require(slot < 3202 && slot < int(c.keys.size()) && c.keys[slot] < 0);
            c.directory[key] = slot;
            c.keys[slot] = key;
            word(f);
        }
    }
    c.free_slots.clear();
    for (int i = int(c.keys.size()) - 1; i >= 0; --i) {
        if (c.keys[i] < 0) {
            c.free_slots.push_back(i);
        }
    }
}

} // namespace n33
