#pragma once

#include <cstddef>
#include <cstdint>

// Private Nano pager layout. Codes remain native; exponents use unsigned differences.
struct ggml_cuda_n29 {
    static constexpr size_t codes = 4096 * 768 / 2;
    static constexpr size_t up = codes + 4096 * 7;
    static constexpr size_t down = codes + 3072 * 17;
    static constexpr size_t pair = up + down;

    using convert = void (*)(void * raw_up, void * raw_down, void * packed, void * stream);
    convert pack;
    convert unpack;
    bool (*bind)(void * bank, const uint8_t ** device_slots, void * compact_up);
    convert pack_rows;
    convert unpack_rows;
};
