#pragma once

#include <cstddef>
#include <cstdint>

// Clean interface for lossless compressed weight storage and fused on-the-fly reconstruction
// (e.g., tile-level rANS / conditional ANS over FQ4_G256 codes, scales, and offsets; arXiv:2606.15789).
// Keeps weights compressed in VRAM/RAM with zero full-tensor decompressed materialization.

struct bel_compressed_tile_index {
    uint32_t n_tiles;       // number of independently decodable row/K tiles
    uint32_t rows_per_tile; // typically 32 (one warp, word-interleaved SoA stream)
    uint32_t n_streams;     // independent rANS streams per row (e.g. 4 for ILP4)
    uint32_t prob_bits;     // CDF precision bits (e.g. 10 or 12)
    uint32_t codec_id;      // 0 = raw fq4_g256, 1 = static rANS, 2 = offset-conditioned rANS
    uint64_t stream_bytes;  // compressed bitstream bytes (excl. metadata/offsets)
    uint64_t meta_bytes;    // scales, offsets, initial states, tile offsets, LUTs
};

struct bel_compressed_weight_desc {
    const void * bitstream;
    const uint32_t * tile_offsets;
    const uint32_t * init_states;
    const void * lut_or_cdf;
    const void * scales;     // fp16 [N, K/256] (or compressed scale stream)
    const void * offsets;    // fp16 [N, K/256] (or compressed offset stream)
    int32_t rows;            // N
    int32_t cols;            // K
    int32_t group_size;      // 256 for Muse Glimmer fractional_q4
    bel_compressed_tile_index idx;
};

class bel_fused_compressed_matmul {
public:
    virtual ~bel_fused_compressed_matmul() = default;
    // Executes y = dequant(W_compressed) @ x_q8_1 without materializing W in global memory.
    virtual bool gemv_q8_1(
        const bel_compressed_weight_desc & w,
        const void * x_q8_1,
        float * y_out,
        void * cuda_stream) = 0;
    // Batched path for prefill / speculative verification (decodes tiles into shared memory / registers).
    virtual bool gemm_tile(
        const bel_compressed_weight_desc & w,
        const void * x,
        int32_t n_tokens,
        float * y_out,
        void * cuda_stream) = 0;
    // Bit-exact verification helper: reconstructs raw packed bytes of a single tile.
    virtual bool verify_tile_roundtrip(
        const bel_compressed_weight_desc & w,
        uint32_t tile_idx,
        void * dst_packed_tile,
        size_t dst_bytes,
        void * cuda_stream) = 0;
};
