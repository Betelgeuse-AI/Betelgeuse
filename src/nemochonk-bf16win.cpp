#include "nemochonk-bf16win.h"

#include <algorithm>
#include <cstring>

namespace {

int column(int i, bool paired) {
    return paired ? (i / 64) * 64 + (i % 32) * 2 + (i / 32) % 2 : i;
}

uint16_t bf16_word(const uint8_t * raw, const uint8_t * escapes, uint32_t base,
                   unsigned code, unsigned esc_pos, int64_t idx) {
    const unsigned e = code == 7 ? escapes[esc_pos] : base + code;
    const unsigned sm = raw[idx];
    (void) esc_pos;
    return (uint16_t) (((sm & 128) << 8) | (e << 7) | (sm & 127));
}

} // namespace

bool nemo_bf16win_encode(const uint16_t * data, int64_t rows, int64_t cols, nemo_bf16win_packed & out, bool paired, bool c42, bool row_base) {
    if (data == nullptr || rows <= 0 || cols <= 0) {
        return false;
    }
    out = {};
    out.rows   = rows;
    out.cols   = cols;
    out.padded = ((cols + 255) / 256) * 256;

    out.paired   = paired;
    const bool is_768 = c42 && paired && out.padded == cols && cols == 768;
    out.c42      = c42 && paired && out.padded == cols && (cols % 512 == 0 || is_768);
    out.row_base = row_base && out.c42;
    const int64_t total = rows * out.padded;
    std::vector<uint8_t> r_bases;
    uint64_t est_best = 0;
    if (out.row_base) {
        r_bases.resize((size_t) rows, 0);
        for (int64_t r = 0; r < rows; ++r) {
            uint32_t rh[256] = {};
            const uint16_t * rp = data + r * cols;
            for (int64_t c = 0; c < cols; ++c) {
                rh[(rp[c] >> 7) & 255]++;
            }
            uint32_t rbest = 0;
            unsigned rb = 0;
            for (unsigned b = 0; b <= 249; ++b) {
                uint32_t sc = 0;
                for (int i = 0; i < 7; ++i) sc += rh[b + i];
                if (sc > rbest) { rbest = sc; rb = b; }
            }
            r_bases[(size_t) r] = (uint8_t) rb;
            est_best += rbest;
        }
        out.base = r_bases[0];
    } else {
        uint32_t hist[256] = {};
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                hist[(data[r * cols + c] >> 7) & 255]++;
            }
        }
        uint32_t best = 0;
        for (unsigned b = 0; b <= 249; ++b) {
            uint32_t score = 0;
            for (int i = 0; i < 7; ++i) {
                score += hist[b + i];
            }
            if (score > best) {
                best = score;
                out.base = b;
            }
        }
        est_best = best;
    }

    out.raw.assign((size_t) total, 0);
    out.codes.assign((size_t) (total / 8 * 3), 0);
    out.offsets.assign((size_t) (total / 256), 0);
    out.escapes.clear();
    out.escapes.reserve((size_t) ((uint64_t) total - est_best) + (out.row_base ? (size_t) rows : 0));

    for (int64_t blk = 0; blk < total / 256; ++blk) {
        const int64_t row = blk / (out.padded / 256);
        const int64_t col0 = (blk % (out.padded / 256)) * 256;
        const unsigned cur_base = out.row_base ? (unsigned) r_bases[(size_t) row] : out.base;
        out.offsets[(size_t) blk] = (uint32_t) out.escapes.size();
        uint32_t bits[32] = {};
        for (int i = 0; i < 256; ++i) {
            const int64_t c = col0 + column(i, paired);
            const uint16_t v = c < cols ? data[row * cols + c] : (uint16_t) 0;
            const int64_t idx = blk * 256 + i;
            out.raw[(size_t) idx] = (uint8_t) ((v & 127) | ((v >> 8) & 128));
            const unsigned e = (v >> 7) & 255;
            unsigned code = e - cur_base;
            if (code >= 7) {
                code = 7;
                out.escapes.push_back((uint8_t) e);
            }
            bits[i % 32] |= code << (3 * (i / 32));
        }
        for (int j = 0; j < 96; ++j) {
            out.codes[(size_t) blk * 96 + j] = (uint8_t) (bits[j % 32] >> (8 * (j / 32)));
        }
    }
    out.esc_data_bytes = (uint32_t) out.escapes.size();
    if (out.row_base) {
        out.escapes.insert(out.escapes.end(), r_bases.begin(), r_bases.end());
    }
    if (out.c42 && cols == 768) {
        const size_t nrows = (size_t) rows;
        std::vector<uint8_t> raw_768(out.raw.size());
        std::vector<uint8_t> codes_768(out.codes.size());
        uint32_t * c4a = reinterpret_cast<uint32_t *>(codes_768.data());
        uint32_t * c4b = reinterpret_cast<uint32_t *>(codes_768.data() + nrows * 32 * sizeof(uint32_t));
        uint8_t  * c1c = codes_768.data() + nrows * 32 * 2 * sizeof(uint32_t);
        for (size_t r = 0; r < nrows; ++r) {
            for (size_t b = 0; b < 3; ++b) {
                const size_t blk = r * 3 + b;
                for (int lane = 0; lane < 32; ++lane) {
                    uint8_t * dst_r = raw_768.data() + (blk * 32 + (size_t) lane) * 8;
                    for (int i = 0; i < 8; ++i) {
                        dst_r[i] = out.raw[blk * 256 + (size_t) (32 * i + lane)];
                    }
                }
            }
            const uint8_t * cp0 = out.codes.data() + (r * 3 + 0) * 96;
            const uint8_t * cp1 = out.codes.data() + (r * 3 + 1) * 96;
            const uint8_t * cp2 = out.codes.data() + (r * 3 + 2) * 96;
            for (int lane = 0; lane < 32; ++lane) {
                const uint32_t w0 = cp0[lane] | (cp0[lane + 32] << 8) | (cp0[lane + 64] << 16);
                const uint32_t w1 = cp1[lane] | (cp1[lane + 32] << 8) | (cp1[lane + 64] << 16);
                const uint32_t w2 = cp2[lane] | (cp2[lane + 32] << 8) | (cp2[lane + 64] << 16);
                const size_t idx = r * 32 + (size_t) lane;
                c4a[idx] = w0 | ((w1 & 0xffu) << 24);
                c4b[idx] = (w1 >> 8) | ((w2 & 0xffffu) << 16);
                c1c[idx] = (uint8_t) (w2 >> 16);
            }
        }
        out.raw.swap(raw_768);
        out.codes.swap(codes_768);
    } else if (out.c42) {
        const size_t nb = (size_t) (total / 256);
        const size_t np = nb / 2;
        std::vector<uint8_t> raw_v2(out.raw.size());
        std::vector<uint8_t> codes_c42(out.codes.size());
        uint32_t * c4 = reinterpret_cast<uint32_t *>(codes_c42.data());
        uint16_t * c2 = reinterpret_cast<uint16_t *>(codes_c42.data() + np * 32 * sizeof(uint32_t));
        for (size_t p = 0; p < np; ++p) {
            const size_t b0 = 2 * p;
            const size_t b1 = 2 * p + 1;
            const uint8_t * cp0 = out.codes.data() + b0 * 96;
            const uint8_t * cp1 = out.codes.data() + b1 * 96;
            for (int lane = 0; lane < 32; ++lane) {
                uint8_t * dst_r = raw_v2.data() + (p * 32 + lane) * 16;
                for (int i = 0; i < 8; ++i) {
                    dst_r[i]     = out.raw[b0 * 256 + 32 * i + lane];
                    dst_r[i + 8] = out.raw[b1 * 256 + 32 * i + lane];
                }
                const uint32_t w0 = cp0[lane] | (cp0[lane + 32] << 8) | (cp0[lane + 64] << 16);
                const uint32_t w1 = cp1[lane] | (cp1[lane + 32] << 8) | (cp1[lane + 64] << 16);
                c4[p * 32 + lane] = w0 | ((w1 & 255u) << 24);
                c2[p * 32 + lane] = (uint16_t) (w1 >> 8);
            }
        }
        out.raw.swap(raw_v2);
        out.codes.swap(codes_c42);
    }
    return true;
}

void nemo_bf16win_decode(const nemo_bf16win_packed & p, uint16_t * out) {
    const int64_t blocks_per_row = p.padded / 256;
    const size_t np = (size_t) (p.n_blocks() / 2);
    const uint32_t * c4 = p.c42 ? reinterpret_cast<const uint32_t *>(p.codes.data()) : nullptr;
    const uint16_t * c2 = p.c42 ? reinterpret_cast<const uint16_t *>(p.codes.data() + np * 32 * sizeof(uint32_t)) : nullptr;
    // straightforward per-element decode (correctness reference)
    for (int64_t row = 0; row < p.rows; ++row) {
        const uint32_t cur_base = p.row_base ? (uint32_t) p.escapes[p.esc_data_bytes + (size_t) row] : p.base;
        uint32_t esc_cursor = p.offsets[(size_t) (row * blocks_per_row)];
        for (int64_t blk_rel = 0; blk_rel < blocks_per_row; ++blk_rel) {
            const int64_t blk = row * blocks_per_row + blk_rel;
            if (blk_rel > 0) {
                esc_cursor = p.offsets[(size_t) blk];
            }
            uint32_t words[32];
            if (p.c42 && p.cols == 768) {
                const size_t nrows = (size_t) p.rows;
                const uint32_t * c4a = reinterpret_cast<const uint32_t *>(p.codes.data());
                const uint32_t * c4b = reinterpret_cast<const uint32_t *>(p.codes.data() + nrows * 32 * sizeof(uint32_t));
                const uint8_t  * c1c = p.codes.data() + nrows * 32 * 2 * sizeof(uint32_t);
                for (int w = 0; w < 32; ++w) {
                    const size_t idx = (size_t) row * 32 + (size_t) w;
                    const uint32_t a = c4a[idx], b = c4b[idx], c = c1c[idx];
                    words[w] = blk_rel == 0 ? (a & 0x00ffffffu)
                             : blk_rel == 1 ? ((a >> 24) | ((b & 0xffffu) << 8))
                             : ((b >> 16) | (c << 16));
                }
            } else if (p.c42) {
                const size_t pair = (size_t) blk / 2;
                const int b = (int) (blk & 1);
                for (int w = 0; w < 32; ++w) {
                    const uint32_t lo = c4[pair * 32 + w];
                    const uint32_t hi = c2[pair * 32 + w];
                    words[w] = b ? ((lo >> 24) | (hi << 8)) : (lo & 0x00ffffffu);
                }
            } else {
                const uint8_t * cp = &p.codes[(size_t) blk * 96];
                // byte j holds bits[j%32] >> 8*(j/32); code for element i is in word bits[i%32] at bit 3*(i/32)
                for (int w = 0; w < 32; ++w) {
                    words[w] = cp[w] | (cp[w + 32] << 8) | (cp[w + 64] << 16);
                }
            }
            for (int i = 0; i < 256; ++i) {
                const int64_t c = blk_rel * 256 + column(i, p.paired);
                const unsigned code = (words[i % 32] >> (3 * (i / 32))) & 7;
                const int64_t idx = (p.c42 && p.cols == 768)
                    ? blk * 256 + (i % 32) * 8 + (i / 32)
                    : p.c42
                    ? (blk / 2) * 512 + (i % 32) * 16 + (blk & 1) * 8 + (i / 32)
                    : blk * 256 + i;
                if (code == 7) {
                    if (c < p.cols) {
                        out[row * p.cols + c] = bf16_word(p.raw.data(), p.escapes.data(), cur_base, code, esc_cursor, idx);
                    }
                    esc_cursor++;
                } else if (c < p.cols) {
                    out[row * p.cols + c] = bf16_word(p.raw.data(), p.escapes.data(), cur_base, code, 0, idx);
                }
            }
        }
    }
}

bool nemo_bf16win_probe(const uint16_t * data, int64_t rows, int64_t cols, nemo_bf16win_info & out, bool allow_row_base) {
    if (data == nullptr || rows <= 0 || cols <= 0) {
        return false;
    }
    out = {};
    out.rows   = rows;
    out.cols   = cols;
    out.padded = ((cols + 255) / 256) * 256;

    uint32_t hist[256] = {};
    uint64_t row_best_sum = 0;
    uint32_t first_rb = 0;
    for (int64_t r = 0; r < rows; ++r) {
        const uint16_t * rp = data + r * cols;
        if (allow_row_base) {
            uint32_t rh[256] = {};
            for (int64_t c = 0; c < cols; ++c) {
                const unsigned e = (rp[c] >> 7) & 255;
                hist[e]++;
                rh[e]++;
            }
            uint32_t rbest = 0;
            unsigned rb = 0;
            for (unsigned b = 0; b <= 249; ++b) {
                uint32_t sc = 0;
                for (int i = 0; i < 7; ++i) sc += rh[b + i];
                if (sc > rbest) { rbest = sc; rb = b; }
            }
            row_best_sum += rbest;
            if (r == 0) first_rb = rb;
        } else {
            for (int64_t c = 0; c < cols; ++c) {
                hist[(rp[c] >> 7) & 255]++;
            }
        }
    }
    uint32_t best = 0;
    for (unsigned b = 0; b <= 249; ++b) {
        uint32_t score = 0;
        for (int i = 0; i < 7; ++i) {
            score += hist[b + i];
        }
        if (score > best) {
            best = score;
            out.base = b;
        }
    }
    const uint64_t data_escapes = (uint64_t) (rows * cols) - (uint64_t) best;
    const uint64_t pad_elems    = (uint64_t) rows * (uint64_t) (out.padded - cols);
    // padding elements are encoded as exponent 0, which escapes whenever base > 0
    const uint64_t pad_escapes  = out.base > 0 ? pad_elems : 0;
    const uint64_t glob_total   = data_escapes + pad_escapes;
    if (allow_row_base && out.padded == cols) {
        const uint64_t row_esc_data = (uint64_t) (rows * cols) - row_best_sum;
        const uint64_t row_total    = row_esc_data + (uint64_t) rows;
        if (row_total + (uint64_t) rows * 4 < glob_total) { // use row7 only when strictly smaller
            out.row_base = true;
            out.base = first_rb;
            out.esc_data_bytes = row_esc_data;
            out.escapes = row_total;
            return true;
        }
    }
    out.esc_data_bytes = glob_total;
    out.escapes = glob_total;
    return true;
}

bool nemo_bf16win_verify(const nemo_bf16win_packed & p, const uint16_t * data) {
    const int64_t blocks_per_row = p.padded / 256;
    std::vector<uint16_t> row_buf((size_t) p.cols);
    const size_t np = (size_t) (p.n_blocks() / 2);
    const uint32_t * c4 = p.c42 ? reinterpret_cast<const uint32_t *>(p.codes.data()) : nullptr;
    const uint16_t * c2 = p.c42 ? reinterpret_cast<const uint16_t *>(p.codes.data() + np * 32 * sizeof(uint32_t)) : nullptr;
    for (int64_t row = 0; row < p.rows; ++row) {
        const uint32_t cur_base = p.row_base ? (uint32_t) p.escapes[p.esc_data_bytes + (size_t) row] : p.base;
        uint32_t words[32];
        for (int64_t blk_rel = 0; blk_rel < blocks_per_row; ++blk_rel) {
            const int64_t blk = row * blocks_per_row + blk_rel;
            uint32_t esc_cursor = p.offsets[(size_t) blk];
            if (p.c42 && p.cols == 768) {
                const size_t nrows = (size_t) p.rows;
                const uint32_t * c4a = reinterpret_cast<const uint32_t *>(p.codes.data());
                const uint32_t * c4b = reinterpret_cast<const uint32_t *>(p.codes.data() + nrows * 32 * sizeof(uint32_t));
                const uint8_t  * c1c = p.codes.data() + nrows * 32 * 2 * sizeof(uint32_t);
                for (int w = 0; w < 32; ++w) {
                    const size_t idx = (size_t) row * 32 + (size_t) w;
                    const uint32_t a = c4a[idx], b = c4b[idx], c = c1c[idx];
                    words[w] = blk_rel == 0 ? (a & 0x00ffffffu)
                             : blk_rel == 1 ? ((a >> 24) | ((b & 0xffffu) << 8))
                             : ((b >> 16) | (c << 16));
                }
            } else if (p.c42) {
                const size_t pair = (size_t) blk / 2;
                const int b = (int) (blk & 1);
                for (int w = 0; w < 32; ++w) {
                    const uint32_t lo = c4[pair * 32 + w];
                    const uint32_t hi = c2[pair * 32 + w];
                    words[w] = b ? ((lo >> 24) | (hi << 8)) : (lo & 0x00ffffffu);
                }
            } else {
                const uint8_t * cp = &p.codes[(size_t) blk * 96];
                for (int w = 0; w < 32; ++w) {
                    words[w] = cp[w] | (cp[w + 32] << 8) | (cp[w + 64] << 16);
                }
            }
            for (int i = 0; i < 256; ++i) {
                const int64_t c = blk_rel * 256 + column(i, p.paired);
                const unsigned code = (words[i % 32] >> (3 * (i / 32))) & 7;
                const int64_t idx = (p.c42 && p.cols == 768)
                    ? blk * 256 + (i % 32) * 8 + (i / 32)
                    : p.c42
                    ? (blk / 2) * 512 + (i % 32) * 16 + (blk & 1) * 8 + (i / 32)
                    : blk * 256 + i;
                if (code == 7) {
                    if (c < p.cols) {
                        row_buf[(size_t) c] = bf16_word(p.raw.data(), p.escapes.data(), cur_base, code, esc_cursor, idx);
                    }
                    esc_cursor++;
                } else if (c < p.cols) {
                    row_buf[(size_t) c] = bf16_word(p.raw.data(), p.escapes.data(), cur_base, code, 0, idx);
                }
            }
        }
        if (std::memcmp(row_buf.data(), data + row * p.cols, (size_t) p.cols * sizeof(uint16_t)) != 0) {
            return false;
        }
    }
    return true;
}
