// Based on the SoloSpec mask tests in ggml-org/llama.cpp PR 35316.
#include "llama-batch.h"
#include <cstdio>
#include <cstdlib>

static void check(bool value) {
    if (!value) std::abort();
}

int main() {
    check(!llama_solo_layout::valid(0) && !llama_solo_layout::valid(65536));
    for (int width = 1; width <= 15; ++width) {
        for (bool draft_only : {false, true}) {
            llama_solo_layout s{width, nullptr, draft_only};
            check(s.rows() == (draft_only ? width+1 : 3*width+2));
            for (int row = 0; row < s.rows(); ++row) {
                const bool target = !draft_only && row <= width;
                const int qpos = target || draft_only ? row : row-width;
                check(s.logical(row) == qpos);
                for (int j = -2050; j < s.rows(); ++j) {
                    const int kpos = j <= width || draft_only ? j : j-width;
                    check(s.visible(row, j, 0) == (!target || j <= row));
                    check(s.visible(row, j, 2048) == ((!target || j <= row) && kpos >= qpos-2047));
                }
            }
            if (!draft_only) {
                for (int a = 0; a <= width; ++a) {
                    const int first = width+2+a;
                    check(first > width && first+width <= s.rows() && s.logical(first) == 2+a);
                }
            }
        }
    }
    puts("SoloSpec logical positions, global/SWA masks and acceptance offsets passed (widths 1..15)");
}
