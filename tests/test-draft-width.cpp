#include "draft-width.h"

#undef NDEBUG
#include <cassert>

// verify n_rounds drafts, at most n_good tokens of each are accepted
static void run(common_draft_width & dw, int32_t n_good, int32_t n_rounds) {
    for (int32_t i = 0; i < n_rounds; ++i) {
        dw.sent = dw.width;
        dw.accept(std::min(n_good, dw.width));
    }
}

int main() {
    common_draft_width dw;

    // off: the length does not change
    dw.reset(15, 0.0f);
    run(dw, 0, 100);
    assert(dw.width == 15);

    // few accepted: short after 8 rounds, not before
    dw.reset(15, 0.04f);
    run(dw, 1, 7);
    assert(dw.width == 15);
    run(dw, 1, 1);
    assert(dw.width == 4);

    // fully accepted short drafts: long again
    run(dw, 15, 40);
    assert(dw.width == 15);

    // all accepted: stays long
    dw.reset(15, 0.04f);
    run(dw, 15, 100);
    assert(dw.width == 15);

    // a round without a draft is not counted
    dw.reset(15, 0.04f);
    for (int32_t i = 0; i < 100; ++i) {
        dw.accept(0);
    }
    assert(dw.width == 15);

    // the smallest limits never grow
    for (int32_t n_max = 1; n_max <= 3; ++n_max) {
        dw.reset(n_max, 0.04f);
        run(dw, 0, 100);
        assert(dw.width >= 1 && dw.width <= n_max);
    }

    return 0;
}
