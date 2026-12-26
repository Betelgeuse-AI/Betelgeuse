// CPU parity and latency probe for Python-owned buffers. Not a server extension.
#include "laplace.h"

extern "C" int laplace_probe(const float * const * buffers, const float * shortcut, const float * attention,
                             const float * drift, int32_t * ids, float * margins, float * logits) {
    using namespace laplace;
    head h = {buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], buffers[5], buffers[6], buffers[7], buffers[8]};
    workspace w;
    hint out[picks];
    const int n = predict(h, shortcut, attention, drift, 1, 3, 7, w, out);
    for (int i = 0; i < n; ++i) {
        ids[i] = out[i].expert;
        margins[i] = out[i].margin;
    }
    if (n) {
        std::copy_n(w.z, experts, logits);
    }
    return n;
}

extern "C" laplace::secant_history * laplace_create() {
    return new laplace::secant_history;
}

extern "C" void laplace_release(laplace::secant_history * history) {
    delete history;
}

extern "C" int laplace_step(laplace::secant_history * history, const float * x, const float * inv,
                            const float * gate, const float * bias, int32_t * ids, float * margins,
                            const float * truth, uint64_t epoch) {
    using namespace laplace;
    workspace w;
    hint out[picks];
    const int n = history->predict(x, inv, gate, bias, epoch, 3, 7, w, out);
    for (int i = 0; i < n; ++i) {
        ids[i] = out[i].expert;
        margins[i] = out[i].margin;
    }
    if (history->observe(epoch + 1, 7, truth) || history->observe(epoch, 8, truth)) {
        return -1;
    }
    return history->observe(epoch, 7, truth) ? n : -1;
}
