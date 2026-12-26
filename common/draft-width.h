#pragma once

#include <algorithm>
#include <cstdint>

// Picks how many draft tokens to verify per round from how many were accepted lately: long drafts pay off in code, short ones in prose.
// cost: time to verify one more token, as a fraction of a round without a draft (0 = off)
struct common_draft_width {
    float   cost  = 0.0f;
    int32_t n_max = 0;
    int32_t width = 0;
    int32_t sent  = 0; // length of the draft being verified
    int32_t stay  = 0; // rounds since the last change
    double  acc   = 0.0;
    double  rej   = 0.0;

    void reset(int32_t n, float c) {
        *this = {};
        cost  = c;
        n_max = width = n;
    }

    // expected tokens per unit of time when each draft token is accepted with probability p
    double rate(double p, int32_t w) const {
        double tokens = 1.0;
        double reach  = 1.0;
        for (int32_t i = 0; i < w; ++i) {
            reach  *= p;
            tokens += reach;
        }
        return tokens / (1.0 + cost * w);
    }

    void accept(int32_t n_accepted) {
        if (cost <= 0.0f || sent == 0) {
            return;
        }
        // a fully accepted draft counts no rejection, so short drafts do not bias p
        n_accepted = std::min(n_accepted, sent);
        acc  = 0.95 * acc + n_accepted;
        rej  = 0.95 * rej + (n_accepted < sent);
        sent = 0;
        if (++stay < 8) {
            return;
        }
        // acceptance comes in bursts, which this estimate misses and long drafts use: go short only for a clear gain
        const double  p     = (acc + 0.5) / (acc + rej + 1.0);
        const int32_t brief = n_max / 4 + 1;
        const int32_t next  = rate(p, brief) > 1.15 * rate(p, n_max) ? brief : n_max;
        if (next != width) {
            width = next;
            stay  = 0;
        }
    }
};
