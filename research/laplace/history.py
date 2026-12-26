"""Causal history controls before and after the current input token is known."""

from collections import Counter, defaultdict

import numpy as np

from corpus import requests
from experiment import arguments
from replay import calibrate, hints, report, trace


def historical(r, steps, before, min_count, tau):
    freq = defaultdict(Counter)
    count = Counter()
    jobs = [[] for _ in steps]
    prev = None

    def observe(token, routes):
        nonlocal prev
        key = prev if before else token
        if key is not None:
            count[key] += 1
            freq[key].update((m, int(e)) for m, layer in enumerate(routes[:6]) for e in layer)
        prev = token

    for row in r.prompt:
        observe(int(row['token_id'][0]), row['ids'])
    for t, (token, ids) in enumerate(zip(r.ds.token_ids[r.index], r.ids)):
        # Before sampling, only the predecessor is visible. After sampling, allow no head/sampler credit.
        key = prev if before else token
        source = 28*t - int(before)
        if source >= 0 and count[key] >= min_count:
            options = [(-n, m, e) for (m, e), n in freq[key].items() if n >= tau * count[key]
                       and 28*t + m > source and steps[source].absent[m, e]]
            for _, m, e in sorted(options)[:6]:
                jobs[source].append((28*t + m, e, .01))
        observe(token, ids)
    return jobs


def main():
    args = arguments().parse_args()
    held = [r for r in requests(args.bench) if r.split.startswith(args.split)]
    windows, waits = calibrate(args.bench / 'n15/p1_base_strict')
    steps = [trace(r, windows, 1745, 3918) for r in held]
    cuts = np.cumsum([0] + [len(r.index) for r in held])
    carry = sum((r.ids[1:, :, :, None] == r.ids[:-1, :, None, :]).any(axis=-1).sum() for r in held)
    print('prior route recall', carry / ((cuts[-1] - len(held))*280))
    print('method ms/t hints/t issued/t precision cold_recall ready_recall demand_MB/t useful_MB/t waste_MB/t total_MB/t lead_p10_ms lead_median_ms')
    for before in (True, False):
        for min_count, tau in ((1, .5), (2, .8)):
            batches = [historical(r, s, before, min_count, tau) for r, s in zip(held, steps)]
            report(f'pre={before}_n={min_count}', steps, batches, waits)
    for h in (2, 3):
        with np.load(args.out / f'{args.split}_h{h}.npz') as data:
            for method, tau in (('secant', .50), ('secant', .75), ('n10r', .50)):
                if method + '_id' not in data:
                    continue
                ids = data[method + '_id']
                values = data[method + ('_score' if method == 'n10r' else '_margin')]
                if method == 'n10r':
                    values[:, :6-h] = -1
                batches = []
                for r, s, a, b in zip(held, steps, cuts[:-1], cuts[1:]):
                    fresh = hints(s, (ids[a:b], values[a:b]), h, tau, 4 if method == 'n10r' else 2, .50)
                    lexical = [historical(r, s, pre, 2, .8) for pre in (True, False)]
                    batches.append([p + q + j for p, q, j in zip(*lexical, fresh)])
                report(f'combo_{method}_h{h}_{tau}', steps, batches, waits)


if __name__ == '__main__':
    main()
