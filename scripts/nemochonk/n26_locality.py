#!/usr/bin/env python3
"""Per-layer and pooled locality diagnostics for the N26 archive. No prompt text or routes in output."""

import argparse
import json
from bisect import bisect_left
from pathlib import Path

import numpy as np

from n26_atlas import E, L, MB, R, counts, measured


def entropy(c):
    p = c / c.sum(axis=-1, keepdims=True)
    return -(p * np.log2(np.maximum(p, 1e-30))).sum(axis=-1)


def js(a, b):
    p = a / a.sum(axis=-1, keepdims=True)
    q = b / b.sum(axis=-1, keepdims=True)
    return entropy(p + q) - (entropy(p) + entropy(q)) / 2


def distances(stream, stride):
    # Stack of last occurrences in increasing time, not a cache simulator.
    last, stack, distance, gap = {}, [], [], []
    for i, key in enumerate(stream.tolist()):
        if key in last:
            j = last[key]
            pos = bisect_left(stack, j)
            distance.append(len(stack) - 1 - pos)
            gap.append(i // stride - j // stride)
            stack.pop(pos)
        stack.append(i)
        last[key] = i
    return np.array(distance), np.array(gap)


def overlap(x, lag):
    n = (x[lag:, :, :, None] == x[:-lag, :, None, :]).sum(axis=(2, 3))
    return n.mean(axis=0) / R, (n * (n - 1)).mean(axis=0) / (R * (R - 1))


def windows(x, w):
    # Equal sized adjacent windows; do not treat a partial tail as a smaller working set.
    a = np.stack([counts(x[i:i + w]) for i in range(0, len(x) - w + 1, w)])
    return (a != 0).sum(axis=2).mean(axis=0), js(a[1:], a[:-1]).mean(axis=0)


def diagnostics(case):
    x = case.x
    t = len(x)
    f = counts(x)
    h = entropy(f)
    other = np.random.default_rng(26).permutation(x, axis=0)
    layer = dict(bits=h, effective=2**h, distinct=np.count_nonzero(f, axis=1))
    for w in [16, 64, 128]:
        layer[f'w{w}'], layer[f'js{w}'] = windows(x, w)
        layer[f'random_w{w}'], layer[f'random_js{w}'] = windows(other, w)
    for lag in [1, 8, 64]:
        layer[f'reuse{lag}'], layer[f'pair{lag}'] = overlap(x, lag)
        layer[f'null{lag}'], layer[f'null_pair{lag}'] = overlap(other, lag)
    if case.prompt is not None:
        prompt = counts(case.prompt)
        layer['prompt_js'] = js(prompt, f)
        layer['not_in_prompt'] = ((prompt == 0) * f).sum(axis=1) / (t * R)
    local = [distances(x[:, i].ravel(), R) for i in range(L)]
    layer['local_p90'] = [np.quantile(d, .9) for d, _ in local]
    layer['gap_p90'] = [np.quantile(g, .9) for _, g in local]
    for k in [128, 160, 192, 224, 256, 320]:
        layer[f'save{k}'] = [np.sum((d >= k) & (d < k + 32)) * MB / t for d, _ in local]
    d, g = distances((x + np.arange(L)[None, :, None] * E).ravel(), L * R)
    result = dict(name=case.name, steps=t, first=int(np.count_nonzero(f)),
                  stack=np.quantile(d, [.5, .9, .99]).tolist(), gap=np.quantile(g, [.5, .9, .99]).tolist(),
                  stack_cdf=[float(np.mean(d < k)) for k in [1685, 4096, 5369, 6144, 8192]],
                  gap_cdf=[float(np.mean(g <= k)) for k in [1, 4, 16, 64, 128]],
                  static_mb=MB * np.sort(f.ravel())[:-case.capacity].sum() / t,
                  layer={key: np.asarray(v).tolist() for key, v in layer.items()})
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path.home() / 'bench')
    args = ap.parse_args()
    for case in measured(args.root):
        print(json.dumps(diagnostics(case)), flush=True)
