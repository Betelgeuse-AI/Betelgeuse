#!/usr/bin/env python3
"""Fit per-rank confidence on matched Nano shortcuts. Report aggregates, never routes."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from n26_atlas import BLOCKS, pack, profile

TAP = np.dtype([('time', '<u8'), ('logits', '<f4', 512), ('input', '<f4', 3072)])
PAIR_MB = 3.227648


def top(scores, k):
    ids = np.argpartition(-scores, k - 1, axis=-1)[..., :k]
    order = np.argsort(-np.take_along_axis(scores, ids, axis=-1), axis=-1)
    return np.take_along_axis(ids, order, axis=-1)


def matches(predicted, actual):
    return (predicted[..., None] == actual[..., None, :]).any(-1)


def scores(logits, bias):
    return 1 / (1 + np.exp(-np.clip(logits, -80, 80))) + bias


def read_suffix(trace, reference, tap, steps):
    raw = trace.read_bytes()
    if raw[:4] != b'MCT1' or raw[200:] != reference.read_bytes()[200:]:
        raise ValueError(f'route parity failed: {trace}')
    rows = np.frombuffer(raw, '<i4', offset=200).reshape(-1, 28, 13)[-steps:]
    if len(rows) != steps or not np.all(rows[:, :, 0] == BLOCKS) or not np.all(rows[:, :, 1:3] == 10):
        raise ValueError('incomplete route suffix')
    ids = rows[:, :, 3:]
    if ids.min() < 0 or ids.max() >= 512 or not np.diff(np.sort(ids, axis=-1), axis=-1).all():
        raise ValueError('invalid top ten')
    x = np.memmap(tap, mode='r', dtype=TAP).reshape(-1, 28)[-steps:]
    if len(x) != steps or not np.all(x['time'][:, 1:] > x['time'][:, :-1]):
        raise ValueError('incomplete shortcut capture')
    return ids, x


def replay(worker, root, prior, ids, logits, bias):
    env = {k: v for k, v in os.environ.items() if not k.startswith(('BEL_NEMO_', 'N35_'))}
    env.update(BEL_NEMO_REUSE_EPOCH='1', BEL_NEMO_REUSE_SLOW_PWR='1.5', BEL_NEMO_REUSE_SLOW_HL='128', BEL_NEMO_REUSE_GPU='1')
    head = pack([5500, 0, 0, len(ids)], BLOCKS, prior)
    result = {}
    for mode in ['n25', 'horizon', 'sentinel']:
        ranked = mode == 'sentinel'
        data = bias.tobytes() + pack(np.concatenate((ids, logits.view('<i4')), axis=-1)) if ranked else pack(ids)
        cmd = [worker, root/'n11/fit.bin', mode, '--ranked' if ranked else '--detail']
        reads = int(subprocess.check_output(cmd, input=head + data, env=env).split()[0])
        result[mode] = reads * PAIR_MB / len(ids)
    return result


def screen(path, ids, proposed, confidence):
    # R: monotonic post-plan time, next layer tiers, current fills. I: observed whole-read SQ/CQ times.
    records, timing = [], []
    with path.open() as f:
        for line in f:
            fields = line.split()
            if fields[0] == 'R':
                records.append(fields)
                timing.append([])
            elif fields[0] == 'I' and records and fields[1] == records[-1][1]:
                key, start, end = map(int, fields[2:])
                if not 0 < start <= end:
                    raise ValueError('invalid completion interval')
                timing[-1].append((key, start, end))
            else:
                raise ValueError('orphan completion')
    n = len(ids)
    records = records[-n*28:]
    timing = timing[-n*28:]
    if len(records) != n*28:
        raise ValueError('missing diagnostic steps')
    lead = np.zeros(27)
    traffic = np.zeros((3, 3), dtype=int)
    service = 2e6
    latencies = []
    for i, record in enumerate(records):
        t, l = divmod(i, 28)
        fills = {int(v.split(':')[0]) for v in record[4:] if ':' in v}
        ssd = {int(v.split(':')[0]) for v in record[4:] if v.endswith(':0')}
        if int(record[2]) != BLOCKS[l] or not fills.issubset(ids[t, l]) or ssd != {k % 512 for k, _, _ in timing[i]}:
            raise ValueError('different demand and I/O')
        for key, start, end in timing[i]:
            if key // 512 != l or start < int(record[3]):
                raise ValueError('wrong layer or timestamp')
            latencies.append(end - start)
        if l < 27:
            if len(record[4]) != 512:
                raise ValueError('missing next layer snapshot')
            # The observed interval scores the proposal only. Never select on a future timestamp.
            interval = int(records[i+1][3]) - int(record[3])
            count = 0
            for e, p in zip(proposed[t, l], confidence[t, l]):
                if record[4][e] != '-':
                    continue
                hit = e in ids[t, l+1]
                traffic[0] += (1, int(hit), 0)
                if p >= 0.90:
                    traffic[1] += (1, int(hit), 0)
                    if not ssd and count == 0 and lead[l] >= service:
                        count += 1
                        traffic[2] += (1, int(hit), int(hit and interval >= service))
            lead[l] = 0.875*lead[l] + 0.125*interval
        if timing[i]:
            duration = max(x[2] for x in timing[i]) - min(x[1] for x in timing[i])
            service = 0.9375*service + 0.0625*duration/len(timing[i])
    return dict(fixed=traffic[0, :2].tolist(), confident=traffic[1, :2].tolist(), paced=traffic[2].tolist(),
                reads=len(latencies), observed_us=(np.percentile(latencies, [50, 95])/1000).tolist(),
                wrong_mb=(traffic[2, 0]-traffic[2, 1])*PAIR_MB/n)


def evaluate(d, name, weights, prob, worker, prior):
    short = name in ('code', 'reasoning', 'prose', 'structured')
    steps = 511 if short or name == '1' else 255
    trace = d/f'tap_{name}/{name}.mct' if short else d/f'runs/t{name}/trace'
    ref = d/f'short0/{name}.mct' if short else d/f'runs/b{name}/trace'
    tap = d/f'tap/{name}.f32' if short else d/f'runs/t{name}/rank'
    ids, x = read_suffix(trace, ref, tap, steps)
    w, bias, norm = weights
    logits = x['logits'].copy()
    v = np.sort(scores(logits, bias), axis=-1)
    result = dict(name=name, median_gap=float(np.median(v[:, :, -10]-v[:, :, -11])),
                  logit_readback=float(matches(top(scores(logits, bias), 10), ids).mean()),
                  lead_us=(np.percentile(np.diff(x['time'], axis=1), [10, 50, 90])/1000).tolist())
    if worker and short:
        result['replay_mb'] = replay(worker, d.parent, prior, ids, logits, bias)
    for h, adjust in [(0, False), (1, False), (1, True), (2, True), (4, True)]:
        mat = np.empty((steps, 28-h, 512), 'f')
        for l in range(h, 28):
            inputs = np.ascontiguousarray(x['input'][:, l-h])
            if adjust:
                g = norm[l-h]
                inputs = inputs * np.divide(norm[l], g, out=np.zeros_like(g), where=np.abs(g)>1e-6)
            mat[:, l-h] = inputs @ w[l].T
        raw = scores(mat, bias[h:])
        choose = top(raw, 20)
        ok = matches(choose, ids[:, h:])
        recall = ok[:, :, :10].mean(axis=(0, 2))
        result[f'h{h}' + ('g' if adjust else '')] = [float(recall.mean()), float(ok.mean()*2)]
        if h == 0 and not ok[:, :, :10].all():
            raise ValueError('own gate does not recover original selection')
        if h == 1 and adjust:
            s = np.take_along_axis(raw, choose, axis=-1)
            margin = (s[:, :, :10]-s[:, :, 10:11])/np.maximum(s[:, :, 9:10], .03)
            bins = np.arange(27)[None, :, None]//5*80 + np.arange(10)*8 + np.digitize(margin, [.01, .03, .08, .15, .3, .6, 1.2])
            counts = np.bincount(bins.ravel(), minlength=480)
            hits = np.bincount(bins.ravel(), weights=ok[:, :, :10].ravel(), minlength=480)
            if prob is not None:
                result['ece'] = float(np.abs(hits-counts*prob).sum()/counts.sum())
                result['high'] = [int(hits[prob >= .99].sum()), int(counts[prob >= .99].sum())]
                if (d/f'dd{name}').exists():
                    result['screen'] = screen(d/f'dd{name}', ids, choose[:, :, :10], prob[bins])
    print(json.dumps(result), flush=True)
    return np.array([counts, hits])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--worker', type=Path, help='Optional n26-atlas replay executable')
    args = parser.parse_args()
    root = args.capture.parent
    with np.load(root/'n10b/router_weights.npz') as z:
        if not np.array_equal(z['moe_blocks'], BLOCKS):
            raise ValueError('unexpected router order')
        weights = (z['W'].astype('f'), z['B'].astype('f'), z['pre_exp_norm'].astype('f'))
    prior = profile(root) if args.worker else None
    counts, hits = sum(evaluate(args.capture, name, weights, None, args.worker, prior) for name in ('code', 'reasoning'))
    prob = (hits+1)/(counts+2)
    for name in ('prose', 'structured', '4', '128', '1'):
        evaluate(args.capture, name, weights, prob, args.worker, prior)


if __name__ == '__main__':
    main()
