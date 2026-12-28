#!/usr/bin/env python3
"""Matched Nano replay. Print counts, MB per decode step and CPU wall time, not routes."""

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

import n26_atlas as atlas


def ranked(path):
    # N30R has a second early-route callback without logits. Never derive demand from logits.
    n = 160 * atlas.L
    if path.stat().st_size != 32 + n * 2 * 4156:
        raise ValueError('Unexpected N30R length')
    raw = np.fromfile(path, dtype='<i4')
    if raw[:6].tolist() != [0x5230334e, 1, 4156, atlas.L, atlas.E, atlas.R]:
        raise ValueError('Unexpected N30R header')
    records = raw[8:].reshape(n, 2, 1039)
    if (not np.array_equal(records[:, :, 1].ravel(), np.arange(n * 2))
            or not np.all(records[:, :, 2:4] == [[1, 1], [0, 0]])
            or not np.all(records[:, :, 0].reshape(-1, atlas.L, 2) == atlas.BLOCKS[:, None])):
        raise ValueError('Misaligned rank records')
    x = records[:, 0, 4:14].reshape(-1, atlas.L, atlas.R)
    logits = records[:, 0, 15:527].view('<f4').reshape(-1, atlas.L, atlas.E)
    if (x.min() < 0 or x.max() >= atlas.E or not np.isfinite(logits).all()
            or np.any(np.diff(np.sort(x), axis=-1) == 0)):
        raise ValueError('Invalid ranks')
    return atlas.Case(path.stem, x, [], 5369, 0), logits


def replay(worker, fit, prior, case, logits, modes):
    t = len(case.x)
    data = atlas.pack([case.capacity, case.seeds, len(case.prefix), t], atlas.BLOCKS, prior)
    data += b''.join(atlas.pack([p.shape[1]], p) for p in case.prefix)
    selected = data + atlas.pack(case.x)
    if logits is not None:
        data += atlas.pack(np.concatenate([case.x, logits.view('<i4')], axis=-1))
    result: dict = dict(name=case.name, k=case.capacity, steps=t, seeds=case.seeds)
    env = {k: v for k, v in os.environ.items() if not k.startswith('BEL_NEMO_')}
    env.update(BEL_NEMO_REUSE_EPOCH='1', BEL_NEMO_REUSE_SLOW_PWR='1.5')
    for mode in modes:
        flag = '--ranked' if logits is not None and mode not in ('atlas', 'n25') else '--detail'
        env['BEL_NEMO_REUSE_NM_ALPHA'] = '4' if flag == '--ranked' else '0'
        cmd = [worker, fit, 'n25' if mode == 'nm' else mode, flag]
        lines = subprocess.check_output(cmd, input=data if flag == '--ranked' else selected, env=env).splitlines()
        reads, up, down, *_ = map(int, lines[0].split())
        first16, first128, compulsory, reread, occupied, ns, *gaps = map(int, lines[1].split())
        result[mode] = dict(mb=reads * atlas.MB / t, reads=reads, compulsory=compulsory, reread=reread,
                            gaps=gaps, first16=first16 * atlas.MB / min(16, t),
                            first128=first128 * atlas.MB / min(128, t),
                            tail=(reads - first128) * atlas.MB / (t - 128) if t > 128 else None,
                            gpu=1 - up / (280 * t), host=(up - reads) / (280 * t), hit=1 - reads / (280 * t),
                            h2d=up * atlas.MB / t, d2h=down * atlas.MB / t, end=occupied, us=ns / t / 1000)
        if mode == 'atlas':
            seed, _, ideal, _, protected, limited, fixed, _, _, cold, _ = map(int, lines[2].split())
            result['initial'] = seed
            result['compulsory'] = cold
            result['min'] = [v * atlas.MB / t for v in (ideal, protected, limited, fixed)]
    if 'min' in result and any(result[m]['mb'] < result['min'][-1] for m in modes):
        raise ValueError('Below matched protected MIN')
    return result


def cases(root, suite):
    if suite == 'rank':
        for name in ('short', '2k_std', '2k_lmpf', 'mean64k', 'rep64k', 'unrel64k'):
            yield ranked(root / 'n30/p0' / (name + '.n30r'))
        return
    if suite == 'holdout':
        for case in atlas.measured(root, holdout=True):
            yield case, None
        return
    for c in atlas.measured(root, folders=['n24', 'n25', 'n30/nm_long']):
        if suite == 'dev':
            if c.name.startswith(('n24/long/', 'n25/p0/', 'n24/A/code')):
                yield c, None
        elif suite == 'capacity':
            if c.name.startswith('n25/val1024/'):
                for k in (4887, 5369, 5501, 5530, 5690, 6012, 7168, 8192):
                    yield dataclasses.replace(c, capacity=k), None
                for seeds in (0, c.seeds + 375, c.capacity):
                    yield dataclasses.replace(c, seeds=seeds), None
        elif c.name.startswith(('n24/A/', 'warm', 'n25/val1024/', 'n30/nm_long/')):
            yield c, None


def live(root, folder, host):
    case, = atlas.measured(root, folders=[folder])
    path = (root / folder).with_suffix('.rank')
    if path.stat().st_size != len(case.x) * atlas.L * atlas.E * 4:
        raise ValueError('Unexpected single-request capture size')
    logits = np.fromfile(path, dtype='<f4').reshape(-1, atlas.L, atlas.E)
    if not np.isfinite(logits).all():
        raise ValueError('Non-finite logits')
    return dataclasses.replace(case, capacity=1685 + host * 16 // 51 - 10), logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worker', type=Path)
    parser.add_argument('--root', type=Path, default=Path.home() / 'bench')
    parser.add_argument('--live', help='One private 512-output N24 folder relative to root, plus adjacent .rank file')
    parser.add_argument('--host', type=int, default=10240)
    parser.add_argument('--suite', choices=('dev', 'archive', 'rank', 'holdout', 'capacity', 'slabs'), default='archive')
    args = parser.parse_args()
    if args.live and (args.suite != 'archive' or not 1664 <= args.host <= 12800):
        parser.error('--live needs a single request and a supported host size in MiB')
    fit = args.root / 'n11/fit.bin'
    if hashlib.sha256(fit.read_bytes()).hexdigest() != '2349f1b9d0cbe34677d22bf79f6da7def08c7b728a5c4aad99c72497d2b3498b':
        raise ValueError('Expected frozen N11R profile')
    prior = atlas.profile(args.root)
    inputs = [live(args.root, args.live, args.host)] if args.live else cases(args.root, args.suite)
    for case, logits in inputs:
        order = prior
        if args.suite == 'slabs':
            if not case.name.startswith('n25/val1024/'):
                continue
            # Preserve the existing seed order. Append only disjoint pairs in the last twelve NSS slabs.
            order = prior.copy().ravel()
            selected = np.argsort(-order, kind='stable')[:case.seeds]
            order[selected] += 200000
            order[-384:] += (order[-384:] < 200000) * 100000
            case = dataclasses.replace(case, seeds=int(np.count_nonzero(order >= 100000)))
        modes = ['atlas', 'n25', 'sample', 'horizon']
        if logits is not None:
            modes.insert(2, 'nm')
        row = replay(args.worker.resolve(), fit, order, case, logits, modes)
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
