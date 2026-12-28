#!/usr/bin/env python3
"""N26: CPU replay of archived Nano traces. Emit aggregate JSONL, never the routes."""

import argparse
import dataclasses
import hashlib
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from export_trace import load_nct1
from n10c_p1_profiles import load_nct1_sessions

L, E, R = 28, 512, 10
MB = 3.342336
BLOCKS = np.array([3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37])
GRID = (2560, 3072, 4096, 4887, 5369, 5530, 5581, 5690, 5784, 6144, 7168, 8192, 9216, 10240, 12288, 14336)


@dataclass
class Case:
    name: str
    x: np.ndarray
    prefix: list[np.ndarray]
    capacity: int
    seeds: int
    prompt: np.ndarray | None = None


def counts(x):
    return np.bincount((x + np.arange(L)[None, :, None] * E).ravel(), minlength=L * E).reshape(L, E)


def profile(root):
    path = root / 'n10b/data/full19.nct1'
    meta, _ = load_nct1(path)
    sessions = load_nct1_sessions(path, path.with_suffix('.manifest.json'))
    train = [s['de_ids'] for s in sessions if s['split'] == 'train']
    if len(sessions) != 19 or len(train) != 12 or not np.array_equal(meta['moe_blocks'], BLOCKS):
        raise ValueError('Expected original N10-B split')
    return counts(np.concatenate(train))


def measured(root, holdout=False, folders=None):
    seen = set()
    if folders is None:
        folders = ['n11/validB'] if holdout else ['n24', 'n25']
    for path in sorted(p for folder in folders for p in (root / folder).rglob('*.mct')):
        name = str(path.relative_to(root).with_suffix(''))
        if name in ('n24/truncated', 'n24/base/reasoning'):
            continue
        if path.stat().st_size > 4 * 1024**2:
            raise ValueError(f'Unexpected trace size: {name}')
        data = path.read_bytes()
        digest = hashlib.sha256(data).digest()
        if digest in seen:
            continue
        seen.add(digest)
        raw = np.frombuffer(data, '<i4')
        if (raw.size < 50 or raw[:4].tolist() != [0x3154434d, 40, 10, 1] or raw[5:7].tolist() != [E, L]
                or not np.array_equal(raw[7:35], BLOCKS) or raw[45] != 2):
            raise ValueError(f'Unexpected MCT1 header: {name}')
        offset = 50

        def read(n, batch):
            nonlocal offset
            size = n * L * (3 + R * batch)
            a = raw[offset:offset + size].reshape(n, L, 3 + R * batch)
            offset += size
            x = a[:, :, 3:].reshape(n, L, batch, R)
            if (not np.all(a[:, :, 0] == BLOCKS) or not np.all(a[:, :, 1:3] == [R, R * batch])
                    or x.min() < 0 or x.max() >= E or np.any(np.diff(np.sort(x, axis=-1), axis=-1) == 0)):
                raise ValueError(f'Bad MCT1 plan: {name}')
            return x

        prefix = [read(1, 2)[0]]
        requests = []
        if holdout:
            for report in json.loads(path.with_name('results.json').read_text())['runs']:
                requests.append(('n11/' + report['name'], report['prompt'], report['steps']))
        else:
            for label in ([path.stem, 'warm'] if path.stem == 'transition' else [path.stem]):
                info = json.loads(path.with_name(label + '.json').read_text())['timing']
                requests.append((name if label != 'warm' else 'warm', info['prompt_n'], info['predicted_n'] - 1))
        for label, n, steps in requests:
            if n < 1 or steps not in (191, 511, 1023):
                raise ValueError(f'Unexpected decode length: {name}')
            if n >= 65536:
                log = path.with_suffix('.log').read_text()
                host, gpu_seed, host_seed = re.findall(r'nemo-transition: .*host_slots=(\d+).*gpu_seeded=(\d+) host_seeded=(\d+)', log)[-1]
                yield Case(name, read(steps, 1)[:, :, 0], [], 1685 + int(host), int(host_seed) + int(gpu_seed))
            else:
                pp = []
                left = n
                while left:
                    if raw.size < offset + 3:
                        raise ValueError(f'Missing prompt: {name}')
                    batch = int(raw[offset + 2]) // R
                    if batch < 1 or batch > min(left, 32):
                        raise ValueError(f'Unexpected prompt width: {name}')
                    pp.append(read(1, batch)[0])
                    left -= batch
                prefix.extend(pp)
                x = read(steps, 1)
                cap = 5369 if n == 1024 else 5690
                yield Case(label, x[:, :, 0], prefix.copy(), cap, 0, np.concatenate(pp, axis=1).transpose(1, 0, 2))
                prefix.extend(x)
        if offset != raw.size:
            raise ValueError(f'Unconsumed MCT1 records: {name}')


def synthetic():
    for seed in range(3, 6):
        # Same histogram and order within each cohort; vary only the length of the cycle.
        rng = np.random.default_rng(27000 + seed)
        bank = rng.permuted(np.tile(np.arange(E), (L, 1)), axis=1)[:, :320].reshape(L, 32, R)
        for distance in [1, 4, 8, 16, 32]:
            order = np.tile(np.arange(32).reshape(-1, distance), (1, 16)).ravel()
            yield Case(f'synth/distance/{distance}/{seed}', bank[:, order].transpose(1, 0, 2), [], 5369, 0)
        for axis, levels in [('support', [160, 224, 320, 512]), ('entropy', [1.5, 1, 0.5, 0]),
                             ('lag', [16, 32, 64, 128, 256]), ('drift', [0, 128, 32, 8])]:
            for level in levels:
                rng = np.random.default_rng(26000 + seed)
                size = int(level) if axis == 'support' else 320
                power = level if axis == 'entropy' else 1.0
                period = int(level) if axis == 'lag' else 512
                chunk = int(level) if axis == 'drift' and level else 512
                logits = -power * np.log(np.arange(1, size + 1))
                base = rng.gumbel(size=(period, L, size)) + logits
                ranks = np.argpartition(-base, R, axis=2)[:, :, :R]
                selected = np.take_along_axis(base, ranks, axis=2)
                ranks = np.take_along_axis(ranks, np.argsort(-selected, axis=2), axis=2)
                x = np.tile(ranks, (512 // period, 1, 1))
                for t in range(0, 512, chunk):
                    perm = rng.permuted(np.tile(np.arange(E), (L, 1)), axis=1)
                    x[t:t + chunk] = perm[np.arange(L)[:, None], x[t:t + chunk]]
                yield Case(f'synth/{axis}/{level}/{seed}', x, [], 5369, 0)


def pack(*arrays):
    return b''.join(np.asarray(a, dtype='<i4').tobytes() for a in arrays)


def replay(worker, fit, prior, case, k, modes):
    t = len(case.x)
    unit = MB / t
    result = dict(name=case.name, steps=t, k=k, distinct=int(np.count_nonzero(counts(case.x))))
    data = pack([k, case.seeds, len(case.prefix), t], BLOCKS, prior)
    data += b''.join(pack([p.shape[1]], p) for p in case.prefix) + pack(case.x)
    for mode in modes:
        env = {key: v for key, v in os.environ.items() if not key.startswith('BEL_NEMO_')}
        if mode != 'n11':
            env['BEL_NEMO_REUSE_EPOCH'] = '1'
        if mode not in ('n11', 'n24'):
            env['BEL_NEMO_REUSE_SLOW_PWR'] = '1.5'
        lines = subprocess.check_output([worker, fit, mode], input=data, env=env).splitlines()
        reads, up, down, reject, early, cold, slots, *by_layer = map(int, lines[0].split())
        result[mode] = reads * unit
        if mode == 'atlas':
            result['usage'] = by_layer[:4]
        by_layer = by_layer[4:]
        if mode in ('atlas', 'n25'):
            result[mode + '_detail'] = dict(
                h2d=up * unit, d2h=down * unit, reject=reject / t, first=early * MB / 127,
                tail=(reads - early) * MB / (t - 127), cold_mb=cold * unit, cold_slots=slots / (t - t // 2),
                occupancy=[v / (t - t // 2) for v in by_layer[:L]], misses=[m * unit for m in by_layer[L:]])
        if mode == 'delivery':
            result['prefetch'] = [list(map(float, line.split())) for line in lines[1:]]
        if mode == 'atlas':
            result['seeds'], *values = map(int, lines[1].split())
            names = ['empty', 'oracle', 'empty10', 'oracle10', 'seed10', 'fixed10', 'gpu10', 'unseen', 'cold', 'lru']
            result.update({key: v * unit for key, v in zip(names, values)})
            result['cuts'] = values[len(names):]
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('worker', type=Path)
    ap.add_argument('--root', type=Path, default=Path.home() / 'bench')
    ap.add_argument('--suite', choices=('archive', 'curves', 'synthetic', 'holdout', 'shuffle', 'delivery', 'seeds'), default='archive')
    ap.add_argument('--match', default='')
    ap.add_argument('--jobs', type=int, choices=range(1, 7), default=4)
    args = ap.parse_args()
    fit = args.root / 'n11/fit.bin'
    if hashlib.sha256(fit.read_bytes()).hexdigest() != '2349f1b9d0cbe34677d22bf79f6da7def08c7b728a5c4aad99c72497d2b3498b':
        raise ValueError('Expected frozen N11R profile')
    prior = profile(args.root)
    cases = synthetic() if args.suite == 'synthetic' else measured(args.root, args.suite == 'holdout')
    with ThreadPoolExecutor(args.jobs) as pool:
        tasks = []
        for case in cases:
            if not re.search(args.match, case.name):
                continue
            if args.suite == 'seeds':
                if not case.prefix and len(case.x) == 1023:
                    for n in [0, case.seeds, case.capacity]:
                        variant = dataclasses.replace(case, seeds=n)
                        tasks.append(pool.submit(replay, args.worker.resolve(), fit, prior, variant, case.capacity, ['atlas', 'n25']))
                continue
            main_case = case.name.startswith(('n24/A/', 'n24/long/', 'n25/val1024/'))
            if args.suite in ('curves', 'shuffle', 'delivery') and not main_case:
                continue
            if args.suite == 'shuffle':
                case.x = np.random.default_rng(26).permutation(case.x, axis=0)
            for k in GRID if args.suite == 'curves' else [case.capacity]:
                modes = ['atlas']
                if args.suite != 'curves':
                    modes += ['n11', 'n24', 'n25']
                    if main_case and args.suite == 'archive':
                        modes += ['lease', 'sample', 'always', 'solo', 'static']
                if args.suite == 'delivery':
                    k -= 1
                    modes = ['delivery']
                tasks.append(pool.submit(replay, args.worker.resolve(), fit, prior, case, k, modes))
        if not tasks:
            ap.error('No matching traces')
        for task in tasks:
            print(json.dumps(task.result()), flush=True)


if __name__ == '__main__':
    main()
