#!/usr/bin/env python3
"""N29: aggregate reuse masks and compare equal-budget contiguous fills. Never print routes."""
import argparse
import json
from pathlib import Path

import numpy as np

from n26_atlas import measured, profile, replay, BLOCKS
from n27_analyze_p0 import load_n27a

NATIVE = 3342336
UP = 4096 * (384 + 7)
SCALES = 3072 * 17
PAIR = UP + SCALES + 4096 * 384
GPU = 1685


def capacity(mib, stride):
    return GPU + (mib * 2**20 - 10 * NATIVE) // stride


def masks(path):
    r = load_n27a(path)
    if (len(r) % 28 or not np.all(r['il'].reshape(-1, 28) == BLOCKS)
            or r['expert_ids'].min() < 0 or r['expert_ids'].max() >= 512
            or r['nonfinite_cnt'].any() or r['d_nonfinite_cnt'].any()):
        raise ValueError(f'Invalid capture: {path}')
    keys = (r['il'][:, None] * 512 + r['expert_ids']).ravel()
    nz = r['nz_q8'].reshape(-1, 64)
    budget = (12800 if path.stem not in ('64k', '128k') else 11776) * 2**20 - 10 * NATIVE + GPU * NATIVE
    visits = {}
    for key, mask in zip(keys, nz):
        visits.setdefault(key, []).append(int.from_bytes(mask, 'little'))
    for w in (1, 2, 4, 8, 16, 32, 64):
        n = union = missing = fallback = active = 0
        for v in visits.values():
            if len(v) <= w:
                continue
            held = 0
            for i, x in enumerate(v):
                if i >= w:
                    n += 1
                    union += held.bit_count()
                    active += x.bit_count()
                    new = (x & ~held).bit_count()
                    fallback += new != 0
                    missing += new
                    if i + 1 == len(v):
                        break
                    held = 0
                    for prev in v[i-w+1:i]:
                        held |= prev
                held |= x
        if n:
            # Optimistic: charge one presence bitmap, but no allocator, indexing or history.
            footprint = UP + SCALES + 512 + 384 * union / n
            yield dict(case=path.stem, visits=w, samples=n, union=union/n/4096, missing=missing/n,
                       omitted=missing/active, fallback=fallback/n, partial_slots=int(budget/footprint),
                       down_refill_mb_t=fallback * (NATIVE/2) / (len(r)/28) / 1e6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'bench')
    parser.add_argument('--worker', type=Path, help='N26 worker; omit to run the N27A analysis instead')
    args = parser.parse_args()
    if not args.worker:
        for name in ('code', 'reasoning', 'prose', 'structured', '64k', '128k'):
            for row in masks(args.root / 'n27/act' / (name + '.n27a')):
                print(json.dumps(row), flush=True)
        return
    prior = profile(args.root)
    for case in measured(args.root):
        if not case.name.startswith(('n24/A/', 'n25/val1024/')) or (case.prefix and len(case.x) != 511):
            continue
        for size in (NATIVE, PAIR):
            k = capacity(12800 if case.prefix else 11776, size)
            r = replay(args.worker.resolve(), args.root / 'n11/fit.bin', prior, case, k, ['n25'])
            print(json.dumps(dict(case=case.name, k=k, seeds=case.seeds, unique=sum(r['n25_detail']['occupancy']),
                                  fills=round(r['n25']*len(case.x)*1e6/NATIVE), mb_t=r['n25'])), flush=True)


if __name__ == '__main__':
    main()
