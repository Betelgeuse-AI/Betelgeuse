"""Protected farthest-next-use replay of whole pairs and full NB35 projections."""
import argparse
import heapq
import struct
from pathlib import Path

LAYERS = (3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37)
KEYS = len(LAYERS) * 512
UP = 4096 * 391
DOWN = 4096 * 397
PAIR = UP + DOWN
RECORD = struct.Struct('<13i')


def load(trace, steps, masks, skip_tail=0):
    size = len(LAYERS) * RECORD.size
    length = trace.stat().st_size - 200
    if not 1 <= steps <= 8192 or length % size or skip_tail < 0 or length < (steps + skip_tail) * size:
        raise ValueError('Expected a complete single-token MCT1 suffix')
    with trace.open('rb') as src:
        if src.read(4) != b'MCT1':
            raise ValueError('Expected MCT1')
        src.seek(-(steps + skip_tail) * size, 2)
        rows = []
        for t, (il, k, n, *ids) in enumerate(RECORD.iter_unpack(src.read(steps * size))):
            layer = t % len(LAYERS)
            if (il, k, n) != (LAYERS[layer], 10, 10) or len(set(ids)) != 10 or min(ids) < 0 or max(ids) >= 512:
                raise ValueError(f'Invalid route at lookup {t}')
            rows.append([layer * 512 + i for i in ids])
    seed = set()
    if masks:
        if masks.stat().st_size != length // size * KEYS:
            raise ValueError('Seed count does not match trace')
        with masks.open('rb') as src:
            src.seek(-(steps + skip_tail) * KEYS, 2)
            mask = src.read(KEYS)
        if len(mask) != KEYS or max(mask) > 1:
            raise ValueError('Invalid residency mask')
        seed = {i for i, bit in enumerate(mask) if bit}
    return rows, seed


def replay(rows, seed, capacity, units):
    # One queue item per projection. Protect all ten ranks until the join.
    future = [len(rows)] * KEYS
    following = []
    for t in reversed(range(len(rows))):
        following.append([future[key] for key in rows[t]])
        for key in rows[t]:
            future[key] = t
    resident = {(key, p) for key in seed for p in range(len(units))}
    used = len(seed) * sum(units)
    if capacity < max(used, 10 * sum(units)):
        raise ValueError('Insufficient space for seed or protected group')
    queue = [(-future[key], key, p) for key, p in resident]
    heapq.heapify(queue)
    read = requests = coalesced = 0
    for t, row in enumerate(rows):
        # A stale heap entry has an earlier use than the new entry, never a later one.
        protected = set(row)
        for key in row:
            missing = False
            for p, size in enumerate(units):
                if (key, p) in resident:
                    continue
                while used + size > capacity:
                    _, victim, part = heapq.heappop(queue)
                    if victim not in protected and (victim, part) in resident:
                        resident.remove((victim, part))
                        used -= units[part]
                resident.add((key, p))
                used += size
                read += size
                requests += 1
                missing = True
            coalesced += missing
        for key, nxt in zip(row, following.pop()):
            for p in range(len(units)):
                heapq.heappush(queue, (-nxt, key, p))
        if len(queue) > 4 * len(resident):
            # Drop consumed entries, including stale copies from before re-admission.
            queue = [item for item in queue if -item[0] > t and item[1:] in resident]
            heapq.heapify(queue)
    return read, requests, coalesced


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('steps', type=int)
    parser.add_argument('pairs', type=int, help='Pooled paired slots, without duplicate penalty')
    parser.add_argument('--skip-tail', type=int, default=0, help='Number of single-token records after the measured window')
    parser.add_argument('--seed', type=Path, help='N40 pre-plan membership masks, one per token')
    args = parser.parse_args()
    rows, seed = load(args.trace, args.steps, args.seed, args.skip_tail)
    mandatory = len(set().union(*rows) - seed) * PAIR
    print(f'seed={len(seed)} compulsory={mandatory / args.steps / 1e6:.4f} MB/step')
    expected = None
    for units in [(PAIR,), (UP, DOWN), (DOWN, UP)]:
        read, requests, merged = replay(rows, seed, args.pairs * PAIR, units)
        if read < mandatory or (expected is not None and expected != read):
            raise ValueError('Inconsistent paired-request bound')
        expected = read
        print(f'{units}: {read / args.steps / 1e6:.4f} MB/step, {requests / args.steps:.3f} reads/step, {merged / args.steps:.3f} coalesced')


if __name__ == '__main__':
    main()
