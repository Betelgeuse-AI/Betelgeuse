"""Measure useful grouped execution until the final NB35 DMA on a single-slot CUDA timeline."""
import argparse
import bisect
from collections import Counter
from pathlib import Path

from n41_windows import classify, read_events


def duration(intervals, start, end):
    total = 0
    cursor = start
    for x, y in sorted(intervals):
        total += max(0, min(y, end) - max(cursor, x))
        cursor = max(cursor, y)
    return total


def analyze(folder, steps):
    rows = read_events(folder / 'watch', steps)
    gates, events = [], []
    with (folder / 'cup').open() as src:
        for line in src:
            x, y, kind, size, name, *args = line.split()
            x, y = int(x), int(y)
            stage = classify(kind, int(size), name, args)
            ranks = 0
            if stage == 'gate':
                gates.append(x)
                continue
            if 'n41_activated_up' in name or 'n41_down' in name:
                stage = 'up' if 'n41_activated_up' in name else 'down'
                ranks = int(args[2].split('x')[1])
            if 'n41_quant' in name:
                stage = 'quant'
            if stage:
                events.append((x, y, stage, ranks))
    gates = sorted(gates)[-len(rows):]
    if len(gates) != len(rows):
        raise ValueError('Missing router events')
    for x, y, stage, ranks in events:
        i = bisect.bisect_right(gates, x) - 1
        if i >= 0:
            rows[i][stage].append((x, y, ranks))

    counts = Counter()
    spans = Counter()
    for i, row in enumerate(rows):
        up, down = sorted(row['up']), sorted(row['down'])
        if not up or len(row['reduce']) != 1 or [v[2] for v in up] != [v[2] for v in down]:
            raise ValueError(f'Missing projection or reduction at lookup {i}')
        if sum(v[2] for v in up) != 10 and not (len(up) == 1 and up[0][2] == 0):
            raise ValueError(f'Expected ten routed ranks at lookup {i}')
        if len(row['dma_up']) != len(row['dma_down']) or len(row['dma_up']) != len(row['C']) + len(row['H']) or len(row['C']) != len(row['D']):
            raise ValueError(f'Incomplete delivery at lookup {i}')
        join = row['reduce'][0][0]
        shared = max(y for x, y, _ in row['shared_end'] if y < join)
        copies = sorted(row['dma_down'])
        h = len(row['H'])
        end = copies[-1][1] if copies else 0
        host = copies[h-1][1] if h else 0
        if up[0][0] < shared-1000 or down[-1][1] > join+1000 or end > down[-1][0]+1000:
            raise ValueError(f'Invalid expert dependencies at lookup {i}')
        if len(up) > 1 and up[0][0] < end:
            counts['early_groups_layers'] += 1
        if row['C']:
            counts['ssd_layers'] += 1
            counts['early_final_up'] += max(row['dma_up'])[1] <= up[-1][0] < end
        counts['groups'] += len(up)
        counts['reads'] += len(row['C'])
        work = [(x, y) for x, y, _ in up + down + row['quant']]
        ready = max(shared, host)
        spans['kernel_overlap'] += duration(work, shared, end)
        spans['host'] += max(0, host-shared) - duration(work, shared, host)
        spans['ssd_path'] += max(0, end-ready) - duration(work, ready, end)
        spans['shared_to_join'] += join-shared
    print('counts', dict(counts))
    print('ms per step', {k: round(v/steps/1e6, 4) for k, v in spans.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('steps', type=int)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error('Expected a positive step count')
    analyze(args.folder, args.steps)
