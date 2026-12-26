#!/usr/bin/env python3
"""Offline N15 decode replay. Never injects future IDs into inference."""

import argparse
import json
import random
import runpy
from collections import defaultdict, deque
from pathlib import Path
from statistics import median

from n10c_live_ab import EXPERT_BYTES

PAIR = EXPERT_BYTES / 1e6
UP = PAIR / 23.41
SAVE = PAIR / 23.13
LAYERS = 28


def read_run(directory, verify_routes=False, last_request=False):
    report = json.loads((directory / 'results.json').read_text())
    if not report['profile_summary']['aligned_ok'] or not report['profile_summary']['direct_io']:
        raise ValueError('Need an aligned N15 O_DIRECT run')
    records = None
    if verify_routes:
        reader = runpy.run_path(str(Path(__file__).parents[1] / 'moe-cache-tune.py'))['read_trace']
        _, k, groups, records = reader(directory / 'routes.mct')
        if k != 10 or len(groups) != 1 or groups[0].n_expert != 512 or groups[0].expert_bytes != EXPERT_BYTES:
            raise ValueError('Unexpected expert bank')
    # Read the per-lookup records incrementally. The last line contains cumulative counters.
    with (directory / 'profile.json').open() as f:
        rows = (json.loads(line.lstrip(',')) for line in f if line.startswith(('{"il"', ',{"il"')))
        pos = 0

        def batch(width=None):
            nonlocal pos
            block = []
            for i in range(LAYERS):
                row = next(rows)
                if width is None:
                    width = row['nt']
                if not width or row['nt'] != width:
                    raise ValueError('Inconsistent microbatch')
                if records is not None:
                    il, used, ids = records[pos]
                    if (row['il'] != il or il != groups[0].layers[i] or used != 10 or len(ids) != 10 * width or
                            min(ids) < 0 or max(ids) >= 512 or len(set(ids)) != row['hits'] + row['misses']):
                        raise ValueError(f'Inconsistent MCT1 plan at row {pos}')
                block.append(row)
                pos += 1
            return block

        if last_request:
            # A prefill arena rebuild can truncate both logs. Validate the final complete decode from the end.
            steps = report['runs'][-1]['steps']
            if not records or len(records) % LAYERS or len(records) <= steps * LAYERS:
                raise ValueError('Missing final route segment')
            for _ in range(len(records) // LAYERS - steps):
                prev = batch()
            if prev[0]['nt'] == 1:
                raise ValueError('Missing final prefill boundary')
            for step in range(steps):
                yield step == 0, batch(1)
        else:
            batch(2)
        for run in ([] if last_request else report['runs']):
            left = run['prompt_n']
            while left > 0:
                left -= batch()[0]['nt']
            if left or run['steps'] != run['pager']['steps_profiled']:
                raise ValueError('Misaligned decode boundary')
            for step in range(run['steps']):
                yield step == 0, batch(1)
        if next(rows, None) is not None or (records is not None and pos != len(records)):
            raise ValueError('Unattributed records')


def calibrate(directory):
    """Estimate router-to-consumer and consumer-to-next-router windows in ms."""
    hit, tail, waits = defaultdict(list), defaultdict(list), defaultdict(list)
    prev = None
    for first, block in read_run(directory):
        if first:
            prev = None
        for r in block:
            if prev:
                il = prev['il']
                dt = (prev['plan_us'] + prev['upload_us'] + r['between_us'] + r['d2h_sync_us']) / 1000
                wait = (r['wait_before_us'] - prev['wait_before_us']) / 1000
                k = prev['misses'] - prev['host_hits']
                if prev['read_b'] != k * EXPERT_BYTES:
                    raise ValueError('Calibrate on an oracle-off run')
                if k:
                    waits[k].append(wait)
                if k == 0 and prev['misses'] + prev['saves'] <= 3:
                    hit[il].append(dt)
                if k == 1:
                    tail[il].append(dt - wait - UP / 2)
            prev = r
    windows = {}
    for il in tail:
        post = median(tail[il])
        if not hit[il] or post <= 0 or len(tail[il]) < 5:
            raise ValueError(f'Insufficient calibration for block {il}')
        # Sampling and request bookkeeping perturb the inter-token gap. Do not credit negative overlap.
        post = min(post, median(hit[il]))
        windows[il] = median(hit[il]) - post, post
    return windows, {k: sum(v) / len(v) for k, v in waits.items()}


def replay(requests, waits, horizon, recall, precision, slots, bandwidth, delay, cross=False):
    """Single SSD, nonpreemptible projections, one ordered DMA stream, binding at exact lookup."""
    rng = random.Random(16)
    mean_k = sum(r[0] for req in requests for r in req) / sum(map(len, requests))
    total = waste = 0.0
    issued = useful = ontime = 0
    quantum = PAIR / (2 * bandwidth)
    for rows in requests:
        now = disk = 0.0
        queue = deque()
        staged = defaultdict(list)
        used = 0
        for i, (k, host, saves, window, post) in enumerate(rows):
            # No production predictor can see the sampled next token here.
            end = len(rows) if cross else (i // LAYERS + 1) * LAYERS
            target = i + horizon
            if i == 0 and cross:
                for j in range(min(horizon, end)):
                    queue.extend((j, True, 0.0) for _ in range(rows[j][0]))
            elif not cross and i % LAYERS == 0 and recall == 1.0:
                # Perfect information is available at the first router, never before the token.
                for j in range(i + 1, min(i + horizon, end)):
                    queue.extend((j, True, now) for _ in range(rows[j][0]))
            if horizon and target < end:
                hits = sum(rng.random() < recall for _ in range(rows[target][0]))
                # Inject false reads independently, including at layers with zero misses.
                rate = recall * (1 / precision - 1) * mean_k
                false = int(rate) + int(rng.random() < rate % 1)
                batch = [True] * hits + [False] * false
                rng.shuffle(batch)
                queue.extend((target, ok, now + delay) for ok in batch)

            bound = staged.pop(i, [])
            used -= len(bound)
            while queue and queue[0][0] <= i:
                queue.popleft()
            dma = now + host * UP + saves * SAVE
            remaining = 2 * k
            for correct, parts, ready in bound:
                if not correct:
                    waste += parts * PAIR / 2
                    continue
                useful += 1
                ontime += parts == 2 and ready <= now
                remaining -= parts
                dma = max(dma, ready) + parts * UP / 2
            if remaining:
                # An already dispatched speculative projection cannot be recalled.
                pairs = (remaining + 1) // 2
                service = waits.get(pairs, 0.265 + pairs * PAIR / 1.742)
                disk = max(now, disk) + service - (remaining % 2) * PAIR / (2 * 1.742)
                # Charge every DMA, including earlier completions queued behind victim saves.
                last = UP / 2 if pairs == 1 or remaining % 2 else UP
                dma = max(dma + remaining * UP / 2, disk + last)
            finish = max(now + window, dma) + post
            disk = max(now, disk)
            # EDF for a fixed lead. Active demands keep their own ten landing buffers.
            while queue:
                j, correct, release = queue[0]
                jobs = staged[j]
                partial = jobs and jobs[-1][1] == 1
                if (not partial and used >= slots) or max(disk, release) >= finish:
                    break
                disk = max(disk, release) + quantum
                if partial:
                    jobs[-1] = (correct, 2, disk)
                    queue.popleft()
                else:
                    jobs.append((correct, 1, disk))
                    used += 1
                    issued += 1
            now = finish
        total += now
    return total, issued, useful, ontime, waste


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('trace', type=Path, help='N15 --trace directory with matched profile and MCT1')
    ap.add_argument('baseline', type=Path, help='N15 oracle-off calibration directory')
    source = ap.add_mutually_exclusive_group()
    source.add_argument('--last-request', action='store_true', help='Validate the final MCT1 decode after a cache rebuild')
    source.add_argument('--profile-only', action='store_true', help='Use measured per-layer counts without an MCT1 file')
    ap.add_argument('--slots', type=int, default=8)
    ap.add_argument('--horizons', type=int, nargs='+', default=[1, 2, 3, 4, 6, 10, 16, 28])
    ap.add_argument('--delay-ms', type=float, default=0.25)
    ap.add_argument('--bandwidth', type=float, default=1.742)
    args = ap.parse_args()
    if not 1 <= args.slots <= 16 or min(args.horizons) < 1 or args.bandwidth <= 0 or args.delay_ms < 0:
        ap.error('Invalid scheduler parameters')
    windows, waits = calibrate(args.baseline)
    requests = []
    demand = 0
    for first, block in read_run(args.trace, not args.profile_only, args.last_request):
        if first:
            requests.append([])
        for r in block:
            k = r['misses'] - r['host_hits']
            demand += r['read_b']
            if not 0 <= k <= 10 or not 0 <= r['read_b'] <= k * EXPERT_BYTES:
                raise ValueError('Invalid nonresident accounting')
            requests[-1].append((k, r['host_hits'], r['saves'], *windows[r['il']]))
    n_rows = sum(map(len, requests))
    steps = n_rows // LAYERS
    sum_k = sum(r[0] for req in requests for r in req)
    if not sum_k:
        raise ValueError('Need a non-empty miss trace')
    summary = json.loads((args.trace / 'results.json').read_text())['profile_summary']
    if summary['pf_submitted'] and not args.last_request:
        # Whole-run counters require a decode-only predictor and no prefix with speculative I/O.
        hit = summary['pf_hits']
        useful = sum_k * EXPERT_BYTES - demand
        wasted = summary['pf_bytes'] - useful
        if not 0 <= useful <= hit * EXPERT_BYTES or wasted < 0:
            raise ValueError('Prefetch counters do not match decode traffic')
        print(f"live recall={hit/sum_k:.4f} precision={hit/summary['pf_submitted']:.4f} "
              f"on_time_recall={summary['pf_ontime']/sum_k:.4f} useful_MB/t={useful/steps/1e6:.3f} wasted_MB/t={wasted/steps/1e6:.3f}")
    copy = sum((r[0] + r[1]) * UP + r[2] * SAVE for req in requests for r in req) / steps
    staged_ms = sum(max(r[3], (r[0] + r[1]) * UP + r[2] * SAVE) + r[4] for req in requests for r in req) / steps
    print(f'ordered DMA={copy:.3f} ms/t already-staged={staged_ms:.3f} ms/t')
    print(f'steps={steps} nonresident={sum_k} MB/t={PAIR * sum_k / steps:.3f} SSD floor={PAIR * sum_k / steps / args.bandwidth:.3f} ms/t')
    print('mode h ms/t saved_ms/t issued hit ontime recall% precision% ontime_recall% wasted_MB/t')

    def run(mode, h, recall=1.0, precision=1.0, delay=0.0, cross=False):
        total, issued, useful, ontime, waste = replay(requests, waits, h, recall, precision, args.slots, args.bandwidth, delay, cross)
        ms = total / steps
        print(mode, h, f'{ms:.3f}', f'{base - ms:.3f}' if h else '-', issued, useful, ontime,
              f'{100 * useful / sum_k:.2f} {100 * useful / max(1, issued):.2f} {100 * ontime / sum_k:.2f} {waste / steps:.3f}')
        return ms

    base = run('demand', 0)
    for h in args.horizons:
        run('perfect', h)
        if h < LAYERS:
            run('50/90', h, .50, .90, args.delay_ms)
            run('80/95', h, .80, .95, args.delay_ms)
    run('cross-token', LAYERS, cross=True)


if __name__ == '__main__':
    main()
