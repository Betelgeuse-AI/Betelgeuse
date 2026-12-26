"""Key-level CPU replay. N16 service calibration, causal admission, no native pager writes."""

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass

import numpy as np

from corpus import requests
from experiment import arguments
from scripts.nemochonk.n16_overlap import PAIR, UP, SAVE, calibrate


@dataclass
class Step:
    cold: set
    host: int
    saves: int
    window: float
    post: float
    absent: np.ndarray


def trace(request, windows, gpu, host):
    # Two inclusive LRU stacks encode disjoint GPU and host tiers by stack distance.
    fast, all_keys = OrderedDict(), OrderedDict()
    absent = np.ones((28, 512), dtype=bool)

    def access(m, ids):
        keys = [(m, int(e)) for e in ids]
        cold = {e for k, e in keys if (k, e) not in all_keys}
        moves = sum(k not in fast for k in keys)
        saves = max(0, len(fast) + moves - gpu)
        for stack, limit in ((fast, gpu), (all_keys, gpu + host)):
            for k in keys:
                stack[k] = None
                stack.move_to_end(k)
            while len(stack) > limit:
                old, _ = stack.popitem(last=False)
                if stack is all_keys:
                    absent[old] = True
        absent[m, ids] = False
        return cold, moves - len(cold), saves

    for token in request.prompt:
        for m, ids in enumerate(token['ids']):
            access(m, ids)
    steps = []
    for token in request.ids:
        for m, ids in enumerate(token):
            cold, hits, saves = access(m, ids)
            steps.append(Step(cold, hits, saves, *windows[request.ds.moe_blocks[m]], absent.copy()))
    return steps


def hints(steps, arrays, h, threshold, cap, delay):
    # No target snapshot or true label is consulted by admission.
    ids, values = arrays
    jobs = [[] for _ in steps]
    for t in range(len(ids)):
        for j in range(28-h):
            i = 28*t + j
            m = j + h
            src = steps[i].absent[m]
            ok = src[ids[t, j]] & (values[t, j] >= threshold)
            if ok.any():
                order = np.argsort(-values[t, j], kind='stable')
                for p in order[ok[order]][:cap]:
                    jobs[i].append((i + h, int(ids[t, j, p]), delay))
    return jobs


def simulate(steps, jobs, waits, bandwidth=1.742, guard=False):
    """Relative times in ms. Only bind at exact route. Count useful projections once."""
    now = disk = 0.0
    pending = []
    staged = defaultdict(dict)
    stats = Counter()
    leads = []
    quantum = PAIR / (2 * bandwidth)
    for i, row in enumerate(steps):
        pending = [item for item in pending if item[0] > i]
        for target, expert, delay in jobs[i]:
            if not i < target < len(steps) or delay < 0:
                raise ValueError('Invalid release')
            pending.append((target, expert, now + delay))
            stats['hints'] += 1
        stats['miss'] += len(row.cold)
        stats['host'] += row.host
        stats['saves'] += row.saves
        dma = now + row.host * UP + row.saves * SAVE
        left = 2 * len(row.cold)
        for expert, (parts, ready, release) in staged.pop(i, {}).items():
            if expert not in row.cold:
                stats['waste'] += parts
                continue
            leads.append(now - release)
            stats['useful'] += 1
            stats['ontime'] += int(parts == 2 and ready <= now)
            stats['parts'] += parts
            left -= parts
            dma = max(dma, ready) + parts * UP / 2
        disk = max(now, disk)
        if left:
            k = (left + 1) // 2
            disk += waits[k] - (left % 2) * PAIR / (2 * 1.742)
            dma = max(dma + left * UP / 2, disk + (UP / 2 if k == 1 or left % 2 else UP))
        finish = max(now + row.window, dma) + row.post
        while pending and disk < finish:
            # Earliest deadline among *released* jobs; preserve confidence order on ties.
            disk = max(disk, min(x[2] for x in pending))
            if disk >= finish or (guard and disk + quantum > finish):
                break
            p = min((p for p in range(len(pending)) if pending[p][2] <= disk), key=lambda p: pending[p][0])
            target, expert, release = pending[p]
            if expert in staged[target]:
                parts, _, release = staged[target][expert]
                if parts == 2:
                    pending.pop(p)
                    continue
                pending.pop(p)
            else:
                if sum(map(len, staged.values())) >= 8:
                    break
                stats['issued'] += 1
                parts = 0
            disk += quantum
            staged[target][expert] = parts + 1, disk, release
        now = finish
    stats['ns'] = round(now * 1e6)
    return stats, leads


def report(name, traces, batches, waits, **options):
    total = Counter()
    leads = []
    for steps, jobs in zip(traces, batches, strict=True):
        counts, delays = simulate(steps, jobs, waits, **options)
        total.update(counts)
        leads.extend(delays)
    tokens = sum(map(len, traces)) // 28
    n = total['miss']
    wasted = total['waste'] * PAIR / 2 / tokens
    needed = n * PAIR / tokens
    useful = total['parts'] * PAIR / 2 / tokens
    print(name, *np.round([total['ns']/1e6/tokens, total['hints']/tokens, total['issued']/tokens,
          total['useful']/max(1, total['issued']), total['useful']/n, total['ontime']/n,
          needed-useful, useful, wasted, needed+wasted, *(np.percentile(leads, [10, 50]) if leads else [0, 0])], 4))
    return total


def main():
    ap = arguments(allow_train=True)
    ap.add_argument('--methods', nargs='+', default=['shortcut', 'span', 'correct', 'adaptive', 'n10r'])
    ap.add_argument('--thresholds', type=float, nargs='+', default=[0, .5, 1., 1.5, 2.])
    ap.add_argument('--cap', type=int, default=2)
    ap.add_argument('--delay', type=float, default=.45)
    ap.add_argument('--host', type=int, default=3918)
    ap.add_argument('--bandwidth', type=float, default=1.742)
    ap.add_argument('--guard', action='store_true')
    ap.add_argument('--by-request', action='store_true')
    ap.set_defaults(leads=['h1', 'h2', 'h3', 'h6'])
    args = ap.parse_args()
    if not 0 < args.cap <= 10 or args.delay < 0 or args.host < 0 or args.bandwidth <= 0:
        ap.error('Invalid replay parameters')
    reqs = [r for r in requests(args.bench) if r.split.startswith(args.split)]
    windows, waits = calibrate(args.bench / 'n15/p1_base_strict')
    traces = [trace(r, windows, 1745, args.host) for r in reqs]
    cuts = np.cumsum([0] + [len(r.index) for r in reqs])
    print('method ms/t hints/t issued/t precision cold_recall ready_recall demand_MB/t useful_MB/t waste_MB/t total_MB/t lead_p10_ms lead_median_ms')

    def run(name, batches):
        options = dict(bandwidth=args.bandwidth, guard=args.guard)
        report(name, traces, batches, waits, **options)
        if args.by_request:
            for req, steps, batch in zip(reqs, traces, batches):
                report(name + '_' + req.name, [steps], [batch], waits, **options)

    run('off', [[[] for _ in steps] for steps in traces])
    for lead in args.leads:
        h = int(lead[1:])
        with np.load(args.out / f'{args.split}_{lead}.npz') as data:
            for method in args.methods:
                if method + '_id' not in data:
                    continue
                ids, values = data[method + '_id'], data[method + '_margin']
                if ids.shape != (cuts[-1], 28-h, 10) or values.shape != ids.shape:
                    raise ValueError('Mismatched predictions')
                for tau in args.thresholds:
                    subset = [(ids[a:b], values[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]
                    run(f'{lead}_{method}_{tau}', [hints(s, v, h, tau, args.cap, args.delay) for s, v in zip(traces, subset)])
                if method == 'n10r':
                    scores = data[method + '_score']
                    scores[:, :6-h] = -1
                    run(f'{lead}_n10r_native', [hints(s, (ids[a:b], scores[a:b]), h, .50, 4, args.delay) for s, a, b in zip(traces, cuts[:-1], cuts[1:])])


if __name__ == '__main__':
    main()
