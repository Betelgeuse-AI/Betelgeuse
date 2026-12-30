"""Join single-slot V3 whole-NB35 demand observations and CUDA 13 activity records."""
import argparse
import bisect
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from n41_projections import LAYERS, UP


def read_events(path, steps):
    rows = []
    with path.open() as src:
        for line in src:
            ns, kind, value, extra = line.split()
            if kind == 'R':
                rows.append(defaultdict(list))
            if rows:
                rows[-1][kind].append((int(ns), int(value), int(extra)))
    rows = rows[-len(LAYERS) * steps:]
    if [r['R'][0][1] for r in rows] != list(LAYERS) * steps:
        raise ValueError('Expected one complete authoritative top-ten trajectory')
    return rows


def classify(kind, size, name, args):
    if kind == 'M2' and size == 40:
        return 'ids'
    if kind == 'M1' and size in (UP, 1625088):
        return 'dma_up' if size == UP else 'dma_down'
    if kind != 'K':
        return None
    gx = int(args[2].split('x')[0])
    if 'topk_moe_cuda' in name:
        return 'gate'
    if 'mul_mat_vec_qIL9ggml_type39' in name or 'n35_up_mv' in name:
        return 'down' if gx == 768 else 'up'
    if 'moe_weighted_reduction' in name:
        return 'reduce'
    if 'window_native_mv_c42_rowoff' in name:
        if gx == 384:
            return 'latent'
        if gx == 1536:
            return 'shared_end'
    return None


def join(folder, steps, fence_us):
    rows = read_events(folder / 'watch', steps)
    gates, ids, device = [], [], []
    with (folder / 'cup').open() as src:
        for line in src:
            x, y, k, size, name, *args = line.split()
            kind = classify(k, int(size), name, args)
            if kind is None:
                continue
            x, y = int(x), int(y)
            if kind == 'ids':
                ids.append((x, y))
            elif kind == 'gate':
                gates.append((x, y))
            else:
                device.append((x, y, kind))
    n = len(rows)
    if len(gates) < n or len(ids) < n:
        raise ValueError('Incomplete gate or ID copy trace')
    # Populated attention can also copy 40 bytes. The first such transfer after each top-k is the ID readback.
    gates = sorted(gates)[-n:]
    ids.sort()
    positions = [bisect.bisect_left(ids, (x,)) for x, _ in gates]
    if positions[-1] == len(ids) or len(set(positions)) != n:
        raise ValueError('Missing distinct ID copies')
    ids = [ids[i] for i in positions]
    boundary = [x for x, _ in gates]
    for x, y, kind in device:
        i = bisect.bisect_right(boundary, x) - 1
        if i >= 0:
            rows[i][kind].append((x, y))

    # Estimate the local clock offset from the ID-copy fence. Do not stretch durations or use host times to assign GPU events.
    offsets = [r['R'][0][0] - y - fence_us * 1000 for r, (_, y) in zip(rows, ids)]
    for i, r in enumerate(rows):
        offset = int(statistics.median(offsets[max(0, i-3):i+4]))
        for key in 'RHPFJSECD':
            r[key] = [(x-offset, a, b) for x, a, b in r[key]]
        r0, il, _ = r['R'][0]
        dma = sorted(r['C'] + r['H'])
        sub = r['S'][0][0] if r['S'] else 0
        loads = [v for _, v, _ in r['D']]
        if len(r['reduce']) != 1 or len(r['latent']) != 1 or len(r['up']) not in (1, 2) or len(r['up']) != len(r['down']):
            raise ValueError(f'Incomplete compute events at lookup {i}')
        if len(r['C']) != len(loads) or len(dma) != len(r['dma_up']) or len(dma) != len(r['dma_down']) or len(r['P']) != 1 or len(dma) != r['P'][0][2]:
            raise ValueError(f'Incomplete copy events at lookup {i}')
        if len(r['S']) != int(bool(loads)) or len(r['E']) != len(r['S']) or (sub and r['S'][0][2] != len(loads)):
            raise ValueError('Only one unsegmented submission per layer is supported')
        gate, id_end = gates[i][1], ids[i][1]
        if gate > id_end or (i+1 < n and id_end >= boundary[i+1]):
            raise ValueError(f'Route timestamps out of order at lookup {i}')
        latent = r['latent'][0][1]
        reduction = r['reduce'][0][0]
        # Dense layers after the routed join can have the same grid as the shared down projection.
        shared = max(y for x, y in r['shared_end'] if y < reduction)
        first, last = min(r['up'])[0], max(r['up'])[0]
        finish = max(r['down'])[1]
        if not (id_end <= latent <= first <= last < finish <= reduction + 1000):
            raise ValueError(f'Invalid expert dependency order at lookup {i}')
        if sub and not (r0 <= sub <= min(r['C'])[0]):
            raise ValueError('Invalid read timestamps')
        service = max((v[0] for v in r['C']), default=0)
        host_end = 0
        transfers = []
        for (call, slot, tag), (a, b), (c, d) in zip(dma, sorted(r['dma_up']), sorted(r['dma_down'])):
            if not (a < b <= c + 1000 and c < d <= last + 1000):
                raise ValueError(f'Invalid transfer order at lookup {i}')
            ssd = slot in loads
            if ssd and (tag < 0 or tag >= len(loads) or loads[tag] != slot):
                raise ValueError('Submission and completion slot differ')
            if not ssd:
                host_end = max(host_end, d)
            transfers.append(('ssd' if ssd else 'host', slot, (call-r0)/1000, (a-r0)/1000, (b-r0)/1000, (d-r0)/1000))
        dma_end = max((d for _, d in r['dma_down']), default=0)

        def us(x):
            return (x-r0)/1000 if x else 0.

        # Debit other required H2D and independent compute first. Do not charge time after last DMA to the SSD.
        independent_end = max(shared, min(r['down'])[1] if len(r['down']) == 2 else 0)
        ready = max(independent_end, host_end)
        yield dict(t=i//len(LAYERS), il=il, count=len(loads), host=len(r['H']), gpu=10-len(dma), gate=us(gate), ids=us(id_end),
                   submit=us(sub), submitted=us(r['E'][0][0]) if sub else 0., cq=us(service), dma=us(dma_end), host_end=us(host_end),
                   latent=us(latent), shared=us(shared), first=us(first), last=us(last), reduce=us(reduction),
                   split=int(len(r['up']) == 2), routed=(finish-last)/1000, fence=us(r['F'][0][0]) if r['F'] else 0.,
                   join=us(r['J'][0][0]) if r['J'] else 0., ssd_tail=max(0, service-ready)/1000,
                   ssd_path=max(0, dma_end-ready)/1000, host_tail=max(0, host_end-independent_end)/1000,
                   gap=max(0, last-independent_end)/1000, transfer=transfers)


def percentile(values, fraction):
    return sorted(values)[int(fraction*(len(values)-1))] if values else 0.


def report(rows, train, output):
    fit = rows[:train*len(LAYERS)]
    held = rows[train*len(LAYERS):]
    queue = [(r['cq']-r['submit'])/r['count'] for r in fit if r['count']]
    host = [d-a for r in fit for tier, _, _, a, _, d in r['transfer'] if tier == 'host']
    copy = [d-a for r in fit for tier, _, _, a, _, d in r['transfer'] if tier == 'ssd']
    service = percentile(queue, .5)
    if not service:
        raise ValueError('Calibration needs SSD deliveries')
    extra = percentile(queue, .9) - service
    host_price, dma_price = percentile(host, .75), percentile(copy, .9)
    times = {il: [r for r in fit if r['il'] == il] for il in LAYERS}
    windows = {il: statistics.median(r['shared'] for r in rs) for il, rs in times.items()}
    route = {il: statistics.median(r['routed'] for r in rs) for il, rs in times.items()}
    for r in rows:
        il = r['il']
        window = windows[il]
        r['deadline'] = window + route[il]
        r['window'] = window
        r['budget'] = max(0., window-r['submit']) if r['count'] else 0.
        ram = r['host'] * host_price
        r['admit'] = min(r['count'], max(0, int((r['budget']-dma_price)/(service+extra)))) if ram < window else 0
        r['actual'] = sum(tier == 'ssd' and d <= window for tier, _, _, _, _, d in r['transfer'])
        if r['t'] >= train and r['count']:
            service += ((r['cq']-r['submit'])/r['count']-service)/16
    if output:
        with output.open('x') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    for rs in (rows, held):
        n = len(rs)//len(LAYERS)
        totals = {k: round(sum(r[k] for r in rs)/n/1000, 3) for k in ('shared', 'gap', 'ssd_tail', 'ssd_path', 'host_tail', 'routed')}
        print(n, 'steps, ms/step', totals, 'on-time', sum(r['actual'] for r in rs), 'budget', sum(r['admit'] for r in rs), '/', sum(r['count'] for r in rs))
    print('fit p50/90 CQ per pair, DMA', *[round(percentile(v, q), 1) for v in (queue, copy) for q in (.5, .9)])
    columns = ('submit', 'cq', 'dma', 'latent', 'shared', 'first', 'last', 'deadline', 'reduce', 'host_tail', 'ssd_path')
    print('layer SSD_layers', *columns)
    for il in LAYERS:
        rs = [r for r in held if r['il'] == il and r['count']]
        if rs:
            print(il, len(rs), *[round(statistics.median(r[k] for r in rs)) for k in columns])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('steps', type=int)
    parser.add_argument('train', type=int)
    parser.add_argument('--csv', type=Path, help='Private per-layer and per-transfer details')
    parser.add_argument('--fence-us', type=float, default=3.8, help='Measured ID-copy to host fence residual')
    args = parser.parse_args()
    if not 0 < args.train < args.steps:
        parser.error('Expected a nonempty calibration prefix and held-out suffix')
    report(list(join(args.folder, args.steps, args.fence_us)), args.train, args.csv)


if __name__ == '__main__':
    main()
