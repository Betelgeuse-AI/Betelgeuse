"""Compare causal stream projections against the actual captured selections, on CPU."""

import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from corpus import read_adapter, requests, weights
from transport import contenders, fit, score, top


def rows(reqs, block, index=None):
    return np.concatenate([r.ds.read_single_row(r.index, r.ds.attn_row(block) if index is None else r.ds.short_row(index)) for r in reqs])


def remove_gain(x, gain):
    return np.divide(x, gain, out=np.zeros_like(x), where=np.abs(gain) >= 1e-6)


def prior_error(err, lengths, decay=0.85):
    result = np.zeros_like(err)
    for start, end in zip(np.cumsum([0] + lengths[:-1]), np.cumsum(lengths)):
        for i in range(start + 1, end):
            result[i] = decay * result[i-1] + (1 - decay) * err[i-1]
    return result


def evaluate(reqs, tensors, bench, h, rank, mode='route'):
    blocks = reqs[0].ds.moe_blocks
    n = sum(len(r.index) for r in reqs if r.split == 'train')
    lengths = [len(r.index) for r in reqs if r.split != 'train']
    labels = np.concatenate([r.ids for r in reqs if r.split != 'train'])
    preds = defaultdict(list)
    metrics = defaultdict(list)
    adapters = list(read_adapter(bench, h, blocks)) if h in (2, 3) and mode == 'route' else []
    targets = range(h, len(blocks)) if mode == 'route' else range(6)
    for m in targets:
        s = m - h
        b = blocks[m]
        src = blocks[s] if mode == 'route' else int(mode)
        if not src < b:
            raise ValueError('Target must be strictly later than the source')
        w = tensors[f'blk.{b}.ffn_gate_inp.weight']
        bias = tensors[f'blk.{b}.exp_probs_b.bias']
        gain = tensors[f'blk.{b}.ffn_pre_exp_norm.weight']
        gate = (w * gain).T
        y_raw = rows(reqs, b, m)
        y = remove_gain(y_raw, gain)
        truth = y_raw @ w.T
        ids = labels[:, m]
        attn = rows(reqs, src)
        a = remove_gain(attn, tensors[f'blk.{src}.attn_norm.weight'])
        if mode == 'route':
            z = remove_gain(rows(reqs, src, s), tensors[f'blk.{src}.ffn_pre_exp_norm.weight'])
            x = np.stack((z, a), axis=1)
        else:
            x = a[:, None]
        base = fit(x[:n], y[:n], gate, bias)
        residual = truth[:n] - base.logits(x[:n])
        spread = np.sqrt(np.mean(residual**2, axis=0))

        def record(name, logits):
            values = score(logits, bias)
            order = top(values, 64)
            match = (order[:, :, None] == ids[:, None, :]).any(axis=-1)
            hit = match[:, :10].sum(axis=1)
            metrics[name].append([hit.mean()/10, np.mean(hit == 10), match[:, 0].mean(),
                                  *(match[:, :k].sum() / ids.size for k in (12, 16, 32, 64))])
            if name != 'check':
                pick, margins = contenders(logits, bias, spread)
                preds[name].append((pick, margins, np.take_along_axis(values, pick, axis=-1)))

        record('check', truth[n:])
        record('attention', a[n:] @ gate)
        if mode == 'route':
            record('shortcut', z[n:] @ gate)
            single = fit(x[:n, :1], y[:n], gate, bias)
            record('single', single.logits(x[n:, :1]))
        if adapters:
            scale, shift, down, up = adapters[m]
            cur = attn[n:]
            record('n10r', (cur * scale + shift + (cur @ down.T) @ up.T) @ w.T)
        pred = base.logits(x[n:])
        record('span', pred)
        record('drift', pred + prior_error(truth[n:] - pred, lengths))
        if rank:
            model = fit(x[:n], y[:n], gate, bias, rank)
            corrected = model.logits(x[n:])
            record('correct', corrected)
            record('adaptive', corrected + prior_error(truth[n:] - corrected, lengths))
        if not np.isfinite(pred).all():
            raise ValueError('Non-finite logit')
    for name, results in metrics.items():
        print(mode, h, name, *np.round(np.mean(results, axis=0), 4), 'by_layer', *np.round(np.array(results)[:, 0], 3), flush=True)
    return {name: tuple(np.stack(v, axis=1) for v in zip(*data)) for name, data in preds.items()}


def arguments(allow_train=False):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bench', type=Path, default=Path.home() / 'bench')
    ap.add_argument('--model', type=Path, default=Path.home() / 'Models/NemoChonk-Nano-95B-A7B.gguf')
    ap.add_argument('--split', choices=['val', 'test'] + (['train'] if allow_train else []), default='val')
    ap.add_argument('--rank', type=int, default=64)
    ap.add_argument('--leads', nargs='+', default=['0', '1', '2', 'h1', 'h2', 'h3', 'h6'])
    ap.add_argument('--out', type=Path, required=True, help='Private output directory outside the repository')
    return ap


def main():
    args = arguments().parse_args()
    args.out.mkdir(parents=True, exist_ok=True, mode=0o700)
    tensors = weights(args.model)
    reqs = list(requests(args.bench))
    ordered = [r for r in reqs if r.split == 'train'] + [r for r in reqs if r.split.startswith(args.split)]
    print('source h method recall@10 exact top1-in-10 recall@12/16/32/64')
    for lead in args.leads:
        start = time.monotonic()
        mode, h = ('route', int(lead[1:])) if lead.startswith('h') else (lead, 0)
        if mode not in ('0', '1', '2', 'route') or (mode == 'route' and not 1 <= h < 28) or not 0 <= args.rank <= 512:
            raise ValueError('Invalid source, horizon or rank')
        data = evaluate(ordered, tensors, args.bench, h, args.rank, mode)
        np.savez(args.out / f'{args.split}_{lead}.npz', **{f'{name}_{key}': v for name, values in data.items() for key, v in zip(('id', 'margin', 'score'), values)})
        print(lead, 'seconds', round(time.monotonic() - start, 2), flush=True)


if __name__ == '__main__':
    main()
