"""Training-free, bounded causal interpolation of the frozen gate's logit error."""

import numpy as np

from corpus import requests, weights
from experiment import arguments, prior_error, remove_gain, rows
from transport import contenders


def interpolate(x, error, limit=64):
    # Each row of L through the diagonal needs only the leading principal submatrix.
    out = np.zeros_like(error)
    for start in range(0, len(x), limit):
        a = x[start:start+limit]
        k = a @ a.T / a.shape[1]
        k = 1 + k + k*k
        k.flat[::len(a)+1] += .25
        chol = np.linalg.cholesky(k)
        white = np.zeros_like(error[start:start+limit])
        for i in range(len(a)):
            out[start+i] = chol[i, :i] @ white[:i]
            white[i] = (error[start+i] - out[start+i]) / chol[i, i]
    return out


def main():
    ap = arguments(allow_train=True)
    ap.set_defaults(leads=['h1', 'h2', 'h3', 'h6'])
    args = ap.parse_args()
    held = [r for r in requests(args.bench) if r.split.startswith(args.split)]
    blocks = held[0].ds.moe_blocks
    lengths = [len(r.index) for r in held]
    cuts = np.cumsum([0]+lengths)
    tensors = weights(args.model)
    labels = np.concatenate([r.ids for r in held])
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    for lead in args.leads:
        h = int(lead[1:])
        if not 1 <= h < 28:
            raise ValueError('Invalid horizon')
        result = {key: [] for key in ('copy', 'ema', 'secant')}
        for m in range(h, 28):
            src, b = blocks[m-h], blocks[m]
            x = remove_gain(rows(held, src, m-h), tensors[f'blk.{src}.ffn_pre_exp_norm.weight'])
            w = tensors[f'blk.{b}.ffn_gate_inp.weight']
            bias = tensors[f'blk.{b}.exp_probs_b.bias']
            base = (x * tensors[f'blk.{b}.ffn_pre_exp_norm.weight']) @ w.T
            err = rows(held, b, m) @ w.T - base
            offsets = [np.zeros_like(base), prior_error(err, lengths),
                       np.concatenate([interpolate(x[i:j], err[i:j]) for i, j in zip(cuts[:-1], cuts[1:])])]
            for name, offset in zip(result, offsets):
                z = base + offset
                idx, margin = contenders(z, bias, np.ones(512, dtype='f'))
                result[name].append((idx, margin))
        data = {}
        for name, items in result.items():
            ids, margins = (np.stack(a, axis=1) for a in zip(*items))
            hit = (ids[..., None] == labels[:, h:, None, :]).any(axis=-1)
            print(lead, name, 'recall', round(hit.mean(), 5), 'exact', round(hit.all(axis=-1).mean(), 5))
            data[name + '_id'], data[name + '_margin'] = ids, margins
        np.savez(args.out / f'{args.split}_{lead}.npz', **data)


if __name__ == '__main__':
    main()
