"""Measure FP32 parity, per-head latency and the robustness of a centered projection."""

import ctypes as ct
import time

import numpy as np

from corpus import requests, weights
from experiment import arguments, prior_error, remove_gain, rows
from transport import contenders, fit, score, top


def swap_radius(logits, bias, gate, count=5):
    """Construct a displacement dislodging at least count of the original 10. Not a lower bound."""
    scores = score(logits, bias)
    picks = top(scores, 10 + count)[:, 10-count:]
    ordered = np.take_along_axis(scores, picks, axis=1)
    mid = (ordered[:, count-1:count] + ordered[:, count:count+1]) / 2
    prob = mid - bias[picks] + 1e-4 * np.sign(np.arange(2*count) - count + .5)
    valid = ((prob > 0) & (prob < 1)).all(axis=1)
    prob = np.clip(prob, 1e-10, 1 - 1e-10)
    delta = np.log(prob/(1-prob)) - np.take_along_axis(logits, picks, axis=1)
    rows_g = gate.T[picks].astype(np.float64)
    gram = rows_g @ rows_g.transpose(0, 2, 1)
    dual = np.linalg.solve(gram, delta[..., None])
    norm = np.sqrt(np.einsum('ni,ni->n', delta, dual[..., 0]))
    return np.where(valid, norm, np.inf)


def cpp_head(model, inverse, spread, call):
    factors = [inverse, model.mean, model.coeff, model.gate.T, model.offset, model.bias, spread]
    if model.down is not None:
        factors += [model.down.T, model.up.T]
    arrays = [np.ascontiguousarray(a, dtype=np.float32) for a in factors]
    ptrs = (ct.c_void_p * 9)(*(a.ctypes.data for a in arrays))
    ids = np.empty(10, np.int32)
    margins = np.empty(10, np.float32)
    logits = np.empty(512, np.float32)
    outputs = [x.ctypes.data for x in (ids, margins, logits)]

    def invoke(shortcut, attention, drift):
        if not arrays or call(ptrs, shortcut.ctypes.data, attention.ctypes.data, drift.ctypes.data, *outputs) != 10:
            raise RuntimeError('Invalid worker result')
        return ids, margins, logits
    return invoke


def main():
    ap = arguments()
    ap.add_argument('--worker', required=True, help='Trusted, locally built worker.so')
    ap.set_defaults(leads=['h3'])
    args = ap.parse_args()
    lib = ct.CDLL(args.worker)
    call = lib.laplace_probe
    call.argtypes = [ct.c_void_p] * 7
    call.restype = ct.c_int
    tensors = weights(args.model)
    reqs = list(requests(args.bench))
    train = [r for r in reqs if r.split == 'train']
    held = [r for r in reqs if r.split.startswith(args.split)]
    blocks = train[0].ds.moe_blocks
    lengths = [len(r.index) for r in held]
    n = sum(len(r.index) for r in train)
    labels = np.concatenate([r.ids for r in held])
    for lead in args.leads:
        h = int(lead[1:])
        if not 1 <= h < 28 or args.rank not in (0, 64):
            raise ValueError('Invalid worker dimensions')
        heads, ratios, held_inputs = [], [], []
        err = mismatches = 0
        for m in range(h, 28):
            b, src = blocks[m], blocks[m-h]
            w = tensors[f'blk.{b}.ffn_gate_inp.weight']
            bias = tensors[f'blk.{b}.exp_probs_b.bias']
            gain = tensors[f'blk.{b}.ffn_pre_exp_norm.weight']
            gate = (w * gain).T
            inv = np.stack([tensors[f'blk.{src}.ffn_pre_exp_norm.weight'], tensors[f'blk.{src}.attn_norm.weight']])
            inv = remove_gain(np.ones_like(inv), inv)
            raw = np.stack([rows(train + held, src, m-h), rows(train + held, src)], axis=1)
            x = raw * inv
            target = rows(train + held, b, m)
            y = remove_gain(target, gain)
            model = fit(x[:n], y[:n], gate, bias, args.rank)
            pred = model.logits(x[n:])
            truth = target @ w.T
            drift = prior_error(truth[n:] - pred, lengths)
            if not args.rank:
                u = (x[n:] - model.mean) * model.coeff
                diff = y[n:] - (u.sum(axis=1) + y[:n].mean(axis=0))
                radii = swap_radius(pred, bias, gate)
                ratios.extend(radii / np.linalg.norm(diff, axis=1))
            base = fit(x[:n], y[:n], gate, bias) if args.rank else model
            spread = np.sqrt(np.mean((truth[:n] - base.logits(x[:n]))**2, axis=0))
            invoke = cpp_head(model, inv, spread, call)
            heads.append(invoke)
            held_inputs.append((raw[n:].copy(), drift))
            ref_ids, ref_margin = contenders(pred + drift, bias, spread)
            for j, pair in enumerate(raw[n:n+16]):
                ids, margins, logits = invoke(pair[0], pair[1], drift[j])
                err = max(err, np.max(abs(logits - pred[j])))
                mismatches += len(set(ref_ids[j]) - set(ids))
                if np.array_equal(ref_ids[j], ids):
                    np.testing.assert_allclose(margins, ref_margin[j], atol=.003, rtol=.003)
        elapsed = []
        for j in range(min(len(labels), 96)):
            for invoke, (raw, drift) in zip(heads, held_inputs):
                start = time.perf_counter_ns()
                invoke(raw[j, 0], raw[j, 1], drift[j])
                elapsed.append((time.perf_counter_ns() - start)/1000)
        print(lead, 'max_abs', err, 'different picks', mismatches, 'us p50/p95/p99', np.percentile(elapsed, [50, 95, 99]),
              'ms/t', np.mean(elapsed)*len(heads)/1000)
        if ratios:
            print('swap5 median radius/error', np.median(ratios), 'inside error ball', np.mean(np.asarray(ratios) <= 1))


if __name__ == '__main__':
    main()
