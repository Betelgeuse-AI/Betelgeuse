"""Cross-check the streaming C++ history against independent batch prefix solves."""

import ctypes as ct
import time

import numpy as np

from corpus import requests, weights
from experiment import arguments, remove_gain, rows


def main():
    ap = arguments()
    ap.set_defaults(leads=['h2'])
    ap.add_argument('--worker', required=True, help='Trusted local shared library built from worker.cpp')
    args = ap.parse_args()
    lib = ct.CDLL(args.worker)
    lib.laplace_create.restype = ct.c_void_p
    lib.laplace_step.argtypes = [ct.c_void_p]*8 + [ct.c_uint64]
    lib.laplace_release.argtypes = [ct.c_void_p]
    tensors = weights(args.model)
    held = [r for r in requests(args.bench) if r.split.startswith(args.split)]
    blocks = held[0].ds.moe_blocks
    for lead in args.leads:
        h = int(lead[1:])
        if not 1 <= h < 28:
            raise ValueError('Invalid lead')
        with np.load(args.out / f'{args.split}_{lead}.npz') as preds:
            ref = preds['secant_id']
            margins = preds['secant_margin']
        heads = []
        for m in range(h, 28):
            src, b = blocks[m-h], blocks[m]
            gain = tensors[f'blk.{src}.ffn_pre_exp_norm.weight']
            inv = remove_gain(np.ones_like(gain), gain)
            bias = tensors[f'blk.{b}.exp_probs_b.bias']
            w = tensors[f'blk.{b}.ffn_gate_inp.weight']
            gate = w * tensors[f'blk.{b}.ffn_pre_exp_norm.weight']
            raw = rows(held, src, m-h)
            truth = rows(held, b, m) @ w.T
            if any(not a.flags.c_contiguous or a.dtype != np.float32 for a in (raw, inv, gate, bias, truth)):
                raise ValueError('Invalid inputs for probe')
            heads.append((raw, inv, gate, bias, truth))
        ids = np.empty(10, dtype=np.int32)
        gap = np.empty(10, dtype=np.float32)
        elapsed = []
        wrong = 0
        error = 0.
        t = 0
        for r in held:
            states = [lib.laplace_create() for _ in heads]
            try:
                for _ in r.index:
                    for j, (raw, inv, gate, bias, truth) in enumerate(heads):
                        ptrs = [a.ctypes.data for a in (raw[t], inv, gate, bias, ids, gap, truth[t])]
                        start = time.perf_counter_ns()
                        n = lib.laplace_step(states[j], *ptrs, t)
                        elapsed.append((time.perf_counter_ns() - start)/1000)
                        if n != 10:
                            raise ValueError('C++ state transition failed')
                        wrong += len(set(ids) - set(ref[t, j]))
                        if np.array_equal(ids, ref[t, j]):
                            error = max(error, np.max(np.abs(gap - margins[t, j])))
                    t += 1
            finally:
                for state in states:
                    lib.laplace_release(state)
        print(lead, 'heads', len(elapsed), 'pick differences', wrong, 'max gap error on equal orders', error,
              'us p50/p95/p99', np.percentile(elapsed, [50, 95, 99]), 'ms/t', sum(elapsed)/t/1000)


if __name__ == '__main__':
    main()
