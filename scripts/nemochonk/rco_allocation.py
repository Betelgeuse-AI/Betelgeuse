#!/usr/bin/env python3
"""Translate the Nano RCO allocation to llama-quantize overrides and audit a local GGUF."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'gguf-py'))
import gguf


def read_allocation(path):
    types = {}
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip() or line.startswith('#'):
            continue
        match = re.fullmatch(r'([A-Za-z0-9_.]+):\s+([A-Z0-9_]+)', line)
        if not match or match[1] in types:
            raise ValueError(f'{path}:{i}: invalid or duplicate tensor')
        types[match[1]] = gguf.GGMLQuantizationType[match[2]]
    return types


def tensors(path, names):
    reader = gguf.GGUFReader(path)
    if reader.get_field('general.architecture').contents() != 'nemochonk':
        raise ValueError(f'{path}: expected nemochonk')
    found = {t.name: t for t in reader.tensors}
    if len(found) != len(reader.tensors) or found.keys() != names:
        raise ValueError(f'{path}: duplicate or mismatched tensors: {sorted(names ^ found.keys())[:10]}')
    return found


def sample_rows(tensor):
    # Sample the same rows across all blocks without expanding whole expert matrices.
    rows = tensor.data.reshape(-1, tensor.data.shape[-1])
    idx = np.linspace(0, len(rows) - 1, min(len(rows), 16), dtype=int)
    return gguf.dequantize(rows[idx], tensor.tensor_type).astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('allocation', type=Path)
    parser.add_argument('--rules', type=Path, help='write a new tensor-type-file')
    parser.add_argument('--check', type=Path, help='check output layout and sample reconstruction error')
    args = parser.parse_args()
    types = read_allocation(args.allocation)
    src = tensors(args.source, types.keys())
    dst = tensors(args.check, types.keys()) if args.check else None
    totals = Counter()
    errors = defaultdict(lambda: np.zeros(3))
    for name, qt in types.items():
        t = src[name]
        block, size = gguf.GGML_QUANT_SIZES[qt]
        if int(t.shape[0]) % block:
            raise ValueError(f'{name}: row is not divisible by {block}')
        n = int(t.n_elements)
        nb = n // block * size
        totals['bytes'] += nb
        totals['weights'] += n
        if name != 'token_embd.weight':
            totals['non_embd_bytes'] += nb
            totals['non_embd_weights'] += n
        if '_exps.weight' in name:
            totals['routed_bytes'] += nb
        if dst is not None:
            out = dst[name]
            if out.tensor_type != qt or not np.array_equal(t.shape, out.shape) or out.n_bytes != nb:
                raise ValueError(f'{name}: expected {qt.name} {t.shape}, got {out.tensor_type.name} {out.shape}')
            if t.tensor_type != qt:
                x, y = sample_rows(t), sample_rows(out)
                if not np.isfinite(y).all():
                    raise ValueError(f'{name}: non-finite sampled weights')
                errors[qt.name] += ((x*x).sum(), (y*y).sum(), (x*y).sum())
    print(f'{len(types)} tensors: {dict(Counter(q.name for q in types.values()))}')
    print(f"{totals['bytes']} tensor bytes, {totals['routed_bytes']} routed bytes, "
          f"{8*totals['bytes']/totals['weights']:.5f} bpw, {8*totals['non_embd_bytes']/totals['non_embd_weights']:.5f} bpw excluding embeddings")
    for name, (xx, yy, xy) in sorted(errors.items()):
        print(f'{name}: sampled cosine {xy/np.sqrt(xx*yy):.6f}, relative RMSE {np.sqrt(max(0, xx+yy-2*xy)/xx):.6f}')
    if args.rules:
        with args.rules.open('x') as f:
            for name, qt in types.items():
                print(f"^{name.replace('.', '[.]')}$={qt.name}", file=f)


if __name__ == '__main__':
    main()
