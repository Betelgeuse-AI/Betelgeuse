#!/usr/bin/env python3
"""First GDP key projection on reconstructed real token inputs, independent of the logit gate."""

import argparse
import zlib
from pathlib import Path

import numpy as np

from audit_checkpoint_manifest import SafetensorsReader, bf16_u16_to_f32
from export_trace import load_nct1


def run(model, trace):
    reader = SafetensorsReader(model)
    _, rec = load_nct1(trace)
    ids = rec[::28]['token_id']
    ids = ids[ids >= 0][:256]
    if len(ids) != 256:
        raise ValueError('Need 256 input tokens')
    key = 'tok_embeddings.weight'
    dtype, shape, start, _ = reader.meta(key)
    assert dtype == 'BF16' and shape == [262144, 3072]
    table = np.memmap(model / reader.tensor_to_shard[key], '<u2', 'r', start, tuple(shape))
    x = bf16_u16_to_f32(table[ids])

    def tensor(key):
        dtype, _, data = reader.read_np('layers.0.' + key)
        return bf16_u16_to_f32(data) if dtype == 'BF16' else data

    x *= (1 / (1 + np.exp(-tensor('attention_connection.reader.read_logit')))).sum()
    x /= np.sqrt(np.mean(x ** 2, axis=1, keepdims=True) + 1e-5)
    x *= tensor('attention_norm.weight')
    w = tensor('attention.wk.weight')[:1024]
    reader.close()
    importance = np.mean(x[:128] ** 2, axis=0)
    ref = x[128:] @ w.T
    for mode in ('channel', 'g32', 'aware', 'outlier'):
        group = w.shape[1] if mode == 'channel' else 32
        gain = (importance / importance.mean()).clip(0.01, 100) ** 0.25 if mode == 'aware' else 1
        a = (w * gain).reshape(-1, group).copy()
        if mode == 'outlier':
            ij = np.arange(len(a)), np.abs(a).argmax(axis=1)
            saved = a[ij].copy()
            a[ij] = 0
        peak = np.abs(a).max(axis=1, keepdims=True)
        q = np.rint(a * (127 / np.where(peak == 0, 1, peak))).astype(np.int8)
        approx = q * (peak / 127)
        if mode == 'outlier':
            approx[ij] = saved
        y = (x[128:] / gain) @ approx.reshape(w.shape).T
        print(mode, 'output NMSE', np.sum((ref - y)**2) / np.sum(ref**2))
        if mode not in ('channel', 'g32'):
            continue
        hist = np.bincount(q.ravel().view('u1'), minlength=256) / q.size
        print('entropy', -np.sum(hist[hist > 0] * np.log2(hist[hist > 0])))
        mag = (np.abs(q) | ((q < 0).astype('u1') << 7)).astype('u1')
        planes = np.packbits(np.unpackbits(mag.ravel().reshape(-1, 1), axis=1).T, axis=1)
        assert np.array_equal(np.packbits(np.unpackbits(planes, axis=1).T, axis=1).reshape(mag.shape), mag)
        assert np.array_equal(np.where(mag >= 128, -1, 1) * (mag & 127), q)
        for payload in (q, planes):
            code = zlib.compress(payload.tobytes(), 1)
            assert zlib.decompress(code) == payload.tobytes()
            print('zlib BPW', 8 * len(code) / q.size)
        # One short/long flag per octet. Short form drops the redundant sign plane.
        fits = ((q >= -64) & (q < 64)).reshape(-1, 8).all(1)
        print('7/8-bit octet BPW before offsets', 8.125 - fits.mean())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('trace', type=Path)
    args = p.parse_args()
    run(args.model, args.trace)
