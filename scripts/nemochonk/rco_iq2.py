#!/usr/bin/env python3
"""Offline two-pass Nano IQ2 conversion. This is not a GSQ trainer."""

import argparse
import ctypes
import hashlib
import os
from pathlib import Path

import numpy as np

from rco_allocation import gguf, read_allocation, tensors


GRIDS = {'IQ2_XXS': 256, 'IQ2_XS': 512, 'IQ2_S': 1024}


def routed(name, qt):
    return name.endswith('_exps.weight') and qt.name in GRIDS


def encode(args, types, source):
    lib = ctypes.CDLL(str(args.library.resolve()))
    kernel = lib.encode_iq2
    kernel.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_int, ctypes.c_int, ctypes.c_int]
    kernel.restype = ctypes.c_int
    matrix = gguf.GGUFReader(args.imatrix)
    stats = {t.name.removeprefix('prefill_stage.'): t.data for t in matrix.tensors}
    args.stage.mkdir(exist_ok=False)
    for name, qt in types.items():
        if not routed(name, qt):
            continue
        t = source[name]
        cols, rows, experts = map(int, t.shape)
        if t.tensor_type.name != 'MXFP4' or (cols, rows) not in [(4096, 768), (768, 4096)] or experts != 512:
            raise ValueError(f'{name}: expected native Nano MXFP4 experts')
        counts = stats[name + '.counts'].reshape(experts)
        sums = stats[name + '.in_sum2'].reshape(experts, cols)
        if not np.isfinite(counts).all() or np.any(counts < 0) or not np.any(counts):
            raise ValueError(f'{name}: invalid expert counts')
        weights = np.ascontiguousarray(sums / np.maximum(1, counts[:, None]), dtype=np.float32)
        weights[counts == 0] = 1
        if not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError(f'{name}: invalid importance weights')
        if name.endswith('ffn_down_exps.weight'):
            # Give channels inactive in the short calibration pass a nonzero cost.
            weights += 0.05 * weights.mean(axis=1, keepdims=True)
        data = t.data
        shape = gguf.quant_shape_to_byte_shape((experts, rows, cols), qt)
        out = np.empty(shape, np.uint8)
        if not data.flags.c_contiguous or data.nbytes != experts*rows*(cols//32)*17:
            raise ValueError(f'{name}: invalid MXFP4 storage')
        print(name, qt.name, flush=True)
        if kernel(GRIDS[qt.name], data.ctypes.data, weights.ctypes.data, out.ctypes.data, cols, rows, experts):
            raise RuntimeError(f'{name}: CUDA encoding failed')
        with (args.stage / name).open('xb') as f:
            out.tofile(f)
    (args.stage / 'complete').write_text(hashlib.sha256(args.allocation.read_bytes()).hexdigest())


def pack(args, types, source):
    if (args.stage / 'complete').read_text() != hashlib.sha256(args.allocation.read_bytes()).hexdigest():
        raise ValueError('Incomplete IQ2 pass')
    tmp = args.output.with_suffix('.gguf.part')
    if args.output.exists() or tmp.exists():
        raise FileExistsError(args.output)
    reader = gguf.GGUFReader(args.input)
    writer = gguf.GGUFWriter(tmp, arch='nemochonk')
    for key, field in reader.fields.items():
        if key.startswith('GGUF.') or key == 'general.architecture':
            continue
        ty = field.types[0]
        sub = field.types[-1] if ty == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(key, field.contents(), ty, sub_type=sub)
    for name, t in source.items():
        qt = types[name]
        data = t.data
        if routed(name, qt):
            if t.tensor_type.name != 'MXFP4':
                raise ValueError(f'{name}: expected unmodified experts in the intermediate GGUF')
            path = args.stage / name
            shape = gguf.quant_shape_to_byte_shape(tuple(reversed(t.shape.tolist())), qt)
            if path.stat().st_size != int(np.prod(shape)):
                raise ValueError(f'{name}: incorrect staged size')
            data = np.memmap(path, dtype=np.uint8, mode='r', shape=shape)
        elif t.tensor_type != qt:
            raise ValueError(f'{name}: expected {qt.name}, got {t.tensor_type.name}')
        writer.add_tensor(name, data, raw_dtype=qt)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    os.link(tmp, args.output)
    tmp.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='native GGUF for encoding, intermediate GGUF for packing')
    parser.add_argument('allocation', type=Path)
    parser.add_argument('stage', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--imatrix', type=Path, help='encode routed IQ2 weights using this calibration GGUF')
    mode.add_argument('--output', type=Path, help='pack the two passes to a new GGUF')
    parser.add_argument('--library', type=Path, default=Path('iq2.so'))
    args = parser.parse_args()
    types = read_allocation(args.allocation)
    source = tensors(args.input, types.keys())
    if args.imatrix:
        encode(args, types, source)
    else:
        pack(args, types, source)


if __name__ == '__main__':
    main()
