#!/usr/bin/env python3
"""Test the native probe with synthetic tensors. No pretrained parameter data is read."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def fixture(header: Path, dest: Path) -> None:
    with header.open('rb') as src:
        size = src.read(8)
        if int.from_bytes(size, 'little') != 16104:
            raise ValueError('Expected the 594b238 SpanCast F32 safetensors header')
        raw = src.read(16104)
    tensors = json.loads(raw)
    rng = np.random.default_rng(121)
    with dest.open('xb') as out:
        out.write(size + raw)
        for name, tensor in tensors.items():
            if name == '__metadata__':
                continue
            a, b = tensor['data_offsets']
            if tensor['dtype'] != 'F32' or a + 16112 != out.tell() or not a < b <= 394327920 or (b-a) % 4:
                raise ValueError('Bad tensor bounds')
            n = (b-a)//4
            if 'norm' in name or name.endswith(('w_n', 'w_n2')):
                data = np.ones(n, dtype=np.float32)
            else:
                data = rng.standard_normal(n, dtype=np.float32) * .025
            data.tofile(out)
        if out.tell() != 394344032:
            raise ValueError('Incomplete tensor layout')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('binary', 'header', 'tokenizer', 'target'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    cg = Path('/sys/fs/cgroup' + Path('/proc/self/cgroup').read_text().strip().split('::')[-1])
    if int((cg/'memory.max').read_text()) != 14*1024**3 or int((cg/'memory.swap.max').read_text()) != 0:
        parser.error('Require MemoryMax=14G MemorySwapMax=0')
    locks = []
    for path in [Path.home()/'bench/n41-gpu.lock', Path('/tmp/betelgeuse-gpu.lock')]:
        locks.append(path.open('a'))
        fcntl.flock(locks[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('BEL_', 'LLAMA_ARG_'))}
    env.update(BEL_NEMO_BASINKV='1', BEL_NEMO_STABLE_INDEXER='1', BEL_NEMO_VICTIM_MIB='6144',
               BEL_NEMO_EARLY_ROUTE='1', BEL_NEMO_LAYER_PREFILL='0', BEL_NEMO_BKV_PROMPT_MT='1',
               BEL_NEMO_IQ2_SCALABLE_PREFILL='1', BEL_NEMO_ROUTE_HISTORY='1', BEL_PHASE_PREFILL='0')
    with tempfile.TemporaryDirectory(dir=Path.home()/'bench') as scratch:
        weights = Path(scratch)/'synthetic.safetensors'
        fixture(args.header, weights)
        cmd = [args.binary.resolve(), weights, args.tokenizer]
        probe = json.loads(subprocess.check_output(cmd, input=b'def subtract(x, y): return x - y\n', env=env))
        if probe['input'] != [509, 12757, 8, 88, 12, 419, 334, 414, 547, 386, 419, 199]:
            raise RuntimeError('Byte BPE regression')
        if len(probe['paths']) != 9 or any(len(path) != 8 for path in probe['paths']):
            raise RuntimeError('Unexpected tree shape')
        for text, n, temp in [(b'def add(x, y): return x + y\n', 24, '0'),
                              (b'[INST]Suggest four imaginative names for an imaginary city. Only names.[/INST]\n', 44, '1.2')]:
            ref = None
            for mode in ('ordinary', 'diagnostic', 'auto'):
                run = cmd + [args.target, mode, str(n), temp]
                result = json.loads(subprocess.check_output(run, input=text, env=env))
                tokens = result.pop('ids')
                if ref is None:
                    ref = tokens
                if tokens != ref or len(tokens) != n or (mode == 'diagnostic' and not result['rounds']):
                    raise RuntimeError(f'Invalid continuation or missing verification: {mode}')
                print('synthetic', mode, temp, result, flush=True)


if __name__ == '__main__':
    main()
