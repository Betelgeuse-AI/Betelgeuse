#!/usr/bin/env python3
"""Incremental single-slot N46 ladder. Run inside the documented systemd scope."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import threading
import time
import uuid

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import n32_continuum_test as continuum

RUNG = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1047552]
SHA = 'b336b0b4dec969e1bcb53b7b3891fe3ce6c04d2b5093ef03f67e0a591a2f9136'
MODEL = Path.home() / 'Models/NemoChonk-Nano-95B-A7B-RCO-IQ2_XXS-local.gguf'
PORT = continuum.DEFAULT_PORT
URL = f'http://127.0.0.1:{PORT}'
CG = Path('/sys/fs/cgroup' + Path('/proc/self/cgroup').read_text().strip().split('::')[-1])


def counter(key):
    return int((CG / key).read_text())


def checkpoint(action, name, **kwargs):
    t = time.monotonic()
    r = requests.post(URL + '/continuum/' + action, json=dict(id_slot=0, name=name, **kwargs), timeout=3600)
    r.raise_for_status()
    if not r.json().get('ok'):
        raise RuntimeError(action + ' failed')
    return 1000 * (time.monotonic() - t)


def generate(prompt, n):
    body = dict(id_slot=0, prompt=prompt, n_predict=n, temperature=0, seed=42, ignore_eos=True,
                return_tokens=True, cache_prompt=True, stream=True)
    ids, text, times = [], [], []
    timing = None
    with requests.post(URL + '/completion', json=body, stream=True, timeout=7200) as r:
        r.raise_for_status()
        for line in r.iter_lines(chunk_size=1):
            if not line.startswith(b'data: '):
                continue
            msg = json.loads(line[6:])
            if msg.get('stop'):
                timing = msg['timings']
                break
            ids.extend(msg['tokens'])
            text.append(msg['content'])
            times.append(time.monotonic())
    if not timing or len(ids) != n or len(times) != n:
        raise RuntimeError('Incomplete stream')
    return ids, ''.join(text), times, timing


def write(out, rows):
    for ext in ('csv', 'json'):
        tmp = out / ('results.' + ext + '.tmp')
        with tmp.open('w') as f:
            if ext == 'json':
                json.dump(rows, f, indent=2)
            else:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(tmp.with_suffix(''))


def ladder(args, out, vram):
    tok = lambda s: continuum.tokenize(PORT, s, add_special=False)
    prefix = continuum.tokenize(PORT, 'Archive of independent field reports.\n')
    filler = tok(continuum.n19.build_diverse_text(8192))
    keys = ['amber-781', 'orchid-394', 'canyon-652']
    path = out / 'results.json'
    rows = json.loads(path.read_text()) if path.exists() else []
    restore = lambda name: checkpoint('restore', name, expert_mode='preserve', verify_checksums=True, restore_reuse_policy=False)
    prev = 0
    for i, size in enumerate(RUNG):
        if size > args.until:
            break
        suffix = tok('\n[INST]List the exact archive codes for stations A, B and C, in order. Codes only.[/INST]')
        for j, key in enumerate(keys):
            target = prev + (size - prev) * (1 + 4*j) // 10
            prefix.extend((filler * ((target-len(prefix))//len(filler)+1))[:target-len(prefix)])
            prefix.extend(tok(f'\nStation {"ABC"[j]} archive code: {key}.\n'))
        prefix.extend((filler * (size//len(filler)+1))[:size-len(prefix)-len(suffix)])
        prefix.extend(suffix)
        digest = hashlib.sha256(json.dumps(prefix).encode()).hexdigest()
        if i < len(rows):
            if (rows[i]['size'], rows[i]['prefix']) != (size, digest):
                raise RuntimeError('Incompatible prompt')
            if i == len(rows)-1:
                restore(rows[i]['name'])
            prev = size
            continue
        name = f'iq2_{size}_{uuid.uuid4().hex}'
        before = continuum.n19.read_nvme_sectors()
        start = prev
        ms = 0
        while start < size:
            end = min(size, start+4096)
            _, _, _, timing = generate(prefix[:end], 1)
            if timing['cache_n'] != start or timing['prompt_n'] != end-start:
                raise RuntimeError(f'Prefix was reprocessed: {timing}')
            ms += timing['prompt_ms']
            start = end
        filled = continuum.n19.read_nvme_sectors()
        save = checkpoint('save', name, pin=True, save_experts=False, include_logits=True)
        query = prefix + tok('\n')
        begin = continuum.n19.read_nvme_sectors()
        ids, text, times, timing = generate(query, args.gen)
        after = continuum.n19.read_nvme_sectors()
        latency = restore(name)
        replay, _, _, check = generate(query, args.gen)
        if ids != replay or timing['cache_n'] != size or check['cache_n'] != size:
            raise RuntimeError('Greedy parity or checkpoint reuse failed')
        restore(name)
        n = len(ids)
        rolling = [16/(times[k]-times[k-16]) for k in range(16,n)]
        row = dict(size=size, name=name, prefix=digest, gen=n, pp_s=1000*(size-prev)/ms,
                   tok_s=(n-1)/(times[-1]-times[0]), sustained=(n//2)/(times[-1]-times[-1-n//2]),
                   p10=statistics.quantiles(rolling, n=10, method='inclusive')[0], parity=True,
                   hits=sum(key in text for key in keys), save_ms=save, restore_ms=latency,
                   pp_read=filled[0]-before[0], pp_write=filled[1]-before[1],
                   query_read=after[0]-begin[0], query_write=after[1]-begin[1],
                   ram_peak=counter('memory.peak'), swap=counter('memory.swap.current'), vram_mib=max(vram))
        rows.append(row)
        write(out, rows)
        print(row, flush=True)
        prev = size


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--until', type=int, choices=RUNG, default=4096)
    p.add_argument('--gen', type=int, default=64)
    p.add_argument('--gpu', type=int, default=8192)
    p.add_argument('--host', type=int, default=8192)
    p.add_argument('--idx-mib', type=int, choices=(64, 96, 128, 256), help='Cap the stage-1 indexer VRAM budget')
    p.add_argument('--kv-mib', type=int, choices=(24, 36, 64, 128, 256, 512), default=24)
    p.add_argument('--ubatch', type=int, choices=(16, 32, 64, 128, 256, 512), default=16)
    p.add_argument('--exact-f16', '--exact-4k', action='store_true', help='Use mapped F16 index keys and exact GPU selection through 128K')
    args = p.parse_args()
    if args.exact_f16 and args.until > 131072:
        p.error('--exact-f16 retains F16 keys and is limited to 128K')
    if not 18 <= args.gen <= 512:
        p.error('Choose 18..512 generated tokens')
    if counter('memory.max') != 14*1024**3 or counter('memory.swap.max') != 0:
        p.error('Require MemoryMax=14G MemorySwapMax=0')
    locks = []
    for path in [Path.home()/'bench/n41-gpu.lock', Path('/tmp/betelgeuse-gpu.lock')]:
        locks.append(path.open('a'))
        fcntl.flock(locks[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
    continuum.gpu_free_check()
    with MODEL.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != SHA:
            p.error('Not the validated local IQ2_XXS file')
    out = args.out.resolve() / (SHA + '-f16-idx-v1')
    out.mkdir(parents=True, exist_ok=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith(('BEL_', 'LLAMA_ARG_'))}
    env.update(BEL_PHASE_PREFILL='0', BEL_PREFILL_MIN_TOKENS='2097152', BEL_CONTINUUM_DIR=str(out/'store'),
               BEL_NEMO_BASINKV='1', BEL_NEMO_BASINKV_RAM_MIB=str(args.kv_mib), BEL_NEMO_BASINKV_SSD=str(out/'kv'),
               BEL_NEMO_IDX_INFINITY='1', BEL_NEMO_IDX_SSD=str(out/'idx'), BEL_NEMO_STABLE_INDEXER='1',
               BEL_NEMO_LAYER_PREFILL='0', BEL_NEMO_EARLY_ROUTE='1', BEL_NEMO_BKV_PROMPT_MT='1',
               BEL_NEMO_VICTIM_MIB=str(args.host))
    if args.idx_mib is not None:
        env['BEL_NEMO_IDX_VRAM_MIB'] = str(args.idx_mib)
    if args.ubatch > 16:
        env['BEL_NEMO_IQ2_SCALABLE_PREFILL'] = '1'
    if args.exact_f16:
        env.update(BEL_NEMO_IDX_S2_BITS='16', BEL_NEMO_IDX_GPU_EXACT='1')
    cmd = [str(args.binary), '-m', str(MODEL), '-ngl', '99', '--cpu-moe', '--moe-cache-mib', str(args.gpu),
           '-c', str(args.until+1024), '-b', '512', '-ub', str(args.ubatch), '-np', '1', '-t', '6', '-ctk', 'f16', '-ctv', 'f16',
           '--no-webui', '--no-warmup', '--ctx-checkpoints', '0', '--port', str(PORT)]
    with (out/'server.log').open('a') as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        vram = [0]
        def monitor():
            while proc.poll() is None:
                vram[0] = max(vram[0], continuum.gpu_mem_used_mib())
                time.sleep(1)
        try:
            threading.Thread(target=monitor, daemon=True).start()
            continuum.n19.wait_health(PORT, proc)
            ladder(args, out, vram)
        finally:
            continuum.n19.stop_server(proc, log)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
