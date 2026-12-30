#!/usr/bin/env python3
"""N24 native decode: run in a MemoryMax=14G scope, with an idle GPU. Keep output private."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path

import requests

import n19_prefill_test as n19
from n21_bench import REUSE_PATH, build_prompt_tokens, poll_proc_mem

PORT = 18452
GEN = 512
SHORT_PROMPTS = [
    ("code", "Write a thread-safe C++20 bounded MPMC ring buffer with acquire-release atomics, power-of-two capacity, try_push, try_pop, and explain the ABA prevention invariant in detail."),
    ("reasoning", "A warehouse has three conveyor belts A, B, and C feeding two sorting stations. Belt A delivers 42 crates per hour with 4% defects, B delivers 58 crates with 7% defects, and C delivers 35 crates with 2% defects. Derive the exact conditional probability that a defective crate came from B, then optimize the inspection budget if checking costs $1.50 and missing a defect costs $18."),
    ("prose", "Write a 1500-word literary travel essay in the first person about riding an overnight ferry from Helsinki to Stockholm in late winter. Use dialogue, changing light and the geography of the archipelago to carry the story."),
    ("structured", "Produce a detailed PostgreSQL schema and indexing plan for a multi-tenant observability pipeline handling 250k events/sec with 90-day retention, partitioning, materialized rollups, retention pruning, and JSONB payload querying without bloating B-tree indexes."),
    ("transition", "Compare two completely different architectures: first summarize how B-trees maintain balance during concurrent latch-crabbing writes in OLTP engines; then pivot immediately to explaining how rotary positional embeddings interact with grouped-query attention KV caching during long-context autoregressive decoding."),
]
WARM = 'Write a long museum audio guide for an exhibition on ocean navigation, from Polynesian wayfinding to the development of accurate marine chronometers. Describe the instruments, observations, and social history in detail.'


def complete(prompt: str | list[int]) -> dict:
    times = []
    sectors = []
    ids = []
    text = []
    if isinstance(prompt, str):
        prompt = '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]' + prompt + '[/INST]'
    start = n19.read_nvme_sectors()[0]
    body = dict(prompt=prompt, n_predict=GEN, temperature=0.0, cache_prompt=False,
                seed=42, ignore_eos=False, return_tokens=True, stream=True)
    with requests.post(f'http://127.0.0.1:{PORT}/completion', json=body, stream=True, timeout=600) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if not line.startswith(b'data: '):
                continue
            data = json.loads(line[6:])
            if data['stop']:
                timing = data['timings']
                break
            times.append(time.monotonic())
            sectors.append(n19.read_nvme_sectors()[0] - start)
            ids.extend(data['tokens'])
            text.append(data['content'])
    if timing['predicted_n'] != GEN or len(times) != GEN:
        raise ValueError((timing, len(times), len(ids)))
    rolling = [64 / (times[i] - times[i - 64]) for i in range(64, GEN)]
    return dict(timing=timing, first16=15 / (times[15] - times[0]), first128=127 / (times[127] - times[0]),
                overall=(GEN - 1) / (times[-1] - times[0]), after128=(GEN - 128) / (times[-1] - times[127]),
                median=statistics.median(rolling), p10=statistics.quantiles(rolling, n=10, method='inclusive')[0],
                decode_mb=(sectors[-1] - sectors[0]) / 1e6 / (GEN - 1), request_mb=sectors[-1] / 1e6 / GEN,
                words=len(set(''.join(text).split())), n_ids=len(ids), unique=len(set(ids)),
                grams4=len(set(zip(ids, ids[1:], ids[2:], ids[3:]))),
                prompt_digest=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                digest=hashlib.sha256(json.dumps([ids, text]).encode()).hexdigest(), times=times, sectors=sectors)


def run(args, name: str, prompt: str, length: int = 0) -> None:
    if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']).strip():
        raise RuntimeError('GPU busy')
    base = args.out / name
    env = {k: v for k, v in os.environ.items() if not k.startswith('BEL_NEMO_')}
    for k in ('SINGLE_PASS NO_SHADOW EARLY_ROUTE BF16_GEMV BF16_WINDOW BF16_DENSE BF16_EXACT BF16_PROJECTIONS '
              'BF16_C42 BF16_ROW7 BF16_ROWOFF BF16_768 ASYNC_EVENT SUBMIT_FIRST REUSE_GPU NO_PF_RESERVE SPLIT2 '
              'LAYER_PREFILL BASINKV SCHED_MODE').split():
        env['BEL_NEMO_' + k] = '1'
    env.update(BEL_NEMO_NSS=n19.NSS, BEL_NEMO_REUSE=REUSE_PATH, BEL_NEMO_VICTIM_MIB=str(args.host),
               BEL_NEMO_REUSE_THRESH='95', BEL_NEMO_ROUTER_BF16='2', BEL_NEMO_MXFP4_FAST='0',
               BEL_NEMO_NSS_DEPTH='10', BEL_NEMO_HOST_SAMPLE='0', BEL_NEMO_EXP_SEG_KB='256',
               BEL_PHASE_PREFILL='0', BEL_PREFILL_MIN_TOKENS='2097152', BEL_NEMO_PF_MIN='512',
               LLAMA_MOE_CACHE_TRACE=str(base.with_suffix('.mct')))
    if length:
        env.update(BEL_NEMO_PF_CHUNK='65536', BEL_NEMO_PF_SLAB='32', BEL_NEMO_PF_TILE='1024',
                   BEL_NEMO_PF_IO_QD='4', BEL_NEMO_PF_IO_MB='2')
    for option in args.env:
        k, v = option.split('=', 1)
        env['BEL_NEMO_' + k] = v
    ot = '^blk[.][0-9]+[.](attn_(q|k|v|gate|output)|ffn_gate_inp)[.]weight$=CPU'
    cmd = [args.binary, '-m', n19.MODEL, '-ngl', '99', '--cpu-moe', '-ot', ot, '--moe-cache-mib', str(args.gpu),
           '-c', str(length + 4096), '-b', '65536' if length else '2048', '-ub', '32', '-ctk', 'f16', '-ctv', 'f16',
           '-np', '1', '-t', '6', '--no-webui', '--no-warmup', '--ctx-checkpoints', '0', '--port', str(PORT)]
    log = base.with_suffix('.log').open('x')
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    mem = {}
    stop = threading.Event()
    monitor = threading.Thread(target=poll_proc_mem, args=(proc.pid, stop, mem), daemon=True)
    monitor.start()
    try:
        n19.wait_health(PORT, proc, timeout=240)
        if name == 'agent':
            import n41_session
            n41_session.run(args.out, PORT)
            return
        for domain, value in [(name, build_prompt_tokens(PORT, length, 'analysis') if length else prompt)] + ([('warm', WARM)] if name == 'transition' else []):
            result = complete(value)
            print(domain, {k: v for k, v in result.items() if k not in ('times', 'sectors')}, flush=True)
            (args.out / (domain + '.json')).write_text(json.dumps(result))
    finally:
        stop.set()
        monitor.join()
        n19.stop_server(proc, log)
        print(name, mem, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out', type=Path)
    ap.add_argument('--binary', default=n19.BIN)
    ap.add_argument('--gpu', type=int, default=5376)
    ap.add_argument('--host', type=int, default=10240)
    ap.add_argument('--env', action='append', default=[])
    ap.add_argument('--cases', nargs='+', default=[k for k, _ in SHORT_PROMPTS])
    args = ap.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=True)
    print(args, flush=True)
    for name in args.cases:
        if name == 'agent':
            run(args, name, '')
        elif name in ('64k', '128k'):
            run(args, name, '', int(name[:-1]) * 1024)
        else:
            run(args, name, dict(SHORT_PROMPTS)[name])


if __name__ == '__main__':
    main()
