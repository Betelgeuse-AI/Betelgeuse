#!/usr/bin/env python3
"""N13 single-slot NNS1 benchmark with optional N11R, N10-R oracle, and env overrides."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import requests

from n08_bench import counters
from n10c_live_ab import EXPERT_BYTES, WORKLOADS_HELD, wait_health
from n11_live import TOPICS, account, measure


def run(args, directory, workloads):
    directory.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('BEL_NEMO_', 'N09_', 'LLAMA_MOE_CACHE_TRACE'))}
    env.update(
        BEL_NEMO_SINGLE_PASS='1',
        BEL_NEMO_VICTIM_MIB=str(args.victim_mib),
        BEL_NEMO_NO_SHADOW='1',
        BEL_NEMO_EARLY_ROUTE='1',
        BEL_NEMO_BF16_GEMV='1',
        BEL_NEMO_BF16_WINDOW='1',
        BEL_NEMO_BF16_DENSE='1',
        BEL_NEMO_BF16_EXACT='1',
        BEL_NEMO_BF16_PROJECTIONS='1',
        BEL_NEMO_PROFILE=str(directory / 'profile.json'),
        LLAMA_MOE_CACHE_TRACE=str(directory / 'routes.mct'),
        BEL_NEMO_NSS=str(Path.home() / 'bench/n10c/nemochonk_experts.nss'),
    )
    if args.reuse:
        env['BEL_NEMO_REUSE'] = str(args.reuse.resolve())
    if args.oracle:
        env['BEL_NEMO_ORACLE'] = str(args.oracle.resolve())
        env['BEL_NEMO_ORACLE_TAU'] = str(args.oracle_tau)
        env['BEL_NEMO_ORACLE_BUDGET'] = str(args.oracle_budget)
    if args.pf_gate is not None:
        env['BEL_NEMO_PF_DEMAND_GATE'] = str(args.pf_gate)
    if args.hook:
        env.update(LD_PRELOAD=str(args.hook.resolve()), N09_LOGITS=str(directory / 'logits.f32'))
    if args.cupti:
        env.update(CUDA_INJECTION64_PATH=str(args.cupti.resolve()), INK2_CUPTI_TRACE=str(directory / 'gpu.tsv'))
    for kv in args.env:
        k, v = kv.split('=', 1)
        env[k] = v

    cmd = [
        args.server, '-m', str(Path.home() / 'Models/NemoChonk-Nano-95B-A7B.gguf'),
        '-ngl', '99', '--cpu-moe',
        '-ot', '^blk[.][0-9]+[.]attn_(q|k|v|gate|output)[.]weight$=CPU',
        '--moe-cache-mib', str(args.moe_cache_mib),
        '-c', str(args.ctx), '-b', '32', '-ub', '32', '-np', '1', '-t', '6',
        '--no-webui', '--no-warmup', '--port', str(args.port), '-lv', '4',
    ]
    with (directory / 'server.log').open('x') as log:
        start = counters(os.getpid(), 'nvme0n1')[0]
        t0 = time.perf_counter()
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_health(args.port, proc)
            startup = (counters(proc.pid, 'nvme0n1')[0] - start) / 1e6
            seconds = time.perf_counter() - t0
            results = [measure(proc.pid, args.port, *w) for w in workloads]
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    if proc.returncode:
        raise RuntimeError(f'Server failed with {proc.returncode}')
    if args.hook and (directory / 'logits.f32').stat().st_size != sum(n for _, n, _ in workloads) * 1048576:
        raise ValueError('Incomplete logit capture')
    prof = json.loads((directory / 'profile.json').read_text())
    account(prof, results)
    # Aggregate decode metrics
    tot_s = sum(r['steps'] / r['tps'] for r in results)
    tot_n = sum(r['steps'] for r in results)
    agg = dict(
        tps=tot_n / tot_s,
        demand=sum(r['demand'] * r['steps'] for r in results) / tot_n,
        physical=sum(r['physical'] * r['steps'] for r in results) / tot_n,
        h2d=sum(r['h2d'] * r['steps'] for r in results) / tot_n,
        d2h=sum(r['d2h'] * r['steps'] for r in results) / tot_n,
        wait_ms=sum(r['wait_ms'] * r['steps'] for r in results) / tot_n,
        pf_mb=sum(r['pf'] * r['steps'] for r in results) / tot_n,
        pf_submitted=prof['summary'].get('pf_submitted', 0),
        pf_hits=prof['summary'].get('pf_hits', 0),
        pf_ontime=prof['summary'].get('pf_ontime', 0),
        pf_late=prof['summary'].get('pf_late', 0),
        pf_wasted=prof['summary'].get('pf_wasted', 0),
    )
    report = dict(startup_mb=startup, startup_s=seconds, agg=agg, runs=results, env={k: v for k, v in env.items() if k.startswith('BEL_NEMO_')})
    out = directory / 'results.json'
    out.write_text(json.dumps(report, indent=2) + '\n')
    print(directory.name, f"agg={agg['tps']:.2f} t/s dem={agg['demand']:.2f} phys={agg['physical']:.2f} h2d={agg['h2d']:.1f} d2h={agg['d2h']:.1f} wait={agg['wait_ms']:.2f}ms pf={agg['pf_ontime']}/{agg['pf_hits']}/{agg['pf_submitted']} w={agg['pf_wasted']}", flush=True)
    for r in results:
        print(f"  {r['name']:10s}: {r['tps']:5.2f} t/s (med {r['median']:5.2f}) dem={r['demand']:5.2f} phys={r['physical']:5.2f} h2d={r['h2d']:5.1f} d2h={r['d2h']:5.1f} wait={r['wait_ms']:5.2f}ms hash={r['digest'][:10]}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory', type=Path)
    ap.add_argument('--port', type=int, default=18331)
    ap.add_argument('--server', default='build-nemo/bin/bel-server')
    ap.add_argument('--reuse', type=Path)
    ap.add_argument('--oracle', type=Path)
    ap.add_argument('--oracle-tau', type=float, default=0.50)
    ap.add_argument('--oracle-budget', type=int, default=4)
    ap.add_argument('--pf-gate', type=int)
    ap.add_argument('--hook', type=Path)
    ap.add_argument('--cupti', type=Path)
    ap.add_argument('--victim-mib', type=int, default=12800)
    ap.add_argument('--moe-cache-mib', type=int, default=5504)
    ap.add_argument('--ctx', type=int, default=4096)
    ap.add_argument('--tokens', type=int, default=256)
    ap.add_argument('--env', action='append', default=[])
    ap.add_argument('--sessions', nargs='+', default=['held'])
    args = ap.parse_args()
    os.umask(0o077)
    for session in args.sessions:
        workloads = WORKLOADS_HELD if session == 'held' else [(s, args.tokens, TOPICS[s]) for s in session.split(',')]
        run(args, args.directory.resolve() / session, workloads)


if __name__ == '__main__':
    main()
