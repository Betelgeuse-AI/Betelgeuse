#!/usr/bin/env python3
"""N47 correctness + microbatch prefill validation for scalable IQ2 prefill."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
import fcntl
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import n32_continuum_test as continuum

MODEL = Path.home() / 'Models/NemoChonk-Nano-95B-A7B-RCO-IQ2_XXS-local.gguf'
PORT = 18089
URL = f'http://127.0.0.1:{PORT}'
CG = Path('/sys/fs/cgroup' + Path('/proc/self/cgroup').read_text().strip().split('::')[-1])


def cgroup_val(key):
    p = CG / key
    return int(p.read_text().strip()) if p.exists() else -1


def run_server(binary, env_extra, ctx, ub, b, prompt_toks, n_gen, out_dir, label, do_repeat=True):
    log_path = out_dir / f'{label}.log'
    env = {k: v for k, v in os.environ.items() if not k.startswith(('BEL_', 'LLAMA_ARG_'))}
    env.update(
        BEL_PHASE_PREFILL='0',
        BEL_PREFILL_MIN_TOKENS='2097152',
        BEL_NEMO_BASINKV='1',
        BEL_NEMO_BASINKV_RAM_MIB='24',
        BEL_NEMO_BASINKV_SSD=str(out_dir / f'kv_{label}'),
        BEL_NEMO_IDX_INFINITY='1',
        BEL_NEMO_IDX_SSD=str(out_dir / f'idx_{label}'),
        BEL_NEMO_STABLE_INDEXER='1',
        BEL_NEMO_LAYER_PREFILL='0',
        BEL_NEMO_EARLY_ROUTE='1',
        BEL_NEMO_VICTIM_MIB='10240',
    )
    env.update(env_extra)
    cmd = [
        str(binary), '-m', str(MODEL), '-ngl', '99', '--cpu-moe',
        '--moe-cache-mib', '8960',
        '-c', str(ctx), '-b', str(b), '-ub', str(ub), '-np', '1', '-t', '6',
        '-ctk', 'f16', '-ctv', 'f16',
        '--no-webui', '--no-warmup', '--ctx-checkpoints', '0', '--port', str(PORT),
    ]
    vram_peak = [0]
    res = {'label': label, 'ub': ub, 'b': b, 'ctx': ctx, 'n_prompt': len(prompt_toks), 'n_gen': n_gen, 'env': env_extra}
    with log_path.open('w') as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        stop_mon = threading.Event()
        def mon():
            while not stop_mon.is_set() and proc.poll() is None:
                try:
                    vram_peak[0] = max(vram_peak[0], continuum.gpu_mem_used_mib())
                except Exception:
                    pass
                time.sleep(0.5)
        t = threading.Thread(target=mon, daemon=True)
        t.start()
        try:
            continuum.n19.wait_health(PORT, proc)
            passes = ['cold', 'warm'] if do_repeat else ['cold']
            for pname in passes:
                nv0 = continuum.n19.read_nvme_sectors()
                body = dict(
                    id_slot=0, prompt=prompt_toks, n_predict=n_gen,
                    temperature=0, seed=42, ignore_eos=True,
                    return_tokens=True, cache_prompt=False, stream=True,
                )
                ids, times, timing, top_lp = [], [], None, None
                t0 = time.monotonic()
                with requests.post(URL + '/completion', json=body, stream=True, timeout=1800) as r:
                    r.raise_for_status()
                    for line in r.iter_lines(chunk_size=1):
                        if not line.startswith(b'data: '):
                            continue
                        msg = json.loads(line[6:])
                        if msg.get('stop'):
                            timing = msg['timings']
                            break
                        ids.extend(msg['tokens'])
                        times.append(time.monotonic())
                nv1 = continuum.n19.read_nvme_sectors()
                pp_s = timing['prompt_per_second'] if timing and timing.get('prompt_per_second') else (
                    1000.0 * timing['prompt_n'] / timing['prompt_ms'] if timing and timing.get('prompt_ms', 0) > 0 else 0.0
                )
                tok_s = (len(ids) - 1) / (times[-1] - times[0]) if len(ids) > 1 and times[-1] > times[0] else 0.0
                read_mb = (nv1[0] - nv0[0]) * 512 / 1e6
                res[pname] = dict(
                    pp_s=round(pp_s, 2),
                    prompt_ms=round(timing['prompt_ms'], 2),
                    prompt_n=timing['prompt_n'],
                    tok_s=round(tok_s, 2),
                    ids=ids,
                    digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16],
                    nvme_read_mb=round(read_mb, 2),
                    wall_s=round(time.monotonic() - t0, 2),
                )
        finally:
            stop_mon.set()
            continuum.n19.stop_server(proc, log)
    res['ram_peak_mib'] = round(cgroup_val('memory.peak') / (1024 * 1024), 1)
    res['swap_cur'] = cgroup_val('memory.swap.current')
    res['vram_peak_mib'] = vram_peak[0]
    return res


def get_prompt(binary, out_dir, target_len):
    tok_cache = out_dir / f'prompt_{target_len}.json'
    if tok_cache.exists():
        return json.loads(tok_cache.read_text())
    env = {k: v for k, v in os.environ.items() if not k.startswith(('BEL_', 'LLAMA_ARG_'))}
    cmd = [
        str(binary), '-m', str(MODEL), '-ngl', '0', '-c', '512', '-np', '1',
        '--no-webui', '--no-warmup', '--port', str(PORT),
    ]
    text = Path('docs/guides/nemochonk.md').read_text()
    text = (text + '\n' + continuum.n19.build_diverse_text(4096)) * ((target_len // 1000) + 4)
    log_path = out_dir / 'tok.log'
    with log_path.open('w') as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            continuum.n19.wait_health(PORT, proc)
            toks = continuum.tokenize(PORT, text, add_special=True)
            assert len(toks) >= target_len, f'got {len(toks)} < {target_len}'
            toks = toks[:target_len]
        finally:
            continuum.n19.stop_server(proc, log)
    tok_cache.write_text(json.dumps(toks))
    return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--binary', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--mode', choices=['parity', 'sweep', 'lengths'], required=True)
    ap.add_argument('--ubs', default='16,32,64,128,256,512')
    ap.add_argument('--prompt-len', type=int, default=128)
    ap.add_argument('--lengths', default='128,512,2048,4096')
    ap.add_argument('--ub', type=int, default=128)
    ap.add_argument('--gen', type=int, default=16)
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if cgroup_val('memory.max') != 14 * 1024**3 or cgroup_val('memory.swap.max') != 0:
        raise RuntimeError(f'Require MemoryMax=14G MemorySwapMax=0 (got max={cgroup_val("memory.max")} swap={cgroup_val("memory.swap.max")})')
    locks = []
    for lp in [Path.home() / 'bench/n41-gpu.lock', Path('/tmp/betelgeuse-gpu.lock')]:
        f = lp.open('a')
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(f)
    continuum.gpu_free_check()

    results = []
    if args.mode == 'parity':
        toks = get_prompt(args.binary, out, args.prompt_len)
        ctx = max(4096, args.prompt_len + 512)
        base = run_server(args.binary, {'BEL_NEMO_BKV_PROMPT_MT': '1', 'BEL_NEMO_IQ2_SCALABLE_PREFILL': '0'},
                          ctx, 16, 512, toks, args.gen, out, f'base_ub16_p{args.prompt_len}', do_repeat=True)
        print(json.dumps({k: v for k, v in base.items() if k != 'cold' and k != 'warm'}), base['cold']['digest'], base['warm']['pp_s'], base['warm']['tok_s'], flush=True)
        results.append(base)
        for ub in [int(x) for x in args.ubs.split(',') if int(x) > 16]:
            r = run_server(args.binary, {'BEL_NEMO_BKV_PROMPT_MT': '1', 'BEL_NEMO_IQ2_SCALABLE_PREFILL': '1'},
                           ctx, ub, max(512, ub), toks, args.gen, out, f'scal_ub{ub}_p{args.prompt_len}', do_repeat=True)
            match_cold = r['cold']['ids'] == base['cold']['ids']
            match_warm = r['warm']['ids'] == base['warm']['ids']
            r['match_base_cold'] = match_cold
            r['match_base_warm'] = match_warm
            print(f"ub={ub} cold={r['cold']['pp_s']}pp/s warm={r['warm']['pp_s']}pp/s tok/s={r['warm']['tok_s']} "
                  f"match_cold={match_cold} match_warm={match_warm} dig={r['cold']['digest']} vs {base['cold']['digest']} "
                  f"nvme_w={r['warm']['nvme_read_mb']}MB ram={r['ram_peak_mib']}MiB vram={r['vram_peak_mib']}MiB", flush=True)
            results.append(r)
    elif args.mode == 'sweep':
        toks = get_prompt(args.binary, out, args.prompt_len)
        ctx = max(4096, args.prompt_len + 512)
        for ub in [int(x) for x in args.ubs.split(',')]:
            scal = '1' if ub > 16 else '0'
            r = run_server(args.binary, {'BEL_NEMO_BKV_PROMPT_MT': '1', 'BEL_NEMO_IQ2_SCALABLE_PREFILL': scal},
                           ctx, ub, max(512, ub), toks, args.gen, out, f'sweep_ub{ub}_p{args.prompt_len}', do_repeat=True)
            print(f"ub={ub} cold={r['cold']['pp_s']}pp/s warm={r['warm']['pp_s']}pp/s tok/s={r['warm']['tok_s']} "
                  f"dig={r['warm']['digest']} nvme_c={r['cold']['nvme_read_mb']}MB nvme_w={r['warm']['nvme_read_mb']}MB "
                  f"ram={r['ram_peak_mib']}MiB vram={r['vram_peak_mib']}MiB", flush=True)
            results.append(r)
    elif args.mode == 'lengths':
        for plen in [int(x) for x in args.lengths.split(',')]:
            toks = get_prompt(args.binary, out, plen)
            ctx = max(4096, plen + 1024)
            r = run_server(args.binary, {'BEL_NEMO_BKV_PROMPT_MT': '1', 'BEL_NEMO_IQ2_SCALABLE_PREFILL': '1'},
                           ctx, args.ub, max(512, args.ub), toks, args.gen, out, f'len{plen}_ub{args.ub}', do_repeat=True)
            print(f"len={plen} ub={args.ub} cold={r['cold']['pp_s']}pp/s warm={r['warm']['pp_s']}pp/s tok/s={r['warm']['tok_s']} "
                  f"dig={r['warm']['digest']} nvme_c={r['cold']['nvme_read_mb']}MB nvme_w={r['warm']['nvme_read_mb']}MB "
                  f"ram={r['ram_peak_mib']}MiB vram={r['vram_peak_mib']}MiB", flush=True)
            results.append(r)

    (out / f'{args.mode}_results.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
