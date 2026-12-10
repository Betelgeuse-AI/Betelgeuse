#!/usr/bin/env python3
"""512K-capacity placement experiment: native GPU Q4_0 KV (BasinKV off),
ncmoe in {30,32,34,36}, largest fitting expert cache, short populated prompts.
Also BasinKV reference at same capacity. Usage: repro-ceiling.py <ncmoe|basin>"""
import json, os, socket, subprocess, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build/bin/bel-server"))
TARGET = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DRAFT = HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
OUT = Path("/tmp/betelgeuse-qual"); OUT.mkdir(parents=True, exist_ok=True)

def req(port, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

def gpu_free():
    try:
        return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
    except Exception:
        return -1

def proc_mem(pid):
    rss = anon = swap = 0
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Rss:"): rss = int(line.split()[1])
            elif line.startswith("Anonymous:"): anon = int(line.split()[1])
            elif line.startswith("Swap:"): swap = int(line.split()[1])
    except OSError:
        pass
    return rss // 1024, anon // 1024, swap // 1024

def start(ncmoe, cache_mib, basin, logname):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [SERVER, "-m", str(TARGET), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", "524288", "-b", "256", "-ub", "256", "-np", "1", "-ngl", "99",
           "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-t", "6",
           "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup",
           "--n-cpu-moe", str(ncmoe),
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", str(cache_mib), "--moe-cache-cpu-share", "0",
           ]
    if os.environ.get("WITH_SPEC") == "1":
        cmd += ["--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
                "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
                "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0",
                "--spec-draft-adaptive"]
    if basin:
        cmd += ["-kvu"]
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('INK2'): del env[k]
    env.update(BEL_CANONICAL_ARITHMETIC="0", BEL_EXPERIMENTAL_DFLASH2_BATCH="1", BEL_CUDA_GRAPH_MIN_FREE_MIB="96",
               BEL_PIN_MOE_LAYERS="25")  # extra layers pageable: locked RAM stays at validated 25-layer level
    if basin:
        env.update(BEL_QSA_HOST_MIB="3072", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="64", BEL_PREFILL_MIN_TOKENS="32768")
    logp = OUT / logname
    proc = subprocess.Popen(cmd, stdout=logp.open("w"), stderr=subprocess.STDOUT, env=env)
    return proc, port, logp

def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=20)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()

def try_config(ncmoe, cache_mib, basin):
    tag = f"{'basin' if basin else 'gpu'}-nc{ncmoe}-c{cache_mib}"
    proc, port, logp = start(ncmoe, cache_mib, basin, f"ceiling-{tag}.log")
    try:
        ok = False
        for _ in range(2500):
            if proc.poll() is not None: break
            try:
                if req(port, "health", None, 3)["status"] == "ok": ok = True; break
            except Exception: pass
            time.sleep(0.2)
        if not ok:
            txt = logp.read_text(errors="replace")
            err = next((l.strip()[:160] for l in txt.splitlines() if "failed" in l or "error" in l.lower()), "?")
            print(f"[{tag}] INIT FAILED rc={proc.poll()} {err}", flush=True)
            return None
        base = req(port, "tokenize", {"content": "The history of the northern wall begins with a survey party. " * 8})["tokens"]
        ids = []
        while len(ids) < 8000: ids += base
        ids = ids[:8000]
        r = req(port, "completion", {"prompt": ids, "n_predict": 48, "temperature": 0, "cache_prompt": False})
        t = r["timings"]
        free_after = gpu_free()
        rss, anon, swap = proc_mem(proc.pid)
        print(f"[{tag}] OK prompt_tps={t['prompt_per_second']:.0f} gen_tps={t['predicted_per_second']:.2f} "
              f"draft={t.get('draft_n',0)}/{t.get('draft_n_accepted',0)} free_after={free_after}MiB rss={rss} anon={anon} swap={swap}", flush=True)
        if free_after >= 256:
            return (cache_mib, t, r["content"])
        print(f"[{tag}] init ok but headroom {free_after}MiB < 256MiB - rejected as ceiling", flush=True)
        return None
    finally:
        stop(proc)

mode = sys.argv[1] if len(sys.argv) > 1 else "30"
if mode == "basin":
    try_config(25, 1024, True)
else:
    ncmoe = int(mode)
    for cache in (2048, 1536, 1024, 768):
        if try_config(ncmoe, cache, False):
            break
