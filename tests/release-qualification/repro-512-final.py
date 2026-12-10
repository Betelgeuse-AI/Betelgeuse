#!/usr/bin/env python3
"""Final best-speed check: GSQ BasinKV 512K (cache2560) prose8K+coding128,
then 1M capacity probe. Usage: repro-512-final.py <512k|1m cache>"""
import json, os, socket, subprocess, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build/bin/bel-server"))
MODEL = HOME / "Models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DRAFT = HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
OUT = Path("/tmp/betelgeuse-qual"); OUT.mkdir(parents=True, exist_ok=True)
SECT = ("The history of the northern wall begins with a survey party. " * 8)
CODE = ("def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr)//2]\n"
        "    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\n"
        "# Example usage:\nprint(quicksort([3,6,8,10,1,2,1]))\n" * 2)

def req(port, path, body=None, timeout=1200):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

def vmswap():
    d = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        if line.split()[0] in ("pswpin", "pswpout"): d[line.split()[0]] = int(line.split()[1])
    return d

def gpu_free():
    try: return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
    except Exception: return -1

def proc_mem(pid):
    rss = swap = 0
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Rss:"): rss = int(line.split()[1])
            elif line.startswith("Swap:"): swap = int(line.split()[1])
    except OSError: pass
    return rss // 1024, swap // 1024

def run(ctx, cache, gen_n, do_coding, tag):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [SERVER, "-m", str(MODEL), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", str(ctx), "-b", "256", "-ub", "256", "-np", "1", "-ngl", "99", "-fa", "on",
           "-ctk", "q4_0", "-ctv", "q4_0", "-kvu", "-t", "6",
           "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup",
           "--n-cpu-moe", "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", str(cache), "--moe-cache-cpu-share", "0",
           "--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
           "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
           "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0",
           "--spec-draft-adaptive"]
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('INK2') or k.startswith('GSQ_'): del env[k]
    env.update(BEL_QSA_HOST_MIB=os.environ.get("GSQ_HOST_MIB","3072"), BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="64",
               BEL_CANONICAL_ARITHMETIC="0", BEL_EXPERIMENTAL_DFLASH2_BATCH="1",
               BEL_CUDA_GRAPH_MIN_FREE_MIB="96", BEL_PREFILL_MIN_TOKENS="32768")
    logp = OUT / f"final-{tag}.log"
    with logp.open("w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        try:
            ok = False; t0 = time.time()
            while time.time() - t0 < 300:
                if proc.poll() is not None: break
                try:
                    if req(port, "health", None, 3)["status"] == "ok": ok = True; break
                except Exception: pass
                time.sleep(0.2)
            if not ok:
                err = next((l.strip()[:180] for l in logp.read_text(errors='replace').splitlines() if "out of memory" in l or "failed to allocate" in l), "?")
                print(f"[{tag}] INIT FAILED rc={proc.poll()} {err}", flush=True)
                return False
            print(f"[{tag}] init {time.time()-t0:.1f}s freeVRAM={gpu_free()}MiB", flush=True)
            base = req(port, "tokenize", {"content": SECT})["tokens"]
            ids = []
            while len(ids) < 8000: ids += base
            ids = ids[:8000]
            sw0 = vmswap()
            r = req(port, "completion", {"prompt": ids, "n_predict": gen_n, "temperature": 0, "seed": 42, "cache_prompt": False})
            t = r["timings"]; rss, swap = proc_mem(proc.pid); sw1 = vmswap()
            print(f"[{tag}] prose8k: prefill={t['prompt_per_second']:.0f} tok/s decode={t['predicted_per_second']:.2f} tok/s "
                  f"draft={t.get('draft_n',0)}/{t.get('draft_n_accepted',0)} free={gpu_free()}MiB rss={rss}MiB pswap={swap}MiB "
                  f"swapio_in={sw1['pswpin']-sw0['pswpin']}p out={sw1['pswpout']-sw0['pswpout']}p content={r['content'][:50]!r}", flush=True)
            if do_coding:
                code_ids = req(port, "tokenize", {"content": CODE})["tokens"]
                sw0 = vmswap()
                r = req(port, "completion", {"prompt": code_ids, "n_predict": 128, "temperature": 0, "seed": 42, "cache_prompt": False})
                t = r["timings"]; rss, swap = proc_mem(proc.pid); sw1 = vmswap()
                print(f"[{tag}] coding128: prefill={t['prompt_per_second']:.0f} tok/s decode={t['predicted_per_second']:.2f} tok/s "
                      f"draft={t.get('draft_n',0)}/{t.get('draft_n_accepted',0)} free={gpu_free()}MiB rss={rss}MiB pswap={swap}MiB "
                      f"swapio_in={sw1['pswpin']-sw0['pswpin']}p out={sw1['pswpout']-sw0['pswpout']}p content={r['content'][:50]!r}", flush=True)
            return True
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=20)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()

mode = sys.argv[1]
if mode == "512k":
    run(524288, 2560, 128, True, "512k-c2560")
elif mode == "1m":
    for cache in ([int(x) for x in sys.argv[2:]] or [2560, 2048, 1536, 1024]):
        try:
            if run(1048576, cache, 32, False, f"1m-c{cache}"):
                break
        except Exception as e:
            print(f"[1m-c{cache}] completion crashed: {type(e).__name__}", flush=True)
print("DONE", mode, flush=True)
