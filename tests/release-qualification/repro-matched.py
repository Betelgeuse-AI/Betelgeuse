#!/usr/bin/env python3
"""Matched ordinary-decode comparison UD vs GSQ (spec off), CUPTI optional.
Usage: repro-matched.py <ud|gsq> <cache> <maxbatch|-> [cupti]
Identical prompts: code128 + prose1024->128, temp0, ctx4096, share0."""
import json, os, socket, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build/bin/bel-server"))
MODELS = {
    "ud": (HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
           HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"),
    "gsq": (HOME / "Models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
            HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"),
}
OUT = Path("/tmp/betelgeuse-qual"); OUT.mkdir(parents=True, exist_ok=True)
CODE = ("def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr)//2]\n"
        "    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\n"
        "# Example usage:\nprint(quicksort([3,6,8,10,1,2,1]))\n" * 2)
SECT = ("Architecture overview: Qwen4-35B-A3B combines 30 Gated DeltaNet linear-recurrent layers with 10 QSA sparse attention layers and 256 routed experts per layer (top-8 activation) alongside shared dense experts and layer-20 per-layer n-gram embeddings.\n\n" * 30)

def req(port, path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

def vmswap():
    d = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k = line.split()[0]
        if k in ("pswpin", "pswpout"): d[k] = int(line.split()[1])
    return d

def proc_mem(pid):
    rss = anon = swap = 0
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Rss:"): rss = int(line.split()[1])
            elif line.startswith("Anonymous:"): anon = int(line.split()[1])
            elif line.startswith("Swap:"): swap = int(line.split()[1])
    except OSError: pass
    return rss // 1024, anon // 1024, swap // 1024

model, cache, maxb = sys.argv[1], sys.argv[2], sys.argv[3]
cupti = len(sys.argv) > 4 and sys.argv[4] == "cupti"
tag = f"matched-{model}-c{cache}-mb{maxb}" + ("-cupti" if cupti else "")
TARGET, PLE = MODELS[model]
with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
cmd = [SERVER, "-m", str(TARGET), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
       "-c", "4096", "-b", "512", "-ub", "512", "-np", "1", "-ngl", "99", "-fa", "on",
       "-ctk", "q4_0", "-ctv", "q4_0", "-t", "6", "--load-mode", "none", "--lazy-mode", "on",
       "--cache-ram", "0", "--no-warmup", "--backend-sampling", "--spec-type", "none",
       "--n-cpu-moe", "25",
       "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
       "--moe-cache-mib", cache, "--moe-cache-cpu-share", "0"]
env = os.environ.copy()
for k in list(env):
    if k.startswith('BEL_') or k.startswith('INK2'): del env[k]
env.update(BEL_CANONICAL_ARITHMETIC="0", BEL_CUDA_GRAPH_MIN_FREE_MIB="96")
if maxb != "-": env["GSQ_IQ3S_MAXBATCH"] = maxb
trig = OUT / f"{tag}.trigger"; tsv = OUT / f"{tag}.tsv"
if cupti:
    for f in (trig, tsv):
        try: f.unlink()
        except FileNotFoundError: pass
    env.update(LD_PRELOAD="/home/zyxciss/fluxaeros-data/qwen4_q2_1_final/libq21_light.so",
               Q21_TRACE_TRIGGER=str(trig), Q21_TRACE_OUTPUT=str(tsv))
logp = OUT / f"{tag}.log"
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
            print(f"[{tag}] INIT FAILED rc={proc.poll()}\n" + "\n".join(logp.read_text(errors='replace').splitlines()[-5:])); raise SystemExit(1)
        code_ids = req(port, "tokenize", {"content": CODE})["tokens"]
        prose_ids = req(port, "tokenize", {"content": SECT})["tokens"][:1024]
        if cupti:
            req(port, "completion", {"prompt": prose_ids[:64], "n_predict": 4, "temperature": 0, "seed": 42, "cache_prompt": False})
            trig.touch()
        sw0 = vmswap()
        for label, ids in (("code128", code_ids), ("prose128", prose_ids)):
            r = req(port, "completion", {"prompt": ids, "n_predict": 128, "temperature": 0, "seed": 42, "cache_prompt": False})
            t = r["timings"]; rss, anon, swap = proc_mem(proc.pid)
            print(f"[{tag}] {label}: gen={t['predicted_per_second']:.2f} tok/s ({1000.0/t['predicted_per_second']:.2f} ms/tok) rss={rss} swap={swap} content_ok={r['content'][:12]!r}", flush=True)
        sw1 = vmswap()
        print(f"[{tag}] swapio delta pages in={sw1['pswpin']-sw0['pswpin']} out={sw1['pswpout']-sw0['pswpout']}", flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()

if cupti:
    agg = defaultdict(lambda: [0, 0]); steps = 0
    for line in tsv.open(errors="replace"):
        p = line.rstrip("\n").split("\t")
        if p[0] == "STEP": steps += 1
        elif p[0] == "GPU" and len(p) >= 4:
            agg[p[3]][0] += 1; agg[p[3]][1] += int(p[2]) - int(p[1])
    total = sum(v[1] for v in agg.values())
    print(f"[{tag}] CUPTI steps={steps} kernels={sum(v[0] for v in agg.values())} total_gpu_ms={total/1e6:.1f} per_tok_ms={total/1e6/max(steps-1,1):.2f}")
    cats = defaultdict(int)
    for name, (c, d) in agg.items():
        n = name.lower()
        if "quantize" in n: cats["quantize"] += d
        elif "mul_mat_vec" in n: cats["mmvq"] += d
        elif "mul_mat_q" in n: cats["mmq_few_or_mmq"] += d
        elif "flash_attn" in n or "indexer" in n: cats["attn_qsa"] += d
        elif "gated_delta" in n or "ssm" in n or "gdn" in n: cats["gdn_ssm"] += d
        elif "rms" in n: cats["rmsnorm"] += d
        elif "ple" in n or "conv" in n: cats["ple_conv"] += d
        else: cats["other"] += d
    for k, v in sorted(cats.items(), key=lambda kv: -kv[1]):
        print(f"[{tag}] CAT {k}: {v/1e6:.1f}ms {v/max(total,1)*100:.1f}% per_tok={v/1e6/max(steps-1,1):.2f}ms")
    types = defaultdict(int)
    for name, (c, d) in agg.items():
        import re
        m = re.search(r"ggml_type(\d+)", name)
        key = (m.group(1) if m else "?", "vec" if "mul_mat_vec" in name else "mmq" if "mul_mat_q" in name else "other")
        types[key] += d
    for k, v in sorted(types.items(), key=lambda kv: -kv[1])[:10]:
        print(f"[{tag}] TYPE {k}: {v/1e6:.1f}ms per_tok={v/1e6/max(steps-1,1):.2f}ms")
print("DONE", tag, flush=True)
