#!/usr/bin/env python3
"""GSQ correctness: greedy parity across verifier paths, ngram-mod, multiturn retention."""
import json, os, socket, subprocess, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build/bin/bel-server"))
MODEL = HOME / "Models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DRAFT = HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
OUT = Path("/tmp/betelgeuse-qual"); OUT.mkdir(parents=True, exist_ok=True)
CODE = ("def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr)//2]\n"
        "    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\n"
        "# Example usage:\nprint(quicksort([3,6,8,10,1,2,1]))\n" * 2)
SECT = "The history of the northern wall begins with a survey party. " * 40

def req(port, path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

def start(tag, spec_args, cache=4096, basin=False, extra_env=None):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    ctx = 524288 if basin else 4096
    cmd = [SERVER, "-m", str(MODEL), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", str(ctx), "-b", "512", "-ub", "512", "-np", "1", "-ngl", "99", "-fa", "on",
           "-ctk", "q4_0", "-ctv", "q4_0", "-t", "6", "--load-mode", "none", "--lazy-mode", "on",
           "--cache-ram", "0", "--no-warmup", "--backend-sampling", "--n-cpu-moe", "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", str(cache), "--moe-cache-cpu-share", "0"] + spec_args
    if basin: cmd += ["-kvu"]
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('INK2'): del env[k]
    env.update(BEL_CANONICAL_ARITHMETIC="0", BEL_CUDA_GRAPH_MIN_FREE_MIB="96")
    if basin:
        env.update(BEL_QSA_HOST_MIB="3072", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="64", BEL_PREFILL_MIN_TOKENS="32768")
    if extra_env: env.update(extra_env)
    logp = OUT / f"gsqcorrect-{tag}.log"
    proc = subprocess.Popen(cmd, stdout=logp.open("w"), stderr=subprocess.STDOUT, env=env)
    t0 = time.time(); ok = False
    while time.time() - t0 < 300:
        if proc.poll() is not None: break
        try:
            if req(port, "health", None, 3)["status"] == "ok": ok = True; break
        except Exception: pass
        time.sleep(0.2)
    if not ok:
        print(f"[{tag}] INIT FAILED\n" + "\n".join(logp.read_text(errors='replace').splitlines()[-5:])); raise SystemExit(1)
    return proc, port

def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=20)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()

def gen_code(port, n=64):
    ids = req(port, "tokenize", {"content": CODE})["tokens"]
    r = req(port, "completion", {"prompt": ids, "n_predict": n, "temperature": 0, "seed": 42, "cache_prompt": False})
    return r

SPEC = ["--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99", "-ctkd", "bf16", "-ctvd", "bf16",
        "--spec-draft-n-ubatch", "64", "--spec-draft-n-max", "7", "--spec-draft-n-min", "1",
        "--spec-draft-p-min", "0", "--spec-draft-adaptive"]

results = {}
proc, port = start("ord", ["--spec-type", "none"])
try:
    r = gen_code(port); results["ordinary"] = r["content"]
    print(f"[ord] gen={r['timings']['predicted_per_second']:.2f} content={r['content'][:60]!r}", flush=True)
finally: stop(proc)

proc, port = start("batched", SPEC, extra_env={"BEL_EXPERIMENTAL_DFLASH2_BATCH": "1"})
try:
    r = gen_code(port); results["batched"] = r["content"]
    t = r["timings"]
    print(f"[batched] gen={t['predicted_per_second']:.2f} draft={t.get('draft_n',0)}/{t.get('draft_n_accepted',0)}", flush=True)
finally: stop(proc)

proc, port = start("serial", SPEC, extra_env={"BEL_EXPERIMENTAL_DFLASH2_BATCH": "0"})
try:
    r = gen_code(port); results["serial"] = r["content"]
    t = r["timings"]
    print(f"[serial] gen={t['predicted_per_second']:.2f} draft={t.get('draft_n',0)}/{t.get('draft_n_accepted',0)}", flush=True)
finally: stop(proc)

for k in ("batched", "serial"):
    same = results[k] == results["ordinary"]
    print(f"PARITY {k}==ordinary: {same}", flush=True)
    if not same:
        a, b = results["ordinary"], results[k]
        i = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
        print(f"  first diff at {i}: ord={a[max(0,i-20):i+20]!r} got={b[max(0,i-20):i+20]!r}", flush=True)

proc, port = start("ngram", ["--spec-type", "ngram-mod"])
try:
    r = gen_code(port, 32); results["ngram"] = r["content"]
    print(f"[ngram] gen={r['timings']['predicted_per_second']:.2f} parity32={r['content'] == results['ordinary'][:len(r['content'])]}", flush=True)
finally: stop(proc)

# multi-turn retention on BasinKV 512K: second prompt extends first completion
proc, port = start("basinmt", SPEC, cache=2560, basin=True, extra_env={"BEL_EXPERIMENTAL_DFLASH2_BATCH": "1"})
try:
    ids = req(port, "tokenize", {"content": SECT})["tokens"]
    r1 = req(port, "completion", {"prompt": ids, "n_predict": 32, "temperature": 0, "seed": 42, "cache_prompt": True})
    cont_ids = req(port, "tokenize", {"content": r1["content"]})["tokens"]
    ids2 = ids + cont_ids
    r2 = req(port, "completion", {"prompt": ids2, "n_predict": 32, "temperature": 0, "seed": 42, "cache_prompt": True})
    t2 = r2["timings"]
    print(f"[multiturn] turn1 prompt_n={r1['timings']['prompt_n']} turn2 prompt_n={t2['prompt_n']} "
          f"turn2_gen={t2['predicted_per_second']:.2f} content={r2['content'][:60]!r}", flush=True)
    print(f"[multiturn] retention: turn2 processed {t2['prompt_n']} of {len(ids2)} prompt tokens", flush=True)
finally: stop(proc)
print("DONE", flush=True)
