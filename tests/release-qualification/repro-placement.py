#!/usr/bin/env python3
"""Placement reversal step 1: A BasinKV NVFP4 host vs B/C native GPU Q4_0 KV
at 16K ctx, same populated tokens/seeds. Ordinary + batched adaptive decode."""
import json, os, socket, subprocess, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build/bin/bel-server"))
TARGET = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DRAFT = HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
OUT = Path("/tmp/betelgeuse-qual"); OUT.mkdir(parents=True, exist_ok=True)
CODE = ("def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr)//2]\n"
        "    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\n"
        "# Example usage:\nprint(quicksort([3,6,8,10,1,2,1]))\n" * 2)

def req(port, path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

def run(tag, cache_mib, host_env, spec_args, spec_env):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [SERVER, "-m", str(TARGET), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", "16384", "-b", "512", "-ub", "512", "-np", "1", "-ngl", "99",
           "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-t", "6",
           "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup",
           "--n-cpu-moe", "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", str(cache_mib), "--moe-cache-cpu-share", "0"] + spec_args
    if host_env:
        cmd += ["-kvu"]
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('INK2'): del env[k]
    env.update(BEL_CANONICAL_ARITHMETIC="0")
    env.update(host_env)
    env.update(spec_env)
    logp = OUT / f"placement-{tag}.log"
    with logp.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            ok = False
            for _ in range(2500):
                if proc.poll() is not None: break
                try:
                    if req(port, "health", None, 3)["status"] == "ok": ok = True; break
                except Exception: pass
                time.sleep(0.2)
            assert ok, tag
            base = req(port, "tokenize", {"content": "The history of the northern wall begins with a survey party. " * 8})["tokens"]
            ids = []
            while len(ids) < 8000: ids += base
            ids = ids[:8000]
            r1 = req(port, "completion", {"prompt": ids, "n_predict": 96, "temperature": 0, "top_k": 1, "seed": 42, "cache_prompt": False})
            t1 = r1["timings"]
            r2 = req(port, "completion", {"prompt": CODE, "n_predict": 64, "temperature": 0, "top_k": 1, "seed": 42, "cache_prompt": False})
            t2 = r2["timings"]
            print(f"[{tag}] prose8k: prompt={t1['prompt_per_second']:.0f} gen={t1['predicted_per_second']:.2f} draft={t1.get('draft_n',0)}/{t1.get('draft_n_accepted',0)} "
                  f"| code: prompt={t2['prompt_per_second']:.0f} gen={t2['predicted_per_second']:.2f} draft={t2.get('draft_n',0)}/{t2.get('draft_n_accepted',0)}", flush=True)
            return r1["content"], r2["content"]
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=20)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
    txt = logp.read_text(errors="replace")
    for line in txt.splitlines():
        if "hit" in line.lower() and ("cache" in line.lower() or "store" in line.lower()):
            print(f"[{tag}] {line.strip()[:200]}", flush=True)

SPEC = ["--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
        "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
        "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0",
        "--spec-draft-adaptive"]
HOST = {"BEL_QSA_HOST_MIB": "1024", "BEL_QSA_KV_FORMAT": "nvfp4", "BEL_QSA_HOT_MIB": "64"}
BATCH = {"BEL_EXPERIMENTAL_DFLASH2_BATCH": "1"}

res = {}
res["A-ord"] = run("A-ord", 1024, HOST, [], {})
res["A-batched"] = run("A-batched", 1024, HOST, SPEC, BATCH)
res["B-ord"] = run("B-ord", 1024, {}, [], {})
res["B-batched"] = run("B-batched", 1024, {}, SPEC, BATCH)
res["C-ord"] = run("C-ord", 2800, {}, [], {})
res["C-batched"] = run("C-batched", 2800, {}, SPEC, BATCH)
for k in ("A-batched", "B-batched", "C-batched", "B-ord", "C-ord"):
    print(k, "traj==A-ord:", res[k] == res["A-ord"])
