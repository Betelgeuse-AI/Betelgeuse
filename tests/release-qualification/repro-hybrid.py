#!/usr/bin/env python3
"""Hybrid scheduler A/B at 512K capacity, 8K populated: cpu-share and oracle."""
import json, os, socket, subprocess, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build/bin/bel-server"))
TARGET = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DRAFT = HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
ORACLE = HOME / "fluxaeros-data/qwen4_q2_3r/pilot/pilot_lin_k1.q4o3"
OUT = Path("/tmp/betelgeuse-qual"); OUT.mkdir(parents=True, exist_ok=True)
CODE = ("def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr)//2]\n"
        "    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\n"
        "# Example usage:\nprint(quicksort([3,6,8,10,1,2,1]))\n" * 2)

def req(port, path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

def run(tag, share, oracle):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [SERVER, "-m", str(TARGET), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", "524288", "-b", "512", "-ub", "512", "-np", "1", "-ngl", "99",
           "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-kvu", "-t", "6",
           "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup",
           "--n-cpu-moe", "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", "1024", "--moe-cache-cpu-share", str(share),
           "--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
           "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
           "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0",
           "--spec-draft-adaptive"]
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('INK2'): del env[k]
    env.update(BEL_QSA_HOST_MIB="3072", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="64",
               BEL_CANONICAL_ARITHMETIC="0", BEL_EXPERIMENTAL_DFLASH2_BATCH="1",
               BEL_CUDA_GRAPH_MIN_FREE_MIB="96", BEL_PREFILL_MIN_TOKENS="32768")
    if oracle:
        env["BEL_QWEN4_ORACLE"] = str(ORACLE)
    logp = OUT / f"hybrid-{tag}.log"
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
            import urllib.request
            def completion(body):
                data = json.dumps(body).encode()
                r = Request(f"http://127.0.0.1:{port}/completion", data, {'Content-Type': 'application/json'})
                return json.load(urllib.request.urlopen(r, timeout=900))
            # code prompt for decode speed (tokenize via endpoint)
            code_ids = req(port, "tokenize", {"content": CODE})["tokens"]
            r1 = completion({"prompt": ids, "n_predict": 96, "temperature": 0, "cache_prompt": False})
            r2 = completion({"prompt": code_ids, "n_predict": 64, "temperature": 0, "cache_prompt": False})
            t1, t2 = r1["timings"], r2["timings"]
            print(f"[{tag}] prose8k gen={t1['predicted_per_second']:.2f} draft={t1.get('draft_n',0)}/{t1.get('draft_n_accepted',0)} "
                  f"| code gen={t2['predicted_per_second']:.2f} draft={t2.get('draft_n',0)}/{t2.get('draft_n_accepted',0)}", flush=True)
            return r1["content"], r2["content"]
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=20)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
    txt = logp.read_text(errors="replace")
    for line in txt.splitlines():
        if "oracle" in line.lower() and ("precision" in line.lower() or "hits" in line.lower() or "prefetch" in line.lower()):
            print(f"[{tag}] {line.strip()[:200]}", flush=True)

base = run("base-share0", 0, False)
run("share25", 0.25, False)
run("oracle", 0, True)
run("oracle-share25", 0.25, True)
