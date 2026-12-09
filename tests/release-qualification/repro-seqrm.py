#!/usr/bin/env python3
"""Reproduce multi-turn seq_rm abort: req1 prompt+gen, req2 shared prefix + new suffix."""
import json, os, socket, subprocess, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
WT = HOME / "Betelgeuse"
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build-final/bin/bel-server"))
TARGET = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"

def req(port, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

resident = len(sys.argv) > 1 and sys.argv[1] == "resident"
spec = len(sys.argv) > 2 and sys.argv[2] == "spec"
with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
cmd = [SERVER, "-m", str(TARGET), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
       "-c", "32768", "-b", "512", "-ub", "512", "-np", "1", "-ngl", "99",
       "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-kvu", "-t", "6",
       "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup",
       "--n-cpu-moe", "25",
       "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
       "--moe-cache-mib", "2048", "--moe-cache-cpu-share", "0"]
if spec:
    DRAFT = HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
    cmd[cmd.index("-c") + 1] = "16384"
    cmd += ["--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
            "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
            "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0"]
env = os.environ.copy()
for k in list(env):
    if k.startswith('BEL_') or k.startswith('INK2'): del env[k]
env.update(BEL_QSA_HOST_MIB="1024", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="16")
if resident: env["BEL_QSA_GPU_RESIDENT"] = "1"
if spec: env.update(BEL_EXPERIMENTAL_DFLASH2_BATCH="1", BEL_CANONICAL_ARITHMETIC="0")
logp = Path(f"/tmp/opencode/resident/repro-{'resident' if resident else 'classic'}.log")
with logp.open("w") as log:
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        ok = False
        for _ in range(2000):
            if proc.poll() is not None: break
            try:
                if req(port, "health", None, 5)["status"] == "ok": ok = True; break
            except OSError: pass
            time.sleep(0.2)
        assert ok, f"server exited rc={proc.poll()}"
        base = req(port, "tokenize", {"content": "The history of the northern wall begins with a survey party. " * 8})["tokens"]
        def prompt(n, off=0):
            ids = []
            while len(ids) < n + off: ids += base
            return ids[off:off+n]
        p1 = prompt(6000)
        r1 = req(port, "completion", {"prompt": p1, "n_predict": 16, "temperature": 0, "top_k": 1,
                                      "seed": 42, "stream": False, "cache_prompt": True})
        print(f"r1 ok: {r1['content'][:50]!r} prompt_tps={r1['timings']['prompt_per_second']:.0f}", flush=True)
        p2 = p1 + prompt(2000, off=13)
        r2 = req(port, "completion", {"prompt": p2, "n_predict": 16, "temperature": 0, "top_k": 1,
                                      "seed": 42, "stream": False, "cache_prompt": True})
        print(f"r2 ok: {r2['content'][:50]!r} prompt_n={r2['timings']['prompt_n']}", flush=True)
        p3 = p2 + prompt(500, off=29)
        r3 = req(port, "completion", {"prompt": p3, "n_predict": 8, "temperature": 0, "top_k": 1,
                                      "seed": 42, "stream": False, "cache_prompt": True})
        print(f"r3 ok: {r3['content'][:50]!r} prompt_n={r3['timings']['prompt_n']}", flush=True)
        print("MULTITURN OK")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
