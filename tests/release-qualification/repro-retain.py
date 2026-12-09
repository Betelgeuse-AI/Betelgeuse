#!/usr/bin/env python3
"""Snapshot-restore correctness: multi-turn (with edited divergence) vs
fresh ingestion of identical rendered trajectories. Compare continuations."""
import json, os, socket, subprocess, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build-final/bin/bel-server"))
TARGET = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
OUT = Path('/tmp/opencode/resident')

def req(port, path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

def start(logname):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [SERVER, "-m", str(TARGET), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", "65536", "-b", "512", "-ub", "512", "-np", "1", "-ngl", "99",
           "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-kvu", "-t", "6",
           "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup",
           "--n-cpu-moe", "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", "2048", "--moe-cache-cpu-share", "0"]
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('INK2'): del env[k]
    env.update(BEL_QSA_HOST_MIB="2048", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="16")
    logp = OUT / logname
    proc = subprocess.Popen(cmd, stdout=logp.open("w"), stderr=subprocess.STDOUT, env=env)
    for _ in range(2000):
        if proc.poll() is not None: break
        try:
            if req(port, "health", None, 5)["status"] == "ok": break
        except OSError: pass
        time.sleep(0.2)
    assert proc.poll() is None, f"server died rc={proc.poll()}"
    return proc, port

def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=15)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()

def gen(port, ids, n=16, cache=True):
    return req(port, "completion", {"prompt": ids, "n_predict": n, "temperature": 0, "top_k": 1,
                                     "seed": 42, "stream": False, "cache_prompt": cache})

# --- main server: multi-turn with edited divergence ---
proc, port = start("retain-main.log")
base = req(port, "tokenize", {"content": "The history of the northern wall begins with a survey party. " * 8})["tokens"]
def prompt(n, off=0):
    ids = []
    while len(ids) < n + off: ids += base
    return ids[off:off+n]
p1 = prompt(20000)
r1 = gen(port, p1)
print(f"turn1 prompt_n={r1['timings']['prompt_n']} content={r1['content'][:40]!r}", flush=True)
# edited user message: replace tokens [15000:15008] with different text tokens
alt = req(port, "tokenize", {"content": "A completely different caravan route was charted instead. " * 4})["tokens"]
p2 = p1[:15000] + alt[:8] + p1[15008:] + prompt(200, off=7)
r2 = gen(port, p2)
pn2 = r2["timings"]["prompt_n"]
print(f"turn2-edited total={len(p2)} newly={pn2} retained={len(p2)-pn2} content={r2['content'][:40]!r}", flush=True)
# second consecutive truncation (diverge again later)
p3 = p2[:19000] + alt[:8] + p2[19008:]
r3 = gen(port, p3)
print(f"turn3-edited total={len(p3)} newly={r3['timings']['prompt_n']} content={r3['content'][:40]!r}", flush=True)
stop(proc)

# --- fresh reference: ingest p2 and p3 trajectories from scratch ---
proc, port = start("retain-fresh.log")
f2 = gen(port, p2, cache=False)
print(f"fresh p2 newly={f2['timings']['prompt_n']} content={f2['content'][:40]!r}", flush=True)
stop(proc)
print("MATCH p2:", f2["content"] == r2["content"])
Path("/tmp/opencode/resident/retain.json").write_text(json.dumps(
    {"r1": r1["content"], "r2": r2["content"], "r3": r3["content"], "f2": f2["content"],
     "pn2": pn2, "pn3": r3["timings"]["prompt_n"]}))
