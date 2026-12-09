#!/usr/bin/env python3
"""First-token logprobs: fresh ingestion vs snapshot-restored (divergent edit)."""
import json, os, socket, subprocess, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build-final/bin/bel-server"))
TARGET = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"

def req(port, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
cmd = [SERVER, "-m", str(TARGET), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
       "-c", "32768", "-b", "512", "-ub", "512", "-np", "1", "-ngl", "99",
       "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-kvu", "-t", "6",
       "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup",
       "--n-cpu-moe", "25",
       "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
       "--moe-cache-mib", "2048", "--moe-cache-cpu-share", "0"]
env = os.environ.copy()
for k in list(env):
    if k.startswith('BEL_') or k.startswith('INK2'): del env[k]
env.update(BEL_QSA_HOST_MIB="1024", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="16")
with open("/tmp/opencode/resident/logp2.log", "w") as log:
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        for _ in range(2500):
            if proc.poll() is not None: break
            try:
                if req(port, "health", None, 3)["status"] == "ok": break
            except Exception: pass
            time.sleep(0.2)
        assert proc.poll() is None
        base = req(port, "tokenize", {"content": "The history of the northern wall begins with a survey party. " * 8})["tokens"]
        def prompt(n, off=0):
            ids = []
            while len(ids) < n + off: ids += base
            return ids[off:off+n]
        def first_lp(ids):
            r = req(port, "v1/completions", {"prompt": ids, "max_tokens": 1, "temperature": 0, "logprobs": 5, "cache_prompt": False})
            ch = r["choices"][0]
            lp = (ch.get("logprobs") or {}).get("top_logprobs") or []
            return (ch["text"], lp[0] if lp else None)
        p1 = prompt(6000)
        # fresh: first-token logprobs at end of p1 (n_predict=1 via max_tokens; prompt evaluated fully)
        txt_f, lp_f = first_lp(p1)
        print("FRESH:", repr(txt_f), lp_f, flush=True)
        # ingest p1 fully (cache), then divergent edit at 5900 and continue original suffix to 6000, gen 1 logprobs
        req(port, "completion", {"prompt": p1, "n_predict": 1, "temperature": 0, "cache_prompt": True})
        alt = req(port, "tokenize", {"content": "A completely different caravan route was charted instead. " * 4})["tokens"]
        # edit then restore original suffix: p2 = p1[:5900] + alt8 + p1[5908:] then ask logprobs at end via completion on p2-vs-slot?
        # Instead: divergent turn with p2 (restores snapshot, replays), then continuation logprobs are for p2's end - not comparable.
        # Comparable test: regen-style: after restore of p1-prefix, generate from p1 end state:
        # send p1 again (exact continuation after gen-1 token '.'): slot has p1+['.'] ; common prefix = 6000
        r2 = req(port, "v1/completions", {"prompt": p1, "max_tokens": 1, "temperature": 0, "logprobs": 5, "cache_prompt": True})
        ch2 = r2["choices"][0]
        lp2 = ((ch2.get("logprobs") or {}).get("top_logprobs") or [None])[0]
        print("RESTORED-CONT:", repr(ch2["text"]), lp2, "cached_usage:", r2.get("usage"), flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
