#!/usr/bin/env python3
"""Three continuation cases: exact extension, chat-template, divergent suffix.
Reports newly evaluated tokens (timings.prompt_n) vs total prompt length."""
import json, os, socket, subprocess, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
WT = HOME / "Betelgeuse"
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build-final/bin/bel-server"))
TARGET = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
OUT = Path('/tmp/opencode/resident')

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
logp = OUT / "cases.log"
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
        assert ok, f"rc={proc.poll()}"
        base = req(port, "tokenize", {"content": "The history of the northern wall begins with a survey party. " * 8})["tokens"]
        def prompt(n, off=0):
            ids = []
            while len(ids) < n + off: ids += base
            return ids[off:off+n]
        def show(tag, r, total):
            t = r.get("timings", {})
            pn = t.get("prompt_n", -1)
            print(f"{tag}: total_prompt={total} newly_evaluated={pn} retained={total-pn if pn>=0 else '?'} "
                  f"content={r.get('content','')[:40]!r}", flush=True)
            return r
        p1 = prompt(6000)
        r1 = show("T1 initial", req(port, "completion", {"prompt": p1, "n_predict": 24, "temperature": 0,
                        "top_k": 1, "seed": 42, "stream": False, "cache_prompt": True}), len(p1))
        gen_ids = req(port, "tokenize", {"content": r1["content"]})["tokens"]
        print(f"  generated tokens retokenized: {len(gen_ids)}", flush=True)
        # Case 1: exact extension (prompt + generated text retokenized)
        p2 = p1 + gen_ids
        r2 = show("T2 exact-extension", req(port, "completion", {"prompt": p2, "n_predict": 16, "temperature": 0,
                        "top_k": 1, "seed": 42, "stream": False, "cache_prompt": True}), len(p2))
        # Case 2: chat template continuation (fresh slot after clear? use chat endpoint new task)
        msgs1 = [{"role": "user", "content": "Write a short paragraph about a northern wall survey. " * 600}]
        c1 = req(port, "v1/chat/completions", {"messages": msgs1, "max_tokens": 24, "temperature": 0})
        print(f"T3 chat-1 usage={c1.get('usage')} content={c1['choices'][0]['message']['content'][:40]!r}", flush=True)
        msgs2 = msgs1 + [{"role": "assistant", "content": c1['choices'][0]['message']['content']},
                         {"role": "user", "content": "Continue with one more sentence."}]
        c2 = req(port, "v1/chat/completions", {"messages": msgs2, "max_tokens": 16, "temperature": 0})
        print(f"T4 chat-2 usage={c2.get('usage')} content={c2['choices'][0]['message']['content'][:40]!r}", flush=True)
        # Case 3: divergent suffix on raw prompt reuse
        p3 = p1 + prompt(500, off=101)
        r3 = show("T5 divergent", req(port, "completion", {"prompt": p3, "n_predict": 16, "temperature": 0,
                        "top_k": 1, "seed": 42, "stream": False, "cache_prompt": True}), len(p3))
        print("CASES DONE")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
