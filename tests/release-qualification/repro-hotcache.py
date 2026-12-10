#!/usr/bin/env python3
"""512K capacity, batched DFlash2: hot-cache 16 vs 64 MiB, growing-context
chat session (thinking off). Reports per-turn gen speed + store hit rate
from shutdown log + timestamp gaps in prefill."""
import json, os, socket, subprocess, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build/bin/bel-server"))
TARGET = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DRAFT = HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
OUT = Path("/tmp/betelgeuse-qual"); OUT.mkdir(parents=True, exist_ok=True)

def req(port, path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

def run(hot_mib):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [SERVER, "-m", str(TARGET), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", "524288", "-b", "512", "-ub", "512", "-np", "1", "-ngl", "99",
           "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-kvu", "-t", "6",
           "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup",
           "--n-cpu-moe", "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", "1024", "--moe-cache-cpu-share", "0",
           "--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
           "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
           "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0",
           "--spec-draft-adaptive"]
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('INK2'): del env[k]
    env.update(BEL_QSA_HOST_MIB="3072", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB=str(hot_mib),
               BEL_CANONICAL_ARITHMETIC="0", BEL_EXPERIMENTAL_DFLASH2_BATCH="1",
               BEL_CUDA_GRAPH_MIN_FREE_MIB="96")
    logp = OUT / f"hotcache-{hot_mib}.log"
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
            assert ok, f"hot={hot_mib} rc={proc.poll()}"
            print(f"free-if-any: listening hot={hot_mib}", flush=True)
            msgs = [{"role": "system", "content": "You are a coding assistant. Use tools when needed."},
                    {"role": "user", "content": ("Review this design note: " + "The northern wall survey party recorded measurements at dawn. " * 120)}]
            for turn in range(4):
                t0 = time.monotonic()
                r = req(port, "v1/chat/completions", {"messages": msgs, "max_tokens": 96, "temperature": 0,
                                                      "chat_template_kwargs": {"enable_thinking": False}})
                wall = time.monotonic() - t0
                u = r.get("usage", {})
                ch = (r.get("choices") or [{}])[0]
                content = (ch.get("message") or {}).get("content") or ""
                print(f"hot={hot_mib} turn{turn}: wall={wall:.1f}s prompt_tokens={u.get('prompt_tokens')} "
                      f"cached={(u.get('prompt_tokens_details') or {}).get('cached_tokens')} "
                      f"completion={u.get('completion_tokens')} content={content[:40]!r}", flush=True)
                msgs.append({"role": "assistant", "content": content})
                msgs.append({"role": "user", "content": f"Follow-up question number {turn}: give one more detail about the survey."})
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=20)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
    txt = logp.read_text(errors="replace")
    for line in txt.splitlines():
        if "QSA host store hits=" in line or "entered prefill phase" in line:
            print(f"hot={hot_mib} LOG: {line.strip()[:220]}", flush=True)
    # timestamp gaps in prompt processing
    import re
    last = None; gaps = []
    for m in re.finditer(r"^(\d+)\.(\d+)\.(\d+) .*prompt processing, n_tokens =\s*(\d+)", txt, re.M):
        t = int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 1000.0
        n = int(m.group(4))
        if last and t - last[0] > 1.0:
            gaps.append((last[1], n, round(t - last[0], 2)))
        last = (t, n)
    print(f"hot={hot_mib} prompt gaps >1s: {gaps[:6]}", flush=True)

run(16)
run(64)
