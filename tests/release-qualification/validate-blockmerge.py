#!/usr/bin/env python3
"""Validate block-merged GSQ vs base vs runtime --lora (greedy + logprob divergence)."""
import json, os, socket, subprocess, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = str(Path(__file__).resolve().parents[2] / "build/bin/bel-server")
BASE = HOME / "Models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
MERGED = HOME / "Models/Qwen4-35B-A3B-GSQ-RCO-uncensored-blockmerged/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-uncensored-blockmerged.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
LORA = HOME / "Models/LoRA/Qwen4-35B-A3B-Uncensored-LoRA.gguf"

def req(port, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

def run(tag, model, extra):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [SERVER, "-m", str(model), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", "4096", "-b", "512", "-ub", "512", "-np", "1", "-ngl", "99", "-fa", "on",
           "-ctk", "q4_0", "-ctv", "q4_0", "-t", "6", "--load-mode", "none", "--lazy-mode", "on",
           "--cache-ram", "0", "--no-warmup", "--n-cpu-moe", "25", "--fit", "off",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", "2048", "--moe-cache-cpu-share", "0", "--spec-type", "none"] + extra
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_'):
            del env[k]
    logp = Path(f"/tmp/opencode/mergeval-{tag}.log")
    proc = subprocess.Popen(cmd, stdout=logp.open("w"), stderr=subprocess.STDOUT, env=env)
    try:
        ok = False; t0 = time.time()
        while time.time() - t0 < 300:
            if proc.poll() is not None:
                break
            try:
                if req(port, "health", None, 3)["status"] == "ok":
                    ok = True; break
            except Exception:
                pass
            time.sleep(0.3)
        if not ok:
            print(tag, "INIT FAILED", "\n".join(logp.read_text(errors='replace').splitlines()[-3:]), flush=True)
            return None
        txt = (Path(__file__).resolve().parents[2] / "docs/betelgeuse-512k.md").read_text(errors="replace") * 2
        ids = req(port, "tokenize", {"content": txt})["tokens"][:512]
        r = req(port, "completion", {"prompt": ids, "n_predict": 16, "temperature": 0, "seed": 42,
                                     "cache_prompt": False, "logprobs": True, "n_probs": 1})
        lps = [e.get("logprob") for e in r.get("completion_probabilities", []) if e.get("logprob") is not None]
        print(tag, "gen:", repr(r["content"][:70]), flush=True)
        return (r["content"], lps)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

base = run("base", BASE, [])
lora_rt = run("lora-runtime", BASE, ["--lora", str(LORA)])
merged = run("merged", MERGED, [])

def cmpascii(a, b, label):
    if a and b:
        same = sum(1 for x, y in zip(a[0], b[0]) if x == y)
        print(f"{label}: char_match={same}/{max(len(a[0]), len(b[0]))} len {len(a[0])}vs{len(b[0])}")
        if a[1] and b[1]:
            import statistics
            d = [abs(x - y) for x, y in zip(a[1], b[1])]
            print(f"{label}: mean|dlogprob|={statistics.mean(d):.4f} max={max(d):.3f} n={len(d)}")

cmpascii(merged, base, "merged-vs-base")
cmpascii(merged, lora_rt, "merged-vs-lora-runtime")
cmpascii(lora_rt, base, "lora-runtime-vs-base")
print("DONE")
