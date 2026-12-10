#!/usr/bin/env python3
"""CLI consolidation validation: CLI vs legacy env matched generation, errors, precedence."""
import json, os, socket, subprocess, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = str(Path(__file__).resolve().parents[2] / "build/bin/bel-server")
MODEL = HOME / "Models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DRAFT = HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
OUT = Path("/tmp/betelgeuse-qual"); OUT.mkdir(parents=True, exist_ok=True)
ROOT = Path(__file__).resolve().parents[2]

def req(port, path, body=None, timeout=1200):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

def launch(tag, extra_args, extra_env):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [SERVER, "-m", str(MODEL), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", "524288", "-b", "256", "-ub", "256", "-np", "1", "-ngl", "99", "-fa", "on",
           "-t", "6", "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup",
           "--n-cpu-moe", "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", "2560", "--moe-cache-cpu-share", "0",
           "--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
           "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
           "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0",
           "--spec-draft-adaptive"] + extra_args
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('GSQ_') or k.startswith('INK2'): del env[k]
    env.update(extra_env)
    logp = OUT / f"cli-{tag}.log"
    proc = subprocess.Popen(cmd, stdout=logp.open("w"), stderr=subprocess.STDOUT, env=env)
    t0 = time.time(); ok = False
    while time.time() - t0 < 300:
        if proc.poll() is not None: break
        try:
            if req(port, "health", None, 3)["status"] == "ok": ok = True; break
        except Exception: pass
        time.sleep(0.2)
    return proc, port, logp, ok

def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=20)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()

def gen8k(port):
    txt = ""
    for f in ["docs/betelgeuse-512k.md", "docs/final-qualification-matrix.md"]:
        txt += (ROOT / f).read_text(errors="replace") + "\n\n"
    ids = req(port, "tokenize", {"content": txt})["tokens"][:8000]
    r = req(port, "completion", {"prompt": ids, "n_predict": 32, "temperature": 0, "seed": 42, "cache_prompt": False})
    return r

results = {}
# A: pure CLI, -ctk nvfp4 (no -kvu, no host env)
proc, port, logp, ok = launch("cli-nvfp4",
    ["-ctk", "nvfp4", "-ctv", "nvfp4", "--kv-host-mib", "3072", "--kv-hot-mib", "64",
     "--prefill-min-tokens", "4096", "--prefill-ubatch", "2048", "--spec-verify", "batched"],
    {"BEL_CANONICAL_ARITHMETIC": "0"})
print("[A] init_ok=", ok, flush=True)
if ok:
    r = gen8k(port); results["A"] = r["content"]
    t = r["timings"]
    print(f"[A] prefill={t['prompt_per_second']:.0f} decode={t['predicted_per_second']:.2f} draft={t.get('draft_n',0)}/{t.get('draft_n_accepted',0)} content={r['content'][:80]!r}", flush=True)
stop(proc)
# B: legacy env config
proc, port, logp, ok = launch("env-legacy",
    ["-ctk", "q4_0", "-ctv", "q4_0", "-kvu"],
    {"BEL_QSA_HOST_MIB": "3072", "BEL_QSA_HOT_MIB": "64", "BEL_QSA_KV_FORMAT": "nvfp4",
     "BEL_PREFILL_MIN_TOKENS": "4096", "BEL_PREFILL_UBATCH": "2048", "BEL_EXPERIMENTAL_DFLASH2_BATCH": "1",
     "BEL_CANONICAL_ARITHMETIC": "0", "BEL_CUDA_GRAPH_MIN_FREE_MIB": "96"})
print("[B] init_ok=", ok, flush=True)
if ok:
    r = gen8k(port); results["B"] = r["content"]
    t = r["timings"]
    print(f"[B] prefill={t['prompt_per_second']:.0f} decode={t['predicted_per_second']:.2f} draft={t.get('draft_n',0)}/{t.get('draft_n_accepted',0)} content={r['content'][:80]!r}", flush=True)
stop(proc)
print("PARITY A==B:", results.get("A") == results.get("B"), flush=True)
for tag in ("cli-nvfp4", "env-legacy"):
    for line in (OUT / f"cli-{tag}.log").read_text(errors="replace").splitlines():
        if "bel config" in line or "deprecated" in line or "QSA host store" in line or "ignoring legacy" in line:
            print(f"[{tag}] {line.strip()[:220]}", flush=True)
# F: nvfp4 auto host budget (no --kv-host-mib)
proc, port, logp, ok = launch("cli-auto", ["-ctk", "nvfp4", "-ctv", "nvfp4", "--kv-hot-mib", "64"], {"BEL_CANONICAL_ARITHMETIC": "0"})
print("[F auto-budget] init_ok=", ok, flush=True)
if ok:
    r = gen8k(port); t = r["timings"]
    print(f"[F] prefill={t['prompt_per_second']:.0f} decode={t['predicted_per_second']:.2f} content={r['content'][:60]!r}", flush=True)
stop(proc)
for line in (OUT / "cli-cli-auto.log").read_text(errors="replace").splitlines():
    if "QSA host store" in line or "bel config" in line:
        print(f"[F] {line.strip()[:220]}", flush=True)
print("DONE-ABF", flush=True)
