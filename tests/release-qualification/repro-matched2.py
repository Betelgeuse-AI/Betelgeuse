#!/usr/bin/env python3
"""Matched separated benchmarks: rust thinking on/off, raw rust, prose continuation,
historical coding, UD vs GSQ acceptance. No repetitive filler (docs-text prefix)."""
import json, os, socket, subprocess, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build/bin/bel-server"))
GSQ = HOME / "Models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
UD = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DRAFT = HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
OUT = Path("/tmp/betelgeuse-qual"); OUT.mkdir(parents=True, exist_ok=True)
RUST_CODE_PREFIX = "fn fibonacci(n: u64) -> u64 {\n    if n < 2 {\n        return n;\n    }\n    "
CODE_HIST = ("def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr)//2]\n"
             "    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n"
             "    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\n"
             "# Example usage:\nprint(quicksort([3,6,8,10,1,2,1]))\n" * 2)

def req(port, path, body=None, timeout=1800):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

def vmswap():
    d = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        if line.split()[0] in ("pswpin", "pswpout"): d[line.split()[0]] = int(line.split()[1])
    return d

def prefix_text_and_ids(port):
    files = ["docs/betelgeuse-512k.md", "docs/final-qualification-matrix.md",
             "research/qwen4/q3.23-gsq-correctness-single-row.md",
             "research/qwen4/q3.21-gsq-optimisation.md", "docs/release-integration-manifest.md"]
    txt = ""
    for f in files:
        p = Path(__file__).resolve().parents[2] / f
        if p.exists(): txt += p.read_text(errors="replace") + "\n\n"
    ids = req(port, "tokenize", {"content": txt})["tokens"]
    return txt, ids[:8000]

def start(tag, model, ctx, cache, basin):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [SERVER, "-m", str(model), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", str(ctx), "-b", "256", "-ub", "256", "-np", "1", "-ngl", "99", "-fa", "on",
           "-ctk", "q4_0", "-ctv", "q4_0", "-t", "6", "--load-mode", "none", "--lazy-mode", "on",
           "--cache-ram", "0", "--no-warmup", "--backend-sampling", "--n-cpu-moe", "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", str(cache), "--moe-cache-cpu-share", "0",
           "--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
           "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
           "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0",
           "--spec-draft-adaptive"]
    if basin: cmd += ["-kvu"]
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('INK2') or k.startswith('GSQ_'): del env[k]
    env.update(BEL_CANONICAL_ARITHMETIC="0", BEL_EXPERIMENTAL_DFLASH2_BATCH="1", BEL_CUDA_GRAPH_MIN_FREE_MIB="96")
    if basin:
        env.update(BEL_QSA_HOST_MIB="3072", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="64", BEL_PREFILL_MIN_TOKENS="32768")
    logp = OUT / f"matched2-{tag}.log"
    proc = subprocess.Popen(cmd, stdout=logp.open("w"), stderr=subprocess.STDOUT, env=env)
    t0 = time.time(); ok = False
    while time.time() - t0 < 300:
        if proc.poll() is not None: break
        try:
            if req(port, "health", None, 3)["status"] == "ok": ok = True; break
        except Exception: pass
        time.sleep(0.2)
    if not ok:
        print(f"[{tag}] INIT FAILED\n" + "\n".join(logp.read_text(errors='replace').splitlines()[-4:])); raise SystemExit(1)
    return proc, port, logp

def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=20)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()

def ntok(port, text):
    if not text: return 0
    return len(req(port, "tokenize", {"content": text})["tokens"])

def show(tag, label, t, content, extra=""):
    print(f"[{tag}] {label}: prompt_n={t.get('prompt_n')} prefill={t.get('prompt_per_second',-1):.0f} tok/s "
          f"decode={t.get('predicted_per_second',-1):.2f} tok/s pred_n={t.get('predicted_n')} "
          f"draft={t.get('draft_n',0)}/{t.get('draft_n_accepted',0)} {extra} content={content[:120]!r}", flush=True)

def run_gsq512():
    proc, port, logp = start("gsq512", GSQ, 524288, 2560, True)
    try:
        ptxt, pids = prefix_text_and_ids(port)
        chat_prefix = ptxt[:26000]
        # T1 rust chat thinking enabled (default template)
        sw0 = vmswap()
        r = req(port, "v1/chat/completions", {"messages": [{"role": "user", "content": chat_prefix + "\n\nWrite a rust fibonacci sequence code."}],
                  "max_tokens": 512, "temperature": 0, "seed": 42})
        msg = r["choices"][0]["message"]; rea = msg.get("reasoning_content", "") or ""; vis = msg.get("content", "") or ""
        show("gsq512", "T1 rust-chat-think", r.get("timings", {}), vis,
             f"reasoning_tok={ntok(port, rea)} visible_tok={ntok(port, vis)} swapio_out={vmswap()['pswpout']-sw0['pswpout']}p")
        # T2 rust chat thinking disabled
        sw0 = vmswap()
        r = req(port, "v1/chat/completions", {"messages": [{"role": "user", "content": chat_prefix + "\n\nWrite a rust fibonacci sequence code."}],
                  "max_tokens": 512, "temperature": 0, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}})
        msg = r["choices"][0]["message"]; rea = msg.get("reasoning_content", "") or ""; vis = msg.get("content", "") or ""
        show("gsq512", "T2 rust-chat-nothink", r.get("timings", {}), vis,
             f"reasoning_tok={ntok(port, rea)} visible_tok={ntok(port, vis)} swapio_out={vmswap()['pswpout']-sw0['pswpout']}p")
        # T3 raw rust continuation on same 8k prefix
        rids = req(port, "tokenize", {"content": RUST_CODE_PREFIX})["tokens"]
        sw0 = vmswap()
        r = req(port, "completion", {"prompt": pids + rids, "n_predict": 512, "temperature": 0, "seed": 42, "cache_prompt": False})
        show("gsq512", "T3 rust-raw-cont", r["timings"], r["content"], f"swapio_out={vmswap()['pswpout']-sw0['pswpout']}p")
        # T4 prose continuation on same 8k prefix
        sw0 = vmswap()
        r = req(port, "completion", {"prompt": pids, "n_predict": 512, "temperature": 0, "seed": 42, "cache_prompt": False})
        show("gsq512", "T4 prose-cont", r["timings"], r["content"], f"swapio_out={vmswap()['pswpout']-sw0['pswpout']}p")
    finally:
        stop(proc)
    for line in logp.read_text(errors="replace").splitlines():
        if "adaptive dflash2" in line: print("LOG:", line.strip()[-160:], flush=True)

def run_legacy_hist():
    proc, port, logp = start("legacyhist", GSQ, 4096, 4096, False)
    try:
        ids = req(port, "tokenize", {"content": CODE_HIST})["tokens"]
        r = req(port, "completion", {"prompt": ids, "n_predict": 128, "temperature": 0, "seed": 42, "cache_prompt": False})
        show("legacyhist", "T5 hist-coding128", r["timings"], r["content"])
    finally:
        stop(proc)
    for line in logp.read_text(errors="replace").splitlines():
        if "adaptive dflash2" in line: print("LOG:", line.strip()[-160:], flush=True)

def run_ud512():
    proc, port, logp = start("ud512", UD, 524288, 1024, True)
    try:
        ptxt, pids = prefix_text_and_ids(port)
        rids = req(port, "tokenize", {"content": RUST_CODE_PREFIX})["tokens"]
        r = req(port, "completion", {"prompt": pids + rids, "n_predict": 256, "temperature": 0, "seed": 42, "cache_prompt": False})
        show("ud512", "UD rust-raw-cont256", r["timings"], r["content"])
        r = req(port, "completion", {"prompt": pids, "n_predict": 256, "temperature": 0, "seed": 42, "cache_prompt": False})
        show("ud512", "UD prose-cont256", r["timings"], r["content"])
    finally:
        stop(proc)
    for line in logp.read_text(errors="replace").splitlines():
        if "adaptive dflash2" in line: print("LOG:", line.strip()[-160:], flush=True)

which = sys.argv[1] if len(sys.argv) > 1 else "gsq512"
{"gsq512": run_gsq512, "legacyhist": run_legacy_hist, "ud512": run_ud512}[which]()
print("DONE", which, flush=True)
