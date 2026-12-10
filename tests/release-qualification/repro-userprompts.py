#!/usr/bin/env python3
"""User-prompt tests: rust fibonacci (chat), mandela prose (chat + 8K populated),
512K/1M BasinKV and GPU-KV attempts. Usage: repro-userprompts.py <mode>"""
import json, os, socket, subprocess, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build/bin/bel-server"))
MODEL = HOME / "Models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DRAFT = HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
OUT = Path("/tmp/betelgeuse-qual"); OUT.mkdir(parents=True, exist_ok=True)
RUST = "write a rust fibonacci sequence code"
MANDELA = "few words on nelson mandela"

def req(port, path, body=None, timeout=1200):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

def vmswap():
    d = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        if line.split()[0] in ("pswpin", "pswpout"): d[line.split()[0]] = int(line.split()[1])
    return d

def gpu_free():
    try: return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
    except Exception: return -1

def proc_mem(pid):
    rss = swap = 0
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Rss:"): rss = int(line.split()[1])
            elif line.startswith("Swap:"): swap = int(line.split()[1])
    except OSError: pass
    return rss // 1024, swap // 1024

def start(tag, ctx, cache, basin, phase_ub, host_mib="3072", ub="512"):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [SERVER, "-m", str(MODEL), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", str(ctx), "-b", ub, "-ub", ub, "-np", "1", "-ngl", "99", "-fa", "on",
           "-ctk", "q4_0", "-ctv", "q4_0", "-t", "6", "--load-mode", "none", "--lazy-mode", "on",
           "--cache-ram", "0", "--no-warmup", "--backend-sampling", "--n-cpu-moe", "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", str(cache), "--moe-cache-cpu-share", "0"]
    if os.environ.get("USER_NOSPEC") == "1":
        cmd += ["--spec-type", "none"]
    else:
        cmd += ["--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
                "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
                "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0",
                "--spec-draft-adaptive"]
    if basin: cmd += ["-kvu"]
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('INK2') or k.startswith('GSQ_'): del env[k]
    env.update(BEL_CANONICAL_ARITHMETIC="0", BEL_EXPERIMENTAL_DFLASH2_BATCH="1",
               BEL_CUDA_GRAPH_MIN_FREE_MIB="96", BEL_PHASE_PREFILL="1", BEL_PREFILL_STREAM="complete",
               BEL_PREFILL_UBATCH=str(phase_ub))
    if basin:
        env.update(BEL_QSA_HOST_MIB=host_mib, BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="64",
                   BEL_PREFILL_MIN_TOKENS="32768")
    logp = OUT / f"user-{tag}.log"
    proc = subprocess.Popen(cmd, stdout=logp.open("w"), stderr=subprocess.STDOUT, env=env)
    t0 = time.time(); ok = False
    while time.time() - t0 < 300:
        if proc.poll() is not None: break
        try:
            if req(port, "health", None, 3)["status"] == "ok": ok = True; break
        except Exception: pass
        time.sleep(0.2)
    if not ok:
        lines = logp.read_text(errors='replace').splitlines()
        err = next((l.strip()[:170] for l in lines if "out of memory" in l or "needs" in l and "bytes" in l or "failed to allocate" in l), "") or (lines[-1][:170] if lines else "?")
        print(f"[{tag}] INIT FAILED rc={proc.poll()} {err}", flush=True)
        if proc.poll() is None: proc.terminate()
        return None, None
    print(f"[{tag}] init {time.time()-t0:.1f}s freeVRAM={gpu_free()}MiB", flush=True)
    return proc, port

def stop(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=20)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()

def chat(port, tag, proc, label, text, n=128):
    sw0 = vmswap()
    r = req(port, "v1/chat/completions", {"messages": [{"role": "user", "content": text}],
              "max_tokens": n, "temperature": 0, "seed": 42})
    t = r.get("timings", {})
    content = r["choices"][0]["message"]["content"] or ("[reasoning] " + r["choices"][0]["message"].get("reasoning_content", ""))
    rss, swap = proc_mem(proc.pid); sw1 = vmswap()
    print(f"[{tag}] {label}: decode={t.get('predicted_per_second', -1):.2f} tok/s prefill={t.get('prompt_per_second', -1):.0f} "
          f"draft={t.get('draft_n',0)}/{t.get('draft_n_accepted',0)} free={gpu_free()}MiB rss={rss} pswap={swap}MiB "
          f"swapio=({sw1['pswpin']-sw0['pswpin']}/{sw1['pswpout']-sw0['pswpout']}p) content={content[:160]!r}", flush=True)
    return content

def mandela8k(port, tag, proc, gen_n):
    base = req(port, "tokenize", {"content": MANDELA + ". "})["tokens"]
    ids = []
    while len(ids) < 8000: ids += base
    ids = ids[:8000]
    sw0 = vmswap()
    r = req(port, "completion", {"prompt": ids, "n_predict": gen_n, "temperature": 0, "seed": 42, "cache_prompt": False})
    t = r["timings"]; rss, swap = proc_mem(proc.pid); sw1 = vmswap()
    print(f"[{tag}] mandela8k: prefill={t['prompt_per_second']:.0f} tok/s decode={t['predicted_per_second']:.2f} tok/s "
          f"draft={t.get('draft_n',0)}/{t.get('draft_n_accepted',0)} free={gpu_free()}MiB rss={rss} pswap={swap}MiB "
          f"swapio=({sw1['pswpin']-sw0['pswpin']}/{sw1['pswpout']-sw0['pswpout']}p) content={r['content'][:120]!r}", flush=True)

mode = sys.argv[1]
if mode == "legacybest":
    proc, port = start("legacybest", 4096, 4096, False, 4096)
    try:
        chat(port, "legacybest", proc, "rust-chat128", RUST)
        chat(port, "legacybest", proc, "mandela-chat128", MANDELA)
    finally: stop(proc)
elif mode == "basin512":
    proc, port = start("basin512", 524288, 2560, True, 0, ub="256")
    try:
        mandela8k(port, "basin512", proc, 128)
        chat(port, "basin512", proc, "rust-chat128", RUST)
    finally: stop(proc)
elif mode == "basin1m":
    proc, port = start("basin1m", 1048576, 1024, True, 0, host_mib="6144", ub="256")
    if proc:
        try:
            mandela8k(port, "basin1m", proc, 128)
            chat(port, "basin1m", proc, "rust-chat128", RUST, 128)
        finally: stop(proc)
elif mode == "gpukv512":
    proc, port = start("gpukv512", 524288, 0, False, 256, ub="256")
    if proc:
        try: mandela8k(port, "gpukv512", proc, 32)
        finally: stop(proc)
elif mode == "gpukv1m":
    proc, port = start("gpukv1m", 1048576, 512, False, 256, ub="256")
    if proc:
        try: mandela8k(port, "gpukv1m", proc, 32)
        finally: stop(proc)
print("DONE", mode, flush=True)
