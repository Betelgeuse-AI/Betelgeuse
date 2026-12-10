#!/usr/bin/env python3
"""GSQ-RCO IQ3_XXS peak benchmark vs historical Q2 peaks.

GSQ shard 2 (per_layer_token_embd only) is absent on disk; the UD
PLE-only shard is passed via --ple (loader special case). Expert
weights are pure GSQ. Modes: smoke | q22c [cache share] | decode | basin
"""
import json, os, socket, subprocess, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build/bin/bel-server"))
MODEL = HOME / "Models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DRAFT = HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
OUT = Path("/tmp/betelgeuse-qual"); OUT.mkdir(parents=True, exist_ok=True)
SECTIONS = [
    "Architecture overview: Qwen4-35B-A3B combines 30 Gated DeltaNet linear-recurrent layers with 10 QSA sparse attention layers and 256 routed experts per layer (top-8 activation) alongside shared dense experts and layer-20 per-layer n-gram embeddings.\n\n",
    "PCIe DMA concurrency requires dedicated non-blocking streams paired with hardware event synchronization so host-to-device transfers execute asynchronously on copy engines while compute streams saturate Tensor Core pipelines across multi-thousand-token prompts.\n\n",
    "Memory residency across a 12 GiB SM86 GPU balances model buffers (~8.0 GiB), hybrid KV and recurrent state pools, bounded double-buffered expert staging (~832 MiB), and physical microbatch scratch while restoring full 3 GiB decode caches before autoregressive generation.\n\n",
    "Multi-turn assistant workflows reuse prefix state in KV, recurrent DeltaNet states, and compressed QSA index keys cleanly across short follow-up turns (which stay in the hot decode cache) and long code/document injections (which trigger phase-borrowed prefill).\n\n",
    "def stream_layer_weights(layer_idx, staging_slots, copy_stream, compute_stream, ev_copy, ev_comp):\n    slot = layer_idx % len(staging_slots)\n    wait_event(copy_stream, ev_comp[slot])\n    memcpy_async_h2d(staging_slots[slot], host_weights[layer_idx], copy_stream)\n    record_event(ev_copy[slot], copy_stream)\n    wait_event(compute_stream, ev_copy[slot])\n\n",
]
CODE = ("def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr)//2]\n"
        "    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\n"
        "# Example usage:\nprint(quicksort([3,6,8,10,1,2,1]))\n" * 2)

def req(port, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

def gpu_free():
    try: return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
    except Exception: return -1

def proc_mem(pid):
    rss = anon = swap = 0
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Rss:"): rss = int(line.split()[1])
            elif line.startswith("Anonymous:"): anon = int(line.split()[1])
            elif line.startswith("Swap:"): swap = int(line.split()[1])
    except OSError: pass
    return rss // 1024, anon // 1024, swap // 1024

def memavail():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"): return int(line.split()[1]) // 1024
    return 0

def start(tag, ctx, cache, share, spec, basin=False):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [SERVER, "-m", str(MODEL), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", str(ctx), "-b", "512", "-ub", "512", "-np", "1", "-ngl", "99",
           "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-t", "6", "-tb", "6", "--poll", "50",
           "-lv", "6", "-sps", "-1", "--load-mode", "none", "--lazy-mode", "on",
           "--cache-ram", "0", "--no-warmup", "--backend-sampling",
           "--n-cpu-moe", "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", str(cache), "--moe-cache-cpu-share", str(share)]
    if spec:
        cmd += ["--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
                "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
                "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0",
                "--spec-draft-adaptive"]
    else:
        cmd += ["--spec-type", "none"]
    if basin:
        cmd += ["-kvu"]
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('INK2'): del env[k]
    env.update(BEL_CANONICAL_ARITHMETIC="0", BEL_CUDA_GRAPH_MIN_FREE_MIB="96",
               BEL_PHASE_PREFILL="1", BEL_PREFILL_STREAM="complete", BEL_PREFILL_UBATCH=os.environ.get("GSQ_PHASE_UBATCH","0"),
               BEL_PLE_DIRECT_CONV="1", BEL_MMQ_Q8_CACHE="1", BEL_CONCAT_TILED="1", BEL_QSA_NO_GATE_CONT="1")
    if spec:
        env["BEL_EXPERIMENTAL_DFLASH2_BATCH"] = "1"
    if basin:
        env.update(BEL_QSA_HOST_MIB="3072", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="64", BEL_PREFILL_MIN_TOKENS="32768")
    logp = OUT / f"gsq-{tag}.log"
    proc = subprocess.Popen(cmd, stdout=logp.open("w"), stderr=subprocess.STDOUT, env=env)
    ok = False; t0 = time.time()
    while time.time() - t0 < 300:
        if proc.poll() is not None: break
        try:
            if req(port, "health", None, 3)["status"] == "ok": ok = True; break
        except Exception: pass
        time.sleep(0.2)
    if not ok:
        txt = logp.read_text(errors="replace")
        tail = "\n".join(txt.splitlines()[-6:])
        print(f"[{tag}] INIT FAILED rc={proc.poll()}\n{tail}", flush=True)
        proc.terminate()
        try: proc.wait(timeout=10)
        except subprocess.TimeoutExpired: proc.kill()
        raise SystemExit(1)
    print(f"[{tag}] init {time.time()-t0:.1f}s freeVRAM={gpu_free()}MiB availRAM={memavail()}MiB", flush=True)
    return proc, port, logp

def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=20)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()

def build_tokens(port, target):
    txt = "".join(SECTIONS[i % len(SECTIONS)] for i in range((target // 35) + 4))
    toks = req(port, "tokenize", {"content": txt})["tokens"]
    while len(toks) < target: toks = toks + toks
    return toks[:target]

def completion(port, prompt_ids, n_predict):
    r = req(port, "completion", {"prompt": prompt_ids, "n_predict": n_predict, "temperature": 0, "seed": 42, "cache_prompt": False})
    t = r["timings"]
    return r, t

def report(tag, proc, label, t, content=""):
    rss, anon, swap = proc_mem(proc.pid)
    print(f"[{tag}] {label}: prompt={t['prompt_per_second']:.1f} tok/s gen={t['predicted_per_second']:.2f} tok/s "
          f"draft={t.get('draft_n',0)}/{t.get('draft_n_accepted',0)} free={gpu_free()}MiB rss={rss} anon={anon} swap={swap}MiB "
          f"content={content[:80]!r}", flush=True)

def smoke():
    proc, port, logp = start("smoke", 4096, 2800, 0, False)
    try:
        ids = build_tokens(port, 512)
        r, t = completion(port, ids, 32)
        report("smoke", proc, "512tok", t, r["content"])
    finally: stop(proc)
    for line in logp.read_text(errors="replace").splitlines():
        if "PLE" in line or "per-layer" in line or "split" in line.lower():
            print("LOG:", line.strip()[:200], flush=True)

def q22c(cache=3072, share=0.25):
    tag = f"q22c-c{cache}-s{share}"
    proc, port, logp = start(tag, 16640, cache, share, False)
    try:
        r, t = completion(port, build_tokens(port, 16), 4)  # warm
        for plen, ngen in [(4096, 64), (16384, 64)]:
            r, t = completion(port, build_tokens(port, plen), ngen)
            report(tag, proc, f"prompt{plen}", t, r["content"])
        for line in logp.read_text(errors="replace").splitlines():
            if "entered prefill phase" in line or "exited prefill phase" in line:
                print("LOG:", line.strip()[:160], flush=True)
    finally: stop(proc)

def decode(cache=2800, share=0):
    # ordinary (no spec), ctx4096 (Q2.3 protocol)
    proc, port, _ = start("ord", 4096, cache, share, False)
    try:
        code_ids = req(port, "tokenize", {"content": CODE})["tokens"]
        r, t = completion(port, code_ids, 128)
        report("ord", proc, "code128 ordinary", t, r["content"])
    finally: stop(proc)
    # adaptive batched DFlash2
    proc, port, _ = start("spec", 4096, cache, share, True)
    try:
        ids = build_tokens(port, 1024)
        r, t = completion(port, ids, 128)
        report("spec", proc, "prose1k adaptive128", t, r["content"])
        code_ids = req(port, "tokenize", {"content": CODE})["tokens"]
        r, t = completion(port, code_ids, 128)
        report("spec", proc, "code adaptive128", t, r["content"])
    finally: stop(proc)

def basin(cache=1024, share=0, plen=8000):
    proc, port, _ = start(f"basin512k-c{cache}", 524288, cache, share, True, basin=True)
    try:
        ids = build_tokens(port, plen)
        r, t = completion(port, ids, 32)
        report(f"basin512k-c{cache}", proc, f"prose{plen} adaptive32", t, r["content"])
    finally: stop(proc)

mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
if memavail() < 8000:
    print(f"ABORT low MemAvailable {memavail()}MiB", flush=True); raise SystemExit(2)
if mode == "smoke": smoke()
elif mode == "q22c": q22c(int(sys.argv[2]) if len(sys.argv) > 2 else 3072, sys.argv[3] if len(sys.argv) > 3 else 0.25)
elif mode == "decode": decode(int(sys.argv[2]) if len(sys.argv)>2 else 2800, sys.argv[3] if len(sys.argv)>3 else 0)
elif mode == "basin": basin(int(sys.argv[2]) if len(sys.argv)>2 else 1024, sys.argv[3] if len(sys.argv)>3 else 0, int(sys.argv[4]) if len(sys.argv)>4 else 8000)
print("DONE", mode, flush=True)
