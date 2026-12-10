#!/usr/bin/env python3
"""CUPTI-profile one GSQ 16K prefill (legacy phase-aware path) via libq21_light."""
import json, os, socket, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = str(Path(__file__).resolve().parents[2] / "build/bin/bel-server")
MODEL = HOME / "Models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
OUT = Path("/tmp/betelgeuse-qual"); OUT.mkdir(parents=True, exist_ok=True)
SECTIONS = [
    "Architecture overview: Qwen4-35B-A3B combines 30 Gated DeltaNet linear-recurrent layers with 10 QSA sparse attention layers and 256 routed experts per layer (top-8 activation) alongside shared dense experts and layer-20 per-layer n-gram embeddings.\n\n",
    "PCIe DMA concurrency requires dedicated non-blocking streams paired with hardware event synchronization so host-to-device transfers execute asynchronously on copy engines while compute streams saturate Tensor Core pipelines across multi-thousand-token prompts.\n\n",
    "Memory residency across a 12 GiB SM86 GPU balances model buffers (~8.0 GiB), hybrid KV and recurrent state pools, bounded double-buffered expert staging (~832 MiB), and physical microbatch scratch while restoring full 3 GiB decode caches before autoregressive generation.\n\n",
    "Multi-turn assistant workflows reuse prefix state in KV, recurrent DeltaNet states, and compressed QSA index keys cleanly across short follow-up turns (which stay in the hot decode cache) and long code/document injections (which trigger phase-borrowed prefill).\n\n",
    "def stream_layer_weights(layer_idx, staging_slots, copy_stream, compute_stream, ev_copy, ev_comp):\n    slot = layer_idx % len(staging_slots)\n    wait_event(copy_stream, ev_comp[slot])\n    memcpy_async_h2d(staging_slots[slot], host_weights[layer_idx], copy_stream)\n    record_event(ev_copy[slot], copy_stream)\n    wait_event(compute_stream, ev_copy[slot])\n\n",
]

def req(port, path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

tag = sys.argv[1] if len(sys.argv) > 1 else "gsq"
cache = sys.argv[2] if len(sys.argv) > 2 else "4096"
share = sys.argv[3] if len(sys.argv) > 3 else "0"
plen = int(sys.argv[4]) if len(sys.argv) > 4 else 16384
ngen = int(sys.argv[5]) if len(sys.argv) > 5 else 1
spec = len(sys.argv) > 6 and sys.argv[6] == "spec"
with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
trig = OUT / f"{tag}.trigger"; tsv = OUT / f"{tag}.tsv"; logp = OUT / f"{tag}-cupti.log"
for f in (trig, tsv):
    try: f.unlink()
    except FileNotFoundError: pass
cmd = [SERVER, "-m", str(MODEL), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
       "-c", "16640", "-b", "512", "-ub", "512", "-np", "1", "-ngl", "99", "-fa", "on",
       "-ctk", "q4_0", "-ctv", "q4_0", "-t", "6", "-tb", "6", "--poll", "50", "-lv", "6", "-sps", "-1",
       "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup",
       "--backend-sampling", "--n-cpu-moe", "25",
       "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
       "--moe-cache-mib", cache, "--moe-cache-cpu-share", share]
DRAFT = HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
if spec:
    cmd += ["--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99", "-ctkd", "bf16", "-ctvd", "bf16",
            "--spec-draft-n-ubatch", "64", "--spec-draft-n-max", "7", "--spec-draft-n-min", "1",
            "--spec-draft-p-min", "0", "--spec-draft-adaptive"]
else:
    cmd += ["--spec-type", "none"]
env = os.environ.copy()
for k in list(env):
    if k.startswith('BEL_'): del env[k]
env.update(BEL_CANONICAL_ARITHMETIC="0", BEL_EXPERIMENTAL_DFLASH2_BATCH=("1" if spec else "0"), BEL_CUDA_GRAPH_MIN_FREE_MIB="96",
           BEL_PHASE_PREFILL="1", BEL_PREFILL_STREAM="complete", BEL_PREFILL_UBATCH=os.environ.get("GSQ_PHASE_UBATCH","0"),
           BEL_PLE_DIRECT_CONV="1", BEL_MMQ_Q8_CACHE="1", BEL_CONCAT_TILED="1", BEL_QSA_NO_GATE_CONT="1",
           LD_PRELOAD="/home/zyxciss/fluxaeros-data/qwen4_q2_1_final/libq21_light.so",
           Q21_TRACE_TRIGGER=str(trig), Q21_TRACE_OUTPUT=str(tsv))
with logp.open("w") as lf:
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    try:
        ok = False; t0 = time.time()
        while time.time() - t0 < 300:
            if proc.poll() is not None: break
            try:
                if req(port, "health", None, 3)["status"] == "ok": ok = True; break
            except Exception: pass
            time.sleep(0.2)
        assert ok, "init failed"
        def build(target):
            txt = "".join(SECTIONS[i % len(SECTIONS)] for i in range((target // 35) + 4))
            toks = req(port, "tokenize", {"content": txt})["tokens"]
            while len(toks) < target: toks = toks + toks
            return toks[:target]
        ids = build(plen)
        req(port, "completion", {"prompt": ids[:64], "n_predict": 8, "temperature": 0, "seed": 42, "cache_prompt": False})
        trig.touch()
        r = req(port, "completion", {"prompt": ids, "n_predict": ngen, "temperature": 0, "seed": 42, "cache_prompt": False})
        t = r["timings"]
        print(f"CUPTI run done prompt_ms={t['prompt_ms']:.1f} pp={t['prompt_per_second']:.1f} gen={t['predicted_per_second']:.2f} draft={t.get('draft_n',0)}/{t.get('draft_n_accepted',0)}", flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()

agg = defaultdict(lambda: [0, 0])
steps = 0
for line in tsv.open(errors="replace"):
    p = line.rstrip("\n").split("\t")
    if p[0] == "STEP": steps += 1
    elif p[0] == "GPU" and len(p) >= 4:
        dur = int(p[2]) - int(p[1])
        agg[p[3]][0] += 1; agg[p[3]][1] += dur
total = sum(v[1] for v in agg.values())
print(f"steps={steps} kernels={sum(v[0] for v in agg.values())} distinct={len(agg)} total_gpu_ms={total/1e6:.1f}")
for name, (cnt, dur) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:30]:
    print(f"{dur/1e6:9.2f} ms {cnt:7d}  {name[:110]}")
cats = defaultdict(int)
for name, (cnt, dur) in agg.items():
    n = name.lower()
    if "quantize_mmq" in n: cats["quantize_activation"] += dur
    elif "mul_mat_q" in n or "mmq" in n: cats["mmq"] += dur
    elif "mul_mat_vec" in n or "mmvq" in n or "vec_dot" in n: cats["mmvq"] += dur
    elif "cpy" in n or "memcpy" in n: cats["copy_small"] += dur
    elif "ssm" in n: cats["ssm"] += dur
    elif "ple" in n: cats["ple"] += dur
    else: cats["other"] += dur
for k, v in sorted(cats.items(), key=lambda kv: -kv[1]):
    print(f"CAT {k}: {v/1e6:.2f} ms ({100*v/max(total,1):.1f}%)")
