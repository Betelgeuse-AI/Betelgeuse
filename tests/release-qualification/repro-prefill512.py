#!/usr/bin/env python3
"""BasinKV 512K prefill matrix: BEL_PREFILL_MIN_TOKENS x BEL_PREFILL_UBATCH.
Usage: repro-prefill512.py <min_tok> <phase_ub> [mmproj]"""
import json, os, socket, subprocess, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build/bin/bel-server"))
MODEL = HOME / "Models/Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DRAFT = HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
MMPROJ = HOME / "Models/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf"
OUT = Path("/tmp/betelgeuse-qual"); OUT.mkdir(parents=True, exist_ok=True)

def req(port, path, body=None, timeout=1800):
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
    rss = anon = swap = 0
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Rss:"): rss = int(line.split()[1])
            elif line.startswith("Anonymous:"): anon = int(line.split()[1])
            elif line.startswith("Swap:"): swap = int(line.split()[1])
    except OSError: pass
    return rss // 1024, anon // 1024, swap // 1024

min_tok, phase_ub = sys.argv[1], sys.argv[2]
with_mmproj = len(sys.argv) > 3 and sys.argv[3] == "mmproj"
tag = f"pre512-min{min_tok}-ub{phase_ub}" + ("-mmproj" if with_mmproj else "")
with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
cmd = [SERVER, "-m", str(MODEL), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
       "-c", "524288", "-b", "256", "-ub", "256", "-np", "1", "-ngl", "99", "-fa", "on",
       "-ctk", "q4_0", "-ctv", "q4_0", "-kvu", "-t", "6",
       "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup", "-lv", "6", "-sps", "-1",
       "--n-cpu-moe", "25",
       "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
       "--moe-cache-mib", "2560", "--moe-cache-cpu-share", "0",
       "--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
       "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
       "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0",
       "--spec-draft-adaptive"]
if with_mmproj:
    cmd += ["--mmproj", str(MMPROJ), "--no-mmproj-offload"]
env = os.environ.copy()
for k in list(env):
    if k.startswith('BEL_') or k.startswith('INK2') or k.startswith('GSQ_'): del env[k]
env.update(BEL_QSA_HOST_MIB="3072", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="64",
           BEL_CANONICAL_ARITHMETIC="0", BEL_EXPERIMENTAL_DFLASH2_BATCH="1", BEL_CUDA_GRAPH_MIN_FREE_MIB="96",
           BEL_PHASE_PREFILL="1", BEL_PREFILL_STREAM="complete",
           BEL_PREFILL_MIN_TOKENS=min_tok, BEL_PREFILL_UBATCH=phase_ub)
logp = OUT / f"{tag}.log"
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
        rss0, _, swap0 = proc_mem(proc.pid)
        if not ok:
            print(f"[{tag}] INIT FAILED rc={proc.poll()}\n" + "\n".join(logp.read_text(errors='replace').splitlines()[-4:])); raise SystemExit(1)
        print(f"[{tag}] init {time.time()-t0:.1f}s freeVRAM={gpu_free()}MiB rss={rss0}MiB pswap={swap0}MiB", flush=True)
        if with_mmproj:
            for line in logp.read_text(errors="replace").splitlines():
                if "mmproj" in line.lower() or "projector" in line.lower() or "mtmd" in line.lower():
                    print("LOG:", line.strip()[:180], flush=True)
        files = ["docs/betelgeuse-512k.md", "docs/final-qualification-matrix.md",
                 "research/qwen4/q3.23-gsq-correctness-single-row.md",
                 "research/qwen4/q3.21-gsq-optimisation.md", "docs/release-integration-manifest.md"]
        txt = ""
        root = Path(__file__).resolve().parents[2]
        for f in files:
            p = root / f
            if p.exists(): txt += p.read_text(errors="replace") + "\n\n"
        all_ids = req(port, "tokenize", {"content": txt * 2})["tokens"]
        def run(label, ids, n=16):
            sw0 = vmswap(); t00 = time.time()
            r = req(port, "completion", {"prompt": ids, "n_predict": n, "temperature": 0, "seed": 42, "cache_prompt": False})
            t = r["timings"]; rss, anon, swap = proc_mem(proc.pid); sw1 = vmswap()
            print(f"[{tag}] {label}: prompt_n={t['prompt_n']} prefill={t['prompt_per_second']:.0f} tok/s decode={t['predicted_per_second']:.2f} "
                  f"free={gpu_free()}MiB rss={rss} anon={anon} pswap={swap}MiB swapio_out={(sw1['pswpout']-sw0['pswpout'])*4//1024}MiB wall={time.time()-t00:.1f}s", flush=True)
            return r
        run("warm512", all_ids[:512], 4)
        run("8k-cold", all_ids[:8000], 32)
        run("8k-warm", all_ids[:8000], int(os.environ.get("GEN_N","32")))
        run("16k", all_ids[:16000], 32)
        if with_mmproj:
            import base64, struct, zlib
            def chunk(t, d):
                c = struct.pack(">I", len(d)) + t + d
                return c + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
            raw = b"".join(b"\xff\x00\x00" for _ in range(64))
            png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0)) + \
                  chunk(b"IDAT", zlib.compress(b"".join(b"\x00" + raw[i*24:(i+1)*24] for i in range(8)))) + chunk(b"IEND", b"")
            b64 = base64.b64encode(png).decode()
            try:
                r = req(port, "v1/chat/completions", {"messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": "What color is this image?"}]}],
                    "max_tokens": 64, "temperature": 0})
                print(f"[{tag}] image-chat: {r['choices'][0]['message'].get('content','')[:100]!r}", flush=True)
            except Exception as e:
                print(f"[{tag}] image-chat FAILED {type(e).__name__}: {e}", flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
for line in logp.read_text(errors="replace").splitlines():
    if "prefill phase" in line:
        print("LOG:", line.strip()[:200], flush=True)
print("DONE", tag, flush=True)
