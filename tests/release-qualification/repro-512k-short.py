#!/usr/bin/env python3
"""Identical short coding-agent-style requests at 16K vs 512K allocated
capacity (same 1024 MiB expert cache). Measures first-request prefill,
round latency trend, state-error spam, batched-verifier engagement."""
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

def run(ctx, batched):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [SERVER, "-m", str(TARGET), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", str(ctx), "-b", "512", "-ub", "512", "-np", "1", "-ngl", "99",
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
    env.update(BEL_QSA_HOST_MIB="3072" if ctx > 32768 else "1024", BEL_QSA_KV_FORMAT="nvfp4",
               BEL_QSA_HOT_MIB="16", BEL_CANONICAL_ARITHMETIC="0", BEL_CUDA_GRAPH_MIN_FREE_MIB="96")
    if batched:
        env["BEL_EXPERIMENTAL_DFLASH2_BATCH"] = "1"
    tag = f"ctx{ctx}-{'batched' if batched else 'serial'}"
    logp = OUT / f"short512-{tag}.log"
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
            assert ok, tag
            base = req(port, "tokenize", {"content": "The history of the northern wall begins with a survey party. " * 8})["tokens"]
            ids = []
            while len(ids) < 3000: ids += base
            ids = ids[:3000]
            # first request (cold): prefill speed here is the investigated number
            r1 = req(port, "completion", {"prompt": ids, "n_predict": 32, "temperature": 0, "cache_prompt": True})
            t1 = r1["timings"]
            # follow-up turns (exact extension, retained prefix)
            r2 = req(port, "completion", {"prompt": ids, "n_predict": 32, "temperature": 0, "cache_prompt": True})
            t2 = r2["timings"]
            tel = req(port, "betelgeuse/telemetry")
            rr = tel.get("recent_requests") or []
            print(f"[{tag}] first: prompt_tps={t1['prompt_per_second']:.0f} gen_tps={t1['predicted_per_second']:.2f} "
                  f"draft={t1.get('draft_n',0)}/{t1.get('draft_n_accepted',0)} | turn2 gen_tps={t2['predicted_per_second']:.2f} "
                  f"newly={t2['prompt_n']} | telemetry_recent={len(rr)}", flush=True)
            txt = logp.read_text(errors="replace")
            print(f"  state-err lines: {txt.count('state_seq_get')} | batched-log: {'fast batched' in txt} serial-log: {'sequential greedy' in txt}", flush=True)
            return r1["content"], r2["content"]
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()

c16s = run(16384, False)
c512s = run(524288, False)
c16b = run(16384, True)
c512b = run(524288, True)
print("traj16s==512s:", c16s[1] == c512s[1], "| traj16b==512b:", c16b[1] == c512b[1], "| traj serial==batched (16k):", c16s[1] == c16b[1])
