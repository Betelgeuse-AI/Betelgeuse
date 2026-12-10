#!/usr/bin/env python3
"""Decode profiling at 8K prompt: ordinary / serial w7 / adaptive / batched."""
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

def run(tag, extra, env_extra):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [SERVER, "-m", str(TARGET), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", "16384", "-b", "512", "-ub", "512", "-np", "1", "-ngl", "99",
           "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-kvu", "-t", "6",
           "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup",
           "--n-cpu-moe", "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", "2048", "--moe-cache-cpu-share", "0"] + extra
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('INK2'): del env[k]
    env.update(BEL_QSA_HOST_MIB="1024", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB=os.environ.get("HOTMIB","16"),
               BEL_CANONICAL_ARITHMETIC="0")
    env.update(env_extra)
    logp = OUT / f"decodeprof-{tag}.log"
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
            while len(ids) < 8000: ids += base
            ids = ids[:8000]
            r = req(port, "completion", {"prompt": ids, "n_predict": 96, "temperature": 0, "top_k": 1,
                                          "seed": 42, "cache_prompt": False})
            t = r["timings"]
            print(f"[{tag}] prompt_tps={t['prompt_per_second']:.0f} gen_tps={t['predicted_per_second']:.2f} "
                  f"draft={t.get('draft_n',0)}/{t.get('draft_n_accepted',0)} text={r['content'][:40]!r}", flush=True)
            return r["content"]
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()

spec_base = ["--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
             "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
             "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0"]
out = {}
out["ordinary"] = run("ordinary", [], {})
out["serial-w7"] = run("serial-w7", spec_base, {})
out["adaptive"] = run("adaptive", spec_base + ["--spec-draft-adaptive"], {"BEL_ADAPTIVE_TRACE": "2"})
out["batched-w7"] = run("batched-w7", spec_base, {"BEL_EXPERIMENTAL_DFLASH2_BATCH": "1"})
for k, v in out.items():
    print(k, "MATCH" if v == out["ordinary"] else "DIFFERS")
