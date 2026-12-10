#!/usr/bin/env python3
"""Attribute the ~4.6s prefill stall near prompt end at 512K capacity:
A/B recurrent snapshots on/off, OpenCode-style first prompt (system+tools)."""
import json, os, re, socket, subprocess, time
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

def run(tag, snap_env):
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
    env.update(BEL_QSA_HOST_MIB="3072", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="64",
               BEL_CANONICAL_ARITHMETIC="0", BEL_EXPERIMENTAL_DFLASH2_BATCH="1",
               BEL_CUDA_GRAPH_MIN_FREE_MIB="96")
    env.update(snap_env)
    logp = OUT / f"stall-{tag}.log"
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
            tools = [{"type": "function", "function": {"name": n, "description": ("Tool " + n + " for testing purposes with some schema detail. ") * 8,
                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path"]}}}
                     for n in ("read_file", "edit_file", "write_file", "bash", "grep")]
            msgs = [{"role": "system", "content": "You are a coding assistant. " * 60},
                    {"role": "user", "content": "Review the design note and summarize the survey findings in one paragraph."}]
            t0 = time.monotonic()
            r = req(port, "v1/chat/completions", {"messages": msgs, "tools": tools, "tool_choice": "auto",
                                                  "max_tokens": 32, "temperature": 0,
                                                  "chat_template_kwargs": {"enable_thinking": False}})
            wall = time.monotonic() - t0
            u = r.get("usage", {})
            txt = logp.read_text(errors="replace")
            gaps = []
            last = None
            for m in re.finditer(r"^(\d+)\.(\d+)\.(\d+) .*prompt processing, n_tokens =\s*(\d+)", txt, re.M):
                t = int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 1000.0
                n = int(m.group(4))
                if last and t - last[0] > 0.8:
                    gaps.append((last[1], n, round(t - last[0], 2)))
                last = (t, n)
            snaps = [l for l in txt.splitlines() if "recurrent snapshot at" in l]
            print(f"[{tag}] wall={wall:.1f}s prompt_tokens={u.get('prompt_tokens')} gaps={gaps[:5]} snaps={len(snaps)}", flush=True)
            for sline in snaps[:4]:
                print("   ", sline[:160], flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()

run("snap-on", {})
run("snap-off", {"BEL_RECR_SNAP_EVERY": "0"})
