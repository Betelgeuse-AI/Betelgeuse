#!/usr/bin/env python3
"""Greedy trajectory comparison: ordinary vs DFlash2 serial vs fast batched,
widths 1/4/8. Identical prompts; compare generated token text."""
import json, os, socket, subprocess, time
from pathlib import Path
from urllib.request import Request, urlopen
HOME = Path.home()
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build-final/bin/bel-server"))
TARGET = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DRAFT = HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"

def req(port, path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

def run(tag, spec_args, extra_env, prompt_ids):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [SERVER, "-m", str(TARGET), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", "16384", "-b", "512", "-ub", "512", "-np", "1", "-ngl", "99",
           "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-t", "6",
           "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup",
           "--n-cpu-moe", "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", "2800", "--moe-cache-cpu-share", "0"] + spec_args
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('INK2'): del env[k]
    env.update(BEL_QSA_HOST_MIB="512", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="16",
               BEL_CANONICAL_ARITHMETIC="0")
    env.update(extra_env)
    logp = Path(f"/tmp/opencode/resident/verify-{tag}.log")
    with logp.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            ok = False
            for _ in range(2000):
                if proc.poll() is not None: break
                try:
                    if req(port, "health", None, 5)["status"] == "ok": ok = True; break
                except OSError: pass
                time.sleep(0.2)
            assert ok, f"{tag} rc={proc.poll()}"
            r = req(port, "completion", {"prompt": prompt_ids, "n_predict": 32, "temperature": 0,
                                          "top_k": 1, "seed": 42, "stream": False, "cache_prompt": False})
            t = r["timings"]
            print(f"[{tag}] gen_tps={t['predicted_per_second']:.1f} draft_n={t.get('draft_n',0)} acc={t.get('draft_n_accepted',0)} "
                  f"text={r['content'][:60]!r}", flush=True)
            return r["content"]
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()

# prompt ids via a short-lived ordinary server would cost a load; use tokenize on first run and reuse
base_text = "The history of the northern wall begins with a survey party. " * 8
# get prompt ids from the ordinary run by tokenizing there: do ordinary first with text prompt
ordinary = run("ordinary", [], {}, base_text)
# tokenize via ordinary? need ids: use the text prompt directly for all (server tokenizes identically)
def specargs(w):
    return ["--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
            "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
            "--spec-draft-n-max", str(w), "--spec-draft-n-min", "1", "--spec-draft-p-min", "0"]

results = {"ordinary": ordinary}
for w in (1, 4, 8):
    results[f"serial-w{w}"] = run(f"serial-w{w}", specargs(w), {}, base_text)
for w in (1, 4, 8):
    results[f"batched-w{w}"] = run(f"batched-w{w}", specargs(w), {"BEL_EXPERIMENTAL_DFLASH2_BATCH": "1"}, base_text)
for k, v in results.items():
    print(k, "MATCH" if v == ordinary else "DIFFERS", repr(v[:70]))
Path("/tmp/opencode/resident/verify.json").write_text(json.dumps(results, indent=1))
