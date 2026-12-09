#!/usr/bin/env python3
"""Matched perf reproductions: legacy 16K prefill (Q2.2C config),
ngram-mod coding decode vs ordinary/DFlash2-batched on same prompt."""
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

def run(tag, cmd_extra, env_extra, prompt, n_predict, cache_env=True):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [SERVER, "-m", str(TARGET), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-np", "1", "-ngl", "99", "-fa", "on", "-t", "6",
           "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup"] + cmd_extra
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('INK2'): del env[k]
    if cache_env:
        env.update(BEL_QSA_HOST_MIB="1536", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="16")
    env.update(env_extra)
    logp = Path(f"/tmp/opencode/resident/perf-{tag}.log")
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
            assert ok, f"{tag} rc={proc.poll()} see {logp}"
            # tokenize text prompt to ids for exact counts when prompt is str
            ids = prompt
            if isinstance(prompt, str):
                ids = req(port, "tokenize", {"content": prompt})["tokens"]
            # warmup (short) per Q2.2C warm protocol
            req(port, "completion", {"prompt": ids[:256], "n_predict": 8, "temperature": 0, "cache_prompt": False})
            r = req(port, "completion", {"prompt": ids, "n_predict": n_predict, "temperature": 0,
                                          "top_k": 1, "seed": 42, "cache_prompt": False})
            t = r["timings"]
            print(f"[{tag}] prompt_n={t['prompt_n']} prompt_tps={t['prompt_per_second']:.1f} "
                  f"gen_tps={t['predicted_per_second']:.2f} draft={t.get('draft_n',0)}/{t.get('draft_n_accepted',0)} "
                  f"text={r['content'][:40]!r}", flush=True)
            return r
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()

code = ("def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr)//2]\n"
        "    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\n"
        "# Example usage:\nprint(quicksort([3,6,8,10,1,2,1]))\n" * 2)
long_text = ("The history of the northern wall begins with a survey party. " * 8)

# legacy Q2.2C: host store disabled (no BEL_QSA_*), cache 3072, share 0.25, ctx 16384
legacy_cmd = ["-c", "16384", "-b", "512", "-ub", "512", "-ctk", "q4_0", "-ctv", "q4_0",
              "--n-cpu-moe", "25",
              "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
              "--moe-cache-mib", "3072", "--moe-cache-cpu-share", "0.25"]
# need ids at 16384 tokens: build via repetition on the fly inside run() is text-only; use long_text x N
r_leg = run("legacy16k", legacy_cmd, {}, long_text * 165, 16, cache_env=False)

spec_base = ["-c", "16384", "-b", "512", "-ub", "512", "-ctk", "q4_0", "-ctv", "q4_0", "-kvu",
             "--n-cpu-moe", "25",
             "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
             "--moe-cache-mib", "2800", "--moe-cache-cpu-share", "0"]
r_ord = run("ordinary-code", spec_base, {"BEL_CANONICAL_ARITHMETIC": "0"}, code, 64)
r_ng = run("ngrammod-code", spec_base + ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-max", "8"],
           {"BEL_CANONICAL_ARITHMETIC": "0"}, code, 64)
r_df = run("dflash-batched-code", spec_base + ["--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
           "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
           "--spec-draft-n-max", "8", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0"],
           {"BEL_CANONICAL_ARITHMETIC": "0", "BEL_EXPERIMENTAL_DFLASH2_BATCH": "1"}, code, 64)
combo = ["--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
         "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
         "--spec-draft-n-max", "8", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0",
         "--spec-type", "ngram-mod", "--spec-ngram-mod-n-max", "8"]
r_combo = run("combo-code", spec_base + combo, {"BEL_CANONICAL_ARITHMETIC": "0"}, code, 64)
r_combo_b = run("combo-batched-code", spec_base + combo, {"BEL_CANONICAL_ARITHMETIC": "0", "BEL_EXPERIMENTAL_DFLASH2_BATCH": "1"}, code, 64)
print("combo==ordinary:", r_combo["content"] == r_ord["content"], " combo-batched==ordinary:", r_combo_b["content"] == r_ord["content"])
print("ngram==ordinary:", r_ng["content"] == r_ord["content"], " batched==ordinary:", r_df["content"] == r_ord["content"])
