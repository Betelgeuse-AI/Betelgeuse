#!/usr/bin/env python3
"""Reproduce ngram-mod speculative rollback crash (sequential, temp>0)."""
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

CODE = ("def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr)//2]\n"
        "    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n\n"
        "# Example usage:\nprint(quicksort([3,6,8,10,1,2,1]))\n")

def run(tag, extra, env_extra, turns=3):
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
    env.update(BEL_QSA_HOST_MIB="1024", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="16", BEL_CANONICAL_ARITHMETIC="0")
    env.update(env_extra)
    logp = OUT / f"ngramcrash-{tag}.log"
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
            if not ok:
                print(f"[{tag}] START FAILED rc={proc.poll()}", flush=True)
                print(logp.read_text(errors="replace").splitlines()[-3:])
                return None
            out = []
            for t in range(turns):
                r = req(port, "completion", {"prompt": CODE * 2, "n_predict": 128, "temperature": 0.9,
                                              "seed": t, "cache_prompt": t > 0})
                tt = r["timings"]
                print(f"[{tag}] turn{t}: gen_tps={tt['predicted_per_second']:.2f} draft={tt.get('draft_n',0)}/{tt.get('draft_n_accepted',0)} "
                      f"content={r['content'][:40]!r}", flush=True)
                out.append(r["content"])
            txt = logp.read_text(errors="replace")
            print(f"[{tag}] state_seq_err_lines={txt.count('state_seq_get')} seq_rm_fail={txt.count('failed to remove')}", flush=True)
            return out
        except Exception as e:
            print(f"[{tag}] CRASHED: {type(e).__name__}: {e}", flush=True)
            txt = logp.read_text(errors="replace")
            for line in txt.splitlines():
                if "state_seq" in line or "failed to remove" in line or "GGML_ASSERT" in line:
                    print("  ", line[:200], flush=True)
            return None
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()

if __name__ == "__main__":
    run("ngram-mod-nmax16", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-max", "16"], {})
    run("ngram-mod-default", ["--spec-type", "ngram-mod"], {})
    run("ngram-simple", ["--spec-type", "ngram-simple"], {})
    run("combo", ["--spec-type", "ngram-mod", "--spec-ngram-mod-n-max", "16",
                  "--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
                  "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
                  "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0"], {})
