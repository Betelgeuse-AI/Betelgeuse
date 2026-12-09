#!/usr/bin/env python3
"""Manual populated-context qualification driver (user-run, do not automate lightly).

Profiles:
  A  ordinary, speculative disabled, classic layer-streamed NVFP4 (validated default)
  B  adaptive MXFP4 DFlash2 (serial verification, qualified default spec path)
  C  experimental fast batched DFlash2 (BEL_EXPERIMENTAL_DFLASH2_BATCH=1, opt-in)

The prompt is coherent prose repeated with numbered section markers so
retrieval probes can be checked at 10/50/90% depth. Context capacity is
524288; populated length is reported separately from capacity.

Usage:
  python3 manual_512k.py --profile A --tokens 131072
  python3 manual_512k.py --profile B --tokens 524288 --gen 64
  python3 manual_512k.py --profile A --tokens 2048 --gen 8   # smoke

Safety: the driver refuses to start a second GPU server if one is running,
prints memory before/after, and terminates the server on Ctrl-C.
Set QWEN4_SHARD / QWEN4_PLE / DFLASH2_MODEL to override model paths.
"""
import argparse, json, os, socket, subprocess, sys, time
from pathlib import Path
from urllib.request import Request, urlopen

HOME = Path.home()
REPO = Path(__file__).resolve().parents[2]
SERVER = os.environ.get("BEL_SERVER", str(REPO / "build-final/bin/bel-server"))
TARGET = os.environ.get("QWEN4_SHARD", str(HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"))
PLE = os.environ.get("QWEN4_PLE", str(HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"))
DRAFT = os.environ.get("DFLASH2_MODEL", str(HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"))
OUT = Path(os.environ.get("QUAL_OUT", "/tmp/betelgeuse-qual"))
OUT.mkdir(parents=True, exist_ok=True)

PARAGRAPHS = [
    "The survey party reached the northern wall at dawn and recorded the "
    "damage to the third watchtower, noting the cracked merlons and the "
    "fallen stones below the parapet where the winter storms had cut "
    "through the mortar. ",
    "Beneath the wall, the river had shifted its course during the flood, "
    "leaving gravel banks that the engineers marked on their charts with "
    "fresh ink, since the old maps no longer matched the crossings that "
    "the ferry now had to use each morning. ",
    "In the archive room, the clerks copied the tax rolls into new ledgers "
    "while the lamps burned low, and each page was checked twice against "
    "the originals before the seals were pressed into the wax at the "
    "bottom corner of every sheet. ",
]

def req(port, path, body=None, timeout=7200):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

def gpu_mem():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True).strip()
        return out
    except Exception:
        return "nvidia-smi unavailable"

def proc_mem(pid):
    rss = anon = swap = 0
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Rss:"): rss = int(line.split()[1])
            elif line.startswith("Anonymous:"): anon = int(line.split()[1])
            elif line.startswith("Swap:"): swap = int(line.split()[1])
    except OSError:
        pass
    return rss / 1024, anon / 1024, swap / 1024

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["A", "B", "C"], required=True)
    ap.add_argument("--tokens", type=int, required=True, help="populated prompt tokens (capacity is 524288)")
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=524288)
    ap.add_argument("--resident", action="store_true", help="LONG-B inverted residency (ncmoe30+ub8192); see docs")
    args = ap.parse_args()
    assert args.tokens + args.gen < args.ctx, "prompt+gen must leave headroom under capacity"
    running = subprocess.run(["pgrep", "-f", "bel-server"], capture_output=True, text=True).stdout.strip()
    if running:
        print(f"REFUSING: bel-server already running (pid {running}). Stop it first.")
        return 2
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    resident = args.resident
    cmd = [SERVER, "-m", TARGET, "--ple", PLE, "--host", "127.0.0.1", "--port", str(port),
           "-c", str(args.ctx), "-b", "256", "-ub", "256", "-np", "1", "-ngl", "99",
           "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-kvu", "-t", "6",
           "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup", "--fit", "off",
           "--n-cpu-moe", "30" if resident else "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", "2048", "--moe-cache-cpu-share", "0"]
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('INK2'): del env[k]
    env.update(BEL_QSA_HOST_MIB="3072", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="16",
               BEL_PREFILL_MIN_TOKENS="32768", BEL_PREFILL_UBATCH="8192" if resident else "2048")
    if resident: env["BEL_QSA_GPU_RESIDENT"] = "1"
    if args.profile in ("B", "C"):
        cmd += ["--spec-type", "draft-dflash2", "-md", DRAFT, "-ngld", "99",
                "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
                "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0",
                "--spec-draft-adaptive"]
        env.update(BEL_CANONICAL_ARITHMETIC="0")
        if args.profile == "C":
            env["BEL_EXPERIMENTAL_DFLASH2_BATCH"] = "1"
    logp = OUT / f"manual-{args.profile}-{'res' if resident else 'classic'}-{args.tokens}.log"
    print(f"profile={args.profile} resident={resident} ctx_capacity={args.ctx} populated={args.tokens} gpu_before={gpu_mem()}")
    print(f"log: {logp}\nserver: {' '.join(cmd)}\nCtrl-C terminates the server cleanly.")
    with logp.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            ok = False
            for _ in range(3000):
                if proc.poll() is not None: break
                try:
                    if req(port, "health", None, 5)["status"] == "ok": ok = True; break
                except OSError: pass
                time.sleep(0.2)
            if not ok:
                print(f"server exited rc={proc.poll()}, see {logp}")
                return 1
            print(f"loaded rss/anon/swap MiB={proc_mem(proc.pid)} gpu={gpu_mem()}")
            text = ""
            i = 0
            while len(text) < args.tokens * 6:
                text += f"Section {i}. " + PARAGRAPHS[i % len(PARAGRAPHS)]
                i += 1
            ids = req(port, "tokenize", {"content": text})["tokens"][:args.tokens]
            print(f"populated prompt tokens (actual): {len(ids)}")
            t0 = time.monotonic()
            r = req(port, "completion", {"prompt": ids, "n_predict": args.gen, "temperature": 0,
                                          "top_k": 1, "seed": 42, "stream": False, "cache_prompt": False})
            wall = time.monotonic() - t0
            t = r["timings"]
            res = {"profile": args.profile, "resident": resident, "ctx_capacity": args.ctx,
                   "populated_tokens": len(ids), "prompt_n": t["prompt_n"],
                   "prompt_tps": t["prompt_per_second"], "gen_tps": t["predicted_per_second"],
                   "draft_n": t.get("draft_n", 0), "draft_acc": t.get("draft_n_accepted", 0),
                   "wall_s": wall, "content_head": r["content"][:120],
                   "rss_anon_swap_mib": proc_mem(proc.pid), "gpu": gpu_mem()}
            print(json.dumps(res, indent=1))
            (OUT / f"manual-{args.profile}-{args.tokens}.json").write_text(json.dumps(res, indent=1))
            # needle probes at 10/50/90% depth: ask server to recall section markers via fresh short prompts is
            # left to the operator (see docs); driver records continuation only.
            return 0
        except KeyboardInterrupt:
            print("\ninterrupted by operator; terminating server")
            return 130
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=20)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()

if __name__ == "__main__":
    sys.exit(main())
