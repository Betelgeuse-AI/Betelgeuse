#!/usr/bin/env python3
"""Phase 2 & 3 end-to-end validation and ordinary decode baseline for Muse-Glimmer-1.5-30B-FQ4-G256."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 240.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"bel-server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("health timeout")


def post_comp(port: int, prompt: str, n_predict: int = 32, cache_prompt: bool = False, n_probs: int = 5) -> dict:
    payload = {
        "prompt": prompt,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "n_predict": n_predict,
        "cache_prompt": cache_prompt,
        "ignore_eos": True,
        "n_probs": n_probs,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600.0) as r:
        return json.loads(r.read().decode("utf-8"))


def max_common_lp_diff(r1: dict, r2: dict) -> tuple[float, int, int]:
    p1 = r1.get("completion_probabilities", [])
    p2 = r2.get("completion_probabilities", [])
    n = min(len(p1), len(p2))
    best = 0.0
    pos_b = -1
    tid_b = -1
    for i in range(n):
        d1 = {x["id"]: x["logprob"] for x in p1[i].get("top_logprobs", [])}
        d2 = {x["id"]: x["logprob"] for x in p2[i].get("top_logprobs", [])}
        for tid in set(d1) & set(d2):
            diff = abs(d1[tid] - d2[tid])
            if diff > best:
                best = diff
                pos_b = i
                tid_b = tid
    return best, pos_b, tid_b


def sample_proc_mem(pid: int) -> dict:
    res = {}
    try:
        st = Path(f"/proc/{pid}/status").read_text()
        for k in ("VmRSS", "RssAnon", "RssFile", "VmSwap"):
            m = re.search(rf"^{k}:\s+(\d+)\s+kB", st, re.M)
            if m:
                res[k] = round(int(m.group(1)) / 1024.0, 2)
    except Exception:
        pass
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"], text=True).strip()
        u, fr = [int(x.strip()) for x in out.split(",")]
        res["vram_used_mib"] = u
        res["vram_free_mib"] = fr
    except Exception:
        pass
    return res


def run_server(bin_path: str, model: str, ngl: int, ctx: int, ubatch: int, port: int, log_path: Path, disable_graphs: bool = False):
    env = os.environ.copy()
    if disable_graphs:
        env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    cmd = [
        bin_path, "-m", model,
        "--host", "127.0.0.1", "--port", str(port),
        "--no-webui", "--no-warmup", "-t", "6", "-np", "1",
        "-c", str(ctx), "-b", str(max(ubatch, 512)), "-ub", str(ubatch),
        "-ngl", str(ngl), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
        "-ot", r"^token_embd\.weight=CPU",
        "-lv", "4",
    ]
    lf = open(log_path, "w", encoding="utf-8")
    lf.write("CMD: " + " ".join(cmd) + "\n\n")
    lf.flush()
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    return proc, lf, cmd


def parse_log_mem(log_path: Path) -> list[str]:
    lines = []
    for ln in log_path.read_text(errors="replace").splitlines():
        if any(k in ln for k in ("model buffer size", "KV buffer size", "compute buffer size", "memory breakdown", "CUDA0 (RTX", "offloaded", "failed to allocate")):
            lines.append(ln)
    return lines


def stop_proc(proc: subprocess.Popen, lf) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    lf.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build-glimmer/bin/bel-server")
    ap.add_argument("--model", default=str(Path.home() / "Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf"))
    ap.add_argument("--ngl", type=int, default=44)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--log-dir", type=Path, default=Path.home() / "archive/fluxaeros-preserved-20261225/glimmer-g01/logs")
    ap.add_argument("--out", type=Path, default=Path("research/glimmer/ordinary_baseline.json"))
    ap.add_argument("--n-predict", type=int, default=32)
    args = ap.parse_args()

    args.log_dir.mkdir(parents=True, exist_ok=True)
    p1 = "The capital of France is"
    p_turn1 = "Question: What is the capital of Japan? Answer in one word:"
    p_turn2 = "Question: What is the capital of Japan? Answer in one word: Tokyo. Question: What is the capital of Italy? Answer in one word:"

    results = {"ngl": args.ngl, "ctx": args.ctx, "model": args.model, "cases": {}, "comparisons": {}}

    # Main server run (ub=512, graphs enabled)
    log_main = args.log_dir / f"main_ngl{args.ngl}.log"
    proc, lf, cmd = run_server(args.bin, args.model, args.ngl, args.ctx, 512, 18300, log_main, False)
    try:
        t0 = time.monotonic()
        wait_health(18300, proc)
        load_s = round(time.monotonic() - t0, 2)
        mem_idle = sample_proc_mem(proc.pid)
        print(f"[main] ready in {load_s}s mem={mem_idle}", flush=True)

        r_a = post_comp(18300, p1, n_predict=args.n_predict, cache_prompt=False)
        r_b = post_comp(18300, p1, n_predict=args.n_predict, cache_prompt=False)
        r_t1 = post_comp(18300, p_turn1, n_predict=12, cache_prompt=True)
        r_t2_reuse = post_comp(18300, p_turn2, n_predict=12, cache_prompt=True)
        r_t2_fresh = post_comp(18300, p_turn2, n_predict=12, cache_prompt=False)
        mem_post = sample_proc_mem(proc.pid)

        # Longer decode benchmark (~64 tokens on coding prompt)
        p_code = "Write a concise Python function implementing binary search on a sorted list of integers, including docstring and type annotations.\n\n```python\n"
        r_bench = post_comp(18300, p_code, n_predict=64, cache_prompt=False, n_probs=0)

        for name, r in (("short_a", r_a), ("short_b_repeat", r_b), ("turn1", r_t1), ("turn2_reuse", r_t2_reuse), ("turn2_fresh", r_t2_fresh), ("code_bench_64", r_bench)):
            results["cases"][name] = {"content": r.get("content", ""), "timings": r.get("timings", {})}
            print(f"  {name}: pp={r.get('timings',{}).get('prompt_per_second',0):.2f} tg={r.get('timings',{}).get('predicted_per_second',0):.2f} text={r.get('content','')[:80]!r}", flush=True)
        results["main_cmd"] = cmd
        results["load_s"] = load_s
        results["mem_idle"] = mem_idle
        results["mem_post"] = mem_post
        d_rep = max_common_lp_diff(r_a, r_b)
        d_mt = max_common_lp_diff(r_t2_reuse, r_t2_fresh)
        results["comparisons"]["repeated_req"] = {"text_equal": r_a["content"] == r_b["content"], "max_lp_diff": d_rep[0]}
        results["comparisons"]["multiturn_reuse_vs_fresh"] = {"text_equal": r_t2_reuse["content"] == r_t2_fresh["content"], "max_lp_diff": d_mt[0]}
    finally:
        stop_proc(proc, lf)
    results["main_mem_lines"] = parse_log_mem(log_main)

    # Compare ub=1 (single-token prefill) and no-graphs on short prompt.
    for tag, ub, ng in (("ub1", 1, False), ("nographs", 512, True)):
        lp = args.log_dir / f"{tag}_ngl{args.ngl}.log"
        port = 18301 if tag == "ub1" else 18302
        proc, lf, _ = run_server(args.bin, args.model, args.ngl, args.ctx, ub, port, lp, ng)
        try:
            wait_health(port, proc)
            r = post_comp(port, p1, n_predict=16, cache_prompt=False)
            results["cases"][tag] = {"content": r.get("content", ""), "timings": r.get("timings", {})}
            d = max_common_lp_diff(r_a, r)
            eq = r["content"] == r_a["content"][: len(r["content"])]
            results["comparisons"][f"main_vs_{tag}"] = {"prefix_equal": eq, "max_lp_diff": d[0]}
            print(f"  {tag}: tg={r.get('timings',{}).get('predicted_per_second',0):.2f} eq={eq} max_lp={d[0]:.3e} text={r.get('content','')!r}", flush=True)
        finally:
            stop_proc(proc, lf)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
