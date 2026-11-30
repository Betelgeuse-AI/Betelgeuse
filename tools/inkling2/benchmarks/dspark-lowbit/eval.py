#!/usr/bin/env python3
"""Evaluate Phase II.4C low-bit DSpark configurations through bel-server."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dspark-native"))
import bench as base_bench  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dspark-batched-verification"))
import profile as verify_profile  # noqa: E402

HELD_OUT_EXTRA = {
    "raft_lease": (
        "Explain how leader leases preserve linearizable reads in Raft without a full heartbeat quorum. "
        "Describe clock-skew failure modes and one safety invariant."
    ),
    "cpp_spsc": (
        "Write a lock-free single-producer single-consumer ring buffer in C++20 using std::atomic "
        "acquire-release memory ordering, and explain cache-line padding for the head and tail indices."
    ),
    "mvcc_vacuum": (
        "Explain why long-running read transactions bloat MVCC heap tables in PostgreSQL. "
        "Detail how hot-updated tuples interact with autovacuum and index-only scans."
    ),
}


def post(base, path, body):
    req = Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(req, timeout=900) as response:
        return json.load(response)


def parse_server_log(log_text):
    info = {}
    if m := re.search(r"INK2_DSPARK_MEMORY\s+(.+)", log_text):
        for kv in m.group(1).split():
            k, v = kv.split("=", 1)
            info[f"mem_{k}"] = int(v) if v.isdigit() else v
    if m := re.search(r"INK2_GRAPH_MEM\s+(.+)", log_text):
        for kv in m.group(1).split():
            k, v = kv.split("=", 1)
            info[f"graph_{k}"] = int(v) if v.isdigit() else v
    if m := re.search(r"prefill->decode:.*?experts\s+(\d+)\s+\+\s+(\d+)", log_text):
        info["decode_nv_slots"] = int(m.group(1))
        info["decode_mx_slots"] = int(m.group(2))
    reqs = []
    for m in re.finditer(r"INK2_DSPARK_REQUEST\s+(.+)", log_text):
        rec = {}
        for kv in m.group(1).split():
            k, v = kv.split("=", 1)
            if k.startswith("p") and k[1:].isdigit():
                a, b, c = v.split("/")
                rec[k] = {"accepted": int(a), "checked": int(b), "offered": int(c)}
            elif re.fullmatch(r"\d+", v):
                rec[k] = int(v)
            elif re.fullmatch(r"\d+\.\d+", v):
                rec[k] = float(v)
            else:
                rec[k] = v
        reqs.append(rec)
    vers = []
    for m in re.finditer(r"INK2_VERIFY\s+(.+)", log_text):
        rec = {}
        for kv in m.group(1).split():
            k, v = kv.split("=", 1)
            if k in ("prefix", "rejected"):
                rec[k] = [int(x) for x in v.split(",")]
            elif re.fullmatch(r"\d+", v):
                rec[k] = int(v)
            elif re.fullmatch(r"\d+\.\d+", v):
                rec[k] = float(v)
            else:
                rec[k] = v
        vers.append(rec)
    info["requests"] = reqs
    info["verifies"] = vers
    return info


def parse_draft_cupti(cupti_path):
    """Extract average per-round draft GPU component times from CUPTI records."""
    rows = []
    with Path(cupti_path).open() as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            gid, lo, hi, grid, name = int(parts[0]), int(parts[2]), int(parts[3]), int(parts[4]), parts[5]
            rows.append((gid, lo, hi, grid, name))
    gids = sorted({r[0] for r in rows if r[0] != 0 and "kd_argmax_partial" in r[4]})
    if not gids:
        return {}
    gid = gids[-1]
    sub = [r for r in rows if r[0] == gid]
    first_name = sub[0][4]
    rounds = []
    cur = []
    for r in sub:
        if r[4] == first_name and cur and len(cur) > 20:
            rounds.append(cur)
            cur = [r]
        else:
            cur.append(r)
    if cur:
        rounds.append(cur)
    mid = rounds[1:-1] if len(rounds) > 2 else rounds
    comp = defaultdict(float)
    for rnd in mid:
        stage = 0
        for _, lo, hi, grid, name in rnd:
            ms = (hi - lo) / 1e6
            if stage == 0:
                if "kd_markov_in" in name:
                    stage = 2
                    comp["markov_other"] += ms
                elif "ampere_" in name or "cutlass_" in name or "gemmSN_" in name or ("k_gemv_bf16_multi" in name and grid >= 5000):
                    stage = 1
                    comp["vocab"] += ms
                elif "kd_qk_rope" in name or "kd_attn_" in name:
                    comp["attn_ops"] += ms
                elif any(t in name for t in ("kd_add_rms", "kd_round", "k_rms", "kd_silu_mul", "kd_quant_act")):
                    comp["norms_round"] += ms
                else:
                    comp["layer_proj"] += ms
            elif stage == 1:
                if "kd_markov_in" in name:
                    stage = 2
                    comp["markov_other"] += ms
                else:
                    comp["rout"] += ms
            else:
                if "k_draft_fold" in name or ("k_gemv_bf16" in name and grid >= 2500):
                    comp["fold"] += ms
                else:
                    comp["markov_other"] += ms
        comp["wall"] += (rnd[-1][2] - rnd[0][1]) / 1e6
    nr = float(len(mid))
    return {k: round(v / nr, 4) for k, v in comp.items()}


def run_eval(args):
    base = f"http://127.0.0.1:{args.port}"
    args.out.mkdir(parents=True, exist_ok=True)
    args_server = [
        args.server, "-m", args.model, "-c", "16896", "-t", "5", "--parallel", "1",
        "--host", "127.0.0.1", "--port", str(args.port),
    ]
    if args.width > 0:
        args_server += ["--spec-type", "draft-dspark", "--spec-draft-n-max", str(args.width)]
        if args.draft:
            args_server += ["--model-draft", args.draft]
    env = dict(os.environ, INK2_SPEC_DIAG="1", INK2_DSPARK_MARKOV=args.markov)
    if args.check_exact_audit:
        env.update(INK2_DSPARK_VERIFY="batched", INK2_VERIFY_AUDIT="1", INK2_VERIFY_CHECK_TRANSACTION="1")
    if args.trace:
        env.update(CUDA_INJECTION64_PATH=str(args.trace.resolve()), INK2_CUPTI_TRACE=str((args.out / "cupti.tsv").resolve()))

    log_path = args.out / "server.log"
    vram_path = args.out / "vram.txt"
    with log_path.open("w") as log, vram_path.open("w") as vram:
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "--loop-ms=50"],
            stdout=vram,
        )
        with subprocess.Popen(args_server, stdout=log, stderr=subprocess.STDOUT, env=env) as server:
            try:
                deadline = time.monotonic() + 240
                while True:
                    if server.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError(f"server failed to start, see {log_path}")
                    try:
                        with urlopen(base + "/health", timeout=2) as response:
                            if response.status == 200:
                                break
                    except OSError:
                        pass
                    time.sleep(0.5)

                if args.workload == "short":
                    prompts = dict(base_bench.PROMPTS)
                elif args.workload == "held_out":
                    prompts = {**base_bench.HELD_OUT, **HELD_OUT_EXTRA}
                elif args.workload == "all_short":
                    prompts = {**base_bench.PROMPTS, **base_bench.HELD_OUT, **HELD_OUT_EXTRA}
                elif args.workload == "one":
                    prompts = {"rate_limiter": base_bench.PROMPTS["rate_limiter"]}
                elif args.workload == "long":
                    prompts = {"source_review": base_bench.long_prompt(base)}
                else:
                    raise ValueError(args.workload)

                rows = []
                for name, prompt in prompts.items():
                    payload = {
                        "prompt": prompt, "n_predict": args.tokens, "temperature": args.temperature,
                        "seed": 42, "ignore_eos": True, "cache_prompt": False, "return_tokens": True,
                    }
                    out = post(base, "/completion", payload)
                    ids = out["tokens"]
                    timing = out["timings"]
                    if len(ids) != args.tokens:
                        raise RuntimeError(f"{name} returned {len(ids)} tokens, expected {args.tokens}")
                    row = {
                        "name": name, "timing": timing,
                        "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                    }
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                status = Path(f"/proc/{server.pid}/status").read_text()
                peak_kib = int(re.search(r"^VmHWM:\s+(\d+)", status, re.MULTILINE).group(1))
            finally:
                server.terminate()
                server.wait(timeout=90)
                monitor.terminate()
                monitor.wait()

    peaks = [int(s) for s in vram_path.read_text().splitlines() if s.isdecimal()]
    log_text = log_path.read_text()
    parsed = parse_server_log(log_text)
    summary = {
        "rows": rows,
        "median_tok_s": statistics.median(r["timing"]["predicted_per_second"] for r in rows),
        "peak_vram_mib": max(peaks, default=0),
        "peak_rss_mib": peak_kib / 1024.0,
        "server_info": parsed,
    }
    if args.trace and (args.out / "cupti.tsv").exists():
        summary["draft_cupti_ms"] = parse_draft_cupti(args.out / "cupti.tsv")
        try:
            summary["verify_cupti"] = verify_profile.analyze(args.out) if hasattr(verify_profile, "analyze") else {}
        except Exception:
            pass
    if args.check_exact_audit:
        audits = re.findall(r"INK2_VERIFY_AUDIT (.+)", log_text)
        routes = re.findall(r"INK2_VERIFY_AUDIT_ROUTES (.+)", log_text)
        txns = re.findall(r"INK2_VERIFY_TRANSACTION (.+)", log_text)
        base_bench.check_exact_audit({"rows": rows, "audit": audits, "audit_routes": routes, "transaction": txns})
        summary["exact_audit"] = "passed"
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY:", json.dumps({
        "median_tok_s": round(summary["median_tok_s"], 2),
        "nv": parsed.get("decode_nv_slots"),
        "mx": parsed.get("decode_mx_slots"),
        "wt_mib": round(parsed.get("mem_weights", 0) / 1048576.0, 2),
    }))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", default="build/bin/bel-server")
    p.add_argument("--model", required=True)
    p.add_argument("--draft")
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--markov", choices=["factorized", "folded"], default="folded")
    p.add_argument("--port", type=int, default=18427)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--workload", choices=["short", "held_out", "all_short", "one", "long"], default="short")
    p.add_argument("--trace", type=Path)
    p.add_argument("--check-exact-audit", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    run_eval(p.parse_args())


if __name__ == "__main__":
    main()
