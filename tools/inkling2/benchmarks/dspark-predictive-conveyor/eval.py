#!/usr/bin/env python3
"""Evaluate Phase II.4D batched predictive expert conveyor through bel-server."""

import argparse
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dspark-lowbit"))
import eval as lowbit_eval  # noqa: E402


def build_16k_prompt(base, name, prefix, sources, question):
    """Build a coherent 16384-token prompt from repository documents or sources."""
    body = "\n\n".join(f"--- {label} ---\n{text}" for label, text in sources)
    ctx = lowbit_eval.post(base, "/tokenize", {"content": prefix + body})["tokens"]
    suf = lowbit_eval.post(base, "/tokenize", {"content": question})["tokens"]
    keep = 16384 - len(suf)
    if len(ctx) < keep:
        raise RuntimeError(f"{name} needs >= {keep} context tokens, got {len(ctx)}")
    return ctx[:keep] + suf


def long_workloads(base):
    """Return three coherent 16K workloads with distinct acceptance profiles."""
    prompts = {"source_review": base_bench.long_prompt(base)}

    doc_files = [
        ("OPTIMISATION-MASTER.md", (ROOT / "OPTIMISATION-MASTER.md").read_text()),
        ("docs/betelgeuse.md", (ROOT / "docs" / "betelgeuse.md").read_text()),
        ("REPORT-II4B.md", (ROOT / "tools" / "inkling2" / "benchmarks" / "dspark-batched-verification" / "REPORT.md").read_text()),
        ("REPORT-II4C.md", (ROOT / "tools" / "inkling2" / "benchmarks" / "dspark-lowbit" / "REPORT.md").read_text()),
    ]
    prompts["doc_synthesis"] = build_16k_prompt(
        base,
        "doc_synthesis",
        "Read the following technical optimization reports and architecture notes carefully.\n\n",
        doc_files,
        "\n\nSynthesize the primary memory, compute, and PCIe bottlenecks across all three phases, and write a prioritized three-point optimization plan in clear technical prose.\n",
    )

    code_files = [
        ("ink2_oracle.hpp", (ROOT / "tools" / "inkling2" / "ink2_oracle.hpp").read_text()),
        ("ink2_draft_lowbit.cuh", (ROOT / "tools" / "inkling2" / "ink2_draft_lowbit.cuh").read_text()),
        ("ink2_session.cuh", (ROOT / "tools" / "inkling2" / "ink2_session.cuh").read_text()),
        ("ink2_oracle.cpp", (ROOT / "tools" / "inkling2" / "ink2_oracle.cpp").read_text()),
    ]
    prompts["code_audit"] = build_16k_prompt(
        base,
        "code_audit",
        "Inspect the following C++/CUDA implementation headers and runtime sources for the speculative verifier and routing oracle.\n\n",
        code_files,
        "\n\nList the main data structures and thread-synchronization invariants, then write C++ unit test cases for boundary conditions.\n",
    )
    return prompts


def parse_oracle_stats(log_text):
    """Extract per-request INK2_ORACLE_STATS metrics."""
    rows = []
    pat = (
        r"INK2_ORACLE_STATS gen=(\d+) coda_dead=(\d+)/(\d+) pre_dead=(\d+)/(\d+) "
        r"pf_coda=(\d+)\(\+(\d+) hit\)nv\+(\d+)\(\+(\d+) hit\)mx "
        r"pf_pre=(\d+)\(\+(\d+) hit\)nv dem=(\d+)nv\+(\d+)mx "
        r"pf_mb=([\d.]+) useful_mb=([\d.]+) wasted_mb=([\d.]+) dem_mb=([\d.]+) "
        r"cpu_coda_us=([\d.]+) cpu_pre_us=([\d.]+)"
    )
    for m in re.finditer(pat, log_text):
        g = m.groups()
        pf_mb = float(g[13])
        useful_mb = float(g[14])
        coda_d_ok, coda_d_tot = int(g[1]), int(g[2])
        pre_d_ok, pre_d_tot = int(g[3]), int(g[4])
        rows.append({
            "gen": int(g[0]),
            "coda_dead_ok": coda_d_ok,
            "coda_dead_tot": coda_d_tot,
            "pre_dead_ok": pre_d_ok,
            "pre_dead_tot": pre_d_tot,
            "pf_coda_nv": int(g[5]),
            "hit_coda_nv": int(g[6]),
            "pf_coda_mx": int(g[7]),
            "hit_coda_mx": int(g[8]),
            "pf_pre_nv": int(g[9]),
            "hit_pre_nv": int(g[10]),
            "dem_nv": int(g[11]),
            "dem_mx": int(g[12]),
            "pf_mb": pf_mb,
            "useful_mb": useful_mb,
            "wasted_mb": float(g[15]),
            "dem_mb": float(g[16]),
            "byte_prec_pct": round(100.0 * useful_mb / pf_mb, 2) if pf_mb > 0 else 0.0,
            "cpu_coda_us": float(g[17]),
            "cpu_pre_us": float(g[18]),
        })
    return rows


def merge_intervals(ivs):
    out = []
    for s, e in sorted(ivs):
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def analyze_batched_cupti(cupti_path):
    """Compute per-round verify stage breakdown and raw/hidden/exposed PCIe latency."""
    ev = []
    with Path(cupti_path).open() as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            ev.append((int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), parts[5]))

    argmax = [i for i, x in enumerate(ev) if "k_rows_argmax" in x[5]]
    if len(argmax) < 4:
        return {}
    rounds = argmax[max(1, len(argmax) // 4):-1]
    pre_ms, core_ms, coda_ms, vocab_ms, span_ms, draft_ms = [], [], [], [], [], []
    cu_ms, au_ms, exp_ms = [], [], []
    raw_dem_ms, raw_pf_coda_ms, raw_pf_pre_ms, raw_all_ms = [], [], [], []
    coda_margin_ms = []

    for k in range(1, len(rounds)):
        i_prev, i_end = rounds[k - 1], rounds[k]
        kd_end = [j for j in range(i_prev, i_end) if "kd_argmax_final" in ev[j][5]]
        v0 = (kd_end[-1] + 1) if kd_end else (i_prev + 1)
        while v0 < i_end and "k_rms" not in ev[v0][5]:
            v0 += 1
        d0 = next((j for j in range(i_prev, v0) if "kd_" in ev[j][5]), None)
        d_fetch_ms = 0.0
        if d0 and kd_end:
            d_comp = [x for x in ev[d0:kd_end[-1] + 1] if "k_fetch" not in x[5] and "k_oracle" not in x[5]]
            d_pf = [x for x in ev[d0:v0] if "k_fetch_oracle" in x[5]]
            if d_comp:
                draft_ms.append((max(x[3] for x in d_comp) - min(x[2] for x in d_comp)) / 1e6)
            d_fetch_ms = sum(x[3] - x[2] for x in d_pf) / 1e6
        raw_pf_pre_ms.append(d_fetch_ms)

        v_ev = ev[v0:i_end + 2]
        routers = [j for j, x in enumerate(v_ev) if "k_router" in x[5]]
        if len(routers) != 48:
            continue
        t0 = v_ev[0][2]
        r0 = v_ev[routers[0]][2]
        r6 = v_ev[routers[6]][2]
        r42 = v_ev[routers[42]][2]
        r47 = v_ev[routers[47]][3]
        tend = max(x[3] for x in v_ev)

        comp_iv = [(x[2], x[3]) for x in v_ev if "k_fetch" not in x[5] and "k_cache_plan" not in x[5] and "k_oracle" not in x[5]]
        fetch_iv = [(x[2], x[3]) for x in v_ev if "k_fetch" in x[5]]
        cu = sum(e - s for s, e in merge_intervals(comp_iv)) / 1e6
        au = sum(e - s for s, e in merge_intervals(comp_iv + fetch_iv)) / 1e6
        ex = max(0.0, au - cu)

        dem_k = [x for x in v_ev if "k_fetch" in x[5] and "oracle" not in x[5]]
        pf_k = [x for x in v_ev if "k_fetch_oracle" in x[5]]
        dem_t = sum(x[3] - x[2] for x in dem_k) / 1e6
        pf_t = sum(x[3] - x[2] for x in pf_k) / 1e6

        span_ms.append((tend - t0) / 1e6)
        pre_ms.append((r6 - t0) / 1e6)
        core_ms.append((r42 - r6) / 1e6)
        coda_ms.append((r47 - r42) / 1e6)
        vocab_ms.append((tend - r47) / 1e6)
        cu_ms.append(cu)
        au_ms.append(au)
        exp_ms.append(ex)
        raw_dem_ms.append(dem_t)
        raw_pf_coda_ms.append(pf_t)
        raw_all_ms.append(dem_t + pf_t + d_fetch_ms)
        if pf_k:
            coda_margin_ms.append((r42 - max(x[3] for x in pf_k)) / 1e6)

    if not span_ms:
        return {}
    avg = lambda xs: round(sum(xs) / len(xs), 3) if xs else 0.0
    raw_tot = avg(raw_all_ms)
    exp_t = avg(exp_ms)
    return {
        "n_rounds": len(span_ms),
        "draft_ms": avg(draft_ms),
        "verify_span_ms": avg(span_ms),
        "compute_union_ms": avg(cu_ms),
        "all_union_ms": avg(au_ms),
        "exposed_pcie_ms": round(exp_t, 3),
        "hidden_pcie_ms": round(max(0.0, raw_tot - exp_t), 3),
        "raw_pcie_ms": raw_tot,
        "raw_demand_pcie_ms": avg(raw_dem_ms),
        "raw_pf_coda_ms": avg(raw_pf_coda_ms),
        "raw_pf_pre_ms": avg(raw_pf_pre_ms),
        "stage_pre_ms": avg(pre_ms),
        "stage_core_ms": avg(core_ms),
        "stage_coda_ms": avg(coda_ms),
        "stage_vocab_ms": avg(vocab_ms),
        "coda_pf_margin_ms": avg(coda_margin_ms),
    }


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
                    prompts = {**base_bench.HELD_OUT, **lowbit_eval.HELD_OUT_EXTRA}
                elif args.workload == "all_short":
                    prompts = {**base_bench.PROMPTS, **base_bench.HELD_OUT, **lowbit_eval.HELD_OUT_EXTRA}
                elif args.workload == "one":
                    prompts = {"rate_limiter": base_bench.PROMPTS["rate_limiter"]}
                elif args.workload == "long":
                    prompts = {"source_review": base_bench.long_prompt(base)}
                elif args.workload == "long3":
                    prompts = long_workloads(base)
                elif args.workload == "long_doc":
                    prompts = {"doc_synthesis": long_workloads(base)["doc_synthesis"]}
                elif args.workload == "long_code":
                    prompts = {"code_audit": long_workloads(base)["code_audit"]}
                else:
                    raise ValueError(args.workload)

                rows = []
                for name, prompt in prompts.items():
                    payload = {
                        "prompt": prompt, "n_predict": args.tokens, "temperature": args.temperature,
                        "seed": 42, "ignore_eos": True, "cache_prompt": False, "return_tokens": True,
                    }
                    out = lowbit_eval.post(base, "/completion", payload)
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
    parsed = lowbit_eval.parse_server_log(log_text)
    oracle_rows = parse_oracle_stats(log_text)
    summary = {
        "rows": rows,
        "median_tok_s": statistics.median(r["timing"]["predicted_per_second"] for r in rows),
        "peak_vram_mib": max(peaks, default=0),
        "peak_rss_mib": peak_kib / 1024.0,
        "server_info": parsed,
        "oracle_stats": oracle_rows,
    }
    if args.trace and (args.out / "cupti.tsv").exists():
        summary["draft_cupti_ms"] = lowbit_eval.parse_draft_cupti(args.out / "cupti.tsv")
        summary["verify_cupti_ms"] = analyze_batched_cupti(args.out / "cupti.tsv")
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
        "oracle": oracle_rows[-1] if len(oracle_rows) == 1 else len(oracle_rows),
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
    p.add_argument(
        "--workload",
        choices=["short", "held_out", "all_short", "one", "long", "long3", "long_doc", "long_code"],
        default="short",
    )
    p.add_argument("--trace", type=Path)
    p.add_argument("--check-exact-audit", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    run_eval(p.parse_args())


if __name__ == "__main__":
    main()
