#!/usr/bin/env python3
"""Incrementally collect +14 diverse training prompts via bel-server into train_extra/."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
MODEL = str(Path(os.environ.get("BETELGEUSE_MODEL_DIR", Path.home() / "Models")) / "Inkling-2-Mini")
SERVER = str(REPO / "build/bin/bel-server")
OUT_DIR = Path(os.environ.get("BETELGEUSE_DATA_DIR", Path.home() / "fluxaeros-data")) / "phase2_oracle_data/train_extra"

EXTRA_TRAIN_PROMPTS = [
    ("ex_prog_epoll_reactor", "prog",
     "Write a Linux epoll edge-triggered non-blocking TCP echo and HTTP/1.1 keep-alive server skeleton in C++17, "
     "handling EAGAIN loops, partial writes via per-connection ring buffers, and graceful SIGTERM shutdown."),
    ("ex_prog_py_asyncio", "prog",
     "Implement an async Python task scheduler and bounded worker pool supporting priority queues, per-task "
     "timeouts, exponential backoff retries with jitter, and clean TaskGroup cancellation propagation."),
    ("ex_prog_simd_utf8", "prog",
     "Explain and implement a fast branchless C++17 AVX2 UTF-8 validator and ASCII-fast-path line counter, "
     "covering multi-byte continuation masks, overlong/surrogate rejection, and remainder scalar tail."),
    ("ex_prog_sql_parser", "prog",
     "Design a recursive-descent parser and AST evaluator in Python for a subset of SQL SELECT queries with "
     "WHERE boolean precedence, GROUP BY hash aggregation, ORDER BY multi-key sorting, and LIMIT/OFFSET."),
    ("ex_prog_git_diff", "prog",
     "Implement Myers O(ND) shortest edit script diff algorithm in Rust returning unified diff hunks with "
     "3-line context windows, handling empty inputs and identical prefix/suffix trimming."),
    ("ex_reas_markov_chain", "reas",
     "Analyze an absorbing 5-state discrete-time Markov chain representing software CI pipeline stages. Write "
     "the transition matrix, compute the fundamental matrix N = (I - Q)^(-1), expected builds to completion, "
     "and variance of steps before either release or rollback."),
    ("ex_reas_amortized_skew", "reas",
     "Prove O(1) amortized push/pop for a purely functional two-list FIFO queue and O(log n) worst-case vs "
     "amortized merge bounds for skew heaps using the potential method with explicit potential function Phi."),
    ("ex_reas_paxos_liveness", "reas",
     "Reason carefully about Multi-Paxos leader election, ballot number monotonicity, log gap repair on failover, "
     "and why FLP impossibility motivates randomized timeouts alongside quorum intersection invariants."),
    ("ex_reas_convex_kkt", "reas",
     "Derive KKT optimality conditions for water-filling power allocation across N parallel Gaussian channels "
     "subject to total power budget P and non-negativity constraints, solving cleanly for the Lagrange multiplier."),
    ("ex_prose_compiler_ssa", "prose",
     "Write a comprehensive systems monograph on Static Single Assignment (SSA) intermediate representations, "
     "covering dominator trees, dominance frontiers, minimal vs pruned phi placement, and out-of-SSA coalescing."),
    ("ex_prose_nvme_internals", "prose",
     "Explain modern NVMe SSD architecture in technical detail: PCIe submission/completion queue doorbells, "
     "host memory buffer vs DRAM FTL mapping tables, SLC write caching, garbage collection write amplification, and TRIM."),
    ("ex_prose_violin_varnish", "prose",
     "Write a historical craft essay on Cremonese violin making in the early 18th century, focusing on spruce "
     "soundboard grain selection, hide glue joinery, mineral ground priming, and linseed-amber oil varnish curing."),
    ("ex_prose_ocean_thermocline", "prose",
     "Write a scientific explanation of ocean thermocline stratification, Ekman spiral wind-driven transport, "
     "meridional overturning circulation, and how mesoscale eddies redistribute heat and dissolved carbon."),
    ("ex_struct_openapi_json", "prog",
     "Produce a clean OpenAPI 3.1 JSON specification and matching TypeScript strict discriminated-union types "
     "for an idempotent distributed payment ledger API supporting holds, captures, refunds, and cursor pagination."),
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = OUT_DIR / "oracle_traj.bin"
    if bin_path.exists():
        bin_path.unlink()

    env = os.environ.copy()
    env["INK2_GPU_FETCH"] = "1"
    env["INK2_ORACLE_DUMP_DIR"] = str(OUT_DIR)

    port = 18803
    log_f = open(OUT_DIR / "server.log", "w")
    proc = subprocess.Popen(
        [SERVER, "-m", MODEL, "-c", "32768", "-t", "5", "--host", "127.0.0.1", "--port", str(port)],
        env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True,
    )
    meta = []
    try:
        for _ in range(180):
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("server failed to start")

        offset = 0
        for idx, (name, domain, txt) in enumerate(EXTRA_TRAIN_PROMPTS):
            # req_id offset by +10 so train_extra req_ids are 10..23 cleanly distinct from original 0..9
            body = json.dumps({
                "prompt": txt,
                "max_tokens": 512,
                "temperature": 0.0,
                "top_k": 0,
                "top_p": 1.0,
                "min_p": 0.0,
                "ignore_eos": True,
                "cache_prompt": False,
                "stream": False,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                d = json.load(resp)
            tm = d["timings"]
            recs = tm["predicted_n"] - 1
            meta.append({
                "req_id": idx + 10,
                "name": name,
                "domain": domain,
                "prompt_n": tm["prompt_n"],
                "predicted_n": tm["predicted_n"],
                "records": recs,
                "record_start": offset,
                "predicted_per_second": tm["predicted_per_second"],
            })
            offset += recs
            print(f"[train_extra] {name:26s} | domain={domain:5s} | p={tm['prompt_n']:4d} | dec={tm['predicted_per_second']:5.2f} tok/s | recs={recs}", flush=True)
        (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[train_extra] total records={offset}, file_bytes={bin_path.stat().st_size}", flush=True)
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
        log_f.close()


if __name__ == "__main__":
    main()
