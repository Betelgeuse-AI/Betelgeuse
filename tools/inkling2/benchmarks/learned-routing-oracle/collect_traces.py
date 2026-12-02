#!/usr/bin/env python3
"""Collect Phase II.2 hidden-state, routing, and live cache-residency traces via bel-server."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PDIR = REPO / "tools/inkling2/benchmarks/phase-aware-residency/prompts"
MODEL = str(Path(os.environ.get("BETELGEUSE_MODEL_DIR", Path.home() / "Models")) / "Inkling-2-Mini")
SERVER = str(REPO / "build/bin/bel-server")
OUT_ROOT = Path(os.environ.get("BETELGEUSE_DATA_DIR", Path.home() / "fluxaeros-data")) / "phase2_oracle_data"

TRAIN_PROMPTS = [
    ("train_prog_lru_ttl", "prog", (PDIR / "task-lru_ttl.txt").read_text()),
    ("train_prog_rate_limiter", "prog", (PDIR / "task-rate_limiter.txt").read_text()),
    ("train_prog_cpp_spsc", "prog",
     "Write a complete C++20 lock-free single-producer single-consumer ring buffer header with power-of-two capacity, "
     "alignas(64) head and tail indices, std::memory_order_acquire/release synchronization, move semantics, and a "
     "multithreaded correctness test harness using std::jthread."),
    ("train_prog_rust_btree", "prog",
     "Design and implement an on-disk B+ tree page manager in Rust supporting fixed 4 KiB pages, node splitting, "
     "sibling leaf pointers, CRC32 checksum verification, and a zero-allocation range scan iterator."),
    ("train_reas_serializability", "reas", (PDIR / "task-serializability.txt").read_text()),
    ("train_reas_bayes", "reas",
     "Reason step by step through a two-stage diagnostic testing problem using Bayes' theorem. Suppose disease prevalence "
     "is 0.8%, test A has 96% sensitivity and 4% false positive rate, and test B (conditionally independent given disease "
     "status, then analyze what changes when A and B share 30% correlated false-positive errors) has 92% sensitivity and "
     "2% false positive rate. Compute exact posterior probabilities and sensitivity bounds."),
    ("train_reas_dp_cooldown", "reas",
     "Derive and prove the dynamic programming recurrence for weighted interval scheduling where selecting an interval "
     "imposes a mandatory cooldown gap C after its end time before the next chosen interval may start. Show how to achieve "
     "O(n log n) time, O(n) space, and reconstruct the optimal subset cleanly."),
    ("train_prose_vm", "prose",
     "Write a detailed systems engineering essay explaining virtual memory page-fault handling, multi-level page table "
     "walks, TLB shootdowns across cores, copy-on-write fork semantics, and transparent hugepage fragmentation tradeoffs."),
    ("train_prose_chronometer", "prose",
     "Write a thorough historical essay examining the 18th-century longitude problem at sea, comparing lunar-distance "
     "astronomy against John Harrison's marine timekeepers (H1 through H4), temperature compensation bimetallic strips, "
     "and grass-hopper/remontoire escapement mechanics."),
    ("train_prose_vents", "prose",
     "Write an expository scientific article about deep-sea hydrothermal vent ecosystems, covering black smoker mineral "
     "chimney precipitation, sulfide-oxidizing chemosynthesis, Riftia tubeworm endosymbiosis, and high-pressure protein stability."),
]

EVAL_PROMPTS = [
    ("eval_prog_directed_cycle", "prog", (PDIR / "task-directed_cycle.txt").read_text()),
    ("eval_prog_cuda_scan", "prog",
     "Implement and explain a CUDA C++ multi-block Blelloch exclusive prefix scan and warp-aggregated radix histogram "
     "kernel. Analyze shared-memory bank conflict avoidance padding, warp-shuffle intra-warp scans, and global scan carry."),
    ("eval_reas_race_condition", "reas", (PDIR / "task-race_condition.txt").read_text()),
    ("eval_reas_bargaining", "reas",
     "Analyze a four-round alternating-offers finite bargaining game between two players with asymmetric discount factors "
     "delta1 = 0.85 and delta2 = 0.70 and an outside option for Player 1 of v = 0.25 after round 2. Prove the unique "
     "subgame-perfect equilibrium by backward induction and explain how risk aversion alters the opening split."),
    ("eval_prose_acoustics", "prose",
     "Write a technical monograph on architectural room acoustics covering axial, tangential, and oblique standing-wave "
     "modes, the Schroeder frequency, Sabine versus Eyring reverberation equations, tuned Helmholtz slot resonators, and porous bass-trap placement."),
    ("eval_prose_lighthouse", "prose",
     "Write a literary short story set at an automated-transition coastal weather station during a sharp autumn barometer "
     "drop, focusing on mechanical barograph ink traces, salt-haze acoustics, and terse radio dispatches."),
    ("eval_prog_holdout_session", "prog", (PDIR / "holdout-session-cache.txt").read_text()),
]


def collect_split(split_name: str, prompts: list[tuple[str, str, str]], max_tokens: int, port: int) -> None:
    out_dir = OUT_ROOT / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "oracle_traj.bin"
    if bin_path.exists():
        bin_path.unlink()

    env = os.environ.copy()
    env["INK2_GPU_FETCH"] = "1"
    env["INK2_ORACLE_DUMP_DIR"] = str(out_dir)

    log_f = open(out_dir / "server.log", "w")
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
            raise RuntimeError(f"{split_name} server failed to start")

        offset = 0
        for req_idx, (name, domain, txt) in enumerate(prompts):
            ntok = max_tokens if "holdout" not in name else 256
            body = json.dumps({
                "prompt": txt,
                "max_tokens": ntok,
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
                "req_id": req_idx,
                "name": name,
                "domain": domain,
                "prompt_n": tm["prompt_n"],
                "predicted_n": tm["predicted_n"],
                "records": recs,
                "record_start": offset,
                "predicted_per_second": tm["predicted_per_second"],
            })
            offset += recs
            print(f"[{split_name}] {name:26s} | domain={domain:5s} | p={tm['prompt_n']:4d} | dec={tm['predicted_per_second']:5.2f} tok/s | recs={recs}", flush=True)
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[{split_name}] total records={offset}, file_bytes={bin_path.stat().st_size}", flush=True)
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
        log_f.close()


if __name__ == "__main__":
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    collect_split("train", TRAIN_PROMPTS, 512, 18801)
    collect_split("eval", EVAL_PROMPTS, 512, 18802)