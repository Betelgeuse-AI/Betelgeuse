#!/usr/bin/env python3
"""P6: Single-command autonomous overnight orchestrator for N10-E.

Automates:
  1. Disk, host RAM, and GPU-idle safety checks (one GPU workload at a time).
  2. Reuses existing full19 dataset + collects fixed val/test_fixed once.
  3. Iterates through nested train token budgets (1K, 2K, 5K, 10K, 20K, 40K, 80K):
     a) Collects the next incremental compacted NCH2+NCT1 shard (0.418 MB/tok).
     b) Verifies bel-server is completely stopped & GPU VRAM is free.
     c) Trains configured N10-R horizons/variants (bf16 AMP, resumable).
     d) Updates P5 causal future-reuse residency dataset (4..256 tok horizons).
     e) Runs P4 evaluation, learning curves, and P3 expansion/saturation check.
     f) Stops cleanly if saturated, disk/time budget hit, or STOP file created.

No frontier API calls. Run under `systemd-run --user --scope -p MemoryMax=14G`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def write_status(run_dir: Path, payload: dict) -> None:
    payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    tmp = run_dir / "status.tmp.json"
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(run_dir / "status.json")
    (run_dir / "heartbeat").write_text(f"{time.time():.0f} {payload.get('stage', '')}\n")


def gpu_free_mib() -> tuple[int, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        ).strip().splitlines()[0]
        free_s, used_s = [x.strip() for x in out.split(",")]
        return int(free_s), int(used_s)
    except Exception:
        return -1, -1


def mem_available_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    except Exception:
        pass
    return -1.0


def ensure_no_bel_server() -> None:
    res = subprocess.run(["pgrep", "-f", "bel-server"], capture_output=True, text=True)
    if res.returncode == 0 and res.stdout.strip():
        pids = res.stdout.strip().splitlines()
        print(f"[orchestrator] WARNING: stale bel-server pids found: {pids}; sending SIGTERM", flush=True)
        for p in pids:
            try:
                os.kill(int(p), 15)
            except Exception:
                pass
        time.sleep(3)
        res2 = subprocess.run(["pgrep", "-f", "bel-server"], capture_output=True, text=True)
        if res2.returncode == 0 and res2.stdout.strip():
            raise RuntimeError(f"bel-server still running: {res2.stdout.strip()}")


def run_step(cmd: list[str], log_path: Path, step_name: str) -> int:
    print(f"[orchestrator] >>> {step_name}: {' '.join(cmd)}", flush=True)
    with open(log_path, "a") as lf:
        lf.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%S')} {step_name} ===\n")
        lf.write("CMD: " + " ".join(cmd) + "\n")
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        return proc.wait()


def current_clean_train_tokens(data_dir: Path) -> int:
    man_p = data_dir / "dataset_manifest.json"
    if not man_p.exists():
        return 0
    return int(json.loads(man_p.read_text()).get("totals", {}).get("train_tokens_clean", 0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "bench/n10e/overnight")
    ap.add_argument("--full19-dir", type=Path, default=Path.home() / "bench/n10b/data")
    ap.add_argument("--python-train", default=str(Path.home() / "Universal-UV/.venv/bin/python"))
    ap.add_argument("--budgets", nargs="+", type=int,
                    default=[1000, 2000, 5000, 10000, 20000, 40000, 80000, 128000, 160000, 200000])
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--variants", nargs="+", default=["scale_only", "scale_lr"])
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--epochs-mid", type=int, default=50)
    ap.add_argument("--epochs-large", type=int, default=35)
    ap.add_argument("--tournament-after-budget", type=int, default=20000)
    ap.add_argument("--prune-gap", type=float, default=0.015)
    ap.add_argument("--init-from-prev-budget", action="store_true")
    ap.add_argument("--max-per-session", type=int, default=128)
    ap.add_argument("--mixed-lengths", action="store_true")
    ap.add_argument("--shard-sessions", type=int, default=8)
    ap.add_argument("--shard-max-tokens", type=int, default=1024)
    ap.add_argument("--max-disk-gb", type=float, default=60.0)
    ap.add_argument("--min-free-gb", type=float, default=20.0)
    ap.add_argument("--max-hours", type=float, default=10.0)
    ap.add_argument("--min-gain-per-doubling", type=float, default=0.004)
    ap.add_argument("--port", type=int, default=18320)
    ap.add_argument("--victim-mib", type=int, default=11776)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--limit-test", type=int, default=0)
    ap.add_argument("--skip-residency", action="store_true")
    ap.add_argument("--disable-auto-stop", action="store_true")
    ap.add_argument("--prevmoe", action="store_true")
    ap.add_argument("--capture-events", action="store_true", help="Record NCE1 eviction/reuse/deadline sidecars")
    ap.add_argument("--long-ctx-tier", choices=("none", "64k", "128k"), default="none",
                    help="Optional representative 64K/128K supplement appended after short-context collection")
    ap.add_argument("--long-prefixes", type=int, default=1)
    ap.add_argument("--long-turns", type=int, default=4)
    ap.add_argument("--long-turn-tokens", type=int, default=128)
    ap.add_argument("--basinkv-ram-mib", type=int, default=0)
    ap.add_argument("--basinkv-ssd", type=Path, default=None)
    args = ap.parse_args()

    work = args.work_dir.expanduser().resolve()
    data_dir = work / "data"
    models_dir = work / "models"
    eval_dir = work / "eval"
    for p in (work, data_dir, models_dir, eval_dir):
        p.mkdir(parents=True, exist_ok=True)
    log_path = work / "pipeline.log"
    stop_file = work / "STOP"
    scripts = Path(__file__).parent.resolve()
    py_sys = sys.executable
    py_tr = args.python_train

    t_start = time.time()
    max_s = args.max_hours * 3600.0
    free_gb = shutil.disk_usage(work).free / (1024 ** 3)
    mem_gb = mem_available_gb()
    g_free, g_used = gpu_free_mib()
    # Peak disk estimate: compact NCH2 (0.4178 MB/tok) + NCT1 (~0.008 MB/tok) + temp raw shard (~0.664 MB/tok * shard_max_tokens) + ckpts/eval (~2.5 GB)
    max_b = max(args.budgets)
    est_raw_tmp_gb = args.shard_max_tokens * 0.664e-3 / 1.073741824
    est_peak_gb = (max_b * 0.426e-3 / 1.073741824) + est_raw_tmp_gb + 2.5
    safe_cap_gb = max(0.0, free_gb - args.min_free_gb - est_raw_tmp_gb - 2.5)
    safe_max_tok = int(safe_cap_gb * 1.073741824 / 0.426e-3)
    status = {
        "stage": "init",
        "work_dir": str(work),
        "free_disk_gb": round(free_gb, 2),
        "est_peak_disk_gb_for_max_budget": round(est_peak_gb, 2),
        "safe_token_cap_given_free_disk": safe_max_tok,
        "mem_avail_gb": round(mem_gb, 2),
        "gpu_free_mib": g_free,
        "gpu_used_mib": g_used,
        "completed_budgets": [],
        "last_decision": None,
    }
    write_status(work, status)
    print(f"[orchestrator] start work={work} disk_free={free_gb:.1f}GiB est_peak({max_b})={est_peak_gb:.1f}GiB safe_tok_cap~{safe_max_tok} mem_avail={mem_gb:.1f}GiB gpu_free={g_free}MiB", flush=True)
    if free_gb < args.min_free_gb:
        raise RuntimeError(f"Insufficient free disk: {free_gb:.1f} GiB < min {args.min_free_gb:.1f} GiB")

    ensure_no_bel_server()

    # Step 1: Collect fixed val & test_fixed sessions once (resumable; skips if already collected)
    if not stop_file.exists():
        status["stage"] = "collect_eval_splits"
        write_status(work, status)
        cmd = [
            py_sys, "-u", str(scripts / "n10e_collect.py"),
            "--out-dir", str(data_dir),
            "--full19-dir", str(args.full19_dir),
            "--splits", "val", "test_fixed",
            "--max-per-session", str(args.max_per_session),
            "--shard-sessions", str(args.shard_sessions),
            "--shard-max-tokens", str(args.shard_max_tokens),
            "--max-disk-gb", str(args.max_disk_gb),
            "--min-free-gb", str(args.min_free_gb),
            "--victim-mib", str(args.victim_mib),
            "--port", str(args.port),
            "--stop-file", str(stop_file),
        ]
        if args.mixed_lengths:
            cmd.append("--mixed-lengths")
        if args.capture_events:
            cmd.append("--capture-events")
        if args.limit_val > 0:
            cmd += ["--limit-val", str(args.limit_val)]
        if args.limit_test > 0:
            cmd += ["--limit-test", str(args.limit_test)]
        rc = run_step(cmd, log_path, "collect_val_test")
        if rc != 0:
            raise RuntimeError(f"collect_val_test failed rc={rc}")
        ensure_no_bel_server()

    # Step 2: Walk budget ladder (collect -> stop server -> train -> residency -> eval -> gate)
    budgets = sorted(set(args.budgets))
    for b in budgets:
        if stop_file.exists():
            status["stage"] = "stopped_by_user"
            write_status(work, status)
            print("[orchestrator] STOP file detected; exiting cleanly.", flush=True)
            break
        if time.time() - t_start >= max_s:
            status["stage"] = "stopped_time_budget"
            write_status(work, status)
            print(f"[orchestrator] max_hours={args.max_hours} reached; exiting cleanly.", flush=True)
            break

        free_gb = shutil.disk_usage(work).free / (1024 ** 3)
        status["free_disk_gb"] = round(free_gb, 2)
        cur_tr = current_clean_train_tokens(data_dir)
        if cur_tr < b and free_gb >= args.min_free_gb:
            rem_min = max(1.0, (max_s - (time.time() - t_start)) / 60.0)
            status["stage"] = f"collect_to_{b}"
            write_status(work, status)
            col_cmd = [
                py_sys, "-u", str(scripts / "n10e_collect.py"),
                "--out-dir", str(data_dir),
                "--full19-dir", str(args.full19_dir),
                "--splits", "train",
                "--target-train-tokens", str(b),
                "--max-per-session", str(args.max_per_session),
                "--shard-sessions", str(args.shard_sessions),
                "--shard-max-tokens", str(args.shard_max_tokens),
                "--max-disk-gb", str(args.max_disk_gb),
                "--min-free-gb", str(args.min_free_gb),
                "--max-minutes", f"{rem_min:.1f}",
                "--victim-mib", str(args.victim_mib),
                "--port", str(args.port),
                "--stop-file", str(stop_file),
            ]
            if args.mixed_lengths:
                col_cmd.append("--mixed-lengths")
            if args.capture_events:
                col_cmd.append("--capture-events")
            rc = run_step(col_cmd, log_path, f"collect_to_{b}")
            if rc != 0:
                raise RuntimeError(f"collect_to_{b} failed rc={rc}")
            ensure_no_bel_server()

        cur_tr = current_clean_train_tokens(data_dir)
        g_free, g_used = gpu_free_mib()
        status.update(train_tokens_clean=cur_tr, gpu_free_mib=g_free, gpu_used_mib=g_used)
        if g_used > 1000:
            raise RuntimeError(f"GPU still busy before training ({g_used} MiB used); aborting to enforce single GPU workload.")

        # Train all budgets up to current available clean train tokens (resumable skips completed ones)
        status["stage"] = f"train_up_to_{b}"
        write_status(work, status)
        tr_cmd = [
            py_tr, "-u", str(scripts / "n10e_train.py"),
            "--data-dir", str(data_dir),
            "--full19-dir", str(args.full19_dir),
            "--out-dir", str(models_dir),
            "--budgets", *[str(x) for x in budgets if x <= max(cur_tr, b)],
            "--horizons", *[str(h) for h in args.horizons],
            "--variants", *args.variants,
            "--rank", str(args.rank),
            "--epochs", str(args.epochs),
            "--epochs-mid", str(args.epochs_mid),
            "--epochs-large", str(args.epochs_large),
            "--tournament-after-budget", str(args.tournament_after_budget),
            "--prune-gap", str(args.prune_gap),
            "--patience", "20",
        ]
        if args.init_from_prev_budget:
            tr_cmd.append("--init-from-prev-budget")
        if args.prevmoe:
            tr_cmd.append("--prevmoe")
        rc = run_step(tr_cmd, log_path, f"train_up_to_{b}")
        if rc != 0:
            raise RuntimeError(f"train_up_to_{b} failed rc={rc}")

        # Update P5 residency dataset (CPU only, fast)
        if not args.skip_residency:
            status["stage"] = f"residency_build_{b}"
            write_status(work, status)
            rc = run_step([
                py_sys, "-u", str(scripts / "n10e_residency_data.py"),
                "--data-dir", str(data_dir),
                "--full19-dir", str(args.full19_dir),
            ], log_path, f"residency_build_{b}")
            if rc != 0:
                print(f"[orchestrator] WARNING: residency build failed rc={rc}", flush=True)

        # Evaluate & check P3 expansion gate
        status["stage"] = f"eval_after_{b}"
        write_status(work, status)
        rc = run_step([
            py_tr, "-u", str(scripts / "n10e_eval.py"),
            "--models-dir", str(models_dir),
            "--data-dir", str(data_dir),
            "--full19-dir", str(args.full19_dir),
            "--out-dir", str(eval_dir),
            "--min-gain-per-doubling", str(args.min_gain_per_doubling),
        ], log_path, f"eval_after_{b}")
        if rc != 0:
            raise RuntimeError(f"eval_after_{b} failed rc={rc}")

        rep = json.loads((eval_dir / "evaluation_report.json").read_text())
        dec = rep.get("expansion_decision", {}).get("decision", "CONTINUE")
        status["completed_budgets"].append(b)
        status["last_decision"] = dec
        status["last_slope_per_doubling"] = rep.get("expansion_decision", {}).get("slope_per_doubling")
        write_status(work, status)

        if not args.disable_auto_stop and dec == "STOP_SATURATED":
            status["stage"] = "stopped_saturated"
            write_status(work, status)
            print(f"[orchestrator] curve saturated after budget={b} (slope={status['last_slope_per_doubling']}); stopping unnecessary collection.", flush=True)
            break

        if free_gb < args.min_free_gb:
            status["stage"] = "stopped_disk_guard"
            write_status(work, status)
            print(f"[orchestrator] disk guard reached ({free_gb:.1f} GiB free); stopping cleanly.", flush=True)
            break

    # Optional bounded long-context supplement (prefills each split-isolated prefix once).
    if args.long_ctx_tier != "none" and not stop_file.exists() and (time.time() - t_start) < max_s:
        free_gb = shutil.disk_usage(work).free / (1024 ** 3)
        if free_gb >= args.min_free_gb:
            rem_min = max(1.0, (max_s - (time.time() - t_start)) / 60.0)
            status["stage"] = f"collect_long_{args.long_ctx_tier}"
            write_status(work, status)
            lc_cmd = [
                py_sys, "-u", str(scripts / "n10e_collect.py"),
                "--out-dir", str(data_dir),
                "--full19-dir", str(args.full19_dir),
                "--splits", "val", "test_fixed", "train",
                "--target-train-tokens", "1",
                "--long-ctx-tier", args.long_ctx_tier,
                "--long-prefixes", str(args.long_prefixes),
                "--long-turns", str(args.long_turns),
                "--long-turn-tokens", str(args.long_turn_tokens),
                "--pf-flags",
                "--max-disk-gb", str(args.max_disk_gb),
                "--min-free-gb", str(args.min_free_gb),
                "--max-minutes", f"{rem_min:.1f}",
                "--victim-mib", str(args.victim_mib),
                "--port", str(args.port),
                "--stop-file", str(stop_file),
            ]
            if args.capture_events:
                lc_cmd.append("--capture-events")
            if args.basinkv_ram_mib > 0 and args.basinkv_ssd:
                lc_cmd += ["--basinkv-ram-mib", str(args.basinkv_ram_mib), "--basinkv-ssd", str(args.basinkv_ssd)]
            rc = run_step(lc_cmd, log_path, f"collect_long_{args.long_ctx_tier}")
            if rc != 0:
                print(f"[orchestrator] WARNING: long-context supplement rc={rc}", flush=True)
            ensure_no_bel_server()

    if status["stage"].startswith(("collect_", "train_", "eval_", "residency_")):
        status["stage"] = "complete"
    status["elapsed_min"] = round((time.time() - t_start) / 60.0, 2)
    write_status(work, status)
    print(f"[orchestrator] finished stage={status['stage']} elapsed={status['elapsed_min']}m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
