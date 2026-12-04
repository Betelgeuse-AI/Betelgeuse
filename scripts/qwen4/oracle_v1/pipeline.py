#!/usr/bin/env python3
"""Autonomous resumable Qwen4 Routing Oracle V1 pipeline orchestrator."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from .gpu_lock import default_qwen4_oracle_dir

REPO_ROOT = Path(__file__).resolve().parents[3]


def run_mod(mod: str, mod_args: list[str]) -> None:
    cmd = [sys.executable, "-m", mod, *mod_args]
    print(f"[pipeline] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Autonomous resumable Qwen4 Routing Oracle V1 pipeline.")
    ap.add_argument("--data-dir", type=Path, default=default_qwen4_oracle_dir())
    ap.add_argument("--train-records", type=int, default=65536)
    ap.add_argument("--eval-records", type=int, default=8192)
    ap.add_argument("--sealed-records", type=int, default=8192)
    ap.add_argument("--shard-records", type=int, default=8192)
    ap.add_argument("--leads", default="1,2,4")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--mtp-depths", default="0,2", help="Comma-separated MTP depths cycled across shards (e.g. '0,2')")
    ap.add_argument("--tap-stride", type=int, choices=(1, 2, 4), default=1)
    ap.add_argument("--profile", choices=("config_b", "cache_6144"), default="config_b")
    ap.add_argument("--stages", default="collect,collect_eval,collect_sealed,prep,train,eval")
    ap.add_argument("--auto-resume", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.data_dir / "pipeline_state.json"
    cfg = {
        "train_records": args.train_records,
        "eval_records": args.eval_records,
        "sealed_records": args.sealed_records,
        "leads": args.leads,
        "epochs": args.epochs,
        "mtp_depths": args.mtp_depths,
        "tap_stride": args.tap_stride,
        "profile": args.profile,
    }
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    state = {"config_hash": cfg_hash, "config": cfg, "completed": {}}
    if args.auto_resume and state_path.exists():
        try:
            old = json.loads(state_path.read_text(encoding="utf-8"))
            if old.get("config_hash") == cfg_hash:
                state = old
        except Exception:
            pass

    n_depths = max(1, len([d for d in args.mtp_depths.split(",") if d.strip()]))
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    for st in stages:
        if args.auto_resume and state["completed"].get(st):
            print(f"[pipeline] skip completed stage '{st}'")
            continue
        if st == "collect":
            run_mod("scripts.qwen4.oracle_v1.collect", [
                "--split", "train", "--target-records", str(args.train_records),
                "--shard-records", str(args.shard_records), "--data-dir", str(args.data_dir),
                "--profile", args.profile, "--mtp-depths", args.mtp_depths, "--tap-stride", str(args.tap_stride),
            ])
        elif st == "collect_eval":
            eval_shard = min(args.shard_records, max(16, (args.eval_records + n_depths - 1) // n_depths))
            run_mod("scripts.qwen4.oracle_v1.collect", [
                "--split", "eval", "--target-records", str(args.eval_records),
                "--shard-records", str(eval_shard), "--data-dir", str(args.data_dir),
                "--profile", args.profile, "--mtp-depths", args.mtp_depths, "--tap-stride", str(args.tap_stride),
            ])
        elif st == "collect_sealed":
            sealed_shard = min(args.shard_records, max(16, (args.sealed_records + n_depths - 1) // n_depths))
            run_mod("scripts.qwen4.oracle_v1.collect", [
                "--split", "sealed", "--target-records", str(args.sealed_records),
                "--shard-records", str(sealed_shard), "--data-dir", str(args.data_dir),
                "--profile", args.profile, "--mtp-depths", args.mtp_depths, "--tap-stride", str(args.tap_stride),
            ])
        elif st == "prep":
            run_mod("scripts.qwen4.oracle_v1.prep_cache", ["--splits", "train,eval,sealed", "--data-dir", str(args.data_dir)])
        elif st == "train":
            run_mod("scripts.qwen4.oracle_v1.train", [
                "--data-dir", str(args.data_dir), "--leads", args.leads, "--epochs", str(args.epochs),
            ])
        elif st == "eval":
            run_mod("scripts.qwen4.oracle_v1.eval", [
                "--data-dir", str(args.data_dir), "--leads", args.leads, "--split", "sealed",
            ])
        else:
            raise ValueError(f"Unknown stage: {st}")

        state["completed"][st] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
