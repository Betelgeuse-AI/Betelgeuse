#!/usr/bin/env python3
"""Standalone Qwen4-35B-A3B trace collection wrapper for bel-server."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_qwen4_server import (
    DEFAULT_META_DIR,
    DEFAULT_MODEL,
    DEFAULT_SERVER,
    PROMPTS,
    check_downloads_ready,
    free_port,
    http_json,
)

MCT1_MAGIC = b"MCT1"
MOE_TRACE_STEP_BYTES = 48 * 10 * 2 + 48 * 10 * 2 + 48 * 2560 * 2  # 247,680 B


def load_prompts(prompts_file: str | None, max_prompts: int) -> list[dict]:
    items: list[dict] = []
    if prompts_file:
        with open(prompts_file, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                if line.startswith("{"):
                    obj = json.loads(line)
                    items.append({"id": obj.get("id", f"p{idx}"), "prompt": obj["prompt"]})
                else:
                    items.append({"id": f"p{idx}", "prompt": line})
                if len(items) >= max_prompts:
                    break
    else:
        for k, v in PROMPTS.items():
            items.append({"id": k, "prompt": v})
            if len(items) >= max_prompts:
                break
    return items


def build_server_args(args: argparse.Namespace, port: int) -> list[str]:
    cmd = [
        args.server,
        "-m", args.model,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(args.n_ctx),
        "-b", str(args.n_batch),
        "-ub", str(args.n_ubatch),
        "-np", "1",
        "-ngl", str(args.n_gpu_layers),
        "-fa", "on",
        "-t", str(args.threads),
        "-lv", "4",
        "-cmoe",
        "--moe-cache-mib", str(args.moe_cache_mib),
        "--moe-cache-cpu-share", f"{args.cpu_share:g}",
    ]
    if args.ple:
        cmd.extend(["--ple", args.ple])
    if args.mtp_depth > 0:
        cmd.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.mtp_depth)])
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect bounded Qwen4 expert routing traces via bel-server.")
    ap.add_argument("--server", default=DEFAULT_SERVER)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--meta-dir", default=DEFAULT_META_DIR)
    ap.add_argument("--ple", default=None)
    ap.add_argument("--prompts-file", default=None, help="JSONL ({prompt}) or line-delimited prompt corpus")
    ap.add_argument("--max-prompts", type=int, default=3)
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--n-ctx", type=int, default=4096)
    ap.add_argument("--n-batch", type=int, default=512)
    ap.add_argument("--n-ubatch", type=int, default=512)
    ap.add_argument("--n-gpu-layers", type=int, default=99)
    ap.add_argument("--moe-cache-mib", type=int, default=4096)
    ap.add_argument("--cpu-share", type=float, default=0.0)
    ap.add_argument("--mtp-depth", type=int, default=0, help="Optional native MTP depth (0 disables)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--collect-hidden", action="store_true", help="Also set MOE_ORACLE_TRACE when doorbell path is active")
    ap.add_argument("--out-dir", default="/tmp/qwen4_trace_sample")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.dry_run:
        issues = check_downloads_ready(args.model, args.meta_dir)
        if issues:
            for item in issues:
                print(f"ERROR: {item}", file=sys.stderr)
            return 2

    os.makedirs(args.out_dir, exist_ok=True)
    port = free_port()
    cmd = build_server_args(args, port)
    mct_path = os.path.join(args.out_dir, "routing.mct1")
    oracle_path = os.path.join(args.out_dir, "oracle_steps.bin")
    log_path = os.path.join(args.out_dir, "collect.log")
    prompts = load_prompts(args.prompts_file, args.max_prompts)

    if args.dry_run:
        print(json.dumps({
            "cmd": cmd,
            "env": {
                "LLAMA_MOE_CACHE_TRACE": mct_path,
                "MOE_ORACLE_TRACE": oracle_path if args.collect_hidden else None,
            },
            "prompts": len(prompts),
            "n_predict": args.n_predict,
        }, indent=2))
        return 0

    env = dict(os.environ)
    env["LLAMA_MOE_CACHE_TRACE"] = mct_path
    if args.collect_hidden:
        env["MOE_ORACLE_TRACE"] = oracle_path

    records = []
    with open(log_path, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.time() + 300
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"bel-server exited early ({proc.returncode}), see {log_path}")
                try:
                    if http_json(port, "/health", timeout=5).get("status") == "ok":
                        break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(1.0)
            else:
                raise TimeoutError("bel-server health check timed out")

            for idx, item in enumerate(prompts):
                payload = {
                    "prompt": item["prompt"],
                    "n_predict": args.n_predict,
                    "temperature": 0.0,
                    "top_k": 1,
                    "top_p": 1.0,
                    "seed": args.seed + idx,
                    "cache_prompt": False,
                }
                res = http_json(port, "/completion", payload=payload, timeout=600)
                t = res.get("timings", {})
                records.append({
                    "id": item["id"],
                    "prompt_n": t.get("prompt_n", 0),
                    "predicted_n": t.get("predicted_n", 0),
                    "predicted_ms": t.get("predicted_ms", 0.0),
                    "draft_n": t.get("draft_n", 0),
                    "draft_n_accepted": t.get("draft_n_accepted", 0),
                })
                print(f"Collected prompt '{item['id']}': predicted_n={t.get('predicted_n', 0)}")
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    meta = {
        "mct1_path": mct_path if os.path.isfile(mct_path) else None,
        "mct1_bytes": os.path.getsize(mct_path) if os.path.isfile(mct_path) else 0,
        "oracle_trace_path": oracle_path if os.path.isfile(oracle_path) else None,
        "oracle_steps": (os.path.getsize(oracle_path) // MOE_TRACE_STEP_BYTES) if os.path.isfile(oracle_path) else 0,
        "records": records,
    }
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)
    print(f"Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
