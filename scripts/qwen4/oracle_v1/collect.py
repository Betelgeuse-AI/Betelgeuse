#!/usr/bin/env python3
"""Standalone resumable Q4T1 trace collector for Qwen4-35B-A3B under GPU lock protection."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .corpus import collect_existing_prompt_keys, iter_prompts
from .gpu_lock import GpuLock, default_qwen4_oracle_dir
from .trace_format import (
    compress_q4t1_zst,
    discover_q4t1_paths,
    inspect_q4t1,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SERVER = REPO_ROOT / "build" / "bin" / "bel-server"
DEFAULT_MODEL = Path("/home/zyxciss/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
DEFAULT_PLE = Path("/home/zyxciss/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_health(port: int, proc: subprocess.Popen, log_path: Path, timeout_sec: float = 300.0) -> None:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() - t0 < timeout_sec:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-1200:] if log_path.exists() else ""
            raise RuntimeError(f"bel-server exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise TimeoutError(f"bel-server health check timed out (see {log_path})")


def post_completion(port: int, prompt: str, n_predict: int, temperature: float, seed: int) -> dict:
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temperature,
        "top_k": 40 if temperature > 0 else 1,
        "top_p": 0.95 if temperature > 0 else 1.0,
        "seed": seed,
        "stream": False,
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.load(resp)


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=20)
    except Exception:
        proc.kill()
        proc.wait(timeout=5)


def collect_split(
    split: str,
    target_records: int,
    shard_records: int,
    data_dir: Path,
    server_bin: Path,
    model_path: Path,
    ple_path: Path,
    profile: str = "config_b",
    mtp_depth: int = 2,
    mtp_depths: tuple[int, ...] | None = None,
    mtp_p_min: float = 0.0,
    tap_stride: int = 1,
    compress: bool = True,
    max_tokens_per_prompt: int = 96,
    temperature: float = 0.0,
    seed: int = 42,
    n_ctx: int = 4096,
    threads: int = 6,
    min_free_gib: float = 8.0,
    trace_prefill: bool = False,
) -> dict:
    """Resumable atomic shard collector capturing decode, verify, and MTP trajectories."""
    split_dir = data_dir / f"shards_{split}"
    split_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = split_dir / "manifest.json"
    existing_paths = discover_q4t1_paths(split_dir)

    existing_records = 0
    shards_meta = []
    for p in existing_paths:
        info = inspect_q4t1(p)
        if info.valid:
            existing_records += info.n_records
            shards_meta.append({"file": p.name, "records": info.n_records, "bytes": info.file_bytes})

    print(f"[collect] split={split} existing={existing_records}/{target_records} records")
    if existing_records >= target_records:
        manifest = {"split": split, "total_records": existing_records, "shards": shards_meta}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    seen_ids, seen_hashes = collect_existing_prompt_keys(data_dir)
    prompt_iter = iter_prompts(split=split, seed=seed, exclude_hashes=seen_hashes)

    depths = tuple(mtp_depths) if mtp_depths else (mtp_depth,)
    shard_idx = len(existing_paths)
    with GpuLock(f"collect_{split}", lock_path=data_dir / ".gpu_resource.lock"):
        while existing_records < target_records:
            want = min(shard_records, target_records - existing_records)
            free_gib = shutil.disk_usage(split_dir).free / float(1024**3)
            if free_gib < min_free_gib:
                raise RuntimeError(f"Insufficient disk headroom ({free_gib:.1f} GiB < {min_free_gib:.1f} GiB)")

            cur_mtp_depth = int(depths[shard_idx % len(depths)])
            stem = f"{split}_{shard_idx:04d}_{profile}_mtp{cur_mtp_depth}"
            tmp_raw = split_dir / f"{stem}.q4t1.tmp"
            final_raw = split_dir / f"{stem}.q4t1"
            log_path = split_dir / f"{stem}.bel.log"
            sidecar_path = split_dir / f"{stem}.json"

            port = free_port()
            cmd = [
                str(server_bin),
                "-m", str(model_path),
                "--ple", str(ple_path),
                "--host", "127.0.0.1",
                "--port", str(port),
                "-c", str(n_ctx),
                "-b", "512",
                "-ub", "512",
                "-np", "1",
                "-ngl", "99",
                "-fa", "on",
                "-t", str(threads),
                "--cache-ram", "0",
                "--no-warmup",
                "-lv", "3",
            ]
            if profile == "config_b":
                cmd.extend([
                    "-ctk", "q4_0", "-ctv", "q4_0",
                    "--load-mode", "mmap", "--lazy-mode", "on",
                    "--n-cpu-moe", "25",
                    "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
                ])
            else:
                cmd.extend(["-ctk", "f16", "-ctv", "f16", "-cmoe", "--moe-cache-mib", "6144", "--moe-cache-cpu-share", "0"])

            if cur_mtp_depth > 0:
                cmd.extend([
                    "--spec-type", "draft-mtp",
                    "--spec-draft-n-max", str(cur_mtp_depth),
                    "--spec-draft-p-min", str(mtp_p_min),
                ])

            env = dict(os.environ)
            env.pop("BEL_OP_PROF", None)
            env["BEL_QWEN4_TRACE"] = str(tmp_raw)
            env["BEL_QWEN4_TRACE_STRIDE"] = str(tap_stride)
            env["BEL_QWEN4_TRACE_PREFILL"] = "1" if trace_prefill else "0"

            prompts_log = []
            proc = None
            with open(log_path, "w", encoding="utf-8") as lf:
                proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
                try:
                    wait_health(port, proc, log_path)
                    while True:
                        if tmp_raw.exists():
                            cur_inf = inspect_q4t1(tmp_raw)
                            if cur_inf.n_records >= want:
                                break
                        ps = next(prompt_iter)
                        if ps.prompt_id in seen_ids or ps.prompt_sha256 in seen_hashes:
                            continue
                        n_pred = min(max_tokens_per_prompt, max(16, want - (inspect_q4t1(tmp_raw).n_records if tmp_raw.exists() else 0)))
                        res = post_completion(port, ps.text, n_pred, temperature, seed + shard_idx)
                        seen_ids.add(ps.prompt_id)
                        seen_hashes.add(ps.prompt_sha256)
                        t = res.get("timings", {})
                        prompts_log.append({
                            "prompt_id": ps.prompt_id,
                            "domain": ps.domain,
                            "prompt_sha256": ps.prompt_sha256,
                            "predicted_n": t.get("predicted_n", 0),
                            "draft_n": t.get("draft_n", 0),
                            "draft_n_accepted": t.get("draft_n_accepted", 0),
                        })
                finally:
                    stop_server(proc)

            info = inspect_q4t1(tmp_raw)
            if not info.valid:
                raise RuntimeError(f"Collected invalid shard {tmp_raw}: {info.error}")

            tmp_raw.replace(final_raw)
            committed = compress_q4t1_zst(final_raw) if compress else final_raw
            final_info = inspect_q4t1(committed)
            sidecar = {
                "file": committed.name,
                "sha256": sha256_file(committed),
                "trace_info": final_info.to_dict(),
                "profile": profile,
                "mtp_depth": cur_mtp_depth,
                "prompts": prompts_log,
            }
            sidecar_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
            existing_records += final_info.n_records
            shards_meta.append({"file": committed.name, "records": final_info.n_records, "sha256": sidecar["sha256"]})
            shard_idx += 1
            manifest = {"split": split, "total_records": existing_records, "shards": shards_meta}
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"[collect] committed {committed.name} ({final_info.n_records} recs, {final_info.file_bytes / 1e6:.2f} MB)")

    return {"split": split, "total_records": existing_records, "shards": shards_meta}


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone resumable Qwen4 Q4T1 trace collector.")
    ap.add_argument("--split", choices=("train", "eval", "sealed"), default="train")
    ap.add_argument("--target-records", type=int, default=2000)
    ap.add_argument("--shard-records", type=int, default=1000)
    ap.add_argument("--data-dir", type=Path, default=default_qwen4_oracle_dir())
    ap.add_argument("--server", type=Path, default=DEFAULT_SERVER)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--ple", type=Path, default=DEFAULT_PLE)
    ap.add_argument("--profile", choices=("config_b", "cache_6144"), default="config_b")
    ap.add_argument("--mtp-depth", type=int, default=2, help="0 disables MTP; >0 captures MTP blk.40 + verify branches")
    ap.add_argument("--mtp-depths", default="", help="Comma-separated MTP depths cycled per shard, e.g. '0,2'")
    ap.add_argument("--mtp-p-min", type=float, default=0.0)
    ap.add_argument("--tap-stride", type=int, choices=(1, 2, 4), default=1)
    ap.add_argument("--compress", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-tokens-per-prompt", type=int, default=96)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--trace-prefill", action="store_true")
    args = ap.parse_args()

    out = collect_split(
        split=args.split,
        target_records=args.target_records,
        shard_records=args.shard_records,
        data_dir=args.data_dir,
        server_bin=args.server,
        model_path=args.model,
        ple_path=args.ple,
        profile=args.profile,
        mtp_depth=args.mtp_depth,
        mtp_depths=tuple(int(x) for x in args.mtp_depths.split(",") if x.strip()) if args.mtp_depths.strip() else None,
        mtp_p_min=args.mtp_p_min,
        tap_stride=args.tap_stride,
        compress=args.compress,
        max_tokens_per_prompt=args.max_tokens_per_prompt,
        temperature=args.temperature,
        seed=args.seed,
        n_ctx=args.n_ctx,
        threads=args.threads,
        trace_prefill=args.trace_prefill,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
