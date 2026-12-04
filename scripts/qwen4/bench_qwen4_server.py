#!/usr/bin/env python3
"""Benchmark Qwen4-35B-A3B on bel-server across expert offload, MoE cache, and native MTP."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

DEFAULT_SERVER = "/home/zyxciss/Betelgeuse/build/bin/bel-server"
DEFAULT_MODEL = "/home/zyxciss/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
DEFAULT_META_DIR = "/home/zyxciss/Models/Qwen4-35B-A3B-GGUF/.meta"

PROMPTS = {
    "code": (
        "<|im_start|>system\nYou are a careful systems programmer.<|im_end|>\n"
        "<|im_start|>user\nWrite a lock-free single-producer single-consumer ring buffer "
        "in C++20 with cache-line padding and acquire/release memory ordering, then trace "
        "why relaxed loads suffice for the producer's own tail index.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    ),
    "reasoning": (
        "<|im_start|>system\nSolve step by step cleanly.<|im_end|>\n"
        "<|im_start|>user\nA PCIe 4.0 x16 link sustains 24 GB/s DMA and single-channel DDR4 "
        "sustains 19.27 GB/s. If each token activates 520 MiB of weights with 65% GPU cache "
        "hit rate and 80% of misses execute on CPU while 20% upload over PCIe, derive the "
        "per-token memory time bound for both paths and identify the bottleneck.<|im_end|>\n"
        "<|im_start|>assistant\n"
    ),
    "prose": (
        "<|im_start|>system\nWrite clear, technical prose.<|im_end|>\n"
        "<|im_start|>user\nExplain the architectural trade-offs between hybrid linear "
        "attention layers and sparse top-k full-attention layers when scaling context windows "
        "toward one million tokens on consumer workstation hardware.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    ),
}


@dataclass(frozen=True)
class BenchConfig:
    name: str
    moe_cache_mib: int
    cpu_share: float
    cmoe: bool = False
    mtp_depth: int = 0
    ple_path: str | None = None


def build_matrix(ple_path: str | None = None) -> list[BenchConfig]:
    cfgs = [
        BenchConfig("cpu_offload_cmoe", moe_cache_mib=0, cpu_share=1.0, cmoe=True, ple_path=ple_path),
        BenchConfig("moe_cache_2048_gpu", moe_cache_mib=2048, cpu_share=0.0, ple_path=ple_path),
        BenchConfig("moe_cache_2048_share050", moe_cache_mib=2048, cpu_share=0.5, ple_path=ple_path),
        BenchConfig("moe_cache_2048_share085", moe_cache_mib=2048, cpu_share=0.85, ple_path=ple_path),
        BenchConfig("moe_cache_2048_share100", moe_cache_mib=2048, cpu_share=1.0, ple_path=ple_path),
        BenchConfig("moe_cache_4096_gpu", moe_cache_mib=4096, cpu_share=0.0, ple_path=ple_path),
        BenchConfig("moe_cache_6144_gpu", moe_cache_mib=6144, cpu_share=0.0, ple_path=ple_path),
        BenchConfig("moe_cache_8192_gpu", moe_cache_mib=8192, cpu_share=0.0, ple_path=ple_path),
        BenchConfig("mtp_d1_cache6144", moe_cache_mib=6144, cpu_share=0.0, mtp_depth=1, ple_path=ple_path),
        BenchConfig("mtp_d2_cache6144", moe_cache_mib=6144, cpu_share=0.0, mtp_depth=2, ple_path=ple_path),
        BenchConfig("mtp_d3_cache6144", moe_cache_mib=6144, cpu_share=0.0, mtp_depth=3, ple_path=ple_path),
        BenchConfig("mtp_d4_cache6144", moe_cache_mib=6144, cpu_share=0.0, mtp_depth=4, ple_path=ple_path),
    ]
    return cfgs


def check_downloads_ready(model_path: str, meta_dir: str) -> list[str]:
    missing: list[str] = []
    if not os.path.isfile(model_path):
        missing.append(f"missing model file: {model_path}")
    split2 = model_path.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf")
    if not os.path.isfile(split2) or os.path.isfile(split2 + ".aria2"):
        missing.append(f"engram split incomplete or active .aria2 present: {split2}")
    if os.path.isdir(meta_dir):
        ok1 = os.path.join(meta_dir, "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf.ok")
        ok2 = os.path.join(meta_dir, "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf.ok")
        if not os.path.isfile(ok1):
            missing.append(f"missing checksum marker: {ok1}")
        if not os.path.isfile(ok2):
            missing.append(f"missing checksum marker: {ok2}")
    return missing


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def server_cmd(args: argparse.Namespace, cfg: BenchConfig, port: int) -> list[str]:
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
        "-ctk", args.type_k,
        "-ctv", args.type_v,
        "-t", str(args.threads),
        "--cache-ram", "0",
        "-lv", "4",
        "--metrics",
    ]
    if cfg.ple_path:
        cmd.extend(["--ple", cfg.ple_path])
    if cfg.cmoe:
        cmd.append("-cmoe")
    else:
        cmd.extend(["-cmoe", "--moe-cache-mib", str(cfg.moe_cache_mib), "--moe-cache-cpu-share", f"{cfg.cpu_share:g}"])
    if cfg.mtp_depth > 0:
        cmd.extend([
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(cfg.mtp_depth),
            "--spec-draft-p-min", str(args.mtp_p_min),
        ])
    return cmd


def http_json(port: int, path: str, payload: dict | None = None, timeout: int = 600) -> dict | str:
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw) if raw.lstrip().startswith("{") else raw


def parse_server_log(text: str) -> dict:
    moe_cache = []
    for m in re.finditer(
        r"llama_moe_cache:\s*(ubatch [^:]+):\s*hits = (\d+), misses = (\d+) \((\d+) on the CPU\), hit rate = ([\d.]+)%, uploaded = ([\d.]+) MiB",
        text,
    ):
        moe_cache.append({
            "bucket": m.group(1),
            "hits": int(m.group(2)),
            "misses": int(m.group(3)),
            "cpu_misses": int(m.group(4)),
            "hit_rate_pct": float(m.group(5)),
            "uploaded_mib": float(m.group(6)),
        })
    draft_accept = []
    for m in re.finditer(r"draft acceptance.*|accepted\s*=\s*\d+/\d+.*", text):
        draft_accept.append(m.group(0).strip())
    prof_lines = [line for line in text.splitlines() if "MOE_PROF" in line or "moe_prof" in line]
    return {"moe_cache": moe_cache, "draft_lines": draft_accept[-8:], "moe_prof_lines": prof_lines[-16:]}


def read_proc_rss_mib(pid: int) -> float | None:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def read_gpu_mem_mib() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0])
    except Exception:
        return None


def run_config(args: argparse.Namespace, cfg: BenchConfig) -> dict:
    port = free_port()
    cmd = server_cmd(args, cfg, port)
    out_base = os.path.join(args.out, cfg.name)
    os.makedirs(args.out, exist_ok=True)
    log_path = out_base + ".log"

    if args.dry_run:
        return {"name": cfg.name, "cmd": cmd}

    env = dict(os.environ)
    env["MOE_PROF"] = "1"
    if args.trace_cache:
        env["LLAMA_MOE_CACHE_TRACE"] = out_base + ".mct1"

    runs = []
    peak_rss_mib = None
    peak_vram_mib = None
    with open(log_path, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.time() + args.startup_timeout
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"{cfg.name}: bel-server exited early ({proc.returncode}), see {log_path}")
                try:
                    health = http_json(port, "/health", timeout=5)
                    if isinstance(health, dict) and health.get("status") == "ok":
                        break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(1.0)
            else:
                raise TimeoutError(f"{cfg.name}: bel-server health check timed out")

            if args.warmup_tokens > 0:
                warm_payload = {
                    "prompt": PROMPTS[args.prompts[0]],
                    "n_predict": args.warmup_tokens,
                    "temperature": 0.0,
                    "top_k": 1,
                    "top_p": 1.0,
                    "seed": args.seed,
                    "cache_prompt": False,
                }
                http_json(port, "/completion", payload=warm_payload, timeout=600)

            for pname in args.prompts:
                payload = {
                    "prompt": PROMPTS[pname],
                    "n_predict": args.n_predict,
                    "temperature": 0.0,
                    "top_k": 1,
                    "top_p": 1.0,
                    "seed": args.seed,
                    "cache_prompt": False,
                    "ignore_eos": False,
                }
                res = http_json(port, "/completion", payload=payload, timeout=600)
                t = res.get("timings", {})
                runs.append({
                    "prompt_kind": pname,
                    "prompt_n": t.get("prompt_n", 0),
                    "prompt_ms": t.get("prompt_ms", 0.0),
                    "predicted_n": t.get("predicted_n", 0),
                    "predicted_ms": t.get("predicted_ms", 0.0),
                    "predicted_per_second": t.get("predicted_per_second", 0.0),
                    "draft_n": t.get("draft_n", 0),
                    "draft_n_accepted": t.get("draft_n_accepted", 0),
                    "text_head": res.get("content", "")[:120],
                })
                rss = read_proc_rss_mib(proc.pid)
                if rss is not None:
                    peak_rss_mib = max(peak_rss_mib or 0.0, rss)
                vram = read_gpu_mem_mib()
                if vram is not None:
                    peak_vram_mib = max(peak_vram_mib or 0.0, vram)

            metrics_txt = http_json(port, "/metrics", timeout=10)
            if isinstance(metrics_txt, str):
                with open(out_base + ".metrics.txt", "w", encoding="utf-8") as mf:
                    mf.write(metrics_txt)
        finally:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    log_txt = open(log_path, "r", encoding="utf-8", errors="replace").read()
    tot_tok = sum(r["predicted_n"] for r in runs)
    tot_ms = sum(r["predicted_ms"] for r in runs)
    tot_draft = sum(r.get("draft_n", 0) for r in runs)
    tot_acc = sum(r.get("draft_n_accepted", 0) for r in runs)
    return {
        "name": cfg.name,
        "cmd": cmd,
        "committed_tokens": tot_tok,
        "committed_ms": tot_ms,
        "committed_tok_per_s": (1000.0 * tot_tok / tot_ms) if tot_ms > 0 else 0.0,
        "mtp_accept_rate": (tot_acc / tot_draft) if tot_draft > 0 else None,
        "peak_rss_mib": peak_rss_mib,
        "peak_vram_mib": peak_vram_mib,
        "runs": runs,
        "parsed_log": parse_server_log(log_txt),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Qwen4-35B-A3B via bel-server.")
    ap.add_argument("--server", default=DEFAULT_SERVER)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--meta-dir", default=DEFAULT_META_DIR)
    ap.add_argument("--ple", default=None, help="Optional explicit --ple path for engram shard")
    ap.add_argument("--out", default="/tmp/qwen4_phase_q1_bench")
    ap.add_argument("--n-ctx", type=int, default=4096)
    ap.add_argument("--n-batch", type=int, default=512)
    ap.add_argument("--n-ubatch", type=int, default=512)
    ap.add_argument("--n-gpu-layers", type=int, default=99)
    ap.add_argument("--type-k", default="f16")
    ap.add_argument("--type-v", default="f16")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--n-predict", type=int, default=128)
    ap.add_argument("--warmup-tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mtp-p-min", type=float, default=0.0)
    ap.add_argument("--startup-timeout", type=int, default=300)
    ap.add_argument("--prompts", nargs="+", default=["code", "reasoning", "prose"], choices=list(PROMPTS))
    ap.add_argument("--configs", nargs="*", default=None, help="Optional subset of config names")
    ap.add_argument("--trace-cache", action="store_true", help="Also write MCT1 cache traces")
    ap.add_argument("--skip-download-check", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.dry_run and not args.skip_download_check:
        issues = check_downloads_ready(args.model, args.meta_dir)
        if issues:
            for item in issues:
                print(f"ERROR: {item}", file=sys.stderr)
            return 2

    cfgs = build_matrix(args.ple)
    if args.configs:
        want = set(args.configs)
        cfgs = [c for c in cfgs if c.name in want]

    results = []
    for cfg in cfgs:
        print(f"==> Running {cfg.name}")
        r = run_config(args, cfg)
        results.append(r)
        if not args.dry_run:
            print(f"    {cfg.name}: {r['committed_tok_per_s']:.2f} committed tok/s (tokens={r['committed_tokens']})")

    os.makedirs(args.out, exist_ok=True)
    summary_path = os.path.join(args.out, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
