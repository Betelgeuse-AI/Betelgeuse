#!/usr/bin/env python3
"""N19 parity and long-context prefill benchmark harness for bel-server."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests

MODEL = str(Path.home() / "Models/NemoChonk-Nano-95B-A7B.gguf")
NSS = str(Path.home() / "bench/n10c/nemochonk_experts.nss")
BIN = str(Path.home() / "Betelgeuse/build-nemo/bin/bel-server")


def read_nvme_sectors():
    # /sys/class/block/nvme0n1/stat field 3 (index 2) is read sectors (512B)
    try:
        parts = Path("/sys/class/block/nvme0n1/stat").read_text().split()
        return int(parts[2]) * 512, int(parts[6]) * 512
    except Exception:
        return 0, 0


def build_diverse_text(target_tokens_approx: int) -> str:
    # Diverse, non-repetitive synthetic technical prose + code + numbers
    domains = [
        "distributed consensus protocols, Raft leader election timeouts, log compaction snapshots, and Byzantine fault bounds",
        "GPU memory hierarchies, SM86 Tensor Core wmma fragments, L2 cache residency lines, and PCIe Gen4 DMA ring buffers",
        "hybrid recurrent-attention architectures combining gated delta rules, Householder reflections, and lightning indexers",
        "storage engines using Linux io_uring SQE/CQE rings, O_DIRECT 4K-aligned slab allocation, and NVMe queue depth scaling",
        "compiler optimization passes including polyhedral loop tiling, vector register pressure analysis, and profile-guided inlining",
        "cryptographic primitives, Elliptic curve Diffie-Hellman key agreement, AES-GCM authenticated encryption, and Merkle proofs",
    ]
    cities = ["Zurich", "Kyoto", "Montreal", "Oslo", "Munich", "Edinburgh", "Singapore", "Helsinki", "Austin", "Warsaw"]
    out = []
    # Embed a deterministic needle at ~37% depth for later retrieval checks
    n_paras = max(4, int(target_tokens_approx / 42) + 8)
    needle_idx = max(1, int(n_paras * 0.37))
    for i in range(n_paras):
        d = domains[i % len(domains)]
        c = cities[(i * 7 + 3) % len(cities)]
        p = (
            f"[Section {i:04d} | site={c} | rev={(i*97+13)%997}] "
            f"Telemetry batch {i} reviewed {d}. "
            f"Node {(i*13)%64} recorded latency {(i*37+11)%250}.{i%9} ms, "
            f"throughput {100 + (i*53)%900} units/s, checksum {(i*2654435761) & 0xffff:04x}. "
        )
        if i == needle_idx:
            p += "AUTHORITATIVE RECORD: The calibration passphrase for sector Cobalt-19 is AMBER-QUASAR-7391. "
        out.append(p)
    out.append("\nSummarize the key calibration passphrase recorded above.")
    return "\n".join(out)


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 180.0):
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("server health check timed out")


def run_server(port: int, ctx: int, batch: int, ubatch: int, moe_mib: int, env_extra: dict, log_path: Path):
    env = os.environ.copy()
    env.setdefault("BEL_NEMO_NSS", NSS)
    env.setdefault("BEL_NEMO_VICTIM_MIB", "4096")
    env.setdefault("BEL_NEMO_BF16_WINDOW", "1")
    env.setdefault("BEL_NEMO_BF16_DENSE", "1")
    env.setdefault("BEL_NEMO_SINGLE_PASS", "1")
    env.setdefault("BEL_NEMO_SHADOW", "1")
    env.setdefault("BEL_NEMO_PRESSURE", "2")
    env.setdefault("BEL_NEMO_EARLY_ROUTE", "1")
    env.setdefault("BEL_PHASE_PREFILL", "0")
    env.update(env_extra)
    cmd = [
        BIN, "-m", MODEL, "-ngl", "99", "--cpu-moe",
        "-ot", "token_embd.weight=CPU",
        "--moe-cache-mib", str(moe_mib),
        "-c", str(ctx), "-b", str(batch), "-ub", str(ubatch),
        "-np", "1", "-t", "6", "--no-webui", "--no-warmup",
        "--ctx-checkpoints", "0",
        "--port", str(port),
    ]
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    return proc, log_f


def stop_server(proc, log_f):
    if proc and proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if log_f:
        log_f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18391)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ubatch", type=int, default=2048)
    ap.add_argument("--moe-mib", type=int, default=3072)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--gen", type=int, default=16)
    ap.add_argument("--lp", type=int, default=1)
    ap.add_argument("--lp-min", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=65536)
    ap.add_argument("--slab", type=int, default=64)
    ap.add_argument("--tile", type=int, default=2048)
    ap.add_argument("--log", type=str, default="/tmp/n19_srv.log")
    ap.add_argument("--victim-mib", type=str, default="4096")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--ignore-eos", action="store_true")
    args = ap.parse_args()

    extra = {
        "BEL_NEMO_LAYER_PREFILL": str(args.lp),
        "BEL_NEMO_PF_MIN": str(args.lp_min),
        "BEL_NEMO_PF_CHUNK": str(args.chunk),
        "BEL_NEMO_PF_SLAB": str(args.slab),
        "BEL_NEMO_PF_TILE": str(args.tile),
        "BEL_NEMO_VICTIM_MIB": args.victim_mib,
    }
    if args.lp:
        extra["BEL_PREFILL_MIN_TOKENS"] = str(max(args.tokens * 2, 1048576))
    log_path = Path(args.log)
    proc, log_f = run_server(args.port, args.ctx, args.batch, args.ubatch, args.moe_mib, extra, log_path)
    try:
        wait_health(args.port, proc)
        text = build_diverse_text(args.tokens + 200)
        q_suffix = "\n\nQuestion: What is the exact calibration passphrase for sector Cobalt-19 recorded above? Answer with only the passphrase."
        q_toks = requests.post(f"http://127.0.0.1:{args.port}/tokenize", json={"content": q_suffix, "add_special": False}, timeout=120).json()["tokens"]
        toks = requests.post(f"http://127.0.0.1:{args.port}/tokenize", json={"content": text, "add_special": False}, timeout=120).json()["tokens"]
        toks = toks[:max(1, args.tokens - len(q_toks))] + q_toks
        r0, w0 = read_nvme_sectors()
        t0 = time.monotonic()
        resp = requests.post(
            f"http://127.0.0.1:{args.port}/completion",
            json={
                "prompt": toks,
                "n_predict": args.gen,
                "temperature": 0.0,
                "cache_prompt": False,
                "ignore_eos": args.ignore_eos,
            },
            timeout=1800,
        )
        wall = time.monotonic() - t0
        r1, w1 = read_nvme_sectors()
        resp.raise_for_status()
        data = resp.json()
        tim = data.get("timings", {})
        res = {
            "prompt_n": tim.get("prompt_n"),
            "prompt_ms": tim.get("prompt_ms"),
            "prompt_per_second": tim.get("prompt_per_second"),
            "predicted_n": tim.get("predicted_n"),
            "predicted_ms": tim.get("predicted_ms"),
            "predicted_per_second": tim.get("predicted_per_second"),
            "wall_s": round(wall, 3),
            "nvme_read_gb": round((r1 - r0) / 1e9, 3),
            "nvme_write_gb": round((w1 - w0) / 1e9, 3),
            "content": data.get("content", "")[:200],
        }
        print(json.dumps(res, indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=2))
    finally:
        stop_server(proc, log_f)
    # Print nemo-prefill lines from log
    for line in log_path.read_text(errors="replace").splitlines():
        if "nemo-prefill:" in line or "error" in line.lower() or "VRAM" in line:
            print("LOG:", line)


if __name__ == "__main__":
    main()
