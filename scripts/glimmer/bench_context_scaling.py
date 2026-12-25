#!/usr/bin/env python3
"""Phase 8 populated context-scaling and needle retrieval benchmark for Muse Glimmer 1.5."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 240.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"bel-server exited rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("health timeout")


def post_comp(port: int, prompt: str, n_predict: int = 32, timeout: float = 900.0) -> dict:
    payload = {
        "prompt": prompt,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
        "n_predict": n_predict,
        "cache_prompt": False,
        "ignore_eos": True,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def make_needle_prompt(target_tokens_approx: int, needle: str = "739412", needle_pos_frac: float = 0.35) -> str:
    # ~100 chars per filler line (~20-24 tokens/line) using coherent technical prose.
    unit = (
        "The scheduler batches queued tokens into contiguous segments while preserving strict causal dependencies "
        "across attention windows and checking memory headroom prior to allocating temporary scratch buffers.\n"
    )
    n_lines = max(4, int(target_tokens_approx / 31.0))
    needle_line = max(1, min(n_lines - 1, int(n_lines * needle_pos_frac)))
    lines = []
    for i in range(n_lines):
        if i == needle_line:
            lines.append(f"IMPORTANT RECORD: The verification passkey code for archive sector nine is {needle}. Remember this exact number.\n")
        else:
            lines.append(f"[sec {i:05d}] " + unit)
    lines.append("\nQuestion: What is the exact verification passkey code for archive sector nine mentioned above? Answer with only the digits:")
    return "".join(lines)


def sample_mem(pid: int) -> dict:
    d = {}
    try:
        st = Path(f"/proc/{pid}/status").read_text()
        for k in ("VmRSS", "RssAnon", "RssFile", "VmSwap"):
            m = re.search(rf"^{k}:\s+(\d+)\s+kB", st, re.M)
            if m:
                d[k] = round(int(m.group(1)) / 1024.0, 2)
    except Exception:
        pass
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"], text=True).strip()
        u, fr = [int(x.strip()) for x in out.split(",")]
        d["vram_used_mib"] = u
        d["vram_free_mib"] = fr
    except Exception:
        pass
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build-glimmer/bin/bel-server")
    ap.add_argument("--model", default=str(Path.home() / "Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf"))
    ap.add_argument("--ngl", type=int, default=43)
    ap.add_argument("--kv-type", default="q4_0", choices=("f16", "q8_0", "q4_0"))
    ap.add_argument("--contexts", default="2048,4096,16384,32768,65536")
    ap.add_argument("--n-predict", type=int, default=24)
    ap.add_argument("--port", type=int, default=18310)
    ap.add_argument("--out", type=Path, default=Path("research/glimmer/context_scaling.json"))
    ap.add_argument("--log-dir", type=Path, default=Path.home() / "archive/fluxaeros-preserved-20261225/glimmer-g01/logs/scaling")
    args = ap.parse_args()

    args.log_dir.mkdir(parents=True, exist_ok=True)
    ctxs = [int(x) for x in args.contexts.split(",") if x.strip()]
    max_ctx = max(ctxs) + 512
    results = []

    for c_req in ctxs:
        needle = f"{730000 + c_req % 9973}"
        prompt = make_needle_prompt(int(c_req * 0.90), needle=needle, needle_pos_frac=0.35)
        log_p = args.log_dir / f"ctx_{c_req}_{args.kv_type}_ngl{args.ngl}.log"
        # Use fixed ctx=c_req+256 so each point reflects exact KV allocation for that length (no empty 1M).
        c_alloc = c_req + 256
        cmd = [
            args.bin, "-m", args.model,
            "--host", "127.0.0.1", "--port", str(args.port),
            "--no-webui", "--no-warmup", "-t", "6", "-np", "1",
            "-c", str(c_alloc), "-b", "512", "-ub", "512",
            "-ngl", str(args.ngl), "-ctk", args.kv_type, "-ctv", args.kv_type, "-fa", "on",
            "-ot", r"^token_embd\.weight=CPU",
            "-lv", "3",
        ]
        # Note: if VRAM shrinks with larger KV, allow explicit override via lower ngl if needed.
        with open(log_p, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            try:
                wait_health(args.port, proc, timeout=180.0)
                m_idle = sample_mem(proc.pid)
                t0 = time.monotonic()
                resp = post_comp(args.port, prompt, n_predict=args.n_predict)
                dt = time.monotonic() - t0
                m_post = sample_mem(proc.pid)
                tm = resp.get("timings", {})
                txt = resp.get("content", "")
                hit = needle in txt
                rec = {
                    "target_ctx": c_req,
                    "alloc_ctx": c_alloc,
                    "kv_type": args.kv_type,
                    "ngl": args.ngl,
                    "status": "ok",
                    "prompt_n": tm.get("prompt_n", 0),
                    "prompt_per_second": round(tm.get("prompt_per_second", 0.0), 3),
                    "predicted_n": tm.get("predicted_n", 0),
                    "predicted_per_second": round(tm.get("predicted_per_second", 0.0), 3),
                    "wall_s": round(dt, 2),
                    "needle_expected": needle,
                    "needle_hit": hit,
                    "content_preview": txt[:80],
                    "mem_idle": m_idle,
                    "mem_post": m_post,
                }
                print(f"ctx={c_req:7d} pop={rec['prompt_n']:6d} pp={rec['prompt_per_second']:7.2f} tg={rec['predicted_per_second']:5.2f} needle={hit} vram={m_post.get('vram_used_mib')} rss={m_post.get('VmRSS')} anon={m_post.get('RssAnon')}", flush=True)
            except Exception as e:
                rec = {"target_ctx": c_req, "alloc_ctx": c_alloc, "kv_type": args.kv_type, "ngl": args.ngl, "status": "failed", "error": str(e)}
                print(f"ctx={c_req:7d} FAILED: {e}", flush=True)
            finally:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGTERM)
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
        results.append(rec)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"kv_type": args.kv_type, "ngl": args.ngl, "results": results}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
