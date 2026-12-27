#!/usr/bin/env python3
"""N21 BasinKV performance recovery benchmark harness."""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent))
import n19_prefill_test as n19

REUSE_PATH = str(Path.home() / "bench/n11/fit.bin")


def build_prompt_tokens(port: int, target_tokens: int, mode: str = "needle") -> list[int]:
    text = n19.build_diverse_text(target_tokens + 400)
    if mode == "needle":
        q_suffix = (
            "\n\nQuestion: What is the exact calibration passphrase for sector Cobalt-19 "
            "recorded above? Answer with only the passphrase."
        )
    elif mode == "analysis":
        q_suffix = (
            "\n\nTask: Write a detailed engineering postmortem analyzing the latency anomalies, "
            "consensus timeouts, GPU memory bottlenecks, storage engine queue depths, compiler "
            "optimizations, and cryptographic verification overheads described across the telemetry "
            "batches above. Include concrete architectural recommendations, failure modes, and "
            "capacity formulas without repeating sections verbatim."
        )
    else:
        raise ValueError(f"unknown prompt mode: {mode}")

    q_toks = requests.post(
        f"http://127.0.0.1:{port}/tokenize",
        json={"content": q_suffix, "add_special": False},
        timeout=180,
    ).json()["tokens"]
    toks = requests.post(
        f"http://127.0.0.1:{port}/tokenize",
        json={"content": text, "add_special": False},
        timeout=180,
    ).json()["tokens"]
    return toks[: max(1, target_tokens - len(q_toks))] + q_toks


def analyze_profile(prof_path: Path) -> dict:
    if not prof_path.exists():
        return {}
    rows = []
    with open(prof_path, "r", errors="replace") as f:
        for line in f:
            line = line.strip().lstrip(",").rstrip(",")
            if not line.startswith("{\"il\":"):
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    if not rows:
        return {}

    # Group into tokens: each decode token has nt == 1 and 28 MoE layers (il=2..37)
    tokens = []
    cur = []
    prev_il = -1
    for r in rows:
        if r.get("nt") != 1:
            continue
        il = r["il"]
        if cur and il <= prev_il:
            tokens.append(cur)
            cur = []
        cur.append(r)
        prev_il = il
    if cur:
        tokens.append(cur)

    def summarize(slice_toks):
        if not slice_toks:
            return {}
        n = len(slice_toks)
        dem = sum(sum(x["read_b"] for x in t) for t in slice_toks) / 1e6 / n
        phys = sum(sum(x["phys_b"] for x in t) for t in slice_toks) / 1e6 / n
        h2d = sum(sum(x["h2d_b"] for x in t) for t in slice_toks) / 1e6 / n
        hits = sum(sum(x["hits"] for x in t) for t in slice_toks) / n
        misses = sum(sum(x["misses"] for x in t) for t in slice_toks) / n
        hh = sum(sum(x["host_hits"] for x in t) for t in slice_toks) / n
        sv = sum(sum(x["saves"] for x in t) for t in slice_toks) / n
        bet = sum(sum(x["between_us"] for x in t) for t in slice_toks) / 1000.0 / n
        d2h = sum(sum(x["d2h_sync_us"] for x in t) for t in slice_toks) / 1000.0 / n
        plan = sum(sum(x["plan_us"] for x in t) for t in slice_toks) / 1000.0 / n
        up = sum(sum(x["upload_us"] for x in t) for t in slice_toks) / 1000.0 / n
        # wait_before_us is cumulative: compute delta across slice
        w0 = slice_toks[0][0]["wait_before_us"]
        w1 = slice_toks[-1][-1]["wait_before_us"]
        wait = (w1 - w0) / 1000.0 / n
        maj = sum(sum(x["majflt"] for x in t) for t in slice_toks)
        g_used = slice_toks[-1][-1]["gpu_used"]
        h_used = slice_toks[-1][-1]["host_used"]
        return {
            "n_tok": n,
            "dem_mb_t": round(dem, 2),
            "phys_mb_t": round(phys, 2),
            "h2d_mb_t": round(h2d, 2),
            "gpu_hit_t": round(hits, 2),
            "miss_t": round(misses, 2),
            "host_hit_t": round(hh, 2),
            "ssd_miss_t": round(misses - hh, 2),
            "saves_t": round(sv, 2),
            "wait_ms_t": round(wait, 2),
            "bet_ms_t": round(bet, 2),
            "d2h_ms_t": round(d2h, 2),
            "plan_ms_t": round(plan, 2),
            "up_ms_t": round(up, 2),
            "majflt": maj,
            "end_gpu_used": g_used,
            "end_host_used": h_used,
        }

    # Build 64-tok rolling stats of dem_mb_t and ssd_miss_t
    buckets = []
    for i in range(0, len(tokens), 64):
        b = summarize(tokens[i:i + 64])
        b["range"] = f"{i}..{min(len(tokens), i + 64) - 1}"
        buckets.append(b)

    return {
        "n_decode_toks": len(tokens),
        "all": summarize(tokens),
        "first16": summarize(tokens[:16]),
        "first128": summarize(tokens[:128]),
        "tail": summarize(tokens[128:]) if len(tokens) > 128 else {},
        "last128": summarize(tokens[-128:]) if len(tokens) >= 128 else {},
        "buckets64": buckets,
    }


def poll_proc_mem(pid: int, stop_ev: threading.Event, out: dict):
    peak_rss_mib = 0.0
    peak_swap_mib = 0.0
    peak_anon_mib = 0.0
    peak_file_mib = 0.0
    while not stop_ev.is_set():
        try:
            txt = Path(f"/proc/{pid}/status").read_text()
            rss = swap = anon = fmem = 0.0
            for ln in txt.splitlines():
                if ln.startswith("VmRSS:"):
                    rss = int(ln.split()[1]) / 1024.0
                elif ln.startswith("VmSwap:"):
                    swap = int(ln.split()[1]) / 1024.0
                elif ln.startswith("RssAnon:"):
                    anon = int(ln.split()[1]) / 1024.0
                elif ln.startswith("RssFile:"):
                    fmem = int(ln.split()[1]) / 1024.0
            peak_rss_mib = max(peak_rss_mib, rss)
            peak_swap_mib = max(peak_swap_mib, swap)
            peak_anon_mib = max(peak_anon_mib, anon)
            peak_file_mib = max(peak_file_mib, fmem)
        except Exception:
            break
        stop_ev.wait(0.25)
    out["peak_rss_mib"] = round(peak_rss_mib, 1)
    out["peak_anon_mib"] = round(peak_anon_mib, 1)
    out["peak_file_mib"] = round(peak_file_mib, 1)
    out["peak_swap_mib"] = round(peak_swap_mib, 1)


def compute_window_tps(tok_times: list[float], i0: int, i1: int) -> float:
    if len(tok_times) <= i0 or i1 <= i0 + 1:
        return 0.0
    end = min(len(tok_times), i1) - 1
    if end <= i0:
        return 0.0
    dt = tok_times[end] - tok_times[i0]
    return round((end - i0) / dt, 2) if dt > 0 else 0.0


def run_once(args) -> dict:
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("BEL_NEMO_"):
            del env[k]

    env.update({
        "BEL_NEMO_SINGLE_PASS": "1",
        "BEL_NEMO_VICTIM_MIB": str(args.victim_mib),
        "BEL_NEMO_NO_SHADOW": "1",
        "BEL_NEMO_EARLY_ROUTE": "1",
        "BEL_NEMO_BF16_GEMV": "1",
        "BEL_NEMO_BF16_WINDOW": "1",
        "BEL_NEMO_BF16_DENSE": "1",
        "BEL_NEMO_NSS": n19.NSS,
        "BEL_PHASE_PREFILL": "0",
        "BEL_PREFILL_MIN_TOKENS": str(max(args.tokens * 2, 2097152)),
        "BEL_NEMO_LAYER_PREFILL": str(args.lp),
        "BEL_NEMO_PF_MIN": str(args.lp_min),
        "BEL_NEMO_PF_CHUNK": str(args.chunk),
        "BEL_NEMO_PF_SLAB": str(args.slab),
        "BEL_NEMO_PF_TILE": str(args.tile),
        "BEL_NEMO_BASINKV": str(args.basinkv),
    })
    if args.basinkv_ram_mib > 0:
        env["BEL_NEMO_BASINKV_RAM_MIB"] = str(args.basinkv_ram_mib)
    if args.basinkv_ssd:
        env["BEL_NEMO_BASINKV_SSD"] = args.basinkv_ssd
    if args.io_qd > 0:
        env["BEL_NEMO_PF_IO_QD"] = str(args.io_qd)
    if args.io_mb > 0:
        env["BEL_NEMO_PF_IO_MB"] = str(args.io_mb)
    if args.prof:
        env["BEL_NEMO_PF_PROF"] = "1"
    if args.wy:
        env["BEL_NEMO_PF_WY"] = str(args.wy)
    if args.profile_out:
        env["BEL_NEMO_PROFILE"] = args.profile_out

    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    if args.n15_prod:
        env.update({
            "BEL_NEMO_BF16_EXACT": "1",
            "BEL_NEMO_BF16_PROJECTIONS": "1",
            "BEL_NEMO_BF16_C42": "1",
            "BEL_NEMO_BF16_ROW7": "1",
            "BEL_NEMO_BF16_ROWOFF": "1",
            "BEL_NEMO_BF16_768": "1",
            "BEL_NEMO_ROUTER_BF16": "2",
            "BEL_NEMO_MXFP4_FAST": "0",
            "BEL_NEMO_ASYNC_EVENT": "1",
            "BEL_NEMO_SUBMIT_FIRST": "1",
            "BEL_NEMO_REUSE": REUSE_PATH,
            "BEL_NEMO_REUSE_GPU": "1",
            "BEL_NEMO_REUSE_THRESH": "95",
            "BEL_NEMO_NO_PF_RESERVE": "1",
            "BEL_NEMO_NSS_DEPTH": "10",
            "BEL_NEMO_SPLIT2": "1",
            "BEL_NEMO_HOST_SAMPLE": "0",
        })
        ot_args = ["-ot", "^blk[.][0-9]+[.](attn_(q|k|v|gate|output)|ffn_gate_inp)[.]weight$=CPU"]
    else:
        ot_args = []

    if args.extra_ot:
        # Combine comma-separated to avoid duplicate -ot warning
        if ot_args:
            ot_args[1] = ot_args[1] + "," + args.extra_ot
        else:
            ot_args = ["-ot", args.extra_ot]

    cmd = [
        n19.BIN, "-m", n19.MODEL, "-ngl", "99", "--cpu-moe",
        *ot_args,
        "--moe-cache-mib", str(args.moe_mib),
        "-c", str(args.ctx), "-b", str(args.batch), "-ub", str(args.ubatch),
        "-ctk", args.ctk, "-ctv", args.ctv,
        "-np", "1", "-t", "6", "--no-webui", "--no-warmup",
        "--ctx-checkpoints", "0",
        "--port", str(args.port),
    ]

    log_path = Path(args.log)
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    mem_stats = {}
    stop_ev = threading.Event()
    mem_thr = threading.Thread(target=poll_proc_mem, args=(proc.pid, stop_ev, mem_stats), daemon=True)
    mem_thr.start()
    res: dict = {"config": vars(args)}
    try:
        n19.wait_health(args.port, proc, timeout=240.0)
        toks = build_prompt_tokens(args.port, args.tokens, mode=args.prompt_mode)
        r0, w0 = n19.read_nvme_sectors()
        t0 = time.monotonic()
        resp = requests.post(
            f"http://127.0.0.1:{args.port}/completion",
            json={
                "prompt": toks,
                "n_predict": args.gen,
                "temperature": 0.0,
                "cache_prompt": False,
                "ignore_eos": args.ignore_eos,
                "stream": True,
            },
            stream=True,
            timeout=3600,
        )
        resp.raise_for_status()
        chunks = []
        tok_times = []
        tim = {}
        for line in resp.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            payload = json.loads(line[6:])
            now = time.monotonic()
            c = payload.get("content", "")
            if c:
                chunks.append(c)
                tok_times.append(now)
            if payload.get("stop"):
                tim = payload.get("timings", {})
        wall = time.monotonic() - t0
        r1, w1 = n19.read_nvme_sectors()
        content = "".join(chunks)

        # Rolling 64-tok throughput
        roll64 = []
        for i in range(0, len(tok_times), 64):
            if len(tok_times) - i >= 16:
                roll64.append(compute_window_tps(tok_times, i, i + 64))

        res.update({
            "prompt_n": tim.get("prompt_n"),
            "prompt_ms": tim.get("prompt_ms"),
            "http_pp_s": round(tim.get("prompt_per_second") or 0.0, 2),
            "predicted_n": tim.get("predicted_n"),
            "predicted_ms": tim.get("predicted_ms"),
            "decode_tok_s": round(tim.get("predicted_per_second") or 0.0, 2),
            "first16_tok_s": compute_window_tps(tok_times, 0, 16),
            "first128_tok_s": compute_window_tps(tok_times, 0, 128),
            "warm_tail_tok_s": compute_window_tps(tok_times, 16, len(tok_times)) if len(tok_times) > 16 else 0.0,
            "after128_tok_s": compute_window_tps(tok_times, 128, len(tok_times)) if len(tok_times) > 128 else 0.0,
            "roll64_tok_s": roll64,
            "wall_s": round(wall, 3),
            "nvme_read_gb": round((r1 - r0) / 1e9, 3),
            "nvme_write_gb": round((w1 - w0) / 1e9, 3),
            "needle_pass": ("AMBER-QUASAR-7391" in content) if args.prompt_mode == "needle" else None,
            "distinct_words": len(set(content.split())),
            "content_preview": content[:240],
        })
    finally:
        stop_ev.set()
        mem_thr.join(timeout=2.0)
        n19.stop_server(proc, log_f)

    res["mem"] = mem_stats
    if args.profile_out:
        res["profile"] = analyze_profile(Path(args.profile_out))

    log_txt = log_path.read_text(errors="replace")
    for line in log_txt.splitlines():
        if line.startswith("nemo-prefill:") and "total=" in line:
            res["engine_line"] = line
        elif line.startswith("nemo-prefill: alloc"):
            res["alloc_line"] = line
        elif line.startswith("nemo-prefill-io:"):
            res["io_line"] = line
        elif line.startswith("nemo-prefill-prof:"):
            res["prof_line"] = line
        elif line.startswith("nemo-transition:"):
            res["transition_line"] = line
        elif line.startswith("basinkv[post-prefill]:"):
            res["basinkv_prefill_line"] = line
        elif line.startswith("basinkv[teardown]:"):
            res["basinkv_teardown_line"] = line
        elif line.startswith("basinkv:"):
            res.setdefault("basinkv_lines", []).append(line)
        elif line.startswith("fluxaeros-expert[teardown]:"):
            res["expert_io_line"] = line
        elif "Nemo pager:" in line:
            res["pager_line"] = line
        elif "error" in line.lower() and "no api key" not in line.lower():
            res.setdefault("errors", []).append(line)

    # Compute succinct summary print
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18421)
    ap.add_argument("--ctx", type=int, default=69632)
    ap.add_argument("--batch", type=int, default=65536)
    ap.add_argument("--ubatch", type=int, default=32)
    ap.add_argument("--moe-mib", type=int, default=5376)
    ap.add_argument("--victim-mib", type=int, default=10240)
    ap.add_argument("--tokens", type=int, default=65536)
    ap.add_argument("--gen", type=int, default=512)
    ap.add_argument("--lp", type=int, default=1)
    ap.add_argument("--lp-min", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=65536)
    ap.add_argument("--slab", type=int, default=32)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--basinkv", type=int, default=1)
    ap.add_argument("--basinkv-ram-mib", type=int, default=0)
    ap.add_argument("--basinkv-ssd", type=str, default="")
    ap.add_argument("--ctk", type=str, default="f16")
    ap.add_argument("--ctv", type=str, default="f16")
    ap.add_argument("--io-qd", type=int, default=4)
    ap.add_argument("--io-mb", type=int, default=2)
    ap.add_argument("--wy", type=int, default=0)
    ap.add_argument("--prof", action="store_true")
    ap.add_argument("--profile-out", type=str, default="")
    ap.add_argument("--n15-prod", action="store_true")
    ap.add_argument("--prompt-mode", type=str, default="analysis")
    ap.add_argument("--extra-ot", type=str, default="")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--ignore-eos", action="store_true")
    ap.add_argument("--log", type=str, default="/tmp/n21_run.log")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    run_once(args)


if __name__ == "__main__":
    main()
