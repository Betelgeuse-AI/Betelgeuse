#!/usr/bin/env python3
"""N20 BasinKV, expert residency restoration, and long-context prefill/decode benchmark."""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent))
import n19_prefill_test as n19

REUSE_PATH = str(Path.home() / "bench/n11/fit.bin")


def build_prompt_tokens(port: int, target_tokens: int) -> list[int]:
    text = n19.build_diverse_text(target_tokens + 400)
    q_suffix = (
        "\n\nQuestion: What is the exact calibration passphrase for sector Cobalt-19 "
        "recorded above? Answer with only the passphrase."
    )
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


def run_once(args) -> dict:
    env = os.environ.copy()
    # Clear stale BEL_NEMO_ vars except explicitly managed ones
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

    ot_args = []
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
        ot_args = ["-ot", "token_embd.weight=CPU"]

    if args.extra_ot:
        ot_args.extend(["-ot", args.extra_ot])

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
    res: dict = {"config": vars(args)}
    try:
        n19.wait_health(args.port, proc, timeout=240.0)
        toks = build_prompt_tokens(args.port, args.tokens)
        r0, w0 = n19.read_nvme_sectors()
        t0 = time.monotonic()
        # Use SSE streaming so we measure initial cold decode (first 16 tok) vs sustained decode separately.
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
        first16_tps = 0.0
        tail_tps = 0.0
        if len(tok_times) >= 17:
            dt16 = tok_times[15] - tok_times[0]
            if dt16 > 0:
                first16_tps = 15.0 / dt16
            dtt = tok_times[-1] - tok_times[15]
            if dtt > 0:
                tail_tps = (len(tok_times) - 16) / dtt
        res.update({
            "prompt_n": tim.get("prompt_n"),
            "prompt_ms": tim.get("prompt_ms"),
            "http_pp_s": tim.get("prompt_per_second"),
            "predicted_n": tim.get("predicted_n"),
            "predicted_ms": tim.get("predicted_ms"),
            "decode_tok_s": tim.get("predicted_per_second"),
            "cold16_tok_s": round(first16_tps, 2),
            "warm_tail_tok_s": round(tail_tps, 2),
            "wall_s": round(wall, 3),
            "nvme_read_gb": round((r1 - r0) / 1e9, 3),
            "nvme_write_gb": round((w1 - w0) / 1e9, 3),
            "needle_pass": "AMBER-QUASAR-7391" in content,
            "content_preview": content[:200],
        })
    finally:
        n19.stop_server(proc, log_f)

    # Parse structured telemetry lines from server log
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
        elif line.startswith("fluxaeros-expert[teardown]:"):
            res["expert_io_line"] = line
        elif "error" in line.lower() and "no api key" not in line.lower():
            res.setdefault("errors", []).append(line)

    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18401)
    ap.add_argument("--ctx", type=int, default=69632)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ubatch", type=int, default=32)
    ap.add_argument("--moe-mib", type=int, default=5500)
    ap.add_argument("--victim-mib", type=int, default=10240)
    ap.add_argument("--tokens", type=int, default=65536)
    ap.add_argument("--gen", type=int, default=128)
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
    ap.add_argument("--n15-prod", action="store_true")
    ap.add_argument("--extra-ot", type=str, default="")
    ap.add_argument("--ignore-eos", action="store_true")
    ap.add_argument("--log", type=str, default="/tmp/n20_run.log")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    run_once(args)


if __name__ == "__main__":
    main()
