#!/usr/bin/env python3
"""N27 P0 bounded activation-mask capture across independent domains and 64K/128K contexts."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path.home() / "Betelgeuse/scripts/nemochonk"))
import n19_prefill_test as n19
from n21_bench import REUSE_PATH, build_prompt_tokens, poll_proc_mem
from n24_bench import PORT, SHORT_PROMPTS


def run_case(out: Path, hook: Path, name: str, prompt_or_len, gen: int, host_mib: int, is_long: bool) -> dict:
    if subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]).strip():
        raise RuntimeError("GPU busy")
    base = out / name
    act_path = base.with_suffix(".n27a")
    if act_path.exists():
        act_path.unlink()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BEL_NEMO_", "N27_"))}
    for k in (
        "SINGLE_PASS NO_SHADOW EARLY_ROUTE BF16_GEMV BF16_WINDOW BF16_DENSE BF16_EXACT BF16_PROJECTIONS "
        "BF16_C42 BF16_ROW7 BF16_ROWOFF BF16_768 ASYNC_EVENT SUBMIT_FIRST REUSE_GPU NO_PF_RESERVE SPLIT2 "
        "LAYER_PREFILL BASINKV SCHED_MODE"
    ).split():
        env["BEL_NEMO_" + k] = "1"
    env.update(
        BEL_NEMO_NSS=n19.NSS,
        BEL_NEMO_REUSE=REUSE_PATH,
        BEL_NEMO_VICTIM_MIB=str(host_mib),
        BEL_NEMO_REUSE_THRESH="95",
        BEL_NEMO_ROUTER_BF16="2",
        BEL_NEMO_MXFP4_FAST="0",
        BEL_NEMO_NSS_DEPTH="10",
        BEL_NEMO_HOST_SAMPLE="0",
        BEL_NEMO_EXP_SEG_KB="256",
        BEL_PHASE_PREFILL="0",
        BEL_PREFILL_MIN_TOKENS="2097152",
        BEL_NEMO_PF_MIN="512",
        BEL_NEMO_REUSE_EPOCH="1",
        BEL_NEMO_REUSE_SLOW_PWR="1.5",
        BEL_NEMO_REUSE_SLOW_HL="128",
        LLAMA_MOE_CACHE_TRACE=str(base.with_suffix(".mct")),
        LD_PRELOAD=str(hook),
        N27_ACT_OUT=str(act_path),
    )
    if is_long:
        env.update(
            BEL_NEMO_PF_CHUNK="65536",
            BEL_NEMO_PF_SLAB="32",
            BEL_NEMO_PF_TILE="1024",
            BEL_NEMO_PF_IO_QD="4",
            BEL_NEMO_PF_IO_MB="2",
            BEL_NEMO_PF_RING="12",
            BEL_NEMO_PF_SEED_MODE="1",
            BEL_NEMO_PF_SEED_GPU="1",
            BEL_NEMO_PF_SEED_GPU_DIRECT="1",
            BEL_NEMO_PF_SEED_REUSE="1",
        )
    length = prompt_or_len if is_long else 0
    ot = "^blk[.][0-9]+[.](attn_(q|k|v|gate|output)|ffn_gate_inp)[.]weight$=CPU"
    cmd = [
        n19.BIN, "-m", n19.MODEL, "-ngl", "99", "--cpu-moe", "-ot", ot,
        "--moe-cache-mib", "5376", "-c", str(length + 4096),
        "-b", "65536" if is_long else "2048", "-ub", "32",
        "-ctk", "f16", "-ctv", "f16", "-np", "1", "-t", "6",
        "--no-webui", "--no-warmup", "--ctx-checkpoints", "0", "--port", str(PORT),
    ]
    log = base.with_suffix(".log").open("w")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    mem = {}
    stop = threading.Event()
    mon = threading.Thread(target=poll_proc_mem, args=(proc.pid, stop, mem), daemon=True)
    mon.start()
    t0 = time.monotonic()
    try:
        n19.wait_health(PORT, proc, timeout=240)
        if is_long:
            prompt = build_prompt_tokens(PORT, length, "analysis")
        else:
            prompt = '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]' + prompt_or_len + '[/INST]'
        body = dict(
            prompt=prompt, n_predict=gen, temperature=0.0, cache_prompt=False,
            seed=42, ignore_eos=False, return_tokens=True, stream=True,
        )
        ids, text, times = [], [], []
        timing = {}
        with requests.post(f"http://127.0.0.1:{PORT}/completion", json=body, stream=True, timeout=900) as r:
            r.raise_for_status()
            for line in r.iter_lines(chunk_size=1):
                if not line.startswith(b"data: "):
                    continue
                d = json.loads(line[6:])
                if d["stop"]:
                    timing = d["timings"]
                    break
                times.append(time.monotonic())
                ids.extend(d["tokens"])
                text.append(d["content"])
        n = len(times)
        size = act_path.stat().st_size if act_path.exists() else 0
        rec_bytes = 10312
        n_recs = (size - 32) // rec_bytes if size >= 32 else 0
        info = dict(
            name=name, n_gen=n, prompt_n=timing.get("prompt_n", 0),
            elapsed_s=round(time.monotonic() - t0, 2),
            tps=round((n - 1) / (times[-1] - times[0]), 2) if n > 1 else 0.0,
            act_bytes=size, n_records=n_recs, n_steps_captured=n_recs / 28.0,
            digest=hashlib.sha256(json.dumps([ids, text]).encode()).hexdigest(),
            mem=mem,
        )
        (out / f"{name}.json").write_text(json.dumps(info, indent=2))
        print(name, json.dumps(info), flush=True)
        return info
    finally:
        stop.set()
        monitor_join = mon.join()
        n19.stop_server(proc, log)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--hook", type=Path, required=True)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--cases", nargs="+", default=["code", "reasoning", "prose", "structured", "64k", "128k"])
    args = ap.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=True)
    prompts = dict(SHORT_PROMPTS)
    for name in args.cases:
        if name == "64k":
            run_case(args.out, args.hook, name, 65536, args.gen, 11776, True)
        elif name == "128k":
            run_case(args.out, args.hook, name, 131072, args.gen, 11776, True)
        else:
            run_case(args.out, args.hook, name, prompts[name], args.gen, 12800, False)


if __name__ == "__main__":
    main()
