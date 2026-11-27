#!/usr/bin/env python3
"""Run native DSpark on bel-server and record token hashes and GPU residency."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.request import urlopen, Request


ROOT = Path(__file__).resolve().parents[4]
PROMPTS = {
    "lru_ttl": "Write a Python implementation of a thread-safe LRU cache with per-entry TTL. Explain how the implementation handles concurrent reads and expiration.",
    "rate_limiter": "Write a Redis-backed token bucket rate limiter with atomic updates. Include the Lua script and explain how to test the race conditions.",
    "serializability": "Compare serializable isolation and snapshot isolation. Use a short PostgreSQL write-skew example, then explain two ways to prevent it.",
    "directed_cycle": "Implement directed cycle detection in Python with an iterative depth-first search. Explain how you recover the cycle path and test it.",
    "race_condition": "Review the classic race between checking whether a file exists and opening it. Explain how to safely create it, with a Python example.",
}


def post(base, path, body):
    req = Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(req, timeout=900) as response:
        return json.load(response)


def long_prompt(base):
    paths = ["lexer.cpp", "parser.cpp", "runtime.cpp", "value.cpp"]
    files = [(name, (ROOT / "common" / "jinja" / name).read_text()) for name in paths]
    source = "\n\n".join(f"--- {name} ---\n{content}" for name, content in files)
    prefix = "Review the following C++ source excerpts for a Jinja template engine.\n\n"
    question = "\n\nSummarize how lexical tokens reach the evaluator. Then describe three specific edge cases that should have regression tests.\n"
    context = post(base, "/tokenize", {"content": prefix + source})["tokens"]
    suffix = post(base, "/tokenize", {"content": question})["tokens"]
    length = 16384 - len(suffix)
    if len(context) < length:
        raise RuntimeError("source review needs at least 16K tokens")
    return context[:length] + suffix


def run(args, args_server, env, log):
    base = f"http://127.0.0.1:{args.port}"
    with subprocess.Popen(args_server, stdout=log, stderr=subprocess.STDOUT, env=env) as server:
        try:
            deadline = time.monotonic() + 240
            while True:
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"server failed to start, see {log.name}")
                try:
                    with urlopen(base + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(0.5)

            prompts = {} if args.workload == "long" else dict(PROMPTS)
            if args.workload == "one":
                prompts = {"rate_limiter": PROMPTS["rate_limiter"]}
            if args.workload in ("long", "all"):
                prompts["source_review"] = long_prompt(base)
            rows = []
            for name, prompt in prompts.items():
                for repeat in range(args.repeat):
                    payload = {
                        "prompt": prompt, "n_predict": args.tokens, "temperature": args.temperature,
                        "seed": 42, "ignore_eos": True, "cache_prompt": args.cache, "return_tokens": True,
                    }
                    out = post(base, "/completion", payload)
                    ids = out["tokens"]
                    timing = out["timings"]
                    if len(ids) != args.tokens:
                        raise RuntimeError(f"{name} returned {len(ids)} tokens, expected {args.tokens}")
                    if name == "source_review" and timing["prompt_n"] + timing["cache_n"] != 16384:
                        raise RuntimeError(f"expected 16384 prompt tokens, received {timing}")
                    row = {"name": name, "repeat": repeat + 1, "timing": timing,
                           "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
            return rows
        finally:
            server.terminate()
            server.wait(timeout=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="build/bin/bel-server")
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft")
    parser.add_argument("--width", type=int, choices=[0, 1, 2, 3, 4, 7], default=0)
    parser.add_argument("--markov", choices=["factorized", "folded"], default="factorized")
    parser.add_argument("--port", type=int, default=18427)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--workload", choices=["short", "long", "all", "one"], default="short")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--cache-ram", type=int, default=0)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args_server = [args.server, "-m", args.model, "-c", "16896", "-t", "5", "--parallel", "1",
                   "--host", "127.0.0.1", "--port", str(args.port)]
    if args.width:
        args_server += ["--spec-type", "draft-dspark", "--spec-draft-n-max", str(args.width)]
        if args.draft:
            args_server += ["--model-draft", args.draft]
        if args.cache_ram:
            args_server += ["--cache-ram", str(args.cache_ram)]
    env = dict(os.environ, INK2_SPEC_DIAG="1", INK2_DSPARK_MARKOV=args.markov)
    if args.trace:
        env.update(CUDA_INJECTION64_PATH=str(args.trace.resolve()), INK2_CUPTI_TRACE=str((args.out / "cupti.tsv").resolve()))

    with (args.out / "server.log").open("w") as log, (args.out / "vram.txt").open("w") as vram:
        monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                                    "--loop-ms=50"], stdout=vram)
        try:
            rows = run(args, args_server, env, log)
        finally:
            monitor.terminate()
            monitor.wait()
    peaks = [int(s) for s in (args.out / "vram.txt").read_text().splitlines() if s.isdecimal()]
    diagnostics = (args.out / "server.log").read_text()
    dspark = re.findall(r"INK2_DSPARK_REQUEST (.*)", diagnostics)
    if args.width and len(dspark) != len(rows):
        raise RuntimeError(f"expected {len(rows)} native DSpark summaries, received {len(dspark)}")
    report = {"rows": rows, "peak_mib": max(peaks, default=None), "dspark": dspark,
              "memory": re.findall(r"INK2_DSPARK_MEMORY (.*)", diagnostics)}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
