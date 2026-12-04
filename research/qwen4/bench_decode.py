#!/usr/bin/env python3
"""Run an ordinary-decode benchmark with cold and warm request phases."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from types import SimpleNamespace

from bench_q2 import PROMPTS, complete, launch, request, sample


HELD_OUT = {
    "chat": "I'm bringing a homemade lunch to a crowded train station. Suggest three quiet things I can do during a 45-minute connection and give a fallback if the train is late.",
    "coding": "Write a Python function that merges overlapping half-open intervals from an unsorted input. Explain the choice for touching boundaries and provide three concrete tests.",
    "reasoning": "A store applies a 20 percent discount, then adds a fixed 6 dollar delivery fee. The final bill is 70 dollars. Compute the initial price and explain why reversing the order changes the answer.",
    "agent": "An internal service returns intermittent 503s after an ordinary deployment. Outline a triage sequence for checking health, deployment events, saturation and rollback. State the observations you need before changing anything.",
}


def swap_pages():
    return {key: int(value) for line in Path("/proc/vmstat").read_text().splitlines()
            for key, value in [line.split()] if key in {"pswpin", "pswpout"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server", type=Path, default=Path("build/bin/bel-server"))
    parser.add_argument("--cpu-layers", type=int, default=25, choices=range(40))
    parser.add_argument("--cache-mib", type=int, default=3072)
    parser.add_argument("--cpu-share", type=float, default=0.25)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--threads-batch", type=int, default=6)
    parser.add_argument("--cpu-mask")
    parser.add_argument("--poll", type=int, default=50)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--warmup-tokens", type=int, default=128)
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--corpus", choices=("q2", "held-out"), default="held-out")
    parser.add_argument("--case", choices=tuple(HELD_OUT))
    parser.add_argument("--prompt", help="Replace the selected case for a diagnostic run")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--prime-case", type=int, default=0,
                        help="Repeat the selected case before scoring for cache diagnostics")
    parser.add_argument("--activity-trigger", type=Path,
                        help="Create this file immediately before the scored phase")
    parser.add_argument("--server-args", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    if (args.prime_case or args.prompt) and not args.case:
        parser.error("--prime-case and --prompt require --case")

    args.out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = launch(SimpleNamespace(**vars(args), mtp=0, lengths=[]), port)
    cmd[cmd.index("-t") + 1] = str(args.threads)
    cmd.extend(["-tb", str(args.threads_batch), "--poll", str(args.poll),
                *args.server_args, "--spec-type", "none"])
    (args.out / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
    corpus = PROMPTS if args.corpus == "q2" else HELD_OUT
    cases = {args.case: args.prompt or corpus[args.case]} if args.case else corpus
    env = os.environ.copy()
    for key in ("BEL_QWEN4_TRACE", "LLAMA_MOE_CACHE_TRACE", "MOE_ORACLE_TRACE",
                "MOE_ORACLE_DBS", "MOE_CONVEYOR_ORACLE"):
        env.pop(key, None)
    with (args.out / "server.log").open("w") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    with request(port, "health") as result:
                        if json.load(result)["status"] == "ok":
                            break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError("server failed to start")

            with (args.out / "runs.jsonl").open("w") as output:
                def run(name, prompt, count, phase):
                    swap_before = swap_pages()
                    result = complete(port, server.pid, prompt, count)
                    result.update(name=name, phase=phase, **sample(server.pid))
                    result["system_swap_pages"] = {
                        k: v - swap_before[k] for k, v in swap_pages().items()
                    }
                    output.write(json.dumps(result) + "\n")
                    output.flush()

                if args.cold:
                    name, prompt = next(iter(cases.items()))
                    run(name, prompt, args.tokens, "process-cold")
                if args.warmup_tokens:
                    run("warmup", "Describe a sustainable urban planning project.",
                        args.warmup_tokens, "warmup")
                for _ in range(args.prime_case):
                    run(args.case, cases[args.case], args.tokens, "diagnostic-prime")
                if args.activity_trigger:
                    args.activity_trigger.touch(exist_ok=False)
                for repeat in range(args.repeat):
                    for name, prompt in cases.items():
                        run(name, prompt, args.tokens, f"scored-{repeat + 1}")
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()
