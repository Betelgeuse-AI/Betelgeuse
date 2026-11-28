#!/usr/bin/env python3
"""Run matched coherent requests with the existing Phase II.4D bel-server driver."""
import argparse
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt_tree", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--server", default="build/bin/bel-server")
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--source-only", action="store_true")
    args = parser.parse_args()
    driver = args.prompt_tree / "tools/inkling2/benchmarks/dspark-predictive-conveyor/eval.py"
    module = runpy.run_path(str(driver))
    namespace = module["run_eval"].__globals__
    long_workloads = namespace["long_workloads"]
    benchmark = namespace["base_bench"]

    def requests(base):
        if args.source_only:
            return {"source_review": benchmark.long_prompt(base)}
        names = ("rate_limiter", "directed_cycle")
        return {**{name: benchmark.PROMPTS[name] for name in names}, **long_workloads(base)}

    namespace["long_workloads"] = requests
    sys.argv = [
        str(driver), "--model", str(args.model), "--draft", str(args.model / "mtp.safetensors"),
        "--server", args.server, "--width", str(args.width), "--workload", "long3",
        "--tokens", str(args.tokens), "--out", str(args.out),
    ]
    if args.trace:
        sys.argv.extend(("--trace", str(args.trace)))
    module["main"]()


if __name__ == "__main__":
    main()
