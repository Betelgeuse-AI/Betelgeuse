#!/usr/bin/env python3
"""Summarize CUDA target graph activity and concurrent expert transfers."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re


def union_ns(intervals):
    start, end, total = 0, 0, 0
    for left, right in sorted(intervals):
        if left > end:
            total += end - start
            start = left
        end = max(end, right)
    return total + end - start


def expert_reads(summary, counts):
    """Count packed expert payloads requested by the target kernels."""
    rounds = int(counts["rounds"])
    reads = summary.get("verify_experts")
    width = int(summary["dspark"][0].split()[0].split("=")[1])
    groups = {"outer_nv": [0] * (width + 1), "core_nv": [0] * (width + 1), "outer_mx": [0] * (width + 1)}
    logical, repeated, unique = 0, 0, 0
    jobs = dict(item.split(":") for item in reads[0].split()) if reads else {}
    for visit in summary["visits"][0].split():
        index, values = visit.split(":")
        n = int(index)
        distinct, assignments, _, _ = map(int, values.split("/"))
        size = 8_211_456 if n >= 44 else 4_478_976
        repeated += assignments * size
        unique += distinct * size
        if jobs:
            count, *hist = map(int, jobs[index].split("/"))
            logical += count * size
            group = groups["outer_mx" if n >= 44 else "core_nv" if n >= 6 and n < 42 else "outer_nv"]
            for i in range(len(group)):
                group[i] += hist[i]
    result = {"per_assignment": repeated / (rounds * 1e9), "per_expert": unique / (rounds * 1e9)}
    if jobs:
        result["per_job"] = logical / (rounds * 1e9)
    return result, groups if jobs else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    if len(summary["rows"]) != 1:
        raise ValueError("profile a single request")

    verify = summary["verify"]
    counts = dict(re.findall(r"(\w+)=(\S+)", verify[0])) if verify else {}
    if verify:
        expected = int(counts.get("graph_rounds", counts["rounds"]))
        eager = int(counts["rounds"]) - expected
        marker = "k_rows_argmax"
    else:
        expected = summary["rows"][0]["timing"]["predicted_n"] - 1
        eager = 0
        marker = "k_logits_argmax_partial"

    graph_launches = Counter()
    with (args.run / "cupti.tsv").open() as trace:
        for line in trace:
            if marker in line:
                graph = line.split("\t", 1)[0]
                if graph != "0":
                    graph_launches[graph] += 1
    if verify:
        graphs = set(graph_launches)
    else:
        graphs = {graph for graph, launches in graph_launches.items() if launches == expected}
        if len(graphs) != 1:
            raise ValueError("expected one ordinary decode graph spanning the request")
    compute, transfers = [], []
    stages = Counter()
    rounds = 0
    commit_routes = 0
    with (args.run / "cupti.tsv").open() as trace:
        for line in trace:
            graph, _, start, end, grid, kernel = line.rstrip().split("\t", 5)
            lo, hi = int(start), int(end)
            if "k_verify_commit_routes" in kernel:
                commit_routes += hi - lo
            if graph not in graphs:
                continue
            if "k_fetch" in kernel:
                transfers.append((lo, hi))
                continue
            compute.append((lo, hi))
            if marker in kernel:
                rounds += 1
            if "k_attn_partial_gqa" in kernel or "k_attn_merge" in kernel:
                stage = "attention"
            elif "gemv_bf16" in kernel and int(grid) >= 512:
                stage = "vocabulary"
            elif "gemv_bf16" in kernel:
                stage = "dense"
            elif any(text in kernel for text in ("moe_gem", "gemv_nvfp4", "gemv_mxfp8", "kb_swiglu", "kb_combine", "k_verify_expert_u2")):
                stage = "experts"
            elif any(text in kernel for text in ("k_cache_plan", "k_router", "kb_moe_plan", "k_verify_expert_jobs")):
                stage = "routing_and_cache_plan"
            elif "k_feat_store" in kernel:
                stage = "feature_capture"
            else:
                stage = "other"
            stages[stage] += hi - lo

    if not rounds or rounds != expected:
        raise ValueError(f"recorded {rounds} target graph rounds, expected {expected}")
    scale = 1e6 * rounds
    compute_ns = union_ns(compute)
    total_ns = union_ns(compute + transfers)
    result = {
        "graph_rounds": rounds,
        "eager_rounds": eager,
        "kernel_ms_per_round": {key: value / scale for key, value in stages.items()},
        "compute_union_ms_per_round": compute_ns / scale,
        "transfer_union_ms_per_round": union_ns(transfers) / scale,
        "exposed_transfer_ms_per_round": (total_ns - compute_ns) / scale,
        "commit_frequency_update_us_per_round": commit_routes / (1e3 * (rounds + eager)),
    }
    if verify:
        reads, histogram = expert_reads(summary, counts)
        result["packed_weight_gb_per_round"] = reads
        if histogram:
            result["expert_multiplicity_histogram"] = histogram
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
