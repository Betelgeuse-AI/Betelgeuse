#!/usr/bin/env python3
"""Summarize CUPTI kernel activity for a single-request benchmark run."""

import argparse
from collections import Counter, defaultdict
import json
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("summary")
    args = parser.parse_args()
    with open(args.summary) as file:
        summary = json.load(file)
    if len(summary["rows"]) != 1:
        raise ValueError("profile one request per server")
    row = summary["rows"][0]
    diag = dict(re.findall(r"(\w+)=([^ ]+)", summary["dspark"][0]))
    blocks = int(diag["blocks"])
    width = int(diag["width"])
    folded = any("markov=folded" in line for line in summary.get("memory", []))

    graphs = defaultdict(list)
    streams = defaultdict(list)
    with open(args.trace) as file:
        for line in file:
            graph, stream, start, end, grid, name = line.rstrip().split("\t", 5)
            event = (int(start), int(end), int(grid), name)
            if graph != "0":
                graphs[graph].append(event)
            else:
                streams[stream].append(event)

    draft_graphs = {graph for graph, events in graphs.items() if any("kd_markov_in" in event[3] for event in events)}
    if blocks < 1 or not draft_graphs:
        raise ValueError("CUPTI trace contains no native draft blocks")
    draft_start = min(event[0] for graph in draft_graphs for event in graphs[graph])
    stages = Counter()
    ends = 0
    for graph in draft_graphs:
        norms = 0
        for start, end, grid, name in sorted(graphs[graph]):
            if norms == 7:
                vocabulary = ("k_draft_vocab_input" in name or "cublasGemv" in name or
                              ("gemm" in name.lower() and "gemv" not in name.lower()) or
                              (grid >= 512 and ("gemv_bf16_multi" if folded else "gemv_bf16") in name))
                stage = "vocabulary" if vocabulary else "markov"
            else:
                stage = "draft_kv_attention" if "kd_attn_" in name else "transformer_without_attention"
            stages[stage] += end - start
            if "kd_add_rms" in name:
                norms += 1
            if "kd_argmax_final" in name:
                ends += 1
                if ends % width == 0:
                    norms = 0
    if ends != blocks * width:
        raise ValueError(f"CUPTI recorded {ends} Markov rows, expected {blocks * width}")

    for graph, events in graphs.items():
        if graph not in draft_graphs:
            for start, end, _, name in events:
                if start > draft_start and "k_feat_store" in name:
                    stages["decode_capture"] += end - start
    # Context projection is three [mix, K/V projection, store] groups.
    # The final [mix, linear, add] group projects Markov context.
    for events in streams.values():
        projection = []
        for start, end, _, name in sorted(events):
            if "k_feat_store" in name and start < draft_start:
                stages["prefill_capture"] += end - start
            if "kd_mix_rms" in name:
                projection = [end - start]
            elif projection:
                projection.append(end - start)
                if len(projection) == 3:
                    if "kd_ctx_store" not in name and "kb_add" not in name:
                        raise ValueError(f"unexpected projection kernel: {name}")
                    phase = "prefill" if start < draft_start else "decode"
                    stages[phase + "_projection"] += sum(projection)
                    projection.clear()

    report = {
        "blocks": blocks,
        "draft_gpu_ms_per_block": {name: stages[name] / (1e6 * blocks) for name in
                                   ("transformer_without_attention", "draft_kv_attention", "vocabulary", "markov")},
        "capture_projection_gpu_us_per_target_token": {},
    }
    for phase in ("prefill", "decode"):
        tokens = row["timing"]["prompt_n"] if phase == "prefill" else row["timing"]["predicted_n"] - 1
        for stage in ("capture", "projection"):
            key = phase + "_" + stage
            report["capture_projection_gpu_us_per_target_token"][key] = stages[key] / (1e3 * tokens)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
