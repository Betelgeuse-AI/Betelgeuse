#!/usr/bin/env python3
"""Attribute kernel interval unions to each request in a DSpark CUPTI capture."""
from collections import defaultdict
from itertools import accumulate
import json
from pathlib import Path
import sys


def union(intervals):
    end = total = 0
    for start, stop in sorted(intervals):
        if stop > end:
            total += stop - max(start, end)
            end = stop
    return total


def intervals(events):
    return [(a, b) for a, b, *_ in events]


def kind(name, grid):
    if "k_fetch" in name:
        return "predictive" if "oracle" in name else "demand"
    if "k_verify_expert_u2" in name:
        return "nvfp4" if "k_verify_expert_u2ILb1" in name else "mxfp8"
    if "k_gemv_nvfp4" in name:
        return "nvfp4"
    if "k_gemv_mxfp8" in name:
        return "mxfp8"
    if any(k in name for k in ("argmax", "k_softcap", "k_verify_margin", "k_gemv_bf16ILi8ELb1")):
        return "vocab"
    if grid > 500 and "k_gemv_bf16" in name:
        return "vocab"
    if any(k in name for k in ("k_attn_prep", "k_attn_partial", "k_attn_merge", "kv_store", "kb_wht", "rel_logits", "head_clip")):
        return "attention_kv"
    if "k_oracle" in name:
        return "oracle_gpu"
    if any(k in name for k in ("k_router", "k_cache_plan", "k_verify_expert_jobs")):
        return "route_cache"
    if any(k in name for k in ("gemv_bf16", "k_gate_down", "k_gate_up", "gemm")):
        return "dense"
    return "other_target"


def analyze(directory):
    summary = json.loads((directory / "summary.json").read_text())
    rows = summary["rows"]
    spec = summary["server_info"]["verifies"]
    events = []
    with (directory / "cupti.tsv").open() as f:
        for line in f:
            g, stream, start, end, grid, name = line.rstrip().split("\t", 5)
            events.append((int(start), int(end), int(g), int(stream), int(grid), name))
    events.sort()
    if spec:
        expected = [r["rounds"] for r in spec]
        markers = [i for i, e in enumerate(events) if "k_rows_argmax" in e[-1]]
        if len(markers) != sum(expected):
            raise ValueError(f"{directory}: expected {sum(expected)} batch markers, got {len(markers)}")
        stops = list(accumulate(expected, initial=0))
        groups = [markers[a:b] for a, b in zip(stops, stops[1:])]
    else:
        groups_by_graph = defaultdict(list)
        for i, e in enumerate(events):
            if e[2] and "k_logits_argmax_partial" in e[-1]:
                groups_by_graph[e[2]].append(i)
        groups = sorted((v for v in groups_by_graph.values() if len(v) > 1), key=lambda v: v[0])
        if [len(g) for g in groups] != [r["timing"]["predicted_n"] - 1 for r in rows]:
            raise ValueError(f"{directory}: ordinary decode graph sizes {[len(g) for g in groups]}")

    result = {}
    for i, (row, group) in enumerate(zip(rows, groups)):
        timing = row["timing"]
        rounds = len(group)
        verified = spec[i] if spec else {}
        committed = timing["predicted_n"] - 1 - verified.get("singles", 0)
        all_cats = defaultdict(list)
        included = 0
        steady_ns = 0
        for first, last in zip(group, group[1:]):
            window = events[first + 1:last + 1]
            target_end = events[last]
            routed = [j for j, e in enumerate(window)
                      if "k_router" in e[-1] and e[2] == target_end[2]]
            if len(routed) != 48:
                continue
            if spec:
                draft_end = max((j for j, e in enumerate(window[:routed[0]]) if "kd_argmax_final" in e[-1]), default=-1)
                if draft_end < 0:
                    continue
                last_draft = window[draft_end]
                draft_start = next(j for j, e in enumerate(window[:draft_end + 1])
                                   if e[2] == last_draft[2] and (e[2] or "kd_" in e[-1])
                                   and not any(k in e[-1] for k in ("kd_ctx", "kd_mix", "kd_fold")))
                target_start = next((j for j in range(draft_end + 1, routed[0]) if "k_rms" in window[j][-1]), draft_end + 1)
                for j, e in enumerate(window):
                    if "k_fetch" in e[-1]:
                        category = kind(e[-1], e[-2])
                    elif draft_start <= j <= draft_end:
                        category = "draft"
                    elif j >= target_start:
                        category = kind(e[-1], e[-2])
                        if j > routed[-1] and "gemm" in e[-1] and e[-2] > 500:
                            category = "vocab"
                    elif any(k in e[-1] for k in ("k_verify_commit_routes", "kd_ctx", "kd_mix", "kd_fold", "kd_frnn")):
                        category = "commit_gpu"
                    else:
                        category = "between_target_draft"
                    all_cats[category].append(e[:2])
            else:
                for e in window:
                    all_cats[kind(e[-1], e[-2])].append(e[:2])
            included += 1
            steady_ns += target_end[1] - events[first][1]
        if not included:
            raise ValueError(f"{directory}: no complete windows for {row['name']}")
        pcie = all_cats["demand"] + all_cats["predictive"]
        comp = [v for name, iv in all_cats.items() if name not in ("demand", "predictive") for v in iv]
        gpu_ns, comp_ns = union(comp + pcie), union(comp)
        scale = 1 / (1e6 * included)
        request = summary["server_info"]["requests"][i] if spec else {}
        oracle = summary["oracle_stats"][i] if summary.get("oracle_stats") else {}
        result[row["name"]] = dict(
            prompt=timing["prompt_n"], tok_s=timing["predicted_per_second"], token_hash=row["sha256"],
            rounds=rounds, included=included, committed_per_round=committed / rounds,
            wall_ms_round=timing["predicted_ms"] / rounds, wall_ms_token=1000 / timing["predicted_per_second"],
            categories_ms={name: union(v) * scale for name, v in all_cats.items()},
            compute_ms=comp_ns * scale, gpu_ms=gpu_ns * scale, raw_fetch_ms=union(pcie) * scale,
            exposed_ms=(gpu_ns - comp_ns) * scale, steady_span_ms=steady_ns * scale,
            uncovered_ms=(steady_ns - gpu_ns) * scale, host_draft_ms=request.get("draft_ms", 0) / rounds,
            host_verify_ms=request.get("verify_ms", 0) / rounds, host_commit_ms=verified.get("commit_ms", 0) / rounds,
            oracle=oracle, verify=verified, request=request,
        )
    return result


if __name__ == "__main__":
    print(json.dumps({Path(path).name: analyze(Path(path)) for path in sys.argv[1:]}, indent=2))
