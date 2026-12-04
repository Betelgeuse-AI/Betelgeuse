#!/usr/bin/env python3
"""Replay equal-size Qwen4 experts from an existing MCT1 routing trace."""

import argparse
from collections import Counter, OrderedDict, defaultdict
import heapq
import json
from pathlib import Path
import runpy


def ranked(counts):
    return sorted(counts, key=lambda key: (-counts[key], key))


def offline_hits(keys, slots):
    # Farthest next use, with bypass. An unseen future use cannot earn a hit.
    next_at = [len(keys)] * len(keys)
    next_use = {}
    for i in reversed(range(len(keys))):
        key = keys[i]
        next_at[i] = next_use.get(key, len(keys))
        next_use[key] = i
    warm = list(dict.fromkeys(keys))[:slots]
    cache = {key: next_use[key] for key in warm}
    farthest = [(-future, key) for key, future in cache.items()]
    heapq.heapify(farthest)
    hits = []
    for i, key in enumerate(keys):
        hits.append(key in cache)
        future = next_at[i]
        if key in cache:
            del cache[key]
        if future == len(keys):
            continue
        cache[key] = future
        heapq.heappush(farthest, (-future, key))
        if len(cache) > slots:
            while farthest:
                negative, victim = heapq.heappop(farthest)
                if cache.get(victim) == -negative:
                    del cache[victim]
                    break
    return hits


def compare(trace, budgets):
    tune = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/moe-cache-tune.py"))
    _, width, groups, records = tune["read_trace"](trace)
    if len(groups) != 1 or any(n_used != width for _, n_used, _ in records):
        raise ValueError("expected one homogeneous expert group and constant router width")
    group = groups[0]
    # Q1 contains both prompt batches and decode. Use only single-position records.
    records = [(layer, ids) for layer, _, ids in records if len(ids) == width]
    cut = len(records) * 3 // 4
    while cut < len(records) and records[cut][0] != group.layers[0]:
        cut += 1
    if cut == len(records) or not cut:
        raise ValueError("expected complete training and held-out decode steps")
    train, held = records[:cut], records[cut:]
    counts = Counter(layer * group.n_expert + e for layer, ids in train for e in ids)
    by_layer = defaultdict(list)
    keys = [layer * group.n_expert + e for layer, ids in held for e in ids]
    for key in ranked(counts):
        by_layer[key // group.n_expert].append(key)
    results = []
    for budget in budgets:
        slots = tune["n_slots_of"](group, budget, 0, width)
        if slots < width:
            raise ValueError(f"capacity too small for a complete routed set: {budget} MiB")
        equal_slots, extra = divmod(slots, len(group.layers))
        uniform = {key for i, layer in enumerate(group.layers)
                   for key in by_layer[layer][:equal_slots + (i < extra)]}
        layer_count = slots // group.n_expert
        full_layers = sorted(group.layers)[len(group.layers) - layer_count:]
        frequency = set(ranked(counts)[:slots])
        pinned = set(ranked(counts)[:slots * 7 // 8])
        dynamic = OrderedDict()
        dynamic_capacity = slots - len(pinned)
        lru = tune["ClassLRU"](group.layers, group.n_expert, slots)
        hybrid_hits = class_hits = 0
        for i, (layer, ids) in enumerate(records):
            misses, _ = lru.plan(layer, ids, width, 0, lambda _: 0)
            batch = [layer * group.n_expert + e for e in ids]
            if i >= cut:
                class_hits += len(ids) - misses
                hybrid_hits += sum(key in pinned or key in dynamic for key in batch)
            for key in batch:
                # Keep the static set intact and bypass singletons from training.
                if key in pinned or counts[key] < 2:
                    continue
                dynamic[key] = None
                dynamic.move_to_end(key)
                if len(dynamic) > dynamic_capacity:
                    dynamic.popitem(last=False)
        hits = {
            "whole_gpu_layers": sum(key // group.n_expert in full_layers for key in keys),
            "equal_per_layer_static": sum(key in uniform for key in keys),
            "frequency_static": sum(key in frequency for key in keys),
            "frequency_static_plus_lru": hybrid_hits,
            "class_lru": class_hits,
            "offline_warm_farthest_use_with_bypass": sum(offline_hits(keys, slots)),
        }
        results.append({
            "budget_mib": budget, "slots": slots,
            "held_out_references": len(keys),
            "estimated_miss_mib_per_decode_token": {
                name: (1 - hit / len(keys)) * width * len(group.layers) * group.expert_bytes / 2**20
                for name, hit in hits.items()
            },
        })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--mib", nargs="+", type=int, default=[1664, 4096, 6144, 8192, 9000])
    args = parser.parse_args()
    print(json.dumps(compare(args.trace, args.mib), indent=2))
