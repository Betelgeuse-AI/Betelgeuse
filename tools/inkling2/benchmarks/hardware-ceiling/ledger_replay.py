#!/usr/bin/env python3
"""Count logical target weight reads and replay same-visit pinned expert demand."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
import struct

NV, MX = 4478976, 8211456
LAYERS = [*range(6), *list(range(6, 18)) * 3, *range(18, 24)]


def core(layer):
    return 6 <= layer < 18


def format_bytes(layer):
    return NV if layer < 20 else MX


def weight_ledger(model):
    with model.open("rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        if size > 16 << 20:
            raise ValueError("Unexpected checkpoint header size")
        tensors = json.loads(f.read(size))

    def size(name):
        entry = tensors["model.llm." + name]
        return entry["data_offsets"][1] - entry["data_offsets"][0]

    def fvec(name):
        entry = tensors["model.llm." + name]
        return size(name) * (2 if entry["dtype"] == "BF16" else 1)

    projection = ("wq_du.weight", "gate_attn.weight", "wr_du.weight", "attn_sink_proj.weight",
                  "wk_dv.weight", "wv_dv.weight")
    small = ("attn.q_l2_clip.scale", "attn.rel_l2_clip.scale", "attn.rel_logits_proj.proj",
             "attn_sconv.weight", "mlp_sconv.weight", "mlp_norm.weight")
    visits = []
    for visit, layer in enumerate(LAYERS):
        full = layer % 6 == 5
        aux = ("q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight", "attn.k_sconv.static_w",
               "attn.v_sconv.static_w") if full else ("attn_norm.weight", "attn.k_sconv.weight", "attn.v_sconv.weight")
        extra_proj = ("k_sconv.weight_proj", "v_sconv.weight_proj") if full else ()
        prefix = f"layers.{layer}."
        ctrl = sum(size(prefix + f"controllers.{c}.{w}_weight")
                   for c in ("attn", "k", "v", "mlp") for w in ("down", "forget", "gain")) if 18 <= visit < 42 else 0
        expert = format_bytes(layer)
        data = 8 * (expert * (8 if expert == NV else 32) // (9 if expert == NV else 33))
        small_weights = (sum(fvec(prefix + x) for x in (*small, *aux))
                         + size(f"attn_res.mlp_queries.{layer}")
                         + (size(f"attn_res.attn_queries.{layer - 1}") if layer else 0)
                         + (4 * 2304 * 4 if ctrl else 0))
        visits.append(dict(visit=visit, layer=layer, qkv=sum(size(prefix + "attn." + n) for n in (*projection, *extra_proj)),
                           wo=size(prefix + "attn.wo_ud.weight"), router=size(prefix + "mlp.gate.weight"),
                           controller=ctrl, small=small_weights, expert_data=data, expert_scales=8 * expert - data,
                           expert_factors=64 if layer < 20 else 0))
    totals = {k: sum(r[k] for r in visits) for k in visits[0] if k not in ("visit", "layer")}
    totals["vocabulary"] = 200058 * 2304 * 2
    totals["boundary"] = fvec("embed_norm.weight") + fvec("norm.weight") + size("attn_res.output_query")
    return {"totals": totals, "weight_bytes": sum(totals.values()), "visits": visits}


def load_capture(path):
    rounds = []
    slots, freq, capacities = {}, {}, ()
    for line in path.open():
        if line.startswith("CEILING_CACHE "):
            if capacities:
                raise ValueError("Replay expects one captured request per file")
            prompt, nv, mx, *entries = line.split()[1:]
            capacities = (int(nv) - 1536, int(mx))
            slots = dict(tuple(map(int, item.split("/"))) for item in entries)
        elif line.startswith("CEILING_FREQUENCY "):
            freq = dict(enumerate(map(float, line.split()[1:])))
        elif line.startswith("CEILING_ROUND "):
            head, picked, routing = line.split("|")
            pos, width, used, accepted, *proposals = map(int, head.split()[1:])
            routes = list(map(int, routing.split()))
            if len(proposals) != width or len(routes) != 48 * width * 8:
                raise ValueError("Incomplete proposal or routing capture")
            rounds.append(dict(pos=pos, T=width, used=used, accepted=accepted, proposals=proposals,
                               picks=list(map(int, picked.split())),
                               routes=[routes[i:i + width * 8] for i in range(0, len(routes), width * 8)]))
    if not rounds or not capacities or not freq:
        raise ValueError("Missing trace records")
    return rounds, slots, freq, capacities


def workloads(rounds):
    answer = []
    for round in rounds:
        jobs = []
        for layer, route in zip(LAYERS, round["routes"]):
            if not core(layer):
                jobs.append((layer, [128 * layer + e for e in dict.fromkeys(route)]))
        answer.append(jobs)
    return answer


def replay(rounds, slots, initial_freq, capacities, policy):
    clock = 0
    pools = [dict(), dict()]
    slot_used = [{}, {}]
    frequency = initial_freq.copy()
    for key, slot in sorted(slots.items(), key=lambda p: (-frequency[p[0]], p[1])):
        if core(key // 128):
            continue
        p = int(key // 128 >= 20)
        if len(pools[p]) < capacities[p]:
            pools[p][key] = (0, slot)
            slot_used[p][slot] = key
    current = workloads(rounds)
    future = defaultdict(list)
    if policy == "opt":
        for i, (_, keys) in reversed(list(enumerate(v for rnd in current for v in rnd))):
            for key in keys:
                future[key].append(i)
    bytes_per_round = []
    per_visit_max = []
    for jobs, round in zip(current, rounds):
        burst = []
        # All exact assignments of the current visit stay active until compute finishes.
        for physical, keys in jobs:
            p = int(physical >= 20)
            active = set(keys)
            pool = pools[p]
            if len(keys) > capacities[p]:
                raise ValueError("Too few slots for the active visit")
            if policy == "opt":
                for key in keys:
                    future[key].pop()
            for key in keys:
                if key in pool:
                    clock += 1
                    pool[key] = (clock, pool[key][1])
            misses = 0
            for key in keys:
                if key in pool:
                    continue
                misses += 1
                if len(pool) == capacities[p]:
                    eligible = (k for k in pool if k not in active)
                    if policy == "opt":
                        victim = max(eligible, key=lambda k: future[k][-1] if future[k] else float("inf"))
                    else:
                        victim = min(eligible, key=lambda k: (int(256 * frequency[k]), *pool[k]))
                    _, slot = pool.pop(victim)
                else:
                    limit = capacities[p] + (1536 if p == 0 else 0)
                    first = 1536 if p == 0 else 0
                    slot = next(i for i in range(first, limit) if i not in slot_used[p])
                clock += 1
                pool[key] = (clock, slot)
                slot_used[p][slot] = key
            burst.append(misses * format_bytes(physical))
        if policy == "dlfu":
            for physical, _ in jobs:
                route = round["routes"][LAYERS.index(physical)]
                for k in range(128 * physical, 128 * (physical + 1)):
                    f = frequency[k]
                    for r in range(round["used"]):
                        f = min(4.0, f + route[8 * r:8 * (r + 1)].count(k % 128)) * 0.96
                    frequency[k] = f
        bytes_per_round.append(sum(burst))
        per_visit_max.append(max(burst))
    return {"bytes": sum(bytes_per_round), "average_round_mb": sum(bytes_per_round) / len(rounds) / 1e6,
            "raw_ms_round_at_23_gbs": sum(bytes_per_round) / len(rounds) / 23e6,
            "mean_largest_visit_ms_at_23_gbs": sum(per_visit_max) / len(rounds) / 23e6}


def expert_reads(rounds):
    unique, assigned, tile, repeat_saved = Counter(), Counter(), Counter(), Counter()
    many = Counter()
    for rnd in rounds:
        prior = defaultdict(set)
        cap = 2 if rnd["T"] <= 4 else 3
        for l, ids in zip(LAYERS, rnd["routes"]):
            seen = Counter(ids)
            f = "core_nv" if core(l) else "outer_nv" if l < 20 else "outer_mx"
            unique[f] += len(seen)
            assigned[f] += len(ids)
            tile[f] += sum((n + cap - 1) // cap for n in seen.values())
            for n in seen.values():
                many[n] += 1
            repeat_saved[f] += len(set(seen) & prior[l])
            prior[l].update(seen)
    bytes_by = {k: (MX if k == "outer_mx" else NV) for k in unique}
    return dict(unique=unique, assigned=assigned, jobs=tile, recurrence_overlap=repeat_saved, histogram=many,
                ideal_visit_bytes=sum(v * bytes_by[k] for k, v in unique.items()),
                dispatched_visit_bytes=sum(v * bytes_by[k] for k, v in tile.items()))


def proposal_match(a, b):
    lhs, rhs = ({r["pos"]: r for r in rds} for rds in (a, b))
    common = lhs.keys() & rhs.keys()
    mismatches = sum(lhs[p]["proposals"] != rhs[p]["proposals"] for p in common)
    same_routes = sum(lhs[p]["routes"] == rhs[p]["routes"] for p in common)
    return dict(common_positions=len(common), mismatched_proposals=mismatches, identical_routes=same_routes,
                positions_only_a=len(lhs.keys() - rhs.keys()), positions_only_b=len(rhs.keys() - lhs.keys()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("logs", type=Path, nargs="*")
    args = p.parse_args()
    result = {"weights": weight_ledger(args.checkpoint), "captures": {}}
    captures = []
    for log in args.logs:
        rounds, slots, freq, cap = load_capture(log)
        captures.append(rounds)
        budget = cap[0] * NV + cap[1] * MX
        splits = []
        for mx in sorted({cap[1], max(64, cap[1] - 32), cap[1] + 32}):
            nv = (budget - mx * MX) // NV
            if min(nv, mx) >= 64:
                splits.append(dict(nv=nv, mx=mx, optimal=replay(rounds, slots, freq, (nv, mx), "opt")))
        result["captures"][str(log)] = dict(
            rounds=len(rounds), cap=cap, committed=sum(r["used"] for r in rounds),
            accepted=Counter(r["accepted"] for r in rounds), demand=replay(rounds, slots, freq, cap, "dlfu"),
            splits=splits, reads=expert_reads(rounds),
        )
    if len(captures) == 2:
        result["proposal_comparison"] = proposal_match(*captures)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
