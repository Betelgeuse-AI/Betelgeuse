#!/usr/bin/env python3
"""Full Section 1 CUPTI critical-path analyzer (union intervals, per round & per committed token)."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3] / "build/dspark-ii4b-results"
MX_FIRST_VISIT = 44


def union_ns(intervals):
    if not intervals:
        return 0
    total = 0
    cur_s, cur_e = -1, -1
    for s, e in sorted(intervals):
        if s > cur_e:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
        elif e > cur_e:
            cur_e = e
    return total + (cur_e - cur_s)


def analyze(name):
    d = ROOT / name
    s = json.loads((d / "summary.json").read_text())
    row = s["rows"][0]
    timing = row["timing"]
    pred_n = timing["predicted_n"]
    wall_ms = timing["predicted_ms"]
    verify = s.get("verify", [])
    dspark = s.get("dspark", [])

    events = []
    graphs = defaultdict(list)
    with (d / "cupti.tsv").open() as f:
        for line in f:
            g, st, a, b, grid, kn = line.rstrip().split("\t", 5)
            ev = (g, st, int(a), int(b), int(grid), kn)
            events.append(ev)
            if g != "0":
                graphs[g].append(ev)

    draft_graphs = {g for g, evs in graphs.items() if any("kd_markov_in" in e[5] for e in evs)}
    if verify:
        vf = dict(re.findall(r"(\w+)=(\S+)", verify[0]))
        mode = "batched"
        marker = "k_verify_margin"
        target_graphs = {g for g, evs in graphs.items() if any(marker in e[5] for e in evs)}
        n_rounds = int(vf["rounds"])
        n_graph = int(vf["graph_rounds"])
        singles = int(vf["singles"])
        near_ties = int(vf["near_ties"])
        host_commit_ms = float(vf["commit_ms"])
        committed_toks = pred_n - 1 - singles
        # For per-round decode rate, exclude pre-first-token setup if single_steps==0? Actually first emitted token comes from prefill logits!
    elif dspark:
        df = dict(re.findall(r"(\w+)=(\S+)", dspark[0]))
        mode = "sequential"
        marker = "k_logits_argmax_partial"
        steps_expected = pred_n - 1
        target_graphs = {g for g, evs in graphs.items() if sum(1 for e in evs if marker in e[5]) == steps_expected}
        n_rounds = int(df["blocks"])
        n_graph = steps_expected
        singles = 0
        near_ties = 0
        host_commit_ms = 0.0
        committed_toks = pred_n - 1
    else:
        mode = "ordinary"
        marker = "k_logits_argmax_partial"
        steps_expected = pred_n - 1
        target_graphs = {g for g, evs in graphs.items() if sum(1 for e in evs if marker in e[5]) == steps_expected}
        n_rounds = steps_expected
        n_graph = steps_expected
        singles = 0
        near_ties = 0
        host_commit_ms = 0.0
        committed_toks = pred_n - 1

    t_evs = sorted((e for g in target_graphs for e in graphs[g]), key=lambda x: (x[2], x[3]))
    dec_t0 = min(min((e[2] for e in t_evs), default=10**20), min((e[2] for g in draft_graphs for e in graphs[g]), default=10**20))
    dec_t1 = max(max((e[3] for e in t_evs), default=0), max((e[3] for g in draft_graphs for e in graphs[g]), default=0))

    comp_ints, fetch_ints, draft_ints, commit_ctx_ints, other_eager_ints = [], [], [], [], []
    cat_ns = Counter()
    visit = 0
    # Track inter-kernel gaps within each target graph replay
    round_compute_ints = defaultdict(list)
    round_idx = 0
    for g, st, s0, e0, grid, kn in t_evs:
        dt = e0 - s0
        if "k_fetch" in kn:
            fetch_ints.append((s0, e0))
            continue
        comp_ints.append((s0, e0))
        round_compute_ints[round_idx].append((s0, e0))
        is_full = (visit % 6 == 5)
        is_mx = (visit >= MX_FIRST_VISIT) or ("mxfp8" in kn)
        if any(k in kn for k in ("k_attn_partial", "k_attn_merge", "k_attn_prep", "kb_rel_logits", "kb_head_clip", "kb_kv_store", "kb_wht")):
            # Attribute kb_wht, head_clip, rel_logits, kv_store, partial, merge inside global vs local attention!
            cat_ns["attn_" + ("global" if is_full else "local")] += dt
        elif any(k in kn for k in ("k_router", "k_cache_plan", "kb_moe_plan")):
            cat_ns["plan_dispatch"] += dt
        elif any(k in kn for k in ("k_feat_store", "k_oracle_tap", "k_oracle_rec", "k_rec_ids")):
            cat_ns["feat_and_oracle"] += dt
        elif any(k in kn for k in ("k_moe_gemv_grp", "kb_moe_gemm", "k_gemv_nvfp4", "k_gemv_mxfp8", "kb_swiglu", "kb_combine", "k_moe_tail")):
            cat_ns["exp_mxfp8" if is_mx else "exp_nvfp4"] += dt
        elif any(k in kn for k in ("k_logits_argmax", "k_verify_margin", "k_rows_argmax", "k_softcap")):
            cat_ns["vocab"] += dt
        elif ("k_gemv_bf16" in kn or "gemv" in kn) and grid >= 512:
            cat_ns["vocab"] += dt
        elif any(k in kn for k in ("k_gemv_bf16", "gemv", "k_attnres", "k_rms", "kb_rms", "k_gate", "kb_gate", "kb_conv", "kb_hist_store", "k_attn_tail", "k_add", "kb_add", "k_copy", "kb_copy")):
            cat_ns["dense"] += dt
        else:
            cat_ns["other"] += dt

        if "k_moe_tail" in kn or "kb_combine" in kn:
            visit += 1
        if marker in kn:
            round_idx += 1
            visit = 0

    # Measure internal gaps inside target graph compute stream (between consecutive kernels in same round)
    internal_gap_ns = 0
    for r, ivs in round_compute_ints.items():
        ivs.sort()
        cur_end = ivs[0][1]
        for s0, e0 in ivs[1:]:
            if s0 > cur_end:
                internal_gap_ns += s0 - cur_end
            cur_end = max(cur_end, e0)

    draft_ns = Counter()
    for g in draft_graphs:
        for _, _, s0, e0, grid, kn in graphs[g]:
            draft_ints.append((s0, e0))
            if "kd_attn" in kn or "kd_qk_rope" in kn:
                draft_ns["attn"] += e0 - s0
            elif "kd_markov" in kn or "kd_argmax" in kn or (grid == 1 and "gemv" in kn):
                draft_ns["markov"] += e0 - s0
            elif "gemv_bf16" in kn and grid >= 512:
                draft_ns["vocab"] += e0 - s0
            else:
                draft_ns["trf"] += e0 - s0

    # Find decode commit / ctx projection / oracle plan events (graph == 0 or non-target/non-draft in [dec_t0, dec_t1])
    # Wait: identify actual decode start properly (not prefill!):
    # In trace-*, the first decode event is ALWAYS first draft graph or first target graph minus 10ms? Wait:
    # Check eager verify / near-tie step retries and draft_context/frnn on graph=0:
    # Prefill ALWAYS finishes before the first draft_frnn / target_graph! Wait: before target_start, prefill ran!
    # Look specifically at events inside [target_start - 5ms, target_end + 5ms] on stream 0:
    actual_dec0 = min(e[2] for e in t_evs) if mode == "ordinary" else min(min(e[2] for e in t_evs), min((e[2] for g in draft_graphs for e in graphs[g]), default=10**20))
    actual_dec1 = max(max(e[3] for e in t_evs), max((e[3] for g in draft_graphs for e in graphs[g]), default=0))

    commit_route_ns = 0
    for g, st, s0, e0, grid, kn in events:
        if "k_verify_commit_routes" in kn:
            commit_route_ns += e0 - s0
        if g in target_graphs or g in draft_graphs:
            continue
        if s0 >= actual_dec0 and e0 <= actual_dec1 + 2_000_000:
            if any(k in kn for k in ("kd_mix_rms", "kd_ctx_store", "kd_fold", "k_verify_commit_routes")) or (g == "0" and ("gemv" in kn or "kb_add" in kn)):
                commit_ctx_ints.append((s0, e0))
            elif "k_fetch" in kn:
                fetch_ints.append((s0, e0))
            else:
                other_eager_ints.append((s0, e0))

    t_comp_u = union_ns(comp_ints)
    t_fetch_u = union_ns(fetch_ints)
    t_both_u = union_ns(comp_ints + fetch_ints)
    t_exposed = t_both_u - t_comp_u
    t_hidden = t_fetch_u - t_exposed
    d_u = union_ns(draft_ints)
    c_u = union_ns(commit_ctx_ints)
    e_u = union_ns(other_eager_ints)
    all_gpu_u = union_ns(comp_ints + fetch_ints + draft_ints + commit_ctx_ints + other_eager_ints)

    comm_per_rnd = committed_toks / n_rounds
    # Compute total decode accounted ms:
    # Verify (compute+exposed+eager+gap) + Draft + CommitCtx + HostLaunchSync
    total_target_u_ms = (t_both_u + e_u) / 1e6
    target_per_rnd_ms = total_target_u_ms / n_rounds
    draft_per_rnd_ms = d_u / 1e6 / n_rounds if (verify or dspark) else 0.0
    commit_gpu_per_rnd_ms = c_u / 1e6 / n_rounds
    host_total_ms = wall_ms - (all_gpu_u / 1e6)

    scale_r = 1e6 * n_graph
    return {
        "name": name,
        "mode": mode,
        "tok_s": round(timing["predicted_per_second"], 2),
        "wall_ms": wall_ms,
        "rounds": n_rounds,
        "graph_rounds": n_graph,
        "committed": committed_toks,
        "comm_per_rnd": round(comm_per_rnd, 3),
        "ms_per_round": {
            "draft_total": round(draft_per_rnd_ms, 3),
            "draft_trf": round(draft_ns["trf"] / 1e6 / n_rounds, 3),
            "draft_attn": round(draft_ns["attn"] / 1e6 / n_rounds, 3),
            "draft_vocab": round(draft_ns["vocab"] / 1e6 / n_rounds, 3),
            "draft_markov": round(draft_ns["markov"] / 1e6 / n_rounds, 3),
            "dense": round(cat_ns["dense"] / scale_r, 3),
            "exp_nvfp4": round(cat_ns["exp_nvfp4"] / scale_r, 3),
            "exp_mxfp8": round(cat_ns["exp_mxfp8"] / scale_r, 3),
            "attn_global": round(cat_ns["attn_global"] / scale_r, 3),
            "attn_local": round(cat_ns["attn_local"] / scale_r, 3),
            "vocab": round(cat_ns["vocab"] / scale_r, 3),
            "plan_dispatch": round(cat_ns["plan_dispatch"] / scale_r, 3),
            "feat_oracle": round(cat_ns["feat_and_oracle"] / scale_r, 3),
            "target_comp_union": round(t_comp_u / scale_r, 3),
            "fetch_raw": round(t_fetch_u / scale_r, 3),
            "fetch_hidden": round(t_hidden / scale_r, 3),
            "fetch_exposed": round(t_exposed / scale_r, 3),
            "kernel_gap": round(internal_gap_ns / scale_r, 3),
            "commit_ctx_gpu": round(commit_gpu_per_rnd_ms, 3),
            "commit_host": round(host_commit_ms / n_rounds, 3),
            "eager_or_retry": round(e_u / 1e6 / n_rounds, 3),
            "host_launch_sync": round(host_total_ms / n_rounds, 3),
            "wall_per_rnd": round(wall_ms / n_rounds, 3),
        },
        "ms_per_committed_tok": {
            k: round(v / comm_per_rnd, 3) for k, v in {
                "draft_total": draft_per_rnd_ms,
                "dense": cat_ns["dense"] / scale_r,
                "exp_nvfp4": cat_ns["exp_nvfp4"] / scale_r,
                "exp_mxfp8": cat_ns["exp_mxfp8"] / scale_r,
                "attn_global": cat_ns["attn_global"] / scale_r,
                "attn_local": cat_ns["attn_local"] / scale_r,
                "vocab": cat_ns["vocab"] / scale_r,
                "plan_dispatch": cat_ns["plan_dispatch"] / scale_r,
                "fetch_raw": t_fetch_u / scale_r,
                "fetch_hidden": t_hidden / scale_r,
                "fetch_exposed": t_exposed / scale_r,
                "commit_ctx_gpu": commit_gpu_per_rnd_ms,
                "host_launch_sync": host_total_ms / n_rounds,
                "wall_per_tok": wall_ms / n_rounds,
            }.items()
        }
    }


for name in ["trace-ordinary", "trace-sequential7", "trace-folded-1", "trace-folded-2", "trace-grouped", "trace-folded-4", "trace-folded-7", "trace-factorized-1", "trace-factorized-7", "trace-gemv", "trace-prefill", "trace-16k"]:
    if (ROOT / name / "cupti.tsv").is_file():
        res = analyze(name)
        print(json.dumps(res))
