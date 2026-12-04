#!/usr/bin/env python3
"""Audit Qwen4 routing distributions, ClassLRU hit rates, and oracle feasibility."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib.util
import json
import math
import os
import struct
import sys

import numpy as np

MCT1_MAGIC = b"MCT1"
MAX_LAYERS_ORACLE = 48
MAX_K_ORACLE = 10
MAX_U_ORACLE = 2560
ORACLE_STEP_DTYPE = np.dtype([
    ("topk_ids", "<u2", (MAX_LAYERS_ORACLE, MAX_K_ORACLE)),
    ("topk_scores", "<u2", (MAX_LAYERS_ORACLE, MAX_K_ORACLE)),
    ("u", "<f2", (MAX_LAYERS_ORACLE, MAX_U_ORACLE)),
])


def load_moe_cache_tune_module():
    script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(script_dir, "moe-cache-tune.py")
    spec = importlib.util.spec_from_file_location("moe_cache_tune", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass
class TraceStats:
    n_layers: int
    n_expert: int
    n_expert_used: int
    n_steps: int
    mean_entropy_norm: float
    mean_gini: float
    mean_k80: float
    mean_k95: float
    mean_adjacent_step_overlap: float
    mean_cross_layer_top1_cond_purity: float


def gini_coeff(counts: np.ndarray) -> float:
    tot = float(counts.sum())
    if tot <= 0.0:
        return 0.0
    s = np.sort(counts.astype(np.float64))
    n = len(s)
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * s) / (n * tot)) - (n + 1.0) / n)


def k_for_mass(probs_desc: np.ndarray, mass: float) -> int:
    csum = np.cumsum(probs_desc)
    return int(np.searchsorted(csum, mass, side="left")) + 1


def summarize_routing_matrix(routes: np.ndarray, n_expert: int) -> TraceStats:
    """Summarize [T, L, K] decode routing matrix across entropy, Gini, mass, and temporal reuse."""
    T, L, K = routes.shape
    entropies = []
    ginis = []
    k80s = []
    k95s = []
    overlaps = []
    cond_purities = []
    max_ent = math.log2(n_expert)

    for il in range(L):
        layer_ids = routes[:, il, :].ravel()
        counts = np.bincount(layer_ids, minlength=n_expert)
        probs = counts / max(1, counts.sum())
        nz = probs[probs > 0]
        ent = float(-np.sum(nz * np.log2(nz)))
        entropies.append(ent / max_ent if max_ent > 0 else 0.0)
        ginis.append(gini_coeff(counts))
        desc = np.sort(probs)[::-1]
        k80s.append(k_for_mass(desc, 0.80))
        k95s.append(k_for_mass(desc, 0.95))

        if T > 1:
            ov = []
            for t in range(1, T):
                a = set(routes[t - 1, il].tolist())
                b = set(routes[t, il].tolist())
                ov.append(len(a & b) / float(K))
            overlaps.append(float(np.mean(ov)))

    for il in range(1, L):
        top0_prev = routes[:, il - 1, 0]
        top0_curr = routes[:, il, 0]
        # Measure how strongly prev-layer rank-0 expert predicts curr-layer top-K set
        by_prev: dict[int, np.ndarray] = {}
        for t in range(T):
            p = int(top0_prev[t])
            if p not in by_prev:
                by_prev[p] = np.zeros(n_expert, dtype=np.int64)
            by_prev[p][routes[t, il]] += 1
        hits = sum(int(np.sort(c)[-K:].sum()) for c in by_prev.values())
        cond_purities.append(hits / float(max(1, T * K)))

    return TraceStats(
        n_layers=L,
        n_expert=n_expert,
        n_expert_used=K,
        n_steps=T,
        mean_entropy_norm=float(np.mean(entropies)),
        mean_gini=float(np.mean(ginis)),
        mean_k80=float(np.mean(k80s)),
        mean_k95=float(np.mean(k95s)),
        mean_adjacent_step_overlap=float(np.mean(overlaps)) if overlaps else 0.0,
        mean_cross_layer_top1_cond_purity=float(np.mean(cond_purities)) if cond_purities else 0.0,
    )


def decode_records_from_mct1(path: str, mct_mod) -> tuple[np.ndarray, dict]:
    n_layer_hdr, n_expert_used, groups, recs = mct_mod.read_trace(path)
    n_expert = max(g.n_expert for g in groups)
    active_layers = sorted({il for il, n_used, ids in recs if n_used > 0 and len(ids) == n_used})
    if not active_layers:
        raise ValueError(f"no single-token decode records found in {path}")
    # Collect single-token decode steps (len(ids) == n_used across active layers)
    by_step: list[dict[int, list[int]]] = []
    cur: dict[int, list[int]] = {}
    for il, n_used, ids in recs:
        if n_used <= 0 or len(ids) != n_used:
            continue
        if il in cur:
            if len(cur) == len(active_layers):
                by_step.append(cur)
            cur = {}
        cur[il] = ids[:n_expert_used]
    if len(cur) == len(active_layers):
        by_step.append(cur)
    if not by_step:
        raise ValueError(f"no full single-token decode steps found in {path}")
    mat = np.zeros((len(by_step), len(active_layers), n_expert_used), dtype=np.int64)
    for t, step in enumerate(by_step):
        for idx_l, il in enumerate(active_layers):
            mat[t, idx_l] = step[il]
    return mat, {
        "groups": len(groups),
        "n_layer_hdr": n_layer_hdr,
        "n_active_layers": len(active_layers),
        "n_expert": n_expert,
        "n_expert_used": n_expert_used,
    }


def evaluate_oracle_probe(u: np.ndarray, topk_ids: np.ndarray, n_layer: int, n_expert: int, k_used: int, seed: int = 42) -> dict:
    """Measure cross-layer u[t, il-1] -> topk[t, il] predictability using a PyTorch MLP probe."""
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        return {"available": False, "reason": "torch not installed"}

    T = topk_ids.shape[0]
    if T < 32:
        return {"available": False, "reason": f"need >= 32 decode steps, got {T}"}

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d_in = u.shape[-1]
    split = int(0.8 * T)
    recall_rows = []
    # Sample representative layers evenly across trunk (up to 6 probes for fast turnaround)
    probe_layers = sorted(set(np.linspace(1, n_layer - 1, min(6, max(1, n_layer - 1)), dtype=int).tolist()))

    for il in probe_layers:
        x_tr = torch.from_numpy(u[:split, il - 1].astype(np.float32)).to(device)
        x_va = torch.from_numpy(u[split:, il - 1].astype(np.float32)).to(device)
        y_tr_ids = torch.from_numpy(topk_ids[:split, il].astype(np.int64)).to(device)
        y_va_ids = topk_ids[split:, il]

        y_tr = torch.zeros((split, n_expert), device=device, dtype=torch.float32)
        y_tr.scatter_(1, y_tr_ids, 1.0)

        # Bottleneck oracle probe mirroring Oracle V3 capacity scaling without Inkling weights
        model = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, 256),
            nn.SiLU(),
            nn.Linear(256, n_expert),
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
        loss_fn = nn.BCEWithLogitsLoss()

        model.train()
        bs = min(128, split)
        for _epoch in range(25):
            perm = torch.randperm(split, device=device)
            for s0 in range(0, split, bs):
                idx = perm[s0:s0 + bs]
                opt.zero_grad()
                loss = loss_fn(model(x_tr[idx]), y_tr[idx])
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            pred = torch.topk(model(x_va), k=k_used, dim=-1).indices.cpu().numpy()
        hits = [len(set(pred[i].tolist()) & set(y_va_ids[i].tolist())) / float(k_used) for i in range(len(y_va_ids))]
        recall_rows.append({"layer": int(il), f"recall_at_{k_used}": float(np.mean(hits))})

    return {
        "available": True,
        "device": str(device),
        "probe_layers": recall_rows,
        f"mean_recall_at_{k_used}": float(np.mean([r[f"recall_at_{k_used}"] for r in recall_rows])),
    }


def simulate_cache_sweep(mct_mod, mct_path: str | None, synth_routes: np.ndarray | None, mib_list: list[int], cpu_share: float) -> list[dict]:
    if mct_path is not None:
        trace = mct_mod.read_trace(mct_path)
        _n_layer, n_used, groups, _recs = trace
        active_gib = sum(len(g.layers) * n_used * g.expert_bytes for g in groups) / float(1024**3)
        rows = []
        skip = mct_mod.trace_tokens(trace) // 4
        for mib in mib_list:
            up_gib, cpu_gib = mct_mod.replay(trace, mib, cpu_share, skip)
            miss_gib = up_gib + cpu_gib
            rows.append({
                "cache_mib": mib,
                "cpu_share": cpu_share,
                "upload_mib_per_tok": up_gib * 1024.0,
                "cpu_mib_per_tok": cpu_gib * 1024.0,
                "miss_mib_per_tok": miss_gib * 1024.0,
                "hit_rate_pct": max(0.0, 100.0 * (1.0 - miss_gib / active_gib)) if active_gib > 0 else 0.0,
            })
        return rows

    # Standalone ClassLRU fallback over synthetic/numpy trace (1.625 MiB per Qwen4 expert)
    assert synth_routes is not None
    T, L, K = synth_routes.shape
    expert_bytes = 1_703_936
    q_share = int(round(cpu_share * 65536.0))
    n_cpu_fn = lambda m: (m * q_share + 32768) >> 16
    n_zero = min(K, 64) if q_share > 0 else 0
    rows = []
    for mib in mib_list:
        n_slots = (mib * 1024 * 1024) // expert_bytes
        lru = mct_mod.ClassLRU(list(range(L)), 256, max(K * L, n_slots))
        hits = 0
        misses = 0
        warmup = T // 4
        for t in range(T):
            for il in range(L):
                up, cpu_cnt = lru.plan(il, synth_routes[t, il].tolist(), K, n_zero, n_cpu_fn)
                if t >= warmup:
                    m_step = up + cpu_cnt
                    misses += m_step
                    hits += max(0, K - m_step)
        tot = hits + misses
        rows.append({
            "cache_mib": mib,
            "cpu_share": cpu_share,
            "slots": max(K * L, n_slots),
            "hits": hits,
            "misses": misses,
            "hit_rate_pct": (100.0 * hits / tot) if tot else 0.0,
        })
    return rows


def run_synthetic_self_test(mct_mod) -> dict:
    rng = np.random.default_rng(42)
    T, L, N_EXP, K, D = 160, 40, 256, 8, 256
    # Power-law prior + sticky hidden state to verify all metrics end-to-end
    base_probs = 1.0 / (np.arange(1, N_EXP + 1) ** 1.05)
    base_probs /= base_probs.sum()
    u = rng.normal(0.0, 0.3, size=(T, L, D)).astype(np.float16)
    W = rng.normal(0.0, 1.0, size=(L, D, N_EXP)).astype(np.float32)
    routes = np.zeros((T, L, K), dtype=np.int64)
    prior_logits = np.log(base_probs)
    for t in range(T):
        if t > 0:
            u[t] = 0.4 * u[t - 1] + 0.6 * u[t]
        for il in range(L):
            src = u[t, il - 1] if il > 0 else u[t, 0]
            logits = src.astype(np.float32) @ W[il] + prior_logits
            routes[t, il] = np.argsort(logits)[-K:][::-1]

    stats = summarize_routing_matrix(routes, N_EXP)
    cache_rows = simulate_cache_sweep(mct_mod, None, routes, [2048, 4096, 6144, 7168], cpu_share=0.0)
    probe = evaluate_oracle_probe(u, routes, L, N_EXP, K)
    return {"mode": "synthetic_self_test", "stats": stats.__dict__, "class_lru_sweep": cache_rows, "oracle_probe": probe}


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze Qwen4 routing distribution and oracle feasibility.")
    ap.add_argument("--mct1", default=None, help="Path to LLAMA_MOE_CACHE_TRACE (.mct1) file")
    ap.add_argument("--oracle-bin", default=None, help="Optional path to MOE_ORACLE_TRACE (MoeTraceStep) file")
    ap.add_argument("--d-model", type=int, default=2048)
    ap.add_argument("--n-layers", type=int, default=40)
    ap.add_argument("--n-expert", type=int, default=256)
    ap.add_argument("--n-expert-used", type=int, default=8)
    ap.add_argument("--cache-mibs", type=int, nargs="+", default=[2048, 4096, 6144, 7168])
    ap.add_argument("--cpu-share", type=float, default=0.0)
    ap.add_argument("--synthetic-self-test", action="store_true")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    mct_mod = load_moe_cache_tune_module()

    if args.synthetic_self_test:
        rep = run_synthetic_self_test(mct_mod)
    elif args.mct1 or args.oracle_bin:
        rep = {"mode": "trace"}
        if args.mct1:
            mat, meta = decode_records_from_mct1(args.mct1, mct_mod)
            stats = summarize_routing_matrix(mat, meta["n_expert"])
            rep["mct1_meta"] = meta
            rep["stats"] = stats.__dict__
            rep["class_lru_sweep"] = simulate_cache_sweep(mct_mod, args.mct1, None, args.cache_mibs, args.cpu_share)
        if args.oracle_bin:
            raw = np.fromfile(args.oracle_bin, dtype=ORACLE_STEP_DTYPE)
            routes = raw["topk_ids"][:, :args.n_layers, :args.n_expert_used].astype(np.int64)
            u = raw["u"][:, :args.n_layers, :args.d_model]
            rep["oracle_steps"] = int(len(raw))
            rep["oracle_stats"] = summarize_routing_matrix(routes, args.n_expert).__dict__
            rep["oracle_probe"] = evaluate_oracle_probe(u, routes, args.n_layers, args.n_expert, args.n_expert_used)
    else:
        ap.error("specify --mct1, --oracle-bin, or --synthetic-self-test")
        return 2

    txt = json.dumps(rep, indent=2)
    print(txt)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
