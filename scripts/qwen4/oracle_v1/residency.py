#!/usr/bin/env python3
"""Multi-capacity residency, transfer cost, and prefetch deadline simulation for Qwen4-35B-A3B."""

from __future__ import annotations

from collections import OrderedDict
import numpy as np

from .trace_format import QWEN4_NE, QWEN4_TRUNK_LAYERS

TRUNK_EXPERT_MIB = 1.625       # 1,703,936 B (IQ4_XS gate+up + Q4_K down)
MTP_EXPERT_MIB = 2.0625        # 528 MiB / 256 (blk.40 Q5_K)
LAYER_COMPUTE_US = 360.0       # ~14.47 ms async GPU decode / 40 layers
PCIE_CLEAN_GB_S = 24.0         # PCIe 4.0 x16 DMA ceiling (~67.7 us per 1.625 MiB expert)
PCIE_MMAP_THRASH_GB_S = 3.9    # Q1 empirical moe-cache-tune upload rate under 16 GiB mmap pressure

DEFAULT_CAPACITIES_MIB = (2048, 4096, 6144, 8192)


def slots_for_capacity(cap_mib: int) -> int:
    return max(1, int((cap_mib * 1048576) // int(round(TRUNK_EXPERT_MIB * 1048576))))


def simulate_lru_residency(
    topk_ids: np.ndarray,
    active_mask: np.ndarray | None = None,
    cap_mib: int = 6144,
    n_layers: int = QWEN4_TRUNK_LAYERS,
    n_expert: int = QWEN4_NE,
) -> dict[str, np.ndarray]:
    """Simulate global LRU cache across (step, layer) and record resident bitmasks BEFORE step t,l runs.

    Returns:
      resident_before: bool [T, L, NE] (True if expert already in GPU cache prior to routing)
      misses: int16 [T, L] (number of cold misses in top-K)
      transfer_mib: float32 [T, L]
      hit_rate_pct: float
    """
    T = topk_ids.shape[0]
    n_slots = slots_for_capacity(cap_mib)
    resident_before = np.zeros((T, n_layers, n_expert), dtype=np.bool_)
    misses = np.zeros((T, n_layers), dtype=np.int16)
    lru: OrderedDict[int, None] = OrderedDict()

    tot_hits = 0
    tot_lookups = 0
    for t in range(T):
        mask = int(active_mask[t]) if active_mask is not None else ((1 << n_layers) - 1)
        for il in range(n_layers):
            if not ((mask >> il) & 1):
                continue
            # Snapshot layer residency bitmask prior to admitting cold misses
            base = il * n_expert
            for key in lru:
                if base <= key < base + n_expert:
                    resident_before[t, il, key - base] = True

            miss_c = 0
            for eid in topk_ids[t, il]:
                e = int(eid)
                key = base + e
                tot_lookups += 1
                if key in lru:
                    lru.move_to_end(key)
                    tot_hits += 1
                else:
                    miss_c += 1
                    lru[key] = None
                    if len(lru) > n_slots:
                        lru.popitem(last=False)
            misses[t, il] = miss_c

    return {
        "cap_mib": np.int32(cap_mib),
        "n_slots": np.int32(n_slots),
        "resident_before": resident_before,
        "misses": misses,
        "transfer_mib": misses.astype(np.float32) * TRUNK_EXPERT_MIB,
        "hit_rate_pct": np.float32((100.0 * tot_hits / tot_lookups) if tot_lookups > 0 else 0.0),
    }


def simulate_multi_capacity(
    topk_ids: np.ndarray,
    active_mask: np.ndarray | None = None,
    capacities: tuple[int, ...] = DEFAULT_CAPACITIES_MIB,
) -> dict:
    """Compute residency masks, nonresident miss counts, and lead-time deadline targets."""
    T, L_all, _ = topk_ids.shape
    L = min(L_all, QWEN4_TRUNK_LAYERS)
    res_masks = np.zeros((len(capacities), T, L, QWEN4_NE), dtype=np.bool_)
    misses_all = np.zeros((len(capacities), T, L), dtype=np.int16)
    hit_rates = {}
    for ci, cap in enumerate(capacities):
        sim = simulate_lru_residency(topk_ids, active_mask=active_mask, cap_mib=cap, n_layers=L)
        res_masks[ci] = sim["resident_before"]
        misses_all[ci] = sim["misses"]
        hit_rates[str(cap)] = float(sim["hit_rate_pct"])

    # Static Config-B tier reference (--n-cpu-moe 25: layers 0..24 host, 26..39 GPU resident)
    static_b_host = np.zeros((L,), dtype=np.bool_)
    static_b_host[:25] = True

    return {
        "capacities": np.array(capacities, dtype=np.int32),
        "resident_before": res_masks,       # [C, T, L, NE] bool
        "misses": misses_all,               # [C, T, L] int16
        "transfer_mib": misses_all.astype(np.float32) * TRUNK_EXPERT_MIB,
        "hit_rates_pct": hit_rates,
        "static_config_b_host_layers": static_b_host,
    }


def deadline_budget_experts(lead_k: int, pcie_gb_s: float = PCIE_CLEAN_GB_S) -> float:
    """How many 1.625 MiB experts fit inside lead_k * 360 us GPU compute slack."""
    window_s = (lead_k * LAYER_COMPUTE_US) * 1e-6
    bytes_budget = window_s * (pcie_gb_s * 1e9)
    return float(bytes_budget / (TRUNK_EXPERT_MIB * 1048576.0))


def summarize_mct1_capacities(mct1_path: str, capacities: tuple[int, ...] = DEFAULT_CAPACITIES_MIB) -> dict:
    """Run ClassLRU and static-offload residency comparison on an existing Q1 MCT1 trace."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import analyze_qwen4_routing as aqr

    mct = aqr.load_moe_cache_tune_module()
    routes, meta = aqr.decode_records_from_mct1(mct1_path, mct)
    stats = aqr.summarize_routing_matrix(routes, meta["n_expert"])
    sims = []
    for cap in capacities:
        lru = simulate_lru_residency(routes, cap_mib=cap, n_layers=routes.shape[1], n_expert=meta["n_expert"])
        miss_arr = lru["misses"]
        sims.append({
            "cache_mib": cap,
            "n_slots": int(lru["n_slots"]),
            "hit_rate_pct": float(lru["hit_rate_pct"]),
            "mean_misses_per_tok": float(miss_arr.sum(axis=1).mean()),
            "mean_miss_mib_per_tok": float(miss_arr.sum(axis=1).mean() * TRUNK_EXPERT_MIB),
            "p95_layer_misses": float(np.percentile(miss_arr, 95)),
            "clean_pcie_k1_overflow_pct": float(100.0 * np.mean(miss_arr > deadline_budget_experts(1))),
            "clean_pcie_k2_overflow_pct": float(100.0 * np.mean(miss_arr > deadline_budget_experts(2))),
            "clean_pcie_k4_overflow_pct": float(100.0 * np.mean(miss_arr > deadline_budget_experts(4))),
        })
    return {"meta": meta, "stats": stats.__dict__, "capacities": sims}
