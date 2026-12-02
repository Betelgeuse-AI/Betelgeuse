#!/usr/bin/env python3
"""Offline baselines, causal cache replay, prefetch timing model, and Belady OPT comparison."""

from __future__ import annotations

import json
import os
from collections import deque
from pathlib import Path
import numpy as np

DATA_DIR = Path(os.environ.get("BETELGEUSE_DATA_DIR", Path.home() / "fluxaeros-data")) / "phase2_oracle_data"

NL, NE, TOPK, NCALLS, NOUTER = 24, 128, 8, 48, 12
NV_BYTES, MX_BYTES = 4_478_976, 8_211_456
PCIE_B_PER_US = 23_000.0  # 23.0 GB/s = 23,000 B/us measured k_fetch H2D ceiling

ORACLE_DTYPE = np.dtype([
    ("tok_in", "<i4"), ("pos", "<i4"), ("next_tok", "<i4"), ("req_id", "<i4"),
    ("h", "<f2", (7, 2304)), ("ids", "u1", (48, 8)), ("wts", "<f2", (48, 8)),
    ("rl", "<f2", (12, 128)), ("res", "<u8", (12, 2)), ("miss", "u1", 12), ("pad", "<u4"),
])
assert ORACLE_DTYPE.itemsize == 36704


def outer_visit(oi: int) -> int:
    return oi if oi < 6 else (42 + (oi - 6))


def outer_bytes(oi: int) -> int:
    return NV_BYTES if oi < 8 else MX_BYTES


def unpack_res_mask(res_u64: np.ndarray) -> np.ndarray:
    """Convert [N, 12, 2] uint64 bitmasks -> [N, 12, 128] bool."""
    bits = np.arange(64, dtype=np.uint64)
    lo = ((res_u64[:, :, 0:1] >> bits) & 1).astype(bool)
    hi = ((res_u64[:, :, 1:2] >> bits) & 1).astype(bool)
    return np.concatenate([lo, hi], axis=2)


def eval_score_matrix(steps: np.ndarray, res_mask: np.ndarray, scores: np.ndarray,
                      oi_begin: int, oi_end: int, is_prob: bool = True) -> dict:
    """Evaluate [N, (oi_end-oi_begin), 128] scores against actual selections & misses."""
    n = len(steps)
    nl_t = oi_end - oi_begin
    scores = scores.reshape(n, nl_t, NE)

    top8_hit = 0
    miss_tot = 0
    k_hits = [0, 0, 0]
    k_bytes_pf = [0, 0, 0]
    k_bytes_hit = [0, 0, 0]
    taus = [0.20, 0.30, 0.40, 0.50]
    t_hits = [0, 0, 0, 0]
    t_bytes_pf = [0, 0, 0, 0]
    t_bytes_hit = [0, 0, 0, 0]

    for i in range(n):
        for li in range(nl_t):
            oi = oi_begin + li
            vis = outer_visit(oi)
            eb = outer_bytes(oi)
            sel = np.zeros(NE, dtype=bool)
            sel[steps["ids"][i, vis]] = True
            res = res_mask[i, oi]
            miss_tot += int(np.sum(sel & (~res)))

            sc = scores[i, li]
            top8 = np.argpartition(sc, -TOPK)[-TOPK:]
            top8_hit += int(np.sum(sel[top8]))

            nonres_idx = np.flatnonzero(~res)
            nr_ord = nonres_idx[np.argsort(-sc[nonres_idx], kind="mergesort")]
            for ki, kv in enumerate((1, 2, 4)):
                cand = nr_ord[:kv]
                h = int(np.sum(sel[cand]))
                k_hits[ki] += h
                k_bytes_pf[ki] += len(cand) * eb
                k_bytes_hit[ki] += h * eb

            if is_prob:
                for ti, th in enumerate(taus):
                    cand = nonres_idx[sc[nonres_idx] >= th]
                    h = int(np.sum(sel[cand]))
                    t_hits[ti] += h
                    t_bytes_pf[ti] += len(cand) * eb
                    t_bytes_hit[ti] += h * eb

    out = {
        "top8_recall": top8_hit / max(1, n * nl_t * TOPK),
        "miss_per_tok": miss_tot / max(1, n),
        "miss_rec_k": [h / max(1, miss_tot) for h in k_hits],
        "bprec_k": [h / max(1, b) for h, b in zip(k_bytes_hit, k_bytes_pf)],
    }
    if is_prob:
        out["tau"] = taus
        out["miss_rec_tau"] = [h / max(1, miss_tot) for h in t_hits]
        out["bprec_tau"] = [h / max(1, b) if b > 0 else 0.0 for h, b in zip(t_bytes_hit, t_bytes_pf)]
        out["mb_tok_tau"] = [b / (1e6 * max(1, n)) for b in t_bytes_pf]
    return out


def compute_statistical_baselines(tr: np.ndarray, ev: np.ndarray, res_ev: np.ndarray):
    n_ev = len(ev)
    # Collect target binary selection [N, 12, 128]
    def get_sel(arr):
        sel = np.zeros((len(arr), NOUTER, NE), dtype=np.float32)
        for oi in range(NOUTER):
            vis = outer_visit(oi)
            rows = np.arange(len(arr))[:, None]
            sel[rows, oi, arr["ids"][:, vis]] = 1.0
        return sel

    sel_tr = get_sel(tr)
    sel_ev = get_sel(ev)

    # 1. Static Frequency on train
    static_freq = sel_tr.mean(axis=0)  # [12, 128]
    sc_static = np.broadcast_to(static_freq[None, :, :], (n_ev, NOUTER, NE)).copy()

    # 2. Online Prev-Token Recency on eval (reset at prompt boundary)
    sc_recency = np.zeros((n_ev, NOUTER, NE), dtype=np.float32)
    for i in range(n_ev):
        if i > 0 and ev["req_id"][i] == ev["req_id"][i - 1]:
            sc_recency[i] = sel_ev[i - 1]
        else:
            sc_recency[i] = static_freq

    # 3. Online Decayed-LFU (decay=0.96, cap=4.0 -> /4.0 to [0,1] score)
    sc_dlfu = np.zeros((n_ev, NOUTER, NE), dtype=np.float32)
    cnt = np.zeros((NOUTER, NE), dtype=np.float32)
    for i in range(n_ev):
        if i == 0 or ev["req_id"][i] != ev["req_id"][i - 1]:
            cnt = static_freq * 4.0
        sc_dlfu[i] = np.clip(cnt / 4.0, 0.0, 1.0)
        cnt = cnt * 0.96
        cnt = np.minimum(4.0, cnt + sel_ev[i])

    # 4. Per-layer Markov transition P(e at t | e_prev at t-1) fit on train
    # Count co-occurrences C[oi, e_prev, e_cur] over adjacent pairs in train
    P_markov = np.zeros((NOUTER, NE, NE), dtype=np.float32)
    pair_mask = np.zeros(len(tr), dtype=bool)
    pair_mask[1:] = (tr["req_id"][1:] == tr["req_id"][:-1]) & (tr["pos"][1:] == tr["pos"][:-1] + 1)
    idx_p = np.flatnonzero(pair_mask)
    for oi in range(NOUTER):
        A = sel_tr[idx_p - 1, oi]  # [Np, 128]
        B = sel_tr[idx_p, oi]      # [Np, 128]
        co = A.T @ B               # [128, 128]
        denom = np.maximum(1.0, A.sum(axis=0)[:, None])
        # Average over 8 active previous experts per layer -> conditional probability approx
        P_markov[oi] = (co + 0.05 * static_freq[oi][None, :]) / (denom + 0.05)

    sc_markov = np.zeros((n_ev, NOUTER, NE), dtype=np.float32)
    for i in range(n_ev):
        if i > 0 and ev["req_id"][i] == ev["req_id"][i - 1]:
            for oi in range(NOUTER):
                prev_e = ev["ids"][i - 1, outer_visit(oi)]
                # Noisy-OR approximation from independent conditional contributions clipped to [0,1]
                probs = P_markov[oi, prev_e]  # [8, 128]
                sc_markov[i, oi] = 1.0 - np.prod(1.0 - np.clip(probs, 0.0, 0.99), axis=0)
        else:
            sc_markov[i] = static_freq

    # 5. Same-token Loop41 -> Coda empirical co-selection P(coda | visit_41 ids)
    P_loop41 = np.zeros((6, NE, NE), dtype=np.float32)
    loop41_tr = np.zeros((len(tr), NE), dtype=np.float32)
    rows_tr = np.arange(len(tr))[:, None]
    loop41_tr[rows_tr, tr["ids"][:, 41]] = 1.0
    for li in range(6):
        oi = 6 + li
        co = loop41_tr.T @ sel_tr[:, oi]
        denom = np.maximum(1.0, loop41_tr.sum(axis=0)[:, None])
        P_loop41[li] = (co + 0.05 * static_freq[oi][None, :]) / (denom + 0.05)

    sc_loop41 = np.zeros((n_ev, 6, NE), dtype=np.float32)
    for i in range(n_ev):
        l41 = ev["ids"][i, 41]
        for li in range(6):
            probs = P_loop41[li, l41]
            # Average Bayesian update / normalized score (scale down since 8 cues aren't independent)
            sc_loop41[i, li] = np.clip(probs.mean(axis=0) * 1.5, 0.0, 1.0)

    print("\n=== HISTORICAL / STATISTICAL BASELINES ON CODA (oi=6..11) [held-out eval] ===")
    for name, arr in [
        ("StaticFreq (train)", sc_static[:, 6:12]),
        ("PrevTok Recency", sc_recency[:, 6:12]),
        ("Online dLFU(0.96,4)", sc_dlfu[:, 6:12]),
        ("Markov Bigram", sc_markov[:, 6:12]),
        ("SameTok Loop41->Coda", sc_loop41),
    ]:
        m = eval_score_matrix(ev, res_ev, arr, 6, 12, is_prob=True)
        print(f"{name:26s} | Top8 {100*m['top8_recall']:5.2f}% | "
              f"MissRec@1/2/4 {100*m['miss_rec_k'][0]:5.1f}/{100*m['miss_rec_k'][1]:5.1f}/{100*m['miss_rec_k'][2]:5.1f}% | "
              f"BPrec@1/2/4 {100*m['bprec_k'][0]:5.1f}/{100*m['bprec_k'][1]:5.1f}/{100*m['bprec_k'][2]:5.1f}%")

    print("\n=== HISTORICAL / STATISTICAL BASELINES ON PRELUDE (oi=0..5) [held-out eval] ===")
    for name, arr in [
        ("StaticFreq (train)", sc_static[:, 0:6]),
        ("PrevTok Recency", sc_recency[:, 0:6]),
        ("Online dLFU(0.96,4)", sc_dlfu[:, 0:6]),
        ("Markov Bigram", sc_markov[:, 0:6]),
    ]:
        m = eval_score_matrix(ev, res_ev, arr, 0, 6, is_prob=True)
        print(f"{name:26s} | Top8 {100*m['top8_recall']:5.2f}% | "
              f"MissRec@1/2/4 {100*m['miss_rec_k'][0]:5.1f}/{100*m['miss_rec_k'][1]:5.1f}/{100*m['miss_rec_k'][2]:5.1f}% | "
              f"BPrec@1/2/4 {100*m['bprec_k'][0]:5.1f}/{100*m['bprec_k'][1]:5.1f}/{100*m['bprec_k'][2]:5.1f}%")


class PoolCacheSim:
    """Exact replica of ink2_engine.cu k_cache_plan + dLFU(0.96, cap=4) eviction."""

    def __init__(self, nslot: int, l_lo: int, l_hi: int, init_freq: np.ndarray, decay: float = 0.96):
        self.nslot = nslot
        self.l_lo = l_lo
        self.l_hi = l_hi
        self.decay = decay
        self.nl = l_hi - l_lo
        self.owner = [-1] * nslot
        self.stamp = [0] * nslot
        self.slot_of = [-1] * (self.nl * NE)
        self.cnt = np.zeros(self.nl * NE, dtype=np.float32)
        self.protect = np.zeros(self.nl * NE, dtype=bool)
        self.inflight_pin = np.zeros(self.nl * NE, dtype=bool)
        self.evict_bonus = np.zeros(self.nl * NE, dtype=np.float32)
        self.clk = 0

        # Warm initialize top-nslot experts by route frequency (matching engine init)
        order = np.argsort(-init_freq.reshape(-1), kind="mergesort")
        for s in range(min(nslot, len(order))):
            k = int(order[s])
            self.owner[s] = k
            self.slot_of[k] = s
            self.clk += 1
            self.stamp[s] = self.clk
            self.cnt[k] = min(4.0, float(init_freq.reshape(-1)[k]) * 4.0)

    def decay_token(self):
        self.cnt *= self.decay
        self.protect[:] = False
        self.inflight_pin[:] = False
        self.evict_bonus[:] = 0.0

    def _pick_victim(self, pinned: set[int]) -> int:
        best_score = None
        best_s = -1
        for pass_idx in range(2):
            for s in range(self.nslot):
                if s in pinned:
                    continue
                o = self.owner[s]
                if o >= 0 and self.inflight_pin[o] and pass_idx == 0:
                    continue
                if o >= 0:
                    base_c = float(self.cnt[o]) + float(self.evict_bonus[o])
                    if self.protect[o]:
                        qcnt = 131072 + min(131071, int(base_c * 256.0))
                    else:
                        qcnt = min(131071, int(base_c * 256.0))
                else:
                    qcnt = 0
                score = (qcnt, self.stamp[s], s)
                if best_score is None or score < best_score:
                    best_score = score
                    best_s = s
            if best_s >= 0:
                break
        return best_s

    def access_visit(self, li: int, ids: np.ndarray, is_prefetch: bool = False, pin_inflight: bool = False) -> tuple[int, int]:
        """Process demand (or prefetch) list of experts in local layer li.
        Returns (hits_or_already_res, misses_fetched)."""
        pinned = set()
        misses = []
        hits = 0
        seen = set()
        for e in ids:
            e = int(e)
            if e in seen:
                continue
            seen.add(e)
            key = li * NE + e
            sl = self.slot_of[key]
            if not is_prefetch:
                self.cnt[key] = min(4.0, float(self.cnt[key]) + 1.0)
                self.inflight_pin[key] = False
            if sl >= 0:
                self.clk += 1
                self.stamp[sl] = self.clk
                pinned.add(sl)
                hits += 1
            else:
                misses.append(e)

        fetched = 0
        for e in misses:
            v = self._pick_victim(pinned)
            if v < 0:
                break
            old = self.owner[v]
            if old >= 0:
                self.slot_of[old] = -1
                self.inflight_pin[old] = False
            key = li * NE + e
            self.owner[v] = key
            self.slot_of[key] = v
            self.clk += 1
            self.stamp[v] = self.clk
            if pin_inflight:
                self.inflight_pin[key] = True
            pinned.add(v)
            fetched += 1
        return hits, fetched


def belady_opt_misses(access_seq: list[tuple[int, int]], nslot: int, init_freq: np.ndarray) -> int:
    """Offline Belady OPT on a fixed-size expert pool with same initial warm population."""
    # Map each unique key to sorted deque of future step indices
    future: dict[int, deque[int]] = {}
    for idx, (li, e) in enumerate(access_seq):
        key = li * NE + int(e)
        if key not in future:
            future[key] = deque()
        future[key].append(idx)

    # Deduplicate per visit? Wait: 8 distinct experts per visit, 1 visit can hold up to 8 pinned slots.
    # For an accurate lower bound matching PoolCacheSim visit-by-visit, initialize identical resident set:
    order = np.argsort(-init_freq.reshape(-1), kind="mergesort")
    resident = set(int(order[s]) for s in range(min(nslot, len(order))))
    misses = 0
    INF = 10**12
    for idx, (li, e) in enumerate(access_seq):
        key = li * NE + int(e)
        future[key].popleft()
        if key in resident:
            continue
        misses += 1
        if len(resident) >= nslot:
            # Evict key whose next appearance is farthest in the future
            far_key = -1
            far_pos = -1
            for rk in resident:
                dq = future.get(rk)
                nxt = dq[0] if dq else INF
                if nxt > far_pos:
                    far_pos = nxt
                    far_key = rk
            resident.remove(far_key)
        resident.add(key)
    return misses


def simulate_policy(tr: np.ndarray, ev: np.ndarray, init_freq: np.ndarray,
                    nv_slots: int, mx_slots: int,
                    coda_probs: np.ndarray | None = None,
                    prelude_probs: np.ndarray | None = None,
                    tau_pre: float = 1.1, tau_coda_nv: float = 1.1, tau_mx: float = 1.1,
                    coda_window_us: float = 3500.0,
                    prelude_window_us: float = 2530.0,
                    protect_tau: float = 1.1,
                    evict_bonus_w: float = 0.0,
                    pin_inflight: bool = True,
                    max_pf_bytes_pre: float = 1e12,
                    max_pf_bytes_coda: float = 1e12,
                    pred_overhead_us: float = 0.0,
                    max_pf_per_layer: int = 8) -> dict:
    """Simulate full eval sequence across 328 NV / 165 MX slots (minus predictor slot penalty)."""
    nv_init = init_freq[:8]
    mx_init = init_freq[8:12]
    nv_cache = PoolCacheSim(nv_slots, 0, 8, nv_init, 0.96)
    mx_cache = PoolCacheSim(mx_slots, 0, 4, mx_init, 0.96)

    n = len(ev)
    dem_miss_nv = 0
    dem_miss_mx = 0
    dem_pre_miss_nv = 0
    dem_coda_miss_nv = 0
    pf_nv = 0
    pf_mx = 0
    pf_useful_nv = 0
    pf_useful_mx = 0
    coda_exposed_us = 0.0
    prelude_exposed_us = 0.0

    LAYER_HIT_OVERLAP_US = 112.5

    prelude_pred_for_step = {}
    if prelude_probs is not None:
        p_idx = 0
        for i in range(n - 1):
            if ev["req_id"][i + 1] == ev["req_id"][i] and ev["pos"][i] + 1 == ev["pos"][i + 1]:
                prelude_pred_for_step[i + 1] = prelude_probs[p_idx]
                p_idx += 1

    for i in range(n):
        if i != 0 and ev["req_id"][i] == ev["req_id"][i - 1]:
            nv_cache.decay_token()
            mx_cache.decay_token()

        # Optional eviction bonus / protection BEFORE Prelude
        if i in prelude_pred_for_step:
            pp = prelude_pred_for_step[i].reshape(6, NE)
            if evict_bonus_w > 0.0:
                nv_cache.evict_bonus[:6 * NE] = pp.reshape(-1) * evict_bonus_w
            if protect_tau <= 1.0:
                for li in range(6):
                    for e in np.flatnonzero(pp[li] >= protect_tau):
                        nv_cache.protect[li * NE + int(e)] = True

        # Next-token Prelude prefetch during previous token's unembed window (~2.53 ms)
        pre_pf_us = 0.0
        if i in prelude_pred_for_step and tau_pre <= 1.0:
            pp = prelude_pred_for_step[i].reshape(6, NE)
            sel_all_pre = [set(int(x) for x in ev["ids"][i, oi]) for oi in range(6)]
            cands = []
            for li in range(6):
                for e in range(NE):
                    if nv_cache.slot_of[li * NE + e] < 0 and pp[li, e] >= tau_pre:
                        cands.append((float(pp[li, e]), li, e))
            cands.sort(reverse=True)
            per_l = [0] * 6
            chosen = [[] for _ in range(6)]
            budget = 0.0
            for sc, li, e in cands:
                if per_l[li] < max_pf_per_layer and budget + NV_BYTES <= max_pf_bytes_pre:
                    chosen[li].append(e)
                    per_l[li] += 1
                    budget += NV_BYTES
            for li in range(6):
                if chosen[li]:
                    _, f = nv_cache.access_visit(li, np.array(chosen[li]), is_prefetch=True, pin_inflight=pin_inflight)
                    pf_nv += f
                    pre_pf_us += f * (NV_BYTES / PCIE_B_PER_US)
                    for e in chosen[li]:
                        if e in sel_all_pre[li]:
                            pf_useful_nv += 1

        # Demand Prelude L0..5
        pre_tok_us = max(0.0, pre_pf_us - prelude_window_us)
        for oi in range(6):
            _, m = nv_cache.access_visit(oi, ev["ids"][i, oi], is_prefetch=False)
            dem_miss_nv += m
            dem_pre_miss_nv += m
            if m > 0:
                pre_tok_us += max(0.0, m * (NV_BYTES / PCIE_B_PER_US) - LAYER_HIT_OVERLAP_US)
        prelude_exposed_us += pre_tok_us

        # Optional eviction bonus / protection BEFORE Coda (for L18..23)
        if coda_probs is not None:
            cp = coda_probs[i].reshape(6, NE)
            if evict_bonus_w > 0.0:
                nv_cache.evict_bonus[6 * NE:8 * NE] = cp[:2].reshape(-1) * evict_bonus_w
                mx_cache.evict_bonus[:] = cp[2:].reshape(-1) * evict_bonus_w
            if protect_tau <= 1.0:
                for li in range(6):
                    oi = 6 + li
                    cache = nv_cache if oi < 8 else mx_cache
                    cl = (6 + li) if oi < 8 else (li - 2)
                    for e in np.flatnonzero(cp[li] >= protect_tau):
                        cache.protect[cl * NE + int(e)] = True

        # Coda prediction during recurrent loop pass idle window
        coda_pf_us = 0.0
        if coda_probs is not None and (tau_coda_nv <= 1.0 or tau_mx <= 1.0):
            cp = coda_probs[i].reshape(6, NE)
            cands = []
            for li in range(6):
                oi = 6 + li
                th = tau_coda_nv if oi < 8 else tau_mx
                cache = nv_cache if oi < 8 else mx_cache
                cl = (6 + li) if oi < 8 else (li - 2)
                eb = NV_BYTES if oi < 8 else MX_BYTES
                if th > 1.0:
                    continue
                for e in range(NE):
                    if cache.slot_of[cl * NE + e] < 0 and cp[li, e] >= th:
                        # Expected gain per byte proportional to p / (1 if NV else 1.833)
                        cands.append((float(cp[li, e]) / (eb / NV_BYTES), li, e, eb))
            cands.sort(reverse=True)
            per_l = [0] * 6
            chosen = [[] for _ in range(6)]
            budget = 0.0
            for sc, li, e, eb in cands:
                if per_l[li] < max_pf_per_layer and budget + eb <= max_pf_bytes_coda:
                    chosen[li].append(e)
                    per_l[li] += 1
                    budget += eb
            for li in range(6):
                if not chosen[li]:
                    continue
                oi = 6 + li
                vis = outer_visit(oi)
                sel_set = set(int(x) for x in ev["ids"][i, vis])
                if oi < 8:
                    _, f = nv_cache.access_visit(6 + li, np.array(chosen[li]), is_prefetch=True, pin_inflight=pin_inflight)
                    pf_nv += f
                    coda_pf_us += f * (NV_BYTES / PCIE_B_PER_US)
                    for e in chosen[li]:
                        if e in sel_set:
                            pf_useful_nv += 1
                else:
                    _, f = mx_cache.access_visit(li - 2, np.array(chosen[li]), is_prefetch=True, pin_inflight=pin_inflight)
                    pf_mx += f
                    coda_pf_us += f * (MX_BYTES / PCIE_B_PER_US)
                    for e in chosen[li]:
                        if e in sel_set:
                            pf_useful_mx += 1

        # Demand Coda L18..23
        coda_tok_us = max(0.0, coda_pf_us - coda_window_us)
        for li in range(6):
            oi = 6 + li
            vis = outer_visit(oi)
            if oi < 8:
                _, m = nv_cache.access_visit(6 + li, ev["ids"][i, vis], is_prefetch=False)
                dem_miss_nv += m
                dem_coda_miss_nv += m
                if m > 0:
                    coda_tok_us += max(0.0, m * (NV_BYTES / PCIE_B_PER_US) - LAYER_HIT_OVERLAP_US)
            else:
                _, m = mx_cache.access_visit(li - 2, ev["ids"][i, vis], is_prefetch=False)
                dem_miss_mx += m
                if m > 0:
                    coda_tok_us += max(0.0, m * (MX_BYTES / PCIE_B_PER_US) - LAYER_HIT_OVERLAP_US)
        coda_exposed_us += coda_tok_us

    tot_dem_bytes = dem_miss_nv * NV_BYTES + dem_miss_mx * MX_BYTES
    tot_pf_bytes = pf_nv * NV_BYTES + pf_mx * MX_BYTES
    tot_h2d_mb_tok = (tot_dem_bytes + tot_pf_bytes) / (1e6 * n)
    exposed_ms_tok = (prelude_exposed_us + coda_exposed_us) / (1000.0 * n) + pred_overhead_us / 1000.0
    return {
        "nv_slots": nv_slots,
        "mx_slots": mx_slots,
        "dem_miss_nv": dem_miss_nv / n,
        "dem_pre_nv": dem_pre_miss_nv / n,
        "dem_coda_nv": dem_coda_miss_nv / n,
        "dem_miss_mx": dem_miss_mx / n,
        "pf_nv": pf_nv / n,
        "pf_mx": pf_mx / n,
        "pf_bprec": ((pf_useful_nv * NV_BYTES + pf_useful_mx * MX_BYTES) / tot_pf_bytes) if tot_pf_bytes > 0 else 0.0,
        "dem_mb_tok": tot_dem_bytes / (1e6 * n),
        "tot_mb_tok": tot_h2d_mb_tok,
        "exposed_ms_tok": exposed_ms_tok,
    }


def main():
    tr = np.fromfile(DATA_DIR / "train/oracle_traj.bin", dtype=ORACLE_DTYPE)
    ev = np.fromfile(DATA_DIR / "eval/oracle_traj.bin", dtype=ORACLE_DTYPE)
    print(f"Loaded train={len(tr)}, eval={len(ev)}")

    res_ev = unpack_res_mask(ev["res"])
    compute_statistical_baselines(tr, ev, res_ev)

    # Initial warm pool frequency from train split
    init_freq = np.zeros((NOUTER, NE), dtype=np.float32)
    rows_tr = np.arange(len(tr))[:, None]
    for oi in range(NOUTER):
        vis = outer_visit(oi)
        np.add.at(init_freq[oi], tr["ids"][rows_tr, vis], 1.0)
    init_freq /= float(len(tr))

    # Actual engine miss statistics recorded in oracle_traj.bin
    act_miss = ev["miss"]  # [N, 12]
    act_nv_miss = act_miss[:, :8].sum(axis=1).mean()
    act_pre_nv = act_miss[:, :6].sum(axis=1).mean()
    act_coda_nv = act_miss[:, 6:8].sum(axis=1).mean()
    act_mx_miss = act_miss[:, 8:12].sum(axis=1).mean()
    act_mb = (act_nv_miss * NV_BYTES + act_mx_miss * MX_BYTES) / 1e6
    print(f"\n=== ACTUAL LIVE BEL-SERVER MISS PROFILE ON HELD-OUT EVAL ===")
    print(f"Total Misses: NV {act_nv_miss:.2f}/tok (Prelude {act_pre_nv:.2f} + Coda {act_coda_nv:.2f}), "
          f"MX {act_mx_miss:.2f}/tok | Traffic {act_mb:.1f} MB/tok")

    # Closed-loop simulator calibration vs real bel-server (328 NV, 165 MX slots)
    NV_BASE, MX_BASE = 328, 165
    base = simulate_policy(tr, ev, init_freq, NV_BASE, MX_BASE)

    # Offline Belady OPT on identical 328 NV + 165 MX slots
    nv_seq, mx_seq = [], []
    for i in range(len(ev)):
        for oi in range(8):
            vis = outer_visit(oi)
            for e in ev["ids"][i, vis]:
                nv_seq.append((oi, int(e)))
        for oi in range(8, 12):
            vis = outer_visit(oi)
            for e in ev["ids"][i, vis]:
                mx_seq.append((oi - 8, int(e)))
    opt_nv = belady_opt_misses(nv_seq, NV_BASE, init_freq[:8]) / len(ev)
    opt_mx = belady_opt_misses(mx_seq, MX_BASE, init_freq[8:12]) / len(ev)
    opt_mb = (opt_nv * NV_BYTES + opt_mx * MX_BYTES) / 1e6

    print(f"\n=== CLOSED-LOOP PREDICTIVE CACHE & EVICTION SIMULATION (Equal VRAM Budget) ===")
    print(f"Baseline dLFU(328 NV + 165 MX): demNV={base['dem_miss_nv']:.2f} (Pre {base['dem_pre_nv']:.2f} + Coda {base['dem_coda_nv']:.2f}), "
          f"demMX={base['dem_miss_mx']:.2f} | Dem={base['dem_mb_tok']:.1f} MB/tok | EstExposed={base['exposed_ms_tok']:.3f} ms/tok")
    print(f"Belady OPT   (328 NV + 165 MX): demNV={opt_nv:.2f}, demMX={opt_mx:.2f} | OptTraffic={opt_mb:.1f} MB/tok")

    p_coda_t0_lin = np.fromfile(DATA_DIR / "eval_probs_coda_tap0_lin.bin", dtype=np.float32).reshape(len(ev), 6 * NE)
    p_coda_t0_mlp = np.fromfile(DATA_DIR / "eval_probs_coda_tap0_mlp256.bin", dtype=np.float32).reshape(len(ev), 6 * NE)
    p_coda_t0_hst = np.fromfile(DATA_DIR / "eval_probs_coda_tap0_hist.bin", dtype=np.float32).reshape(len(ev), 6 * NE)
    p_coda_t3_lin = np.fromfile(DATA_DIR / "eval_probs_coda_tap3_lin.bin", dtype=np.float32).reshape(len(ev), 6 * NE)
    p_coda_t3_mlp = np.fromfile(DATA_DIR / "eval_probs_coda_tap3_mlp256.bin", dtype=np.float32).reshape(len(ev), 6 * NE)
    p_coda_t3_hst = np.fromfile(DATA_DIR / "eval_probs_coda_tap3_hist.bin", dtype=np.float32).reshape(len(ev), 6 * NE)
    p_pre_t6_lin = np.fromfile(DATA_DIR / "eval_probs_prelude_tap6_lin.bin", dtype=np.float32).reshape(-1, 6 * NE)
    p_pre_t6_mlp = np.fromfile(DATA_DIR / "eval_probs_prelude_tap6_mlp256.bin", dtype=np.float32).reshape(-1, 6 * NE)
    p_pre_t6_hst = np.fromfile(DATA_DIR / "eval_probs_prelude_tap6_hist.bin", dtype=np.float32).reshape(-1, 6 * NE)

    # Note on equal VRAM slot accounting:
    # 1 NV slot = 4.27 MiB, 1 MX slot = 7.83 MiB.
    # ResMLP-256 = 1.50 MiB (+ Wres 3.38 MiB = 4.88 MiB, ~1-2 NV slots); Linear = 3.38 MiB (1 NV slot);
    # Zero-slot small ResMLP/RRR or 1-slot deduction (327 NV) vs 2-slot deduction (326 NV) shown explicitly!
    p_coda_t0_small = np.fromfile(DATA_DIR / "eval_probs_coda_tap0_small.bin", dtype=np.float32).reshape(len(ev), 6 * NE)
    p_pre_t6_small = np.fromfile(DATA_DIR / "eval_probs_prelude_tap6_small.bin", dtype=np.float32).reshape(-1, 6 * NE)

    # Strict equal VRAM slot accounting:
    # - ResMLP-256+Hist (with 3072->768 W_res) = 6.38 MiB each -> 12.75 MiB pair -> 3 NV slots deducted (325 NV)
    # - MLP-128+Hist (no W_res) = 0.94 MiB each -> 1.88 MiB pair -> 1 NV slot deducted (327 NV) or even 0 if using scratch headroom
    # - Linear = 3.38 MiB -> 1 NV slot deducted (327 NV)
    configs = [
        # (label, nv, mx, coda_p, pre_p, t_pre, t_cnv, t_mx, cwin, prot, ebonus, cap_pre, cap_coda, oh)
        ("EvictProt Only (dLFU+4P, small 327 NV)",    327, 165, p_coda_t0_small, p_pre_t6_small, 1.1, 1.1, 1.1, 10500.0, 1.1, 4.0, 1e12, 1e12, 27.0),
        ("EvictProt Only (dLFU+4P, Res256H 325 NV)",  325, 165, p_coda_t0_hst,   p_pre_t6_hst,   1.1, 1.1, 1.1, 10500.0, 1.1, 4.0, 1e12, 1e12, 34.0),
        ("Prelude-Only tap6 Hist t=0.35 (326 NV)",    326, 165, None,            p_pre_t6_hst,   0.35, 1.1, 1.1, 3500.0, 1.1, 0.0, 58e6, 0.0,  17.0),
        ("Prelude-Only tap6 Small128H t=0.35 (327NV)",327, 165, None,            p_pre_t6_small, 0.35, 1.1, 1.1, 3500.0, 1.1, 0.0, 58e6, 0.0,  13.5),
        ("Coda-Only tap0 Hist (10.5ms) t=.35/.35 326",326, 165, p_coda_t0_hst,   None,           1.1, 0.35, 0.35,10500.0, 1.1, 0.0, 0.0,  240e6,17.0),
        ("Both Small128H t=(.35,.40,.40) 327 NV",     327, 165, p_coda_t0_small, p_pre_t6_small, 0.35, 0.40, 0.40,10500.0, 1.1, 0.0, 58e6, 240e6,27.0),
        ("Both Small128H+Ev2x t=(.35,.40,.40) 327 NV",327, 165, p_coda_t0_small, p_pre_t6_small, 0.35, 0.40, 0.40,10500.0, 1.1, 2.0, 58e6, 240e6,27.0),
        ("Both Res256H+Ev2x t=(.35,.40,.40) 325 NV",  325, 165, p_coda_t0_hst,   p_pre_t6_hst,   0.35, 0.40, 0.40,10500.0, 1.1, 2.0, 58e6, 240e6,34.0),
        ("Both Res256H+Ev2x t=(.40,.45,.45) 325 NV",  325, 165, p_coda_t0_hst,   p_pre_t6_hst,   0.40, 0.45, 0.45,10500.0, 1.1, 2.0, 58e6, 240e6,34.0),
    ]
    for label, nv_s, mx_s, cp, pp, t_pre, t_cnv, t_mx, cwin, ptau, ebw, cap_p, cap_c, oh in configs:
        r = simulate_policy(tr, ev, init_freq, nv_s, mx_s, cp, pp, t_pre, t_cnv, t_mx, cwin, 2530.0, ptau, ebw, True, cap_p, cap_c, oh)
        # Also compute 7% DRAM/SM contention cost on overlapped prefetch duration (pf_bytes / 23e3 * 0.07)
        pf_ms = (r['pf_nv'] * NV_BYTES + r['pf_mx'] * MX_BYTES) / (PCIE_B_PER_US * 1000.0)
        cont_ms = 0.07 * pf_ms
        d_ms = r["exposed_ms_tok"] - base["exposed_ms_tok"]
        d_ms_adj = d_ms + cont_ms
        print(f"{label:44s} | demNV={r['dem_miss_nv']:4.2f} demMX={r['dem_miss_mx']:4.2f} | "
              f"PF={r['pf_nv']:4.2f}nv+{r['pf_mx']:4.2f}mx ({100*r['pf_bprec']:4.1f}%) | "
              f"H2D={r['tot_mb_tok']:5.1f} MB | Exp={r['exposed_ms_tok']:5.3f} ms ({d_ms:+.3f}, w/cont {d_ms_adj:+.3f})")


if __name__ == "__main__":
    main()
