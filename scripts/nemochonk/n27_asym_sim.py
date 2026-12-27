#!/usr/bin/env python3
"""N27 P2/P3/P5: Trace-driven asymmetric expert residency simulator using REAL .n27a activation masks.

Compares at IDENTICAL RAM/VRAM budgets:
  - Full-pair baseline (GPU + Full Host)
  - Split Full Host + Skeleton Host (W_up + scale_plane + top-p% W_down)
  - Evaluates exact SSD bytes AND request counts using OUT-OF-DOMAIN per-expert column order
    (fit on `fit_name`, never on test trace!) under:
      * ideal_col:   exact active cold column nibbles (384 B each) - information floor
      * slab4k_g0:   exact active 4 KiB slabs (10 cols/page), no coalescing
      * slab4k_g4:   gap<=4 coalesced 4 KiB slabs
      * contig_tail: 1 sequential read of the entire cold (1-p) W_down tail
"""

import argparse
import json
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
from n27_analyze_p0 import load_n27a, unpack_bits

PAIR_BYTES = 3342336
UP_BYTES = 1671168
DOWN_NIBBLE_BYTES = 1572864
SCALE_BYTES = 98304
PAGE = 4096
N_SLABS = 410  # 10 cols * 384B = 3840B <= 4096B


def build_fit_orders(fit_recs: np.ndarray) -> dict[tuple[int, int], np.ndarray]:
    """Fit per-expert channel frequency order from a SEPARATE training domain (zero leakage)."""
    freq: dict[tuple[int, int], np.ndarray] = {}
    for i in range(len(fit_recs)):
        il = int(fit_recs["il"][i])
        eids = fit_recs["expert_ids"][i]
        if np.any(eids < 0):
            continue
        for k in range(10):
            key = (il, int(eids[k]))
            b = unpack_bits(fit_recs["nz_f32"][i, k]).astype(np.int32)
            if key in freq:
                freq[key] += b
            else:
                freq[key] = b
    return {k: np.argsort(-v, kind="stable") for k, v in freq.items()}


def count_runs_coalesced(active_bool: np.ndarray, max_gap: int) -> tuple[int, int]:
    idx = np.flatnonzero(active_bool)
    if len(idx) == 0:
        return 0, 0
    if len(idx) == 1:
        return 1, 1
    gaps = np.diff(idx) - 1
    runs = 1 + int(np.sum(gaps > max_gap))
    pages = len(idx) + int(np.sum(gaps[gaps <= max_gap]))
    return runs, pages


def precompute_cold_stats(recs: np.ndarray, fit_orders: dict, keep_p: float):
    """For each (rec, k) compute cold-tail bytes/pages/reqs using out-of-domain fit_orders (fallback: identity)."""
    keep_cols = int(round(4096 * keep_p))
    # Quantize to full 4 KiB slabs of 10 cols
    keep_slabs = keep_cols // 10
    keep_cols = min(4096, keep_slabs * 10)
    cold_slabs = N_SLABS - keep_slabs
    pad = N_SLABS * 10 - 4096

    n_rec = len(recs)
    # Arrays shaped (n_rec, 10)
    cold_act = np.zeros((n_rec, 10), dtype=np.int32)
    pg_g0 = np.zeros((n_rec, 10), dtype=np.int32)
    req_g0 = np.zeros((n_rec, 10), dtype=np.int32)
    pg_g4 = np.zeros((n_rec, 10), dtype=np.int32)
    req_g4 = np.zeros((n_rec, 10), dtype=np.int32)
    full_pg_g0 = np.zeros((n_rec, 10), dtype=np.int32)
    full_req_g0 = np.zeros((n_rec, 10), dtype=np.int32)

    for i in range(n_rec):
        il = int(recs["il"][i])
        eids = recs["expert_ids"][i]
        for k in range(10):
            eid = int(eids[k])
            b = unpack_bits(recs["nz_f32"][i, k])
            ord_k = fit_orders.get((il, eid))
            bp = b[ord_k] if ord_k is not None else b
            slabs = np.pad(bp, (0, pad)).reshape(N_SLABS, 10).any(axis=-1)
            r0f, p0f = count_runs_coalesced(slabs, 0)
            full_pg_g0[i, k] = p0f
            full_req_g0[i, k] = r0f
            if cold_slabs > 0:
                cold_act[i, k] = int(bp[keep_cols:].sum())
                cs = slabs[keep_slabs:]
                r0, p0 = count_runs_coalesced(cs, 0)
                r4, p4 = count_runs_coalesced(cs, 4)
                pg_g0[i, k] = p0
                req_g0[i, k] = r0
                pg_g4[i, k] = p4
                req_g4[i, k] = r4
    # Skeleton byte footprint in RAM: W_up + scale_plane (if p>0) + keep_slabs*4096
    # Wait: if keep_p == 0, still need scale_plane OR fetch scales on demand. Charge scales inside skel for p>0.
    skel_bytes = UP_BYTES + (SCALE_BYTES if keep_slabs > 0 else 0) + keep_slabs * PAGE
    contig_cold_bytes = cold_slabs * PAGE + (0 if keep_slabs > 0 else SCALE_BYTES)
    return dict(
        keep_p=keep_p, keep_cols=keep_cols, keep_slabs=keep_slabs, cold_slabs=cold_slabs,
        skel_bytes=skel_bytes, contig_cold_bytes=contig_cold_bytes,
        cold_act=cold_act, pg_g0=pg_g0, req_g0=req_g0, pg_g4=pg_g4, req_g4=req_g4,
        full_pg_g0=full_pg_g0, full_req_g0=full_req_g0,
    )


def sim_split_lru(keys_seq: np.ndarray, stats: dict, gpu_slots: int, host_bytes: int,
                  skel_ram_frac: float, skel_policy: str = "promote") -> dict:
    """Two-tier LRU + optional Skeleton RAM tier at exact fixed RAM byte budget `host_bytes`.

    skel_policy:
      - "promote": on Skel hit, fetch cold tail and promote to GPU (demote GPU LRU -> Full -> Skel).
                   Strictly exact for contig_tail; lower-bound proxy for g0/g4/ideal since discarded slabs aren't retained.
      - "stay":    on Skel hit, fetch ONLY active cold slabs (g0/g4/ideal), execute via scratch, KEEP expert in Skel
                   (never pollutes GPU/Full with rare cold experts!). 100% physically faithful for g0/g4/ideal!
      - "2nd_hit": on 1st Skel hit, stay (read active cold slabs); on 2nd Skel hit within window, read contig_tail and promote!
    """
    n_rec, topk = keys_seq.shape
    n_steps = n_rec / 28.0
    skel_bytes = stats["skel_bytes"]

    cap_skel_bytes = int(host_bytes * skel_ram_frac)
    cap_full_bytes = host_bytes - cap_skel_bytes
    h_full = cap_full_bytes // PAIR_BYTES
    h_skel = (cap_skel_bytes // skel_bytes) if skel_ram_frac > 0 else 0

    gpu = OrderedDict()
    full_h = OrderedDict()
    skel_h = OrderedDict()  # key -> skel_hit_count

    def demote_to_skel(k):
        if h_skel <= 0:
            return
        if k in skel_h:
            skel_h.move_to_end(k)
            return
        if len(skel_h) >= h_skel:
            skel_h.popitem(last=False)
        skel_h[k] = 0

    def demote_to_full(k):
        if h_full <= 0:
            demote_to_skel(k)
            return
        if k in full_h:
            full_h.move_to_end(k)
            return
        if len(full_h) >= h_full:
            vk, _ = full_h.popitem(last=False)
            demote_to_skel(vk)
        full_h[k] = None

    gpu_hits = 0
    full_hits = 0
    skel_hits = 0
    skel_promotes = 0
    cold_misses = 0

    b_ideal = 0
    b_g0 = 0
    b_g4 = 0
    b_contig = 0
    r_g0 = 0
    r_g4 = 0
    r_contig = 0

    ca = stats["cold_act"]
    pg0 = stats["pg_g0"]
    rq0 = stats["req_g0"]
    pg4 = stats["pg_g4"]
    rq4 = stats["req_g4"]
    contig_cb = stats["contig_cold_bytes"]

    for i in range(n_rec):
        for k_idx in range(topk):
            key = int(keys_seq[i, k_idx])
            if key in gpu:
                gpu_hits += 1
                gpu.move_to_end(key)
            elif key in full_h:
                full_hits += 1
                del full_h[key]
                if len(gpu) >= gpu_slots:
                    vk, _ = gpu.popitem(last=False)
                    demote_to_full(vk)
                gpu[key] = None
            elif key in skel_h:
                skel_hits += 1
                hits_cnt = skel_h[key] + 1
                do_promote = (skel_policy == "promote") or (skel_policy == "2nd_hit" and hits_cnt >= 2)
                if do_promote:
                    skel_promotes += 1
                    del skel_h[key]
                    # For 2nd_hit promotion, we must read the full contiguous cold tail to install in GPU/Full.
                    if skel_policy == "2nd_hit":
                        b_ideal += contig_cb
                        b_g0 += contig_cb
                        b_g4 += contig_cb
                        b_contig += contig_cb
                        r_g0 += 1
                        r_g4 += 1
                        r_contig += 1
                    else:
                        cb_ideal = int(ca[i, k_idx]) * 384 + (SCALE_BYTES if stats["keep_slabs"] == 0 else 0)
                        cb_g0 = int(pg0[i, k_idx]) * PAGE + (SCALE_BYTES if stats["keep_slabs"] == 0 else 0)
                        cb_g4 = int(pg4[i, k_idx]) * PAGE + (SCALE_BYTES if stats["keep_slabs"] == 0 else 0)
                        b_ideal += cb_ideal
                        b_g0 += cb_g0
                        b_g4 += cb_g4
                        b_contig += contig_cb
                        r_g0 += int(rq0[i, k_idx])
                        r_g4 += int(rq4[i, k_idx])
                        r_contig += 1
                    if len(gpu) >= gpu_slots:
                        vk, _ = gpu.popitem(last=False)
                        demote_to_full(vk)
                    gpu[key] = None
                else:
                    skel_h[key] = hits_cnt
                    skel_h.move_to_end(key)
                    cb_ideal = int(ca[i, k_idx]) * 384 + (SCALE_BYTES if stats["keep_slabs"] == 0 else 0)
                    cb_g0 = int(pg0[i, k_idx]) * PAGE + (SCALE_BYTES if stats["keep_slabs"] == 0 else 0)
                    cb_g4 = int(pg4[i, k_idx]) * PAGE + (SCALE_BYTES if stats["keep_slabs"] == 0 else 0)
                    b_ideal += cb_ideal
                    b_g0 += cb_g0
                    b_g4 += cb_g4
                    b_contig += contig_cb
                    r_g0 += int(rq0[i, k_idx])
                    r_g4 += int(rq4[i, k_idx])
                    r_contig += 1
            else:
                cold_misses += 1
                b_ideal += PAIR_BYTES
                b_g0 += PAIR_BYTES
                b_g4 += PAIR_BYTES
                b_contig += PAIR_BYTES
                r_g0 += 1
                r_g4 += 1
                r_contig += 1
                if len(gpu) >= gpu_slots:
                    vk, _ = gpu.popitem(last=False)
                    demote_to_full(vk)
                gpu[key] = None

    return dict(
        keep_p=stats["keep_p"],
        skel_ram_frac=skel_ram_frac,
        skel_policy=skel_policy,
        h_full=h_full,
        h_skel=h_skel,
        total_slots=gpu_slots + h_full + h_skel,
        gpu_hits=gpu_hits,
        full_hits=full_hits,
        skel_hits=skel_hits,
        skel_promotes=skel_promotes,
        cold_misses=cold_misses,
        cold_miss_per_tok=round(cold_misses / n_steps, 2),
        skel_hit_per_tok=round(skel_hits / n_steps, 2),
        mb_ideal=round(b_ideal / 1e6 / n_steps, 2),
        mb_g0=round(b_g0 / 1e6 / n_steps, 2),
        mb_g4=round(b_g4 / 1e6 / n_steps, 2),
        mb_contig=round(b_contig / 1e6 / n_steps, 2),
        req_g0_tok=round(r_g0 / n_steps, 1),
        req_g4_tok=round(r_g4 / n_steps, 1),
        req_contig_tok=round(r_contig / n_steps, 1),
    )


# Measured Foxin 512 GB NVMe O_DIRECT io_uring QD=16 latency (us per request) vs request bytes
FOXIN_BS = np.array([4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1671168, 3342336], dtype=np.float64)
FOXIN_QD16_GBS = np.array([0.096, 0.242, 0.443, 0.543, 0.456, 0.670, 0.946, 1.322, 1.683, 1.716], dtype=np.float64)
FOXIN_QD16_US = FOXIN_BS / (FOXIN_QD16_GBS * 1e9) * 1e6


def est_req_us(n_bytes: float, n_reqs: float) -> float:
    """Estimate Foxin NVMe service time (us) at QD=16 from measured block-size curve."""
    if n_reqs <= 0 or n_bytes <= 0:
        return 0.0
    avg_bs = n_bytes / n_reqs
    us_per_req = float(np.interp(avg_bs, FOXIN_BS, FOXIN_QD16_US))
    return n_reqs * us_per_req


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("act_dir", type=Path)
    ap.add_argument("--fit", default="code")
    ap.add_argument("--test", nargs="+", default=["reasoning", "prose", "structured", "64k", "128k"])
    ap.add_argument("--gpu", type=int, default=1685)
    ap.add_argument("--host-mib", type=int, default=11776)
    ap.add_argument("--policy", choices=("stay", "2nd_hit", "promote"), default="stay")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    fit_recs = load_n27a(args.act_dir / f"{args.fit}.n27a")
    fit_orders = build_fit_orders(fit_recs)
    print(f"Built out-of-domain column orders from {args.fit}: {len(fit_orders)} experts (policy={args.policy})")

    host_bytes = args.host_mib * 1024 * 1024
    # Subtract 10 landing slots matching N24/N25/N26 accounting
    host_bytes -= 10 * PAIR_BYTES
    results = {}

    for name in args.test:
        path = args.act_dir / f"{name}.n27a"
        if not path.exists():
            continue
        recs = load_n27a(path)
        recs = recs[np.all(recs["expert_ids"] >= 0, axis=1)]
        keys_seq = recs["il"][:, None] * 512 + recs["expert_ids"]
        n_steps = len(recs) / 28.0
        print(f"\n=== {name} ({n_steps:.0f} steps, fit={args.fit}, gpu={args.gpu}, host={args.host_mib} MiB, pol={args.policy}) ===")
        rows = []
        # Baseline full-pair LRU
        st0 = precompute_cold_stats(recs, fit_orders, 1.0)
        base = sim_split_lru(keys_seq, st0, args.gpu, host_bytes, 0.0, args.policy)
        base["ms_g0"] = round(est_req_us(base["mb_g0"] * 1e6, base["req_g0_tok"]) / 1000.0, 2)
        base["ms_g4"] = round(est_req_us(base["mb_g4"] * 1e6, base["req_g4_tok"]) / 1000.0, 2)
        base["ms_contig"] = round(est_req_us(base["mb_contig"] * 1e6, base["req_contig_tok"]) / 1000.0, 2)
        rows.append(base)
        print(f"  BASE p=1.00 f=0.00 | K={base['total_slots']} (F={base['h_full']} S={base['h_skel']}) | miss={base['cold_miss_per_tok']:5.2f}/t | mb={base['mb_contig']:6.2f} MB/{base['req_contig_tok']:5.1f}r ({base['ms_contig']:5.2f} ms SSD)")
        for keep_p in (0.0, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875):
            st = precompute_cold_stats(recs, fit_orders, keep_p)
            for frac in (0.25, 0.50, 0.75, 1.00):
                r = sim_split_lru(keys_seq, st, args.gpu, host_bytes, frac, args.policy)
                # Compute SSD service time separately for cold misses (3.19 MiB sequential) + skel hits (measured avg_bs)
                cold_ms = r["cold_miss_per_tok"] * (PAIR_BYTES / 1.716e9 * 1000.0)
                skel_req_g0 = r["req_g0_tok"] - r["cold_miss_per_tok"]
                skel_mb_g0 = r["mb_g0"] - r["cold_miss_per_tok"] * (PAIR_BYTES / 1e6)
                skel_req_g4 = r["req_g4_tok"] - r["cold_miss_per_tok"]
                skel_mb_g4 = r["mb_g4"] - r["cold_miss_per_tok"] * (PAIR_BYTES / 1e6)
                skel_req_c = r["req_contig_tok"] - r["cold_miss_per_tok"]
                skel_mb_c = r["mb_contig"] - r["cold_miss_per_tok"] * (PAIR_BYTES / 1e6)
                r["ms_g0"] = round(cold_ms + est_req_us(skel_mb_g0 * 1e6, skel_req_g0) / 1000.0, 2)
                r["ms_g4"] = round(cold_ms + est_req_us(skel_mb_g4 * 1e6, skel_req_g4) / 1000.0, 2)
                r["ms_contig"] = round(cold_ms + est_req_us(skel_mb_c * 1e6, skel_req_c) / 1000.0, 2)
                rows.append(r)
                if frac in (0.50, 1.00):
                    print(f"       p={keep_p:.3f} f={frac:.2f} | K={r['total_slots']} (F={r['h_full']:4d} S={r['h_skel']:4d}) | miss={r['cold_miss_per_tok']:5.2f} sk={r['skel_hit_per_tok']:5.2f} | g0={r['mb_g0']:6.2f}/{r['req_g0_tok']:6.1f}r ({r['ms_g0']:5.1f}ms) | g4={r['mb_g4']:6.2f}/{r['req_g4_tok']:5.1f}r ({r['ms_g4']:5.1f}ms) | ctg={r['mb_contig']:6.2f} ({r['ms_contig']:5.1f}ms)")
        results[name] = rows
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
