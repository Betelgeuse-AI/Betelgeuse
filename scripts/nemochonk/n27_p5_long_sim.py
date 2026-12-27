#!/usr/bin/env python3
"""N27 P5: Trace-driven 1,023-step long-context asymmetric residency simulator.

Replays real archived N25 1,023-step MCT1 traces (64k_an_1024, 64k_code_1024, 128k_an_1024)
at exact fixed RAM/VRAM budgets (1,685 GPU + 11,776 MiB host minus 10 landing slots),
parameterized by REAL measured cold-tail costs from .n27a captures under three regimes:
  1. within_session (upper bound for online/dynamic column tracking)
  2. cross_ctx      (64k -> 128k, same task family)
  3. cross_dom      (code -> 128k, worst-case domain + context shift)
And reports exact bytes/token (ideal_col, slab4k_g0, slab4k_g4, contig_tail) +
modeled Foxin NVMe QD=16 service time (ms/tok).
"""

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent))
from n26_atlas import measured
from n27_analyze_p0 import load_n27a, unpack_bits
from n27_asym_sim import (
    PAIR_BYTES, UP_BYTES, SCALE_BYTES, PAGE, N_SLABS,
    build_fit_orders, count_runs_coalesced, est_req_us,
)


def measure_cold_tail_profile(fit_recs: np.ndarray, test_recs: np.ndarray, same_session: bool = False) -> dict:
    """Measure real mean cold-tail (active_cols, g0_pages, g0_reqs, g4_pages, g4_reqs) for each keep_p."""
    pad = N_SLABS * 10 - 4096
    profile = {}

    if same_session:
        visits = {}
        for i in range(len(test_recs)):
            il = int(test_recs["il"][i])
            eids = test_recs["expert_ids"][i]
            if np.any(eids < 0):
                continue
            for k in range(10):
                key = (il, int(eids[k]))
                visits.setdefault(key, []).append(unpack_bits(test_recs["nz_f32"][i, k]))
        eval_pairs = []
        for key, vs in visits.items():
            if len(vs) < 8:
                continue
            mid = len(vs) // 2
            tr = np.stack(vs[:mid], axis=0).sum(axis=0)
            ord_k = np.argsort(-tr, kind="stable")
            for b in vs[mid:]:
                eval_pairs.append(b[ord_k])
    else:
        orders = build_fit_orders(fit_recs)
        eval_pairs = []
        for i in range(len(test_recs)):
            il = int(test_recs["il"][i])
            eids = test_recs["expert_ids"][i]
            if np.any(eids < 0):
                continue
            for k in range(10):
                key = (il, int(eids[k]))
                if key not in orders:
                    continue
                b = unpack_bits(test_recs["nz_f32"][i, k])
                eval_pairs.append(b[orders[key]])

    arr = np.stack(eval_pairs, axis=0)  # (N, 4096)
    slabs = np.pad(arr, ((0, 0), (0, pad))).reshape(len(arr), N_SLABS, 10).any(axis=-1)
    print(f"  profile n_eval={len(arr)} same_session={same_session} mean_active={arr.sum(axis=-1).mean():.1f}")

    for keep_p in (0.0, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875):
        keep_slabs = int(round(4096 * keep_p)) // 10
        keep_cols = min(4096, keep_slabs * 10)
        cold_slabs = N_SLABS - keep_slabs
        skel_bytes = UP_BYTES + (SCALE_BYTES if keep_slabs > 0 else 0) + keep_slabs * PAGE
        contig_cold = cold_slabs * PAGE + (0 if keep_slabs > 0 else SCALE_BYTES)
        cold_act = float(arr[:, keep_cols:].sum(axis=-1).mean())
        cs = slabs[:, keep_slabs:]
        # sample up to 10000 for speed
        sub = cs[: min(10000, len(cs))]
        r0_l, p0_l, r4_l, p4_l = [], [], [], []
        for row in sub:
            r0, p0 = count_runs_coalesced(row, 0)
            r4, p4 = count_runs_coalesced(row, 4)
            r0_l.append(r0); p0_l.append(p0)
            r4_l.append(r4); p4_l.append(p4)
        ideal_b = cold_act * 384.0 + (SCALE_BYTES if keep_slabs == 0 else 0)
        g0_b = float(np.mean(p0_l)) * PAGE + (SCALE_BYTES if keep_slabs == 0 else 0)
        g4_b = float(np.mean(p4_l)) * PAGE + (SCALE_BYTES if keep_slabs == 0 else 0)
        r0_m = float(np.mean(r0_l))
        r4_m = float(np.mean(r4_l))
        profile[keep_p] = dict(
            keep_p=keep_p, keep_slabs=keep_slabs, skel_bytes=skel_bytes,
            cold_act=round(cold_act, 1),
            ideal_b=round(ideal_b, 1),
            g0_b=round(g0_b, 1), g0_req=round(r0_m, 2),
            g4_b=round(g4_b, 1), g4_req=round(r4_m, 2),
            contig_b=float(contig_cold),
            g0_us=round(est_req_us(g0_b, r0_m), 1),
            g4_us=round(est_req_us(g4_b, r4_m), 1),
            contig_us=round(est_req_us(contig_cold, 1.0), 1),
        )
    return profile


def sim_long_trace(keys_flat: np.ndarray, n_steps: int, gpu_slots: int, host_bytes: int,
                   prof: dict, keep_p: float, skel_frac: float, policy: str = "stay") -> dict:
    p = prof[keep_p]
    cap_skel = int(host_bytes * skel_frac)
    cap_full = host_bytes - cap_skel
    h_full = cap_full // PAIR_BYTES
    h_skel = (cap_skel // p["skel_bytes"]) if skel_frac > 0 else 0

    gpu = OrderedDict()
    full_h = OrderedDict()
    skel_h = OrderedDict()

    def demote_skel(k):
        if h_skel <= 0:
            return
        if k in skel_h:
            skel_h.move_to_end(k)
            return
        if len(skel_h) >= h_skel:
            skel_h.popitem(last=False)
        skel_h[k] = 0

    def demote_full(k):
        if h_full <= 0:
            demote_skel(k)
            return
        if k in full_h:
            full_h.move_to_end(k)
            return
        if len(full_h) >= h_full:
            vk, _ = full_h.popitem(last=False)
            demote_skel(vk)
        full_h[k] = None

    cold_m = 0
    skel_h_cnt = 0
    skel_prom = 0
    for key in keys_flat:
        ki = int(key)
        if ki in gpu:
            gpu.move_to_end(ki)
        elif ki in full_h:
            del full_h[ki]
            if len(gpu) >= gpu_slots:
                vk, _ = gpu.popitem(last=False)
                demote_full(vk)
            gpu[ki] = None
        elif ki in skel_h:
            skel_h_cnt += 1
            hc = skel_h[ki] + 1
            if policy == "promote" or (policy == "2nd_hit" and hc >= 2):
                skel_prom += 1
                del skel_h[ki]
                if len(gpu) >= gpu_slots:
                    vk, _ = gpu.popitem(last=False)
                    demote_full(vk)
                gpu[ki] = None
            else:
                skel_h[ki] = hc
                skel_h.move_to_end(ki)
        else:
            cold_m += 1
            if len(gpu) >= gpu_slots:
                vk, _ = gpu.popitem(last=False)
                demote_full(vk)
            gpu[ki] = None

    cm_t = cold_m / n_steps
    sk_t = skel_h_cnt / n_steps
    pr_t = skel_prom / n_steps
    stay_t = sk_t - pr_t
    cold_mb = cm_t * PAIR_BYTES / 1e6
    cold_ms = cm_t * (PAIR_BYTES / 1.716e9 * 1000.0)

    if policy == "2nd_hit":
        mb_ideal = cold_mb + (stay_t * p["ideal_b"] + pr_t * p["contig_b"]) / 1e6
        mb_g0 = cold_mb + (stay_t * p["g0_b"] + pr_t * p["contig_b"]) / 1e6
        mb_g4 = cold_mb + (stay_t * p["g4_b"] + pr_t * p["contig_b"]) / 1e6
        mb_ctg = cold_mb + sk_t * p["contig_b"] / 1e6
        ms_g0 = cold_ms + (stay_t * p["g0_us"] + pr_t * p["contig_us"]) / 1000.0
        ms_g4 = cold_ms + (stay_t * p["g4_us"] + pr_t * p["contig_us"]) / 1000.0
        ms_ctg = cold_ms + sk_t * p["contig_us"] / 1000.0
    else:
        mb_ideal = cold_mb + sk_t * p["ideal_b"] / 1e6
        mb_g0 = cold_mb + sk_t * p["g0_b"] / 1e6
        mb_g4 = cold_mb + sk_t * p["g4_b"] / 1e6
        mb_ctg = cold_mb + sk_t * p["contig_b"] / 1e6
        ms_g0 = cold_ms + sk_t * p["g0_us"] / 1000.0
        ms_g4 = cold_ms + sk_t * p["g4_us"] / 1000.0
        ms_ctg = cold_ms + sk_t * p["contig_us"] / 1000.0

    # Also compute pure "ZERO-COST SKEL" hypothetical bound (what if cold W_down cost 0 bytes?)
    return dict(
        keep_p=keep_p, skel_frac=skel_frac, policy=policy,
        h_full=h_full, h_skel=h_skel, total_slots=gpu_slots + h_full + h_skel,
        cold_t=round(cm_t, 2), skel_t=round(sk_t, 2),
        cold_mb=round(cold_mb, 2),
        mb_ideal=round(mb_ideal, 2),
        mb_g0=round(mb_g0, 2), mb_g4=round(mb_g4, 2), mb_ctg=round(mb_ctg, 2),
        ms_g0=round(ms_g0, 2), ms_g4=round(ms_g4, 2), ms_ctg=round(ms_ctg, 2),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("act_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    r_code = load_n27a(args.act_dir / "code.n27a")
    r_64k = load_n27a(args.act_dir / "64k.n27a")
    r_128k = load_n27a(args.act_dir / "128k.n27a")

    print("=== Measuring calibrated cold-tail profiles on 128k.n27a ===")
    profiles = {
        "within_128k": measure_cold_tail_profile(r_128k, r_128k, same_session=True),
        "xctx_64k_128k": measure_cold_tail_profile(r_64k, r_128k, same_session=False),
        "xdom_code_128k": measure_cold_tail_profile(r_code, r_128k, same_session=False),
    }
    for pname, prof in profiles.items():
        print(f"\nProfile: {pname}")
        for kp, v in prof.items():
            print(f"  p={kp:.3f} skel={v['skel_bytes']/1e6:.2f}MB | cold_act={v['cold_act']:5.1f} | ideal={v['ideal_b']/1024:5.1f}KiB | g0={v['g0_b']/1024:5.1f}KiB/{v['g0_req']:4.1f}r ({v['g0_us']:6.0f}us) | g4={v['g4_b']/1024:5.1f}KiB/{v['g4_req']:4.1f}r ({v['g4_us']:6.0f}us) | ctg={v['contig_b']/1024:6.1f}KiB ({v['contig_us']:5.0f}us)")

    root = Path.home() / "bench"
    cases = [c for c in measured(root) if len(c.x) == 1023]
    host_bytes = 11776 * 1024 * 1024 - 10 * PAIR_BYTES
    gpu_slots = 1685

    all_out = {"profiles": profiles, "traces": {}}
    for c in cases:
        keys_flat = (c.x + np.arange(28)[None, :, None] * 512).ravel()
        n_steps = len(c.x)
        # Baseline full-pair LRU
        base = sim_long_trace(keys_flat, n_steps, gpu_slots, host_bytes, profiles["within_128k"], 0.0, 0.0, "stay")
        print(f"\n=== {c.name} ({n_steps} steps, U={len(np.unique(keys_flat))}) ===")
        print(f"  BASE LRU (K=5369): cold={base['cold_t']:.2f}/t  {base['cold_mb']:.2f} MB/t  ({base['ms_ctg']:.2f} ms SSD)")
        trace_rows = {"base": base, "configs": []}
        for pname in ("within_128k", "xctx_64k_128k", "xdom_code_128k"):
            prof = profiles[pname]
            print(f"  -- {pname} (2nd_hit vs stay, best configs) --")
            best_mb = (999.0, None)
            best_ms = (999.0, None)
            for policy in ("stay", "2nd_hit"):
                for kp in (0.0, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875):
                    for sf in (0.15, 0.30, 0.50, 0.75, 1.00):
                        r = sim_long_trace(keys_flat, n_steps, gpu_slots, host_bytes, prof, kp, sf, policy)
                        r["profile"] = pname
                        trace_rows["configs"].append(r)
                        mb_eff = min(r["mb_g0"], r["mb_g4"], r["mb_ctg"])
                        ms_eff = min(r["ms_g0"], r["ms_g4"], r["ms_ctg"])
                        if mb_eff < best_mb[0]:
                            best_mb = (mb_eff, r)
                        if ms_eff < best_ms[0]:
                            best_ms = (ms_eff, r)
            bm = best_mb[1]; bt = best_ms[1]
            print(f"    BEST MB: p={bm['keep_p']:.3f} f={bm['skel_frac']:.2f} {bm['policy']:7s} K={bm['total_slots']} | cold={bm['cold_t']:5.2f} sk={bm['skel_t']:5.2f} | ideal={bm['mb_ideal']:5.2f} g0={bm['mb_g0']:5.2f} g4={bm['mb_g4']:5.2f} ctg={bm['mb_ctg']:5.2f} | ms_best={min(bm['ms_g0'],bm['ms_g4'],bm['ms_ctg']):5.2f}")
            print(f"    BEST MS: p={bt['keep_p']:.3f} f={bt['skel_frac']:.2f} {bt['policy']:7s} K={bt['total_slots']} | cold={bt['cold_t']:5.2f} sk={bt['skel_t']:5.2f} | mb_g0={bt['mb_g0']:5.2f} mb_g4={bt['mb_g4']:5.2f} mb_ctg={bt['mb_ctg']:5.2f} | ms: g0={bt['ms_g0']:5.2f} g4={bt['ms_g4']:5.2f} ctg={bt['ms_ctg']:5.2f}")
            # Also print pure W_up-only f=1.00 cold floor!
            r0 = [r for r in trace_rows["configs"] if r["profile"] == pname and r["keep_p"] == 0.0 and r["skel_frac"] == 1.0 and r["policy"] == "stay"][0]
            print(f"    W_UP-ONLY f=1.00 (K={r0['total_slots']}): cold_only={r0['cold_mb']:5.2f} MB/t  sk={r0['skel_t']:5.2f}/t  total_ideal={r0['mb_ideal']:5.2f}  ctg={r0['mb_ctg']:5.2f}")
        all_out["traces"][c.name] = trace_rows

    args.out.write_text(json.dumps(all_out, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
