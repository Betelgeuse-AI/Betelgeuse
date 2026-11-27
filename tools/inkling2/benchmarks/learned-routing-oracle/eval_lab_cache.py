#!/usr/bin/env python3
"""Closed-loop equal-VRAM evaluation and Precision@Recall / Deadline audit for oracle_lab outputs."""

from __future__ import annotations

import argparse
import json
import numpy as np

from sim_cache_oracle import (
    DATA_DIR, NE, NOUTER, NV_BYTES, MX_BYTES, ORACLE_DTYPE, PCIE_B_PER_US,
    belady_opt_misses, outer_visit, simulate_policy,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["eval", "sealed_test"], default="eval")
    ap.add_argument("--prefix", default="lab")
    args = ap.parse_args()

    tr0 = np.fromfile(DATA_DIR / "train/oracle_traj.bin", dtype=ORACLE_DTYPE)
    ev = np.fromfile(DATA_DIR / f"{args.split}/oracle_traj.bin", dtype=ORACLE_DTYPE)

    init_freq = np.zeros((NOUTER, NE), dtype=np.float32)
    rows = np.arange(len(tr0))[:, None]
    for oi in range(NOUTER):
        np.add.at(init_freq[oi], tr0["ids"][rows, outer_visit(oi)], 1.0)
    init_freq /= float(len(tr0))

    hw = json.loads((DATA_DIR / "cpu_hw_timings.json").read_text())
    d2h_us = float(hw["d2h_us"])
    h2d_us = float(hw["h2d_res_us"])

    base = simulate_policy(tr0, ev, init_freq, 328, 165)

    nv_seq, mx_seq = [], []
    for i in range(len(ev)):
        for oi in range(8):
            for e in ev["ids"][i, outer_visit(oi)]:
                nv_seq.append((oi, int(e)))
        for oi in range(8, 12):
            for e in ev["ids"][i, outer_visit(oi)]:
                mx_seq.append((oi - 8, int(e)))
    opt_nv = belady_opt_misses(nv_seq, 328, init_freq[:8]) / len(ev)
    opt_mx = belady_opt_misses(mx_seq, 165, init_freq[8:12]) / len(ev)
    opt_mb = (opt_nv * NV_BYTES + opt_mx * MX_BYTES) / 1e6

    print(f"=== CLOSED-LOOP CHECK ON [{args.split}] (N={len(ev)}) ===")
    print(f"Baseline dLFU (328 NV + 165 MX): demNV={base['dem_miss_nv']:.2f} demMX={base['dem_miss_mx']:.2f} | "
          f"Dem={base['dem_mb_tok']:.1f} MB | Exp={base['exposed_ms_tok']:.3f} ms/tok")
    print(f"Belady OPT    (328 NV + 165 MX): demNV={opt_nv:.2f} demMX={opt_mx:.2f} | Opt={opt_mb:.1f} MB\n")

    tag = "val" if args.split == "eval" else "seal"

    def maybe_load(name: str):
        p = DATA_DIR / f"{args.prefix}_{name}_{tag}.bin"
        if not p.exists():
            return None
        return np.fromfile(p, dtype=np.float32).reshape(-1, 6 * NE)

    coda_t0 = maybe_load("coda_tap0")
    coda_t01 = maybe_load("coda_tap01")
    coda_t03 = maybe_load("coda_tap03")
    coda_t03_576 = maybe_load("coda_tap03_576")
    pre_t6 = maybe_load("pre_tap6")
    pre_t6e = maybe_load("pre_tap6emb")
    pre_t6e_576 = maybe_load("pre_tap6emb_576")

    coda_w0 = 10500.0 - (d2h_us + hw["8m_coda_warm"] + h2d_us)
    coda_w1 = 7000.0 - (d2h_us + hw["8m_coda_warm"] + h2d_us)
    coda_w3 = 3500.0 - (d2h_us + hw["12m_coda_warm"] + h2d_us)
    pre_w = 2530.0 - (d2h_us + hw["8m_pre_warm"] + h2d_us)

    def run_row(label, cp, pp, cw, pw, t_p, t_cnv, t_mx, oh_us=4.0, pdrop=0.002):
        if cp is None or pp is None:
            return
        r = simulate_policy(
            tr0, ev, init_freq, 328, 165, cp, pp,
            t_p, t_cnv, t_mx, cw, pw,
            protect_tau=1.1, evict_bonus_w=2.0, pin_inflight=True,
            max_pf_bytes_pre=pw * PCIE_B_PER_US * 0.90,
            max_pf_bytes_coda=cw * PCIE_B_PER_US * 0.90,
            pred_overhead_us=oh_us,
        )
        pf_ms = (r["pf_nv"] * NV_BYTES + r["pf_mx"] * MX_BYTES) / (PCIE_B_PER_US * 1000.0)
        cont_ms = 0.07 * pf_ms + pdrop * 0.06
        net = r["exposed_ms_tok"] + cont_ms
        d = net - base["exposed_ms_tok"]
        print(f"{label:52s} | demNV={r['dem_miss_nv']:4.2f} demMX={r['dem_miss_mx']:4.2f} | "
              f"PF={r['pf_nv']:4.2f}nv+{r['pf_mx']:4.2f}mx ({100*r['pf_bprec']:4.1f}%) | "
              f"H2D={r['tot_mb_tok']:5.1f} MB | NetExp={net:5.3f} ms ({d:+.3f} ms)")

    for t_p, t_c, t_m in [(0.45, 0.45, 0.45), (0.35, 0.35, 0.35), (0.28, 0.28, 0.28), (0.22, 0.22, 0.22)]:
        run_row(f"tap0 (10.5ms) + tap6 (2.53ms) t=({t_p},{t_c},{t_m})", coda_t0, pre_t6, coda_w0, pre_w, t_p, t_c, t_m)
    print()
    for t_p, t_c, t_m in [(0.45, 0.45, 0.45), (0.35, 0.35, 0.35), (0.28, 0.28, 0.28), (0.22, 0.22, 0.22)]:
        run_row(f"tap0+1 (7.0ms) + tap6 (2.53ms) t=({t_p},{t_c},{t_m})", coda_t01, pre_t6, coda_w1, pre_w, t_p, t_c, t_m)
    print()
    for t_p, t_c, t_m in [(0.45, 0.45, 0.45), (0.35, 0.35, 0.35), (0.28, 0.28, 0.28), (0.22, 0.22, 0.22)]:
        run_row(f"tap0+3_512 + tap6 (2.53ms) t=({t_p},{t_c},{t_m})", coda_t03, pre_t6, coda_w3, pre_w, t_p, t_c, t_m, oh_us=4.0, pdrop=0.015)
        if coda_t03_576 is not None:
            run_row(f"tap0+3_576 + tap6 (2.53ms) t=({t_p},{t_c},{t_m})", coda_t03_576, pre_t6, coda_w3, pre_w, t_p, t_c, t_m, oh_us=4.0, pdrop=0.015)
        if pre_t6e is not None:
            run_row(f"tap0+3_512 + tap6Emb[1.5ms] t=({t_p},{t_c},{t_m})", coda_t03, pre_t6e, coda_w3, 1500.0, t_p, t_c, t_m, oh_us=4.0, pdrop=0.015)
        if coda_t03_576 is not None and pre_t6e_576 is not None:
            run_row(f"tap0+3_576 + tap6Emb_576[1.5ms] t=({t_p},{t_c},{t_m})", coda_t03_576, pre_t6e_576, coda_w3, 1500.0, t_p, t_c, t_m, oh_us=4.0, pdrop=0.015)


if __name__ == "__main__":
    main()
