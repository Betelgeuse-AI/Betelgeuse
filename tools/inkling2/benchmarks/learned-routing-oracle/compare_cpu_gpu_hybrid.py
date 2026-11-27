#!/usr/bin/env python3
"""Compare GPU Small128H, CPU INT8 (2-16 MiB warm/cold), and Asymmetric Hybrid on equal VRAM."""

from __future__ import annotations

import json
import numpy as np

from sim_cache_oracle import (
    DATA_DIR, NE, NOUTER, NV_BYTES, MX_BYTES, ORACLE_DTYPE, PCIE_B_PER_US,
    outer_visit, simulate_policy,
)


def main() -> None:
    tr1 = np.fromfile(DATA_DIR / "train/oracle_traj.bin", dtype=ORACLE_DTYPE)
    tr2 = np.fromfile(DATA_DIR / "train_extra/oracle_traj.bin", dtype=ORACLE_DTYPE)
    ev = np.fromfile(DATA_DIR / "eval/oracle_traj.bin", dtype=ORACLE_DTYPE)

    init_freq = np.zeros((NOUTER, NE), dtype=np.float32)
    for arr in (tr1, tr2):
        rows = np.arange(len(arr))[:, None]
        for oi in range(NOUTER):
            np.add.at(init_freq[oi], arr["ids"][rows, outer_visit(oi)], 1.0)
    init_freq /= float(len(tr1) + len(tr2))

    hw = json.loads((DATA_DIR / "cpu_hw_timings.json").read_text())

    NV_BASE, MX_BASE = 328, 165
    base = simulate_policy(tr1, ev, init_freq, NV_BASE, MX_BASE)
    print(f"Baseline dLFU (328 NV + 165 MX): demNV={base['dem_miss_nv']:.2f} demMX={base['dem_miss_mx']:.2f} | "
          f"H2D={base['dem_mb_tok']:.1f} MB/tok | EstExp={base['exposed_ms_tok']:.3f} ms/tok\n")

    def load_p(fname: str) -> np.ndarray:
        return np.fromfile(DATA_DIR / fname, dtype=np.float32).reshape(-1, 6 * NE)

    p_c_sm_u = load_p("coda_small128h_u.bin")
    p_c_sm_w = load_p("coda_small128h_w.bin")
    p_p_sm_u = load_p("pre_small128h_u.bin")
    p_p_sm_w = load_p("pre_small128h_w.bin")

    p_c_2m  = load_p("coda_2m_i8.bin")
    p_c_4m  = load_p("coda_4m_i8.bin")
    p_c_8m  = load_p("coda_8m_i8.bin")
    p_c_12m = load_p("coda_12m_i8.bin")
    p_c_16m = load_p("coda_16m_i8.bin")

    p_p_2m  = load_p("pre_2m_i8.bin")
    p_p_4m  = load_p("pre_4m_i8.bin")
    p_p_8m  = load_p("pre_8m_i8.bin")
    p_p_12m = load_p("pre_12m_i8.bin")
    p_p_16m = load_p("pre_16m_i8.bin")

    d2h_us = float(hw["d2h_us"])         # 9.48 us mapped+fence
    h2d_res_us = float(hw["h2d_res_us"]) # 3.56 us pinned result

    def eval_cfg(label, nv_s, mx_s, cp, pp, coda_exec_us, pre_exec_us,
                 coda_on_cpu, pre_on_cpu, gpu_dram_cont, cpu_pcie_drop,
                 t_pre=0.30, t_cnv=0.30, t_mx=0.35, ebw=2.0):
        # Available idle window after predictor latency + D2H/H2D round-trip
        cwin = max(0.0, 10500.0 - (d2h_us + coda_exec_us + h2d_res_us if coda_on_cpu else coda_exec_us))
        pwin = max(0.0, 2530.0 - (d2h_us + pre_exec_us + h2d_res_us if pre_on_cpu else pre_exec_us))
        # GPU predictor kernel latency on critical compute path (or D2H/H2D enqueue ~2 us per CPU head)
        gpu_oh = (0.0 if coda_on_cpu else coda_exec_us) + (0.0 if pre_on_cpu else pre_exec_us)
        if coda_on_cpu:
            gpu_oh += 2.0
        if pre_on_cpu:
            gpu_oh += 2.0

        r = simulate_policy(
            tr1, ev, init_freq, nv_s, mx_s, cp, pp,
            t_pre, t_cnv, t_mx, cwin, pwin,
            protect_tau=1.1, evict_bonus_w=ebw, pin_inflight=True,
            max_pf_bytes_pre=pwin * PCIE_B_PER_US * 0.90,
            max_pf_bytes_coda=cwin * PCIE_B_PER_US * 0.90,
            pred_overhead_us=gpu_oh,
        )
        pf_ms = (r["pf_nv"] * NV_BYTES + r["pf_mx"] * MX_BYTES) / (PCIE_B_PER_US * 1000.0)
        # DDR4 contention only occurs during concurrent CPU/PCIe window; cold DRAM can also spill if prefetch triggers right away
        cpu_active_ms = ((coda_exec_us if coda_on_cpu else 0.0) + (pre_exec_us if pre_on_cpu else 0.0)) / 1000.0
        # Notice: CPU finishes BEFORE prefetch starts for that same token, EXCEPT next-tok or concurrent demand/prefetch!
        # Conservatively model full overlap of cpu_active_ms with active PCIe transfer if serialized/overlapped
        cont_ms = gpu_dram_cont * pf_ms + cpu_pcie_drop * min(pf_ms + r["dem_mb_tok"] / 23.0, cpu_active_ms)
        net_ms = r["exposed_ms_tok"] + cont_ms
        d_ms = net_ms - base["exposed_ms_tok"]
        print(f"{label:48s} | demNV={r['dem_miss_nv']:4.2f} demMX={r['dem_miss_mx']:4.2f} | "
              f"PF={r['pf_nv']:4.2f}nv+{r['pf_mx']:4.2f}mx ({100*r['pf_bprec']:4.1f}%) | "
              f"H2D={r['tot_mb_tok']:5.1f} MB | NetExp={net_ms:5.3f} ms ({d_ms:+.3f} ms)")

    print("=== 1. THRESHOLD PARETO FOR GPU Small128H (TaskW vs Uniform, 327 NV) ===")
    for t_pre, t_c, t_m in [(0.35, 0.35, 0.40), (0.30, 0.30, 0.35), (0.25, 0.25, 0.30)]:
        eval_cfg(f"GPU Small128H Uniform t=({t_pre},{t_c},{t_m})", 327, 165, p_c_sm_u, p_p_sm_u, 14.3, 14.3, False, False, 0.07, 0.0, t_pre, t_c, t_m)
        eval_cfg(f"GPU Small128H TaskW   t=({t_pre},{t_c},{t_m})", 327, 165, p_c_sm_w, p_p_sm_w, 14.3, 14.3, False, False, 0.07, 0.0, t_pre, t_c, t_m)

    print("\n=== 2. CPU-ONLY INT8 SCALING (2-16 MiB, 0 VRAM SLOTS, WARM L3 vs COLD DRAM) @ t=(.28,.28,.33) ===")
    t_set = (0.28, 0.28, 0.33)
    for tag, cp, pp, ck, pk, pdrop, is_cold in [
        ("CPU-2M  INT8 Warm (328 NV, 0 VRAM)", p_c_2m,  p_p_2m,  "2m_coda_warm",  "2m_pre_warm",  hw["pcie_slowdown_warm_8m"],  False),
        ("CPU-4M  INT8 Warm (328 NV, 0 VRAM)", p_c_4m,  p_p_4m,  "4m_coda_warm",  "4m_pre_warm",  hw["pcie_slowdown_warm_8m"],  False),
        ("CPU-8M  INT8 Warm (328 NV, 0 VRAM)", p_c_8m,  p_p_8m,  "8m_coda_warm",  "8m_pre_warm",  hw["pcie_slowdown_warm_8m"],  False),
        ("CPU-12M INT8 Warm (328 NV, 0 VRAM)", p_c_12m, p_p_12m, "12m_coda_warm", "12m_pre_warm", hw["pcie_slowdown_warm_12m"], False),
        ("CPU-16M INT8 Warm (328 NV, 0 VRAM)", p_c_16m, p_p_16m, "16m_coda_warm", "16m_pre_warm", hw["pcie_slowdown_warm_16m"], False),
        ("CPU-8M  INT8 Cold (328 NV, 0 VRAM)", p_c_8m,  p_p_8m,  "8m_coda_cold",  "8m_pre_cold",  hw["pcie_slowdown_cold"],     True),
        ("CPU-12M INT8 Cold (328 NV, 0 VRAM)", p_c_12m, p_p_12m, "12m_coda_cold", "12m_pre_cold", hw["pcie_slowdown_cold"],     True),
        ("CPU-16M INT8 Cold (328 NV, 0 VRAM)", p_c_16m, p_p_16m, "16m_coda_cold", "16m_pre_cold", hw["pcie_slowdown_cold"],     True),
    ]:
        eval_cfg(tag, 328, 165, cp, pp, hw[ck], hw[pk], True, True, 0.07, pdrop, *t_set)

    print("\n=== 3. ASYMMETRIC ARCHITECTURES (LARGE CPU CODA + SMALL PRELUDE ON GPU OR CPU) ===")
    eval_cfg("GPU-Only Small128H TaskW (327 NV)",          327, 165, p_c_sm_w, p_p_sm_w, 14.3, 14.3, False, False, 0.07, 0.0, *t_set)
    eval_cfg("CPU-Only 8M Warm (328 NV, 0 VRAM)",           328, 165, p_c_8m,   p_p_8m,   hw["8m_coda_warm"],  hw["8m_pre_warm"],  True, True, 0.07, hw["pcie_slowdown_warm_8m"], *t_set)
    eval_cfg("CPU-Only 12M Warm (328 NV, 0 VRAM)",          328, 165, p_c_12m,  p_p_12m,  hw["12m_coda_warm"], hw["12m_pre_warm"], True, True, 0.07, hw["pcie_slowdown_warm_12m"], *t_set)
    eval_cfg("CPU-Only Asym (C:12M + P:4M = 9.3M Warm)",    328, 165, p_c_12m,  p_p_4m,   hw["12m_coda_warm"], hw["4m_pre_warm"],  True, True, 0.07, hw["pcie_slowdown_warm_12m"], *t_set)
    eval_cfg("Hybrid: CPU-12M Coda + GPU Small128H Pre(327)",327, 165, p_c_12m,  p_p_sm_w, hw["12m_coda_warm"], 14.3,               True, False,0.07, hw["pcie_slowdown_warm_8m"], *t_set)
    eval_cfg("Hybrid: CPU-8M  Coda + GPU Small128H Pre(327)",327, 165, p_c_8m,   p_p_sm_w, hw["8m_coda_warm"],  14.3,               True, False,0.07, hw["pcie_slowdown_warm_8m"], *t_set)
    eval_cfg("Hybrid: CPU-16M Coda + GPU Small128H Pre(327)",327, 165, p_c_16m,  p_p_sm_w, hw["16m_coda_warm"], 14.3,               True, False,0.07, hw["pcie_slowdown_warm_12m"], *t_set)
    eval_cfg("Hybrid: CPU-12M Coda + CPU-12M Pre(328NV,0VR)",328, 165, p_c_12m,  p_p_12m,  hw["12m_coda_warm"], hw["12m_pre_warm"], True, True, 0.07, hw["pcie_slowdown_warm_12m"], 0.25, 0.28, 0.33)
    eval_cfg("CPU-12M Warm @ aggressive t=(.25,.25,.30)",   328, 165, p_c_12m,  p_p_12m,  hw["12m_coda_warm"], hw["12m_pre_warm"], True, True, 0.07, hw["pcie_slowdown_warm_12m"], 0.25, 0.25, 0.30)
    eval_cfg("CPU-12M Cold @ aggressive t=(.25,.25,.30)",   328, 165, p_c_12m,  p_p_12m,  hw["12m_coda_cold"], hw["12m_pre_cold"], True, True, 0.07, hw["pcie_slowdown_cold"],     0.25, 0.25, 0.30)


if __name__ == "__main__":
    main()
