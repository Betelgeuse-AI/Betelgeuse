#!/usr/bin/env python3
"""N28 P2/P3 sweep using measured RTX 3060 timings and real N27 cold-tail rates."""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import n26_atlas as n26
import n28_p2_sim as s

# Measured RTX 3060 timings (us/exp) from n28_p1_fullcol.txt:
#   K_ref_dense GPU W_down:    5.13 us/exp (code), 5.09 us/exp (128k)
#   K11v2_dp4a_8w_64 GPU W_dn: 3.27 us/exp (code), 2.55 us/exp (128k)
#   W_up_GPU_1t1b:             5.64 us/exp (same for baseline & split)
#   W_up_mapped_smem16r:      79.81 us/exp (20.9 GB/s PCIe Gen4 x16)
#   K15_mapped_16w_256 W_dn:  18.49 us/exp (code, 20.19 GB/s), 13.87 us/exp (128k, 18.75 GB/s)
#   Full pair H2D (shadowed): 158.6 us/exp (D2H+H2D unshadowed: 244.0 us/exp)
#   Single proj H2D (W_up):    71.4 us/exp (1,671,168 B @ 23.42 GB/s)
# Note: we report DOWN_EXPS + W_UP_EXTRA + PCIE only (excluding W_up GPU base 5.64 us which is common to all).

def eval_case(name, steps, gpu_mib, ram_mib, dn_dense_us, dn_sp_us, dn_map_us, up_map_us):
    T = len(steps)
    # Also compute exact H2D/D2H counts for baseline with 100% shadowed vs 25% unshadowed
    print(f"\n=== {name} (T={T}, GPU={gpu_mib:.0f}, RAM={ram_mib:.0f}, dn_sp={dn_sp_us:.2f}us, dn_map={dn_map_us:.2f}us) ===")
    print(f"  {'policy':24s} {'G_full':>6s} {'G_spl':>5s} {'R_ful':>5s} {'K':>5s} | {'gf':>5s} {'gs':>5s} {'rf':>4s} {'ssd':>4s} | {'ms/t':>6s} {'d_ms':>7s} {'H2D/t':>6s}")
    base_ms = None
    rows = [
        ('base_full (shadow)',     'baseline', 1.0, 0.0, False),
        ('base_full (20% D2H)',    'baseline', 1.0, 0.0, True),
        ('P1_full_map_ramhit',     'baseline', 1.0, 0.0, 'p1_map'),
        ('P0+P1_sp_gpu+map_ram',   'baseline', 1.0, 0.0, 'p0_p1'),
    ]
    for ff in (0.85, 0.75, 0.65, 0.50, 0.35, 0.20, 0.0):
        rows.append((f'P2_split_up ff={ff:.2f}', 'split_up', ff, 0.0, 'p2'))
    for ff, hp in ((0.50, 0.25), (0.0, 0.25), (0.0, 0.375), (0.0, 0.50)):
        rows.append((f'P2_hotcol f={ff:.1f} p={hp:.2f}', 'hot_col', ff, hp, 'p2_hc'))

    for label, mode, ff, hp, kind in rows:
        r = s.sim_lru_split(steps, gpu_mib, ram_mib, mode, ff, hp)
        gf, gs, rf, ssd = r['gpu_full_t'], r['gpu_split_t'], r['ram_full_t'], r['ssd_t']
        if kind is False:
            # All RAM hits shadowed (optimistic lower bound for baseline!)
            ms = (gf * dn_dense_us + rf * (158.6 + dn_dense_us)) / 1000.0
            h2d_mb = rf * 3.342
            base_ms = ms
        elif kind is True:
            # 20% unshadowed D2H (matches N26 D2H/H2D ratio)
            ms = (gf * dn_dense_us + rf * (0.8 * 158.6 + 0.2 * 244.0 + dn_dense_us)) / 1000.0
            h2d_mb = rf * 3.342
        elif kind == 'p1_map':
            # Same G=1686 GPU, RAM hits stay in RAM (no promote/D2H) and use W_up_map + dn_map
            ms = (gf * dn_dense_us + rf * (up_map_us + dn_map_us)) / 1000.0
            h2d_mb = rf * (1.671 + 0.374)
        elif kind == 'p0_p1':
            # GPU hits use K11v2 exact sparse; RAM hits use W_up_map + K15 sparse mapped
            ms = (gf * dn_sp_us + rf * (up_map_us + dn_map_us)) / 1000.0
            h2d_mb = rf * (1.671 + 0.374)
        elif kind == 'p2':
            # G_full -> K11v2 sparse; G_split -> W_up GPU + K15 dn_map; R_full -> W_up_map + K15 dn_map
            # Note: promotion of rf into G_split replaces an eviction of 1.59M W_up (71.4us)
            # Here we compare direct W_up_map (79.8us, ZERO D2H!) which is strictly simpler & no thrashing!
            ms = (gf * dn_sp_us + gs * dn_map_us + rf * (up_map_us + dn_map_us)) / 1000.0
            h2d_mb = gs * 0.374 + rf * (1.671 + 0.374)
        else:
            # hot_col: uses N27 REAL within-session cold-tail fraction (and also notes worst-case xdom!)
            # From N27: p=0.25 -> 1 - 0.62 = 0.38 cold active; p=0.375 -> 0.25; p=0.50 -> 0.155
            # Scales (96 KiB) are on GPU! Cold cols only: active_frac * 713 * 384 B @ 20 GB/s!
            # Remember: scales (96 KiB) already resident on GPU -> cold read = cold_cols * 384 B!
            cold_frac = {0.25: 0.38, 0.375: 0.25, 0.50: 0.155}[hp]
            cold_b = cold_frac * 713.0 * 384.0
            # Map cost: base launch/lat ~3 us + cold_b / 20 GB/s
            hc_dn_us = max(dn_sp_us, 3.0 + cold_b / 20000.0)
            ms = (gf * dn_sp_us + gs * hc_dn_us + rf * (up_map_us + dn_map_us)) / 1000.0
            h2d_mb = gs * (cold_b / 1e6) + rf * (1.671 + 0.374)
        dms = 0.0 if base_ms is None else ms - base_ms
        print(f"  {label:24s} {r['g_full']:6d} {r['g_split']:5d} {r['ram_full']:5d} {r['K']:5d} | "
              f"{gf:5.1f} {gs:5.1f} {rf:4.1f} {ssd:4.1f} | {ms:6.2f} {dms:+7.2f} {h2d_mb:6.1f}")

def main():
    cases = n26.measured(Path.home() / 'bench')
    targets = [
        ('n24/A/code', 5376.0, 12800.0, 5.13, 3.27, 18.49, 79.81),
        ('n24/A/reasoning', 5376.0, 12800.0, 5.13, 3.27, 18.49, 79.81),
        ('n24/A/prose', 5376.0, 12800.0, 5.13, 3.27, 18.49, 79.81),
        ('n24/A/structured', 5376.0, 12800.0, 5.13, 3.27, 18.49, 79.81),
        ('n25/val1024/64k_an_1024', 5376.0, 11776.0, 5.09, 2.55, 13.87, 79.81),
        ('n25/val1024/64k_code_1024', 5376.0, 11776.0, 5.13, 3.27, 18.49, 79.81),
        ('n25/val1024/128k_an_1024', 5376.0, 11776.0, 5.09, 2.55, 13.87, 79.81),
    ]
    by_name = {c.name: c for c in cases}
    for name, g, r, dd, ds, dm, um in targets:
        if name in by_name:
            eval_case(name, by_name[name].x, g, r, dd, ds, dm, um)

if __name__ == '__main__':
    main()
