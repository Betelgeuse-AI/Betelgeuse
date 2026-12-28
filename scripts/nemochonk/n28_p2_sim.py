#!/usr/bin/env python3
"""N28 P2/P3 exact trace-driven simulation: split W_up/W_down residency & hot-column retention."""
import json, struct, sys
from collections import OrderedDict
from pathlib import Path
import numpy as np

L = 28
E = 512
TOPK = 10
PAIR_MIB = 3.1875       # 1.59375 W_up + 1.59375 W_down
PROJ_MIB = 1.59375
SCALES_MIB = 98304 / (1024 * 1024)       # 0.09375 MiB
COLS_MIB = 1572864 / (1024 * 1024)       # 1.50000 MiB
COL_BYTES = 384

def load_mct(path: Path):
    """Load MCT1 trace -> list of (28, 10) int32 arrays."""
    data = path.read_bytes()
    if data[:4] != b'MCT1':
        raise ValueError(f'bad magic {path}')
    ver, n_blk, topk, n_steps = struct.unpack_from('<IIII', data, 4)
    # MCT1 header + records (same layout as n26/n27)
    off = 16
    # Check if header has more fields (read first 40-byte? check n26_atlas.py)
    return data

def parse_mct_quick(path: Path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import n26_atlas as n26
    for c in n26.measured(Path.home() / 'bench'):
        if c.name == str(path):
            return c.x
    # Fallback: use n26's loader directly
    return n26.load_mct(path)[0]

def sim_lru_split(steps: np.ndarray, total_mib_gpu: float, total_mib_ram: float,
                  mode: str, frac_full_gpu: float = 0.0, hot_col_frac: float = 0.0):
    """
    Exact disjoint accounting! Every expert in VRAM/RAM is accounted at exact byte cost:
      - Full pair in VRAM: 3.1875 MiB VRAM, 0 RAM
      - W_up-only in VRAM: 1.59375 MiB VRAM, 1.59375 MiB RAM (W_down backing)
      - W_up + scales + p% hot W_down cols in VRAM:
          VRAM = 1.59375 + 0.09375 + p*1.5 MiB
          RAM  = (1-p)*1.5 MiB (remaining cold W_down cols; OR 1.59375 MiB if full backing kept!)
    Total unique experts K is computed strictly from the byte budgets (minus 10 landing pairs = 31.875 MiB).
    """
    ram_eff = total_mib_ram - 10 * PAIR_MIB
    g_full_cap = 0
    g_split_cap = 0
    ram_full_cap = 0

    if mode == 'baseline':
        g_full_cap = int(total_mib_gpu // PAIR_MIB)
        ram_full_cap = int(ram_eff // PAIR_MIB)
    elif mode == 'split_up':
        # Allocate frac_full_gpu of VRAM to full pairs, rest to W_up-only (with W_down in RAM)
        g_full_cap = int((total_mib_gpu * frac_full_gpu) // PAIR_MIB)
        rem_gpu = total_mib_gpu - g_full_cap * PAIR_MIB
        g_split_cap = int(rem_gpu // PROJ_MIB)
        rem_ram = ram_eff - g_split_cap * PROJ_MIB
        ram_full_cap = int(rem_ram // PAIR_MIB)
    elif mode == 'hot_col':
        # Split experts store W_up + scales + p*cols in VRAM; cold (1-p)*cols in RAM (NO duplicate!).
        split_vram = PROJ_MIB + SCALES_MIB + hot_col_frac * COLS_MIB
        split_ram = (1.0 - hot_col_frac) * COLS_MIB
        g_full_cap = int((total_mib_gpu * frac_full_gpu) // PAIR_MIB)
        rem_gpu = total_mib_gpu - g_full_cap * PAIR_MIB
        g_split_cap = int(rem_gpu // split_vram)
        rem_ram = ram_eff - g_split_cap * split_ram
        ram_full_cap = int(rem_ram // PAIR_MIB)
    else:
        raise ValueError(mode)

    total_k = g_full_cap + g_split_cap + ram_full_cap
    # Simulate LRU over total_k unique experts!
    # Tiers by recency rank:
    #   [0 .. g_full_cap-1]:              GPU FULL (W_up + W_down in VRAM)
    #   [g_full_cap .. g_full_cap+g_split_cap-1]: GPU SPLIT (W_up + p% W_down in VRAM, rest in RAM)
    #   [.. total_k-1]:                   RAM FULL (W_up + W_down in RAM)
    #   absent:                           SSD MISS
    # Use OrderedDict (most recent at end)
    od = OrderedDict()
    n_gpu_full = 0
    n_gpu_split = 0
    n_ram_full = 0
    n_ssd = 0
    n_promotes = 0
    T = len(steps)

    # Faster position tracking: use list? No, LRU rank of hits via timestamp + Fenwick tree!
    last_ts = {}
    clk = 0
    # Fenwick tree over clk up to T*280 (~300k)
    max_clk = T * L * TOPK + 16
    bit = [0] * (max_clk + 2)
    def bit_add(i, v):
        while i <= max_clk:
            bit[i] += v
            i += i & -i
    def bit_sum(i):
        s = 0
        while i > 0:
            s += bit[i]
            i -= i & -i
        return s

    for t in range(T):
        row = steps[t]
        for il in range(L):
            for k in range(TOPK):
                key = il * E + int(row[il, k])
                clk += 1
                prev = last_ts.get(key)
                if prev is not None:
                    # Distinct keys strictly more recent than prev = bit_sum(clk-1) - bit_sum(prev)
                    dist = bit_sum(clk - 1) - bit_sum(prev)
                    bit_add(prev, -1)
                    if dist < g_full_cap:
                        n_gpu_full += 1
                    elif dist < g_full_cap + g_split_cap:
                        n_gpu_split += 1
                    elif dist < total_k:
                        n_ram_full += 1
                    else:
                        n_ssd += 1
                else:
                    n_ssd += 1
                last_ts[key] = clk
                bit_add(clk, 1)

    return dict(
        mode=mode, frac_full=frac_full_gpu, hot_p=hot_col_frac,
        g_full=g_full_cap, g_split=g_split_cap, ram_full=ram_full_cap, K=total_k,
        gpu_full_t=n_gpu_full / T, gpu_split_t=n_gpu_split / T,
        ram_full_t=n_ram_full / T, ssd_t=n_ssd / T,
    )

def main():
    # Use n26_atlas loader to inspect frozen N24/N25 traces!
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import n26_atlas as n26
    root = Path.home() / 'bench'
    cases = n26.measured(root)
    wanted = {}
    for c in cases:
        if any(tag in c.name for tag in ('n24/A/code', 'n24/A/reasoning', 'n24/A/structured',
                                         '64k_an_1024', '64k_code_1024', '128k_an_1024')):
            if len(c.x) in (511, 1023):
                wanted[c.name] = c
    if not wanted:
        # Print available names
        for c in cases[:20]:
            print('AVAIL:', c.name, len(c.x))
        return

    # Measured timings from n28_p1_fullcol (will be updated with exact run output)
    # Per-expert marginal cost (us/exp):
    T_GPU_FULL_SP = 1.0      # ~3.0 us/exp total (W_up GPU + sparse W_down GPU) -> baseline relative
    T_GPU_FULL_DN = 1.5      # ~5.0 us/exp total dense
    T_UP_GPU_DN_MAP = 22.0   # W_up GPU (~3 us) + mapped sparse W_down (~19 us)
    T_UP_MAP_DN_MAP = 90.0   # mapped W_up (~71 us) + mapped sparse W_down (~19 us)
    T_FULL_H2D = 158.6       # baseline RAM hit promotion (shadowed, no D2H)
    T_FULL_H2D_D2H = 244.0   # baseline RAM hit promotion (unshadowed, D2H+H2D)

    for name, c in sorted(wanted.items()):
        gpu_mib = 5376.0
        ram_mib = 12800.0 if len(c.x) == 511 else 11776.0
        print(f"\n=== {name} (T={len(c.x)}, GPU={gpu_mib:.0f} MiB, RAM={ram_mib:.0f} MiB) ===")
        configs = [
            ('baseline', 1.0, 0.0),
            ('split_up', 0.5, 0.0),
            ('split_up', 0.0, 0.0),
            ('hot_col',  0.0, 0.25),
            ('hot_col',  0.0, 0.50),
            ('hot_col',  0.5, 0.25),
        ]
        for mode, ff, hp in configs:
            r = sim_lru_split(c.x, gpu_mib, ram_mib, mode, ff, hp)
            # Modeled non-SSD PCIe+down_exps ms/t
            if mode == 'baseline':
                # Assume 25% of RAM hits unshadowed (matches N26 D2H/H2D ratio ~50/255 = 20%)
                ms_base_s = (r['gpu_full_t'] * 5.0 + r['ram_full_t'] * 175.0) / 1000.0
                extra = f"base_pcie+dn={ms_base_s:.2f}ms/t"
            elif mode == 'split_up':
                ms_new = (r['gpu_full_t'] * 3.0 + r['gpu_split_t'] * T_UP_GPU_DN_MAP + r['ram_full_t'] * T_UP_MAP_DN_MAP) / 1000.0
                extra = f"split_pcie+dn={ms_new:.2f}ms/t"
            else:
                # For hot_col, cold miss rate calibrated from N27 within_session (p=.25 -> ~280 cold cols? p=.50 -> ~138 cold cols)
                cold_frac = 0.08 if hp == 0.50 else 0.13
                dn_cold_us = (cold_frac * 713 / 713.0) * 19.0 + (1.0 - cold_frac) * 3.0
                ms_new = (r['gpu_full_t'] * 3.0 + r['gpu_split_t'] * (3.0 + dn_cold_us) + r['ram_full_t'] * T_UP_MAP_DN_MAP) / 1000.0
                extra = f"hotcol_pcie+dn={ms_new:.2f}ms/t"
            print(f"  {mode:8s} ff={ff:.1f} hp={hp:.2f} | G={r['g_full']:4d}+{r['g_split']:4d} R={r['ram_full']:4d} K={r['K']:4d} | "
                  f"gf={r['gpu_full_t']:5.1f} gs={r['gpu_split_t']:5.1f} rf={r['ram_full_t']:4.1f} ssd={r['ssd_t']:4.1f} | {extra}")

if __name__ == '__main__':
    main()
