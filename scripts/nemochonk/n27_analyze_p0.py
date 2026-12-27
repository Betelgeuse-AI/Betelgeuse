#!/usr/bin/env python3
"""N27 P0: Analyze exact activation zero masks (.n27a) across domains, layers, experts, and contexts."""

import argparse
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

HDR_FMT = "<4s7I"
HDR_SIZE = 32
REC_HDR_FMT = "<12i6I"
REC_HDR_SIZE = 72
MASK_WORDS = 10 * 64
REC_SIZE = REC_HDR_SIZE + MASK_WORDS * 8 * 2
assert REC_SIZE == 10312

# Popcount lookup table for uint8
POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def popcount_u64_arr(arr: np.ndarray) -> np.ndarray:
    return POP8[arr.view(np.uint8)].reshape(arr.shape + (8,)).sum(axis=-1)


def load_n27a(path: Path):
    raw = path.read_bytes()
    magic, ver, rec_b, n_moe, f_dim, topk, _, _ = struct.unpack_from(HDR_FMT, raw, 0)
    assert magic == b"N27A" and ver == 1 and rec_b == REC_SIZE, (magic, ver, rec_b)
    n_rec = (len(raw) - HDR_SIZE) // REC_SIZE
    assert n_rec > 0
    dt = np.dtype([
        ("il", "<i4"),
        ("step_seq", "<i4"),
        ("expert_ids", "<i4", (10,)),
        ("negzero_cnt", "<u4"),
        ("nonfinite_cnt", "<u4"),
        ("q8_extra_zero_cnt", "<u4"),
        ("blk_all_zero_f32", "<u4"),
        ("blk_all_zero_q8", "<u4"),
        ("d_nonfinite_cnt", "<u4"),
        ("nz_f32", "<u8", (10, 64)),
        ("nz_q8", "<u8", (10, 64)),
    ])
    recs = np.frombuffer(raw, dtype=dt, count=n_rec, offset=HDR_SIZE)
    return recs


def group_zero_frac(nz_u64: np.ndarray, width: int) -> float:
    """Fraction of contiguous `width`-element groups that are ALL ZERO. nz_u64 shape (..., 64)."""
    if width <= 64:
        # Reshape bits via packed uint8/uint16/uint32/uint64
        if width == 8:
            g = nz_u64.view(np.uint8)
        elif width == 16:
            g = nz_u64.view(np.uint16)
        elif width == 32:
            g = nz_u64.view(np.uint32)
        elif width == 64:
            g = nz_u64
        else:
            raise ValueError(width)
        return float((g == 0).mean())
    n_words = width // 64
    g = nz_u64.reshape(nz_u64.shape[:-1] + (64 // n_words, n_words))
    return float((g.sum(axis=-1) == 0).mean()) if False else float((np.bitwise_or.reduce(g, axis=-1) == 0).mean())


def iqs_halfblock_zero_frac(nz_u64: np.ndarray) -> float:
    """Fraction of vec_dot_mxfp4_q8_1 half-blocks (iqs=0: 0..7,16..23; iqs=2: 8..15,24..31) that are ALL ZERO."""
    b = nz_u64.view(np.uint8).reshape(nz_u64.shape[:-1] + (128, 4))
    # For each 32-element block (4 bytes): iqs=0 uses byte 0 & byte 2; iqs=2 uses byte 1 & byte 3
    h0 = (b[..., 0] | b[..., 2]) == 0
    h1 = (b[..., 1] | b[..., 3]) == 0
    return float(0.5 * (h0.mean() + h1.mean()))


def unpack_bits(nz_u64: np.ndarray) -> np.ndarray:
    """Unpack (..., 64) uint64 little-endian bitmask to (..., 4096) bool."""
    u8 = nz_u64.view(np.uint8)
    bits = np.unpackbits(u8, axis=-1, bitorder="little")
    return bits.astype(np.bool_)


def analyze_single(name: str, recs: np.ndarray, miss_mask: np.ndarray | None = None) -> dict:
    # Filter to full 28-layer decode steps aligned from the end or keep all records with valid expert_ids
    valid = np.all(recs["expert_ids"] >= 0, axis=1)
    recs = recs[valid]
    n_rec = len(recs)
    # Infer token step index per layer
    il_arr = recs["il"]
    ils = sorted(set(il_arr.tolist()))
    moe_map = {il: idx for idx, il in enumerate(ils)}
    n_moe = len(ils)
    n_steps = n_rec // n_moe

    nz_f32 = recs["nz_f32"]  # (n_rec, 10, 64)
    nz_q8 = recs["nz_q8"]
    nnz_f32 = popcount_u64_arr(nz_f32).sum(axis=-1)  # (n_rec, 10)
    nnz_q8 = popcount_u64_arr(nz_q8).sum(axis=-1)

    total_elems = n_rec * 10 * 4096
    zero_f32 = 1.0 - float(nnz_f32.sum()) / total_elems
    zero_q8 = 1.0 - float(nnz_q8.sum()) / total_elems

    # Exact structured sparsity (original channel order)
    struct_f32 = {}
    struct_q8 = {}
    for w in (8, 16, 32, 64, 128, 256):
        struct_f32[str(w)] = round(group_zero_frac(nz_f32, w), 6)
        struct_q8[str(w)] = round(group_zero_frac(nz_q8, w), 6)
    struct_f32["iqs16"] = round(iqs_halfblock_zero_frac(nz_f32), 6)
    struct_q8["iqs16"] = round(iqs_halfblock_zero_frac(nz_q8), 6)

    # Edge cases
    negzero = int(recs["negzero_cnt"].sum())
    nonfin = int(recs["nonfinite_cnt"].sum())
    d_nonfin = int(recs["d_nonfinite_cnt"].sum())
    q8_extra = int(recs["q8_extra_zero_cnt"].sum())

    # Per-expert-activation distribution
    z_act = 1.0 - nnz_f32.ravel() / 4096.0
    act_dist = {
        "mean": round(float(z_act.mean()), 6),
        "std": round(float(z_act.std()), 6),
        "min": round(float(z_act.min()), 6),
        "p10": round(float(np.percentile(z_act, 10)), 6),
        "p50": round(float(np.percentile(z_act, 50)), 6),
        "p90": round(float(np.percentile(z_act, 90)), 6),
        "max": round(float(z_act.max()), 6),
    }

    # Per-layer stats
    per_layer = []
    for il in ils:
        m = il_arr == il
        lz = 1.0 - float(nnz_f32[m].sum()) / (int(m.sum()) * 10 * 4096)
        lb32 = group_zero_frac(nz_f32[m], 32)
        lb16 = group_zero_frac(nz_f32[m], 16)
        lb8 = group_zero_frac(nz_f32[m], 8)
        per_layer.append({
            "il": int(il),
            "moe_idx": moe_map[il],
            "zero_f32": round(lz, 5),
            "active_ch": round(4096.0 * (1.0 - lz), 1),
            "blk8_zero": round(lb8, 5),
            "blk16_zero": round(lb16, 5),
            "blk32_zero": round(lb32, 5),
        })

    # Per-expert history: temporal reuse, Jaccard, union curve, hot-column concentration
    # Use step index = occurrence count of each layer
    layer_clk = defaultdict(int)
    expert_visits = defaultdict(list)  # (il, eid) -> list of (step, nz_u64[64])
    for r_i in range(n_rec):
        il = int(il_arr[r_i])
        step = layer_clk[il]
        layer_clk[il] = step + 1
        eids = recs["expert_ids"][r_i]
        for k in range(10):
            eid = int(eids[k])
            expert_visits[(il, eid)].append((step, nz_f32[r_i, k]))

    # Temporal reuse stats (consecutive visits to same expert)
    jacc_by_gap = defaultdict(list)
    ovlp_by_gap = defaultdict(list)
    all_jacc = []
    all_ovlp = []
    union_sizes = defaultdict(list)  # k_visits -> active channels / 4096
    exp_zero_means = []
    # Train/test split frequency-order concentration (experts with >= 6 visits)
    hot_conc_in = defaultdict(list)   # in-sample
    hot_conc_oo = defaultdict(list)   # out-of-sample (first half -> second half)
    oo_struct = defaultdict(list)     # out-of-sample permuted zero frac at width 8, 16, 32, 64
    oo_slab4k_pages = []              # 4KiB pages for active columns in oo-sorted order (10 cols/4KiB)
    orig_slab4k_pages = []            # 4KiB pages for active columns in original order (10 cols/4KiB)
    raw_col_active_bytes = []         # active_cols * 384 B (no scale, no alignment)

    # Also compute cross-expert mask correlation within the same layer-step (sample first 64 steps)
    within_layer_jacc = []
    for r_i in range(min(n_rec, n_moe * 64)):
        mats = nz_f32[r_i]  # (10, 64)
        for a in range(10):
            for b in range(a + 1, 10):
                inter = int(popcount_u64_arr(mats[a] & mats[b]).sum())
                union = int(popcount_u64_arr(mats[a] | mats[b]).sum())
                if union > 0:
                    within_layer_jacc.append(inter / union)

    for key, visits in expert_visits.items():
        if len(visits) < 2:
            continue
        # Visit zero mean
        zs = [1.0 - int(popcount_u64_arr(m).sum()) / 4096.0 for _, m in visits]
        exp_zero_means.append(float(np.mean(zs)))
        # Union curve
        u = np.zeros(64, dtype=np.uint64)
        for idx, (step, m) in enumerate(visits):
            u |= m
            k = idx + 1
            if k in (1, 2, 4, 8, 16, 32):
                union_sizes[k].append(int(popcount_u64_arr(u).sum()) / 4096.0)
            if idx > 0:
                pstep, pm = visits[idx - 1]
                gap = step - pstep
                inter = int(popcount_u64_arr(pm & m).sum())
                un = int(popcount_u64_arr(pm | m).sum())
                cnt_m = int(popcount_u64_arr(m).sum())
                j = inter / un if un > 0 else 1.0
                o = inter / cnt_m if cnt_m > 0 else 1.0
                all_jacc.append(j)
                all_ovlp.append(o)
                if gap == 1:
                    gb = "1"
                elif gap <= 4:
                    gb = "2-4"
                elif gap <= 16:
                    gb = "5-16"
                elif gap <= 64:
                    gb = "17-64"
                else:
                    gb = ">64"
                jacc_by_gap[gb].append(j)
                ovlp_by_gap[gb].append(o)

        # Frequency-sorted hot-column concentration & out-of-sample permutation test
        if len(visits) >= 8:
            bits = np.stack([unpack_bits(m) for _, m in visits], axis=0)  # (V, 4096)
            mid = len(visits) // 2
            tr = bits[:mid]
            te = bits[mid:]
            tr_freq = tr.sum(axis=0)
            all_freq = bits.sum(axis=0)
            tot_all = float(all_freq.sum())
            tot_te = float(te.sum())
            if tot_all > 0 and tot_te > 0:
                ord_all = np.argsort(-all_freq, kind="stable")
                ord_tr = np.argsort(-tr_freq, kind="stable")
                s_all = all_freq[ord_all]
                s_te_by_tr = te[:, ord_tr].sum(axis=0)
                cs_all = np.cumsum(s_all) / tot_all
                cs_oo = np.cumsum(s_te_by_tr) / tot_te
                for pct in (10, 20, 30, 50, 75):
                    idx = int(4096 * pct / 100) - 1
                    hot_conc_in[pct].append(float(cs_all[idx]))
                    hot_conc_oo[pct].append(float(cs_oo[idx]))
                # Evaluate OOS structured sparsity after frequency sorting
                te_perm = te[:, ord_tr]  # (V_te, 4096)
                for w in (8, 16, 32, 64, 128, 256):
                    g = te_perm.reshape(te_perm.shape[0], 4096 // w, w)
                    oo_struct[w].append(float((~g.any(axis=-1)).mean()))
                # 4 KiB slab pages (10 cols of 384 B = 3840 B <= 4096 B) -> 410 slabs
                n_slabs = (4096 + 9) // 10
                pad = n_slabs * 10 - 4096
                te_orig_p = np.pad(te, ((0, 0), (0, pad))).reshape(te.shape[0], n_slabs, 10)
                te_oo_p = np.pad(te_perm, ((0, 0), (0, pad))).reshape(te.shape[0], n_slabs, 10)
                orig_slab4k_pages.append(float(te_orig_p.any(axis=-1).sum(axis=-1).mean()))
                oo_slab4k_pages.append(float(te_oo_p.any(axis=-1).sum(axis=-1).mean()))
                raw_col_active_bytes.append(float(te.sum(axis=-1).mean() * 384.0))

    # Compare per-expert active channel frequency against i.i.d. binomial expected overlap
    out = {
        "name": name,
        "n_records": n_rec,
        "n_steps": n_steps,
        "n_moe": n_moe,
        "n_unique_experts": len(expert_visits),
        "edge_cases": {
            "total_elements": total_elems,
            "negzero_cnt": negzero,
            "nonfinite_cnt": nonfin,
            "d_nonfinite_cnt": d_nonfin,
            "q8_extra_zero_cnt": q8_extra,
            "q8_extra_zero_frac": round(q8_extra / total_elems, 6),
        },
        "zero_frac_f32": round(zero_f32, 6),
        "zero_frac_q8": round(zero_q8, 6),
        "active_cols_mean": round(4096.0 * (1.0 - zero_f32), 1),
        "active_cols_q8_mean": round(4096.0 * (1.0 - zero_q8), 1),
        "activation_zero_dist": act_dist,
        "expert_mean_zero_dist": {
            "n_experts_ge2": len(exp_zero_means),
            "min": round(float(np.min(exp_zero_means)), 5) if exp_zero_means else 0,
            "p10": round(float(np.percentile(exp_zero_means, 10)), 5) if exp_zero_means else 0,
            "p50": round(float(np.percentile(exp_zero_means, 50)), 5) if exp_zero_means else 0,
            "p90": round(float(np.percentile(exp_zero_means, 90)), 5) if exp_zero_means else 0,
            "max": round(float(np.max(exp_zero_means)), 5) if exp_zero_means else 0,
        },
        "struct_zero_orig_f32": struct_f32,
        "struct_zero_orig_q8": struct_q8,
        "iid_expected_blk_zero_f32": {
            str(w): round(zero_f32 ** w, 6) for w in (8, 16, 32, 64, 128, 256)
        },
        "temporal_reuse": {
            "jaccard_mean": round(float(np.mean(all_jacc)), 5) if all_jacc else 0,
            "overlap_mean": round(float(np.mean(all_ovlp)), 5) if all_ovlp else 0,
            "within_layer_diff_expert_jacc": round(float(np.mean(within_layer_jacc)), 5) if within_layer_jacc else 0,
            "by_gap": {
                gb: {
                    "n": len(jacc_by_gap[gb]),
                    "jaccard": round(float(np.mean(jacc_by_gap[gb])), 5),
                    "overlap": round(float(np.mean(ovlp_by_gap[gb])), 5),
                }
                for gb in ("1", "2-4", "5-16", "17-64", ">64")
                if gb in jacc_by_gap
            },
            "union_active_frac_by_visits": {
                str(k): {"n": len(union_sizes[k]), "mean": round(float(np.mean(union_sizes[k])), 5)}
                for k in (1, 2, 4, 8, 16, 32)
                if k in union_sizes
            },
        },
        "hot_column_conc_in_sample": {
            str(p): round(float(np.mean(hot_conc_in[p])), 5) for p in (10, 20, 30, 50, 75) if p in hot_conc_in
        },
        "hot_column_conc_oos": {
            str(p): round(float(np.mean(hot_conc_oo[p])), 5) for p in (10, 20, 30, 50, 75) if p in hot_conc_oo
        },
        "oo_permuted_struct_zero": {
            str(w): round(float(np.mean(oo_struct[w])), 5) for w in (8, 16, 32, 64, 128, 256) if w in oo_struct
        },
        "physical_down_est": {
            "raw_down_bytes": 1671168,
            "raw_down_4k_pages": 408,
            "active_col_nibbles_bytes": round(float(np.mean(raw_col_active_bytes)), 1) if raw_col_active_bytes else 0,
            "active_col_nibbles_plus_scales_bytes": round(float(np.mean(raw_col_active_bytes)) + 98304.0, 1) if raw_col_active_bytes else 0,
            "orig_4k_slabs_mean_pages": round(float(np.mean(orig_slab4k_pages)), 2) if orig_slab4k_pages else 0,
            "oo_perm_4k_slabs_mean_pages": round(float(np.mean(oo_slab4k_pages)), 2) if oo_slab4k_pages else 0,
            "oo_perm_4k_slabs_plus_24p_scales": round(float(np.mean(oo_slab4k_pages)) + 24.0, 2) if oo_slab4k_pages else 0,
            "n_experts_ge8_visits": len(oo_slab4k_pages),
        },
        "per_layer": per_layer,
    }
    return out


def cross_domain_perm_test(name_a: str, recs_a: np.ndarray, name_b: str, recs_b: np.ndarray) -> dict:
    """Fit per-expert channel order on domain A, test structured sparsity & 4KiB slab coverage on domain B."""
    freq_a = {}
    for r_i in range(len(recs_a)):
        il = int(recs_a["il"][r_i])
        for k in range(10):
            eid = int(recs_a["expert_ids"][r_i, k])
            if eid < 0:
                continue
            key = (il, eid)
            b = unpack_bits(recs_a["nz_f32"][r_i, k]).astype(np.int32)
            if key in freq_a:
                freq_a[key] += b
            else:
                freq_a[key] = b

    n_shared = 0
    conc_30, conc_50 = [], []
    slab_orig, slab_xdom = [], []
    blk32_xdom = []
    n_slabs = (4096 + 9) // 10
    pad = n_slabs * 10 - 4096
    for r_i in range(len(recs_b)):
        il = int(recs_b["il"][r_i])
        for k in range(10):
            eid = int(recs_b["expert_ids"][r_i, k])
            key = (il, eid)
            if key not in freq_a:
                continue
            fa = freq_a[key]
            ord_a = np.argsort(-fa, kind="stable")
            b = unpack_bits(recs_b["nz_f32"][r_i, k])
            tot = int(b.sum())
            if tot == 0:
                continue
            n_shared += 1
            bp = b[ord_a]
            conc_30.append(float(bp[: int(4096 * 0.30)].sum()) / tot)
            conc_50.append(float(bp[: int(4096 * 0.50)].sum()) / tot)
            blk32_xdom.append(float((~bp.reshape(128, 32).any(axis=-1)).mean()))
            slab_orig.append(int(np.pad(b, (0, pad)).reshape(n_slabs, 10).any(axis=-1).sum()))
            slab_xdom.append(int(np.pad(bp, (0, pad)).reshape(n_slabs, 10).any(axis=-1).sum()))
    return {
        "fit": name_a,
        "test": name_b,
        "n_shared_evals": n_shared,
        "conc_top30": round(float(np.mean(conc_30)), 5) if conc_30 else 0,
        "conc_top50": round(float(np.mean(conc_50)), 5) if conc_50 else 0,
        "blk32_zero_xdom": round(float(np.mean(blk32_xdom)), 5) if blk32_xdom else 0,
        "slab4k_orig_pages": round(float(np.mean(slab_orig)), 2) if slab_orig else 0,
        "slab4k_xdom_pages": round(float(np.mean(slab_xdom)), 2) if slab_xdom else 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    files = sorted(args.dir.glob("*.n27a"))
    loaded = {}
    results = {}
    for f in files:
        name = f.stem
        recs = load_n27a(f)
        loaded[name] = recs
        res = analyze_single(name, recs)
        results[name] = res
        print(f"=== {name} ({res['n_steps']} steps, {res['n_unique_experts']} uniq experts) ===")
        print(f"  zero_f32={res['zero_frac_f32']:.4f} ({res['active_cols_mean']:.1f} active/4096)  zero_q8={res['zero_frac_q8']:.4f} ({res['active_cols_q8_mean']:.1f} active)")
        print(f"  edge: negzero={res['edge_cases']['negzero_cnt']} nonfin={res['edge_cases']['nonfinite_cnt']} d_nonfin={res['edge_cases']['d_nonfinite_cnt']} q8_extra_z={res['edge_cases']['q8_extra_zero_frac']:.4f}")
        print(f"  struct_orig_f32: {res['struct_zero_orig_f32']}")
        print(f"  iid_expected:    {res['iid_expected_blk_zero_f32']}")
        print(f"  temporal_reuse:  jacc={res['temporal_reuse']['jaccard_mean']:.4f} ovlp={res['temporal_reuse']['overlap_mean']:.4f} diff_exp_jacc={res['temporal_reuse']['within_layer_diff_expert_jacc']:.4f}")
        print(f"  union_by_visit:  " + " ".join(f"k{k}:{v['mean']:.3f}" for k, v in res['temporal_reuse']['union_active_frac_by_visits'].items()))
        print(f"  hot_conc_in:     {res['hot_column_conc_in_sample']}")
        print(f"  hot_conc_oos:    {res['hot_column_conc_oos']}")
        print(f"  oo_perm_struct:  {res['oo_permuted_struct_zero']}")
        print(f"  phys_down_est:   {res['physical_down_est']}", flush=True)

    # Cross-domain permutation generalization
    xdom = []
    pairs = [("code", "reasoning"), ("code", "prose"), ("reasoning", "structured"), ("code", "64k"), ("64k", "128k")]
    for a, b in pairs:
        if a in loaded and b in loaded:
            xr = cross_domain_perm_test(a, loaded[a], b, loaded[b])
            xdom.append(xr)
            print(f"=== XDOM {a} -> {b}: {xr}", flush=True)

    payload = {"domains": results, "cross_domain": xdom}
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
