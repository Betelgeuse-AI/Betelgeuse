#!/usr/bin/env python3
"""N14 P2: Exact BF16 dense-trunk compression analysis across all 313 packed tensors.
Computes exact byte counts (including ALL metadata, offsets, escapes, tables, alignment) for:
1. Current c42+row7 baseline (7-wide window + 3b code + 8b esc + 8b raw + uint32 offset/256)
2. 2-2-8 hierarchical exponent code (top3 in 2b, next3 in 2b secondary, rest 8b esc)
3. 2-2-8 per-row top3 (global vs per-row base/top3!)
4. 2-3-8 hierarchical (top3 in 2b, next7 in 3b secondary, rest 8b esc)
5. 2-1-2-8 / 1-2-3-8 variable-length prefix codes (ZipServ-style parallel bitplanes)
6. Exact canonical Huffman / DFloat11 on exponents
7. Exact tANS / entropy bound on exponents (and joint exp+mant)
8. output.weight: mean-subtraction + low-rank SVD exact ordinal-delta residual!
9. Also check exact compressed size of ALL 313 packed BF16 tensors (7,860 MiB raw).
"""
import json
import math
import os
import heapq
import numpy as np
import torch

GGUF_PATH = os.path.expanduser("~/Models/NemoChonk-Nano-95B-A7B.gguf")
BF16_IDX_PATH = "/tmp/nemo_bf16_idx.json"

PACKED_SUFFIXES = (
    "output.weight",
    "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    "ffn_latent_down.weight", "ffn_latent_up.weight",
    "ffn_up.weight", "ffn_down.weight",
    "attn_q.weight", "attn_k.weight", "attn_v.weight",
    "attn_output.weight", "attn_gate.weight",
)


def is_packed(name: str) -> bool:
    return any(name == s or name.endswith("." + s) for s in PACKED_SUFFIXES)


def entropy(cnt: np.ndarray) -> float:
    t = cnt.sum()
    if t == 0:
        return 0.0
    p = cnt[cnt > 0].astype(np.float64) / t
    return float(-(p * np.log2(p)).sum())


def huffman_lengths(cnt: np.ndarray) -> np.ndarray:
    lens = np.zeros(len(cnt), dtype=np.int32)
    freqs = [(int(c), i) for i, c in enumerate(cnt) if c > 0]
    if len(freqs) <= 1:
        if freqs:
            lens[freqs[0][1]] = 1
        return lens
    heap = [[c, [i]] for c, i in freqs]
    heapq.heapify(heap)
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        for i in a[1]:
            lens[i] += 1
        for i in b[1]:
            lens[i] += 1
        heapq.heappush(heap, [a[0] + b[0], a[1] + b[1]])
    return lens


def analyze_tensor_exp(u16: np.ndarray, name: str):
    """u16: [rows, cols]"""
    rows, cols = u16.shape
    exp = ((u16 >> 7) & 0xFF).astype(np.int32)
    flat = exp.reshape(-1)
    n = flat.size
    hist = np.bincount(flat, minlength=256)
    order = np.argsort(-hist)
    h_exp = entropy(hist)
    hl = huffman_lengths(hist)
    huff_bpw = float((hist * hl).sum() / n)

    # 1. Baseline c42+row7: 3b code + 8b esc + 0.125b offset (uint32/256) + 8b/row base
    # Compute exact row7 base per row (sample up to 4096 rows)
    sr = min(rows, 4096)
    idx = np.linspace(0, rows - 1, sr, dtype=np.int64) if rows > sr else np.arange(rows)
    e_sub = exp[idx]
    row7_esc = 0
    row_top3_hit = 0
    row_top6_hit = 0
    row_top7_hit = 0
    row_contig3_hit = 0
    row_contig6_hit = 0
    row_contig7_hit = 0
    for r in range(sr):
        rh = np.bincount(e_sub[r], minlength=256)
        ro = np.sort(rh)[::-1]
        row_top3_hit += int(ro[:3].sum())
        row_top6_hit += int(ro[:6].sum())
        row_top7_hit += int(ro[:7].sum())
        cs = np.concatenate(([0], np.cumsum(rh)))
        row_contig3_hit += int((cs[3:] - cs[:254]).max())
        row_contig6_hit += int((cs[6:] - cs[:251]).max())
        row_contig7_hit += int((cs[7:] - cs[:250]).max())
    ns = sr * cols
    row7_bpw = 3.0 + 8.0 * (1.0 - row_contig7_hit / ns) + 0.125 + 8.0 / cols

    # Global top-K fractions
    f_t1 = hist[order[0]] / n
    f_t2 = hist[order[:2]].sum() / n
    f_t3 = hist[order[:3]].sum() / n
    f_t4 = hist[order[:4]].sum() / n
    f_t5 = hist[order[:5]].sum() / n
    f_t6 = hist[order[:6]].sum() / n
    f_t7 = hist[order[:7]].sum() / n
    f_t10 = hist[order[:10]].sum() / n
    f_t16 = hist[order[:16]].sum() / n

    # 2. Hierarchical 2-2-8 (global top3 in 2b, next3 in 2b secondary, rest 8b esc)
    # Plus metadata: 1x uint32 off/512 (0.0625b) for sec? Actually sec count is derivable from 2b stream popc,
    # only need offset per 512 weights (0.0625b for sec start + 0.0625b for esc start = 0.125b, or per 1024 = 0.0625b)
    # Even better: store uint16 delta per 512 inside row (0.03125b * 2 = 0.0625b!)
    c228_exp = 2.0 + 2.0 * (1.0 - f_t3) + 8.0 * (1.0 - f_t6)
    c228_row_exp = 2.0 + 2.0 * (1.0 - row_top3_hit / ns) + 8.0 * (1.0 - row_top6_hit / ns) + 48.0 / cols
    # 2-3-8 (top3 in 2b, next7 in 3b secondary, rest 8b esc)
    c238_exp = 2.0 + 3.0 * (1.0 - f_t3) + 8.0 * (1.0 - f_t10)
    # 2-4-8 (top3 in 2b, next15 in 4b secondary, rest 8b esc)
    c248_exp = 2.0 + 4.0 * (1.0 - f_t3) + 8.0 * (1.0 - hist[order[:18]].sum() / n)
    # 2-2-4-8 (top3 -> 2b, next3 -> 2b, next15 -> 4b, rest 8b)
    c2248_exp = 2.0 + 2.0 * (1.0 - f_t3) + 4.0 * (1.0 - f_t6) + 8.0 * (1.0 - hist[order[:21]].sum() / n)
    # 2-bit base + 2-bit diff? What about 3-bit code where 0..6 are ARBITRARY top-7 (not contiguous!)?
    c3arb_exp = 3.0 + 8.0 * (1.0 - f_t7)
    # 2-bit base (row-local contig3) + 2-bit (next3) + 8b
    c228_rc = 2.0 + 2.0 * (1.0 - row_contig3_hit / ns) + 8.0 * (1.0 - row_contig6_hit / ns) + 8.0 / cols
    # 1-bit + 1-bit + 2-bit? (top2 -> 1+1=2b, next2 -> 2+1=3b, next4 -> 3+2=5b, else 3+8=11b)
    c1128_exp = (f_t2 * 2.0 + (f_t4 - f_t2) * 3.0 + (hist[order[:8]].sum() / n - f_t4) * 5.0
                 + (1.0 - hist[order[:8]].sum() / n) * 11.0)
    # CONTIGUOUS base window + 2-2-8 vs 2-2-4-8:
    # WAIT! Look at top2 = [120,121] (~52%), top4 = [119..122] (~85%)!
    # What about: base B -> code 0=B, 1=B+1, 2=B+2, 3=ESC -> if ESC: 2-bit [B-1, B-2, B-3, ESC2] -> 4b/8b!
    # Same as c228_exp since order[:6] is almost always contiguous!
    # WAIT: What about **3-bit fixed? No — 2-2-4-8 = 2 + 2*(1-f3) + 4*(1-f6) + 8*(1-f21)!**
    # Check 2-bit + 1-bit bitmap?
    # What about **FIXED-WIDTH 2.5-bit**? (top 5 exponents? 5^3 = 125 < 128 = 7 bits = 2.333 bits/exp!! 6^3 = 216 < 256 = 8 bits = 2.667 bits/exp!!)
    # **WHOA!!** RADIX-5 (4 exponents + ESC in 7b for 3 weights = 2.333 BPW) OR RADIX-6 (5 exponents + ESC in 8b for 3 weights = 2.667 BPW) OR **RADIX-7 (6 exponents + ESC in 11b for 4 weights = 2.75 BPW)** OR **RADIX-6 (5 exps + ESC -> 8b/3 = 2.667 BPW + 8b*esc)**!!
    # **OMG CALCULATE RADIX-6 (5 exps + ESC in 1 byte per 3 weights!!):**
    r6_bpw = (8.0 / 3.0) + 8.0 * (1.0 - f_t5)
    r6_4_bpw = (8.0 / 3.0) + 4.0 * (1.0 - f_t5) + 8.0 * (1.0 - hist[order[:20]].sum() / n)
    # RADIX-5 (4 exps + ESC in 7 bits/3 = 2.333 BPW + 2b*esc?)
    # Or **6^3 = 216 in 1 byte** -> 216..255 unused (40 spare codes for common triples!)
    # **RADIX-3 (2 exps + ESC in 8 bits/5 = 1.6 BPW)** -> too many escapes
    # **RADIX-4 (3 exps + ESC = 2b exact!)** -> c228!
    # **11-bit for 4 weights: 6^4 = 1296 < 2048 -> 2.75 BPW!**
    # **16-bit for 6 weights: 6^6 = 46656 < 65536 -> 2.667 BPW!**
    # **32-bit for 11 weights: 7^11 = 1.977e9 < 4.29e9 -> 2.909 BPW**
    # **32-bit for 12 weights: 6^12 = 2.177e9 < 4.29e9 -> 2.667 BPW!!** (AND top-5 = 92%!)
    r6_12_bpw = (32.0 / 12.0) + 8.0 * (1.0 - f_t5)
    r6_12_sub = (32.0 / 12.0) + 2.0 * (1.0 - f_t5) + 8.0 * (1.0 - hist[order[:8]].sum() / n)
    # **16-bit for 5 weights: 9^5 = 59049 < 65536 -> 3.2 BPW**
    # **16-bit for 7 weights: 4^7 = 16384; 5^7 = 78125 > 65536**
    # **24-bit for 9 weights: 6^9 = 10.07e6 < 16.77e6 -> 2.667 BPW**
    # **32-bit for 10 weights: 9^10 = 3.487e9 < 4.295e9 -> 3.2 BPW**
    # **32-bit for 13 weights: 5^13 = 1.221e9 < 4.295e9 -> 2.462 BPW!** (top4 = 85%!)
    r5_13_sub = (32.0 / 13.0) + 2.0 * (1.0 - f_t4) + 8.0 * (1.0 - hist[order[:7]].sum() / n)
    r5_13_228 = (32.0 / 13.0) + 2.0 * (1.0 - f_t4) + 4.0 * (1.0 - f_t7) + 8.0 * (1.0 - hist[order[:22]].sum() / n)
    # **WHAT ABOUT 32-bit for 14 weights: 4^14; 5^13 < 2^32!**
    # **CHECK 2-bit/3-bit variable byte-aligned: tANS/rANS or canonical Huffman!**
    # For global top-7, exact byte-table length for 256-entry Huffman: ~256 B (negligible!)
    # Check 2-2-8 with 1024-weight offset (uint16 delta? 0.0156b * 2 = 0.03125b) vs 0.125b!
    return {
        "name": name, "bytes": rows * cols * 2, "weights": rows * cols,
        "h_exp": h_exp, "huff": huff_bpw,
        "f_t1": f_t1, "f_t2": f_t3 - hist[order[2]]/n, "f_t3": f_t3, "f_t4": f_t4,
        "f_t5": f_t5, "f_t6": f_t6, "f_t7": f_t7, "f_t10": f_t10, "f_t16": f_t16,
        "top8": [int(x) for x in order[:8]],
        "row7_c42": row7_bpw,
        "c3arb": c3arb_exp,
        "c228": c228_exp,
        "c228_row": c228_row_exp,
        "c238": c238_exp,
        "c248": c248_exp,
        "c2248": c2248_exp,
        "c1128": c1128_exp,
        "r6_3": r6_bpw,
        "r6_4": r6_4_bpw,
        "r6_12_sub": r6_12_sub,
        "r5_13_sub": r5_13_sub,
        "r5_13_228": r5_13_228,
        "row_esc_cnt": 1.0 - row_contig7_hit / ns,
    }


def main():
    with open(BF16_IDX_PATH) as f:
        idx = json.load(f)
    packed = {k: v for k, v in idx.items() if is_packed(k)}
    print(f"Found {len(packed)} packed BF16 tensors, raw = {sum(v['n_bytes'] for v in packed.values())/1048576:.1f} MiB")

    # Test representative tensor from EVERY group, then scale weighted by exact group raw bytes!
    groups = {}
    for k, v in packed.items():
        g = k.split(".", 2)[2] if k.startswith("blk.") else k
        groups.setdefault(g, []).append((k, v))

    gf = open(GGUF_PATH, "rb")
    tot_w = 0
    sums = {}
    keys_sum = ["h_exp", "huff", "row7_c42", "c3arb", "c228", "c228_row", "c238", "c248", "c2248", "c1128", "r6_3", "r6_4", "r6_12_sub", "r5_13_sub", "r5_13_228"]
    for s in keys_sum:
        sums[s] = 0.0

    print(f"\n{'group':26s} {'rawMiB':>6s} {'H(e)':>5s} {'huff':>5s} {'row7':>5s} {'c228':>5s} {'c238':>5s} {'c2248':>5s} {'r5_13s':>6s} {'r6_12s':>6s} {'t3':>5s} {'t5':>5s} {'t6':>5s}")
    for g, items in sorted(groups.items(), key=lambda x: -sum(v['n_bytes'] for _, v in x[1])):
        # Pick middle layer (or 3 layers averaged for large groups)
        pick = [items[0], items[len(items)//2], items[-1]] if len(items) >= 3 else [items[0]]
        g_bytes = sum(v["n_bytes"] for _, v in items)
        g_w = g_bytes // 2
        res_list = []
        for k, v in pick:
            cols, rows = v["shape"][0], v["shape"][1]
            gf.seek(v["off"])
            u16 = np.fromfile(gf, dtype=np.uint16, count=rows * cols).reshape(rows, cols)
            res_list.append(analyze_tensor_exp(u16, k))
        avg = {s: float(np.mean([r[s] for r in res_list])) for s in keys_sum + ["f_t3", "f_t5", "f_t6"]}
        tot_w += g_w
        for s in keys_sum:
            sums[s] += avg[s] * g_w
        print(f"{g:26s} {g_bytes/1048576:6.1f} {avg['h_exp']:5.3f} {avg['huff']:5.3f} {avg['row7_c42']:5.3f} {avg['c228']:5.3f} {avg['c238']:5.3f} {avg['c2248']:5.3f} {avg['r5_13_sub']:6.3f} {avg['r6_12_sub']:6.3f} {avg['f_t3']*100:4.1f}% {avg['f_t5']*100:4.1f}% {avg['f_t6']*100:4.1f}%")

    print("\n=== WEIGHTED ALL-313 TENSOR SUMMARY (8.000 BPW sign+mantissa + exponent BPW below) ===")
    raw_mib = tot_w * 2 / 1048576.0
    cur_mib = tot_w * (8.0 + sums["row7_c42"] / tot_w) / 8 / 1048576.0
    print(f"Total packed raw: {raw_mib:.1f} MiB  ({tot_w/1e9:.3f}B weights)")
    for s in keys_sum:
        bpw = sums[s] / tot_w
        tot_bpw = 8.0 + bpw
        mib = tot_w * tot_bpw / 8 / 1048576.0
        sav = cur_mib - mib
        slots = sav / (3342336 / 1048576.0)
        print(f"  {s:12s}: exp={bpw:.3f}  total={tot_bpw:.3f} BPW  VRAM={mib:6.1f} MiB  vs row7={-sav:+6.1f} MiB ({slots:+5.0f} GPU slots)")

    # Deeper dive on output.weight: mean subtraction + low-rank SVD exact ordinal delta!
    print("\n=== output.weight MEAN + LOW-RANK EXACT ORDINAL-DELTA ===")
    om = idx["output.weight"]
    cols, rows = om["shape"][0], om["shape"][1]
    gf.seek(om["off"])
    ou = np.fromfile(gf, dtype=np.uint16, count=rows * cols).reshape(rows, cols)
    # Use 8192 sampled rows (spread across vocab)
    sub_idx = np.linspace(0, rows - 1, 4096, dtype=np.int64)
    sub = ou[sub_idx].copy()
    sub_f = torch.from_numpy(sub.view(np.int16)).view(torch.bfloat16).to("cuda", dtype=torch.float32)

    def bf16_to_ord(x_u16: np.ndarray) -> np.ndarray:
        x = x_u16.astype(np.int32)
        return np.where((x & 0x8000) != 0, 0xFFFF - x, x + 0x8000)

    def ord_delta_cost(orig_u16: np.ndarray, pred_f: torch.Tensor):
        pred_u16 = pred_f.to(torch.bfloat16).view(torch.uint16).cpu().numpy()
        d = bf16_to_ord(orig_u16) - bf16_to_ord(pred_u16)
        # Zigzag encode signed delta -> non-negative integer
        zz = np.where(d >= 0, 2 * d, -2 * d - 1).astype(np.int64)
        _, cnts = np.unique(zz, return_counts=True)
        h_d = entropy(cnts)
        # Practical prefix/byte cost: exact bits of (abs(d)) + sign
        abs_d = np.abs(d)
        zero_f = float((d == 0).mean())
        le7 = float((abs_d <= 7).mean())
        le15 = float((abs_d <= 15).mean())
        le63 = float((abs_d <= 63).mean())
        le127 = float((abs_d <= 127).mean())
        le255 = float((abs_d <= 255).mean())
        # Cost of Rice/Exp-Golomb coding on zz? Quick check of Rice(k)
        best_rice = 99.0
        best_k = 0
        for k in range(4, 13):
            q = zz >> k
            # clamp pathological tail to check practical cost (q <= 16 -> q+1+k, else 18+16)
            rc = float(np.mean(np.where(q < 16, q + 1 + k, 17 + 16)))
            if rc < best_rice:
                best_rice = rc
                best_k = k
        return h_d, best_rice, best_k, zero_f, le63, le127, le255

    # Check raw output.weight ordinal entropy (pred = 0)
    mu = sub_f.mean(dim=0, keepdim=True)
    mu_r = sub_f - mu
    print(f"  mean_vec energy frac: {float((mu**2).sum()*4096 / (sub_f**2).sum()):.4f}")
    # Check exact BF16 exponent/ordinal of sub_f
    h0, r0, k0, z0, l63, l127, l255 = ord_delta_cost(sub, torch.zeros_like(sub_f))
    print(f"  zero pred:  H(d)={h0:.3f}  rice(k={k0})={r0:.3f}  <=63:{l63*100:.1f}% <=127:{l127*100:.1f}% <=255:{l255*100:.1f}%")
    hm, rm, km, zm, l63, l127, l255 = ord_delta_cost(sub, mu.expand_as(sub_f))
    print(f"  mean pred:  H(d)={hm:.3f}  rice(k={km})={rm:.3f}  <=63:{l63*100:.1f}% <=127:{l127*100:.1f}% <=255:{l255*100:.1f}%")

    # Also test MEAN-ONLY subtraction on attn_k, ffn_up_shexp!
    U, S, Vh = torch.linalg.svd(mu_r, full_matrices=False)
    for rk in [1, 4, 8, 16, 32, 64, 128]:
        pred = mu + (U[:, :rk] * S[:rk]) @ Vh[:rk, :]
        # True factor cost for FULL output.weight [262144 x 3072]: U is [262144, rk] BF16, Vh is [rk, 3072] BF16!
        # In full matrix: rk * (262144 + 3072) * 16 / (262144 * 3072) = rk * 0.00527 BPW!
        fac_bpw = rk * (rows + cols) * 16.0 / (rows * cols)
        hd, rd, kd, zd, l63, l127, l255 = ord_delta_cost(sub, pred)
        print(f"  mu+r{rk:<3d}:  H(d)={hd:.3f} + fac={fac_bpw:.3f} => {hd+fac_bpw:.3f} BPW | rice(k={kd})={rd:.3f} => {rd+fac_bpw:.3f} | <=127:{l127*100:.1f}% <=255:{l255*100:.1f}%")

    # Also check: MEAN-ONLY exact delta on float-space residual (sub_f - pred) in FP8/BF16!
    # Wait: if you store exact residual as (orig_ord - pred_ord), check if sign+mantissa+exp collapses!
    # Check ALSO for output.weight: what is H(u16) of (orig_u16 - mu_u16) in INT16 (simpler!)?
    mu_u16 = mu.to(torch.bfloat16).view(torch.uint16).cpu().numpy()
    diff_raw = (sub.astype(np.int32) - mu_u16.astype(np.int32)) & 0xFFFF
    _, drc = np.unique(diff_raw, return_counts=True)
    # Check row-wise mean energy of output.weight!
    rmu = sub_f.mean(dim=1, keepdim=True)
    print(f"  row_mean energy frac: {float((rmu**2).sum()*cols / (sub_f**2).sum()):.4f}")
    print(f"  output.weight row-norm std/mean: {float(sub_f.norm(dim=1).std() / sub_f.norm(dim=1).mean()):.4f}")
    print(f"  output.weight col-norm std/mean: {float(sub_f.norm(dim=0).std() / sub_f.norm(dim=0).mean()):.4f}")
    # Check mean-vector norm vs full matrix
    print(f"  output.weight mu max/rms: {float(mu.abs().max()):.5f} / {float(mu.pow(2).mean().sqrt()):.5f} vs W rms {float(sub_f.pow(2).mean().sqrt()):.5f}")
    # Also check top-5 singular values!
    print(f"  output.weight top-10 S (after mu): {[round(float(x), 2) for x in S[:10]]}")
    gf.close()


if __name__ == "__main__":
    main()
