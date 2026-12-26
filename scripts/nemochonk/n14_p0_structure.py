#!/usr/bin/env python3
"""N14 P0 Empirical Structure Probe:
1. Dense BF16 trunk entropy, Huffman/DFloat11/2-bit-code bounds, mantissa/sign/zero stats,
   exact row/block exponent span, and low-rank/cross-tensor checks.
2. Native MXFP4 shared expert structure across ALL 512 experts per sampled MoE layer:
   - cross-expert conditional entropy (scales, nibbles, magnitudes, signs)
   - exact block/half-block/quad collisions across all 512 experts
   - pairwise expert cosine similarity & singular value spectrum (inter-expert and intra-expert)
   - permutation-invariant neuron (up-row / down-col) nearest-neighbor similarity across experts
   - shared-base predictive residual entropy (mode/mean/top-SVD exact residual coding)
"""
import json
import math
import os
import struct
import sys
import time

import numpy as np
import torch

GGUF_PATH = os.path.expanduser("~/Models/NemoChonk-Nano-95B-A7B.gguf")
NSS_PATH = os.path.expanduser("~/bench/n10c/nemochonk_experts.nss")
BF16_IDX_PATH = "/tmp/nemo_bf16_idx.json"

E2M1_LUT = np.array([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
], dtype=np.float32)


def entropy_from_counts(counts: np.ndarray) -> float:
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts[counts > 0].astype(np.float64) / total
    return float(-(p * np.log2(p)).sum())


def huffman_avg_len(counts: np.ndarray) -> float:
    import heapq
    freqs = [(int(c), i) for i, c in enumerate(counts) if c > 0]
    total = sum(c for c, _ in freqs)
    if total == 0:
        return 0.0
    if len(freqs) <= 1:
        return 1.0
    heap = [[c, [i]] for c, i in freqs]
    heapq.heapify(heap)
    lengths = {i: 0 for _, i in freqs}
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        for i in a[1]:
            lengths[i] += 1
        for i in b[1]:
            lengths[i] += 1
        heapq.heappush(heap, [a[0] + b[0], a[1] + b[1]])
    return sum(int(counts[i]) * l for i, l in lengths.items()) / total


def window_cost_bpw(exp: np.ndarray, k: int, per_row_base: bool = True, cols: int = 3072) -> tuple[float, float]:
    """Exact cost of k-bit code (2^k - 1 window + escape=8bit) in BPW for exponent plane only."""
    win = (1 << k) - 1
    esc_code = win
    if per_row_base:
        e2 = exp.reshape(-1, cols)
        # sample up to 4096 rows for speed
        if e2.shape[0] > 4096:
            idx = np.linspace(0, e2.shape[0] - 1, 4096, dtype=np.int64)
            e2 = e2[idx]
        # compute best base per row via histogram sliding window
        best_esc = 0
        total_w = e2.size
        for r in range(e2.shape[0]):
            h = np.bincount(e2[r], minlength=256)
            cs = np.concatenate(([0], np.cumsum(h)))
            in_win = cs[win:] - cs[:256 - win + 1]
            best_esc += int(cols - in_win.max())
        esc_rate = best_esc / total_w
    else:
        h = np.bincount(exp, minlength=256)
        cs = np.concatenate(([0], np.cumsum(h)))
        in_win = cs[win:] - cs[:256 - win + 1]
        esc_rate = float(exp.size - in_win.max()) / exp.size
    return k + 8.0 * esc_rate, esc_rate


def probe_bf16_trunk(bf16_idx: dict):
    print("\n================ BF16 DENSE TRUNK STRUCTURE ================")
    sample_names = [
        "output.weight",
        "token_embd.weight",
        "blk.0.attn_k.weight", "blk.10.attn_k.weight", "blk.25.attn_k.weight",
        "blk.0.attn_v.weight", "blk.10.attn_v.weight",
        "blk.0.attn_q.weight", "blk.10.attn_q.weight",
        "blk.0.attn_output.weight", "blk.10.attn_output.weight",
        "blk.0.attn_gate.weight", "blk.10.attn_gate.weight",
        "blk.3.ffn_up_shexp.weight", "blk.19.ffn_up_shexp.weight", "blk.37.ffn_up_shexp.weight",
        "blk.3.ffn_down_shexp.weight", "blk.19.ffn_down_shexp.weight", "blk.37.ffn_down_shexp.weight",
        "blk.0.ffn_up.weight", "blk.0.ffn_down.weight",
        "blk.3.ffn_latent_down.weight", "blk.3.ffn_latent_up.weight",
    ]
    gf = open(GGUF_PATH, "rb")
    def read_u16(meta):
        gf.seek(meta["off"])
        cols, rows = meta["shape"][0], meta["shape"][1]
        return np.fromfile(gf, dtype=np.uint16, count=rows * cols).reshape(rows, cols)

    for name in sample_names:
        if name not in bf16_idx:
            continue
        meta = bf16_idx[name]
        cols, rows = meta["shape"][0], meta["shape"][1]
        u16 = read_u16(meta)
        n_bytes = meta["n_bytes"]
        # sample rows if huge
        if rows > 16384:
            sub = u16[::max(1, rows // 16384), :]
        else:
            sub = u16
        flat = sub.reshape(-1)
        exp = ((flat >> 7) & 0xFF).astype(np.int32)
        mant = (flat & 0x7F).astype(np.int32)
        sgn = (flat >> 15).astype(np.int32)
        sm = (((flat >> 8) & 0x80) | (flat & 0x7F)).astype(np.int32)

        exp_h = entropy_from_counts(np.bincount(exp, minlength=256))
        exp_huff = huffman_avg_len(np.bincount(exp, minlength=256))
        mant_h = entropy_from_counts(np.bincount(mant, minlength=128))
        sgn_h = entropy_from_counts(np.bincount(sgn, minlength=2))
        sm_h = entropy_from_counts(np.bincount(sm, minlength=256))
        word_h = entropy_from_counts(np.bincount(flat, minlength=65536))
        zero_frac = float(((flat & 0x7FFF) == 0).mean())
        tz_odd = float((mant & 1).mean())
        # per-bitplane entropy of mantissa (lsb=0 .. msb=6)
        mb_h = [entropy_from_counts(np.bincount((mant >> b) & 1, minlength=2)) for b in range(7)]
        # conditional entropy H(exp[i] | exp[i-1]) along row
        e_prev = exp.reshape(sub.shape)[:, :-1].reshape(-1)
        e_curr = exp.reshape(sub.shape)[:, 1:].reshape(-1)
        # top exponents share
        ec = np.bincount(exp, minlength=256)
        top_order = np.argsort(-ec)
        top3 = float(ec[top_order[:3]].sum() / flat.size)
        top4 = float(ec[top_order[:4]].sum() / flat.size)
        top5 = float(ec[top_order[:5]].sum() / flat.size)
        top7 = float(ec[top_order[:7]].sum() / flat.size)
        # 2-bit and 3-bit window BPW
        w2_bpw, w2_esc = window_cost_bpw(exp, 2, True, cols)
        w3_bpw, w3_esc = window_cost_bpw(exp, 3, True, cols)
        # global vs per-row 2-bit / 3-bit
        w2g_bpw, _ = window_cost_bpw(exp, 2, False, cols)
        # also check conditional H(exp | exp_left)
        # restrict to top 16 exponents to keep fast
        top16 = np.zeros(256, dtype=np.int32)
        for rank, val in enumerate(top_order[:15]):
            top16[val] = rank + 1
        ep_q = top16[e_prev]
        ec_q = e_curr
        pair_h = 0.0
        for g in range(16):
            m = (ep_q == g)
            cnt = m.sum()
            if cnt > 0:
                pair_h += (cnt / ep_q.size) * entropy_from_counts(np.bincount(ec_q[m], minlength=256))
        # also check H(mant | exp)
        m_cond_e = 0.0
        for val in top_order[:16]:
            m = (exp == val)
            cnt = m.sum()
            if cnt > 0:
                m_cond_e += (cnt / flat.size) * entropy_from_counts(np.bincount(mant[m], minlength=128))
        rem_mask = np.isin(exp, top_order[:16], invert=True)
        if rem_mask.sum() > 0:
            m_cond_e += (rem_mask.sum() / flat.size) * mant_h

        # count weights exact in FP16 (exp in 113..142)
        fp16_ok = float(((exp >= 113) & (exp <= 142) | ((flat & 0x7FFF) == 0)).mean())

        print(f"\n{name} [{rows}x{cols}] ({n_bytes/1048576:.1f} MiB raw, samp={sub.shape[0]} rows)")
        print(f"  H(exp)={exp_h:.3f} (huff={exp_huff:.3f})  H(exp|left)={pair_h:.3f}  H(mant)={mant_h:.3f}  H(mant|exp)={m_cond_e:.3f}  H(sgn)={sgn_h:.3f}  H(u16)={word_h:.3f}")
        print(f"  zero={zero_frac*100:.2f}%  mant_lsb1={tz_odd*100:.1f}%  mb_H={[round(x,3) for x in mb_h]}  fp16_exact={fp16_ok*100:.2f}%")
        print(f"  top3={top3*100:.1f}% top4={top4*100:.1f}% top5={top5*100:.1f}% top7={top7*100:.1f}%  row_w2={w2_bpw:.3f}(esc={w2_esc*100:.1f}%) row_w3={w3_bpw:.3f}(esc={w3_esc*100:.1f}%) glob_w2={w2g_bpw:.3f}")
        print(f"  THEORETICAL EXACT TOTAL: exp_h+8={exp_h+8.0:.3f}  exp_huff+8={exp_huff+8.0:.3f}  H(exp)+H(sm)={exp_h+sm_h:.3f}  H(exp|left)+H(sm)={pair_h+sm_h:.3f}")
        print(f"  FP16_range_test: if exp in top-7 -> {[int(x) for x in top_order[:7]]}")
        # check 2-bit / 3-bit / 4-bit exponent with exact DFloat11/Huffman/ANS on exp ONLY
        # also check distinct exponents per row (mean/max)
        n_uniq_row = [int(len(np.unique(exp.reshape(sub.shape)[r]))) for r in range(min(256, sub.shape[0]))]
        print(f"  uniq_exp_per_row: mean={np.mean(n_uniq_row):.1f} max={np.max(n_uniq_row)}")

        # Low-rank SVD check on moderate matrices
        if name in ("blk.10.attn_k.weight", "blk.19.ffn_up_shexp.weight", "blk.19.ffn_down_shexp.weight", "output.weight"):
            with torch.no_grad():
                r_take = min(rows, 2048)
                sub_t = torch.from_numpy(u16[:r_take, :].view(np.int16)).view(torch.bfloat16).to("cuda", dtype=torch.float32)
                s = torch.linalg.svdvals(sub_t)
                e_tot = (s ** 2).sum().item()
                fracs = {k: float((s[:k] ** 2).sum().item() / e_tot) for k in [1, 8, 32, 64, 128, 256, 512]}
                print(f"  SVD energy frac (top {r_take} rows): " + " ".join(f"r{k}={v*100:.1f}%" for k, v in fracs.items()))
                # Check if rank-16 residual lowers exponent entropy or BF16 raw entropy!
                U, S, Vh = torch.linalg.svd(sub_t, full_matrices=False)
                for rk in [16, 64]:
                    res = sub_t - (U[:, :rk] * S[:rk]) @ Vh[:rk, :]
                    res_bf16 = res.to(torch.bfloat16).view(torch.uint16).cpu().numpy().reshape(-1)
                    rexp = (res_bf16 >> 7) & 0xFF
                    re_h = entropy_from_counts(np.bincount(rexp, minlength=256))
                    rm_h = entropy_from_counts(np.bincount(res_bf16 & 0x7F, minlength=128))
                    # Note: exact BF16 residual requires storing integer BF16 word delta OR float delta
                    orig_u16 = sub_t.to(torch.bfloat16).view(torch.uint16).cpu().numpy().reshape(-1)
                    apx_u16 = ((U[:, :rk] * S[:rk]) @ Vh[:rk, :]).to(torch.bfloat16).view(torch.uint16).cpu().numpy().reshape(-1)
                    # monotonic BF16 ordinal mapping
                    def bf16_to_ord(x):
                        return np.where((x & 0x8000) != 0, 0xFFFF - x, x + 0x8000).astype(np.int32)
                    d_ord = bf16_to_ord(orig_u16) - bf16_to_ord(apx_u16)
                    vals, cnts = np.unique(d_ord, return_counts=True)
                    d_h = entropy_from_counts(cnts)
                    # also raw XOR
                    xor = (orig_u16 ^ apx_u16).astype(np.int32)
                    _, xcnts = np.unique(xor, return_counts=True)
                    x_h = entropy_from_counts(xcnts)
                    # parameter cost of rank-rk FP16/BF16 factor
                    lr_bpw = rk * (r_take + cols) * 16.0 / (r_take * cols)
                    print(f"    rank={rk}: exp_H(res)={re_h:.3f} mant_H(res)={rm_h:.3f} H(ord_delta)={d_h:.3f} H(xor)={x_h:.3f} + factor={lr_bpw:.3f} BPW => total_ord={d_h+lr_bpw:.3f} total_xor={x_h+lr_bpw:.3f}")

    # Check token_embd vs output.weight correlation/equality
    if "token_embd.weight" in bf16_idx and "output.weight" in bf16_idx:
        te = read_u16(bf16_idx["token_embd.weight"])
        ou = read_u16(bf16_idx["output.weight"])
        same_frac = float((te == ou).mean())
        sub_te = torch.from_numpy(te[:4096].copy().view(np.int16)).view(torch.bfloat16).to("cuda", dtype=torch.float32)
        sub_ou = torch.from_numpy(ou[:4096].copy().view(np.int16)).view(torch.bfloat16).to("cuda", dtype=torch.float32)
        cos = float(torch.nn.functional.cosine_similarity(sub_te, sub_ou, dim=1).mean().item())
        print(f"\n  token_embd vs output.weight: exact_word_match={same_frac*100:.4f}% mean_row_cos={cos:.4f}")
    gf.close()


def decode_mxfp4_proj(raw: np.ndarray, device="cuda"):
    """raw: [N, 1671168] uint8 -> scales [N, 98304] uint8, nibbles [N, 3145728] uint8 (0..15)"""
    # Each projection is 98304 blocks of 17 bytes: [1B scale, 16B packed nibbles]
    blk = raw.reshape(raw.shape[0], 98304, 17)
    sc = blk[:, :, 0]
    cd = blk[:, :, 1:]  # [N, 98304, 16]
    lo = cd & 0x0F
    hi = cd >> 4
    nib = np.concatenate([lo, hi], axis=2).reshape(raw.shape[0], -1)  # [N, 3145728]
    return sc, nib


def dequant_mxfp4_rows(raw_u8: np.ndarray, rows: int, cols: int, device="cuda") -> torch.Tensor:
    """raw_u8: [1671168] uint8 -> float32 [rows, cols]"""
    assert rows * cols == 3145728
    blk = raw_u8.reshape(98304, 17)
    sc = blk[:, 0].astype(np.int32)
    # E8M0 scale: 2^(sc - 127), sc=255 is NaN (unused)
    # In ggml: uint32 e = (sc == 0) ? 0x00400000 : (sc << 23) (exact MXFP4 e8m0->f32; note kvalues_mxfp4 are 2x E2M1 so scale*0.5)
    sc_f = np.ldexp(1.0, sc - 127).astype(np.float32)
    cd = blk[:, 1:]
    lo = cd & 0x0F
    hi = cd >> 4
    nib = np.concatenate([lo, hi], axis=1)  # [98304, 32]
    vals = E2M1_LUT[nib] * sc_f[:, None]
    return torch.from_numpy(vals.reshape(rows, cols)).to(device)


def probe_mxfp4_experts():
    print("\n================ MXFP4 SHARED EXPERT STRUCTURE (ALL 512 EXPERTS) ================")
    with open(NSS_PATH, "rb") as f:
        hdr = f.read(4096)
        magic, ver, n_moe, n_exp, proj_b, exp_b, data_off, csum = struct.unpack("<4sIIIQQQQ", hdr[:48])
        moe_blocks = struct.unpack("<28i", hdr[48:48 + 112])
        print(f"NNS1: magic={magic} ver={ver} n_moe={n_moe} n_exp={n_exp} proj_b={proj_b} exp_b={exp_b}")

        # Probe 4 layers spread across depth: moe_idx 0, 5, 14, 27
        for m in [0, 5, 14, 27]:
            il = moe_blocks[m]
            t0 = time.time()
            # Read first 512 experts? That's 1.67 GiB per layer — fits easily in 11 GiB free RAM!
            # Read in chunks to keep peak RAM low
            layer_off = data_off + m * n_exp * exp_b
            f.seek(layer_off)
            buf = np.fromfile(f, dtype=np.uint8, count=n_exp * exp_b)
            experts = buf.reshape(n_exp, 2, proj_b)  # [512, 2, 1671168]
            print(f"\n--- MoE {m:2d} (blk.{il:2d}) read {buf.nbytes/1048576:.0f} MiB in {time.time()-t0:.2f}s ---")

            for p_idx, p_name in [(0, "up [4096x768]"), (1, "down [768x4096]")]:
                proj = experts[:, p_idx, :]  # [512, 1671168]
                blk = proj.reshape(n_exp, 98304, 17)
                sc = blk[:, :, 0]        # [512, 98304]
                cd = blk[:, :, 1:]       # [512, 98304, 16]

                # 1. Cross-expert exact 17B block, 8B half, 4B quad duplicates across ALL 512 experts
                # Sample 4096 blocks (out of 98304) across all 512 experts (2,097,152 blocks!)
                b_sel = np.linspace(0, 98303, 4096, dtype=np.int64)
                sb = blk[:, b_sel, :]  # [512, 4096, 17]
                # Check duplicates WITHIN the same block position b across e=0..511
                same_pos_17 = 0
                same_pos_16 = 0
                same_pos_4 = 0
                same_pos_sc = 0
                for bi in range(0, 4096, 16):
                    # 17B exact matches across 512 experts at fixed b
                    x17 = np.ascontiguousarray(sb[:, bi, :])
                    v17 = np.unique(x17, axis=0)
                    same_pos_17 += (512 - v17.shape[0])
                    x16 = np.ascontiguousarray(sb[:, bi, 1:])
                    v16 = np.unique(x16, axis=0)
                    same_pos_16 += (512 - v16.shape[0])
                    x4 = np.ascontiguousarray(sb[:, bi, 1:5]).view(np.uint32).reshape(-1)
                    same_pos_4 += (512 - np.unique(x4).size)
                    same_pos_sc += (512 - np.unique(sb[:, bi, 0]).size)
                n_chk = len(range(0, 4096, 16)) * 512

                # 2. Cross-expert conditional entropy at FIXED position (b, k) across all 512 experts!
                # Use GPU torch for blazing fast histogramming across 98304 positions!
                with torch.no_grad():
                    # Sample 8192 blocks across all 512 experts
                    sc_t = torch.from_numpy(np.ascontiguousarray(sc[:, b_sel])).to("cuda", dtype=torch.int64)  # [512, 4096]
                    # Marginal entropy of scale
                    sc_m = torch.bincount(sc_t.reshape(-1), minlength=256).cpu().numpy()
                    h_sc = entropy_from_counts(sc_m)
                    # Conditional H(sc[e, b] | b) across 512 experts! (plug-in + Miller-Madow bias correction!)
                    # counts[b, s]
                    sc_oh = torch.zeros((4096, 256), device="cuda", dtype=torch.float32)
                    sc_oh.scatter_add_(1, sc_t.T, torch.ones_like(sc_t.T, dtype=torch.float32))
                    p_sc = sc_oh / 512.0
                    h_sc_b = float(-(p_sc * torch.where(p_sc > 0, torch.log2(p_sc.clamp(min=1e-12)), torch.zeros_like(p_sc))).sum(dim=1).mean().item())
                    # Miller-Madow correction: (K_nz - 1) / (2 * N * ln 2)
                    mm_sc = float(((sc_oh > 0).sum(dim=1).float() - 1.0).mean().item() / (2 * 512 * math.log(2)))
                    # Mode accuracy for scale across experts
                    sc_mode_acc = float((sc_oh.max(dim=1).values / 512.0).mean().item())

                    # Nibble marginal & conditional H(nib[e, b, k] | b, k) across 512 experts
                    cd_sub = cd[:, b_sel[:1024], :]  # [512, 1024, 16]
                    lo = (cd_sub & 0x0F).reshape(512, -1)
                    hi = (cd_sub >> 4).reshape(512, -1)
                    nib_sub = np.concatenate([lo, hi], axis=1)  # [512, 32768]
                    nt = torch.from_numpy(np.ascontiguousarray(nib_sub)).to("cuda", dtype=torch.int64)
                    nib_m = torch.bincount(nt.reshape(-1), minlength=16).cpu().numpy()
                    h_nib = entropy_from_counts(nib_m)
                    # [32768, 16]
                    nib_oh = torch.zeros((nt.shape[1], 16), device="cuda", dtype=torch.float32)
                    nib_oh.scatter_add_(1, nt.T, torch.ones_like(nt.T, dtype=torch.float32))
                    p_nib = nib_oh / 512.0
                    h_nib_pos = float(-(p_nib * torch.where(p_nib > 0, torch.log2(p_nib.clamp(min=1e-12)), torch.zeros_like(p_nib))).sum(dim=1).mean().item())
                    mm_nib = float(((nib_oh > 0).sum(dim=1).float() - 1.0).mean().item() / (2 * 512 * math.log(2)))
                    nib_mode_acc = float((nib_oh.max(dim=1).values / 512.0).mean().item())

                    # Magnitude (0..7) and Sign (0..1) conditional on position across 512 experts
                    mag_t = nt & 7
                    sgn_t = nt >> 3
                    mag_oh = torch.zeros((nt.shape[1], 8), device="cuda", dtype=torch.float32)
                    mag_oh.scatter_add_(1, mag_t.T, torch.ones_like(mag_t.T, dtype=torch.float32))
                    p_mag = mag_oh / 512.0
                    h_mag = entropy_from_counts(torch.bincount(mag_t.reshape(-1), minlength=8).cpu().numpy())
                    h_mag_pos = float(-(p_mag * torch.where(p_mag > 0, torch.log2(p_mag.clamp(min=1e-12)), torch.zeros_like(p_mag))).sum(dim=1).mean().item())
                    mm_mag = float(((mag_oh > 0).sum(dim=1).float() - 1.0).mean().item() / (2 * 512 * math.log(2)))

                    sgn_p1 = sgn_t.float().mean(dim=0)
                    h_sgn_pos = float(-(sgn_p1 * torch.log2(sgn_p1.clamp(1e-12)) + (1 - sgn_p1) * torch.log2((1 - sgn_p1).clamp(1e-12))).mean().item())
                    mm_sgn = 1.0 / (2 * 512 * math.log(2))

                print(f"  [{p_name}]")
                print(f"    same-pos dup: 17B={same_pos_17/n_chk*100:.4f}%  16B={same_pos_16/n_chk*100:.4f}%  4B={same_pos_4/n_chk*100:.3f}%  sc_uniq={(n_chk-same_pos_sc)/n_chk*100:.2f}%")
                print(f"    scale H: marg={h_sc:.4f}  H(s|b)={h_sc_b:.4f} (MM-corr={h_sc_b+mm_sc:.4f})  mode_acc={sc_mode_acc*100:.1f}%")
                print(f"    nibble H: marg={h_nib:.4f}  H(n|pos)={h_nib_pos:.4f} (MM-corr={h_nib_pos+mm_nib:.4f})  mode_acc={nib_mode_acc*100:.1f}%")
                print(f"    mag H:    marg={h_mag:.4f}  H(m|pos)={h_mag_pos:.4f} (MM-corr={h_mag_pos+mm_mag:.4f})")
                print(f"    sgn H:    H(sgn|pos)={h_sgn_pos:.4f} (MM-corr={h_sgn_pos+mm_sgn:.4f})")
                print(f"    TOTAL CROSS-EXPERT BPW (MM-corr, ideal): {h_nib_pos+mm_nib + (h_sc_b+mm_sc)/32.0:.4f} vs marg {h_nib + h_sc/32.0:.4f}")

                # 3. Dequantized float analysis: pairwise cosine similarity + SVD across ALL 512 experts
                # Take first 16 blocks per row? Better: take a full [4096, 128] or [256, 768] slice across ALL 512 experts
                with torch.no_grad():
                    # 196608 weights per expert (6144 blocks * 32)
                    n_blk_s = 1024  # 32,768 weights per expert -> [512, 32768] = 64 MB FP32
                    # pick evenly spaced blocks
                    sblk = blk[:, b_sel[:n_blk_s], :]
                    s_sc = sblk[:, :, 0].astype(np.int32)
                    s_cd = sblk[:, :, 1:]
                    s_lo = s_cd & 0x0F
                    s_hi = s_cd >> 4
                    s_nib = np.concatenate([s_lo, s_hi], axis=2)  # [512, 1024, 32]
                    vals = E2M1_LUT[s_nib] * np.ldexp(1.0, s_sc - 127).astype(np.float32)[:, :, None]
                    W = torch.from_numpy(vals.reshape(512, -1)).to("cuda")  # [512, 32768]
                    # Pairwise cosine similarity
                    Wn = torch.nn.functional.normalize(W, dim=1)
                    G = Wn @ Wn.T
                    G.fill_diagonal_(0.0)
                    g_abs = G.abs()
                    print(f"    512-expert cosine sim (32K slice): mean={G.mean().item():.4f} mean|.|={g_abs.mean().item():.4f} p99={torch.quantile(g_abs.flatten(), 0.99).item():.4f} max={g_abs.max().item():.4f}")
                    # SVD across experts (after subtracting mean expert)
                    Wm = W - W.mean(dim=0, keepdim=True)
                    mean_energy = float((W.mean(dim=0) ** 2).sum().item() / (W ** 2).mean(dim=0).sum().item())
                    sv = torch.linalg.svdvals(Wm)
                    et = (sv ** 2).sum().item()
                    sfrac = {k: float((sv[:k] ** 2).sum().item() / et) for k in [1, 4, 16, 32, 64, 128, 256]}
                    print(f"    inter-expert mean_energy={mean_energy*100:.2f}%  centered SVD: " + " ".join(f"r{k}={v*100:.1f}%" for k, v in sfrac.items()))

                    # Single-expert intra-matrix SVD (expert 0)
                    if p_idx == 0:
                        W0 = dequant_mxfp4_rows(proj[0], 4096, 768)
                        sv0 = torch.linalg.svdvals(W0)
                        e0 = (sv0 ** 2).sum().item()
                        f0 = {k: float((sv0[:k] ** 2).sum().item() / e0) for k in [16, 64, 128, 256, 384, 512]}
                        print(f"    single-expert0 up [4096x768] SVD: " + " ".join(f"r{k}={v*100:.1f}%" for k, v in f0.items()))

            # 4. PERMUTATION-INVARIANT NEURON SIMILARITY ACROSS EXPERTS!
            # Wait: check exact layout of up/down! In NemoChonk latent MoE:
            # up has shape [ne0=768, ne1=4096] -> 4096 rows of 768 values (or vice versa)
            # Check both orientations if unsure — let's read GGML shape note:
            # 3145728 = 4096 * 768. In GGUF, contiguous inner dim is ne0=768 (24 blocks of 32)!
            # So each intermediate neuron's UP vector is 768 weights = 24 contiguous 17B blocks = 408 bytes!
            # Test across 128 experts * 4096 neurons = 524,288 neurons (1.5 GB? Do 64 experts = 262,144 neurons!)
            with torch.no_grad():
                n_e_neu = 64
                # Verify orientation by checking block scale variance along axis 0 (4096) vs axis 1 (768)!
                u0_blk = experts[0, 0].reshape(98304, 17)
                sc_4096_24 = u0_blk[:, 0].reshape(4096, 24)
                sc_var_within_row = float(sc_4096_24.astype(np.float32).var(axis=1).mean())
                sc_var_across_row = float(sc_4096_24.astype(np.float32).var(axis=0).mean())
                d0_blk = experts[0, 1].reshape(98304, 17)
                dsc_768_128 = d0_blk[:, 0].reshape(768, 128)
                dsc_var_within = float(dsc_768_128.astype(np.float32).var(axis=1).mean())
                dsc_var_across = float(dsc_768_128.astype(np.float32).var(axis=0).mean())
                print(f"    layout check: up sc_var(row768)={sc_var_within_row:.3f} vs col={sc_var_across_row:.3f} | down sc_var(row4096)={dsc_var_within:.3f} vs col={dsc_var_across:.3f}")

                # Decode 64 experts' up matrices [64, 4096, 768] in fp16 on GPU (64*4096*768*2B = 402 MB!)
                U_list = []
                for e in range(n_e_neu):
                    U_list.append(dequant_mxfp4_rows(experts[e, 0], 4096, 768).half())
                U_all = torch.stack(U_list, dim=0)  # [64, 4096, 768] fp16
                U_flat = U_all.reshape(-1, 768)     # [262144, 768]
                U_norm = torch.nn.functional.normalize(U_flat.float(), dim=1).half()
                # Query 4096 neurons from expert 0 against ALL 63 other experts (258,048 neurons)!
                q = U_norm[:4096]
                db = U_norm[4096:]
                # Also check absolute dot product (sign flip of both up+down neuron is invariant in linear, wait: ReLU^2 is NOT sign-invariant, only positive!)
                sim = q @ db.T  # [4096, 258048] fp16 (~2 GB)
                max_pos = sim.max(dim=1).values.float()
                max_abs = sim.abs().max(dim=1).values.float()
                print(f"    NEURON NN (exp0 4096 up-rows vs 63 other exp = 258K neurons):")
                print(f"      max_cos:     mean={max_pos.mean().item():.4f}  p90={torch.quantile(max_pos,0.9).item():.4f}  p99={torch.quantile(max_pos,0.99).item():.4f}  max={max_pos.max().item():.4f}")
                print(f"      max|cos|:    mean={max_abs.mean().item():.4f}  p90={torch.quantile(max_abs,0.9).item():.4f}  p99={torch.quantile(max_abs,0.99).item():.4f}  max={max_abs.max().item():.4f}")
                # Check exact byte-equal 408-byte up-rows across 64 experts?
                del sim, U_norm, U_flat, U_all, U_list
                torch.cuda.empty_cache()

                # Also check global 16B code block uniqueness across ALL 512 experts of MoE layer (sample 4M blocks!)
                sample_16 = cd[:, ::8, :].reshape(-1, 16)  # 512 * 12288 = 6.29M blocks
                # Hash first 8 bytes + last 8 bytes as two uint64 -> python/numpy unique
                a = np.ascontiguousarray(sample_16).view(np.uint64).reshape(-1, 2)
                h_mix = a[:, 0] ^ (a[:, 1] * np.uint64(0x9e3779b97f4a7c15))
                n_uniq_16 = np.unique(h_mix).size
                # Check 4-byte quads (8 weights)
                q_u32 = np.ascontiguousarray(cd[:, ::8, :]).view(np.uint32).reshape(-1)
                n_uniq_4 = np.unique(q_u32[:10_000_000]).size
                print(f"    GLOBAL DICT (across 512 experts): 16B unique={n_uniq_16}/{len(h_mix)} ({n_uniq_16/len(h_mix)*100:.4f}%) | 4B unique={n_uniq_4}/10000000 ({n_uniq_4/1e7*100:.3f}%)")

                # Check down-matrix [768, 4096] column-wise NN (64 experts) too! Wait: check if up rows have shared low-rank basis with exact residual!
                # Check if raw E2M1 up-row vector quantization helps? (Wait: if max_cos ~0.2, VQ won't compress exact E2M1!)


if __name__ == "__main__":
    print(f"CUDA: {torch.cuda.get_device_name(0)}, free={torch.cuda.mem_get_info()[0]/1024**3:.2f} GiB")
    with open(BF16_IDX_PATH) as f:
        bf16_idx = json.load(f)
    probe_bf16_trunk(bf16_idx)
    probe_mxfp4_experts()
