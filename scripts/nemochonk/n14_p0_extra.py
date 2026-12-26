#!/usr/bin/env python3
"""N14 P0 extra sanity checks:
1. Investigate blk.37 up-row NN max_cos=0.7285 (outliers? shared neurons? or constant direction?).
2. Check cross-layer expert cosine similarity (blk.36 vs blk.37).
3. Check down-column NN across 64 experts in blk.37.
4. Check exact MXFP4 marginal entropy across ALL 28 MoE layers (sampled 64 experts/layer).
"""
import math
import os
import struct
import numpy as np
import torch

NSS_PATH = os.path.expanduser("~/bench/n10c/nemochonk_experts.nss")
E2M1_LUT = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)

def entropy(cnt):
    t = cnt.sum()
    p = cnt[cnt > 0].astype(np.float64) / t
    return float(-(p * np.log2(p)).sum())

def dequant_proj(raw_u8, rows, cols):
    blk = raw_u8.reshape(98304, 17)
    sc = np.ldexp(1.0, blk[:, 0].astype(np.int32) - 127).astype(np.float32)
    cd = blk[:, 1:]
    nib = np.concatenate([cd & 0x0F, cd >> 4], axis=1)
    return torch.from_numpy((E2M1_LUT[nib] * sc[:, None]).reshape(rows, cols)).to("cuda")

with open(NSS_PATH, "rb") as f:
    hdr = f.read(4096)
    magic, ver, n_moe, n_exp, proj_b, exp_b, data_off, csum = struct.unpack("<4sIIIQQQQ", hdr[:48])
    moe_blocks = struct.unpack("<28i", hdr[48:48 + 112])

    print("=== ALL 28 MoE LAYERS MARGINAL MXFP4 ENTROPY (64 experts/layer) ===")
    up_bpws, dn_bpws = [], []
    for m in range(28):
        f.seek(data_off + m * n_exp * exp_b)
        buf = np.fromfile(f, dtype=np.uint8, count=64 * exp_b).reshape(64, 2, proj_b)
        res = []
        for p in (0, 1):
            blk = buf[:, p, :].reshape(64, 98304, 17)
            h_sc = entropy(np.bincount(blk[:, :, 0].reshape(-1), minlength=256))
            cd = blk[:, :, 1:].reshape(-1)
            nib_c = np.bincount(cd & 0x0F, minlength=16) + np.bincount(cd >> 4, minlength=16)
            h_n = entropy(nib_c)
            # value-exact (-0 -> +0)
            nib_c0 = nib_c.copy(); nib_c0[0] += nib_c0[8]; nib_c0[8] = 0
            h_n0 = entropy(nib_c0)
            res.append((h_sc, h_n, h_n + h_sc / 32.0, h_n0 + h_sc / 32.0))
        up_bpws.append(res[0][2]); dn_bpws.append(res[1][2])
        print(f"  m={m:2d} blk.{moe_blocks[m]:2d} | UP: sc={res[0][0]:.3f} nib={res[0][1]:.3f} tot={res[0][2]:.4f} (c0={res[0][3]:.4f}) | DN: sc={res[1][0]:.3f} nib={res[1][1]:.3f} tot={res[1][2]:.4f} (c0={res[1][3]:.4f})")
    print(f"MEAN: UP={np.mean(up_bpws):.4f} BPW, DN={np.mean(dn_bpws):.4f} BPW, AVG={0.5*(np.mean(up_bpws)+np.mean(dn_bpws)):.4f} BPW")

    # Inspect MoE 27 (blk.37) high-cosine up-rows and cross-layer blk.36 vs blk.37!
    print("\n=== blk.37 (m=27) HIGH-COSINE NEURON INVESTIGATION ===")
    f.seek(data_off + 27 * n_exp * exp_b)
    b27 = np.fromfile(f, dtype=np.uint8, count=64 * exp_b).reshape(64, 2, proj_b)
    with torch.no_grad():
        U = torch.stack([dequant_proj(b27[e, 0], 4096, 768).half() for e in range(64)], dim=0) # [64, 4096, 768]
        # Compute mean direction across ALL 262,144 neurons
        U_f = U.reshape(-1, 768)
        norms = U_f.float().norm(dim=1)
        print(f"  up-row norms: min={norms.min():.4f} p1={torch.quantile(norms,0.01):.4f} med={norms.median():.4f} p99={torch.quantile(norms,0.99):.4f} max={norms.max():.4f}")
        Un = torch.nn.functional.normalize(U_f.float(), dim=1).half()
        q = Un[:4096]
        db = Un[4096:]
        sim = q @ db.T
        mv, mi = sim.max(dim=1)
        print(f"  fraction of exp0 up-rows with max_cos > 0.50: {float((mv>0.5).float().mean())*100:.2f}%  > 0.60: {float((mv>0.6).float().mean())*100:.2f}%  > 0.70: {float((mv>0.7).float().mean())*100:.2f}%  > 0.85: {float((mv>0.85).float().mean())*100:.2f}%")
        # Check SVD of up-rows of ALL 64 experts (Wait: are neurons in a low-rank cone?)
        sub_un = Un[::64].float() # 4096 normalized neurons
        sv = torch.linalg.svdvals(sub_un)
        et = (sv**2).sum().item()
        print("  normalized neuron SVD energy: " + " ".join(f"r{k}={float((sv[:k]**2).sum()/et)*100:.1f}%" for k in [1, 4, 16, 64, 128, 256]))
        # Check top-1 match pair: are their actual bytes close or just sign/scale?
        top_i = int(mv.argmax().item())
        match_j = int(mi[top_i].item()) + 4096
        match_e, match_r = match_j // 4096, match_j % 4096
        r0_bytes = b27[0, 0].reshape(4096, 408)[top_i]
        r1_bytes = b27[match_e, 0].reshape(4096, 408)[match_r]
        byte_eq = float((r0_bytes == r1_bytes).mean())
        print(f"  BEST MATCH: exp0 row {top_i} <-> exp{match_e} row {match_r}: cos={float(mv[top_i]):.4f}  norm0={float(norms[top_i]):.3f} norm1={float(norms[match_j]):.3f}  raw_byte_eq={byte_eq*100:.2f}%")
        # Check mean direction norm (are neurons anisotropic around a shared mean?)
        mu_dir = Un.float().mean(dim=0)
        print(f"  mean normalized neuron norm: {float(mu_dir.norm()):.4f}")
        # Check cross-layer (m=26 blk.36 vs m=27 blk.37)
        f.seek(data_off + 26 * n_exp * exp_b)
        b26 = np.fromfile(f, dtype=np.uint8, count=16 * exp_b).reshape(16, 2, proj_b)
        U26 = torch.stack([dequant_proj(b26[e, 0], 4096, 768).half() for e in range(16)], dim=0).reshape(-1, 768)
        U26n = torch.nn.functional.normalize(U26.float(), dim=1).half()
        sim_xl = (q @ U26n.T).max(dim=1).values.float()
        print(f"  cross-layer exp0(m27) vs 16exp(m26) up-row max_cos: mean={sim_xl.mean():.4f} p99={torch.quantile(sim_xl,0.99):.4f} max={sim_xl.max():.4f}")
        # Check down columns in m=27 (64 experts * 4096 cols of dim 768)
        D = torch.stack([dequant_proj(b27[e, 1], 768, 4096).T.contiguous().half() for e in range(64)], dim=0).reshape(-1, 768)
        Dn = torch.nn.functional.normalize(D.float(), dim=1).half()
        sim_dn = (Dn[:4096] @ Dn[4096:].T).max(dim=1).values.float()
        print(f"  blk.37 DOWN col NN (exp0 vs 63 other exp): mean={sim_dn.mean():.4f} p90={torch.quantile(sim_dn,0.9):.4f} p99={torch.quantile(sim_dn,0.99):.4f} max={sim_dn.max():.4f}")
        # Check BOTH (up, down) paired neuron cosine sim for top up-match!
        sim_u_pair = (q[top_i:top_i+1] @ db[match_j-4096:match_j-4096+1].T).item()
        sim_d_pair = (Dn[top_i:top_i+1] @ Dn[match_j:match_j+1].T).item()
        print(f"  paired down cos for best up match ({top_i} vs exp{match_e}:{match_r}): up_cos={sim_u_pair:.4f}  dn_cos={sim_d_pair:.4f}")
