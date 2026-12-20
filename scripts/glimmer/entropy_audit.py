#!/usr/bin/env python3
"""Phase 4 entropy and lossless-compression audit for Muse-Glimmer-1.5-30B-INT4."""

from __future__ import annotations

import argparse
import json
import math
import struct
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np


def shannon_bits(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    p = counts[counts > 0].astype(np.float64) / total
    return float(-(p * np.log2(p)).sum())


def conditional_entropy_2d(hist_2d: np.ndarray) -> float:
    """Compute H(Y | X) from counts matrix hist_2d[x, y]."""
    total = float(hist_2d.sum())
    if total <= 0:
        return 0.0
    row_sums = hist_2d.sum(axis=1, keepdims=True)
    mask = (hist_2d > 0) & (row_sums > 0)
    p_xy = hist_2d[mask].astype(np.float64) / total
    p_y_given_x = hist_2d[mask].astype(np.float64) / np.broadcast_to(row_sums, hist_2d.shape)[mask].astype(np.float64)
    return float(-(p_xy * np.log2(p_y_given_x)).sum())


def iter_shard_tensors(shard_path: Path):
    with open(shard_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            o0, o1 = info["data_offsets"]
            f.seek(base + o0)
            raw = f.read(o1 - o0)
            yield name, info["dtype"], info["shape"], raw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path.home() / "Models/Muse-Glimmer-1.5-30B-INT4")
    ap.add_argument("--out", type=Path, default=Path("research/glimmer/entropy_audit.json"))
    ap.add_argument("--sample-layers", type=str, default="0,1,2,3,12,25,26,39,50,51",
                    help="Layers for detailed conditional/group/correlation/zlib audits; 'all' for full scan")
    args = ap.parse_args()

    idx = json.loads((args.model_dir / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    shards = sorted(set(sh for k, sh in wm.items() if k.startswith("model.language_model.") or k.startswith("lm_head.")))
    sample_set = None if args.sample_layers == "all" else {int(x) for x in args.sample_layers.split(",") if x.strip()}

    # Global accumulators over ALL 418 LM quantized modules.
    global_q_hist = np.zeros(16, dtype=np.int64)
    global_adj_hist = np.zeros((16, 16), dtype=np.int64)
    global_byte_hist = np.zeros(256, dtype=np.int64)
    global_bitplane_ones = np.zeros(4, dtype=np.int64)
    global_q_total = 0

    global_scale_lo_hist = np.zeros(256, dtype=np.int64)
    global_scale_hi_hist = np.zeros(256, dtype=np.int64)
    global_off_lo_hist = np.zeros(256, dtype=np.int64)
    global_off_hi_hist = np.zeros(256, dtype=np.int64)
    global_meta_bytes = 0
    global_packed_bytes = 0
    global_norm_bytes = 0

    # Sampled detailed stats (conditional entropy, cross-channel, per-group, zlib baseline).
    scale_cond_hist = np.zeros((32, 16), dtype=np.int64)   # log2(scale) bucket -> q
    off_cond_hist = np.zeros((32, 16), dtype=np.int64)     # offset bucket -> q
    xchan_hist = np.zeros((16, 16), dtype=np.int64)        # q[row, col] vs q[row+1, col]
    group_entropies = []
    zlib_orig_b = 0
    zlib_comp_b = 0
    zlib_meta_orig_b = 0
    zlib_meta_comp_b = 0
    per_tensor = []
    per_layer_bits = defaultdict(lambda: [0.0, 0])  # layer -> [sum_H*n, n]
    per_layer_bytes = defaultdict(int)

    # Stream tensor-by-tensor using safetensors index to keep RAM usage tiny (<300 MiB).
    shard_headers = {}
    shard_bases = {}
    for sh in shards:
        with open(args.model_dir / sh, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            shard_headers[sh] = json.loads(f.read(hlen))
            shard_bases[sh] = 8 + hlen

    def read_tensor(name: str):
        sh = wm[name]
        info = shard_headers[sh][name]
        o0, o1 = info["data_offsets"]
        with open(args.model_dir / sh, "rb") as f:
            f.seek(shard_bases[sh] + o0)
            raw = f.read(o1 - o0)
        return info["dtype"], info["shape"], raw

    packed_names = sorted(
        k for k in wm
        if (k.startswith("model.language_model.") or k.startswith("lm_head.")) and k.endswith(".weight_packed")
    )
    for k in wm:
        if (k.startswith("model.language_model.") or k.startswith("lm_head.")) and not (
            k.endswith(".weight_packed") or k.endswith(".weight_scale") or k.endswith(".weight_offset")
        ):
            info = shard_headers[wm[k]][k]
            global_norm_bytes += info["data_offsets"][1] - info["data_offsets"][0]

    print(f"[audit] streaming {len(packed_names)} packed LM tensors ...", flush=True)
    for name in packed_names:
        prefix = name[: -len(".weight_packed")]
        _, shape, p_raw = read_tensor(name)
        packed_u8 = np.frombuffer(p_raw, dtype=np.uint8)
        global_packed_bytes += len(p_raw)

        sc_name = prefix + ".weight_scale"
        of_name = prefix + ".weight_offset"
        sc = None
        of = None
        if sc_name in wm:
            _, sc_shape, sc_raw = read_tensor(sc_name)
            u16 = np.frombuffer(sc_raw, dtype=np.uint8).reshape(-1, 2)
            global_scale_lo_hist += np.bincount(u16[:, 0], minlength=256)
            global_scale_hi_hist += np.bincount(u16[:, 1], minlength=256)
            global_meta_bytes += len(sc_raw)
            sc = np.frombuffer(sc_raw, dtype=np.float16).reshape(sc_shape)
        if of_name in wm:
            _, of_shape, of_raw = read_tensor(of_name)
            u16 = np.frombuffer(of_raw, dtype=np.uint8).reshape(-1, 2)
            global_off_lo_hist += np.bincount(u16[:, 0], minlength=256)
            global_off_hi_hist += np.bincount(u16[:, 1], minlength=256)
            global_meta_bytes += len(of_raw)
            of = np.frombuffer(of_raw, dtype=np.float16).reshape(of_shape)

        N, K_half = shape
        K = K_half * 2
        n_q = N * K

        bh = np.bincount(packed_u8.ravel(), minlength=256)
        global_byte_hist += bh
        # Low nibble = even, high nibble = odd.
        q_lo = bh.reshape(16, 16).sum(axis=0)
        q_hi = bh.reshape(16, 16).sum(axis=1)
        qh = q_lo + q_hi
        global_q_hist += qh
        global_q_total += n_q
        # Adjacent pair within byte (even -> odd).
        global_adj_hist += bh.reshape(16, 16).T
        # Bit planes 0..3 (LSB to MSB).
        for bp in range(4):
            idx_ones = [i for i in range(16) if (i >> bp) & 1]
            global_bitplane_ones[bp] += int(qh[idx_ones].sum())

        h_sym = shannon_bits(qh)
        h_byte_per_sym = shannon_bits(bh) / 2.0
        h_bp = 0.0
        for bp in range(4):
            p1 = float(qh[[i for i in range(16) if (i >> bp) & 1]].sum()) / n_q
            if 0.0 < p1 < 1.0:
                h_bp += -(p1 * math.log2(p1) + (1.0 - p1) * math.log2(1.0 - p1))

        layer_id = -1
        if ".layers." in name:
            layer_id = int(name.split(".layers.")[1].split(".")[0])
            per_layer_bits[layer_id][0] += h_sym * n_q
            per_layer_bits[layer_id][1] += n_q
            per_layer_bytes[layer_id] += len(packed_u8) + (sc.nbytes if sc is not None else 0) + (of.nbytes if of is not None else 0)

        t_info = {
            "name": prefix,
            "layer": layer_id,
            "shape": [N, K],
            "packed_bytes": int(packed_u8.size),
            "meta_bytes": int((sc.nbytes if sc is not None else 0) + (of.nbytes if of is not None else 0)),
            "h_sym_bpw": round(h_sym, 4),
            "h_byte_pair_bpw": round(h_byte_per_sym, 4),
            "h_bitplane_sum_bpw": round(h_bp, 4),
        }

        do_detail = (sample_set is None) or (layer_id in sample_set) or ("embed_tokens" in name) or ("lm_head" in name)
        if do_detail and sc is not None and of is not None:
            p2d = packed_u8.reshape(N, K_half)
            # Sample up to 256 rows for speed and deterministic coverage.
            step_r = max(1, N // 256)
            p_sub = p2d[::step_r]
            sc_sub = sc[::step_r].astype(np.float32)
            of_sub = of[::step_r].astype(np.float32)
            q_even = p_sub & 0x0F
            q_odd = p_sub >> 4
            # Expand to [Nr, K/256, 256] via stacking.
            q_all = np.empty((p_sub.shape[0], K), dtype=np.uint8)
            q_all[:, 0::2] = q_even
            q_all[:, 1::2] = q_odd

            # Cross-channel adjacent row correlation.
            if q_all.shape[0] >= 2:
                idx_xc = (q_all[:-1].astype(np.int32) << 4) | q_all[1:].astype(np.int32)
                xchan_hist += np.bincount(idx_xc.ravel(), minlength=256).reshape(16, 16)

            # Scale-conditioned bucket (exponent bits / log2 scale).
            sc_safe = np.maximum(np.abs(sc_sub), 1e-12)
            sb = np.clip((np.floor(np.log2(sc_safe)).astype(np.int32) + 20), 0, 31)
            sb_exp = np.repeat(sb, 256, axis=1)
            idx_sc = (sb_exp.ravel() << 4) | q_all.ravel().astype(np.int32)
            scale_cond_hist += np.bincount(idx_sc, minlength=512).reshape(32, 16)

            # Offset-conditioned bucket (offset typically around [-15, 0]).
            ob = np.clip(np.floor((of_sub + 16.0) * 2.0).astype(np.int32), 0, 31)
            ob_exp = np.repeat(ob, 256, axis=1)
            idx_ob = (ob_exp.ravel() << 4) | q_all.ravel().astype(np.int32)
            off_cond_hist += np.bincount(idx_ob, minlength=512).reshape(32, 16)

            # Per-group (256 weights) entropy on up to 2048 groups per tensor.
            qg = q_all.reshape(-1, 256)
            g_step = max(1, qg.shape[0] // 256)
            for g in qg[::g_step]:
                gh = np.bincount(g, minlength=16)
                group_entropies.append(shannon_bits(gh))

            # Simple lossless baseline (zlib level 6 on first 1 MiB of packed + meta).
            z_chunk = packed_u8.ravel()[: 1024 * 1024].tobytes()
            zc = zlib.compress(z_chunk, level=6)
            # Round-trip exactness check on sampled chunk.
            assert zlib.decompress(zc) == z_chunk
            zlib_orig_b += len(z_chunk)
            zlib_comp_b += len(zc)
            m_chunk = sc.ravel()[: 32768].tobytes() + of.ravel()[: 32768].tobytes()
            mc = zlib.compress(m_chunk, level=6)
            assert zlib.decompress(mc) == m_chunk
            zlib_meta_orig_b += len(m_chunk)
            zlib_meta_comp_b += len(mc)
            t_info["zlib_packed_bpw"] = round(len(zc) * 4.0 / len(z_chunk), 4)

        per_tensor.append(t_info)

    h_global_sym = shannon_bits(global_q_hist)
    h_global_byte_per_sym = shannon_bits(global_byte_hist) / 2.0
    h_adj_cond = conditional_entropy_2d(global_adj_hist)
    h_xchan_cond = conditional_entropy_2d(xchan_hist)
    h_scale_cond = conditional_entropy_2d(scale_cond_hist)
    h_off_cond = conditional_entropy_2d(off_cond_hist)

    bp_ent = []
    for bp in range(4):
        p1 = float(global_bitplane_ones[bp]) / global_q_total
        hb = -(p1 * math.log2(p1) + (1.0 - p1) * math.log2(1.0 - p1)) if 0 < p1 < 1 else 0.0
        bp_ent.append({"bit": bp, "p1": round(p1, 6), "entropy_bits": round(hb, 6)})

    h_sc_lo = shannon_bits(global_scale_lo_hist)
    h_sc_hi = shannon_bits(global_scale_hi_hist)
    h_of_lo = shannon_bits(global_off_lo_hist)
    h_of_hi = shannon_bits(global_off_hi_hist)
    # Metadata amortized per weight (1 scale + 1 offset = 4 bytes = 32 bits per 256 weights).
    raw_meta_bpw = global_meta_bytes * 8.0 / global_q_total
    ent_meta_bpw = ((h_sc_lo + h_sc_hi + h_of_lo + h_of_hi) / 32.0) * raw_meta_bpw
    zlib_meta_bpw = raw_meta_bpw * (zlib_meta_comp_b / max(zlib_meta_orig_b, 1))
    zlib_packed_bpw = 4.0 * (zlib_comp_b / max(zlib_orig_b, 1))

    # Block index / codebook overhead estimate (e.g. 64 KiB independently decodable blocks, 4B offset + 64B header).
    overhead_bpw = 0.008  # ~0.2% (~68B / 32KiB block = ~0.008 bpw for 4-bit weights)
    est_total_bpw_sym = h_global_sym + ent_meta_bpw + overhead_bpw
    est_total_bpw_cond = min(h_adj_cond, h_scale_cond, h_off_cond) + ent_meta_bpw + overhead_bpw
    sans_embed_n_w = global_q_total - 202048 * 6656
    sans_embed_raw_gib = (global_packed_bytes + global_meta_bytes - (661.31 * 1024 * 1024)) / (1024**3)
    est_sans_embed_gib_sym = (sans_embed_n_w * est_total_bpw_sym / 8.0 + global_norm_bytes) / (1024**3)
    est_sans_embed_gib_cond = (sans_embed_n_w * est_total_bpw_cond / 8.0 + global_norm_bytes) / (1024**3)

    ge = np.array(group_entropies, dtype=np.float64)
    res = {
        "model_dir": str(args.model_dir),
        "lm_quant_tensors": len(packed_names),
        "lm_quant_weights": int(global_q_total),
        "raw_packed_bytes": int(global_packed_bytes),
        "raw_meta_bytes": int(global_meta_bytes),
        "raw_norm_bytes": int(global_norm_bytes),
        "raw_total_lm_bpw": round((global_packed_bytes + global_meta_bytes) * 8.0 / global_q_total, 4),
        "global_q_histogram": global_q_hist.tolist(),
        "global_symbol_entropy_bpw": round(h_global_sym, 4),
        "global_byte_pair_entropy_bpw": round(h_global_byte_per_sym, 4),
        "adjacent_col_cond_entropy_bpw": round(h_adj_cond, 4),
        "cross_channel_row_cond_entropy_bpw": round(h_xchan_cond, 4),
        "scale_conditioned_entropy_bpw": round(h_scale_cond, 4),
        "offset_conditioned_entropy_bpw": round(h_off_cond, 4),
        "bit_planes": bp_ent,
        "bit_plane_sum_bpw": round(sum(x["entropy_bits"] for x in bp_ent), 4),
        "per_group_entropy_sample": {
            "n_groups": int(len(ge)),
            "min": round(float(ge.min()), 4),
            "p05": round(float(np.percentile(ge, 5)), 4),
            "median": round(float(np.median(ge)), 4),
            "mean": round(float(ge.mean()), 4),
            "p95": round(float(np.percentile(ge, 95)), 4),
            "max": round(float(ge.max()), 4),
        },
        "metadata_entropy": {
            "raw_meta_bpw": round(raw_meta_bpw, 4),
            "scale_lo_byte_bits": round(h_sc_lo, 4),
            "scale_hi_byte_bits": round(h_sc_hi, 4),
            "offset_lo_byte_bits": round(h_of_lo, 4),
            "offset_hi_byte_bits": round(h_of_hi, 4),
            "marginal_meta_bpw": round(ent_meta_bpw, 4),
            "zlib_meta_bpw": round(zlib_meta_bpw, 4),
        },
        "zlib_baseline_roundtrip_verified": {
            "packed_bytes_sampled": zlib_orig_b,
            "packed_comp_bytes": zlib_comp_b,
            "packed_bpw": round(zlib_packed_bpw, 4),
            "meta_bytes_sampled": zlib_meta_orig_b,
            "meta_comp_bytes": zlib_meta_comp_b,
            "meta_bpw": round(zlib_meta_bpw, 4),
            "combined_bpw": round(zlib_packed_bpw + zlib_meta_bpw, 4),
        },
        "estimated_total_with_overhead": {
            "overhead_bpw_assumed": overhead_bpw,
            "sym_plus_meta_bpw": round(est_total_bpw_sym, 4),
            "best_1d_cond_plus_meta_bpw": round(est_total_bpw_cond, 4),
            "raw_sans_embed_gib": round(sans_embed_raw_gib, 4),
            "est_sans_embed_gib_sym": round(est_sans_embed_gib_sym, 4),
            "est_sans_embed_gib_best_1d_cond": round(est_sans_embed_gib_cond, 4),
        },
        "per_layer_symbol_entropy_bpw": {
            str(l): round(v[0] / v[1], 4) for l, v in sorted(per_layer_bits.items())
        },
        "per_tensor_count": len(per_tensor),
        "per_tensor_sample_extremes": {
            "lowest_5": sorted(per_tensor, key=lambda x: x["h_sym_bpw"])[:5],
            "highest_5": sorted(per_tensor, key=lambda x: x["h_sym_bpw"], reverse=True)[:5],
        },
        "per_tensor": per_tensor,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_tensor",)}, indent=2))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
