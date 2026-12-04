#!/usr/bin/env python3
"""Sealed INT8 Q4O2 evaluator, CPU AVX-VNNI latency probe, and MCT1 multi-capacity baseline."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from .gpu_lock import default_qwen4_oracle_dir
from .residency import TRUNK_EXPERT_MIB, deadline_budget_experts, summarize_mct1_capacities
from .train import Q4O2_MAGIC, Q4O2_VERSION, Qwen4SplitDataset
from .trace_format import QWEN4_NE, QWEN4_TOPK


def load_q4o2_int8_numpy(path: Path) -> dict:
    """Load exported INT8 Q4O2 binary directly into dequantized FP32 arrays matching AVX-VNNI math."""
    with open(path, "rb") as f:
        magic, ver, d_in, n_tgt, n_caps, t_dim, lh, depth, lead_k = struct.unpack("<9I", f.read(36))
        if magic != Q4O2_MAGIC or ver != Q4O2_VERSION:
            raise ValueError(f"Invalid Q4O2 file {path}: {magic:#x} v{ver}")
        target_layers = np.frombuffer(f.read(n_tgt * 4), dtype=np.int32).copy()
        capacities = np.frombuffer(f.read(n_caps * 4), dtype=np.int32).copy()

        def read_q8(shape: tuple[int, ...]) -> np.ndarray:
            cols = shape[-1]
            rows = int(np.prod(shape[:-1]))
            q = np.frombuffer(f.read(rows * cols), dtype=np.int8).astype(np.float32).reshape(rows, cols)
            sc = np.frombuffer(f.read(rows * 4), dtype=np.float32).reshape(rows, 1)
            return (q * sc).reshape(shape)

        def read_f32(shape: tuple[int, ...]) -> np.ndarray:
            n = int(np.prod(shape))
            return np.frombuffer(f.read(n * 4), dtype=np.float32).reshape(shape).copy()

        w_in = read_q8((n_tgt, t_dim, d_in))
        b_in = read_f32((n_tgt, t_dim))
        w_step = read_f32((n_tgt, t_dim, 4))
        res = []
        for _ in range(depth):
            res.append((read_q8((n_tgt, t_dim, t_dim)), read_f32((n_tgt, t_dim)),
                        read_q8((n_tgt, t_dim, t_dim)), read_f32((n_tgt, t_dim))))
        wh1 = read_q8((n_tgt, lh, t_dim))
        bh1 = read_f32((n_tgt, lh))
        wh2 = read_q8((n_tgt, QWEN4_NE, lh))
        wskip = read_q8((n_tgt, QWEN4_NE, t_dim))
        bh2 = read_f32((n_tgt, QWEN4_NE))
        w_cost = read_f32((n_tgt, n_caps, 2, t_dim))
        b_cost = read_f32((n_tgt, n_caps, 2))
        mtp_w1 = read_q8((t_dim, d_in))
        mtp_b1 = read_f32((t_dim,))
        mtp_wh = read_q8((QWEN4_NE, t_dim))
        mtp_bh = read_f32((QWEN4_NE,))

    return {
        "cfg": {"d_in": d_in, "n_tgt": n_tgt, "n_caps": n_caps, "t_dim": t_dim, "lh": lh, "depth": depth, "lead_k": lead_k},
        "target_layers": target_layers,
        "capacities": capacities,
        "w_in": w_in, "b_in": b_in, "w_step": w_step, "res": res,
        "wh1": wh1, "bh1": bh1, "wh2": wh2, "wskip": wskip, "bh2": bh2,
        "w_cost": w_cost, "b_cost": b_cost,
        "mtp_w1": mtp_w1, "mtp_b1": mtp_b1, "mtp_wh": mtp_wh, "mtp_bh": mtp_bh,
    }


def _silu(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return x / (1.0 + np.exp(-xc))


def _rmsnorm(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def eval_q4o2_sealed(q4o2_path: Path, cache_dir: Path, max_samples: int = 2048) -> dict:
    """Run quantized INT8 evaluation on held-out sealed cache split across capacities and modes."""
    m = load_q4o2_int8_numpy(q4o2_path)
    cfg = m["cfg"]
    lead_k = cfg["lead_k"]
    ds = Qwen4SplitDataset(cache_dir, lead_k=lead_k, include_prefill=False)
    idx = ds.trunk_idx[:max_samples]
    if len(idx) == 0:
        raise RuntimeError(f"No trunk samples in {cache_dir}")

    x = np.asarray(ds.taps_q8[idx][:, ds.src_tap_slots], dtype=np.float32) * (
        np.asarray(ds.tap_scale[idx][:, ds.src_tap_slots], dtype=np.float32)[..., None]
    )
    xn = _rmsnorm(x)  # [N, L_t, 2048]
    sk = np.asarray(ds.step_kind[idx], dtype=np.float32)
    bn = np.asarray(ds.batch_n[idx], dtype=np.float32)
    ps = np.asarray(ds.pos[idx], dtype=np.float32)
    sf = np.stack([
        (sk == 1).astype(np.float32),
        np.clip(bn / 8.0, 0.0, 1.0),
        np.log1p(np.maximum(0.0, ps)) / 14.0,
        np.full_like(sk, lead_k / 4.0),
    ], axis=-1)

    # Quantized INT8 forward pass per target layer [L_t, N, ...]
    h = np.einsum("nld,ltd->nlt", xn, m["w_in"]) + np.einsum("nd,ltd->nlt", sf, m["w_step"]) + m["b_in"][None]
    h = _silu(h)
    for wr1, br1, wr2, br2 in m["res"]:
        rn = _rmsnorm(h)
        rm = _silu(np.einsum("nlt,lkt->nlk", rn, wr1) + br1[None])
        h = h + np.einsum("nlk,ltk->nlt", rm, wr2) + br2[None]
    hn = _rmsnorm(h)
    hid = _silu(np.einsum("nlt,lht->nlh", hn, m["wh1"]) + m["bh1"][None])
    z = np.einsum("nlh,leh->nle", hid, m["wh2"]) + np.einsum("nlt,let->nle", hn, m["wskip"]) + m["bh2"][None]
    c_raw = np.einsum("nlt,lckt->nclk", hn, m["w_cost"]) + m["b_cost"].transpose(1, 0, 2)[None]
    pred_cost_mib = np.log1p(np.exp(np.clip(c_raw[..., 0], -20.0, 20.0)))
    dl_prob = 1.0 / (1.0 + np.exp(-np.clip(c_raw[..., 1], -30.0, 30.0)))

    ids = np.asarray(ds.topk_ids[idx][:, ds.target_layers], dtype=np.int64)  # [N, L_t, 8]
    y_true = np.zeros_like(z, dtype=np.bool_)
    np.put_along_axis(y_true, ids, True, axis=-1)

    # Top-8 & Top-16 overall assignment recall + verify split vs decode split
    top8_pred = np.argpartition(z, -8, axis=-1)[..., -8:]
    top16_pred = np.argpartition(z, -16, axis=-1)[..., -16:]
    hits8 = np.take_along_axis(y_true, top8_pred, axis=-1).sum(axis=-1)
    hits16 = np.take_along_axis(y_true, top16_pred, axis=-1).sum(axis=-1)

    res = np.asarray(ds.resident[:, idx][:, :, ds.target_layers], dtype=np.bool_)  # [C, N, L_t, NE]
    mis = np.asarray(ds.misses[:, idx][:, :, ds.target_layers], dtype=np.float32)

    cap_metrics = []
    budget_k = deadline_budget_experts(lead_k)
    for ci, cap in enumerate(m["capacities"]):
        nr_mask = ~res[ci]  # [N, L_t, NE]
        nr_true = y_true & nr_mask
        # Mask out resident experts so oracle ranks ONLY useful nonresident experts
        z_nr = np.where(nr_mask, z, -1e9)
        nr_top8 = np.argpartition(z_nr, -8, axis=-1)[..., -8:]
        nr_top16 = np.argpartition(z_nr, -16, axis=-1)[..., -16:]
        nr_pos_total = max(1, int(nr_true.sum()))
        nr_hit8 = int(np.take_along_axis(nr_true, nr_top8, axis=-1).sum())
        nr_hit16 = int(np.take_along_axis(nr_true, nr_top16, axis=-1).sum())

        # Compare against static frequency prior on nonresident set
        cost_mae = float(np.mean(np.abs(pred_cost_mib[:, ci, :] - mis[ci] * TRUNK_EXPERT_MIB)))
        dl_true = (mis[ci] > budget_k)
        dl_acc = float(np.mean((dl_prob[:, ci, :] > 0.5) == dl_true))

        cap_metrics.append({
            "cap_mib": int(cap),
            "nonresident_positives": int(nr_true.sum()),
            "nonresident_recall_at_8_pct": round(100.0 * nr_hit8 / nr_pos_total, 2),
            "nonresident_recall_at_16_pct": round(100.0 * nr_hit16 / nr_pos_total, 2),
            "nonresident_prec_at_16_pct": round(100.0 * nr_hit16 / max(1, z.shape[0] * z.shape[1] * 16), 2),
            "transfer_cost_mae_mib": round(cost_mae, 3),
            "deadline_acc_pct": round(100.0 * dl_acc, 2),
            "budget_experts_clean_pcie": round(budget_k, 2),
        })

    mtp_acc = None
    if len(ds.mtp_idx) > 0:
        mi = ds.mtp_idx[:min(len(ds.mtp_idx), max_samples)]
        mb = ds.sample_mtp_batch(mi, device_cpu := __import__("torch").device("cpu"))
        if mb is not None:
            mx, mids, _ = mb
            mxn = _rmsnorm(mx.numpy())
            mh = _silu(mxn @ m["mtp_w1"].T + m["mtp_b1"])
            mz = mh @ m["mtp_wh"].T + m["mtp_bh"]
            mt = np.zeros_like(mz, dtype=np.bool_)
            np.put_along_axis(mt, mids.numpy(), True, axis=-1)
            m8 = np.argpartition(mz, -8, axis=-1)[..., -8:]
            mtp_acc = round(100.0 * float(np.take_along_axis(mt, m8, axis=-1).sum()) / float(len(mi) * QWEN4_TOPK), 2)

    host_cols = ds.target_layers < 25
    if np.any(host_cols):
        host_hit8 = int(hits8[:, host_cols].sum())
        host_hit16 = int(hits16[:, host_cols].sum())
        host_tot = max(1, int(hits8.shape[0] * np.sum(host_cols) * QWEN4_TOPK))
        static_cfg_b = {
            "host_layers": int(np.sum(host_cols)),
            "nonresident_recall_at_8_pct": round(100.0 * host_hit8 / host_tot, 2),
            "nonresident_recall_at_16_pct": round(100.0 * host_hit16 / host_tot, 2),
        }
    else:
        static_cfg_b = None

    is_decode = (sk == 0)
    is_verify = (sk == 1)
    return {
        "lead_k": int(lead_k),
        "n_samples": int(len(idx)),
        "decode_samples": int(np.sum(is_decode)),
        "verify_samples": int(np.sum(is_verify)),
        "mtp_samples": int(len(ds.mtp_idx)),
        "top8_recall_pct": round(100.0 * float(hits8.mean() / QWEN4_TOPK), 2),
        "top16_recall_pct": round(100.0 * float(hits16.mean() / QWEN4_TOPK), 2),
        "decode_top8_recall_pct": round(100.0 * float(hits8[is_decode].mean() / QWEN4_TOPK), 2) if np.any(is_decode) else None,
        "verify_top8_recall_pct": round(100.0 * float(hits8[is_verify].mean() / QWEN4_TOPK), 2) if np.any(is_verify) else None,
        "mtp_blk40_top8_recall_pct": mtp_acc,
        "static_config_b": static_cfg_b,
        "capacities": cap_metrics,
    }


def bench_cpu_avx_vnni(q4o2_path: Path, iters: int = 2000) -> dict:
    """Compile and run an AVX-VNNI INT8 dot-product timing microbenchmark matching Q4O2 dimensions."""
    m = load_q4o2_int8_numpy(q4o2_path)
    c = m["cfg"]
    cpp_src = f"""
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <immintrin.h>
#include <vector>

static int32_t dot_i8_vnni(const int8_t * w, const uint8_t * x_u8, int cols) {{
    __m256i acc = _mm256_setzero_si256();
    for (int k = 0; k < cols; k += 32) {{
        __m256i xv = _mm256_loadu_si256((const __m256i *)(x_u8 + k));
        __m256i wv = _mm256_loadu_si256((const __m256i *)(w + k));
        acc = _mm256_dpbusd_epi32(acc, xv, wv);
    }}
    alignas(32) int32_t lane[8];
    _mm256_store_si256((__m256i *)lane, acc);
    return lane[0]+lane[1]+lane[2]+lane[3]+lane[4]+lane[5]+lane[6]+lane[7];
}}

int main() {{
    const int d_in = {c["d_in"]};
    const int t_dim = {c["t_dim"]};
    const int lh = {c["lh"]};
    const int ne = {QWEN4_NE};
    std::vector<int8_t> w_in(t_dim * d_in, 3);
    std::vector<int8_t> w_h1(lh * t_dim, 5);
    std::vector<int8_t> w_h2(ne * lh, 7);
    std::vector<int8_t> w_sk(ne * t_dim, 2);
    std::vector<uint8_t> x(d_in, 129);
    std::vector<uint8_t> hq(t_dim, 129);
    std::vector<uint8_t> hhid(lh, 129);
    volatile int64_t sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < {iters}; ++it) {{
        int64_t acc = 0;
        for (int r = 0; r < t_dim; ++r) acc += dot_i8_vnni(w_in.data() + r * d_in, x.data(), d_in);
        for (int r = 0; r < lh; ++r) acc += dot_i8_vnni(w_h1.data() + r * t_dim, hq.data(), t_dim);
        for (int r = 0; r < ne; ++r) acc += dot_i8_vnni(w_h2.data() + r * lh, hhid.data(), lh) + dot_i8_vnni(w_sk.data() + r * t_dim, hq.data(), t_dim);
        sink += acc;
    }}
    auto t1 = std::chrono::steady_clock::now();
    double us_per_layer = std::chrono::duration<double, std::micro>(t1 - t0).count() / {iters};
    printf("{{\\"us_per_layer_head\\": %.3f, \\"q4o2_bytes\\": {q4o2_path.stat().st_size}}}\\n", us_per_layer);
    return sink == -123456789;
}}
"""
    try:
        with tempfile.TemporaryDirectory(prefix="q4o2_vnni_") as td:
            src = Path(td) / "vnni_bench.cpp"
            exe = Path(td) / "vnni_bench"
            src.write_text(cpp_src, encoding="utf-8")
            subprocess.run(["g++", "-O3", "-mavx2", "-mavxvnni", str(src), "-o", str(exe)], check=True)
            out = subprocess.check_output([str(exe)], text=True).strip()
            return json.loads(out)
    except Exception as e:
        return {"error": str(e)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate Q4O2 INT8 models on sealed cache and Q1 MCT1 traces.")
    ap.add_argument("--data-dir", type=Path, default=default_qwen4_oracle_dir())
    ap.add_argument("--leads", default="1,2,4")
    ap.add_argument("--mct1", type=Path, default=Path("/home/zyxciss/fluxaeros-data/qwen4_moe_tune/run-1664-0.trace"))
    ap.add_argument("--split", default="sealed")
    args = ap.parse_args()

    report: dict = {"split": args.split, "q1_mct1_residency": None, "models": []}
    if args.mct1.exists():
        report["q1_mct1_residency"] = summarize_mct1_capacities(str(args.mct1))

    cache_dir = args.data_dir / f"cache_{args.split}"
    for k in [int(x.strip()) for x in args.leads.split(",") if x.strip()]:
        q4o2 = args.data_dir / "checkpoints" / f"lead_k{k}" / "oracle_q4o2.bin"
        if q4o2.exists() and (cache_dir / "cache_meta.json").exists():
            res = eval_q4o2_sealed(q4o2, cache_dir)
            res["avx_vnni_bench"] = bench_cpu_avx_vnni(q4o2)
            report["models"].append(res)

    out_path = args.data_dir / "sealed_eval_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
