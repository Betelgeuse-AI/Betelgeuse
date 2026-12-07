#!/usr/bin/env python3
"""Train and export compact INT8 AVX-VNNI Q4O3 causal routing oracle for Qwen4-35B-A3B adaptive speculation."""
from __future__ import annotations

import argparse
import collections
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.qwen4.oracle_v1.train import quant_act_ste, quant_w_ste, quantize_rows_i8_np, rmsnorm_f32

Q4O3_MAGIC = 0x334F3451  # "Q4O3"
Q4O3_VERSION = 1
DM = 2048
NE = 256
N_CACHED = 25


class SplitMemmapDataset:
    def __init__(self, split_dir: Path, lead_k: int = 1, skip_warmup_steps: int = 10):
        self.dir = split_dir
        self.lead_k = lead_k
        self.taps_q8 = np.load(split_dir / "taps_q8.npy", mmap_mode="r")
        self.tap_scale = np.load(split_dir / "tap_scale.npy", mmap_mode="r")
        self.topk_ids = np.load(split_dir / "topk_ids.npy", mmap_mode="r")
        self.res_before = np.load(split_dir / "res_before.npy", mmap_mode="r")
        self.step_start = np.load(split_dir / "step_row_start.npy", mmap_mode="r")
        self.step_cnt = np.load(split_dir / "step_row_cnt.npy", mmap_mode="r")
        self.row_step_id = np.load(split_dir / "row_step_id.npy", mmap_mode="r")
        self.tgt_layers = np.arange(lead_k, N_CACHED, dtype=np.int32)
        self.src_layers = (self.tgt_layers - lead_k).astype(np.int32)
        self.n_steps = len(self.step_start)
        self.n_rows = len(self.row_step_id)
        s0 = min(skip_warmup_steps, max(0, self.n_steps - 1))
        self.valid_steps = np.arange(s0, self.n_steps, dtype=np.int64)
        self.valid_rows = np.where(self.row_step_id >= s0)[0]

    def sample_batch(self, r_idx: np.ndarray, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xq = np.asarray(self.taps_q8[r_idx][:, self.src_layers], dtype=np.float32)
        sc = np.asarray(self.tap_scale[r_idx][:, self.src_layers], dtype=np.float32)[..., None]
        x = torch.from_numpy(xq * sc).to(dev, non_blocking=True)
        ids = torch.from_numpy(np.asarray(self.topk_ids[r_idx][:, self.tgt_layers], dtype=np.int64)).to(dev, non_blocking=True)
        sid = self.row_step_id[r_idx]
        res = torch.from_numpy(np.asarray(self.res_before[sid][:, self.tgt_layers], dtype=np.bool_)).to(dev, non_blocking=True)
        return x, ids, res


class LinearQ4O3Oracle(nn.Module):
    """Per-layer direct INT8 QAT linear predictor [2048 -> 256] per cached target layer."""
    def __init__(self, n_tgt: int):
        super().__init__()
        self.n_tgt = n_tgt
        self.W_lin = nn.Parameter(torch.randn(n_tgt, NE, DM) * math.sqrt(1.0 / DM))
        self.b_lin = nn.Parameter(torch.full((n_tgt, NE), -3.5))

    def forward(self, x_raw: torch.Tensor, qat: bool = True) -> torch.Tensor:
        x = rmsnorm_f32(x_raw).to(x_raw.dtype).permute(1, 0, 2).contiguous()  # [L_t, B, 2048]
        if qat:
            x = quant_act_ste(x)
        w = quant_w_ste(self.W_lin) if qat else self.W_lin
        z = torch.bmm(x, w.to(x.dtype).transpose(1, 2)).permute(1, 0, 2).float()
        return z + self.b_lin.unsqueeze(0)


def export_q4o3(path: Path, model: LinearQ4O3Oracle, src_layers: np.ndarray, tgt_layers: np.ndarray, lead_k: int, default_tau: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    w_all = model.W_lin.detach().float().cpu().numpy()  # [n_tgt, 256, 2048]
    b_all = model.b_lin.detach().float().cpu().numpy()  # [n_tgt, 256]
    n_tgt = len(tgt_layers)
    with open(tmp, "wb") as f:
        hdr = struct.pack("<6IfI16s", Q4O3_MAGIC, Q4O3_VERSION, DM, NE, n_tgt, lead_k, float(default_tau), 0, b"\x00" * 16)
        assert len(hdr) == 48
        f.write(hdr)
        f.write(np.ascontiguousarray(src_layers, dtype=np.int32).tobytes())
        f.write(np.ascontiguousarray(tgt_layers, dtype=np.int32).tobytes())
        for hi in range(n_tgt):
            q, sc = quantize_rows_i8_np(w_all[hi])
            f.write(np.ascontiguousarray(q, dtype=np.int8).tobytes())
            f.write(np.ascontiguousarray(sc, dtype=np.float32).tobytes())
            f.write(np.ascontiguousarray(b_all[hi], dtype=np.float32).tobytes())
        f.flush()
    tmp.replace(path)


def eval_q4o3_nonres_pr(q4o3_path: Path, split: SplitMemmapDataset, taus=(0.25, 0.35, 0.45, 0.55, 0.65, 0.75)):
    """Exact INT8 simulated evaluation matching runtime u8 activation quantization + zp subtraction."""
    with open(q4o3_path, "rb") as f:
        magic, ver, d_in, ne, n_tgt, lead_k, def_tau, _flags, _res = struct.unpack("<6IfI16s", f.read(48))
        assert magic == Q4O3_MAGIC and ver == Q4O3_VERSION
        src_l = np.frombuffer(f.read(n_tgt * 4), dtype=np.int32).copy()
        tgt_l = np.frombuffer(f.read(n_tgt * 4), dtype=np.int32).copy()
        W_dq = np.empty((n_tgt, ne, d_in), dtype=np.float32)
        b_all = np.empty((n_tgt, ne), dtype=np.float32)
        for hi in range(n_tgt):
            q = np.frombuffer(f.read(ne * d_in), dtype=np.int8).astype(np.float32).reshape(ne, d_in)
            sc = np.frombuffer(f.read(ne * 4), dtype=np.float32).reshape(ne, 1)
            b_all[hi] = np.frombuffer(f.read(ne * 4), dtype=np.float32)
            W_dq[hi] = q * sc

    # Compute INT8-quantized activations identical to runtime C++
    step_p = np.zeros((split.n_steps, n_tgt, ne), dtype=np.float32)
    bs = 512
    probs = np.empty((split.n_rows, n_tgt, ne), dtype=np.float32)
    for off in range(0, split.n_rows, bs):
        idx = np.arange(off, min(split.n_rows, off + bs))
        xf = np.asarray(split.taps_q8[idx][:, src_l], dtype=np.float32) * np.asarray(split.tap_scale[idx][:, src_l], dtype=np.float32)[..., None]
        xn = xf / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
        amax = np.maximum(1e-6, np.max(np.abs(xn), axis=-1, keepdims=True))
        asc = amax / 127.0
        xq = np.clip(np.rint(xn / asc), -127, 127) * asc  # exact runtime INT8 dequant
        logits = np.einsum("bld,lnd->bln", xq, W_dq) + b_all[None, :, :]
        probs[idx] = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    for si in range(split.n_steps):
        st, cnt = int(split.step_start[si]), int(split.step_cnt[si])
        step_p[si] = probs[st:st + cnt].max(axis=0)

    vs = split.valid_steps
    true_miss = np.zeros((len(vs), n_tgt, ne), dtype=np.bool_)
    res_v = np.asarray(split.res_before[vs][:, tgt_l], dtype=np.bool_)
    for i, si in enumerate(vs):
        st, cnt = int(split.step_start[si]), int(split.step_cnt[si])
        ids = split.topk_ids[st:st + cnt][:, tgt_l]
        for li in range(n_tgt):
            for e in np.unique(ids[:, li, :]):
                if not res_v[i, li, e]:
                    true_miss[i, li, e] = True

    tot_pos = int(true_miss.sum())
    pv = step_p[vs]
    out = []
    for tau in taus:
        pred = (~res_v) & (pv >= tau)
        tp = int((pred & true_miss).sum())
        fp = int((pred & (~true_miss)).sum())
        out.append({"tau": tau, "prec": tp / max(1, tp + fp), "rec": tp / max(1, tot_pos), "tp": tp, "fp": fp})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="Output Q4O3 INT8 binary path (required for training)")
    ap.add_argument("--lead-k", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--fp-weight", type=float, default=2.0)
    ap.add_argument("--res-weight", type=float, default=0.20)
    ap.add_argument("--default-tau", type=float, default=0.55)
    ap.add_argument("--save-ckpt", type=Path, default=None, help="Save PyTorch training checkpoint after each epoch")
    ap.add_argument("--resume-ckpt", type=Path, default=None, help="Resume training from PyTorch checkpoint")
    ap.add_argument("--eval-only", type=Path, default=None, help="Evaluate an exported Q4O3 binary without training")
    ap.add_argument("--eval-split", type=str, default="test", choices=("train", "val", "test"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.eval_only is not None:
        sp = SplitMemmapDataset(args.data_dir / args.eval_split, lead_k=args.lead_k)
        res = eval_q4o3_nonres_pr(args.eval_only, sp)
        for r in res:
            print(f"split={args.eval_split} tau={r['tau']:.2f} P={100*r['prec']:.1f}% R={100*r['rec']:.1f}% tp={r['tp']} fp={r['fp']}")
        return

    if args.out is None:
        ap.error("--out is required unless --eval-only is set")

    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = SplitMemmapDataset(args.data_dir / "train", lead_k=args.lead_k)
    va = SplitMemmapDataset(args.data_dir / "val", lead_k=args.lead_k)
    te_dir = args.data_dir / "test"
    te = SplitMemmapDataset(te_dir, lead_k=args.lead_k) if te_dir.exists() else None

    model = LinearQ4O3Oracle(len(tr.tgt_layers)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    rng = np.random.default_rng(args.seed)
    start_ep = 1
    if args.resume_ckpt is not None and args.resume_ckpt.exists():
        ck = torch.load(args.resume_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        rng.bit_generator.state = ck["rng_state"]
        start_ep = int(ck["epoch"]) + 1
        print(f"Resumed checkpoint '{args.resume_ckpt}' at epoch {start_ep}/{args.epochs}", flush=True)

    t0 = time.monotonic()
    for ep in range(start_ep, args.epochs + 1):
        model.train()
        perm = rng.permutation(tr.valid_rows)
        loss_sum = 0.0
        n_b = 0
        for off in range(0, len(perm), args.batch_size):
            idx = perm[off:off + args.batch_size]
            if len(idx) < 16:
                continue
            x, ids, res = tr.sample_batch(idx, dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                z = model(x, qat=(ep >= 2))
            y = torch.zeros_like(z)
            y.scatter_(-1, ids, 1.0)
            w = torch.where(res, args.res_weight, torch.where(y > 0.5, 1.0, args.fp_weight))
            loss = (w * F.binary_cross_entropy_with_logits(z, y, reduction="none")).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.detach().item())
            n_b += 1
        sched.step()
        if args.save_ckpt is not None:
            args.save_ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp_ck = args.save_ckpt.with_suffix(args.save_ckpt.suffix + ".tmp")
            torch.save({"epoch": ep, "model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "rng_state": rng.bit_generator.state}, tmp_ck)
            tmp_ck.replace(args.save_ckpt)
        if ep in (1, args.epochs // 2, args.epochs):
            print(f"epoch {ep:2d}/{args.epochs} loss={loss_sum/max(1,n_b):.5f} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    export_q4o3(args.out, model, tr.src_layers, tr.tgt_layers, args.lead_k, args.default_tau)
    print(f"Exported INT8 Q4O3 binary: {args.out} ({args.out.stat().st_size / 1048576:.2f} MiB)")

    print("Quantized INT8 VAL P/R:", [(r["tau"], f"P={100*r['prec']:.1f}%", f"R={100*r['rec']:.1f}%") for r in eval_q4o3_nonres_pr(args.out, va)])
    if te is not None:
        print("Quantized INT8 TEST P/R:", [(r["tau"], f"P={100*r['prec']:.1f}%", f"R={100*r['rec']:.1f}%") for r in eval_q4o3_nonres_pr(args.out, te)])


if __name__ == "__main__":
    main()
