#!/usr/bin/env python3
"""PyTorch SM86 Qwen4 Routing Oracle V1 trainer with multi-capacity nonresident & cost/deadline heads."""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gpu_lock import GpuLock, default_qwen4_oracle_dir
from .residency import TRUNK_EXPERT_MIB, deadline_budget_experts
from .trace_format import QWEN4_DM, QWEN4_NE, QWEN4_TOPK, QWEN4_TRUNK_LAYERS

Q4O2_MAGIC = 0x324F3451  # "Q4O2"
Q4O2_VERSION = 1


def rmsnorm_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


def quant_act_ste(x: torch.Tensor) -> torch.Tensor:
    s = x.detach().float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    xq = torch.clamp(torch.round(x.float() / s), -127.0, 127.0) * s
    return x + (xq.to(x.dtype) - x).detach()


def quant_w_ste(w: torch.Tensor) -> torch.Tensor:
    s = w.detach().float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    wq = torch.clamp(torch.round(w.float() / s), -127.0, 127.0) * s
    return w + (wq.to(w.dtype) - w).detach()


def quantize_rows_i8_np(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wf = np.ascontiguousarray(w, dtype=np.float32)
    amax = np.maximum(1e-8, np.max(np.abs(wf), axis=-1))
    sc = (amax / 127.0).astype(np.float32)
    q = np.clip(np.rint(wf * (127.0 / amax[..., None])), -127, 127).astype(np.int8)
    return q, sc


class Qwen4CausalOracleNet(nn.Module):
    """Lightweight CPU AVX-VNNI friendly causal expert + transfer-cost/deadline + MTP predictor.

    For target layer subset of size L_t evaluated at lead k layers ahead:
      input x_q8[B, L_t, 2048] + step_feat[B, L_t, 4]
      -> bottleneck projection [2048 -> t_dim] (with residual block if depth > 0)
      -> per-layer head [t_dim -> lh -> 256] + skip [t_dim -> 256]
      -> capacity-conditioned cost & deadline head [t_dim + n_caps -> 2]
    Freshly initialized; zero Inkling weights are ever loaded.
    """

    def __init__(
        self,
        d_in: int = QWEN4_DM,
        n_tgt: int = 36,
        n_caps: int = 4,
        t_dim: int = 64,
        lh: int = 48,
        depth: int = 1,
        lead_k: int = 1,
        drop_p: float = 0.15,
        qat: bool = True,
        seed: int = 42,
    ):
        super().__init__()
        self.cfg = {
            "d_in": d_in,
            "n_tgt": n_tgt,
            "n_caps": n_caps,
            "t_dim": t_dim,
            "lh": lh,
            "depth": depth,
            "lead_k": lead_k,
        }
        self.drop_p = drop_p
        self.qat = qat

        g = torch.Generator(device="cpu").manual_seed(seed)

        def rn(shape, std):
            return torch.randn(shape, generator=g, dtype=torch.float32) * std

        # Batched per-target-layer linear encoder (small enough for AVX-VNNI L3 cache)
        self.W_in = nn.Parameter(rn((n_tgt, t_dim, d_in), math.sqrt(2.0 / d_in)))
        self.b_in = nn.Parameter(torch.zeros((n_tgt, t_dim), dtype=torch.float32))
        self.W_step = nn.Parameter(rn((n_tgt, t_dim, 4), 0.05))

        self.Wr1 = nn.ParameterList(
            [nn.Parameter(rn((n_tgt, t_dim, t_dim), math.sqrt(2.0 / t_dim))) for _ in range(depth)]
        )
        self.br1 = nn.ParameterList([nn.Parameter(torch.zeros((n_tgt, t_dim))) for _ in range(depth)])
        self.Wr2 = nn.ParameterList(
            [nn.Parameter(rn((n_tgt, t_dim, t_dim), math.sqrt(0.25 / t_dim))) for _ in range(depth)]
        )
        self.br2 = nn.ParameterList([nn.Parameter(torch.zeros((n_tgt, t_dim))) for _ in range(depth)])

        self.Wh1 = nn.Parameter(rn((n_tgt, lh, t_dim), math.sqrt(2.0 / t_dim)))
        self.bh1 = nn.Parameter(torch.zeros((n_tgt, lh), dtype=torch.float32))
        self.Wh2 = nn.Parameter(rn((n_tgt, QWEN4_NE, lh), math.sqrt(0.5 / lh)))
        self.Wskip = nn.Parameter(rn((n_tgt, QWEN4_NE, t_dim), math.sqrt(0.25 / t_dim)))
        self.bh2 = nn.Parameter(torch.zeros((n_tgt, QWEN4_NE), dtype=torch.float32))

        # Auxiliary multi-capacity transfer cost (MiB) + deadline overflow logits
        self.W_cost = nn.Parameter(rn((n_tgt, n_caps, 2, t_dim), 0.05))
        self.b_cost = nn.Parameter(torch.zeros((n_tgt, n_caps, 2), dtype=torch.float32))

        # Separate MTP (blk.40) routing head conditioned on trunk penultimate hidden state
        self.mtp_w1 = nn.Parameter(rn((t_dim, d_in), math.sqrt(2.0 / d_in)))
        self.mtp_b1 = nn.Parameter(torch.zeros(t_dim, dtype=torch.float32))
        self.mtp_wh = nn.Parameter(rn((QWEN4_NE, t_dim), math.sqrt(0.5 / t_dim)))
        self.mtp_bh = nn.Parameter(torch.zeros(QWEN4_NE, dtype=torch.float32))

    def forward(
        self, x_tap: torch.Tensor, step_feat: torch.Tensor, qat_active: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for [B, L_t, D] -> z_route [B, L_t, 256], cost [B, C, L_t], deadline_logits [B, C, L_t]."""
        # Permute to [L_t, B, D] for batched matrix multiply per target layer
        x = rmsnorm_f32(x_tap).to(x_tap.dtype).permute(1, 0, 2).contiguous()  # [L_t, B, D]
        sf = step_feat.to(x.dtype).permute(1, 0, 2).contiguous()              # [L_t, B, 4]
        use_q = bool(self.qat and qat_active)

        if use_q:
            x = quant_act_ste(x)
        w_in = quant_w_ste(self.W_in) if use_q else self.W_in
        h = torch.bmm(x, w_in.to(x.dtype).transpose(1, 2)) + torch.bmm(sf, self.W_step.to(x.dtype).transpose(1, 2))
        h = h + self.b_in.to(x.dtype).unsqueeze(1)
        h = F.silu(h)
        if self.training and self.drop_p > 0.0:
            h = F.dropout(h, p=self.drop_p, training=True)

        for i in range(self.cfg["depth"]):
            rn = rmsnorm_f32(h).to(x.dtype)
            if use_q:
                rn = quant_act_ste(rn)
            wr1 = quant_w_ste(self.Wr1[i]) if use_q else self.Wr1[i]
            rm = F.silu(torch.bmm(rn, wr1.to(x.dtype).transpose(1, 2)) + self.br1[i].to(x.dtype).unsqueeze(1))
            if self.training and self.drop_p > 0.0:
                rm = F.dropout(rm, p=self.drop_p, training=True)
            if use_q:
                rm = quant_act_ste(rm)
            wr2 = quant_w_ste(self.Wr2[i]) if use_q else self.Wr2[i]
            h = h + torch.bmm(rm, wr2.to(x.dtype).transpose(1, 2)) + self.br2[i].to(x.dtype).unsqueeze(1)

        hn = rmsnorm_f32(h).to(x.dtype)
        if use_q:
            hn = quant_act_ste(hn)

        wh1 = quant_w_ste(self.Wh1) if use_q else self.Wh1
        wh2 = quant_w_ste(self.Wh2) if use_q else self.Wh2
        wsk = quant_w_ste(self.Wskip) if use_q else self.Wskip

        hid = F.silu(torch.bmm(hn, wh1.to(x.dtype).transpose(1, 2)) + self.bh1.to(x.dtype).unsqueeze(1))
        if use_q:
            hid = quant_act_ste(hid)

        z = torch.bmm(hid, wh2.to(x.dtype).transpose(1, 2)) + torch.bmm(hn, wsk.to(x.dtype).transpose(1, 2))
        z = z.permute(1, 0, 2).float() + self.bh2.unsqueeze(0)  # [B, L_t, 256]

        # [L_t, B, T] x [L_t, C*2, T] -> [B, C, L_t, 2]
        n_tgt = self.cfg["n_tgt"]
        n_caps = self.cfg["n_caps"]
        wc = self.W_cost.view(n_tgt, n_caps * 2, self.cfg["t_dim"]).to(hn.dtype)
        c_raw = torch.bmm(hn, wc.transpose(1, 2)).float().view(n_tgt, -1, n_caps, 2)
        c_raw = c_raw.permute(1, 2, 0, 3) + self.b_cost.permute(1, 0, 2).unsqueeze(0)  # [B, C, L_t, 2]
        pred_cost_mib = F.softplus(c_raw[..., 0])
        deadline_logits = c_raw[..., 1]
        return z, pred_cost_mib, deadline_logits

    def forward_mtp(self, x_last: torch.Tensor, qat_active: bool = True) -> torch.Tensor:
        """Separate MTP blk.40 router logits from normalized [B, 2048] activation."""
        xf = rmsnorm_f32(x_last).to(x_last.dtype)
        use_q = bool(self.qat and qat_active)
        if use_q:
            xf = quant_act_ste(xf)
        w1 = quant_w_ste(self.mtp_w1) if use_q else self.mtp_w1
        wh = quant_w_ste(self.mtp_wh) if use_q else self.mtp_wh
        h = F.silu(F.linear(xf, w1.to(xf.dtype), self.mtp_b1.to(xf.dtype)))
        if use_q:
            h = quant_act_ste(h)
        return F.linear(h.float(), wh.float(), self.mtp_bh.float())


def export_q4o2_int8(path: Path, model: Qwen4CausalOracleNet, target_layers: np.ndarray, capacities: tuple[int, ...]) -> None:
    """Export row-wise symmetric INT8 weights ready for C++ AVX-VNNI inference."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    sd = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}
    c = model.cfg

    def write_q8(fp, arr: np.ndarray) -> None:
        flat = arr.reshape(-1, arr.shape[-1])
        q, sc = quantize_rows_i8_np(flat)
        fp.write(q.tobytes())
        fp.write(sc.tobytes())

    def write_f32(fp, arr: np.ndarray) -> None:
        fp.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    with open(tmp, "wb") as f:
        hdr = struct.pack(
            "<9I",
            Q4O2_MAGIC,
            Q4O2_VERSION,
            c["d_in"],
            c["n_tgt"],
            c["n_caps"],
            c["t_dim"],
            c["lh"],
            c["depth"],
            c["lead_k"],
        )
        f.write(hdr)
        f.write(np.ascontiguousarray(target_layers, dtype=np.int32).tobytes())
        f.write(np.ascontiguousarray(capacities, dtype=np.int32).tobytes())
        write_q8(f, sd["W_in"])
        write_f32(f, sd["b_in"])
        write_f32(f, sd["W_step"])
        for i in range(c["depth"]):
            write_q8(f, sd[f"Wr1.{i}"])
            write_f32(f, sd[f"br1.{i}"])
            write_q8(f, sd[f"Wr2.{i}"])
            write_f32(f, sd[f"br2.{i}"])
        write_q8(f, sd["Wh1"])
        write_f32(f, sd["bh1"])
        write_q8(f, sd["Wh2"])
        write_q8(f, sd["Wskip"])
        write_f32(f, sd["bh2"])
        write_f32(f, sd["W_cost"])
        write_f32(f, sd["b_cost"])
        write_q8(f, sd["mtp_w1"])
        write_f32(f, sd["mtp_b1"])
        write_q8(f, sd["mtp_wh"])
        write_f32(f, sd["mtp_bh"])
        f.flush()
    tmp.replace(path)


class Qwen4SplitDataset:
    """Memory-mapped split loader extracting causal (il - k -> il) pairs without full-RAM bloat."""

    def __init__(self, cache_dir: Path, lead_k: int, include_prefill: bool = False):
        meta = json.loads((cache_dir / "cache_meta.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.lead_k = lead_k
        self.capacities = tuple(int(c) for c in meta["capacities_mib"])
        self.tap_layers = meta["tap_layers"]
        self.tap_slot = {il: idx for idx, il in enumerate(self.tap_layers)}

        step_kind = np.load(cache_dir / "step_kind.npy", mmap_mode="r")
        active_mask = np.load(cache_dir / "active_mask.npy", mmap_mode="r")

        # Trunk samples: decode(0) and verify(1), optionally prefill(2)
        trunk_ok = ((active_mask & ((1 << QWEN4_TRUNK_LAYERS) - 1)) == ((1 << QWEN4_TRUNK_LAYERS) - 1))
        if not include_prefill:
            trunk_ok = trunk_ok & ((step_kind == 0) | (step_kind == 1))
        self.trunk_idx = np.where(trunk_ok)[0]
        self.mtp_idx = np.where((step_kind == 3) & ((active_mask >> QWEN4_TRUNK_LAYERS) & 1 == 1))[0]

        # Valid target layers where il >= lead_k and (il - lead_k) tap exists
        self.target_layers = np.array(
            [il for il in range(lead_k, QWEN4_TRUNK_LAYERS) if (il - lead_k) in self.tap_slot],
            dtype=np.int32,
        )
        self.src_tap_slots = np.array([self.tap_slot[int(il - lead_k)] for il in self.target_layers], dtype=np.int64)

        self.taps_q8 = np.load(cache_dir / "taps_q8.npy", mmap_mode="r")
        self.tap_scale = np.load(cache_dir / "tap_scale.npy", mmap_mode="r")
        self.topk_ids = np.load(cache_dir / "topk_ids.npy", mmap_mode="r")
        self.topk_wts_f16 = np.load(cache_dir / "topk_wts_f16.npy", mmap_mode="r")
        self.resident = np.load(cache_dir / "resident_before.npy", mmap_mode="r")
        self.misses = np.load(cache_dir / "misses.npy", mmap_mode="r")
        self.step_kind = step_kind
        self.pos = np.load(cache_dir / "pos.npy", mmap_mode="r")
        self.batch_n = np.load(cache_dir / "batch_n.npy", mmap_mode="r")

    def sample_batch(self, indices: np.ndarray, dev: torch.device) -> tuple:
        x_q8 = np.asarray(self.taps_q8[indices][:, self.src_tap_slots], dtype=np.float32)
        sc = np.asarray(self.tap_scale[indices][:, self.src_tap_slots], dtype=np.float32)[..., None]
        x = torch.from_numpy(x_q8 * sc).to(dev, non_blocking=True)

        sk = np.asarray(self.step_kind[indices], dtype=np.float32)
        bn = np.asarray(self.batch_n[indices], dtype=np.float32)
        ps = np.asarray(self.pos[indices], dtype=np.float32)
        sf_base = np.stack([
            (sk == 1).astype(np.float32),
            np.clip(bn / 8.0, 0.0, 1.0),
            np.log1p(np.maximum(0.0, ps)) / 14.0,
            np.full_like(sk, self.lead_k / 4.0),
        ], axis=-1)
        sf = torch.from_numpy(sf_base).unsqueeze(1).expand(-1, len(self.target_layers), -1).contiguous().to(dev)

        ids = np.asarray(self.topk_ids[indices][:, self.target_layers], dtype=np.int64)
        wts = np.asarray(self.topk_wts_f16[indices][:, self.target_layers].view(np.float16), dtype=np.float32)
        res = np.asarray(self.resident[:, indices][:, :, self.target_layers], dtype=np.float32)  # [C, B, L_t, NE]
        mis = np.asarray(self.misses[:, indices][:, :, self.target_layers], dtype=np.float32)    # [C, B, L_t]
        return (
            x,
            sf,
            torch.from_numpy(ids).to(dev),
            torch.from_numpy(wts).to(dev),
            torch.from_numpy(res.transpose(1, 0, 2, 3)).to(dev),  # [B, C, L_t, NE]
            torch.from_numpy(mis.transpose(1, 0, 2)).to(dev),     # [B, C, L_t]
        )

    def sample_mtp_batch(self, indices: np.ndarray, dev: torch.device) -> tuple | None:
        if len(indices) == 0 or QWEN4_TRUNK_LAYERS not in self.tap_slot:
            return None
        slot = self.tap_slot[QWEN4_TRUNK_LAYERS]
        x = np.asarray(self.taps_q8[indices, slot], dtype=np.float32) * np.asarray(self.tap_scale[indices, slot], dtype=np.float32)[:, None]
        ids = np.asarray(self.topk_ids[indices, QWEN4_TRUNK_LAYERS], dtype=np.int64)
        wts = np.asarray(self.topk_wts_f16[indices, QWEN4_TRUNK_LAYERS].view(np.float16), dtype=np.float32)
        return torch.from_numpy(x).to(dev), torch.from_numpy(ids).to(dev), torch.from_numpy(wts).to(dev)


def multi_capacity_loss(
    z_route: torch.Tensor,
    pred_cost: torch.Tensor,
    dl_logits: torch.Tensor,
    target_ids: torch.Tensor,
    target_wts: torch.Tensor,
    res_masks: torch.Tensor,
    misses: torch.Tensor,
    step_is_verify: torch.Tensor,
    lead_k: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Jointly optimize expert assignment, multi-capacity nonresident ranking, cost, and deadline."""
    B, L_t, NE = z_route.shape
    C = res_masks.shape[1]
    zf = z_route.float()

    y_top8 = torch.zeros((B, L_t, NE), device=zf.device, dtype=torch.float32)
    y_soft = torch.zeros((B, L_t, NE), device=zf.device, dtype=torch.float32)
    y_top8.scatter_(-1, target_ids, 1.0)
    y_soft.scatter_(-1, target_ids, target_wts.clamp(min=0.0))

    # Mean nonresident mask across simulated cache capacities C
    mean_res = res_masks.mean(dim=1)  # [B, L_t, NE]
    nonres_w = torch.where(mean_res > 0.5, 0.35, 3.20)
    verify_w = torch.where(step_is_verify.view(B, 1, 1) > 0.5, 1.35, 1.0)

    l_dist = F.binary_cross_entropy_with_logits(zf, y_soft, reduction="mean")
    l_bce = (nonres_w * verify_w * F.binary_cross_entropy_with_logits(zf, y_top8, reduction="none")).mean()

    # Nonresident pairwise margin loss: push cold top-8 positives above cold negatives
    pick_cap = int(torch.randint(0, C, (1,)).item())
    res_c = res_masks[:, pick_cap] > 0.5
    z_pos = torch.gather(zf, -1, target_ids)  # [B, L_t, 8]
    pos_nr = ~torch.gather(res_c, -1, target_ids)
    neg_nr = (~res_c) & (y_top8 < 0.5)
    valid = pos_nr.unsqueeze(-1) & neg_nr.unsqueeze(-2)
    diff = zf.unsqueeze(-2) - z_pos.unsqueeze(-1) + 0.35
    l_rank = (F.softplus(diff) * valid.float()).sum() / valid.float().sum().clamp(min=1.0)

    # Transfer cost (MiB/layer) + clean PCIe deadline overflow prediction across all capacities C
    cost_tgt_mib = misses * TRUNK_EXPERT_MIB
    l_cost = F.smooth_l1_loss(pred_cost, cost_tgt_mib)
    dl_tgt = (misses > deadline_budget_experts(lead_k)).float()
    l_dl = F.binary_cross_entropy_with_logits(dl_logits, dl_tgt)

    loss = l_dist + 0.7 * l_bce + 0.6 * l_rank + 0.25 * l_cost + 0.25 * l_dl
    return loss, {
        "loss": float(loss.detach().item()),
        "l_bce": float(l_bce.detach().item()),
        "l_rank": float(l_rank.detach().item()),
        "l_cost": float(l_cost.detach().item()),
        "l_dl": float(l_dl.detach().item()),
    }


def train_lead_model(
    lead_k: int,
    data_dir: Path,
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 2e-3,
    t_dim: int = 64,
    lh: int = 48,
    depth: int = 1,
    qat: bool = True,
    seed: int = 42,
    include_prefill: bool = False,
) -> dict:
    tr = Qwen4SplitDataset(data_dir / "cache_train", lead_k=lead_k, include_prefill=include_prefill)
    va_dir = data_dir / "cache_eval"
    va = Qwen4SplitDataset(va_dir, lead_k=lead_k, include_prefill=include_prefill) if (va_dir / "cache_meta.json").exists() else None

    if len(tr.trunk_idx) < 16 or len(tr.target_layers) == 0:
        raise RuntimeError(f"Insufficient trunk samples ({len(tr.trunk_idx)}) or target layers ({len(tr.target_layers)}) for lead_k={lead_k}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (dev.type == "cuda")
    rng = np.random.default_rng(seed)

    model = Qwen4CausalOracleNet(
        d_in=QWEN4_DM,
        n_tgt=len(tr.target_layers),
        n_caps=len(tr.capacities),
        t_dim=t_dim,
        lh=lh,
        depth=depth,
        lead_k=lead_k,
        qat=qat,
        seed=seed,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    ckpt_dir = data_dir / "checkpoints" / f"lead_k{lead_k}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pt_path = ckpt_dir / "model.pt"
    q4o2_path = ckpt_dir / "oracle_q4o2.bin"

    t0 = time.monotonic()
    eff_bs = min(batch_size, max(16, len(tr.trunk_idx) // 4))
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(tr.trunk_idx)
        ep_logs = []
        for off in range(0, len(perm), eff_bs):
            b_idx = perm[off:off + eff_bs]
            if len(b_idx) < 4:
                continue
            x, sf, ids, wts, res, mis = tr.sample_batch(b_idx, dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                z, pc, dl = model(x, sf, qat_active=(ep >= 2))
            loss, stats = multi_capacity_loss(z, pc, dl, ids, wts, res, mis, sf[:, 0, 0], lead_k)

            # Separate MTP blk.40 supervision if present
            if len(tr.mtp_idx) >= 4:
                mi = rng.choice(tr.mtp_idx, size=min(len(tr.mtp_idx), len(b_idx)), replace=False)
                mb = tr.sample_mtp_batch(mi, dev)
                if mb is not None:
                    mx, mids, mwts = mb
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        mz = model.forward_mtp(mx, qat_active=(ep >= 2))
                    my = torch.zeros_like(mz)
                    my.scatter_(-1, mids, 1.0)
                    loss = loss + 0.5 * F.binary_cross_entropy_with_logits(mz, my)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_logs.append(stats["loss"])

        val_loss = None
        if va is not None and len(va.trunk_idx) >= 4:
            model.eval()
            with torch.no_grad():
                v_idx = va.trunk_idx[:min(len(va.trunk_idx), 512)]
                vx, vsf, vids, vwts, vres, vmis = va.sample_batch(v_idx, dev)
                vz, vpc, vdl = model(vx, vsf, qat_active=True)
                _, vs = multi_capacity_loss(vz, vpc, vdl, vids, vwts, vres, vmis, vsf[:, 0, 0], lead_k)
                val_loss = vs["loss"]
        history.append({"epoch": ep, "train_loss": float(np.mean(ep_logs)) if ep_logs else 0.0, "val_loss": val_loss})

    torch.save({
        "cfg": model.cfg,
        "target_layers": tr.target_layers.tolist(),
        "capacities": list(tr.capacities),
        "state_dict": model.state_dict(),
        "history": history,
    }, pt_path)
    export_q4o2_int8(q4o2_path, model, tr.target_layers, tr.capacities)
    return {
        "lead_k": lead_k,
        "train_samples": int(len(tr.trunk_idx)),
        "mtp_samples": int(len(tr.mtp_idx)),
        "n_target_layers": int(len(tr.target_layers)),
        "capacities": list(tr.capacities),
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "pt_path": str(pt_path),
        "q4o2_path": str(q4o2_path),
        "q4o2_bytes": int(q4o2_path.stat().st_size),
        "train_sec": round(time.monotonic() - t0, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Qwen4 causal routing oracle across lead distances.")
    ap.add_argument("--data-dir", type=Path, default=default_qwen4_oracle_dir())
    ap.add_argument("--leads", default="1,2,4")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--t-dim", type=int, default=64)
    ap.add_argument("--lh", type=int, default=48)
    ap.add_argument("--depth", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    leads = [int(x.strip()) for x in args.leads.split(",") if x.strip()]
    results = []
    with GpuLock("train_qwen4_oracle", lock_path=args.data_dir / ".gpu_resource.lock"):
        for k in leads:
            results.append(train_lead_model(
                lead_k=k, data_dir=args.data_dir, epochs=args.epochs,
                batch_size=args.batch_size, lr=args.lr, t_dim=args.t_dim,
                lh=args.lh, depth=args.depth, seed=args.seed + k,
            ))
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
