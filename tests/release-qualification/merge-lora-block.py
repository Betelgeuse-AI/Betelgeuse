#!/usr/bin/env python3
"""Lightweight block-level LoRA merge for GSQ-RCO GGUF (in-place scale-only patching).

Copies the base file, then patches only the fp16 scale field(s) of quant blocks
whose reconstruction improves vs the LoRA-adjusted target. Codes frozen.
BF16 tensors (token_embd, ple_value) merged directly elementwise (same size).
All other bytes preserved. Bounded chunk memory; mmap I/O; no GPU.

Usage: merge-lora-block.py <in.gguf> <out.gguf>
"""
import mmap, resource, shutil, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf
from gguf.gguf_reader import GGUFReader

LORA_PATH = Path.home() / "Models/LoRA/Qwen4-35B-A3B-Uncensored-LoRA.gguf"
SRC = Path(sys.argv[1]); DST = Path(sys.argv[2])
t0 = time.time()
rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

# LoRA tensors (fp32, ggml-order shapes reversed to numpy order)
lr = GGUFReader(str(LORA_PATH))
lora = {}
with open(LORA_PATH, "rb") as f:
    for t in lr.tensors:
        f.seek(int(t.data_offset))
        arr = np.frombuffer(f.read(int(t.n_bytes)), dtype=np.float32).copy()
        lora[t.name] = arr.reshape(tuple(int(d) for d in reversed(t.shape)))
alpha_f = lr.fields.get("adapter.lora_alpha")
alpha = float(alpha_f.contents()) if alpha_f is not None else 1.0

# type_id -> (block_size values, scale byte offsets) ; all scales are fp16, homogeneous
SCALE_LAYOUT = {
    8:  (32,  [0]),        # Q8_0
    12: (256, [0, 2]),     # Q4_K d+dmin
    13: (256, [0, 2]),     # Q5_K d+dmin
    14: (256, [208]),      # Q6_K d at end
    16: (256, [0]),        # IQ2_XXS
    17: (256, [0]),        # IQ2_XS
    18: (256, [0]),        # IQ3_XXS
    21: (256, [0]),        # IQ3_S
    22: (256, [0]),        # IQ2_S
    23: (256, [0]),        # IQ4_XS
}

r = GGUFReader(str(SRC))
by = {t.name: t for t in r.tensors}
targets = sorted({n.rsplit(".lora_", 1)[0] for n in lora if n.endswith(".lora_a")})
print(f"targets: {len(targets)} alpha={alpha}")

shutil.copyfile(SRC, DST)
metrics = {"blocks_total": 0, "blocks_modified": 0, "codes_modified": 0,
           "err_orig": 0.0, "err_best": 0.0, "tensors_merged": 0, "bf16_tensors": 0}
patched_bytes = 0

with open(DST, "r+b") as fh:
    mm = mmap.mmap(fh.fileno(), 0)
    try:
        for name in targets:
            t = by.get(name)
            if t is None:
                print(f"missing in base: {name}"); continue
            tid = int(t.tensor_type)
            ggml_shape = [int(d) for d in t.shape]          # ne order
            np_shape = tuple(reversed(ggml_shape))          # numpy (row, in) order
            in_dim = ggml_shape[0]
            rows = int(np.prod(np_shape)) // in_dim
            a_np = lora[name + ".lora_a"]
            b_np = lora[name + ".lora_b"]
            base_off = int(t.data_offset)

            def delta_rows(r0, r1):
                if len(np_shape) == 3:
                    out_dim = np_shape[1]
                    e_idx = np.arange(r0, r1) // out_dim
                    o_idx = np.arange(r0, r1) % out_dim
                    return (b_np[e_idx, o_idx, 0][:, None] * a_np[e_idx, 0, :]) * alpha
                a_f = a_np.reshape(-1); b_f = b_np.reshape(-1)
                if a_f.size == in_dim and b_f.size == rows:
                    return (b_f[r0:r1][:, None] * a_f[None, :]) * alpha
                return (a_f[r0:r1][:, None] * b_f[None, :]) * alpha

            if tid == 30:  # BF16: direct elementwise merge, same size
                chunk_rows = max(1, (1 << 22) // in_dim)
                for r0 in range(0, rows, chunk_rows):
                    r1 = min(rows, r0 + chunk_rows)
                    n = (r1 - r0) * in_dim
                    off = base_off + r0 * in_dim * 2
                    raw = np.frombuffer(mm[off:off + n * 2], dtype=np.uint8).copy()
                    w = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(-1, in_dim)
                    w = w + delta_rows(r0, r1)
                    out = (w.view(np.uint32) >> 16).astype(np.uint16).tobytes()
                    mm[off:off + n * 2] = out
                metrics["bf16_tensors"] += 1
                metrics["tensors_merged"] += 1
                print(f"bf16 merged {name}", flush=True)
                continue

            if tid not in SCALE_LAYOUT:
                print(f"skip unsupported type {tid} for {name}"); continue
            bs, scale_offs = SCALE_LAYOUT[tid]
            tsize = int(t.n_bytes) // (int(np.prod(np_shape)) // bs)
            chunk_rows = max(bs, (1 << 22) // in_dim)
            chunk_rows -= chunk_rows % bs if in_dim % bs == 0 else 0
            for r0 in range(0, rows, chunk_rows):
                r1 = min(rows, r0 + chunk_rows)
                nvals = (r1 - r0) * in_dim
                rowwise_blocks = in_dim // bs
                nblocks = (r1 - r0) * rowwise_blocks
                byte_off = base_off + (r0 * in_dim // bs) * tsize
                raw = np.frombuffer(mm[byte_off:byte_off + nblocks * tsize], dtype=np.uint8).copy()
                deq = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType(tid)).reshape(nblocks, bs).astype(np.float32)
                tgt = deq + delta_rows(r0, r1).reshape(nblocks, bs)
                delta = tgt - deq
                denom = np.einsum("ij,ij->i", deq, deq)
                numer = np.einsum("ij,ij->i", deq, tgt)
                s = np.where(denom > 0, numer / np.maximum(denom, 1e-30), 1.0)
                s = np.clip(s, 0.2, 5.0).astype(np.float32)
                err_orig = np.einsum("ij,ij->i", delta, delta)
                resid = s[:, None] * deq - tgt
                err_cand = np.einsum("ij,ij->i", resid, resid)
                keep = err_cand < 0.98 * err_orig
                metrics["blocks_total"] += int(nblocks)
                metrics["err_orig"] += float(err_orig.sum())
                metrics["err_best"] += float(np.where(keep, err_cand, err_orig).sum())
                for bi in np.nonzero(keep)[0]:
                    blk_off = byte_off + int(bi) * tsize
                    changed = False
                    for so in scale_offs:
                        cur = np.frombuffer(mm[blk_off + so: blk_off + so + 2], dtype=np.float16)[0].astype(np.float32)
                        newb = np.float16(float(cur) * float(s[bi]))
                        if newb.tobytes() != mm[blk_off + so: blk_off + so + 2]:
                            mm[blk_off + so: blk_off + so + 2] = newb.tobytes()
                            patched_bytes += 2
                            changed = True
                    if changed:
                        metrics["blocks_modified"] += 1
            metrics["tensors_merged"] += 1
            print(f"scaled {name} type={tid}", flush=True)
    finally:
        mm.flush()

dur = time.time() - t0
rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
total_bytes = DST.stat().st_size
print(f"DONE duration={dur:.1f}s peak_rss_delta={max(0, rss1-rss0)/1024:.0f}MiB "
      f"blocks={metrics['blocks_total']} modified={metrics['blocks_modified']} "
      f"({100.0*metrics['blocks_modified']/max(1,metrics['blocks_total']):.2f}%) "
      f"codes_modified=0 patched_bytes={patched_bytes} ({100.0*patched_bytes/total_bytes:.4f}% of file) "
      f"err_orig={metrics['err_orig']:.4g} err_best={metrics['err_best']:.4g} "
      f"residual_ratio={metrics['err_best']/max(metrics['err_orig'],1e-30):.3f} "
      f"tensors={metrics['tensors_merged']} bf16={metrics['bf16_tensors']} size={total_bytes} == orig {SRC.stat().st_size}")
