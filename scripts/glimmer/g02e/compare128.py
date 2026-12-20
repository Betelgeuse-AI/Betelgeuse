"""Compare 128-token multi-domain teacher-forced logits (4 domains x 32 forced tokens)."""
import sys
from pathlib import Path
import numpy as np


def load(path, n_pos=128, vocab=202048):
    arr = np.fromfile(Path(path), dtype=np.float32)
    if arr.size != n_pos * vocab:
        raise ValueError(f"{path}: expected {n_pos * vocab} floats, got {arr.size}")
    arr = arr.reshape(n_pos, vocab).astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{path}: non-finite logits")
    return arr


def logp(x):
    y = x - x.max(axis=-1, keepdims=True)
    return y - np.log(np.exp(y).sum(axis=-1, keepdims=True))


def report(label, a, b):
    diff = a - b
    ra, rb = logp(a), logp(b)
    kl = (np.exp(ra) * (ra - rb)).sum(axis=-1)
    top1_a = a.argmax(axis=-1)
    top1_b = b.argmax(axis=-1)
    top1_eq = int((top1_a == top1_b).sum())
    top5_a = np.argpartition(a, -5, axis=-1)[:, -5:]
    in_top5 = int(sum(top1_b[i] in top5_a[i] for i in range(len(top1_b))))
    p1 = np.exp(ra[np.arange(len(ra)), top1_a])
    lp_diff = np.abs(ra[np.arange(len(ra)), top1_a] - rb[np.arange(len(rb)), top1_a])
    print(f"{label}: top1={top1_eq}/{len(top1_a)} b_in_top5a={in_top5}/{len(top1_a)} "
          f"max_abs={np.abs(diff).max():.6f} rms={np.sqrt(np.mean(diff**2)):.6f} "
          f"nmse={(diff**2).sum()/(a**2).sum():.6g} mean_kl={kl.mean():.6g} "
          f"p95_kl={np.percentile(kl,95):.6g} max_kl={kl.max():.6g} "
          f"max_top1_lp_diff={lp_diff.max():.6f} mean_p1={p1.mean():.4f}")


if __name__ == "__main__":
    a_path, b_path = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 128
    a, b = load(a_path, n), load(b_path, n)
    report("ALL", a, b)
    if n == 128:
        for i, dname in enumerate(["QA", "CODE", "PROSE", "MATH"]):
            report(f"  {dname}", a[i * 32:(i + 1) * 32], b[i * 32:(i + 1) * 32])
