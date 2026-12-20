"""Compare all logits on identical, teacher-forced histories (not greedy continuations)."""
import sys
from pathlib import Path
import numpy as np


def load(path):
    logits = np.fromfile(Path(path), dtype=np.float32).reshape(2, 8, 202048).astype(np.float64)
    if not np.isfinite(logits).all():
        raise ValueError("non-finite logits")
    return logits


def compare(name, a, b):
    diff = a - b
    def logp(x):
        y = x - x.max(axis=-1, keepdims=True)
        return y - np.log(np.exp(y).sum(axis=-1, keepdims=True))
    ref, got = logp(a), logp(b)
    kl = (np.exp(ref) * (ref - got)).sum(axis=-1)
    top = (a.argmax(axis=-1) == b.argmax(axis=-1)).sum()
    print(f"{name} top1={top}/8 max_abs={abs(diff).max():.6f} rms={np.sqrt(np.mean(diff**2)):.6f} "
          f"nmse={(diff**2).sum()/(a**2).sum():.6g} mean_kl={kl.mean():.6g} max_kl={kl.max():.6g}")


if __name__ == '__main__':
    baseline, packed = map(load, sys.argv[1:])
    compare('G01_serial_vs_packed_serial', baseline[0], packed[0])
    compare('G01_batched_vs_packed_batched', baseline[1], packed[1])
    compare('G01_serial_vs_G01_batched', baseline[0], baseline[1])
    compare('packed_serial_vs_packed_batched', packed[0], packed[1])
