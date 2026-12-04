#!/usr/bin/env python3
"""Vectorized one-pass preprocessor building mmap .npy caches from .q4t1(.zst) shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .gpu_lock import default_qwen4_oracle_dir
from .residency import DEFAULT_CAPACITIES_MIB, simulate_multi_capacity
from .trace_format import (
    QWEN4_DM,
    QWEN4_NE,
    QWEN4_TOPK,
    QWEN4_TOTAL_SLOTS,
    QWEN4_TRUNK_LAYERS,
    discover_q4t1_paths,
    open_q4t1_memmap,
    tap_indices_from_mask,
)


def _fingerprint(paths: list[Path], capacities: tuple[int, ...]) -> str:
    h = hashlib.sha256()
    h.update(f"caps={capacities}\n".encode())
    for p in paths:
        st = p.stat()
        h.update(f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()[:20]


def prepare_split_cache(
    split: str,
    data_dir: Path,
    capacities: tuple[int, ...] = DEFAULT_CAPACITIES_MIB,
    force: bool = False,
) -> dict:
    shards = discover_q4t1_paths(data_dir / f"shards_{split}")
    if not shards:
        raise FileNotFoundError(f"No Q4T1 shards found in {data_dir / f'shards_{split}'}")

    out_dir = data_dir / f"cache_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "cache_meta.json"
    fp = _fingerprint(shards, capacities)
    if not force and meta_path.exists():
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if old.get("fingerprint") == fp:
                return old
        except Exception:
            pass

    t0 = time.monotonic()
    recs = []
    tap_mask = None
    n_taps = None
    for p in shards:
        with open_q4t1_memmap(p) as (info, mm):
            if tap_mask is None:
                tap_mask = info.tap_mask
                n_taps = info.n_taps
            elif info.tap_mask != tap_mask or info.n_taps != n_taps:
                raise ValueError(f"Inconsistent tap layout in {p}")
            recs.append(np.array(mm))

    arr = np.concatenate(recs, axis=0)
    n = len(arr)
    assert tap_mask is not None and n_taps is not None

    # Save compact memory-mappable numpy arrays
    np.save(out_dir / "taps_q8.npy", arr["taps_q8"])                 # [N, n_taps, 2048] int8
    np.save(out_dir / "tap_scale.npy", arr["tap_scale"])             # [N, n_taps] float32
    np.save(out_dir / "topk_ids.npy", arr["topk_ids"])               # [N, 41, 8] uint8
    np.save(out_dir / "topk_wts_f16.npy", arr["topk_wts_f16"])       # [N, 41, 8] uint16
    np.save(out_dir / "router_margin_f16.npy", arr["router_margin_f16"])
    np.save(out_dir / "step_kind.npy", arr["step_kind"])             # [N] uint8 (0=decode,1=verify,2=prefill,3=mtp)
    np.save(out_dir / "active_mask.npy", arr["active_mask"])         # [N] uint64
    np.save(out_dir / "pos.npy", arr["pos"])                         # [N] int32
    np.save(out_dir / "req_id.npy", arr["req_id"])                   # [N] int32
    np.save(out_dir / "batch_n.npy", arr["batch_n"])                 # [N] uint16

    # Simulate multi-capacity LRU residency on trunk steps (where layer 0..39 ran)
    trunk_valid = (arr["active_mask"] & 0xFFFFFFFFFF) != 0
    trunk_ids = arr["topk_ids"][trunk_valid]
    trunk_masks = arr["active_mask"][trunk_valid]
    res_all = simulate_multi_capacity(trunk_ids, active_mask=trunk_masks, capacities=capacities)

    # Expand back to full N-indexed arrays (zero for pure MTP rows)
    res_full = np.zeros((len(capacities), n, QWEN4_TRUNK_LAYERS, QWEN4_NE), dtype=np.bool_)
    misses_full = np.zeros((len(capacities), n, QWEN4_TRUNK_LAYERS), dtype=np.int16)
    if np.any(trunk_valid):
        res_full[:, trunk_valid] = res_all["resident_before"]
        misses_full[:, trunk_valid] = res_all["misses"]

    np.save(out_dir / "resident_before.npy", res_full)               # [C, N, 40, 256] bool
    np.save(out_dir / "misses.npy", misses_full)                     # [C, N, 40] int16

    tap_layers = tap_indices_from_mask(tap_mask, QWEN4_TOTAL_SLOTS)
    meta = {
        "split": split,
        "fingerprint": fp,
        "n_records": int(n),
        "n_decode": int(np.sum(arr["step_kind"] == 0)),
        "n_verify": int(np.sum(arr["step_kind"] == 1)),
        "n_prefill": int(np.sum(arr["step_kind"] == 2)),
        "n_mtp": int(np.sum(arr["step_kind"] == 3)),
        "tap_mask": int(tap_mask),
        "tap_layers": tap_layers,
        "capacities_mib": list(capacities),
        "lru_hit_rates_pct": res_all["hit_rates_pct"],
        "prep_sec": round(time.monotonic() - t0, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare compact mmap .npy caches from Q4T1 traces.")
    ap.add_argument("--splits", default="train,eval,sealed")
    ap.add_argument("--data-dir", type=Path, default=default_qwen4_oracle_dir())
    ap.add_argument("--capacities", default="2048,4096,6144,8192")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    caps = tuple(int(x.strip()) for x in args.capacities.split(",") if x.strip())
    out = {}
    for sp in [s.strip() for s in args.splits.split(",") if s.strip()]:
        if discover_q4t1_paths(args.data_dir / f"shards_{sp}"):
            out[sp] = prepare_split_cache(sp, args.data_dir, capacities=caps, force=args.force)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
