#!/usr/bin/env python3
"""Binary Q4T1 v1 format inspector, validator, and optional zstd compressor for Qwen4 traces."""

from __future__ import annotations

import hashlib
import shutil
import struct
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

Q4T1_MAGIC = 0x31543451  # "Q4T1"
Q4T1_VERSION = 1
Q4T1_HDR_FMT = "<4I3H2B2HI2Q16s"
Q4T1_HDR_SIZE = 64
assert struct.calcsize(Q4T1_HDR_FMT) == Q4T1_HDR_SIZE

QWEN4_TRUNK_LAYERS = 40
QWEN4_TOTAL_SLOTS = 41  # 40 trunk + 1 MTP (blk.40)
QWEN4_NE = 256
QWEN4_TOPK = 8
QWEN4_DM = 2048

STEP_KIND_NAMES = {0: "decode", 1: "verify", 2: "prefill", 3: "mtp"}


def make_q4t1_dtype(n_taps: int, d_model: int = QWEN4_DM) -> np.dtype:
    dt = np.dtype(
        [
            ("tok_in", "<i4"),
            ("pos", "<i4"),
            ("req_id", "<i4"),
            ("step_seq", "<u4"),
            ("batch_idx", "<u2"),
            ("batch_n", "<u2"),
            ("step_kind", "<u1"),
            ("pad0", "<u1", (3,)),
            ("active_mask", "<u8"),
            ("topk_ids", "<u1", (QWEN4_TOTAL_SLOTS, QWEN4_TOPK)),
            ("topk_wts_f16", "<u2", (QWEN4_TOTAL_SLOTS, QWEN4_TOPK)),
            ("router_margin_f16", "<u2", (QWEN4_TOTAL_SLOTS,)),
            ("pad1", "<u2"),
            ("tap_scale", "<f4", (n_taps,)),
            ("taps_q8", "<i1", (n_taps, d_model)),
        ],
        align=False,
    )
    assert dt.itemsize == 1100 + n_taps * (4 + d_model)
    return dt


@dataclass
class TraceFileInfo:
    path: str
    compressed: bool
    n_layers: int
    has_mtp: int
    n_expert: int
    topk: int
    tap_stride: int
    d_model: int
    n_taps: int
    tap_mask: int
    record_bytes: int
    n_records: int
    file_bytes: int
    valid: bool
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def sha256_file(path: Path, chunk_bytes: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_bytes)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def tap_indices_from_mask(tap_mask: int, total_slots: int = QWEN4_TOTAL_SLOTS) -> list[int]:
    return [il for il in range(total_slots) if (tap_mask >> il) & 1]


def compress_q4t1_zst(src_q4t1: Path, dst_zst: Path | None = None, level: int = 3, remove_src: bool = True) -> Path:
    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise RuntimeError("zstd binary not found in PATH")
    dst = dst_zst or src_q4t1.with_suffix(src_q4t1.suffix + ".zst")
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    subprocess.run([zstd_bin, f"-{level}", "-q", "-f", "-o", str(tmp), str(src_q4t1)], check=True)
    tmp.replace(dst)
    if remove_src:
        src_q4t1.unlink()
    return dst


@contextmanager
def open_q4t1_memmap(path: Path) -> Iterator[tuple[TraceFileInfo, np.memmap]]:
    """Open a .q4t1 or .q4t1.zst file via mmap (streaming decompress to tmpdir if .zst)."""
    zstd_bin = shutil.which("zstd")
    if path.suffix == ".zst":
        if not zstd_bin:
            raise RuntimeError(f"Cannot read {path}: zstd not installed")
        with tempfile.TemporaryDirectory(prefix="q4t1_") as td:
            raw_path = Path(td) / path.stem
            subprocess.run([zstd_bin, "-d", "-q", "-f", "-o", str(raw_path), str(path)], check=True)
            info = inspect_q4t1(raw_path, display_path=str(path), compressed=True)
            if not info.valid:
                raise ValueError(f"Invalid trace {path}: {info.error}")
            dt = make_q4t1_dtype(info.n_taps, info.d_model)
            mm = np.memmap(raw_path, dtype=dt, mode="r", offset=Q4T1_HDR_SIZE, shape=(info.n_records,))
            try:
                yield info, mm
            finally:
                del mm
    else:
        info = inspect_q4t1(path, display_path=str(path), compressed=False)
        if not info.valid:
            raise ValueError(f"Invalid trace {path}: {info.error}")
        dt = make_q4t1_dtype(info.n_taps, info.d_model)
        mm = np.memmap(path, dtype=dt, mode="r", offset=Q4T1_HDR_SIZE, shape=(info.n_records,))
        try:
            yield info, mm
        finally:
            del mm


def inspect_q4t1(path: Path, display_path: str | None = None, compressed: bool = False) -> TraceFileInfo:
    if path.suffix == ".zst" and not compressed:
        with open_q4t1_memmap(path) as (info, _):
            return info
    st_size = path.stat().st_size
    if st_size < Q4T1_HDR_SIZE:
        return TraceFileInfo(
            display_path or str(path), compressed, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, st_size, False, "file < 64B header"
        )
    with open(path, "rb") as f:
        hdr = f.read(Q4T1_HDR_SIZE)
    (
        magic, ver, hdr_bytes, rec_bytes, n_layers, has_mtp, n_expert, topk,
        tap_stride, d_model, n_taps, flags, tap_mask, hdr_nrec, _res,
    ) = struct.unpack(Q4T1_HDR_FMT, hdr)
    if magic != Q4T1_MAGIC or ver != Q4T1_VERSION or hdr_bytes != Q4T1_HDR_SIZE:
        return TraceFileInfo(
            display_path or str(path), compressed, n_layers, has_mtp, n_expert, topk,
            tap_stride, d_model, n_taps, tap_mask, rec_bytes, 0, st_size, False,
            f"bad magic/ver {magic:#x} v{ver}",
        )
    exp_rec = 1100 + n_taps * (4 + d_model)
    if rec_bytes != exp_rec:
        return TraceFileInfo(
            display_path or str(path), compressed, n_layers, has_mtp, n_expert, topk,
            tap_stride, d_model, n_taps, tap_mask, rec_bytes, 0, st_size, False,
            f"record_bytes mismatch: {rec_bytes} != {exp_rec}",
        )
    payload = st_size - Q4T1_HDR_SIZE
    disk_nrec = payload // rec_bytes
    trailing = payload % rec_bytes
    valid = (trailing == 0 and disk_nrec > 0)
    err = "" if valid else (f"trailing {trailing} bytes" if trailing else "zero records")
    return TraceFileInfo(
        path=display_path or str(path),
        compressed=compressed,
        n_layers=n_layers,
        has_mtp=has_mtp,
        n_expert=n_expert,
        topk=topk,
        tap_stride=tap_stride,
        d_model=d_model,
        n_taps=n_taps,
        tap_mask=tap_mask,
        record_bytes=rec_bytes,
        n_records=int(disk_nrec),
        file_bytes=int(st_size),
        valid=valid,
        error=err,
    )


def discover_q4t1_paths(split_dir: Path) -> list[Path]:
    if not split_dir.exists():
        return []
    zst = sorted(split_dir.glob("*.q4t1.zst"))
    if zst:
        return zst
    return sorted(split_dir.glob("*.q4t1"))
