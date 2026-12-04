#!/usr/bin/env python3
"""Cooperative POSIX flock GPU mutex so collection and training never collide."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path


def default_qwen4_oracle_dir() -> Path:
    env = os.environ.get("BETELGEUSE_QWEN4_ORACLE_DIR") or os.environ.get("BETELGEUSE_DATA_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / "fluxaeros-data" / "qwen4_oracle_v1"


def gpu_vram_consumers() -> list[dict]:
    """Query active CUDA compute processes via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
    except Exception:
        return []
    procs = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                procs.append({"pid": int(parts[0]), "name": parts[1], "vram_mib": float(parts[2])})
            except ValueError:
                pass
    return procs


class GpuLock:
    """Exclusive GPU resource lock in $BETELGEUSE_QWEN4_ORACLE_DIR/.gpu_resource.lock."""

    def __init__(
        self,
        role: str,
        lock_path: Path | None = None,
        timeout_sec: float = 0.0,
        max_foreign_vram_mib: float = 1024.0,
    ):
        self.role = role
        self.lock_path = lock_path or (default_qwen4_oracle_dir() / ".gpu_resource.lock")
        self.timeout_sec = timeout_sec
        self.max_foreign_vram_mib = max_foreign_vram_mib
        self._fd: int | None = None

    def acquire(self) -> "GpuLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        deadline = time.monotonic() + self.timeout_sec
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    owner = ""
                    try:
                        owner = self.lock_path.read_text(encoding="utf-8", errors="replace").strip()
                    except OSError:
                        pass
                    os.close(fd)
                    raise RuntimeError(
                        f"GPU lock busy at {self.lock_path} (requested={self.role}, holder={owner or 'unknown'})"
                    )
                time.sleep(0.5)

        foreign = [
            p for p in gpu_vram_consumers()
            if p["pid"] != os.getpid() and p["vram_mib"] > self.max_foreign_vram_mib
        ]
        if foreign:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
            raise RuntimeError(f"Refusing GPU acquire for {self.role}: foreign VRAM consumers active: {foreign}")

        meta = {
            "pid": os.getpid(),
            "role": self.role,
            "host": socket.gethostname(),
            "acquired_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "argv": " ".join(sys.argv[:6]),
        }
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, (json.dumps(meta) + "\n").encode("utf-8"))
        os.fsync(fd)
        self._fd = fd
        return self

    def release(self) -> None:
        if self._fd is not None:
            try:
                os.ftruncate(self._fd, 0)
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None

    def __enter__(self) -> "GpuLock":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def read_lock_status(lock_path: Path | None = None) -> dict:
    p = lock_path or (default_qwen4_oracle_dir() / ".gpu_resource.lock")
    locked = False
    holder = None
    if p.exists():
        fd = os.open(str(p), os.O_RDONLY)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
            except BlockingIOError:
                locked = True
            raw = os.read(fd, 4096).decode("utf-8", errors="replace").strip()
            if raw:
                try:
                    holder = json.loads(raw)
                except json.JSONDecodeError:
                    holder = {"raw": raw}
        finally:
            os.close(fd)
    return {
        "lock_path": str(p),
        "locked": locked,
        "holder": holder,
        "nvidia_compute_apps": gpu_vram_consumers(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Inspect Qwen4 Oracle V1 GPU lock.")
    ap.add_argument("--lock-path", type=Path, default=None)
    args = ap.parse_args()
    print(json.dumps(read_lock_status(args.lock_path), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
