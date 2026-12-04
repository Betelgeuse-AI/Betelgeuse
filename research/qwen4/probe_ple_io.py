#!/usr/bin/env python3
"""Replay PLE row gathers from private benchmark tokens against mmap and direct I/O."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
import os
from pathlib import Path
import statistics
from threading import local
import time
import zlib

from gguf import GGUFReader


def row_offsets(bench, main, table):
    fields = GGUFReader(str(main)).fields

    def ple(name):
        return fields[f"qwen4exp.ple.{name}"].contents()

    eos = ple("eos_token_id")
    multipliers = ple("layer_multipliers")
    heads = ple("heads_per_ngram")
    offsets = ple("head_offsets")
    sizes = ple("head_vocab_sizes")
    table_tensor, = GGUFReader(str(table)).tensors
    row_bytes = table_tensor.n_bytes // int(table_tensor.shape[1])
    for line in bench.read_text().splitlines():
        history = [eos] * (len(multipliers) - 1)
        for token in json.loads(line)["tokens"]:
            mixed = token * multipliers[0] & ((1 << 64) - 1)
            batch = []
            for i, previous in enumerate(history):
                mixed ^= previous * multipliers[i + 1] & ((1 << 64) - 1)
                for head in range(i * heads, (i + 1) * heads):
                    row = offsets[head] + mixed % sizes[head]
                    batch.append(table_tensor.data_offset + row * row_bytes)
            yield row_bytes, batch
            history = [token, *history[:-1]] if token != eos else [eos] * len(history)


def measure(batches, reader):
    def read_bytes():
        io = Path("/proc/self/io")
        if io.exists():
            return int(next(line.split()[1] for line in io.read_text().splitlines()
                            if line.startswith("read_bytes:")))

    before = read_bytes()
    checksum = 0
    latency = []
    for width, offsets in batches:
        start = time.perf_counter_ns()
        for block in reader(width, offsets):
            checksum = zlib.crc32(block, checksum)
        latency.append((time.perf_counter_ns() - start) / 1000)
    after = read_bytes()
    return {
        "batches": len(batches), "median_us": statistics.median(latency),
        "p95_us": statistics.quantiles(latency, n=20)[-1],
        "storage_read_bytes": None if before is None else after - before,
        "checksum": checksum,
    }


def compare(main, table, results):
    batches = list(row_offsets(results, main, table))
    if len(batches) < 2:
        raise ValueError("need at least two completion tokens")
    with table.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
        if hasattr(mapping, "madvise") and hasattr(mmap, "MADV_RANDOM"):
            mapping.madvise(mmap.MADV_RANDOM)

        def mapped(width, offsets):
            return [mapping[pos:pos + width] for pos in offsets]

        arms = {"mmap_first": measure(batches, mapped), "mmap_repeat": measure(batches, mapped)}
        if not hasattr(os, "O_DIRECT") or not hasattr(os, "preadv"):
            return {**arms, "direct_unavailable": "platform"}
        threads = local()
        page = mmap.PAGESIZE
        try:
            direct = os.open(table, os.O_RDONLY | os.O_DIRECT)
        except OSError as exc:
            return {**arms, "direct_unavailable": str(exc)}

        def read_window(item):
            start, end = item
            if not hasattr(threads, "buffer"):
                threads.buffer = mmap.mmap(-1, 2 * page)
            with memoryview(threads.buffer)[:end - start] as buffer:
                size = os.preadv(direct, [buffer], start)
                return bytes(buffer[:size])

        def unbuffered(width, offsets, workers):
            windows = [(pos // page * page, (pos + width + page - 1) // page * page)
                       for pos in offsets]
            contents = dict(zip(dict.fromkeys(windows), workers.map(read_window, dict.fromkeys(windows))))
            blocks = [contents[window][pos - window[0]:pos - window[0] + width]
                      for pos, window in zip(offsets, windows)]
            if any(len(block) != width for block in blocks):
                raise OSError("short direct read")
            return blocks

        try:
            with ThreadPoolExecutor(max_workers=8) as workers:
                arms["direct"] = measure(batches, lambda width, offsets: unbuffered(width, offsets, workers))
        except OSError as exc:
            arms["direct_unavailable"] = str(exc)
        finally:
            os.close(direct)
        if "direct" in arms and arms["mmap_repeat"]["checksum"] != arms["direct"]["checksum"]:
            raise RuntimeError("mmap and direct bytes differ")
        return arms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main", type=Path)
    parser.add_argument("engram", type=Path)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.main, args.engram, args.runs), indent=2))
