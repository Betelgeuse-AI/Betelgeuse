"""Linux file-cache and server page-table ledger for whole-layer Qwen4 placement."""

from collections import defaultdict
import ctypes
import mmap
import os
from pathlib import Path
import re

import numpy as np
from gguf import GGUFReader


def expert_pages(pid, model_path, engram_path, cpu_layers, mtp):
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    page = mmap.PAGESIZE
    vmas = defaultdict(list)
    for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) != 6 or not parts[5].startswith("/"):
            continue
        addresses, _, offset, _, _, path = parts
        start, end = (int(address, 16) for address in addresses.split("-"))
        vmas[path].append((start // page, end // page, int(offset, 16) // page))

    totals = defaultdict(lambda: dict(file_bytes=0, file_cache_bytes=0, process_rss_bytes=0))
    with Path(f"/proc/{pid}/pagemap").open("rb", buffering=0) as pagemap:
        for path in (model_path, engram_path):
            file_size = path.stat().st_size
            page_count = (file_size + page - 1) // page
            present = np.zeros(page_count, dtype=bool)
            for start, end, offset in vmas[str(path.resolve())]:
                count = min(end - start, page_count - offset)
                if count <= 0:
                    continue
                pagemap.seek(start * 8)
                entries = np.frombuffer(pagemap.read(count * 8), dtype=np.uint64)
                present[offset:offset + count] |= (entries >> 63).astype(bool)

            cache = np.zeros(page_count, dtype=np.uint8)
            with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
                address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
                if libc.mincore(address, file_size, cache.ctypes.data):
                    err = ctypes.get_errno()
                    raise OSError(err, os.strerror(err))

            for tensor in GGUFReader(str(path)).tensors:
                match = re.fullmatch(r"blk\.(\d+)\.ffn_(up|down|gate|gate_up)_exps\.weight", tensor.name)
                if tensor.name == "per_layer_token_embd.weight":
                    group = "engram"
                elif match:
                    layer, projection = int(match[1]), match[2]
                    if layer == 40:
                        group = "gpu_mtp_experts" if mtp else "unused_mtp_experts"
                    elif layer < cpu_layers or layer == cpu_layers and projection in {"up", "down"}:
                        group = "cpu_experts"
                    else:
                        group = "gpu_experts"
                else:
                    continue

                # Pages wholly inside a tensor avoid counting a boundary page twice.
                first = (tensor.data_offset + page - 1) // page
                end = (tensor.data_offset + tensor.n_bytes) // page
                totals[group]["file_bytes"] += int(tensor.n_bytes)
                totals[group]["file_cache_bytes"] += int(np.count_nonzero(cache[first:end] & 1)) * page
                totals[group]["process_rss_bytes"] += int(np.count_nonzero(present[first:end])) * page
    return totals
