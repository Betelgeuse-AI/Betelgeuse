#!/usr/bin/env python3
"""Render the fresh v0.8.0 bel-server results as a release validation report."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

SHORT = ["lru_ttl", "directed_cycle", "race_condition", "rate_limiter", "serializability"]
LABELS = {
    "lru_ttl": "LRU cache with TTL",
    "directed_cycle": "Directed cycle detection",
    "race_condition": "Race-condition reasoning",
    "rate_limiter": "Token-bucket rate limiter",
    "serializability": "Serializability reasoning",
}


def fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.results.read_text())
    on = next(row for row in data if row["config"] == "oracle-on")
    off = next(row for row in data if row["config"] == "oracle-off")
    lines: list[str] = []
    add = lines.append

    add("# Betelgeuse v0.8.0 fresh release validation")
    add("")
    add("All figures below were measured with the packaged release binaries on the validation")
    add("host using real prompts through `bel-server`. No archived prefill or decode figure is")
    add("combined with these measurements. `cache_n = 0` in both 16K rows: the warm row is a full")
    add("uncached reprocess in the same process, not a KV cache hit.")
    add("")
    add("## Test configuration")
    add("")
    add("- Hardware: RTX 3060 12 GB SM86, i5-12400, 16 GB single-channel DDR4, Linux x86-64")
    add("- Server: `-c 16896 -t 5 --cache-type-k q8_0 --cache-type-v q4_0 -fa on --no-webui`")
    add("- Decoding: greedy, `temperature=0`, `ignore_eos=true`, `cache_prompt=true`")
    add("- Oracle: `INK2_ORACLE=1` with the published I2O2 INT8 pair; control: `INK2_ORACLE=0`")
    add("- Prompts: coherent programming/reasoning tasks and the 16,338-token source review prompt")
    add("")
    add("## Decode")
    add("")
    add("| Workload | Oracle enabled | Oracle disabled |")
    add("| --- | ---: | ---: |")
    for name in SHORT:
        add(f"| {LABELS[name]} | {fmt(on['short'][name]['tg_s'])} tok/s | {fmt(off['short'][name]['tg_s'])} tok/s |")
    for label, row in (("16K source review (128 generated)", on["cold_16k"]),):
        add(f"| {label} | {fmt(row['tg_s'])} tok/s | {fmt(off['cold_16k']['tg_s'])} tok/s |")
    on_rates = [on["short"][name]["tg_s"] for name in SHORT]
    off_rates = [off["short"][name]["tg_s"] for name in SHORT]
    add("")
    add(f"- Oracle enabled short-workload median: **{fmt(statistics.median(on_rates))} tok/s**, peak **{fmt(max(on_rates))} tok/s**")
    add(f"- Oracle disabled short-workload median: {fmt(statistics.median(off_rates))} tok/s, peak {fmt(max(off_rates))} tok/s")
    add("")
    add("## Uncached 16K prefill and startup")
    add("")
    add("| Measurement | Oracle enabled | Oracle disabled |")
    add("| --- | ---: | ---: |")
    add(f"| Server ready (process start to healthy) | {fmt(on['startup_to_health_s'], 1)} s | {fmt(off['startup_to_health_s'], 1)} s |")
    add(f"| Cold uncached 16K prefill | {fmt(on['cold_16k']['pp_s'], 1)} tok/s | {fmt(off['cold_16k']['pp_s'], 1)} tok/s |")
    add(f"| Cold first-request wall time (includes one-time arena preparation) | {fmt(on['cold_16k']['wall_ms']/1000, 1)} s | {fmt(off['cold_16k']['wall_ms']/1000, 1)} s |")
    add(f"| Warm uncached 16K prefill | {fmt(on['warm_16k']['pp_s'], 1)} tok/s | {fmt(off['warm_16k']['pp_s'], 1)} tok/s |")
    add(f"| Warm request wall time | {fmt(on['warm_16k']['wall_ms']/1000, 1)} s | {fmt(off['warm_16k']['wall_ms']/1000, 1)} s |")
    add(f"| 16K cache tokens, cold / warm | {on['cold_16k']['cache_n']} / {on['warm_16k']['cache_n']} | {off['cold_16k']['cache_n']} / {off['warm_16k']['cache_n']} |")
    add("")
    add("## Memory")
    add("")
    add("| Measurement | Oracle enabled | Oracle disabled |")
    add("| --- | ---: | ---: |")
    for key, label in (("peak_rss_mib", "Peak process RSS (MiB)"), ("peak_hwm_mib", "Peak process HWM (MiB)"), ("peak_vram_mib", "Peak GPU memory (MiB)")):
        add(f"| {label} | {on['memory'][key]} | {off['memory'][key]} |")
    add("")
    add("## Numerical correctness")
    add("")
    add("Greedy output hashes are compared between oracle enabled and disabled for the same prompts.")
    add("")
    add("| Prompt | Enabled SHA-256 | Disabled SHA-256 | Result |")
    add("| --- | --- | --- | --- |")
    pairs = [("source review (cold 16K)", on["cold_16k"], off["cold_16k"])]
    pairs += [(LABELS[name], on["short"][name], off["short"][name]) for name in SHORT]
    for label, a, b in pairs:
        result = "identical" if a["output_sha256"] == b["output_sha256"] else "DIFFERENT"
        add(f"| {label} | `{a['output_sha256']}` | `{b['output_sha256']}` | {result} |")
    add("")
    add("The oracle changes only expert residency. Exact logit parity across all 200,058 vocabulary")
    add("positions and 27/27 identical greedy completions were also recorded during oracle validation")
    add("in `tools/inkling2/benchmarks/learned-routing-oracle/README.md`.")
    add("")
    args.output.write_text("\n".join(lines) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
