# Qwen4 Q2 research tools

These tools use the two existing Qwen4 UD-IQ4_XS/Q8_0 GGUF shards. Store benchmark output and routing traces outside Git. The server harness targets a single Linux CUDA server and records committed token IDs, streaming TTFT, process RSS, GPU allocation samples, and Linux storage read counters.

```sh
python3 research/qwen4/bench_q2.py \
  --model-dir "$HOME/Models/Qwen4-35B-A3B-GGUF" \
  --cpu-layers 20 --lengths 1024 4096 16384 \
  --out /tmp/qwen4-q2-context

python3 research/qwen4/replay_placement.py /path/to/existing-q1-mct1.trace

PYTHONPATH=gguf-py python3 research/qwen4/probe_ple_io.py \
  /path/to/model.gguf /path/to/engram.gguf /tmp/qwen4-q2-context/runs.jsonl
```

Use `--context-file` to supply text for the exact-length prefill tests. `--page-ledger` uses NumPy and the in-tree GGUF package to measure clean file-cache residency and server page-table residency for tensor interiors after the requests. It assumes the harness's whole-layer and partial-boundary placement. It does not include the GPU cache slots in CPU tensor totals.

The trace replay trains static placement on the first three quarters of the existing single-position records and evaluates all policies on the final quarter. For the relaxed offline bound, the resident set is preloaded with perfect advance knowledge and the expert requests can be staged one at a time. Real execution can require a full layer's expert set simultaneously. Miss bytes are logical expert weight bytes and can be satisfied by RAM.

The engram probe issues reads using replayed completion tokens and verifies the rows against mmap. The thread pool and aligned buffers have bounded size. The reported direct time includes the Python worker and gather overhead. The probe requires NumPy and the in-tree GGUF package. Where direct reads are unavailable, the report retains the mmap results.

The source audit used Strata PR #7774 at `ac85058ca`. See [the Strata MIT notice](../../tools/inkling2/LICENSE.Strata).

Run the ordinary-decode sweep on the held-out chat, coding, reasoning and agent prompts with:

```sh
python3 research/qwen4/bench_decode.py \
  --model-dir "$HOME/Models/Qwen4-35B-A3B-GGUF" \
  --tokens 160 --repeat 2 --out /tmp/qwen4-ordinary
```

`--corpus q2` selects the original Q2 prompts. `--cold` adds a first-request measurement before the benchmark warm-up, so use it in separate cold runs when comparing scored cache state. The harness records request boundaries and system swap-counter deltas. System-wide swap counts can include other processes.

Use `--case` and `--prime-case` for repeated-working-set diagnostics. `--activity-trigger` creates a marker after warm-up for an external profiler. Keep both the per-request logs and profiler output outside Git.
