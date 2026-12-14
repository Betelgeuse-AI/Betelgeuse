# Astra ordinary profile: independent qualification

Checkpoint preserved unchanged: `research/qwen4-elastic-fixes` at `ca23d0378`.
Isolated build: worktree `qwen4-qual2` at `ca23d0378`, build dir
`qwen4-qual2-build` (Release, GGML_CUDA on, SM86, ccache launchers on).
`bel-server --version`: `0.9.0-dev (build 1373, commit ca23d0378)`.
sha256: bel-server `9210e5ef...`, libllama.so `6ccd5c5c...`,
libllama-server-impl.so `d9120227...`, libggml-cuda.so `1fa56eef...`.
Note: Astra's recorded Pi binary reports commit `e1d0c6e1a` (build-info is
written at configure time); this qualification builds the exact `ca23d0378` tree.

Effective ordinary configuration (from `scripts/qwen4/route-pipeline.sh ordinary`
and the Pi harness argv/env): VMM unified expert addressing on
(`BEL_EXPERT_VMM=1`), split permanent/dynamic banks (`BEL_EXPERT_SPLIT_BANK=1`),
8640 MiB setting = 8632 MiB actual, 1000 permanent + 327 dynamic slots per
ten-layer group, fully pinned cold backing (`BEL_EXPERT_BACKING=pin`), direct
NVFP4 history on device (`BEL_QSA_DIRECT=1`, kv-hot 180 MiB = full 32768 cells),
rotations callback on, UB2048/B2048, CUDA graphs with 96 MiB min-free guard,
backend sampling on (grammar-incompatible requests fall back to the existing
host sampler; no constraints removed), memory governor on, PLE tensor on CPU,
25 CPU-MoE layers in the loader sense (layout packing supersedes placement),
short-MMVQ=3, compact slot IDs on, HC up/post fusion on, AVX2 sampling
candidates on. No speculation, Oracle, predictive routing, forced expert IDs or
expert skipping: the fixed-layout constructor rejects `BEL_QWEN4_ORACLE`, the
argv carries no draft/speculative options, and all eight experts contribute
(verified again by the harness runs below).

## What recovered the final 1.82 ms/token

Baseline (342a38a06 report): Pi weighted 63.01 tok/s = 15.872 ms/token.
Final Astra Pi: 71.19 tok/s = 14.046 ms/token. Delta 1.826 ms/token.
Matched-replay attribution (Astra report, same inputs/hashes):

| Step (commit) | Forwards/s | ms/step | Gain |
| --- | ---: | ---: | ---: |
| VMM + paired unpack (05ba5f30a, baseline) | 63.36 | 15.782 | - |
| Short IQ4_XS/Q4_K expert folds (08efc4ea2) | 66.09 | 15.131 | 0.65 ms |
| Half-warp Q6_K projections (8507f7ed8) | 69.87 | 14.313 | 0.82 ms |
| HC post fusion (d083dae5c) | 70.56 | 14.172 | 0.14 ms |
| Compact slot IDs + empty-fill bypass, 8640 profile (9bfa7e24d, eb98ad7e0) | 72.30 | 13.831 | 0.34 ms |

Sampler AVX2 candidate stores (e1d0c6e1a) are inside the Pi number but not
separately measured on replay (no sampling there); Astra's timing counters put
total host sampling at about 0.26 ms/token in the final run. The compact-ID
increment is the least certain (a compact-only experiment regressed on replay;
the combined profile measured 70.05-72.30 depending on warmup handling).

## Independent Pi reproduction (6 tasks, ordinary profile)

Harness: route-lab Pi harness (extended locally with three additional genuine
tasks; original three unchanged). Server: isolated ca23d0378 build, ordinary
argv/env above, context 32768, total cap 7000, per-request cap 2048.

All six tasks passed project and independent gold verification with real edits:
config-priority (Python), rust-range-cli (Rust, cargo test + CLI checks),
jsonlog-filter (Python), cpp-stats (C++17, g++ build + assert tests),
js-logparse (JavaScript, node:test), py-refactor (multi-file Python refactor).
44 requests, 43 `eos` + 1 final `limit` at the shared cap (last task still
passed). Generated 7000 tokens (cap reached exactly at the end).

| Metric | Astra final (2 tasks) | This qualification (6 tasks) |
| --- | ---: | ---: |
| Weighted decode | 71.19 tok/s | 71.97 tok/s |
| Median 32-token window | 71.41 | 72.00 |
| P10 window | 68.39 | 69.65 |
| Slowest window | n/r | 64.50 |
| Windows | 56 | 195 |

The 70+ tok/s result reproduces independently on the exact checkpoint build.

## Populated-context scaling

Method: coherent corpus (repository C++ sources, QSA store sources, docs and
research notes, about 345K tokens) truncated to the checkpoint token count plus
a fixed question; fresh server per checkpoint; cold completion
(`cache_prompt=false`, prompt_n verified equal to the checkpoint, cache_n=0),
then a second cached completion for steady-state decode. Generation forced to
128 tokens (`ignore_eos`) for window statistics. Direct mode below 32K;
host-backed history (no direct, ubatch 256, kv-host 3072, kv-hot 64) at 32K+
because direct NVFP4 is limited to 32768 cells. Banks stay 1000+327 throughout.

| Populated | Mode | Cold prefill tok/s | Window median | P10 | Min | Weighted decode | GPU used/free MiB | MemAvail MiB | Swap out pages |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 4096 | direct | 1204 | 75.14 | 73.68 | 73.68 | 72.14 | 11597/313 | 1804 | 0 |
| 8192 | direct | 1242 | 71.04 | 65.59 | 65.59 | 68.91 | 11597/313 | 1806 | 340 |
| 16384 | direct | 1155 | 67.18 | 62.47 | 62.47 | 64.16 | 11641/269 | 1581 | 0 |
| 32768 | host-bkd | 1059 | 45.42 | 44.57 | 44.57 | 46.74 | 11375/535 | 1464 | 114311 |
| 65536 | host-bkd | 1184 | 40.25 | 39.11 | 39.11 | 38.85 | 11421/489 | 1443 | 202277 |
| 131072 | host-bkd | 1192 | 32.02 | 30.01 | 30.01 | 31.26 | 11749/161 | 1395 | 530655 |

Decode-phase expert fills (ubatch<=8 stats, 256 generated tokens per checkpoint):
33.1 / 35.1 / 41.0 / 39.5 / 37.2 / 44.8 MiB/token respectively; exposed transfer
wait totals are sub-millisecond. Graph reallocations: 1-2 direct, 18/31/67
host-backed. Steady TTFT (arrival to first token on the cached second request,
including partial re-evaluation of 2048-8192 tokens): 1.65-9.05 s by checkpoint.

Decode median vs populated context (bar length ~ tok/s):

```
4096    75.1 | ########################################
8192    71.0 | ######################################
16384   67.2 | ####################################
32768   45.4 | ########################
65536   40.3 | #####################
131072  32.0 | #################
```

Finding: the 70 tok/s profile holds (p10 >= 65) only to about 8K populated in
direct mode, degrades mildly to 16K, and does not retain it in host-backed mode
at 32K+ (45 -> 32 tok/s to 128K, where indexer scoring and DMA gather grow with
history). Physical history at 128K: indexer device KV 180 MiB, host history
720 MiB, GPU free margin only 161 MiB.

## Correctness: recurrent replay blocker remains open

Reproducer (`route-lab/ef-test/bisect-snap.cpp`, rebuilt against this build;
two 448-token inputs, 438 common prefix; snapshot at 428; truncate attention,
restore recurrent state, replay second tail vs fresh):

- No callbacks: truncate+replay diverges, max_abs 6.294667, top1 37013 vs 36903.
  Snapshot-only matches fresh. Reproduced bit-identically across repeats.
- With eval callbacks (copy or ask-only): all match, top1 160646.
- Fresh-B top1 itself depends on execution mode: chunked no-callback 37013,
  chunked callback 160646, token-by-token 220. At most one is the true
  sequential result; the divergence is graph-shape/liveness dependent.
- Ruled out by experiment: launch blocking (no change), compact IDs off
  (no change), overlap off (no change), HC-post fusion off (no change),
  short-MMVQ off (no change), targeted synchronize at `llama_attn_seq_rm`
  entry (no change; tested in this worktree and reverted).
- Production relevance: ordinary serving runs with no eval callback (the server
  only installs one for debug/trace modes), and slot partial-truncate +
  recurrent restore occurs during normal Pi prefix reuse. Pi tasks pass their
  application tests, but logit-level equivalence after suffix removal is not
  established. The 193 matching replay hashes are within-condition matches and
  do not close this.

Migration parity (direct-to-host, bank shrink/restore) was not repeated after
the paired-unpack change by Astra and was not repeated here; `verify-qual3`
style matched fixtures from the previous qualification remain the standing
evidence for the short-context paths. This blocker is the reason local `main`
was not updated (see Integration).

## Backing qualification

Fully pinned (ordinary default) vs 8 GiB conditional Tier-1
(`BEL_EXPERT_BACKING=tier1`, pin 8192 MiB, condmiss protected layout) on the
config-priority Pi task: both correct. Tier-1 decode windows median 50.72 tok/s
vs about 71.8 tok/s for the same task's opening requests under pin: about 70%
retention on the agentic workload, vs Astra's 95.7% on forced replay. Tier-1 is
a RAM-relief mode, not a performance-equal mode, on this host.

## Integration

Local `main` is `ea1ab9d93`; the Astra checkpoint is a linear descendant
(37 commits, merge-base = main tip), so integration is a fast-forward once the
blocker closes. Backup ref created: `refs/backup/main-pre-astra-qual-20261214`.
Candidate branch: `candidate/astra-ordinary-validation` (this worktree) at
`ca23d0378` plus this report. `main` was not updated: the recurrent replay
defect above is unresolved, per the gate in the assignment. No Windows build
of the candidate was performed in this session (changes in range are
CUDA/sampling/cache code; the AVX2 sampling path is runtime-guarded in
e1d0c6e1a, but this remains to be verified on Windows CI before release).

Everyday launch (candidate tree):
`scripts/qwen4/route-pipeline.sh ordinary` (one command; all env assembled
by the script).

Manual populated 262K/512K (not run here; do not ingest unattended):

```bash
# 262K: host-backed, fresh server, check MemAvailable >= 3.5 GiB first
BEL_SERVER=<candidate-build>/bin/bel-server BEL_PORT=18080 \
  bash scripts/qwen4/route-pipeline.sh astra-long
# in another terminal, with a real corpus file:
python3 scripts/qwen4/qualify-populated.py "$CORPUS" --tokens 262144 --question "$QUESTION"
# 512K: same launcher (524288 cells), then --tokens 524288; on this 16 GiB host
# prefer the NVMe history tier env from route-pipeline-512k.md section 4.
```

Token accounting (locally generated, cap 12000): Pi 6 tasks 7000, Tier-1 task
1098, scaling generations 2064 (128/request including exploratory repeats),
server truth probe 3. Total 10165 plus teacher-forced fixture work.
