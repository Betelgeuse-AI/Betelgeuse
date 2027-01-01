# Betelgeuse master roadmap

Status: migration baseline, 2026-12-02.
Permanent development repository: `/home/zyxciss/Betelgeuse`.
Production branch: local `main` at `0c5e5203f` (tag `v0.9.0`).
No remote branch was modified and no push was performed.

## 1. Repository layout and branch structure

### Production

- `main` (`0c5e5203f`, tag `v0.9.0`): validated production tip. It contains the native Inkling
  runtime, CPU routing oracle, DSpark low-bit drafting, exact batched verification, predictive
  conveyor, MLA/CISA controls, tool calling, sampling, dashboard, monitor, TUI/GUI, and the
  Windows and Linux release workflows.
- `betelgeuse/main` and `betelgeuse/feat/betelgeuse-v0.9.0`: remote-tracking refs, kept read-only.
- `origin/*`: upstream llama.cpp refs, kept for provenance only.

### Research branches

All unvalidated or historical work is isolated in `research/*` and `feat/*` branches:

| Branch | Tip | Content |
| --- | --- | --- |
| `research/inkling-native-mla` | `d1d9f22cd` | native MLA checkpoint replay and sparse logit reuse |
| `research/main-mla-merge` | `ea3d467db` | local main before v0.9.0 integration |
| `research/cisa-latent-attention` | `e4564cc92` | training-free joint KV latent attention |
| `research/stash-cisa-wip` | `0275be661` | uncommitted CISA work from stash |
| `research/learned-routing-oracle` | `b65771836` | CPU AVX-VNNI routing conveyor |
| `research/oracle-250k-scaling` | `d5c02f871` | 250K oracle data scaling and sealed eval |
| `research/dspark-native` | `e5e3a3fc6` | native DSpark drafting |
| `research/dspark-lowbit` | `5a774bfbd` | low-bit DSpark and compressed DraftKV |
| `research/dspark-predictive-conveyor` | `8944c5909` | batched predictive conveyor |
| `research/jinja-value-wip` | `0430d4296` | uncommitted Jinja value WIP from old repo |
| `research/placement-replay` | `5e5fa3e03` | untracked placement replay data from old repo |
| `research/stash-*` | various | remaining old stashes, preserved as branches |
| `feat/*`, `backup/*`, `mission-*`, `betelgeuse-v6.*` | various | original historical branches |

Migration backup: `/home/zyxciss/fluxaeros-data/betelgeuse-migration-backup-2026-12-02/`
contains the full old Git directory, an all-refs bundle, reflog, stash list, patches and the
untracked placement replay files. The new repository has no alternates and no linked-worktree
metadata.

## 2. Production stability

Goals: keep `main` reproducible, Linux CUDA 13.3/SM86 release profile green, Windows CUDA 12/13
packages compile-tested, and all runtime features smoke-tested with short workloads.

Rules:

- GPU fetch and the 512 MiB host-expert pin remain defaults in `bel-server`. Overrides require
  `INK2_ALLOW_TUNING_OVERRIDE`.
- DSpark, MLA/CISA and ngram-mod stay opt-in. No new feature merges into `main` without a
  validated short benchmark and an exact-output audit.
- No populated 262K or 1M prefill in routine CI. Long-context work stays on research branches.
- Release packaging must not bundle weights, prompts, raw routing traces or credentials.

Validated baselines:

- v0.7.0 alpha-orionis: `bel-server` five-task median 45.27 tok/s, mean 45.35 tok/s;
  coherent 16K 42.03 tok/s; cold 16K prefill 818.9 tok/s, warm 1232.8 tok/s.
- v0.8.0: last full benchmark suite; five coherent programming tasks and 16K/32K/64K/128K/262K
  native Inkling runs. See `docs/OPTIMISATION-MASTER.md`.
- v0.9.0: one matched 512-token rate-limiter check, 49.11 tok/s with the oracle profile versus
  48.42 tok/s on v0.8.0. This is a spot check, not a full regression suite.
- v0.8.0 mixed MLA at 262K: 5/5 retrieval at 25.6 tok/s; slots 23 and 47 remain native.

## 3. Oracle V3 scaling

Data and weights (preserve):

- `~/fluxaeros-data/phase2_oracle_data/train_250k/oracle_traj.bin` (5.1 GiB): 250K-token oracle
  dataset with sealed evaluation.
- Newer shards: `train_50k/`, `train_100k/`, `train_extra/`, `sealed_test/`, `train/`, `eval/`.
- Exported INT8 weights: `best_coda_tap01_i8.bin`, `best_coda_tap0_i8.bin`,
  `best_coda_tap03_i8.bin`, `best_pre_tap6_i8.bin`, `best_pre_tap6emb_i8.bin`, plus GPU
  `small128h` variants.
- Harness: `tools/inkling2/benchmarks/learned-routing-oracle/` and `tools/inkling2/ink2_oracle.*`.
- Paths are now portable through `BETELGEUSE_ORACLE_DIR`, `BETELGEUSE_DATA_DIR`,
  `BETELGEUSE_MODEL_DIR` and repo-relative script roots.

Next steps: extend sealed evaluation beyond the current 250K shard, measure live closed-loop
prefetch with V3 weights, and compare against the 50K/100K learning curves already recorded in
`scale_250k_seal.log` and `curve_*.log`. Do not change the validated INT8 quantisation without a
new sealed eval.

## 4. LoopCD reasoning enhancement

Current external assets (do not delete):

- `~/Models/SenseNova-Loop-9B-GGUF/`
- `~/Models/VeriLoop-E2-GSQ-RCO-IQ3_XXS.gguf`

Plan: use the OpenAI-compatible tool/function-call path and structured output to drive a
loop-conditioned decomposition cycle; collect short reasoning traces first, then define a sealed
evaluation set. No LoopCD implementation is in the repository yet, so keep this off `main` until
a dedicated `research/loopcd-*` branch has a validated baseline.

## 5. MLA and CISA optimisation

Assets (preserve):

- `~/fluxaeros-data/betelgeuse-v0.8-mla/assets/latent/`: `lat2_r192.bin` through `lat2_r1024.bin`,
  `lat2_het512_v*.bin`, `lat2_v2_slot23_r1024.bin`.
- `~/fluxaeros-data/betelgeuse-v0.8-mla/assets/calibration/cal_45k.cov` and `test_cal.cov`.
- `~/fluxaeros-data/betelgeuse-v0.8-mla/assets/prompts/` and `assets/routes/`.
- Populated 262K checkpoint: `~/fluxaeros-data/betelgeuse-v0.8-mla/checkpoints/server-mixed-r512-fp8.ink2`
  (1.65 GiB). Never overwrite or discard it.
- Short 4K restore fixture: `~/fluxaeros-data/betelgeuse-v0.8-main-validation/smoke-results/mla-4k-state.ink2`.

Known state: rank-512 FP8 and sparse CISA on six of eight global visits are the only validated
long-context profile. Slots 23 and 47 stay native. Retrieval was 5/5 at 262K but throughput is
25.6 tok/s, below the 45-50 tok/s goal. Any change to basis, rank, precision, sparse layout or
session checkpoint format needs a new validation run.

## 6. Residency-aware speculative decoding

Implemented and integrated: native DSpark drafting (`e5e3a3fc6`), exact batched verification
(`9fc546160`), low-bit DSpark (`5a774bfbd`), predictive conveyor (`8944c5909`) and optional
ngram-mod. The validated DSpark profile is `w4a8` draft weights, INT4 DraftKV, host BF16 Markov
table, folded Markov head and batched verification. DSpark and MLA/CISA are mutually exclusive.

Conveyor evidence: width-3 short prompts reached 50.32/46.98 tok/s (ordinary/combined) and the
16K median reached 39.46 tok/s; exposed PCIe fell 30.98 to 22.87 ms/round at 16K width 7 with
59.77% byte precision. No combined oracle plus ngram-mod measurement exists yet.

Next steps: measure oracle-guided residency across turns in a persistent server, validate
long-context ngram-mod, and keep exact-output audits in the smoke suite.

## 7. 1M context research

No 1M prefill has been run and no 1M checkpoint exists. Required before any 1M work:

- validated coherent prompts and needles at 512K/1M, not synthetic word salad;
- KV pool and host-pin budget measurements at 262K first;
- a new `research/context-1m` branch with explicit memory ceilings;
- no populated 262K or 1M run on `main` without user approval.

The archived synthetic 16K word-salad prompt is invalid for accepted measurements.

## 8. Datasets, benchmark assets and tooling

- Oracle datasets: `~/fluxaeros-data/phase2_oracle_data/` (9.5 GiB total).
- MLA assets and scripts: `~/fluxaeros-data/betelgeuse-v0.8-mla/`.
- Primary checkpoints: `~/Models/Inkling-2-Mini/` (19 GiB safetensors, tokenizer, route profiles),
  `~/Models/Inkling-2-Mini-dspark/mtp.safetensors`.
- Multimodal projector: `~/Models/mmproj-Qwen3.8-27B-BF16.gguf`; GGUF models under `~/Models`.
- Benchmarks in tree: `tools/inkling2/benchmarks/{learned-routing-oracle,dspark-*,mla-v2,
  phase-aware-residency,scale-8k-16k-262k,hardware-ceiling,v0.8.0-release-validation}`.
- Release packaging: `scripts/release/`, `.github/workflows/betelgeuse-{build,test,package,release,
  windows-cuda-probe}.yml`.
- Windows workflows are preserved in `.github/workflows/`, including
  `build-cuda-windows.yml`, `build-msys.yml`, `betelgeuse-windows-cuda-probe.yml` and the
  release/installer scripts for PowerShell.

Cleanup proposals and the completed deletion record are tracked in `CLEANUP-MANIFEST.md`.
The migration itself deleted nothing; after explicit user approval, 96.31 GiB of old repository,
worktree and redundant model data was reclaimed. The `~/Betelgeuse/build` tree and `~/.cache/ccache`
were preserved for incremental builds.

## 9. Migration validation

A fresh build directory used the release configuration: Release, CUDA 13.3, SM86, CUDA
FlashAttention and graphs, `GGML_NATIVE=ON`, native Inkling engine, server, tests and no UI.
`bel-server`, `bel-cli`, `bel-monitor` and `bel-inkling2` were produced and reported version
0.9.0. The configured RPATH is `$ORIGIN/../lib`; release packaging places shared libraries in the
archive `lib/` directory. No build output depends on the old repository.

Short smoke tests with 8-16 generated tokens covered:

- native generation and oracle-enabled generation;
- native tool calling, sampling parameters and streaming;
- low-bit DSpark with batched verification and the oracle;
- mixed MLA (dense latent, rank-512 FP8) without a populated 262K prefill;
- GGUF structured output, sampling, tool calling, streaming and image input with the projector;
- dashboard HTML, `GET /betelgeuse/telemetry` and `bel-monitor --once`.

Checkpoint restoration was verified by capturing a 2,126-token MLA prompt state with the migrated
binaries and restoring it in a second server process (97 MiB, 0.167 s, identical logits hash
`0e55f00b42d51087`). The older `mla-4k-state.ink2` fixture from the v0.8.0 smoke run is preserved
but is not loadable by v0.9.0 because the state header includes model/latent file identity and
configuration fields that changed between those builds. The populated 262K MLA checkpoint was not
modified or re-run.

A small DFlash GGUF could not be used for API smoke tests because it requires `ctx_other`; the
Qwen3.8-27B Q2_K_XL GGUF plus projector was used instead.

## Shared release backlog (Astra, 2026-12-23)

These are future release requirements for Glimmer and NemoChonk, not implementations or release claims in [N09](research/nemochonk/N09.md).

### Continuum: universal persistent KV and prefix cache

- Use `$XDG_CACHE_HOME/betelgeuse/continuum` on Linux, falling back to `~/.cache/betelgeuse/continuum`. Use `%LOCALAPPDATA%\Betelgeuse\Cache\Continuum` on Windows.
- Enforce a global maximum of 10 GB physical disk allocation across all models and sessions, including staging and metadata, with global eviction and at most seven days of retention.
- Use content-addressed, session-independent prefix reuse. After an edit reuse only the unchanged prefix. Restore automatically after process restart, reboot or unexpected termination.
- Write periodic asynchronous checkpoints with atomic manifests, checksums and crash recovery. Ignore incomplete, corrupt, incompatible or invalidated states. Fingerprint model, tokenizer, adapters, KV format and execution compatibility.
- Preserve exact positions and attention state, including BasinKV, sliding windows and recurrent state where applicable. Test restart, truncation, invalidation and edited conversations against recomputation. Benchmark restore latency against prefill from scratch.
- Private per-user permissions, no raw prompt logging by default, user controls to disable and clear the cache.

### On-demand GPU vision residency

For Glimmer and NemoChonk, temporarily move enough language weights or expert slots out of VRAM to load the vision encoder and projector. Process images on GPU whenever feasible, retain embeddings, unload both components and restore normal language-model execution even after failures. Measure image encoding latency, migration overhead, peak VRAM and output parity.

### Platform and integration

Track native Windows inference, long-context KV architecture, dynamic LoRA and stable production server and CLI integration. Include adapter changes in Continuum invalidation and exercise both products on Linux and Windows.
