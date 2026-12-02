# Betelgeuse cleanup manifest

Status: COMPLETED. The user approved deletion of all proposed paths on 2026-12-02.
Date: 2026-12-02.
Space reclaimed by deletion: 103,408,746,804 bytes (96.31 GiB logical file size).

This manifest was generated after a successful migration to `/home/zyxciss/Betelgeuse`.
The migration backup is `/home/zyxciss/fluxaeros-data/betelgeuse-migration-backup-2026-12-02/`
(about 1.5 GiB) and was retained as a recovery copy, including patches and untracked work from
three additional worktrees found during the final check.

Preserved for fast incremental builds:
- `/home/zyxciss/Betelgeuse/build/` (313 MiB) - CMake build tree, intact.
- `/home/zyxciss/.cache/ccache/` (2.7 GiB, 20 GiB limit) - compiler cache, intact.
No ccache content or Betelgeuse build output was removed.

## A. Old development repository

| Proposed path | Size | Notes |
| --- | ---: | --- |
| `/home/zyxciss/llama.cpp/` | 65.0 GiB | entire old repository, including Git dir, source and all local build directories |

Breakdown of the old repository:

| Proposed path | Size | Notes |
| --- | ---: | --- |
| `/home/zyxciss/llama.cpp/.git/` | 822 MiB | fully backed up as `old-git-dir-full` plus `all-refs.bundle` |
| `/home/zyxciss/llama.cpp/build-inkling-probe/` | 60.0 GiB | see derived artifacts below; unique scripts/logs/states already copied to the backup |
| `/home/zyxciss/llama.cpp/build/` | 3.1 GiB | superseded local build |
| `/home/zyxciss/llama.cpp/build-v1/` | 319 MiB | superseded local build |
| `/home/zyxciss/llama.cpp/build-v0.8.0/` | 351 MiB | superseded local build |
| `/home/zyxciss/llama.cpp/build-selective-expert-staging/` | 8 MiB | superseded local build |
| remaining checked-out source and docs | about 2.0 GiB | all committed content is in the new repository |

Derived artifacts inside `build-inkling-probe/` that can be regenerated from
`~/Models/Inkling-2-Mini/model-00001-of-00001.safetensors`:

| Proposed path | Size |
| --- | ---: |
| `/home/zyxciss/llama.cpp/build-inkling-probe/marlin-full/` | 14.60 GiB |
| `/home/zyxciss/llama.cpp/build-inkling-probe/layer-*.marlin` | 1.51 GiB |
| `/home/zyxciss/llama.cpp/build-inkling-probe/inkling-mini-nvfp4.gguf` | 21.33 GiB |
| `/home/zyxciss/llama.cpp/build-inkling-probe/inkling-mini-nvfp4-q8tail.gguf` | 17.78 GiB |

Preserve inside that directory until explicitly retired: `*.state` files, `*.log`, `*.csv`,
`*.json`, `*.f32` and the `betelgeuse-inkling/` source snapshot. A copy of all top-level files
under 5 MiB is in the migration backup.

## B. Redundant linked worktrees

These worktrees are registered in the old repository Git directory. The new repository does not
use them and has no worktree metadata. Delete only after the user approves.

| Proposed path | Size | Branch / state |
| --- | ---: | --- |
| `/home/zyxciss/fluxaeros-data/betelgeuse-v0.8-main-integration/` | 553 MiB | source worktree, branch `feat/betelgeuse-v0.9.0`; history preserved in new repo |
| `/home/zyxciss/fluxaeros-data/betelgeuse-v0.7.0-release/` | 487 MiB | `betelgeuse-v6.1` |
| `/home/zyxciss/fluxaeros-data/betelgeuse-v6.1-integration-2026-11-26/` | 487 MiB | detached, historical integration |
| `/home/zyxciss/fluxaeros-data/betelgeuse-v6.2/` | 186 MiB | `betelgeuse-v6.2` |
| `/home/zyxciss/fluxaeros-data/feat-intel-igpu-experts/` | 193 MiB | `feat/intel-igpu-experts` |
| `/home/zyxciss/fluxaeros-data/selective-expert-staging/` | 195 MiB | `feat/selective-expert-staging` |
| `/home/zyxciss/fluxaeros-data/llama_v1_official/` | 481 MiB | detached, historical |
| `/home/zyxciss/WORK/inkling-native-gguf/` | 515 MiB | `feat/inkling-native-gguf`, GGUF research |
| `/home/zyxciss/hotstore-bench/` | 354 MiB | detached, benchmark snapshot |
| `/home/zyxciss/wt-gpu/`, `/home/zyxciss/wt-io/`, `/tmp/llama-*` | prunable | stale worktree entries only |

Subtotal of populated worktrees: about 3.4 GiB.

## C. Redundant model files

| Proposed path | Size | Dependency check |
| --- | ---: | --- |
| `/home/zyxciss/Models/Inkling-2-Mini-FP8/` | 0.46 GiB | Contains symlinks to the primary model. Delete with plain `rm -rf`; do not follow symlinks. Historical FP8/INT4 draft variants are regenerable via `tools/inkling2/benchmarks/dspark-2026-11-23/quantize-mtp.py`. |
| `/home/zyxciss/Models/Inkling-2-Mini-Quantized/` | 0.45 GiB | Default output of `quantize-mtp.py`; regenerable. |
| `/home/zyxciss/Models/Inkling-2-Mini-UD-IQ4_XS-repro/` | 25.33 GiB | Referenced by `feat/inkling-native-gguf` docs and comparison scripts. Delete only after that research branch is retired or its docs are updated. Includes a 10.68 GiB `.nvfp4.repack` derivative. |

Subtotal of removal candidates: about 26.24 GiB.

## D. Assets that must NOT be deleted

- `/home/zyxciss/Models/Inkling-2-Mini/` - primary checkpoint, tokenizer, chat template, route profiles.
- `/home/zyxciss/Models/Inkling-2-Mini-dspark/mtp.safetensors` - low-bit DSpark primary draft.
- `/home/zyxciss/Models/mmproj-Qwen3.8-27B-BF16.gguf` - multimodal projector.
- `/home/zyxciss/fluxaeros-data/phase2_oracle_data/` - 250K oracle dataset, newer shards and all exported oracle weights.
- `/home/zyxciss/fluxaeros-data/betelgeuse-v0.8-mla/assets/` - latent bases, calibration matrices, prompts and routes.
- `/home/zyxciss/fluxaeros-data/betelgeuse-v0.8-mla/checkpoints/server-mixed-r512-fp8.ink2` - populated 262K MLA checkpoint.
- `/home/zyxciss/fluxaeros-data/betelgeuse-v0.8-main-validation/smoke-results/mla-4k-state.ink2` - short restore fixture.
- `/home/zyxciss/fluxaeros-data/betelgeuse-migration-backup-2026-12-02/` - full migration backup.

## E. Reclaimable space summary

| Group | Reclaimable |
| --- | ---: |
| Old repository, including all local build caches | 65.0 GiB |
| Redundant linked worktrees | 3.4 GiB |
| Redundant model directories | 26.2 GiB |
| Total proposed | about 94.6 GiB |

No symlink from a kept asset points into a proposed deletion path except the two aliases inside
`Inkling-2-Mini-FP8/`, which point back to the primary `Inkling-2-Mini/` model. No hardlinks were
found between the primary model and the removal candidates (all relevant link counts were 1).

## F. Deletion record

The user approved deletion on 2026-12-02. The following paths were removed with `rm -rf`:

- `/home/zyxciss/llama.cpp/` (66.37 GiB)
- the redundant worktrees listed in section B, including the integration source worktree and
  `wt-bisect` (total about 3.5 GiB)
- `/home/zyxciss/Models/Inkling-2-Mini-FP8/` (0.46 GiB)
- `/home/zyxciss/Models/Inkling-2-Mini-Quantized/` (0.45 GiB)
- `/home/zyxciss/Models/Inkling-2-Mini-UD-IQ4_XS-repro/` (25.33 GiB)

Total reclaimed: 96.31 GiB logical file size. The measured plan is in
`/tmp/opencode/deletion-plan.json` and the exact deletion command used that list.

Before deletion, uncommitted work in `betelgeuse-v6.1-integration-2026-11-26`, `hotstore-bench`
and `wt-bisect` was copied to
`/home/zyxciss/fluxaeros-data/betelgeuse-migration-backup-2026-12-02/pre-deletion-worktrees/`.

The primary checkpoints, projector, oracle data, MLA assets, populated 262K MLA checkpoint,
migration backup, `~/Betelgeuse/build` and `~/.cache/ccache` were all verified present after
deletion.
