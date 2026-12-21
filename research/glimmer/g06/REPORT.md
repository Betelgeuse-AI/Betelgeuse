# G06: populated 1,048,576-token Glimmer inference and release audit

Local branch `research/glimmer-g06`, based on `research/glimmer-g05` at `586f8b369`. All G06 changes stay inside `scripts/glimmer/g06/` and `research/glimmer/g06/`. No model weights, production server/CLI edits, or remote push. Previous checkpoints (`research/glimmer-g05` @ `586f8b369`, `research/glimmer-g04` @ `6295284f0`, `research/glimmer-g03` @ `96a67d094`, `g02-e`..`g01`, `research/nemochonk-n01` @ `1a1c08296`, `feat/nemochonk-nano` @ `2c001ea98`) remain intact.

Hardware: RTX 3060 12 GiB SM86 (`11,909 MiB` VRAM, ~366 GB/s), i5-12400 (6C/12T, AVX2), 16 GiB single-channel DDR4 (`MemTotal: 15,772 MiB`), BasinKV external repo `~/basinkv` @ `b57cbb9`. Target GGUF: `~/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf` (bit-exact `MT12` all-417 PMF, `3.619299 bpw`). Drafts: `~/.cache/glimmer-g05/{43224,mix}.gguf`.

## Summary

G06 executed and verified a continuous populated **`1,048,576`-token `INT8` BasinKV** run with **`43224` GPU DFlash-2**, `G05_GATE_SPILL=1`, `DMA4`, `arena=9625 MiB`, and **`G06_ASYNC_BASIN=1`**.

- **3/3 multi-needle exact hits at `1,048,576`** (`key_alpha=724913` @ 10%, `key_beta=391847` @ 50%, `key_gamma=608251` @ 90%), all `19/19` exact `da2` vs `base` to `<|eot|>`, plus `math` spontaneously recalled all three passkeys twice (`128/128` exact). Total `441/441` exact at `1,048,576`.
- **Scaling retention (`4K -> 1,048,576`, 256x context)**: incremental prefill `762.67 -> 720.26 pp/s` (**`94.4%`**), `base` aggregate `11.767 -> 11.601 tok/s` (**`98.6%`**), `verify_ms/rd` `86.79 -> 88.32 ms/rd` (**`98.3%`**), `total_ms/rd` `99.20 -> 104.85 ms/rd` (**`94.6%`**).
- **Memory headroom held flat across `4K..1M`**: `free_min_mib = 246.94 MiB` at every checkpoint (zero VRAM drift), `sampled_gpu_peak_mib = 12,041.06 MiB`, `rss_hwm_mib = 10,626.32 MiB`, `anon_peak_mib = 732.91 MiB`, `available_min_mib = 4,211.07 MiB` (`1.65 GiB` above the 2.5 GiB guard).
- **Key G06 changes**: `G05_GATE_SPILL=1` + `DMA4` (`spill=156`, 0 `ffn_down`) cut pinned RAM by `643.9 MiB` (`1,827.38` vs `2,471.28 MiB`) and lowered 128K `verify_ms/rd` from G05's `132.49 ms/rd` (`DMA1`) to **`86.96 ms/rd` (`1.52x` faster)**; **`G06_ASYNC_BASIN=1`** skipped eager `pool.sync_background()` at decode `finish()` (protected by `wait_layer_ready` on every layer entry), cutting `basin_ms/rd` from `2.32-2.47` to `0.14-0.37 ms/rd` and boosting `base` `+2.6%` and `da2` 3-dom agg `+4.5%` at 128K (`qa` `+19.9%`).
- **Unmet targets & caveats**: synthetic filler induced lower `math`/`qa` commit lengths than short prompts (`53.08 tok/s` 3-dom `da2` agg at `1M` vs `106.12 tok/s` short-context control; `code` held `123.2-159.5 tok/s` through `524K` and `92.05 tok/s` at `1M` `tg=128`); `inc_pp` was `720-763 pp/s` (`886.62 pp/s` on `mix:512` at 128K), below `1,500 pp/s`; `ordinary` no-draft was `15.908 tok/s` (no BasinKV); and intermediate checkpoints plus `prose` `pos=86` still show `batch=1` vs `batch>1` FP drift mismatches. **Universal speculative equivalence is not established.**

## Phase A: 1M INT8 BasinKV memory audit and preflights

Audited `~/basinkv/integrations/llamacpp/oasiskv_ggml_cuda.cu` for `M = 65,560 > 65535`: `host_kv_bytes` and `sphere_packed_bytes` use `size_t`, and `M` maps to `gridDim.x` (while `H_kv = 2` maps to `gridDim.y`). Safe for `n_ctx = 1,048,960`.

`basin_est` (`capacity=1,048,960`, `INT8`, `sphere4`, `hot=8192`, `13` layers, `max_blocks=65,560`): `gpu_hot_mib=104.00`, `gpu_index_mib=117.04`, `gpu_meta_mib=7.63`, `gpu_total_mib=228.67`, `host_pinned_mib=6,866.51` (at `1,048,960`; `full_1m_43224.txt` used `max_blocks=65,556`, `host_pinned_mib=6,866.09`, `gpu_total_mib=228.66`).

Raw log: `preflight_1m.txt`.

| Profile (`draft:ubatch:spill:gate_spill:dma`) | `arena` MiB | `pinned` MiB | `stage` MiB | `free_min` MiB | `rss_hwm` MiB | `avail_min` MiB | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `mix:512:156:1:4` | `9697.8` | `1827.38` | `47.49` | `238.94` | `10438.17` | `4258.81` | `PREFLIGHT_OK` |
| `mix:768:156:1:4` | `9697.8` | `1827.38` | `47.49` | `84.94` | `8773.38` | `4470.68` | disqualified (`<128 MiB`) |
| `mix:1536:126:0:1` | `9059.8` | `2471.28` | `57.56` | `250.94` | `10648.07` | `3844.19` | `PREFLIGHT_OK` |
| `43224:512:156:1:4` | `9697.8` | `1827.38` | `47.49` | `22.94` | `10651.37` | `4477.45` | disqualified (`<128 MiB`) |
| `43224:256:156:1:4` (selected for 1M) | `9625.0` | `1827.38` | `47.49` | **`246.94`** | `10626.32` | **`4211.07`** | **Full 1M passed** |

Note: `43224:256:156:1:4` values in the final row come from `full_1m_43224.txt` (tightening `arena` from `9697.8` to `9625.0 MiB` reclaimed `72.8 MiB` slack; `tgt_swa_mib` snapshot grew `22.01 -> 33.96 MiB`, `dft_swa_mib` stayed `11.30 MiB`).

## Phase B-E: populated `4K -> 1,048,576` scaling (`INT8`, `ASYNC_BASIN=1`)

Single continuous prefill with exact prefix snapshot/restore (`llama_state_seq_get_data`/`set_data` on target SWA + draft SWA and `g6basin.truncate(prefix_len)`). Profile: `43224`, `ubatch=256`, `spill=156`, `gate_spill=1`, `DMA4`, `arena=9625.0 MiB`, `INT8` BasinKV, `sphere4`, `G05_GPU_PICK=1`, `G04_ADAPT_THRESH=0.25`, `G06_ASYNC_BASIN=1`, `G06_MULTI_NEEDLE=1`. `tg=64` for `4K..524K`, `tg=128` for `1,048,576`. Raw logs: `full_1m_43224.txt`, `inc_pp_1m.txt`.

Note: `pp_tps` inside `task=` lines during `G06_CKPTS` divides total `pp` by suffix-only prefill time and is meaningless; use `inc_pp chunk_tps` and `seg_tps` below.

| Context | `inc_pp` chunk pp/s | `seg_tps` pp/s | `base` agg tok/s | `code da2` tok/s (com, ex) | `math da2` tok/s (com, ex) | `qa da2` tok/s (com, ex) | 3-dom `da2` agg tok/s (com) | `ver/rd` ms | `dft/rd` ms | `bsn/rd` ms | `tot/rd` ms |
|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|
| `4,096` | `762.67` | `762.66` | `11.767` | `128.260` (12.80, 64/64) | `53.964` (5.33, 64/64) | `32.234` (3.20, 64/64) | `52.309` (5.19) | `86.79` | `12.08` | `0.33` | `99.20` |
| `32,768` | `753.59` | `756.02` | `11.793` | `159.493` (16.00, 64/64) | `63.977` (6.40, 64/64) | `34.489` (3.37, 5/64) | `58.944` (5.82) | `86.09` | `12.25` | `0.36` | `98.71` |
| `65,536` | `750.39` | `752.04` | `11.785` | `159.017` (16.00, 64/64) | `54.128` (5.33, 45/64) | `24.096` (2.37, 5/64) | `45.273` (4.47) | `86.03` | `12.28` | `0.30` | `98.63` |
| `131,072` | `746.40` | `749.19` | `11.775` | `125.540` (12.80, 64/64) | `39.994` (4.00, 46/61) | `58.507` (5.82, 64/64) | `59.927` (6.00) | `86.96` | `12.79` | `0.37` | `100.12` |
| `262,144` | `743.42` | `744.89` | `11.776` | `124.745` (12.80, 64/64) | `42.827` (4.27, 62/64) | `63.549` (6.40, 64/64) | `63.691` (6.40) | `86.61` | `13.48` | `0.39` | `100.49` |
| `524,288` | `727.67` | `735.27` | `11.723` | `123.237` (12.80, 64/64) | `48.572` (4.92, 38/64) | `62.878` (6.40, 64/64) | `67.255` (6.86) | `86.66` | `14.89` | `0.41` | `101.96` |
| `1,048,576` (`tg=128`) | `720.26` | `724.31` | `11.601` | `92.048` (9.85, 128/128) | `35.032` (3.66, 128/128) | `58.437` (6.10, 128/128) | `53.077` (5.57) | `88.32` | `16.17` | `0.35` | `104.85` |

### 1,048,576 multi-needle retrieval

- `key_alpha` (10% / ~104K): `724913.<|eom|><|start|>assistant to=user<|message|>Passkey alpha is 724913.<|eot|>` (`base=11.684`, `da2=36.948 tok/s`, `19/19` exact).
- `key_beta` (50% / ~524K): `391847.<|eom|><|start|>assistant to=user<|message|>Passkey beta is 391847.<|eot|>` (`base=11.702`, `da2=36.785 tok/s`, `19/19` exact).
- `key_gamma` (90% / ~944K): `608251.<|eom|><|start|>assistant to=user<|message|>Passkey gamma is 608251.<|eot|>` (`base=11.724`, `da2=46.136 tok/s`, `19/19` exact).
- Bonus: `math` at `1,048,576` solved `3x + 7 = 28 -> x = 7` and spontaneously recalled `724913`, `391847`, `608251` twice in order (`128/128` exact).

Why `qa`/`math` commit rates differ from short-context prompts: synthetic `Record 0..N` filler pushes the model into meta-commentary after `Paris` / `x = 7`, whereas structured `code` held `12.80-16.00` commits/round through `524K` (`123.2-159.5 tok/s`); at `1M` `tg=128`, `code` repeated a second binary search (`9.85` com/rd, `92.05 tok/s`).

## Controls, ablations, and `128K` comparisons

Same-binary controls (`short_43224.txt`, `ordinary.txt`, `b128k_i8_sync.txt`, `b128k_w4.txt`, `b128k_mix512.txt`):

| Run | Draft / ubatch / Basin | `seg_tps` pp/s | `base` 3-dom tok/s | `da2` 3-dom tok/s (com) | `ver/rd` ms | `dft/rd` ms | `bsn/rd` ms | `tot/rd` ms | `free_min` MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Short control (`pp=128, tg=64`) | `43224` / `128` / off | n/a | `15.065` | **`106.123`** (9.60) | `78.61` | `11.85` | `0.00` | `90.46` | `164.94` |
| Ordinary (`pp=2048, tg=64`) | none / `512` / off | `967.07` | **`15.908`** | n/a | `62.86` | `0.00` | `0.00` | `62.86` | `280.94` |
| `128K` `INT8` sync (`ASYNC=0`) | `43224` / `256` / `INT8` | `737.72` | `11.482` | `57.362` (5.82) | `86.62` | `12.34` | `2.47` | `101.43` | `388.94` |
| `128K` `INT8` async (`ASYNC=1`) | `43224` / `256` / `INT8` | `749.19` | `11.775` | **`59.927`** (6.00) | `86.96` | `12.79` | **`0.37`** | `100.12` | `246.94`* |
| `128K` `WHT4` async (`ASYNC=1`) | `43224` / `256` / `WHT4` | `746.78` | `11.782` | `56.337` (5.65) | `86.65` | `13.22` | `0.36` | `100.24` | `390.94` |
| `128K` `mix:512` async (`ASYNC=1`) | `mix` / `512` / `INT8` | **`886.62`** | `11.770` | `59.398` (6.00) | `86.53` | `14.11` | `0.37` | `101.01` | `452.94` |

`*` `128K` `INT8` async row comes from the `1M`-allocated run (`capacity=1,048,960`); `sync`, `WHT4`, and `mix:512` allocated `128K` only (`host_pinned=443.08 MiB` for `WHT4`, `860.09 MiB` for `INT8` `128K`).

- **Short-context `short_43224.txt` per task (`da2`)**: `code 135.022`, `math 91.233`, `qa 100.990`, `prose 26.249` (`256/256` exact!).
- **`128K` `WHT4` vs `INT8` (`b128k_w4.txt`)**: `WHT4` matched `64/64` on `code/math/qa` and hit all 3 needles (`key_alpha` emitted commentary after `724913.`, `beta`/`gamma` hit `<|eot|>` `19/19`), with slightly lower 3-dom `da2` agg (`56.337` vs `59.927 tok/s`) and lower `qa` (`53.121` vs `58.507`).
- **`mix:512` (`b128k_mix512.txt`)**: `seg_tps = 886.62 pp/s` (`+18.3%` over `ubatch=256`), `192/192` exact (`code 124.888`, `math 42.309`, `qa 53.012 tok/s`), `free_min = 452.94 MiB`, `available_min = 10,300.68 MiB`. Strong candidate for a future `1M` `mix:512` run.
- **Phase D scaling diagnosis**: even with `G06_ASYNC_BASIN=1`, `dft/rd` grew `+4.09 ms/rd` from `4K` to `1M` (`12.08 -> 16.17 ms/rd`) because `topk_delta_select_evict_rebind_kernel` in `~/basinkv/integrations/llamacpp/oasiskv_ggml_cuda.cu:1505` launches `grid = H_kv = 2` blocks of 256 threads scanning up to `M = 65,560` blocks, leaving 26 of 28 SMs idle on RTX 3060.

## Phase F: correctness and release readiness

- **Prose divergence (`prose_debug.txt`)**: `43224, pp=128, tg=128, GPU_PICK=0` gave `prefix=86`. At `pos=84` `base` top `41104:16.707214` vs `da2 16.586525`; at `pos=86` `base` chose `4089:13.178710` over `21853:12.859593` (`+0.319`), while `da2` (`batch=8`) chose `21853:12.997794` over `4089:12.663004` (`-0.335`), a **`0.654` logit shift**. This reflects cumulative `batch=1` vs `batch>1` FP/kernel drift, not a `1e-7` tie or a `ZipVerify`-only bug.
- **Intermediate checkpoint mismatches (`full_1m_43224.txt`)**: `code` matched `512/512` across all `4K..1M` checkpoints, and `1M` matched `441/441` (`code`, `math`, `qa`, `key_alpha/beta/gamma`). However `qa` diverged at `32K` (`5/64`) and `64K` (`5/64`), and `math` diverged at `64K` (`45/64`), `128K` (`46/61`), `262K` (`62/64`), and `524K` (`38/64`). Same cause class (`batch=1` vs `batch>1` FP drift amplified on ambiguous filler continuations).
- **SWA boundary and repeated requests (`swa_boundary.txt`)**: `pp=2040, tg=32` (crossing `2048` sliding window) across `code,math,qa,code` passed **`128/128` exact**; repeated `code` hit `158.266` then `158.852 tok/s` (`commit=16.000` both times, `free_min=412.94 MiB`, `available_min=11,270.39 MiB`).
- **Production diff guard**: `git diff --stat e537397ef..586f8b369 -- src/ ggml/ include/ common/ tools/` covers 10 files (`+146/-8`), strictly gated behind `0x47303243` (`MT12`) and `0x47303342` (`BasinKV`). `tools/server/` has zero integration.
- **Non-Glimmer check (`test_llama_archs.txt`)**: `build-glimmer/bin/test-llama-archs` passed `qwen3next`, `qwen3vl`, `qwen3vlmoe`, `qwen35`, `qwen35moe`, `clover_moe`, and `qwen4exp` on `CUDA0` and `CPU`, and aborted (`rc=134`) on `qwen4exp` `Meta` at `ggml/src/ggml-backend-meta.cpp:742` (file untouched by Glimmer; last commit `1189d5819`).

### Release blockers (ranked)

1. **No production `bel-server` / `bel-cli` integration**: `MT12`, `DMA4`, `ZipVerify`, `BasinKV`, and `DFlash-2` only live in the standalone research harness (`scripts/glimmer/g06/run.cu`).
2. **External `~/basinkv` dependency**: not vendored or built cleanly from CMake.
3. **CUDA graphs disabled**: `GGML_CUDA_DISABLE_GRAPHS=1` required because host-driven `DMA4` ring and BasinKV callbacks are not graph-safe.
4. **Non-exact `batch=1` vs `batch>1` numerics**: `prose` `pos=86` (`0.654` logit shift) and intermediate `math`/`qa` filler mismatches prevent claiming universal speculative equivalence.
5. **Prefill throughput gap**: `720-763 pp/s` (`43224:256`), `886.62 pp/s` (`mix:512`), `1,003-1,028 pp/s` (`G05` `mix:1536`) remain below the `1,500 pp/s` target.
6. **Ordinary decode & BasinKV `128K+` gap**: `15.908 tok/s` no-draft (no BasinKV); `11.60-11.79 tok/s` with draft resident + BasinKV. Ordinary `BasinKV` `128K` and `mix:1536` `128K` controls were canceled during urgent wrap-up.
7. **2-CTA BasinKV selector scaling**: `topk_delta_select_evict_rebind_kernel` (`grid = H_kv = 2`) leaves 26/28 SMs idle and adds `+4.09 ms/rd` between `4K` and `1M`.

## Reproduce

```bash
bash scripts/glimmer/g06/build.sh
M=$HOME/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf
W=$HOME/.cache/glimmer-g05

# Full 4K -> 1,048,576 populated INT8 BasinKV scaling + 3-needle retrieval (~27 min)
G06_ASYNC_BASIN=1 G05_GATE_SPILL=1 G04_ARENA_MIB=9625 G03_BASIN=8 G05_GPU_PICK=1 \
G04_WARM_DF=1 G04_DRAFT_KV=q4_0 G04_DMA_SLOTS=4 G04_ADAPT_THRESH=0.25 \
G06_MULTI_NEEDLE=1 G06_CKPTS=4096,32768,65536,131072,262144,524288,1048576 \
G06_FINAL_TASKS=code,math,qa,key_alpha,key_beta,key_gamma G06_FINAL_TG=128 \
python3 scripts/glimmer/g03/measure.py /tmp/g06/run "$M" "$W/43224.gguf" \
    1048576 64 code,math,qa base,da2 156 256 6

# Balanced 128K mix:512 control (~2.5 min)
G06_ASYNC_BASIN=1 G05_GATE_SPILL=1 G04_ARENA_MIB=9625 G03_BASIN=8 G05_GPU_PICK=1 \
G04_WARM_DF=1 G04_DRAFT_KV=q4_0 G04_DMA_SLOTS=4 G04_ADAPT_THRESH=0.25 \
G06_MULTI_NEEDLE=1 G06_CKPTS=131072 \
python3 scripts/glimmer/g03/measure.py /tmp/g06/run "$M" "$W/mix.gguf" \
    131072 64 code,math,qa base,da2 156 512 6
```

Raw logs in `research/glimmer/g06/`: `preflight_1m.txt`, `full_1m_43224.txt`, `inc_pp_1m.txt`, `b128k_i8_sync.txt`, `b128k_w4.txt`, `b128k_mix512.txt`, `short_43224.txt`, `ordinary.txt`, `prose_debug.txt`, `swa_boundary.txt`, `test_llama_archs.txt`.
