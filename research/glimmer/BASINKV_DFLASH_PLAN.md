# Muse Glimmer 1.5 - BasinKV & DFlash-2 Integration Plan

## Phase 5 - BasinKV Integration (Exact Verified Paths)

Muse Glimmer 1.5 text decoder geometry matches BasinKV's ideal regime:
- **39 SWA-2048 layers** (RoPE `theta=500000`): fixed **`78.00 MiB`** FP16 KV total regardless of context length. Leave untouched inside `llama_kv_cache_iswa::kv_swa`.
- **13 global NoPE layers** (indices `3,7,11,...,51`, `rope_theta=0`, `H_q=32`, `H_kv=2`, `D=128`): route through `llama_kv_cache_iswa::kv_base`.

Why upstream `~/basinkv` (`b57cbb9`) is the right base instead of Betelgeuse's `tools/qsa-host/`:
- `tools/qsa-host/qsa-host-store.{h,cu}` is hard-gated to `LLM_ARCH_QWEN4EXP` (`D=256`, `pool=4`, `top_k=2048`, `indexer_n_head=4`, `n_swa=0`, `Q4_0`/`NVFP4` only, no `INT8`/`WHT-INT4`, no `state_io`).
- `~/basinkv/integrations/llamacpp/oasiskv_ggml.{h,cu}` already supports:
  - `llama_kv_cache_iswa` (only `kv_base` attaches; `kv_swa` stays native).
  - `D = 128`, `rope_dim = 0` (pure NoPE), `H_q = 32`, `H_kv = 2`, `quest_alpha = 0.25f`.
  - Both `OasisHostQuantMode::INT8` (`6,812 MiB` @ 1M) and `OasisHostQuantMode::WHT_INT4` (`3,536 MiB` = `3.45 GiB` @ 1M).
  - Both `OasisIndexMode::QUEST_INT8` (`429 MiB` @ 1M, `B=16`) and `OasisIndexMode::SPHERE_INT4` (`117 MiB` @ 1M, `B=16`).
  - Unmodified `ggml_flash_attn_ext` with fixed `W * B` hot slab (`96 MiB` GPU hot pool keeps VRAM constant from 2K to 1M!).

Exact 1M RAM budget check (`MemTotal = 15.40 GiB`, reserve `2.5 GiB` OS headroom -> `12.9 GiB` usable):
- `token_embd.weight` (`CPU_Mapped`): `0.646 GiB`
- `13` global layers @ `1,048,576` tokens:
  - `FP16`: `13.00 GiB` (does NOT fit with OS headroom + model!)
  - `Q8_0`: `6.91 GiB` (fits alongside `embed_tokens` + up to ~6 CPU layers = `1.4 GiB`, total `8.96 GiB`)
  - Native QAT `fractional_q4` gs=32 (`(q + off) * scale`): **`4.06 GiB`** (`4,160 MiB`)
  - BasinKV `WHT_INT4`: **`3.45 GiB`** (`3,536 MiB`) + `117 MiB` GPU `SphereIndex INT4` (`total RAM = 4.10 GiB` incl. `embed_tokens`)
- **Result**: Complete 1M KV state **FITS in 16 GB RAM** with >= `4-8 GiB` headroom. Zero truncation or SSD KV paging needed!

Required integration steps (follow-up assignment):
1. Vendor `~/basinkv/integrations/llamacpp/oasiskv_ggml.{h,cu}` (and `oasiskv_gpu_compat.cuh`) behind `-DLLAMA_BASINKV=ON`, attaching only `kv_base` inside `llama_kv_cache_iswa` when `model.arch == LLM_ARCH_MUSE_GLIMMER` (and optionally other ISWA models).
2. Hook `build_attn_inp_kv_iswa` (`src/llama-graph.cpp`) and `src/models/muse-glimmer.cpp` (lines 114-116) to emit the fixed `[W*B, mask_n_q_pad, 1, 1]` mask and call `append_decode_token_f32` / `submit_lookahead_f32` around `ggml_flash_attn_ext`.
3. Add speculative rollback (`truncate_slot` already exists in `OasisGgmlPool`) triggered by `llama_kv_cache_iswa::seq_rm(seq_id, p0, -1)` and unit-test rollback across `B=16` block boundaries.
4. Quality-test BasinKV `WHT_INT4` + `SphereIndex INT4` vs exact `Q4_0`/`Q8_0` KV on multi-needle retrieval at `16K`, `64K`, `256K`, `512K`, `1M` (document any approximate top-k recall deltas explicitly).

## Phase 6 - DFlash-2 & Adaptive Speculative Decoding Plan

Current status:
- **Blocker**: No Muse Glimmer 1.5 DFlash-2 draft checkpoint is downloaded locally under `~/Models/`. (Only `Qwen4-35B-A3B-Dflash2` and `Inkling-2-Mini-dspark` exist locally; incompatible target geometry.)
- Per model card (`~/Models/Muse-Glimmer-1.5-30B-INT4/README.md`), the official drafter is **DFlash-2 (~2.8B, 5 layers, QAT W4A16 INT4 gs=256, no activation or KV quant)** -> **`~1.45 GiB` VRAM**!
- **Residency interaction**: On a 12 GiB RTX 3060, putting both target (`10.70 GiB` with offset-conditioned rANS) and DFlash-2 drafter (`1.45 GiB`) simultaneously in VRAM totals `~12.15 GiB` (`+0.5 GiB` over `11.63 GiB` usable!). So either:
  - Compress the DFlash-2 drafter too (`~1.25 GiB` at `~3.5 bpw`, marginal unless target reaches `~3.35 bpw` -> `10.55 GiB` + `1.25 GiB` = `11.8 GiB`, still tight), OR
  - Keep 1-2 drafter layers / draft weights partially on RAM/CPU-pinned or keep per-group conditional rANS target (`~10.4 GiB`) + draft (`~1.2 GiB`).

Existing reusable Betelgeuse infrastructure:
- `conversion/muse_glimmer.py:136`: `MuseGlimmerAssistantModel` already converts Glimmer DFlash assistants to `gguf.MODEL_ARCH.DFLASH` (`--target-model-dir`, keeps NEOX RoPE, exports `block_size`, `target_layer_ids + 1`, `mask_token_id`). Update it for Glimmer 1.5 nested `text_config` and `FQ4_G256` weights.
- `src/models/muse-glimmer.cpp:81`: already exposes `res->t_layer_inp[il]` for aux hidden-state capture!
- `src/models/dflash.cpp`, `src/models/dflash2.cpp`, `common/speculative.cpp` (`draft-dflash`, `draft-dflash2`): already implemented.
- **Adaptive controller**: `dflash2_adaptive_cost` in `tools/server/server-context.cpp:1806-1912, 2676-2707` already optimizes `exp_comm[w] / (rem_ms[w] + sw)` with EMA `draft_ms`, per-width `rem_ms[8]`, survival calibration `cal_shrink[7]`, cooldown streak, and pre/post fallback. Currently gated to `target_arch == "qwen4exp"` + pure `draft-dflash2` + `--spec-verify batched`.

Required integration steps once draft checkpoint is downloaded:
1. Convert draft checkpoint using `FQ4_G256` (zero requantization, `~1.45 GiB`).
2. Add `MMQ` instance for `GGML_TYPE_FQ4_G256` so batched verification (`b=4..16`) drops from `1,904 us` (`b=16` fallback!) to `~220-260 us` (**~8x speedup!**).
3. Decouple `dflash2_adaptive_cost` from `target_arch == "qwen4exp"` in `tools/server/server-context.cpp:2676` and extend `rem_ms[]` table up to draft width `15` (measured per-width verification costs + KV/BasinKV access latency + context-length scaling).
4. Note: `60+ emitted tok/s` requires `<= 16.7 ms/emitted tok`. With `~32 ms/tok` GPU-only target floor (`25-30 tok/s` ordinary), DFlash-2 needs **>= 2.5-3.0x net speedup** (e.g. `~4-5` mean accepted tokens per cycle with `~40-50 ms` verify + `~6-10 ms` draft) - plausible ONLY once target weights fit in VRAM (via fused rANS) AND `FQ4_G256` `MMQ` is added!
