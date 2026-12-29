# N34 - BasinKV Canonical

**Verdict: real correctness bug confirmed and fixed.** The N33 255-position discrepancy (`131072` live vs `131327` passed) was caused by passing padded graph extent `n_kv - 1` into `op_params` across graph reuse, combined with missing attention-mask enforcement, zero-row softmax pollution, missing `nemo_basinkv_mqa_sub_zc` registration in HEAD, and an unreset KV allocation head on Continuum restore. The populated 128K checkpoint `nemo_128k_analysis_v1` is **clean and valid for `[0, 131072)`** (no new 128K prefill required), but the **N33 generated decode baseline (`45710977d72eb3f6`) is NOT semantically valid** and must be regenerated on top of commit `ef0b14767`.

Starting `main`: `83b2b3eb9`. Fix commit: `ef0b14767` (`ef0b14767d1f1d3c2a21c8970e7ca570170900ac`). Local `main`, no branches or worktrees. Hardware: RTX 3060 12 GiB (SM86), i5-12400, 15 GiB RAM, NVMe on btrfs. All engine workloads ran in user systemd scopes with `MemoryMax=14G` and `MemorySwapMax=0`. All builds used `ccache` (`GGML_CCACHE=ON`, `CMAKE_CUDA_ARCHITECTURES=86`). Unrelated uncommitted workspace edits (`MASTER-ROADMAP.md`, `conversion/muse_glimmer.py`, `src/llama-nemo-bf16win.{h,cpp}`, `nemo_i8_mm` hunks in `src/models/nemochonk.cpp` and `ggml/src/ggml-cuda/internal-ops.cu`, and untracked files) were preserved and excluded from commits.

## Root cause

Six distinct issues were identified by tracing positions end-to-end from batch metadata to CUDA kernels and Continuum restore:

1. **255-position write/read bug (`src/models/nemochonk.cpp`).** `build_mqa` computed `const int32_t pos = n_kv - 1;` using `idx_cache->get_n_kv()`, which pads `used_max_p1()` up to a multiple of 256 (`min(cells.size(), max(256, GGML_PAD(used_max_p1(), 256)))`). At 128K (`used_max_p1() = 131072`), `n_kv = 131328`, so BasinKV wrote the live token to physical slot `131327` while `idx_cache->cpy_k` wrote the indexer key to the true physical slot `131072`. In `nemo_basinkv_mqa_zc_splitk_kernel`, `j == cur_slot` failed (`131072 != 131327`), reading unwritten zeros or stale rows; 255 of every 256 decoded tokens overwrote `p * 256 + 255` and were permanently lost.
2. **Graph reuse froze scalar `pos` in `op_params`.** `llm_graph_input_mem_hybrid::can_reuse` returns `true` while `n_kv` remains constant (256 consecutive decode steps). Even baking the real slot into `op_params` (as in the N33 diagnostic if reused) freezes `pos` for the next 255 reused graph executions. Confirming this in the unmodified N34 baseline run (`base`): `basinkv[teardown]` recorded `app=16 gath=32768` across 512 decoded tokens (only 2 graph builds x 8 MQA layers).
3. **Missing mask enforcement and zero-row softmax pollution.** When `n_kv <= topk` (`2048`), `indices == nullptr` and BasinKV attended to all `0..n_kv-1`, including empty padding rows (`T=5` attended 250 unwritten rows). When `n_kv > topk` with holes or fewer than `topk` valid cells, `ggml_top_k` pads out with `-inf`-scored indices that native `build_top_k_mask` masks out, whereas BasinKV ignored `kq_mask`. Additionally, `gather_rows` and `nemo_basinkv_mqa_sub_zc_splitk_kernel` zero-filled missing/invalid rows instead of excluding them from softmax (`exp2(0) = 1.0` still polluted the denominator).
4. **Missing `nemo_basinkv_mqa_sub_zc` registration in `83b2b3eb9`.** The zero-copy 4 KiB sub-page op existed only as an uncommitted registration line in `ggml/src/ggml-cuda/internal-ops.cu`; it is now committed in `ef0b14767`.
5. **`continuum_restore` `v_heads[0]` misalignment (`src/llama-context.cpp`).** Restoring into a non-fresh context where `v_heads[0] > 0` allowed `find_slot` to place `attn_meta` and `idx_kv` at `[head, head + n_tokens)`, while `basinkv::continuum_import` always restores into `[0, n_tokens)`.
6. **Latent multi-token dummy-attention fallback (not changed).** `src/models/nemochonk.cpp:287` skips attention and passes `q` directly to `wo` whenever `hyb_ctx->has_dummy_attn() && (!nemo_basinkv || n_tokens != 1)` (for example, prompt extension with `prompt_n < BEL_NEMO_PF_MIN=512` and `-ub > 1`).

## Canonical logical and physical position mapping

| Stage | Representation | Authoritative source |
|---|---|---|
| Input batch / logical position | `ubatch.pos[i]` | Sequence logical token index |
| Physical KV storage slot | `sinfo.idxs[s][i]` | Graph input tensor `attn->get_k_idxs()` (`I64 [1]` on single-token decode) |
| Padded graph extent | `n_kv` | `idx_cache->get_n_kv() = min(cells.size(), max(256, GGML_PAD(used_max_p1(), 256)))` - tensor shape only, never a live slot |
| Attention mask | `mask_f16` (`F16 [n_kv, 1, 1, 1]`) | `attn->self_attn_mask.raw` cast to F16, indexed by physical KV slot |
| Lightning Indexer keys & output | Physical KV slot | `idx_cache->cpy_k(..., k_idxs, il)` and `ggml_top_k(ggml_lightning_indexer(..., mask_f16), topk)` |
| BasinKV page / sub-page mapping | `slot >> 8` (256-row page), `slot & 255` (offset); sub4k: `slot >> 3`, `slot & 7` | Live `k_idxs[0]` (device in ZC, batched D2H in CPU/sub_zc) |
| Sparse MQA gather | Compact valid unmasked rows only | `in_bounds && isfinite(mask_f16[j])`; non-finite rows skipped before PCIe/SSD read and softmax |
| Recurrent and conv state | Single-stream slot 0 | Independent of `n_kv` padding |
| Continuum restore | Contiguous `[0, n_tokens)` | `hyb_idx->clear(false)` resets `v_heads[0]`, followed by contiguous `[0, n_tokens)` cell verification |
| Subsequent append and decode | Dynamic `k_idxs[0]` + `mask_f16` | Safe across graph reuse without rebuilding or baking `pos` into `op_params` |

All llama.cpp KV caches, `idx_kv`, `self_attn_mask.raw`, `ggml_lightning_indexer`, `ggml_top_k`, and `llama_basinkv` address rows by **physical KV storage slot**, not logical position and not padded `n_kv`.

## Unmodified baseline and minimal reproducer

Before editing attention semantics, we restored `nemo_128k_analysis_v1` (`verify_checksums=true`, `BEL_NEMO_STABLE_INDEXER=1`) and reproduced the N33 baseline verbatim:

- `ckpt_id`: `529d1a192cba7120eb027df9c521715a2b83aa100508ee2125be0e8d14478e13`
- Pending logits SHA-256: `33edd654a3b5954eeab39fa730dd34e5d34114f94e46c807b7375c87d79de306` (`top_token=35`, `top_logit=17.59012222290039`)
- `restore_ms=13267.667`, `expert_restore_ms=8406.674`, `expert_gpu_loaded=1685`, `expert_host_loaded=1590`, `vram=11637 MiB`, `peak_rss=12531568640 B`
- `n=512`, `digest128=45710977d72eb3f6` (exact match), `tok_s=10.626`, full 536,870,912 B `logits.f32` SHA-256 prefix `a66529a9b91eb14b` (matches N33)

Running unmodified `bel-server` (`-ub 1`, `BEL_NEMO_BASINKV=1` vs native `BEL_NEMO_BASINKV=0`, `BEL_NEMO_STABLE_INDEXER=1`) reproduced total divergence at every short and boundary length:

| `T` | `step0_max` | `max_all` | `mean_all` | Native tokens `[0..3]` | Unmodified BasinKV tokens `[0..3]` |
|---:|---:|---:|---:|---|---|
| 5 | 3.626756 | 17.683914 | 1.406115 | `[1093, 1272, 1032, 1272]` | `[1860, 1860, 1860, 1860]` |
| 255 | 12.512651 | 27.288511 | 1.954735 | `[3545, 26509, 103391, 1032]` | `[1055, 40579, 1032, 1049]` |
| 256 | 13.363683 | 27.074886 | 2.090425 | `[26509, 103391, 1032, 13685]` | `[40579, 1032, 1049, 1044]` |
| 257 | 12.717976 | 23.859083 | 2.217380 | `[103391, 1032, 13685, 1046]` | `[1032, 1049, 1046, 1050]` |

## Retained correction (`ef0b14767`)

Changes are confined strictly to BasinKV position semantics, mask enforcement, and Continuum restore hygiene (zero changes to expert residency or CUDA expert execution):

- `src/llama-basinkv.h`: replaced `prepare_zc_layer(il, pos, n_kv)` with pure const `zc_layer_dev_ptr(il)`; added `const uint16_t * mask_f16 = nullptr` to `gather_rows`, `decode_append_gather_cb`, and `decode_append_gather_sub_zc_cb`; renamed `pos` parameter to `slot`.
- `src/llama-basinkv.cpp`: added `bkv_f16_is_finite` / `bkv_f16_is_zero`; updated all three `gather_rows` paths (RAM-only, SSD `sub4k`, SSD `page256k`) and `decode_append_gather_sub_zc_cb` to skip out-of-bounds and non-finite-masked slots, fail closed (`return -1`) on non-zero finite bias, compact valid rows to `0..out_n-1` with no zero-filled dummy rows, avoid counting/fetching masked rows, and cleanly clear `scratch_pinned`/`sub_zc_ev_pending` on `out_n == 0`.
- `src/models/nemochonk.cpp`: removed `pos = n_kv - 1` and `prepare_zc_layer`; asserted single-stream `hyb_ctx->get_n_stream() == 1`, `self_attn_mask.rows == nullptr`, `self_attn_mask.raw != nullptr`, and `ne[3] == 1`; passed `k_idxs = attn->get_k_idxs()` (`src[3]`) and `mask_f16` (`src[4]`, reused with `ggml_lightning_indexer`), plus optional `indices` (`src[5]`); removed `pos` from `op_params` for all three custom ops (`nemo_basinkv_mqa_zc` carries `{layer_ptr, n_kv, topk, n_pages, ctx_cap}`).
- `ggml/src/ggml-cuda/internal-ops.cu`: updated callback typedefs and `nemo_basinkv_mqa_supported` for `src[0..4]` (and optional `src[5]`); `nemo_basinkv_append_zc_f16_kernel` reads `slot64 = k_idxs[0]` on device with bounds trap; `nemo_basinkv_mqa_zc_splitk_kernel` reads `cur_slot = k_idxs[0]` and `mask[j]` on device, skips `!isfinite(mv)` without PCIe reads, and applies `mv * LOG2E` for finite biases; changed `-1e30f` sentinels to `-INFINITY` with `(l > 0.0f)` rescaling guards across MQA and reduce kernels (all-masked returns `0.0`); `nemo_basinkv_mqa_forward` and `nemo_basinkv_mqa_sub_zc_forward` batch `k_idxs` (8 B) and `mask_f16` (`n_kv * 2` B) into the existing async D2H copy before `cudaStreamSynchronize`, zero-fill output when `n_rows == 0`, and register `nemo_basinkv_mqa_sub_zc`.
- `src/llama-context.cpp`: in `continuum_restore` (`hyb_idx && nemo_basinkv`), required `kv_attn_r->get_n_stream() == 1`, called `hyb_idx->clear(false)` before `state_read_components` when `opts.seq_id == -1 || kv_attn_r->get_n_seq_max() == 1 || kv_attn_r->get_used_max_p1() == 0`, and failed closed if `get_used_max_p1() != manifest.identity.n_tokens` or any cell in `[0, n_tokens)` is empty / missing `opts.seq_id`.
- `tests/test-basinkv-canonical.cpp`: standalone deterministic reproducer and independent FP64 scalar reference verifier exercising the compiled `libggml-cuda` custom ops via real `ggml_cgraph` with graph reuse.

## Independent FP64 reference validation

`tests/test-basinkv-canonical.cpp` implements `ref_mqa_fp64` independently in FP64 (accepting only `in_bounds && isfinite(mask[j])`), poisons all unused/padding/hole rows with sentinel `+7.0 / -9.0`, asserts live-slot readback matches written K/V bits, asserts padded slot `n_kv - 1` stays untouched poison when `live_slot < n_kv - 1`, and tests contiguous 0..260 appends with graph reuse, fragmented reused slot (`kv_slot=105`, logical `pos=300`, masked hole `[100..120)`), `n_kv > top_k` with masked hole and padding slots in `idxs`, `< top_k` valid cells (12 valid + 2036 masked), all-masked exact `0.0`, exact 128K boundary `131072..131329` (`n_kv 131328 -> 131584`), and reused `slot=500` at `n_kv=131584`.

| Suite | Mode | Checks | Graph reused | Worst max abs vs FP64 | SSD traffic |
|---|---|---:|---:|---:|---|
| `zc_4k` | RAM-only ZC | 270 | 264 | `9.367001e-08` | none |
| `cpu_4k` | RAM-only CPU gather | 270 | 264 | `8.840778e-08` | none |
| `sub_zc_32k` | SSD sub4k ZC (`16 MiB < 32 MiB`) | 270 | 264 | `8.148034e-08` | `ssd_r=1.86 MB` (454 pg), `ssd_w=38.37 MB` (9368 pg), `coal=14` |
| `sub_cpu_32k` | SSD sub4k CPU (`16 MiB < 32 MiB`) | 270 | 264 | `8.204308e-08` | `ssd_r=1.86 MB` (454 pg), `ssd_w=38.37 MB` (9368 pg), `coal=14` |
| `zc_128k` | RAM-only ZC | 259 | 257 | `9.720265e-09` | none |
| `cpu_128k` | RAM-only CPU gather | 259 | 257 | `5.528377e-09` | none |
| `sub_zc_128k` | SSD sub4k ZC (`32 MiB < 132 MiB`) | 259 | 257 | `9.410407e-09` | `ssd_r=2.11 MB` (516 pg), `ssd_w=4.74 MB` (1158 pg), `coal=16` |
| `sub_cpu_128k` | SSD sub4k CPU (`32 MiB < 132 MiB`) | 259 | 257 | `5.405312e-09` | `ssd_r=2.11 MB` (516 pg), `ssd_w=4.74 MB` (1158 pg), `coal=16` |

## Native attention parity (live `bel-server`)

### Short, boundary, extension, and `T > top_k` vs native `BEL_NEMO_BASINKV=0`

| Test | Variant | Steps | `step0_max` | `max_all` | `mean_all` | First argmax mismatch | Tokens equal native |
|---|---|---:|---:|---:|---:|---|---|
| `T=5` (`-ub 1`) | `bkv_zc` | 8 | 0.213394 | 18.579544 | 1.218466 | 1 | false (near-tie at step 1) |
| `T=5` (`-ub 1`) | `bkv_cpu` | 8 | 0.204170 | 16.802763 | 1.302303 | 1 | false (near-tie at step 1) |
| `T=5` (`-ub 1`) | `bkv_sub_zc` | 8 | 0.213394 | 18.579544 | 1.219731 | 1 | false (near-tie at step 1) |
| `T=255` (`-ub 1`) | `bkv_zc` | 8 | 0.632549 | 0.734144 | 0.074441 | none | true |
| `T=255` (`-ub 1`) | `bkv_cpu` | 8 | 0.829464 | 0.835780 | 0.088414 | none | true |
| `T=256` (`-ub 1`) | `bkv_zc` | 8 | 0.565946 | 1.960144 | 0.094490 | none | true |
| `T=256` (`-ub 1`) | `bkv_cpu` | 8 | 0.774151 | 1.949584 | 0.102118 | none | true |
| `T=257` (`-ub 1`) | `bkv_zc` | 8 | 0.356696 | 2.138938 | 0.121117 | none | true |
| `T=257` (`-ub 1`) | `bkv_cpu` | 8 | 0.835780 | 1.949584 | 0.110955 | none | true |
| `T=257` (`-ub 1`) | `bkv_sub_zc` | 8 | 0.375408 | 2.666606 | 0.101475 | none | true |
| `T=5 + ext 7` (`-ub 1`) | `bkv_zc` | 16 | 0.213394 | 18.579544 | 0.633647 | 1 | `ext_eq=true` (`ext_cache_n=0`, `ext_prompt_n=12`) |
| `T=2049` (`pf=1`, `-ub 32`) | `bkv_zc` | 16 | 0.044613 | 0.332129 | 0.014913 | none | true |
| `T=2049` (`pf=1`, `-ub 32`) | `bkv_cpu` | 16 | 0.000000 | 0.571039 | 0.018672 | none | true |
| `T=2049` (`pf=1`, `-ub 32`) | `bkv_sub_zc` | 16 | 0.039186 | 0.340119 | 0.014504 | none | true |

Notes on residual deltas:
- At `T=5`, `step0_max` dropped from `3.626756` (pre-fix, completely wrong tokens `[1860]x8`) to `0.213394` (top-5 order identical: `1093, 1860, 1881, 2097, 1045`). Step 1 of native `T=5` has a `0.0298` gap between tokens `1272` (`10.6835`) and `1638` (`10.6537`), which flipped to `1638` (`10.7637`) vs `1272` (`10.6602`). Across `T=5` steps 0-4, `bkv_zc` and `bkv_sub_zc` matched bit-for-bit (`0.000000e+00` across all 1,310,720 logits), then diverged by `4.768e-6` at step 5 and `0.259` at step 6; `bkv_cpu` (`expf` + non-split-K warp reduction order) differed from `bkv_zc` by `0.082` at step 0. This is consistent with 52-layer discrete top-K MoE router boundary amplification of sub-ULP / FP16-softmax reduction differences, not attention position error (FP64 op parity is `< 9.4e-8`).
- At `T=2049` (`> top_k=2048`, exercising Lightning Indexer + `top_k` + mask + BasinKV), `bkv_sub_zc` read `16.78 MB` (`4096 pg`, `io_ops=128`, `coal=128`, `8` bursts) from NVMe and matched all 16 tokens. Step-0 deltas (`0.0446` / `0.0392` / `0.0000`) originate before BasinKV decode from `atomicAdd` in `ggml/src/ggml-cuda/nemo-prefill.cu` (lines 447-450, 1407-1486).
- In `T=5 + ext 7`, `server-context` re-evaluated from `cache_n=0` (`ext_prompt_n=12`) because `--ctx-checkpoints 0` did not retain a recurrent checkpoint at `T=5`; `ext_eq=true`.

### Restored 128K matrix (`nemo_128k_analysis_v1`, `BEL_NEMO_STABLE_INDEXER=1`)

| Comparison | Steps | `step0_max` | `step1_max` | `max_all` | `mean_all` | First argmax mismatch | First token div | Bit-exact |
|---|---:|---:|---:|---:|---:|---|---|---|
| `base` vs `fix_zc` | 512 | 0.000000 | 1.053038 | 38.539597 | 2.092066 | 18 | 18 | false |
| `base` vs `fix_zc_teacher` | 512 | 0.000000 | 1.053038 | 12.706522 | 0.535552 | 18 | none (forced) | false |
| `fix_zc` vs `fix_sub_zc` (`ram=516`, real NVMe) | 64 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | none | none | **true** |
| `fix_zc` vs `fix_cpu` | 64 | 0.000000 | 9.059906e-06 | 0.803537 | 0.017476 | none | none | false |
| `fix_zc` vs `fix_sub_cpu` (`ram=516`, real NVMe) | 32 | 0.000000 | 9.059906e-06 | 0.803537 | 0.019582 | none | none | false |

Key checks:
- `fix_zc` matched N33's isolated diagnostic (`~/bench/n33/livepos/out0.json`) identically across **all 512 tokens** (`digest128=7bd2690cfe18cb36`, `tok_sha16=755be79660edeb5f`). At populated contiguous 128K (`[0, 131072)` with no holes), `lightning_indexer` already masks out padding slots before `top_k`, so fixing `k_idxs` alone yields the same continuation while the mask/compaction/restore fixes close all short, hole, sparse, and non-fresh restore cases.
- `fix_zc` and SSD-backed zero-copy `fix_sub_zc` (`ssd_r=396.44 MB`, `96,788` sub-pages, `io_ops=86,877`, `coal=7,003`, `477` bursts, `row_hit=970,703`, `row_miss=61,489`) matched **bit-for-bit** across all `64 x 262,144 = 16,777,216` FP32 logits.
- `fix_sub_cpu` read `323.59 MB` (`79,002` sub-pages, `io_ops=69,574`, `coal=6,545`, `243` bursts) from NVMe and matched all 32 tokens of `fix_zc` (`step1_max=9.06e-6`).
- `step0_max=0.0` across every 128K run confirms the restored checkpoint pending logits (`33edd654...`) are unchanged; the first corrupted decode step in `base` is step 1 (token generated at `131072`, diverging at output 18).

## Continuum compatibility

Inspected manifest `529d1a192cba7120eb027df9c521715a2b83aa100508ee2125be0e8d14478e13.json` (`format=betelgeuse.continuum`, `version=1`, `name=nemo_128k_analysis_v1`, `pinned=true`, `n_components=135`, `logical_bytes=1403739678`):

- `attn_meta`: `n_stream=1`, `cell_count=131072`, `non_contig=0` (strictly `(pos=i, n_seq=1, seq=0)`).
- `idx_kv`: `n_stream=1`, `cell_count=131072`, `non_contig=0`, `n_layer=8`, all `131072/131072` rows per layer finite and non-zero.
- `basinkv_meta` + all 128 `basinkv_chunk_v1` blobs: `sha_bad_chunks=0`, all `4096/4096` `(mi, pi)` pairs present, `nonfinite_chunks=0`, `zero_k_rows=0`, `zero_v_rows=0` across all `1,048,576` rows.
- Expert manifest `5a306e10e575e0b16908677b00af69a589a6d797dda74a2cfb0ce64f7f564c35.bin`: SHA-256 verified.
- Creation path: `nemo-prefill` (`np_mqa_sparse_topk_16h` uses exact `n_vis = q_pos0 + qi + 1` and `commit_contiguous`), zero single-token `build_mqa` steps. Therefore **the checkpoint state for `[0, 131072)` is valid and no new 128K prefill is required.**
- Dirty-`v_heads` hygiene test (`hyg34`, `-ub 1`, generate 50 tokens to advance `v_heads[0]=84 > 2*34`, then restore into the same server vs fresh server): `CONTINUUM_HYGIENE ok=True same_lsha=de4e64d0e5b146c8 fresh_lsha=de4e64d0e5b146c8 toks_eq=True`.
- `tests/test-continuum.cpp` (compiled with `-Wall -Wextra -Werror`): all tests passed.

## Performance cost of the correction

**Do not compare greedy `fix_zc` (`12.223 tok/s`) against greedy `base` (`10.626 tok/s`) as an optimization gain.** They generate different token continuations starting at output 18 with very different MoE SSD demand (`45,990.54 MB` vs `56,468.77 MB`).

| Run | Mode | Tokens | `tok/s` | `predicted_ms` | `fluxaeros-expert` SSD read | `logits.f32` SHA-16 | Digest-128 |
|---|---|---:|---:|---:|---:|---|---|
| `base` (unmodified, INVALID semantics) | ZC 1056 MiB | 512g | 10.626 | 48088.663 | 56468.77 MB | `a66529a9b91eb14b` | `45710977d72eb3f6` |
| `n33_livepos` (N33 isolated diag) | ZC 1056 MiB | 512g | 12.104 | - | - | - | `7bd2690cfe18cb36` |
| `fix_zc` (`ef0b14767`, canonical) | ZC 1056 MiB | 512g | 12.223 | 41805.541 | 45990.54 MB | `23cfa3aca62f63b9` | `7bd2690cfe18cb36` |
| `fix_zc_teacher` (forced on `base` tokens) | ZC 1056 MiB | 512t | 10.296 | 49631.612 | 59623.93 MB | `2f5695f9c791a7c2` | `45710977d72eb3f6` |
| `fix_cpu` | CPU 1056 MiB | 64g | 7.616 | - | 12032.41 MB | `b19c9bbf97b7929d` | `3f72854f3e618c9f` |
| `fix_sub_zc` | SSD sub4k ZC 516 MiB | 64g | 6.829 | - | 12029.07 MB | `d40c57230a941f59` | `3f72854f3e618c9f` |
| `fix_sub_cpu` | SSD sub4k CPU 516 MiB | 32g | 5.498 | - | 7887.91 MB | `41f19a62ff29ee68` | `30f6d2cca947e9d7` |

On the **same** token stream (`base` vs `fix_zc_teacher`), the corrected path runs at `10.296 tok/s` vs `10.626 tok/s` (`-3.1%`), with `59,623.93 MB` vs `56,468.77 MB` of expert SSD reads due to different routing under corrected attention (no KV SSD reads in either run).

## Remaining limitations

- `src/models/nemochonk.cpp:287` still skips attention in the `has_dummy_attn() && (!nemo_basinkv || n_tokens != 1)` fallback (multi-token prompt extensions below `BEL_NEMO_PF_MIN` with `-ub > 1`). Not changed in this task because it is outside single-token BasinKV decode semantics.
- ZC teardown telemetry (`basinkv[teardown]: app=0 gath=0`) no longer estimates counts at graph-build time (previously it logged stale `n_kv - 1` builds, hiding graph reuse). Exact ZC runtime counters would require atomic device counters.
- Non-zero finite attention bias fails closed (`return -1`) in CPU gather and `sub_zc` paths; `zc` supports finite additive biases directly on device.
- `continuum_restore` with BasinKV rejects multi-stream KV caches and non-contiguous physical cells outside `[0, n_tokens)`.
- `sub4k` runs (`sub_zc_32k`, `sub_zc_128k`, `fix_sub_zc`, `fix_sub_cpu`) report `evict=0` in `basinkv[teardown]` despite real NVMe reads/writes (`ssd_r` up to `396.44 MB`), because `st.evictions` is only incremented on selected eviction sites in `src/llama-basinkv.cpp`.
- `T=5 + ext 7` re-evaluated from `cache_n=0` with `--ctx-checkpoints 0`. A separate prompt-extension test with checkpoint reuse enabled was not run.
- `nemo-prefill.cu` uses `atomicAdd` in MoE reduction and radix top-k gather, leaving small run-to-run step-0 variance (~`0.04` max abs logit at `T=2049`).

## Coordination handoff for Astra (N35 / NB33)

- **Is the existing N33 decode baseline semantically valid?** **No.** Every decoded step past `131072` in `45710977d72eb3f6` read/wrote wrong BasinKV slots (`131327` / frozen `n_kv - 1`). Do not use `45710977d72eb3f6` or N33's A/B timings as correctness references.
- **Can Astra keep using `nemo_128k_analysis_v1`?** **Yes.** All 135 blobs, `1,048,576` KV rows, `1,048,576` `idx_kv` rows, and `attn_meta` are clean and valid for `[0, 131072)`. No new 128K prefill is required.
- **Is a new corrected decode baseline required?** **Yes.** Regenerate the stable N35/NB33 A-arm decode baseline on top of commit `ef0b14767` (expected corrected `digest128=7bd2690cfe18cb36`, `tok_sha16=755be79660edeb5f`, `logits.f32` SHA-16 `23cfa3aca62f63b9` with `BEL_NEMO_STABLE_INDEXER=1` and `ram=1056 MiB` ZC). Never compare pre-`ef0b14767` and post-`ef0b14767` throughput numbers as optimization gains.
- **Compatibility requirements:** Single-stream KV (`n_stream == 1`), contiguous `[0, n_tokens)` physical cells on BasinKV Continuum restore, `attn->get_k_idxs()` (`I64 [1]`) and contiguous `mask_f16` (`F16 [n_kv, 1, 1, 1]`) passed into all three custom ops (`nemo_basinkv_mqa`, `nemo_basinkv_mqa_sub_zc`, `nemo_basinkv_mqa_zc`).
- **GPU status:** Released and idle (`nvidia-smi --query-compute-apps=pid --format=csv,noheader` empty at `2026-12-29T11:33:56+05:30`). Temporary SSD scratch files under `~/bench/n34/` (`bkv128k.bin`, `ssd_short.bin`, `test_basinkv_sub4k.bin`, `test_bkv_sub4k.bin`) were deleted.

## Quota and commits

Live `sleep 5 && agy usage` checkpoints (IST):

- `2026-12-29T10:51:45+05:30`: **100% weekly / 100% five-hour remaining** (five-hour reset `15:51 IST`, weekly reset `2027-01-03 13:16 IST`).
- `2026-12-29T11:21:44+05:30`: **94% weekly / 78% five-hour remaining**.
- `2026-12-29T11:33:56+05:30`: **93% weekly / 73% five-hour remaining**.

Commits on `main`:

- Starting `main`: `83b2b3eb9`
- BasinKV canonical fix + standalone FP64 verifier: `ef0b14767` (`ef0b14767d1f1d3c2a21c8970e7ca570170900ac`)
- This report: `research/nemochonk/N34_BASINKV_CANONICAL.md` (committed immediately after `ef0b14767` and pushed to `origin/main`).
