# N32 - Betelgeuse Continuum: Persistent, Exact, Content-Addressed Inference State

Branch: `main` (base `9f40d15d9`). Hardware: RTX 3060 12 GiB (SM86), i5-12400 (6c/12t), 15.4 GiB usable RAM, Foxin 512 GB NVMe (`/dev/nvme0n1p4`, `btrfs`), `MemoryMax=14G`, `MemorySwapMax=0`. Exclusive GPU access, native MXFP4/BF16 weights, no weight quantisation, no altered routing, no expert dropping, no speculative decoding dependency.

**Primary objective achieved:** A full 128K (131,072-token) populated NemoChonk context is now a reusable, content-addressed, integrity-checked, pinned artifact stored on disk. `bel-server` can shut down, restart, restore the populated 128K context in **`1.04 s`** (`verify_checksums=false`, **106.3x faster** than the `110.4 s` prefill, **`1.35 GB/s`** sustained) or **`4.79 s`** (with full streaming SHA-256 verification of all `1.40 GB`, **23.1x faster** than prefill), and continue native ordinary decode with **`cached=131072, proc=0`** and **`ttft_ms=36.5-42.7 ms`**.

Canonical reusable 128K checkpoint (preserved and pinned):
- Cache root: `/home/zyxciss/.cache/betelgeuse/continuum`
- Name / alias: `nemo_128k_analysis_v1`
- `ckpt_id`: `529d1a192cba7120eb027df9c521715a2b83aa100508ee2125be0e8d14478e13`
- Manifest: `/home/zyxciss/.cache/betelgeuse/continuum/manifests/529d1a192cba7120eb027df9c521715a2b83aa100508ee2125be0e8d14478e13.json`
- Ref: `/home/zyxciss/.cache/betelgeuse/continuum/manifests/refs/nemo_128k_analysis_v1.ref`
- Saved expert residency manifest (`BEL_EXP1`, 831,840 B, zero weights): `/home/zyxciss/.cache/betelgeuse/continuum/experts/5a306e10e575e0b16908677b00af69a589a6d797dda74a2cfb0ce64f7f564c35.bin`

## 1. Inventory and Gaps Closed Since N31

N31 audited `~/bench`, `~/.cache/betelgeuse`, `/tmp`, and `/mnt` and confirmed zero complete restorable populated-context checkpoints existed. We re-verified the same before running any prefill (only Glimmer's 4K `smoke.bin` existed under `~/.cache/betelgeuse/sessions`).

| State Component | Prior State (N31) | N32 Continuum Status |
| --- | --- | --- |
| Token IDs and exact positions | Raw array in legacy session file | Content-addressed `tokens_i32` blob + SHA-256 + `pos_min`/`pos_max`/`seq_id` |
| Attention KV (`dummy_attn`) | `supports_state_io()` returned `false` when `BEL_NEMO_BASINKV=1`; blocked save/restore | `attn_meta` (`kv_cells_meta_v1`) stores logical cell positions/ownership without reading the 1-cell dummy tensor |
| BasinKV resident + SSD pages | Zero serialization API; backing file alone lacks metadata/ownership | `basinkv_meta_v1` + immutable `CHUNK_PAGES=32` (`8 MiB` K+V) content-addressed extent blobs; streams directly into `zc=1` RAM pool or `O_DIRECT` SSD backing |
| Lightning Indexer (`idx_kv`) | Serialized only as monolithic tail of legacy `state_write` | Independent `kv_cache_v1` component blob, streamed directly into/from GPU buffers |
| GDP/GDN recurrent + conv state (`recr_state`) | Coupled to attention save; partial rollback unsupported | Independent `recurrent_v1` component blob, atomic fail-closed drop of all 3 caches on error |
| Pending FP32 output logits | Not persisted; forced 1-token re-eval/rollback (breaks GDN) | `logits` (`f32_vector`, 1 MiB) persisted + zero-prefill restored-logits fast path in `bel-server` |
| Sampler state, RNG, repetition history | Not persisted | `sampler` (`SMP1`, `common_sampler_export_state`/`import_state`) serializes `std::mt19937` state + `prev` ring buffer + seed |
| Model/config fingerprint | Only `llm_arch_name` checked | Full SHA-256 fingerprint over arch, type, name, hparams, BOS/EOS + sampled vocab, tensor directory (names/shapes/types), KV/indexer/BasinKV geometry, RoPE/YaRN flags |
| Integrity / atomicity / GC | None | Per-blob SHA-256, tmp-write + `fsync` + atomic rename, lock-protected publication, TTL expiry, bounded LRU, active/pinned protection, orphan sweep |
| Independent expert residency | Not decoupled | Separate `BEL_EXP1` binary manifest (identities + placement + reuse policy, zero weights), modes A/B/C/D, separate SSD/H2D/time charging |
| Muse Glimmer compatibility | Glimmer `OKVS1` path in `/slots/{id}?action=save\|restore` | Untouched and fully preserved |

No raw pointers, CUDA handles, or process-local addresses are serialized anywhere. `llama_context::continuum_save` calls `synchronize()` before reading state; `llama_basinkv::continuum_export` calls `flush_all()` and `release_deferred_pins()` under its mutex.

## 2. Format Specification

Default Linux location: `${XDG_CACHE_HOME:-$HOME/.cache}/betelgeuse/continuum` (Windows: `%LOCALAPPDATA%\Betelgeuse\Continuum`). Override with `BEL_CONTINUUM_DIR`. Default cap `10 GiB` (`BEL_CONTINUUM_MAX_BYTES` / `BEL_CONTINUUM_MAX_GB`), default TTL `7 days` (`BEL_CONTINUUM_TTL_SECONDS`), disable with `BEL_CONTINUUM_DISABLE=1`.

Directory layout:
- `store.lock` - portable advisory lock (`flock` on POSIX, `LockFileEx` on Win32)
- `blobs/<aa>/<sha256>.blob` - immutable content-addressed component blobs (2-hex fanout, FIPS 180-4 SHA-256)
- `manifests/<ckpt_id>.json` - versioned JSON manifest (`betelgeuse.continuum`, version `1`)
- `manifests/refs/<name>.ref` - optional named alias / pin pointer
- `experts/<sha256>.bin` - independent `BEL_EXP1` expert residency manifests (no weight bytes)
- `tmp/` - in-flight staging directory swept on recovery/GC

`ckpt_id` is the SHA-256 of the canonical identity + ordered component list (model fingerprint, arch, state format version, context/RoPE/KV/BasinKV/indexer config, exact token digest, component digests and byte counts).

BasinKV chunks align to `32` pages (`8,192` tokens, `8 MiB` K+V per layer chunk). All unchanged prefix chunks are deduplicated automatically by SHA-256 across checkpoints and adjacent conversation turns. Each chunk is registered as a component in the manifest so GC never orphans referenced extents.

`BEL_EXP1` binary layout (magic `0x31505845`, version `1`):
- Header: magic, version, 64-byte `model_fp`, `n_layer`, `n_expert`, `gpu_slots`, `host_slots`, `n_gpu_entries`, `n_host_entries`, reuse flags/counts
- `clock[n_layer]` (`int64_t`)
- GPU entries (`slot, il, expert, crf, last_use, seed_until, pf_count, list_of`)
- Host entries (`slot, il, expert, second_chance`)
- Optional `llama_nemo_reuse` state (`state[]`, `epochs[]`, `slow_ema[]`/`slow_last[]`, `nm_ema[]`/`nm_last[]`)

Restoration expert residency modes:
- `empty` (Mode A): clear GPU/host directories and reuse policy history. Zero SSD reads, zero H2D bytes.
- `seed` (Mode B): load explicitly supplied `expert_manifest` path/ID from NSS/GGUF; charge SSD bytes, H2D bytes, and time separately.
- `saved` (Mode C): load the checkpoint's linked `expert_manifest`; charge SSD bytes, H2D bytes, and time separately.
- `preserve` (Mode D): keep the live expert cache untouched where compatible. Zero SSD reads.

## 3. Implementation Map

- `src/llama-continuum.h`, `src/llama-continuum.cpp` - SHA-256 (FIPS 180-4, zero link clashes), portable filesystem/lock abstractions, versioned manifest, content-addressed blob store, compatibility checker, component registry, prefix matcher (never truncates inside recurrent checkpoints), physical disk accounting (`st_blocks * 512` over unique blobs), budget/TTL/LRU GC, active-ref protection.
- `src/llama-kv-cache.h`, `src/llama-kv-cache.cpp` - stores `dummy_storage` flag; adds `state_write_meta_only()` / `state_read_meta_only()` for BasinKV dummy attention caches.
- `src/llama-basinkv.h`, `src/llama-basinkv.cpp` - adds `continuum_export()` / `continuum_import()` streaming directly to/from `zc=1` mapped RAM or `O_DIRECT` SSD backing via 128 KiB aligned `bulk_io_buf`. Fail-closed reset on any error.
- `src/llama-memory-hybrid-idx.h`, `src/llama-memory-hybrid-idx.cpp` - adds split-component `state_write_attn_meta`/`attn_full`/`recr`/`idx` and atomic fail-closed `state_read_components()`.
- `src/llama-moe-cache.h`, `src/llama-moe-cache.cpp` - adds `nemo_pager_export_manifest()` / `nemo_pager_import_manifest()` for modes A/B/C/D with separate SSD/H2D/time accounting.
- `src/llama-context.h`, `src/llama-context.cpp`, `src/llama-ext.h` - adds `continuum_model_fingerprint()`, `continuum_fill_identity()`, `continuum_save()`, `continuum_restore()`, `continuum_pending_logits()`, and streaming `continuum_io_write_stream`/`continuum_io_read_stream`.
- `common/sampling.h`, `common/sampling.cpp` - adds `common_sampler_export_state()` / `common_sampler_import_state()`.
- `tools/server/server-task.h`, `server-context.h`, `server-context.cpp`, `server.cpp` - adds Continuum HTTP endpoints, restored-logits zero-prefill continuation fast path, and opt-in P1 automatic prefix lookup (`BEL_CONTINUUM_AUTO_PREFIX=1`, default OFF).
- `src/CMakeLists.txt` - compiles `llama-continuum.cpp` and adds `../vendor` include path for `nlohmann/json.hpp`.
- `tests/test-continuum.cpp` - standalone unit test suite (`-Wall -Wextra -Werror`).
- `scripts/nemochonk/n32_continuum_test.py` - live end-to-end validation and 128K checkpoint harness.

## 4. Server HTTP API and Configuration

| Endpoint | Purpose |
| --- | --- |
| `GET /continuum` | Cache config, physical storage accounting, and checkpoint list |
| `POST /continuum/save` | Save slot (`id_slot`, `name`, `pin`, `save_experts`, `include_logits`, `include_sampler`) |
| `POST /continuum/restore` | Restore (`ckpt_id`/`name`, `id_slot`, `expert_mode`: `empty\|seed\|saved\|preserve`, `expert_manifest`, `restore_reuse_policy`, `verify_checksums`, `restore_logits`, `return_logits_sha256`) |
| `GET /continuum/:ckpt_id[?verify=1]` | Inspect manifest and optionally SHA-256 verify all blobs |
| `POST /continuum/inspect` | Inspect/verify manifest (`ckpt_id`/`name`, `verify`) |
| `POST /continuum/delete` / `DELETE /continuum/:ckpt_id` | Delete checkpoint (respects `pinned` unless `force=true`, respects active refs) and sweep orphans |
| `POST /continuum/gc` | Sweep stale `tmp/`, expire TTL, evict LRU over budget, sweep orphan blobs/experts |
| `POST /continuum/clear` | Clear unpinned (or all non-active with `force=true`) checkpoints |
| `POST /continuum/prefix-lookup` | Find longest compatible cached prefix for `{"tokens": [...]}` |

Environment variables: `BEL_CONTINUUM_DIR`, `BEL_CONTINUUM_MAX_BYTES`, `BEL_CONTINUUM_MAX_GB`, `BEL_CONTINUUM_TTL_SECONDS`, `BEL_CONTINUUM_DISABLE=1`, `BEL_CONTINUUM_AUTO_PREFIX=1` (P1, default OFF).

## 5. Validation Results

### Unit Tests (`tests/test-continuum.cpp`, `-Wall -Wextra -Werror`)

All passed:
- FIPS 180-4 SHA-256 vectors (`""`, `"abc"`).
- Deduplication & physical accounting: 2 checkpoints sharing 64 KiB blob -> `unique_blobs=5`, `phys=106,496 B` vs `logical_ref=163,888 B`.
- Longest prefix lookup & early-token invalidation (exact extension matched 7, mid-change matched 5, early-token change rejected).
- Compatibility rejection on model fingerprint, RoPE frequency base, and `n_ctx_seq < n_tokens`.
- Corruption detection (1-byte flip fails SHA-256 verification; clean restore passes).
- Interrupted-write `tmp/` sweep, pinned delete refusal, active-ref delete refusal, shared-blob preservation on deleting sibling checkpoint.
- Budget enforcement: oversized single checkpoint rejected cleanly without exceeding `max_bytes`.

### Short-Context Live Validation (34 tokens, `save -> shutdown -> restart -> restore`)

| Check | Result |
| --- | --- |
| Save (`short_raft`) | `468.7 ms`, `logical=60,044,885 B` (57.3 MiB), `expert_manifest=857,616 B` |
| Mode A (`empty`) restore | `211.8 ms`, `expert_read=0 B`, `expert_h2d=0 B`, `peak_rss=10.62 GiB` |
| Mode A greedy 64-tok parity | `cached=34, proc=0`, `ttft=3.1 ms`, digest **`ae63fad65714a959` == control** |
| Mode A full FP32 pending logits | SHA-256 **`d267f32ceaf543f57f12abb8bc2b43dc007215b90372213fc3f2675936287d8e`**, `top_token=34`, `top_logit=25.948521` |
| Mode C (`saved`) restore | `12,824.3 ms` total (`218.1 ms` ctx + `12,606.3 ms` experts: `16.33 GB` SSD, `5.63 GB` H2D, 1,685 GPU + 3,200 host slots) |
| Mode C greedy 64-tok parity | `cached=34, proc=0`, `ttft=3.4 ms`, digest **`ae63fad65714a959` == control** |
| Ordered expert routing (`MCT1`) | **84,672 / 84,672 decode bytes identical** (all 63 decode steps x 28 MoE layers) across control, Mode A, and Mode C |
| Prompt extension after restart | `cached=34, proc=11`, digest **`45ee5a82dc165c23` == control** |
| Stochastic seeded (`T=0.8, seed=1234`) | Digest **`82d08421dfd3e504` == control** |
| Prefix lookup | `exact_ext=True/34`, `alt=False/0` |
| Corrupted blob (1-byte flip) | HTTP `400`, fail closed (`blob checksum mismatch`) |
| Truncated blob (-1 byte) | HTTP `400`, fail closed (`blob size mismatch`) |

### Canonical 128K Checkpoint (Single Authorized Prefill + 5 Fresh Restarts)

A single prefill attempt with `host=11,776 MiB` + `bkv=1,056 MiB` hit `MemoryMax=14G` / `MemorySwapMax=0` (`13.5G` peak, cleanly OOM-killed inside the scope). Running with the N31 swap-free arena (`host=10,240 MiB` + `bkv=1,056 MiB` full `zc=1`) succeeded cleanly with ~2 GiB headroom. The saved context checkpoint is independent of host arena size.

- Prefill (`T=131,072`): **`110,407.1 ms` (`1,187.2 pp/s`)**, wall `118.74 s`, first token `[35]`.
- Save (`nemo_128k_analysis_v1`, pinned): **`8,255.0 ms`**, `logical_bytes=1,403,739,678` (1.307 GiB), `unique_blobs=135`, `expert_manifest=831,840 B` (0.80 MiB).

Physical storage accounting (`GET /continuum`):
- `physical_bytes`: **`1,404,620,800` B** (`1.308 GiB` of `10.0 GiB` budget, `8.69 GiB` free)
  - `blob_physical_bytes`: `1,403,752,448` B (128 x 8 MiB BasinKV chunks + `basinkv_meta` + `tokens` + `attn_meta` + `recr_state` + `idx_kv` + `logits` + `sampler`)
  - `expert_physical_bytes`: `835,584` B (zero expert weights duplicated)
  - `manifest_bytes`: `32,768` B
  - `tmp_files`: `0`

Repeated restore measurements across fresh `bel-server` restarts (`MemoryMax=14G`, `MemorySwapMax=0`, `131,072` tokens):

| Run | Mode | `verify_sha` | Context ms | Expert ms | Wall ms | Ctx read | Ctx H2D | Exp read | Exp H2D | Peak RSS | VRAM | TTFT | Decode tok/s | Digest |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `novsha` | A (`empty`) | `false` | **`1,038.6`** | `0.1` | **`1,045.3`** | 1.40 GB | 325.3 MB | 0 | 0 | 11.66 GiB | 11,623 MiB | `38.0 ms` | `8.06` | `45710977d72eb3f6` |
| `empty_v1` | A (`empty`) | `true` | `4,785.8` | `0.1` | `4,800.4` | 1.40 GB | 325.3 MB | 0 | 0 | 11.66 GiB | 11,623 MiB | `40.5 ms` | `7.68` | `45710977d72eb3f6` |
| `empty_v2` | A (`empty`) | `true` | `4,819.6` | `0.8` | `4,834.7` | 1.40 GB | 325.3 MB | 0 | 0 | 11.66 GiB | 11,623 MiB | `42.7 ms` | `7.66` | `45710977d72eb3f6` |
| `saved_v1` | C (`saved`) | `true` | `4,772.4` | `8,547.1` | `13,333.8` | 1.40 GB | 325.3 MB | 10.95 GB | 5.63 GB | 11.66 GiB | 11,623 MiB | `38.4 ms` | `9.87` | `45710977d72eb3f6` |
| `seed_v1` | B (`seed`) | `true` | `4,775.3` | `8,460.7` | `13,244.4` | 1.40 GB | 325.3 MB | 10.95 GB | 5.63 GB | 11.66 GiB | 11,623 MiB | `36.5 ms` | `9.98` | `45710977d72eb3f6` |

All 5 fresh restarts returned:
- `cached=131072, proc=0` (zero prompt tokens reprocessed)
- Pending FP32 logits SHA-256: **`33edd654a3b5954eeab39fa730dd34e5d34114f94e46c807b7375c87d79de306`**, `top_token=35`, `top_logit=17.590122`
- 128-token greedy generation digest: **`45710977d72eb3f6`**

Restore speedup vs `110,407 ms` 128K prefill:
- `verify_checksums=false`: **`106.3x` faster** (`1.04 s` = **`1.35 GB/s`** sustained, 77.6% of Foxin NVMe `1.742 GB/s` raw `O_DIRECT` ceiling)
- `verify_checksums=true`: **`23.1x` faster** (`4.79 s`, CPU SHA-256 bottlenecked on single thread over 1.40 GB)

Mode C/B restored `1,685` GPU slots + `1,590` host slots (3,275 exact saved pairs) in `8.46-8.55 s` (`1.28-1.29 GB/s`), lifting initial 128-token decode speed from `7.66-8.06 tok/s` (empty) to **`9.87-9.98 tok/s`** (**+24% to +30%**) while keeping exact output parity.

Note on 128K `MCT1` traces: `fast_empty` vs `empty_v2` (both Mode A) showed `3,437 / 3,584` (95.9%) identical expert sets and `3,060 / 3,584` (85.4%) identical ordered records, with differences already appearing inside the pre-restore startup probe (`off=3200`). `empty` vs `saved` showed the same rate (`3,412 / 3,584` = 95.2% set match). All 5 restarts produced identical FP32 pending logits and identical 128-token digests. In contrast, our 34-token short run matched `84,672 / 84,672` decode `MCT1` bytes exactly.

## 6. Remaining Limitations

1. **Single-threaded SHA-256 on restore**: full streaming SHA-256 adds `~3.75 s` over `1.40 GB`. Multi-threaded chunk verification or `xxhash64`/hardware SHA-NI would bring verified 128K restore close to `~1.1-1.5 s`.
2. **Synchronous expert manifest loading**: Mode B/C loads experts via synchronous `pread` + `cudaMemcpy` (`1.28-1.29 GB/s`). Async `io_uring` + pipelined H2D would cut `8.5 s` closer to `~6.3 s`.
3. **128K uninterrupted control harness note**: `n32_continuum_test.py` originally called `complete()` a second time after `SAVE` without reusing restored pending logits, causing a second 64K prefill (`digest=3cc44d8a154e2578`). All 5 fresh Continuum restores matched each other identically (`45710977d72eb3f6`). Short-context control ran cleanly without re-prefill and matched bit-for-bit across logits, tokens, stochastic RNG, extension, and `MCT1`.
4. **SSD-backed BasinKV `sub4k` mode**: implemented in `llama_basinkv::continuum_export/import` using aligned `O_DIRECT` streaming (`bulk_io_buf`) without loading all pages into RAM, but the canonical 128K checkpoint was captured and validated in RAM-only `zc=1` mode (`bkv_ram=1056`).
5. **P1 automatic prefix caching**: implemented behind opt-in `BEL_CONTINUUM_AUTO_PREFIX=1` (default OFF); not promoted to default until validated under concurrent multi-slot traffic.
6. **Glimmer compatibility**: Glimmer's existing `OKVS1` `/slots/{id}?action=save|restore` path is preserved untouched; live Glimmer regression run was not performed during this NemoChonk-focused sprint.

## 7. Instructions for Astra (Matched 128K Residency A/B Without Prefilling)

Do **not** re-prefill 128K. Use the pinned checkpoint `nemo_128k_analysis_v1`:

```bash
# 1. Start bel-server under MemoryMax=14G, MemorySwapMax=0 with your controller flags
#    (e.g. N25: no extra flags; N30: BEL_NEMO_REUSE_NM_ALPHA=4; N31: BEL_NEMO_REUSE_HORIZON=1)
systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 \
  env BEL_NEMO_SINGLE_PASS=1 BEL_NEMO_NO_SHADOW=1 BEL_NEMO_EARLY_ROUTE=1 \
      BEL_NEMO_BF16_GEMV=1 BEL_NEMO_BF16_WINDOW=1 BEL_NEMO_BF16_DENSE=1 \
      BEL_NEMO_BF16_EXACT=1 BEL_NEMO_BF16_PROJECTIONS=1 BEL_NEMO_BF16_C42=1 \
      BEL_NEMO_BF16_ROW7=1 BEL_NEMO_BF16_ROWOFF=1 BEL_NEMO_BF16_768=1 \
      BEL_NEMO_ASYNC_EVENT=1 BEL_NEMO_SUBMIT_FIRST=1 BEL_NEMO_REUSE_GPU=1 \
      BEL_NEMO_NO_PF_RESERVE=1 BEL_NEMO_SPLIT2=1 BEL_NEMO_LAYER_PREFILL=1 \
      BEL_NEMO_BASINKV=1 BEL_NEMO_BASINKV_RAM_MIB=1056 BEL_NEMO_SCHED_MODE=1 \
      BEL_NEMO_NSS=$HOME/bench/n10c/nemochonk_experts.nss \
      BEL_NEMO_REUSE=$HOME/bench/n11/fit.bin \
      BEL_NEMO_VICTIM_MIB=10240 BEL_NEMO_REUSE_THRESH=95 \
      BEL_NEMO_ROUTER_BF16=2 BEL_NEMO_MXFP4_FAST=0 BEL_NEMO_NSS_DEPTH=10 \
      BEL_NEMO_HOST_SAMPLE=0 BEL_NEMO_EXP_SEG_KB=256 \
      BEL_NEMO_REUSE_EPOCH=1 BEL_NEMO_REUSE_SLOW_PWR=1.5 BEL_NEMO_REUSE_SLOW_HL=128 \
      BEL_NEMO_PF_RING=12 BEL_NEMO_PF_MIN=512 BEL_PHASE_PREFILL=0 \
      BEL_CONTINUUM_DIR=$HOME/.cache/betelgeuse/continuum \
  ./build-nemo/bin/bel-server -m $HOME/Models/NemoChonk-Nano-95B-A7B.gguf \
      -ngl 99 --cpu-moe -ot '^blk[.][0-9]+[.](attn_(q|k|v|gate|output)|ffn_gate_inp)[.]weight$=CPU' \
      --moe-cache-mib 5376 -c 135168 -b 65536 -ub 32 -ctk f16 -ctv f16 \
      -np 1 -t 6 --no-webui --no-warmup --ctx-checkpoints 0 --port 18462

# 2. Restore the canonical 128K checkpoint (~1.04s with verify_checksums=false, ~4.79s verified):
#    Use expert_mode="empty" (Mode A), "seed" (Mode B + expert_manifest), or "saved" (Mode C).
#    Set restore_reuse_policy=false to start every controller with clean policy history.
curl -sS -X POST http://127.0.0.1:18462/continuum/restore \
  -H 'Content-Type: application/json' \
  -d '{"name":"nemo_128k_analysis_v1","id_slot":0,"expert_mode":"saved","restore_reuse_policy":false,"verify_checksums":false,"return_logits_sha256":true}'

# 3. Verify storage & pinned status at any time:
curl -sS http://127.0.0.1:18462/continuum
```

To continue generation with zero prompt tokens reprocessed, pass the exact 131,072 prompt tokens (from `build_prompt_tokens(18462, 131072, "analysis")` or the `tokens` blob `94fc2db68192e7ed508830143bdcc490b652646eeee93031a72c75a5eb0e6569` inside the store) with `cache_prompt: true`. Expect `timings.cache_n=131072`, `timings.prompt_n=0`, and `logits_sha256=33edd654a3b5954eeab39fa730dd34e5d34114f94e46c807b7375c87d79de306`.

## 8. Reproduction

```bash
# Build
systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 \
  cmake --build build-nemo --target llama-server -j 4

# Core unit tests
ccache g++ -std=c++17 -O2 -Wall -Wextra -Werror -Isrc -Iinclude -Iggml/include -Ivendor \
  tests/test-continuum.cpp src/llama-continuum.cpp -o ~/bench/n32/test_continuum
~/bench/n32/test_continuum

# Short-context parity & fault tests
systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 \
  python3 -u scripts/nemochonk/n32_continuum_test.py short ~/bench/n32/short

# Long 128K checkpoint creation (already completed and pinned - do not re-run unnecessarily)
systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 \
  python3 -u scripts/nemochonk/n32_continuum_test.py long ~/bench/n32/long128k \
  --name nemo_128k_analysis_v1 --length 131072 --gen 128 --bkv-ram 1056 --host 10240 --gpu 5376
```
