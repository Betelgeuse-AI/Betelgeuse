# N36 - Continuum Infinity: Native Context Scaling to 1M

## Summary

N36 establishes genuine populated context scaling for NemoChonk-Nano-95B-A7B from 4,096 to 1,047,552 tokens (within the model's declared 1,048,576 native context cap; zero RoPE tensors/ops in `nemochonk.cpp` or `nemo-prefill.cu`) on a single 12 GB RTX 3060 under strict `MemoryMax=14G` / `MemorySwapMax=0` cgroup governance, without sacrificing expert residency (`5,376 MiB` GPU cache, `11,008 MiB` NB35 host pool, Sentinel enabled).

Key retained components (all gated cleanly behind env flags, preserving N34 canonical attention semantics, native F16 KV values, NB35 + Sentinel, and exact deterministic indexer top-k retrieval):

- **P1 BasinKV bounded-memory upgrades** (`src/llama-basinkv.{h,cpp}`, `ggml/src/ggml-cuda/internal-ops.cu`):
  - Selected-mask D2H gather (`mask_indexed`): copies only `<= topk * 2 = 4 KiB` of mask entries instead of `n_kv * 2 = 2 MiB` at 1M (saving ~16 MiB/token PCIe D2H).
  - Aged frequency-aware clock eviction (`BEL_NEMO_BASINKV_POLICY=1`, default): uses 1 byte in `sub_slot_meta::pad[3]` (4-bit saturating counter, 0..15). Cuts 128K `256 MiB` BasinKV SSD reads from 860.38 MB -> 746.00 MB (-13.3%) and evictions from 144,773 -> 116,850 (-19.3%), raising row hit rate from 93.82% -> 94.60%.
  - Direct Continuum extent backing (`BEL_NEMO_BASINKV_DIRECT_EXTENT=1`, default when SSD-backed in sub-page mode): reads immutable Continuum 8 MiB `basinkv_chunk_v1` blobs directly (`sub_written=2`), writing only new deltas (`sub_written=1`) without upfront `fallocate`. Eliminates scratch copy on restore (-1.9 s at 128K), keeps `delta_bytes=0` and `ssd_w=0.00 MB` on pure decode.
  - O(1) dynamic extent fd cache (`ext_fds` sized up to `min(1280, RLIMIT_NOFILE - 512)` with `ext_to_slot` / `ext_fd_to_slot`): eliminates linear scans and open/close thrashing through 1M (1,024 8 MiB chunks).
- **btrfs `FS_NOCOW_FL` for Continuum blobs** (`src/llama-continuum.{h,cpp}`):
  - `filefrag -v` revealed the pinned 128K `idx_kv` blob was stored as `encoded` 128 KiB `zstd:1` extents on `/home` (`compress=zstd:1`), causing ~156-202 MB/s random 4 KiB `O_DIRECT` throughput vs ~534 MB/s on `FS_NOCOW_FL` scratch files.
  - Added optional `bool nocow = false` to `continuum_store::put_blob_stream` (enabled for new Continuum blobs before first write), lifting BasinKV `64K` random 4K throughput to ~403 MB/s and `idx-infinity` Stage-3 throughput to ~253-260 MB/s.
- **P2 Lightning Indexer Infinity** (`src/llama-idx-infinity.{h,cpp}`, `ggml/src/ggml-cuda/idx-infinity.cu`, wired into `src/models/nemochonk.cpp`, `src/llama-memory-hybrid-idx.{h,cpp}`, `src/llama-model.cpp`, `src/llama-context.{h,cpp}`, `ggml/src/ggml-cuda/nemo-prefill.cu`):
  - Exact 3-stage bounded-memory indexer (`BEL_NEMO_IDX_INFINITY=1`):
    - Stage 1: centered 6-bit codes (100 B/row, SoA-32) auto-split across remaining VRAM (`BEL_NEMO_IDX_VRAM_RESERVE_MIB=512` default) and pinned zero-copy host RAM tail.
    - Stage 2: fixed-scale 6-bit residual (`sc2 = sc1 / 62`, 98 B/row, AoS-24) in pinned zero-copy host RAM.
    - Stage 3: exact F16 keys on SSD (direct Continuum `kv_cache_v1` blob + sparse `O_DIRECT` delta + small in-RAM decode tail), verified via `io_uring` `O_DIRECT`.
  - All error norms round UP in F16 (`idx_f32_to_f16_up`) so Cauchy-Schwarz bounds are strictly sound (zero approximation, zero pruning errors, deterministic `(score desc, slot asc)` tie-breaking, non-finite K rows forced to `+INF` error bound).
  - Keeps standard `kv_cache_v1` Continuum checkpoint format; 100% compatible with existing pinned `nemo_128k_analysis_v1`.
  - Eliminates the hard VRAM OOM cliff at 512K (1,024 MiB F16 `idx_kv`) and 1M (2,048 MiB F16 `idx_kv`): uses **148.9 MiB VRAM + 1,439.7 MiB host RAM** at 1,047,552 tokens.
  - Registers MQA SSD layers with FluxAeros when `nemo_idx_inf != nullptr` even if BasinKV is RAM-only.
  - Adds `tests/test-idx-infinity.cpp` verifying 100% exact 2048/2048 index-set parity on all 64 real captured 128K queries across `vram_all`, `vram_split`, and `host_only` modes plus edge cases (`n_kv <= topk`, masks, non-finite K, uniqueness, determinism, EOF-straddling tail read).

## P0 Baseline Reproduction

Checkpoint: `nemo_128k_analysis_v1` (`529d1a192cba7120eb027df9c521715a2b83aa100508ee2125be0e8d14478e13`, pinned, preserved untouched), NB35 + Sentinel, `11,008 MiB` host, `5,376 MiB` GPU, `1,056 MiB` BasinKV ZC, `verify_checksums=true`, `n=512` greedy:

- `digest=7bd2690cfe18cb36`, `logits_sha256=33edd654a3b5954eeab39fa730dd34e5d34114f94e46c807b7375c87d79de306`
- `expert_gpu_loaded=1685`, `expert_host_loaded=1590`, `graphs_reused=509`
- `overall=14.83 tok/s`, `after128=16.50 tok/s`, `p10_16=11.25 tok/s`, `med_16=15.09 tok/s`
- `nvme_read=74.67 MB/step`, `proc_read=74.55 MB/step`, `restore_wall=11,152.8 ms`
- `vram=11,641 MiB`, `cg_peak=13,633.9 MiB`, `cg_swap=0`

## P1 BasinKV 128K Sweep (`n=128`, `sub_zc=1`, `digest=7bd2690cfe18cb36` on all arms)

| Arm | BasinKV RAM | Policy | Ext | Sched | tok/s | p10_16 | Restore (ms) | `ssd_r` (MB) | `ssd_w` (MB) | Evict | `io_ms` | `hold_ms` | NVMe MB/step | `cg_peak` (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bkv128k_512` | 512 MiB | clock | 0 | 1 | 10.21 | 7.77 | 8,495.8 | 509.22 | 0 | 0 | 994.8 | 1,137.3 | 116.49 | 13,731.7 |
| `bkv128k_256` | 256 MiB | clock | 0 | 1 | 9.59 | 7.58 | 8,555.8 | 860.38 | 0 | 144,773 | 1,612.2 | 1,527.0 | 119.33 | 13,554.4 |
| `p1_ext_clk_m1` | 256 MiB | clock | 1 | 1 | 8.56 | 6.81 | 6,859.9 | 860.38 | 0 | 144,773 | 2,984.6 | 2,535.9 | 120.35 | 12,901.5 |
| `p1_ext_aged_m1` | 256 MiB | aged | 1 | 1 | 8.79 | 7.06 | 6,770.6 | 746.00 | 0 | 116,850 | 2,667.8 | 2,337.5 | 119.52 | 13,825.8 |
| `p1_ext_aged_m2` | 256 MiB | aged | 1 | 2 | 8.45 | 6.73 | 6,819.4 | 746.00 | 0 | 116,850 | 4,433.7 | 537.9 | 118.62 | 13,644.3 |
| `p1_ext_aged_m4` | 256 MiB | aged | 1 | 4 | 8.99 | 7.26 | 6,665.1 | 746.00 | 0 | 116,850 | 3,996.5 | 121.0 | 119.02 | 13,306.6 |
| `p1_ext_aged_m1_fd` | 256 MiB | aged | 1 | 1 | 8.83 | 7.03 | 6,639.1 | 746.00 | 0 | 116,850 | 2,652.3 | 2,311.8 | 118.91 | 12,564.4 |
| `p1_ext_aged_m4_fd` | 256 MiB | aged | 1 | 4 | 8.91 | 7.07 | 6,966.7 | 746.00 | 0 | 116,850 | 4,024.5 | 122.1 | 118.68 | 12,760.1 |

Findings:
- `sched_mode=2` causes concurrent NVMe contention between random 4K KV reads and 256K expert reads (expert eff drops 1.78 -> 1.39 GB/s; KV `io_ms` jumps 2.67 -> 4.43 s). `sched_mode=1` remains the clean default.
- Aged eviction reduces SSD read traffic by 13.3% and evictions by 19.3% on identical output (`digest=7bd2690cfe18cb36`).
- Direct extent backing saves ~1.9 s restore time and writes 0 delta bytes. The remaining gap between `ext=1` (`2,652 ms`, ~281 MB/s) and `ext=0` (`1,612 ms`, ~534 MB/s) on the pre-existing 128K checkpoint reflects btrfs COW/csum overhead across 128 separate non-`NOCOW` 8 MiB files. Newly created `64K`+ checkpoints with `FS_NOCOW_FL` achieved ~403-443 MB/s on `ext=1`.

## P2 Lightning Indexer Infinity Validation

### Unit Test (`tests/test-idx-infinity.cpp`)

- `edge_cases`: PASS (`n_kv <= topk`, `-inf` masks, non-finite K row, uniqueness, determinism).
- `vram_all` (`gpu_rows=131328/131072`, `100.2 MiB VRAM`, `98.2 MiB host`): 64/64 real 128K queries **2048/2048 exact match**, `fb=0`, `avg_cands=8441.7`, `avg_cert=1995.4`, `avg_bnd=105.8`, `ssd_r=28.44 MB` (0.44 MB/q), `io_ms=140.6`, `cpu_ms=2.3`, `op_ms=259.0` (4.05 ms/q), `eof_tail=ok`.
- `vram_split` (`gpu_rows=83872/131072`, `64.0 MiB VRAM`, `134.4 MiB host`): 64/64 exact, `fb=0`, `3.96 ms/q`, `eof_tail=ok`.
- `host_only` (`gpu_rows=0/131072`, `0.0 MiB VRAM`, `198.4 MiB host`): 64/64 exact, `fb=0`, `4.21 ms/q`, `eof_tail=ok`.

### Live 128K Parity (`p2_live.py`, `n=128`, `expert_mode=saved`, `digest=7bd2690cfe18cb36` on all arms)

| Arm | BasinKV RAM | tok/s | p10_16 | Restore (ms) | VRAM (MiB) | `cg_peak` (MiB) | `idx` VRAM/Host | `idx` `ssd_r` / `io_ms` / `op_ms` | `bkv` `ssd_r` / `io_ms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `p2_inf_128k_1056` | 1,056 MiB | 8.54 | 6.95 | 8,339.9 | 11,527 | 13,701.6 | 103.1 / 101.1 MiB | 500.55 MB / 3,199.5 / 5,252.9 | 0.00 / 0.0 |
| `p2_inf_128k_512` | 512 MiB | 7.11 | 5.76 | 7,424.2 | 11,525 | 13,242.8 | 103.1 / 101.1 MiB | 500.53 MB / 2,606.6 / 4,639.2 | 509.30 / 1,792.3 |
| `p2_inf_128k_256` | 256 MiB | 6.78 | 5.73 | 7,376.3 | 11,525 | 13,882.0 | 103.1 / 101.1 MiB | 500.45 MB / 2,634.1 / 4,664.8 | 746.07 / 2,590.5 |

All three live runs had `fb=0`, `delta_bytes=0`, `ssd_w=0.00 MB`, `cg_swap=0`, and identical `avg_cands=9,585.3`, `avg_cert=1,989.3`, `avg_bnd=118.5`. Note `p2_inf_128k_1056` ran before the `nemo_pager_register_mqa_ssd_layer` fix for RAM-only BasinKV + Indexer Infinity, which explains its lower expert eff (1.461 GB/s) and higher `idx_io_ms` (3,199.5 ms vs 2,606.6 ms).

## P3 Populated Context Ladder

### Incremental Continuum Checkpoints (raw N25 `BEL_NEMO_LAYER_PREFILL=1`, `chunk=32768`, `FS_NOCOW_FL` enabled on new blobs)

| Checkpoint | `ckpt_id` | Pinned | Extension | Wall (pp/s) | Engine (pp/s) | Save (s) | Written / Dedup | `cg_peak` (MiB) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `nemo_4k_analysis_v1` | `33a7e6b781b81cfc...` | no | `0 -> 4,096` | 26.7 s (153.7) | 26.6 s (153.8) | 0.8 | 99.9 / 0.0 MB | 12,079.1 |
| `nemo_16k_analysis_v1` | `fee8f78914415d59...` | no | `4K -> 16,384` | 25.3 s (486.0) | 25.1 s (489.5) | 1.4 | 226.1 / 0.0 MB | 12,472.6 |
| `nemo_32k_analysis_v1` | `d8cfa1edb1d86407...` | no | `16K -> 32,768` | 26.0 s (630.8) | 25.4 s (645.7) | 2.3 | 260.1 / 134.2 MB | 12,472.6 |
| `nemo_64k_analysis_v1` | `e55d5e26bf9755aa...` | no | `32K -> 65,536` | 38.4 s (852.8) | 36.2 s (904.3) | 3.9 | 462.4 / 268.4 MB | 12,472.6 |
| `nemo_128k_analysis_v1` | `529d1a192cba7120...` | yes | preserved original | - | - | - | - | - |
| `nemo_256k_analysis_v1` | `c9b99a3323e61599...` | yes | `128K -> 262,144` | 207.8 s (630.6) | 172.2 s (761.0) | 11.8 | 1,675.9 / 1,073.7 MB | 12,943.4 |
| `nemo_512k_analysis_v1` | `f3bceee828860c9d...` | yes | `262K -> 524,288` | 688.2 s (380.9) | 534.0 s (490.9) | 23.1 | 3,293.8 / 2,147.5 MB | 13,433.6 |
| `nemo_1m_analysis_v1` | `d6ebe270dae1f422...` | yes | `524K -> 1,047,552` | 2,262.8 s (231.2) | 1,630.0 s (321.0) | 53.7 | 6,519.3 / 4,295.0 MB | 13,557.2 |

Server caps `n_ctx_slot` at `n_ctx_train=1,048,576`, so the 1M checkpoint populates `1,047,552` tokens (leaving 1,024 tokens inside the native trained window for decode and needle QA). During the `524K -> 1M` extension, `nemo-prefill` `idx` stayed flat at ~218 ms and `attn` at ~0.7 ms per 65K batch even at `p0=983,040`; throughput scaled down only due to linear `bkv_load_prefix` + `idx_load_prefix` re-reads across 8 batches (16.4 GB BasinKV read in the final batch) and `chunk=32768` streaming raw N25 experts twice per 65K batch.

### Ordinary Generation Ladder (NB35 + Sentinel, `host=11,008 MiB`, `gpu=5,376 MiB`, `expert_mode=empty`, `n=256` greedy)

| Arm | Context | BasinKV RAM | Overall tok/s | `after128` tok/s | p10_16 | Restore (ms) | Exp / BKV / Idx (MB/tok) | Comb NVMe (MB/tok) | `idx_op` / `idx_io` (ms/tok) | `bkv_io` (ms/tok) | `idx` VRAM+Host (MiB) | `avg_cands` / `avg_bnd` | VRAM (MiB) | `cg_peak` (MiB, swap) | `comb_hit` after128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `l_4k` | 4,096 | 512 | 8.79 | 12.65 | 6.05 | 110.0 | 118.02 / 0.00 / 1.59 | 116.35 | 11.2 / 6.2 | 0.0 | 6.3 + 6.1 | 3,186 / 58.5 | 11,411 | 13,128 (0) | 93.39% |
| `l_16k` | 16,384 | 512 | 9.21 | 12.72 | 5.88 | 279.1 | 96.68 / 0.00 / 3.08 | 96.20 | 18.2 / 11.9 | 0.0 | 15.6 + 15.3 | 5,354 / 97.5 | 11,421 | 13,366 (0) | 94.98% |
| `l_32k` | 32,768 | 512 | 8.89 | 12.70 | 5.38 | 512.6 | 97.26 / 0.00 / 3.78 | 97.65 | 22.2 / 14.3 | 0.0 | 28.1 + 27.6 | 6,817 / 117.6 | 11,439 | 13,501 (0) | 95.66% |
| `l_64k` | 65,536 | 512 | 8.44 | 11.60 | 6.68 | 533.8 | 91.77 / 2.06 / 4.35 | 94.69 | 27.9 / 17.2 | 5.1 | 53.1 + 52.1 | 8,257 / 133.5 | 11,473 | 13,588 (0) | 95.84% |
| `l_128k`* | 131,072 | 512 | 6.46 | 7.80 | 4.25 | 1,011.8 | 120.69 / 3.46 / 4.36 | 125.43 | 38.9 / 22.8 | 13.3 | 103.1 + 101.1 | 10,086 / 131.2 | 11,525 | 13,308 (0) | 91.45% |
| `l_256k` | 262,144 | 512 | 5.76 | 7.22 | 4.12 | 1,895.7 | 90.96 / 12.33 / 5.93 | 105.48 | 50.0 / 28.0 | 40.8 | 148.9 + 253.3 | 13,723 / 181.0 | 11,563 | 13,785 (0) | 96.36% |
| `l_512k` | 524,288 | 512 | 5.13 | 6.33 | 4.06 | 3,837.1 | 89.01 / 18.23 / 6.92 | 111.18 | 62.7 / 25.7 | 46.8 | 148.9 + 649.3 | 19,720 / 210.6 | 11,569 | 13,810 (0) | 96.25% |
| `l_512k_b256` | 524,288 | 256 | 4.79 | 5.74 | 3.88 | 3,790.1 | 89.01 / 24.79 / 6.92 | 116.95 | 62.6 / 25.6 | 61.7 | 148.9 + 649.3 | 19,720 / 210.6 | 11,567 | 14,019 (0) | 96.25% |
| `l_1m_b256` | 1,047,552 | 256 | 3.85 | 4.44 | 3.30 | 7,564.7 | 89.54 / 27.33 / 9.88 | 126.80 | 106.3 / 37.6 | 61.8 | 148.9 + 1,439.7 | 46,609 / 304.4 | 11,569 | 14,030 (0) | 96.06% |

`*` `l_128k` uses the preserved original `zstd:1`-encoded `nemo_128k_analysis_v1` blobs; all other rungs use `FS_NOCOW_FL`.

Key observations:
- Across a **256x context increase** (`4,096 -> 1,047,552` tokens), peak VRAM grew by only **+158 MiB** (`11,411 -> 11,569 MiB`), expert residency remained fully preserved (`1,685` GPU + `3,559-3,565` host, `96.06%` combined hit rate after warm-up at 1M), `idx_fb=0` everywhere, and sustained decode dropped only **2.85x** (`12.65 -> 4.44 tok/s`).
- `l_512k` (`512 MiB`) and `l_512k_b256` (`256 MiB`) produced identical outputs (`digest=e963f341a597b469`).
- At `1,047,552` tokens, `l_1m_b256` (`256 MiB` BasinKV = 3.1% of the 8 GiB KV cache) stayed comfortably within `MemoryMax=14G` (`cg_peak=14,030 MiB`, `cg_swap=0`). `l_1m_b512` (`512 MiB` BasinKV + `1,440 MiB` Infinity + `11,008 MiB` NB35 + `~530 MiB` anon = `~13.5 GiB` anon) completed `256` tokens (`n_tokens=1,047,807`, `graphs_reused=254`, `0/0` reallocs) but hit severe page-cache thrashing near the 14 GiB cgroup cap on tokens 244-255 (`0.38 tok/s` overall). Thus `256 MiB` BasinKV is the recommended 1M budget under `MemoryMax=14G` with full `11,008 MiB` host experts.
- Component breakdown at `1,047,552` (`l_1m_b256`, 260 ms/tok overall, 225 ms/tok after warm-up): `idx-infinity` `106.3 ms/tok` (`37.6 ms` Stage-3 SSD + `68.7 ms` Stage-1/2 scan over VRAM + mapped host tail + 3 sync barriers), BasinKV `61.8 ms/tok` (`27.33 MB/tok` @ 443 MB/s), expert exposed wait `25.0 ms/tok` after warm-up (`57.2 ms/tok` overall).

## Rejected Approaches

- Lossless compression of raw F16 `idx_kv` (entropy floor ~13.49/16 bits; zlib level 1 expands 1.04-1.06x).
- Contiguous/k-means ball and AABB bounds on 128-D `idx_kv` (kept 96-100% of rows).
- PCA 16/32/64 residual bounds (kept 99.98-100% of rows).
- Hadamard rotation before INT4/5/6/8 centered quantization (no reduction vs unrotated centered).
- `ctr_sym_4b` / `3b` / `2b` Stage-1 bounds (85.7-100% kept).
- `ctr_sym_8b` alone + SSD F16 (~1,660 boundary rows/layer at 1M -> ~51 MB random 4K/tok).
- Moving `output.weight` or shared experts to host RAM (~45-56 ms/tok PCIe penalty).
- `sched_mode=2` for mixed KV + expert SSD I/O (NVMe contention hurt both streams).

## Not Executed (Stopped by User Request)

Runs were halted cleanly after `l_1m_b256` and `l_1m_b512` finished decode. Deferred items with ready harnesses in `~/bench/n36/`:

- Standalone `-ub 1` needle retrieval QA (`run_needles.py`) for `Cobalt-19 / AMBER-QUASAR-7391` (128K), `Beryl-42 / ORBIT-LANTERN-8842` (256K), and `Quartz-77 / CRIMSON-VECTOR-2607` (1M). Note the initial inline needle check in `p3_bench.py` aborted because it passed `expert_mode='keep'` instead of `'preserve'` and ran a multi-token question prompt under `-ub 32` (bypassing `n_tokens==1` `nemo_idx_inf`).
- Fixed-128K P4 temperature (`0.0..1.0`) and `top-p`/`top-k`/`min-p` sampling sweeps across coding, analytical reasoning, and prose (`p4_sampling.py`).
- Matched teacher-forced continuation alongside genuine ordinary generation.
- Testing `BEL_NEMO_IDX_INFINITY` multi-token prompt append (currently handled by `nemo-prefill` for `>= 512` tokens or `-ub 1` for short suffixes).

## Resource Governance

- All builds, unit tests, extensions, and decode benchmarks ran under `MemoryMax=14G`, `MemorySwapMax=0`, exclusive GPU access, and `ccache`.
- Quota checkpoints (`agy usage`): `13:00 IST` 93% wk / 72% 5h -> `13:17 IST` 89% wk / 56% 5h -> `13:29 IST` 85% wk / 41% 5h -> `14:00 IST` 82% wk / 29% 5h -> `14:22 IST` 81% wk / 26% 5h -> `14:41 IST` 80% wk / 22% 5h -> `15:01 IST` 79% wk / 19% 5h.
- GPU verified idle at completion.
