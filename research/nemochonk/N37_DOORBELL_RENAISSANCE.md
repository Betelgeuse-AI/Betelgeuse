# N37 - Doorbell Renaissance: Unified Native Execution and Long-Context Latency Recovery

## Summary

N37 recovers long-context ordinary decode latency for NemoChonk-Nano-95B-A7B from 4.44 tok/s (`after128`, N36 `l_1m_b256`) to **10.65 tok/s sustained (`after128`, `n=512`)** at **1,047,552 populated tokens** (overall 3.85 -> 9.03 tok/s, rolling `p10_16` 3.30 -> 7.01 tok/s, tokens `384..448` averaging 11.32 tok/s) on a single 12 GiB RTX 3060, 15 GiB single-channel DDR4-3200 host RAM, and DRAM-less NVMe (`Foxin 512 GB`, btrfs `compress=zstd:1`) under strict `MemoryMax=14G` / `MemorySwapMax=0` cgroup governance. Across the full populated context ladder (`4K -> 1,047,552`), every rung matches its N36 digest bit-for-bit with zero reprocessed prefix tokens (`prompt_n=0`), zero swap (`cg_swap=0`), zero indexer fallbacks (`idx_fb=0`), and 3/3 exact early/middle/late needle retrieval at 1M.

| Context | N36 `after128` | N37 `after128` | Speedup | N36 overall | N37 overall | N36 `p10_16` | N37 `p10_16` | Digest (matched) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 4,096 (`l37_4k`) | 12.65 | 14.29 | +13.0% | 8.79 | 9.80 | 6.05 | 6.67 | `9482e18b071ce65a` |
| 131,072 (`l37_128k_b512`) | 7.80 | 11.54 | +47.9% | 6.46 | 8.99 | 4.25 | 5.41 | `7bd2690cfe18cb36` |
| 262,144 (`l37_256k_b512`) | 7.22 | 13.46 | +86.4% | 5.76 | 9.30 | 4.12 | 5.69 | `66f96c24baf8f2d2` |
| 524,288 (`l37_512k_b1024`) | 6.33 | 13.16 | +107.9% | 5.13 | 9.30 | 4.06 | 6.16 | `e963f341a597b469` |
| 1,047,552 (`l37_1m_b1536_n512`) | 4.44 | 10.65 | +139.9% | 3.85 | 9.03 | 3.30 | 7.01 | `7c499fbf4aca572c` |

Note: all retained N37 changes preserve native MXFP4 expert weights with E8M0 scales, native BF16/FP32 semantics, native F16 BasinKV values, zero approximate routing, zero approximate attention selection, and deterministic `(score desc, slot asc)` top-k ordering.

## Historical Doorbell Audit

Git history at `dc2c2bc83` (`v0.7.0-alpha-orionis`) and `20d2b6c` (`v0.6.0-alpha-orionis`) was inspected directly (`src/moe_doorbell.{h,cu}`, `src/moe_pager.{h,cpp}`, `src/moe_predictor.{h,cu}`, `docs/fluxaeros.md`).

- **Inherited mechanisms**: global ClassLRU / frequency-aware residency, early-route asynchronous submission overlapping attention/mixer work, completion-driven H2D DMA (`cudaMemcpyAsync`), and split event callbacks (`src/llama-fluxaeros-io.h`, `src/llama-nemo-pager.h`).
- **Abandoned mechanisms**: the old 3-projection (`gate/up/down`) layout, layer-partitioned VRAM pools, `qwen4exp` 48-layer/512-expert ABI, cooperative `moe_conveyor_kernel`, and synchronous `DoorbellPrekick` spin-waiting.
- **Why rejected in N05**: rejection targeted the incompatible 3-projection fixed 8-bit representation, rigid per-layer VRAM partitioning, and spin-wait ABI - not the underlying dependency-driven scheduling principles. Those scheduling principles (early dispatch, non-blocking overlap, completion-driven H2D, and queue arbitration) transfer directly to NemoChonk MXFP4.

## P0 - Hardware Roofline and Real Critical Path

### Microbenchmarks (`/home/zyxciss/bench/n37/`)

1. **Foxin NVMe (`O_DIRECT`, `io_uring`, disjoint RNG seeds, `nvme_p0_clean.cpp`, `nvme_bw_lab.cpp`)**:
   - `kv_rnd_4k` (`qd=64`, `n=4096`): `377.4 MB/s`, `92.1 kIOPS` (`idx 4K b834 qd32 -> qd64`: `11.44 -> 9.58 ms`, +19.5%; `bkv 4K b834 qd32 -> qd64`: `11.53 -> 10.47 ms`, +10.1%).
   - `kv_rnd_8k` (`qd=64`, `n=2048`): `509.5 MB/s`, `62.2 kIOPS` (-32.5% IOPS vs 4K).
   - `kv_rnd_16k` (`qd=64`, `n=1024`): `698.8 MB/s`, `42.7 kIOPS` (-53.6% IOPS vs 4K).
   - `idx 1K b304 qd64`: `69.0 kIOPS` (-11% vs 4K); `kv_rnd_2k qd64`: `68.5 kIOPS`.
   - `exp_rnd_256k_qd32`: `728.6 MB/s` vs `exp_rnd_1m_qd8`: `1,157.1 MB/s` (+58.8%) vs `exp_rnd_3m_qd8`: `1,518.6 MB/s` (+108.4%).
   - `exp_seq_256k_qd32`: `1,858.9 MB/s`; `exp_seq_1m_qd8`: `1,964.6 MB/s`.
   - Takeaway: `4 KiB` is the random IOPS sweet spot for sparse KV on this drive, while whole-expert reads (`3.2 MiB`, `BEL_NEMO_EXP_SEG_KB=0`) beat `256 KiB` segments when not starved by massive random 4K bursts.

2. **PCIe / DDR4 Bandwidth (`idx_p0_bench2.cu`)**:
   - Mapped-host `uint4` read (82 MB): `24.10 GB/s` (single-channel DDR4-3200 ceiling).
   - `cudaMemcpyAsync` H2D (82 MB): `24.52 GB/s`.
   - VRAM `uint4` read (82 MB): `375.7 GB/s`.

3. **Exclusive Critical Path (N36 `l_1m_b256` -> N37 `a4_n256_b512`)**:
   - In N36 `l_1m_b256` (`225 ms/tok` `after128`, `4.44 tok/s`), timers were nearly serialized under `sched_mode=1`: `idx_op=106.3 ms/t` (`io=37.6 ms`, Stage-1/2 scan + syncs `68.7 ms`), `bkv_io=61.8 ms/t` (`27.33 MB/t`), `exp_wait=25.0 ms/t` (`~41 MB/t` after warm-up), remaining GPU/CPU `~32 ms/t`.
   - Profiling `a4_n256_b512` (`118.6 ms/t` `after128`, `8.43 tok/s`) confirmed `between_us=100.03 ms/t`, `d2h_sync_us=17.91 ms/t`, `plan_us=0.12 ms/t`, `upload_us=0.75 ms/t` (sum `118.81 ms/t` matches wall clock within 0.2%). Per-layer `wait_before_us` split was `mqa=4.56 ms/t` (2.39 SSD experts/tok) vs `non-mqa=21.81 ms/t` (10.40 SSD experts/tok).
   - Key asymmetry discovered: **1 MB of random 4K BasinKV costs ~3.94x more SSD time than 1 MB of sequential/whole-expert reads** (`381 MB/s` vs `1,500 MB/s`).

## P1 - Lightning Indexer Infinity Acceleration

Implemented in `src/llama-idx-infinity.{h,cpp}` and `ggml/src/ggml-cuda/idx-infinity.cu`:

1. **Zero-spill Stage-1/Stage-2 rewrite**: N36's `idx_inf_stage1_kernel` spilled **1,520 B/thread** to local memory (128 regs) because `sq[0..3]` pointers escaped into `idx_dot4_group4`. Rewriting with `__shared__ float4 sq[128]` reduced spills to **0 B** (61 regs), speeding up 1M VRAM Stage-1 from `5.595 -> 0.331 ms/query` (16.9x) in microbench (`316.0 GB/s`).
2. **VRAM-resident Stage-1 placement**: Keeping Stage-1 SoA-32 in mapped DDR4 caused both `s1w=32.9 ms/t` AND `s2w=28.4 ms/t` (16x cache-line amplification on random candidate reads). Lowering `BEL_NEMO_IDX_VRAM_RESERVE_MIB=256` and trading `512-768 MiB` of expert cache (`gpu=5376 -> 4608/4864 MiB`) places 100% of 1M Stage-1 (`802.3 MiB`) in VRAM, cutting `s1w` from `32.9 -> 4.0 ms/t` with virtually unchanged combined hit rate.
3. **Exact ReLU active-subset Cauchy-Schwarz (`BEL_NEMO_IDX_SUBSET_CS=1`, default)**: Handles mixed-sign `w` across all 4 heads and tightens Stage-1/Stage-2 bounds with zero extra bytes. On 1M (`a0 -> a1`), average candidates fell `48,319.7 -> 24,195.7` (-49.9%).
4. **Higher-precision residual Stage-2 (`BEL_NEMO_IDX_S2_BITS=8` and `12`)**:
   - `S2=8`: raw `int8_t[128]` (`130 B/row`, `1,043 MiB` host at 1M), `sc2 = sc1 / 254.0f`.
   - `S2=12`: planar 3-slice 12-bit signed residual (`194 B/row`, `1,556.5 MiB` host at 1M), `sc2 = sc1 / 4094.0f`.
5. **Coalesced warp-cooperative Stage-2 (`idx_inf_stage2_coop_kernel`)**:
   - `S2=8`: 8 lanes/candidate reading `uint4` (`8 x 16 B = 128 B` exact coalesced PCIe burst), cutting live 1M `s2w` from `2,133.3 -> 539.7 ms` (**3.95x faster**).
   - `S2=12`: 16 lanes/candidate reading 3 planar `uint32_t` slices (`16 x 4 B = 64 B` exact stride-1 bursts), live 1M `s2w = 752.9 ms` (2.83x faster than uncoalesced `8b` while fetching 1.5x more bytes).
   - Uniform loop bounds (`n_round`) guarantee zero warp divergence deadlock on `__shfl_xor_sync`.
6. **Rigorous Higham FP32 rounding bound (`eps_c`)**: Profiling all 8 layers of `nemo_128k_analysis_v1` showed the old `eps_c = 5e-5f * (smu_norm + 16.0f)` (`~0.00127`) was **21.9x larger** than `S2=12`'s median residual norm (`0.000058`). Replacing it in `idx_inf_stage2_coop_kernel` with the Higham worst-case bound `1.6e-5f * (smu_norm + 351.0f * sc1)` (`2 * gamma_128`, `351 >= sqrt(128) * 31`) and `eps_w = 1e-5f * (sum|wd| + 0.01f)` cut `S2=12` boundary rows from `19.7 -> 8.9` in Python and `21.0 -> 10.1` in `test-idx-infinity` with zero approximation.
7. **Stage-3 `io_uring` tuning**: Default `s3_qd=64`, `s3_wait_min=8`, `s3_coalesce_iov=32` with `readv` coalescing, plus `posix_fadvise(bfd, 0, 0, POSIX_FADV_DONTNEED)` after Continuum import to avoid polluting cgroup page cache.

### Unit Test Verification (`test-idx-infinity`, 64 real 128K queries, `SUBSET_CS=1`, `qd=64`, `wm=8`)

Every configuration passed `edge_cases`, `vram_all`, `vram_split`, and `host_only` with **`exact_match=2048/2048` on all 64/64 queries**, `fb=0`, `eof_tail=ok`:

| Config (`vram_all`, 128K) | `vram` / `host` (MiB) | `avg_cands` | `avg_cert` | `avg_bnd` | `ssd_r` (MB) | `io_ms` | `s2w` (ms) | `op_ms` (ms/q) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| N36 baseline (`S2=6`, `subcs=0`, old `eps_c`) | 100.2 / 98.2 | 8,441.7 | 1,995.4 | 105.8 | 28.44 | 140.6 | - | 259.0 (4.05) |
| N37 `S2=6`, `subcs=1` | 100.2 / 98.2 | 5,201.0 | 2,009.9 | 75.5 | 20.46 | 104.0 | 10.6 | 139.0 (2.17) |
| N37 `S2=8`, `subcs=1`, old `eps_c` | 100.2 / 130.3 | 5,201.0 | 2,030.5 | 33.4 | 9.20 | 58.5 | 6.7 | 88.5 (1.38) |
| N37 `S2=8`, `subcs=1`, Higham `eps_c` | 100.2 / 130.3 | 5,200.9 | 2,035.5 | 23.6 | 6.55 | 47.0 | 6.7 | 76.5 (1.20) |
| N37 `S2=12`, `subcs=1`, old `eps_c` | 100.2 / 194.4 | 5,201.0 | 2,036.6 | 21.0 | 5.84 | 43.8 | 7.6 | 74.4 (1.16) |
| **N37 `S2=12`, `subcs=1`, Higham `eps_c`** | 100.2 / 194.4 | 5,200.9 | 2,042.2 | **10.1** | **2.85 (-90.0%)** | **30.7** | 7.6 | **60.9 (0.95)** |

## P2 - BasinKV Latency Recovery

Implemented in `src/llama-basinkv.{h,cpp}`:

- **Interleaved `kv4k` sidecar mode (`BEL_NEMO_BASINKV_KV4K_FILE=<path>`)**: Packs 4 consecutive tokens `[K:512B, V:512B]` into each 4 KiB page (`FS_NOCOW_FL`), validated against `<path>.meta` JSON (`basinkv_meta_sha`, `n_mqa`, `n_tokens`, `valid_pages`, `bytes`). Cuts every isolated KV miss from 2 separate 4 KiB reads (K + V) to 1 single 4 KiB read with zero CUDA kernel changes (`nemo_basinkv_mqa_sub_zc_splitk_kernel` already addresses `pool_base + size_t(ref) * 512ULL`).
- Sidecars built directly from existing Continuum checkpoints (preserving Continuum untouched): `kv4k_128k.bin` (1.00 GiB, 2.7 s), `kv4k_256k.bin` (2.00 GiB, 4.8 s), `kv4k_512k.bin` (4.00 GiB, 21.4 s), `kv4k_1m.bin` (7.99 GiB, 35.1 s).
- **Fixed `log_summary` mislabel** in `src/llama-basinkv.cpp` so it prints `kv1k` / `kv4k` / `sub4k` / `page256k` accurately and reports `ext=1` when `kv4k_base_fd >= 0`.
- **Guarded `continuum_export`** to fail closed in `kv4k`/`kv1k` read-sidecar mode.
- **Rebalancing host RAM for random 4K vs sequential 256K**: Because random 4K KV costs ~3.94x more SSD time/MB than 256K experts, trading host expert cache (`11,008 -> 9,472 MiB`) to grow `kv4k` BasinKV (`512 -> 1,536 MiB`) cut 1M `bkv` traffic `12.81 -> 7.96 MB/t` (`6.67 MB/t` over `n=512`), lifting `after128` speed substantially before hitting diminishing returns at `2,048 MiB`.

## P3 - Doorbell V2 and Scheduling Findings

Added `MODE_DOORBELL_V2 = 5` (`BEL_NEMO_V2_PRE_QD`, `BEL_NEMO_V2_KV_QD`) to `src/llama-fluxaeros-io.h` and `src/llama-nemo-pager.h`, pacing Q1 expert segments during MQA indexer scan and capping (or pausing when `v2_kv_qd=0`) Q1 during `kv_io_busy`, then immediately resuming full QD on `KV_EV_DONE` / `KV_EV_NO_MISS`.

Crucial empirical finding across matched 1M `n=256` runs (`S2=12`, `bkv=1536`, `host=9472`, `gpu=4864`, `digest=7c499fbf4aca572c`):

| Arm | Sched Mode | `seg_kb` | Overall tok/s | `after128` tok/s | `idx_io` (ms/t) | `bkv_io` (ms/t) | `exp_wait a128` (ms/t) | `hold` (ms/t) | `exp_eff` (GB/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`a17`** | **`0` (concurrent, no hold)** | **`0` (3.2M)** | **7.79** | **10.31** | 14.06 | 25.78 | **24.60** | 0.0 | 1.234 |
| `a20` | `5` (`pre=2, kv=32`) | `256` | 7.47 | 10.01 | 5.35 | 23.21 | 32.88 | 0.0 | 1.142 |
| `a19` | `1` (hold) | `0` (3.2M) | 7.45 | 9.94 | 5.30 | 23.42 | 34.10 | 22.18 | 1.522 |
| `a21` | `5` (`pre=0, kv=0`) | `256` | 7.43 | 9.87 | 5.28 | 23.08 | 34.21 | 0.0 | 1.130 |

Why `mode=0` + `seg_kb=0` beat `mode=1` and `mode=5`: N36 preferred `mode=1` when `idx_io + bkv_io` flooded the NVMe queue with `99.4 ms/t` of random 4K reads. Once N37 cut `idx` SSD traffic 10x (`9.88 -> 1.01 MB/t`) and `bkv` SSD traffic 3.4x (`27.33 -> 7.96 MB/t`), `mode=1` serialized `idx` (`5.30`) + `bkv` (`23.42`) + `exp` (`34.10`) = `62.82 ms/t`, whereas `mode=0` + `seg_kb=0` overlapped whole 3.2 MiB expert reads behind `idx_io` and `bkv_io` (`exp_wait` overall dropped `-18.05 ms/t` while `idx_io + bkv_io` rose only `+11.12 ms/t`), winning wall-clock latency by **-6.0 ms/t overall (+0.37 tok/s `after128`)**.

## P4 - Matched 1M A/B Progression (`nemo_1m_analysis_v1`, `prompt_n=0`, `cg_swap=0`)

### `n=64` Isolated & Combined (`digest=e4ec0a3629e8c5aa` on all arms)

| Arm | `gpu/host/bkv` | Key change | tok/s | `ms/t` | `idx_op / io` | `bkv_mb / io` | `exp_wait` | `cg_peak` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `a0_n36_nospill` | 5376/11008/256 | N36 logic, 0-spill S1 | 2.91 | 343.2 | 92.13 / 28.13 | 28.62 / 74.49 | 141.35 | 14,032 |
| `a1_p1_subcs_qd64` | 5376/11008/256 | + `subsetCS=1`, `qd=64` | 3.08 | 324.6 | 73.26 / 21.51 | 28.63 / 72.37 | - | 13,973 |
| `a2_p1_s2_8b_vram1m` | 4608/11008/256 | + `S2=8`, VRAM S1 | 3.76 | 265.6 | 25.90 / 10.79 | 28.58 / 69.79 | 134.98 | 13,693 |
| `a3_p2_kv4k_256_only` | 5376/11008/256 | `kv4k 256` only | 3.29 | 303.9 | 92.18 / 28.37 | 16.28 / 41.03 | - | 14,294 |
| `a4_p1_p2_combined_b512` | 4608/11008/512 | P1 + `kv4k 512` | 4.32 | 231.7 | 26.58 / 11.39 | 14.43 / 37.03 | 135.28 | 14,322 |
| `a5_kv1k_512_m1` | 4608/11008/512 | `kv1k`, `m1` (rejected) | 3.57 | 280.3 | 26.67 / 11.45 | 6.54 / 77.78 | 140.45 | 13,963 |
| `a6_kv1k_512_m0` | 4608/11008/512 | `kv1k`, `m0` (rejected) | 3.72 | 269.0 | 40.28 / 24.22 | 6.54 / 78.73 | 113.66 | 14,023 |
| `a7_kv1k_512_m5_q8` | 4608/11008/512 | `kv1k`, `m5` (rejected) | 3.67 | 272.2 | 27.10 / 11.41 | 6.54 / 79.51 | 130.48 | 14,023 |

### `n=256` Architecture & Pareto Sweep (`digest=7c499fbf4aca572c` on all arms)

| Arm | `gpu/host/bkv` | Mode / `S2` / `seg` | tok/s | `a128` | `p10` | `idx_mb` (`op/io`, `s2w`) | `bkv_mb` (`io`, ops) | `ew a128` | `hit a128` | `cg_peak` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `a4_n256_b512` | 4608/11008/512 | m1 / 8b / 256 | 6.69 | 8.43 | 5.31 | 2.91 (26.09/10.95, 7.98) | 12.81 (33.64, 754K) | 27.19 | 95.43% | 14,048 |
| `a8_kv4k_512_m0_n256` | 4608/11008/512 | m0 / 8b / 256 | 6.86 | 8.67 | 5.52 | 2.91 (31.59/15.99, 8.38) | 12.81 (34.27, 754K) | 20.98 | 95.43% | 14,015 |
| `a9_kv4k_512_m5_q8_n256` | 4608/11008/512 | m5 / 8b / 256 | 6.83 | 8.57 | 5.52 | 2.91 (26.62/11.17, 8.28) | 12.81 (33.68, 754K) | 24.41 | 95.43% | 14,049 |
| `a10_kv1k_512_m0_n256` | 4608/11008/512 | m0 / 8b / `kv1k` | 5.65 | 7.04 | 4.63 | 2.91 (32.06/16.44, 8.37) | 5.02 (62.61, 1.10M) | 21.21 | 95.43% | 14,129 |
| `a11_kv4k_512_m0_seg0_n256` | 4608/11008/512 | m0 / 8b / 0 | 6.97 | 8.77 | 5.71 | 2.91 (34.18/18.57, 8.42) | 12.81 (34.76, 754K) | 20.23 | 95.43% | 14,137 |
| `a12_kv4k_1024_h10496_g4864` | 4864/10496/1024 | m0 / 8b / 0 | 7.25 | 9.39 | 5.51 | 2.91 (31.43/15.90, 8.37) | 9.36 (26.64, 551K) | 19.98 | 95.18% | 14,322 |
| `a13_kv4k_1536_h9984_g4864` | 4864/9984/1536 | m0 / 8b / 0 | 7.21 | 9.53 | 5.47 | 2.91 (31.99/16.46, 8.37) | 7.97 (23.55, 469K) | 23.24 | 94.65% | 14,322 |
| `a14_kv4k_2048_h9472_g4864` | 4864/9472/2048 | m0 / 8b / 0 | 7.02 | 9.38 | 5.41 | 2.91 (32.58/17.02, 8.39) | 7.86 (23.99, 462K) | 25.36 | 94.04% | 14,322 |
| `a15_coop_s2_8_b1024_m0` | 4864/10496/1024 | m0 / 8b-coop / 0 | 7.43 | 9.84 | 5.70 | 2.42 (28.57/19.30, 2.12) | 9.35 (28.62, 551K) | 20.45 | 95.18% | 14,032 |
| `a16_coop_s2_12_b1024_h9984_m0` | 4864/9984/1024 | m0 / 12b-coop / 0 | 7.64 | 9.94 | 5.90 | 1.01 (23.67/13.74, 2.95) | 9.35 (29.21, 551K) | 22.43 | 94.65% | 14,032 |
| **`a17_coop_s2_12_b1536_h9472_m0`** | **4864/9472/1536** | **m0 / 12b-coop / 0** | **7.79** | **10.31** | **5.94** | **1.01 (23.99/14.06, 2.96)** | **7.96 (25.78, 468K)** | **24.60** | 94.05% | 14,074 |
| `a18_coop_s2_12_b1024_h9984_m5` | 4864/9984/1024 | m5 / 12b-coop / 256 | 7.64 | 9.96 | 5.82 | 1.01 (16.12/6.21, 2.95) | 9.35 (26.18, 551K) | 26.51 | 94.65% | 14,074 |

Note: `s2w` per token is `idx_prof s2w / (n_gen - 1)`. Total usable CUDA VRAM on this RTX 3060 is `11,909 MiB`, so `gpu_mib=4864` (`11,693 MiB` used with `idx_v=802.3 MiB`) leaves `216 MiB` free and is the ceiling for 100% VRAM Stage-1 at 1M.

## P5 - Validation Ladder and Needle Retrieval

### Full Context Ladder (`prompt_n=0`, `cg_swap=0`, `idx_fb=0`, `mode=0`, `seg_kb=0`, `S2=12`, `SUBSET_CS=1`)

| Arm | Context | `n` | `gpu/host/bkv` | Restore (ms) | Overall | `after128` | `p10_16` | NVMe MB/t | `exp` / `bkv` / `idx` MB/t | `idx op/io` | `bkv io` | `ew a128` | `hit a128` | VRAM | `cg_peak` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `l37_4k` | 4,096 | 256 | 5376/11008/512 ZC | 97.3 | 9.80 | 14.29 | 6.67 | 114.54 | 117.76 / 0.00 / 0.22 | 19.75 / 15.67 | 0.00 | 27.34 | 93.40% | 11,383 | 13,960 |
| `l37_128k_zc1056_classic` | 131,072 | 256 | 5376/11008/1056 ZC (saved, `INF=0`) | 8,431.2 | 11.47 | 12.92 | 8.95 | 95.74 | 99.13 / 0.00 / - | - | 0.00 | 48.05 | 91.37% | 11,641 | 13,583 |
| `l37_128k_zc1056` | 131,072 | 256 | 5376/11008/1056 ZC (saved, `INF=1`) | 8,886.7 | 10.88 | 12.16 | 8.60 | 96.23 | 98.65 / 0.00 / 0.44 | 20.97 / 15.84 | 0.00 | 34.54 | 91.45% | 11,499 | 13,977 |
| `l37_128k_b512` | 131,072 | 256 | 5376/11008/512 `kv4k` | 985.8 | 8.99 | 11.54 | 5.41 | 120.21 | 120.60 / 2.25 / 0.44 | 22.78 / 17.71 | 7.23 | 34.18 | 91.48% | 11,497 | 13,977 |
| `l37_256k_b512` | 262,144 | 256 | 5376/11008/512 `kv4k` | 1,870.2 | 9.30 | 13.46 | 5.69 | 96.14 | 90.96 / 8.10 / 0.60 | 20.44 / 14.84 | 18.22 | 15.08 | 96.38% | 11,607 | 13,977 |
| `l37_512k_b1024` | 524,288 | 256 | 4864/10752/1024 `kv4k` | 3,755.7 | 9.30 | 13.16 | 6.16 | 96.17 | 91.61 / 7.33 / 0.70 | 22.79 / 16.03 | 15.27 | 17.58 | 95.68% | 11,307 | 14,021 |
| **`l37_1m_b1536_n512`** | **1,047,552** | **512** | **4864/9472/1536 `kv4k`** | **7,623.2** | **9.03** | **10.65** | **7.01** | **78.89** | **70.96 / 6.67 / 1.01** | **22.46 / 12.55** | **21.68** | **20.69** | **94.96%** | **11,693** | **14,036** |

All 7 runs matched N36 digests bit-for-bit (`9482e18b071ce65a`, `7bd2690cfe18cb36`, `66f96c24baf8f2d2`, `e963f341a597b469`, `7c499fbf4aca572c`). `l37_128k_zc1056_classic` vs `l37_128k_zc1056` confirms `IDX_INFINITY=1` costs only ~0.59 tok/s (4.7 ms/t) on `n=256` while saving 142 MiB VRAM.

### 1M Sustained Warm-Up Curve (`l37_1m_b1536_n512`)

| Token window | `comb_hit` | `ssd_exp/tok` | `exp_wait` (ms/t) | Est. wall (ms/t) | Est. tok/s |
|---|---:|---:|---:|---:|---:|
| `0..64` | 77.14% | 64.02 | 92.35 | 344.1 | 2.91 |
| `64..128` | 92.81% | 20.14 | 29.07 | 109.3 | 9.15 |
| `128..192` | 93.83% | 17.28 | 25.78 | 100.9 | 9.91 |
| `192..256` | 94.27% | 16.03 | 24.24 | 97.8 | 10.22 |
| `256..320` | 95.10% | 13.72 | 20.19 | 94.5 | 10.59 |
| `320..384` | 95.40% | 12.89 | 18.18 | 91.0 | 10.99 |
| `384..448` | 95.88% | 11.55 | 16.30 | 88.3 | 11.32 |
| `448..511` | 95.28% | 13.21 | 19.35 | 91.0 | 10.99 |

### 1M Early / Middle / Late Needle Retrieval (`run_needles_1m.py`, `-ub 1`, `kv4k_1m.bin`, `S2=12`, `bkv=1536`)

- `early` (`Cobalt-19`): **PASS** (`prompt_n=26`, output `AMBER-QUASAR-7391`)
- `mid` (`Beryl-42`): **PASS** (`prompt_n=26`, output `ORBIT-LANTERN-8842`)
- `late` (`Quartz-77`): **PASS** (`prompt_n=25`, output `CRIMSON-VECTOR-2607`)

Zero prefix tokens reprocessed; only the 25-26 token question suffix ran through `-ub 1`.

## Rejected Approaches

- **Stage-1 `1b_sign`, `2b_asym`, `3b`, `4b_sym` bounds**: kept 81K/131K+ rows even with `subsetCS`; zero useful pruning.
- **Spherical `ortho` bound beyond `subsetCS`**: added `< 0.5%` tightening.
- **BasinKV `kv1k` exact 1 KiB row mode (`BEL_NEMO_BASINKV_KV1K=1`, off by default)**: cut 1M `n=256` bytes 60.8% (`12.81 -> 5.02 MB/t`) yet increased SSD ops +46.4% (`754K -> 1.10M`) and `bkv_io` +82.7% (`34.27 -> 62.61 ms/t`), dropping `after128` from `8.67 -> 7.04 tok/s`. Spatial locality inside 4-row `kv4k` blocks plus Foxin's 4K IOPS advantage outweigh 4x slot count.
- **`kv8k` / `kv16k` blocks**: Foxin drops IOPS -32.5% (`92.1 -> 62.2 kIOPS`) at 8K and -53.6% at 16K.
- **Serialized `sched_mode=1` and paused `mode=5` at `S2=12`**: slower by 4.7-6.0 ms/t wall clock than `mode=0` + `seg_kb=0` once KV/indexer SSD traffic shrank 3.4x-10x.
- **`bkv_ram=2048` (`host=9472`) at 1M with `S2=8`**: hit diminishing returns (`7.97 -> 7.86 MB/t`) while lowering `comb_hit` (`94.65% -> 94.04%`).
- **`gpu_mib > 4864` at 1M with `S2=12` VRAM Stage-1**: total usable CUDA VRAM is `11,909 MiB` and `g4864` already sits at `11,693 MiB` (`216 MiB` free).

## Handoff for Astra

- **Status**: N37 implementation is validated, committed, and pushed to `main` (see commit containing this report). Short/128K parity, full 4K-1M ladder, 1M `n=512` sustained decode, and 3/3 1M needle retrieval all pass. The deferred P4 sampling sweep (`~/bench/n36/p4_sampling.py`) was not run to keep focus on latency recovery and can be run once convenient.
- **Most difficult remaining blocker (specific, independent target)**: Under `mode=0` + `seg_kb=0`, **`idx_io` reports `12.55-17.71 ms/t` across ALL ladder rungs even when reading only `0.22-1.01 MB/t` (`14-80 MB/s`)** - a massive tail-latency amplification from whole `3.2 MiB` expert reads sitting ahead of tiny `12-29` x `4 KiB` Stage-3 `idx` bursts on the Foxin DRAM-less NVMe queue. (By comparison, `l37_1m` `a19` serialized `idx_io` was `5.30 ms/t`, and pure `128K` idle `test-idx-infinity` `S2=12` is `0.95 ms/q` = `3.8 ms/t` at 128K.) Eliminating that `~8-12 ms/t` gap (without serializing `bkv_io` or losing `seg_kb=0` expert overlap) plus shrinking remaining `bkv_io=21.7 ms/t` (`6.67 MB/t`) toward the ~30 ms/t GPU compute floor is the concrete path from `10.65-11.32 tok/s` toward `~13-15 tok/s` at 1M.
- **Relevant files and functions**:
  - `ggml/src/ggml-cuda/idx-infinity.cu`: `idx_inf_stage1_kernel`, `idx_inf_stage2_coop_kernel`, `idx_compute_bounds`, `nemo_idx_inf_topk_forward`
  - `src/llama-idx-infinity.{h,cpp}`: `encode_row_internal`, `idx_pack_12b_128`, `read_exact_batch`, `verify_boundary_cb`
  - `src/llama-basinkv.{h,cpp}`: `kv4k` / `kv1k` paths in `init`, `resolve_sub_read`, `load_sub_slots_batch`, `gather_rows`, `decode_append_gather_sub_zc_cb`, `continuum_import`, `log_summary`
  - `src/llama-fluxaeros-io.h`, `src/llama-nemo-pager.h`: `MODE_DOORBELL_V2`, `pump_seg_q`, `cur_seg_qd_cap`
- **Reproducible commands & artifacts**:
  - Harness: `/home/zyxciss/bench/n37/ab_1m.py`, `/home/zyxciss/bench/n37/run_needles_1m.py`, `/home/zyxciss/bench/n37/test-idx-infinity`, `/home/zyxciss/bench/n37/kv4k_convert`
  - Continuum checkpoints (untouched): `/home/zyxciss/.cache/betelgeuse/continuum` (`nemo_4k_analysis_v1`, `nemo_128k_analysis_v1`, `nemo_256k_analysis_v1`, `nemo_512k_analysis_v1`, `nemo_1m_analysis_v1`)
  - Sidecars (outside git, `/home/zyxciss/bench/n37/`): `kv4k_128k.bin` (1 GiB), `kv4k_256k.bin` (2 GiB), `kv4k_512k.bin` (4 GiB), `kv4k_1m.bin` (7.99 GiB), each with `.meta`. Note: `kv4k` sidecars are compatible with `nemo_*_analysis_v1` directly (zero prefill required); `continuum_import` validates exact `basinkv_meta_sha` and geometry.
  - 1M `n=512` reproduce: `systemd-run --user --scope -p MemoryMax=14G -p MemorySwapMax=0 python3 /home/zyxciss/bench/n37/ab_1m.py single '{"name":"repro_1m","ckpt":"nemo_1m_analysis_v1","ctx_len":1047552,"n_gen":512,"gpu_mib":4864,"host_mib":9472,"bkv_ram":1536,"extra_env":{"BEL_NEMO_BASINKV_KV4K_FILE":"/home/zyxciss/bench/n37/kv4k_1m.bin","BEL_NEMO_IDX_VRAM_RESERVE_MIB":"256","BEL_NEMO_IDX_SUBSET_CS":"1","BEL_NEMO_IDX_S2_BITS":"12","BEL_NEMO_IDX_QD":"64","BEL_NEMO_IDX_WAIT_MIN":"8","BEL_NEMO_BASINKV_QD":"64","BEL_NEMO_SCHED_MODE":"0","BEL_NEMO_EXP_SEG_KB":"0"}}'`
- **Ideas for independent non-GPU exploration**:
  - Offline analysis of why `idx` Stage-3 still sees 29.2 boundary rows at 1M (`S2=12`) vs 10.1 at 128K (e.g., `float16` rounding of `sc1` / `err2` or an exact 16-bit F16 residual / Stage-3 hot-row cache).
  - Offline trace analysis of `bkv` temporal/spatial reuse on 1M tokens for smarter eviction/admission without raising RAM beyond 1,536 MiB (e.g., tiny-LFU / S3-FIFO / pin early anchors).
  - True NVMe queue-priority design (e.g., issuing Stage-3 `idx` reads via `IOPRIO_CLASS_RT` / splitting `seg_kb=1024` only while `idx` Stage-3 is pending, or moving `idx` Stage-3 reads to a tiny dedicated `io_uring` with `IORING_SETUP_IOPOLL` if supported).
- **Quota at handoff (`18:23 IST`)**: `63%` weekly remaining, `51%` 5-hour remaining (reset `20:51 IST`).

## Resource Governance

- All builds, unit tests, sidecar conversions, and decode benchmarks ran under `systemd-run --user --scope -p MemoryMax=14G -p MemorySwapMax=0`, exclusive GPU access, and `ccache`.
- Quota checkpoints (`agy usage`): `15:52 IST` 76% wk / 100% 5h -> `16:07 IST` 72% wk / 83% 5h -> `17:28 IST` 70% wk / 75% 5h -> `17:48 IST` 66% wk / 61% 5h -> `18:11 IST` 64% wk / 53% 5h -> `18:23 IST` 63% wk / 51% 5h.
- Incident note: one run (`a15`, `task-284`) was killed by the kernel OOM killer inside `MemoryMax=14G` because a parallel Python analysis script loaded a 270 MiB Continuum blob outside the scope against the 15.4 GiB system RAM. Subsequent runs ran strictly solo and succeeded with `cg_swap=0`.
- Existing Continuum checkpoints under `/home/zyxciss/.cache/betelgeuse/continuum` were preserved untouched. Pre-existing unrelated working-tree changes were preserved untouched.
