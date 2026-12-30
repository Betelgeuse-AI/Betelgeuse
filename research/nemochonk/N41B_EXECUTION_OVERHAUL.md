# N41-B: NemoChonk native execution overhaul

Continuation of [N41-A](N41A_CONVERGENCE.md) from `main` at `2b8da586a` (commit `46352902f` landed the CPU MXFP4 backend; `N39-C`/`N39-D` later landed on `main` at `5e9449479`/`f3e5154d8`). Fixed hardware: RTX 3060 12 GiB SM86 (`363.2 GB/s` peak GDDR6), Intel i5-12400 (6c/12t, AVX2+FMA+F16C+AVX-VNNI, no AVX-512), 16 GB single-channel DDR4 (`21.51 GB/s` measured read peak at 6t), Foxin 512 GB NVMe (PCIe Gen3 x4, Btrfs, `kyber`). No speculative decoding, expert dropping, approximate routing, or additional target quantization. All engine runs used `MemoryMax=14G`, `MemorySwapMax=0`, and both coordination GPU locks with an empty `nvidia-smi` compute-app list.

## Executive summary

- **P4 concurrent 4K-aligned streaming (`BEL_NEMO_NB35_STREAM=1`, opt-in, ported to `main`)**: splits each `3,227,648 B` expert pair read into concurrent 4K-aligned `W_up` (`1,601,536 B`) and `W_down` (`1,626,112 B`) SQEs and begins `W_up` H2D immediately on arrival while `W_down` finishes from NVMe. On `structured`, **MCT1 is byte-identical** to `base_gr` and `n41a/shortgr/structured.mct`: `16.610 -> 17.134 tok/s` (`60.207 -> 58.366 ms/tok`, **`-1.841 ms/tok`**, `+3.16%`), `after128` `16.420 -> 16.912`, `median` `16.527 -> 17.059`, `p10` `13.699 -> 14.034`, SSD `eff` `1.537 -> 1.575 GB/s`, `active_ms` `29,640.5 -> 28,930.1 ms`, `max_b` `65.27 -> 34.30 ms`, `idle_ms` `14,063.3 -> 13,745.1 ms`, identical `45,555.02 MB` SSD bytes.
- **P7-2 exact zero-sync GPU Lightning Indexer (`BEL_NEMO_IDX_GPU_EXACT=1`, patch saved at `research/nemochonk/n41b_idx_gpu_exact.patch`)**: when `s2_bits == 16 && n_kv <= 8192 && topk <= 2048`, replaces Stage 1 + Stage 2 + 3 blocking syncs + CPU boundary verification with a coalesced exact F16 GPU scorer (`__fmul_rn`/`__fadd_rn` IEEE order matching `verify_boundary_cb`) and a single-CTA deterministic bitonic top-k sort. On zero-miss 4K resident control (`t0..t5` IDs and `dig=86446575672cf593` identical): **`nonfirst20` `31.428 -> 29.977 ms` (`31.819 -> 33.359 tok/s`, `-1.451 ms/tok`)**, **`all25` `36.268 -> 32.196 ms` (`-4.072 ms/tok`, `first5` `55.626 -> 41.073 ms`)**, `idx-infinity` `12.4 -> 2.5 ms` (`0.31 -> 0.06 ms/q`, `s1w=s2=s2w=d2h=0.0`).
- **P7-1 BF16WIN shuffle reduction (`BEL_NEMO_BF16_FAST_SHFL=1`, patch saved at `research/nemochonk/n41b_bf16_fast_shfl.patch`)**: replaces 8-accumulator/40-shuffle epilogue with `shfl1_128` for `head` (`262144x3072`) and `shfl2_64` for body shapes. Combined with P7-2 on 4K resident control (`t0..t5` identical): **`nonfirst20` `29.775 ms` (`33.585 tok/s`, `-1.653 ms/tok` vs `r4_base`)**, **`all25` `32.044 ms` (`31.207 tok/s`)**. On `structured` (`stream_shfl`), reached `17.619 tok/s` (`after128=17.837`, `p10=15.236`), though FP32 rounding caused a rank 8/9 swap at MCT1 record 19 and shifted `decode_mb` from `54.70 -> 51.96 MB/tok`; only the `0.421 ms/tok` resident delta is attributed to the kernel.
- **Hard physics limit for `30-40 tok/s` ordinary native decode on fixed hardware**: **not achieved and not achievable via strictly exact, non-speculative, non-predictive, layer-serial decode at `54 MB/tok`**. Resident dense BF16WIN (`~6.04 GB`) + MXFP4 routed (`903.6 MB`) = `~6.94 GB/tok` -> **`19.11 ms` hard GDDR6 floor at `363.2 GB/s`** (live `21.29 ms`). Ordinary `54 MB/tok` SSD demand at `1.58-1.75 GB/s` requires **`31-34 ms` of raw NVMe transfer alone** against `0.38-0.62 ms` layer windows. Even with `-25%` resident compute (`23 ms`) and zero final H2D, layer-serial `54 MB/tok` bottoms out near `~47.4 ms/tok` (`21.1 tok/s`). Even at exact **Belady MIN** (`29.7 MB/tok`, 5,500 slots) + `23 ms` compute, the bound is `~35.5 ms/tok` (`28.2 tok/s`).

## Required papers: mechanisms vs N41-B adaptations

Full methodology sections were read from local snapshots (`powerinfer2`, `llm_flash`, `ssd_llama`, `fate`, `fiddler`, `daop`):
- **PowerInfer-2** (`2406.06282`): neuron-cluster storage, split dense/sparse execution, fine-grained I/O-compute pipeline. Adapted to NemoChonk by evaluating `col_down_delta` neuron clusters and shallow-vs-deep placement (`L3..L9` vs `L10..L37`); rejected SSD neuron skipping because active neurons scatter uniformly in NemoChonk.
- **LLM in a Flash** (`2312.11514`): row-column bundling, contiguous storage, windowing. Tested exact up/down pairing and column-major `W_down` stripes; NB35 row-order already bundles up+down with minimal padding, and random-column NVMe reads suffer severe read-amp/throughput loss below `1 MiB`.
- **SSD-LLaMA** (`2609.18110`, Liang et al., Sep 16 2026: "SSD-LLaMA: SSD-Native Inference for Trillion-Parameter MoE at 1+ Token/s on a Consumer PC"): verified identity; SSD-native MoE delivery coordinating SSD, RAM, and VRAM. Confirms consumer NVMe random-expert reads cap throughput without RAM hit reuse or parallelism.
- **Fate v1** (`2502.12224v1` section 4.3): offline calibrated layer computation windows vs transfer service time. Used to gate online promotion/CPU decisions without repeating N40 cross-layer prediction.
- **Fiddler** (`2402.07033` section 3.2-3.3): executing RAM-resident experts on CPU transfers `6,144 B` activations instead of `3.34 MB` weights. Validated at microbench level (`121.3 us` 6t cold vs `149 us H2D + 10 us GPU`), and tested live with dynamic hot-promotion + spin-then-sleep workers.
- **DAOP** (`2501.10375` section IV): concurrent CPU-GPU execution. Adopted exact concurrent overlap behind SSD waits only; rejected approximate/graceful-degradation mechanisms that alter target semantics.

## P0: Dependency-aware baseline timeline (`sw.csv`, 511 steps)

From `~/bench/n41a/sw.csv` (14,308 routed layers, `15.751 tok/s = 63.49 ms/tok`, `54.63 MB/tok` device reads):
- `ssd_pairs=16.71/tok` (`53.94 MB/tok`), `host_hits=73.73/tok`, `gpu_hits=189.56/tok`.
- `shared=14.95 ms`, `routed=4.11 ms`, `host_tail=5.29 ms`, `ssd_path=27.55 ms`, `cq=34.68 ms`.
- Batch concurrency: **`c=1` accounts for 3,738 / 5,717 SSD-bearing batches (65%)** at `2,152.5 us/pair` (`1.499 GB/s`); `c=7` achieves `1,915.3 us/pair` (`1.685 GB/s`). `submit_call p50=3.5 us`, `dma_minus_cq p50=168.3 us`.
- Shallow-layer skew: `L3, L4, L5, L7, L8, L9` have `402-471` unique experts across 511 steps (`avg_h=5.03-6.99`, `avg_g=2.20-4.17`) and generate **`3.855 ms/tok` (73% of all `5.29 ms` `host_tail`)** while `L10..L37` stay mostly GPU-hot (`avg_g=7.04-8.65`).
- Trace-driven simulator on `sw.csv` (anchor `sum_crit=51.07 ms + 12.42 ms` non-MoE = `63.49 ms`):
  - Baseline H2D: `51.07 ms` (`host_exp=2.90, ssd_exp=29.12`).
  - Dynamic CPU + mapped (`SSD->CPU 150 us`): `48.42 ms`.
  - `+res_opt` (`shared*0.75, routed=105 us`) at `1.0x / 0.70x / 0.55x` SSD: `46.38 / 36.06 / 30.94 ms`.

Eviction-policy check on empty-start `structured.mct` (511 steps):
- `K=5500`: `LRU=12,624`, `S3-FIFO=12,539`, `SIEVE=16,430`, exact `Belady MIN=9,221` (`29.7 MB/tok` at `3.228 MB` aligned).
- `K=5800`: `LRU=11,656`, `S3-FIFO=11,737`, `SIEVE=14,451`, `Belady MIN=8,894`.
Neither S3-FIFO nor SIEVE closes the `54 -> 30 MB/tok` gap.

## P1: Multi-ISA native CPU MXFP4 backend (`46352902f`)

Header: [llama-nemo-cpu-mxfp4.h](../../src/llama-nemo-cpu-mxfp4.h), bench/parity: [n41b_cpu_test.cpp](../../scripts/nemochonk/n41b_cpu_test.cpp). Operates directly on packed E2M1 codes and E8M0 delta scales without BF16 materialization, with exact `e8m0 == 0` (`2^-128` half-scale) and non-finite/`-0.0f` `Q8_1` guards. Runtime CPUID dispatch covers `scalar`, `sse4.1`, `avx`, `avx2+fma`, `avx-vnni` (`+12` unsigned LUT trick for `_mm256_dpbusd_avx_epi32`), and compile-checked runtime-gated `avx512f,avx512dq,avx512bw,avx512vnni` (NOT claimed measured on i5-12400).

- Parity vs scalar (real 4 experts): `sse4.1` `0.000e+00`; `avx` `up=2.384e-07 dn_row=2.023e-06 dn_col=0.000e+00`; `avx2`/`avx-vnni` `up=1.788e-07 dn_row=2.023e-06 dn_col=2.980e-08`. `col_down_striped` roundtrip `memcmp == 0`.
- Realistic 85% Q8-sparse (`614/4096` active, 48 real NB35 experts = 155 MiB cold DRAM):
  - Single expert `1t/2t/3t/4t/6t` cold: `266.3 / 181.6 / 172.3 / 148.7 / 121.3 us` (`15.96 GB/s` at 6t; beats `149 us H2D + 10 us GPU = 159 us`).
  - Single expert `4t/6t` L3-warm: `79.1 / 87.8 us` (`24.47 GB/s` at 4t).
  - Concurrent `1t/exp x 2/3/4/6` cold: `158.1 / 120.9 / 122.4 / 104.0 us/exp` (`316.2 / 362.6 / 489.7 / 624.2 us` batch wall; `18.61 GB/s` = 86.5% DDR4 peak; excludes ~`12-15 us/exp` `quantize_q8_1`).
- Earlier 206 MiB cold kernel breakdown (`n41b_cpu_mxfp4_bench.cpp` / `n41b_cpu_opt.cpp`): `UP` `scalar 1203.1 -> 411.7 us`, `sse4.1 299.0 -> 171.6`, `avx 417.3 -> 128.1`, `avx2 288.6 -> 99.8`; `DOWN` `row nb35 vnni 245.7 -> 113.4`, `col sparse 201.7 -> 80.7` (`47.8 us` at 6t with prefetch).

Live `structured` integration runs (all inside isolated `/home/zyxciss/bench/n41b/source`, **not** enabled on `main`):

| Arm | tok/s | `after128` | `decode_mb` | SSD `eff` | `active_ms` | `idle_ms` | `cpu_hits` / `packs` / `cpu_us` | Digest |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `base_gr` (`GROUPS=1`) | 16.610 | 16.420 | 54.721 | 1.537 | 29,640.5 | 14,063.3 | - | `a25e4d82...` (match) |
| `stream_only` (`+STREAM=1`) | **17.134** | **16.912** | 54.696 | **1.575** | **28,930.1** | 13,745.1 | - | `a25e4d82...` (match) |
| `stream_shfl` (`+FAST_SHFL=1`) | 17.619 | 17.837 | 51.955 | 1.542 | 28,704.5 | 13,364.0 | - | `e82ce409...` (rec 19 tie) |
| `cpu2_np` (spin6, no_prom) | 12.875 | 12.904 | 75.872 | 1.349 | 29,991.9 | 23,548.7 | `96,930 / 3,945 / 25.35s` | `b35d9cdf...` (rec 353 tie) |
| `cpu2_stream` (spin6, no_prom) | 14.538 | 15.149 | 44.234 | - | - | - | `96,930 / 3,945 / 24.62s` | `b35d9cdf...` (rec 353 tie) |
| `cpu2_p1_m4` (spin6, p1, pack) | 12.510 | 12.483 | 58.970 | 1.322 | 36,056.7 | 18,770.5 | `15,475 / 9,971 / 17.25s` | `8e4a41bc...` (tie) |
| `cpu2_p1_l9` (spin6, L<=9, pack) | 13.449 | 13.680 | 69.406 | 1.459 | 36,231.2 | 15,352.1 | `11,317 / 4,867 / 8.80s` | `1523fcb5...` (tie) |
| `cpu1_p1_t2_m2` (sleep, 2t, no pack) | 16.075 | 15.754 | 61.034 | 1.547 | 31,528.9 | **13,138.2** | `10,615 / 0 / 6.10s` | `a48c429b...` (tie) |
| `cpu1_p1_t3_m4` (sleep, 3t, no pack) | 16.015 | 15.912 | 60.562 | 1.534 | 31,703.3 | 13,644.0 | `15,384 / 0 / 6.64s` | `310b1ce4...` (tie) |

Key diagnostic insight: replacing 6 busy-wait `_mm_pause()` spin threads with spin-then-sleep (`2000` pauses then condvar, ported to `main`) and removing single-threaded `col_down_delta` packing (`cpu_mode=1`) dropped `cpu_us` `17.25 -> 6.10 s`, restored SSD `eff` `1.322 -> 1.547 GB/s`, and cut `wall - active_ms` from `895 ms` (`stream_only`) to **`260 ms` (`cpu1_p1_t2_m2`) / `206 ms` (`cpu1_p1_t3_m4`)** while cutting `idle_ms` by `607 ms` (`13,745 -> 13,138 ms`). Both `cpu1_p1_*` runs drew `+6 MB/tok` unlucky SSD paths after `avx-vnni` tie-breaks (`~1e-6` rounding vs GPU), so CPU offload remains **unmerged/opt-in research**, not claimed as a matched end-to-end speedup.

## P2: Exact activation sparsity & entropy (41,860 records, 6 domains)

Across `~/bench/n27/act/*.n27a`:
- `zero_f32`: `0.8044-0.8260`; `zero_q8`: `0.8336-0.8520` (`606-682` active / `4,096`). Repeat-expert `q8` Jaccard: `0.305-0.361`.
- Native block active fraction (`q8`): `B32(12 KiB) = 0.980-0.991`, `B64(25 KiB) = 0.996-0.999`, `B128..B1024 = 0.999-1.000`.
- Out-of-sample sorted (fit `code+reasoning+prose`): `structured` `B16=0.673, B32=0.781, B64=0.860, B128=0.916, B256=0.954`; `64k` `B16=0.864, B32=0.954, B64=0.987, B128=0.996`; `128k` `B16=0.856, B32=0.959, B64=0.992, B128=0.999`. All-hot experts `<= 0.003`.
- In-domain sorted (half 1 -> half 2): `structured` `B16=0.750, B32=0.870, B64=0.944, B128=0.980, B256=0.994`; `128k` `B16=0.757, B32=0.879, B64=0.949, B128=0.981, B256=0.994`.
- NB35 byte entropy (`exp 0/5000/10000`): `up H0=7.762-7.776, H1=7.716-7.737 b/B`; `dn H0=7.613-7.783, H1=7.571-7.743 b/B` (~97% incompressible).

## P3/P4: Idle Foxin NVMe `O_DIRECT io_uring` sweep

`experts.nb35` (`46,271,565,824 B`, Btrfs, 202 extents, mostly 8+ experts/extent). Random-expert bandwidth (`GB/s`, QD=1/2/4/8/16/32):
- `64K`: `0.243 / 0.378 / 0.439 / 0.439 / 0.449 / 0.442` (QD=1 p50=`253.3 us`)
- `128K`: `0.415 / 0.643 / 0.700 / 0.670 / 0.687 / 0.687` (QD=1 p50=`289.7 us`)
- `256K`: `0.592 / 0.957 / 0.959 / 0.965 / 0.952 / 0.965` (QD=1 p50=`434.9 us`)
- `512K`: `0.818 / 1.223 / 1.209 / 1.218 / 1.192 / 1.203` (QD=1 p50=`631.0 us`)
- `768K`: `1.013 / 1.381 / 1.365 / 1.403 / 1.392 / 1.385` (QD=1 p50=`768.0 us`)
- `1M`: `1.107 / 1.464 / 1.486 / 1.479 / 1.457 / 1.459` (QD=1 p50=`937.0 us`)
- `1,601,536` (`W_up`, 4K-aligned): QD=1 `1.330` (`1,188.6 us`), QD=2 `1.599`, QD=8 `1.600`.
- `1,625,088` (`W_down`, unaligned): QD=1 `1.041` (`1,559.5 us`, `+371 us` penalty).
- `3,227,648` (pair, 4K-aligned): QD=1 `1.558` (`2,051.5 us`), QD=2 `1.753`, QD=4 `1.733`, QD=8 `1.734`.
- Sequential `O_DIRECT`: `256K qd=4` `2.396 GB/s`, `1M qd=4` `2.243 GB/s`, `3.23M qd=1/4` `2.001 / 2.220 GB/s`.
- Concurrent splits of 1 random expert: `UP+DOWN` 4K-aligned `UP p50=1,259.5 us, ALL p50=2,088.5 us`; `512K+rem` `first p50=643.4 us, all p50=2,033.5 us (1.587 GB/s)`. This directly motivated `BEL_NEMO_NB35_STREAM=1`.

## P7: Resident compute optimizations

### BF16WIN escape-rate microbench (`bf16win_bench_esc.cu`, RTX 3060 `363.2 GB/s`)
- `head` (`262144x3072`, `t128`): `base128` rises `3,055.55` (0%) -> `3,067.14` (1%) -> `3,142.70` (3%) -> `3,213.65 us` (8%), matching live `3,219.6 us` in `cpures.txt` (`N03`: `head` has `2.51%` escapes, plus DRAM scatter). `shfl1_128` stays flat at `3,051.72 / 3,062.02 / 3,068.03 / 3,070.89 us` (`-74` to `-143 us`).
- Body dense shapes: `shfl2_64` beats `base64` on all 7 shapes across `0-8%` escapes.

### Zero-miss 4K preserved resident control (`go.py`, `6,6,6,6,6,6`, `dig=86446575672cf593`, `t0..t5` identical)

| Arm | All 25 intervals | Non-first 20 intervals | First-after-restore (5) | `idx-infinity` |
|---|---:|---:|---:|---:|
| `r4_base` | `36.268 ms` (`27.573 t/s`) | `31.428 ms` (`31.819 t/s`) | `55.626 ms` | `12.4 ms` (`0.31 ms/q`) |
| `r4_shfl` (`BF16_FAST_SHFL=1`) | `35.910 ms` (`27.848 t/s`) | `31.007 ms` (`32.251 t/s`) | `55.519 ms` | `12.2 ms` (`0.30 ms/q`) |
| `r4_idx` (`IDX_GPU_EXACT=1`) | `32.196 ms` (`31.060 t/s`) | `29.977 ms` (`33.359 t/s`) | `41.073 ms` | `2.5 ms` (`0.06 ms/q`) |
| `r4_both` | **`32.044 ms` (`31.207 t/s`)** | **`29.775 ms` (`33.585 t/s`)** | **`41.121 ms`** | **`2.4 ms` (`0.06 ms/q`)** |

## Rejected mechanisms (fundamental vs implementation-specific)

1. **Physical SSD block skipping via activation sparsity** (**fundamental**): active neurons scatter uniformly (`87-95%` active blocks at `12-25 KiB` even after in-domain sorting; `97%` incompressible `7.74 b/B` NB35 entropy) while Foxin NVMe drops `2.5x-4x` below `1.6 MB`.
2. **GPU scalar-LUT `col_down_delta` sparse `W_down`** (**implementation-specific**): pack kernel `pack_col_down_delta_k` passed exact `memcmp` (`24.56 us/exp`), but scalar-LUT sparse kernels (`64`-`256` threads x `6` stripes, `col_down_delta_gpu_bench_v2.cu`) measured `307.49 us/10-exp` (`8.61 ms/28L`) at `sp=84%` (`511/4096` nz, `ref0 == got0`) vs `55.8 us/10-exp` (`1.56 ms/28L`) for dense DP4A `n35_group_down`. Beating dense DP4A requires a high-occupancy 128B-sector DP4A column layout, not byte-wise scalar LUT loads.
3. **Unconditional `no_promote` CPU offload** (**policy bug**): froze GPU cache (`167` CPU hits/tok vs `73.7` RAM hits/tok). Fixed via `cpu_policy=1` + `hot_recent` promotion gate.
4. **Busy-wait 6-thread spin pool + single-threaded main-thread `col_down_delta` packing** (**implementation-specific**): starved NVMe IRQs/CUDA (`eff 1.575 -> 1.322 GB/s`) and burned `~1 ms/pack` (`9,971` packs). Fixed by spin-then-sleep condvar pool (ported to `main`) and GPU/zero-pack path.
5. **S3-FIFO / SIEVE eviction replacements** (**fundamental gap**): neither approaches Belady MIN (`9,221` misses vs `12,624` LRU), which itself only hits `29.7 MB/tok`.

## Artifacts, commits, and patches

- `46352902f`: `src/llama-nemo-cpu-mxfp4.h`, `scripts/nemochonk/n41b_cpu_test.cpp` (multi-ISA CPU backend).
- Ported cleanly to `main` (opt-in, zero conflict with N39-C/D or concurrent dirty files): `BEL_NEMO_NB35_STREAM=1` in `src/llama-nemo-pager.h` and `src/llama-nemo-groups.h`, plus spin-then-sleep `worker_pool` in `src/llama-nemo-cpu-mxfp4.h`.
- Saved as clean patches against `46352902f` (not applied directly because `ggml/src/ggml-cuda/idx-infinity.cu` and `internal-ops.cu` had active concurrent N39 edits in the workspace):
  - `research/nemochonk/n41b_idx_gpu_exact.patch` (`BEL_NEMO_IDX_GPU_EXACT=1`)
  - `research/nemochonk/n41b_bf16_fast_shfl.patch` (`BEL_NEMO_BF16_FAST_SHFL=1`)

## Multi-domain `NB35_STREAM=1` check (512 tokens, 6/6 exact)

All 6 diverse 512-token workloads (`code`, `reasoning`, `prose`, `structured`, `transition`, `warm`; `n24_bench.py --cases code reasoning prose structured transition`, `NB35_GROUPS=1 NB35_STREAM=1`, `MemoryMax=14G`, `MemorySwapMax=0`, `swap=0.0`) beat `N41-A` (`n41a/shortgr`) on every case with **100% identical digests and MCT1 route traces**:

| Case (512 tok) | N41-A (`GROUPS=1`) | `NB35_STREAM=1` | Gain | `after128` | `p10` | `decode_mb` | `eff` GB/s | `dig_eq` / `mct_eq` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `code` | 16.446 | **16.836** | +2.37% | 17.495 | 13.869 | 57.063 | 1.559 | `True / True` |
| `reasoning` | 15.685 | **16.177** | +3.14% | 16.676 | 14.755 | 61.373 | 1.559 | `True / True` |
| `prose` | 18.139 | **18.578** | +2.42% | 19.214 | 15.805 | 46.276 | 1.549 | `True / True` |
| `structured` | 16.795 | **17.206** | +2.45% | 16.992 | 14.103 | 54.626 | 1.552 | `True / True` |
| `transition` | 16.363 | **16.820** | +2.79% | 17.100 | 13.456 | 56.239 | 1.574 | `True / True` |
| `warm` | 16.906 | **17.381** | +2.81% | 18.232 | 15.277 | 54.031 | - | `True / n/a` |
| **Cold pooled (2,555)** | **16.647** | **17.087** | **+2.64%** | - | - | **55.115** | - | **6/6 exact** |

## 4K verification suite (all 7 checks)

Rebased `research/nemochonk/n41b_idx_gpu_exact.patch` cleanly onto `HEAD` (`d059c615b`) with a `B == 1` guard (`git apply --check` passed). Executed using the isolated `n41b` build (`46352902f` + `NB35_STREAM=1` + `IDX_GPU_EXACT=1` + `BF16_FAST_SHFL=1`) plus optional `BEL_NEMO_IDX_DUMP_ATT` / `idx-exact` / `idx-app` diagnostics:

1. **Attention execution counters (8/8 MQA layers)**:
   - Layers `3,7,12,17,22,27,32,36` executed on every applicable token across every run:
     - 4K teacher (`64` tok, `63` decode): `canon_calls=504` (`t4_d0`) / `gx_calls=504` (`t4_d1`), `63` each; `idx-app=520`, `65` each (incl. 2 init passes).
     - Populated 4K `512` tok: `4,088` calls (`511` each) for both `l4_stream_512` and `l4_gx_512`.
     - Short `-ub 1..128` (`118` prompt + `31` decode + `2` init): `idx-app=1,208` (`151` each).
     - 4K sensitivity (`4,254` prompt + `16` decode): `idx-exact=17,768` (`2,221` each), `idx-app=34,168` (`4,271` each).
     - `8,192` boundary (`8,184` prompt + `32` decode): `idx-exact=49,336` (`6,167` each), `idx-app=65,736` (`8,217` each).
2. **Selected index parity (`BEL_NEMO_IDX_DUMP_ATT` / `ATT_OUT`)**:
   - `t4_stream` (`NB35_STREAM=1`) vs `bteach`: **`att_diff_ints=0/1,032,192` (`4,128,768 B` byte-exact)**.
   - `t4_d1` (`IDX_GPU_EXACT=1`) vs `t4_d0` (canonical): across tokens 0 and 1 (all 16/16 queries, 8/8 layers), **`set_diff=0`, `uniq=2048`, `max_rank_disp=1` on every single record**. Every ordered difference is a distance-1 adjacent swap (`(523,524)`, `(771,772)`, etc.) caused by `verify_boundary_cb` sorting certified rows by Stage-2 interval midpoint `0.5*(lb+ub)` rather than exact IEEE-754 F16 score.
   - `t4_shfl` (`BF16_FAST_SHFL=1`) vs `bteach`: token 0 `set_symdiff=0` on 8/8 layers (tiny adjacent tie swaps), then cascades at token 2 (`ord_diff` up to `1,856`) and trace rec 19 (`347/245` swap).
3. **Complete FP32 logits (`67,108,864 B` / `16,777,216` words vs `bteach`)**:
   - `t4_stream`: **`diff_words=0/16,777,216`, `max|d|=0.000e+00`, `rms=0.000e+00`**, `trace_eq=True`, `ids_eq=True`.
   - `t4_idx`: `ids_eq=True`, tok 0 `0.0`, tok 1 `1.00e-05`, tok 2 `1.51e-05`, then expert order swap at trace rec 133 (tok 3, L29: `73,255,322 -> 322,73,255`) propagates to `max|d|=1.698`, `rms=6.190e-02`. Keep `IDX_GPU_EXACT=1` **opt-in** when strict midpoint-ordered FP32 parity against Stage 2 is required.
   - `t4_shfl`: `ids_eq=True`, tok 0 `0.0`, tok 1 `1.48e-05`, tok 2 `1.24e-05`, then rec 19 swap propagates to `max|d|=7.232`, `rms=1.321e-01`. Keep `BF16_FAST_SHFL=1` **opt-in**.
   - `t4_all`: `ids_eq=True`, tok 0 `0.0`, tok 1 `5.52e-02` (rec 19), `max|d|=1.929`, `rms=1.012e-01`.
4. **Prompt processing microbatch sweep (`-ub 1, 8, 16, 32, 64, 128`; N38 bypass check)**:
   - Tested on a `118`-token prompt (`< PF_MIN=512`, exact N38 `dummy_attn` bypass range) + `32` decode tokens (`--moe-cache-mib 4096`). (Note: `ub=64` exceeded VRAM at `5376`, fitting cleanly at `4096`.)
   - **All 6 microbatch sizes** matched `-ub 1` identically: **`diff_words=0/8,388,608` (`max|d|=0.000e+00`, `rms=0.000e+00`)**, `ids_exact=True`, `dig=80e2c366b0e152c0`, `ssd_read=24,068.57 MB`, and `idx-app=1,208` (`151` per layer across all 8 layers). No N38 attention bypass.
5. **Longer generation (`>= 512` tokens)**:
   - All 6 short diverse workloads above (`512` tok each, 6/6 exact digests and MCT1).
   - Populated 4K (`nemo_4k_analysis_v1`, empty start, `512` tok, `4096 -> 4608`, `swap=0`):
     - `l4_stream_512` (`IDX_GPU_EXACT=0`): `12.836 tok/s`, `a128=16.297`, `p10=10.207`, `dig=9482e18b071ce65a`, `op_ms=2,506.0` (`0.61 ms/q`).
     - `l4_gx_512` (`IDX_GPU_EXACT=1`): `12.936 tok/s`, `a128=16.633` (`+2.06%`), `p10=10.226`, `dig=9482e18b071ce65a`, `op_ms=1,244.9` (`0.30 ms/q`, `-1,261.1 ms` / `-2.47 ms/tok`). **All `512/512` generated token IDs matched `l4_stream_512` byte-for-byte (`cmp t0.i32`)**.
6. **4K attention sensitivity (`prompt_toks=4,254`, passcode at ~pos 20, outside `topk=2048`)**:
   - `A_739142`: both `gx=0` and `gx=1` retrieved **`739142`** (`ids_eq=True`, `44838`).
   - `B_482619`: both `gx=0` and `gx=1` retrieved **`482619`** (`ids_eq=True`, `38104`).
   - `A` vs `B`: `logits max|d|=34.78` (`rms=0.698`), `att set_symdiff=9,732,494`, token-0 early-pos `[10..80]` selected counts **`[71, 71, 71, 71, 71, 71, 71, 71]`** across all 8 layers. First selectable step (`n_kv=2304`, `L3..L17`) showed `set_diff=0, max_disp=1`.
7. **Exact 8,192-token boundary (`prompt_n=8,184`, `pred_n=32`, `-c 12288`, `gpu_rows=12,288`)**:
   - `b8192_gx0` vs `b8192_gx1`: **`ids_eq=True`** (`dig=3c8aa20e13ac32ab`), `fb=0`, zero errors.
   - Eligibility gate switched cleanly on all 8 layers between `rec 49151` (`n_kv=8192`, `used_gx=1`) and `rec 49152` (`n_kv=8448`, `used_gx=0`): `n_kv<=8192 (gx=49152, canon=0) | n_kv>8192 (gx=0, canon=184)`.

## Quota checkpoints (IST, 2026-12-30)

- `~15:21`: 5h 95% (reset 20:20), weekly 50% (reset 2027-01-03 13:16)
- `~15:42`: 5h 66%, weekly 42%
- `~16:00`: 5h 42%, weekly 36%
- `~16:26`: 5h 31%, weekly 33%
- `~16:48`: 5h 15%, weekly 30% (wrapping up above 10% safety floor)
- `~16:56`: 5h 10%, weekly 28% (wrap-up floor reached; committing and pushing `main`)
- `~20:21`: 5h 96% (restored, reset `2026-12-31 01:20`), weekly 26%
- `~20:56`: 5h 83%, weekly 23%
- `~21:34`: 5h 77%, weekly 21%

## Reproduction

```bash
# Clean isolated build (example from 46352902f + patches)
git archive 46352902f | tar -x -C /home/zyxciss/bench/n41b/source
# Apply patches for P7-1/P7-2 on isolated tree (optional):
git -C /home/zyxciss/bench/n41b/source apply /home/zyxciss/Betelgeuse/research/nemochonk/n41b_idx_gpu_exact.patch
git -C /home/zyxciss/bench/n41b/source apply /home/zyxciss/Betelgeuse/research/nemochonk/n41b_bf16_fast_shfl.patch
# Build with ccache under MemoryMax=14G MemorySwapMax=0, then:
# Short decode (NB35_STREAM=1):
#   n24_bench.py <out> --binary <bel-server> --host 11776 --gpu 5376 --cases structured \
#     --env REUSE_EPOCH=1 --env REUSE_SLOW_PWR=1.5 --env REUSE_SLOW_HL=128 --env STABLE_INDEXER=1 \
#     --env SCHED_MODE=6 --env EXP_SEG_KB=0 --env LAYER_PREFILL=0 --env N29=1 --env NB35=1 \
#     --env SENTINEL=1 --env NSS=$HOME/bench/n36/experts.nb35 --env NB35_GROUPS=1 --env NB35_STREAM=1
# 4K resident control (P7-1 + P7-2):
#   cd ~/bench/n41a && python3 go.py r4_both 4k 6,6,6,6,6,6 bin=<bin> \
#     SCHED_MODE=6 IDX_S2_BITS=16 gpu=5760 host=12288 BF16_FAST_SHFL=1 IDX_GPU_EXACT=1
```
