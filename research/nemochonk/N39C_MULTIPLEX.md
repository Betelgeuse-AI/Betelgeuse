# N39-C: FluxAeros Multiplex Verification Architecture

Base: `5677e289b` (current HEAD includes concurrent commits up to `46352902f`), local `main`, RTX 3060 12 GiB SM86, i5-12400, 15.77 GiB RAM, `MemoryMax=14G`, `MemorySwapMax=0`, `draft_q4_k.gguf` (`604.76 MiB` CUDA0).

## Summary

N39-C removes the three structural bottlenecks diagnosed in N39-B:
1. Fused multi-token `BF16WIN` GEMM kernels (`nemo_window_native_mm_c42_rowoff` and `nemo_window_native_mm_c42_768`) avoid materialising a 72 MiB unpacked BF16 tile for `B <= 8`, while falling back to `cuBLAS` at `B > 8` (`BEL_NEMO_BF16_FUSED_MM_MAX=8`).
2. Restored `NB35` compact multi-token expert execution (`keep_compact`, `n_tokens <= 16`) with a zero-sync CSR grouped MXFP4 CUDA kernel (`n35_group_ids_kernel` + `n35_grouped_mxfp4_kernel`, `BEL_NEMO_N35_MT=1`), eliminating decode-path packing (`packs=0` with `--ubatch 16`) and adding exact expert-union telemetry.
3. Multi-token early shortcut routing (`BEL_NEMO_MT_OVERLAP=1`, `n_tokens <= 16`) and opt-in causal prefix truncation on SSD misses (`BEL_NEMO_LAZY_TAIL_BUDGET`, default `-1` disabled).

Across the matched 4-domain `n_gen=64` suite (`gpu=4608, host=10240`, `w=15`), aggregate committed throughput improved from `4.244 tok/s` (`c1_w15_tap0`) to **`5.085 tok/s`** (`c7_w15_fm8`, **`+19.8%`**). At `w=4` (`c2_n35mt_w4`), all 4 domains achieved **256/256 exact greedy parity** with ordinary decode, and non-SSD compute/idle time of `w=2` (`5,356.8 ms`) and `w=4` (`5,646.0 ms`) already beat ordinary (`6,804.8 ms`) by **17-21%**.

## 1. Closed N39-C Investigations

### Tap Mode 0 vs 5 (integrated `bel-server`, `w=15`, `n_gen=64`, `~/bench/n39/c1_w15_tap{0,5}/`)

| Mode | `code` tok/s (acc/gen) | `reasoning` tok/s (acc/gen) | `prose` tok/s (acc/gen) | `structured` tok/s (acc/gen) | Aggregate tok/s | Acc rate |
|---|---:|---:|---:|---:|---:|---:|
| `tap_mode=0` | 4.16 (41/261) | 4.54 (47/216) | 3.63 (36/315) | 4.86 (45/199) | **4.244** | **17.05%** (169/991) |
| `tap_mode=5` | 3.28 (37/308) | 4.30 (47/214) | 3.70 (36/304) | 4.60 (43/221) | 3.903 | 15.57% (163/1047) |

`tap_mode=0` (`block_readout`) remains the default.

### Standalone vs Integrated Acceptance Discrepancy

No integration defect exists. N39-A's `10.84` mean selector-probe commit length came from the short 28-token Fibonacci prompt (`tap0.log`). On identical prompts (`draft_q4_k`, `n_gen=64`, `tap_mode=0`):
- MPMC C++20 `code`: standalone `tap_probe` (`c1_tap_code64.log`) gave `mean_commit_sel=2.949` (`sel_hits[0..7]: 50 36 26 16 12 7 6 3 / 59`, `top32_hits[0..4]: 57 54 50 48 48 / 59`) vs integrated `bel-server` `w=15` **`mean=2.952`** (`41/261`).
- Literary `prose`: standalone `tap_probe` (`c1_tap_prose64.log`) gave `2.678` (`sel_hits[0..7]: 43 33 17 15 8 4 5 5 / 59`) vs integrated `2.385-2.71`.
- Short `fib` (`c7_fib_w15`, `n_gen=64`): integrated `bel-server` achieved `mean=4.200` (`48/194`, `pos=[0.733, 0.533, 0.400, 0.333, 0.267, 0.267, 0.267, 0.133, 0.133, 0.067, 0.067, 0, 0, 0, 0]`).

### Divergent Greedy Tokens (`reasoning@11`, `code@46`, `structured@8`)

All three observed greedy divergences are near-tie FP accumulation flips across batch sizes/kernels, not MoE expert bugs, `rs_replay` bugs, or `LAZY_TAIL` bugs:
- `reasoning@11`: `'Warehouse three conveyor belts...'` vs `'Warehouse belts...'`. Under `LAZY_TAIL_BUDGET=0` (zero speculative MoE experts executed, `avg_kept=1.00`), `w=4` (`B=5`, `c4_lt0_w4`) matched ordinary `d8ae3ed20d2b9b00` (64/64 exact), whereas `w=15` (`B=16`, `NT_MAX=16`, `c4_lt0_w15`) flipped to `f78eb9c92616bfb9` (`diff@11`). Switching `B=16` `BF16WIN` to `cuBLAS` (`c6_w15_fm8`) flipped `reasoning` back to `d8ae3ed20d2b9b00` (64/64 exact) while flipping `code@46` (`'Should provide code robust.'` vs `'Should provide code and explanation.'`, digest `2b459f774e11751b`).
- `structured@8`: `'schema and indexing plan'` vs `'schema/indexing plan'`, flipped in `c1_w15_tap0` and `c7_w4_ub16`, exact in `c2_n35mt_w15`, `c2_n35mt_w4`, `c7_w15_fm8`, `d1_adapt_r0`.
- `c2_n35mt_w4` and `c4_mto_w4` matched ordinary 256/256 across all 4 domains. Ordinary N38 decode remains the canonical fallback.

### Historical Qwen4 and Muse Glimmer Mechanism Transfer

Inspected `research/qwen4/{tandem-audit-q11-3,q3.6-performance-recovery,q3.9-mtp-residency,route-pipeline-qualification}.md`, `research/glimmer/{g04,g06}/REPORT.md`, and `scripts/glimmer/g04/zip_verify.cuh`.

| Mechanism | Source | NemoChonk Status |
|---|---|---|
| Fused compressed multi-token matmul | Glimmer `ZipVerify` | Adapted as `nemo_window_native_mm_c42_rowoff`/`768` (`NT_MAX<=8`) + `n35_grouped_mxfp4_kernel` |
| Adaptive EMA width controller | Qwen4 `dflash2_adaptive_cost` | Adapted and widened to `w=1..15` in N39-D |
| Compact resident expert pool (zero pack) | NB35 / Qwen4 | Restored for `n_tokens <= 16` (`BEL_NEMO_N35_MT=1`, `packs=0` at `ub=16`) |
| Cold experts fully in RAM (0 SSD reads) | Qwen4 (10 GiB cold) | Does not transfer: NemoChonk has 44 GiB experts on NVMe |
| GPU greedy argmax / async BasinKV | Glimmer G05 / G06 | Deferred to N39-E |

## 2. Fused Multi-Token `BF16WIN` (`ggml/src/ggml-cuda/internal-ops.cu`)

Added `nemo_window_native_mm_c42_rowoff<kThreads, NT_MAX>` and `nemo_window_native_mm_c42_768<NT_MAX>` (`NT_MAX` in `{4, 8, 16}`, zero local spills: `rowoff<128,4>` `REG:48`, `<128,8>` `REG:80`, `<128,16>` `REG:96`, `768<4/8/16>` `REG:64/72/71`), gated by `BEL_NEMO_BF16_FUSED_MM=1` and `BEL_NEMO_BF16_FUSED_MM_MAX=8`:
- `w=4` `code` (`B=5`, `c1_fused` vs `b2_warm/w4`): `8,212 ms` (`7.67 tok/s`) -> **`7,308 ms` (`8.62 tok/s`, `+12.4%`, `-41.5 ms/round`)**, identical digest `2b459f774e11751b`.
- `w=15` 4 domains (`B=16`, clean A/B `c7_w15_fm8` vs `c7_w15_fm16`, `MT_OVERLAP=1`, `N35_MT=1`):

| Config | `code` | `reasoning` | `prose` | `structured` | Agg tok/s | `tot_ms` | `bytes` MB | `idle_ms` | `eff` GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FUSED_MM_MAX=16` (`c7_w15_fm16`) | 4.702 | 5.274 | 4.233 | 5.694 | 4.913 | 51,295.3 | 110,966.5 | 20,613.5 | 1.685 |
| `FUSED_MM_MAX=8` (`c7_w15_fm8`) | **4.874** | **5.498** | **4.399** | **5.805** | **5.085** | **49,560.8** | 111,602.4 | **18,219.4** | 1.680 |

At `B=16`, `x` exceeds SM86 128 KiB L1 cache (`192-768 KiB`) and `REG:96` hurts occupancy, so `cuBLAS` saves `2,394 ms` (`-32.3 ms/round`) of pure non-SSD compute.

## 3. Restored `NB35` Compact Multi-Token Execution (`N35_MT=1`)

Added `n35_group_ids_kernel<<<1,32>>>` (open-chained hash grouping up to 160 `(tok, ch)` routes into unique expert slots) and `n35_grouped_mxfp4_kernel<UP, NWARPS=4, TILE=8>` (`REG:56`, zero spills, `uint4` codes + `n35_exponent` + `dp4a`, CUDA-graph safe zero-sync path) in `ggml/src/ggml-cuda/mmvq.cu`, hooked in `ggml/src/ggml-cuda/ggml-cuda.cu`. Updated `src/llama-nemo-pager.h` and `src/llama-moe-cache.cpp` to preserve `n29->compact=true` for `n_tokens <= 16` and guard `can_borrow`.

- `w=15` (`c2_n35mt_w15` vs `c1_w15_tap0`, 4 domains x 64 tok): `packs` dropped **`90,988 -> 21,564`** (remaining packs are 100% from `n_ubatch=32` prompt prefill); aggregate eval dropped `59,377 ms` (`4.244 tok/s`) -> **`51,463 ms` (`4.897 tok/s`, `+15.4%`)**: `code 4.16->4.69`, `reasoning 4.54->5.24`, `prose 3.63->4.22`, `structured 4.86->5.69` (restoring 64/64 exact!).
- `--ubatch 16` + `BEL_NEMO_REUSE_MAX_LOANS=64` (`c7_w4_ub16`, `c7_w2_ub16`, `host=8192`): **`packs=0`** (down from `145,896` in N39-B `w=8` and `23,238` in `d1_ord`). Non-SSD `idle_ms` in `c7_w4_ub16` was `10,386.3 ms` vs `d1_ord` `12,372.8 ms` (`-16.1%`).

### Measured Expert-Union Telemetry (`fluxaeros-union`)

| `nt` | `sel` | `uniq` | `gpu` | `host` | `ssd` | Dedup ratio | Source |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 10.0 | 10.0 | 6.2 | 3.0 | 0.8 | 1.00x | `c3_sweep_w0` |
| 2 | 20.0 | 17.0 | 10.4 | 5.1 | 1.5 | 1.18x | `c3_sweep_w1` |
| 3 | 30.0 | 23.1 | 13.4 | 7.4 | 2.3 | 1.30x | `c3_sweep_w2` |
| 4 | 40.0 | 28.5 | 16.9 | 8.9 | 2.7 | 1.40x | `c3_sweep_w3` |
| 5 | 50.0 | 33.2 | 19.7 | 10.3 | 3.2 | 1.51x | `c3_sweep_w4` |
| 7 | 70.0 | 40.6 | 22.8 | 13.0 | 4.7 | 1.72x | `c3_sweep_w6` |
| 9 | 90.0 | 48.3 | 27.0 | 15.6 | 5.8 | 1.86x | `c3_sweep_w8` |
| 16 | 160.0 | 69.8 | 33.1 | 26.8 | 9.9 | 2.29x | `c2_n35mt_w15` |

## 4. Verification Width Sweep & SSD Economics (`code`, `n_gen=64`, `gpu=4608, host=10240`, `c3_sweep_w*`)

| Width (`nt`) | Cold / Warm tok/s | Cold / Warm MB/tok | `acc/gen` | `ssd_mb` (decode) | `active_ms` | `idle_ms` (non-SSD) | `eff` GB/s |
|---:|---|---:|---|---:|---:|---:|---:|
| `ord` (`w=0`) | **10.48 / 13.31** | **88.68 / 53.09** | - | 8,799 | 19,631 | 6,805 | 1.611 |
| `w=1` (`nt=2`) | 10.28 / 12.66 | 96.24 / 60.09 | 27/35 | 9,541 | 19,537 | 6,138 | 1.644 |
| `w=2` (`nt=3`) | 10.23 / 12.70 | 108.09 / 71.01 | 36/52 | 10,861 | 20,606 | **5,357** (-21.3%) | 1.629 |
| `w=3` (`nt=4`) | 9.21 / 11.18 | 121.59 / 84.51 | 36/76 | 12,349 | 21,644 | 5,720 | 1.636 |
| `w=4` (`nt=5`) | 9.28 / 11.39 | 119.87 / 84.99 | 40/84 | 11,587 | 21,792 | 5,646 (-17.0%) | 1.626 |
| `w=6` (`nt=7`) | 7.64 / 9.04 | 152.38 / 117.83 | 41/117 | 15,370 | 24,179 | 6,088 | 1.648 |
| `w=8` (`nt=9`) | 5.89 / 6.71 | 188.42 / 154.60 | 40/160 | 18,859 | 27,022 | 8,288 | 1.641 |

Key finding: Non-SSD compute/idle time of `w=2` (`5.36 s`) and `w=4` (`5.65 s`) already beats ordinary (`6.80 s`). The entire wall-clock deficit on cold/semi-warm `code` comes from extra rejected-suffix SSD reads at `~1.63 GB/s` (`+7.0 MB/tok` at `w=1`, `+17.9 MB/tok` at `w=2`, `+31.9 MB/tok` at `w=4`).

High-acceptance `fib` (`gpu=4608, host=8192`, `n_gen=64`, cold/warm, `c7_fib_w*`):
- `w=0`: `8.394 / 9.803 tok/s` (`140.05 / 114.12 MB/tok`)
- `w=4`: `7.694 / 9.327 tok/s` (`173.74 / 136.63 MB/tok`, `43/73`)
- `w=8`: `6.744 / 7.945 tok/s` (`187.17 / 153.13 MB/tok`, `48/114`, exact)
- `w=15`: `5.111 / 5.925 tok/s` (`252.32 / 217.59 MB/tok`, `48/194`, exact)

## 5. Multi-Token Overlap (`MT_OVERLAP=1`) & Lazy Tail (`LAZY_TAIL_BUDGET`)

- `BEL_NEMO_MT_OVERLAP=1` (`c4_mto_w4` vs `c2_n35mt_w4`, 256/256 exact): improved `reasoning 9.58->9.89` (`after32: 14.44`, `+3.2%`), `prose 7.80->7.99` (`+2.4%`), and `structured 10.92->11.31` (`+3.6%`). On clean `code` (`c7_mto_w4_code` vs `c3_sweep_w4`), SSD traffic was byte-identical (`35,429.89 MB`, `10,977` ops) with `idle_ms=5,953.1` vs `5,646.0` (`9.02/11.04` vs `9.28/11.39` tok/s, minor variance).
- `BEL_NEMO_LAZY_TAIL_BUDGET` (default `-1`, disabled): verified exactness (`256/256` on `w=4` for `budget=0,1,2`). Cut `w=15` `decode_mb_tok` `234.7 -> 89.63 MB/tok` (`code`) and `203.2 -> 79.64 MB/tok` (`structured`). However, per-layer AND across 28 layers truncates too aggressively on cold workloads:

| Run | `avg_orig -> avg_kept` | `draft_n_acc / gen` | `code / reasoning / prose / structured` tok/s |
|---|---:|---:|---|
| `c4_lt0_w4` (`budget=0`) | `4.90 -> 1.00` | `0 / 242` | 8.09 / 7.15 / 7.95 / 8.66 |
| `c5_lt1_w4` (`budget=1`) | `4.90 -> 1.03` | `3/230, 0/242, 2/234, 2/234` | 8.32 / 7.74 / 8.21 / 8.82 |
| `c5_lt2_w4` (`budget=2`) | `4.90 -> 1.23` | `11/198, 7/215, 12/194, 11/201` | 8.82 / 8.15 / 8.72 / 9.39 |
| `c4_lt0_w15` (`budget=0`) | `14.31 -> 1.00` | `0 / 825` | 4.92 / 4.61 / 4.83 / 5.13 |

## 6. Compute Profiling (`BEL_OP_PROF=2`, `c6_prof_w{0,2,4}`)

Note: `BEL_OP_PROF=2` disables CUDA graphs and inserts per-op syncs, attributing async SSD waits to `meta_view`/`other`.
- `draft` `verify_2_8`: `B=3` (`w=2`) `12.21 ms`, `B=5` (`w=4`) `13.62 ms`; inject `prefill_9p`: `4.88 ms / 26.5 tok`.
- `target` `decode_1`: `op_sum=41.99 ms/step` (`moe_experts=4.344`, `vocab_proj=3.377`, `gdn_recurrent=0.681`, `qsa_sparse_attn=0.430`, `rms_norm=10.819`).
- `target` `verify_2_8`:
  - `B=3` (`w=2`, `23.1` uniq = `2.16 GB`): `moe_experts=17.564 ms/step` (`123 GB/s` effective incl. sync overhead).
  - `B=5` (`w=4`, `33.0` uniq = `3.09 GB`): `moe_experts=21.257 ms/step` (`145 GB/s`), `vocab_proj=6.078 ms` (`1.22 ms/tok`), `gdn_recurrent=3.273 ms` (`0.65 ms/tok`), `qsa_sparse_attn=1.964 ms` (`0.39 ms/tok`).
- Marginal `moe_experts` slope (`w=2 -> w=4`): `0.93 GB / 3.70 ms = 251 GB/s`, revealing `~8.95 ms/step` fixed launch/sync overhead across 28 layers. Follow-up kernel work noted (not yet applied): parallelising 8 lanes/row on `UP` (`NB=24` currently leaves lanes 24..31 idle) and specializing `cnt==1`.
- Remaining contention note: `c6_w15_fm8` (`max_b=646 ms`, `eff=1.54 GB/s`) and initial `c7_w15_fm8` (`max_b=537 ms`, `eff=1.38 GB/s`) overlapped with an external `n41b` build and were discarded; clean `c7_w15_fm8` / `c7_w15_fm16` / `c7_mto_w4_code` replaced them. Initial `c7_w4_ub16` at `host=10240` hit `global_oom` during `cudaHostRegister(10 GiB)`; `--host 8192` eliminated OOM completely (`peak_rss=10.1 GiB`, `swap=0`).
