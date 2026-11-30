# Phase II.4B.1 - DSpark Batched Verification Bottleneck Investigation

Diagnostic investigation starting from `feat/dspark-batched-verification` commit `3c71dfe58`. No runtime features, quantization, oracle retraining, or production engine edits were committed; all end-to-end measurements used `bel-server`, and all microscopic kernel, multiplicity, and divergence checks were executed with standalone diagnostics built under `build/dspark-ii4b-results/diag/`.

---

## Executive Summary

Batched DSpark verification (`19.10 - 34.32 tok/s` short median; `29.26 tok/s` 16K) trails both ordinary decode with oracle (`50.20 tok/s` short; `43.78 tok/s` 16K) and sequential DSpark with oracle (`39.71 tok/s` short; `35.89 tok/s` 16K) for three coupled reasons measured directly in CUPTI traces, controlled `bel-server` pool-matching runs, and kernel microbenchmarks:

1. **Exposed PCIe fetch explosion + oracle loss + pool displacement**:
   - In short prompts at width 7 (`folded-7`, `c/r = 2.57` committed/round), checking 8 draft positions per round fetches **1,150.9 MB/round** (`448.4 MB / committed tok`), producing **38.44 ms/round (14.56 ms/committed tok)** of *exposed* H2D latency on `rate_limiter` (`52.55 ms/round` raw H2D).
   - Controlled `bel-server` pool-matching (`ordinary-matched-batch`) isolates two static penalties before batch compute even begins: losing `~980 MiB` of expert pools (`1866+162 -> 1742+103`) to draft weights/workspaces costs **+2.06 ms/tok** (`50.20 -> 45.49 tok/s`), and disabling the oracle (`INK2_ORACLE=0` in batched mode) costs another **+2.73 ms/tok** (`45.49 -> 40.47 tok/s`), for a combined **+4.79 ms/tok (-9.73 tok/s)** baseline handicap.
2. **Small-batch MoE kernel regression (`k_moe_gemv_grp`)**:
   - Batched expert execution (`k_moe_gemv_grp` + `kb_swiglu`, `128`/`121` registers, `33%` occupancy, `uint32_t` 8-col loads, shared-memory E4M3 LUT, 4 split-fetch launches/outer layer with early-return wasted CTAs) takes **18.83 ms/round** at `width=1` (`T=2`) and **49.92 ms/round** at `width=7` (`T=8`) vs **6.46 ms** in ordinary `T=1` decode (`k_gemv_nvfp4_u2` + `k_gemv_mxfp8_sel`: `56/63/40` regs, `67-100%` occupancy, fused SwiGLU).
   - At `M=1`, `k_moe_gemv_grp` is **74% slower** (`199.4 us vs 114.4 us`) than `k_gemv_nvfp4_u2`. At realistic `width=1` (`T=2`, `87.9%` of nonresident and `70.5%` of core experts at `m=1`), repeated decode (`220.9 us`) still beats `k_moe_gemv_grp` (`284.0 us`). At `width=3` (`T=4`), `trace-gemv` expert compute (`22.21 ms/round`) beats `trace-grouped` (`32.02 ms/round`) by **31%**, only losing wall-clock (`27.57 vs 31.02 tok/s`) because `VerifyExpertKernel::gemv` sets `split=0` (exposing all `27.50 ms` of H2D fetch).
3. **Bit-level numerical divergence caused by two specific summation-order mismatches**:
   - Ablation toggles across all 2,038 audit rows prove **0/2038 argmax flips, 0/97,824 route diffs, rmse=0, max_abs=0** (exact bit-for-bit agreement) once two differences are aligned:
     1. `k_moe_gemv_grp` (`WL=32`, 8-col stride, separate `kb_swiglu`) vs decode `k_gemv_nvfp4_u2` (`WL=16` up fused SwiGLU, `WL=8` down): responsible for **9/12 argmax flips** and **69% of route diffs** (`4,267 -> 1,335`, pushing the first route diff from visit 5 to visit 19).
     2. `message_gate_b` calling `gemm(g.down)` -> `k_gemv_bf16_multi` (`WL=32` warp sum) vs decode `k_gate_down` (`256`-thread `block_sum` across `K=4608`): responsible for the remaining **3/12 argmax flips** and all **1,335** remaining Pass 1/2 route diffs starting right after visit 18 (first message gate).

---

## 1. Critical-Path Decomposition

All GPU costs below are computed from CUPTI interval unions (`libtrace.so`, `rate_limiter` 96 tokens short, and `source_review` 16K context + 256 tokens long) in [analyze_section1.py](file:///home/zyxciss/llama.cpp/tools/inkling2/benchmarks/dspark-batched-verification/analyze_section1.py), avoiding any sequential summing across overlapping `compute`, `fetch`, `draft`, and `commit` streams.

Note on accounting in batched mode: `near_ties` retries (5-7 occurrences/96 tok, `~2.27-3.44 ms/round`) execute single-token `step()` outside the batched target CUDA graph and appear in `eager_or_retry`; `commit_ctx_gpu` measures `draft_context` + `draft_frnn` + `k_verify_commit_routes`; `host_launch_sync` = `wall_ms - all_gpu_union_ms`. Sequential DSpark (`trace-sequential7`) executes 95 single-token target steps across 38 draft blocks (`c/r = 2.500`).

### 1A. Per-Round Costs (`ms / round`)

| Configuration | `tok/s` | `c/r` | Draft Total (Trf/Attn/Voc/Mkv) | Target Comp Union | Dense | NVFP4 Exp | MXFP8 Exp | Attn (Glob/Loc) | Vocab | Plan & Disp | Fetch Raw (Hid / **Exp**) | Commit (GPU / Host) | Retry `step()` | Host Sync | Wall / Rnd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `trace-ordinary` | 48.54 | 1.000 | 0.00 | 18.92 | 8.87 | 5.53 | 0.93 | 0.81 (0.14/0.67) | 2.52 | 0.23 | 5.28 (4.32 / **0.96**) | 0.00 / 0.00 | 0.00 | 0.72 | 20.60 |
| `trace-sequential7` (per step) | 36.67 | - | - | 19.93 | 8.88 | 6.19 | 1.31 | 0.81 (0.14/0.67) | 2.49 | 0.24 | 8.13 (5.47 / **2.66**) | 0.13 / 0.00 | 0.00 | 0.84 | 27.27 |
| `trace-sequential7` (per blk, 2.5 step) | 36.67 | 2.500 | 9.28 (1.63/0.08/7.50/0.09) | 49.82 | 22.20 | 15.47 | 3.27 | 2.02 (0.35/1.67) | 6.22 | 0.61 | 20.32 (13.67 / **6.65**) | 0.33 / 0.00 | 0.00 | 2.10 | 68.18 |
| `trace-factorized-1` (`T=2`) | 34.73 | 1.759 | 5.57 (1.58/0.08/3.90/0.01) | 33.65 | 10.69 | 15.23 | 3.33 | 1.04 (0.18/0.87) | 2.65 | 0.76 | 14.34 (7.00 / **7.34**) | 0.15 / 0.04 | 2.24 | 2.09 | 50.65 |
| `trace-folded-1` (`T=2`) | 34.20 | 1.759 | 5.86 (1.59/0.08/4.18/0.01) | 33.96 | 10.71 | 15.39 | 3.44 | 1.06 (0.18/0.88) | 2.65 | 0.77 | 14.79 (7.14 / **7.65**) | 0.15 / 0.04 | 2.27 | 1.97 | 51.44 |
| `trace-folded-2` (`T=3`) | 32.91 | 2.111 | 6.18 (1.59/0.08/4.48/0.03) | 42.11 | 11.57 | 20.87 | 5.01 | 1.08 (0.18/0.90) | 2.68 | 0.96 | 21.61 (10.03 / **11.58**) | 0.18 / 0.05 | 2.71 | 3.07 | 64.16 |
| `trace-grouped` (`folded-3, T=4`) | 31.02 | 2.375 | 6.50 (1.60/0.08/4.79/0.04) | 49.82 | 12.77 | 25.82 | 6.20 | 1.15 (0.19/0.97) | 2.83 | 1.12 | 27.28 (11.98 / **15.30**) | 0.15 / 0.04 | 3.04 | 2.28 | 76.58 |
| `trace-folded-4` (`T=5`) | 27.54 | 2.500 | 6.93 (1.60/0.08/5.21/0.05) | 59.25 | 14.68 | 30.46 | 8.00 | 1.23 (0.19/1.04) | 3.66 | 1.26 | 34.77 (14.47 / **20.31**) | 0.18 / 0.05 | 3.25 | 3.57 | 90.79 |
| `trace-folded-7` (`T=8`) | 20.54 | 2.639 | 9.28 (1.62/0.08/7.49/0.09) | 77.39 | 19.13 | 39.87 | 10.05 | 1.62 (0.24/1.38) | 5.02 | 1.76 | 52.55 (14.12 / **38.44**) | 0.20 / 0.04 | 3.40 | 3.60 | 128.44 |
| `trace-factorized-7` (`T=8`) | 18.80 | 2.568 | 20.87 (1.65/0.08/19.08/0.06) | 76.80 | 19.19 | 39.68 | 9.66 | 1.62 (0.24/1.38) | 4.98 | 1.72 | 49.25 (13.90 / **35.35**) | 0.18 / 0.08 | 3.29 | 3.69 | 136.57 |
| `trace-gemv` (`width 3`) | 27.57 | 2.317 | 6.49 (1.60/0.08/4.78/0.04) | 39.76 | 12.74 | 19.15 | 3.05 | 1.14 (0.19/0.96) | 2.84 | 0.88 | 27.50 (0.00 / **27.50**) | 0.15 / 0.09 | 3.44 | 8.90 | 84.05 |
| `trace-prefill` (`width 3`) | 11.67 | 2.436 | 6.50 (1.60/0.08/4.79/0.04) | 169.86 | 12.90 | 139.13 | 12.96 | 1.17 (0.19/0.98) | 2.84 | 0.90 | 27.64 (0.00 / **27.64**) | 0.15 / 0.06 | 2.79 | 2.31 | 208.69 |
| `trace-16k` (`folded-7, 16K`) | 34.09 | 5.312 | 10.24 (1.62/1.05/7.48/0.09) | 85.59 | 19.01 | 40.03 | 9.43 | 10.31 (6.97/3.34) | 5.01 | 1.85 | 72.02 (12.10 / **59.92**) | 0.21 / 0.04 | 0.01 | 2.90 | 155.83 |

### 1B. Per-Committed-Token Costs (`ms / committed tok`)

| Configuration | `tok/s` | `c/r` | Draft | Dense | NVFP4 Exp | MXFP8 Exp | Attn (G+L) | Vocab | Plan | Fetch Raw | Fetch Hidden | **Fetch Exposed** | Commit GPU | Host + Retry | **Wall / Tok** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `trace-ordinary` | 48.54 | 1.000 | 0.00 | 8.87 | 5.53 | 0.93 | 0.81 | 2.52 | 0.23 | 5.28 | 4.32 | **0.96** | 0.00 | 0.72 | **20.60** |
| `trace-sequential7` | 36.67 | 2.500 | 3.71 | 3.55 | 2.47 | 0.52 | 0.32 | 1.00 | 0.10 | 3.25 | 2.19 | **1.06** | 0.13 | 0.84 | **27.27** |
| `trace-factorized-1` | 34.73 | 1.759 | 3.16 | 6.07 | 8.66 | 1.90 | 0.59 | 1.51 | 0.43 | 8.15 | 3.98 | **4.17** | 0.08 | 2.46 | **28.79** |
| `trace-folded-1` | 34.20 | 1.759 | 3.33 | 6.09 | 8.75 | 1.95 | 0.60 | 1.51 | 0.44 | 8.41 | 4.06 | **4.35** | 0.08 | 2.41 | **29.24** |
| `trace-folded-2` | 32.91 | 2.111 | 2.93 | 5.48 | 9.89 | 2.37 | 0.51 | 1.27 | 0.46 | 10.24 | 4.75 | **5.49** | 0.08 | 2.74 | **30.39** |
| `trace-grouped` (`folded-3`) | 31.02 | 2.375 | 2.74 | 5.38 | 10.87 | 2.61 | 0.49 | 1.19 | 0.47 | 11.49 | 5.05 | **6.44** | 0.06 | 2.24 | **32.24** |
| `trace-folded-4` | 27.54 | 2.500 | 2.77 | 5.87 | 12.18 | 3.20 | 0.49 | 1.46 | 0.50 | 13.91 | 5.79 | **8.12** | 0.07 | 2.73 | **36.32** |
| `trace-folded-7` | 20.54 | 2.639 | 3.52 | 7.25 | 15.11 | 3.81 | 0.61 | 1.90 | 0.67 | 19.91 | 5.35 | **14.56** | 0.07 | 2.65 | **48.67** |
| `trace-factorized-7` | 18.80 | 2.568 | 8.13 | 7.47 | 15.46 | 3.76 | 0.63 | 1.94 | 0.67 | 19.18 | 5.41 | **13.77** | 0.07 | 2.72 | **53.19** |
| `trace-gemv` (`w3`) | 27.57 | 2.317 | 2.80 | 5.50 | 8.27 | 1.32 | 0.49 | 1.22 | 0.38 | 11.87 | 0.00 | **11.87** | 0.07 | 5.33 | **36.27** |
| `trace-prefill` (`w3`) | 11.67 | 2.436 | 2.67 | 5.29 | 57.12 | 5.32 | 0.48 | 1.17 | 0.37 | 11.35 | 0.00 | **11.35** | 0.06 | 2.10 | **85.67** |
| `trace-16k` (`w7, 16K`) | 34.09 | 5.312 | 1.93 | 3.58 | 7.53 | 1.78 | 1.94 | 0.94 | 0.35 | 13.56 | 2.28 | **11.28** | 0.04 | 0.55 | **29.33** |

### 1C. Key Critical-Path Findings

- **Target checkpoint / rollback / commit costs**: Ring KV (`S.K/S.V` overwrite ahead) and `HR=16` conv history rings make rollback cost **0 ms** on the device. Commit cost is tiny (`0.15-0.21 ms` GPU for `draft_context` + `draft_frnn` + `k_verify_commit_routes`, plus `~0.04 ms` host commit bookkeeping). The real state cost is the **774-982 MiB pool displacement** for `V` and `D` buffers.
- **Oracle availability & effectiveness in `ordinary` vs `sequential7` vs `batched`**: In `ordinary` (`50.20` -> `45.88 tok/s` when `INK2_ORACLE=0`) and `sequential7` (`39.71` -> `35.54 tok/s`), the CPU AVX-VNNI oracle is active and saves **1.88 - 2.96 ms/tok**. In batched verification, `ink2_engine.cu:8021` disables `E.oracle_on = false`. Even inside `sequential7`, `verify_ms` (`54.19 ms/round` across `c/r=2.50`) pays full `step()` cost on all accepted tokens plus `+9.28 ms` draft plus `+1.70 ms` extra exposed fetch/step from pool displacement (`2.66 vs 0.96 ms`).
- **Draft transformer vs vocab**: In `folded` mode, `draft_trf + draft_attn + draft_markov` is only `1.68 - 1.79 ms/round` (`19%` of draft time at `width=7`), whereas **`draft_vocab` (`gemv_multi(E.unembed)`) is 4.18 - 7.49 ms/round (`71% - 81%`)**, and in `factorized-7` (`7x` `gemv(E.unembed)`), `19.08 ms/round` (`91%`).
- **`moe_verify` suboptimal split barrier (`ink2_engine.cu:6682`)**: Single-token `moe()` launches both `up(hits)` and `down(hits)` *before* waiting on `E.ev_fetch_partA` (`5760-5762`), overlapping all resident work (`up + down`) with partA+partB fetch. Batched `moe_verify()` waits on `E.ev_fetch_partA` immediately after `up(true)` (`6684`), cutting hit-compute overlap in half before `down(true)`.

---

## 2. Small-Batch Kernel Efficiency (`M = 1, 2, 3, 4, 8`)

Standalone CUDA microbenchmarks ([bench_kernels.cu](file:///home/zyxciss/llama.cpp/tools/inkling2/benchmarks/dspark-batched-verification/bench_kernels.cu)) compiled with `nvcc -O3 -arch=sm_86 --default-stream=per-thread -Xptxas=-v` on RTX 3060 (28 SMs, 360.0 GB/s peak DRAM bandwidth, ~50.9 TFLOPS sparse / ~25.5 TFLOPS dense FP16-accum-FP32 Tensor Core peak).

### 2A. Register Pressure, Shared Memory, and Occupancy (`ptxas` + `cudaOccupancy`)

| Kernel | Regs | Smem | Block | Blks/SM | Occ | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `k_gemv_nvfp4_u2<2,true,16>` (decode up fused) | 56 | 0 B | 128 | 9 | 75% | `uint2` (8B/lane), ALU E4M3, fused SwiGLU |
| `k_gemv_nvfp4_u2<3,false,8>` (decode down) | 63 | 0 B | 128 | 8 | 67% | `WL=8`, zero smem, 3 rows/warp |
| `k_gemv_mxfp8_sel<2,true/false>` | 40 | 0 B | 256 | 6 | 100% | ALU E4M3x2 + `exp2f`, fused SwiGLU |
| `k_moe_gemv_grp<NV=1,R=4,TV=8>` | **128** | 1024 B | 256 | **2** | **33%** | `acc[4][8]` + `wd[4][8]` (`64+` float regs) |
| `k_moe_gemv_grp<NV=1,R=2,TV=8>` | 95 | 1024 B | 256 | 2 | 33% | Halving R still hits 2 blks/SM at `TV=8` |
| `k_moe_gemv_grp<NV=1,R=4,TV=2>` (diag `T<=2`) | 96 | 1024 B | 256 | 2 | 33% | Cuts 32 regs vs `TV=8` |
| `k_moe_gemv_grp<NV=0,R=4,TV=8>` (MXFP8) | **121** | 0 B | 256 | **2** | **33%** | Max 2 CTAs/SM |
| `k_moe_gemv_grp<NV=0,R=2,TV=8>` / `<R=4,TV=2>` | 80 | 0 B | 256 | **3** | **50%** | Escapes 2-CTA cliff |
| `kb_moe_gemm<NV=1/0>` (SIMT prefill) | 48 | 17,408 B | 256 | 5 | 83% | `64x64` smem staging |
| `kb_moe_gemm_tc<NV=1/0,BN=64,FUSED>` | 90 | 17,408 B | 128 | 5 | 42% | FP16 WMMA `16x16x16` + smem padding |
| `k_gemv_bf16<4>` | 52 | 0 B | 128 | 9 | 75% | Dense decode (`R=4`) |
| `k_gemv_bf16_multi<4,TV=8>` | **107** | 0 B | 256 | **2** | **33%** | `acc[4][8]` live even at small `T` |

### 2B. Fixed Multiplicity `U=8` Experts (`M = 1, 2, 3, 4, 8`, unique weights = 35.83 MB NVFP4 / 65.69 MB MXFP8)

| Format | `M` | `rep_decode` (phys -> log GB/s) | `grp_r4` (log GB/s) | `grp_r2` | `grp_tv2` | `pf_simt` | `pf_tc64` (TFLOPS, % dense 25.5TF) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 | 1 | **114.4 us** (313.2 -> 313.2) | 199.4 us (179.7) | 266.4 us | 177.2 us | 1452.0 us | 366.6 us (0.35, 1.4%) |
| NVFP4 | 2 | 221.5 us (323.6 -> 161.8) | 201.4 us (177.9) | 272.1 us | **182.3 us** | 1427.7 us | 375.9 us (0.68, 2.7%) |
| NVFP4 | 3 | 331.3 us (324.5 -> 108.2) | **227.8 us** (157.3) | 308.3 us | - | 1416.0 us | 381.2 us (1.00, 3.9%) |
| NVFP4 | 4 | 440.6 us (325.3 -> 81.3) | **260.5 us** (137.5) | 350.2 us | - | 1421.6 us | 383.5 us (1.33, 5.2%) |
| NVFP4 | 8 | 879.4 us (326.0 -> 40.7) | 487.1 us (73.6) | 591.5 us | - | 1430.6 us | **399.9 us** (2.55, 10.0%) |
| MXFP8 | 1 | **193.9 us** (338.8 -> 338.8) | 228.4 us (287.6) | 229.2 us | 210.9 us | 1414.6 us | 418.2 us (0.30, 1.2%) |
| MXFP8 | 2 | 385.6 us (340.7 -> 170.3) | 265.9 us (247.0) | 257.0 us | **230.7 us** | 1417.4 us | 422.7 us (0.60, 2.4%) |
| MXFP8 | 3 | 578.0 us (340.9 -> 113.6) | 308.4 us (213.0) | **294.4 us** | - | 1417.7 us | 426.7 us (0.90, 3.5%) |
| MXFP8 | 4 | 769.8 us (341.3 -> 85.3) | 371.2 us (177.0) | **353.3 us** | - | 1419.3 us | 429.2 us (1.19, 4.7%) |
| MXFP8 | 8 | 1538.6 us (341.6 -> 42.7) | 765.2 us (85.8) | **694.2 us** | - | 1432.1 us | **442.6 us** (2.30, 9.0%) |

### 2C. Realistic Trace Multiplicity (`visits.tsv`-matched `U` at `T=2, 4, 8`) & Dense BF16 vs `hgemm_tc`

| Case (NVFP4) | `rep_decode` | `grp_r4` (log GB/s) | `pf_tc64` | 44-visit Est (`rep` vs `grp`) |
| --- | ---: | ---: | ---: | ---: |
| `width=1` (`T=2, U=13`, mult=1.23) | **220.9 us** | 284.0 us (205.0) | 554.4 us | **9.72 ms** vs 12.50 ms |
| `width=3` (`T=4, U=19`, mult=1.68) | 440.6 us | **426.6 us** (199.5) | 807.7 us | 19.38 ms vs 18.77 ms |
| `width=7` (`T=8, U=29`, mult=2.21) | 879.0 us | **695.7 us** (186.7) | 1239.0 us | 38.68 ms vs **30.61 ms** |

Dense BF16 `k_gemv_bf16` (repeated) vs `k_gemv_bf16_multi` vs `cublasGemmEx` FP16 TC (`hgemm_tc` incl. `kb_f32_to_f16`):

| Shape | `M=1` rep / multi / TC | `M=2` rep / multi / TC | `M=3` rep / multi / TC | `M=4` rep / multi / TC | `M=8` rep / multi / TC |
| --- | --- | --- | --- | --- | --- |
| `wo (2304x2304)` | 31.5 / **31.5** / 36.6 us | 63.0 / **36.6** / 44.2 us | 94.6 / **40.5** / 44.3 us | 126.1 / 45.0 / **44.4** us | 252.1 / 74.3 / **44.9** us |
| `qkv_local (7168x2304)` | 92.9 / **92.9** / 95.6 us | 185.8 / **98.6** / 105.2 us | 278.7 / **102.9** / 105.6 us | 371.5 / 109.5 / **105.8** us | 743.1 / 182.8 / **106.7** us |
| `unembed` (scaled 131072->200058) | 2536 / **2529** / 2538 us | 5077 / **2547** / 2562 us | 7606 / **2565** / 2570 us | 10141 / 2686 / **2574** us | 20284 / 4994 / **2603** us |

### 2D. Analysis of Microbenchmark Findings

- **Does batched verification genuinely reuse packed weights across positions?** **Yes, within an SM warp**, `k_moe_gemv_grp` decodes each packed `uint32_t` weight word once (`wd[r][0..7]`) and reuses it across up to `nr <= 8` rows mapped to that expert (`m >= 2` cuts NVFP4 `grp_r4` from `199.4 -> 201.4 -> 260.5 -> 487.1 us` vs `114 -> 221 -> 441 -> 879 us` repeated!). However:
  1. **Per-launch inefficiency wipes out weight reuse at small `m`**: At `M=1` (`U=8`), `k_moe_gemv_grp` (`199.4 us`) is **1.74x slower** than `k_gemv_nvfp4_u2` (`114.4 us`) because `TV=8` locks `k_moe_gemv_grp` to **128 regs / 2 blocks/SM (33% occ)**, uses `4B` (`uint32_t`) instead of `8B` (`uint2`), pays `__shared__ float e4[256]` + `__syncthreads()`, writes/re-reads uncompressed FP32 `gu` (`nr * 2304 * 4 B` = up to `0.59 MB` per visit) for a separate `kb_swiglu` kernel, and launches `dim3(N/(8*R), nr)` CTAs across 4 filtered passes (`up(hit)`, `up(miss)`, `down(hit)`, `down(miss)`) where `>40-80%` of CTAs return early (accounting for the gap between single-pass `grp_r4` `18.77 ms` vs real 4-split `trace-grouped` `25.82 ms`).
  2. **Dense `k_gemv_bf16_multi` breaks down above `M=4`**: `ink2_engine.cu:6374` routes ALL `T <= 8` to `k_gemv_bf16_multi` (`107` regs, `33%` occ). At `M=1..3` it achieves `337-364 GB/s`, matching or beating `hgemm_tc`. Above `M=4`, register pressure and 8-way serial inner accumulation drop throughput to **143-185 GB/s** (`3.27 ms` vs `1.71 ms` `hgemm_tc` on 131K, explaining why target `vocab` jumps `2.68 -> 4.84 ms` and folded `draft_vocab` jumps `4.18 -> 7.49 ms` between `width=3` and `width=7`).
  3. **`kb_moe_gemm_tc` (`pf_tc64`) loses on real verification**: On uniform `U=8, M=8`, `pf_tc64` (`399.9 us`) beats `grp_r4` (`487.1 us`) despite `10.0%` dense TC utilization. On real traces (`U=29` with `m=1..2` tail), padding 29 tiles of `TM=64` x `BN=64` degrades `pf_tc64` to **`1,239 us` (1.78x slower than `grp_r4`)**!
- **Why width 1 (`T=2`) is the fastest short batched configuration (`34.32 tok/s`)**: Cumulative acceptance drops sharply down the draft block (`folded-7`: `p1=164/247 = 66.4%`, `p2=39.3%`, `p3=22.7%`, `p4=14.2%`, `p5=8.9%`, `p6=4.9%`, `p7=4.0%`; `folded-1`: `p1=264/373 = 70.8%`), so committed tokens rise only **1.51x** from `width=1` to `width=7` (`1.70 -> 2.57`), while unique nonresident experts rise **4.55x** (`70.2 -> 319.0`), raw H2D rises **3.28x** (`351 -> 1151 MB/rnd`), and target compute rises **2.28x** (`34.0 -> 77.4 ms/rnd`). Thus `width=1` minimizes `(draft + target_comp + exposed_fetch) / committed_tokens`.

---

## 3. Expert Residency, Multiplicity Histograms, & Pool/Oracle Isolation

### 3A. Route-Group Breakdown (`visits.tsv`, 5 short prompts + `source_review` 16K)

| Config | Split | Group | Rounds | `comm/rnd` | `uniq/visit` | `assign/visit` | Mult | Res% | Nonres/rnd | `h2d MB/rnd` | `h2d MB/comm_tok` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `factorized-1` | short | `core_nv` | 373 | 1.697 | 12.36 | 16.00 | 1.29 | 100.0% | 0.0 | 0.00 | 0.00 |
| `factorized-1` | short | `outer_nv` | 373 | 1.697 | 13.12 | 16.00 | 1.22 | 61.3% | 49.5 | 198.25 | 116.82 |
| `factorized-1` | short | `outer_mx` | 373 | 1.697 | 12.61 | 16.00 | 1.27 | 70.7% | 18.7 | 136.89 | 80.66 |
| `folded-1` | short | `outer_nv` | 373 | 1.697 | 13.11 | 16.00 | 1.22 | 59.8% | 51.5 | 205.55 | 121.12 |
| `folded-1` | short | `outer_mx` | 373 | 1.697 | 12.60 | 16.00 | 1.27 | 68.7% | 20.0 | 145.74 | 85.88 |
| `folded-3` | short | `core_nv` | 276 | 2.293 | 18.68 | 31.74 | 1.70 | 100.0% | 0.0 | 0.00 | 0.00 |
| `folded-3` | short | `outer_nv` | 276 | 2.293 | 21.39 | 31.74 | 1.48 | 58.1% | 106.4 | 377.00 | 164.38 |
| `folded-3` | short | `outer_mx` | 276 | 2.293 | 19.38 | 31.74 | 1.64 | 67.0% | 41.9 | 263.03 | 114.69 |
| `folded-7` | short | `core_nv` | 247 | 2.567 | 27.85 | 62.22 | 2.23 | 100.0% | 0.0 | 0.00 | 0.00 |
| `folded-7` | short | `outer_nv` | 247 | 2.567 | 33.23 | 62.22 | 1.87 | 54.1% | 228.2 | 684.88 | 266.82 |
| `folded-7` | short | `outer_mx` | 247 | 2.567 | 28.05 | 62.22 | 2.22 | 63.5% | 90.8 | 465.99 | 181.55 |
| `folded-7` | 16K | `core_nv` | 28 | 4.536 | 29.46 | 62.86 | 2.13 | 100.0% | 0.0 | 0.00 | 0.00 |
| `folded-7` | 16K | `outer_nv` | 28 | 4.536 | 34.73 | 62.86 | 1.81 | 40.1% | 301.2 | 876.60 | 193.27 |
| `folded-7` | 16K | `outer_mx` | 28 | 4.536 | 33.08 | 62.86 | 1.90 | 33.3% | 167.8 | 805.31 | 177.55 |

### 3B. Exact Per-Expert Multiplicity Histograms (`DIAG_HIST=1`, unique active experts)

| Config | Group | `mult` | `m=1` | `m=2` | `m=3` | `m=4` | `m=5` | `m=6` | `m=7` | `m=8` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `short w=1` (`T=2`) | `core_nv` | 1.29 | 70.5% | 29.5% | - | - | - | - | - | - |
| `short w=1` (`T=2`) | `nv_res` | 1.30 | 70.3% | 29.7% | - | - | - | - | - | - |
| `short w=1` (`T=2`) | **`nv_nonres`** | **1.12** | **87.9%** | 12.1% | - | - | - | - | - | - |
| `short w=1` (`T=2`) | **`mx_nonres`** | **1.13** | **87.2%** | 12.8% | - | - | - | - | - | - |
| `short w=3` (`T=4`) | `core_nv` | 1.70 | 58.0% | 22.4% | 11.2% | 8.4% | - | - | - | - |
| `short w=3` (`T=4`) | **`nv_nonres`** | **1.26** | **79.2%** | 16.2% | 3.6% | 1.0% | - | - | - | - |
| `short w=3` (`T=4`) | **`mx_nonres`** | **1.31** | **76.8%** | 17.1% | 4.7% | 1.4% | - | - | - | - |
| `short w=7` (`T=8`) | `core_nv` | 2.23 | 48.7% | 21.9% | 11.4% | 6.7% | 4.2% | 2.8% | 2.1% | 2.2% |
| `short w=7` (`T=8`) | `nv_res` | 2.39 | 41.3% | 25.8% | 13.8% | 7.2% | 4.1% | 2.7% | 2.1% | 3.0% |
| `short w=7` (`T=8`) | **`nv_nonres`** | **1.49** | **67.7%** | 21.8% | 6.7% | 2.3% | 0.9% | 0.3% | 0.2% | 0.1% |
| `short w=7` (`T=8`) | `mx_res` | 2.82 | 34.0% | 23.3% | 14.6% | 8.9% | 6.2% | 4.6% | 3.4% | 5.0% |
| `short w=7` (`T=8`) | **`mx_nonres`** | **1.60** | **65.1%** | 21.2% | 7.5% | 3.4% | 1.6% | 0.7% | 0.3% | 0.2% |
| `16K w=7` (`T=8`) | `core_nv` | 2.13 | 50.5% | 22.4% | 11.2% | 6.3% | 3.6% | 2.7% | 1.8% | 1.6% |
| `16K w=7` (`T=8`) | **`nv_nonres`** | **1.54** | **65.3%** | 23.4% | 6.7% | 2.6% | 1.0% | 0.5% | 0.3% | 0.2% |
| `16K w=7` (`T=8`) | **`mx_nonres`** | **1.69** | **60.4%** | 23.4% | 9.0% | 3.8% | 2.0% | 1.0% | 0.1% | 0.4% |

Key insight: Nonresident experts are heavily cold singletons (`m=1` is **87.9%** at width 1, **79.2%** at width 3, **67.7%** at width 7), whereas high multiplicities (`m >= 4`) occur predominantly on already-resident core (`17.9%`) and resident outer (`19.1% NV / 28.1% MX`) experts.

### 3C. Controlled `bel-server` Oracle vs VRAM Displacement Factorial (`short`, 5 prompts)

Using `INK2_ALLOW_TUNING_OVERRIDE=1 INK2_OFF_MARGIN_MIB=<838|1046>` on `bel-server` cleanly isolates pool shrinkage from losing the predictive oracle:

| Run | Oracle | Pools (`NV + MX`) | Median (`tok/s`) | Rates (`5` prompts) | `ms/tok` | Effect Isolated |
| --- | --- | --- | ---: | --- | ---: | --- |
| `ordinary` | ON (`0.22`) | `1866 + 162` | **50.20** | `[49.42, 50.20, 51.25, 50.52, 49.36]` | 19.92 | Reference decode |
| `ordinary-no-oracle` | OFF | `1866 + 162` | **45.88** | `[43.04, 46.28, 48.70, 45.88, 44.42]` | 21.80 | Oracle loss at full VRAM: **+1.88 ms/tok (-4.32 tok/s)** |
| `ordinary-matched-seq-oracle1` | ON | `1769 + 115` | **47.05** | `[46.32, 47.05, 48.07, 47.42, 46.45]` | 21.25 | Draft displacement (~774 MiB): **+1.33 ms/tok (-3.15 tok/s)** |
| `ordinary-matched-seq-oracle0` | OFF | `1769 + 115` | **41.63** | `[39.71, 41.63, 43.30, 42.36, 40.33]` | 24.02 | Seq VRAM + no oracle: **+4.10 ms/tok (-8.57 tok/s)** |
| `ordinary-matched-batch-oracle1` | ON | `1742 + 103` | **45.49** | `[43.30, 44.42, 46.59, 46.28, 45.49]` | 21.98 | Batch+draft displacement (~980 MiB): **+2.06 ms/tok (-4.71 tok/s)** |
| `ordinary-matched-batch-oracle0` | OFF | `1742 + 103` | **40.47** | `[38.50, 40.47, 42.42, 41.13, 39.26]` | 24.71 | Batch VRAM + no oracle: **+4.79 ms/tok (-9.73 tok/s)** |
| `sequential7` | ON | `1771 + 115` | **39.71** | `[41.46, 39.71, 39.66, 38.93, 39.87]` | 25.18 | Draft + serial verify overhead vs matched ordinary: **+3.93 ms/tok** |
| `sequential7-no-oracle` | OFF | `1771 + 115` | **35.54** | `[35.28, 35.60, 36.69, 35.54, 35.34]` | 28.14 | Oracle benefit inside `sequential7`: **-2.96 ms/tok (+4.17 tok/s)** |

---

## 4. Heterogeneous Execution Feasibility (`i5-12400` 5T AVX2-VNNI256 vs PCIe H2D + RTX 3060)

Standalone pinned-host benchmark ([bench_hetero.cu](file:///home/zyxciss/llama.cpp/tools/inkling2/benchmarks/dspark-batched-verification/bench_hetero.cu)) running unmodified `ink2_cpu.cpp` 5-thread workers (`q8_rows_vnni256` for NVFP4 int8-act, `mx_rows_avx2` for MXFP8) over pinned host memory, rotating 32 experts to defeat L3 aliasing, alongside GPU `k_fetch` (`23.0 GB/s` isolated PCIe) and resident `k_moe_gemv_grp`:

| Group | `M` | Rows | `CPU_iso` (us) | `H2D + GPU` (`H2D` us + total us) | `CPU + GPU_res` (us) | `CPU + PCIe` (us, contam factor) | PCIe BW during CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 `E=1` (`4.48 MB`) | 1 | 1 | **204.7** | 234.7 (`197.4`) | 185.2 | **287.7** (`1.41x`) | 17.24 GB/s |
| NVFP4 `E=1` (`4.48 MB`) | 2 | 2 | 257.8 | **240.5** (`197.6`) | 254.1 | 366.3 (`1.42x`) | 17.09 GB/s |
| NVFP4 `E=1` (`4.48 MB`) | 3 | 3 | 331.4 | **260.2** (`212.9`) | 338.0 | 445.7 (`1.35x`) | 17.23 GB/s |
| NVFP4 `E=1` (`4.48 MB`) | 4 | 4 | 405.6 | **253.9** (`197.4`) | 396.7 | 507.7 (`1.25x`) | 17.86 GB/s |
| NVFP4 `E=1` (`4.48 MB`) | 8 | 8 | 687.7 | **285.1** (`197.7`) | 682.2 | 858.0 (`1.25x`) | 18.61 GB/s |
| NVFP4 `E=3` (`13.44 MB`) | 1 | 3 | **544.0** | 659.2 (`584.4`) | 546.8 | **836.7** (`1.54x`) | 13.66 GB/s |
| NVFP4 `E=3` (`13.44 MB`) | 2 | 6 | 741.6 | **672.8** (`584.9`) | 749.4 | 1059.4 (`1.43x`) | 14.20 GB/s |
| NVFP4 `E=3` (`13.44 MB`) | 3 | 9 | 949.7 | **689.7** (`584.8`) | 953.9 | 1326.7 (`1.40x`) | 14.64 GB/s |
| NVFP4 `E=3` (`13.44 MB`) | 4 | 12 | 1182.6 | **749.8** (`607.6`) | 1447.2 | 1551.7 (`1.31x`) | 15.35 GB/s |
| NVFP4 `E=3` (`13.44 MB`) | 8 | 24 | 2028.1 | **763.6** (`589.4`) | 2042.7 | 2360.4 (`1.16x`) | 17.97 GB/s |
| MXFP8 `E=2` (`16.42 MB`) | 1 | 2 | **748.5** | 789.4 (`713.8`) | 753.8 | **1330.2** (`1.78x`) | 13.75 GB/s |
| MXFP8 `E=2` (`16.42 MB`) | 2 | 4 | 1125.0 | **806.1** (`713.6`) | 1135.4 | 1789.5 (`1.59x`) | 14.79 GB/s |
| MXFP8 `E=2` (`16.42 MB`) | 3 | 6 | 1464.2 | **825.1** (`713.9`) | 1476.5 | 2097.2 (`1.43x`) | 15.77 GB/s |
| MXFP8 `E=2` (`16.42 MB`) | 4 | 8 | 2263.3 | **1199.6** (`910.0`) | 2190.9 | 2474.1 (`1.09x`) | 16.68 GB/s |
| MXFP8 `E=2` (`16.42 MB`) | 8 | 16 | 3237.4 | **926.4** (`713.4`) | 3224.2 | 3984.7 (`1.23x`) | 18.57 GB/s |

Conclusions for heterogeneous scheduling:
1. **CPU+GPU_res has zero contention** (`204.7 -> 185.2 us`, `544.0 -> 546.8 us`, `748.5 -> 753.8 us`), making isolated CPU execution competitive **strictly at `m=1`** (`204.7 vs 234.7 us` NVFP4; `544.0 vs 659.2 us` NVFP4 E=3; `748.5 vs 789.4 us` MXFP8).
2. **CPU+PCIe causes severe single-channel DDR4 contention (`16 GiB` single-channel DDR4-3200)**: Concurrent `k_fetch` (`23.0 GB/s` solo) saturates the same single DDR4 channel, slowing CPU workers **1.35x - 1.78x** while simultaneously throttling PCIe H2D from `23.0 GB/s` down to **13.7 - 18.6 GB/s**! Thus running CPU cold experts simultaneously with H2D fetches delays *both* paths and loses to H2D+GPU on virtually every group (`m >= 2` unconditionally, and `m=1` whenever PCIe is active!).
3. Current `ink2_cpu.cpp:564` also loops over `ri = 0..m-1` per expert instead of decoding/unpacking weights once in AVX2 registers across `m` rows. Even if weight-batched, PCIe contention prevents offloading nonresident experts simultaneously with heavy H2D transfers; CPU execution is only beneficial for *non-PCIe* offloaded experts (e.g., all misses of a low-miss visit handled on CPU while core/resident work executes on GPU, zero `k_fetch`).

---

## 5. Numerical Divergence Investigation (All 12 Disagreements)

### 5A. Per-Token Layer Profile of All 12 `audit-short` Flips (`DIAG_LAYERS=1`)

Baseline `audit-short` had 12 top-token flips across 3,087 audited rows (`directed_cycle`: 5, `replication`: 1, `intervals`: 3, `utf8`: 3) and `rate_limiter` had its earliest route diff at **visit 5**. Even `round=0, r=0` showed nonzero hidden-state diffs (`max_abs = 0.006 - 0.010` on prompts 0, 5, 6):

| Prompt | Pos / Rnd / `r` | Step Top1 (`logit`) vs Top2 (`logit`) | Gap | Batch Pick | `lg_max` / `lg_rmse` | First `out>1e-4` | First Route Diff | Peak `out` Diff |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `directed_cycle` | `49` / 5 / 7 | `150406` (26.950) vs `150131` (26.949) | 0.000895 | `150131` | 0.319 / 0.065 | visit 8 (3.9e-4) | visit 21 | 0.885 (v41) |
| `directed_cycle` | `86` / 24 / 7 | `11` (27.319) vs `149887` (27.261) | 0.057877 | `149887` | 0.388 / 0.110 | visit 5 (2.1e-3) | visit 26 | 1.230 (v35) |
| `directed_cycle` | `122` / 44 / 2 | `150244` (26.876) vs `154837` (26.876) | 0.000664 | `154837` | 0.023 / 0.006 | visit 14 (6.0e-4) | visit 36 | 0.067 (v41) |
| `directed_cycle` | `146` / 52 / 6 | `150563` (27.549) vs `150054` (27.520) | 0.028820 | `150054` | 0.294 / 0.079 | visit 9 (7.9e-4) | visit 32 | 0.657 (v35) |
| `directed_cycle` | `148` / 53 / 6 | `220` (27.564) vs `165647` (27.556) | 0.007875 | `165647` | 0.347 / 0.086 | visit 4 (3.2e-4) | visit 39 | 1.160 (v41) |
| `replication` | `55` / 8 / 7 | `149879` (27.523) vs `154618` (27.404) | **0.118776** | `154618` | 0.874 / 0.183 | visit 7 (2.2e-4) | visit 35 | 2.290 (v41) |
| `intervals` | `70` / 8 / 6 | `68014` (25.186) vs `13` (25.175) | 0.010742 | `13` | 0.737 / 0.161 | visit 10 (2.2e-4) | visit 23 | 1.730 (v41) |
| `intervals` | `94` / 20 / 3 | `100619` (23.995) vs `32` (23.990) | 0.004835 | `32` | 0.381 / 0.084 | visit 16 (3.6e-4) | visit 34 | 0.693 (v41) |
| `intervals` | `115` / 29 / 5 | `156411` (27.484) vs `151016` (27.377) | **0.107109** | `151346` | 0.743 / 0.105 | visit 4 (7.9e-4) | visit 13 | 0.815 (v41) |
| `utf8` | `43` / 2 / 6 | `69645` (27.397) vs `33163` (27.397) | 0.000429 | `33163` | 0.887 / 0.172 | visit 7 (2.9e-4) | visit 28 | 0.509 (v29) |
| `utf8` | `63` / 12 / 7 | `8` (25.024) vs `39998` (25.013) | 0.011501 | `39998` | 0.675 / 0.130 | visit 13 (6.4e-4) | visit 24 | 0.456 (v45) |
| `utf8` | `64` / 13 / 5 | `52` (19.930) vs `39998` (19.756) | **0.173634** | `39998` | 1.810 / 0.412 | visit 16 (2.2e-3) | visit 20 | 2.300 (v29) |

Three of the twelve flips exceed the `0.10` near-tie threshold (`0.1071`, `0.1188`, `0.1736`), proving they are **not** mere floating-point near-ties: tiny initial rounding noise flips discrete top-8 MoE experts (`visits 5..39`), amplifying hidden-state errors to `0.5 - 2.3` and logit errors to `max_abs = 0.87 - 1.81` (`3.92` worst-case across audit rows).

### 5B. Causal Toggle Proof (`diag_probe` on all 5 critical audit prompts)

| Toggle Configuration | Argmax Diffs | `max_abs` | Mean `rmse` | Total Route Diffs | Visit-5 Diffs | Earliest Route Diff |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `TOGGLE=0` (baseline) | `12 / 2013` | 3.92277 | 0.08276 | 4,267 | 1 | visit 5 |
| `TOGGLE=2` (`conv_rn`: `__fmul_rn` in `kb_conv`) | `12 / 2013` | 3.92277 | 0.08276 | 4,267 | 1 | visit 5 |
| `TOGGLE=4` (`single_gemv`: `gemv` replacing `gemv_multi`) | `11 / 2013` | 3.92360 | 0.08313 | 4,303 | 1 | visit 5 |
| `TOGGLE=8` (`gate_down_only`: `k_gate_down` in `message_gate_b`) | `5 / 2038` | 5.06742 | 0.07859 | 3,944 | 1 | visit 5 |
| `TOGGLE=1` (`u2_moe`: decode `k_gemv_nvfp4_u2`/`mxfp8` + sync) | `3 / 2013` | 3.76732 | 0.05112 | 1,335 | **0** | visit 19 |
| **`TOGGLE=9` (`u2_moe + gate_down`)** | **`0 / 2038`** | **`0.0`** | **`0.0`** | **`0`** | **`0`** | **None (bit-identical)** |

Root cause conclusion:
1. **`k_moe_gemv_grp` (`WL=32`, 8-col stride, separate `kb_swiglu`) vs `k_gemv_nvfp4_u2` (`WL=16/8`, 16-col stride, fused `swiglu1`)** is the primary root cause: switching it eliminates all route diffs across visits `0..18`, cuts total route diffs by **69%** (`4,267 -> 1,335`), and eliminates **9/12** argmax flips.
2. **`message_gate_b` (`gemv_multi(g.down)` = `WL=32` `warp_sum`) vs `message_gates` (`k_gate_down` = 256-thread `block_sum` across `K=4608`)** is the secondary root cause: `TOGGLE=1` stays bit-clean through visit 17 and first diverges at **visit 19** (the visit immediately after visit 18's first message gate). Combining `u2_moe + gate_down` (`TOGGLE=9`) produces **exact `rmse = 0`, `max_abs = 0`, `0/2038` argmax flips, and `0` route diffs across all 48 visits** (meaning `k_attn_partial_gqa`, `kb_conv`, `k_attnres`, `k_gemv_bf16_multi`, and KV/conv state ring commits are already bit-exact).

---

## 6. Ranked Latency Breakdown, Plausible Speedup Ceilings, and Top 3 Implementation Tasks

### 6A. Ranked Recoverable Latency Costs (`trace-folded-1` vs `trace-grouped` vs `trace-folded-7` vs `trace-16k`)

| Rank | Latency Cost Bucket | `folded-1` (`w1`) | `grouped` (`w3`) | `folded-7` (`w7`) | `16K` (`w7`) | Root Driver |
| ---: | --- | --- | --- | --- | --- | --- |
| **1** | **Exposed PCIe fetch** | **4.35 ms/tok** (`7.65/rnd`) | **6.44 ms/tok** (`15.30/rnd`) | **14.56 ms/tok** (`38.44/rnd`) | **11.28 ms/tok** (`59.92/rnd`) | Oracle disabled + 980 MiB displacement + unhidden misses (`partA` barrier before `down(hits)` + cold tail waste) |
| **2** | **MoE expert compute regression** | **10.70 ms/tok** (`18.83/rnd`) | **13.48 ms/tok** (`32.02/rnd`) | **18.92 ms/tok** (`49.92/rnd`) | **9.31 ms/tok** (`49.46/rnd`) | `k_moe_gemv_grp` (`128` regs, `33%` occ, 4 split launches, unfused SwiGLU); `1.74x` slower per work unit than `u2` |
| **3** | **Draft + Target Vocab / Dense BF16 (`M>=4`)** | `2.38 ms/tok` draft vocab (`4.18/rnd`) | `2.02 ms/tok` draft vocab (`4.79/rnd`) | `2.84 ms/tok` draft vocab + `1.90` target vocab + dense >4 | `1.41 ms/tok` draft vocab | `gemv_multi(E.unembed)` runs FP32 `107`-reg SIMT GEMV instead of TC `hgemm` for draft logits |
| **4** | **Near-tie `step()` retries** | ~1.29 ms/tok (`2.27/rnd`) | ~1.28 ms/tok (`3.04/rnd`) | ~1.29 ms/tok (`3.40/rnd`) | ~0.00 ms/tok | Caused by numerical divergence from `k_moe_gemv_grp` + `message_gate_b`; vanishes when bit-exact |
| **5** | **Planning + Dispatch + Host Sync** | `1.56 ms/tok` | `1.43 ms/tok` | `2.03 ms/tok` | `0.89 ms/tok` | Serial `k_cache_plan` thread-0 loop (`0.22 -> 1.08 ms/rnd`), `kb_moe_plan`, graph launch gaps |

### 6B. Maximum Plausible Speedup Ceilings (from Measured Critical-Path Data)

Assuming current Markov draft acceptance (`c/r = 1.70` w1, `2.29` w3 short; `4.54 - 5.31` w7 16K):

- **Short (`width=1`, `T=2`, current `34.32 tok/s`)**: Fixing MoE (`u2`-speed weight-reused `~9-10 ms/rnd`), restoring bit-exactness (eliminating `2.27 ms/rnd` retries -> `0`), TC `draft_vocab` (`4.18 -> ~2.5 ms/rnd`), and re-enabling oracle prefetch + `down(hits)`-before-`partA` overlap (`7.65 -> ~2.0 ms/rnd` exposed): realistic round budget `~3.8 (draft) + ~22.5 (comp) + ~2.0 (exp) + ~1.5 (host) = ~29.8 ms/rnd` -> **`17.5 ms/tok` (~57 tok/s, ~1.66x over `folded-1`, +14% over `50.2 tok/s` ordinary)**.
- **Short (`width=3`, `T=4`, current `29.90 tok/s`)**: `~4.0 (draft) + ~29.5 (comp with weight-reused u2 + fixed split order) + ~3.0 (exposed fetch *requiring* ~50% oracle/prefetch miss reduction) + ~1.8 (host) = ~38.3 ms/rnd` -> **`16.7 ms/tok` (~60 tok/s, ~2.0x over `folded-3`, +19% over ordinary)**. Note: without cutting the `640 MB/rnd` (`27.3 ms` raw PCIe) miss volume, exposed fetch alone caps `width=3` near `~46-48 tok/s` regardless of compute speed.
- **`16K` (`width=7`, `c/r ~ 4.8 - 5.3`, current `29.26` - `34.09 tok/s`)**: Fixing MoE (`49.5 -> ~19 ms/rnd`) + TC `draft_vocab` reduces pure compute to `~56 ms/rnd`, but current `72.0 ms/rnd` (`1.68 GB/rnd`) raw PCIe would still keep rounds near `75+ ms` (`~64 tok/s`). Pairing compute fixes with oracle prefetching (cutting exposed fetch to `~5-8 ms/rnd` beyond compute) puts rounds around `~65-70 ms/rnd` -> **`13-14.5 ms/tok` (~68-75 tok/s, ~2.2-2.4x over `folded-7` 16K, ~1.55-1.7x over `43.78 tok/s` ordinary 16K)**.

### 6C. Top 3 Recommended Implementation Tasks

1. **Replace `k_moe_gemv_grp` + split wait order and restore bit-exact verify arithmetic (`u2` + `message_gate_b` `block_sum`)**:
   - Write a register-lean batched MoE kernel matching `k_gemv_nvfp4_u2`'s `WL=16/8` `uint2` layout and fused `swiglu1`, specialized for small `T` (`TV=2, 4` to stay under 64-80 regs / `50-75%` occ) or compact active-tile compaction `(tile_idx, is_resident)` to eliminate the 4-pass early-exit grid waste, move `WaitEvent(ev_fetch_partA)` *after* launching `down(hits)` matching decode `moe()`, and use `k_gemv_bf16_multi_rows(..., decode_reduce=true)` in `message_gate_b` for `g.down`. This simultaneously removes up to `~5-10 ms/tok` of MoE compute + retry overhead AND restores `0/2038` bit-exact parity (`rmse=0`).
2. **Extend the CPU AVX-VNNI Oracle & Async Prefetch Pipeline to Batched Verification + Width-Gated Tail Fetching**:
   - Re-enable oracle taps (`tap0+1`, `tap6`) on the anchor/accepted path inside `forward_rows` and execute asynchronous coda/next-round prefetches cleanly against the batched verify pool, paired with adaptive draft-width throttling (`width=1..3` on low-acceptance short prompts vs `width=7` on high-acceptance long/code prompts) so raw PCIe miss traffic fits inside the target compute envelope instead of inflating `448 MB/comm_tok`.
3. **Move Folded Draft Unembedding (`E.unembed`, `width >= 2`) onto Tensor Core `hgemm`**:
   - Route `draft_device()`'s `gemv_multi(E.unembed)` (and optionally dense projections where appropriate, leaving target verification exact) through `hgemm` / `cublasGemmEx` (`FP16 -> FP32`), cutting `draft_vocab` at `width=3..7` by ~35-48% (`~4.8-7.5 -> ~2.6-3.9 ms/round`) with zero effect on target verification exactness.
