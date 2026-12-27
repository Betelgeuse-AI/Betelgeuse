# N27 - Pulsar Sparse: Exact Activation-Conditioned Expert Execution

Base: Betelgeuse `main` at `eb5d271fb`. Research investigation with CPU/CUDA-hook measurements, read-only `O_DIRECT io_uring` SSD benchmarking, offline reversible layout audits, and trace-driven residency simulations. **No runtime change was made to `bel-server` or production execution.** Keep N25 (`23.13 tok/s` cold pooled) for production.

## Decision checkpoint

- **Exact activation-conditioned partial `W_down` execution is rejected for SSD traffic reduction on the current hardware budget (RTX 3060 12 GiB, 15.4 GiB RAM, Foxin 512 GB NVMe, `MemoryMax=14G`).** Per P6/P7 gating rules, no speculative sparse execution path is forced into production.
- **P0 (actual sparsity)**: Across six independent captures (`code`, `reasoning`, `prose`, `structured`, `64k`, `128k`; ~1.69 billion activations total), exact `act == 0.0f` sparsity after clamped squared ReLU is consistently **80.44%-82.60%** (`712.7-801.0` active channels out of `4,096`). `Q8_1`-induced zero sparsity is **83.36%-85.20%**. Zero negative zeros, zero non-finite activations, and zero non-finite `Q8_1` scales were observed across all captures.
- **P0 (physical vs mathematical sparsity)**: In native contiguous MXFP4 order, only **0.92%-2.02%** of 32-element `W_down` blocks are all-zero (**1.37%-2.80%** conditioned on SSD misses). Even after out-of-sample per-expert column sorting, **64k->128k** transfer degrades in deep layers (`blk=18..33`: `code->64k r=0.17-0.31`, `code->128k r=0.10-0.21`), whereas short-chat pairs correlate tightly (`r=0.803-0.881`).
- **P1/P4 (lossless representation and exactness)**: A column-oriented, scale-separated lossless MXFP4 layout (`scales[768][128]` = `98,304 B` + `cols[4096][384]` = `1,572,864 B` = `1,671,168 B`, zero padding) passed byte-exact roundtrip (`memcmp == 0` under random permutation) and bitwise FP32 parity against canonical `vec_dot_mxfp4_q8_1` on synthetic edge cases (including `-0.0f`, `NaN`/`+/-Inf` fallback, `e == 0xFF`, `e == 0x00`, E2M1 `-0` nibble `0x08`) and real sampled NNS1 experts (`28` experts, `2,752,512` MXFP4 blocks, `0` NaN scales, `0` zero scales, `5,124,835` E2M1 `-0` nibbles).
- **P3 (Foxin NVMe physical cost)**: Sequential `1.59 MiB` `full_down` reads achieve `1.742 GB/s` (**`959 us/exp`** at QD=4). Selective cold-miss `W_down` reads (`freq_oo_g0`: `50 x 20 KiB`, `freq_oo_g4`: `9 x 144 KiB`) take **`1,622-3,541 us/exp`** (**1.69x-3.69x slower** than reading all of `W_down` sequentially!). Selective cold-tail reads only beat `full_down` latency when >=50%-75% of `W_down` is already resident in RAM (`keep75_g4`: `5 x 28 KiB` = **`195 us/exp`** at QD=32).
- **P5 (1,023-step long-context replay)**: At fixed `1,685` GPU + `11,776 MiB` host budget, no split Full+Skeleton asymmetric configuration beats baseline full-pair LRU latency on `64k_an_1024`, `64k_code_1024`, or `128k_an_1024`, and even under an optimistic zero-penalty byte-addressable SSD (`ideal_col`, `within_128k` column order):
  - `128k_an_1024`: `112.72 -> 108.02 MB/t` (`-4.2%`, still 3.1x-4.3x above `25-35 MB/t`). Real 4 KiB slabs: `110.26 MB/t` (`-2.2%`), **`67.34 ms` vs `65.69 ms` SSD baseline**.
  - `64k_an_1024`: `44.83 -> 45.53 MB/t` (worse in every tested configuration).
  - `64k_code_1024`: `78.83 -> 67.04 MB/t` ideal (`-15.0%`), `74.04 MB/t` real 4 KiB (`-6.1%`), **`46.87 ms` vs `45.94 ms` SSD baseline**.
- **P7 (alternative exact compression floor)**: On 28 real sampled NNS1 experts (1 per MoE layer), E8M0 scale entropy is **`0.801 bits/sym`** (vs 8) and E2M1 nibble entropy is **`3.882 bits/sym`** (vs 4), giving a **marginal Shannon floor of `3.9075 BPW`** (vs `4.2500` native MXFP4, **`+0.3675 BPW` above** N26's required `3.54 BPW` at fixed `K=5,369`). SoA-split `zlib-9` achieves **`3.949 BPW`** (vs `4.116 BPW` interleaved).

## P0 - Authoritative activation semantics and sparsity measurements

### Canonical decode path verified in source

1. Activation (`src/models/nemochonk.cpp:28`, `src/llama-graph.cpp:2278-2283`, `src/llama-graph.cpp:2998-3005`, `ggml/src/ggml-cuda/unary.cu:40-71`):
   - `hparams.relu_clamp = 16.0f`.
   - `x1 = ggml_scale(up, 1.0f / 16.0f)`
   - `x2 = tanhf(x1)` (note: prefill kernel `np_relu_clamp_sqr` in `ggml/src/ggml-cuda/nemo-prefill.cu:314` uses `tanh.approx.f32`; decode uses `op_tanh` -> `tanhf`).
   - `x3 = ggml_scale(x2, 16.0f)`
   - `x4 = fmaxf(x3, 0.0f)`
   - `act = x4 * x4` (`ffn_moe_relu_sqr-<il>`, F32 `[4096, 10, 1]`).
2. Down-projection (`src/llama-arch.cpp:1653`, `ggml/src/ggml-cuda/quantize.cu:106-152`, `ggml/src/ggml-cuda/vecdotq.cuh:310-329`):
   - `llm_arch_mmid_down_bf16(LLM_ARCH_NEMOCHONK)` is `false`; decode `down_exps` uses `GGML_TYPE_MXFP4` x `Q8_1` (`vec_dot_mxfp4_q8_1`).
   - In `quantize_q8_1`, `d = amax / 127.0f` and `q8 = amax == 0 ? 0 : roundf(xi / d)`. Any `act[j] == 0.0f` maps exactly to `q8[j] = 0`, contributing exact integer `0` to `sumi`.
   - `vec_dot_mxfp4_q8_1` processes each 32-element MXFP4 block as two 16-element half-blocks: `iqs=0` covers `{0..7, 16..23}` and `iqs=2` covers `{8..15, 24..31}`. Per half-block `|sumi| <= 16 * 12 * 127 = 24,384` (no `int32` overflow).

### Capture setup

Built diagnostic `LD_PRELOAD` hook `scripts/nemochonk/n27-act-capture.cpp` (same pattern as `n11-activity.cpp`), recording exact 1-bit `f32` and `q8_1` non-zero bitmasks plus edge-case counters aligned to `ffn_moe_topk-<il>`. Captured with `scripts/nemochonk/n27_capture.py` under `MemoryMax=14G` using N25 production settings (`host=12,800 MiB` short, `host=11,776 MiB` long, `PF_RING=12`, `PF_SEED_MODE=1`, `PF_SEED_GPU=1`, `PF_SEED_GPU_DIRECT=1`, `PF_SEED_REUSE=1`, `REUSE_EPOCH=1`, `REUSE_SLOW_PWR=1.5`, `REUSE_SLOW_HL=128`).

### Overall sparsity, edge cases, and original-order structured sparsity

| Domain / ctx | Steps | Uniq exp | `zero_f32` | Active/4096 | `zero_q8` | `q8` extra zero | `negzero` / `nonfin` / `d_nonfin` | Orig all-zero 8 / 16 / `iqs16` / 32 / 64 / 128 / 256 |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `code` | 255 | 5,837 | 80.50% | 798.7 | 83.39% | 2.89% | 0 / 0 / 0 | 21.44 / 6.34 / 6.34 / **1.05** / 0.13 / 0.02 / 0.00% |
| `reasoning` | 255 | 5,058 | 80.44% | 801.0 | 83.36% | 2.91% | 0 / 0 / 0 | 21.18 / 6.10 / 6.11 / **0.92** / 0.08 / 0.00 / 0.00% |
| `prose` | 220 | 5,248 | 82.55% | 714.6 | 85.11% | 2.55% | 0 / 0 / 0 | 25.85 / 8.94 / 8.96 / **1.81** / 0.22 / 0.02 / 0.00% |
| `structured` | 255 | 6,137 | 81.19% | 770.6 | 83.97% | 2.78% | 0 / 0 / 0 | 22.76 / 7.06 / 7.07 / **1.24** / 0.15 / 0.02 / 0.00% |
| `64k` analysis | 255 | 6,715 | 80.72% | 789.5 | 83.52% | 2.80% | 0 / 0 / 0 | 22.60 / 7.61 / 7.60 / **1.80** / 0.36 / 0.06 / 0.01% |
| `128k` analysis | 255 | 7,512 | 82.60% | 712.7 | 85.20% | 2.60% | 0 / 0 / 0 | 25.96 / 9.14 / 9.12 / **2.02** / 0.32 / 0.04 / 0.00% |

Comparison to i.i.d. expectation: at `z=80.50%` (`code`), i.i.d. 8/16/32-wide all-zero fractions are `17.64% / 3.11% / 0.10%`. Observed `21.44% / 6.34% / 1.05%` confirms mild local clustering (10x above i.i.d. at 32-wide), yet still leaves **97.98%-99.08%** of native 32-element MXFP4 blocks non-zero.

### Per-activation and per-expert distributions

| Domain | Act `zero_f32` p10 / p50 / p90 | Expert mean p10 / p50 / p90 | Same-expert Jaccard / Overlap | Diff-expert Jaccard | Cumulative union active frac (visits `k=1/2/4/8/16/32`) |
|---|---|---|---|---:|---|
| `code` | 0.712 / 0.814 / 0.888 | 0.709 / 0.809 / 0.886 | 0.342 / 0.505 | 0.105 | 0.188 / 0.286 / 0.409 / 0.533 / 0.648 / 0.756 |
| `reasoning` | 0.716 / 0.813 / 0.887 | 0.710 / 0.807 / 0.885 | 0.385 / 0.548 | 0.105 | 0.190 / 0.280 / 0.387 / 0.496 / 0.598 / 0.697 |
| `prose` | 0.736 / 0.833 / 0.910 | 0.728 / 0.826 / 0.897 | 0.331 / 0.493 | 0.090 | 0.172 / 0.265 / 0.382 / 0.503 / 0.619 / 0.721 |
| `structured` | 0.720 / 0.821 / 0.895 | 0.717 / 0.816 / 0.892 | 0.342 / 0.504 | 0.094 | 0.178 / 0.275 / 0.396 / 0.523 / 0.637 / 0.741 |
| `64k` | 0.710 / 0.811 / 0.905 | 0.728 / 0.819 / 0.902 | 0.330 / 0.485 | 0.102 | 0.176 / 0.263 / 0.379 / 0.508 / 0.638 / 0.747 |
| `128k` | 0.743 / 0.831 / 0.912 | 0.745 / 0.833 / 0.907 | 0.337 / 0.496 | 0.088 | 0.163 / 0.249 / 0.362 / 0.492 / 0.614 / 0.714 |

### Temporal reuse stability by revisit gap (same expert)

| Domain | `gap=1` (J/O) | `gap=2-4` (J/O) | `gap=5-16` (J/O) | `gap=17-64` (J/O) | `gap>64` (J/O) |
|---|---|---|---|---|---|
| `code` | 0.385 / 0.557 | 0.312 / 0.475 | 0.302 / 0.458 | 0.319 / 0.473 | 0.350 / 0.501 |
| `reasoning` | 0.403 / 0.577 | 0.325 / 0.486 | 0.363 / 0.521 | 0.431 / 0.580 | 0.406 / 0.550 |
| `64k` | 0.359 / 0.525 | 0.314 / 0.475 | 0.317 / 0.466 | 0.279 / 0.423 | 0.427 / 0.564 |
| `128k` | 0.393 / 0.559 | 0.327 / 0.494 | 0.294 / 0.449 | 0.316 / 0.465 | 0.265 / 0.403 |

### Per-layer sparsity (`code` vs `128k`)

Early layers (which dominate SSD miss volume per `N26_ATLAS.md`) are the *least* sparse; late layers are the *most* sparse:

| MoE idx | Block | `code` `zero_f32` | `128k` `zero_f32` | `128k` active/4096 | `128k` orig `b32` zero |
|---:|---:|---:|---:|---:|---:|
| 0 | 3 | 70.86% | 72.84% | 1,112.4 | 0.10% |
| 1 | 4 | 63.15% | 69.28% | 1,258.4 | 1.11% |
| 2 | 5 | 78.87% | 81.89% | 741.6 | 0.98% |
| 5 | 9 | 80.84% | 83.07% | 693.3 | 0.71% |
| 10 | 15 | 83.91% | 82.12% | 732.5 | 0.59% |
| 14 | 20 | 76.78% | 78.36% | 886.5 | 0.18% |
| 18 | 25 | 78.05% | 79.13% | 854.7 | 0.30% |
| 22 | 30 | 87.14% | 88.78% | 459.7 | 4.86% |
| 25 | 34 | 89.06% | 92.23% | 318.2 | 13.15% |
| 26 | 36 | 80.77% | 86.70% | 544.7 | 2.45% |
| 27 | 37 | 85.70% | 89.90% | 413.7 | 8.21% |

### Miss-conditioned sparsity (`K=5,369`, `G=1,685`, `H=3,684` LRU)

| Domain | GPU hit `z` / `b32` | Host hit `z` / `b32` | SSD miss `z` / `b32` |
|---|---|---|---|
| `code` | 80.81% / 1.00% | 79.15% / 0.91% | **81.41% / 1.77%** |
| `reasoning` | 80.86% / 0.91% | 78.76% / 0.79% | **81.23% / 1.37%** |
| `prose` | 82.90% / 1.84% | 81.25% / 1.64% | **82.74% / 2.01%** |
| `structured` | 81.39% / 1.21% | 79.91% / 1.04% | **82.26% / 1.93%** |
| `64k` | 80.47% / 1.65% | 80.69% / 1.92% | **82.43% / 2.47%** |
| `128k` | 82.63% / 1.84% | 82.07% / 2.10% | **83.53% / 2.80%** |

SSD misses are only ~0.6%-1.7% sparser than cache hits. Even conditioned on actual SSD misses, native 32-element zero blocks represent only **0.69%-1.40%** of expert-pair bytes.

### Hot-column concentration and context-shift discovery

Within a session (first half of visits -> second half, experts with `>=8` visits), frequency sorting dramatically boosts structured sparsity and hot-column concentration:

| Domain | OOS top 10% / 20% / 30% / 50% / 75% | OOS perm all-zero 8 / 16 / 32 / 64 / 128 / 256 | 4 KiB slabs orig -> OOS (+24p scales) |
|---|---|---|---|
| `code` | 33.2 / 53.9 / 68.0 / 84.5 / 93.8% | 40.1 / 26.3 / **14.8** / 6.7 / 2.4 / 0.7% | 349.7 -> 264.3 (288.3) / 408 |
| `reasoning` | 37.3 / 60.2 / 74.6 / 88.9 / 95.7% | 45.3 / 33.3 / **22.0** / 12.5 / 5.8 / 2.0% | 354.2 -> 240.1 (264.1) / 408 |
| `prose` | 35.3 / 55.8 / 69.5 / 85.2 / 94.0% | 44.1 / 30.4 / **18.6** / 9.8 / 4.4 / 1.6% | 334.2 -> 247.6 (271.6) / 408 |
| `structured` | 31.7 / 51.2 / 64.8 / 81.7 / 92.3% | 37.5 / 23.3 / **12.2** / 5.3 / 1.9 / 0.5% | 348.4 -> 275.7 (299.7) / 408 |
| `64k` | 33.8 / 54.5 / 68.6 / 84.7 / 93.8% | 42.7 / 29.8 / **18.8** / 10.3 / 4.5 / 1.5% | 342.5 -> 252.4 (276.4) / 408 |
| `128k` | 32.4 / 51.4 / 64.5 / 80.5 / 91.3% | 40.0 / 24.9 / **12.9** / 5.3 / 1.7 / 0.5% | 334.5 -> 266.6 (290.6) / 408 |

**Critical cross-context transfer finding** (high-visit experts with `>=16` visits in both domains):

| Fit -> Test | Shared experts | `top30` | `top50` | `top75` | `jacc30` | Pearson `r` |
|---|---:|---:|---:|---:|---:|---:|
| `code -> reasoning` | 734 | 0.691 | 0.867 | 0.964 | 0.583 | **0.803** |
| `code -> prose` | 736 | 0.665 | 0.847 | 0.956 | 0.583 | **0.807** |
| `code -> structured` | 865 | 0.690 | 0.867 | 0.965 | 0.666 | **0.881** |
| `code -> 64k` | 496 | **0.459** | **0.664** | 0.860 | 0.314 | **0.364** |
| `code -> 128k` | 170 | **0.394** | **0.597** | 0.816 | 0.246 | **0.205** |
| `reasoning -> 64k` | 380 | 0.435 | 0.642 | 0.847 | 0.289 | 0.305 |
| `64k -> 128k` | 464 | 0.554 | 0.751 | 0.906 | 0.401 | **0.542** |

Within-session first-half vs second-half Pearson `r` stays high everywhere (`code`: `0.833`, `reasoning`: `0.856`, `64k`: `0.826`, `128k`: `0.719`). Pooling all four short chat domains (`pool>=32`) barely helps `64k` (`top50=0.686`) or `128k` (`top50=0.620`). Layer-by-layer breakdown shows `code -> 64k/128k` stays moderate at `blk=3` (`r=0.64/0.57`) but collapses in deep layers `blk=18..33` (`r=0.17-0.31` / `0.10-0.21`). Any static offline `W_down` permutation fit on short chat prompts degrades substantially on populated long-context analysis.

Co-activation greedy clustering (`code`, `n=30` frequent experts) beat `freq_oo` only slightly on page count (`230.1p` vs `247.8p` at `g0`) while increasing request count (`58.5` vs `49.9` reqs/exp) and tying after `gap=4` coalescing (`310.9p/9.3r` vs `315.4p/8.7r`).

## P1 & P4 - Lossless column-oriented MXFP4 representation and exactness audit

Because MXFP4 shares each E8M0 scale across 32 `f`-channels of a fixed output row `d`, transposing and re-quantizing along `d` would violate exactness. The lossless scale-separated column-oriented layout in `scripts/nemochonk/n27_p1_layout_audit.cpp` preserves every original weight nibble and scale byte untouched:

- `scales[768][128]`: `98,304 B` (`24 x 4 KiB` pages, exact E8M0 bytes).
- `cols[4096][384]`: `1,572,864 B` (`384 x 4 KiB` pages packed densely with `0.00%` padding; or `410 x 4 KiB` slabs of 10 columns = `1,679,360 B`, `+6.37%` slab padding to avoid page-boundary splits).
- Optional `perm[4096]` (`uint16_t`): `8,192 B` (`+0.49%`) mapping permuted column index back to canonical `f`.
- **Exact execution without full-matrix reconstruction**: Active columns `j` accumulate into per-`(block, half)` `int32_t sumi` buckets (exact integer arithmetic, associative/commutative, zero overflow). Each bucket is multiplied by `e8m0_to_fp32(e) * 0.5f * q8_d` and reduced in the exact canonical `mmvq.cu` warp shuffle tree (`16, 8, 4, 2, 1`). Any non-finite activation or `e == 0xFF` scale triggers canonical fallback.

Verification results (`n27_p1_layout_audit`):
- `synthetic_all_codes_with_nan_scales`: PASS (byte-exact roundtrip, bitwise FP32 match on sparse F32, sparse Q8, `-0.0f`, `NaN`/`+/-Inf` fallback; `384` `0xFF` scales, `384` `0x00` scales, `196,608` E2M1 `-0` nibbles).
- `synthetic_finite_scales`: PASS.
- Real NNS1 scan (28 experts, 1 per MoE layer = `2,752,512` MXFP4 blocks): **`nan_scales=0`**, **`zero_scales=0`**, **`negzero_w=5,124,835`**. Tested `m0_e3`, `m13_e224`, `m27_e462`: all PASS (`memcmp == 0` under random permutation, bitwise FP32 parity).

No sidecar bank was created (per P1 constraint).

## P3 - Physical Foxin NVMe SSD feasibility (`O_DIRECT io_uring`)

Measured read-only on `~/bench/n10c/nemochonk_experts.nss` (47.9 GB) using `scripts/nemochonk/n27_ssd_bench.cpp` (full output: `~/bench/n27/p3_ssd_bench.txt`).

### Block-size sweep

| Request size | QD=1 (GB/s / us) | QD=4 (GB/s / us) | QD=16 (GB/s / us) |
|---:|---|---|---|
| 4 KiB | 0.024 / 168.4 | 0.061 / 67.1 | 0.096 / 42.7 |
| 8 KiB | 0.046 / 178.3 | 0.137 / 59.8 | 0.242 / 33.8 |
| 16 KiB | 0.081 / 201.8 | 0.235 / 69.6 | 0.443 / 36.9 |
| 32 KiB | 0.138 / 237.7 | 0.377 / 86.9 | 0.543 / 60.4 |
| 64 KiB | 0.194 / 337.8 | 0.456 / 143.8 | **0.456 / 143.8** |
| 128 KiB | 0.433 / 302.6 | 0.679 / 192.9 | 0.670 / 195.7 |
| 256 KiB | 0.610 / 429.8 | 0.992 / 264.4 | 0.946 / 277.2 |
| 512 KiB | 0.850 / 616.8 | 1.280 / 409.5 | 1.322 / 396.5 |
| 1.59 MiB (`full_down`) | 1.407 / 1,187.5 | **1.672 / 999.4** | - |
| 3.19 MiB (`full_pair`) | 1.583 / 2,112.1 | **1.743 / 1,917.4** | - |

### Realistic selective `W_down` read patterns per expert

| Pattern | Bytes/exp | Reqs/exp | QD=4 (GB/s / us/exp) | QD=16 (GB/s / us/exp) | QD=32 (GB/s / us/exp) | vs `full_down` (959 us) |
|---|---:|---:|---|---|---|---:|
| `full_pair` (1 x 3.19M) | 3,264 KiB | 1 | 1.709 / 1,956 | 1.716 / 1,947 | - | pair baseline |
| `full_down` (1 x 1.59M) | 1,632 KiB | 1 | **1.742 / 959** | 1.683 / 993 | 1.722 / 970 | 1.00x |
| `freq_oo_g0` (50 x 20K) | 1,000 KiB (-39%) | 50 | 0.289 / 3,541 | 0.477 / 2,146 | 0.631 / 1,622 | **1.69x-3.69x slower** |
| `freq_oo_g4` (9 x 144K) | 1,296 KiB (-21%) | 9 | 0.750 / 1,768 | 0.782 / 1,697 | 0.743 / 1,787 | **1.77x-1.84x slower** |
| `keep50_g0` (33 x 8K) | 264 KiB (-84%) | 33 | 0.162 / 1,671 | 0.323 / 838 | 0.349 / 775 | 1.24x faster (QD=32) |
| `keep50_g4` (8 x 56K) | 448 KiB (-73%) | 8 | 0.441 / 1,041 | 0.427 / 1,075 | 0.451 / 1,018 | 1.06x-1.12x slower |
| `keep75_g0` (13 x 4K) | 52 KiB (-97%) | 13 | 0.096 / 557 | 0.202 / 264 | 0.251 / 212 | **4.52x faster** (QD=32) |
| `keep75_g4` (5 x 28K) | 140 KiB (-91%) | 5 | 0.374 / 383 | 0.635 / 226 | 0.736 / **195** | **4.92x faster** (QD=32) |

Key physical constraint: Foxin NVMe shows a **3.8x bandwidth gap** between 64 KiB random reads (`0.456 GB/s`, flat IOPS cliff at `6,955 IOPS`) and 1.59 MiB sequential reads (`1.742 GB/s`). Consequently, selective fetching of a completely cold `W_down` matrix loses heavily on wall latency even when byte count drops 21%-39%. Selective reads only win on latency when >=50%-75% of `W_down` is already pinned in RAM.

## P2 & P5 - Asymmetric residency simulations (identical RAM/VRAM budgets)

Evaluated two-tier GPU + Split Host (Full `W_up + W_down` pool + Skeleton `W_up + scale_plane + top-p% W_down` pool) at exact budget `G=1,685` + `11,776 MiB` host minus 10 landing slots (`scripts/nemochonk/n27_asym_sim.py` on 255-step `.n27a` captures, `scripts/nemochonk/n27_p5_long_sim.py` on real archived 1,023-step N25 `.mct` traces).

Three cold-tail profiles calibrated from real `128k.n27a` masks:
- `within_128k`: optimistic upper bound for online/dynamic per-expert column tracking (first half -> second half).
- `xctx_64k_128k`: same-task out-of-session transfer (`64k -> 128k`).
- `xdom_code_128k`: worst-case domain + context shift (`code -> 128k`).

At `within_128k`:
- `p=0.500` (`skel=2.61 MB`): `cold_act=138.0` -> `ideal=51.8 KiB` vs `g0=334.5 KiB / 37.9r` (**6.5x page amplification!**) vs `g4=550.5 KiB / 7.4r` vs `contig=824.0 KiB`.
- `p=0.750` (`skel=3.03 MB`): `cold_act=54.5` -> `ideal=20.4 KiB` vs `g0=141.2 KiB / 18.7r` (**6.9x amplification!**).
- `p=0.000` (`W_up`-only, `skel=1.67 MB`): `cold_act=730.2` -> `ideal=369.8 KiB` vs `g0=1,104.6 KiB / 57.3r` vs `contig=1,736.0 KiB`.

### 1,023-step long-context results (real N25 `.mct` traces, `K_base=5,369`)

| Trace | Config | `K` | Cold/t | Skel/t | Ideal MB/t | `g0` MB/t | `g4` MB/t | `ctg` MB/t | Best SSD ms/t |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `128k_an_1024` | BASE LRU | 5,369 | 33.73 | 0.00 | 112.72 | 112.72 | 112.72 | 112.72 | **65.69** |
| `128k_an_1024` | `within` best MB (`p=.50 f=.15 2nd`) | 5,525 | 31.24 | 11.53 | 108.02 | 110.26 | 111.97 | 114.14 | 67.34 |
| `128k_an_1024` | `within` `W_up`-only (`p=0 f=1 stay`) | 9,053 | 11.20 | 195.17 | 111.36 | 258.21 | 322.33 | 384.40 | 227.50 |
| `128k_an_1024` | `xdom` best MB (`p=.50 f=.15 2nd`) | 5,525 | 31.24 | 11.53 | 108.50 | 112.14 | 113.77 | 114.14 | 67.34 |
| `64k_an_1024` | BASE LRU | 5,369 | 13.41 | 0.00 | **44.83** | **44.83** | **44.83** | **44.83** | **26.12** |
| `64k_an_1024` | `within` best MB (`p=.625 f=.15 2nd`) | 5,471 | 13.44 | 2.55 | 45.53 | 45.87 | 46.14 | 46.54 | 27.34 |
| `64k_code_1024` | BASE LRU | 5,369 | 23.58 | 0.00 | 78.83 | 78.83 | 78.83 | 78.83 | **45.94** |
| `64k_code_1024` | `within` best MB (`p=.25 f=.15 stay`) | 5,660 | 19.58 | 13.40 | 67.04 | 74.04 | 78.12 | 82.35 | 48.59 |
| `64k_code_1024` | `within` best MS (`p=.375 f=.15 2nd`) | 5,586 | 20.03 | 11.69 | - | 74.91 | 76.95 | 79.26 | 46.87 |

Why asymmetric Skeleton residency fails to close the gap (even in the optimistic `within_128k` regime):
1. **Insufficient capacity gain vs Skeleton-hit tax**: Reclaiming half of `W_down` only shrinks a full pair by 25% (`3.34 -> 2.61 MB`, keeping `W_up` and scales). On `128k_an_1024`, expanding `K` to `5,525` (`f=0.15`) cuts only `2.49` cold misses/t while creating `11.53` Skeleton hits/t. Expanding `f` further (`f=1.00`, `K=9,053` `W_up`-only) drives `skel_hits` to `195.17/t` (~70% of all routed experts!), blowing past baseline traffic even under zero-penalty `ideal_col` (`111.36 MB/t` vs `112.72 MB/t` baseline) unless *cold misses* also skip `W_down`.
2. **4 KiB page amplification**: Remaining active cold columns (~55-312 columns depending on `p`) scatter uniformly across the cold 4 KiB slabs, causing **5.3x-6.9x read amplification** (`51.8 KiB` information -> `334.5 KiB` read across `37.9` random SSD requests).
3. **SSD latency inversion**: Every tested asymmetric config increased modeled Foxin NVMe service time on all three 1,023-step traces (`+0.93 to +1.65 ms/t` best case).
4. **255-step short-context traces** (`reasoning`, `prose`, `structured`, `64k`, `128k` in `p2_stay.json` / `p2_2nd_hit.json`) show the same negative result, aggravated by compulsory first-touch misses.

Note: Even granting a magical byte-addressable SSD with 0% 4 KiB amplification where cold misses also pay only `W_up + ideal_down` (`~2.04 MB/exp`), `128k_an_1024` LRU (`33.73/t`) drops to `68.8 MB/t` (still 2.0x-2.7x above `25-35 MB/t`). On actual Foxin NVMe, replacing `959 us` sequential `full_down` with `1,893-2,394 us` selective `W_down` reads raises `33.73/t` SSD time from **`65.7 ms/t` to `96.1 ms/t` (+46% slower)**.

## P6 - Live implementation decision

**Do not implement a live sparse `W_down` SSD execution path.** P6 explicitly gates live integration on P0-P5 establishing meaningful physical savings and exactness. Although P1/P4 exactness holds cleanly, P0/P2/P3/P5 show negative wall-latency return and negligible (0.7%-6.1%) physical byte savings at identical RAM budgets. No changes were made to `bel-server`, `src/`, or `ggml/`; N25 remains the production baseline (`23.13 tok/s` cold pooled).

## P7 - Alternative exact mechanisms and physical compression floor

1. **Lossless MXFP4 entropy floor (`28` real NNS1 experts, 1 per MoE layer)**:
   - `E8M0` scale bytes: marginal Shannon entropy **`0.801 bits/sym`** (vs 8.0, ~10x compressible; ~`10 KiB` vs `96 KiB` per matrix).
   - `E2M1` weight nibbles: marginal Shannon entropy **`3.882 bits/sym`** (vs 4.0, nearly incompressible).
   - Combined marginal floor: **`3.9075 BPW`** (vs `4.2500` native MXFP4). This exceeds N26's required `3.54 BPW` (for fixed `K=5,369` best-S to hit `35 MB/t`) by **`+0.3675 BPW`**.
   - Standard `zlib-9`: interleaved raw `up=4.127 BPW`, `dn=4.116 BPW`; **SoA-separated** (`scales` + `nibbles`) = **`3.949 BPW`** (`-0.167 BPW` simply by separating scales). Compressing the entire `11,776 MiB` host arena at `3.949 BPW` would add only `~280` raw-equivalent slots (`K: 5,369 -> 5,649`), leaving `128k_an_1024` far above `35 MB/t` (`N26_ATLAS.md`).
2. **H2D / compute-side exact sparsity (not SSD)**:
   - Unlike SSD (`4 KiB` sectors), RAM->GPU PCIe transfers and GPU L2 are cache-line addressable (`64 B`). Skipping 82% of `W_down` columns on already-resident RAM experts cuts `W_down` H2D traffic without a 4 KiB penalty. However, N24/N25 established that `H2D` and `down_exps` FLOPs are largely overlapped/small (~2 ms/t for `down_exps` T=1 FLOPs) compared to the ~53 ms/t SSD bottleneck at 128K. Thus this is at most a minor follow-up optimization for already-RAM-resident regimes, not a solution to the 128K SSD wall.
3. **Practical levers remaining** (consistent with N26):
   - Larger unique host RAM tier (`K >= 8,192` for causal `128k_an_1024` near `35 MB/t`, per `N26_ATLAS.md`),
   - Higher-bandwidth NVMe storage (`>= 4-5 GB/s` sequential), or
   - Multi-token exact verification amortizing expert loads across consecutive tokens (see N25 P5 design note; out of scope for N27).

## Reproduction

All artifacts live outside git in `~/bench/n27/` (`act/*.n27a`, `p0_all.json`, `p3_ssd_bench.txt`, `p2_stay.json`, `p2_2nd_hit.json`, `p5_long_sim.json`). Scripts run under `MemoryMax=14G`:

```sh
mkdir -p ~/bench/n27
ccache g++ -O2 -std=c++17 -Wall -Wextra -Werror -fPIC -shared -Iinclude -Iggml/include scripts/nemochonk/n27-act-capture.cpp -ldl -o ~/bench/n27/n27-act-capture.so
systemd-run --user --scope -p MemoryMax=14G env OPENBLAS_NUM_THREADS=1 python3 -u scripts/nemochonk/n27_capture.py ~/bench/n27/act --hook ~/bench/n27/n27-act-capture.so --gen 256 --cases code reasoning prose structured 64k 128k
systemd-run --user --scope -p MemoryMax=14G env OPENBLAS_NUM_THREADS=1 python3 scripts/nemochonk/n27_analyze_p0.py ~/bench/n27/act --out ~/bench/n27/p0_all.json

ccache g++ -O3 -std=c++17 -Wall -Wextra -Werror scripts/nemochonk/n27_p1_layout_audit.cpp -o ~/bench/n27/n27_p1_layout_audit
systemd-run --user --scope -p MemoryMax=14G ~/bench/n27/n27_p1_layout_audit ~/bench/n10c/nemochonk_experts.nss

ccache g++ -O3 -std=c++17 -Wall -Wextra -Werror scripts/nemochonk/n27_ssd_bench.cpp -luring -o ~/bench/n27/n27_ssd_bench
systemd-run --user --scope -p MemoryMax=14G ~/bench/n27/n27_ssd_bench ~/bench/n10c/nemochonk_experts.nss | tee ~/bench/n27/p3_ssd_bench.txt

systemd-run --user --scope -p MemoryMax=14G env OPENBLAS_NUM_THREADS=1 python3 -u scripts/nemochonk/n27_asym_sim.py ~/bench/n27/act --fit code --test reasoning prose structured 64k 128k --host-mib 11776 --policy stay --out ~/bench/n27/p2_stay.json
systemd-run --user --scope -p MemoryMax=14G env OPENBLAS_NUM_THREADS=1 python3 -u scripts/nemochonk/n27_asym_sim.py ~/bench/n27/act --fit code --test reasoning prose structured 64k 128k --host-mib 11776 --policy 2nd_hit --out ~/bench/n27/p2_2nd_hit.json
systemd-run --user --scope -p MemoryMax=14G env OPENBLAS_NUM_THREADS=1 python3 -u scripts/nemochonk/n27_p5_long_sim.py ~/bench/n27/act --out ~/bench/n27/p5_long_sim.json
```

Quota log: startup `43%` five-hour / `66%` weekly (22:57 IST); mid-run `35%` five-hour / `64%` weekly (23:04 IST); wrap-up `29%` five-hour / `62%` weekly (five-hour window resets 23:22 IST).
