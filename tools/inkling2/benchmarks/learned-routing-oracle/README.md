# Phase II.2: Learned Expert Routing Oracle Feasibility Study

Branch: `feat/learned-routing-oracle` (from `betelgeuse-v6.1` `0f4a94934`)  
Hardware: RTX 3060 12 GiB (360 GB/s peak DRAM), i5-12400, 16 GB single-channel DDR4 (`~23.0 GB/s` H2D via `k_fetch`)

## 1. Objective & Scope

Evaluate whether hidden states and/or historical routing signals from earlier layers/tokens can predict upcoming nonresident outer experts (`L0..5` NVFP4 Prelude, `L18..19` NVFP4 Coda, `L20..23` MXFP8 Coda) in Inkling-2-Mini accurately and early enough to permit asynchronous PCIe prefetch or better cache eviction without modifying router decisions or model quality.

In accordance with Phase II.2 scoping, runtime trajectory collection (`INK2_ORACLE_DUMP_DIR`, zero allocation/overhead when unset) was added to `tools/inkling2/ink2_engine.cu`, while full runtime speculative prefetch integration was deferred pending offline feasibility evaluation.

## 2. Dataset Collection (`bel-server`, `-c 32768 -t 5`, greedy)

Collected via `collect_traces.py` under real `bel-server` GPU-fetch execution (`1846-1873 NVFP4` including 1536 pinned loop core -> ~328 evictable NV slots; `156-165 MXFP8` slots):
- **Train split (10 prompts, 5,110 decode tokens, 187.6 MB)**: 4 programming (`lru_ttl`, `rate_limiter`, `cpp_spsc`, `rust_btree`), 3 reasoning (`serializability`, `bayes`, `dp_cooldown`), 3 prose (`vm`, `chronometer`, `vents`). Internal validation during training used one prompt per domain (`req_id in {3, 6, 9}`) to select regularization/early stopping without touching eval.
- **Held-out eval split (7 prompts, 3,321 decode tokens, 121.9 MB)**: 2 programming (`directed_cycle`, `cuda_scan`), 2 reasoning (`race_condition`, `bargaining`), 2 prose (`acoustics`, `lighthouse`), plus 1 long-context 8,661-token `holdout-session-cache` prompt (`255` decode tokens).
- **Eval integrity**: `nonfinite_h=0`, `miss_mask_mismatch=0`. Actual live `bel-server` miss profile on `eval`: `14.75 NV/tok` (`12.40 Prelude + 2.35 Coda`), `4.94 MX/tok`, **`106.6 MB/tok`** H2D traffic. (Note: Prelude `L0..5` accounts for 84% of NVFP4 misses and 52% of all H2D bytes; MXFP8 `L20..23` accounts for 38%.)

## 3. Recurrent Lead-Time Discovery

In `forward_device()`, `E.h` resets to `E.pre_h` (`tap0`, end of `L5` Prelude) at the beginning of Pass 1 and Pass 2, and `E.pre_h` remains directly visible to Coda `L18..23` in `E.Bbuf` via depth-wise AttnRes. Consequently, **`tap0` (~10.5 ms before `L18`, spanning all three zero-PCIe resident loop passes `L6..17`, ~241 MB capacity) is more accurate than intermediate loop taps (`tap1..tap4`)**:

| Predictor (trained on `train`, evaluated on held-out `eval`) | Lead Time | Top-8 Recall | MissRec @1/2/4 | BPrec @1/2/4 | `tau=0.40` MissRec | `tau=0.40` BPrec (MB/tok) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Ridge-Bin tap0` (`L5` end -> Coda `L18..23`) | ~10.5 ms | 52.49% | 20.3 / 32.8 / 48.0% | 24.9 / 20.3 / 14.9% | 25.6% | 37.7% (35.0 MB) |
| `Ridge-Bin tap1` (`L17` Pass0 -> Coda) | ~7.0 ms | 49.47% | 16.6 / 27.2 / 41.8% | 20.6 / 16.9 / 12.9% | 18.1% | 29.5% (31.2 MB) |
| `Ridge-Bin tap2` (`L11` Pass1 -> Coda) | ~5.2 ms | 42.43% | 9.9 / 17.2 / 28.3% | 12.1 / 10.5 / 8.6% | 6.7% | 24.4% (13.3 MB) |
| `Ridge-Bin tap3` (`L17` Pass1 -> Coda) | ~3.5 ms | 51.02% | 17.9 / 28.9 / 44.5% | 22.0 / 17.8 / 13.7% | 22.3% | 29.4% (38.6 MB) |
| `Ridge-Bin tap4` (`L11` Pass2 -> Coda) | ~1.7 ms | 46.90% | 12.0 / 20.5 / 33.4% | 14.6 / 12.5 / 10.2% | 9.3% | 26.8% (16.9 MB) |
| `Ridge-Bin tap5` (`L17` Pass2 -> Coda, bound) | ~0.0 ms | 56.30% | 21.7 / 35.1 / 51.4% | 26.7 / 21.7 / 15.9% | 32.1% | 35.2% (47.0 MB) |
| `Ridge-RL  tap5` (raw logits regression, bound) | ~0.0 ms | 59.22% | 20.7 / 36.5 / 54.8% | 23.9 / 21.7 / 16.6% | - | - |

In addition, **`tap6` (`E.mn` pre-unembed -> token `t+1` Prelude `L0..5`)** exploits the ~2.53 ms `unembed` kernel window (`58.2 MB` zero-PCIe capacity) where 12.37 NVFP4 misses/token occur.

## 4. Predictor Comparison (Historical vs Linear vs Low-Rank vs MLP)

All models below predict binary top-8 expert membership on held-out `eval`:

### A. Coda (`L18..23`, 7.29 live misses/tok)
| Model | Top-8 Recall | MissRec @1/2/4 | BPrec @1/2/4 | `tau=0.30` Rec / BPrec / MB | `tau=0.40` Rec / BPrec / MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `StaticFreq` (train prior) | 19.93% | 1.5 / 2.7 / 5.1% | 1.9 / 1.7 / 1.6% | - | - |
| `PrevTok Recency` | 45.98% | 3.9 / 5.9 / 8.5% | 4.5 / 3.5 / 2.5% | - | - |
| `Online dLFU(0.96, 4)` | 46.93% | 4.3 / 8.2 / 15.8% | 5.1 / 4.9 / 4.7% | - | - |
| `Markov Bigram` | 37.56% | 4.2 / 8.1 / 15.3% | 5.3 / 5.1 / 4.9% | - | - |
| `SameTok Loop41->Coda` | 38.32% | 8.3 / 15.1 / 26.3% | 10.7 / 9.7 / 8.3% | - | - |
| `HistOnly ResMLP-128` (prev routes only) | 47.52% | 11.3 / 19.8 / 31.7% | 14.0 / 12.3 / 9.8% | 13.7% / 19.3% / 36.2 | 8.6% / 19.7% / 22.1 |
| `RRR rank=32` (`tap3`, 192 KiB) | 47.31% | 13.1 / 22.7 / 36.3% | 16.4 / 14.1 / 11.3% | 24.4% / 17.4% / 71.5 | 13.9% / 22.6% / 31.3 |
| `RRR rank=64` (`tap3`, 384 KiB) | 49.51% | 15.6 / 26.0 / 40.4% | 19.2 / 16.1 / 12.5% | 29.4% / 19.6% / 76.3 | 17.8% / 26.8% / 33.8 |
| `Lin-BCE tap0` (`10.5 ms` lead) | 50.91% | 20.4 / 32.4 / 46.6% | 24.8 / 19.9 / 14.4% | 35.2% / 27.4% / 66.1 | 28.7% / 34.5% / 42.8 |
| `ResMLP-128 tap0` | 52.70% | 21.7 / 34.1 / 48.9% | 26.5 / 21.0 / 15.1% | 35.1% / 31.2% / 57.8 | 28.0% / 39.4% / 36.6 |
| `MLP-128+Hist (no Wres) tap0` (0.94 MiB) | 54.12% | 19.0 / 31.1 / 46.1% | 23.6 / 19.2 / 14.3% | 28.7% / 34.8% / 43.0 | 22.1% / 42.8% / 27.0 |
| **`ResMLP-256+Hist tap0`** (6.38 MiB) | **55.89%** | **22.5 / 35.8 / 51.3%** | **27.4 / 22.0 / 15.9%** | **34.4% / 37.1% / 47.8** | **27.5% / 45.9% / 30.9** |

### B. Next-Token Prelude (`t+1 L0..5`, 12.37 live misses/tok, ~2.53 ms lead at `tap6`)
| Model | Top-8 Recall | MissRec @1/2/4 | BPrec @1/2/4 | `tau=0.30` Rec / BPrec / MB | `tau=0.40` Rec / BPrec / MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `StaticFreq` (train prior) | 16.95% | 1.4 / 2.9 / 6.2% | 2.9 / 3.0 / 3.2% | - | - |
| `PrevTok Recency` | 28.77% | 3.5 / 5.5 / 8.3% | 7.1 / 5.7 / 4.3% | - | - |
| `Online dLFU(0.96, 4)` | 27.85% | 3.0 / 5.8 / 11.3% | 6.1 / 6.0 / 5.9% | - | - |
| `Markov Bigram` | 29.99% | 5.1 / 10.1 / 18.1% | 10.5 / 10.4 / 9.3% | - | - |
| `Lin-BCE tap6` | 46.25% | 17.9 / 29.5 / 42.6% | 36.9 / 30.4 / 22.0% | 36.2% / 30.3% / 66.2 | 30.6% / 38.2% / 44.3 |
| `MLP-128+Hist (no Wres) tap6` (0.94 MiB) | 49.10% | 18.2 / 30.2 / 44.0% | 37.4 / 31.1 / 22.7% | 29.6% / 45.3% / 36.2 | 23.8% / 56.7% / 23.3 |
| `ResMLP-256 tap6` | 51.08% | 20.2 / 33.0 / 47.5% | 41.5 / 34.0 / 24.5% | 35.2% / 43.7% / 44.6 | 28.9% / 55.5% / 28.9 |
| **`ResMLP-256+Hist tap6`** (6.38 MiB) | **52.46%** | **20.7 / 34.0 / 49.0%** | **42.7 / 35.1 / 25.2%** | **36.2% / 46.6% / 43.0** | **30.0% / 57.4% / 29.0** |

Domain breakdown (`ResMLP-256+Hist`, `tau=0.40`):
- **Coda (`tap0`)**: Programming `47.2%` BPrec (`25.9%` rec), Reasoning `50.5%` BPrec (`31.0%` rec), Prose `39.8%` BPrec (`26.3%` rec), 8.6K Holdout Session `43.8%` BPrec (`25.6%` rec).
- **Next-Prelude (`tap6`)**: Programming `62.1%` BPrec (`33.6%` rec), Reasoning `62.1%` BPrec (`32.1%` rec), Prose `48.3%` BPrec (`23.9%` rec), 8.6K Holdout Session `52.4%` BPrec (`29.6%` rec).

## 5. Predictor Inference Latency & VRAM Consumption (CUDA FP16, batch=1)

Measured with `cudaEventElapsedTime` over 2,000 iterations (`cublasGemmEx` `CUDA_R_16F` + fused FP16 RMSNorm/SiLU/Sigmoid):

| Architecture | Inference Latency | FP16 Weights | Parameters |
| --- | ---: | ---: | ---: |
| `LowRank r=32 (2304->32->768)` | 13.05 us/tok | 0.189 MiB | 99,104 |
| `MLP-64 (2304->64->768)` | 12.34 us/tok | 0.377 MiB | 197,440 |
| `MLP-128 (2304->128->768)` | 13.57 us/tok | 0.752 MiB | 394,112 |
| `MLP-128+Hist (3072->128->768)` | 14.34 us/tok | 0.939 MiB | 492,416 |
| `MLP-256 (2304->256->768)` | 14.12 us/tok | 1.502 MiB | 787,456 |
| `MLP-256+Hist (3072->256->768)` | 14.97 us/tok | 1.877 MiB (+4.50 MiB if `Wres`) | 984,064 (+2.36M) |
| `Linear (2304->768)` | 18.57 us/tok | 3.376 MiB | 1,770,240 |

Running two lightweight heads (`tap0` Coda + `tap6` Prelude) adds **`~28.7 - 34.0 us/tok`** (`0.15%` of a `22.1 ms` decode token).

## 6. Equal-VRAM Closed-Loop Cache & Prefetch Simulation

Replayed faithfully (`sim_cache_oracle.py`) against `k_cache_plan` `dLFU(0.96, cap=4)` on all 3,321 `eval` tokens. Baseline `dLFU(328 NV + 165 MX)` matches live `bel-server` within `0.7%` (`105.9 MB/tok` simulated vs `106.6 MB/tok` live). Predictor weights are charged strictly against the `4.27 MiB` NVFP4 slot budget (`-1 NV` slot for 1.88 MiB `Small128H` pair; `-3 NV` slots for 12.75 MiB `Res256H` pair). Prefetched experts are pinned in-flight within their target phase so demand misses in earlier layers do not immediately evict prefetches for later layers. Also shown: a conservative `7%` DRAM/SM contention penalty applied over the overlapped prefetch duration.

| Policy (Equal Total VRAM) | Demand Miss (NV / MX) | Prefetched (BPrec) | Total H2D | Est. Exposed PCIe | Delta (raw / w/ 7% cont.) |
| --- | --- | --- | ---: | ---: | --- |
| `Baseline dLFU (328 NV + 165 MX)` | 14.95 / 4.74 | - | 105.9 MB/tok | 3.626 ms/tok | baseline |
| `Belady OPT (328 NV + 165 MX)` | 7.31 / 2.33 | - | 51.9 MB/tok | lower bound | - |
| `Evict Only: dLFU+4P Small128H (327 NV)` | 14.53 / 4.49 | 0.00 / 0.00 | 102.0 MB/tok | 3.491 ms/tok | -0.135 ms / -0.135 ms |
| `Prelude-Only tap6 Hist t=0.35 (326 NV)` | 11.85 / 4.74 | 6.32nv (55.7%) | 120.3 MB/tok | 3.098 ms/tok | -0.528 ms / -0.442 ms |
| `Coda-Only tap0 Hist t=.35/.35 (326 NV)` | 14.40 / 3.54 | 2.23nv+2.86mx (42.1%) | 127.1 MB/tok | 3.166 ms/tok | -0.460 ms / -0.358 ms |
| `Both Small128H + Ev2x t=(.35,.40,.40) (327 NV)` | 11.47 / 3.61 | 6.72nv+1.88mx (48.7%) | 126.6 MB/tok | 2.676 ms/tok | -0.950 ms / -0.811 ms |
| **`Both Res256H + Ev2x t=(.35,.40,.40) (325 NV)`** | **10.71 / 3.40** | **7.96nv+2.18mx (51.5%)** | **129.5 MB/tok** | **2.488 ms/tok** | **-1.138 ms / -0.975 ms** |
| `Both Res256H + Ev2x t=(.40,.45,.45) (325 NV)` | 10.99 / 3.52 | 6.77nv+1.79mx (56.2%) | 123.1 MB/tok | 2.571 ms/tok | -1.055 ms / -0.918 ms |

## 7. Findings & Recommendation

1. **Hidden states dramatically outperform routing-history predictors.** Historical/transition baselines yield only `1.5-8.3%` `@1` nonresident recall and `1.9-10.7%` byte precision. Hidden-state + routing-history MLPs achieve `20.7-22.5%` `@1` nonresident recall and `45.9-57.4%` byte precision at `tau=0.40`.
2. **Both idle PCIe windows must be used.** Targeting Coda alone (`tap0` -> `10.5 ms` loop window) recovers only `~0.36 ms/tok` (contention-adjusted) because Prelude `L0..5` generates 84% of NVFP4 misses. Pairing `tap0 -> Coda` (`10.5 ms` lead) with `tap6 -> next Prelude` (`2.53 ms` unembed lead) doubles the gain to **`~0.81 - 0.98 ms/tok`** (`~45.3 -> ~47.0 - 47.4 tok/s`), at a predictor cost of `< 34 us/tok` and `1.88 - 12.75 MiB` VRAM.
3. **Cache eviction guidance helps modestly without PCIe risk (`-0.135 ms/tok`, `-3.9 MB/tok` H2D)**, and **in-flight pinning of prefetched slots within a phase is essential** so earlier-layer demand misses do not evict prefetched later-layer experts.
4. **Go/No-Go assessment:** Net projected speedup (`~+1.7 to +2.1 tok/s`, still short of 50 tok/s median because ~45-50% false-positive rate inflates total H2D `+23 MB/tok` and misses remain ~14/tok) is **real and measurable, though modest**. Any runtime prototype should prioritize (a) `in_flight` slot pinning in `k_cache_plan`, (b) conservative calibrated thresholds (`tau >= 0.35-0.45`) capped inside the idle loop + unembed windows, and (c) factored/lightweight heads (`<= 2-3 MiB` total) so NVFP4 cache capacity is preserved.
