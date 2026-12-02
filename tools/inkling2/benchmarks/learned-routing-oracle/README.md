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

---

## 8. CPU INT8 (`AVX-VNNI`) vs GPU `Small128H` vs Asymmetric Hybrid Comparison

Before runtime conveyor integration, evaluated a CPU-resident INT8 oracle running on the idle i5-12400 (6c/12t, `7.5 MiB` L2, `18 MiB` L3, `AVX2 + AVX-VNNI`, single-channel DDR4) against `GPU Small128H` and asymmetric CPU+GPU hybrids.

### A. Incremental Training Expansion & Task-Weighted Objective
- Added 14 diverse prompts (`collect_extra_train.py` -> `+7,154` steps, **total 12,264 train steps across 24 prompts**), evaluated strictly against the held-out `eval` set (`3,321` steps, 7 unseen prompts).
- Compared `UniformBCE` vs `TaskWeighted` BCE (`2.80x` nonresident weight, `1.75x` negative cost on `8.21 MB` MXFP8, deadline layer urgency).
- Symmetrically quantized weights per-row to INT8 with 8-bit activations (`Q8`), simulating exact `vpdpbusd` arithmetic. **INT8 quantization loss vs FP32 was `<= 0.03%` Top-8 / MissRec across every size.**

| Predictor (held-out `eval`) | Combined INT8 Size | Top-8 Recall | MissRec @1/2/4 | BPrec @1/2/4 | `tau=0.35` Rec / BPrec / MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `GPU Small128H` Coda (Uniform, FP32) | 1.88 MiB VRAM (pair) | 60.69% | 22.8 / 36.4 / 52.4% | 28.1 / 22.5 / 16.2% | 32.0% / 46.2% / 36.3 |
| `GPU Small128H` Coda (TaskW, FP32) | 1.88 MiB VRAM (pair) | 59.96% | 24.3 / 38.1 / 54.3% | 29.7 / 23.4 / 16.8% | 27.8% / 58.4% / 24.4 |
| `CPU-2M` Coda `K=384` (Q8) | 1.99 MiB L3/RAM | 60.11% | 24.5 / 38.6 / 55.0% | 29.8 / 23.6 / 17.0% | 28.5% / 59.0% / 24.7 |
| `CPU-4M` Coda `K=512+r192` (Q8) | 3.98 MiB L3/RAM | 60.40% | 25.1 / 39.1 / 55.5% | 30.5 / 24.0 / 17.1% | 29.8% / 57.0% / 26.7 |
| `CPU-8M` Coda `K=768+Wr` (Q8) | 7.88 MiB L3/RAM | 60.74% | 25.8 / 40.3 / 57.0% | 31.2 / 24.6 / 17.5% | 31.3% / 58.8% / 27.0 |
| `CPU-12M` Coda `K=1536+Wr` (Q8) | 12.00 MiB L3/RAM | 60.65% | 25.8 / 40.2 / 56.8% | 31.2 / 24.6 / 17.5% | 31.2% / 58.7% / 27.2 |
| `CPU-16M` Coda `K=2048+Wr` (Q8) | 15.75 MiB L3/RAM | 61.08% | 25.9 / 40.5 / 57.1% | 31.4 / 24.8 / 17.6% | 32.5% / 57.9% / 28.6 |
| `GPU Small128H` Prelude (TaskW, FP32) | 1.88 MiB VRAM (pair) | 50.80% | 19.9 / 33.0 / 47.8% | 41.1 / 34.0 / 24.6% | 26.4% / 62.8% / 23.3 |
| `CPU-2M` Prelude `K=160` (Q8) | 1.99 MiB L3/RAM | 52.09% | 20.5 / 33.9 / 49.1% | 42.4 / 35.0 / 25.3% | 28.7% / 61.8% / 25.7 |
| `CPU-4M` Prelude `K=384` (Q8) | 3.98 MiB L3/RAM | 52.69% | 20.9 / 34.5 / 50.0% | 43.1 / 35.6 / 25.8% | 30.7% / 61.0% / 27.9 |
| `CPU-8M` Prelude `K=512+r256` (Q8) | 7.88 MiB L3/RAM | 54.02% | 21.5 / 35.6 / 51.4% | 44.4 / 36.7 / 26.5% | 33.4% / 59.3% / 31.2 |
| `CPU-12M` Prelude `K=512+Wr` (Q8) | 12.00 MiB L3/RAM | 55.00% | 22.2 / 36.8 / 52.7% | 45.8 / 37.9 / 27.2% | 34.2% / 59.9% / 31.7 |
| `CPU-16M` Prelude `K=1024+Wr` (Q8) | 15.75 MiB L3/RAM | 55.20% | 22.4 / 36.8 / 52.9% | 46.1 / 38.0 / 27.2% | 35.2% / 59.2% / 33.0 |

### B. Measured Hardware Latencies & Single-Channel DDR4 / PCIe Contention (`cpu_oracle_bench.cu`)
- **Non-blocking D2H / Result H2D**: Direct mapped GPU->pinned host write + `__threadfence_system` seq (`4.7 KiB`): **`9.48 us`** (vs `13.44 us` `cudaMemcpyAsync` D2H); pinned 256 B H2D result delivery: **`3.56 us`**.
- **CPU AVX-VNNI (`_mm256_dpbusd_epi32`) execution (`5 threads`, matching `-t 5`)**:
  - `CPU-2M` (`1.99 MiB`): Warm **`31.8 us`** (`17.0` Coda + `14.8` Pre) | Cold **`110.0 us`**
  - `CPU-4M` (`3.98 MiB`): Warm **`38.7 us`** (`21.7` + `17.0`) | Cold **`199.6 us`**
  - `CPU-8M` (`7.88 MiB`): Warm **`50.6 us`** (`27.6` + `23.0`) | Cold **`376.8 us`** (1 thread: `140.3 us` Warm / `417.6 us` Cold)
  - `CPU-12M` (`12.00 MiB`): Warm **`67.0 us`** (`41.8` + `25.2`) | Cold **`571.2 us`** (1 thread: `194.0 us` Warm / `612.7 us` Cold)
  - `CPU-16M` (`15.75 MiB`): Warm **`87.4 us`** (`54.2` + `33.2`) | Cold **`736.1 us`**
- **Concurrent PCIe `k_fetch` (`35.8 MB` H2D) vs CPU INT8 DDR4 Contention**:
  - Idle CPU: **`23.02 GB/s`** (`1.556 ms`)
  - Concurrent `5.1 MiB` Warm L3: **`22.94 GB/s`** (`-0.3%`, CPU `38.0 us`)
  - Concurrent `7.9 MiB` Warm L3: **`22.98 GB/s`** (`-0.2%`, CPU `52.2 us`)
  - Concurrent `9.8 MiB` Warm L3: **`22.29 GB/s`** (`-3.2%`, CPU `68.5 us`)
  - **Concurrent `9.8 MiB` Cold DRAM**: **`12.52 GB/s`** (`-45.6%`, CPU `702.3 us`) -- spilling out of the `18 MiB` L3 saturates single-channel DDR4 and halves PCIe transfer bandwidth!

### C. Equal-VRAM Net Critical-Path Selection (`compare_cpu_gpu_hybrid.py`)
All configs use identical total VRAM (`328 NV` when oracle is CPU-only vs `327 NV` when `Small128H` occupies VRAM), measured hardware round-trip & compute latencies subtracted from the `10.5 ms` / `2.53 ms` windows, `7%` GPU DRAM contention during overlapped `k_fetch`, and measured DDR4/PCIe slowdown during concurrent CPU compute. Thresholds `t=(0.28, 0.28, 0.33)` unless noted:

| Configuration | Dem Miss (NV / MX) | Prefetch (BPrec) | Total H2D | Net Est. Exposed | Delta vs `3.626 ms` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Baseline dLFU (328 NV + 165 MX)` | 14.95 / 4.74 | - | 105.9 MB | 3.626 ms | baseline |
| `GPU-Only Small128H TaskW (327 NV)` | 10.84 / 3.37 | 7.45nv+1.88mx (55.9%) | 125.1 MB | 2.641 ms | -0.985 ms |
| `GPU-Only Small128H Uniform t=(.30,.30,.35)` | 10.74 / 3.14 | 8.63nv+2.68mx (48.4%) | 134.5 MB | 2.588 ms | -1.038 ms |
| `Hybrid: CPU-12M Coda + GPU Small128H Pre (327 NV)` | 10.71 / 3.23 | 7.69nv+2.07mx (56.0%) | 125.9 MB | 2.573 ms | -1.053 ms |
| `CPU-2M INT8 Warm (328 NV, 0 VRAM)` | 10.57 / 3.34 | 7.80nv+1.89mx (56.1%) | 125.3 MB | 2.569 ms | -1.057 ms |
| `CPU-4M INT8 Warm (328 NV, 0 VRAM)` | 10.33 / 3.28 | 8.44nv+2.05mx (54.5%) | 127.9 MB | 2.523 ms | -1.103 ms |
| **`CPU-8M INT8 Warm (328 NV, 0 VRAM)`** | **10.06 / 3.23** | **8.89nv+2.08mx (55.2%)** | **128.5 MB** | **2.469 ms** | **-1.158 ms** |
| **`CPU-12M INT8 Warm (328 NV, 0 VRAM)`** | **9.95 / 3.23** | **9.01nv+2.07mx (55.4%)** | **128.4 MB** | **2.451 ms** | **-1.176 ms** |
| `CPU-12M Warm @ t=(.25,.25,.30)` | 9.77 / 3.15 | 9.99nv+2.31mx (52.3%) | 133.4 MB | 2.418 ms | -1.208 ms |
| `CPU-16M INT8 Warm (328 NV, 0 VRAM)` | 9.84 / 3.18 | 9.34nv+2.18mx (54.7%) | 130.0 MB | 2.428 ms | -1.198 ms |
| `CPU-8M INT8 Cold DRAM (328 NV)` | 10.21 / 3.23 | 8.60nv+2.08mx (55.3%) | 127.8 MB | 2.661 ms | -0.966 ms |
| `CPU-12M INT8 Cold DRAM (328 NV)` | 10.10 / 3.23 | 8.72nv+2.07mx (55.5%) | 127.8 MB | 2.732 ms | -0.894 ms |
| `CPU-16M INT8 Cold DRAM (328 NV)` | 9.99 / 3.18 | 9.03nv+2.18mx (54.8%) | 129.2 MB | 2.782 ms | -0.844 ms |

### D. Selection Recommendation
**Select `CPU-8M` (`7.88 MiB` combined INT8) or `CPU-12M` (`12.00 MiB` combined INT8) CPU-resident AVX-VNNI oracle** (with `CPU-8M` as the safest default for L3 headroom and `CPU-12M` as peak warm throughput):
1. **Beats both GPU-only (`Small128H`) and Hybrid**: Because `Prelude` accounts for 84% of NVFP4 misses, upgrading the Prelude head on CPU (`54.02-55.00%` Top-8 vs `50.80%`) while preserving all `328` NVFP4 VRAM slots outperforms `GPU Small128H` (`-1.16 to -1.21 ms` vs `-0.985 to -1.038 ms`) and `Hybrid` (`-1.053 ms`).
2. **Stays fast even inside the `2.53 ms` unembed window**: At 5 threads warm in L3, `CPU-8M` Prelude takes `23.0 us` (+ `13.0 us` mapped tap + H2D delivery = `36 us`), leaving `> 98%` of the unembed window for PCIe prefetch.
3. **Strict L3 budget enforcement (`<= 8-12 MiB`)**: Going to `16 MiB` risks spilling `18 MiB` L3 into single-channel DDR4, where concurrent `k_fetch` bandwidth drops `45.6%` (`23.02 -> 12.52 GB/s`), turning `CPU-16M Cold` (`-0.844 ms`) worse than `GPU Small128H`.

---

## 9. Scaling to 250K Tokens, Router Distillation, Multi-Tap & Sealed Test Evaluation

### A. Experimental Methodology & Data Hygiene
- Reconstructed exact pre-selection router probabilities (`sigmoid(rl) + gate.bias`, verified `99.9715%` / `318,725/318,816` exact top-8 match against `ids`) from existing trajectories plus `model.llm.layers.*.mlp.gate.bias` (`router_bias.bin`).
- Collected an entirely **sealed test set (`sealed_test`, 8,176 decode tokens across 16 unseen prompts x 512 tokens, 300 MB)** held completely untouched during all architecture, loss, hyperparameter, and dataset-scale selection.
- Scaled training incrementally via `collect_scale_data.py` under real `bel-server` execution (`train_50k` -> `50,514` steps / 174 prompts; `train_100k` -> `103,368` steps / 312 prompts; `train_250k` -> **`250,823` decode tokens across 697 distinct prompts**, ~9.2 GB total trajectories), streamed in 4K-record chunks in `oracle_lab.cu`.
- Architecture & objective improvements:
  - Shared RMSNorm residual trunk (`depth=2`, `T=512..576`) + per-layer affine modulation (`gamma, beta`) + per-layer non-linear/linear skip heads (`Lh=128..160`) + `gate.bias` residual + fast routing EMA (`decay=0.70`) and current-token `L0..5` routes for Coda.
  - Hybrid training loss combining soft router distillation (`sigmoid(rl)`), nonresident byte-weighted top-8 BCE (`1.75x` MX negative penalty, `1.35x` MX positive weight, deadline layer weighting), and hard-negative nonresident pairwise margin ranking (`m=0.4..0.9`), plus input feature dropout (`0.08-0.10`) and 2-epoch best-validation checkpoint restoration.
  - Exact symmetric per-row `INT8` weight + simulated `Q8` activation evaluation (`<= 0.2%` vs FP32).

### B. 12K -> 50K -> 100K -> 250K Validation Learning Curves (`eval`, N=3,321)

Identical architectures (`Coda {0,3}` 576/160 = `6.13 MiB`, `Pre {6}` = `3.72 MiB`, `Pre {6}+NextTokEmb` 576/160 = `5.71 MiB`) trained with best-val checkpointing (`[VAL-Q8]`):

| Scale (Steps / Prompts) | Model (`INT8` Matrix Size) | Top-8 Rec | MR@1/2/4 | BP@R60 (MB) | BP@R70 (MB) | BP@R80 (MB) | BP@R90 (MB) | R@20/35/50/75M |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `12K` (`12,264` / 24) | `Coda {0,3} 576` (`6.13 MiB`) | 61.74% | 28.2 / 43.7 / 60.9% | 31.6% (98M) | 21.1% (170M) | 12.9% (317M) | 6.8% (675M) | 28.9 / 40.0 / 47.0 / 54.8% |
| `50K` (`50,514` / 174) | `Coda {0,3} 576` (`6.13 MiB`) | 68.82% | 32.0 / 49.3 / 67.7% | 46.4% (66M) | 32.2% (112M) | 20.3% (201M) | 10.1% (455M) | 31.9 / 45.5 / 53.8 / 62.5% |
| `100K` (`103,368` / 312) | `Coda {0,3} 576` (`6.13 MiB`) | 71.08% | 33.1 / 51.0 / 69.9% | 51.2% (60M) | 36.5% (98M) | 23.5% (174M) | 11.7% (393M) | 32.9 / 47.1 / 55.8 / 64.6% |
| **`250K` (`250,823` / 697)** | **`Coda {0,3} 576` (`6.13 MiB`)** | **73.68%** | **34.9 / 53.7 / 73.1%** | **58.4% (53M)** | **44.0% (82M)** | **29.5% (139M)** | **15.4% (299M)** | **33.7 / 49.3 / 58.6 / 68.2%** |
| `12K` (`12,240` / 24) | `Pre {6}+Emb 576` (`5.71 MiB`) | 61.33% | 27.9 / 45.2 / 63.3% | 47.0% (71M) | 31.5% (123M) | 18.5% (239M) | 8.8% (565M) | 32.0 / 45.0 / 53.0 / 61.1% |
| `50K` (`50,340` / 174) | `Pre {6}+Emb 576` (`5.71 MiB`) | 66.98% | 30.4 / 49.8 / 69.7% | 63.8% (52M) | 47.0% (82M) | 28.9% (153M) | 13.3% (376M) | 33.7 / 49.7 / 59.0 / 68.1% |
| `100K` (`103,056` / 312) | `Pre {6}+Emb 576` (`5.71 MiB`) | 68.80% | 31.2 / 51.4 / 71.9% | 68.7% (48M) | 51.8% (75M) | 34.0% (130M) | 15.9% (314M) | 34.1 / 50.8 / 60.8 / 70.0% |
| **`250K` (`250,126` / 697)** | **`Pre {6}+Emb 576` (`5.71 MiB`)** | **71.45%** | **32.4 / 53.5 / 74.5%** | **74.1% (45M)** | **59.3% (65M)** | **40.6% (109M)** | **20.4% (245M)** | **34.5 / 52.5 / 63.1 / 73.0%** |
| `12K -> 250K` | `Pre {6} NoEmb` (`3.72 MiB`) | 53.6->63.7% | 22.3->26.9 @1 | 25.8->47.3% | 17.0->32.8% | 10.8->20.4% | 6.1->10.3% | R@50M: 43.2->52.7% |

Scaling `12K -> 250K` roughly **doubled to tripled** byte-weighted precision at `80%` and `90%` nonresident recall (`Coda BP@R80`: `12.9% -> 29.5%`, `Pre+Emb BP@R80`: `18.5% -> 40.6%`), while input dropout (`0.08-0.10`) eliminated early-epoch memorization so validation improved smoothly up to epochs 38-44.

### C. Final Locked Evaluation on Unseen `sealed_test` (`N=8,176`, 16 Prompts)

| Model (`INT8` Size) | Lead Window | Top-8 Rec | MR@1/2/4 | BP@R60 (MB) | BP@R70 (MB) | BP@R80 (MB) | BP@R90 (MB) | R@20/35/50/75M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Coda tap0 TaskW` (`2.06 MiB`) | 10.5 ms | 70.02% | 31.7 / 48.9 / 67.0% | 42.7% (69M) | 29.5% (116M) | 18.5% (210M) | 10.0% (438M) | 33.0 / 45.7 / 53.4 / 61.7% |
| `Coda tap0` (`4.09 MiB`) | 10.5 ms | 70.46% | 32.7 / 50.3 / 68.7% | 46.4% (63M) | 32.5% (105M) | 20.1% (193M) | 10.0% (435M) | 33.3 / 46.7 / 54.8 / 63.5% |
| `Coda tap0+1` (`5.22 MiB`) | 7.0 ms | 72.32% | 34.4 / 52.6 / 71.4% | 52.8% (56M) | 37.9% (90M) | 24.2% (161M) | 12.2% (358M) | 34.7 / 49.0 / 57.6 / 66.5% |
| `Coda tap0+3_512` (`5.22 MiB`) | 3.5 ms | 73.54% | 35.5 / 54.1 / 73.0% | 56.8% (52M) | 41.9% (81M) | 27.4% (142M) | 13.6% (320M) | 35.2 / 50.4 / 59.2 / 68.3% |
| **`Coda tap0+3_576` (`6.13 MiB`)** | **3.5 ms** | **73.83%** | **35.6 / 54.3 / 73.1%** | **57.9% (51M)** | **42.6% (80M)** | **27.6% (141M)** | **13.9% (313M)** | **35.4 / 50.5 / 59.7 / 68.6%** |
| `Coda Wide` (`11.12 MiB` offline) | 3.5 ms | 74.39% | 35.9 / 54.8 / 73.7% | 59.5% (49M) | 44.0% (77M) | 28.8% (135M) | 13.7% (318M) | 35.6 / 51.1 / 60.4 / 69.3% |
| `Coda {0,1,3,5}` (`7.47 MiB` ceil) | 0.0 ms | 74.99% | 37.0 / 56.4 / 75.3% | 63.2% (46M) | 48.1% (71M) | 32.6% (119M) | 16.9% (258M) | 36.2 / 52.5 / 61.9 / 71.3% |
| `Pre tap6 TaskW` (`2.06 MiB`) | 2.53 ms | 63.29% | 26.2 / 43.1 / 61.4% | 40.6% (76M) | 27.9% (129M) | 17.9% (231M) | 10.1% (460M) | 32.2 / 44.3 / 51.6 / 59.7% |
| `Pre tap6` (`3.72 MiB`) | 2.53 ms | 64.42% | 27.2 / 45.0 / 63.9% | 45.8% (68M) | 31.7% (114M) | 19.2% (214M) | 9.6% (484M) | 32.9 / 46.0 / 53.9 / 62.1% |
| `Pre tap6+Emb_512` (`4.84 MiB`) | ~1.5 ms | 71.87% | 33.1 / 54.1 / 74.9% | 73.9% (42M) | 58.2% (62M) | 39.5% (104M) | 19.6% (236M) | 36.8 / 54.8 / 64.8 / 74.0% |
| **`Pre tap6+Emb_576` (`5.71 MiB`)** | **~1.5 ms** | **72.10%** | **33.1 / 54.3 / 75.4%** | **74.7% (41M)** | **58.8% (61M)** | **40.3% (102M)** | **20.1% (230M)** | **36.8 / 55.0 / 65.1 / 74.3%** |
| `Pre Wide` (`10.47 MiB` offline) | ~1.5 ms | 73.22% | 33.5 / 55.0 / 76.1% | 76.4% (40M) | 61.1% (59M) | 42.5% (97M) | 21.0% (221M) | 37.0 / 55.5 / 65.9 / 75.3% |

- **Zero overfitting gap**: `val` and `sealed_test` match within ~0.5-1.5% across every metric.
- **Physical predictability & input-information findings**:
  1. `Coda tap0+3_576` (`6.13 MiB`) reaches within `1.2%` of the `11.12 MiB` offline `Wide` model, showing primary compact models within `8-12 MiB` (`6.13 + 5.71 = 11.84 MiB` total `I8`, or `5.22 + 3.72 = 8.94 MiB`) are NOT trunk-capacity limited.
  2. Even with `250K` steps and `tap5` (`0 ms` input ceiling), Coda hits `32.6% BP@R80` (`L23` alone reaches `49.1% P@R80` on `val` and `47.7%` on `sealed_test`, while `L18..21` sit at `18.6-23.8%` due to narrow router margins and intra-Coda attention/residuals).
  3. For Prelude, knowing the sampled next-token embedding (`NextTokEmb`, `L0` input in `forward_device()`) doubles `BP@R80` (`19.2% -> 40.3%`), with `L00..05` reaching `65.2-78.9% P@R60` and `33.4-46.3% P@R80` on `sealed_test`. However, because `next_tok` emits only at the end of `unembed` (`t=2.53 ms`), Stage-1 `tap6` (`3.72 MiB`) owns the full `2.53 ms` unembed window while `tap6+Emb` targets progressive Stage-2 refinement across `L1..L5`.

### D. Closed-Loop Equal-VRAM Cache Replay (`eval_lab_cache.py`)

Both splits evaluated with identical total VRAM (`328 NV + 165 MX`), measured AVX-VNNI latency + DDR4 contention (`cpu_hw_timings.json`), and `7%` DRAM contention:

| Split & Baseline | Configuration (`INT8` Pair Size) | Thresholds | Dem Miss (NV / MX) | Prefetched (BPrec) | Total H2D | Net Exp (Delta) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **`eval`** (`Exp=3.626 ms`, `Opt=51.9 MB`) | `tap0+1 (7.0ms) + tap6 (2.53ms)` (`8.94 MiB`) | `0.35` | 9.33 / 2.32 | 7.05nv+3.25mx (71.4%) | 119.1 MB | **2.065 ms (-1.561 ms)** |
| **`eval`** (`105.9 MB` base) | **`tap0+1 (7.0ms) + tap6 (2.53ms)` (`8.94 MiB`)** | **`0.22`** | **8.41 / 2.02** | **10.22nv+4.39mx (59.4%)** | **136.1 MB** | **1.907 ms (-1.719 ms)** |
| `eval` | `tap0+3_576 (3.5ms) + tap6 (2.53ms)` (`9.85 MiB`) | `0.22` | 8.39 / 2.51 | 10.03nv+3.25mx (62.2%) | 129.9 MB | 2.038 ms (-1.588 ms) |
| `eval` | `tap0+3_576 + tap6Emb_576[1.5ms]` (`11.84 MiB`) | `0.35` | 9.34 / 2.66 | 6.44nv+2.64mx (76.5%) | 114.2 MB | 2.164 ms (-1.462 ms) |
| **`sealed_test`** (`Exp=3.390 ms`, `Opt=49.1 MB`) | `tap0+1 (7.0ms) + tap6 (2.53ms)` (`8.94 MiB`) | `0.35` | 8.90 / 2.12 | 6.72nv+3.06mx (71.2%) | 112.5 MB | **1.926 ms (-1.464 ms)** |
| **`sealed_test`** (`99.9 MB` base) | **`tap0+1 (7.0ms) + tap6 (2.53ms)` (`8.94 MiB`)** | **`0.22`** | **8.05 / 1.85** | **9.71nv+4.17mx (58.8%)** | **129.0 MB** | **1.790 ms (-1.600 ms)** |
| `sealed_test` | `tap0+3_576 (3.5ms) + tap6 (2.53ms)` (`9.85 MiB`) | `0.22` | 8.01 / 2.30 | 9.61nv+3.17mx (60.9%) | 123.8 MB | 1.908 ms (-1.482 ms) |
| `sealed_test` | `tap0+3_576 + tap6Emb_576[1.5ms]` (`11.84 MiB`) | `0.45` | 9.30 / 2.60 | 5.28nv+2.10mx (81.9%) | 103.9 MB | 2.102 ms (-1.289 ms) |

**Key Deployment Takeaway**: Despite `tap0+3` having higher per-expert offline accuracy than `tap0+1`, **`tap0+1 (7.0 ms, ~161 MB window) + tap6 (2.53 ms, ~58 MB window)` (`8.94 MiB` total INT8)** eliminates **`47.2% - 47.4%`** of exposed PCIe stalls (`-1.719 ms/tok` on `eval`, `-1.600 ms/tok` on `sealed_test`, cutting `demMX` below Belady OPT via speculative coverage + eviction protection) because `7.0 ms` leaves ample PCIe bandwidth for `8.21 MB` MXFP8 prefetches that otherwise saturate in a `3.5 ms` window. Exported INT8 weights (`best_*_i8.bin`) and datasets live in `$BETELGEUSE_ORACLE_DIR` (default `~/fluxaeros-data/phase2_oracle_data`); reproducible training/collection/simulation harnesses are in `tools/inkling2/benchmarks/learned-routing-oracle/{collect_scale_data.py,oracle_lab.cu,eval_lab_cache.py}`.

---

## 5. Runtime CPU AVX-VNNI Predictive Conveyor Integration (`bel-server`)

The selected `8.94 MiB` INT8 predictor pair (`best_coda_tap01_i8.bin` + `best_pre_tap6_i8.bin`) is integrated into the unified Bel engine (`tools/inkling2/{ink2_oracle.hpp,ink2_oracle.cpp,ink2_engine.cu}`) behind opt-in `INK2_ORACLE=1`. Weights load dynamically from disk at runtime (`INK2_ORACLE_CODA`, `INK2_ORACLE_PRE`) with zero rebuild required (`tap0`, `tap0+1`, and `tap0+3` auto-detected), reusing the existing `E.slot_of`, `E.owner_nv/mx`, `E.stamp_nv/mx`, `E.tabA/tabB`, and `E.cnt` dLFU cache without changing any router decisions or cache capacity.

### Runtime Design & Bottlenecks Resolved

1. **Mapped Host I/O & Lock-Free Triggering (`cudaHostAllocMapped`)**: `k_oracle_tap_coda0/1` (visits `5` and `17`) and `k_oracle_tap_pre` (post-`L23` `attnres` before `unembed`) write FP16 RMS-normalized activations, causal router histories, and packed `6 * 128` nonresident slot bitmasks (`coda_res_bits` / `pre_res_bits`) directly into pinned mapped host memory with `__threadfence_system()`.
2. **Physical-Core Pinning (`ink2_oracle.cpp`)**: `ink2_cpu` restricts the calling engine thread to physical core `0` (`{0, 1}`). Pinning the 5 persistent oracle workers (`1` coordinator + `4` helpers) via `pthread_setaffinity_np` onto idle physical P-cores (`2, 4, 6, 8, 10`) plus vectorized `avx2,f16c,fma` activation prep cut live per-step CPU latency from `~34 ms` (CFS contention on core `0`) down to `51-59 us` (Coda) and `40-46 us` (Prelude).
3. **Nonresident Bitmask Filtering**: Sending live `slot_of` bitmasks to the CPU ensures `per_l[li] <= 8`, `ORACLE_PF_MAX = 32`, and byte caps (`44.8 MB` Pre / `128 MB` Coda) only budget truly nonresident weights, while `layer_bonus` still updates all experts for dLFU eviction protection.
4. **Low-Priority 4-CTA `E.pf_stream`**: Launching `k_fetch_oracle` on the high-priority demand `E.fetch_stream` with `dim3(8, 48)` CTAs preempted Loop and `unembed` kernels by `+1.10 ms/tok` in CUPTI traces. Moving `k_fetch_oracle<<<4, 256>>>` onto a dedicated low-priority `E.pf_stream` eliminated compute starvation (`k_rms2`: `248 -> 124 us`, `k_attnres`: `225 -> 83 us`, `unembed`: `2,951 -> 2,690 us`).

### Live `bel-server` End-to-End Benchmarks

**A. 5 Real Workloads (`-c 16896 -t 5`, 512 tokens/prompt, greedy, `5/5` identical completions)**

| Config (`INK2_ORACLE`) | `lru_ttl` | `rate_limiter` | `serializability` | `directed_cycle` | `race_condition` | Median | Peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`0`) | 44.48 | 44.01 | 45.15 | 45.73 | 47.01 | **45.15 tok/s** | 47.01 |
| Coda-only (`tau=0.35`) | 47.11 | 46.85 | 47.91 | 47.64 | 48.74 | **47.64 tok/s** (+2.49) | 48.74 |
| Pre-only (`tau=0.35`) | 46.74 | 46.32 | 47.08 | 47.21 | 48.39 | **47.08 tok/s** (+1.93) | 48.39 |
| Combined (`tau=0.35`) | 49.64 | 49.43 | 50.13 | 49.40 | 50.42 | **49.64 tok/s** (+4.49) | 50.42 |
| **Combined (`tau=0.22`)** | **50.31** | **50.13** | **50.71** | **49.79** | **50.74** | **50.31 tok/s (+5.16, -2.27 ms/tok)** | **50.74** |

Across the 5 workloads at `tau=0.22`, Coda hit `506-511/511` (`99.0-100%`) deadlines and Prelude hit `499-510/511` (`97.7-99.8%`) deadlines, transferring `38.3-54.7 GB` total prefetch (`23.3-39.4 GB` useful, `71.9-72.3%` byte precision on `lru_ttl`/`rate_limiter`/`serializability`) and reducing demand fetches down to `23.2-28.3 GB` (`dem_ref` baseline at `tau=2.0`: `32.1 GB` vs `12.4 GB` on 256-tok `lru_ttl`, `-61.5%` demand bytes). Hot-swapping `best_coda_tap03_i8.bin` via `INK2_ORACLE_CODA` without rebuilding ran cleanly at `49.37 tok/s` (`253/255` Coda, `246/255` Pre deadlines on 256-tok `rate_limiter`).

**B. Unseen Held-Out (`fresh6`, 6x256 tok) & `sealed_test` (`sealed16`, 16x256 tok) on `bel-server`**

| Split & Config | Median (Mean) | Min / Max | Deadlines (Coda / Pre) | PF Useful / Total (BPrec) | Demand H2D | CPU Avg (C / P) | Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fresh6` Baseline (`0`) | 46.66 (46.78) | 45.39 / 48.52 | - | - | - | - | ref |
| `fresh6` Combined (`0.35`) | 50.03 (49.83) | 48.32 / 51.00 | 99.3% / 95.9% | 55.68 / 77.47 GB (71.9%) | 92.10 GB | 59.5 / 46.0 us | 6/6 exact |
| **`fresh6` Combined (`0.22`)** | **50.33 (50.18)** | **48.66 / 51.49** | **99.6% / 97.0%** | **65.26 / 109.79 GB (59.4%)** | **82.67 GB** | **57.4 / 43.6 us** | **6/6 exact** |
| `sealed16` Baseline (`0`) | 46.66 (46.61) | 44.20 / 49.10 | - | - | - | - | ref |
| `sealed16` Combined (`0.35`) | 50.00 (49.92) | 48.08 / 51.37 | 99.7% / 98.5% | 161.88 / 225.29 GB (71.9%) | 238.43 GB | 52.1 / 41.7 us | 16/16 exact |
| **`sealed16` Combined (`0.22`)** | **50.37 (50.14)** | **47.68 / 51.54** | **98.8% / 97.1%** | **183.85 / 307.06 GB (59.9%)** | **216.62 GB** | **57.7 / 45.9 us** | **16/16 exact** |

### CUPTI Critical Path, CPU Cache Residency, and Parity

- **CUPTI exposed PCIe & overhead (`task-rate_limiter`, last 30 decode steps)**: Exposed `k_fetch_demand` GPU time dropped `-64.9%` (`6,834.52 -> 2,397.25 us/tok`); GPU oracle kernel overhead totaled `71.46 us/tok` (`k_oracle_plan` `54.46 us` + `k_oracle_rec_outer` `10.37 us` + `k_oracle_tap` `6.63 us`), and traced step span fell from `24,178.84` to `20,731.93 us/tok`.
- **CPU L3 & DDR4 contention**: Live per-call oracle times (`51-59 us` Coda, `40-46 us` Pre) match standalone warm-L3 latency (`56.5 / 26.3 us` at `5t`) rather than cold-DRAM latency (`240-377 us`), showing the `8.94 MiB` weights stay resident in the i5-12400's 18 MiB L3 cache without saturating DDR4 (`22.98 GB/s` warm-L3 concurrent `k_fetch` vs `23.02 GB/s` idle in `cpu_hw_bench`).
- **Numerical parity**: `max_abs_diff = 0.00000000` (`exact_eq = True`) across all `200,058` vocabulary logits (`INK2_DEBUG_LOGIT_POS=60`) and `27/27` (`100%`) identical greedy completions across the 5 workloads, `fresh6`, and `sealed16`.
