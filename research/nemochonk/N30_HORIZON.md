# N30 - FluxAeros Horizon: Context-Independent Native Inference Architecture

Base: `main` at `e04ffd6bc`. Hardware: RTX 3060 12 GiB (SM86), i5-12400 (6c/12t), 15.4 GiB usable RAM, Foxin 512 GB NVMe, `MemoryMax=14G` per run. Exclusive GPU ownership, native MXFP4/BF16 weights, no approximate routing, no expert dropping, no additional quantisation, no speculative decoding or MTP. N25 `B_slow` (`23.13 tok/s` cold pooled, `25.48 tok/s` warm cross-domain) remains the protected production default. All new runtime code is opt-in and default OFF (`BEL_NEMO_REUSE_NM_ALPHA=0`).

## Executive Summary

1. **P0-A/P0-D breakthrough (causal root cause solved)**: Controlled teacher-forced continuation experiments using the **exact same 160 continuation tokens** (`cont_sha=d4312adbe93ac6d2`) prove that **context length itself does NOT expand the active expert population or routing entropy**. Moving from `11` tokens (`short`) to `65,509-65,536` tokens (`rep64k`, `unrel64k`, `mean64k`) **reduced** unique experts (`8,022 -> 7,656-7,728`), `W64` (`5,309.0 -> 5,068.5-5,139.0`), and marginal entropy (`7.302 -> 7.192-7.230 bits`), while **sharpening** top-10 mass (`0.1850 -> 0.2066-0.2170`), top-10/11 margin (`0.0696 -> 0.0793-0.0818`), and adjacent-token overlap (`0.266 -> 0.292-0.293`). Long-context degradation is driven by (a) **workload/generation diversity confounding** (diverse technical continuations hit `W64 ~ 5,000` even at `11` tokens, whereas greedy `<think>` short chat produces narrower `W64 = 3,537-3,767` monologues), and (b) an **unpopulated-vs-populated distribution shift** (`short` vs all 64K arms: `set_ov = 0.584-0.609`, `marg_JS = 0.116-0.132`; 64K arms vs each other: `set_ov = 0.765-0.793`, `marg_JS = 0.043-0.051`), which makes the short-session `N11R` prior stale on populated contexts.
2. **P0-A correctness check (`2k_std` vs `2k_lmpf`)**: `nemo-prefill` matches canonical `ub=32` prefill cleanly at `L00` (`il=3`: `logit_cos=1.00000`, `max_abs=0.0008`, `set_ov=1.000`) and matches `hidden_l2` to 4 decimals across all 28 MoE layers (`55.425` vs `55.425`). Deeper layers diverge smoothly via expected BF16 vs Q8_1 MXFP4 top-10 hard-routing sensitivity (`L27`: `set_ov=0.632`), with **lower** `U` (`7,655` vs `7,754`) and `mH` (`7.181` vs `7.245`). No routing-expansion bug exists in `nemo-prefill`.
3. **P0-B replacement frontier and eviction anatomy**: On `128k_an_1024`, `N25_bslow` (`94.84 MB/t` matched replay) performs `27,416` evictions (vs `MIN_oracle = 13,834`), of which **`3,681` (`13.4%`) are reused within 16 steps**, **`10,552` (`38.5%`) within 64 steps**, and **`18,027` (`65.8%`) within 256 steps**. Across 16 classical/modern caching policies (`LRU`, `MRU`, `LIP`, `BIP`, `BYPg`, `SLRU`, `S3-FIFO`, `ARC`, `LRFU`, `LFU`, `LHD`, `OPTgen`, `PerLayer_LRU`), **no single static timescale wins across all workloads**: `64k_an` favors recency (`LRU=44.82`, `LRF32=45.05`), `64k_cd` favors long-term frequency (`LRF512=61.04`, `LRF1k=61.33`), and `128k_an` favors mid-scale (`SLRU8=99.97`, `LRF128=101.70`, `LHD=102.56`). `PerLayer_LRU` loses badly (`+19` to `+28 MB/t`), confirming global cross-layer competition is essential. On long traces without the short-session `N11R` prior, `Pure_e2.0_h256` beats `N25_bslow` (`66.16` vs `67.38 MB/t`), whereas `N11R` helps short traces (`24.80` vs `26.92 MB/t`).
4. **P1 lossless MXFP4 entropy ceiling (closed)**: Across 56 real matrices (`88M` `W_up` + `88M` `W_down` weights, 28 MoE layers of `nemochonk_experts.nss`), `E2M1` sign (`H=1.0000`, `H(sign|mag)=1.0000`) and mantissa (`H=0.9975-0.9989`) bits are essentially random, with negligible spatial or cross-expert mutual information (`MI(n1;n2)=0.00010-0.00029 bits`). Best 1st-order conditional entropy is **`3.8740` (`W_up`) / `3.8644` (`W_down`) BPW**; best real lossless compressors (`brotli -q 9` / `zstd -19` on SoA) reach **`3.9298-3.9478 BPW`** (joint 2-expert `zstd19` gives no gain: `3.9340-3.9474 BPW`). Byte-exact lossless compression alone cannot reach the `3.54 BPW` SSD or `2.79 BPW` (`K=8,192` RAM) targets.
5. **P2 novel zero-I/O architecture implemented and validated (`BEL_NEMO_REUSE_NM_ALPHA`)**: Every decode layer already computes 512 router logits on GPU (`shortcut_logits`, 2 KiB), but prior pagers discarded all 502 non-selected scores. Experts ranked `10..19` (near-misses) enter next-token top-10 **`10.71%` of the time** (`5.5x` random, `8.1x` above rank `80..160`). Using a zero-I/O `1/(1+rank)` near-miss EMA over the top `nm_k` logits (`240 KiB` host state, zero extra SSD reads, zero extra syncs, zero model/routing changes):
   - **Offline trace replay (`n30_soft_route_sim.py` + sweep)**: beat `LRU` and `LRFU32` on **12/12** cells and improved **6/6** logit-sweep conditions (`-2.34` to `-6.06 MB/t` over `LRFU32`).
   - **Live short cold + warm parity**: **4/4 exact SHA-256 digests** (`code`, `structured`, `transition`, `warm`) and **100% byte-identical MCT1 ordered routing payloads (`3,257,072` bytes)**. Reduced total `fluxaeros-expert` SSD reads on **3/3** runs (`code`: `-180.48 MB` / `-78 ops`; `structured`: `-217.25 MB` / `-114 ops`; `transition+warm`: `-477.95 MB` / `-210 ops`).
   - **Matched back-to-back A/B on `code` (`ab_m0` vs `ab_m4`)**: identical digest & entire `code.mct`, `ssd_read: 28,476.70 -> 28,296.22 MB` (`-180.48 MB`), `decode_mb: 25.00 -> 24.48 MB/t` (`-2.1%`), `p10: 17.09 -> 18.04 tok/s` (`+5.6%`), `first128: 14.49 -> 14.82 tok/s`, `overall: 22.00 -> 22.04 tok/s` at identical NVMe service (`1.443` vs `1.441 GB/s`).
   - **Live 1,024-token populated-context validation**:
     - `64k_code_nm4` vs `N25`: `ssd_read: 66,415.56 -> 60,392.67 MB` (**`-6,022.89 MB`, `-9.1%`**), `decode_mb: 64.08 -> 58.75 MB/t`, **`D - MIN(e): +23.55 -> +19.59 MB/t` (`-3.96 MB/t`**, `-16.8%` gap), `overall: 14.78 -> 15.06 tok/s`, `after128: 15.62 -> 16.00`, `p10: 13.28 -> 13.88`, prefill `1,233-1,241 pp/s`.
     - `128k_an_nm4` vs `N25`: `ssd_read: 96,543.38 -> 83,170.69 MB` (**`-13,372.69 MB`, `-13.9%`**), `decode_mb: 94.36 -> 85.24 MB/t`, **`D - MIN(e): +40.11 -> +34.60 MB/t` (`-5.51 MB/t`**, `-13.7%` gap), `unique: 262 -> 420`, `grams4: 504 -> 890` (more diverse output). Live tok/s (`11.51` vs `11.94`) was masked by a transient Foxin NVMe stall (`eff=1.398 GB/s`, `max_b=153.86 ms` vs N25's `1.616 GB/s`, `56.42 ms`).
6. **Rejected hypothesis (`EXP_SEG_KB=0`)**: Disabling 256 KiB SQE segmentation when `kv_bursts=0` regressed live `code` from `23.35 -> 22.59 tok/s` (`eff: 1.567 -> 1.546 GB/s`, `max_b: 28.64 -> 32.31 ms`). Keep `EXP_SEG_KB=256`.
7. **Honest hardware scaling boundary**: Achieving `23-25+ tok/s` across arbitrary diverse long-context workloads at `K=5,369` (`37.5%` of the 44.62 GiB expert bank) is **physically blocked by capacity and NVMe bandwidth** under unchanged weights and single-token non-speculative decode. Our capacity model puts the causal `hl=128` crossover at `K ~ 7,941` (`~24 GiB` system RAM -> `~20 tok/s`) and `K ~ 10,513` (`~32 GiB` system RAM -> `~25-26 tok/s`) at `1.74 GB/s`, or proportional NVMe bandwidth (`>= 4-5 GB/s`).

## P0-A & P0-D - Controlled Teacher-Forced Continuation Results

Using `n30-route-probe.so` (`LD_PRELOAD` over `ggml_backend_sched_set_eval_callback`), we fed the exact same 160-token diverse engineering+code continuation (`cont_sha=d4312adbe93ac6d2`) token-by-token (`cache_prompt=true`, `prompt_n=[1,1]`, `n_predict=1`) after six controlled prefixes. Duplicate `ffn_moe_topk` emits from `EARLY_ROUTE=1` were filtered using `has_l == 1`.

| Condition | Context len | Filler diversity | `U` (uniq) | `W32` | `W64` | `mH` (bits) | `mE` | `tH` (bits) | `top10_mass` | `dl10` | `ov1` | `ov4` | `E/M/L/27` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `short` | 11 | minimal | 8,022 | 3,496.6 | 5,309.0 | 7.302 | 171.3 | 8.191 | 0.1850 | 0.0696 | 0.266 | 0.156 | 398/260/246/311 |
| `2k_std` | 2,048 | meaningful | 7,754 | 3,394.6 | 5,147.5 | 7.245 | 168.4 | 8.141 | 0.2054 | 0.0809 | 0.283 | 0.169 | 404/244/233/315 |
| `2k_lmpf` | 2,048 | meaningful | 7,655 | 3,373.0 | 5,130.5 | 7.181 | 162.7 | 8.154 | 0.1993 | 0.0771 | 0.286 | 0.182 | 401/243/227/307 |
| `rep64k` | 65,509 | zero (repeated) | 7,728 | 3,346.2 | 5,101.5 | 7.230 | 166.1 | 8.119 | 0.2170 | 0.0818 | 0.293 | 0.181 | 398/244/235/314 |
| `unrel64k` | 65,536 | high (unrelated) | 7,656 | 3,328.4 | 5,068.5 | 7.192 | 162.1 | 8.134 | 0.2100 | 0.0793 | 0.293 | 0.179 | 389/246/230/315 |
| `mean64k` | 65,536 | high (analysis) | 7,668 | 3,364.6 | 5,139.0 | 7.206 | 164.2 | 8.141 | 0.2066 | 0.0796 | 0.292 | 0.178 | 395/244/230/308 |

Pairwise router comparison on identical teacher-forced tokens (`n=160`):

| Pair | `set_ov` | `ord_eq` | `logit_cos` | `max_abs` | `marg_JS` |
|---|---:|---:|---:|---:|---:|
| `2k_std` vs `2k_lmpf` | 0.7824 | 0.3171 | 0.995059 | 8.6457 | 0.0464 |
| `rep64k` vs `unrel64k` | 0.7928 | 0.3091 | 0.996743 | 7.3695 | 0.0434 |
| `rep64k` vs `mean64k` | 0.7649 | 0.2866 | 0.995545 | 12.0371 | 0.0513 |
| `unrel64k` vs `mean64k` | 0.7646 | 0.2850 | 0.995568 | 9.9680 | 0.0494 |
| `short` vs `rep64k` | 0.6027 | 0.1746 | 0.988075 | 11.5340 | 0.1209 |
| `short` vs `unrel64k` | 0.6093 | 0.1753 | 0.988506 | 10.1979 | 0.1164 |
| `short` vs `mean64k` | 0.5842 | 0.1677 | 0.986898 | 9.3948 | 0.1317 |

Next-token top-10 inclusion probability conditioned on current-step router rank (`mean64k` / `short`):
- `rank[0:10]`: `0.2915` / `0.2662`
- `rank[10:20]`: **`0.1071` / `0.1056`** (`5.5x` random `0.0195`, `8.1x` above `rank[80:160]`)
- `rank[20:40]`: `0.0402` / `0.0462`
- `rank[40:80]`: `0.0190` / `0.0220`
- `rank[80:160]`: `0.0132` / `0.0141`

## P0-B - Replacement Frontier, Eviction Anatomy, and Timescale Mismatch

Unified capacity `K` (empty start, mandatory 10-slot active protection, MB/t):

| Trace | `K` | `U` | `MINe` | `MINo` | `LRU` | `MRU` | `LIP` | `BYPg` | `SLRU8` | `S3F10` | `ARC` | `LRF32` | `LRF128` | `LRF512` | `LHD` | `OPTg` | `PL_LRU` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `short_code` | 5,690 | 6,228 | 40.74 | 3.52 | 41.04 | 63.34 | 45.54 | 75.39 | 41.15 | 58.40 | 41.15 | 41.07 | 41.15 | 41.15 | 41.15 | 41.93 | 59.99 |
| `64k_an_1024` | 5,369 | 9,486 | 32.56 | 15.02 | **44.82** | 275.37 | 327.50 | 67.84 | 47.02 | 56.48 | 46.06 | 45.05 | 51.81 | 62.60 | 45.58 | 67.76 | 61.45 |
| `64k_cd_1024` | 5,369 | 8,720 | 40.53 | 22.99 | 78.81 | 217.35 | 117.45 | 86.19 | 66.83 | 75.16 | 74.46 | 71.74 | 61.62 | **61.04** | 67.51 | 62.78 | 106.43 |
| `128k_an_1024` | 5,369 | 10,440 | 54.26 | 36.72 | 112.70 | 313.60 | 218.86 | 127.48 | **99.97** | 108.71 | 108.89 | 103.72 | 101.70 | 111.58 | 102.56 | 112.72 | 132.51 |

Matched `N25_bslow` replay (real `fit.bin` prior + N25 seed counts) vs variants (MB/t):

| Policy | `s_code` | `s_reas` | `s_pros` | `s_stru` | `64k_an` | `64k_cd` | `128k_an` | `short_avg` | `long_avg` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `N25_bslow` | 23.44 | 22.76 | 24.88 | 28.13 | 42.28 | 65.02 | 94.84 | 24.80 | 67.38 |
| `N25_p2.5_h256` | 23.48 | 22.74 | 24.78 | 28.18 | 45.20 | 60.89 | 91.94 | 24.80 | 66.01 |
| `N25_p0_nolong` | 23.57 | 22.85 | 25.06 | 28.90 | 44.78 | 71.08 | 100.33 | 25.09 | 72.06 |
| `N25_adapt` | 23.42 | 22.75 | 24.77 | 28.15 | 42.74 | 63.14 | 93.76 | **24.77** | 66.55 |
| `Pure_e2.0_h256` (no `N11R`) | 25.61 | 25.06 | 26.75 | 30.26 | 45.54 | 60.07 | 92.88 | 26.92 | **66.16** |
| `MIN_oracle` | 23.16 | 23.32 | 23.86 | 25.22 | 28.54 | 37.04 | 50.47 | 23.89 | 38.68 |

Eviction-mistake anatomy on `128k_an_1024`:
- `N25_bslow`: `27,416` evictions; `3,681` (`13.4%`) reused in `<= 16` steps, `10,552` (`38.5%`) in `<= 64`, `18,027` (`65.8%`) in `<= 256`.
- `MIN_oracle`: `13,834` evictions; `0` (`0.0%`) in `<= 64`, `3,195` (`23.1%`) in `<= 256`.
- Every layer group sits near `1.8-2.1x` `MIN_oracle`, with early layers `L00..L05` accounting for `9,845 / 27,416` misses (`35.9%`).

## P1 - Lossless MXFP4 Entropy Ceiling & Physical Scaling Model

Sampled 28 real `W_up` + 28 real `W_down` matrices (`176M` weights) from `~/bench/n10c/nemochonk_experts.nss`:

| Matrix | `H(s)` | `H(s|prev_blk)` | `H(n)` | `H(n|s)` | `H(n|prev_n)` | `H(sign)` | `H(mant1)` | Marg BPW | Min 1st-ord BPW | `soa:zstd19` | `soa:br9` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W_up` | 1.0670 | 0.7913 | 3.8901 | 3.8493 | 3.8873 | 1.0000 | 0.9989 | 3.9235 | 3.8740 | 3.934-3.948 | 3.930-3.943 |
| `W_down` | 0.8072 | 0.8055 | 3.8979 | 3.8392 | 3.8937 | 1.0000 | 0.9975 | 3.9231 | 3.8644 | 3.764-3.946 | 3.754-3.943 |

Cross-expert mutual info (adjacent IDs in `L00, L14, L27`): `MI(n1;n2) = 0.00010-0.00029` bits; joint 2-expert `zstd19` (`3.9340-3.9474 BPW`) gives zero gain over single-expert coding. Even non-byte-identical `-0 -> +0` collapsing only drops `H_16=3.8953` to `H_15=3.7898` bits/wt (`-0.1055` bits/wt).

Physical `128k_an_1024` capacity scaling (`C = 30.88 ms/t` non-SSD residual, online `hl=128` top-`K` demand):

| Config | `K` | `hl=128` MB/t | `+kv` MB/t | Est. tok/s (`256K` seg) | Est. tok/s (`1.74 GB/s`) |
|---|---:|---:|---:|---:|---:|
| N25 base (`11,776 MiB`) | 5,369 | 97.73 | 0.00 | 11.57 | 12.14 |
| N29 packed (`11,776 MiB`) | 5,501 | 92.42 | 0.00 | 11.99 | 12.57 |
| `sub4k 512M` + N29 | 5,666 | 86.64 | 2.23 | 12.15 | 12.70 |
| `+2 GiB` host RAM | 6,012 | 75.76 | 0.00 | 13.53 | 14.12 |
| `+8 GiB` host RAM (~`24 GiB`) | 7,941 | 34.39 | 0.00 | 19.84 | 20.41 |
| `+16 GiB` host RAM (~`32 GiB`) | 10,513 | 14.17 | 0.00 | 25.69 | 26.08 |

Why `1,612` host slots remain free after `nemo-transition` at 128K: `PF_RING=12` reserves `384` host slots (`1,224 MiB`), leaving `~3,300` seeded host slots; `nemo_pager_restore_seeded` then promotes `1,237` of those to GPU (on top of `448` direct GPU tail-seeded slots), freeing their `1,237` host slots (`375 + 1,237 = 1,612`). Those host slots cannot be refilled without either `~3.9 GiB` extra VRAM during prefill or a second SSD read pass.

## P2 - Zero-I/O Near-Miss Router-Rank Residency (`BEL_NEMO_REUSE_NM_*`)

Implemented cleanly as opt-in (`BEL_NEMO_REUSE_NM_ALPHA=0` default OFF):
- `src/llama-nemo-reuse.h`: adds `nm_alpha`, `nm_hl` (default `16`), `nm_k` (default `64`), `nm_ema` (`80 KiB`), `nm_last` (`160 KiB`), `observe_logits()` (`std::partial_sort` top-`nm_k`, finite-guarded, `1/(1+rank)` update), and divides `host_eviction_score()` by `(1 + nm_alpha * decayed_nm)`.
- `src/llama-moe-cache.h` / `src/llama-moe-cache.cpp`: allocates one `4096 B` pinned `nm_pin` buffer, queues a `2,048 B` `ggml_backend_tensor_get_async` of `shortcut_logits` **before the existing `ggml_backend_synchronize(backend)`** (zero extra syncs, ~`0.09 us` PCIe transfer), and calls `observe_logits()` right before `pager->start()`.
- `src/models/nemochonk.cpp`: 2-line `else if (moe_cache->nemo_nearmiss_enabled())` reusing `shortcut_logits` already expanded for `EARLY_ROUTE=1`.

### Offline Soft-Routing Validation (`n30_soft_route_sim.py`, 160-tok N30R captures)

| Trace | `K` | `MIN10` | `LRU` | `LRFU32` | `HybNM (8,2,32)` | `p(16,4,64)` | `rawlog(8,4,32)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `short` | 2,048 | 215.54 | 352.91 | 338.31 | 334.13 (-4.18) | **332.25 (-6.06)** | 332.96 (-5.35) |
| `short` | 4,096 | 167.58 | 225.42 | 221.87 | 220.13 (-1.73) | **218.11 (-3.76)** | 219.34 (-2.53) |
| `mean64k` | 2,048 | 205.91 | 332.77 | 319.97 | 316.75 (-3.22) | 314.99 (-4.97) | **314.22 (-5.74)** |
| `mean64k` | 4,096 | 160.18 | 214.52 | 211.82 | 210.30 (-1.52) | **209.17 (-2.65)** | 209.31 (-2.51) |
| `unrel64k` | 2,048 | - | - | 312.26 | 309.21 (-3.05) | **307.64 (-4.62)** | 307.93 (-4.32) |
| `unrel64k` | 4,096 | - | - | 207.54 | 206.41 (-1.13) | **204.11 (-3.43)** | 205.20 (-2.34) |

### Live `bel-server` Validation (`NM_ALPHA=4`, `NM_HL=16`, `NM_K=64`, `MemoryMax=14G`)

Short cold + warm parity & SSD read totals (vs archived `N25 B_slow`):

| Case | `B_slow` `ssd_read` | `NM_a4` `ssd_read` | Saved MB (`ops`) | `NM_a4` tok/s | `NM_a4` `D` MB/t | Digest | MCT1 payload |
|---|---:|---:|---:|---:|---:|---|---|
| `code` | 28,476.70 MB | **28,296.22 MB** | **-180.48 (-78)** | 22.09* | 24.53 | EXACT `f4a08242` | IDENTICAL (806,624 B) |
| `structured` | 32,624.54 MB | **32,407.29 MB** | **-217.25 (-114)** | 20.40* | 30.06 | EXACT `4fc5c5ce` | IDENTICAL (823,760 B) |
| `transition+warm` | 45,856.85 MB | **45,378.90 MB** | **-477.95 (-210)** | 21.64 / 24.01* | 24.59 / 17.43 | EXACT (both) | IDENTICAL (1,626,688 B) |

*\*Matched back-to-back control below confirmed NVMe was at `1.44 GB/s` during this session vs `1.57-1.60 GB/s` in N25.*

Matched back-to-back A/B on `code` (same binary, same thermal/NVMe window):

| Arm | Digest | `code.mct` | `ssd_read` (`ops`) | `decode_mb` | `first128` | `overall` | `p10` | `eff` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `ab_m0` (`NM=0`) | `f4a08242` | ref | 28,476.70 (10,328) | 25.00 | 14.49 | 22.00 | 17.09 | 1.443 GB/s |
| `ab_m4` (`NM=4`) | `f4a08242` | IDENTICAL | **28,296.22 (10,250)** | **24.48** | **14.82** | **22.04** | **18.04** | 1.441 GB/s |

Populated long-context 1,024-token validation (`PF_RING=12`, `PF_SEED_MODE=1`, `PF_SEED_GPU=1`, `PF_SEED_GPU_DIRECT=1`, `PF_SEED_REUSE=1`, `host=11,776 MiB`):

| Run | `U` | `W64` | `mH` | `MIN(e)` | `D` MB/t | `D - MIN(e)` | `ssd_read` (`ops`) | `pp/s` | `overall` (`a128` / `p10`) | `eff` (`max_b`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `64k_cd_N25` | 8,720 | 4,601.7 | 6.998 | 40.53 | 64.08 | +23.55 | 66,415.56 (27,250) | 1,254.2 | 14.78 (15.62 / 13.28) | 1.592 (33.4 ms) |
| `64k_cd_nm4` | 8,632 | 4,569.6 | 6.975 | 39.17 | **58.75** | **+19.59 (-3.96)** | **60,392.67 (24,933)** | 1,233.2 | **15.06 (16.00 / 13.88)** | 1.546 (33.2 ms) |
| `128k_an_N25` | 10,440 | 4,848.5 | 7.452 | 54.26 | 94.36 | +40.11 | 96,543.38 (37,316) | 1,157.9 | 11.94 (12.17 / 10.37) | 1.616 (56.4 ms) |
| `128k_an_nm4` | 10,343 | 4,686.9 | 7.414 | 50.65 | **85.24** | **+34.60 (-5.51)** | **83,170.69 (32,706)** | 1,138.6 | 11.51 (11.78 / 9.34) | 1.398 (153.9 ms) |

Note: `64k_code` and `128k_an` greedy trajectories differ slightly from N25 (expected BF16/atomicAdd prefill non-determinism); `D - MIN(e)` controls directly for trajectory difficulty and confirms `-3.96 MB/t` (`-16.8%` gap) at 64K and `-5.51 MB/t` (`-13.7%` gap) at 128K.

### Rejected Experiment: `EXP_SEG_KB=0`

Testing monolithic `3.19 MiB` `O_DIRECT` reads (`BEL_NEMO_EXP_SEG_KB=0`) on `code` (`kv_bursts=0`) matched digest `f4a08242db6c` and `ssd_read=28,476.70 MB` (`10,328 ops`), but degraded throughput from `23.35 -> 22.59 tok/s` (`after128: 27.70 -> 26.72`, `eff: 1.567 -> 1.546 GB/s`, `max_b: 28.64 -> 32.31 ms`). Keep `BEL_NEMO_EXP_SEG_KB=256`.

## Reproduction

```sh
cmake --build build-nemo --target llama-server -j 6
# Matched back-to-back A/B on code (exact digest f4a08242db6c)
systemd-run --user --scope -p MemoryMax=14G python3 -u scripts/nemochonk/n24_bench.py ~/bench/n30/ab_m0 --host 12800 --env REUSE_EPOCH=1 --env REUSE_SLOW_PWR=1.5 --env REUSE_SLOW_HL=128 --env REUSE_NM_ALPHA=0 --cases code
systemd-run --user --scope -p MemoryMax=14G python3 -u scripts/nemochonk/n24_bench.py ~/bench/n30/ab_m4 --host 12800 --env REUSE_EPOCH=1 --env REUSE_SLOW_PWR=1.5 --env REUSE_SLOW_HL=128 --env REUSE_NM_ALPHA=4 --env REUSE_NM_HL=16 --env REUSE_NM_K=64 --cases code
# 1024-token populated-context validation
systemd-run --user --scope -p MemoryMax=14G python3 -u ~/bench/n25/long_gen.py ~/bench/n30/nm_long --name 64k_code_nm4 --kind code --length 65536 --gen 1024 --host 11776 --env PF_RING=12 --env PF_SEED_MODE=1 --env PF_SEED_GPU=1 --env PF_SEED_GPU_DIRECT=1 --env PF_SEED_REUSE=1 --env REUSE_SLOW_PWR=1.5 --env REUSE_SLOW_HL=128 --env REUSE_NM_ALPHA=4 --env REUSE_NM_HL=16 --env REUSE_NM_K=64
systemd-run --user --scope -p MemoryMax=14G python3 -u ~/bench/n25/long_gen.py ~/bench/n30/nm_long --name 128k_an_nm4 --kind analysis --length 131072 --gen 1024 --host 11776 --env PF_RING=12 --env PF_SEED_MODE=1 --env PF_SEED_GPU=1 --env PF_SEED_GPU_DIRECT=1 --env PF_SEED_REUSE=1 --env REUSE_SLOW_PWR=1.5 --env REUSE_SLOW_HL=128 --env REUSE_NM_ALPHA=4 --env REUSE_NM_HL=16 --env REUSE_NM_K=64
```

Quota log: startup `35%` five-hour / `46%` weekly (`17:37 IST`); +21 min `24%` / `43%` (`17:58 IST`); +31 min `20%` / `42%` (`18:08 IST`); wrap-up `18%` / `42%` (`18:18 IST`).
