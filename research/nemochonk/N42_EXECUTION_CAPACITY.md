# N42: NemoChonk Execution Overhaul, Sparse DP4A, and Capacity Study

Continuation of [N41-A](N41A_CONVERGENCE.md), [N41-B](N41B_EXECUTION_OVERHAUL.md), and [N41-B Verification](N41B_VERIFICATION.md) from `main` at `9110509ec`. Fixed hardware: RTX 3060 12 GiB SM86 (`363.2 GB/s` peak GDDR6), Intel i5-12400 (6c/12t, AVX2+FMA+F16C+AVX-VNNI), 16 GB single-channel DDR4, Foxin 512 GB NVMe (PCIe Gen3 x4, Btrfs `compress=zstd:1`, `kyber`). No speculative decoding, target requantization, expert dropping, approximate routing, or attention bypass. All engine runs ran under `MemoryMax=14G`, `MemorySwapMax=0`, both GPU locks (`~/bench/n41-gpu.lock`, `/tmp/betelgeuse-gpu.lock`), and the persistent quota watchdog.

## Executive summary

- **P0 quota watchdog (active throughout)**: `/home/zyxciss/bench/n42/quota_watchdog.py` (PID `113212`, 120 s polling, `agy usage` strict fail-closed parser, log `/home/zyxciss/bench/n42/watchdog/watchdog.log`, stop sentinel `/home/zyxciss/bench/n42/watchdog/STOP_SENTINEL`, final-phase sentinel `FINAL_PHASE_SENTINEL` at weekly `<=5%`, suspend sentinel `SUSPEND_SENTINEL` after 3 failed checks, five-hour `<=10%` wrap-up floor, safe SIGTERM/SIGKILL only to registered benchmark jobs on weekly `<3%`). Verified with 7/7 simulated self-tests before research. Start: `weekly=19%`, `five_hour=100%`; end check before wrap-up: `weekly=13%`, `five_hour=78%`.
- **P1 baseline integrated on `main` (opt-in)**: applied `n41b_idx_gpu_exact.patch` (`BEL_NEMO_IDX_GPU_EXACT=1`) and `n41b_bf16_fast_shfl.patch` (`BEL_NEMO_BF16_FAST_SHFL=1`) without disturbing concurrent N39/N09 edits. Reproduced live on 4K zero-miss resident control (`ids=[38545, 1093, 12738, 41631, 21983, 1032]`, `q=40, fb=0, app=40`): `canon` `NF20=31.540 ms` (`31.706 tok/s`, `idx op_ms=12.4`), combined `both` `NF20=29.899 ms` (`33.446 tok/s`, `med=29.614 ms`, `idx op_ms=2.4`, **`-1.641 ms/tok`**).
- **P3 native 128B-sector sparse DP4A `W_down` (`BEL_NEMO_NB35_SPARSE_DOWN=1`, opt-in, RETAINED for resident/low-miss)**: exact lossless column-major layout (`codes[4096][96]` = `1,572,864 B` + `scales[128][768]` = `98,304 B` = `1,671,168 B`, fitting inside the existing GPU slot with zero extra VRAM) using warp-cooperative ballot compaction, 128B coalesced sector loads, register 4x4 byte transpose, and native `__dp4a` inside each shared-scale 32-neuron block. Microbenchmark (60 cold real NB35 experts, `84.5%` Q8 sparsity): **`63.34 -> 29.45 us / 10-exp` (`1.77 -> 0.82 ms / 28L`, `2.15x` faster, `max|diff|=2.384e-07`)**. Live 4K zero-miss resident (`dig=86446575672cf593`, 6/6 exact tokens): **`both_sp` `NF20=29.017 ms` (`34.462 tok/s`), `grp_sp` `NF20=29.012 ms` (`34.468 tok/s`, `med=28.936 ms`, `-0.887 ms/tok` vs `both`, `-1.282 ms/tok` vs `grp_dense`, `-2.528 ms/tok` vs live `canon`)**. Teacher-forced 4K quality: `KL mean=1.077e-05` (`max=2.910e-04`, `64/64` top-1, `top5_ov=0.9688`). Regresses in high-miss streaming (`structured` `14.866 tok/s`) because ~64K synchronous `pack_col`/`unpack_col` conversions serialize on the single DMA stream (+2,079 MB tie-break drift); keep opt-in.
- **P5 `W_up`-ready streaming execution (`BEL_NEMO_NB35_UP_EARLY=1`, opt-in, RETAINED, BIT-EXACT)**: records a CUDA event when `W_up` H2D begins after `UP_PART_TAG` arrives and launches `n35_group_up` + fused tanh/ReLU^2 + `quantize_row_q8_1_cuda` immediately while `W_down` finishes from NVMe. On matched `structured` (`dig=a25e4d82a1d46fc9`, identical `45,555.02 MB`, `14,114/14,114` SSD experts overlapped): **`16.266 -> 16.865 tok/s` (`+3.68%`, `after128: 15.968 -> 16.631`, `active_ms: 31,039.5 -> 29,946.9`, `-1,092.6 ms`, `max_b: 41.21 -> 35.18 ms`)**. Teacher-forced 4K audit: **bit-exact** (`0/16,777,216` logit diffs, `KL=0.000e+00`, `64/64` top-1/top-5, `0/18,200` MCT diffs, `0/1,032,192` att diffs). Persistent 7-turn agent: **7/7 exact digests and byte-exact `MCT1`**.
- **P2 activation co-occurrence clustering (MEASURED & REJECTED for SSD block skipping)**: across 418,600 real expert observations (`~/bench/n27/act/*.n27a`, 84.36% Q8 sparsity, pairwise Jaccard `0.2278`), true co-occurrence exists (`p99.9 |P(ij)-P(i)P(j)|=0.0732`, `p99 lift=1.57x`) and cosine clustering (`cos_cl`) beats marginal frequency sorting (`B=8` cross-domain `0.727 orig -> 0.582 freq -> 0.552 cos_cl`, `44.8%` skipped; `B=16` `0.913 -> 0.706`, `29.4%` skipped). However, Foxin NVMe random-read sweep measured peak **`61,566 IOPS` (`0.252 GB/s`) at 4K QD=128** (`0.032 GB/s` at QD=1). Reading `283` scattered 4K pages takes **`4,597 us` (4.5x slower)** than reading the full contiguous `1.625 MB` `W_down` (`1,016 us`). Even oracle `K=8` spherical k-means activation-mode clustering touched **`66.4%` of 4,096 neurons** on held-out tokens, and session-level union touched **`98.4%`** of neurons.
- **P4 heterogeneous CPU/GPU offload (`BEL_NEMO_CPU_OFFLOAD=1`, opt-in experimental)**: dispatches `n_host` RAM-resident NB35 experts asynchronously onto 2 spin-then-sleep `avx-vnni` workers during `n_disk > 0` NVMe waits (zero `col_down_delta` packing). On `structured`, offloaded `19,166` experts with only `564.38 ms` total wait (`16.266 -> 16.632 tok/s`, `after128=17.332`, `p10=14.706`). At `3` threads, `cpu_wait_ms` halved (`552 -> 288 ms`) but NVMe `eff` dropped (`1.469 -> 1.423 GB/s`). **Not promoted** because teacher-forced 4K audit showed `KL=5.064e-11` on first host-hit token 13 (`max|d|=0.225` from `float` vs CUDA `half2` `Q8_1` scale and `tanhf` fast-math differences) cascading through `606/1,820` MCT set swaps to `KL mean=2.136e-02` (`top1=63/64`, `top5_ov=0.8219`).
- **30-40 tok/s ordinary diverse decode target**: **NOT achieved** on fixed hardware. The ordinary native decode ceiling remains dominated by `~54-57 MB/tok` random SSD reads at `1.45-1.57 GB/s` (`~34-38 ms/tok` raw NVMe service) plus `29.0 ms/tok` resident compute. Eviction replay on `structured.mct` confirmed `K=5500`: `LRU=12,624`, `ARC=12,347` (-2.2%), `LFU.999=12,477`, `2Q=14,900`, `Belady MIN=9,221`; `host=12800` exceeded `MemoryMax=14G` safely and was killed by systemd (`exit 143`), confirming `host=11776` (`peak_rss=12,476-12,651 MiB`, `swap=0`) is the safe budget.

## P2: Activation co-occurrence, clustering, and Foxin NVMe physics

From `/home/zyxciss/bench/n42/p2_cooccur_study.py` on `code`, `reasoning`, `prose`, `structured`, `64k`, `128k` (418,600 expert observations, 10,545 unique experts, top 24 cross-domain experts with >=30 train / >=20 test obs):

- Held-out Q8 sparsity: `0.8436` (`640.7` active / `4,096`). Pairwise Jaccard: `0.2278`.
- Train-dead fraction (`f==0`): mean `0.0381` (max `0.1201`), but held-out firing rate on train-dead neurons was `0.02295` (max `0.07478`), so no neuron can be pruned losslessly.
- Hot-neuron active mass (cross-domain): top-512 (`12.5%`) = `26.3%`, top-1024 (`25%`) = `49.8%`, top-1536 (`37.5%`) = `65.7%`, top-2048 (`50%`) = `77.2%`; `P(cold tail 100% zero) = 0.00%` for all `H <= 2048`.
- Excess co-occurrence: `p99.9 |P(ij)-P(i)P(j)| = 0.0732`, `max = 0.1528`, `p99 lift (co > 0.25) = 1.57x`.
- Activation-mode clustering (spherical k-means, 8 experts, held-out): `K=2` union `87.4%`, `K=4` union `72.9%`, `K=8` union `66.4%` of 4,096 neurons.
- Session-level union (~819 obs/expert): `>=1` hit `98.4%`, `>=2` hits `97.1%`, `>=5` hits `93.5%`, `>=10` hits `88.3%`.

### Cross-domain block-active fraction (train `code+reasoning+prose` -> test `structured+64k+128k`, 1 col = 408 B)

| Block B | Chunk KB | Orig | Freq sort | Greedy co-occ | Cosine cluster | Best skip | Active MB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3.2 | 0.727 | 0.582 | 0.680 | **0.552** | 44.8% | 0.922 |
| 16 | 6.4 | 0.913 | 0.727 | 0.823 | **0.706** | 29.4% | 1.179 |
| 32 | 12.8 | 0.988 | 0.828 | 0.903 | **0.824** | 17.6% | 1.377 |
| 64 | 25.5 | 0.999 | **0.892** | 0.946 | 0.903 | 10.8% | 1.491 |
| 128 | 51.0 | 1.000 | **0.936** | 0.970 | 0.948 | 6.4% | 1.564 |
| 256 | 102.0 | 1.000 | **0.969** | 0.989 | 0.976 | 3.1% | 1.620 |
| 512 | 204.0 | 1.000 | **0.989** | 0.997 | 0.993 | 1.1% | 1.653 |

In-domain (first half -> second half, 16 pairs): `B=4` `0.434 -> 0.308 cos_cl` (`69.2%` skipped), `B=8` `0.667 -> 0.430` (`57.0%`), `B=16` `0.870 -> 0.571` (`42.9%`), `B=32` `0.974 -> 0.708` (`29.2%`), `B=64` `0.996 -> 0.819` (`18.1%`).

### Measured Foxin NVMe `O_DIRECT io_uring` small random-read IOPS (`nvme_iops_bench`)

| Block B | QD | GB/s | IOPS | p50 lat | p99 lat |
|---:|---:|---:|---:|---:|---:|
| 4096 | 1 | 0.032 | 7,814 | 119.5 us | 182.3 us |
| 4096 | 4 | 0.082 | 20,077 | 175.3 us | 513.4 us |
| 4096 | 8 | 0.112 | 27,450 | 264.6 us | 712.5 us |
| 4096 | 16 | 0.161 | 39,335 | 370.7 us | 976.3 us |
| 4096 | 32 | 0.207 | 50,639 | 574.1 us | 1452.7 us |
| 4096 | 64 | 0.241 | 58,936 | 1006.9 us | 2420.9 us |
| 4096 | 128 | 0.252 | 61,566 | 1902.9 us | 4517.9 us |
| 8192 | 1 | 0.052 | 6,379 | 148.3 us | 260.1 us |
| 8192 | 8 | 0.243 | 29,607 | 254.0 us | 553.3 us |

Note: Btrfs `O_DIRECT` + `io_uring` returned intermittent `-EIO` (`res=-5`) at small random sizes `4K/8K` with `QD>=4` (skipped in timing). Even ignoring those errors, random 4K/8K reads are 4x-15x slower than a single contiguous `1.625 MB` `W_down` read (`~1,016 us`).

## P3: Native 128B-sector sparse DP4A `W_down` (`n42_sparse_down_bench.cu`)

60 cold real NB35 experts (100 MB >> 2.25 MB L2), `84.5%` Q8 sparsity (`636.9/4,096` active). Column-major layout stores `codes[4096][96]` `uint32_t` (3 x 128B sectors per neuron, 8 consecutive rows/word) and `scales[128][768]` `uint8_t` = `1,671,168 B` total (exact lossless roundtrip via GPU `k_pack_col_from_nb35` / `k_unpack_col_to_nb35`, `memcmp == 0`).

| Kernel | CTAs / sector mode | Latency (10 exp) | Per 28L | Max abs diff vs dense |
|---|---|---:|---:|---:|
| `dense n35_group_down` (16.25 MB) | `dim3(768, 10)` | 63.34 us | 1.77 ms | ref |
| **`dp4a_fused<16,1,fast>`** | **30 CTAs, 128 B** | **29.45 us** | **0.82 ms** | **`2.384e-07`** |
| `dp4a_fused<16,1,lut>` | 30 CTAs, 128 B | 30.81 us | 0.86 ms | `2.384e-07` |
| `dp4a_fused<32,1,fast>` | 30 CTAs, 128 B | 32.67 us | 0.91 ms | `2.384e-07` |
| `dp4a_subsec<16,12>` | 120 CTAs, 32 B | 37.29 us | 1.04 ms | `2.384e-07` |
| `dp4a_subsec<16,6>` | 60 CTAs, 64 B | 39.30 us | 1.10 ms | `2.384e-07` |
| `imad_sec12<8>` | 120 CTAs, 32 B | 43.65 us | 1.22 ms | `2.384e-07` |

Key implementation insight: coalesced 128B sectors (`4 B/lane x 32`) amortize ballot, shuffle, `__byte_perm` LUT, and 4x4 register byte transpose across 8 output rows per instruction sequence, outperforming 32B/64B sub-sector variants even with 30 CTAs on 28 SMs. Zero compaction kernel, zero atomics, zero memset, zero register spills (48 regs for `<16,1,fast>`, 39-40 regs for subsec).

## Live 4K zero-miss resident control (`nemo_4k_analysis_v1`, `gpu=5760, host=3072`)

All runs generated identical tokens `[38545, 1093, 12738, 41631, 21983, 1032]` (`q=40, fb=0, app=40`, `host_hits=0`, `saves=0`). Note: NOT ordinary SSD-backed decode.

| Arm | Flags | `ALL25` (tok/s) | `NF20` (tok/s) | `NF20` median | `F5` (ms) | `idx op_ms` |
|---|---|---:|---:|---:|---:|---:|
| `canon` | default | 33.902 ms (29.497) | 31.540 ms (31.706) | 31.323 ms | 43.350 | 12.4 (0.31/q) |
| `both` | `SHFL + IDX` | 34.346 ms (29.115) | 29.899 ms (33.446) | 29.614 ms | 52.135 | 2.4 (0.06/q) |
| `grp_dense` | `GROUPS + SHFL + IDX` | 37.412 ms (26.730) | 30.294 ms (33.010) | 29.812 ms | 65.881 | 2.4 (0.06/q) |
| **`both_sp`** | **`SHFL + IDX + SPARSE_DOWN`** | **31.573 ms (31.673)** | **29.017 ms (34.462)** | **29.026 ms** | **41.794** | 2.5 (0.06/q) |
| **`grp_sp`** | **`GROUPS + SHFL + IDX + SPARSE_DOWN`** | 33.741 ms (29.638) | **29.012 ms (34.468)** | **28.936 ms** | 52.656 | 2.4 (0.06/q) |

Recalculated GDDR6 floor with P3 sparse `W_down`: dense routed `W_down` drops from `455 MB/tok` (`1.25 ms`) to `~75 MB/tok` (`0.21 ms`), lowering the theoretical GDDR6 floor from `19.11 ms` to **`~18.07 ms`**.

## Ordinary `structured` 512-token ablations (`gpu=5376, host=11776`, `NB35_GROUPS=1 NB35_STREAM=1`)

All arms kept `peak_rss = 12,477-12,499 MiB` and `peak_swap = 0.0 MiB`.

| Arm | Extra flags | Overall | `after128` | `p10` | `decode_mb` | `active_ms` | `eff` GB/s | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `s_base` | none | 16.266 | 15.968 | 13.359 | 56.106 | 31,039.5 | 1.468 | `dig=a25e4d82` (exact) |
| **`s_ue`** | **`UP_EARLY=1`** | **16.865** | **16.631** | **13.760** | **55.344** | **29,946.9** | **1.521** | **exact `a25e4d82`, 14,114/14,114 overlapped** |
| `s_cpu2` | `CPU_OFFLOAD=1 (2t)` | 16.632 | 17.332 | 14.706 | 54.134 | 30,397.7 | 1.483 | `cpu_exp=19,166, wait=564.38 ms` |
| `s_sp` | `SPARSE_DOWN=1` | 14.866 | 14.903 | 12.402 | 61.625 | 33,013.0 | 1.443 | `+2,079 MB` tie-break + ~64K pack/unpack |
| `s_ue_p1` | `UP_EARLY + SHFL + IDX` | **17.112** | **17.188** | **15.038** | **52.799** | 30,237.8 | 1.463 | `dig=e82ce409`, `med=17.573` |
| `s_ue_cpu2` | `UP_EARLY + CPU (2t)` | 16.738 | 16.869 | 14.439 | 52.768 | 29,803.6 | 1.481 | `cpu_exp=18,754, wait=566.77 ms` |
| `s_ue_p1_cpu2` | `UP_EARLY + P1 + CPU (2t)` | 15.571 | 15.695 | 13.801 | 60.125 | 32,418.1 | 1.469 | `cpu_exp=19,802, wait=552.52 ms` |
| `s_ue_p1_cpu3` | `UP_EARLY + P1 + CPU (3t)` | 15.883 | 16.499 | 13.052 | 56.075 | 31,230.9 | 1.423 | `cpu_exp=18,024, wait=288.24 ms` (IRQ hit) |
| `s_stack` | `SP + UE + P1` | 14.770 | 14.167 | 11.435 | 64.793 | 33,507.0 | 1.472 | `+3,754 MB` tie-break + pack/unpack |
| `s_stack_cpu` | `SP + UE + P1 + CPU (2t)` | 15.185 | 15.487 | 13.624 | 60.692 | 32,733.8 | 1.471 | `cpu_exp=20,459, wait=643.35 ms` |

## P8: Multi-domain, quality, agent, and Continuum validation

### 6-case diverse 512-token suite (`gpu=5376, host=11776`, `NB35_GROUPS=1 NB35_STREAM=1 NB35_UP_EARLY=1`)

NVMe thermal note: during the N42 6-case sweep, Foxin NVMe operated at `60.85 C` and delivered `1.447-1.508 GB/s` vs `1.549-1.574 GB/s` in N41-B `stream_short6` on identical bytes (`~5-6%` lower raw SSD throughput).

| Case | N41-B `stream_short6` | `six_ue` (exact) | `decode_mb` | `six_ue_p1` (`+SHFL+IDX`) | `decode_mb` |
|---|---:|---:|---:|---:|---:|
| `code` | 16.836 | 16.001 (eq) | 58.508 | 15.359 | 61.017 |
| `reasoning` | 16.177 | 15.566 (eq) | 62.660 | **16.360** | 56.872 |
| `prose` | 18.578 | 17.408 (eq) | 48.923 | **18.702** | 43.567 |
| `structured` | 17.206 | 16.408 (eq) | 56.279 | 16.828 | 53.596 |
| `transition` | 16.820 | 15.853 (eq) | 57.866 | 15.721 | 57.597 |
| `warm` | 17.381 | 16.713 (eq) | 55.567 | 16.410 | 57.723 |
| **Cold pooled (2,555)** | **17.087** | **16.223 (6/6 exact)** | **56.847** | **16.516 (+1.81%)** | **54.530** |

`six_ue_p1_cpu2` stopped on `reasoning` because a coalesced streaming chunk produced `len(times)=511` for `predicted_n=512` (`15.225 tok/s`); `code` was `15.489 tok/s` (`60.176 MB/tok`).

### 4K 64-token teacher-forced numerical audit vs `bteach` (`audit_kl.py`, float64)

| Run | `ids_eq` | `diff_w` / 16.78M | `max\|d\|` | KL mean | KL max | `CE_diff` | `PPL_diff` | Top-1 | Top-5 exact / ov | MCT ord / set / slots | `att_diff` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `n42_t4_ue` | True | 0 | `0.000e+00` | `0.000e+00` | `0.000e+00` | `+0.000e+00` | `+0.000e+00` | `64/64` | `64/64` / `1.0000` | `0 / 0 / 0` | `0/1032192` |
| `n42_t4_sp` | True | 16,514,955 | `7.305e+00` | `1.077e-05` | `2.910e-04` | `-1.234e-04` | `-1.304e-04` | `64/64` | `47/64` / `0.9688` | `451 / 149 / 174` | `546474/1032192` |
| `n42_t4_all` (`UE+P1`) | True | 16,514,950 | `1.929e+00` | `4.182e-05` | `1.370e-03` | `+7.848e-04` | `+8.297e-04` | `64/64` | `52/64` / `0.9781` | `454 / 138 / 148` | n/a |
| `n42_t4_allsp` (`UE+P1+SP`) | True | 16,514,961 | `7.303e+00` | `6.090e-05` | `3.178e-03` | `+1.303e-03` | `+1.378e-03` | `64/64` | `49/64` / `0.9688` | `521 / 179 / 221` | n/a |
| `n42_t4_cpu2` (`CPU 2t`) | True | 13,369,338 | `1.165e+01` | `2.136e-02` | `1.147e+00` | `+5.313e-02` | `+5.767e-02` | `63/64` | `18/64` / `0.8219` | `828 / 606 / 1819` | `596329/1032192` |
| `n42_t4_allc` (`UE+P1+CPU`) | True | 16,515,013 | `1.038e+01` | `1.040e-02` | `4.134e-01` | `+3.062e-02` | `+3.286e-02` | `63/64` | `19/64` / `0.8312` | `920 / 600 / 1523` | n/a |

Note on `n42_t4_cpu2`: tokens `0..12` are bit-exact (`0.000e+00`). First host-hit token `13` has `KL=5.064e-11` (`max|d|=0.225`, top-1 identical `34.7638` vs `34.7644`), caused by CPU `float` vs CUDA `half2` `Q8_1` scale and `std::tanh` vs `-use_fast_math tanhf` rounding differences that amplify across subsequent layers (`tok 54` `KL=1.147`).

### Persistent 7-turn agent session (`--cases agent`, `gpu=5376, host=11776`, `swap=0.0`)

- `n42_agent_ue` (`UP_EARLY=1`): **7/7 exact digests and byte-exact `MCT1`** vs `n41a/agentfast` (`all7=14.956 tok/s`, `warm6=14.950`, `64.01 MB/tok`; turns `[14.99, 13.93, 14.75, 14.76, 14.46, 15.07, 17.10]`, `peak_rss=12,649.2 MiB`).
- `n42_agent_ue_p1` (`UP_EARLY+SHFL+IDX`): `all7=14.605 tok/s`, `warm6=14.512`, `66.26 MB/tok`; turns `[15.19, 17.04, 14.42, 13.42, 14.72, 13.69, 14.30]`, `peak_rss=12,650.9 MiB`.

### Populated Continuum ladder (`nemo_*_analysis_v1`, 256 tok, empty start, `SCHED_MODE=6 NB35_GROUPS=1 NB35_STREAM=1 NB35_UP_EARLY=1 BF16_FAST_SHFL=1 IDX_GPU_EXACT=1`)

All 8 rungs executed `q=2,040, fb=0, app=2,040` (zero attention bypass), `prompt_n=0`, `swap=0`, `peak=13,629.3 MiB`. Note: `4K..128K` used `host=10240` (smaller than N41-A's `12288/11264/10752`), and `256K..1M` ran `256` cold tokens with `SCHED_MODE=6` and `GROUPS=1` under shared BasinKV/Indexer NVMe contention (`eff=0.973-1.096 GB/s`).

| Rung | GPU / host / bkv MiB | Restore ms | `tps` | `a128` | `p10` | `ssd` MB/tok | `eff` GB/s | `idx op_ms` | `bkv ssd_r` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4K | 5760/10240/512 | 107.2 | 9.564 | 14.061 | 6.740 | 118.196 | 1.494 | 5266.8 | 0 MB |
| 16K | 5632/10240/512 | 270.8 | 10.933 | 15.937 | 6.613 | 96.826 | 1.475 | 4856.1 | 0 MB |
| 32K | 5632/10240/544 | 455.0 | 10.856 | 16.645 | 6.377 | 97.674 | 1.483 | 5051.7 | 0 MB |
| 64K | 5632/10240/544 | 870.1 | 11.002 | 16.081 | 8.569 | 92.572 | - | - | 0 MB |
| 128K | 5504/10240/1056 | 2237.3 | 8.470 | 10.671 | 5.285 | 127.717 | 1.350 | 5957.7 | 0 MB |
| 256K | 5376/9984/1536 | 2170.5 | 7.002 | 10.757 | 4.228 | 119.823 | 0.973 | 6136.5 | 1245.63 MB |
| 512K | 4864/9728/1280 | 4188.6 | 7.407 | 10.600 | 4.796 | 107.897 | 1.047 | 5931.0 | 1732.71 MB |
| 1,047,552 | 4864/8192/1536 | 7754.4 | 6.916 | 8.869 | 5.508 | 120.310 | 1.096 | 6971.6 | 2032.21 MB |

### Functional and sampling checks (`run_p8_func.py`, `ue_p1_sp` and `ue_p1`)

Both `ue_p1_sp` (`P1+P3+P5`) and `ue_p1` (`P1+P5`) produced identical greedy outputs (`reasoning`: `"The ball costs 5 cents."`; `instruction`: `"23, 29, 31"`; `coding`: coherent start truncated at 96 tokens inside the thinking segment) and diverse stochastic outputs (`temperature=0.7, top_p=0.95, top_k=40`, seeds `123` vs `456`, `diverse=True`).

## Retained vs rejected mechanisms and next steps

- **Retained (all opt-in, canonical default preserved)**:
  - `BEL_NEMO_IDX_GPU_EXACT=1` + `BEL_NEMO_BF16_FAST_SHFL=1` (P1)
  - `BEL_NEMO_NB35_UP_EARLY=1` (P5, bit-exact `+3.68%` on matched `structured`)
  - `BEL_NEMO_NB35_SPARSE_DOWN=1` (P3, `2.15x` faster `W_down`, `34.47 tok/s` resident, `KL=1.08e-05`)
  - `BEL_NEMO_CPU_OFFLOAD=1` (P4, opt-in experimental; needs `half2` `Q8_1` scale + `tanhf` parity fix before wider use)
- **Rejected**:
  - Scattered SSD neuron/block skipping via co-occurrence clustering (defeated by Foxin NVMe `61.6K` 4K IOPS / `0.252 GB/s`).
  - `CPU_THREADS>=3` during streaming (degraded NVMe `eff` from `1.469` to `1.423 GB/s`).
  - `host=12800` inside `MemoryMax=14G` (exceeded cgroup limit during startup).
  - Running `BEL_NEMO_NB35_SPARSE_DOWN=1` with synchronous `pack_col`/`unpack_col` on high-miss streaming decode.
- **Highest-leverage remaining gaps**:
  1. Match CPU `Q8_1` scale to CUDA `half2` and `tanhf` rounding to eliminate `n42_t4_cpu2` routing cascade.
  2. Avoid synchronous `pack_col`/`unpack_col` on streaming evictions/loads (e.g., pack asynchronously or store column-major `W_down` in SSD backing file for hybrid low-miss workloads).
  3. Reduce remaining ~4.7 ms uncovered host/sync gap (28 router syncs + graph dispatch) and address shared NVMe contention between BasinKV, Indexer, and experts at `256K-1M`.

## Reproduction

```bash
# Watchdog self-test and start:
python3 /home/zyxciss/bench/n42/quota_watchdog.py --self-test
setsid nohup python3 /home/zyxciss/bench/n42/quota_watchdog.py --dir /home/zyxciss/bench/n42/watchdog --interval 120 >/dev/null 2>&1 </dev/null &

# Build (ccache enabled, preserves N39/N09 edits):
cmake --build build-nemo --target llama-server -j6

# Microbenchmarks:
/home/zyxciss/bench/n42/n42_sparse_down_bench
/home/zyxciss/bench/n42/nvme_iops_bench
python3 /home/zyxciss/bench/n42/p2_cooccur_study.py

# Live controls, ablations, 6-case suite, KL audit, agent, and Continuum ladder:
/home/zyxciss/bench/n42/run_guarded.sh --label r4 python3 /home/zyxciss/bench/n42/run_r4.py all
/home/zyxciss/bench/n42/run_guarded.sh --label stack bash /home/zyxciss/bench/n42/run_stack.sh
/home/zyxciss/bench/n42/run_guarded.sh --label short6 bash /home/zyxciss/bench/n42/run_p8_short6.sh
/home/zyxciss/bench/n42/run_guarded.sh --label qual bash /home/zyxciss/bench/n42/run_p8_quality_and_ladder.sh
/home/zyxciss/bench/n42/run_guarded.sh --label func python3 /home/zyxciss/bench/n42/run_p8_func.py
```
