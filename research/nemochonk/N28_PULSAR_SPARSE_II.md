# N28 - Pulsar Sparse II: Native Computational Sparsity and Hierarchical Expert Execution

Base: `main` at `751270800`. Hardware: RTX 3060 12 GiB (SM86, 28 SMs, 2.2 MiB L2, PCIe Gen4 x16 under load), i5-12400 (6c/12t, AVX2), 15.4 GiB RAM, Foxin 512 GB NVMe (`1.742 GB/s` `O_DIRECT`). All live runs used `MemoryMax=14G`, exclusive GPU ownership, native MXFP4/BF16 weights, no approximate pruning, no extra quantisation, no expert dropping, no speculative decoding or MTP. All new code paths are opt-in and default OFF (`BEL_NEMO_N28_MODE=0`).

## Summary

1. **P0 - GPU-resident exact sparse MXFP4 `W_down` kernel (`K11v2_dp4a_8w_64`)**: **PASS (real speedup, bitwise exact)**. Exploits exact `block_q8_1.qs` zeros directly with lossless column-oriented MXFP4 storage (`scales_col[128][768]`, `cols[4096][384]`, exact `1,671,168 B`), `uint64_t` scale loads, `d_lut16` + 4x4 byte transpose + `__dp4a`, and `s_nonfin` fallback for `-0.0f`/`NaN`/`Inf`. Cold-L2 28-layer mean speedup vs `K_ref_dense` (canonical 1-warp MXFP4): **`1.57x` on `code` (`51.31 -> 32.66 us/lyr`, `1.437 -> 0.915 ms/tok`)** and **`2.00x` on `128k` (`50.94 -> 25.50 us/lyr`, `1.426 -> 0.714 ms/tok`)**, with `0` bitwise diffs across 28/28 real layers.
2. **P1 - RAM-resident selective `W_down` delivery (`K15_mapped_16w_256`)**: **PASS (GPU mapped-host beats CPU gather by `2.8-2.9x`)**. `12.8 GiB` `mmap` registered via `cudaHostRegister(Default|Mapped)` passes on RTX 3060 with zero extra RAM. Direct GPU mapped-host sparse consumption (`0` CPU work, `0` mask readback, `0` staging, `0` D2H) achieves **`184.94 us/lyr` (`20.19 GB/s` PCIe, 86% of DMA ceiling) on `code`**, **`133.03 us/lyr` (`19.55 GB/s`) on `128k`**, and **`175.01 us/lyr` (`4.90 ms/tok`) measured live inside `bel-server`**, beating CPU scalar gather (`531.3 us`), CPU AVX2 gather (`554.6 us`), GPU gather + H2D (`513.3 us`), full-`W_down` H2D (`847.0 us`), and full-pair H2D (`1,585.7 us`).
3. **P2 - Split `W_up`/`W_down` GPU residency (`BEL_NEMO_N28_MODE=2`)**: **REAL `+34.1%` sparse speedup inside `mode=2`, but slower than production `B_slow`**. Offline simulation predicted `-6.1` to `-7.0 ms/t` PCIe+`W_down` savings at `ff=0.20..0.35`. Live `mode=2` proved `K15` + lossless `col` layout lifts decode from **`14.12 -> 18.22 tok/s` (`+29.0%`, `ff=0.25`)** and **`18.94 tok/s` (`+34.1%`, `ff=0.00` + `reuse` + `FULL_SCAN=0`)** while cutting `W_up` H2D traffic by `-80%` (`220.8 -> 44.8 MB/t`) and eliminating `dn_h2d` (`0`), all with exact digest `e50e97074168`. However, `mode=2` still trails `mode=1` (`22.16 tok/s`) and `B_slow` (`23.13 tok/s`) due to: (a) `K15` reading 100% of `W_down` over PCIe (`4.90 ms/tok` live vs `0.92 ms/tok` VRAM `K11v2`), (b) `r2c` `H2D+D2H` (`1.83 ms/tok`), (c) unloaned 1:1 `up_d2h` (`1.66 ms/tok`), and (d) monolithic `3.34 MiB` `io_uring_wait_cqe` (`0.756 ms/MB` slope vs `fluxaeros-sched`'s `0.586 ms/MB`).
4. **P3 - Physical layout & conversion**: Byte-exact GPU `n28_k_raw_to_col` / `n28_k_col_to_raw` roundtrip passes on `16` real experts (`26.7 MiB`) at **`50.31 us/exp`** (`66.4 GB/s` R+W, `2.58%` of a `1.95 ms` SSD read) vs **`1,154.6 us/exp`** single-thread CPU scalar (`22.9x` slower). Writing `raw_to_col` directly into mapped host is `6.55x` slower (`906.2 us/exp`) than VRAM + `cudaMemcpyAsync` D2H (`138.4 us/exp`). No SSD sidecar was created.
5. **P4/P5/P6 - Opt-in FluxAeros integration, correctness, and end-to-end target**:
   - **Default OFF parity (`BEL_NEMO_N28_MODE=0`)**: byte-exact match to `N25 B_slow` on `code` (`f4a08242db6c`, `words=117, unique=105, grams4=360`, `22.38 tok/s`, `24.52 MB/t`, `after128=27.18`).
   - **P5 edge-case test (`test_n28_p5`)**: **`9/9` PASS (`0` fails)** including byte-exact `raw_to_col`, normal `82%` sparse, `-0.0f` signed zero, all-zero, `0%` dense, `NaN`, `+Inf`, and `-Inf`.
   - **Live `mode=1` (`PROMOTE_HITS=0`, `K11v2` exact sparse on GPU hits, canonical `raw` fallback)**: **`6/6` exact 512-token SHA-256 digest parity** across 5 cold prompts + warm cross-domain (plus `0` diffs across all `1,626,888` bytes of `transition+warm.mct` on the final binary).
   - **Zero-SSD win (`ds == 0`, `6/6` domains)**: `col` (`K11v2`) beat `raw` on **every single domain** (`29.05 ms/t` vs `29.56 ms/t`, **`-0.51 ms/t`**, matching the P0 microbenchmark saving of `-0.522 ms/t` on `code`). Cold pooled improved from **`21.94 -> 22.16 tok/s`** (`45.57 -> 45.12 ms/t`, `+1.0%`), and `warm` reached **`26.22 tok/s`** (`27.39` after128, `14.82 MB/t`) vs `raw` `23.90 tok/s` (`16.79 MB/t`, partial SSD jitter).
   - **Target status (honest)**: **`25+ tok/s` ordinary cold decode was NOT reached.** With `22.89 ms/t` fixed GPU compute (only `1.44 ms/t` is `W_down`), `~6.5 ms/t` exposed RAM<->GPU PCIe DMA, and `~13.7-14.0 ms/t` physical `O_DIRECT` SSD reads (`23.9-24.6 MB/t` at `1.742 GB/s`), sparsity in `W_down` alone can save at most `1.44 ms/t` even at infinite kernel speedup (`23.13 -> 23.93 tok/s`). Reaching `25-30 tok/s` cold decode requires cutting PCIe DMA exposure and/or SSD traffic rather than faster `W_down` kernels.

## Hardware Baseline and Live Profile

- RTX 3060 GDDR6 read ceiling (`63.8 MiB`): **`360.8 GB/s`** (`468 MB` equiv = `1.297 ms/tok`).
- PCIe Gen4 x16 pinned H2D: `4 KiB = 1.37 us` (`2.98 GB/s`), `64 KiB = 3.93 us` (`16.66 GB/s`), `256 KiB = 12.14 us` (`21.59 GB/s`), `384 KiB = 17.69 us` (`22.23 GB/s`), `1.67 MB = 71.35 us` (`23.42 GB/s`), `3.34 MB = 142.56 us` (`23.45 GB/s`).
- Baseline `prof_code.json` (`B_slow`, `511` decode steps, `46.18 ms/t` profiled, `42.83 ms/t` unprofiled):
  - `DECODE_ALL`: `hits=213.9/280`, `miss=66.1` (`host_hits=59.1`, `ssd=7.0`, `saves=9.2`), `h2d=220.8 MB/t`, `read_b=23.2 MB/t`, `between=25.51 ms/t`, `wait_before=15.46 ms/t`.
  - Token-level fit (`R^2=0.8326`): fixed compute `22.89 ms/t`, `host_hit+save` `~10.0 ms/t`, SSD `13.52 ms/t` (`581.6 us/MB`).
  - Zero-SSD (`ds == 0`, `n=89`): `30.19 ms/t` profiled (`29.4-29.8 ms/t` unprofiled).

## P0 - GPU-Resident Exact Sparse MXFP4 `W_down`

Real NNS1 experts (`40` experts = `63.8 MiB > 2.2 MiB` L2) and N27 `.n27a` masks (`code`, `128k`). All `K4..K12` (excluding non-canonical `K6`) passed `BITWISE_OK (max_abs=0.000e+00)` against canonical 1-warp MXFP4.

### Kernel Design Summary (`K11v2_dp4a_8w_64`)

- `ROW_TILE=64`, `SUB_W=8`, `NWARPS=8` (`120` CTAs across 28 SMs).
- `ptxas` SM86: `48` registers, `0` stack frame, `0` spills, `8,704 B` shared memory.
- Reads `block_q8_1.qs` directly for exact Q8_1 zero sparsity (higher than F32 sparsity because small values quantize to exact `0` in `Q8_1`).
- Packs active `(row, col)` nibbles into `uint32_t`, applies `d_lut16` (`__byte_perm` matching `ggml` `get_int_from_table_16`), 4x4 byte transpose, `__dp4a`, and `uint64_t` scale load.
- Checks `s_nonfin` per tile: if any `yd` is non-finite or `-0.0f`, disables skipping for that block so IEEE semantics match canonical dense execution bitwise.
- Crossover vs dense: **`~50%` sparsity** (`synth_50pct`: `48.94` vs `49.35 us/lyr`).
- Negative result: native-layout half-block skip (`K3_sparse_native_skip`) is `BITWISE_OK` but gives **zero speedup** (`50.8-51.8 us/lyr` vs `49.3-51.8 us/lyr`).

### Cold-L2 28-Layer Mean Results (`n28_p1_fullcol`)

| Workload | Sparsity (active/40,960) | Sparse bytes/lyr | `K_ref_dense` | `K11v2_dp4a_8w_64` | Speedup | Sparse BW |
|---|---:|---:|---:|---:|---:|---:|
| `real_code_28L` | `82.51%` (`7,164.2`) | `3.56 MiB` | `51.31 us` (`1.437 ms/t`) | **`32.66 us` (`0.915 ms/t`)** | **`1.57x`** | `114.3 GB/s` |
| `real_128k_28L` | `89.72%` (`4,212.4`) | `2.48 MiB` | `50.94 us` (`1.426 ms/t`) | **`25.50 us` (`0.714 ms/t`)** | **`2.00x`** | `102.0 GB/s` |

Synthetic sweep (`n28_gpu_bench`, single mask, `K0_dense_ggml_exact` vs `K11_dp4a_sub_8w_64`):
- `0%` sparse: `49.27` vs `67.21 us/lyr` (`0.73x`).
- `49.84%` sparse: `49.35` vs `48.94 us/lyr` (`1.01x`, crossover).
- `69.41%` sparse: `49.32` vs `37.48 us/lyr` (`1.32x`).
- `81.98%` sparse: `49.28` vs `29.45 us/lyr` (`1.67x`, `567.4 GB/s` dense-eq).
- `89.87%` sparse: `49.26` vs `24.67 us/lyr` (`2.00x`, `677.5 GB/s` dense-eq).

## P1 - RAM-Resident Selective `W_down` Delivery

10 experts, real `128k` mask (`86.04%` sparse, `3.03 MiB` compact vs `15.94 MiB` dense `W_down` / `31.88 MiB` pair). All times include the full critical path (mask readback, gather, PCIe transfer, kernel, sync).

| Delivery path | Total (`10` exp) | Per expert | Traffic | Effective BW |
|---|---:|---:|---:|---:|
| `full_pair_D2H+H2D (unshadowed)` | `2,439.7 us` | `244.0 us` | `63.75 MiB` | `27.40 GB/s` |
| `full_pair_H2D_only` | `1,585.7 us` | `158.6 us` | `31.88 MiB` | `21.08 GB/s` |
| `full_down_H2D + K0_dense` | `847.0 us` | `84.7 us` | `15.94 MiB` | `19.73 GB/s` |
| `gpu_mapped_host dense K0` | `897.9 us` | `89.8 us` | `15.94 MiB` | `18.61 GB/s` |
| `cpu_avx2_gather + H2D + K8b` | `554.6 us` | `55.5 us` | `3.03 MiB` | `5.73 GB/s` |
| `cpu_scalar_gather + H2D + K8b` | `531.3 us` | `53.1 us` | `3.03 MiB` | `5.98 GB/s` |
| `gpu_avx2_gather + H2D + K13_dp4a` | `513.3 us` | `51.3 us` | `3.03 MiB` | `6.19 GB/s` |
| `gpu_mapped_host sparse K12_8w_128` | `201.9 us` | `20.2 us` | `3.03 MiB` | `15.74 GB/s` |
| **`gpu_mapped_host sparse K12_8w_256`** | **`188.7 us`** | **`18.9 us`** | **`3.03 MiB`** | **`16.84 GB/s`** |

Why `256` rows beats `64` rows on mapped host (`188.7` vs `447.0 us`, **`2.37x`**): `256` rows reads `128 B/col` (matching PCIe TLP coalescing) instead of `32 B/col`. On VRAM, `64` rows wins (`120` CTAs across 28 SMs).

28-layer mean `K15_mapped_16w_256` / `32w_256` (`n28_p1_fullcol`):
- `real_code_28L`: **`184.94 us/lyr` (`5.178 ms/t`, `20.19 GB/s` PCIe)**.
- `real_128k_28L`: **`133.03 us/lyr` (`3.725 ms/t`, `19.55 GB/s` PCIe)** (`32w_256`) / `138.68 us/lyr` (`16w_256`).
- `W_up` dense: `W_up_GPU_1t1b = 5.64 us/exp` (`296.2 GB/s`) vs `W_up_mapped_smem16r = 79.81 us/exp` (`20.9 GB/s`).
- Partial RAM-hit scaling (`128k` avg): `k=1/2/4/6`: `pair_H2D = 160.6 / 321.2 / 641.0 / 972.5 us` vs `W_up_GPU + dn_map = 45.8 / 52.9 / 98.4 / 135.6 us` (`3.51x - 7.17x`) vs `W_up_map + dn_map = 112.8 / 188.5 / 402.2 / 575.0 us` (`1.42x - 1.70x`).

## P2 - Split `W_up`/`W_down` Residency (Sim + Live)

Offline exact-`K` simulation (`scripts/nemochonk/n28_p2_sweep.py`, identical VRAM+RAM budget) predicted `P2_split_up ff=0.20..0.35` cuts modeled `PCIe + down_exps` by **`55-60%`** (`-6.1` to `-7.0 ms/t` vs shadow-only baseline):
- `code`: `11.67 -> 5.10 ms/t` (`H2D 217 -> 97 MB/t`).
- `reasoning`: `11.53 -> 4.69 ms/t` (`H2D 214 -> 88.5 MB/t`).
- `prose`: `12.13 -> 5.36 ms/t`.
- `structured`: `11.82 -> 5.32 ms/t`.
- `64k_an_1024`: `11.15 -> 5.02 ms/t`.
- `64k_code_1024`: `13.57 -> 6.81 ms/t`.
- `128k_an_1024`: `12.26 -> 5.25 ms/t`.

Hot-column partial GPU retention (`P2_hotcol p=0.25..0.50`) tied or slightly lost to simpler whole-`W_up` splitting (`5.90` vs `5.25 ms/t` on `128k_an_1024`), so hot-column retention was not implemented in `bel-server`.

### Live `bel-server` `mode=2` Sweep (frozen `code`, `512` tok, exact digest `e50e97074168`)

| Run | `g_up/g_dn` | `reuse` | `dn_hits` | `overall` | `after128` | `D` (MB/t) | `gf / gs / rf / ssd` | `up_h2d/d2h` | `dn_h2d/d2h` | `r2c` |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `live_code_raw_ff25` | `2947/421` | 0 | `999999` | `14.12` | `16.03` | `29.67` | `9456/114846/14373/4405` | `18778/17516` | `2540/4013` | `0` |
| `live_code_graphfix` | `2947/421` | 0 | `999999` | `18.22` | `21.81` | `29.51` | `9456/114846/14373/4405` | `18778/17516` | `2540/4013` | `6923` |
| `live_code_col_ff50` | `2526/842` | 0 | `999999` | `17.59` | `20.60` | `31.04` | `18680/99497/20272/4631` | `24903/24062` | `3896/5357` | `7245` |
| `m2_ff25_reuse` | `2947/421` | 1 | `999999` | `17.93` | `21.43` | `28.71` | `10685/115260/12981/4154` | `17135/15873` | `2696/4196` | `6910` |
| `m2_ff00_reuse` | `3368/0` | 1 | `999999` | `18.89` | `22.47` | `27.22` | `0/129474/9522/4084` | `13606/11923` | `0/1685` | `6774` |
| `m2_ff00_reuse_uh2` | `3368/0` | 1 | `999999` | `18.79` | `22.44` | `27.36` | `0/128985/9993/4102` | `12404/10721` | `0/1685` | `6774` |
| **`m2_ff00_noscan`** | **`3368/0`** | **1** | `999999` | **`18.94`** | **`22.72`** | `27.62` | `0/129378/9553/4149` | **`13702/12019`** | **`0/1685`** | `6785` |
| `m2_ff75_dh3` | `2105/1263` | 1 | `3` | `17.34` | `19.91` | `28.12` | `98074/17426/23432/4148` | `27580/27160` | `16160/16582` | `7132` |
| `m2_ff75_dh999` | `2105/1263` | 1 | `999999` | `17.04` | `19.54` | `32.45` | `30957/84528/22798/4797` | `27595/27175` | `4676/6161` | `7636` |
| `m2_ff60_dh4` | `2358/1010` | 1 | `4` | `16.97` | `19.34` | `28.11` | `90853/28075/19999/4153` | `24152/23479` | `23696/24371` | `7083` |

Live kernel timings (`BEL_NEMO_N28_KTIME=1`, `GGML_CUDA_DISABLE_GRAPHS=1`, `n=14,308` calls on `m2_ff00_ktime`):
- `wup_gpu = 57.99 us/lyr` (`1.62 ms/t`), `dn_map_col (K15) = 175.01 us/lyr` (`4.90 ms/t`, faster live than the `185 us/lyr` microbenchmark!).
- The 3 skipped kernel launches (`wup_map = 5.75 + dn_gpu_col = 3.41 + dn_raw = 4.63`) cost `13.79 us/lyr` (`0.39 ms/t`).
- `FULL_SCAN=0` cut `evict` from `1.22 -> 0.13 ms/t` (`rf = 0.13`, `install = 0.24`, `desc = 0.05 ms/t`).
- Regression explains why `mode=2` trails `mode=1`:
  - `m2_ff00_noscan`: `31.93 + 0.756 * MB` (`ds==0: 31.82 ms/t`, `ds>20: 79.73 ms/t`).
  - `m1_colfix_ph0`: **`28.88 + 0.586 * MB`** (`ds==0: 29.38 ms/t`, `ds>20: 64.74 ms/t`).
  - The `+0.170 ms/MB` slope gap comes from monolithic `3.34 MiB` `io_uring_wait_cqe` (vs `256 KiB` striped `fluxaeros-sched`) plus serialized post-wait `r2c` `H2D+D2H` (`138 us/exp`) and `up_h2d/d2h` (`142 us/exp`).

## P3 - Physical Layout Feasibility

- GPU `n28_k_raw_to_col` / `n28_k_col_to_raw`: byte-exact roundtrip on `16` real experts (`26.7 MiB`), **`50.31 us/exp`** (`66.4 GB/s` R+W, `2.58%` of `1.95 ms` SSD read).
- Single-thread CPU scalar `raw->col`: `1,154.6 us/exp` (`2.89 GB/s` R+W); live `BEL_NEMO_N28_CPU_R2C=1` confirmed CPU `r2c` adds `13.59 ms/t` (vs `0.09 ms/t` GPU queue launch).
- `raw_to_col` directly into mapped host: `906.2 us/exp` (non-coherent PCIe writes) vs `raw_to_col` into VRAM + `cudaMemcpyAsync` D2H: **`138.4 us/exp`** (`6.55x` faster).
- Keeping contiguous `3.34 MiB` SSD records and converting `W_down` in VRAM avoids all SSD IOPS amplification and requires zero sidecar disk space.

## P4 & P5 - Opt-in Integration, Bugs Caught, and Correctness

### Critical Bugs Found and Fixed During Validation

1. **CUDA Graph static capture of host-side `g_n28_flags` guards** (`mmvq.cu`): host-side `if (nf & 4u/8u/16u)` caused captured graphs from token 1 to skip tier kernels when experts changed tier/layout later. Fixed by launching tier kernels unconditionally and branching dynamically on `d_desc` inside each kernel.
2. **Stale `host_is_col` tag on `reserve()` reuse** (`llama-nemo-pager.h`): `reserve()` reused a host slot for an SSD-miss `exchange` buffer without resetting `host_is_col[slot] = 0`, causing raw SSD data promoted back to GPU to be read as `col`. Fixed by moving `n28_gpu_is_col` / `n28_host_is_col` into `llama_nemo_pager` (`reserve()` clears `n28_host_is_col[slot] = 0`, `start()` propagates on D2H/H2D and clears on SSD/prefetch fills).
3. **Multi-request `warm` corruption in `mode=1`**: request 2's `n_tokens > 1` prompt eval read `col`-formatted `W_down` slots left in `banks[1]` from request 1 as raw `block_mxfp4` (`words=0, unique=1, grams4=1`). Fixed with `n28_k_col_to_raw` + `revert_mode1_to_raw()` called before `n_tokens > 1` prompt eval.

### P5 Acceptance Checks

- **`test_n28_p5` (standalone CUDA unit test, `10` real experts, `7,680` outputs)**: **`9/9` PASS (`0` fails)**: `raw_to_col_byte_exact`, `sparse_82pct_normal`, `sparse_82pct_negzero`, `all_negzero_allzero`, `all_zero_poszero`, `dense_0pct_sparse`, `nan_scale_fallback`, `posinf_scale_fallback`, `neginf_scale_fallback`.
- **Default OFF parity (`BEL_NEMO_N28_MODE=0`, `code`)**: exact digest `f4a08242db6cd93313d273a3b916b998aeabf11de36af4e02ba47db726be4526` (`words=117, unique=105, grams4=360`), matching `N25 B_slow`.
- **Live `mode=1` (`col` vs `raw`, `PROMOTE_HITS=0`)**: **`6/6` exact 512-token SHA-256 digests** (`code`, `reasoning`, `prose`, `structured`, `transition`, `warm`). On the matched final binary (`val_warmfix_col` vs `val_warmfix_raw`), `transition+warm.mct` had **`0` diffs out of `1,626,888` bytes**. Note: `mode=1`'s `n28_k_wup_gpu_ptrs` uses `1t1b` reduction order (`BEL_NEMO_MXFP4_FAST=1`-style), so it differs by ~1 ULP from `B_slow`'s `BEL_NEMO_MXFP4_FAST=0` `W_up` kernel (`e50e9707` vs `f4a08242` on `code`).

## P6 - Live `mode=1` End-to-End Validation (`5` Cold + `1` Warm)

`scripts/nemochonk/n24_bench.py`, `host=12,800 MiB`, `gpu=5,376 MiB`, `REUSE_EPOCH=1`, `REUSE_SLOW_PWR=1.5`, `REUSE_SLOW_HL=128`, `N28_MODE=1`, `N28_PROMOTE_HITS=0`, `MemoryMax=14G`.

| Case | `col` (`K11v2`) `overall` (`a128`) | `raw` (dense) `overall` (`a128`) | `col` `MB/t` | `raw` `MB/t` | `col` `ds==0` | `raw` `ds==0` | Digest |
|---|---:|---:|---:|---:|---:|---:|---|
| `code` | **`22.37`** (`26.12`) | `21.16` (`23.91`) | `27.21` | `27.90` | **`29.40`** | `29.77` | `e50e9707` EXACT |
| `reasoning` | **`23.62`** (`27.81`) | `23.25` (`27.33`) | `23.20` | `23.06` | **`28.94`** | `29.06` | `e7bd6da0` EXACT |
| `prose` | `20.18` (`22.40`) | **`20.57`** (`22.64`) | `34.30` | `33.83` | **`28.52`** | `28.81` | `a52f9746` EXACT |
| `structured` | **`21.97`** (`24.14`) | `21.76` (`24.13`) | `28.49` | `28.41` | **`29.19`** | `29.44` | `e1e3ee9c` EXACT |
| `transition` | `22.99` (`26.09`) | **`23.24`** (`26.16`) | `24.51` | `24.31` | **`28.94`** | `29.16` | `9cad8829` EXACT |
| **Cold pooled** | **`22.16`** (`45.12 ms/t`) | `21.94` (`45.57 ms/t`) | `27.54` | `27.50` | **`29.05`** | `29.56` | **5/5 EXACT** |
| **`warm`** | **`26.22`** (`27.39`) | `23.90` (`23.91`) | **`14.82`** | `16.79` | **`29.21`** | `31.35` | `4b635734` EXACT |

All-6 linear fit:
- `col` (`K11v2` sparse): **`28.79 + 0.597 * MB`** (`zero-SSD` mean **`29.05 ms/t`**, `n=371`).
- `raw` (dense): **`30.05 + 0.579 * MB`** (`zero-SSD` mean **`29.56 ms/t`**, `n=353`).

### `mode=1` Selective Bypass Ablation (`code`, `e50e9707` EXACT)

- `m1_colfix_ph0` (`bypass_ram=0, prom_ram=31,266, gpu=107,725, ssd=4,089, r2c=2,819`): **`22.17 tok/s`** (`27.69 MB/t`).
- `m1_colfix_ph2` (`bypass_ram=20,048, prom_ram=17,587, gpu=101,174, ssd=4,271, r2c=2,326`): `20.74 tok/s` (`28.51 MB/t`).
- `m1_colfix_ph3` (`bypass_ram=30,733, prom_ram=13,001, gpu=94,921, ssd=4,425, r2c=2,077`): `19.39 tok/s` (`29.68 MB/t`).

Bypassing both `W_up` and `W_down` in `mode=1` hurts because `W_up_map` (`79.8 us`) + `dn_map` (`18.5 us`) costs `98.3 us` per hit while preventing GPU promotion and increasing SSD misses.

## Focused Astra Handoff (Remaining Architectural Blocker)

The exact sparse kernels (`K11v2` VRAM `1.57-2.00x`, `K15` mapped host `20.2 GB/s`) and lossless layouts are solved and verified bitwise exact. The remaining gap to `25+ tok/s` cold decode is **memory-hierarchy overlap**, not sparse kernel efficiency:

1. **`mode=2` (`P2_split_up`) lacks `fluxaeros-sched`, `up_loans`, and overlapped `raw_to_col`**: currently `mode=2` calls synchronous `io_uring_wait_cqe` on monolithic `3.34 MiB` reads (`0.756` vs `0.586 ms/MB`), issues 1:1 `up_d2h` for every `up_h2d` (`12,019` D2Hs on `code`), and runs `r2c` `H2D+D2H` (`138 us/exp`, `1.83 ms/t`) on the critical path after SSD wait. Integrating `mode=2` with `fluxaeros-sched` (`256 KiB` striped `O_DIRECT` + `extra_overlap`), adding `up_loans`, and converting `W_down` off the critical path (async stream or multi-threaded AVX2 CPU transpose during `io_uring` wait) could close most of the `mode=2` gap (`~6-7 ms/t` ceiling, bringing `code` to `~22.4-23.6 tok/s`).
2. **Physical cold-decode floor on this hardware**: on `N25 B_slow` (`code`, `23.90 MB/t`), fixed compute (`22.89 ms/t`) + `O_DIRECT` SSD ceiling (`13.72 ms/t`) already sums to **`36.61 ms/t` (`27.3 tok/s`)** before any RAM<->GPU DMA or `W_down` time. Even zero-cost `W_down` cannot beat `~24 tok/s` without hiding the `~6.5 ms/t` exposed RAM<->GPU DMA or cutting SSD traffic (e.g., more RAM, faster NVMe, or multi-token speculative verification as designed in N25 P5).
3. **Optional canonical `W_up` parity**: adding a `mode=1` `W_up` kernel matching `BEL_NEMO_MXFP4_FAST=0`'s exact reduction order would allow `N28_MODE=1` to match `N25 B_slow`'s exact digest (`f4a08242db6c`) directly instead of `e50e97074168`.

## Changed Files

- `ggml/src/ggml-cuda/n28-sparse.cuh`: exact sparse `K11v2` (`VRAM`), `K15` (`mapped host`), `n28_k_wup_{gpu,map}_ptrs`, `n28_k_wdown_raw_ptrs`, `n28_k_raw_to_col`, and `n28_k_col_to_raw`.
- `ggml/src/ggml-cuda/mmvq.cu`: CUDA-graph-safe opt-in dispatch when `g_n28_descs != nullptr`, plus `ggml_cuda_n28_{set_descs,raw_to_col,col_to_raw}`.
- `ggml/src/ggml-cuda/ggml-cuda.cu`: exports `ggml_cuda_n28_{set_descs,raw_to_col,col_to_raw}`.
- `src/llama-nemo-n28.h`: opt-in `BEL_NEMO_N28_MODE` (`0`=off, `1`=`B_slow`+`K11v2`, `2`=split `G_UP`/`G_DN`+`K15`+`reuse`).
- `src/llama-nemo-pager.h`: conditional `cudaHostRegisterMapped`, `n28_pin_hslot` guard, and `n28_gpu_is_col` / `n28_host_is_col` tracking in `reserve()` and `start()`.
- `src/llama-moe-cache.cpp`: opt-in `n28_mgr` integration and `revert_mode1_to_raw()` before `n_tokens > 1` prompt eval.
- `scripts/nemochonk/n28_gpu_bench.cu`, `n28_p1_fullcol.cu`, `n28_p2_sim.py`, `n28_p2_sweep.py`, `n28_p3_layout_bench.cu`: P0-P3 microbenchmarks and simulators.
- `research/nemochonk/N28_PULSAR_SPARSE_II.md`: this report.

## Reproduction

```sh
cmake --build build-nemo --target llama-server -j 6
# Default OFF parity check (must match N25 B_slow f4a08242db6c)
systemd-run --user --scope -p MemoryMax=14G python3 scripts/nemochonk/n24_bench.py ~/bench/n28/val_default_m0 --host 12800 --env REUSE_EPOCH=1 --env REUSE_SLOW_PWR=1.5 --env REUSE_SLOW_HL=128 --cases code
# Mode 1 K11v2 exact sparse vs raw (5 cold + warm)
systemd-run --user --scope -p MemoryMax=14G python3 scripts/nemochonk/n24_bench.py ~/bench/n28/val_m1_ph0 --host 12800 --env REUSE_EPOCH=1 --env REUSE_SLOW_PWR=1.5 --env REUSE_SLOW_HL=128 --env N28_MODE=1 --env N28_PROMOTE_HITS=0
# Mode 2 split W_up + K15 mapped-host exact sparse (code)
systemd-run --user --scope -p MemoryMax=14G python3 scripts/nemochonk/n24_bench.py ~/bench/n28/m2_ff00_noscan --host 12800 --env REUSE_EPOCH=1 --env REUSE_SLOW_PWR=1.5 --env REUSE_SLOW_HL=128 --env N28_MODE=2 --env N28_FULL_FRAC=0.00 --env N28_DN_HITS=999999 --env N28_REUSE=1 --env N28_FULL_SCAN=0 --env N28_UP_HITS=1 --cases code
# P5 edge-case test (raw_to_col, -0.0f, NaN, +/-Inf, 0% dense, 100% sparse)
nvcc -O3 -arch=sm_86 ~/bench/n28/test_n28_p5.cu -o ~/bench/n28/test_n28_p5 && ~/bench/n28/test_n28_p5
```
