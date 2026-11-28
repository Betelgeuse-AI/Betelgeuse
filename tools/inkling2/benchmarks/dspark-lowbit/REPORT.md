# Phase II.4C - DSpark Compression and Memory Recovery

All measurements below run through `bel-server` on `Inkling-2-Mini` with `--vram-reserve-mib 0`, `-c 16896`, `-t 5`, `-kv i8r`, native batched GPU verification (`INK2_DSPARK_VERIFY=batched`), folded Markov head, and the `mtp.safetensors` sidecar on an RTX 3060 12 GiB (SM86, CUDA 13.3). Greedy runs are verified for exact token parity against ordinary decode (`sha256` match across all 11 short prompts and 16K `source_review`), and representative runs pass the bit-exact target verifier and transaction rewind audits (`INK2_VERIFY_AUDIT=1 INK2_VERIFY_CHECK_TRANSACTION=1`).

## 1. Implementation Summary

Low-bit DSpark weight quantization, packed `__dp4a` multi-vector kernels, host zero-copy Markov `W1`, and compressed Draft K/V live in [ink2_draft_lowbit.cuh](../../ink2_draft_lowbit.cuh), integrated into [ink2_engine.cu](../../ink2_engine.cu) and [ink2_session.cuh](../../ink2_session.cuh):

- **Weight formats (`INK2_DRAFT_DTYPE=bf16|int8|w8a8|int4|w4a8|mixed`)**: Quantized once directly from the mmap'd checkpoint on host threads into G32 packed formats (`Q8_0` int8 + fp16 scales, or biased +8 packed INT4 nibbles + fp16 scales) without allocating full BF16 copies in VRAM.
- **Folded Markov head (`D.fold`, [200058, 256])**: Computed in registers during `kd_fold_quant` directly from `E.unembed` and `hidden_out`, quantizing per-32 warp scales before writing to VRAM (zero temporary BF16 `D.fold` allocation). Independently overridable via `INK2_DRAFT_MARKOV_DTYPE`.
- **Activation quantization + hardware `__dp4a` (`w8a8`, `w4a8`, `mixed`)**: Dynamic per-32 INT8 activation quantization (`kd_quant_act_g32`) feeds `__dp4a` inner products (`k_draft_gemv_q8a8_multi`, `k_draft_gemv_q4a8_multi`, and zero-loop K=256 `k_draft_fold_{q8a8,q4a8}`), eliminating FP16/FP32 unpacking pressure across the `DBLK=8` block. Weight-only INT4 (`int4`) uses a `__half2` `0x6408` bias trick (`dot_u4_f4`).
- **Host zero-copy Markov lookup `D.w1` (`INK2_DRAFT_W1`)**: Because `kd_markov_in` reads only 1 token row (512 B BF16) per Markov step (at most 3.5 KB/round), mapping `D.w1` in `cudaHostAllocMapped` host memory recovers `98.16 MiB` VRAM while saving 3.5 ms/128-tok request over GPU DRAM lookup.
- **Compressed Draft K/V (`INK2_DRAFT_KV=bf16|int8|int4`, `INK2_DRAFT_KV_WHT=0|1`)**: Packs G32 codes + fp16 scales inline per K/V row (`2048 B` BF16 -> `1088 B` INT8, `576 B` INT4) inside `DraftKV`, preserving 16-byte row alignment and working unchanged through the unified `VRange` VMM allocator and `ink2_session.cuh` session cache. Walsh-Hadamard rotation (`wht128`) is supported across Q, K, and V (`kd_qk_rope`, `kd_ctx_store`, `kd_attn_merge`) with zero inner-loop cost inside `kd_attn_partial`.

Detailed byte-level memory accounting is recorded in [LEDGER.md](LEDGER.md).

## 2. Draft Weight & Activation Formats (Short Width=3, 5 Workloads x 128 tok)

| Config | Pool Mode | `nv+mx` Slots | `D.weights` | Median tok/s | Committed/rnd | Acc/Off | Draft ms (5 req) | H2D (GB) | Exact Parity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ordinary` (oracle) | natural | 1864+165 | 0 MiB | 50.24 | 1.00 | - | - | - | ref |
| `sequential` w=3 (oracle) | natural | 1771+118 | 703.7 MiB | 41.01 | 2.37 | 46.1% | 1997.2 | - | yes |
| `bf16` (batched ref) | natural | 1749+107 | 703.7 MiB | 33.04 | 2.33 | 44.7% | 1812.1 | 173.39 | yes |
| `int8` (W8A32) | fixed | 1747+106 | 374.3 MiB | 36.00 | 2.35 | 45.3% | 1662.6 | 172.97 | yes |
| `w8a8` (W8A8 `__dp4a`) | fixed | 1747+106 | 374.3 MiB | 37.16 | 2.35 | 45.3% | 1241.7 | 173.37 | yes |
| `int4` (W4A32) | fixed | 1747+106 | 198.5 MiB | 34.45 | 2.34 | 44.8% | 2318.4 | 172.92 | yes |
| `mixed` (`w8a8`/`w4a8`) | fixed | 1747+106 | 283.1 MiB | 36.34 | 2.33 | 44.5% | 1125.5 | 174.22 | yes |
| `w4a8` (W4A8 `__dp4a`) | fixed | 1747+106 | 198.5 MiB | 37.33 | 2.33 | 44.5% | 1031.2 | 173.73 | yes |
| `w4a8 + kv4 + w1_host` | fixed | 1748+106 | 170.9 MiB | 37.50 | 2.33 | 44.7% | 1048.7 | 172.29 | yes |
| `int8` (W8A32) | natural | 1789+126 | 374.3 MiB | 36.63 | 2.35 | 45.3% | 1662.6 | 148.06 | yes |
| `w8a8` (W8A8 `__dp4a`) | natural | 1789+126 | 374.3 MiB | 38.01 | 2.35 | 45.3% | 1242.8 | 148.39 | yes |
| `int4` (W4A32) | natural | 1810+137 | 198.5 MiB | 36.20 | 2.34 | 44.8% | 2320.4 | 135.99 | yes |
| `mixed` (`w8a8`/`w4a8`) | natural | 1799+132 | 283.1 MiB | 37.89 | 2.33 | 44.5% | 1146.4 | 143.33 | yes |
| `w4a8` (W4A8 `__dp4a`) | natural | 1810+137 | 198.5 MiB | 39.86 | 2.33 | 44.5% | 1050.0 | 136.51 | yes |
| `w4a8 + kv4 + w1_host` | natural | 1815+140 | 170.9 MiB | 41.98 | 2.33 | 44.7% | 1029.6 | 133.34 | yes |
| `w4a8 + kv4 + w1_host + gm=32` | natural | 1823+144 | 170.9 MiB | 42.19 | 2.33 | 44.7% | 1052.4 | 128.55 | yes |

Independent `D.fold` Markov quantization check on `bf16` (natural pools, w=3, 5 short prompts):
- `bf16`: `33.04 tok/s`, `44.7%` acc, `dft_ms = 1812.1 ms`, `703.7 MiB` weights (`1749+107`).
- `bf16 + fold=int8`: `33.69 tok/s`, `45.0%` acc, `dft_ms = 1695.4 ms`, `657.9 MiB` weights (`1756+109`).
- `bf16 + fold=int4`: `33.12 tok/s`, `44.1%` acc, `dft_ms = 1780.7 ms`, `633.5 MiB` weights (`1758+111`).

CPU-resident dense drafting analysis: executing the 3 BF16 draft layers (`~500 MB`) on DDR4 (~23 GB/s) would take >10 ms/round plus synchronization vs `0.66 ms` on RTX 3060 in `w4a8` (360 GB/s DRAM). Full CPU drafting is therefore not justified; only `D.w1` (1-row lookup) benefits from host zero-copy placement.

## 3. Width=1 Short, Held-Out Short (6 Workloads), and Actual 16K Context (Width=7, 256 tok)

### 3.1 Short Width=1 (5 standard workloads) and Held-Out (6 workloads: intervals, replication, utf8, raft_lease, cpp_spsc, mvcc_vacuum)

| Workload | Config | `nv+mx` Slots | Median tok/s | Committed/rnd | Acc/Off | H2D (GB) | Peak VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short (5) w=1 | `bf16` | 1751+107 | 39.99 | 1.71 | 70.9% | 130.03 | 11903 |
| Short (5) w=1 | `w8a8 + kv8 + w1_host` | 1797+131 | 44.10 | 1.71 | 70.9% | 108.80 | 11779 |
| Short (5) w=1 | `mixed (att w8a8, mlp w4a8, fold w8a8) + kv8 + w1_host` | 1808+136 | 44.92 | 1.70 | 70.0% | 104.91 | 11777 |
| Short (5) w=1 | `w4a8 + kv4 + w1_host + gm=32` | 1825+144 | 43.54 | 1.71 | 70.6% | 97.26 | 11909 |
| Held-out (6) w=0 | `ordinary` (oracle) | 1864+165 | 50.34 | 1.00 | - | - | 11863 |
| Held-out (6) w=1 | `bf16` | 1751+107 | 39.33 | 1.68 | 68.2% | 149.48 | 11777 |
| Held-out (6) w=1 | `w8a8 + kv8 + w1_host` | 1797+131 | 43.28 | 1.67 | 67.5% | 125.21 | 11779 |
| Held-out (6) w=1 | `w4a8 + kv4 + w1_host` | 1817+140 | 44.70 | 1.67 | 67.1% | 117.14 | 11909 |
| Held-out (6) w=1 | `w4a8 + kv4 + w1_host + gm=32` | 1825+144 | 45.18 | 1.67 | 67.1% | 113.55 | 11909 |
| Held-out (6) w=3 | `bf16` | 1749+107 | 36.49 | 2.33 | 44.4% | 199.07 | 11909 |
| Held-out (6) w=3 | `w8a8 + kv8 + w1_host` | 1796+130 | 40.63 | 2.32 | 44.2% | 165.47 | 11779 |
| Held-out (6) w=3 | `mixed + kv8 + w1_host` | 1806+136 | 41.58 | 2.32 | 44.2% | 159.34 | 11777 |
| Held-out (6) w=3 | `w4a8 + kv4 + w1_host + gm=32` | 1823+144 | 41.87 | 2.31 | 43.6% | 151.35 | 11909 |

### 3.2 Actual 16K Context (`source_review`, 16,384 prompt tokens, width=7, 256 generated tokens)

| Config | Pool Mode | `nv+mx` Initial -> Final | Global KV | Prompt pp/s | Committed/rnd | Acc/Off | Draft ms | H2D (GB / MB per tok) | Hit Rate | Tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ordinary` (oracle) | natural | 1841+153 -> 1841+153 | 0 | 957.0 | 1.00 | - | - | - | - | 44.13 |
| `sequential` w=7 (oracle) | natural | 1742+103 | 68.0 MiB | 832.4 | 5.58 | 66.8% | 534.1 | - | - | 36.76 |
| `bf16` (ref) | natural | 1717+91 -> 1717+83 | 68.0 MiB | 821.7 | 5.33 | 62.8% | 463.5 | 77.56 (303.0 MB/t) | 85.32% | 36.74 |
| `bf16 + kv8` | natural | 1721+93 -> 1722+85 | 36.0 MiB | 824.5 | 5.33 | 62.8% | 463.8 | 76.41 (298.5 MB/t) | - | 36.94 |
| `bf16 + kv4 (wht)` | natural | 1723+94 -> 1723+87 | 20.0 MiB | 852.5 | 5.33 | 62.5% | 471.0 | 76.92 (300.5 MB/t) | - | 36.85 |
| `w8a8 + kv8 + w1_host` | fixed | 1709+87 | 36.0 MiB | 824.1 | 5.33 | 62.8% | 347.4 | 78.93 (308.3 MB/t) | - | 37.10 |
| `w4a8 + kv4 + w1_host` | fixed | 1715+90 | 20.0 MiB | 834.0 | 5.33 | 63.4% | 301.4 | 77.10 (301.2 MB/t) | - | 37.98 |
| `w8a8 + kv8 + w1_host` | natural | 1766+116 -> 1766+110 | 36.0 MiB | 889.1 | 5.33 | 62.8% | 346.3 | 65.45 (255.7 MB/t) | - | 40.50 |
| `mixed + kv8 + w1_host` | natural | 1778+121 | 36.0 MiB | 893.0 | 5.33 | 62.8% | 328.9 | 62.80 (245.3 MB/t) | - | 41.44 |
| `w4a8 + kv_bf16 + w1_host` | natural | 1781+123 | 68.0 MiB | 903.5 | 5.22 | 61.8% | 305.6 | 63.28 (247.2 MB/t) | - | 41.34 |
| `w4a8 + kv4 + w1_host` | natural | 1788+126 | 20.0 MiB | 903.3 | 5.33 | 63.4% | 301.4 | 60.35 (235.7 MB/t) | - | 42.66 |
| `w4a8 + kv4 + w1_host + gm=32` | natural | 1795+130 -> 1795+122 | 20.0 MiB | 915.3 | 5.33 | 63.4% | 300.3 | 58.53 (228.6 MB/t) | 89.37% | 43.26 |

At 16K context, recovering expert slots + faster `__dp4a` drafting increases `bel-server` committed throughput by **+6.52 tok/s (+17.7%)**, from `36.74` to **`43.26 tok/s`**, while raising prefill speed from `821.7` to `915.3 pp/s` (`+11.4%`) and shrinking expert-fetch PCIe traffic by **24.5%** (`77.56 -> 58.53 GB`).

## 4. CUPTI Component Breakdown and Acceptance Distributions

| Trace | `nv+mx` | Target Compute (ms/rnd) | Raw Xfer (ms/rnd) | Exposed PCIe (ms/rnd) | Draft Wall (ms/rnd) | Draft `tr_proj` | Draft `attn` | Draft `vocab` | Draft `fold` | Draft `misc+mk` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short w=1 `bf16` | 1750+106 | 33.34 | 14.09 | 2.83 | 5.86 | 2.87 | 0.08 | 2.53 | 0.29 | 0.08 |
| Short w=1 `w4a8+kv4+gm=32` | 1824+143 | 30.12 | 9.77 | 1.82 | 3.46 | 0.66 | 0.09 | 2.53 | 0.08 | 0.10 |
| Short w=3 `bf16` | 1748+106 | 41.35 | 26.96 | 15.23 | 6.50 | 2.87 | 0.08 | 2.55 | 0.86 | 0.12 |
| Short w=3 `w8a8` | 1786+126 | 38.97 | 22.94 | 13.55 | 4.40 | 1.16 | 0.08 | 2.55 | 0.46 | 0.13 |
| Short w=3 `mixed` | 1798+131 | 38.28 | 21.61 | 12.77 | 4.01 | 0.77 | 0.08 | 2.55 | 0.46 | 0.13 |
| Short w=3 `w4a8+kv4+gm=32` | 1822+143 | 36.66 | 18.66 | 11.40 | 3.69 | 0.66 | 0.09 | 2.55 | 0.25 | 0.13 |
| 16K w=7 `bf16` | 1717+82 | 83.99 | 75.43 | 56.02 | 8.98 | 2.87 | 1.31 | 2.58 | 2.01 | 0.19 |
| 16K w=7 `w4a8+kv4` | 1788+117 | 84.25 | 60.61 | 40.76 | 5.36 | 0.66 | 1.32 | 2.58 | 0.58 | 0.20 |
| 16K w=7 `w4a8+kv4+gm=32` | 1794+122 | 84.25 | 59.01 | 39.13 | 5.36 | 0.66 | 1.32 | 2.58 | 0.58 | 0.20 |

Accepted-prefix distributions and per-position acceptance rates:
- **Short w=1 (`bf16` vs `w4a8+kv4+gm=32`)**: prefix counts `[108, 263]` vs `[109, 262]`; `p1`: `263/371 (70.9%)` vs `262/371 (70.6%)`.
- **Short w=3 (`bf16` vs `w8a8` vs `w4a8+kv4+gm=32`)**:
  - `bf16`: prefix `[87, 76, 40, 69]`; `p1=185/272 (68.0%)`, `p2=109/185 (58.9%)`, `p3=69/108 (63.9%)`.
  - `w8a8`: prefix `[86, 73, 41, 70]`; `p1=184/270 (68.1%)`, `p2=111/184 (60.3%)`, `p3=70/110 (63.6%)`.
  - `w4a8+kv4+gm=32`: prefix `[90, 72, 41, 70]`; `p1=183/273 (67.0%)`, `p2=111/183 (60.7%)`, `p3=70/109 (64.2%)`.
- **16K w=7 (`bf16` vs `w4a8+kv4+gm=32`)**:
  - `bf16`: prefix `[5, 5, 6, 2, 5, 5, 0, 20]`; `p1..p7` = `89.6%, 88.4%, 86.5%, 93.8%, 83.3%, 80.0%, 100.0%` (`208/331 = 62.8%`).
  - `w4a8+kv4+gm=32`: prefix `[5, 6, 6, 1, 5, 4, 0, 21]`; `p1..p7` = `89.6%, 86.0%, 86.1%, 96.8%, 83.3%, 84.0%, 100.0%` (`208/328 = 63.4%`).

## 5. Correctness Audits and Non-Greedy Sampling Parity

- **Greedy exactness**: All 23 Batch 1 runs (5 short prompts), all 10 Batch 2 held-out runs (6 held-out prompts), and all 12 Batch 2 16K runs matched the BF16 and ordinary target SHA-256 outputs with zero token discrepancies.
- **Bit-exact verifier & transaction audits (`w4a8+kv4+host_bf16+gm=32`)**:
  - Short + held-out (11 prompts, width=3, 128 tok/prompt): `2,395` full vocabulary rows, `0` bit diffs, `0` argmax diffs, `0` route diffs across all 48 visits, `33` transaction prefix checks with `0` failures.
  - 16K (`source_review`, width=7, 512 tokens): `688` full vocabulary rows, `0` bit diffs, `0` argmax diffs, `0` route diffs across all 48 visits, `7` transaction prefix checks with `0` failures.
- **Non-greedy sampling (`temperature=0.8`, `seed=42`, 6 held-out prompts)**: `ordinary` (`48.28 tok/s`), `bf16` (`34.85 tok/s`), and `w4a8+kv4+host_bf16` (`39.27 tok/s`) emitted identical SHA-256 token streams on all 6 prompts using the validated sequential sampler fallback.
