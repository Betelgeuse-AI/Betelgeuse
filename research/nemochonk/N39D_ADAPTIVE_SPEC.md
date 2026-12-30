# N39-D: Adaptive DFlash2 Speculative Length Control

Base: N39-C, local `main`, RTX 3060 12 GiB SM86, `MemoryMax=14G`, `MemorySwapMax=0`, `gpu=4608 MiB`, `host=8192 MiB` (OOM-safe across concurrent desktop memory usage), `draft_q4_k.gguf`.

## Summary

Adapted `dflash2_adaptive_cost` (`tools/server/server-context.cpp`) for NemoChonk DFlash2 (`is_nemo = (target_arch == "nemochonk")`), leaving the Qwen4 path untouched:
- Widened width tracking/selection from `0..7` to `0..15` (`cand_widths={1,2,3,4,6,8,12,15}` via `BEL_DFLASH2_CAND_WIDTHS`, `probe_every=8` via `BEL_DFLASH2_PROBE_EVERY`).
- Added wide `[15, 2500] ms` EWMA (`alpha=0.25`) initialized from measured NemoChonk latencies (`rem_init[0..15]`) and blended per-position survival probability (`0.55 * conf + 0.45 * emp`, `0.90` round decay).
- Added opt-in chunked draft reuse (`BEL_DFLASH2_REUSE_DRAFT`): caches `draft[w_pick+1..]` with `anchor=draft[w_pick]`, cleared on any partial accept (`n_accepted < n_draft`), skipping `draft()` when the target bonus token matches `anchor`.
- Added `n39-acc` per-position acceptance logging and sparse `widths=[w:count,...]` reporting.

## Matched Evaluation (`gpu=4608, host=8192, BF16WIN=1, N35_MT=1, MT_OVERLAP=1, n_gen=64`, `~/bench/n39/d1_*/`, `c7_*/`)

### 4-Domain Throughput & Acceptance

| Config | `code` (a32) | `reasoning` (a32) | `prose` (a32) | `structured` (a32) | Agg tok/s | `tot_ms` | `acc / gen` | Decode SSD MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `d1_ord` (`w=0`) | 8.637 (9.173) | 8.288 (10.484) | **8.786** (8.782) | 9.908 (10.559) | **8.865** | 28,425.2 | - | 87,821 |
| `c7_w4_ub16` (fixed `w=4`, `packs=0`) | 7.749 (8.186) | 7.207 (9.886) | 6.666 (5.361) | 8.791 (9.128) | 7.525 | 33,489.6 | 161/340 (47.4%) | 101,300 |
| `d1_adapt_r1` (`cap=15`, `reuse=1`) | 8.428 (8.768) | 7.897 (11.252) | 7.868 (8.315) | 8.448 (8.599) | 8.149 | 30,922.7 | 125/173 (72.3%) | 92,272 |
| `d1_adapt_cap8` (`cap=8`, `reuse=1`) | 8.307 (9.860) | 7.437 (9.658) | 8.043 (8.817) | 9.460 (9.724) | 8.249 | 30,547.7 | 127/184 (69.0%) | 92,330 |
| **`d1_adapt_r0`** (`cap=15`, `reuse=0`) | 8.636 (**9.364**) | 8.045 (**11.075**) | 7.625 (8.550) | **9.969 (12.549)** | **8.482** | **29,710.6** | **146/188 (77.7%)** | **91,300** |

Note: Exact greedy parity vs `d1_ord`:
- `d1_adapt_r0`: `prose` 64/64 exact, `structured` 64/64 exact, `code` `diff@46`, `reasoning` `diff@11`.
- `d1_adapt_r1`: `code` 64/64 exact, `prose` 64/64 exact, `structured` 64/64 exact, `reasoning` `diff@11`.
- Compared with N39-C fixed `w=15` (`c7_w15_fm8`, `5.085 tok/s`, even with larger `host=10240`), `d1_adapt_r0` is **`+66.8%` faster** and cuts decode SSD traffic from `111,602 MB` down to `91,300 MB` (only **`+3.96%`** above ordinary `d1_ord`!).

### `d1_adapt_r0` Width Histograms & Per-Position Acceptance

| Domain | `rounds` (spec / tot) | `widths` | `pre_fb / post_fb` | `draft_ms` | `rem_ms` | `mean` | `pos` acceptance |
|---|---|---|---|---:|---:|---:|---|
| `code` | 14 / 28 | `[0:14, 1:1, 2:8, 3:2, 4:1, 6:2]` | 6 / 8 | 29.53 | 231.01 | 3.429 | `[0.929, 0.786, 0.286, 0.214, 0.143, 0.071, 0...]` |
| `reasoning` | 18 / 20 | `[0:2, 1:3, 2:1, 3:13, 8:1]` | 0 / 2 | 39.05 | 352.26 | 3.389 | `[0.889, 0.667, 0.556, 0.056, 0.056, 0.056, 0.056, 0.056, 0...]` |
| `prose` | 16 / 34 | `[0:18, 3:15, 6:1]` | 6 / 12 | 30.89 | 212.10 | 2.750 | `[0.812, 0.625, 0.312, 0...]` |
| `structured` | 12 / 21 | `[0:9, 3:10, 8:2]` | 1 / 8 | 34.86 | 266.10 | 4.417 | `[1.000, 1.000, 0.833, 0.167, 0.167, 0.167, 0.083, 0...]` |

### High-Acceptance `fib` (`gpu=4608, host=8192, n_gen=64`, cold / warm)

| Config | Cold tok/s (MB/tok) | Warm tok/s (MB/tok) | `acc/gen` | Exact vs `ord` |
|---|---:|---:|---:|---|
| `c7_fib_w0` (`ord`) | **8.394** (140.05) | **9.803** (114.12) | - | ref (`60503b39bba70912`) |
| `c7_fib_w4` | 7.694 (173.74) | 9.327 (136.63) | 43/73 | `diff@29` |
| `c7_fib_w8` | 6.744 (187.17) | 7.945 (153.13) | 48/114 | **YES** |
| `c7_fib_w15` | 5.111 (252.32) | 5.925 (217.59) | 48/194 | **YES** |
| `d1_adapt_fib` (`reuse=1`) | **8.004** (149.92) | **9.136** (125.86) | 33/42 (cold), 38/50 (warm) | **YES** |

## Findings

1. **Draft reuse (`REUSE_DRAFT=1`) underperformed fresh drafting (`REUSE_DRAFT=0`)**: `d1_adapt_r1` (`8.149 tok/s`, `72.3%` acc) fell `4.1%` behind `d1_adapt_r0` (`8.482 tok/s`, `77.7%` acc). Stale tails triggered weaker survival on `code` (`mean=2.882` vs `3.429`) and drove `prose` into `42/47` fallback rounds (`draft_n=19`). Fresh drafting (`BEL_DFLASH2_REUSE_DRAFT=0`) should be preferred for NemoChonk.
2. **Fixed `n_max=15` inflates `draft_ms`**: At `n_max=15`, `draft()` runs all 16 draft tokens even when the controller verifies `w=3`, costing `29.5-39.1 ms/round` (~13% of round time) vs `22.6-26.0 ms` at `n_max=8` (`d1_adapt_cap8`) and `12.2-13.6 ms` at `w=2..4`. Dynamic draft horizon (shrinking the draft block when empirical survival past position 4 is near zero) is the clearest remaining N39-D win.
3. **Full-block acceptance (`w=15`)**: Across all `w=15` runs (`c7_w15_fm8`, `c7_fib_w15`), acceptance past position 10 never exceeded `0.10` (`code`/`prose`/`structured` hit `0.000` by position 6). Expanding beyond the trained block size of 16 is not justified.
