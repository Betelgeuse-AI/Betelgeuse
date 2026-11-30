# Phase II.4D - Batched Predictive Expert Conveyor

Branch: `feat/dspark-predictive-conveyor`, base `5a774bfbd` (`feat/dspark-lowbit`).
All runs use `bel-server` on an RTX 3060 12 GB, CUDA SM86, i5-12400 with 16 GB single-channel DDR4.
No push. No new oracle training, MLA/CISA, activation quantisation, heterogeneous expert execution or
long-context sweep beyond 16K.

## Implementation

The single-token AVX-VNNI INT8 conveyor now runs inside native batched DSpark verification through
the unified Bel engine. The existing predictor files are used unchanged: `best_coda_tap01_i8.bin`
and `best_pre_tap6emb_i8.bin` (8.94 MiB combined for the tap0+1 / tap6 pair used by the final
measurements).

- `ink2_oracle.hpp` adds `OracleBatchIO` for T-row coda/pre taps, per-row routing IDs, two-stage
  prelude state, sequence counters and host-to-device plan slots. `ORACLE_PF_MAX` rises from 32 to
  128 and `ORACLE_BATCH_MAX` is 8.
- `ink2_oracle.cpp` adds shared-weight multi-row `forward_i2o2_batch()` and `build_plan_batch()`, so
  one INT8 weight load serves all verification rows. The worker threads are gated by `bench_busy`
  and woken with `cv.notify_all()` so standalone benchmarks do not spin forever.
- `ink2_engine.cu` adds mapped pinned `OracleBatchIO`, five GPU tap/pack kernels, coda taps at the
  recurrent `tap0+1` points, a two-stage prelude tap around drafting and vocabulary projection, and
  independent `ev_pre_start/ev_pre_done` timing.
- `commit_batch_routes(pos, used)` advances causal oracle history only for accepted rows. Rejected
  suffix rows never update oracle history, `E.cnt` routing history, target KV or recurrent state.
- Demand fetches keep priority: `k_cache_plan` marks active verifier slots with `active[]`, and
  `k_oracle_plan` skips any slot pinned in the current speculative generation. Original router IDs
  remain authoritative; predictions only change weight residency.

New opt-in controls: `INK2_ORACLE_MODE=coda|pre|both`, `INK2_ORACLE_PRE2`,
`INK2_ORACLE_TAU_PRE2`, `INK2_ORACLE_PIN_MX_TAU`, `INK2_ORACLE_MAX_PRE2_MB`,
`INK2_ORACLE_MAX_CODA_MX_MB`, `INK2_ORACLE_MAX_PRE_L`, `INK2_ORACLE_MAX_CNV_L` and
`INK2_ORACLE_MAX_CMX_L`. Batched defaults are `tau_pre=0.14`, `tau_coda_nv=0.35`,
`tau_coda_mx=0.24`, selective MX pinning at `p >= 0.28`, two fetch blocks and safe per-layer caps.

## Correctness

`bel-server` was rebuilt from the current branch with `cmake --build build --target bel-server`.
A fresh audit with `INK2_ORACLE=1 INK2_DSPARK_VERIFY=batched`, width 3 and 128 tokens reported:

```text
INK2_VERIFY_AUDIT rows=222 argmax_diff=0 bit_diff_rows=0 rmse=0 max_abs=0 min_diff_gap=inf
INK2_VERIFY_AUDIT_ROUTES 0:0 ... 47:0
INK2_VERIFY_TRANSACTION pos=28 tested_prefixes=3 failures=0 rewind_exact=1
```

The completed Batch A audits recorded in `ii4d_final` also passed:
- `audit_short_w3`: 11 short/held-out prompts, width 3, 128 tokens; all audit lines had zero
  argmax, bit and route differences.
- `audit_16k_w7`: `source_review`, 16K prompt, width 7, 256 tokens; 374 rows, zero argmax/bit/route
  differences, transaction `failures=0 rewind_exact=1` with seven prefixes tested.

All 11 short prompts and all three 16K workloads produced one identical SHA-256 token stream across
ordinary oracle decode, no-oracle low-bit DSpark, prelude-only, coda-only and combined configurations.
Ordinary decode was not changed: the short oracle-only median was 50.14 tok/s and the 16K median was
44.93 tok/s.

Expert-slot integrity follows from two code paths: verifier visits mark their live slots in
`active[]` and `k_cache_plan` refuses them as victims, while `k_oracle_plan` refuses any slot pinned
for the current speculative generation. Speculative fills also skip experts that are already
resident. No active slot is evicted or overwritten.

## Task 1: multi-row AVX-VNNI evaluator

Fresh `bench_task1` output on this host:

| Pair | T | Coda repeated GEMV | Coda shared warm | Speedup | Prelude repeated GEMV | Prelude shared warm | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A (8.94 MiB) | 1 | 25.4 us | 25.8 us | 0.98x | 20.0 us | 20.2 us | 0.99x |
| A (8.94 MiB) | 2 | 51.7 us | 42.2 us | 1.23x | 41.0 us | 34.3 us | 1.19x |
| A (8.94 MiB) | 4 | 103.0 us | 71.0 us | 1.45x | 80.5 us | 57.8 us | 1.39x |
| A (8.94 MiB) | 8 | 207.3 us | 158.2 us | 1.31x | 161.1 us | 123.0 us | 1.31x |
| B (10.06 MiB) | 8 | 377.3 us | 188.6 us | 2.00x | 369.4 us | 179.4 us | 2.06x |

Pair A PCIe 64 MB H2D: idle 23.00 GB/s, concurrent T=8 warm 22.98 GB/s with 140.4 us CPU work.
The predictor fits in L3 and adds negligible PCIe contention for Pair A. Pair B drops to 21.83 GB/s
(4.3%) and is therefore not used in the final configuration.

## Committed throughput

All configurations use `w4a8 + kv_int4 + host_bf16 W1`, folded Markov and the same VRAM budget.
Widths 1 and 3 use 11 short/held-out prompts x 128 tokens. Width 7 uses three coherent 16K prompts
x 256 tokens.

| Configuration | Short w=1 median | Short w=3 median | 16K median | source_review | doc_synthesis | code_audit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary + oracle | 50.14 | - | 44.93 | 44.27 | 44.93 | 46.73 |
| Low-bit DSpark, no batched oracle | 44.88 | 41.30 | 36.61 | 42.61 | 27.12 | 36.61 |
| Prelude only | 46.15 | 42.62 | 36.86 | 43.35 | 27.44 | 36.86 |
| Coda only | 48.40 | 45.54 | 39.18 | 46.05 | 29.87 | 39.18 |
| Combined conveyor | **50.32** | **46.98** | **39.46** | **46.94** | **30.44** | **39.46** |

The combined conveyor improves short w=1 by 12.1%, short w=3 by 13.8%, and 16K `source_review` by
10.2% over the no-oracle low-bit baseline. The 16K median is dominated by `doc_synthesis`, whose
lower acceptance rate leaves it below ordinary decode; the conveyor does not beat ordinary oracle
decode on that workload. Peak short w=3 throughput with the old stage-2 experiment was 47.54 tok/s
with a 32 MiB verifier graph margin, but that setting was not used for the controlled table.

## CUPTI critical path and PCIe accounting

Four-way `source_review`, 16K, width 7, 256 tokens. Values are ms per verification round.

| Configuration | Verify span | Compute union | Raw PCIe | Hidden PCIe | Exposed PCIe | Draft | Coda margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No oracle | 117.75 | 86.02 | 53.58 | 22.61 | 30.98 | 5.49 | - |
| Prelude only | 116.12 | 87.59 | 56.86 | 29.14 | 27.72 | 6.00 | - |
| Coda only | 110.50 | 84.01 | 63.76 | 38.13 | 25.63 | 5.49 | 12.81 |
| Combined | 108.22 | 84.51 | 66.93 | 44.05 | **22.87** | 6.04 | 12.41 |

Combined prefetch meets 47/48 coda deadlines and 47/47 prelude deadlines. Exposed PCIe drops 26.2%
from the no-oracle baseline; raw PCIe rises because speculative bytes are added, but 44.05 ms of
that traffic is hidden behind resident compute. Per-round predictor CPU time was 394 us for coda and
158 us for prelude in the combined run.

| Configuration | Prefetch MB | Useful MB | Wasted MB | Byte precision | Demand MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prelude only | 5,334.5 | 3,453.3 | 1,881.2 | 64.74% | 58,358.1 |
| Coda only | 19,806.8 | 11,549.8 | 8,257.0 | 58.31% | 49,624.1 |
| Combined | 25,248.7 | 15,091.9 | 10,156.8 | 59.77% | 47,329.3 |

The combined conveyor converts 59.77% of prefetched bytes into hits and reduces demand traffic from
53.58 GB to 47.33 GB. Expert residency stays at `1787 NV + 125 MX` slots across all four CUPTI
runs, so the gain is not caused by a larger resident pool.

## Reproduce

```sh
RO=<oracle-weight-dir>
MODEL=<checkpoint-dir>
DRAFT=<draft-checkpoint>/mtp.safetensors
E=tools/inkling2/benchmarks/dspark-predictive-conveyor/eval.py

export INK2_DSPARK_VERIFY=batched INK2_DRAFT_DTYPE=w4a8
export INK2_DRAFT_KV=int4 INK2_DRAFT_W1=host_bf16 INK2_DSPARK_MARKOV=folded
export INK2_ORACLE_CODA=$RO/best_coda_tap01_i8.bin
export INK2_ORACLE_PRE=$RO/best_pre_tap6emb_i8.bin

# Correctness: width 3, 11 short prompts, bit-exact and transaction audit.
INK2_ORACLE=1 INK2_VERIFY_AUDIT=1 INK2_VERIFY_CHECK_TRANSACTION=1 \
  python3 $E --model $MODEL --draft $DRAFT --width 3 --tokens 128 \
  --workload all_short --check-exact-audit --out out/audit_short_w3

# Four-way controlled comparison.
for mode in none pre coda both; do
  case $mode in none) ena=0 ;; *) ena=1 ;; esac
  INK2_ORACLE=$ena INK2_ORACLE_MODE=$mode \
    python3 $E --model $MODEL --draft $DRAFT --width 3 --tokens 128 \
    --workload all_short --out out/short_w3_$mode
done

# 16K width 7 with CUPTI trace.
INK2_ORACLE=1 INK2_ORACLE_MODE=both python3 $E --model $MODEL --draft $DRAFT \
  --width 7 --tokens 256 --workload long --trace libtrace.so --out out/cupti_16k_both
```

## Conclusion

The batched predictive conveyor is correct and gives a measurable end-to-end gain without changing
target math, routing, expert selection or the unified server. It does not reach the 50 tok/s target
on `source_review` at actual 16K context. Stop here: no new training, no heterogeneous execution and
no further phase work in this branch.
