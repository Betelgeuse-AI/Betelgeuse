# N39 — Project Multiplex: Consolidated Ledger

Native `NemoChonk-Nano-95B-A7B` DFlash2 speculative execution on RTX 3060 12 GiB SM86 (`MemoryMax=14G`, `MemorySwapMax=0`, exclusive GPU). Ordinary N38 decode remains intact as the canonical fallback.

## Milestone Summary

| Phase | Report | Commit | Headline Result |
|---|---|---|---|
| N39-A | [N39A_DFLASH_BRINGUP.md](N39A_DFLASH_BRINGUP.md) | `1b41c4453` | Native `DFlash2DraftModel` converter/quantizer (`bf16`/`q8_0`/`q4_k`/`q4_0`), post-block taps (`tap_mode=0` default); `draft_q4_k` = `604.76 MiB` CUDA0. |
| N39-B | [N39B_NATIVE_VERIFICATION.md](N39B_NATIVE_VERIFICATION.md) | `5677e289b` | `r=3` Householder `rs_replay`, batched DFlash2 verify, shared `BF16WIN` `output.weight`. Gate 0 (`BASINKV=0`, `w=8`): 128/128 exact, `3.47-4.01 tok/s`; `BF16WIN` `w=15`: `4.21-4.69 tok/s` (`228-241 MB/tok` SSD). |
| N39-C | [N39C_MULTIPLEX.md](N39C_MULTIPLEX.md) | `5e9449479` | Fused MT `BF16WIN` (`FUSED_MM_MAX=8`), restored `NB35` compact MT verify (`N35_MT=1`, `n35_grouped_mxfp4_kernel`, `packs=0` at `ub=16`), `MT_OVERLAP=1`, `LAZY_TAIL` (opt-in). `w=15` 4-domain agg `4.244 -> 5.085 tok/s` (`+19.8%`); `w=4` 256/256 exact; `w=2`/`w=4` non-SSD `idle_ms` **17-21% faster than ordinary**. |
| N39-D | [N39D_ADAPTIVE_SPEC.md](N39D_ADAPTIVE_SPEC.md) | `f3e5154d8` | Adaptive width controller `w=1..15` (`reuse_draft=false` default after `+4.1%` win over `reuse_draft=true`). `d1_adapt_r0` (`host=8192`): **`8.482 tok/s` agg** (`+66.8%` vs fixed `w=15`, `95.7%` of `d1_ord` `8.865`), **`9.969` (`after32: 12.549`) on `structured` — beats ordinary `9.908` (`10.559`)**; SSD `111.6 GB -> 91.3 GB` (`+3.96%` vs `ord`). |
| N39-E | [N39E_CONTINUUM_SPEC.md](N39E_CONTINUUM_SPEC.md) | (this commit) | Causal MT BasinKV (`zc` + `sub_zc_mt` union pin/load), tiled `QT=4` Indexer Infinity verify, `dummy_attn` MT fix, `n_keep_tail` fix, `nemo_idx_inf_topk` graph guard. Gate 1 (`4K`, `BASINKV=1`): **256/256 exact**, `e1_4k_bkv_adapt` beats `ord` on `structured` (`10.275` / `12.311` vs `10.253` / `10.828`). `128K` `ord` baseline passed (`4.645 tok/s`); Continuum speculative restore blocked on `rs_replay` vs `recurrent_v1` schema mismatch. |

## Progression Across Matched Benchmarks (`draft_q4_k.gguf`, `n_gen=64`)

| Milestone / Config | `host` MiB | `code` (a32) | `reasoning` (a32) | `prose` (a32) | `structured` (a32) | Agg tok/s | Decode SSD MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| N39-B `w=15` (`c1_w15_tap0`) | 10,240 | 4.16 (4.98) | 4.54 (7.31) | 3.63 (3.50) | 4.86 (5.23) | 4.244 | ~110,900 |
| N39-C `N35_MT=1` `w=15` (`c2_n35mt_w15`) | 10,240 | 4.69 (5.99) | 5.24 (8.90) | 4.22 (4.20) | 5.69 (6.62) | 4.897 | 110,870 |
| N39-C `+FUSED_MM_MAX=8` `w=15` (`c7_w15_fm8`) | 10,240 | 4.87 (6.19) | 5.50 (8.91) | 4.40 (4.41) | 5.81 (6.86) | 5.085 | 111,602 |
| N39-C `w=4` `ub=16` `packs=0` (`c7_w4_ub16`) | 8,192 | 7.75 (8.19) | 7.21 (9.89) | 6.67 (5.36) | 8.79 (9.13) | 7.525 | 101,300 |
| N39-D adaptive `reuse=0` (`d1_adapt_r0`) | 8,192 | 8.64 (9.36) | 8.05 (11.08) | 7.63 (8.55) | **9.97 (12.55)** | **8.482** | **91,300** |
| Ordinary fallback (`d1_ord`) | 8,192 | 8.64 (9.17) | 8.29 (10.48) | 8.79 (8.78) | 9.91 (10.56) | **8.865** | 87,821 |
| N39-E `4K` `BASINKV=1` `ord` (`e1_4k_bkv_ord`) | 8,192 | 9.91 (10.34) | - | - | 10.25 (10.83) | - | - |
| N39-E `4K` `BASINKV=1` `adapt` (`e1_4k_bkv_adapt`) | 8,192 | 9.17 (9.57) | - | - | **10.28 (12.31)** | - | - |

## Core Physics Findings

1. **SSD bandwidth, not GPU compute, gates cold/semi-warm speculation**: On `code` (`c3_sweep_w*`), `w=2` and `w=4` already beat ordinary decode's non-SSD time by `17-21%` (`5.36 s` / `5.65 s` vs `6.80 s`), but extra rejected-suffix SSD reads at `~1.63 GB/s` erase that lead unless verification width is capped or adaptive.
2. **Adaptive width closes the gap**: `d1_adapt_r0` cut decode SSD traffic from `111.6 GB` (`w=15`) down to `91.3 GB` (`+3.96%` above ordinary), raising aggregate throughput `66.8%` over fixed `w=15` and beating ordinary on `structured` and `after32` across `code`, `reasoning`, and `structured`.
3. **Trained block size 16 is sufficient**: Acceptance past position 6 is `0.000` on `code`, `prose`, and `structured`, and `<= 0.10` past position 10 on `fib`. Shrinking the draft block dynamically (cutting `draft_ms` from `30-39 ms` at `n_max=15` toward `12-14 ms` at `n_max=4`) is the next biggest short-context win.
4. **Observed greedy flips are near-tie FP differences**: Proven via `LAZY_TAIL_BUDGET=0` (`reasoning@11` matched `ord` at `B=5` and `B=16 cuBLAS`, flipped at `B=16 fused`; `code@46` and `structured@8` flipped across batch kernels). `c2_n35mt_w4`, `c4_mto_w4`, and `e1_4k_bkv_{w4,adapt}` all matched ordinary 100% exactly.

## Open Blockers & Next Steps (for next session)

1. Handle `n_rs_seq == 0` `recurrent_v1` Continuum blobs during `rs_replay=true` restore (`src/llama-memory-recurrent.cpp` / `src/llama-continuum.cpp`), then execute the matched `32K..1M` Continuum ladder via `~/bench/n39/n39e_continuum.py`.
2. Add optional `dflash2_kv_v1` Continuum artifact (`64 MiB` SWA tail + `1.0 GiB` Q4_0 layer 4 at 1M) so long-context drafting has target history without re-prefill.
3. Implement dynamic draft horizon in `dflash2_adaptive_cost` to cut `draft_ms` from `30-39 ms` to `~12 ms`.
4. Optimize `n35_grouped_mxfp4_kernel` (`UP` 8 lanes/row instead of 24/32 active, `cnt==1` fast path, single-pass `group_ids` across `UP`/`DOWN`).
5. Validate stochastic sampling acceptance semantics (greedy-only for now; ordinary fallback preserved).
6. Keep disk free (`34 GiB` available on `/home`); `~/bench/n39/` holds `draft_{bf16,q8_0,q4_k,q4_0}.gguf` (`~4.16 GB`) and run logs.
