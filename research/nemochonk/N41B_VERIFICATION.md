# N41-B verification audit (resume from `a8dffca24`)

Time-boxed verification pass following [N41-B](N41B_EXECUTION_OVERHAUL.md) (`a8dffca24`), executed under `MemoryMax=14G`, `MemorySwapMax=0`, and both GPU locks (`~/bench/n41-gpu.lock`, `/tmp/betelgeuse-gpu.lock`). Hardware: RTX 3060 12 GiB SM86, i5-12400, 16 GB DDR4, Foxin 512 GB NVMe. Concurrent N39/unrelated dirty files in the working tree were left untouched.

## Timing and quota checkpoints

- Start: `2026-12-30T22:46:15+05:30`; hard 20-minute deadline: `23:06:15+05:30`.
- `agy usage` at start: Gemini Models Weekly Remaining `20%` (reset `2027-01-03 13:16 IST`), Five Hour Remaining `73%` (reset `2026-12-31 01:20 IST`, well above 10% floor).
- Deadline hit at `23:16:12+05:30` (after `canon` live run + `ext256` + `retrieve` timeout and turn latency); `shfl`, `idx`, `both` live re-runs and remaining P2 checks were stopped without launching further GPU jobs.

## P0. Resident throughput verification

All resident numbers below are **zero-miss 4K resident control** measurements (restoring `nemo_4k_analysis_v1`, `gpu=5760` = `1,806` expert slots, `SCHED_MODE=6`, `IDX_S2_BITS=16`, `NB35_GROUPS=0`, `expert_mode=empty` on `j0` then `preserve` on `j1..j5` for `6,6,6,6,6,6` tokens, `dig=86446575672cf593`, IDs `[38545, 1093, 12738, 41631, 21983, 1032]`). **They are NOT ordinary SSD-backed decode throughput.**

### Live reproduction (this session) vs existing N41-B artifacts

| Config | Source | `ALL25` mean (tok/s) | `NF20` steady-state (tok/s) | `NF20` median (tok/s) | `NF20` p10 (tok/s) | `F5` mean (ms) | Status |
|---|---|---:|---:|---:|---:|---:|---|
| `canon` | **Live** (`host=3072`) | `33.536 ms` (`29.819`) | **`31.195 ms` (`32.056`)** | `31.027 ms` (`32.230`) | `31.111` | `42.897` | **Reproduced** (vs `31.819`) |
| `canon` (`r4_base`) | Artifact re-parse (`host=12288`) | `36.268 ms` (`27.573`) | `31.428 ms` (`31.819`) | `31.212 ms` (`32.039`) | - | `55.626` | Verified in logs |
| `shfl` (`r4_shfl`) | Artifact re-parse (`host=12288`) | `35.910 ms` (`27.848`) | `31.007 ms` (`32.251`) | `30.852 ms` (`32.413`) | - | `55.519` | Not live-re-run (deadline) |
| `idx` (`r4_idx`) | Artifact re-parse (`host=12288`) | `32.196 ms` (`31.060`) | `29.977 ms` (`33.359`) | - | - | `41.073` | Not live-re-run (deadline) |
| `both` (`r4_both`) | Artifact re-parse (`host=12288`) | `32.044 ms` (`31.207`) | `29.775 ms` (`33.585`) | `29.540 ms` (`33.852`) | - | `41.121` | Not live-re-run (deadline) |

Note on `canon` live `ALL25` stats: median `31.290 ms` (`31.959 tok/s`), p10 `23.486 tok/s`; `F5` median `42.947 ms` (`23.284 tok/s`), p10 `22.758 tok/s`.

### Zero-miss and execution checks

- **Expert SSD misses during resident interval**: live `canon` `prof` verified **`hits=280/280, misses=0, host_hits=0`** on all 30 tokens across `j1..j5` (`toks[7..36]`), and `/proc/<pid>/io read_bytes` (`cnt4`) was `0` on all 5 preserved runs (`j4` saw `8,212,480 B` on system-wide NVMe stat `cnt1` while process `cnt4=0`). Note: existing `r4_shfl` artifacts had non-zero `cnt1` (`1.37-7.18 MB`) across `j1..j5`, while `fluxaeros-expert[teardown]` recorded `completed=1415` (`1416` for `r4_both`) and `host_hits=0` over the whole process lifetime (`j0..j5`).
- **Extended 128-256 token resident attempt (`canon`, `n=256`, `expert_mode=preserve`)**: `wall=37.55s`, `mean=147.24 ms/tok` (`6.792 tok/s`), `first_nvme_gt0_idx=1`, `total_nvme_mb=51,070.73 MB` (throttled by `host=3072`). Per-token `prof` confirms `tok[36]` had `hits=280, misses=0`, and `tok[37]` immediately jumped to `hits=141, misses=139`. **Longest valid contiguous zero-miss interval on `gpu=5760` (`1,806` slots) is 6 tokens** (the replayed preserved sequence); generating new tokens beyond 6 immediately exceeds GPU slot capacity.
- **Attention and recurrent layers**: verified from existing `t4_d0`/`t4_d1`/`t4_shfl`/`t4_all`/`r4_*` teardown logs (live `canon` `server.log` teardown lines were not printed before timeout/cleanup):
  - All 8 MQA attention layers (`3,7,12,17,22,27,32,36`) executed on every step: `idx-exact` `gx_calls=0, canon_calls=504` (`t4_d0`) and `gx_calls=504, canon_calls=0` (`t4_d1`), `63` per layer; `idx-app` `520` (`65` per layer, incl. 2 init passes); `fb=0` in all runs (`t4_*` and `r4_*`).
  - No attention bypass or shortened computation observed. Existing `r4_*` teardown confirms `q=40, app=40, fb=0` across all 4 arms, with `idx-infinity` `op_ms` dropping `12.4 -> 2.5 ms` (`r4_idx`) and `2.4 ms` (`r4_both`).
  - Live `canon` generated `6/6` matching tokens with `dig=86446575672cf593` and `hits=280` (`28` routed layers x `10` authoritative experts/token) on every resident token; recurrent layers were unmodified.

## P1. Numerical quality audit (existing 64-token teacher-forced captures)

Computed offline in float64 against `bteach` (`64 x 262144` FP32 logits, `t0.i32`, `MCT1` `1,820` records = `18,200` routed expert slots, `att`/`att_idx.bin` `504` queries). Sanity check: `argmax(bteach.logits[0..4]) == bteach.ids[0..4] == [38545, 1093, 12738, 41631, 21983]`. Provisional engineering target: mean forward `KL(ref || cand) < 0.0012` nats (not a sufficient quality guarantee).

### Logit divergence, cross-entropy, perplexity, and top-k agreement

| Run vs `bteach` | KL mean | KL median | KL p95 | KL p99 | KL max | CE diff (nats) | PPL diff | Top-1 | Top-5 exact | Top-5 overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `t4_stream` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `+0.000e+00` | `+0.000e+00` | `64/64` | `64/64` | `1.0000` |
| `t4_d0` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `+0.000e+00` | `+0.000e+00` | `64/64` | `64/64` | `1.0000` |
| `t4_d1` / `t4_idx` | `2.219e-05` | `4.147e-09` | `2.452e-06` | `5.965e-04` | `9.638e-04` | `-5.843e-04` | `-6.173e-04` | `64/64` | `89.06%` | `0.9781` |
| `t4_shfl` | `2.772e-05` | `1.048e-08` | `3.814e-05` | `7.133e-04` | `1.235e-03` | `-7.019e-04` | `-7.415e-04` | `64/64` | `85.94%` | `0.9719` |
| `t4_all` | `4.182e-05` | `8.874e-09` | `1.867e-05` | `1.081e-03` | `1.370e-03` | `+7.848e-04` | `+8.297e-04` | `64/64` | `89.06%` | `0.9781` |

Reference (`bteach`): `CE=0.055277 nats`, `PPL=1.056833`. Note: `t4_d1` tok 2 raw float64 KL printed `-6.639e-17` due to floating-point cancellation near zero.

### Initial FP noise vs routing-induced divergence

| Run | Pre-divergence tokens | Pre-div KL mean / max | First `max|d| > 1e-3` | Post-divergence KL mean / med / p95 / max |
|---|---|---|---|---|
| `t4_d1` / `t4_idx` | `0..2` (`max|d|`: `0, 1.0e-5, 1.5e-5`) | `4.129e-16` / `1.305e-15` | tok `3` (`0.1133`) | `2.328e-05` / `4.812e-09` / `2.697e-06` / `9.638e-04` |
| `t4_shfl` | `0..2` (`max|d|`: `0, 1.5e-5, 1.2e-5`) | `3.823e-16` / `8.760e-16` | tok `3` (`0.1780`) | `2.909e-05` / `1.258e-08` / `4.431e-05` / `1.235e-03` |
| `t4_all` | `0` (`max|d|=0`) | `0.000e+00` / `0.000e+00` | tok `1` (`0.0552`, rec 19) | `4.249e-05` / `9.368e-09` / `1.973e-05` / `1.370e-03` |

All three non-canonical arms stay at ~`1e-16` KL (~`1e-5` max logit diff) until a near-tie expert swap triggers downstream divergence, and even post-divergence mean KL remains `29x-54x` below the `0.0012` nats target.

### Expert selection changes (`MCT1`, 1,820 records, 18,200 slots)

| Run vs `bteach` | Ordered-diff records | Set-diff records | Changed expert slots | First order swap | First set swap |
|---|---:|---:|---:|---|---|
| `t4_stream` | `0` (`0.00%`) | `0` (`0.00%`) | `0/18200` (`0.000%`) | - | - |
| `t4_d0` | `0` (`0.00%`) | `0` (`0.00%`) | `0/18200` (`0.000%`) | - | - |
| `t4_d1` / `t4_idx` | `291` (`15.99%`) | `89` (`4.89%`) | `98/18200` (`0.538%`) | rec `133` (tok ~4 L29: `73,255,322 -> 322,73,255`) | rec `273` (tok ~9 L29: `-492 +210`) |
| `t4_shfl` | `484` (`26.59%`) | `162` (`8.90%`) | `194/18200` (`1.066%`) | rec `19` (tok ~0 L27: `347,245 -> 245,347`) | rec `132` (tok ~4 L28: `-57 +430`) |
| `t4_all` | `454` (`24.95%`) | `138` (`7.58%`) | `148/18200` (`0.813%`) | rec `19` (tok ~0 L27: `347,245 -> 245,347`) | rec `132` (tok ~4 L28: `-57 +430`) |

Router margins at changed selections could not be computed because `MCT1` records store `(layer, n_used, n_ids, ids[])` without router scores.

### Attention selection set and ordering differences (`504` queries)

- `t4_stream` vs `bteach` (`att`): `0 / 1,032,192` int32 diffs (byte-exact).
- `t4_d1` vs `t4_d0` (`att_idx.bin`):
  - Tokens `0` and `1` (16/16 queries, all 8 layers): `set_diff=0`, `max_rank_disp=1`, `ord_diff` `4..24` (distance-1 swaps between midpoint-ordered Stage-2 and IEEE F16 score order).
  - Full 504 queries (post-routing-divergence): `set_diff==0` on `250/504` (`49.6%`), `mean_set_diff=2.30/2048` (`0.11%`), `max_set_diff=35/2048` (`1.71%`), `ord_diffs=504/504`, `mean_ord_diff=910.1/2048`. (Clarifies [N41-B](N41B_EXECUTION_OVERHAUL.md), which reported `set_diff=0, max_disp=1` specifically on tokens `0` and `1`.)
- `t4_shfl` vs `bteach` (`att`):
  - Tokens `0` and `1`: `set_diff=0` on 16/16 queries, `ord_diff` `0..8`.
  - Full 504 queries: `set_diff==0` on `196/504` (`38.9%`), `mean_set_diff=5.51/2048` (`0.27%`), `max_set_diff=128/2048` (`6.25%`).

## P2. Quick functional quality checks (unfinished)

- `n09_tasks.py` `retrieve` (242-line cold prompt, `cache_prompt=False`) timed out at `60s` on `canon` under `host=3072`.
- Remaining tasks (`spanish`, `order`, `number`, `python`) on `canon` and all P2 tasks on `both` were skipped because the 20-minute deadline elapsed.

## P3. Verdict

1. **Is `31.819 tok/s` reproducible?** **Yes (for 4K zero-miss resident replay, NOT ordinary SSD decode).** Live `canon` measured `NF20 = 31.195 ms` (`32.056 tok/s`, median `32.230`, p10 `31.111`), `ALL25 = 33.536 ms` (`29.819 tok/s`), with `0` misses and `0` host hits on all 30 tokens of `j1..j5` (`dig=86446575672cf593`).
2. **Is `33.585 tok/s` reproducible?** **Unverified live in this session; artifact-consistent only.** Existing `r4_both` logs reproduce `NF20 = 29.775 ms` (`33.585 tok/s`, median `33.852`) and `ALL25 = 32.044 ms` (`31.207 tok/s`), but live re-runs of `shfl`, `idx`, and `both` were stopped at the 20-minute deadline.
3. **Is attention fully operational?** **Yes based on verified teardown counters and dumps.** All 8 MQA layers (`3,7,12,17,22,27,32,36`) executed `63/63` decode queries (`504` total, `fb=0`) across `t4_d0`/`t4_d1`/`t4_shfl`/`t4_all` and `40/40` (`fb=0`) across `r4_*`; no attention bypass occurred.
4. **Is the GPU indexer quality drift acceptable based on measured evidence?** **Provisional yes (keep opt-in).** On the 64-token 4K teacher-forced audit, `t4_d1`/`t4_idx` achieves mean KL `2.219e-05` nats (`54x` below `0.0012`), max KL `9.638e-04`, `64/64` top-1 agreement, `CE diff = -5.843e-04`, `0.538%` changed expert slots, and pre-divergence `set_diff=0, max_disp=1` on tokens `0..1`. Keep opt-in when bit-exact midpoint ordering vs Stage 2 is required.
5. **Is BF16 shuffle quality drift acceptable?** **Provisional yes (keep opt-in).** `t4_shfl` achieves mean KL `2.772e-05` nats (`43x` below `0.0012`), max KL `1.235e-03` (single token slightly above `0.0012`), `64/64` top-1 agreement, `CE diff = -7.019e-04`, and `1.066%` changed expert slots.
6. **Can both optimisations safely be retained together?** **Provisional yes as opt-in flags, NOT yet promoted to default without functional checks.** `t4_all` achieves mean KL `4.182e-05` nats (`29x` below `0.0012`), max KL `1.370e-03`, `64/64` top-1 agreement, `CE diff = +7.848e-04`, and `0.813%` changed expert slots (smaller than `t4_shfl` alone). Comprehensive quality equivalence is NOT claimed from a single 64-token 4K teacher-forced trace.
7. **What remains unverified?**
   - Live re-runs of `shfl`, `idx`, and `both` resident controls (`r4_*` numbers were re-parsed from existing artifacts only).
   - Zero-miss resident intervals beyond 6 tokens (not feasible for `128-256` fresh tokens inside `1,806` GPU slots on RTX 3060 12 GiB).
   - Router margins at changed expert selections (`MCT1` does not store router scores).
   - P2 functional checks (`retrieve` timed out at `host=3072`; `spanish`, `order`, `number`, `python` skipped at deadline).
   - Multi-domain/long-context (>64 tok, 64K-1M, multi-turn) numerical quality audits; these results are a limited smoke check, not comprehensive equivalence.
