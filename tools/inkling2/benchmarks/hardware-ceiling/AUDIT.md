# Phase II.6 hardware ceiling audit

**70 committed tok/s is a plausible engineering target for an optional compressed ordinary-decoding profile. It is unproven on this GPU.** The current native ordinary schedule would have to read fewer bytes than it streams today, before allowing time for attention, arithmetic or launch gaps. Exact speculation can approach 70 on a receptive workload with near-resident experts and better verification kernels. The measured acceptance and compute costs rule out that result as a general expectation for current DSpark. The most promising route is to prototype bandwidth-efficient W8A16 dense projections and a separately selectable compact vocabulary head, then spend some of the freed VRAM on the expert cache. Keep the native reference for accuracy and performance comparisons.

Base `48b6c150a`, RTX 3060 12 GiB SM86 with 28 SMs, 360 GB/s peak, i5-12400, 16 GiB single-channel DDR4. The prior measured host-bandwidth and expert H2D figures were 19.27 and about 23 GB/s respectively. All throughput below comes from `bel-server`. Isolated kernel timings and counterfactuals are identified separately. The throughput budget at 70 is 14.2857 ms per committed token.

## A. Matched decode measurements

Fresh CUDA Activity runs use the unchanged server, automatic VRAM budget with 0 MiB reserve, one slot, five engine threads, i8r target KV and a 16,896-position allocation. The coherent requests use 128 generated tokens, greedy sampling, and the archived prompts for all three actual 16,384-token contexts. The speculative modes use W4A8 drafting, INT4 DraftKV, host BF16 W1, folded Markov, and the original two oracle files except for the no-oracle control. Proposal-stream captures are separate runs with a diagnostic library. Output-token hashes matched ordinary decode across the matched requests. Short rates here are separate CUPTI runs and should not be substituted for the earlier untraced 11-prompt medians.

The profile groups GPU events into complete 48-router windows and excludes each request's first round. Categories use interval unions. Exposed fetch is the union of compute and fetch minus compute; raw fetch counts the union of demand and prediction copy kernels. It can be hidden behind GPU work while still slowing that work. The uncovered interval includes CPU scheduling, synchronisation, CUDA copies outside this kernel-only capture and device gaps. It is a residual, not measured CPU busy time. CPU oracle figures come from the server's worker timers and overlap the GPU. Commit GPU timing includes explicitly identified kernels, and the remaining inter-round kernels are retained in the total. Ordinary times are per decoded step. For DSpark, divide per-round rows by committed/round for per-committed-token costs. Throughput uses API wall time, which includes boundary handling and the first emitted token.

| Mode | Workload | Committed/round | tok/s | Wall ms/token | Wall ms/round | Compute | Raw fetch | Exposed fetch | Uncovered |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ordinary | rate_limiter | 1.00 | 47.09 | 21.24 | 21.24 | 19.08 | 5.62 | 1.31 | 0.71 |
| ordinary | directed_cycle | 1.00 | 46.13 | 21.68 | 21.68 | 19.24 | 6.46 | 1.57 | 0.72 |
| ordinary | source_review | 1.00 | 38.18 | 26.19 | 26.19 | 21.70 | 9.84 | 3.51 | 0.90 |
| ordinary | doc_synthesis | 1.00 | 39.92 | 25.05 | 25.05 | 21.02 | 8.85 | 2.79 | 1.08 |
| ordinary | code_audit | 1.00 | 45.13 | 22.16 | 22.16 | 20.05 | 5.45 | 1.28 | 0.75 |
| w1 | rate_limiter | 1.59 | 46.59 | 21.46 | 34.08 | 30.81 | 12.51 | 1.43 | 1.40 |
| w1 | directed_cycle | 1.66 | 48.23 | 20.73 | 34.64 | 31.11 | 13.99 | 1.97 | 1.05 |
| w1 | source_review | 1.91 | 43.82 | 22.82 | 43.91 | 39.39 | 24.77 | 3.02 | 1.06 |
| w1 | doc_synthesis | 1.84 | 44.05 | 22.70 | 41.78 | 38.33 | 21.92 | 2.01 | 1.19 |
| w1 | code_audit | 1.83 | 47.73 | 20.95 | 38.57 | 35.12 | 14.39 | 1.53 | 1.44 |
| w3 | rate_limiter | 2.02 | 40.65 | 24.60 | 49.59 | 39.40 | 23.30 | 7.81 | 1.58 |
| w3 | directed_cycle | 2.10 | 42.29 | 23.65 | 50.05 | 39.94 | 25.17 | 8.20 | 1.15 |
| w3 | source_review | 3.63 | 54.81 | 18.24 | 66.20 | 51.97 | 44.73 | 12.96 | 1.42 |
| w3 | doc_synthesis | 2.76 | 40.78 | 24.52 | 67.70 | 50.92 | 43.11 | 14.16 | 1.84 |
| w3 | code_audit | 2.93 | 51.73 | 19.33 | 57.09 | 46.16 | 26.41 | 7.73 | 1.95 |
| w7 | rate_limiter | 2.05 | 23.22 | 43.06 | 88.21 | 77.72 | 43.43 | 7.72 | 1.61 |
| w7 | directed_cycle | 2.25 | 25.90 | 38.61 | 87.55 | 77.42 | 42.48 | 7.77 | 1.38 |
| w7 | source_review | 5.48 | 45.24 | 22.10 | 122.04 | 90.21 | 73.42 | 29.53 | 1.63 |
| w7 | doc_synthesis | 3.43 | 30.86 | 32.41 | 111.24 | 89.16 | 62.70 | 19.92 | 1.70 |
| w7 | code_audit | 4.38 | 42.83 | 23.35 | 102.24 | 89.68 | 47.20 | 10.77 | 1.58 |
| w7-no-oracle | source_review | 5.48 | 40.13 | 24.92 | 137.61 | 91.97 | 62.21 | 40.39 | 1.96 |

Selected component costs in ms/round, with the equivalent ms/committed token in parentheses. Host commit is a separate server timer and can overlap GPU work. Vocabulary includes target softcap and selection. The draft column includes the draft vocabulary projection.

| Run | Dense | NVFP4 | MXFP8 | Attention/KV | Target vocabulary | Draft | GPU / host commit | CPU oracle coda / prelude us |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ordinary rate_limiter | 8.06 (8.06) | 5.66 (5.66) | 0.88 (0.88) | 0.82 (0.82) | 2.62 (2.62) | 0.00 (0.00) | 0.00 / 0.00 | 109 / 102 |
| ordinary source_review | 8.10 (8.10) | 6.42 (6.42) | 1.63 (1.63) | 1.97 (1.97) | 2.54 (2.54) | 0.00 (0.00) | 0.00 / 0.00 | 263 / 228 |
| w1 rate_limiter | 9.17 (5.78) | 10.47 (6.60) | 1.59 (1.00) | 1.07 (0.67) | 2.59 (1.63) | 3.64 (2.29) | 0.04 / 0.11 | 159 / 118 |
| w1 source_review | 9.25 (4.85) | 13.53 (7.09) | 3.13 (1.64) | 3.40 (1.78) | 2.59 (1.36) | 5.12 (2.68) | 0.04 / 0.08 | 167 / 127 |
| w3 rate_limiter | 10.96 (5.44) | 15.64 (7.76) | 2.41 (1.20) | 1.19 (0.59) | 2.87 (1.43) | 3.87 (1.92) | 0.04 / 0.13 | 271 / 197 |
| w3 source_review | 11.06 (3.05) | 19.79 (5.45) | 4.40 (1.21) | 5.82 (1.60) | 2.87 (0.79) | 5.37 (1.48) | 0.04 / 0.08 | 214 / 155 |
| w7 rate_limiter | 17.28 (8.43) | 40.84 (19.94) | 6.07 (2.96) | 1.69 (0.82) | 4.64 (2.27) | 4.35 (2.12) | 0.04 / 0.12 | 304 / 191 |
| w7 source_review | 17.66 (3.22) | 37.20 (6.79) | 11.10 (2.03) | 10.65 (1.94) | 4.75 (0.87) | 5.82 (1.06) | 0.04 / 0.09 | 316 / 193 |
| w7-no-oracle source_review | 17.31 (3.16) | 40.79 (7.45) | 10.77 (1.97) | 10.27 (1.88) | 4.74 (0.86) | 5.35 (0.98) | 0.04 / 0.08 | 0 / 0 |


### The 48-round and 41-round records

The two archived 256-token runs emitted the same target hash `e45c9bb3ec4e...`. The earlier 48-round run accepted 208 proposals, with accepted counts by position `43,37,31,30,25,21,21`. The later 41-round run accepted 213, with counts `39,37,33,28,26,25,25`. It also had one ordinary step. Reported draft format, WHT, head mode, context size and prefill-to-decode pool were the same. The raw earlier proposal IDs and exact executable are unavailable. A matching output hash alone does not identify the draft stream or explain a change in its acceptance. Changes in fetch timing or target kernel speed cannot be inferred to change acceptance from these records. Fresh 256-token proposal captures with the oracle off and on both had 41 rounds, the same 41 start positions, zero differing proposal arrays and identical 48-visit expert assignments at every position. Both accepted 213 of 287 proposals with the 41-round distribution above. The matched 128-token profiles also had 23 rounds with either oracle setting. These controls rule out the current oracle toggle as the cause. The earlier draft trajectory remains unexplained.

## B. Physical traffic ledger

The checkpoint header and actual execution order give the following weight-read ledger. The machine-readable tool emits every visit. The visit sequence is layers 0-5, layers 6-17 three times, and layers 18-23. The recurrent controllers execute on visits 18-41. The ordinary path reads eight packed experts per visit. The table uses decimal bytes and assumes no temporal cache reuse of weight streams.

| Weight class | MB per ordinary token |
| --- | ---: |
| BF16 Q/K/V, attention gate, relative and sink projections | 1,904.54 |
| BF16 attention output projections | 679.48 |
| BF16 router and recurrent controllers | 141.56 |
| Packed NVFP4/MXFP8 weight codes | 1,656.23 |
| Expert block scales and NVFP4 outer factors | 183.14 |
| Small weight vectors and boundary operations | 11.89 |
| 200,058-row BF16 vocabulary projection | 921.87 |
| **Total** | **5,498.70** |

Packed NVFP4 is 3.981 MB codes + 0.498 MB block scales per expert. MXFP8 is 7.963 + 0.249 MB. There are 44 NVFP4 and four MXFP8 visits. GPU residency eliminates a transfer, while the GEMV still reads the expert. The BF16 input embedding is host-resident and one row is looked up per token. Expert activation and result scratch account for about 14 MB/token at one logical access each for input, two intermediate directions, output write and combine read. These are logical tensor accesses, not DRAM volumes. The i8r target KV footprint touched is roughly 358 MB at 16K for eight global and 40 local visits with two 128-element codes plus FP16 scales per KV head. Tiling can reread it. Residual stacks, convolution rings, router/small reduction workspaces, draft state, and copy destinations also consume traffic. Prefetch writes and write-allocate transactions belong outside the target weight ledger.

At 360 GB/s the full weight stream alone takes **15.27 ms/token (65.47 tok/s)**. The required traffic budget at 70 is **5.143 GB/token at peak** or **4.571 GB/token at 320 GB/s**, before non-weight work. With 1.5 ms reserved for other work, the latter drops to 4.09 GB/token. The peak deficit is at least 356 MB per token under the current streaming order. The RTX 3060's roughly 3 MiB L2 cannot retain a 4.48 MB expert, much less the gigabytes traversed between recurrent uses. This is a floor for the observed schedule with full reads. It is not a bound on arbitrary data reuse or on speculative cost amortised across committed tokens.

Effective payload rates for the short ordinary `rate_limiter` profile are about 338 GB/s dense, 279 GB/s NVFP4, 299 GB/s MXFP8 and 352 GB/s vocabulary. They are bytes from the ledger divided by observed kernel-class time. Use caution for the 16K path, where fetch occupancy and larger KV traffic add contention. Per-kernel target DRAM sectors, L2 lookup/hit/miss counts, achieved occupancy, and Tensor Core utilisation were not collected by these server Activity captures. The CUDA SDK range sample failed at `cuptiProfilerGetCounterAvailability` with `CUPTI_ERROR_INSUFFICIENT_PRIVILEGES` (35) for DRAM and L2 metrics, although an earlier range-enable call succeeded. Kernel intervals, logical bytes and register limits cannot recover those counters. No system permissions were changed. Phase II.4B.2's compiled occupancy limits were 50-58% for wider NVFP4 and 75-100% for MXFP8; NVFP4 three-row down used local scratch. Ordinary dense bandwidth and vocabulary are already close to the streaming roof. The grouped expert slowdown at wider widths is consistent with instruction serialisation, fewer resident warps, spills and transfer overlap. These measurements do not identify a single stall counter as causal.

## C. Ordinary decode feasibility

A standalone diagnostic used real checkpoint matrices with the production BF16 and Q8 GEMV implementations. The timed Q8 kernel uses INT8 weights with per-32 FP16 scales and FP32 input and accumulation. A W8A16 implementation with actual 16-bit input would need separate numerical and performance tests. The available kernel times were BF16 / Q8 of 2.531 / 1.539 ms for vocabulary, 0.0475 / 0.0329 ms for a query projection and 0.0418 / 0.0277 ms for attention output. Relative output RMS error was 0.51-0.56% on the sampled vector. The single tested top index matched in each case. This is not a quality or route-stability audit. No quantised model throughput is reported. Small repeated matrices in this probe can have considerably more L2 reuse than real visits.

Compressing QKV, attention output and vocabulary to Q8 reduces the 5.499 GB ledger by 1.643 GB/token, excluding any gain from reducing demand misses. Stored copies of those tensors save about 1.04 GB of VRAM, depending on packing and padding. The two single-layer speed ratios project about 2.5 ms saved across the 8.06 ms dense component, plus about 0.99 ms for the head. The short baseline becomes roughly 17.7 ms (56 tok/s) before new residency or other improvements. With most of the 1.31 ms exposed fetch eliminated and 0.3-0.7 ms of independent overhead savings, a planning range is about 16-17 ms (59-63 tok/s). W8 alone does not reach the target. At this baseline, even after eliminating exposed fetch, the Q8 body and head together must finish in about 5.0 ms unless another stage shrinks. The direct projection of the timed kernels is closer to 7 ms.

| Candidate | Baseline and overlap-aware recovery | Expected throughput, memory, numerical cost and confidence |
| --- | --- | --- |
| Optional Q8 dense body and head | 8.06 + 2.62 ms short, recover about 3.5 ms in the isolated projection, plus up to 1.3 ms from expert growth | 56 tok/s from those matrix timings alone, about 59-63 with residency and small overhead gains. Saves about 1.04 GB stored. Changes scores and can change routes. Medium implementation effort and medium confidence for the range. |
| More compact optional vocabulary | Q8 projection 1.54 ms. Moving Q8 to a 4-bit group format removes about 0.20-0.23 GB/logit row, at most about 0.6 ms from bytes at peak | Useful after Q8, so do not also count the full BF16-to-Q8 head saving twice. About 0.2 GB more free VRAM. Requires fast ordered top-k/argmax, calibration and quality tests. Medium effort, low confidence before a real kernel test. |
| Exact native BF16 head and dense epilogue fusion | 2.62 ms head and 8.06 ms dense, already near payload bandwidth roof. Fuse normalisation/cap and ordered selection where legal, about 0.1-0.4 ms | About 47-48 short tok/s in isolation. Small scratch reduction, preserve FP32 order/softcap/ties. Medium effort. Overlaps Q8 head and general launch savings. |
| Packed expert scheduling/ISA | 6.54 ms ordinary short, allow roughly 0.3-0.8 ms from load balance and unpack changes | About 48-49 tok/s alone. Keep packed scales and exact arithmetic. Medium-to-high effort. Limited ordinary headroom, more opportunity in grouped verification. Larger tiles already regressed despite lower logical reads. |
| KV and attention | 0.82 ms short, about 1.95-1.98 ms at 16K. Exact layout/split/CTA tuning could recover about 0.2-0.5 ms at 16K | Roughly one extra tok/s at the 16K ordinary rate. Extra scratch should fit the unified budget. Medium effort, medium-to-low confidence. Lower-precision KV is a separate target profile. |
| Graph, persistent and recurrent fusion | 0.7-1.1 ms uncovered plus 0.75-0.77 ms miscellaneous target. Recover about 0.3-0.7 ms across these combined | About 48-49 short tok/s alone. Boundary and activation fusion must preserve operands and intermediate rounding. High effort for persistence. Do not sum with head epilogue or dense fusion twice. |
| Ampere Tensor Core path | Prior draft BF16 head reached 2.58 ms at width seven vs 4.11 ms GEMV. Exact target vocabulary currently costs 4.7-4.8 ms/round | Draft result already used by the baseline. A target FP16/BF16 or TF32 input conversion changes the FP32 activation math. Test such kernels only in a separately defined numerical profile or with a proven exact emulation. Native NVFP4/MXFP8 Tensor Core operations are unavailable on SM86. |

A 70 tok/s optional profile needs another roughly 2 ms beyond the measured W8 projection with ordinary cache improvements. The promising architecture is a tiled or vectorised compressed projection path with the widest practical contiguous loads, a compact vocabulary option, and protected expert/KV residency. Demand measure each leg against the same quantised target before extrapolation. A credible first engineering gate is dense plus vocabulary below 5 ms, or equivalent improvement in the remaining expert/attention budget. Do not allocate a full second set of matrices. Validate logits, route changes, sampling, instruction occupancy, cache impact and end-to-end quality before calling the optional target interchangeable with native.

## D. Fully resident verification counterfactual

There are two models. **Perfect overlap** subtracts observed exposed fetch from wall time and leaves the observed GPU computation cost intact. **Resident estimate** also replaces measured NVFP4 and MXFP8 time with estimates from Phase II.4E's isolated resident grouped U2 kernels, scaled by dispatched jobs in each format. The resident measurements at widths 1/3/7 were 117/249/352 us for 8/16/18 NVFP4 jobs and 197/385/531 us for 8/16/22 MXFP8 jobs. These are observed kernel times on real packed weights. Linear scaling ignores launch intercepts, shape mismatches, different effective bandwidth at larger visits, and L2 interactions. Use it as a favorable estimate, not a measured throughput or a guaranteed upper bound. The 256-token row uses the prior unchanged II.4E CUPTI trace with the same 41-round trajectory as the fresh capture. No live target request used substituted weights or forced residency.

| Width and workload | Committed/round | Current tok/s | Perfect overlap tok/s | Resident estimate tok/s | Thresholds supported by the resident estimate |
| --- | ---: | ---: | ---: | ---: | --- |
| 1, best of five matched requests | 1.91 | 43.82 | 46.69 | 56.19 | Below 60 |
| 3, rate_limiter | 2.02 | 40.65 | 48.25 | 48.82 | Below 60 |
| 3, source_review 128 | 3.63 | 54.81 | 68.16 | 76.57 | 60 and 70 conditional |
| 3, doc_synthesis / code_audit | 2.76 / 2.93 | 40.78 / 51.73 | 51.57 / 59.36 | 57.03 / 60.25 | 60 borderline on code_audit |
| 7, rate_limiter | 2.05 | 23.22 | 25.45 | 30.58 | Below 60 |
| 7, source_review 128 | 5.48 | 45.24 | 59.22 | 69.17 | 60, 70 borderline |
| 7, source_review 256 | 6.20 | 51.40 | 65.09 | about 77 | 60 and 70 conditional |
| 7, doc_synthesis / code_audit | 3.43 / 4.38 | 30.86 / 42.83 | 37.59 / 47.87 | 43.74 / 56.57 | Below 60 |

80 and 100 tok/s are beyond these current-kernel estimates at every tested width. Width zero has the ordinary ceiling. For 128-token `source_review`, the measured w7 compute union alone is 90.21 ms/round, including draft. At 5.48 committed tokens it needs to fit in 78.3 ms/round at 70. The observed 122.04 ms wall would require 8.54 committed tokens in a round with a maximum of eight. The grouped expert products are the first substantial compute target (48.3 ms/round). Target vocabulary is 4.75 ms, and even removing it entirely would not close the gap. At w3 the perfect-overlap budget gap to 70 on that workload is only about 1.4 ms/round. This makes w3 a better first exact-speculation experiment than widening the draft.

Actual 256-token route capture after the router gives 125,952 assignments and 63,209 distinct expert uses across 1,968 visits. There are 33,472 singletons and 14,716 multiplicity-two groups. Multiplicities three through eight are 6,787 / 3,455 / 2,018 / 1,283 / 745 / 733. Averages are 1,542 distinct uses and 1,778 dispatched jobs per round. This is **7.41 GB/round** if each selected expert is read once per visit and **8.54 GB/round** at current tiling, versus about **14.71 GB/round** if every assignment reads independently. BF16 projections and vocabulary are additional. 22,435 of 46,116 recurrent expert uses after unioning each visit had been seen in an earlier pass of the same physical layer in that round. That is a retention opportunity, not measured L2 reuse. The dependencies between passes and total intervening working set exceed L2. On the 128-token captures the corresponding dispatched bytes are 2.87-3.01 GB (w1), 5.18-5.41 GB (w3), and 7.97-8.44 GB (w7). Reusing a weight word across positions works. Larger tiles have historically reduced bytes while increasing execution time.

## E. Verification architecture

1. **Choose width zero explicitly.** At short width seven, 2.05 committed tokens needed 88.21 ms/round. Width selection must estimate cumulative prefix acceptance, resident assignment mix, context length and target round cost. Use expected committed tokens divided by predicted time and include ordinary decode in the decision. Start from observed per-position acceptance and calibration of the current draft margins. Cost is minimal state and some instrumentation. On the matched suite a workload-aware static choice already avoids most losses. Measuring that upper envelope is preferable to assuming an adaptive speedup.
2. **Gate eager suffix work using draft confidence.** Draft features can decide how many positions to propose before any target computation. Confidence cannot replace the exact accept/reject decision. A narrow verifier can verify an anchor and first proposal, commit its exact prefix, then decide whether to extend. The second stage can reread much of the 3.65 GB dense/head stream and repeat dispatches, so claim a gain only when avoided suffix work beats the extra exact stage. Moderate-to-high engineering cost, low confidence without paired traces.
3. **Preserve causal target work.** The first exact rejection requires its preceding full target logits, including all three core passes and vocabulary. A partial layer cannot decide rejection. Once decided, later rows may be discarded and uncommitted recurrent/KV state rolled back. An early exact stage can avoid suffix work; a target-score proxy can only choose scheduling. Speculating across passes is useful only if the exact dependency is restored before making acceptance decisions. There is no justified skipped-pass path.
4. **Specialise resident expert kernels by multiplicity.** The largest concrete exact opportunity is separate singleton and small-group code, bounding register footprints and avoiding dense grids with idle jobs. Keep per-row CUDA products, FMA/reduction order, SwiGLU, weighted combine and state update exact. The no-fetch shapes suggest a possible 6-15 ms/round expert improvement on favorable wide requests; only the resident-kernel microbenchmark supports this range. Device compaction and extra launches can consume it. A 70 tok/s proof should pair an exact audit with these same traces.
5. **Share dense and vocabulary traffic across positions.** Keep GEMV for one row. Tune exact multivector dense and vocabulary kernels for two/four/eight rows. Use smaller output tiles for larger T and test exact fused softcap/top-k. A draft head may use a separate precision contract with target verification intact. Faster draft only helps if total round acceptance and time improve. Train another draft only after testing conditional width and comparing prefix-length distributions under the same wall budget. No evidence here warrants new training or a wider eager window.

## F. Cache and oracle architecture

Replay uses exact target routes, initial live slots, factor-specific packed byte sizes, the protected 1,536-expert core, and current visits as simultaneous pinned assignment sets. The dLFU simulation updates counts only from committed rows with the existing cap and decay. It approximates initial stamps, holds capacity fixed and excludes background transfers. The clairvoyant simulation evicts farthest future use within each same-size pool, pins the full current visit and requires admission. Each pool's misses are weighted by bytes. This is an optimistic offline placement under that model, rather than an unconstrained optimum for a variable-capacity predictive scheduler. The capture starts with 252 evictable NVFP4 and 126 MXFP8 slots. The late measured pool differs slightly after allocation. The Phase II.4D timings should not be compared to a replay with larger expert pools.

| Policy on the 41-round source_review trace | Demand MB/round | Raw demand ms/round at 23 GB/s | Timing status |
| --- | ---: | ---: | --- |
| Current GPU dLFU, oracle disabled | 1,305.3 measured | 56.75 | Exact capture, no timing claim from replay |
| dLFU replay, same snapshot | 1,263.8 | 54.95 | 3.2% below live bytes |
| Current learned oracle | 1,024.2 measured | 44.53 | Plus about 569 MB/round of predictive traffic in the fresh capture |
| Clairvoyant 252 NV + 126 MX | 790.3 | 34.36 | Same-visit forced admission, average largest visit still 5.37 ms at 23 GB/s |
| Clairvoyant 310 NV + 94 MX | 864.6 | 37.59 | Same byte budget, average largest visit 7.38 ms |
| Clairvoyant 193 NV + 158 MX | 828.7 | 36.03 | Same byte budget, average largest visit 4.80 ms |
| Perfect transfer overlap | Existing traffic | Existing raw costs | About 65.1 tok/s on the stable 256-token trajectory |
| Ideal residency | 0 | 0 | About 77 tok/s under the isolated-kernel scaling model |

At 128 tokens the clean no-oracle source profile was 40.13 tok/s and the oracle profile was 45.24. The 256-token traced baseline was 51.40 tok/s. Cutting oracle-assisted demand from 1,024 to 790 MB/round can save about 10.2 ms if every saved byte was on the critical path. Applied to 121 ms/round at 6.20 tokens, this yields about **51-56 tok/s** for the measured-to-optimistic range before any compute-contention gain. Earlier release and better transfers can recover more, up to **65 tok/s** if every exposed millisecond disappears and compute stays fixed. That last figure is an overlap bound, not a training gain. At the route-ready deadline, a single 5.37 ms demand burst exceeds the resident expert work one visit can hide. Moving it earlier requires exact free slots, queue time, and prediction lead. Coda has recurrent-pass lead time; prelude generally has draft/vocab time and can miss the first visit. The current oracle already has useful hits and a substantial fraction of wasted predictive bytes. It cannot promise correct future rows at commit time.

Learned admission should price bytes, future reuse, and transfer deadline. Cache priority should protect active/in-flight slots and retain likely reusable late-prefix weights across rounds, then rank candidates by exposed milliseconds saved. Multiplicity is a potential retention signal, but multiple rows in one visit still need one fill. A speculative expert-union Oracle must predict only from available prefix/draft features; predicting all tentative rows wastes traffic on rejected suffixes. Offline farthest-next-use leaves significant demand even with perfect future knowledge. The tested pool split near 252/126 saves more bytes than either wide shift, while the MX-heavier alternative reduces the largest bursts. Keep a fixed byte budget and measure both effects. The low-bit draft and verifier displace expert slots. At 16K the matched source transition was 1,841/153 ordinary versus 1,788/126 speculative in the prior paired run. Consider KV and draft memory freed for the cache before buying a larger oracle or adding more buffers. Do not evict the recurrent core.

## G. Decision

| Ceiling | Audit estimate | What it takes to raise it |
| --- | --- | --- |
| Native ordinary | About 50-52 short tok/s with ideal overlap and today's kernels. 65.5 tok/s is the theoretical full-stream peak before non-weight costs. | Material native weight reuse beyond today's execution order. Current launch, PCIe and attention improvements cannot close the whole gap. |
| Optional quantised ordinary | About 56 tok/s from measured W8 matrix gains, roughly 59-63 with cache and fused overhead. 70 is plausible with a new combined projection/head design and about 2 ms further savings, with lower confidence at 16K. | Efficient W8A16 body, compact head, protect expert/KV capacity, then measure the incremental effects at model quality parity. |
| Exact speculative | About 69-77 tok/s on measured high-acceptance source trajectories under ideal resident estimates, about 65 tok/s with perfect overlap and present compute for the longer response. Width zero is the best choice for many requests. | Exact resident expert/singleton kernels, enough useful overlap to retain the improvement and adaptive width. Low-acceptance tasks need a different cost structure before a wider draft helps. |

Rank by expected committed throughput. First test the optional compressed ordinary path, since its savings apply at every token. Second test width selection and exact resident expert verification as one program of work for high-acceptance requests. Third tune cache admission and prefetch deadlines around the retained kernel design. Treat the oracle-only reach as bounded by exposed PCIe, and treat small fusion or KV improvements as supporting work. Stop pursuing CPU singleton verification on this DDR4 host, bigger eager widths as a default, and oracle retraining as the primary route to 70 tok/s. Phase II.4E measured CPU contention and split handoff costs, and the limits above put the larger opportunity on the GPU compute path.

## Reproduction and limits

Use the Phase II.4E script recipe to export the Phase II.4D prompt tree. Set both `OPTIMISATION-MASTER.md` and `docs/betelgeuse.md` from `5a774bfbd` for archived `doc_synthesis`. Set the model and original coda/prelude files as described in [Phase II.4D](../dspark-predictive-conveyor/REPORT.md). Build the existing CUPTI library from [cupti.cpp](../dspark-native/cupti.cpp) and use the following commands with Bash. Keep original binary, checkpoint, model sidecar, route and proposal captures and CUPTI files out of the commit.

```sh
B=tools/inkling2/benchmarks/hardware-ceiling
OUT=build/hardware-ceiling
PROMPTS=build/dspark-ii4e/archived-source
export INK2_DSPARK_VERIFY=batched INK2_DSPARK_MARKOV=folded
export INK2_DRAFT_DTYPE=w4a8 INK2_DRAFT_KV=int4 INK2_DRAFT_W1=host_bf16
export INK2_ORACLE=1 INK2_ORACLE_MODE=both
for width in 0 1 3 7; do
  python3 "$B/profile_run.py" "$PROMPTS" "$MODEL" "$OUT/w$width" --width "$width" \
    --trace build/dspark-ii4b-results/libtrace.so
done
INK2_ORACLE=0 python3 "$B/profile_run.py" "$PROMPTS" "$MODEL" "$OUT/w7-no-oracle" \
  --width 7 --source-only --trace build/dspark-ii4b-results/libtrace.so
python3 "$B/profile.py" "$OUT"/w{0,1,3,7} "$OUT/w7-no-oracle"

python3 "$B/capture_build.py" build "$OUT/capture"
for oracle in 1 0; do
  LD_LIBRARY_PATH="$PWD/$OUT/capture:$PWD/build/bin" INK2_CEILING_TRACE=1 INK2_ORACLE="$oracle" \
    python3 "$B/profile_run.py" "$PROMPTS" "$MODEL" "$OUT/cap-w7-oracle$oracle" \
    --server "$OUT/capture/bel-server" --width 7 --tokens 256 --source-only
done
python3 "$B/ledger_replay.py" "$MODEL/model-00001-of-00001.safetensors" \
  "$OUT"/cap-w7-oracle{1,0}/server.log

/opt/cuda/bin/nvcc -O3 -std=c++20 -arch=sm_86 --default-stream=per-thread \
  "$B/dense_probe.cu" build/tools/inkling2/libink2-engine.a -lcublas -lcupti -o "$OUT/dense-probe"
"$OUT/dense-probe" "$MODEL/model-00001-of-00001.safetensors"
```

The capture adds a route copy and log output each round, so its wall time and commit timer are excluded from the accepted timing profiles. It is used for exact proposal comparison and offline cache replay. Re-run protected hardware counters when they are available. The resident and quantised results are feasibility estimates until the corresponding server implementations and quality tests exist.
