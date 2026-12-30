# N41-A Convergence: native execution and physical delivery

Starting point `f9ae1a96c`, ordinary native Nano decode on RTX 3060 SM86, i5-12400, single-channel DDR4 and Foxin NVMe. Clean archive of committed main to exclude the existing local N39-C and unrelated work. No draft, speculative tokens, new target quantization, expert skipping or predictor. No change to Continuum format, recurrent state, Lightning selection or canonical BasinKV. One server, one slot. MB is decimal; GPU and host allocations are MiB. Times below are per interval between emitted outputs, excluding the first output and checkpoint or prompt work unless stated otherwise.

## Projection residency before pager changes

N27 identified activation sparsity only after up, tanh, ReLU-square and the existing Q8_1 operand construction. N29 used a column layout and mapped down execution to reduce PCIe traffic, not a way to know the next down projection at the SSD. N33 found 63,888/63,888 same-key recurrences required new columns, rejected contiguous tail repair and measured only 10.559 -> 10.568 tok/s with 256 KiB completion-driven projection copies. Do not repeat the scattered-column experiment.

A native GPU projection is 98,304 x 17 = 1,671,168 B. NB35 row-order preserves every code and exponent in 1,601,536 up and 1,625,088 down bytes. Up ends on a 4 KiB boundary. Down ends with 1,024 B of padding, so splitting the 3,227,648 B direct read into 391 + 397 pages saves no alignment bytes. No second disk representation, staging capacity or additional pinned pool was assumed.

`n41_projections.py` replays the final 511 intervals of each N40 capture at the identical pooled 1,685 GPU + 3,815 host positions, starting with the measured pre-plan union, not the future popularity list. It gives both projections independent next-use queue entries and charges space and reads in aligned NB35 bytes at the same total paired capacity. This relaxes the GPU/host partition, reserving the same number of raw GPU slots in both models. Protect the simultaneous top ten through the layer. Test both orders within each pair. Farthest next use also bounds fractional byte retention here: up and down have identical request and protection intervals, and saved bytes equal occupied bytes. Group the bytes of the farthest pair together when ties occur. Starting from pairs and evicting for a whole pair leaves no fractional remainder. This is not a general optimal variable-size cache algorithm, a bound on a different seed or a latency bound for staggered deadlines.

| N40 input | Initial unique | Compulsory MB | Pair and split MIN MB | Pair reads | Split reads |
|---|---:|---:|---:|---:|---:|
| code | 5064 | 28.8341 | 29.5289 | 9.149 | 18.297 |
| reasoning | 5496 | 24.4569 | 31.9796 | 9.908 | 19.816 |
| prose | 5051 | 23.6736 | 28.0256 | 8.683 | 17.366 |
| structured | 5497 | 25.1011 | 29.6678 | 9.192 | 18.384 |
| transition | 5497 | 25.9222 | 30.6595 | 9.499 | 18.998 |
| warm | 5497 | 24.0968 | 27.0845 | 8.391 | 16.783 |

Cold pooled 29.97 MB/step for either unit, versus 54.42 MB live expert requests in N40. Coalescing adjacent projection requests returns to the whole-pair count. Splitting alone doubles the queue entries and completion handling for no byte reduction, even without extra staging costs. Keep whole direct reads. This does not preclude earlier use of a delivered up projection.

## P0. Matched resident control

On the existing populated 4096-token analysis checkpoint, request six greedy outputs, then repeat ten times with `expert_mode=preserve` in the same server. Output 1 is pending; the next five are ordinary one-token graph evaluations. This limits the unique working set to one that fits on the GPU without replacing any weight or route. In the baseline the empty pass cost 437.06 ms/interval (633.26 aligned expert MB). All ten repeats have identical token files and identical ordered 28x10 route suffixes to the first, with **zero misses among 14,000 selections**. No host loans, promotions or expert SSD reads on the measured repeats. Same test for the optimized engine. These are intentionally short execution controls, not representative sustained end-to-end throughput. No sleep-based overlap.

| Untraced wall, ms/interval | All 50 | First after restore (10) | Remaining 40 |
|---|---:|---:|---:|
| `f9ae1a96c` | 34.554 | 43.279 | 32.372 |
| `8259a0260` | 33.686 | 42.797 | 31.409 |

Independent profiling passes: first pass plus five repeats, last four intervals of each repeat (20). Clip to streamed output boundaries; union all GPU kernel intervals, then charge only copy activity outside that union, then the complement. Uncovered means neither a traced kernel nor memcpy, not necessarily hardware power idle. Stage figures are kernel work inside that measurement, not additive wall-clock predictions. CUPTI changes execution time.

| ms/interval | Original | Specialized up |
|---|---:|---:|
| Profiled wall | 34.543 | 33.317 |
| Kernel union | 27.753 | 26.649 |
| Copy-only | 0.488 | 0.489 |
| Uncovered | 6.302 | 6.180 |
| Graph-ID kernel subset | 11.723 | 11.141 |
| Direct MXFP4 up / down | 2.548 / 1.558 | 1.349 / 1.564 |
| Routed operand construction and activation / weighted reduction | 0.171 / 0.060 | 0.171 / 0.060 |
| Latent down / up | 0.474 / 0.399 | 0.475 / 0.400 |
| Shared up and down | 3.161 | 3.164 |
| Remaining BF16WIN trunk | 11.087 | 11.116 |
| 262144-row output head | 3.220 | 3.222 |
| Router matvec and top-k | 0.465 | 0.466 |
| Householder gated delta-net / convolution | 0.304 / 0.067 | 0.305 / 0.067 |
| Hyper-connection read, write and mix signatures | 0.630 | 0.631 |
| Lightning Indexer / BasinKV named kernels | 1.065 / 0.866 | 1.079 / 0.894 |
| Other, including norms, layout and residual kernels | 1.694 | 1.701 |

Classification by symbol, grid and order: 28 compact MMVQ pairs, shared = last two 2048/1536 rowoff grids before each pair, router = last 512 BF16 matvec before each top-k, latent = 384 rowoff and dedicated 768, HC = GEMVX, 32x128 TN, GEMMK1 and 36-block broadcast signatures. Not all projections of attention or recurrence are in the named core buckets: packed dense projections are under trunk. About 2112 launches per step. H2D/D2H/D2D ~0.20/1.26/50.50 MB excluding restore. No PCIe wire-counter claim.

A separate original pass with runtime API enabled (12 non-first intervals) measured 35.411 wall, 28.185 kernel union, 0.493 copy-only, 6.733 uncovered. Host API union 29.986. `cudaStreamSynchronize` 71.2 calls / 23.014 ms, `cudaLaunchKernel` 2088 / 3.092 ms (including capture), `cudaGraphLaunch` 24.6 / 0.794 ms, `cudaGraphInstantiate` 24.1 / 0.983 ms, `cudaMemcpyAsync` 276 / 0.640 ms. Do **not** add these to GPU durations. The first repeat alternated 47/2/46/3/45 instantiations across five intervals, with almost as many destroys. This short, repeatedly restored control is not evidence of the same graph churn after hundreds of decode steps.

## P1. Native projection specialization

The starting NB35 dot already uses vector `int2` reads, reversible E8M0 delta reconstruction, byte permutation and four signed DP4A instructions per 16 values. The existing Q8_1 activation construction remains unchanged. Up has 24 blocks per row, two half-block dots each. Four 32-lane warps per CTA in the original small-K MMVQ leave most lanes without work. The retained kernel assigns 16 lanes per row, eight rows/128-thread block. Each lane computes the original contributions at offsets 0, 16, 8 in blocks, in that order. Explicit rounded adds reproduce the inter-warp sum followed by the first XOR-16 butterfly; the remaining XOR-8/4/2/1 tree is unchanged. No shared-memory handoff. Negative slots still produce zero. Only the registered compact up bank, SM86, 768x4096, contiguous output, broadcast input, one token and ten ranks pass the dispatch guard. Multi-token, noncompact and other architectures retain their prior paths.

Effective NB35 payload bandwidth (not DRAM counters): up 28 x 16.01536 MB / 2.548 ms = 176 GB/s vs 332 GB/s. Down 28 x 16.25088 MB / 1.558 ms = 292 GB/s. Up uses 50 -> 40 registers/thread by CUPTI, down 42. At 128 threads, 65536 registers/SM, 1536 threads/SM and 256-register warp allocation granularity, the register-bound active-warp ceiling for up rises from 9 to 12 CTAs (75 to 100%); this is not measured warp activity. No spills in the isolated variants. Each projection launches 7,864,320 DP4As for ten ranks. Effective up throughput ~86 -> 163 billion DP4As/s, from the algorithm and elapsed time, not instruction counters. No Nsight Compute installed and `RmProfilingAdminOnly=1`; no claim of measured instruction issue, achieved occupancy or cache-sector utilization. Contiguous half-warp code reads cover 128 useful bytes per offset; scale and activation reads are additional.

Isolated copied-order control, 600 iterations, 10 synthetic finite slots per launch: up 63.05 -> 48.91 us at 128 threads; control is not the full generic MMVQ. Negative-slot and dense runs had zero byte mismatches. Down control 47.84 us; narrowing the reduction or removing the barrier did not show a material gain in isolation. Kept the existing down kernel. No tensor-core rewrite: one right-hand vector, scale changes every 32 values and a fixed FP32 reduction tree. A wider tiled MMA is not a drop-in equivalent. The 3072 x 262144 head already streams packed weights, at least 1.107 GB before escapes and offsets in ~3.22 ms (~344 GB/s effective). No extra head, target requantization or approximate vocabulary pruning. HC and recurrent core together occupy under 1.1 ms; even eliminating both would not reach 27 ms wall. No measured improvement claimed for unimplemented alternatives.

At populated 4K, baseline vs specialization: greedy reference then teacher forcing that same path, `cmp` identical 67,108,864 bytes of logits, 4,128,768 bytes of attention capture, ordered MCT1 payload after the 200-byte header and 64 IDs. The pending checkpoint output is included. No changed summation accepted on the basis of a tolerance.

## P2. Authoritative computation windows

[Fate v1](https://arxiv.org/html/2502.12224v1), sections 3.2, 4.2 and 4.3: inaccurate fetches compete for bandwidth; moving to an earlier representation trades precision for lead and risks queue conflicts. The useful part here is offline decode calibration of work before consumption and service per transfer. Do not use the preceding gate as a substitute, a model-wide average, quantization, prefill popularity ordering or a prediction hit as a completed transfer.

The next exact shortcut depends on the previous stream update. Within a routed layer:

1. Incoming streams -> shortcut RMS -> BF16 router -> sigmoid and correction bias -> authoritative top ten. CUPTI gate end -> 40-byte ID copy plus Sentinel readback -> CPU fence R. Weights remain in the device graph. R is zero in the tables. R is the first confirmed CPU observation, not the earliest GPU selection.
2. Plan slots with all ten protected. Submit direct SSD pairs S, then schedule saves and RAM promotions on the existing copy stream. Timestamp before and after `io_uring_submit`. C is **observed** successful CQE, not device-internal finish. Match the slot and submission tag, then the corresponding up/down H2D completions in stream order. The 1,601,536 and 1,625,088 B DMA payloads differ from padded SSD bytes.
3. Independent of delivery, run latent down and the recurrent or attention mixer, HC update and shared FFN. Latent end L is a lower bound for starting a resident expert given its slot and the existing activation conversion. With V3 the first actual up U is after both shared down and the final required DMA. Down, weight and reduce in original rank order, routed norm and latent up, add shared, update the stream. The next gate cannot be released by merely queuing the copies.
4. No GPU spin wait. For a candidate group, start no earlier than both input and up availability; start down after activation and that group's down availability; join only after all ranks. Adding concurrent service times would double count work. The inter-output timeline, not a sum of per-layer medians, is the throughput measurement.

### Calibration and exposure

Structured, single slot, original kernel, 511 intervals, same ordered MCT1 as N40. 15.751 tok/s and 54.628 whole-device read MB/step with instrumentation. 5,717 SSD-bearing layers, 8,539 direct pairs (53.94 MB/step) and 46,217 total delivered pairs. Only expert reads under this short profile; the device delta includes filesystem and other activity. Per-layer median route-to-shared end W and first-up to last-down duration E fit on the first 128 intervals. The unstalled target reduction start is W + E; it omits small launch gaps, unlike the measured late reduction start. W includes host dispatch and any stream gaps, not just kernel time. Recalibrate for a different context or attention path. Offline screen for whole confirmed pairs:

```
T = max(0, W[layer] - (S - R))
N = min(demand, max(0, floor((T - p90_final_H2D) / (lagged_service + margin))))
N = 0 if RAM_pairs * p75_RAM_DMA >= W[layer]
```

Service = observed last CQE minus S divided by whole pairs in that batch. Fit p50/p90 2097/2328 us; margin = difference. Update the service estimate by 1/16 of the previous batch residual. SSD upload p50/p90 149/166 us. One owner, synchronous io_uring submission, whole reads, no prefetch, no new slots. Budget counts potential on-time jobs, **never permission to omit or postpone required work**. Issue every authoritative miss immediately, including when the budget is zero. Actual timely means both projections on device before the fitted W. No extras requested, no predictor. Varying numbers of concurrent saves, GPU contention and KV callbacks are reflected in the actual time series, not individually modeled by the small estimator.

The 383-step held-out suffix had **zero budgeted and zero timely of 6,604**. Even a complete 391-page up alone costs 1001 us at 1.6 GB/s before queueing or H2D, vs 377-619 us calibrated windows. Median SSD-bearing layer, all 511: selection ends about 9.6 us before R; S +19.9 us; last CQ +2280; final DMA +2458; L +124; shared end +573; U +2470; deadline +695; actual reduction +2616. The p95 CQ and DMA were +6052/+6228 us. These are separate quantiles, not components of one sample.

Clock handling: join CPU rows and GPU gate/ID pairs by order; choose the first 40-byte copy after each top-k (populated 4K also had 14 unrelated 40-byte copies). Match transfers using direction, projection bytes and sequence. CPU `CLOCK_REALTIME` and CUPTI timestamps drifted over longer captures. Estimate the local offset from a seven-fence median around the ID copy, relative to a measured 3.8 us fence residual. This offline correction does not alter elapsed CPU or GPU durations or the online policy. It estimates cross-clock offsets, not sub-microsecond readiness. Check for missing activity, direction errors and incomplete tags; allow 1 us for adjacent GPU activity boundaries. Measured cross-clock completion tails are estimates.

| Layer | SSD layers | S | CQ | DMA | L | Shared end | U | Deadline | Actual reduction | SSD path |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 195 | 75 | 2453 | 2990 | 280 | 640 | 2999 | 737 | 3145 | 752 |
| 4 | 194 | 22 | 2285 | 2454 | 176 | 640 | 2463 | 766 | 2610 | 1413 |
| 5 | 181 | 20 | 2272 | 2466 | 166 | 630 | 2477 | 758 | 2624 | 1328 |
| 7 | 199 | 14 | 2325 | 2492 | 117 | 470 | 2503 | 583 | 2650 | 1864 |
| 8 | 195 | 21 | 2329 | 2536 | 163 | 629 | 2549 | 750 | 2696 | 1448 |
| 9 | 187 | 21 | 2366 | 2548 | 148 | 614 | 2559 | 734 | 2706 | 1642 |
| 10 | 191 | 20 | 2249 | 2442 | 119 | 577 | 2453 | 709 | 2600 | 1857 |
| 12 | 151 | 20 | 2284 | 2450 | 94 | 424 | 2461 | 533 | 2608 | 2019 |
| 13 | 193 | 14 | 2253 | 2425 | 117 | 572 | 2437 | 712 | 2583 | 1842 |
| 14 | 138 | 20 | 2279 | 2444 | 111 | 562 | 2457 | 689 | 2603 | 1876 |
| 15 | 142 | 15 | 2236 | 2425 | 113 | 565 | 2436 | 690 | 2583 | 1857 |
| 17 | 144 | 16 | 2280 | 2448 | 85 | 416 | 2458 | 526 | 2605 | 2019 |
| 18 | 154 | 17 | 2273 | 2441 | 116 | 570 | 2453 | 693 | 2600 | 1827 |
| 19 | 153 | 16 | 2237 | 2409 | 114 | 562 | 2419 | 694 | 2566 | 1833 |
| 20 | 149 | 17 | 2332 | 2517 | 120 | 578 | 2533 | 687 | 2680 | 1936 |
| 22 | 116 | 15 | 2197 | 2364 | 84 | 409 | 2373 | 524 | 2519 | 1941 |
| 23 | 159 | 18 | 2338 | 2500 | 126 | 585 | 2509 | 703 | 2655 | 1882 |
| 24 | 145 | 20 | 2246 | 2409 | 117 | 570 | 2423 | 693 | 2570 | 1834 |
| 25 | 148 | 21 | 2300 | 2486 | 145 | 605 | 2498 | 697 | 2645 | 1846 |
| 27 | 145 | 21 | 2319 | 2504 | 107 | 458 | 2517 | 530 | 2664 | 2003 |
| 28 | 159 | 21 | 2300 | 2465 | 130 | 588 | 2475 | 700 | 2623 | 1867 |
| 29 | 106 | 18 | 2213 | 2385 | 114 | 564 | 2394 | 681 | 2541 | 1812 |
| 30 | 133 | 13 | 2254 | 2434 | 110 | 563 | 2445 | 686 | 2592 | 1879 |
| 32 | 127 | 20 | 2211 | 2376 | 90 | 416 | 2390 | 528 | 2536 | 1951 |
| 33 | 144 | 19 | 2209 | 2377 | 114 | 570 | 2389 | 700 | 2536 | 1805 |
| 34 | 127 | 20 | 2276 | 2452 | 118 | 575 | 2466 | 695 | 2613 | 1889 |
| 36 | 146 | 17 | 2247 | 2413 | 98 | 438 | 2425 | 536 | 2572 | 1972 |
| 37 | 175 | 21 | 2297 | 2482 | 140 | 596 | 2497 | 701 | 2645 | 1884 |

Medians in us relative to R, held-out SSD-bearing layers only. Full per-token CSV also includes both submission stamps, the earliest and latest group, GPU and host hit counts, per-slot source, load call or CQ observation, H2D start, up-ready and down-ready. Each row has its own release and deadline.

V3 physical tail accounting: charge max(0, last RAM H2D - shared end) to the host path. For SSD, start at the later of shared end and last RAM H2D. Charge the positive excess until last CQ (observed read-only tail) or through last expert DMA (inclusive path), **not both**. With multiple ready groups subtract actual GPU expert work intersecting that tail. These are dependency-based exposure estimates, not a causal SSD-disabled A/B or the raw `wait_before_us` host counter. The 511-step total per step: 33.148 ms shared-end to first up, 5.290 host path, 25.631 through CQ alone, 27.552 inclusive SSD path; the residual is ~0.306. Held out: 34.055, 5.374, 26.402, 28.375 respectively. The physical bytes are already inside 48-56 MB/step on this one workload. At 1.6 GB/s a 25/20/15 ms target instead allows 40/32/24 MB including KV and indexer. A 25 tok/s serially dependent decode has 40 ms total, only 8.59 ms beyond the new 31.41 ms controlled compute. Even the present SSD tail alone exceeds that slack.

Cross-check against the same 511 measured output-copy intervals: 63.515 ms wall = 25.649 kernel union + 10.107 copy-only + 27.758 uncovered. Unioned R-to-shared windows cover 14.946 ms/step (11.883 kernels, 8.758 copies, 13.998 either). Non-overlapping per-layer S-to-last-CQ intervals cover **34.454 ms/step** (~1.565 GB/s effective). 6.050 ms is before shared completion; only **4.783 ms** intersects kernels, 7.828 intersects copies and 9.523 either. These overlapping intersections must not be summed. 24.931 ms of observed SSD service had neither traced activity. The assignment's full-overlap premise is not supported by these dependencies. Unlike the repeated short restore, ordinary first 32, next 96 and final 383 intervals averaged 49.00, 49.00 and 48.74 graph IDs per interval, with 23.15, 23.03 and 22.98 ms inside graph kernels. No graph cache setting change.

## P5. Persistent, appended agent session

One continuous instrumented server with original kernels and V3; seven greedy 512-output requests, no context resets, no EOS suppression. The local text-inspection tool counts blocks and words and tries Python AST and JSON parsing of completed fences. It appends its actual result with the next instruction and the exact prior token history. Never execute generated code. This is one scripted multi-turn session with real tool feedback, not seven cold prompts, a quality score, autonomous tool choice or a Blender render. Explicitly checked `cache_n` at each append. Every transition reused all but one token; the pending output was evaluated during append. 3,954 MCT1 and pre-plan records per layer = two initialization passes plus 3,577 decode intervals and 375 prompt evaluations. Peak server RSS 12,720 MiB, zero sampled server swap.

| Task | Cache / prompt eval | TTFT s | First-output MB | Seed | MIN | Expert MB | Overall tok/s / device MB | First 64 | After 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Library | 0 / 54 | 10.669 | 15427 | 5169 | 36.63 | 64.82 | 14.59 / 65.91 | 14.28 / 68.08 | 14.46 / 66.91 |
| Timing and reasoning | 565 / 51 | 5.382 | 7085 | 5498 | 33.22 | 69.62 | 14.07 / 69.85 | 12.54 / 85.82 | 14.69 / 64.37 |
| Prose | 1127 / 51 | 6.24 | 8494 | 5495 | 31.02 | 63.29 | 14.71 / 63.63 | 11.46 / 99.04 | 15.56 / 56.85 |
| JSON | 1689 / 58 | 5.373 | 6681 | 5494 | 31.27 | 62.7 | 14.7 / 62.94 | 13.55 / 73.48 | 14.89 / 61.21 |
| Blender scripting | 2258 / 61 | 6.341 | 8171 | 5496 | 30.89 | 60.83 | 14.98 / 60.98 | 14.3 / 67.35 | 15.04 / 60.55 |
| Addon review | 2830 / 51 | 4.89 | 6065 | 5494 | 31.1 | 58.88 | 15.22 / 59.02 | 16.17 / 51.71 | 15.08 / 60.32 |
| Handoff | 3392 / 49 | 4.82 | 6099 | 5494 | 25.57 | 47.05 | 17.02 / 47.35 | 16.04 / 53.03 | 17.22 / 46.22 |

Device MB/interval from NVMe read-sector deltas; first-output traffic is total MB before decode, not divided by 511. No prompt costs hidden in the decode rate. Initial placement comes from the actual 28x512 membership mask immediately before each first measured step. Both oracle orders at the same 5500-position budget again agree. Cold turn 14.59 tok/s. Six warm transitions pooled 15.063 tok/s at 60.63 device MB/step; all seven 14.993 at 61.38. Growing context and domain changes did not flush the pool. High membership is not a guarantee of reuse; the next reasoning request actually read more. The separate repeated-restore control verifies Continuum state restoration with independent GPU expert preservation. No reason to reset the pool, persist an additional expert image, or modify checkpoint semantics.
