# N41-A Convergence: native execution and physical delivery

Starting point `f9ae1a96c`, ordinary native Nano decode on RTX 3060 SM86, i5-12400, single-channel DDR4 and Foxin NVMe. Clean archive of committed main to exclude the existing local N39-C and unrelated work. No draft, speculative tokens, new target quantization, expert skipping or predictor. No change to Continuum format, recurrent state, Lightning selection or canonical BasinKV. One server, one slot. MB is decimal; GPU and host allocations are MiB. Times below are per interval between emitted outputs, excluding the first output and checkpoint or prompt work unless stated otherwise.

## Decision

The narrow SM86 compact up specialization is retained. The native ready-group dispatcher is retained only behind `BEL_NEMO_NB35_GROUPS=1` for the supported short Nano profile. The research projection events and separate SSD transfer units are not enabled. No CPU placement was validated. The matched diverse results are 16.031 original, 16.319 up-only and 16.648 with the research group implementation. The integrated native grouped build was checked separately, not substituted into those pooled numbers. No sustained 20-25 tok/s milestone, <27 ms controlled wall milestone or full storage overlap. The most important measured limit is the ~0.38-0.62 ms authoritative layer window vs ~2.1 ms per SSD pair before final DMA. Real earlier execution recovers about a millisecond, not the remaining tens of milliseconds.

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

### Context-dependent contention check

In separate 64-output instrumented empty restores, 4K had 4,843 reads in 63 intervals, no timely whole pairs, 140.47 ms/step inclusive SSD path. At 1,047,552 populated tokens, 4,051 reads, 207.54 aligned expert MB/step, 863.37 MB BasinKV teardown total (~13.70 MB/step), exact S2=16 indexer zero SSD, 229.43 whole-device MB/step. The 16-interval near-1M calibration yielded queue p50/p90 2.134/3.547 ms per pair. In 47 held-out intervals, elapsed W predicted capacity 568, with 558 of 2,019 actual pair completions before W (546 inside the per-layer count cap). **This is not 558 transfers hidden by kernels.** In all 63 intervals the route-to-shared windows were 115.321 ms/step but intersected only 21.164 ms of kernels, 10.535 of memcpy, 27.039 either. Of the 158.743 ms/step observed SSD service, only 14.126 intersected kernels. There was substantial other waiting, including shared SSD traffic; not all gaps can be attributed to KV. Replacing each W sample with only its kernel union before fitting gives zero whole-pair capacity again. The 89.669 ms inclusive late expert path in this cold sample excludes stalls already inside the competing mixer. Do not optimize the elapsed overlap ratio. The prototype uses the conservative short windows, never a longer deadline because a competing read is slow. The longer ordinary ladder below is a different measurement.

## P3/P4. Intra-layer dispatch experiments

1. Re-enable the existing two-map graph, using -1 for missing ranks. Run resident ranks and the mixer before the fill join, add unweighted disjoint results before reduction. Identical 64 IDs and ordered routes at 4K, but 185.713 -> 186.185 ms/interval cold with CUPTI. The 143.03 -> 142.17 ms gap was not a wall win. Do not pay for two full graph branches by default.
2. Instead, bridge the existing host fill callback and the graph with a fixed 768-float input, 256 KiB staging, and 768 floats per physical GPU slot (~5.18 MB at 1685 slots). CUDA graph addresses stay stable; io_uring and group launches remain outside capture. The backend records the input dependency after enqueuing the independent path. A separate nonblocking compute stream waits on recorded events, never a polling kernel. Input quantization runs once. Each group uses the existing operand rule, native compact up, fused tanh softcap, ReLU-square, original Q8_1 construction and an ordered four-warp compact down. Results scatter by slot; gather uses the authoritative slot vector. The existing weighted reduction sees its original ten ranks, never completion order. One staging area suffices because launches on this stream are ordered; no double buffer, GPU spin queue or additional pinned cache. The GPU never reads a recycled host stage. One CPU owner drains already-ready CQEs together, otherwise waits for completion while submitted kernels execute. The normal event join precedes the next graph use. No duplicate expert shadow or skipped rank.
3. Mode 1: wait for all and issue one group, controlling for the different graph and kernels. Mode 2: unconditional resident, RAM and then completed groups (diagnostic). Mode 3: online approximation to the offline budget. Use per-layer W from 128 structured calibration steps, 166 us final DMA, initially 2097 us per pair plus 230 us margin and 1/16 lagged service update. The online count uses W without subtracting S; this still gives zero on this hardware. Merge RAM and hits if 155 us per promotion fits W + 60 us of issue slack. If the whole demand fits too, avoid a split. Otherwise issue resident hits before waiting for promotions when they are predicted late. Host saves are covered by the real readiness event, not separately forecast by this rule. This is a short-context policy, not an online model of KV contention. No speculative demand, target changes or withheld reads.
4. Mode 4: keep the same full-pair SSD transfer. Record an event after the complete compact up copy. For the last available SSD group schedule up, activation and operand construction as soon as that event permits; down waits for the corresponding down DMA. The input and scratch are ordered on the same compute stream. No extra SSD requests.

Cold 4K on the same first 63 intervals (4,843 SSD pairs), bitwise teacher tests separately: 28 groups/step in V3 versus 107.10 in mode 3. The first group began before last DMA in 22.81 layers/step. Measured grouped kernels before last DMA: 2.469 ms/step mode 3 and 2.678 mode 4. The final group up launched during the final down copy in 1,409/1,410 SSD-bearing layers in mode 4. Estimated exposed SSD + DMA: 140.47 / 139.23 / 142.85 ms respectively. This last run also had teacher capture and is diagnostic, not a matched speed comparison. Copy overlap is real and still too small. Under grouped launch the old host finish timer is almost zero because the wait moved into dispatch. It is **not** an exposed-latency metric.

### Matched structured ablations

Same fresh process, one 512-output request per arm, same 5376/11776 allocations. All matched the N40 digest and MCT1. With the fast up kernel, DSO present for all these arms, no CUPTI in these timings:

| Arm | Overall tok/s | Late | Device MB |
|---|---:|---:|---:|
| Mode 3 first | 16.634 | 16.454 | 55.082 |
| Mode 1 wait-all fused | 16.370 | 16.165 | 54.811 |
| Mode 0 unsplit | 16.413 | 16.199 | 54.540 |
| Mode 3 repeat | 16.623 | 16.378 | 54.545 |
| Mode 4 up-ready | 16.661 | 16.469 | 54.857 |

Separate matched instrumented runs, mode 3 / mode 0: 16.310 / 15.736 tok/s. 26,680 / 14,308 expert groups across 14,308 layers, 8,539 SSD pairs in each. Mode 3 started before final DMA in 7,759 layers. Useful expert kernel union before final DMA 1.240 / 0 ms per step, shared end to weighted reduction 34.878 / 37.098, exposed host 4.949 / 5.284, exposed SSD + DMA 26.648 / 28.540. The difference in exposed time includes run-to-run service variation, not all explained by overlapping kernels. Mode 4's additional 0.03-0.04 tok/s over mode 3 on one short run does not establish a projection-specific improvement. No permanent projection pager. The control order and small sample do not support significance claims. The 4K grouped and up-ready teacher arms, including both fresh combined-patch rechecks, matched IDs, logits, attention and MCT1 byte for byte.

The independently recompiled combined research patch ran the complete diverse suite with mode 3. Compared to the fast up-only control, each of the five cold workloads improved in this sample. Matched all six digests and route traces. Code 16.446, reasoning 15.685, prose 18.139, structured 16.795, transition 16.363, warm 16.906 tok/s. **Cold pooled 16.648 vs 16.319**, 55.32 vs 55.31 MB/interval. This is ~1.21 ms/step gained without making bytes disappear. Additional populated tests: 128K 9.981 vs 9.883 and near-1M 8.614 vs 8.774 (late 10.197 vs 10.354). Both matched their original tokens and routes. In the latter the read delta also rose to 91.24 vs 89.49 MB/step. Do not enable grouping globally from these results.

### Retained native opt-in

The engine now supports `BEL_NEMO_NB35_GROUPS=1` (or `--env NB35_GROUPS=1` in `n24_bench.py`). It is **off by default**. This is the mode 3 execution architecture, not the experimental DSO, not an extra CUDA dependency and not a graph-wide replacement. The CUDA registry supplies `ggml_cuda_n35_issue` without changing the existing codec ABI. The shared NB35 warp reduction feeds either the ordinary path or the group's fused activation. The native integration calls the existing CUDA Q8_1 activation builder (including padded latent storage), not the research DSO's standalone operand routine. An older backend without the capability cannot enter the grouped path. The private graph bridge is one context per engine, one decoder slot in these tests. The single-token plan requires the existing NB35 single pass, one SM86 device and group, synchronous V3 whole reads and no prefetch or oracle; multi-token prompt kernels retain their original graph. No release-profile change.

The online integrated scheduler specializes the offline result: whole-SSD allowance is fixed at zero for these short windows. It adapts to the current promotion count, dispatches early when that count exceeds the window, and uses real CQEs and copy fences, not predicted arrival times, to admit work. The diagnostic EWMA remains a research comparator, not necessary to assign a nonzero whole-SSD budget. The native target does not delay SSD submission, busy-wait on device, or re-order the final weight application. Backend event -> compute wait protects latent input; copy event -> compute wait protects each promoted group; compute event -> backend wait protects the gather. The next layer's route synchronization is before slot reuse. The graph buffers share one GPU lifetime with the cache. `wait_before_us` excludes work inside group dispatch; compare actual intervals.

Initial direct integration: structured 16.756 tok/s. Separate CUDA capability: **16.777 tok/s** (16.561 late, 54.572 MB/interval). Both fresh builds matched the reference structured digest and routes and the 4K and near-1M 64-output teacher files. The six-domain patch campaign and 128K stress test above are evidence for the algorithm, not a claim that the final backend binary ran the entire grouped ladder. Only the up-only path has that full ladder. Use the named opt-in for replication, not the test patches.

The final shared-declaration rebuild measured 16.784 tok/s (16.564 late, 54.540 device MB/step) on structured, again matching the original digest, full route trace and 4K teacher files. Disabled-path 4K teacher control also matched. The code-style mapping check and `ty` with the benchmark interpreter passed. No claim of a full upstream test-suite run.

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

Repeating all seven turns with the retained optimized up kernel and the published `--cases agent` driver matched all per-turn token hashes, the full ordered route payload and all 3,954 membership masks byte for byte. Pool and oracle bytes were unchanged. Overall rate 14.993 -> 15.246, device 61.384 -> 61.376 MB/interval. Warm six-turn rate 15.063 -> 15.313. Turn rates in order: 14.85, 14.29, 14.96, 14.92, 15.20, 15.47, 17.38 tok/s.

## End-to-end results and correctness

Ordinary short suite, 4096 capacity (not a populated 4K prompt), 53-106 prompt tokens, `-ub 32` with the ordinary BasinKV guard. Same corrected N40 prompts, greedy seed 42, high effort, no prompt cache, no EOS override. Separate server per cold case; warm follows transition on the same server. The reference is the archived N40 control, not a concurrent timing. Each request returned 512 outputs and matched both ID/text SHA-256 and every post-header route record, including both requests in the transition trace. Late excludes outputs 1-128. p10 uses rolling 64 intervals.

| Case | N40 tok/s | Retained up tok/s | Late | p10 | Device MB/step |
|---|---:|---:|---:|---:|---:|
| code | 15.806 | 16.108 | 16.721 | 13.282 | 56.980 |
| reasoning | 15.125 | 15.440 | 15.927 | 14.007 | 61.602 |
| prose | 17.457 | 17.762 | 18.318 | 15.101 | 46.621 |
| structured | 16.149 | 16.393 | 16.156 | 13.487 | 54.897 |
| transition | 15.796 | 16.065 | 16.369 | 12.905 | 56.458 |
| warm | 16.331 | 16.630 | 17.471 | 14.594 | 54.029 |

Cold pooled 2,555 intervals **16.319** vs 16.031 (+1.8%), 55.312 vs 55.140 device MB/step. Warm cross-domain **16.630** vs 16.331. Small wall deltas, single passes with no confidence interval. No reduction in requested bytes from the kernel. The 20-25 tok/s diverse milestone and full overlap are **not** achieved. A longer 4K control (60 preserved repeats, 300 intervals, zero GPU misses) gave 34.329 vs 34.566 ms including first-after-restore costs; 32.189 vs 31.447 ms for the remaining 240. Do not report these repeats as sustained diverse speed. A separate specialized down experiment reduced named GPU work to 1.354 ms/step and passed the same teacher check but yielded 33.979 vs 33.686 ms over all 50 intervals and 31.313 vs 31.409 ms over 40 non-firsts. No robust additional wall win; leave it out.

### Populated Continuum ladder

All seven `nemo_*_analysis_v1` restores used pinned existing checkpoints, no prefill or mutation, `prompt_n=0`. Empty experts at start. Greedy 256 outputs (512 near-1M), first pending output excluded from timing. N40 profile by rung: GPU/host/BasinKV MiB 5760/12288/512, 5632/11264/544 (32K and 64K), 5504/10752/1056, 5376/9984/1536, 4864/9728/1280, 4864/8192/1536. p10 uses rolling 16 intervals. Peak = cgroup host / sampled VRAM MiB, no cgroup swap. The first throughput column is N40; on some reference rungs N40 also had a rank interposer. Expert MB is aligned direct demand from the final measured lookups; device MB includes all sector deltas, not only model traffic.

| Populated | N40 | Retained up | Late | p10 | Expert MB | Device MB | Restore ms | Peak MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4K | 10.321 | 10.345 | 15.716 | 6.789 | 102.78 | 106.31 | 104.2 | 13682/11685 |
| 32K | 11.659 | 11.557 | 18.260 | 6.575 | 89.45 | 92.31 | 459.9 | 13945/11595 |
| 64K | 11.833 | 11.949 | 18.766 | 8.852 | 84.15 | 86.99 | 831.5 | 13968/11629 |
| 128K | 9.787 | 9.883 | 12.867 | 5.939 | 115.93 | 118.63 | 1741.8 | 13958/11555 |
| 256K | 9.304 | 8.987 | 13.988 | 5.213 | 89.58 | 98.19 | 1893.8 | 13962/11537 |
| 512K | 8.078 | 8.310 | 12.041 | 5.491 | 91.27 | 101.22 | 3779.4 | 13904/11235 |
| 1047552 | 8.806 | 8.774 | 10.354 | 6.977 | 80.71 | 89.49 | 7706.1 | 13695/11635 |

All full ID files and ordered MCT1 payloads (excluding header) matched N40. Near-1M added 3409.37 MB BasinKV read traffic (~6.67 MB/interval); the indexer had zero SSD reads there. Long-context speed does not uniformly improve, notably at 256K. Separate 64-output teacher validation at 1,047,552 also matched baseline for every captured logit, attention byte, ordered route and token. No blanket logit-parity claim on the intervening rungs. The short split and rank dispatch tests deliberately do not change the stateful mixer, the checkpoint representation or routing probabilities. No speculative or deferred N39-C edits used.

## P7. Integration boundary and limitations

The authoritative selection and mixture weights never leave the original reduction graph for a second routing decision. The prototype dispatch point receives a protected slot for each selected identity and the 768-element pre-mixer shortcut latent. It writes an unweighted 768-vector per selected slot, which the device gathers back in original rank order. This separates physical completion order from numeric reduction order. The active paths are GPU resident, host-to-device promotion and SSD-to-host-to-device delivery. The coordinator note proposes the same per-rank output contract to the CPU side. It would require a host lifetime fence, operand transfer and an actual completion estimate including return DMA before choosing a CPU placement. No automatic CPU assignment or invented CPU throughput. Helium's backend and measurements were not present in the shared checkout or coordination channel during the run. No CPU/GPU integration, CPU parity or heterogeneous speed claim. No general persistent GPU queue, tensor-core replacement, recurrent rewrite, new quantizer or speculative decoder is shipped.

## Research checkpoints

Local 2026-12-30 IST, remaining five-hour / weekly quota from actual Codex `/status`, not estimated burn. Startup 13:41-42 99/100%; 13:54 81/97%; 13:57 76/96%; 14:07 62/94%; 14:11 57/93%; 14:26 38/90%; 14:40 31/89%; 14:55 26/88%. At ~30 min the zero-miss control and matched activation gains justified the pipeline and ladder. At ~60 min the short grouped repeat and measured exposure justified the combined-patch recheck and opt-in native trial. GPU jobs serialized with both coordination locks, user scopes MemoryMax=14G, MemorySwapMax=0. No raw traces, prompts from private captures or model artifacts committed.

15:09:39 IST (near the 90-minute review): 3% five-hour, 85% weekly remaining. No new trials; finish the already queued final declaration rebuild checks, document and push. No Helium handoff received by this checkpoint.

## Reproduction

Test fixtures are local, not release assets. Never run the test patches on a checkout with deferred edits. Use a private archive of `f9ae1a96c` for the starting point or `8259a0260` for the retained kernel, and diagnostics from the report revision. Same Flash Attention, tensor overrides, BF16WIN flags, routing, N35 controller and capacities as [N40](N40_FORESIGHT.md). The original experiment changed the CUDA object only and relinked the matched libraries. A clean build of the same sources is simpler:

```bash
umask 077
R=$HOME/Betelgeuse
D=$HOME/bench/n41a-repeat
mkdir -p "$D/source" "$D/runs"
cd "$D"
git -C "$R" archive 8259a0260 | tar -x -C source
run() { systemd-run --user --quiet --scope -p MemoryMax=14G -p MemorySwapMax=0 flock -w 1800 "$HOME/bench/n41-gpu.lock" flock -w 1800 /tmp/betelgeuse-gpu.lock bash -ec 'test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; exec "$@"' run "$@"; }
run cmake -S source -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBEL_GLIMMER_BASINKV="$HOME/basinkv" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_CCACHE=ON -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_INKLING2_ENGINE=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
run cmake --build build --target llama-server -j4
S=$R/scripts/nemochonk
short() {
  local out=$1; shift
  run env LD_LIBRARY_PATH="$D/build/bin" python3 "$S/n24_bench.py" "$D/$out" --binary "$D/build/bin/bel-server" --host 11776 --gpu 5376 --env REUSE_EPOCH=1 --env REUSE_SLOW_PWR=1.5 --env REUSE_SLOW_HL=128 --env STABLE_INDEXER=1 --env SCHED_MODE=6 --env EXP_SEG_KB=0 --env LAYER_PREFILL=0 --env N29=1 --env NB35=1 --env SENTINEL=1 --env NSS="$HOME/bench/n36/experts.nb35" "$@"
}
short ordinary
```

### Optional timing tools

The watch patch is Linux/CUDA research instrumentation only. Use V3, single-slot whole compact reads and no asynchronous workers or sliced prefetch. The counters distinguish R (host IDs), P (end of launch plan), D (SSD target), S/E (submit call), C (owner observed completion), H (RAM promotion), F/J (enter/leave ordinary finish). The final branch in `n41_windows.py` analyzes the ordinary single-pass or two-map control, not the experimental group dispatch. Refuse partial inputs, dropped CUPTI activity or unmatched IDs. The collector uses the installed CUDA 13 activity ABI. Never publish `watch`, membership masks, CUPTI records or raw captures.

```bash
(cd source && git apply "$R/research/nemochonk/n41-watch.patch")
run cmake --build build --target llama-server -j3
run ccache g++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC -I/opt/cuda/include "$S/n41-activity.cpp" -L/opt/cuda/lib64 -lcupti -o cup.so
mkdir -p timed turns
N41_WATCH="$D/timed/watch" N40_SEED="$D/timed/seed" CUP_OUT="$D/timed/cup" CUDA_INJECTION64_PATH="$D/cup.so" short timed --cases structured --env PROFILE="$D/timed/prof"
run python3 "$S/n41_windows.py" timed 511 128 --csv private.csv
run python3 "$S/n41_projections.py" timed/structured.mct 511 5500 --seed timed/seed
N40_SEED="$D/turns/seed" short turns --cases agent --env PROFILE="$D/turns/prof"
for end in 567 1129 1691 2260 2832 3394 3954; do
  run python3 "$S/n41_projections.py" turns/agent.mct 511 5500 --seed turns/seed --skip-tail $((3954-end))
done
```

The turn ends above are exclusive trace positions, not context lengths. Verify two initial evaluations and sum actual `prompt_n + n - 1` for each turn before using those positions. Set `N41_API=1` only for the separate API-cost run. For N40's five cold starts and warm transition, use its original masks and trace prefixes as described in its seeded replay section. All timing, seed and parity runs use new output names.

### Continuum and teacher runs on this host

`~/bench/n41a` contains the private N40-derived driver (`go.py`, `base.in`, `job`, `long`, `hook.so`), not a downloadable dependency. It uses the existing local `n37/ab_1m.py`, `n35/hook.so`, `n37/kv4k_*` sides and pinned analysis refs; do not alter those refs. For a fresh sibling D copy the drivers only, set their working directory to D, and use the compiled `cup.so`. `long` wraps `job` itself. No N31 rank preload in the ordinary timed controls. The per-rung parameters, `expert_mode=empty` on the first restore, `preserve` on subsequent restores, `cache_prompt=true`, one pending token, seed 42, temperature zero, ignore EOS and `prompt_n=0` check follow N40. Use different name prefixes for each binary. Example calls:

```bash
./long resident 4k 6,6,6,6,6,6,6,6,6,6,6 bin=build/bin
./long resident_gpu 4k 6,6,6,6,6,6 bin=build/bin cup=1
N41_API=1 ./long resident_api 4k 6,6,6,6 bin=build/bin cup=1
for k in 4 32 64 128 256 512; do ./long a$k ${k}k 256 bin=build/bin; done
./long a1 1m 512 bin=build/bin
N41_WATCH=1 ./long teacher_ref 1m 64 bin=baseline cap=1 cup=1
./long teacher_new 1m 64 bin=build/bin cap=1 teach=teacher_ref
for f in t0.i32 logits att; do cmp runs/teacher_{ref,new}/$f; done
cmp <(tail -c+201 runs/teacher_ref/trace) <(tail -c+201 runs/teacher_new/trace)
```

Repeat teacher pair at 4K. `baseline` is a private copy of the original binary directory (instrumented for `watch`). For the additional 300-interval resident control use 61 comma-separated sixes. `stages.py`, `timing.py`, `overlap.py`, `kernel_windows.py` and `tab.py` in the private directory compute the stage, arrival, interval-union and summary tables. `overlap.py` takes the timed structured directory and CSV. The pure-work check replaces shared-end elapsed time in each training row with the union of all kernel intervals clipped to [R, shared end]; this is a diagnostic screen, not a replay of the controller or a new timing result.

For the retained native path use a separate clean archive of the integrated main commit and the same build commands. No `n41-watch.patch`, DSO, CUPTI or other patches required. With the helpers above:

```bash
short native_structured --cases structured --env NB35_GROUPS=1
short native_all --env NB35_GROUPS=1
./long native4 4k 64 bin=build/bin NB35_GROUPS=1 cap=1 teach=bteach
./long native1 1m 64 bin=build/bin NB35_GROUPS=1 cap=1 teach=tb1
./long control4 4k 64 bin=build/bin cap=1 teach=bteach
```

Here `bteach` and `tb1` are greedy starting-engine teacher references for the same rung. `native_all` is the command to extend the direct integration check to the whole suite; the diverse grouped numbers reported above come from the separate mode-3 test binary. Short benchmark scripts set their own `BEL_NEMO_` environment. Use `--env NB35_GROUPS=1`, not just a shell export for those scripts. For a server launched directly with the named N35 profile, the new flag is `BEL_NEMO_NB35_GROUPS=1`. Leave it unset for the up-only default.

### Experimental rank dispatch only

[n41-ready.patch](n41-ready.patch) is a disabled, standalone research experiment, **not** an engine default. Apply it only to the instrumented archive above. It uses a weak research entry point supplied by a trusted local CUDA library to isolate the trial. The group bridge uses the same NVCC flags as `mmvq.cu` and no uploaded weights. Fixed Nano shapes, CUDA SM86, default single-slot N35 profile, V3, `EXP_SEG_KB=0`, no extra workers, no prefetch. Do not use multi-token, arbitrary models, production traffic or other backend combinations. No public API or release build changes. Only use the DSO on the single process running this test. Do not preload an untrusted binary.

```bash
(cd source && git apply "$R/research/nemochonk/n41-ready.patch")
run cmake --build build --target llama-server -j2
run python3 - <<'PY'
import json, pathlib, shlex, subprocess
p = pathlib.Path('source/ggml/src/ggml-cuda').resolve()
c = next(x for x in json.load(open('build/compile_commands.json')) if x['file'].endswith('/mmvq.cu'))
a = shlex.split(c['command'])
subprocess.run(['ccache', *a[:a.index('-x')], '-I'+str(p), '-shared', 'source/scripts/nemochonk/n41-groups.cu', '-o', 'groups.so'], check=True)
PY
for m in 3 1 0 4; do
  LD_PRELOAD="$D/groups.so" short mode$m --cases structured --env N41_MODE=$m --env PROFILE="$D/mode$m/prof"
  cmp <(tail -c+201 mode$m/structured.mct) <(tail -c+201 ordinary/structured.mct)
done
```

For separate CUPTI runs combine `N41_WATCH`, `CUP_OUT` and `CUDA_INJECTION64_PATH` as in `timed` with `LD_PRELOAD` above. Use `python3 "$S/n41_groups.py" <folder> 511` (63 for the short populated runs). It verifies projection grouping and computes clipped interval unions, not host enqueue duration. Preserve the hook preloads in the teacher comparison and prepend `groups.so`. The private `validate.py` copies `go.py` with this injection; `proof3` and `proof4` use an independently rebuilt combined diagnostic patch after the original isolated DSO trials. The combined patch adds profile guards and removes unused down-kernel tuning branches. No production code depends on these diagnostics.
