# N35 - FluxAeros Sentinel: deep residency and direct compact execution

**First milestone only. Do not release as a default.** The corrected, populated 128K ordinary analysis control went from 12.39 to **14.00 tok/s** (+13.0%) with 88.60 to **74.71 physical MB/step** (-15.7%). No 16-18 overall, 20 or sustained 23-25 tok/s result. No speculative decoding, MTP, expert omission, new quantisation, changed attention, new 128K prefill or long training run. Short and long diverse continuations are still expensive. This is an opt-in experiment on one RTX 3060 SM86, i5-12400, 15.4 GiB host, Foxin NVMe/btrfs, not a general speed guarantee.

Starting assignment `83b2b3eb9`; actual main and origin/main on entry `33dd18bfc` with Helium's BasinKV correction `ef0b14767` already landed. Used the [N34 handoff](N34_BASINKV_CANONICAL.md), including the explicit GPU release. One compute owner, private work in `~/bench/n35`, systemd user scopes `MemoryMax=14G MemorySwapMax=0`, ccache build. All sampled scoped swap counters were zero. No branch, worktree, default-profile change or modification of the concurrent BF16-window, INT8, model, internal-ops, conversion or roadmap edits. N35 code commits: `56b29e36e` (NB35) and `6019ce7da` (Sentinel, shared saved-tier replay). This report follows those commits.

## Exact control and counting rules

- Inspected `~/.cache/betelgeuse/continuum`, pinned ref `nemo_128k_analysis_v1`, manifest `529d1a192cba7120eb027df9c521715a2b83aa100508ee2125be0e8d14478e13`, tokens SHA `94fc2db68192e7ed508830143bdcc490b652646eeee93031a72c75a5eb0e6569`, BEL_EXP1 SHA `5a306e10e575e0b16908677b00af69a589a6d797dda74a2cfb0ce64f7f564c35`. Verified via the actual server restore, slot 0, saved experts, reuse-policy restore off, checksum verification on for the first control. `1,403,739,678` context bytes, `325,255,168` H2D, `10,946,150,400` separate raw expert reads, `5,631,836,160` expert H2D. First verified restore 13.243 s including 8.373 s experts. No restore charged to decode. All long requests checked `cache_n=131072`, `prompt_n=0`, 1,685 GPU + 1,590 host identities and pending FP32 SHA `33edd654a3b5954eeab39fa730dd34e5d34114f94e46c807b7375c87d79de306`.
- `BEL_NEMO_STABLE_INDEXER=1`, F16 K/V, ZC BasinKV 1,056 MiB. N34 validated the saved prefix **not** the N33 continuation `45710977d72eb3f6`. Fresh A matched N34 `fix_zc` full logits and tokens by `cmp`, corrected digest128 `7bd2690cfe18cb36`, 536,870,912 bytes SHA-256 `23cfa3aca62f63b966213636ea04b3d77aaa18674d2940343043300dbd716b4f`. A/B/X/S parity captures matched all floats, all generated token IDs and ordered decode records (SHA-16 `d92fcfec5b9883de`). MCT1 has a 200-byte header here: offsets 145 and 153 can differ between builds. Compare actual records, not timing fields. The restored stream has 28 two-token probe rows before the final 744,016 bytes. Every timing arm matched all tokens and records without writing logits.
- 512 outputs = one pending or prompt output plus 511 decode intervals, 28 x 10 demands per interval. Temperature zero, seed 42, ignore EOS. Full-vocabulary FP32 capture **before** teacher substitution. Times from streamed outputs 1-512, sustained 128-512, p10 over stride-one rolling 16-interval rates. No tail selection. Decimal MB per interval, allocations MiB. Logical demand here is the exact on-disk representation requested by the pager. Device = whole `nvme0n1` sectors read x 512; RA = device / demand. Device includes other files and any unrelated system activity. No claim of per-inode attribution. Process = `/proc/PID/io` read_bytes. No KV SSD reads on the RAM ZC profile. Host wait = delta in cumulative exposed pager fence; includes CQ processing and copy issuance. Not equal to disk service time. CPU callback slices overlap GPU work.

## Ordinary populated analysis

A: N25 raw 10,240 MiB host, K=4,887. B: NB33 11,008 MiB, K=5,250. X: NB35 same bytes, same N25 controller. S: X with Sentinel. All 5,376 MiB GPU, same saved placement and clean history. Fresh process per row, sequence A B X S S X B A, no CUPTI or logits hook in these timings. Each rate uses all 511 intervals. The larger host arena is **part of the change** vs A. Compare B/X/S for same-budget execution and policy effects. See below for separated capacity and format effects.

| Arm | Overall | After128 | p10 | Median | Demand | Device | RA | Process | Fence ms | Other ms | Mean pairs | RSS / scope / VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 12.40 | 13.78 | 8.88 | 12.56 | 87.11 | 88.63 | 1.017 | 88.32 | 50.68 | 29.96 | 4849.54 | 12084 / 13682 / 11637 |
| B1 | 12.96 | 14.48 | 9.39 | 13.31 | 75.91 | 77.24 | 1.018 | 77.20 | 43.87 | 33.27 | 5192.22 | 12836 / 13836 / 11643 |
| X1 | 13.81 | 15.44 | 10.14 | 14.13 | 75.91 | 77.25 | 1.018 | 77.15 | 41.26 | 31.16 | 5192.22 | 12822 / 13867 / 11641 |
| S1 | 14.01 | 15.61 | 10.42 | 14.33 | 73.32 | 74.66 | 1.018 | 74.59 | 41.58 | 29.80 | 5192.19 | 12823 / 13870 / 11641 |
| S2 | 14.00 | 15.63 | 10.49 | 14.30 | 73.32 | 74.76 | 1.020 | 74.60 | 41.58 | 29.86 | 5192.19 | 12839 / 13938 / 11641 |
| X2 | 13.76 | 15.44 | 10.07 | 14.22 | 75.91 | 77.38 | 1.019 | 77.15 | 41.46 | 31.20 | 5192.22 | 12827 / 13941 / 11641 |
| B2 | 12.94 | 14.45 | 9.33 | 13.31 | 75.91 | 77.36 | 1.019 | 77.18 | 44.00 | 33.30 | 5192.22 | 12826 / 13692 / 11643 |
| A2 | 12.38 | 13.79 | 8.91 | 12.46 | 87.11 | 88.56 | 1.017 | 88.40 | 50.89 | 29.92 | 4849.54 | 12052 / 13810 / 11637 |

Pooling equal intervals, A/B/X/S overall 12.387/12.950/13.785/14.003; sustained 13.783/14.468/15.436/15.620. X vs B +6.4% at identical logical demand and residency. S vs X +1.6%, not the entire A-S difference. Non-fence cost B vs A +3.34 ms on corrected attention; X removes 2.10 ms of that, S removes another 1.35 ms. The observed fence also changes: I/O, copy issuance, system conditions and overlap are not separable from the fence alone. Only two timings per arm; no significance claim.

| Arm | ms/step | ID sync ms | Plan ms | Upload ms | GPU hit % | Host hit % of all | Combined % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 80.73 | 16.47 | 0.08 | 2.63 | 68.82 | 21.87 | 90.69 |
| B | 77.22 | 19.72 | 0.08 | 2.73 | 68.82 | 22.78 | 91.60 |
| X | 72.54 | 17.82 | 0.08 | 2.57 | 68.82 | 22.78 | 91.60 |
| S | 71.41 | 18.06 | 0.13 | 0.80 | 68.82 | 23.06 | 91.89 |

Two additional no-logit, full-length controls with identical tokens and routing: **10,240 MiB S** (K=5,001) 13.45 tok/s, 78.82 requested, 80.21 device MB/step, 44.99 ms fence vs A pooled 87.11 requested, 88.60 device MB/step and 12.39 tok/s; **11,008 MiB raw N25** (K=5,128) 12.92 tok/s, 81.26 requested, 82.58 device MB/step, 47.26 ms fence vs S pooled 73.32 requested, 74.71 device MB/step and 14.00 tok/s. One run each; these control for host size, not a new paired significance claim.

Host ID sync includes the previous compute, not just the 40-byte route readback. Plan covers lookup planning, upload includes host replacement, DMA submission and other callbacks. `step - fence` includes all the above plus graph dispatch, head and sampling. CPU process time is separate: server `/proc/PID/stat` process user + system ms per interval, second pass A/X/B/S 29.22+3.48, 30.45+2.99, 32.56+3.19, 28.88+3.21 respectively. Sampled every 40 ms across the request (including setup and final counters), summed over threads, not exclusive kernel or sampling time. Scope peaks include file cache and sampler clients. VRAM is the larger pre/post sample, not an allocator high-water mark. These peaks leave little headroom; this is not a safe enlarged prefill profile.

## Why NB33 lost time and what NB35 changes

N33's historical wall accounting on **its own** workload: ID sync +4.16 ms, plan +0.02, upload +0.52, other residual about +1.2 = about +5.9 outside the fence. Device minus requested went from 2.50 to 6.91 MB/step, reducing a 14.60 MB saving to 10.20 physical. Re-parsed archived N33 cold CUPTI (47 steps): up unpack 3.872, full down unpack 1.533, mapped sparse down reconstruction 1.192, victim up pack 0.506 and down pack 1.325 ms = 8.428 ms of kernels vs +8.435 ms total kernels. Despite fewer copied bytes H2D+D2H activity rose 3.06 ms. These are sums over concurrent streams, **not** extra wall time. There is no exact attribution of the last residual to an individual kernel. The old continuation is only a forensic reference.

Matched **corrected** 511-interval CUPTI activities, separate runs with full FP32 capture except as marked. Units ms/step or MB/step. Union merges CUDA kernel and memcpy intervals; mapped system reads are not memcpy records. Not PCIe bus counters. MX includes both native routed matrix-vector projections. Small timing differences vs the uninstrumented runs are not controller effects.

| Arm | Kernels | MX | H2D MB | H2D ms | D2H MB | D2H ms | Union ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 27.94 | 3.55 | 292.16 | 14.53 | 61.19 | 3.33 | 39.25 |
| B | 33.95 | 3.57 | 204.98 | 10.65 | 59.11 | 3.41 | 42.57 |
| X | 28.39 | 4.05 | 282.06 | 14.13 | 59.11 | 3.27 | 39.21 |
| S (no logit file) | 28.49 | 4.07 | 282.06 | 14.04 | 58.93 | 3.21 | 38.85 |

B had 87.30 up expansions/step (2.574 ms), 39.86 full down expansions (0.785), 28 sparse mapped down launches (1.023), 17.96 victim packs (0.296 up + 0.786 down). Total 5.464 ms vs A/B kernel increase 6.005. The direct landing already removed SSD-loan packs. It did **not** remove the serialized H2D-to-scratch, expand, scratch-reuse dependency, loan-table copies, strided down transpose or victim GPU conversion before writeback. N29's occupancy counter and pager clocks still run in X. No change to the graph boundaries, ID fence, scheduler, critical mixer path or read segmentation was needed. X buys simpler execution by giving up selective mapped down delivery: about 77 MB **more** explicit H2D than B. Identical read counts, identities and saves on B/X isolate the execution change; the ABBA-style wall comparison is more meaningful than subtracting activity sums.

- `NB35`: fixed page-aligned trusted scratch format, distinct magic. Same 3,227,648-byte stride as NB33 (788 pages, 1,024 bytes padding), same N29 up layout. Store down codes in native dot order instead of transposing into nibble columns. Keep the exact base and four-bit differences for 32 output rows at fixed input block, lay out the differences by adjacent row pair then block. Up retains base + two bitplanes for 24 blocks. Preserve all native nibbles including signed zero. `n33_pack --rows` verified all 14,336 pairs (47,915,728,896 native bytes) by full pack, unpack and `memcmp`; separate existing NB33 conversion also verified. The sidecar header is **not** content authentication. Only use a trusted matching bank. Existing destination and invalid source rejected.
- Two direct copies to/from the final bank slots on decode; no scratch in the hot path, no mapped down reconstruction and no repack for victim D2H. Same host landing pointer exchange. Decode-only consumer uses aligned `int2` code loads, the original table and DP4A sequence, E8M0 and Q8_1 factors and the **existing** warp/block reduction and accumulation order. No additional dot rounding, changed routing or BF16 math. The first temporary-block implementation matched bits but cost 7.946 ms of MX kernels vs 3.550 native. Aligned loads reduced that to 4.051 ms. Multi-token kernels expect raw banks: convert occupied slots with the existing single-pair scratch at the transition, not on each hit. This can be expensive at a populated batch boundary. Not a layer-major prefill solution.
- Isolated stream CUDA events over 128 real pairs, pinned host buffers, warmup then median of three passes in us/pair: rawH 142.98, rawD 146.94, pack 68.55, expand 49.78, save 205.45, promote 195.62, loan_up 108.83, directH 138.02, directD 139.50. H/D denote host-to-device and device-to-host. Save/promote include conversion and DMA; loan_up omits later mapped down. Direct uses same-length DMA only. Also packed, copied out and back and expanded 128 native device pairs bit-exactly. These rates exclude SSD and router backpressure.
- Host: one registered pool, ten native-sized landing buffers charged inside it. `H=floor((host_MiB*1048576 - 33423360)/stride)`. Raw 3,202/3,443; packed 3,316/3,565 at 10,240/11,008 MiB. Native 3,342,336 B/pair; packed 1,601,536 + 1,625,088 B before padding. GPU **still** reserves the raw slot stride (1,685 usable plus an extra physical entry); no fictitious capacity credit for unused tails. At full occupancy S can hold 5,250 complete-equivalent identities before loans vs A 4,887. Plan-mean unique = GPU + host - overlapping loans; B's partial GPU loans have complete host backing, counted once. The SSD sidecar is 46,271,565,824 bytes, not extra RAM. No page-cache tier or hidden overflow.

## Locality, compulsory reads and eviction regret

Use actual clean BEL_EXP1 initial union I and exact N25 planner. A first absent pair has to be acquired at least once, with its read still charged if prefetched. A seeded pair lost before first use does **not** contribute to that floor. A repeat miss means a prior demand, not necessarily a previous disk read. In the table `second SSD` counts only subsequent SSD reads of a key already fetched during decode.

| 511 steps, K=4,887 | Distinct | Initially absent | Touched GPU / host seeds | First hits | Lost before first | First misses | Repeat misses | Second SSD | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N33 historical | 9,384 | 6,576 | 1,445 / 1,363 | 1,457 | 1,351 | 7,927 | 8,526 | 7,765 | 16,453 |
| Corrected A | 9,016 | 6,113 | 1,520 / 1,383 | 1,477 | 1,426 | 7,539 | 5,779 | 5,025 | 13,318 |

Protected MIN holds all ten current keys simultaneously. The fixed-GPU variant replays actual slot replacements, with an ideal, disjoint host directory: remove promoted keys, offer every GPU exit to host, keep nearest next uses there. Duplicate copies cannot improve SSD hits with that GPU schedule. It relaxes temporary staging and admission, not future demand. The following are additive **differences of optima**, not a causal label for each miss. Replacement includes any remaining protocol restrictions.

| Trace | Compulsory given I | Capacity above floor | Forced GPU placement above pooled MIN | Replacement above fixed-GPU MIN | Total MB/step |
|---|---:|---:|---:|---:|---:|
| N33 historical | 6576 (43.01 MB) | 2267 (14.83 MB) | 194 (1.27 MB) | 7416 (48.51 MB) | 107.62 |
| Corrected A | 6113 (39.98 MB) | 1469 (9.61 MB) | 257 (1.68 MB) | 5479 (35.84 MB) | 87.11 |

The dominant controllable gap is replacement, not tier placement alone. First-touch / repeat demand: N33 51.85 / 55.77, corrected A 49.31 / 37.80, S 45.90 / 27.42 MB. S has 7,267 first misses (1,154 lost seeds), 4,341 repeat misses and 3,687 true second-or-later SSD reads. Exact CPU replay matched S in all 14,308 layer read counts, 44,608 uploads, 9,140 saves, 38 admission bypasses. Raw A had 9,178 saves.

| Repeat demand gap | 1-16 | 17-64 | 65-128 | 129-256 | >256 |
|---|---:|---:|---:|---:|---:|
| Historical | 1 | 868 | 4,099 | 2,880 | 678 |
| A | 0 | 385 | 2,092 | 1,951 | 1,351 |
| S | 39 | 426 | 1,171 | 1,439 | 1,266 |

The 81.9% historical share becomes 70.0% on corrected A. S removes 1,433 misses in that band vs A, including capacity. It sacrifices some short returns. **Time since exit differs from demand gap.** Track last union eviction until a miss, including lost seeds. Exit regrets at <=16 / 17-64 / 65-128 / 129-256 / >256: historical 2,207/3,502/2,312/1,488/368, A 1,565/2,201/1,270/1,362/807, S 1,010/1,567/1,058/1,158/677 (host exits tracked, bypass without a prior recorded eviction excluded). A key can miss at demand gap 90 but be regretted two steps after exit. Intervals with no return before the end are censored.

Growth at 16/32/64/128/256/511: historical 2,106/3,238/4,654/5,835/7,770/9,384; A 2,101/3,304/4,654/5,941/7,751/9,016. W64 is already near capacity before protecting delayed returns. This is neither universally compulsory traffic nor a context-length law.

### Where the next bytes go

Relative to the historical 6,200/16,453 (37.7%), the first seven routed blocks contribute 4,677/13,318 (35.1%) on A. This is not their marginal value. For each physical block, columns below are W64/W128/W511 distinct keys from the prefix, mean disjoint residency in the second half (rounded b), p50/p90 global distinct stack distance, p90 within-block distance, A misses / repeat misses / repeat misses at 65-256, and returns saved by an extra 16 / 32 slots at b. Stack distance counts distinct other keys strictly between demands, excluding first visits. Marginals are `count(b <= local distance < b+delta)` in an isolated stack, **not** predicted additive savings for shared N25. +16 costs 53.48 MB of raw payload and each saved return removes 3.342336 MB of aligned requests over 511 intervals. A separate equal-budget actual planner comparison follows.

```text
block W64 W128 W511 occ p50_90_gstack p90local demands reread medium saved+16 saved+32
3 292 372 466 279 1055 4689 265 728 327 210 54 126
4 298 370 472 308 1305 4780 288 744 349 240 74 136
5 305 380 474 288 1099 4697 275 734 347 242 64 135
7 223 294 431 249 820 4290 198 630 268 178 61 114
8 257 328 453 283 1029 4555 252 686 314 224 69 114
9 224 297 419 243 825 4197 194 598 256 172 53 108
10 180 247 361 168 677 3565 131 557 238 160 48 93
12 136 174 285 141 627 2817 90 409 170 111 40 86
13 189 258 394 190 789 3884 158 621 282 202 49 91
14 126 171 279 136 596 2540 77 400 172 119 38 66
15 131 177 262 133 611 2639 78 357 140 99 52 90
17 125 160 248 120 487 2528 70 324 117 74 54 86
18 121 149 249 129 546 2515 71 342 128 94 43 79
19 148 194 285 136 596 2908 89 413 177 117 64 108
20 143 176 291 153 626 3060 97 418 167 132 68 118
22 95 120 187 98 443 2040 50 240 100 61 52 84
23 143 186 276 149 588 3047 95 396 167 118 52 90
24 114 148 232 123 473 2578 73 300 116 67 41 73
25 165 201 308 173 772 3504 129 463 188 136 73 124
27 160 197 291 154 632 3284 110 429 180 146 81 132
28 150 188 297 167 582 3280 106 454 205 156 33 66
29 104 123 231 122 284 2439 65 320 129 91 45 73
30 125 155 297 151 479 2890 89 431 183 133 66 93
32 123 154 293 151 491 2927 91 417 172 124 39 68
33 105 140 273 146 471 2860 83 409 181 129 50 87
34 127 157 306 151 515 2936 93 455 205 152 64 101
36 160 196 292 150 649 3384 116 448 216 151 78 119
37 185 229 364 192 732 3828 156 595 285 205 54 119
```

The strongest local +16 screens are blocks 27 (81), 36 (78), 4 (74) and 25 (73), vs 28 (33). At +32, blocks 4/5/27 lead. A hard early pin could take valuable space from 27 or 36. For a global counterfactual, at fixed raw representation the 768 MiB increment reduces N25 by 895 reads (5.85 MB/step); at 11,008 MiB compact storage adds another 122 slots and saves 405 reads before reducing record size. At fixed 10,240 MiB compact storage adds 114 slots and saves 438 reads. The two smaller-memory packed and enlarged raw points are replay only.

### Common budget counterfactuals

Same I, GPU 1,685, native slot map, loans and GPU scoring, 10 full staging slots. Counts of records, **not** reported device sectors. Multiply by 3.342336 or 3.227648 and divide by 511 for requested MB/step. B and X use the N25 column at 5,250. ATLAS uses its historical four-shadow tournament; Horizon-only uses IDs; N30 and ranked Horizon use captured raw logits and alpha=4. Sentinel uses those logits and the original selection bias. No inference of non-selected ranks from MCT1. MIN protects ten. The fixed GPU pool and host arena are matched; policy metadata and compute differ (e.g. experimental shadows, one pair of codec scratch in VRAM). None of this metadata is sold as resident weight bytes.

| Host MiB / format | K | N25 | ATLAS | Horizon IDs | N30 | Horizon ranked | Sentinel | MIN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10240 raw | 4887 | 13318 | 13429 | 13159 | 12984 | 12868 | 12895 | 7582 |
| 10240 packed | 5001 | 12880 | 13151 | 12712 | 12550 | 12443 | 12478 | 7354 |
| 11008 raw | 5128 | 12423 | 12623 | 12230 | 12126 | 12036 | 12007 | 7198 |
| 11008 packed | 5250 | 12018 | 12298 | 11811 | 11744 | 11648 | 11608 | 7076 |

Sentinel is not uniformly superior: ranked Horizon beats it at both smaller K. The margin at K=5,250 over ranked Horizon is only 40 pairs (0.25 MB/step). The advantage over B is the **combination** of direct execution, fewer reads and cheaper comparisons, not a new optimistic bound. At K=5,250, Sentinel misses 8.11% vs MIN 4.95% of 143,080 accesses. On that trajectory, 73.32 MB demand minus 44.70 MB protected optimum leaves about 28.6 MB of avoidable traffic with future knowledge. Never compare A's 4,887 to B's 5,250 as a policy-only change.

## Sentinel: two different forecasts

`BEL_NEMO_SENTINEL=1` is off by default. Requires the Nano reuse pager, no prefetch slots, no Horizon. The host receives the already-expanded 512 FP32 logits via the existing N30 transfer and synchronization, not a new forward pass. In R, sorting raw scores recovered 79.39% of actual memberships. `sigmoid(logit)+ffn_exp_probs_b` from the frozen model recovered 100% on this trace. We **still** use the actual ordered IDs. This is an observation about these scores, not an alternative router. Only advisory policy data change. Reset on clean restore; no new persistent policy format.

1. Estimate a layer-local activation margin relative to the **lowest authoritative selected score**. Give full mass above that threshold and a quadratic falloff below, zero outside 35% of the threshold (scale floor .04). Normalize the whole band to ten observations. Track 16/128 half-life mass and actual demand separately, including for absent keys, plus last peak/threshold, last interval and age. A near-threshold seed can therefore survive without a decode hit. No hard division into popular and rare pools.
2. Track distinct demand over 64 ticks per layer. Adapt the mix of 16, 128 and 256 return logits from smoothed working-set breadth, not allocated context. Use layer breadth and global expansion pressure, not a static early-layer quota. Geometric blending ranks log odds, not calibrated absolute probabilities. Each selected key gets its exact GPU slot. Keep N11R GPU ranking and loan threshold 95. Sample 160 rotating host candidates, skipping selected/pinned entries. At a demotion compare incoming cost with the cheapest unprotected resident. A losing demotion can be discarded, avoiding D2H. Never veto the backing of a selected loan. Equal bytes and equal aligned reacquisition costs cancel **within** this format. No assumed layer-specific SSD bandwidth. No speculative populating of holes, extra weight reads or hidden host tier. Resident routing histories cost about 640 KiB plus 80 KiB bias and small per-layer vectors.
3. Small CPU fit, no oracle campaign: used archived N31 `code0`, `struct0`, final `warm0` and N30R `short`/`mean64k` (the last two are correlated). Snapshot previously hit keys every 16 clocks from clock 32; fit only ages >=8 with uncensored future windows. Binary target any next demand by H, six Newton steps with L2=200. Features are log shifted age, demand and band masses, prior, last gap, clipped peak, log breadth and elapsed time, age-breadth and age-long-mass interactions. Use rounded weights, replace exact train log counts with half the prior-bin index, drop common time/intercept terms and blend for eviction. This is a heuristic transfer, not retrained per prompt. Measured A at-risk logistic AUC for 1/16/64/128/256: .731/.714/.703/.728/.714; predicted means .0179/.212/.487/.648/.793 vs observed .0113/.154/.392/.549/.717. Significant overconfidence. A was also used to check the seed policy; it is not held out for final policy selection.
4. Replay S: take actual resident union snapshots every 16 steps and exclude censored tails. Fraction with at least one return, lowest to highest retention quintile within snapshot:

| H | Eligible | Overall | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16 | 156535 | .290 | .109 | .153 | .209 | .326 | .654 |
| 64 | 140798 | .552 | .318 | .409 | .507 | .650 | .873 |
| 128 | 119814 | .700 | .461 | .585 | .687 | .821 | .946 |
| 256 | 77855 | .808 | .641 | .743 | .813 | .886 | .960 |

No full 512-step future in 511 intervals. For H=512 only, take N25 archived 1,023-step traces, replay 511 demands from the same injected I at 5,250 (not actual old placement), check those residents over the next 512. 64K code/analysis and 128K analysis: 98.6/88.2/97.6% return. At 128K, buckets of <=1 / 2-4 / 5-15 / >=16 past visits returned at .800/.958/.975/.989. A 4x4 count/age model from the two 64K cases (age boundaries 16/64/128, two pseudo positives and negatives) did not improve 128K Brier (.0253 vs .0252 pooled). This objective saturates and ignores when storage is needed. Not used live.

### Phase and hidden-state tests

In 32-step disjoint bins, measure mean per-layer entropy and adjacent Jensen-Shannon divergence in bits, W64, added identities, last-use distribution. At the bin starting step 225, A shifts to H=4.98, JS=.609, W64=4,165, +259 keys. The last 31 steps are H=6.35, JS=.361, trailing 63 distinct 4,689, +162 keys. On short analysis teacher at 225: H=5.69, JS=.552, W64=4,879, +379. On short code the largest post-warm shift is instead at 129 (JS=.439, W64=4,864, +700), also at 129 on populated code (.434, 4,902, +724). Whole-stream layer H for short code / populated code / short analysis / populated analysis = 6.994 / 7.002 / 7.414 / 7.179; p90 repeat gaps 45 / 45 / 54 / 45. Entropy/JS are diagnostic phase detectors. The live controller reacts through continuous breadth, age and marked activity, not a JS trigger, context threshold or labels.

Paired original N10B `full19` NCH2 + NCT1 and frozen router, longest contiguous run per request, 12 train sessions vs other seven. The captured shortcut with frozen projection/bias reconstructed 99.987% of memberships; always label with actual IDs. Sample past inactive-at-this-tick keys every eight steps after 16. Train-only standardized logistic regression. History = log age/count, two decays, last rank, last-cohort overlap, average cohort similarity and depth. Rank adds current corrected rank, 16-step reciprocal-rank mass and 64-step top-64 exposure. Hidden adds shortcut cosine to last, mean and most similar prior same-key visit and recent eight-step phase similarity. No future examples in the features.

| Horizon | Eval rows | History AUC | +rank AUC | +hidden AUC | Rank / hidden Brier |
|---|---:|---:|---:|---:|---:|
| 1 | 425494 | .7601 | .7665 | .7735 | .041035 / .041132 |
| 16 | 356520 | .7604 | .7617 | .7600 | .188609 / .188660 |
| 64 | 168766 | .7227 | .7271 | .7267 | .190516 / .190625 |

Weak extra one-step ordering signal, no consistent medium gain. Longer hidden-state labels censored under this snapshot rule. Not proof against stronger representations. These are history-conditioned keys, **not** nonresident-only precision. No extra readback or speculative live use.

### Nonresident forecast and admission veto

A separate CPU probe prices a dedicated one-record slot against the same physical budget (K=5,249), holds it until next token, never replaces protected data and cannot turn a miss into two free copies. At each step boundary rank absent pairs by the one-step head. One prediction at most, evaluated against the next step's **misses**. No action at the terminal boundary. A favorable 2.02 ms read deadline from step boundary to target layer using the observed S host lookup intervals, ignoring queue conflicts and prediction cost. The figures are replay upper screens for this predictor, not measured on-time DMA. `MB` is aligned requested bytes including mistakes. On identical replay without the slot there are 11,608 misses. Reserving it introduced 116 misses and removed 130 others (11,594 net, changed sampling order). This nonmonotonicity is not a free capacity gain.

| Minimum estimated p | Issued | Useful / on time | Precision | Recall of misses | MB/step |
|---|---:|---:|---:|---:|---:|
| 0 | 510 | 11 / 11 | 2.16% | .095% | 76.38 |
| .02 | 228 | 9 / 9 | 3.95% | .078% | 74.62 |
| .05 | 17 | 1 / 1 | 5.88% | .009% | 73.33 |
| .50 | 0 | 0 / 0 | n/a | 0 | 73.23 |

Conservative admission requires `p*hidden_service > (1-p)*wasted_service + contention + displacement`, enough lead, no pending demand, and spare physical bandwidth. At equal service costs even fully hidden success vs fully exposed waste needs >.50 before contention. Maximum forecast .119. Do not allocate a slot: **live issued/useful/late/displacement = 0/0/0/0**. Do not claim that on-time prediction is solved. N10-C, N13-N18 already paid for predictions with much better precision but insufficient cold recall. No extra prefetch controller can evict independently here.

## Activation-conditioned recovery

Independent **archived** N27A `128k` Q8_1 activation masks, not A's Continuum route stream. 255 x 28 x 10 = 71,400 visits, 7,512 identities, 14.797% active. For current mask M, previous P and prior union U for the same (layer,expert), count `M & ~P` and `M & ~U`. Missing fractions below average the per-visit ratios; columns are of 4,096. No credit for unobserved future zeros.

| Visits | Backing | Mean missing | Mean missing / active | Median | p90 | p95 | p99 |
|---|---|---:|---:|---:|---:|---:|---:|
| 63,888 returns | previous | 320.1 | 53.39% | 301 | 498 | 566 | 788 |
| same | union | 113.4 | 19.76% | 70 | 278 | 362 | 548 |
| 2,523 at 65-256 | previous | 376.2 | 64.26% | 354 | 582 | 680.8 | 1127.2 |
| same | union | 279.5 | 48.18% | 250 | 493.8 | 594.8 | 909.9 |

Previous-mask median/p90/p95/p99 **fractions**: .531/.732/.782/.868 overall and .661/.826/.864/.923 in the target band. Union equivalents .126/.501/.620/.788 and .484/.770/.817/.905. At gap <=16 the mean missing after union is 91.0, at 17-64 it is 172.7. All previous-mask comparisons need new columns. Mean adjacent Jaccard .311 (.227 medium), adjacent union 22.63% (22.62% medium); new columns hit 112.8 of 128 native 32-channel groups (116.0 medium). The median expert among the 6,136 with repeats recovers 44.7% of active columns from P and 66.9% from U; p10/p90 across experts 28.7/58.4% and 37.4/86.5%. Per-block results below are active-column-weighted, not averages of ratios.

| First visits included | Eligible experts | Mean cumulative union |
|---|---:|---:|
| 2 | 6136 | 21.35% |
| 4 | 4417 | 31.91% |
| 8 | 2686 | 44.50% |
| 16 | 1279 | 57.20% |
| 32 | 435 | 67.91% |

Eligibility changes with n. For causal future coverage, sort columns by prior same-key active count only. Give tied columns their average future hit fraction under random tie order. For a **fixed number of columns per identity**, smallest count reaching each aggregate active-column recall, not probability an entire invocation is covered:

| Population | 90% | 95% | 99% | 100% |
|---|---:|---:|---:|---:|
| All returns | 2782 | 3412 | 3959 | 4096 |
| Medium | 3436 | 3766 | 4030 | 4096 |
| Next after 2 visits | 3327 | 3712 | 4020 | 4096 |
| After 4 | 3093 | 3595 | 3996 | 4096 |
| After 8 | 2659 | 3362 | 3950 | 4096 |
| After 16 | 2330 | 3016 | 3872 | 4096 |
| After 32 | 2211 | 2753 | 3740 | 4096 |

All-return code-plane fractions 67.9/83.3/96.7/100%; medium 83.9/91.9/98.4/100%. Charging the full native scale plane, `(98304 + 384*n)/1671168` gives 69.8/84.3/96.9/100.0% and 84.8/92.4/98.5/100.0% respectively. A future-aware per-key static frequency order, including first visits, needs 1,681/2,082/2,779/3,991 columns on this finite archive; not safe for deployment. Never count those partial identities as full pairs.

| Block | Repeats | P recall | 65-256 visits | 65-256 P recall | 65-256 U recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 | 2140 | 0.526 | 182 | 0.422 | 0.563 |
| 4 | 2123 | 0.457 | 190 | 0.366 | 0.53 |
| 5 | 2132 | 0.425 | 201 | 0.347 | 0.474 |
| 7 | 2190 | 0.491 | 148 | 0.369 | 0.519 |
| 8 | 2142 | 0.391 | 190 | 0.314 | 0.438 |
| 9 | 2207 | 0.411 | 133 | 0.302 | 0.438 |
| 10 | 2252 | 0.462 | 93 | 0.345 | 0.503 |
| 12 | 2312 | 0.476 | 61 | 0.337 | 0.503 |
| 13 | 2226 | 0.37 | 100 | 0.294 | 0.437 |
| 14 | 2347 | 0.478 | 51 | 0.374 | 0.528 |
| 15 | 2323 | 0.472 | 42 | 0.355 | 0.571 |
| 17 | 2345 | 0.517 | 65 | 0.398 | 0.627 |
| 18 | 2335 | 0.482 | 43 | 0.378 | 0.531 |
| 19 | 2316 | 0.456 | 67 | 0.367 | 0.589 |
| 20 | 2302 | 0.481 | 62 | 0.36 | 0.57 |
| 22 | 2396 | 0.596 | 41 | 0.429 | 0.637 |
| 23 | 2309 | 0.502 | 71 | 0.421 | 0.641 |
| 24 | 2360 | 0.534 | 38 | 0.367 | 0.59 |
| 25 | 2276 | 0.465 | 83 | 0.392 | 0.599 |
| 27 | 2285 | 0.5 | 82 | 0.374 | 0.534 |
| 28 | 2295 | 0.5 | 71 | 0.394 | 0.566 |
| 29 | 2382 | 0.556 | 46 | 0.427 | 0.62 |
| 30 | 2343 | 0.46 | 61 | 0.301 | 0.453 |
| 32 | 2338 | 0.474 | 73 | 0.394 | 0.543 |
| 33 | 2336 | 0.453 | 67 | 0.342 | 0.516 |
| 34 | 2324 | 0.407 | 68 | 0.332 | 0.457 |
| 36 | 2299 | 0.453 | 85 | 0.367 | 0.531 |
| 37 | 2253 | 0.396 | 109 | 0.293 | 0.452 |

### Physical repair and matching storage

Map each 384-byte code column to every 4 KiB page it spans, three pages per 32 columns. Count missing pages with scales assumed resident. Overall previous / union misses touch 220.0 / 91.5 pages in 82.2 / 51.6 runs. Medium: 239.5 / 192.5 pages in 77.2 / 76.9 runs. This is a hypothetical **column-contiguous** scheme, not the shipped down layout. The following replays actual aligned requests, not functional weight recovery. Shuffled medium records (mt19937 seed 42, 512 samples), `O_DIRECT io_uring`, submit one batch per revisit, drain and verify each byte count, both test orders. Read equivalent offsets inside the NNS1 down region, no SSD writes, no mask discovery, reconstruction or scale cost. Whole-device counters include other traffic.

| Repair | Reads/visit | Requested kB | Device kB range | us/visit range |
|---|---:|---:|---:|---:|
| Previous | 76.90 | 975.85 | 975.85-1060.34 | 2621-2688 |
| Union | 75.58 | 793.78 | 793.78-856.79 | 2180-2230 |
| Previous, bridge <=4 pages | 5.44 | 1436.23 | 1436.23 | 1308-1318 |
| Union, bridge <=4 | 9.83 | 1251.42 | 1251.42-1375.58 | 1439-1508 |
| Full down | 1 | 1671.17 | 1671.17-1672.70 | 1232-1238 |

Equal **payload** budget screen on the same N27 masks: 4,887 x 816 fully fungible pages, empty start, recency held fixed as an experimental control, not a policy proposal. Full pairs 121.23 MB/step, 36.3 requests. Independent projections at 50/50 exactly the same bytes but 72.5 requests, at 55/45 and 65/35 up/down 123.02 and 143.38 MB. Retain up (408 pages), all down scales (24) and admit exact active down pages to a dynamic pool. For 1/3/12/48-page tiles, coalescing adjacent misses within a visit, 111.76/120.21/121.21/121.23 MB with 3,921/261/74/73 requests per step. No directory charge, no fragmentation overhead, no mask barrier or PCIe penalty in these favorable figures. The 1-page option saves bytes but the matched physical repair experiment contradicts free random I/O. Rejected for the engine. No sparse arithmetic or unsafe missing-column shortcut.

## Crossed live controls

Use the original N24 code question at 4K with 32 MiB ZC and `-ub 1` so the short prompt itself is not evaluated by N34's documented multi-token dummy-attention fallback. Use `-ub 32` for restored 128K; no prompt work. Short live starts with the probe and its own actual prompt, **not** the simulated long seed. Both use identical memory settings across prefixes within an arm. Independent short reasoning uses N24 case 1 (187 distinct output IDs). A's new short code stream is itself diverse (205 distinct IDs, 8,842 pairs), not N33's repeated older stream. Forced rows use the other ordinary control's exact token IDs. Code at 128K is a teacher diagnostic, not an ordinary code speed claim. No new 128K code prefix. Every control/variant comparison uses full FP32 logits, all ordered post-header records, identical token IDs and attention semantics. Different prompts/contexts are not expected to match logits with each other.

| Prefix / output | Arm | U | Overall | After128 | p10 | Demand | Device | RA | Fence | Mean pairs | Hit % | RSS | VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short code greedy | A | 8842 | 10.17 | 9.83 | 5.77 | 72.18 | 72.89 | 1.010 | 69.80 | 4880.92 | 92.29 | 10984 | 11311 |
| short code greedy | X | 8842 | 15.85 | 16.29 | 12.72 | 61.10 | 61.98 | 1.014 | 33.29 | 5243.03 | 93.24 | 11756 | 11315 |
| short code greedy | S | 8842 | 15.49 | 16.03 | 12.26 | 61.55 | 62.21 | 1.011 | 36.15 | 5243.04 | 93.19 | 11767 | 11315 |
| short reasoning greedy | A | 8897 | 12.95 | 13.46 | 10.38 | 81.84 | 82.44 | 1.007 | 48.87 | 4881.37 | 91.25 | 11003 | 11311 |
| short reasoning greedy | S | 8897 | 14.79 | 15.24 | 12.18 | 67.26 | 67.74 | 1.007 | 39.37 | 5244.25 | 92.56 | 11776 | 11315 |
| short analysis forced | A | 9939 | 10.85 | 11.07 | 7.93 | 109.40 | 110.40 | 1.009 | 63.74 | 4881.65 | 88.31 | 11027 | 11311 |
| short analysis forced | X | 9939 | 9.60 | 9.32 | 5.90 | 95.08 | 96.33 | 1.013 | 73.81 | 5243.92 | 89.48 | 11755 | 11315 |
| short analysis forced | S | 9939 | 9.13 | 8.89 | 5.59 | 92.35 | 93.51 | 1.013 | 81.61 | 5243.91 | 89.78 | 11757 | 11315 |
| 128K code forced | A | 8940 | 12.32 | 13.95 | 9.20 | 84.61 | 85.82 | 1.014 | 49.67 | 4854.00 | 90.96 | 12059 | 11637 |
| 128K code forced | X | 8940 | 13.71 | 15.64 | 10.10 | 73.50 | 74.58 | 1.015 | 41.16 | 5200.22 | 91.87 | 12827 | 11641 |
| 128K code forced | S | 8940 | 13.81 | 15.75 | 10.23 | 71.78 | 73.02 | 1.017 | 42.01 | 5200.19 | 92.06 | 12827 | 11641 |
| 128K analysis greedy | A | 9016 | 10.60 | 11.59 | 7.30 | 87.11 | 88.62 | 1.017 | 61.76 | 4849.54 | 90.69 | 12126 | 11649 |
| 128K analysis greedy | X | 9016 | 11.83 | 13.04 | 8.25 | 75.91 | 77.31 | 1.018 | 50.73 | 5192.22 | 91.60 | 12848 | 11653 |
| 128K analysis greedy | S | 9016 | 13.72 | 15.27 | 9.97 | 73.32 | 74.73 | 1.019 | 42.67 | 5192.19 | 91.89 | 12831 | 11641 |

Crossed diagnostic transfer payloads from per-plan fills/saves (expert bytes only, not CUPTI or bus totals), plus host wall slices. C = short code, Q = short reasoning, TA = short analysis teacher, TC = populated code teacher. No prefix = A, `d` = X, `S` = S. Whole GPU time was instrumented on restored ordinary analysis only. No per-key first/re-read attribution for short prompt placements without matching rank and per-key captures.

| Capture | H2D MB | D2H MB | ID sync ms | Plan ms | Upload ms |
|---|---:|---:|---:|---:|---:|
| C | 294.60 | 49.94 | 16.12 | 0.07 | 2.52 |
| dC | 284.40 | 48.21 | 17.62 | 0.07 | 2.42 |
| SC | 284.40 | 47.95 | 17.79 | 0.12 | 0.76 |
| Q | 315.81 | 64.02 | 15.85 | 0.08 | 2.81 |
| SQ | 304.87 | 61.46 | 17.66 | 0.13 | 0.81 |
| TA | 334.51 | 70.53 | 14.69 | 0.08 | 3.58 |
| dTA | 322.93 | 68.09 | 16.11 | 0.08 | 3.61 |
| STA | 322.93 | 67.51 | 16.44 | 0.14 | 0.98 |
| TC | 302.71 | 53.49 | 16.65 | 0.08 | 3.81 |
| dTC | 292.23 | 51.64 | 18.24 | 0.08 | 2.47 |
| STC | 292.23 | 51.02 | 18.57 | 0.12 | 0.79 |

These are single audit runs with 1 MiB/token logit writes, **not** pooled timing results. Short sector deltas start at first streamed ID and exclude prompt work; cache planning uses the last 14,308 lookups. Note run-to-run variation in device service. For 128K analysis this table uses the independent CUPTI/logit audits (A/X/S); prefer the reversed timing results above. For short code X reduced reads more than S. For short analysis both X and S were slower than A in the initial audit despite their traffic gain. Retention is not universally better than the direct path alone. Cross-case differences do not measure a speedup.

Reverse short analysis teacher check, again full logits / tokens / routes matched: S2 12.25 tok/s, 92.35 requested, 93.42 device MB/step, 54.06 ms fence, A2 10.78 tok/s, 109.40 requested, 110.36 device MB/step, 64.31 ms fence. Across both orders A 10.82, S 10.46 tok/s. The first S fence alone exceeded the entire populated S step. Differences in effective service dominate this diagnostic. Do not infer a general acceleration on short analysis from the reduction in bytes.

## Remaining ceiling and decision

At 1.742 GB/s favorable read bandwidth S device traffic alone needs 42.89 ms. A descriptive serial screen using 29.83 ms outside its measured fence gives 13.75 tok/s. This is not a hardware impossibility proof. 23/25 tok/s would leave 23.8/17.7 MB exposed. Protected MIN with the same initial placement and NB35 still needs 44.69 MB, or 18.02 tok/s serial. Even unlimited slots still need 38.61 compulsory MB at this horizon. Hitting 23 here needs substantial additional overlap, less exposed computation or cheaper exact delivery, not another one-percent replacement tweak. No 60 or 40 MB milestone on high-diversity ordinary analysis.

No pinning by depth, pretraining campaign, page-cache overflow, stale prefetched shadows, short recency tournament, lossy weight edits or speculative tokens. Reviewed N24-25, N26 ATLAS, N27-29 Pulsar Sparse, N30-31 Horizon, N32-34 and relevant N10A-E/N11-18 prediction and overlap evidence. No separate STBLarge audit located in the repository or bench archive. N26's access-stream locality and N31's poor live odds of replacing N25 are why the new controller is measured alongside a representation change and not promoted by metadata simulation. N27-29's exact sparse paths are why active columns and traffic are charged separately.

## Reproduction and boundaries

Keep all raw files private. Use `build-nemo` with `GGML_CCACHE=ON`, C/C++/CUDA launchers `ccache` and CUDA arch 86. Start from [N32 section 7](../continuum/N32_CONTINUUM.md) with the controls below; never invoke its long creation routine. Use a **fresh server** per arm. Build/run only with exclusive GPU coordination and enough local disk for the temporary store. As with NB33, the source NSS must match the model, the in-memory bank shape must be the Nano native pair and the compact store is not interchangeable with NNS1 or another format. No change to the original model or checkpoint.

```bash
D="$HOME/bench/n35-repro"
umask 077
mkdir -m 700 "$D"
scope() { systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 "$@"; }
scope cmake --build build-nemo --target llama-server -j 3
ccache g++ -std=c++17 -O3 -Iggml/include -I/opt/cuda/include scripts/nemochonk/n33_pack.cpp -L/opt/cuda/lib64 -Lbuild-nemo/bin -Wl,-rpath,"$PWD/build-nemo/bin:/opt/cuda/lib64" -lggml-cuda -lcudart -o "$D/pack"
ccache g++ -std=c++17 -O3 -Wall -Wextra -Werror -Isrc -Iggml/include scripts/nemochonk/n26-atlas.cpp -Lbuild-nemo/bin -Wl,-rpath,"$PWD/build-nemo/bin" -lggml-base -o "$D/atlas"
ccache g++ -std=c++17 -O3 -shared -fPIC -Iinclude -Iggml/include scripts/nemochonk/n09-logits.cpp -ldl -o "$D/hook.so"
ccache g++ -std=c++17 -O3 -shared -fPIC -Iggml/include scripts/nemochonk/n31-rank.cpp -ldl -o "$D/rank.so"
scope "$D/atlas" --self-test
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" && scope "$D/pack" "$HOME/bench/n10c/nemochonk_experts.nss" "$D/experts.nb35" --rows
```

- A: `n32_continuum_test.make_env` with `BEL_NEMO_STABLE_INDEXER=1`, `BEL_NEMO_BASINKV_ZC=1`, `BEL_NEMO_REUSE_EPOCH=1`, `BEL_NEMO_REUSE_SLOW_PWR=1.5`, `BEL_NEMO_REUSE_SLOW_HL=128`, `BEL_NEMO_PF_RING=12`, `BEL_NEMO_HOST_SAMPLE=0`, `BEL_NEMO_PROFILE` and `LLAMA_MOE_CACHE_TRACE` to new files. `BEL_NEMO_MXFP4_FAST=0`, `BEL_NEMO_REUSE_GPU=1`, `BEL_NEMO_REUSE_THRESH=95`, no PF reserve, N28 off. B: use the N33 pack invocation (omit `--rows`), `BEL_NEMO_NB33=1 BEL_NEMO_N29=1 BEL_NEMO_LAYER_PREFILL=0 BEL_NEMO_VICTIM_MIB=11008` and set `BEL_NEMO_NSS` to that NB33 file. X: as B but **replace** NB33 with `BEL_NEMO_NB35=1` and the NB35 file. S: as X plus `BEL_NEMO_SENTINEL=1`. No Horizon, Laplace or oracle. To disable, return to A including the native NSS and all original settings. Do not enable a compact reader on untrusted input. Policy forecasts are transient; no Sentinel metadata is persisted by Continuum.
- For parity only, preload the N09 hook on the server with `N09_LOGITS` a fresh path. N32 restore slot 0 `expert_mode=saved`, `restore_reuse_policy=false`, `return_logits_sha256=true`; validate ID, digest and placement before using the verified token blob with `cache_prompt=true`. For short, `-c 4096 -b 2048 -ub 1`, 32 MiB mapped KV, `cache_prompt=false`, N24 high-effort wrapper and `SHORT_PROMPTS[0]` or `[1]`. Force only the two crossed diagnostics with `N09_TEACHER` pointing at the other prefix's 512 little-endian int32 IDs. Compare pre-substitution floats and actual records after shutdown. All generated requests used `n_predict=512` and `ignore_eos=true`. No apples-to-oranges N24 short token comparison.
- For offline scores, collect a matching A with `BEL_NEMO_REUSE_NM_ALPHA=4`, `LD_PRELOAD=$D/rank.so`, `N31_RANK=$D/rank`, verify route alignment. `N35_REPLAY_SAVED` tells `n26-atlas` to load the **actual** BEL_EXP1 assignments instead of the N26 training-frequency proxy. Set N25 reuse epoch/slow/GPU env as above. Feed the worker binary input below; wrapper `scope` applies to the calling Python process too. `n33-locality` still accepts its original positional arguments. Empty/corrupt seed and truncated input are errors. Use the documented `-O3` host build, not arbitrary floating-point contraction flags. A separate `-march=native` CPU pilot changed 20 total misses, illustrating that tiny score/tie differences can change the advisory trajectory.

```python
# From repo root with PYTHONPATH=scripts/nemochonk; trace, rank, atlas are local Path inputs.
import os, subprocess
from pathlib import Path
import numpy as np
from n26_atlas import pack, profile

root = Path.home() / 'bench'
seed = Path.home() / '.cache/betelgeuse/continuum/experts/5a306e10e575e0b16908677b00af69a589a6d797dda74a2cfb0ce64f7f564c35.bin'
x = np.fromfile(trace, '<i4')[-511*28*13:].reshape(511, 28, 13)
y = np.fromfile(rank, '<i4').reshape(511, 28, 512)
with np.load(root / 'n10b/router_weights.npz') as z:
    assert np.array_equal(z['moe_blocks'], x[0,:,0])
    bias = z['B'].astype('<f4')
head = pack([5250, 0, 0, 511], x[0,:,0], profile(root))
rows = pack(np.concatenate([x[:,:,3:], y], axis=2))
env = dict(os.environ, N35_REPLAY_SAVED=str(seed))
subprocess.run([atlas, root / 'n11/fit.bin', 'sentinel', '--ranked'], input=head+bias.tobytes()+rows, env=env, check=True)
```

N25 / ATLAS / unranked Horizon use mode `n25` / `atlas` / `horizon`, `--detail`, `head+pack(x[:,:,3:])`. Ranked Horizon and N30 use `horizon` and `n25` with `--ranked` and `head+rows`, alpha=4. Only Sentinel reads the 28 x 512 bias plane. The frozen bias is already in the model for live use. Temporary ablations, SSD request lists, prompts, predictions, traces, profiling outputs and duplicate weight stores are not repository artifacts. No general multi-user, other architecture, hot reload, unrelated engine, different checkpoint, long prefill, noncanonical fast kernel or arbitrary compact-store support claimed.

## Resource review

Live local Codex app-server readings (IST, 2026-12-29), five-hour / weekly **used**: startup 11:52 0/0%, 12:06 19/3%, 12:21 43/7%, 12:36 63/10%, 12:51 75/12% (25% five-hour, 88% weekly remaining). Ignored the stale Dec 26 rollout. At 30 minutes continued after exact cross-checks; at 60 minutes stopped, GPU released, both temporary compact stores removed. No extended training or extension of the performance campaign. The first milestone on corrected ordinary populated analysis is real, but the release gate remains blocked.
