# N38 Resurgence: where the warm path went

Astra, 2026-12-29. Base `38fa20a60`, local main, RTX 3060 SM86 (11,909 MiB usable), i5-12400, 15 GiB single-channel RAM, Foxin NVMe, Btrfs. **The favorable execution path still works. The ordinary throughput targets are not met.** This is an opt-in execution change, not a new default. No new weight quantization, approximate routing or selection, dropped experts, MTP or speculation.

At fixed N37 4K capacity, a real 32-output continuation went from 22.26 to 23.79 tok/s on a zero-expert-read repeat under capture. With more residency and no capture, repeats reached 24.34 and 24.51. The independently restored, empty-start **256-output** run sustained 15.35, not 24.51. At 1,047,552 populated tokens over 512 outputs the matched control and candidate sustained **9.52 and 10.18** (+6.9%). This did not beat the earlier N37 10.65 at a larger host capacity.

## Primary baseline: the recent 23.13 cold suite

**16.02 tok/s pooled cold, not 23.13 under correct attention.** The decisive comparison is the local archive `~/bench/n25/p4/B_slow`, not Sky. N29 P5's 23.13 cold and 25.48 warm are its **N25 reference column**, not the opt-in N29 pager (21.32/23.44). I recomputed 23.133 over 2,555 inter-output intervals and 25.48 over the next 511 from the archived event times. Five new processes, one per domain, no startup warmup; `warm` is a different prompt immediately after transition on the same server. `-c 4096` was capacity, **not 4,096 populated tokens**. Each request processed its own 53-106 prompt tokens before the decode clock. Original young/slow reuse epochs, host 12,800 MiB, GPU 5,376 MiB, native aligned NSS, 256 KiB segments, `-b 2048 -ub 32`, F16 K/V, high reasoning wrapper, seed 42, greedy, no prompt cache, EOS respected. N24 p10 uses 64 intervals, not the ladder's 16.

### Why the old number is not a valid canonical throughput control

I checked `c0a582b30` (N25), `9f40d15d9` (N31), the unchanged `n24_bench.py` and the archived binary MCT1 batches, not just the summaries. `BEL_NEMO_BASINKV=1` gave the graph a dummy attention store. Below PF_MIN=512, no dedicated prefill ran. In `build_mqa`, dummy attention plus `n_tokens != 1` returned projected Q **without computing attention or filling prompt K/V**. The route traces record, after the two-token initialization, code 32+21, reasoning 32+32+32+10, prose 32+27, structured 32+32+4, transition 32+32+2 and warm 32+22. Every prompt chunk used that branch. N34 corrected the single-token live slot and masking but explicitly documented this separate defect. Thus the old short workload really ran fast, but it did not condition on the prompt through normal MQA. It cannot be restored by reverting a mask or using the same cache policy.

Before fixing the fallback, the unmodified historical driver on the N38 clean native build gave code 25.85 and reasoning 26.58 tok/s. Prompt digests matched; output digests **did not**. Only 13/20 unique IDs and 16/24 distinct 4-grams respectively, vs the archive's 105/103 and 360/360. N30 near-miss (alpha=4, HL=16, K=64) 25.66 and N37-style packed delivery 25.22 on the same degenerate code digest `b6515631ac`. Reject all four. The archive itself had much more variety than these failed reproductions. No claim that the original tokens were the same loop. A host OOM interrupted the next 12,800 MiB attempt. I reduced **both** correct suite arms to 11,776 MiB, not a claim of exactly matched historical memory. `BASINKV=0` with ordinary real KV and `-ub 32` independently gave code 15.42, 62.65 MB/step, 239 unique IDs. Its batched arithmetic is not a same-logits control.

**Fix:** after the dedicated prefill opportunity, cap ordinary graph microbatches at one when BasinKV owns the keys. Refuse an unsplittable multi-token noncausal request. Reserve graph shapes are not live evaluations. This keeps the canonical mask, slot, append, routing and exact selection; no long prefix was rebuilt. On the code prompt, current `-ub 32` now matches explicit `-ub 1` in generated digest `d4cb5dbcf6` and **all 15,848 ordered route records** (payload SHA prefix `1675f5961e`). Native automatic 15.60 vs explicit 15.66. This can cost prompt latency compared with skipping attention. It is not an optimization that shortens a prefill by omitting work.

### Cold and cross-domain measurements

A = archive, B = corrected native N25 settings with explicit `-ub 1`, C = automatic correction using `-ub 32`, NB35 + Sentinel, whole reads, V3, no Infinity needed for these short positions. Per-column rates are overall. Device MB/step from first to last token, not prompt reads. All new B/C arms use the same smaller pools in MiB. Distinct counts are token IDs out of 512, not a quality metric.

| Case (prompt tokens) | A/B/C tok/s | A/B/C device MB | B/C after128 | B/C p10-64 | A vs B/C unique |
|---|---:|---:|---:|---:|---:|
| code (53) | 23.35/15.66/15.79 | 23.91/61.39/57.04 | 16.18/16.39 | 12.77/13.03 | 105 vs 205 |
| reasoning (106) | 23.88/14.76/15.18 | 22.77/68.33/61.61 | 15.19/15.65 | 13.36/13.85 | 103 vs 187 |
| prose (59) | 22.69/17.15/17.46 | 25.03/51.32/46.57 | 17.62/18.03 | 14.41/14.87 | 135 vs 212 |
| structured (68) | 22.00/15.80/16.08 | 28.79/60.18/55.01 | 15.43/15.93 | 12.74/13.23 | 180 vs 232 |
| transition (66) | 23.85/15.54/15.79 | 22.42/61.48/56.32 | 15.66/16.04 | 12.38/12.64 | 121 vs 258 |
| warm (54) | 25.48/16.30/16.30 | 16.72/57.60/54.23 | 16.99/17.09 | 14.50/14.36 | 121 vs 249 |
| pooled cold | 23.13/15.74/16.02 | 24.58/60.54/55.31 | 15.97/16.37 | - | - |

B and C matched all six full generated ID/text digests and every MCT1 payload after the 200-byte header, including initialization. C vs B: +1.8% pooled cold throughput, -8.6% physical MB. These are single passes. There is no matched recovery to 23.13 yet.

N28's own sparse mode-1 result was 22.16 cold, 26.22 warm. N29's 24.57 is its **after128** cold result. N30's 22.04 is code only (`f4a08242`, 24.48 MB/step vs 22.00 and 25.00 at alpha 0). Its 15.06 was populated 64K **code** at NM4, 1,024 outputs with prefill seeding, whereas 11.94 was 128K **analysis N25** (NM4 11.51); their continuations differ. N31 at 10,240 MiB reported 21.398 vs 21.535 code, not a 23.13 pool. Recent 30+ is reproducible **as a window**: the archived reasoning maximum over 64 consecutive intervals is 32.18, code 31.29, not a full request. N25 warm's last column 30.53 is request MB, not tok/s. N29's 29.14 ms is the zero-sector subset. Earlier N15's 30.73 and 37.90 really are full 32-output Sky repeats with zero reads on N07 reproduction / strict N14, respectively.

### N31 to N37 execution audit

`a044cafbf` added state restoration; not inside token timing. `cc5ee931e`/`b9617cfff` changed stability, compact fills and writeback. `ef0b14767` corrected attention; `56b29e36e`/`6019ce7da` added direct row banks and Sentinel. `a356a724c`/`38fa20a60` added the overflow KV/indexer and scheduler controls. These are not a mandatory new projection applied to all short requests. Classic positions <=2048 do not score/select 2048 candidates. Infinity still constructs and appends a key if explicitly enabled. At populated 4K the indexer must select, and the initially empty pool has no prompt experts. Crossover on **the same restored 4096** at 5760/12288, mapped keys, native NSS and NM4/256 KiB vs compact V3: 9.48/14.41 overall/late vs 10.20/15.35, both `9482e18b071ce65a`. No evidence that simply restoring the earlier pager closes the gap. The archive's 24.58 to correct native 60.54 MB/step costs about 20.6 ms more service at even 1.742 GB/s; the wall difference is 43.23 to 63.52 ms. This is a scale check, not an additive attribution or proof of an SSD ceiling. Memory and continuation both changed. The valid next target is the demand on corrected, diverse routes, not just recovery of a favorable cache window.


## Older execution controls

I checked `20d2b6c:docs/fluxaeros.md`, `src/moe_doorbell.cu` and `src/moe_pager.cpp` at that revision. Alpha-Orionis XS's 22.03 was a different model. The `be9328717` 8 GiB committed-victim run dropped pack cache before startup, warmed 64 tokens and issued the identical 22-token prompt twice, greedy 256, prompt cache off: 16.29 then 22.03, **35.37 then 12.43 MiB per generated token including prompt reads**. It was not paired with the separate 16.80 auto-warm run. The resolver published an authoritative miss list through mapped memory with system fences; the host filled stages, signalled readiness, and the block spun or copied three projections with per-copy DMA flags. The useful idea is the early authoritative request plus late join, not spinning an SM or reinstating that model's slot ABI.

I reconstructed the N05/N06 suite on current main, not a different chatbot transcript. One process per profile, each prompt immediately repeated, `-c 2048 -b 32 -ub 32 -np 1 -t 6 -ngl 99 --cpu-moe --no-warmup --no-webui`, no prompt cache, streamed, seed 42, temperature 0, top-10 probabilities, ignore EOS. Only early routing and 10,752 MiB victims for N05 (3,456 MiB GPU), plus BF16_WINDOW and BF16_DENSE for N06 (4,480 MiB GPU). No Infinity or paged KV here. Each pair below is first/repeat tok/s. Physical MB is process read_bytes between first and last event per decode interval on current N06.

| Request | N05 report | N05 flags now | N06 report | N06 flags now | MB now |
|---|---:|---:|---:|---:|---:|
| Why is the sky blue? (32) | 11.44/25.24 | 12.04/26.04 | 11.34/25.47 | 11.10/25.76 | 81.63/0 |
| Write Python to merge sorted lists: (24) | 7.09/19.02 | 7.39/19.77 | 7.29/20.33 | 7.22/20.54 | 166.29/0 |
| Once upon a time, (64) | 10.50/19.55 | 10.92/20.53 | 10.93/20.32 | 11.06/20.69 | 88.24/8.78 |
| Plan a tool call to check inventory: (48) | 7.21/16.11 | 7.72/17.16 | 7.57/17.33 | 8.15/17.52 | 140.45/11.19 |

All four token sequences matched across the two current profiles and repetitions. These are flag reconstructions, not a claim of FP32 equivalence to a historic binary. Pooled current N05 9.35/20.09, mixed 12.76; current N06 9.40/20.37, mixed 12.86. Published N05 8.88/19.12 and N06 9.41/20.58. N06's stated 336 counts outputs; there are 328 inter-output evaluations. N05's own late/early Sky repeat 22.79/25.24 and N06's unanchored output regex bug (16.09) show that overlap and placement mattered. No comparable collapse on current main.

Historical cross-checks: N10A-E covered event overhead, residual predictors, aligned paired delivery, the real capacity cost of shadows and oracle training. N11-14 moved to selective loans, faster lossless BF16 matvecs and a wider pool. N15 even measured 37.90 strict on the tiny Sky repeat. N16-18 found that thread hops and unnecessary prefetch traffic could cost more than they hide. N32 separates context from experts; N33-34 exposed the padded-slot and mask problem, so older uncorrected continuations are not controls. N35's 14.00 overall at 128K used saved experts and 512 outputs; N36-37 established exact refinement and sparse backing but used empty experts for the main ladder. Neither context size nor cache temperature alone predicts the result.

## Implementation and dependency graph

1. `BEL_NEMO_IDX_S2_BITS=16`: one mapped table stores original F16 Lightning keys instead of the planar 12-bit residual. Keep the same Stage-1 codes, scale, error envelopes and 16-lane Stage-2 arithmetic. Each lane loads eight original halves, reconstructs N37's 12-bit residual integers with two separately rounded divisions, and uses the old reduction. The CPU boundary verifier reads **the same exact keys** without issuing SSD reads. This is not sorting by a new approximation: N37 orders its certified members by bound midpoint and refines boundary members with original keys. Replacing all those scores with a different dot would not preserve order. Disk import/export and old packed paths remain available. At 1M this costs 2,070.0 instead of 1,556.5 MiB mapped host memory. One pitched column copy replaces 24 synchronous 4-byte Stage-1 code uploads per append; metadata is separate.
2. `BEL_NEMO_SCHED_MODE=6` (Doorbell V3). Incoming residual streams -> shortcut -> authoritative top-10 and weights -> lookup/submit **before** independent latent-down, not after. Only single-token overlapping N29 without the input-dependent cache oracle takes the graph change. On the other branch: normalized stream -> GDP or MQA -> mixer write -> shared FFN. MQA needs current query/key and live slot -> Stage 1 -> bounded candidates -> Stage 2 -> exact boundary -> masked BasinKV gather -> attention. Can't issue authoritative gather before selection or route the next layer before the residual join.
3. Under whole NB35 delivery the scheduler thread polls the existing expert CQ at BasinKV callbacks (start, first submission notification, completion/no-miss). Completed reads enqueue compact H2D on the pager stream behind victim saves and host promotions. No competing CQ owner, no new thread, no global segmentation. Async-worker and noncompact paths bypass polling; segmented/prefetch tags stay with their original owner. `finish` consumes remaining reads and joins the existing event before the single routed evaluation. Host hits are not CPU GEMMs: residency selects the delivery path, all 10 experts still run together on GPU. The shared expert depends on the mixer, not on routed weights. There is no cross-layer lookahead here.

N37's committed CUDA file called the selected-mask gather without defining it, missed the indexed-mask argument in both callback typedefs, and registered an absent experimental I8 op. Prefill also consulted a missing group discriminator. The local tree contained the missing pieces mixed with unrelated experiments. Isolated the mask ABI/helper and zero-initialized discriminator and excluded the dangling registration from the commit. No experimental I8 implementation in the change.

## Exclusive latency and ablation

CUPTI kernel and memcpy intervals sorted and unioned within inter-output windows. Count kernels first, then only copy intervals outside kernels, then uncovered wall time. Idle here means no traced kernel or memcpy, not a power-state measurement. Times in ms/step. Profiling changes wall time; these are not the uninstrumented rates. Historical Sky uses logit D2H boundaries, restored windows use SSE boundaries. Only the first row uses a different prompt/profile.

| Case | Wall | Kernels | Copy only | Idle | H2D/D2H MB |
|---|---:|---:|---:|---:|---:|
| N06 Sky repeat, current | 41.46 | 32.81 | 2.30 | 6.36 | 55.87/58.62 |
| N37 4K first 31, empty | 269.95 | 30.32 | 20.63 | 219.00 | 461.71/70.33 |
| N37 4K same 31 preserved | 44.92 | 27.85 | 10.76 | 6.30 | 305.27/102.81 |
| N38 4K same 31 preserved | 42.04 | 28.07 | 10.37 | 3.60 | 305.27/102.81 |
| N37 4K 128-256 | 74.14 | 27.58 | 12.12 | 34.44 | 322.59/59.94 |
| N38 4K 128-256, same slots | 72.22 | 27.54 | 12.37 | 32.31 | 322.59/59.94 |
| N37 1M 128-256, host 9472 | 111.78 | 33.52 | 10.89 | 67.37 | 293.14/55.77 |
| N38 1M 128-256, host 8192 | 108.33 | 33.76 | 11.78 | 62.79 | 293.14/55.12 |

The 29.22 ms gap **within N37 4K** from 44.92 to 74.14 is -0.27 kernel, +1.36 copy-only, +28.14 idle (rounding). Preserved first repeat: 66.23% GPU, 33.77% host, 100% combined, 0 expert MB. First cold 31: 58.36% combined, 376.28 MB. Diverse late 128: 64.32% GPU, 29.10% host, 93.42% combined, 59.51 MB or 18.44 arrivals per step. This is not just initialization. Even a completely successful host hit still incurs transfer. On the enlarged 4K profile a preserved 32-output prefix followed by 256 outputs reached 14.14 overall but only 15.67 late. The best ordinary zero-expert-miss window observed here was about 40.8 ms, not a guaranteed minimum.

N37 late 4K GPU kernel sums: BF16 trunk including shared 15.75, head 3.15, routed 3.97, indexer 1.09, BasinKV 1.07, other 2.56. N38 warm: 16.05, 3.21, 4.07, 1.17, 0.94, 2.64. A separate runtime capture identified 868 shared up/down pairs (2048/1536 blocks immediately before routed up/down) over 31 steps, 3.20 ms/step **inside** BF16. 50,607/65,487 warm kernels had graph IDs, 23.33 ms/step. 49 graph launches took 2.03 ms of host API duration, 480 kernel launches 1.03, 71.9 stream syncs 33.01. These include waits for useful work; do not add them to idle. N37 late uninstrumented ID sync/plan/upload/between 18.59/0.13/0.81/51.20. Per-tier GPU compute times are not separately identifiable inside the joint MMVQ.

At 5376/11008/512 MiB GPU/host/KV, 256 outputs, same 4K digest and demand: N37 9.731 overall / 14.140 late; mapped F16 only 9.934 / 14.539; plus strided upload and V3 10.019 / 14.532. Warm captured repeats 22.26 -> 23.33 (F16) -> 23.79 (combined, first repeat of each). No separable sustained scheduler win established. The bigger 4K pool reduced late demand to 46.27 MB; do not attribute that to scheduling. Retain the choice, not a default change.

## Where the small reads wait

Read-only `O_DIRECT`, independent io_uring queues, 192 bursts per case, 24 random aligned 4 KiB reads on the 1M indexer blob 700 us after issuing whole NB35 expert requests. Kyber, max hardware request 256 KiB. Median submit stayed 19.6-21.8 us. Submit to observed CQE, ms:

| Experts ahead | Individual p50/p95 | Burst p50/p95 | Both done p50 from start |
|---|---:|---:|---:|
| 0 | 0.387/0.615 | 0.627/0.837 | 1.327 |
| 1 | 1.667/2.141 | 1.925/2.368 | 2.635 |
| 2 | 3.436/3.924 | 3.673/4.200 | 4.553 |
| 4 | 6.655/7.665 | 6.888/7.862 | 8.373 |
| delay both experts until small submission | 0.391/0.638 | 0.644/0.821 | 5.266 |

Independent rings did not isolate small reads. Most extra latency is below userspace submission. This does **not** distinguish the kernel block scheduler from controller firmware. Delaying two experts won on the small queue but lost 0.71 ms wall. Rejected as a general policy, as was global segmentation based on N37. No preemption assumption.

1M matched 8192 MiB host, 4864 GPU, 1536 KV, 512 outputs: N37 8.247/9.521/p10 6.574 -> N38 8.662/10.176/6.991. Indexer op 23.65 -> 10.73 (I/O 13.65 -> 0), but KV wait 26.55 -> 33.23. Late expert fill wait 26.16 -> 26.51. Same 80.71 expert and 6.67 KV MB overall. Late wall 105.03 -> 98.27, not a 13.65 ms win. In a 160-output pilot trading 512 MiB of experts to pay for F16, indexer wait 17.99 -> 0 but KV 36.35 -> 49.93 and late 9.22 -> 9.06. Reject unconditional replacement of the packed mode under capacity pressure.

## Ordinary generation ladder

Empty live experts, no off-line future information, greedy seed 42, ignore EOS, one slot. `n` includes the restored pending output. Overall `(n-1)/(last-first)`; late `(n-128)/(last-output128)`; p10 inclusive over all rolling 16-interval rates. Restore times are separate: wall including HTTP, then measured expert reset inside that wall in ms. Preserving rather than clearing the cache took 0.000-0.001 ms in the warm controls. All rung `prompt_n=0`, no indexer fallbacks, no cgroup swap. The 128K ID is `529d1a192cba7120eb027df9c521715a2b83aa100508ee2125be0e8d14478e13`.

| Populated | n | Overall | Late | p10 | Restore/reset ms | cgroup peak / sampled VRAM MiB | Decode full PSI ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 256 | 10.20 | 15.35 | 6.62 | 105/0.18 | 13564/11755 | 0 |
| 65536 | 256 | 11.63 | 17.81 | 8.74 | 837/0.19 | 13326/11685 | 0 |
| 131072 | 256 | 9.69 | 12.58 | 5.77 | 1796/0.18 | 13793/11625 | 0 |
| 262144 | 256 | 10.06 | 15.53 | 5.92 | 1874/0.19 | 13980/11607 | 0 |
| 524288 | 256 | 9.23 | 13.41 | 6.15 | 3850/0.24 | 13338/11305 | 2.01 |
| 1047552 | 512 | 8.66 | 10.18 | 6.99 | 7634/0.21 | 13364/11691 | 0.60 |

Hit percentages late, host as share of **all** selections. Decimal MB/step overall. E/K/I are aligned direct-read request bytes from decode-only pager lookups and KV/indexer counts, not logical uncompressed weight size. `device` is the separate physical NVMe sector delta x512 from first output, includes unrelated activity. Device counters cannot uniquely label sectors by consumer. N37's scheduler teardown divided by decode intervals also counts initialization; exclude it here. Fill wait is the host fence delta per late step, not exclusive GPU idle.

| Rung | GPU/host slots | GPU/host/combined % | E/K/I MB | Device | Late E MB | Fill ms | Index op/KV IO ms overall |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 1806/3981 | 66.04/28.85/94.88 | 102.78/0/0 | 106.60 | 46.27 | 27.42 | 4.81/0 |
| 64K | 1765/3649 | 72.13/24.18/96.31 | 84.15/0/0 | 85.63 | 33.36 | 19.25 | 5.03/0 |
| 128K | 1725/3482 | 65.52/25.80/91.32 | 115.93/0/0 | 118.88 | 78.42 | 45.93 | 5.32/0 |
| 256K | 1685/3233 | 71.44/24.12/95.56 | 89.58/4.89/0 | 97.41 | 40.12 | 18.20 | 5.94/22.87 |
| 512K | 1524/3150 | 68.78/26.02/94.80 | 91.27/6.79/0 | 102.79 | 47.00 | 21.78 | 7.43/26.40 |
| 1M | 1524/2651 | 68.68/24.67/93.35 | 80.71/6.67/0 | 90.68 | 60.12 | 26.51 | 10.73/33.23 |

## Teacher-controlled scaling and correctness

A = N37 execution, B = combined, same budgets per rung as the ordinary table. Restore empty separately. Feed the same 160 IDs from the 4K greedy run at every rung. The local single-slot hook records all 262,144 FP32 logits **before** forcing the next token. CUPTI and file capture on both sides. The first token comes from saved logits. Late = last 32 intervals only; do not treat that as a long sustained sample. Timings per late step use the same exclusive union as above. All A/B pairs below are single comparisons, not confidence intervals.

| Rung | Overall A/B | Late A/B | p10 A/B | Wall ms A/B | B kernel/copy-only ms | Idle ms A/B |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 7.67/8.12 | 12.48/13.59 | 4.58/4.79 | 80.10/73.58 | 27.73/13.52 | 38.27/32.33 |
| 64K | 8.31/8.62 | 13.44/13.90 | 6.01/6.00 | 74.41/71.96 | 28.33/11.63 | 34.35/32.00 |
| 128K | 6.97/7.26 | 9.71/10.10 | 5.11/5.22 | 102.96/98.99 | 28.60/15.63 | 58.88/54.76 |
| 256K | 7.32/7.60 | 11.01/11.40 | 5.52/5.63 | 90.85/87.72 | 29.02/12.67 | 49.73/46.03 |
| 512K | 7.04/7.35 | 10.46/10.10 | 5.44/5.65 | 95.56/99.00 | 30.06/13.67 | 52.62/55.27 |
| 1M | 5.86/6.16 | 8.02/8.22 | 4.58/5.10 | 124.70/121.68 | 32.79/14.76 | 77.95/74.13 |

All six overall rates rose, but the 512K tail regressed, mainly uncovered time (+2.65 ms) rather than kernels (+0.02). B's extra host traffic for deriving residuals and shifted storage waits are not free. No evidence of context-independent performance. Different prefixes still drive different routes under identical forced tokens.

- Each teacher pair matched byte for byte: 167,772,160 logit bytes, 234,280 MCT1 bytes including header/init, 10,420,224 ordered index bytes (159 x 8 x 2048 int32), 640 ID bytes. The attention hook captured `verify_boundary_cb` output before KV gather. Also compared full outputs, logits, ordered attention and routing in separate 256-output **ordinary** 4K and 1M endpoint audits. At 1M these ordinary correctness captures used different cache capacities; only the teacher pair and the 512-output throughput pair used equal capacity. No inference of FP32 parity solely from a digest.
- `test-idx-infinity` at 16: edge cases, 64 real queries each all-VRAM/split/host, 2048/2048 set membership vs exact F16, EOF tail, zero fallback/SSD reads in verification. The standalone set check is not an order test. After restore, `-ub 1` early/middle/late 1M needles: 3/3 exact passphrases present, only 26/26/25 suffix tokens processed. Early and late also emitted trailing text, not exact-string-only completions.
- The long ladder predates the subsequent ordinary microbatch guard; all measured decode graphs and the needle suffix were **already one token**. The last guard was exercised on fresh short prompts, not another long prefill. Rebuilt affected translation units and those depending on the local BF16 header from the staged sources with ccache, relinked, and verified the 4K 32x3 replay. Exact logits, attention and MCT1 payload; device split metadata differs with free VRAM. The N25 comparison above uses this isolated native build before/after the microbatch guard.

## Sampling check

4K, empty restore for each, 160 outputs, top_k 40, top_p 0.95, min_p 0.05, seeds 38001..38005 in row order. Hit and MB are all 159 decode steps. Last column is fraction of repeated token 4-grams. No crashes, missing outputs or abrupt repetition increase. This is a short stability probe, not a quality evaluation.

| T | Overall/late | p10 | Combined % | Expert MB | Unique IDs | Repeat fraction |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 8.11/12.74 | 4.68 | 84.61 | 139.09 | 101 | .057 |
| .3 | 8.01/15.13 | 4.31 | 84.69 | 138.36 | 100 | .064 |
| .6 | 8.67/14.68 | 5.00 | 84.66 | 138.61 | 101 | .057 |
| .8 | 8.76/14.83 | 5.07 | 84.60 | 139.22 | 101 | .064 |
| 1 | 8.75/14.33 | 5.12 | 84.57 | 139.44 | 102 | .057 |

## Reproduction

Use the original local fixtures; captures, prompts and weights are not release artifacts. Build SM86 Release in the existing `build-nemo` Ninja tree with GGML_CCACHE=ON and C, CXX and CUDA compiler launchers set to ccache. Keep the GPU exclusive. Do not run the N24 `64k`/`128k` options, which would prefill. Cold short suite, original near-miss settings and corrected compact comparison:

```bash
cd ~/Betelgeuse
umask 077
run() { systemd-run --user --scope --quiet -p MemoryMax=14G -p MemorySwapMax=0 flock /tmp/betelgeuse-gpu.lock "$@"; }
run cmake --build build-nemo --target bel-server -j4
D=$HOME/bench/n38-repeat
mkdir -p "$D"
short() { run python3 scripts/nemochonk/n24_bench.py "$D/$1" --binary "$PWD/build-nemo/bin/bel-server" --host 11776 --gpu 5376 --env REUSE_EPOCH=1 --env REUSE_SLOW_PWR=1.5 --env REUSE_SLOW_HL=128 "${@:2}"; }
short native
short nm --cases code --env REUSE_NM_ALPHA=4 --env REUSE_NM_HL=16 --env REUSE_NM_K=64
short compact --env STABLE_INDEXER=1 --env SCHED_MODE=6 --env EXP_SEG_KB=0 --env LAYER_PREFILL=0 --env N29=1 --env NB35=1 --env SENTINEL=1 --env NSS=$HOME/bench/n36/experts.nb35
```

For B as measured, explicitly set `-ub 1` in a local copy of `n24_bench.py`. The post-fix native command applies this automatically to the ordinary graph. The archived B_slow command used host 12800 and the original driver, not the corrected guard. Use a private output directory each time. Verify available physical memory, not only the cgroup cap.

Existing N37 restore driver, N36 NB35 file and N37 sidecars, no prefix prefill. The first three rungs use resident ZC. The other three require existing kv4k files. The following recreates ordinary arms with the N37 timing convention; the local N38 wrapper adds decoded-only accounting and checks.

```bash
run python3 - <<'PY'
import sys
from pathlib import Path
root = Path.home() / 'bench/n37'
sys.path.insert(0, str(root))
import ab_1m as bench
bench.D = root.parent / 'n38-repeat'
for r, n, gpu, host, kv in [('4k',4096,5760,12288,512),('64k',65536,5632,11264,544),('128k',131072,5504,10752,1056),('256k',262144,5376,9984,1536),('512k',524288,4864,9728,1280),('1m',1047552,4864,8192,1536)]:
    disk = r in ('256k','512k','1m')
    cfg = dict(IDX_VRAM_RESERVE_MIB=256, IDX_SUBSET_CS=1, IDX_S2_BITS=16, IDX_QD=64, IDX_WAIT_MIN=8, BASINKV_QD=64, SCHED_MODE=6, EXP_SEG_KB=0, BASINKV_ZC=int(not disk), BASINKV_SUB_ZC=int(disk))
    if disk:
        cfg['BASINKV_KV4K_FILE'] = root / f'kv4k_{r}.bin'
    bench.run_arm('repeat_'+r, f'nemo_{r}_analysis_v1', n, 512 if r=='1m' else 256, gpu,host,kv, {'BEL_NEMO_'+k:str(v) for k,v in cfg.items()}, 'empty')
PY
```

For N37 use S2_BITS 12 and mode 0 on the saved base build. Private local drivers under `~/bench/n38` reuse `ab_1m.py`, `n32_continuum_test.py`, N35's single-slot teacher interposer and N33's CUPTI collector. `job` applies the scope, lock and compute client check. `ladder.in` and `audit.in` record arguments to `job python3 go.py`; change output names and teacher source to fresh directories before rerunning. Example: `./job python3 go.py check 4k 32,32,32 bin=canonical SCHED_MODE=6 IDX_S2_BITS=16 cap=1 cup=1`. `gpu.py check`, `summarize.py check`, `tabs.py`, `rec.py`, `hist.py`, `micro`, `needles.py` are the local analysis/diagnostic drivers. No raw captures in git.

## Governance

Live `codex /status`, IST, 5-hour / weekly remaining: 18:34 99/88%, 18:49 86/86%, 19:04 79/85%, 19:18 72/84%, 19:33 65/83%, 19:48 57/82%, 20:03 51/81%. At 30 minutes continued with a concrete candidate, then extended for clean-source validation and the corrected recent-baseline request. All engine workloads used MemoryMax=14G and MemorySwapMax=0; serialized GPU work. System-wide swap is distinct from the measured cgroup. The host OOM killer terminated two 1M startup probes and a 12800-MiB short-suite attempt even with cgroup limits. Discarded them, checked free physical memory and lowered budgets for the retained comparisons. No fresh long prefill, checkpoint payload changes or replacement sidecars.
