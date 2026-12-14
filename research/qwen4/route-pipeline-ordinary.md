# Ordinary decode on the elastic route pipeline

14 December 2026, research/qwen4-elastic-fixes, base 1b711f41f. RTX 3060 SM86, i5-12400, 16 GiB single channel. The initial three-task qualification fell short. It averaged 15.872 ms per generated token, leaving 1.586 ms to remove for 70. The recurrent suffix test still blocks release.

## Final ordinary profile - 70 tok/s reached on two verified Pi tasks

Run `scripts/qwen4/route-pipeline.sh ordinary` with the research build. It enables VMM, 8640 MiB (1000 permanent and 327 dynamic slots per group), pinned backing and the new optimizations. The live run also enabled BEL_EXEC_SAMPLING_TIMING=1. Original UD-IQ4_XS, no speculation, eight experts, unchanged grammar. The initial profile and controls are documented below.

The second headless Pi run is in route-lab/pi/runs/astra70short/cache8640. Both application verifiers passed. There were 13 requests and 1988 generated tokens. Total generation across both runs was exactly 5000. The last Rust response stopped on the shared cap after 99 tokens. The Rust edits passed offline Cargo tests and both CLI checks. Python passed both test suites. The third task was only run on the initial profile.

| workload | tokens | weighted tok/s | median tok/s | P10 | peak populated |
| --- | ---: | ---: | ---: | ---: | ---: |
| config-priority | 1377 | 70.96 | 71.13 | 68.21 | 5635 |
| rust-range-cli | 611 | 71.73 | 71.83 | 69.96 | 4333 |
| all 56 complete 32-token windows, weighted over all tokens | 1988 | 71.19 | 71.41 | 68.39 | 5635 |
| excluding capped request | 1889 | 71.19 | 71.44 | 68.35 | 5635 |

Generation took 27.923 s, or 14.046 ms/token. Effective request throughput was 51.04 tok/s and task throughput including tools was 48.51 tok/s over 40.981 s. Median proxy TTFT was 751 ms. Evaluated 7993 tokens at 733.28 pp/s with 39034 cached. Incremental turns evaluated 3628 at 607.79 pp/s. Peak RSS 12101 MiB, minimum available RAM 1843 MiB, peak VRAM 11579 MiB and minimum free 331 MiB. Swap was active with 209 MiB server peak, 1280 MiB system peak, net +393 MiB and 19414/113515 system pages in/out over request telemetry. Graph reuse 1948, reallocations 14 same size and zero changed size.

The short expert kernels fold the two active IQ4_XS warps in registers and use a single warp for Q4_K down. The 256-wide Q6_K up projection uses 16 lanes. HC post fusion recognizes the already scaled injection view. The scheduler sends eight exact slot IDs and can omit an empty fill branch when the merge aliases resident output and intermediates have no other users. Evaluation callbacks keep the original path. The AVX2 candidate writer matched scalar bytes on random bit patterns including tails. Pi averaged 135.79 us candidate setup, 115.47 us chain, 3.91 us grammar, 7.15 us accept and one 26.858 ms retry (13.51 us amortized).

Matched replay rose from 63.36 to 66.09 forwards/s with short experts, 69.87 with Q6_K as well, 70.56 with HC post, and 72.30 at 8640 with guarded compact IDs. All 193 full-logit hashes matched. The first compact-only experiment regressed to 63.74 from 66.09 with costly warmup. The combined 8512 run measured 70.05 including two >33 ms steps. The incremental benefit of compact IDs alone is uncertain.

CUPTI on the combined 8512 build before the final external-use guard showed 12.058 ms kernel union, 0.926 exposed large DMA, 0.032 router, 0.092 other copies, 0.106 CPU split, 0.572 uncovered synchronization, 0.559 uncovered dispatch and 0.486 other gaps in 14.831 ms instrumented. Kernel sums included 5.633 dense, 1.627 resident, 0.226 fills, 1.147 vocabulary, 0.906 QSA, 0.345 GDN, 0.624 quantization and 1.600 other. 111146/111449 kernels had graph IDs. This supersedes the earlier diagnostic ceiling. The 8 GiB comparison below applies to the earlier build.

The final resize rerun reproduced the recovery and logit delta below. Final migration recheck was still running at sign-off. Callback-dependent recurrent divergence remains a release blocker. This is one short-context run, with no long-context or release qualification.

## Execution history

I reviewed the 14 archived reports (Q1, Q1.1, Q2.1, Q2.2, A, C, Q2.3 N/O/Q/R/T/U/V and Oracle v1), c43454104 and the route-pipeline, qualification, 512K, integration/backing, elastic implementation and feature reachability reports. The useful differences are separable.

* Q2.1 fast kept 15 whole layers on device, avoiding cache transactions there, with 25 host layers and a 2992 MiB cache. Its greedy backend sampler, Q4_0 KV and short 4K profile gave 94/96 top-1 agreement. The 3072 MiB strict profile included partial block 25 placement and CPU share. The 64.26 strict and 67.51-68.92 fast rates have different arithmetic or serving conditions from grammar-constrained Pi.
* Astra distributed permanent capacity across all 40 layers. Resident work covered copies, then a fill path consumed missing rows. Permanent and dynamic hits shared one logical matrix. This traded additional scheduler crossings for smaller conditional miss sets. The original Pi median/weighted result was 61.93/62.14. Elastic storage later made each hit path process separate banks, adding graph work even when the permanent placement did not change. The audit compared 8500 unsplit (58.32/58.57) with 8200 split (53.78/53.73). Neither the capacity nor the requests there isolate branch cost.
* Fixed layout excludes the Q2.2A borrowed double layer buffers behind the non-fixed guard. The older layer stream needs a sufficiently large batch (at least 256) and excludes direct/dense mode. MMQ Q8 caching is gated off under CUDA graphs. The PLE direct convolution, tiled concat and QSA gate-contiguity optimizations remain in source. The 2326.9 pp/s historical 16K measurement does not predict short tool-turn prefill. No prefill policy was changed.

## Implementation

Enable BEL_EXPERT_SPLIT_BANK=1 and BEL_EXPERT_VMM=1 with the fixed layout. One CUDA virtual range per projection per group holds a rounded permanent physical prefix and separately releasable tail pages. The first tail bytes may share the final permanent page. A padding slot protects MMQ reads. The old shared slot map and resident/fill graph see contiguous rows, retaining accumulation order, transfer events and all eight expert contributions. This removes the additional permanent branch and its GLU, row selection and merge work. Resize fences the copy and compute streams, changes mappings without moving bases, rolls back incomplete growth and commits shapes and LRU state after success. Graphs can still be rebuilt on shape changes. Requires single-device CUDA VMM and unscaled experts. Defaults and the old split and uniform controls remain available.

Dense direct NVFP4 gather now decodes adjacent values from one byte using a half2 product. The sign bits, eight magnitudes, block scales, selected-row mask and zero padding are preserved. The finite scale and magnitude significands and their products fit FP16. No model, quantizer, routing, sampler or KV format change. BEL_EXEC_SAMPLING_TIMING=1 measures host sampling after synchronization. Counters print on sampler destruction.

## Matched execution

The route-lab ceiling fixture used the rendered config-priority 001 and 002 prefix and continuation, 2225 populated tokens, 192 fixed steps, 512-token chunks, 32768 capacity, NVFP4 direct KV, no eval callback, six threads and fully pinned experts. Each time spans decode through a synchronized copy of all 248320 FP32 logits. Omit the first eight times for graph warmup. These are single runs with no sampling. Every row below matched the same SHA-256 sequence for the prefix and all 192 complete logit vectors. The split and unsplit MCT1 traces also matched byte for byte.

| mode | actual bank MiB | slots/group | ms/step | forwards/s |
| --- | ---: | ---: | ---: | ---: |
| old unsplit | 8495.50 | 1306 | 15.973 | 62.61 |
| physical split | 8515.04 | 1306 | 17.020 | 58.76 |
| VMM | 8512 | 1307 | 15.971 | 62.61 |
| VMM paired unpack | 8512 | 1307 | 15.782 | 63.36 |
| paired, 85 permanent/layer | 8640 | 1327 | 15.786 | 63.35 |
| 15 full GPU layers and 25 cached | 8498.75 | 1389 total dynamic | 17.182 | 58.20 |

The matched split penalty was 1.047 ms. Both 1306-slot runs held 1000 permanent and 306 dynamic slots per ten layers. Both reported 4629 small-batch misses and 7522.12 MiB including one final prefill row. Requested budgets were 8500/8520 to compensate for allocation padding. Splits stayed at 42 prefill and 82 decode. Nodes went from 5725/5965 to 6125/6365. VMM restored the smaller graph. Its extra slot reflects page rounding. The paired unpack improvement was 0.190 ms on identical VMM capacity.

## Conditional demand

The 20.59 MiB figure came from an offline Q1 trace (run-1664-0, 1023 positions, 25 layers, 3072 MiB, CPU share zero). The archived Q2.1 fast held-out CUPTI summary prof_b25g_0_summary.json instead observed 47.635 MiB per forward over 188 forwards with 1.411 ms exposed. The recent 43.4 MiB figure also used a different stream. The closest current whole-layer control kept identical logits and routes on the 25 common layers and reduced decode splits to 52. It uploaded 14098.50 MiB over 192 steps (73.43 MiB/step). Its prefill phase transition also changes initial cache state. This is a matched model, context and approximate device budget comparison, not a reproduction of historical Q2.1.

scripts/qwen4/replay-placement.cpp uses the runtime ClassLRU and calibration order. It replays prefill and every forced step before counting the last 184 decode steps. Full layers occupy the beginning of each group. At 1306 slots per group the results were as follows.

| full per ten | permanent per remaining layer | MiB/step | layers with misses/step |
| ---: | ---: | ---: | ---: |
| 0 | 100 | 38.67 | 16.80 |
| 0 | 85 | 35.89 | 15.81 |
| 0 | 0 | 35.66 | 14.92 |
| 1 | 55 | 41.46 | 16.85 |
| 2 | 40 | 50.41 | 18.43 |
| 3 | 25 | 65.15 | 20.28 |
| 4 | 0 | 88.46 | 20.86 |

Whole-layer placement can remove scheduler crossings but increased traffic here. These are simulations of selected layouts, not an exhaustive layer search. On the actual 1307/1327-slot VMM traces, 100/85 permanent rows gave 38.51/34.50 MiB. The lower traffic did not improve elapsed time even with more device slots and more pinned memory. Keep 100 as the measured control. No online predictor or placement change was introduced.

Build the offline tool with B pointing at the CUDA build and run against a local MCT1 capture from LLAMA_MOE_CACHE_TRACE. The trace must end in complete 40-layer decode steps.

```sh
ccache c++ -std=c++17 -O2 -Isrc -Iggml/include -c scripts/qwen4/replay-placement.cpp -o "$B/replay-placement.o"
c++ "$B/replay-placement.o" -L"$B/bin" -Wl,-rpath,"$B/bin" -lggml-base -o "$B/replay-placement"
"$B/replay-placement" "$FIT" "$TRACE" 1306 184
```

## Critical path and empirical limit

Q2.1 light CUPTI capture, 47 complete decode-entry intervals from step 8 to entry 55, same inputs, no dropped records. GPU kernel sums below use symbol families and launch geometry. Expert fused gate/up and down are identified by IQ4_XS grid 1024 and Q4_K grid 4096 and graph order. QSA includes attention, RoPE, indexer and transforms. Generic sort and elementwise work remain under other. GDN includes convolution. Values are ms/step.

| component | unsplit | split | VMM paired |
| --- | ---: | ---: | ---: |
| dense matrix vectors | 6.405 | 6.415 | 6.405 |
| resident expert matrix vectors | 2.367 | 0.744 dynamic + 2.462 permanent | 2.364 |
| fill expert matrix vectors | 0.582 | 0.581 | 0.581 |
| vocabulary projection | 1.147 | 1.147 | 1.147 |
| QSA family | 1.135 | 1.138 | 0.903 |
| GDN family | 0.345 | 0.344 | 0.344 |
| activation quantization | 0.661 | 0.742 | 0.657 |
| other kernels | 1.904 | 2.038 | 1.908 |
| summed kernels | 14.546 | 15.609 | 14.308 |
| large expert H2D total | 1.834 | 1.872 | 1.892 |
| large H2D outside kernels | 0.827 | 0.705 | 0.911 |
| CUPTI entry span | 17.668 | 18.211 | 18.278 |

The full VMM timeline partitions into 14.260 kernel union, 0.911 additional large transfers (35.785 MiB total, 0.981 ms hidden), 0.036 router readback (40 x 32 bytes), 0.038 other H2D, 0.043 logit D2H, 0.026 D2D, 0.204 CPU split, 0.538 remaining stream synchronization, 0.903 remaining dispatch and 1.319 unattributed gaps including fixture and instrumentation work. Intervals are assigned in that order to prevent double counting. The raw dispatch/API totals of 3.023/13.266 overlap device activity. Router transfer duration alone excludes its synchronization cost. The 81 non-CPU splits and 48 sync calls illustrate the cost of the boundaries. Every warm kernel had a CUDA graph node ID (2719 per step vs 2959 split). CUPTI perturbs host scheduling. Use the uninstrumented times for throughput, not the instrumented sum plus sampler time.

For a diagnostic limit, place the union of observed routes for steps [22,54) in the 100 permanent slots of each layer. CUPTI confirmed zero large H2D in this interval. Full logits matched. The original unpack with overlap took 14.979 ms (66.76 forwards/s). With paired unpack and overlap disabled, 42 splits and a single expert path took 14.182 ms (70.51 forwards/s), leaving 0.104 ms for all serving costs. The same paired code on normal placement took 15.364 ms with overlap and 15.804 without in this window. Over all 184 measured steps disabling overlap slowed 15.782 to 16.410 ms (60.94 forwards/s), with identical logits. Keep overlap enabled.

This is an optimistic observed point for this route window. It requires future knowledge and excludes sampling. It cannot serve as a hardware upper bound or ordinary qualification. Even this point plus the measured 0.297 ms host sampler would exceed the budget, assuming serial costs. Removing all exposed DMA alone also falls short on the measured ordinary path. Dense and vocabulary projections together occupy 7.552 ms of GPU work. The 0.404 ms empty fill path in the no-miss CUPTI window and scheduler crossings are additional measured costs. A whole-token no-overlap switch loses under normal misses.

## Host backing

The archived 6 GiB conditional Q1 run (512 tokens) recorded median 44.26 and P10 41.14 with 10174/13050 tier hits and 4673.5 MiB of preads taking 3712 ms. The 49.78 raw probe and offline coverage estimates at 260 dynamic slots (0.850 at 6 GiB, 0.969 at 8 GiB) are different workloads. Only projections were available for the latter comparison.

With the same 8512 VMM bank, paired unpack, inputs and 193 matching hashes, changing full pin to 8192 MiB tier1 with fit-condmiss, buffered pread and backing timing gave 16.495 ms or 60.62 forwards/s, 95.7% of pinned. The 5041 protected slots hit 22788 of 24820 fills across prefill and decode. Staging used 26 MiB. The 2032 remaining reads moved 3302 MiB in 2934 ms including prefill. Small-batch uploads remained 7492.88 MiB. This is a forced comparison only. The Pi run used full pin.

## Headless Pi qualification

Local run route-lab/pi/runs/astra70vmm/cache8512, one pass, natural tool calls, three separate verified projects, no truncated requests. All 19 requests completed. Proxy, budget and server reconciled at 3012 generated tokens of 5000 with a 2048 per-request allowance. No free generation in the other probes.

| task | verified | generated | peak populated | weighted tok/s |
| --- | --- | ---: | ---: | ---: |
| config-priority | yes | 1106 | 4496 | 62.69 |
| rust-range-cli | yes | 646 | 4106 | 62.71 |
| jsonlog-filter | yes | 1260 | 4333 | 63.43 |

* Total generation 47.805 s, weighted 63.01 tok/s. The 86 complete 32-token windows had median 62.94, P10 61.33 and minimum 59.66. Prompts ranged from 2160 to 4260 tokens. Peak populated counts exclude the final sampled token. Longer populated contexts remain unqualified.
* Effective output was 48.93 tok/s over server arrival to completion and 46.80 tok/s across 64.362 s of Pi task time including tools (17.71 requests/min). Median proxy TTFT was 497.8 ms. Prompt processing took 13.607 s for 9942 evaluated tokens (730.65 pp/s), 50528 cached. The 16 turns with cache hits evaluated 3417 new tokens at 546.40 pp/s.
* Server RSS high water 11030 MiB, minimum host available 1877 MiB, GPU peak 11437 MiB, minimum free 473 MiB. Swap was active. Server peak 365 MiB, system peak 1234 MiB, net +13.7 MiB over the monitor run. First request start through last end saw 35517 pages in and 102066 out system-wide. These counters include other processes.
* With backend sampling requested, grammar incompatibility selected the existing host path. Across 3012 calls, candidate setup including budget averaged 180.91 us, chain 110.56 us, grammar checks 3.94 us, generated acceptance 1.87 us and retries zero. No constraints were removed. The compatible backend path is unchanged. Graph reuse was 2948 with 26 same-size and zero changed-size reallocations. No per-token thrashing appeared.

Reproduction settings for the local Pi benchmark server follow. FIT is the existing route-lab/fit order and MODEL and PLE are the original two UD-IQ4_XS files. Use the research build.

```sh
export BEL_EXPERT_LAYOUT="$FIT" BEL_EXPERT_HOT_PER_LAYER=100 BEL_EXPERT_BACKING=pin
export BEL_EXPERT_SPLIT_BANK=1 BEL_EXPERT_VMM=1 BEL_MEM_GOVERNOR=1
export BEL_QSA_DIRECT=1 BEL_QSA_ROTATIONS=1 BEL_EXEC_SAMPLING_TIMING=1
"$B/bin/bel-server" -m "$MODEL" --ple "$PLE" --host 127.0.0.1 --port 18739 \
    -c 32768 -b 2048 -ub 2048 -np 1 -ngl 99 -fa on -ctk nvfp4 -ctv nvfp4 \
    --kv-host-mib 512 --kv-hot-mib 180 -t 6 --load-mode none --lazy-mode on \
    --cache-ram 0 --no-warmup --fit off --n-cpu-moe 25 -ot per_layer_token_embd.weight=CPU \
    --moe-cache-mib 8512 --moe-cache-cpu-share 0 --cuda-graph-min-free-mib 96 --backend-sampling
```

## Correctness and limits

* The floor and selector checks passed. The direct NVFP4 test reported exact CPU, CUDA and reference results including exceptional input cases. The paired kernel also passed full-logit comparison against the original unpack on the short forced stream.
* With VMM banks before the paired unpack change, test-qsa-migration-parity compared native host, direct and forced migration at 4100+8 teacher tokens, 35140 valid cells and ten partial blocks. Maximum absolute logit difference and pool mismatches were zero. The migration suite was not repeated after the unpack change.
* test-decode-bank-shrink reduced 158 dynamic slots to 94 and ubatch 256 to 11. Insufficient headroom and injected growth failure retained 94/11. Recovery restored 156/256. Top-1 was 14162 on both paths, but maximum logit difference was 1.44854 against the different batching schedule. This verifies recovery only.
* **Release blocker remains open.** The no-callback four-sequence replay used two 448-token inputs with a 438-token common prefix. Save at 428, ingest the first tail, truncate attention, restore recurrent state, then replay the second tail against fresh evaluation at identical boundaries. The physical split run reproduced max absolute difference 6.294667 and top-1 37013 versus 36903. Earlier broad callback instrumentation reported equality at 160646, while partial capture showed divergence already in layer 3 indexer inputs. The new VMM plus paired build reported zero difference within its own run but top-1 220 on both paths. The fresh references disagree across conditions. A single internally matching run cannot resolve callback sensitivity or establish suffix equivalence. Pi cache hits and successful application tests do not settle it either.
* The 512K architecture and migration fallback remain in place. No 262K or 512K ingestion was performed. There is no qualification for full history, repeated resizing under long generation, or conditional-backed Pi in this run.
