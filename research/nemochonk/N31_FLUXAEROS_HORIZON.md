# N31 - FluxAeros Horizon: temporal residency under pressure

Base `main` `fb60ce329`, RTX 3060 SM86, 15.4 GiB RAM, Foxin NVMe. **Keep the default unchanged.** The opt-in controller passed the short exactness test. It did not consistently beat the best causal baseline. No M1 claim, no live populated-context run, no change to weights, routing, attention, execution overlap, prefill or sampler.

## What changed

`BEL_NEMO_REUSE_HORIZON=1` with the existing N11R pager enables `src/llama-nemo-horizon.h` via `llama-nemo-reuse.h` and `llama-nemo-pager.h`. Use the N25 slow and N30 rank flags below. Without rank data the same algorithm runs demand-only. It changes the host victim only; the GPU still uses N11R and the existing loan and landing-slot protocol.

- Six small logistic predictors estimate reuse in the next 4/16/32/64/128/256 layer clocks. At clock t, train on a saved feature vector from t-H with label `last > t-H`, then replace it. Stagger one quarter of the keys per head, including absent keys. No label before a complete window. These are separate conditional estimates, not a calibrated monotone CDF.
- Features include age, group prior, fast and slow demand, smoothed log interarrival, two rank trajectories, recent activity of a same-route peer and preceding layer's leading key, short returns after host displacement, prompt-only status and drift. Rank credit uses the existing N30 top 64 raw logits, not a new readback. The ordered ten selected IDs alone cause demand. A prompt boundary clears the local histories and pending label eligibility, not learned weights. Nonresident histories survive eviction. A displaced host copy is a feedback signal, not necessarily an SSD miss if a GPU copy survives.
- Price each horizon by `r/(1+r)^2`, where r is window divided by a pressure-dependent 32-128 step scale. Pressure uses recent GPU fills, host displacements and change in the fraction of keys outside W32. Combine inverse reuse odds with the N30 eviction score by geometric mean, favor recency, then discount eviction cost for recent rank momentum and recurring keys. The medium term strengthens smoothly with observed returns from outside W32. Equal 3,342,336-byte pairs have equal read cost. This does not estimate PCIe deadlines.
- Rotate over 128 host slots per replacement, skipping protected entries, continuing only if no eligible slot was found. No shadow caches in the runtime. Added payload: 20,480 x 44 B of key history, 40 x 20 B of phase state and 6 x 5,120 x 48 B of delayed features = 2,376,480 B (2.27 MiB), plus weights/vector headers. No extra device allocation or synchronization. With the flag off there is no allocation of these vectors.
- `n31_horizon.py` extends the N24/N26 replay path, not a second model of GPU replacement. `n31-rank.cpp` is an optional private diagnostic that copies the already-fenced N30 readback to a file. `n31_memory.py` measures cgroup and device counters and can run a bounded page-survival probe. No traces or weights in the repository.

## Live ordinary decode

Separate processes, 10,240 MiB host, 5,376 MiB GPU, 4,887 nominal unique slots, 4K context allocation, 512 generated outputs = 511 decode steps per request. This smaller arena tests pressure without depending on the swap seen at N24's 12,800 MiB. No other GPU compute client; `MemoryMax=14G`, `MemorySwapMax=0`. Both arms use the identical native binary, N30 readback and private diagnostic. Unrelated pre-existing working-tree edits were not staged; no alternative trunk or experimental compute flags enabled. Each A/B used the same short prompt, with a cold process except for the second request of the transition pair.

Device columns use differences of whole-device NVMe read sectors at streamed token boundaries (decimal MB/step). F16/F128 are the first 16/128 decode intervals, tail the rest after 128. Scheduler totals include probe and prompt, not just decode. `Pair delta` uses the scheduler bytes, not noisy device sectors. The transition total includes both requests.

| Case | Arm | Device | F16 | F128 | Tail | tok/s | Scheduler MB | Pair delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code | N30 | 30.128 | 152.911 | 69.222 | 17.063 | 21.398 | 31585.08 | |
| code | Horizon | 29.442 | 140.052 | 68.076 | 16.531 | 21.535 | 31384.54 | -60 |
| structured | N30 | 41.551 | 136.744 | 57.251 | 36.304 | 18.963 | 39028.46 | |
| structured | Horizon | 41.244 | 133.517 | 56.332 | 36.202 | 19.089 | 39035.14 | +2 |
| transition | N30 | 31.198 | 141.706 | 60.019 | 21.565 | 21.308 | 56973.46 | |
| transition | Horizon | 30.581 | 141.158 | 57.838 | 21.472 | 21.417 | 57100.47 | +38 |
| warm | N30 | 27.674 | 48.974 | 35.449 | 25.076 | 21.895 | included | |
| warm | Horizon | 27.915 | 49.395 | 35.370 | 25.423 | 21.895 | included | |

Code saved 200.54 MB; structured cost 6.68 MB more and transition + warm cost 127.01 MB more. Net -20 pairs over four requests, dominated by the development case. Independent live cases together **regressed** by 40 pairs. Do not interpret the structured device decrease as an expert traffic win. Repeated N30 code without changing policy or capacity gave 29.914 and 29.713 device MB/step with the same 31585.08 scheduler MB. One timing per candidate, not a significant throughput result. No extra overlap credited. The code and structured read deltas agree exactly with ranked tier replay (-60, +2).

### Exactness

`n29_check.py` passed. Entire MCT1 files matched (ordered payloads 806,624 / 823,760 / 1,626,688 B for code / structured / transition + warm). Generated IDs plus streamed text SHA-256 prefixes: `f4a08242db6c`, `4fc5c5ce1732`, `d8d3569b0eb6`, `f528d57e248c`. Raw router readbacks also compared equal: 29,302,784 B per request. No authoritative selection inferred from rank.

Separate instrumented 160-output code pair: identical generation `8c529bd83ee2`, whole MCT1 (294,112 payload B), 866,181,120 B of all up/down outputs `691e3925e38a`, **167,772,160 B of FP32 logits** (160 x 262,144) `d223274de4bf`. Native MXFP4/E8M0, BF16/FP32 trunk. No full logit claim for other requests or long context. No expert drop, new quantisation, MTP or speculative work.

## Saved-context gate

Inventoried home (including model, bench, hidden cache and archive trees), `/tmp` and `/mnt` for state/session, slot, prompt cache, snapshot, indexer, BasinKV, Continuum and large files. N09B `.state` files are diagnostic comparisons/hashes, N16 `snap` contains routes, llama.cpp cache contained GGUF headers. N24/25/27/28/29/30 include MCT1, N27A, N30R, JSON/logs and N29 expert/logit captures. No local `bench/n26` directory; its code and measured inputs are retained. NNS1 is an expert bank, not a state. No matching populated slot, prompt cache, private Continuum checkpoint or coupled BasinKV directory/backing snapshot found. The local STBLarge technical report and `/tmp/opencode/audit2_metrics.py` were available; no separate DeepSeek Audit II document found. No external source implementation used.

`llama_context::state_save_file` includes version and tokens; `state_write_data` checks architecture, not an exact model fingerprint. Hybrid memory serializes attention metadata/positions and recurrent state; hybrid-idx appends `mem_idx` where present and rejects full host-backed QSA save/load. None of that serializes the separate `nemo_basinkv` page ownership, dirty/resident data and backing as an atomic checkpoint. A backing file alone cannot replace attention KV. No artifact allowed verification of exact prefix/positions, GDP/GDN state, attention, Lightning Indexer, page map, model/config fingerprint, version, integrity and continuation/sampler together. **Fail closed**: zero restore I/O, zero new long prefills, no length ladder. Expert initial state would still have to be controlled separately.

## Matched replay protocol

N30's identical continuation reduced diversity at 64K. This sprint treats drift, not length, as the signal. The frozen N11R file and prior use the original 12 N10-B training sessions. Controller development used N24 code/long, N25 P0, the common N30R continuation and a fresh pressure code control. The six N30R arms are **one development family**, not six independent tests. N25 validation and N30 long trajectories may overlap development prompts and are diagnostics, not unseen domains. N11 validB design/editor/history/algorithm and the new structured and transition/warm comparisons were evaluated after freezing, without retuning. Each replay starts fresh; learning within a decode is causal. No future requests enter the controller. N11 files can include a previous request in the prefix.

Short MCT1: replay the actual probe and prompt through N25, then apply each policy at the same boundary. Warm replay starts after N25's first request and next prompt; live warm inherits each arm's own state. Long MCT1: missing layer-major prompt routes, seed identities, scores and nonselected logits. Use last logged seed **count**, top training-frequency identities (stable ties), GPU first 1,685, host remainder, unit seed history. This is the N26 protocol, not a recreation of N30's live 85.24 MB/step. No fabricated logits. N30R: empty start, two records per layer, take the first with raw logits and use captured IDs. Ranked live replay: same probe, prompt and raw readback as live. 511 steps short, 1,023 long, 191 N11, 160 N30R.

All replay traffic is modeled decimal MB/step, not physical measurements. `Start` counts the disjoint union. `Sample` is the unchanged anchor with rotating 128 probes (N30 if ranked, otherwise N25). ATLAS is the original N26 tournament; N30 appears only with actual logits. `MINo` is ideal full placement with ordered bypass; `MIN10` is ideal full placement protecting all ten active keys; `MIN-S` protects ten and allows only Start ideal initial keys; `MIN-I` protects ten at the exact matched initial union. Future tickets are computed after execution. The last two rows are the live pressure captures.

| Case | K | Start | N25 | ATLAS | N30 | Sample | Horizon | MINo | MIN10 | MIN-S | MIN-I |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code | 5690 | 4966 | 23.25 | 23.25 | - | 23.87 | 23.42 | 3.52 | 3.52 | 8.25 | 19.45 |
| prose | 5690 | 5071 | 24.54 | 24.54 | - | 25.04 | 24.71 | 3.86 | 3.86 | 7.91 | 18.96 |
| reasoning | 5690 | 5690 | 22.37 | 22.57 | - | 22.54 | 21.73 | 1.48 | 1.48 | 1.48 | 16.04 |
| structured | 5690 | 5470 | 28.07 | 28.21 | - | 28.58 | 27.88 | 7.96 | 7.96 | 9.40 | 18.90 |
| transition | 5690 | 5689 | 22.10 | 22.51 | - | 22.69 | 22.13 | 2.52 | 2.52 | 2.53 | 16.61 |
| warm | 5690 | 5688 | 16.57 | 16.08 | - | 16.61 | 16.57 | 4.21 | 4.21 | 4.22 | 12.03 |
| 128k_an_1024 | 5369 | 3757 | 92.70 | 90.47 | - | 92.93 | 91.64 | 36.71 | 36.72 | 41.98 | 44.95 |
| 64k_an_1024 | 5369 | 3782 | 38.54 | 37.17 | - | 38.53 | 37.42 | 15.02 | 15.02 | 20.20 | 22.41 |
| 64k_code_1024 | 5369 | 3782 | 61.39 | 56.18 | - | 61.78 | 58.89 | 22.97 | 22.99 | 28.17 | 30.95 |
| 128k_an_nm4 | 5369 | 3757 | 80.90 | 80.51 | - | 81.22 | 80.63 | 33.10 | 33.11 | 38.37 | 41.61 |
| 64k_code_nm4 | 5369 | 3782 | 56.05 | 53.50 | - | 56.24 | 54.42 | 21.62 | 21.63 | 26.81 | 29.11 |
| design | 5690 | 4024 | 68.79 | 68.79 | - | 69.40 | 69.75 | 17.17 | 17.17 | 46.32 | 57.17 |
| editor | 5690 | 5687 | 34.47 | 34.47 | - | 34.82 | 34.81 | 1.31 | 1.31 | 1.36 | 25.71 |
| history | 5690 | 3783 | 62.19 | 62.19 | - | 63.47 | 63.43 | 12.58 | 12.58 | 45.95 | 55.98 |
| algorithm | 5690 | 5690 | 63.00 | 64.10 | - | 62.91 | 61.33 | 15.71 | 15.71 | 15.71 | 40.91 |
| short | 5369 | 0 | 188.97 | 188.97 | 187.32 | 187.48 | 185.98 | 55.42 | 55.42 | 167.58 | 167.58 |
| 2k_std | 5369 | 0 | 179.84 | 179.84 | 179.02 | 179.36 | 178.21 | 49.82 | 49.82 | 161.98 | 161.98 |
| 2k_lmpf | 5369 | 0 | 176.79 | 176.79 | 176.16 | 176.45 | 175.72 | 47.75 | 47.75 | 159.91 | 159.91 |
| mean64k | 5369 | 0 | 178.27 | 178.27 | 177.71 | 178.04 | 176.87 | 48.03 | 48.03 | 160.18 | 160.18 |
| rep64k | 5369 | 0 | 179.38 | 179.38 | 178.81 | 178.67 | 178.27 | 49.28 | 49.28 | 161.43 | 161.43 |
| unrel64k | 5369 | 0 | 175.68 | 175.68 | 175.12 | 175.54 | 174.80 | 47.77 | 47.77 | 159.93 | 159.93 |
| code | 4887 | 4886 | 29.94 | 29.93 | 29.33 | 29.70 | 28.94 | 8.77 | 8.77 | 8.78 | 19.51 |
| structured | 4887 | 4887 | 41.30 | 41.35 | 40.53 | 40.65 | 40.55 | 13.33 | 13.34 | 13.34 | 21.29 |

At K=5,690 the five cold short demand rates pooled are 97.429% N25 vs 97.438% Horizon; warm 98.230% vs 98.229%. This preserves the rounded short targets in selected-route replay, not at the smaller pressure capacity. On N11 Horizon loses to N25 on three of four. The pure six-head eviction experiment without a recency anchor lost on all six N30R captures (short 194.96 vs 187.32 N30). The retained blend beats N30 on these correlated development captures, not consistently out of sample.

### Traffic and cost detail

`End` is final disjoint GPU + host occupancy (holes and duplicate loans excluded). GPU and host hits are shares of all 280 demands per step. `First` counts misses on first decode demand, including lost initial seeds. `Reread` counts second and subsequent SSD reads during decode, not all returns to previously touched keys. These columns are not additive. H2D/D2H are modeled pair payload MB/step from planner fills/saves, not bus counters. `us` is one replay wall-time sample per step for the planner, policy, rank processing and bookkeeping, excluding input parsing, prefix and oracle. The worker memoizes unchanged legacy scores, not the adaptive ones. Increment vs ranked N30 on code/structured was about 71/89 us per step. No isolated live CPU timer claim.

| Case | Policy | End | GPU% | Host% | Hit% | Reads | First | Reread | H2D | D2H | F16 | F128 | Tail | us |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| code | n25 | 5684 | 76.41 | 21.11 | 97.52 | 3554 | 3491 | 43 | 220.76 | 30.58 | 134.95 | 57.99 | 11.63 | 176 |
| code | horizon | 5683 | 76.41 | 21.09 | 97.50 | 3580 | 3500 | 54 | 220.76 | 30.58 | 134.95 | 58.65 | 11.64 | 180 |
| prose | n25 | 5680 | 74.23 | 23.15 | 97.38 | 3752 | 3534 | 158 | 241.20 | 38.79 | 137.66 | 56.17 | 13.97 | 196 |
| prose | horizon | 5680 | 74.23 | 23.13 | 97.36 | 3778 | 3540 | 173 | 241.20 | 38.79 | 137.66 | 55.91 | 14.29 | 191 |
| reasoning | n25 | 5683 | 77.34 | 20.26 | 97.61 | 3420 | 3392 | 19 | 212.02 | 28.92 | 119.49 | 55.25 | 11.38 | 191 |
| reasoning | horizon | 5683 | 77.34 | 20.33 | 97.68 | 3323 | 3298 | 19 | 212.02 | 28.92 | 114.48 | 53.14 | 11.24 | 187 |
| structured | n25 | 5685 | 74.53 | 22.47 | 97.00 | 4291 | 3724 | 407 | 238.39 | 36.44 | 118.65 | 45.30 | 22.31 | 228 |
| structured | horizon | 5685 | 74.53 | 22.49 | 97.02 | 4262 | 3750 | 318 | 238.39 | 36.44 | 118.86 | 46.24 | 21.74 | 223 |
| transition | n25 | 5683 | 76.21 | 21.43 | 97.64 | 3379 | 3313 | 45 | 222.65 | 30.50 | 121.16 | 49.53 | 12.93 | 194 |
| transition | horizon | 5682 | 76.21 | 21.43 | 97.64 | 3383 | 3317 | 41 | 222.65 | 30.50 | 121.16 | 48.62 | 13.27 | 189 |
| warm | n25 | 5682 | 74.56 | 23.67 | 98.23 | 2533 | 2364 | 123 | 238.08 | 36.98 | 30.29 | 24.83 | 13.81 | 178 |
| warm | horizon | 5682 | 74.56 | 23.67 | 98.23 | 2534 | 2377 | 101 | 238.08 | 36.98 | 29.87 | 24.60 | 13.89 | 175 |
| 128k_an_1024 | n25 | 5363 | 60.68 | 29.42 | 90.09 | 28373 | 8394 | 18690 | 368.00 | 72.96 | 209.31 | 105.26 | 90.90 | 475 |
| 128k_an_1024 | horizon | 5363 | 60.68 | 29.53 | 90.21 | 28048 | 8426 | 18445 | 368.00 | 72.96 | 209.31 | 106.93 | 89.45 | 491 |
| 64k_an_1024 | n25 | 5365 | 72.77 | 23.11 | 95.88 | 11796 | 7010 | 4008 | 254.80 | 49.91 | 171.92 | 93.17 | 30.73 | 243 |
| 64k_an_1024 | horizon | 5365 | 72.77 | 23.23 | 96.00 | 11454 | 6996 | 3580 | 254.80 | 49.91 | 171.92 | 93.22 | 29.44 | 256 |
| 64k_code_1024 | n25 | 5363 | 63.73 | 29.71 | 93.44 | 18791 | 6296 | 11579 | 339.45 | 67.92 | 189.05 | 85.31 | 57.97 | 351 |
| 64k_code_1024 | horizon | 5363 | 63.73 | 29.98 | 93.71 | 18024 | 6331 | 10866 | 339.45 | 67.92 | 189.05 | 86.38 | 54.96 | 356 |
| 128k_an_nm4 | n25 | 5367 | 63.10 | 28.26 | 91.36 | 24760 | 8285 | 15259 | 345.37 | 65.49 | 213.49 | 100.87 | 78.04 | 431 |
| 128k_an_nm4 | horizon | 5367 | 63.10 | 28.29 | 91.38 | 24680 | 8324 | 15242 | 345.37 | 65.49 | 213.49 | 102.46 | 77.51 | 458 |
| 64k_code_nm4 | n25 | 5363 | 64.92 | 29.09 | 94.01 | 17156 | 6197 | 10139 | 328.29 | 61.52 | 186.75 | 81.86 | 52.36 | 328 |
| 64k_code_nm4 | horizon | 5363 | 64.92 | 29.26 | 94.18 | 16658 | 6231 | 9658 | 328.29 | 61.52 | 186.75 | 82.72 | 50.38 | 333 |
| code | nm | 4883 | 76.41 | 20.46 | 96.87 | 4484 | 3916 | 451 | 220.76 | 30.58 | 138.92 | 66.30 | 16.97 | 494 |
| code | horizon | 4882 | 76.41 | 20.50 | 96.91 | 4424 | 3903 | 388 | 220.76 | 30.58 | 137.66 | 66.38 | 16.42 | 565 |
| structured | nm | 4882 | 74.53 | 21.14 | 95.67 | 6197 | 4267 | 1483 | 238.39 | 36.44 | 131.81 | 55.75 | 35.45 | 557 |
| structured | horizon | 4882 | 74.53 | 21.14 | 95.67 | 6199 | 4215 | 1478 | 238.39 | 36.44 | 129.52 | 54.89 | 35.75 | 646 |

Compulsory = distinct demanded keys absent from the initial union (`compulsory` in output), independent of replacement. For 128K analysis / 64K analysis / 64K code: 7,072 / 6,242 / 5,505 pairs or 23.11 / 20.39 / 17.99 MB/step. The remainder is eviction traffic for these mandatory-admit policies. On 128K, 28,048 reads = 7,072 compulsory + 20,976 eviction returns. Of the 8,426 first misses, 1,354 were evicted seeds.

Time from host eviction to a subsequent SSD demand, in decode steps (counts, not percentages; same-step possible). `EarlyMB/t` counts returns within 64. End-censored victims with no return generate no traffic.

| Case | Policy | 0-4 | 5-16 | 17-32 | 33-64 | 65-128 | 129-256 | >256 | EarlyMB/t |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128k_an_1024 | n25 | 1266 | 2639 | 2880 | 4253 | 4374 | 3519 | 2370 | 36.06 |
| 128k_an_1024 | horizon | 1188 | 2611 | 2747 | 4203 | 4348 | 3497 | 2382 | 35.12 |
| 64k_an_1024 | n25 | 302 | 651 | 558 | 936 | 928 | 1101 | 1078 | 7.99 |
| 64k_an_1024 | horizon | 288 | 535 | 508 | 789 | 922 | 1099 | 1071 | 6.93 |
| 64k_code_1024 | n25 | 865 | 1854 | 1718 | 2380 | 2626 | 2179 | 1664 | 22.27 |
| 64k_code_1024 | horizon | 684 | 1596 | 1637 | 2267 | 2509 | 2156 | 1670 | 20.20 |
| 128k_an_nm4 | n25 | 943 | 2124 | 2086 | 3186 | 3960 | 3228 | 2227 | 27.25 |
| 128k_an_nm4 | horizon | 959 | 2070 | 2140 | 3158 | 3847 | 3261 | 2239 | 27.21 |
| 64k_code_nm4 | n25 | 746 | 1434 | 1317 | 1893 | 2317 | 2564 | 1479 | 17.61 |
| 64k_code_nm4 | horizon | 565 | 1302 | 1305 | 1933 | 2194 | 2409 | 1544 | 16.68 |
| code | nm | 81 | 176 | 242 | 289 | 314 | 290 | 109 | 5.15 |
| code | horizon | 85 | 193 | 190 | 272 | 311 | 279 | 111 | 4.84 |
| structured | nm | 166 | 387 | 374 | 719 | 709 | 533 | 236 | 10.77 |
| structured | horizon | 160 | 346 | 401 | 687 | 761 | 543 | 228 | 10.43 |

## Capacity, transition and oracle gap

128K analysis at K=5,369: 36.72 ideal protected + 5.27 initial-count penalty + 2.97 initial-identity penalty + 46.69 placement/replacement gap = 91.64 MB/step before rounding. Ideal ordered bypass 36.71 does not remove the capacity floor. The N30 `nm4` generation is different (33.11 protected ideal). Neither Horizon nor a replacement-only future controller can claim 18-20 MB/step on the first trace at this K. N26's descriptive `1000 / (31 + .5681 * MB + replay_ms)` with replay overhead explicitly charged gives 11.89 vs 11.97 tok/s N25/Horizon on the first trace, not live performance or a hardware bound.

Host-only counterfactuals, same initial identities, no change to GPU slots or per-pair bytes. Last four columns refer to 128K analysis. Capacity above the measured budget is **not** allocated.

| K | 64an | 64code | 128an | N25-128 | ATLAS-128 | MIN10 | MIN-I |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4887 | 45.68 | 75.45 | 109.26 | 110.43 | 108.48 | 45.68 | 52.77 |
| 5369 | 37.42 | 58.89 | 91.64 | 92.70 | 90.47 | 36.72 | 44.95 |
| 5501 | 35.93 | 55.16 | 86.93 | 88.25 | 85.52 | 34.56 | 43.23 |
| 5530 | 35.53 | 54.10 | 86.13 | 87.32 | 84.47 | 34.09 | 42.85 |
| 5690 | 33.89 | 49.67 | 81.37 | 82.08 | 80.05 | 31.47 | 40.76 |
| 6012 | 31.12 | 41.22 | 72.22 | 72.99 | 71.16 | 27.07 | 37.37 |
| 7168 | 24.92 | 25.73 | 46.63 | 46.37 | 46.05 | 13.93 | 27.69 |
| 8192 | 22.50 | 19.36 | 33.63 | 33.09 | 33.09 | 7.34 | 23.29 |

N29 packed backing could give +132 at long settings (5,501 row), but the retained pager rejects layer-major prefill after the previous parity failure. Do not claim that capacity live. N27/N28 selective/split execution did not earn a new path. Landing buffers protect up to ten simultaneous direct reads; selling them as ten resident slots without another destination is double counting. GPU retention and host eviction already have separate prices. Keeping a promoted source duplicates a pair, not new capacity. No manifest warmed; buying all 1,612 missing pairs explicitly would cost 5,387.85 MB before decode.

At final 128K transition the 12 x 32 slab ring plus padding overlaps 375 retention slots after the ten landing slots. Of 3,309 retained host pairs, 1,237 promote to GPU alongside 448 direct seeds. This leaves 2,072 host, 1,685 GPU and 1,612 host holes. `np_ssd_streamer` writes increasing expert IDs in a circular ring. If every final slab survives until repack, only block 37 IDs 128..511 remain, not arbitrary valuable experts. Appending disjoint identities to the synthetic 3,757 seeds yields 285 new pairs. This is an optimistic identity test, not a safe CUDA handoff or measured live recovery. Scores, host offsets, DMA completion and aliasing would need validation. No second pass.

128K seed-only sweep at K=5,369. 4,042 is that final-ring experiment; 4,132 assumes 375 next-best training seeds instead. 5,369 is a free full initial placement by training prior, not an attainable warm start.

| S | F16 | F128 | Tail | Horizon | MIN-I |
| --- | --- | --- | --- | --- | --- |
| 0 | 437.64 | 158.42 | 89.40 | 98.03 | 54.26 |
| 3757 | 209.31 | 106.93 | 89.45 | 91.64 | 44.95 |
| 4042 | 200.54 | 106.30 | 89.39 | 91.51 | 44.45 |
| 4132 | 191.35 | 104.03 | 89.51 | 91.33 | 44.09 |
| 5369 | 172.55 | 103.85 | 89.38 | 91.19 | 41.19 |

The actual-tail proxy saves 0.63 MB/step over the first 128 and 0.06 thereafter. At 64K it moves 37.42/58.89 to 37.53/58.96. Do not modify streaming prefill for this result. Even idealized complete fill barely helps the sustained tail.

## Bounded overflow experiment

Before one cold N30 code process, read only the final 40 NNS1 pairs buffered with random advice. Require cold `mincore` pages first. Charge 133,693,440 B (133,709,824 device bytes in the interval), 32,640 of 32,640 pages resident immediately, **zero** by first generated token and zero at decode end. This is a survival probe, not a serving tier or a guarantee of disjoint keys. It did not survive even model startup. No page locking, second pass, speculative use, or accounting of resident duplicates as hits. The expert bank uses direct reads. Compare +128 MiB directly to the arena (+40 pairs, same payload with 0.5 MiB rounding slack). Identical generation and whole trace. It saved 68 reads (227.28 MB) without a warm pass.

| N30 code | peak current MiB sampled | peak anon | peak file | swap | full PSI ms | decode peak file | device MB/step | scheduler MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10240 | 12966.55 | 11024.71 | 8271.83 | 0 | 2.71 | 1905.05 | 30.128 | 31585.08 |
| 10240 + probe | 12050.93 | 11042.65 | 8410.16 | 0 | 191.54 | 975.30 | 29.713 | 31585.08 |
| 10368 | 12590.32 | 11166.86 | 8272.86 | 0 | 49.17 | 1389.25 | 29.423 | 31357.80 |

250 ms samples; peaks are not simultaneous. `memory.peak` 13024/12054/12594 MiB, `pgscan` 1.845/2.486/2.248 million, no scoped swap or OOM, zero sampled full PSI delta within decode on these three. System zram already in use outside the scopes. Do not infer causal stall differences from three launches. Reject unprotected overflow for this profile. Loading it later would need a charged population and protection protocol, not free page cache.

## Reproduction

Use the existing private local fixtures and a fresh private output directory. Linux x86-64, CUDA SM86, idle compute GPU, no parallel servers. `build-nemo` has `GGML_CCACHE=ON` and C/C++/CUDA launchers `ccache`. No long prefill commands.

```bash
set -eu
umask 077
S=scripts/nemochonk
D=$HOME/bench/n31-repeat
mkdir "$D"
run() { systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 "$@"; }
run cmake --build build-nemo --target llama-server -j 4
run ccache g++ -std=c++17 -O3 -Wall -Wextra -Werror -Isrc -Iggml/include "$S/n26-atlas.cpp" -Lbuild-nemo/bin -Wl,-rpath,"$PWD/build-nemo/bin" -lggml-base -o "$D/atlas"
run "$D/atlas" --self-test
for suite in dev archive holdout rank capacity slabs; do
    run python "$S/n31_horizon.py" "$D/atlas" --suite "$suite" > "$D/$suite.jsonl"
done
run ccache g++ -shared -fPIC -O2 -Iggml/include "$S/n31-rank.cpp" -ldl -o "$D/rank.so"
run ccache g++ -shared -fPIC -O2 -Iggml/include -Iinclude "$S/n29-parity.cpp" -ldl -o "$D/par.so"
flags=(--env REUSE_EPOCH=1 --env REUSE_SLOW_PWR=1.5 --env REUSE_SLOW_HL=128 --env REUSE_NM_ALPHA=4)
for i in 0 1; do
    run env PYTHONPATH="$S" LD_PRELOAD="$D/par.so" N29_EXPERTS="$D/p$i.experts" N29_LOGITS="$D/p$i.logits" python -c 'import n24_bench as b; b.GEN=160; b.main()' "$D/p$i" --host 10240 "${flags[@]}" --env REUSE_HORIZON=$i --cases code
done
run python "$S/n29_check.py" "$D/p0" "$D/p1" code --capture
live() {
    local d="$D/$1" mode=$2 host=$3 domain=$4
    shift 4
    run python "$S/n31_memory.py" "$@" "$d.cg" env LD_PRELOAD="$D/rank.so" N31_RANK="$d.rank" python "$S/n24_bench.py" "$d" --host "$host" "${flags[@]}" --env REUSE_HORIZON="$mode" --cases "$domain"
}
for domain in code structured transition; do
    for i in 0 1; do live "$domain$i" "$i" 10240 "$domain"; done
    cmp "$D/${domain}0.rank" "$D/${domain}1.rank"
    run python "$S/n29_check.py" "$D/${domain}0" "$D/${domain}1" "$domain"
    if test "$domain" != transition; then
        run python "$S/n31_horizon.py" "$D/atlas" --live "n31-repeat/${domain}0" --host 10240
    fi
done
run python "$S/n29_check.py" "$D/transition0" "$D/transition1" warm
live arena 0 10368 code
live probe 0 10240 code --probe "$HOME/bench/n10c/nemochonk_experts.nss"
```

The probe intentionally fails if already warm; do not drop system caches. The initial private hook used a shorter name-prefix check; the retained version was rebuilt and confirmed identical on the probe. The monitor logs monotonic time, current, anon, file, swap, full PSI microseconds, device read bytes, scanned pages, peak and probe pages. Self-test covers delayed eligibility, rescue, reset and protected MIN. Rolling the final 32 records of the 160-step short rank fixture changed total reads 8903 to 8905, leaving first128 unchanged at 206.337024. Rebuilt archive and live-code replay matched all non-timing fields. ASan/UBSan self-test and ranked short replay passed; the worker rejected truncated logits and out-of-range IDs. Legacy N24 code replay reproduced 28476.70 MB at 12800 MiB with N25 slow settings.

## Decision and next step

Do not promote. No copy of STBLarge source or adoption of its placement assumptions. No persistent preload, token-history model or learned route correction. The next useful implementation is a versioned, integrity-checked checkpoint coupling hybrid recurrent/indexer memory with BasinKV and a separately keyed expert identity manifest. At the next authorized populated run record seed IDs, clocks, raw rank hints and exact outputs together. Then test the rank-conditioned policy against N30 and ATLAS on identical populated trajectories, with an independent admission/eviction ablation. Until then the 128K rank-conditioned comparison is missing, not a projected win.
