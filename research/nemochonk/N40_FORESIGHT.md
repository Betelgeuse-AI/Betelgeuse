# N40 Foresight: predicting physical demand on NemoChonk

Astra, local main `5677e289b`. Ordinary native decode only. Reference: corrected N38 `fb2952be6`, not the historical 23.13/25.48 short suite which bypassed prompt attention. N39-A `1b41c4453` and N39-B `5677e289b` are ancestors, not reverted. The interrupted N39-C multi-token kernels, lazy-tail / verification changes, `~/bench/n39` and unrelated working files remain local and untouched. An archive of committed main, not the interrupted binary, isolates the comparison. No new branch, worktree, model, speculative tokens, MTP or target requantization.

## Applicability matrix (before implementation)

Full papers read, including supplementary material. Results below are the authors' numbers, not this machine's.

| Work | What was measured | Transfer and exclusion |
|---|---|---|
| [SeqMoE](https://arxiv.org/abs/2609.12978v2), Dec 28 revision, sections 5-9 | Per model 45K train / 5K test trajectories (MATH, GSM8K, CodeForces, OpenOrca, ShareGPT, 0.1K-10K); 600 inference traces. Qwen3-30B FP8 on 4090, Qwen3.6-35B BF16 on 5090, GPT-OSS-120B MXFP4 and DeepSeek-V4-Flash on RTX PRO 6000; 120/256 GB host, PCIe 4/5. **96.97%** at 45% counts required experts already on device before demand loading, including prefetch. QW36 stops at 40%. **80.22%** is relative to vLLM FullLoad (pipeline parallel if needed); short single-batch 128-1024 ratios 84.82/75.69/79.20/76.65%, the three 45% cases average 80.22%. Also tests 4096-8192 and small batches. | Masked active softmax, layer-stack projection, Mamba2 state, ranking + KL then scheduled sampling; two half-stack triggers, k+3 candidate one-step recalls 90.90/88.39/90.76/85.81%, eight recursive steps with state rollback and discount 0.5 for eviction. Test bounded state and separate horizons, not a 112-228 MB model (3.46% time there). Prefix capacity min-heap then earliest deadline first assumes equal transfers. Global fixed slot base, protected fetch/compute states and generation tags transfer; device loads from mapped DRAM do not implement NVMe misses. |
| [APEX](https://arxiv.org/abs/2608.11688v1), IV-V | WikiText KL-distilled linear pre-attention router, ordinal logistic CDF of maximum required rank minus k, cumulative BCE. Granite 1B/3B, Phi mini 7B and DeepSeek V2 Lite, k/N = 8/32, 8/40, 2/16, 6/64. At threshold .97, set recall 99.4/99.4/99.0/99.0% costs **6.70/4.93/1.75/3.66 extra**. Main .90 tests: 97.4-98.2%, not full-set probability or timely DMA. | Correctness-preserving 11.41 vs ProMoE 15.39 ms (-26%) is Granite-3B at 512, synthesis-calibrated CHIPSIM, 24 TFLOPS, 819 GB/s local, LPDDR5X over modeled 256 GB/s bidirectional PCIe 6, contexts 512-2048. Keep exact miss correction; no substitution. Here same-layer shortcut is already exact pre-attention. Calibrate earlier marginal demand conditional on residency, allow zero. |
| [Fate](https://arxiv.org/abs/2502.12224v1), 4-5 | Qwen1.5-MoE 4/60 and DeepSeekMoE 6/64, 3090/1080Ti with 128/64 GB host, decode inputs <=64, outputs <=1024. Previous gate input through next gate: 78.79% decode, 97.15% with scores above 75th percentile, 99.08% after caching layers 0-3 in the example. | Measure target-gate-on-earlier-input by depth, not a blanket shallow pin. Four Nano layers alone cost 2048 pairs. Reject HQQ INT2/4 and any reordering of the authoritative reduction. |
| [CECAR](https://arxiv.org/abs/2611.20119v1), tables 1-3, appendices A/F/H/K | RTX 5070 Ti 16 GB, P51 SSD, host constrained to about 1 GB, 24 slots/layer, T=.7, p=.95, <=2048, 100 prompts/benchmark for wall time. Appendix F separates virtual identity cache from physical timing. Qwen3 96.6%/12.5 tok/s uses 7.13 instead of 8 and changes selection. Exact ML-only DeepSeek HumanEval: 54.83 -> 57.95%, 3.40 -> 3.54 tok/s. | Use expert-independent hot/cold reuse targets, not cache bonuses or pruning. Their reciprocal recency and relative frequency FFNs trained on 492 x 512 TriviaQA tokens alone cannot recover an arbitrarily distant future. Compute protected MIN for the unchanged identity stream. |

GPU hit = selected identity present on device at lookup. Combined hit = distinct GPU or host identity at lookup, not a sum that counts duplicates. Forecast precision = correct / proposed; recall = correct / required. Timely prefetch requires a correct, completed transfer before its deadline. On-demand transfers hidden by computation are not prior residency. Count all issued aligned expert bytes including mistakes separately from whole-device sector deltas (other consumers included); a request is not an attribution of individual sectors. Fence or observed wait is not the sum of concurrent service times.

## Dependency audit

`src/models/nemochonk.cpp` starts with three replicated 3072-wide streams, uses learned combinations with independent RMS gains, writes mixed residuals plus projected updates. The 28 routed blocks use a different shortcut read from the attention read. `ffn_gate_inp` projects the incoming normalized shortcut; selection uses sigmoid plus the model's correction bias, not a softmax of raw logits. Keep all ten ordered IDs, original mixture weights and reduction. Mode 6 can enqueue exact demand before independent latent-down and mixer work. The latent branch executes the native MXFP4 pair with E8M0 scales, routed norm and latent-up. The other branch runs the r=3 Householder recurrent update or exact Lightning selection and canonical BasinKV attention, then the shared FFN. Both enter the next stream write. The next exact gate cannot just skip this join. Earlier representations or a previous token give lead at the price of uncertainty, unlike a redundant same-layer APEX model.

`n_rs_seq=0` disables replay in `llama-context.cpp` and `llama-memory-recurrent.cpp`. Feature allocation requires `embeddings_layer_inp_dev` and taps require explicit layer requests. No draft model, draft KV, verifier context or second output head is requested. N39-B's 4608/10240 and BasinKV-off controls are not used. N38's one-token graph guard remains after the prefill opportunity.

## Recovered ordinary baseline

Clean build of committed main, RTX 3060 SM86, i5-12400, Foxin NVMe. No allocator revert needed. The N39-C changes are absent from this build, not deleted from the checkout. CMake without the existing Glimmer dependency failed in unrelated unguarded server references; use `BEL_GLIMMER_BASINKV` as below. These are local fixtures, not release assets. Run once with a new private D and enough free physical RAM; don't run concurrent analysis during high memory use.

```bash
cd ~/Betelgeuse
umask 077
D=$HOME/bench/n40-repeat
mkdir -p "$D/source"
git archive 5677e289b | tar -x -C "$D/source"
run() { systemd-run --user --quiet --scope -p MemoryMax=14G -p MemorySwapMax=0 flock -w 1800 /tmp/betelgeuse-gpu.lock bash -ec 'test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; exec "$@"' run "$@"; }
run cmake -S "$D/source" -B "$D/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBEL_GLIMMER_BASINKV="$HOME/basinkv" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_CCACHE=ON -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_INKLING2_ENGINE=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
run cmake --build "$D/build" --target llama-server -j4
run env LD_LIBRARY_PATH="$D/build/bin" python3 scripts/nemochonk/n24_bench.py "$D/short0" --binary "$D/build/bin/bel-server" --host 11776 --gpu 5376 --env REUSE_EPOCH=1 --env REUSE_SLOW_PWR=1.5 --env REUSE_SLOW_HL=128 --env STABLE_INDEXER=1 --env SCHED_MODE=6 --env EXP_SEG_KB=0 --env LAYER_PREFILL=0 --env N29=1 --env NB35=1 --env SENTINEL=1 --env NSS="$HOME/bench/n36/experts.nb35"
```

`-c 4096 -b 2048 -ub 32 -ctk f16 -ctv f16 -np 1 -t 6 -ngl 99 --cpu-moe --no-warmup` and N24 tensor overrides, high effort, greedy seed 42, EOS respected, no prompt cache. This is 4096 **capacity**, not the populated ladder. 53-106 prompt tokens condition the output. Five fresh servers; warm follows transition on that server. Each request generated 512 tokens. Rates exclude first output; p10 uses rolling 64 intervals. Sector MB are decimal per interval. Log: 1685 GPU + 3815 host pairs, 3,226,624 payload B, 3,227,648 direct B per miss. In the code run mean occupied unique pairs over all plans including startup was 5261.36, not steady-state capacity. Zero prefetch requests. All six ID/text digests and every MCT1 payload after the 200-byte header matched the archived corrected `~/bench/n38/direct` files; code also matches the explicit `-ub 1` reference. No process swap sampled.

| Workload | Overall tok/s | After output 128 | p10 | Device MB | Distinct IDs |
|---|---:|---:|---:|---:|---:|
| Code | 15.806 | 16.394 | 13.063 | 57.018 | 205 |
| Reasoning | 15.125 | 15.590 | 13.855 | 61.417 | 187 |
| Prose | 17.457 | 18.021 | 14.879 | 46.450 | 212 |
| Structured | 16.149 | 15.938 | 13.230 | 54.542 | 232 |
| Transition | 15.796 | 16.050 | 12.624 | 56.271 | 258 |
| Cold pooled (2555 intervals) | **16.031** | | | **55.140** | |
| Warm cross-domain | 16.331 | 17.115 | 14.442 | 54.055 | 249 |

Early restore checks, empty experts, exact same token IDs as N38: 4096 populated 10.321 overall / 15.794 late (256 outputs); 1,047,552 populated 8.806 / 10.361 (512). The historical quoted long rates are late, not overall. For the full ladder use only the final `(n-1)*28` single-token lookups; there can also be two initialization steps before the restore.

Live Codex `/status`, local IST, five-hour / weekly **remaining**: Dec 29 23:39 99/77%, 23:41 96/77%, 23:50 89/75%, 23:54 88/75%, 23:56 86/75%; Dec 30 00:11 82/74%. At 30 minutes the native suite and first populated control justified proceeding to conditional forecasts. All engine workloads use `MemoryMax=14G`, `MemorySwapMax=0`, exclusive GPU lock and process check. The cgroup cap is not a host-memory guarantee.

## Decision

**Retain native N38 V3. No 20% reduction or new throughput milestone.** On the matched cold short suite the 20% target is 43.53 aligned expert MB/step. It is above the 29.97 MB protected oracle floor but neither learned replacement nor early delivery solved it. The 4K and 128K empty-restore windows are different: compulsory demand alone exceeds 80% of live reads. Beyond a lower bound, prediction can change *when* reads finish, not eliminate them. No changes to the normal execution path or Continuum format. The optional [V4 research diff](n40-doorbell-v4.patch) is a measured reject for a scratch build only, not linked into the product.

## Populated Continuum ladder

Existing `~/.cache/betelgeuse/continuum/manifests/refs/nemo_{r}_analysis_v1.ref`; 128K ID `529d1a192cba7120eb027df9c521715a2b83aa100508ee2125be0e8d14478e13`. No prefill, checkpoint creation, conversion or manifest edits. Loaded token counts checked; all `prompt_n=0`, `expert_mode=empty`, zero GPU and host experts restored. Each rate uses the actual pending output as output 1, not a made-up initial step. Fresh greedy server per rung, seed 42, ignore EOS, 256 outputs (512 at near-1M). Overall = `(n-1)/(last-first)`, late = `(n-128)/(last-output128)`, p10 = inclusive rolling 16-interval rate. Restore is wall ms including HTTP. Host peak is cgroup MiB, VRAM sampled MiB. No cgroup swap observed. The 16K and 32K checkpoints exist locally despite not appearing in N38's table. All six common rungs matched N38 `l*` **full token files**. No historical parity claim for the two extra rungs. Starting at 64K in execution order (64K,128K,256K,512K,16K,32K), also recorded existing Sentinel logit readbacks via N31; these are not necessarily free.

| Populated | GPU/host/KV MiB | Actual pair slots G/H | Overall | Late | p10 | Restore | Peak host/VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 5760/12288/512 | 1806/3981 | 10.321 | 15.794 | 6.695 | 134.5 | 13763/11685 |
| 16384 | 5632/11264/544 | 1765/3649 | 11.406 | 16.639 | 6.964 | 243.3 | 13746/11577 |
| 32768 | 5632/11264/544 | 1765/3649 | 11.659 | 18.234 | 6.662 | 436.3 | 12567/11595 |
| 65536 | 5632/11264/544 | 1765/3649 | 11.833 | 18.273 | 8.749 | 833.2 | 14008/11629 |
| 131072 | 5504/10752/1056 | 1725/3482 | 9.787 | 12.579 | 5.923 | 1786.2 | 13476/11555 |
| 262144 | 5376/9984/1536 | 1685/3233 | 9.304 | 13.949 | 5.569 | 1867.6 | 13323/11537 |
| 524288 | 4864/9728/1280 | 1524/3150 | 8.078 | 11.619 | 5.386 | 3770.0 | 13408/11235 |
| 1047552 | 4864/8192/1536 | 1524/2651 | 8.806 | 10.361 | 6.901 | 7607.9 | 13875/11635 |

Combined % and direct expert/KV/indexer (E/K/I) and whole-device MB are **overall**. GPU and combined late are percentages of 280 selected identities per step, before fill. No forecast transfer: GPU availability at lookup is the GPU column, not the combined column; host hits still require DMA. The fill fence is the late difference of cumulative `wait_before_us` samples, excluding the final unsampled wait; KV I/O is the overall subsystem wall slice. Neither equals exclusive idle and they must not be summed. Device deltas include unrelated reads. No attribution of firmware-level NAND bytes.

| Rung | Combined | Late GPU/combined | E/K/I MB | Device | Late E MB | Late fence ms | KV I/O ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 88.63 | 66.04/94.88 | 102.78/0/0 | 104.98 | 46.27 | 26.45 | 0 |
| 16K | 90.13 | 69.77/95.36 | 89.24/0/0 | 92.48 | 41.91 | 25.60 | 0 |
| 32K | 90.10 | 70.91/96.10 | 89.45/0/0 | 89.85 | 35.28 | 21.10 | 0 |
| 64K | 90.69 | 72.13/96.31 | 84.15/0/0 | 86.69 | 33.36 | 19.83 | 0 |
| 128K | 87.17 | 65.52/91.32 | 115.93/0/0 | 118.24 | 78.42 | 46.05 | 0 |
| 256K | 90.09 | 71.44/95.56 | 89.58/4.89/0 | 96.87 | 40.12 | 18.18 | 32.16 |
| 512K | 89.90 | 68.78/94.80 | 91.27/6.79/0 | 102.27 | 47.00 | 22.85 | 41.16 |
| near-1M | 91.07 | 68.68/93.35 | 80.71/6.67/0 | 89.01 | 60.12 | 26.31 | 35.42 |

N37 mode 0, S2=12 and 9472 host MiB at near-1M is not this comparison. S2=16 keeps the original F16 keys mapped; zero indexer reads does not mean zero cost (10.68 ms/step at near-1M). Exact-index unit rerun: 64 queries each, 2048/2048, full VRAM, split, host-only and EOF tail passed. Zero live fallbacks. Canonical near-1M early / middle / late needle rerun **3/3**, 26/26/25 question tokens only, no prefix replay. Separate 4096 restore, 32 outputs, subsequent same-prefix `preserve` repeats **24.54 and 24.62** with 0.002 and 0.000 device MB/step. Not a sustained result. N38's 256K and 512K speeds were not reproduced here; token parity does not imply wall-clock parity.

## Matched capacity and physical delivery

Short rows below are independent profiling passes of the same ordered routes, not the earlier unprofiled clock. The prefix includes initialization and the real prompt; for warm it includes the entire preceding request. Capture a pre-plan bit per (routed block, expert) from the union of both tiers immediately before the first measured layer. Never infer initial residency from global popularity. Check `N40_SEED` mask count against MCT1 and slice the transition and warm requests separately. Replay **only** the last 511 intervals of each continuation, from those identities with fresh predictor and policy history. This matches initial membership, not the live tier partition, reuse statistics or transient loans. The short live read counters average **54.42 MB** vs 55.14 device. Prefix read costs excluded from both. The exposure proxy is the first-to-last lookup fence delta in ms/step.

| Case | GPU/combined % | Live MB | Fence | Initial unique | Compulsory | Protected MIN | LRU | LFU | Forecast |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Code (fit) | 68.52/93.77 | 56.30 | 35.51 | 5064 | 28.83 | 29.53 | 58.34 | 70.04 | 72.52 |
| Reasoning (fit) | 66.26/93.26 | 60.90 | 38.10 | 5496 | 24.46 | 31.98 | 68.73 | 72.27 | 79.96 |
| Prose (validation) | 70.95/94.96 | 45.57 | 28.91 | 5051 | 23.67 | 28.03 | 49.71 | 51.29 | 62.12 |
| Structured (held out) | 67.70/94.03 | 53.94 | 34.84 | 5497 | 25.10 | 29.67 | 60.50 | 64.50 | 70.06 |
| Transition (held out) | 65.82/93.87 | 55.38 | 35.37 | 5497 | 25.92 | 30.66 | 62.40 | 73.60 | 74.39 |
| Cold pooled | 67.85/93.98 | 54.42 | 34.55 | | 25.60 | 29.97 | 59.94 | 66.34 | 71.81 |
| Warm cross-domain | 70.33/94.05 | 53.75 | 34.11 | 5497 | 24.10 | 27.08 | 54.81 | 63.03 | 70.00 |

Protected MIN is a lower bound on aligned full-pair reads under a **pooled** equal-size, demand-only, mandatory-admission model. Compute the next use by reverse traversal, protect every current top ten, evict the farthest next request. All policies can use all allocated slots with zero duplicate penalty. This relaxes tier restrictions; it is not an oracle for latency, partial deliveries or changed initial placement. At 280 x 3.227648 MB/step, 29.97 corresponds to at most 96.68% no-read reuse, even with perfect foresight. 98-99% would require 18.08-9.04 MB. Even the five-domain unlimited-capacity first-touch floor is 25.60. The earlier 44.70 result had a different trace, seed and capacity.

| Empty restore | Compulsory | Protected MIN | LRU | LFU | Forecast MB/step |
|---|---:|---:|---:|---:|---:|
| 4K | 93.27 | 93.27 | 105.23 | 102.87 | 105.55 |
| 16K | 83.78 | 83.78 | 92.06 | 90.25 | 91.07 |
| 32K | 83.81 | 83.81 | 92.02 | 90.54 | 92.93 |
| 64K | 80.65 | 80.65 | 85.82 | 85.03 | 85.94 |
| 128K | 98.05 | 98.05 | 119.88 | 126.09 | 128.85 |
| 256K | 80.49 | 80.49 | 91.70 | 88.92 | 92.03 |
| 512K | 79.39 | 79.39 | 92.62 | 90.77 | 95.06 |
| near-1M | 44.12 | 53.91 | 110.49 | 78.57 | 82.48 |

At 4K and 128K the maximum savings over the whole measured window are 9.25% and 15.43%. This is not a bound on *late* performance after warm-up. At near-1M the oracle gap is real. The one-million continuation also lasts twice as long: first-touch cost amortizes differently. The lever for compulsory reads is a different initial placement with charged restoration cost, smaller **exact** transfers, or overlap. More empty slots alone cannot fix first touches. Keep the single NB35 representation, no duplicate expert shadow or second head. N35's medium-gap down repair needed dozens of runs and cost more time than whole delivery, N37's KV1K cost more IOPS, and N38 already moved indexer refinement off SSD by spending host bytes. No generic compression, scattered read or depth-pinning sweep. No 98-99% combined rate is supported on these windows.

## Bounded sequence experiment

`scripts/nemochonk/n40-foresight.cpp` trains on 511 corrected decode inputs each from code and reasoning, disjoint prose validation, then structured, transition, and restored analysis holdouts. Deliberately small data, not a Mamba reproduction. A 64-step ring of full ordered 28x10 selections finds the best lag 8-64 using twice the current stack intersection plus the preceding intersection. Its already observed successor sequences supply four copy votes. Two decaying recurrent states per pair, age, previous gap and last rank select an expert-independent cell. Smoothed count heads fit direct demand at +1/2/4/8 tokens and first use within 1/8/32/128. No right-censored target is treated as a negative. At the end of a token, discount next-demand and the 8/32/128 CDFs with weights .50/.25/.15/.10; evict lowest value, protecting this layer. No score enters the authoritative graph. No target IDs are used before their forecast; the reverse next-use table is for labels, scoring and MIN only.

Equal predicted and actual set sizes make recall@10 equal to precision@10. Carry = predict last ten again. Brier/ECE are over **all** 512 one-step Bernoulli outcomes per layer with 20 equal-width bins (low event prior 10/512); reuse Brier is for a resident key returning within 32 steps, excluding the last 32. These diagnostics use fresh empty replay, including for short cases, so no identity prehistory leaks into the comparison. Calibration over the full population can conceal very poor nonresident precision.

| Case | Carry | +1/+2/+4/+8 recall % | Brier / ECE | 32-step Brier | Correct/fixed nonresident proposals |
|---|---:|---:|---:|---:|---:|
| Prose | .365 | 42.22/38.38/36.15/33.46 | .01435/.00076 | .196 | 53/379 |
| Structured | .337 | 38.47/34.24/32.05/29.89 | .01507/.00052 | .208 | 59/463 |
| Transition | .351 | 40.58/36.78/33.88/31.49 | .01467/.00065 | .199 | 75/456 |
| 4K | .302 | 33.66/30.13/28.02/25.24 | .01580/.00129 | .220 | 16/231 |
| 16K | .336 | 37.15/33.77/32.45/30.24 | .01529/.00152 | .217 | 11/130 |
| 32K | .326 | 36.50/33.10/31.99/30.53 | .01538/.00159 | .213 | 12/159 |
| 64K | .341 | 38.07/34.62/33.22/31.67 | .01509/.00126 | .210 | 7/123 |
| 128K | .318 | 35.67/31.51/28.91/25.71 | .01562/.00132 | .218 | 33/295 |
| 256K | .320 | 37.24/34.23/33.23/31.41 | .01531/.00158 | .215 | 20/202 |
| 512K | .327 | 37.62/34.34/32.84/31.02 | .01516/.00115 | .216 | 17/219 |
| near-1M | .322 | 37.36/34.48/32.93/31.28 | .01520/.00068 | .221 | 58/768 |

Measured CPU state + four heads update 101-120 us/step (does not include evaluation sorting or victim scan); model 138240 B, state and score scratch 788760 B, independent of prefix length. Only the replay holds full trajectories. No nonresident score exceeded .50 in the empty-start screen. No live read savings. Reject: repeats are learnable but the predictor preferentially finds the hot items already in memory. At 128K even pooled LRU did better. No need to persist this state, no checkpoint changes or predictor startup cost. The old N10-C finding that even 80%+ precision at longer leads did not ensure a wall win remains important.

For a separate identically empty 1685+3815 two-tier replay, N25 / N31 Horizon / N35 Sentinel aligned MB per step were code 76.45/76.55/75.82, reasoning 84.91/84.99/82.95, prose 67.57/67.59/66.41 and structured 77.39/77.21/76.07. Same *empty* one-pool forecast replay 76.52 prose and 86.45 structured. No claim that the pooled cache emulates GPU loans, that cold decode-only rates are live prompt-start rates or that these are live ablations.

## Gate transfer and confidence

The model eval callback (`BEL_NEMO_TRACE` with `HIDDEN`) changed the code route order at initialization and later the generated digest. Reject it. `n40-tap.cpp` instead copies the live FP32 shortcut input at the existing 512-logit fetch and records the host fence time. Matched MCT1 on four short and three populated runs. A second structured run with the final interposer matched all 16268 input/logit payloads excluding timestamps. Ordered ground truth is MCT1, not a recreated sort. With archived native router matrices, same-layer reprojection recovered **100% top-ten membership** on these runs. The auxiliary logit readback alone recovered 99.30-99.65% on short and 100% on the three populated runs. Its slight discrepancy is unresolved; use it for diagnostics and Sentinel replay only, never as authority. Median 10th-11th gaps from that readback range .00424-.00674.

Fate applies the future router to the current shortcut. Gain correction first divides by the source pre-expert RMS gain (zero below 1e-6) and multiplies by the target gain. Hops count routed blocks, not necessarily adjacent physical blocks. Predict sigmoid + target selection bias. Train a 480-cell smoothed correctness table over target depth group, predicted rank and normalized gap to rank 11 (code and reasoning only). This tests marginal candidate probability instead of APEX's full-set CDF. ECE sums absolute calibration residual by feature cell divided by proposals. Diagnostic projection with NumPy on four CPU threads was about .40-.47 ms per token **batched**, excluding live readback, sorting and scheduling; the full FP32 router copy alone would be 176.16 MB. Do not allocate it in the engine.

| Case | Raw +1 | Gain +1/+2/+4 | Gain +1 recall@20 | ECE | Correct / p>=.99 proposals |
|---|---:|---:|---:|---:|---:|
| Code fit | .657 | .669/.568/.428 | .833 | - | - |
| Reasoning fit | .669 | .676/.579/.434 | .838 | - | - |
| Prose validation | .688 | .704/.611/.477 | .872 | .038 | 12000/12043 |
| Structured | .682 | .697/.599/.452 | .862 | .028 | 12224/12255 |
| 4K | .541 | .555/.421/.260 | .718 | .094 | 4413/4471 |
| 128K | .672 | .686/.585/.433 | .851 | .033 | 5715/5750 |
| near-1M | .487 | .504/.365/.218 | .667 | .115 | 5020/5099 |

Not a monotonic context-length effect: at 128K median gap .00618 vs .00427 at 4K and .00424 near 1M. Gain-adjusted first/last five target recalls are .684/.795 structured vs .611/.501 near 1M, reversing Fate's shallow trend. Narrower margins and deeper mismatch coincide with worse recall; these are distinct continuations, not proof length caused the change. First available shortcut-to-next-router median lead measured at fences was 1.21 ms on code and 2.77 ms near 1M, including current stalls; p10 .60/.70 ms respectively. There is no free extra same-layer attention window compared with the already authoritative shortcut.

`n40_gate.py` joins the matched proposals to separate instrumented V3 runs. Snapshot the next layer's GPU and host presence at the current layer's post-plan demand point. Check actual fill IDs against ordered routes and each SSD key against a whole-read submission and observed CQE. NCE1's asynchronous enqueue timestamps are not completions. Elapsed submit-to-observed-CQE includes any delayed polling, not controller time. Fixed = top ten filtered to absent identities. Confident = further require p>=.90. Paced = at most one, no current expert SSD miss, lagged per-layer lead EMA at least the past mean service estimate. Last column is wrong aligned bytes **if** issued. No speculative weight transfer was enabled in these runs.

| Case | Observed reads | CQ p50/p95 ms | Correct/fixed | Correct/confident | Correct/paced | Lead covers estimated service | Wrong MB/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| Structured | 8539 | 2.26/6.00 | 4444/12936 | 1307/1457 | 160/188 | 10 | .177 |
| 4K | 8120 | 4.06/14.18 | 3654/12683 | 1060/1379 | 55/115 | 12 | .759 |
| 128K | 9159 | 3.90/12.84 | 5094/11470 | 1575/1706 | 138/165 | 10 | .342 |
| near-1M | 12778 | 4.00/14.57 | 5566/27994 | 1332/1828 | 143/234 | 72 | .575 |

The lead screen uses observed next-router time only for scoring, not admission. It ignores DMA and concurrent KV demand, does not model a new queue trajectory, and is **not** measured on-time delivery. At 4K only 12 plausible timely vs 60 wrong. Reject for live fetch; zero issued/useful/wrong forecast transfers, zero extra staging slots. Reclassifying correct early transfers would not save their bytes.

## Doorbell V4 experiment and correctness

Mode 7 in the isolated diff keeps mode 6's pre-latent exact submission and single-owner CQ. Predict time to the next BasinKV burst with a per-layer EMA (1/8); estimate service with non-overflow-layer observed whole-batch elapsed per read (1/16, initially 2 ms). On an SSD-backed MQA layer, admit a prefix of floor(lead/service) whole confirmed reads, clamped 1-3, using distinct existing stages. Hold only the tail, release behind the first KV submission or on no-miss/done, with a hard finish fallback. Do not consume earlier CQ tags while additional parent tags are still to be allocated. Nonpreemptive Foxin: N38's 0.63 -> 6.89 ms burst behind four reads motivated the cap. No segmentation, CUDA graph address changes, extra thread, new cache state, extra head or early speculative ID. No indexer disk reads with S2=16. This tests pressure forecasting with probability-one authoritative jobs, not a fully graph-captured SeqMoE scheduler.

Matched ordinary fresh-process V3 vs V4, same builds and hooks within each pair. All six matched original full IDs and MCT1. Profiled waits are late. Single passes, not significance estimates.

| Context | V3 overall/late/p10 | V4 overall/late/p10 | E/K/I MB both | V3/V4 fence ms | Device MB | Peak host MiB V3/V4 |
|---|---|---|---|---|---|---|
| 4K | 10.48/15.77/6.87 | 10.39/15.79/6.83 | 102.78/0/0 | 26.54/26.53 | 105.18/104.31 | 13808/13392 |
| 128K | 9.75/12.64/5.86 | 9.81/12.60/5.97 | 115.93/0/0 | 45.71/45.93 | 118.53/117.38 | 13690/13406 |
| near-1M | 8.47/9.96/6.42 | 8.36/9.82/6.45 | 80.71/6.67/0 | 28.28/29.29 | 90.85/90.95 | 13436/13589 |

At near-1M, 904 held tails, 886 released at submission, 15 no-miss and 3 finish. KV I/O 36.93 -> 37.62 ms. The pressure cap did not improve the critical path. 4K and 128K have no SSD KV traffic, hence control noise rather than a demonstrated gain. No evidence to replace V3.

Separate teacher-forced controls on the same 256/512 outputs using the baseline token files and N35 teacher interposer. `cmp` passed V3 vs V4 on FP32 logits, attention capture, MCT1 and IDs at both 4K and near-1M. CUPTI exclusive intervals over first-to-last streamed outputs: kernels, non-overlapping memcpy, then uncovered time (not power-state idle). Includes tracing cost. H2D/D2H are all traced copies, not PCIe wire bytes.

| Context/mode | Teacher tok/s | Wall ms | Kernels | Copy only | Uncovered | H2D/D2H MB |
|---|---:|---:|---:|---:|---:|---:|
| 4K V3 | 9.943 | 100.58 | 28.17 | 13.79 | 58.61 | 330.85/61.27 |
| 4K V4 | 9.859 | 101.43 | 28.17 | 13.97 | 59.28 | 330.85/61.27 |
| near-1M V3 | 7.152 | 139.83 | 34.22 | 10.92 | 94.69 | 291.53/51.42 |
| near-1M V4 | 7.100 | 140.85 | 34.28 | 10.92 | 95.65 | 291.53/51.42 |

## Reproduce diagnostics

Trusted local Nano fixtures only. No prompt, weights, route records, predictor dumps or checkpoint artifacts in git. Do not apply the experiment to the interrupted checkout. The scratch patch is against committed `5677e289b`; use a separate output root, umask 077, and the `run` helper above for every engine job. The optional instrumentation is single-slot, whole NB35 and synchronous io_uring owner only. Do not interpret it for async workers, segmented or other formats.

```bash
R=$HOME/Betelgeuse
run ccache g++ -std=c++17 -O3 -Wall -Wextra -Werror "$R/scripts/nemochonk/n40-foresight.cpp" -o "$D/foresight"
run ccache g++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC -I"$R/ggml/include" "$R/scripts/nemochonk/n40-tap.cpp" -ldl -o "$D/tap.so"
run ccache g++ -std=c++17 -O3 -I"$R/src" -I"$R/ggml/include" "$R/scripts/nemochonk/n26-atlas.cpp" -L"$D/build/bin" -Wl,-rpath,"$D/build/bin" -lggml-base -o "$D/atlas"
(cd "$D/source" && git apply --check "$R/research/nemochonk/n40-doorbell-v4.patch" && git apply "$R/research/nemochonk/n40-doorbell-v4.patch")
run cmake --build "$D/build" --target llama-server -j3
```

N38 `go.py` and `job` local drivers copied to `~/bench/n40`; use fresh output names. `go.py` uses MCT1 for all runs, N31 rank interposer for the instrumented controls, N35 teacher and N38 attention hook with `cap=1`; `tap.py` substitutes the N40 interposer. `base.in` records exact args. The local `short` wrapper implements the earlier N24 command and forwards extra flags. Copy `go.py`, `tap.py`, `short`, `job`, `base.in` and the local N38 `hook.so` into a fresh sibling under `~/bench`, change the private `short` working directory and set `D` accordingly. Adjust `BIN` and `OUT` in a private copy of `needles.py` to the fresh paths. Use the compiled `tap.so` in the same directory. For the original uninstrumented 4K and near-1M controls, omit the `N31_RANK` preload from `go.py`. The following are the actual parameter sets, `b1` denotes near-1M. For N37 use `IDX_S2_BITS=12 SCHED_MODE=0` and its table in `N37_DOORBELL_RENAISSANCE.md`, not a smaller N39 GPU allocation.

```bash
cd "$D"
mkdir -p runs tap
long() { run python3 go.py "$1" "$2" "$3" bin=build/bin SCHED_MODE=6 IDX_S2_BITS=16 gpu="$4" host="$5" bkv="$6" "${@:7}"; }
long b4 4k 256 5760 12288 512
long b16 16k 256 5632 11264 544
long b32 32k 256 5632 11264 544
long b64 64k 256 5632 11264 544
long b128 128k 256 5504 10752 1056 BASINKV_ZC=1 BASINKV_SUB_ZC=0 BASINKV_KV4K_FILE=
long b256 256k 256 5376 9984 1536
long b512 512k 256 4864 9728 1280
long b1 1m 512 4864 8192 1536
long bp 4k 32,32,32 5760 12288 512
long v1 1m 512 4864 8192 1536 SCHED_MODE=7
long h1m7 1m 512 4864 8192 1536 SCHED_MODE=7 cap=1 cup=1 teach=b1
run env LD_LIBRARY_PATH="$D/build/bin" BEL_NEMO_IDX_S2_BITS=16 BEL_NEMO_IDX_SUBSET_CS=1 ../n37/test-idx-infinity
run env LD_LIBRARY_PATH="$D/build/bin" python3 needles.py
run ./foresight short0/{code,reasoning}.mct 511 5500 short0/prose.mct 511 5500 short0/structured.mct 255 5787 runs/b4/trace 255 5207 runs/b128/trace 511 4175 runs/b1/trace
run ./foresight short0/{code,reasoning}.mct 511 5500 short0/structured.mct --seed structured.mask
run env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 "$R/scripts/nemochonk/n40_gate.py" "$D" --worker "$D/atlas"
```

For `--seed`, repeat each `short0` case separately with `N40_SEED=$D/$case.mask` in the server environment, checking post-header MCT1 equality. Last 511 records per layer; split transition at `2+66+511` tokens (1456 trace bytes after header and 14336 mask bytes per token). For gates use `LD_PRELOAD=$D/tap.so N31_RANK=$D/tap/$case.f32` on each N24 `--cases $case` to `tap_$case`, and `tap.py` on `t4,t128,t1` with identical arguments to `b4,b128,b1`. For the optional screen capture separate matched controls with `BEL_NEMO_N40_IO=$D/dd$name` for `structured,4,128,1`. Local `archjob`, `diagjob`, `teachjob`, `finish`, `gpu.py` record the specific trial ordering; do not rerun build-generating scripts in place or overwrite existing captures. `n40_gate.py` expects the N10-B native router archive and optionally the historical N11 fit and N10-B prior in sibling directories. Full-capacity 14336 check on structured: all four policies equal the 54.857 compulsory floor. Truncated input and missing masks fail closed.

## Scope and governance

At 60 minutes the full baseline ladder, failed temporal screen and newly parity-matched shortcut captures justified extending for gate transfer, V4 testing, per-key I/O, teacher/CUPTI parity and exact seeded bounds. At 90 minutes the teacher comparisons and matched seed captures were underway. Closed the campaign after confirming the masks, full-capacity invariant, final interposer and parity checks. Later `/status` remaining 5h/weekly IST: 00:26 78/74%, 00:40 75/73%, 00:55 69/72%, 01:10 65/72%, 01:25 62/71%, 01:39 59/71%, 01:44 58/70%. All launches serialized, no changes to pinned checkpoints. Research branch merges: none.

No throughput is assigned to the offline predictor, gate, confidence-only or their combination. They failed their screening gates. No learned scheduler was deployed, no live combined arm, no new 256K coding, 512K agentic or long domain-transition corpus; the existing populated fixtures are analysis contexts. No trained persistent predictor, multi-user testing, whole-graph NVMe execution, new kernel or hidden semantic approximation. Retained configuration is the original ordinary engine, **not** a completed predictive speedup.
