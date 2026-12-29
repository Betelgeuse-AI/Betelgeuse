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
