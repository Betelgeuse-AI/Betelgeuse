# Laplace: causal transport of native router innovations

2026-12-26, CPU research on Betelgeuse `main` from `869a8c0df`. No GPU jobs, model changes, server edits or route substitutions. The public artifacts here contain neither model parameters nor captured inputs. All substantial runs used a 14G memory scope.

**Recommendation: test the training-free secant worker at h2 first, margin 0.50, two cold candidates maximum, in shadow mode. Do not enable prefetch by default.** It predicted 71.89% of selected experts two routed layers early versus 62.47% for the existing N10-R adapter, on the same eligible targets. On short cold requests the modeled gain was 3.04 ms/token before integration costs; only 1.80% of all cold pairs were completely staged by lookup. At h3 full readiness rose to 7.86%, at higher waste. No live throughput gain, 20 tok/s or 98-99% top-10 recall is demonstrated. This is a candidate generator and a falsifiable deployment test, not a release change.

## What is knowable

Read `src/models/nemochonk.cpp` (`load_arch_hparams`, `build_trunk`, `build_moe`), `src/llama-graph.cpp` (`build_moe_ffn`), the cache callbacks, `src/llama-nemo-{cpu-oracle,tokpf,pager}.h` and the local native GGUF. There are 40 raw blocks. The routed blocks are 3,4,5,7,8,9,10,12,13,14,15,17,18,19,20,22,23,24,25,27,28,29,30,32,33,34,36,37. A lead h counts entries in this list, never raw block distance. A predictor at the first router cannot causally cover the first h targets at that lead.

Let S be the three entering streams (3 x 3072), r the learned shortcut read, g the pre-expert RMS gain. Write R(v) = v/sqrt(mean(v^2)+eps). At routed block b the router sees `u_b = g_b * R(r_b^T S_b)`. The exact selected set is the largest ten of `sigmoid(W_b u_b) + bias_b` over 512 rows. Bias lives in score space, not in the selection logits or combination weights. The parallel attention read uses a different vector and gain. For example, at block 4 the GGUF shortcut read is approximately (.984,.124,0), the attention read (0,.987,.010). This is not a single residual chain. N16 already exposes the current exact shortcut before the current mixer. Predicting that same layer cannot add a routed layer of lead.

For each mixer or FFN write, `S' = A S + w f^T` in stream coordinates. The product of the intermediate A matrices transports the known state exactly, but the future read also contains a sum of `r_target^T A_last ... A_next w_j` times unknown updates. Those updates include the recurrent or indexed attention output, shared FFN and the selected latent-down, ten expert up/ReLU-squared/down, weighted sum, routed norm and latent-up path. Nonzero coefficients generally survive, and RMS couples the coordinates. Neither skipping all writes nor applying the target gate to an arbitrary earlier attention read is an identity. NCH2 contains two normalized reads, not full unnormalized S. We do not pretend to have measured an exact three-stream propagation from this trace.

## Algorithm: forecast the error of a native gate, not expert identities

At source s, strip its shortcut gain to obtain x. Ignore coordinates with absolute gain below 1e-6 rather than amplifying capture noise. Precompute `G = W_b diag(g_b)` in FP32 for target b; there is no gate quantization. Transport the known normalized direction with `p = G x`. This is the exact future logit vector if the normalized read is unchanged. Crucially, the error `e_i = z_i - p_i` becomes fully observable when the native target logits z arrive on **previous** tokens i. We need not reconstruct any unavailable intermediate expert output, nor learn a vocabulary-to-expert map.

Use a bounded local interpolant on this error. For consecutive samples in one request and one source/target pair, let `a_ij = x_i^T x_j / 3072`, `K_ij = 1 + a_ij + a_ij^2`. Query on row t with past P only:

```
z_hat_t = p_t + K[t,P] (K[P,P] + 0.25 I)^(-1) E[P,:]
```

The constant, linear and quadratic terms are the Gram matrix of `(1,x/sqrt(d),x tensor x/d)`. The kernel is positive semidefinite; the diagonal term makes it strictly positive definite. This is the unique fitted value from regularized least squares in those features, independently for every logit. It can cancel offset, slope and quadratic errors of the coarse transport where the token state is locally informative. It cannot recreate arbitrary unseen mixer innovations. This conditional smoothness is a hypothesis tested below, not a premise about all prompts.

No feature expansion or inverse in the worker: append one Cholesky row L for `K+.25I`. Store whitened innovations V. Predict `p_t + sum_{i<t} L_ti V_i`; **only after** target b is authoritative append `V_t=(z_t-z_hat_t)/L_tt`. Substituting `L_PP V_P = E_P` proves equivalence. No current z enters its own prediction. Reset on request changes and every 64 observations. Batch `secant.py` factorizes each block for convenience; leading rows are prefix-invariant. `laplace.h` constructs only the available row online. The direct prefix-solve test also corrupts the future and the current label.

The worker returns ten candidates, not ten reads. For predicted expert j the highest excluded score c is the eleventh score. Its fixed-competitor distance to exclusion is `z_hat_j - logit(clamp(c - bias_j))`, in logit units. It is not a probability and does not bound movement of competitors. Filter at the source's actual GPU+host directory, rank remaining candidates by this distance, apply a threshold and take at most two. No future residency mask or recorded miss count enters selection. Hints never authorize a slot map or remove an expert.

### Competitors and limits

`experiment.py` compares gain-corrected attention and shortcut transport, a per-channel one- or two-read centered ridge projection onto the future normalized read, and a gate-space correction. For centered source matrix U (flattened two reads) and residual logits E, solve `(UU^T + lambda I) D = E`, lambda = mean diagonal of `UU^T`. Approximate the correction `U^T D` in a randomized rank-64 output subspace of fitted residuals. The online version adds an EMA of prior logit errors (decay .85). The fitted model costs two snapshots, training captures and additional factors. The simple right-hand-side correction in secant needs no offline traces. Existing `full19_prev{2,3}moe_scale_lr.n10r` files are applied to their specified earlier **attention** rows with temperature already folded in, using native FP32 gates for a fair CPU comparison, not a claim of recreating live worker numerics.

A deterministic bound is possible given an error ball. Each logit varies by at most `||G_j|| R` for a normalized-read error of radius R. Apply monotone sigmoid and then bias to each endpoint; certifying the whole top ten requires separation of the selected lower endpoints from all excluded upper endpoints for this test. Loose intervals are inconclusive. A stronger negative diagnostic in `probe.py` solves a ten-row minimum-norm problem. Set ranks 6-10 just below and 11-15 just above the midpoint score between 10 and 11 (offset 1e-4), convert each desired score through its own inverse bias/sigmoid, and solve `delta = A^T (A A^T)^(-1) delta_logits` using the ten affected gate rows. If feasible, at least five original selections must disappear: either no bottom-five survivor remains, or all five challengers precede a survivor. Infeasible score targets count as failures.

On h3 validation, for the two-view projection without the rank correction, this witness fit inside the **realized** error ball on 94.22% of rows; median constructed radius / realized norm was 0.0189. The ball contains two sets differing by at least five selections. Any ten guesses must miss at least three on one of those two possibilities. This rules out strong uniform guarantees from that isotropic uncertainty model, not from all causal algorithms. The ball can include unrealizable states; its radius is hindsight, never an online confidence input. No information-theoretic ceiling on the frozen deterministic network is inferred.

## Protocol and measured accuracy

Local `full19` and N10-E pilot NCH2/NCT1, decode only, prompt histories used for cache warmup. Align request and position, verify token IDs, layer sequence, unique IDs, trace lengths and distinct prompts. Use manifest prompt lengths: a singleton prompt fragment looked like decode in tr_math1 and tf_math. Exclude N10-E flagged repetitive val_reason, te_reason and te_agent. Fit on 12 requests (1,668 rows), compare on four validation requests (404), report separately on four test requests (404: two coding, prose and math). The existing N10-R checkpoints retain their original training/validation convention. No splitting a session across train and test. Cold starts and 63-139 token segments are **not** steady-state production. No new model generation. FP16 historical activation captures were already recorded; original FP32 gate, gains and bias read from GGUF. Reapplying the target gate to its own captured shortcut was a diagnostic only (99.99% recall, not perfect native arithmetic).

Recall = selected intersection size divided by ten, averaged over tokens and all 28-h eligible targets. Exact = fraction of complete sets. Matching the strongest expert is not routing accuracy. Percentages below are test, unless marked.

| method | h1 | h2 | h3 | h6 |
|---|---:|---:|---:|---:|
| earlier attention, gain corrected | 57.66 | 53.24 | 47.19 | 34.03 |
| earlier shortcut, gain corrected | 69.78 | 60.95 | 53.00 | 36.40 |
| shortcut + EMA | 75.27 | 67.71 | 61.89 | 52.54 |
| N10-R prev-MoE | - | 62.47 | 58.54 | - |
| two-view projection | 66.91 | 49.88 | 36.56 | 16.64 |
| projection + rank 64 | 75.63 | 66.19 | 59.07 | 45.99 |
| projection + rank 64 + EMA | 78.94 | 72.12 | 67.32 | 60.57 |
| secant validation | 77.46 | 71.14 | 66.13 | 57.61 |
| **secant test** | **78.15** | **71.89** | **66.86** | **58.56** |
| secant exact sets | 7.44 | 3.53 | 1.96 | 0.48 |

Reject hidden-state projection alone. Even the fitted adaptive h2 method, whose highest candidate was selected 98.71% of the time, recovered only 83.27% at 16 candidates and 93.36% at 64. At h3 those figures were 78.15% and 89.83%. Fetching wider is not the solution. The fitted model's small recall advantage did not justify its extra dependencies for the first integration.

Across the first six targets the fitted adaptive method from block 0 reached 41.65% on test, from block 2 59.94%. These are within-token, after sampling, not an entire inter-token gap. Previous-token route copying got 34.07% across all layers. `history.py` uses an exact within-request frequency table (a control, not the native 16-entry approximation). Before sampling it conditions on the predecessor token's historical successor routes, without generating a candidate token. After sampling it uses the known token. At two observations and .80 neither generated a cold hint on these short requests. Relaxing to one and .50 before sampling gave 13.04% issued precision and 0.03% cold recall; after sampling 9.09% and 0.02%. No credit before the first sampled input; after-sampling jobs conservatively release at the first router for later targets. Do not generalize this negative result to long sessions or count the head/sampling gap for a yet-unknown token.

Supplemental transfer check: run **only the training-free method** on the 12 `train` requests, resetting its history each time (1,668 decode rows; includes retrieval, multi-turn, code, tools, prose, reasoning and structured tasks). These are not a new independent test for fitted methods. Secant h2/h3 reached 70.96/65.70%, versus 59.23/50.97% shortcut-only and 67.03/60.83% with EMA. With the same replay settings below, off 74.93 ms/t vs h2 .50 71.95, h3 .50 72.57. H2 issued precision 79.34%, cold recall 17.05%, fully staged 2.45%, 2.84 MB/t waste.

## Key-level replay, not server timing

`replay.py` uses N16 `calibrate()` on `~/bench/n15/p1_base_strict`. Unlike N16's perfect-count experiment, the input here has causal hidden rows and exact expert identities but no matching production cache profile. Reset per request, feed prompt positions first, and use two nested LRU stacks (1,745 GPU, 3,918 additional host, selected keys protected per lookup). This is an explicit surrogate, **not** N11 eviction or a reproduction of production miss counts. Debit 87 of N15's 4,005 host slots in every matched row for staging and worker memory. As a capacity sensitivity, the fitted experiment's off control at 4,005 was 76.27 vs 76.45 ms/t. An actual deployment also needs the rest of the runtime's memory budget.

At the source after its plan, snapshot absent keys, not future victims. Submit at most two per target after .50 ms, earliest released deadline first, eight staging credits. No queue progress assumption requiring a speculative CUDA callback. One nonpreemptible projection at a time (1,671,168 B; 1.742 GB/s speculative); demand takes priority and uses N16 calibrated k-pair waits with half-tail adjustment. Ordered victim saves/H2D at 23.13/23.41 GB/s. Bind at exact lookup only. Charge incomplete transfers, outstanding false work and DMA. Ready = **both** parts complete by binding, not GPU ready or a measured consumer deadline. Lead = release to exact lookup for issued useful jobs, not SSD idle time. The scheduler assumes continuous progress and a fixed release delay, not worker queueing, CPU contention or graph disruption. The traces cannot establish actual GPU deadlines or live physical reads.

Test, decimal MB/t, ten proposed IDs per eligible target before masking. P = useful pairs / issued, R = useful / all cold pairs (including early unsupported targets), ready denominator also all cold. Partial hits count once toward R but earn only the transferred bytes. `SSD` is modeled physical payload (demand plus speculative, no double counting); excess over 75.37 is waste. N10-R uses native-style .50 score gate, blocks >=10, four max, same delay, not identical server behavior. No lexical hints passed the conservative history threshold.

| policy | ms/t | hints / issued per t | P / R / ready % | useful / waste / SSD | lead p10 / median ms |
|---|---:|---:|---:|---:|---:|
| off | 76.45 | 0 / 0 | - | 0 / 0 / 75.37 | - |
| N10-R h2 | 75.38 | 1.50 / 1.36 | 85.40 / 5.14 / .53 | 3.54 / .61 / 75.98 | 2.02 / 5.55 |
| N10-R h3 | 75.45 | 1.32 / 1.27 | 83.43 / 4.70 / 3.39 | 3.30 / .66 / 76.03 | 3.98 / 9.35 |
| secant h1 .50 | 74.12 | 6.92 / 5.39 | 88.47 / 21.13 / .20 | 8.45 / 1.15 / 76.52 | .34 / 2.36 |
| secant h2 .25 | 72.93 | 9.37 / 7.45 | 67.72 / 22.36 / 2.51 | 13.39 / 6.90 / 82.26 | 1.68 / 5.55 |
| secant h2 .50 | 73.41 | 5.73 / 4.71 | 80.25 / 16.77 / 1.80 | 10.54 / 2.76 / 78.13 | 1.79 / 6.02 |
| secant h2 .75 | 73.87 | 3.96 / 3.36 | 88.80 / 13.23 / 1.46 | 8.58 / 1.14 / 76.51 | 2.26 / 6.75 |
| secant h2 2.0 | 75.46 | 1.12 / 1.03 | 99.28 / 4.53 / .37 | 3.21 / .02 / 75.39 | 3.17 / 8.32 |
| secant h3 .50 | 73.91 | 5.05 / 4.62 | 70.26 / 14.39 / 7.86 | 9.50 / 4.12 / 79.48 | 3.95 / 9.21 |
| secant h3 .75 | 74.37 | 3.27 / 3.06 | 79.61 / 10.80 / 6.60 | 7.35 / 1.92 / 77.29 | 4.30 / 10.31 |
| secant h6 .50 | 75.37 | 3.61 / 3.51 | 50.28 / 7.84 / 7.10 | 5.77 / 5.70 / 81.06 | 8.89 / 18.54 |

On validation h2 .50 saved 3.34 ms/t for 2.98 MB/t waste. Relaxing to .25 bought just .36 more ms for 4.14 more MB/t waste. Test h2 .50 savings by request were 3.13, 2.95, 2.60 and 3.50 ms. At .75 ms release and 1.553 GB/s speculative service, h2 .50 became 74.23 ms/t, ready 1.02%. A fitted h2 adaptive alternative at .45 ms, .50 standardized margin was 73.38 ms/t (82.94 / 16.71 / 1.95%). These differences are not statistically established wins between predictors. Short early cold bursts inflate lead in milliseconds without freeing the SSD.

[N16](../nemochonk/N16.md) strict production replay: demand 60.31, clairvoyant same-token h1/h2/h3 53.18/49.20/47.68, synthetic 80/95 h3 50.32, perfect cross-token 40.28 ms/t. Those require substantially different knowledge and workload. N16's **live** strict sliced run instead went 58.05 to 59.46 ms/t with process reads 47.65 to 48.97 MB/t, 6.66% cold recall and 1.65% on time. Do not subtract Laplace replay deltas from N15 throughput. From 16.28 tok/s strict, 20 requires about 11.43 ms/t net savings. Even the zero-cost optimistic gains here are far smaller. The 37.90 repeat is not a target calibration. No Laplace live SSD measurement was taken; the GPU remained Helium's.

## Worker handoff

Use `laplace::secant_history` in `laplace.h`, not the larger fitted `head` by default. With history length M<=64, d=3072 and E=512: O(Ed + Md + M^2 + ME + E log 11) work, O(Ed + Md + M^2 + ME) storage per pair. At h2, 26 FP32 gates plus histories are about 188 MB decimal; one target gate is 6.29 MB. A pair's gate costs 1.57M multiply-adds, versus ten native experts' two 768 by 4096 projections alone at 62.9M multiply-adds per intervening routed block, before mixer/shared work. Arithmetic savings are not latency savings. About 164 MB/t just to stream h2 gates competes with system memory traffic.

Measured i5-12400 C++ via ctypes, rotating actual heads on all 404 test rows, including observation, no graph/copy time. H2 10,504 calls: p50/p95/p99 347/443/510 us, 9.29 ms/t worker time. H3 10,100 calls: 376/455/551 us, 10.03 ms/t. Zero differing picks vs NumPy, maximum margin discrepancy for equal orders 7.06e-5. Not a native logits parity test. CPU work paused during server runs; scheduling noise can affect timings. Fitted h3 rank-64 validation probe: 423/663/1046 us, 11.46 ms/t. At h2 .50, added **exposed** overhead must stay below about 3.04 ms/t in this replay. A synchronous implementation loses.

1. Choose one h. At load, pair routed blocks by index. Allocate one history per (sequence, source, target) on heap, one private workspace per worker. Keep FP32 `inverse_gain[d]` (zero for tiny gain), `gate[E,d]` row-major G and score `bias[E]` alive. Epoch must uniquely identify request generation and token. Reset history on cancellation, missing observations, sequence changes and discontinuities.
2. Snapshot the already required `shortcut` rather than expanding `cur`. Use N16's taken/ready lifetime discipline. Also snapshot the 512 native **pre-sigmoid** logits when that block is an observation target, not the ten scores. For h2 that is at most 26 x (12,288 + 2,048) B/t. A single worker should process `history.observe(epoch, target_block, logits)` for the earlier job and `other_history.predict(shortcut, inverse_gain, gate, bias, epoch, source_block, target_block, workspace, hints)` for the later job. A stale observe returns false. Busy workers skip hints, never stall native execution. Do not feed an observation to its own query.
3. Before publishing, require a live epoch, a still-future target, a nonresident key, margin >=.50, and available staging credit. Sort qualifying hints by margin and take at most two. Use Helium's bounded queue with key deduplication, measured deadline, cancellation and generation checks. Recheck residency on dequeue. No hint owns a GPU slot; normal exact demand handles all errors or missing tails. Retire in-flight I/O and DMA before recycling buffers.
4. Run capture-only, worker-only, then real hints against matched no-hint controls. Measure queue delay, source event, SQE/CQE, bind, DMA and UP/DOWN consumer events, process reads, p99 stalls and wall time. Audit strict byte-identical routes and logits and repeat the full diverse N15 suite at constant memory. Reject unless net throughput improves without regressions. Do not enable by default on these data.

## Prior work and reproduction

- [Zhu et al., Hyper-Connections](https://arxiv.org/abs/2409.19606) and [Xie et al., mHC](https://arxiv.org/abs/2512.24880): separate width and depth mixing and inspect products of residual maps. Do not assume this checkpoint has doubly stochastic mixing.
- [Eliseev and Mazur](https://arxiv.org/abs/2312.17238) and [Zhu et al., pre-attention expert prediction](https://arxiv.org/abs/2511.10676): residual reuse and ranking, but same-layer pre-attention is already exact here. A score-space bias prevents blindly ranking raw logits.
- [Belrose et al., Tuned Lens](https://arxiv.org/abs/2303.08112): layer-dependent affine drift motivates the fitted control. [Halko, Martinsson and Tropp, Algorithm 4.1](https://arxiv.org/abs/0909.4061): range approximation on gate-visible corrections.
- [Rasmussen and Williams, GPML ch. 2, Algorithm 2.1](https://gaussianprocess.org/gpml/chapters/RW2.pdf): regularized Gram solves and Cholesky prediction. Here one prefix factor serves all 512 innovation coordinates. [Angelopoulos and Bates](https://arxiv.org/abs/2107.07511): shift and exchangeability caveats; these dependent session samples do not justify distribution-free precision guarantees. The application and comparison are the research claim, not invention of kernel regression.

From the repo root with Python 3.11+, NumPy 2, PyYAML and requests (system Python here), ccache and g++. Existing local assets: `~/Models/NemoChonk-Nano-95B-A7B.gguf`, `~/bench/{n10b/data/full19.*,n10e/pilot/data/shards/*,n10c/models/full19_prev*moe_scale_lr.n10r,n15/p1_base_strict}`. Use trusted inputs only. Keep generated candidate IDs and libraries private outside git. The probe loads the specified local library.

```sh
p=research/laplace; out=$(mktemp -d)
run() { systemd-run --user --scope -q -p MemoryMax=14G env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 python3 "$@"; }
run "$p/test_laplace.py"
ccache g++ -std=c++17 -O3 -march=native -Wall -Wextra -Werror -shared -fPIC "$p/worker.cpp" -o "$out/worker.so"
for split in val test; do
    run "$p/experiment.py" --split "$split" --out "$out/fit"
    run "$p/replay.py" --split "$split" --out "$out/fit" --methods adaptive n10r --thresholds .5 1
    run "$p/secant.py" --split "$split" --out "$out/sec"
    run "$p/replay.py" --split "$split" --out "$out/sec" --methods secant --thresholds .25 .5 .75 1 1.5 2 --delay .50 --by-request
done
for dir in sec fit; do run "$p/history.py" --split test --out "$out/$dir"; done
run "$p/replay.py" --split test --out "$out/sec" --methods secant --thresholds .5 .75 --delay .75 --bandwidth 1.553 --leads h2 h3
run "$p/secant.py" --split train --out "$out/sec" --leads h2 h3
run "$p/replay.py" --split train --out "$out/sec" --methods secant --thresholds .5 .75 --delay .50 --leads h2 h3
run "$p/online_probe.py" --split test --out "$out/sec" --worker "$out/worker.so" --leads h2 h3
for rank in 64 0; do run "$p/probe.py" --out "$out/fit" --worker "$out/worker.so" --rank "$rank"; done
```
