# N26 - ATLAS: adaptive tiered leases for exact expert residency

Base: Betelgeuse `main` at `c0a582b30`. CPU research prototype, not a runtime change. **The SSD traffic target is infeasible on at least one archived workload at the current capacity, even with perfect future knowledge.** Changing only eviction is not a path to general 20 tok/s here. The speed limit depends on overlap; the byte limit does not.

## Decision checkpoint

- Keep N25 for production. Its measured short cold result remains 23.13 tok/s. No new performance number in this report is a live benchmark. No GPU run, new route collection, context ladder, oracle training campaign, new weights, model changes or approximate execution. CPU jobs used `MemoryMax=14G`.
- At 5,369 unique pair slots, 128K analysis (1,023 decode steps) needs **36.71 MB/step** even with free optimal initial placement and optimal replacement. Requiring all ten active pairs together gives **36.72**. Limiting initial occupancy to the actual **3,757** raises even the best possible protected result to **41.98**, 6.98 above 35. This is about this trajectory, not an asymptote in context length.
- With a causal, train-only initial profile and N25's seeded counts, ATLAS reduced requested bytes vs slow-EMA from **38.54 to 37.17**, **61.39 to 56.18** and **92.70 to 90.47** on 64K analysis, 64K code and 128K analysis. Short cold went the other way (24.06 to 24.21). Effects are too small and inconsistent for promotion. The useful result is a capacity-dependent design and falsifiable requirements for closing the gap, not another peak-rate claim.
- The dominant locality change is broader *within-window* routing, with important temporary clusters and changes of distribution. Insufficient initial residency is expensive on short decodes. It cannot explain or cure sustained re-reads. Use measured reuse and the cost of the next displaced pair, not a context-length switch.

## Population and accounting

The local N24/N25 archive contained 50 MCT1 files. Excluded the deliberate truncated file and interrupted `n24/base/reasoning`; 21 byte-identical duplicates leave 27 complete files and 28 decode segments. This covers the five frozen cold cases, the continuation in `transition.mct`, the raw diagnostic `base/code` (not pooled), both N24 long cases, all N25 P0, screen1, P1, P1v2, val1024 trajectories and both P4 arms via deduplication. Even different hashes from the same prompt are **not independent workloads**. There are only two long task families and only one at 128K. Prefilled greedy trajectories can differ; compare policies on identical ordered lookups, never subtract unrelated live arms to claim a gain.

The only persisted statistics come from the 12 `full19` training sessions (1,669 decode positions, no prompt), including the frozen N11R profile. No N24/N25, warm or test suffix enters them. Reset state between processes. Prefixes for the second request include the preceding request, never another session. Keep a topic change with its parent. N24/N25 are retrospective analysis data: the standalone learner's failure there informed the addition of the selector. They are not a blind test of that design. Freeze before replaying N11 `validB` (two separate processes with two requests each) and new synthetic seeds. No splitting a session into random train/test tokens, fitting the selector on a suffix or averaging duplicates as extra evidence. Historical N24/N25 themselves used some of these workloads during development.

Count 28 MoE layers x 10 exact IDs per step, with the block in the key. The pair is `up || down` = 3,342,336 bytes (816 x 4 KiB) of unchanged MXFP4. One miss costs `B=3.342336` decimal MB. Report `D=B*M/T`, where `M` is demand reads and `T` is the number of one-token decode plans per layer, excluding the graph probe and prompt. This is the aligned NNS1 expert payload, not observed device sectors, startup, prompt traffic, total IO, or a measured rate. At 25-35 MB/t the budget is 7.48-10.47 reads out of 280. Use 511 or 1,023 real plans, not streamed event counts: the N25 128K JSON has 1,022 events but `predicted_n=1024` and the MCT has exactly 1,023 decode steps.

Short requests replay the actual graph probe and prompt batches through the native planner. For long requests MCT1 contains the probe and decode, **not** the layer-major prompt routes, seed scores or final seed identities. The log records counts only. `U - H` computed against just the probe is not a prompt mismatch estimate. We do not reconstruct missing routes. The fixed long initial set is a counterfactual: take the top S train-count keys, ties by ordinal and expert ID, first up to 1,685 on GPU and the rest in RAM, restored epoch with unit seed strength. S is the last logged disjoint total, clipped at simulated capacity. This normalizes placement even for host-only historical configurations. It assumes retention from the existing stream, not an extra free SSD preloader; actually reading S additional pairs must be charged `S*B`. No claim that this global ranking was available in the N25 scratch layout. Profile, GPU allocation and initial strength are held fixed across matched long policies. Long N24/25 labels below refer to replacement rules, not reproduction of the live transition.

## MIN audit and tier constraints

Let `K=G+H` with `G=1685`, `H=floor(host_MiB/3.1875)-10` after reserving ten demand landing slots. At 11,776 MiB this is 3,684 host and 5,369 total; at 12,800 MiB it is 4,005 and 5,690. Temporary backing loans can consume up to ten duplicates. Main reference assumes disjoint residency, not permanent host shadows. Neither seed count nor total capacity is inferred from sequence length.

For each pair keep its next request index, infinity if absent. On an ordered lookup delete the old ticket, insert the next, then evict the farthest if over capacity. The incoming pair may be discarded immediately (bypass). An exchange of a farther retained ticket for an earlier evicted one cannot add a miss before the earlier use, and at that use the difference can be reconciled for at most the miss just saved. Induct over decisions, including the initial choice among eligible first uses. Thus `MIN(e)` means **empty, optimal replacement**. `MIN(o)` means **optimal free full placement AND optimal replacement**. Neither is static frequency ranking, nor actual N25 seeding followed by perfect eviction.

Reproduced independently with `n08_replay.optimal` at K=5,369 (including the short P0 controls for comparison). Parentheses give integer read counts. N25's 1,024-token rows quoted only the last column.

| Ordered trace | T | U | MIN(e) MB/t (reads) | MIN(o) MB/t (reads) |
|---|---:|---:|---:|---:|
| short code | 511 | 6228 | 40.74 (6228) | 5.62 (859) |
| short analysis | 511 | 6697 | 43.80 (6697) | 8.69 (1328) |
| N24 64K analysis | 511 | 8812 | 57.64 (8812) | 22.52 (3443) |
| P0 64K analysis seed0 | 511 | 8871 | 58.02 (8871) | 22.91 (3502) |
| P0 64K code | 511 | 7999 | 57.53 (8796) | 22.42 (3427) |
| N24 128K analysis | 511 | 9312 | 68.23 (10431) | 33.11 (5062) |
| 64K analysis | 1023 | 9486 | 32.56 (9965) | 15.02 (4596) |
| 64K code | 1023 | 8720 | 40.51 (12400) | 22.97 (7031) |
| 128K analysis | 1023 | 10440 | 54.25 (16604) | 36.71 (11235) |

One free key saves at most one read: on first touch the empty-start policy can fetch it and emulate retention from then on. The difference here is exactly K reads in every row. On the last row `U-K=5071`, **not** 11,235. The other 6,164 reads are unavoidable re-reads in the relaxed formulation. Counting distinct experts alone cannot give N25's bound.

For **protected MIN** remove all ten current tickets together and count those absent. Keep the earliest `K-10` non-active tickets, then install all ten next tickets. Same exchange argument restricted to non-active victims. No within-layer streaming. For a fixed initial union I use all of I, not a new set of K eligible candidates. `seed10` instead takes only the earliest S distinct first uses. `oracle10` allows S=K. Independently apply the protected algorithm at G to the initial GPU subset for a lower bound on H2D including SSD fills. The union SSD count is achievable in a free-transfer two-tier abstraction: drop unneeded victims, move surviving non-active GPU victims to host if necessary, and stage all ten in GPU. A promotion can exchange its source with a demotion through a spare landing slot after a fence. At most ten fills, including SSD arrivals, need staging. The bounds price neither transfer time nor the native choice of loans, slot probes and pointer fences. Do not assume minimum H2D, D2H and minimum exposed wall time occur together.

### Where the bytes go

With `X` the decode set, `I` the initial cache, `S=|I|`, and `M` protected MIN, two **alternative**, not additive, decompositions are:

```
D = |X minus I| + [M(I) - |X minus I|] + [D - M(I)]
  = M(best K) + [M(best S) - M(best K)] + [M(I) - M(best S)] + [D - M(I)]
```

These identities use pair counts before multiplying each term by `B/T`. The first counts compulsory *given I*, unavoidable re-reads, then replacement/tier loss. The second charges seed count, identity and replacement separately against a free optimum. For ordinary prompts true previously-unseen keys are `X minus history` (probe, prompt, prior requests); an absent but previously seen key is a placement loss, not a new key. Short cold averages 17.58 MB/t previously unseen, 17.99 first touches absent from I, zero protected capacity term, 6.22 ATLAS replacement/tier loss. For layer-major input the SSD scan makes all keys potential seeds; neither the actual initial overlap nor prompt frequencies are present in MCT1. The `unseen` counter refers only to replayed prefix plans and is not meaningful for these cases.

| 1,023 steps, K=5369 | S | Empty10 | Best K | Best S | Fixed I | Absent first | Forced re-read | ATLAS minus fixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64K analysis | 3782 | 32.56 | 15.02 | 20.20 | 22.41 | 20.39 | 2.02 | 14.76 |
| 64K code | 3782 | 40.53 | 22.99 | 28.17 | 30.95 | 17.99 | 12.96 | 25.23 |
| 128K analysis | 3757 | 54.26 | 36.72 | 41.98 | 44.95 | 23.11 | 21.85 | 45.51 |

At 128K these are 7,072 absent first touches, 6,687 additional forced reads and 13,930 above fixed-I MIN, totaling 27,689. Even perfect initial *identity* at fixed S is worth only 2.97 MB/t **under optimal replacement**. It is not a limit on how badly a particular causal policy can respond to bad seeds. At 511 steps, 3,309 ideal seeds leave 35.99 and 46.59 on N24 64K and 128K. Changing the decode horizon changes the answer.

| Same decode, same K, causal train ranking | ATLAS empty / logged S / full K | N25 empty / logged S / full K | Protected MIN with full train set |
|---|---:|---:|---:|
| 64K analysis | 45.21 / 37.17 / 36.47 | 46.54 / 38.54 / 37.72 | 18.55 |
| 64K code | 63.75 / 56.18 / 55.60 | 69.17 / 61.39 / 60.51 | 27.55 |
| 128K analysis | 96.69 / 90.47 / 89.87 | 99.28 / 92.70 / 91.98 | 41.19 |

The last roughly 1,600 profile seeds save less than 1 MB/t on all three. This is a seed-only counterfactual, not a reason to spend a second SSD pass. The long tail is not just an initial-placement problem.

## What changes in the route stream?

For each MoE ordinal `l`, estimate `p_le = count_le/(10T)`, `H_l = -sum p_le log2 p_le`, `E_l = 2^H_l`. This is the effective number of experts in the marginal distribution, not joint entropy of ordered sets and not a required number of slots. H and E below are separate unweighted means across layers. `Ww` sums per-layer distinct keys in full non-overlapping windows of w steps, then averages windows. Discard partial windows (so numbers differ slightly from N25). `JS64` averages adjacent-window Jensen-Shannon divergence in bits, `H((p+q)/2)-(H(p)+H(q))/2`. Compare a deterministic whole-token permutation (seed 26) that preserves each token's groups, ranks and exact session histogram. Single permutations are diagnostic controls, not p-values. Finite sampling alone causes positive JS.

| Trace | H | E | W64 | W128 | JS64 / shuffled | W64 shuffled | Static top K |
|---|---:|---:|---:|---:|---:|---:|---:|
| short code 511 | 6.30 | 92 | 3537 | 4461 | .12 / .11 | 3795 | 3.52 |
| 64K code P0 511 | 7.00 | 144 | 4555 | 5724 | .20 / .15 | 5006 | 36.20 |
| short analysis 511 | 6.57 | 109 | 3767 | 4824 | .15 / .11 | 4086 | 10.00 |
| N24 64K analysis 511 | 7.29 | 164 | 4113 | 5784 | .27 / .16 | 5377 | 53.61 |
| N24 128K analysis 511 | 7.30 | 174 | 4801 | 6168 | .24 / .17 | 5600 | 67.93 |
| 64K analysis 1023 | 7.04 | 138 | 3879 | 5055 | .19 / .16 | 4913 | 44.41 |
| 64K code 1023 | 7.00 | 144 | 4602 | 5907 | .21 / .14 | 4952 | 38.10 |
| 128K analysis 1023 | 7.45 | 191 | 4849 | 6544 | .29 / .19 | 5867 | 89.85 |

Static top K grants a free, fixed set chosen by **future** frequency, streaming everything else without pollution. K=5690 for short code, 5369 elsewhere. Despite this advantage, a static profile loses to dynamic MIN by 53.13 MB/t on the last row. At equal T the analysis 64K and 128K marginal entropies are close but W64 and W128 differ strongly. More diversity alone does not explain the ordering.

**Prompt mismatch.** Use actual per-token prompt routes, not unions, for these statistics. Prompt/decode mean layer JS for code, reasoning, prose, structured, transition is .57, .61, .52, .43, .55 bits; 37%, 30%, 35%, 28%, 33% of decode **accesses** respectively go to pairs absent from that prompt. For 1,024-position short analysis these are .51 bits and 8%. Presence is not frequency agreement. Prompt sample sizes differ, and this is not direct evidence about long prompt mismatch. For long contexts use the seed-count and train-profile interventions above. A future matched run should accumulate per-layer prefill counts and final GPU/host bitmaps in memory, compare to decode counts on exit and export only aggregate overlap and divergences.

**Temporal structure.** Let `m=|R_l(t) intersect R_l(t+d)|`. Single persistence is `mean(m/10)`; pair persistence is `mean(m(m-1)/90)`, i.e. both members of a uniformly drawn unordered routed pair recur together. Stack distance is the count of distinct keys strictly between two successive occurrences in the global ordered lookup stream. Reuse gap is their difference in decode steps. Exclude each key's first occurrence; the last interval is censored. The gap CDF counts repeat **accesses**, not all accesses. The diagnostics also emit local stack and gap quantiles, layer by layer.

| Trace | Stack p50/p90/p99 | Stack <1685 / <5369 | Gap p50/p90/p99 | Gap <=4 / <=16 / <=64 / <=128 | Pair d=1/8/64; shuffled d=1 |
|---|---|---|---|---|---|
| short code 511 | 608/2844/4456 | .757/.999 | 3/35/133 | .565/.793/.959/.988 | .18/.10/.09; .09 |
| 64K code P0 511 | 784/4178/6586 | .683/.966 | 4/50/189 | .522/.729/.932/.977 | .13/.06/.05; .05 |
| N24 64K analysis 511 | 798/3296/6001 | .745/.975 | 4/41/149 | .534/.783/.941/.986 | .10/.06/.03; .02 |
| N24 128K analysis 511 | 785/4428/7249 | .672/.943 | 4/55/195 | .526/.723/.917/.976 | .13/.04/.02; .03 |
| 64K analysis 1023 | 835/3244/5945 | .757/.985 | 4/44/239 | .519/.792/.932/.978 | .09/.06/.05; .04 |
| 64K code 1023 | 857/4482/7086 | .660/.945 | 4/59/250 | .502/.716/.910/.968 | .13/.06/.05; .05 |
| 128K analysis 1023 | 809/5091/8220 | .656/.913 | 4/69/287 | .513/.707/.893/.958 | .14/.05/.03; .02 |

Half of repeats still occur within four steps. On 128K analysis 8.7% of repeats cross the 5,369-slot LRU boundary, versus 0.1% on short code. This is costly with 280 requests per step. Group persistence is a near-term signal, not justification to pin every sibling indefinitely. In the 1,023-step order intervention, shuffling changed protected fixed-I MIN from 22.41 to 39.21, 30.95 to 32.80 and 44.95 to 64.58. ATLAS changed from 37.17 to 70.59, 56.18 to 61.59 and 90.47 to 125.28. Local clustering actually **saves** traffic at these marginals. The challenge is to follow moving hot sets without evicting stable experts. Equal-duration task contrasts support a combination of broader routing, changing local sets and transition loss; they cannot identify context length alone as causal independently of the generated continuation.

### Marginal value by layer

For an isolated LRU stack with b slots, the exact saving from 32 more is `B/T * count(b <= local_stack_distance < b+32)`. These are empty-start derivatives, not an additive prediction for a shared cache. `n26_locality.py` emits all 28 layers at six b values. Here are per-layer means for 128K analysis (1,023 steps). Occupancy is the observed unique GPU+host count in the second half of ATLAS replay. Costs are MB/t **per layer**.

| MoE ordinals | H | E | Distinct | W64 | Local stack p90 | Save at b=160 / 192 / 224 / 320 | Occupancy | Demand |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-5 | 8.37 | 334 | 490 | 271 | 330 | 2.19 / 1.99 / 1.65 / 1.23 | 353 | 4.29 |
| 6-16 | 7.30 | 162 | 348 | 149 | 143 | 1.01 / .71 / .44 / .08 | 153 | 3.03 |
| 17-26 | 7.05 | 137 | 325 | 139 | 127 | .89 / .60 / .37 / .02 | 137 | 2.74 |
| 27 | 7.70 | 208 | 416 | 193 | 211 | 1.55 / 1.31 / .95 / .28 | 198 | 3.96 |

Around equal partition (`5369/28=191.75`) a next early slot is often worth more than a late one. But the last layer is not typical late depth. Second-half allocation across the same four groups on 64K analysis was 267/165/170/243 and on 64K code 312/171/140/205. Use a global comparison of predicted miss cost, not fixed depth quotas. Sampling a common host pool is an approximation to pricing a slot at the lowest retained utility; allocations move on demotion. There is no separate memory allocation for each layer.

## Controller: distinguish value from occupancy

`scripts/nemochonk/n26-atlas.h` is the bounded online lease estimator; `n26-atlas.cpp` implements admission, tier accounting, the shadow tournament, a delivery probe and the independent offline references. The planner is extracted from N24, not a different GPU cache model. No reference result is an input to a causal action. One configuration is used throughout. The only controls that depend on the archived run are the available slots, initial conditions and actual demand.

For a host key i consider the event `Y_i(t)=1` if at least one demand arrives in the next 16 layer clocks. A lease ending at first hit or expiry saves approximately `P(Y_i=1 | history) * c_i` where `c_i` is the exposed cost of a demand read avoided. For equal size and one request serviced at a time with equal c, maximizing this one-window objective under a slot constraint is sorting by probability. The marginal loss of admitting j instead of keeping i is `c_i*p_i - c_j*p_j`; bypass j if positive. This is myopic: no guarantee for interacting intervals, unknown lifetimes, shadow copies, deadlines or forecast errors. All pairs here use the same B and nominal miss cost. Per-layer differences in exposure would need measured queue and slack estimates, not a guessed layer bonus.

**Lease model.** At each exact lookup update per-key EWM counts `v_h <- 1 + v_h*2^(-gap/h)` for h=8 and 128, last gap, rank and last ten-member cohort. Include ghost history even after eviction. Define `b(n)=min(11,floor(log2(n))+1)` for positive n, zero otherwise. Nine categorical features are b(age), b(train count), b(floor(2*v8)), b(floor(v128)), b(last gap), rank/3, number of last cohort members subsequently active in the past eight steps, ordinal/4 and b(floor(v128 decayed to now)). Divisions for categories are integer. Score each key by a sum z of table entries. Initialize age, prior, fast and slow terms to `-.32*min(b,9)`, `.36*(b-5)`, `.18*b`, `.22*b`; other entries start at zero. Sparse peer history avoids an all-pairs graph. Cohorts share evidence, not fate: never read an entire cohort on a prediction.

Snapshot features at steps 16, 32, ... . At the start of the step after each complete following window, update only from the closed window, not right-censored tails. For each feature cell independently, `p=sigmoid(z)`, `delta=clip(.25*sum(Y-p)/(32+sum(p*(1-p))),-.25,.25)`. Add delta, clipping weights to [-5,5]. This is a damped diagonal logistic update, not a calibrated survival law. No gradient or label buffer growing with session length. Adjacent 16-step layer histograms give `d=clip(||n1-n2||^2/(2*16*10)-1,0,1)`; subtract d from z for ages at least 16. The subtraction of one is a conservative independent-draw noise scale, not a significance test with correlated top-k. Drift acts on ranking only. Initial scores, training profile and online state are separate. A persisted profile can be updated by decaying a per-session normalized histogram toward an immutable global prior, atomically published only after request completion. That cross-session extension was **not** used to learn across test examples.

**Tier policy.** Keep N11R's GPU priority, 128 GPU probes, loan threshold 95/255, at most ten temporary copies, demand landing slots and all selected-key protections. A demotion or a proposed backing copy for a loan competes with the weakest unprotected sampled host resident. The incoming backing copy may lose; the demanded GPU slot is never denied. Recheck backing on recycle. There is no SSD read for a ghost or a policy change. Controls use the native full host scan and the corresponding N11R, N24 epoch=1 or N25 epoch=1, slow power=1.5, half-life=128. Score caching is valid only until that key's layer clock advances. Combined LRU uses the same initial union as ATLAS, newest prefix touch first, GPU then RAM order for ties; it is a one-tier recency reference, not a loan implementation.

**Why a tournament.** The standalone learner over-retained stale keys on some traces. Instead of hardcoding a domain or context, run four bounded metadata-only shadow caches from the same prefix:

1. Native N25, the anchor and starting controller.
2. Learned lease log odds with drift and group evidence.
3. Pure recency (`-age`) for rapidly changing working sets.
4. Survival-discounted stable demand `(0.25 + decayed_slow_count)/sqrt(16+age)` for stationary tails.

The challengers sample 128 rotating host candidates, with admission as above. Every 32 **completed** decode steps integrate each shadow's actual missing pairs `debt <- 2^(-32/128)*debt + reads_in_block`. Switch only if a competitor beats the active shadow by more than `K/200` discounted reads. Switch the **future decision rule**, never transfer a shadow's contents, replay a past choice or discard resident data wholesale. This is regret feedback on independent counterfactual caches, not an oracle, and switching lag can hurt. The shadows are bounded by model dimensions and capacity; they contain no weights or extra resident experts. The offline harness also keeps the ordered keys for MIN, not needed online. Reference CPU work scales as five planners plus O(28*512*10) feature work per token and occasional O(K) host scans per insertion. It is not free. Before runtime integration move shadows off the demand path, publish the last completed decision, fall back to anchor on backlog, measure CPU and account metadata against the memory cap. Exact native opt-in, if later warranted, belongs at host reservation after checking selected and in-flight keys, not at router selection.

### Comparisons, not speed predictions

| K and trace | LRU | N11R | N24 | N25 | ATLAS | Fixed-I MIN10 |
|---|---:|---:|---:|---:|---:|---:|
| 5690 short code | 24.92 | 24.63 | 23.39 | 23.25 | 23.25 | 19.45 |
| reasoning | 24.31 | 24.40 | 22.47 | 22.37 | 22.57 | 16.04 |
| prose | 26.70 | 27.20 | 24.82 | 24.54 | 24.54 | 18.96 |
| structured | 29.43 | 29.78 | 28.88 | 28.07 | 28.21 | 18.90 |
| transition | 24.78 | 24.59 | 22.25 | 22.10 | 22.51 | 16.61 |
| Five cold | 26.03 | 26.12 | 24.36 | 24.06 | 24.21 | 17.99 |
| Warm continuation | 21.51 | 22.32 | 21.08 | 16.57 | 16.08 | 12.03 |
| 5369 N24 64K 511 | 64.76 | 63.54 | 63.26 | 63.92 | 64.82 | 41.65 |
| 5369 N24 128K 511 | 99.03 | 96.47 | 96.07 | 91.94 | 90.70 | 52.28 |
| 5369 64K analysis 1023 | 36.96 | 40.89 | 40.86 | 38.54 | 37.17 | 22.41 |
| 5369 64K code 1023 | 71.20 | 67.67 | 67.51 | 61.39 | 56.18 | 30.95 |
| 5369 128K analysis 1023 | 106.45 | 98.27 | 98.11 | 92.70 | 90.47 | 44.95 |

Short transition uses the **first** 511 steps of a two-request file, not its last 511. Warm is a fresh policy decision after that policy's prefix, not pooled; ATLAS starts a new tournament from N25's prefix state. Comparing N24/N11 to N25 on warm includes prefix evolution. Short diagnostic raw code and P0 short analysis were 43.14/42.97 and 27.90/27.90 N25/ATLAS. Across all 11 repeated 64K 511-step trajectories at their logged capacities N25/ATLAS averaged 63.28/62.96 (7 wins, 1 tie); across six 128K, 82.89/82.31 (4 wins, 2 ties). These are sensitivity checks with correlated prompts, not a confidence interval. On N11 `validB` at normalized K=5690, design/editor and history/algorithm N25 vs ATLAS were 68.79/68.79, 34.47/34.47, 62.19/62.19 and 63.00/64.10. One small switch regression, not evidence of generalization at long context.

N10-C's previous learned controls, refit on CPU with the original 12 train sessions, gave `bin_p_b16` 37.02/71.21/106.16 and `lrb_6feat_hl32` 73.38/140.77/158.83 for 64K analysis/code and 128K analysis. These are single-tier controls with the same keys supplied in increasing popularity as a pseudo-prefix, neutral missing router score 0.5 and ordered decode rank. MCT1 has no score. Do not treat them as exact native comparisons. No N10-E model.

| 1023 steps | Static features | Adaptive, no peers | Always admit | Full lease alone | Selector steps anchor/lease/recent/stable |
|---|---:|---:|---:|---:|---|
| 64K analysis | 57.05 | 39.38 | 39.15 | 39.24 | 256/0/767/0 |
| 64K code | 66.01 | 57.26 | 57.25 | 57.26 | 320/383/0/320 |
| 128K analysis | 98.30 | 90.72 | 90.44 | 90.67 | 320/511/0/192 |

Static disables learning and drift. The other ablations remove one mechanism from the standalone lease. The peer term and admission are **not** consistent wins. The selector uses recency on 64K analysis, but alternates the learned and stable arms on the other two. The full tournament is not yet justified in production. N25 with only the rotation/sampling change gives 38.53/61.78/92.93. ATLAS first127 -> remaining demand is 93.48 -> 29.19, 85.56 -> 52.02, 105.85 -> 88.28; only the first tail is in range. Keep both windows visible.

## Capacity and graceful-degradation curves

All curves are metadata simulations, not allocations beyond `MemoryMax`. G stays fixed and only H changes. Short initial sets evolve with the prefix at that capacity. Long S is clipped to K, not automatically expanded. Each cell below is **ATLAS / fixed-initial protected MIN** in MB/t. The last column is the percentage of accesses missing on 128K under combined LRU / ATLAS / fixed-I MIN / free-full MIN. Convert any other entry with `100*D/(280*3.342336)`.

| K | Short five | 64K analysis | 64K code | 128K analysis | 128K miss ratios (%) |
|---:|---:|---:|---:|---:|---|
| 2560 | 123.73 / 67.21 | 142.34 / 76.40 | 212.04 / 117.88 | 241.96 / 129.22 | 28.39 / 25.85 / 13.81 / 13.42 |
| 3072 | 91.61 / 49.02 | 108.40 / 57.89 | 167.68 / 92.10 | 202.73 / 106.41 | 24.31 / 21.66 / 11.37 / 10.93 |
| 4096 | 51.50 / 27.52 | 64.20 / 33.69 | 105.37 / 55.88 | 142.58 / 72.26 | 17.47 / 15.24 / 7.72 / 7.06 |
| 4887 | 33.85 / 19.91 | 43.70 / 24.76 | 71.15 / 38.60 | 108.48 / 52.77 | 13.50 / 11.59 / 5.64 / 4.88 |
| 5369 | 27.26 / 18.39 | 37.17 / 22.41 | 56.18 / 30.95 | 90.47 / 44.95 | 11.37 / 9.67 / 4.80 / 3.92 |
| 5530 | 25.58 / 18.17 | 35.73 / 21.88 | 51.79 / 29.18 | 84.47 / 42.85 | 10.52 / 9.03 / 4.58 / 3.64 |
| 5581 | 25.13 / 18.13 | 35.21 / 21.72 | 50.58 / 28.68 | 83.03 / 42.18 | 10.27 / 8.87 / 4.51 / 3.55 |
| 5690 | 24.21 / 17.99 | 34.13 / 21.36 | 48.53 / 27.61 | 80.05 / 40.76 | 9.76 / 8.55 / 4.36 / 3.36 |
| 5784 | 23.40 / 17.93 | 33.18 / 21.05 | 45.87 / 26.69 | 77.38 / 39.60 | 9.37 / 8.27 / 4.23 / 3.21 |
| 6144 | 21.41 / 17.74 | 30.41 / 20.39 | 37.67 / 23.22 | 67.52 / 36.08 | 8.02 / 7.21 / 3.85 / 2.71 |
| 7168 | 18.68 / 17.58 | 25.00 / 20.39 | 25.19 / 18.52 | 46.05 / 27.69 | 5.21 / 4.92 / 2.96 / 1.49 |
| 8192 | 17.65 / 17.58 | 22.34 / 20.39 | 19.12 / 17.99 | 33.09 / 23.29 | 3.66 / 3.54 / 2.49 / 0.78 |
| 9216 | 17.58 / 17.58 | 20.72 / 20.39 | 17.99 / 17.99 | 26.22 / 23.11 | 2.81 / 2.80 / 2.47 / 0.43 |
| 10240 | 17.58 / 17.58 | 20.39 / 20.39 | 17.99 / 17.99 | 23.38 / 23.11 | 2.50 / 2.50 / 2.47 / 0.07 |
| 12288 | 17.58 / 17.58 | 20.39 / 20.39 | 17.99 / 17.99 | 23.11 / 23.11 | 2.47 / 2.47 / 2.47 / 0.00 |
| 14336 | 17.58 / 17.58 | 20.39 / 20.39 | 17.99 / 17.99 | 23.11 / 23.11 | 2.47 / 2.47 / 2.47 / 0.00 |

At 128K the 5,369 to 5,530 increment saves 6.00 MB/t for ATLAS but only 2.10 for fixed-I MIN. Additional capacity buys tolerance for prediction errors. At 8,192 the causal trajectory crosses 35 on this grid, requiring an extra 8,998 MiB if paid for entirely in raw host pairs. Not a recommendation to allocate that under the present cap. The floor at very high K is first touches absent from the initial set.

### Controlled synthetic tests, not 256K-1M performance

Each condition is 512 steps at K=5369 from empty, three independent RNG seeds, 28 x 10 distinct-within-layer demands per step. Top-k of `-alpha*log(rank) + iid Gumbel` implements weighted sampling without replacement. Vary support at alpha=1, flatten alpha at support 320, repeat a period of sampled rows, or independently permute the expert mapping every d steps. These levers also change realized distinct counts. The separate exact-cycle control preserves the entire histogram: 32 disjoint groups per layer, each visited 16 times, cycling through p groups at a time. All repeat gaps are p and all repeat stack distances `280*p-1`. Common random numbers couple levels within a seed. Identical base conditions appear once below. These deliberately harsh tests are not predictions of model behavior.

| Intervention | Mean U | LRU | N25 | ATLAS | Protected MIN |
|---|---:|---:|---:|---:|---:|
| distance/1 | 8960 | 58.49 | 58.49 | 58.49 | 58.49 |
| distance/4 | 8960 | 58.49 | 58.49 | 58.49 | 58.49 |
| distance/8 | 8960 | 58.49 | 58.49 | 58.49 | 58.49 |
| distance/16 | 8960 | 58.49 | 95.61 | 89.28 | 58.49 |
| distance/32 | 8960 | 935.85 | 823.20 | 566.36 | 410.12 |
| support/160 | 4480 | 29.24 | 29.24 | 29.24 | 29.24 |
| support/224 | 6263 | 66.22 | 65.29 | 64.87 | 44.76 |
| support/320 | 8864 | 146.67 | 140.03 | 135.13 | 79.36 |
| support/512 | 13543 | 237.09 | 221.72 | 211.39 | 129.87 |
| entropy/1.5 | 7543 | 61.16 | 60.52 | 60.03 | 49.24 |
| entropy/0.5 | 8960 | 305.34 | 290.55 | 282.87 | 132.55 |
| entropy/0 | 8960 | 394.97 | 390.81 | 390.97 | 162.11 |
| lag/16 | 2356 | 15.38 | 15.38 | 15.38 | 15.38 |
| lag/32 | 3660 | 23.89 | 23.89 | 23.89 | 23.89 |
| lag/64 | 5282 | 34.48 | 34.48 | 34.48 | 34.48 |
| lag/128 | 7018 | 146.82 | 127.60 | 95.91 | 78.12 |
| lag/256 | 8293 | 146.47 | 138.42 | 124.21 | 79.20 |
| drift/128 | 13371 | 179.69 | 188.77 | 181.55 | 113.41 |
| drift/32 | 14202 | 284.04 | 287.39 | 284.07 | 159.97 |
| drift/8 | 14318 | 411.38 | 409.98 | 410.43 | 212.04 |

ATLAS helps most on moderately skewed, stationary demand and delayed reuse. It is not uniformly superior. On the exact 16-step cycle 4,480 active pairs fit, yet tiered sampling, loans and history retain stale groups. At 32 steps LRU misses every access and ATLAS saves 256.84 MB/t against N25 but remains far from optimal. For iid uniform selection from 320 per layer, even knowing each layer's support only gives an expected hit fraction at most `K/(28*320)` for a causal cache assigned before the token (about 60%). The orders of magnitude matter more than the winning heuristic. The oracle can exploit future randomness; causal controllers cannot. A separate scan-resistant periodicity detector should be evaluated on new streams before adding another arm.

## Latency, deadlines and the 19.25 tok/s claim

Use `C=31 ms/t` as a **scenario** for non-SSD time, not a measured isolated kernel. N24's short fit intercept was 29.635; N25 residuals added about 1.43-1.78 ms/t. Keep the reported 93.5-96.7% traffic attribution as a motivation, not a universal law. Use D in decimal MB/t, `v=1.742 GB/s` from N23B and `s=D/v` ms. For an overlap budget A, `time=C+s-min(A,C,s)`. In particular:

- No overlap: `C+s`. At 20/25 tok/s this permits 33.098/15.678 MB/t. With 1.60 GB/s sustainable service instead, 30.4/14.4.
- Empirical exposed-time estimate: `31 + .5681*D`, retaining N24's fitted slope. N25 P3 expert scheduler logs show effective active service **1.596/1.592/1.616** GB/s across the runs, including startup. At 1.60 this slope corresponds to hiding about 9.1% of service if C stays fixed. It gives 33.44/15.84 MB/t. A descriptive calibration, not a hardware bound; do not subtract overlap twice.
- Ideal overlap: `max(C,s)`. Even granting perfect deadlines, demand must be <=87.10/69.68 MB/t, or <=80/64 at 1.60 GB/s. There is no evidence that all of C can run concurrently with reads. These estimates omit new controller and decoder overhead.

| Scenario | D | Serial ms at 1.742 | Fitted ms (tok/s) | Ideal ms at 1.742 |
|---|---:|---:|---:|---:|
| 64K analysis ATLAS | 37.17 | 52.34 | 52.12 (19.19) | 31.00 |
| 64K code ATLAS | 56.18 | 63.25 | 62.92 (15.89) | 32.25 |
| 128K analysis ATLAS | 90.47 | 82.93 | 82.39 (12.14) | 51.93 |
| 128K fixed-I MIN10 | 44.95 | 56.81 | 56.54 (17.69) | 31.00 |
| 128K best 3757 MIN10 | 41.98 | 55.10 | 54.85 (18.23) | 31.00 |
| 128K best 5369 MIN10 | 36.72 | 52.08 | 51.86 (19.28) | 31.00 |

N25's `36.7069/1.742=21.07 ms` plus about 30.88 exposed ms gives 19.25 tok/s. This assumes full free seeds, ordered MIN, this particular horizon, representation, bandwidth and **additive residual**. Just 2.08 ms more hidden service would cross 20 in our protected full-seed scenario, but would not remove any bytes. With S=3757 it instead takes 5.10 ms more overlap (15.10 for 25 tok/s) or 2.21/4.66 GB/s at constant C and no overlap. With the actual **replayed** 128K ATLAS demand even the pure SSD floor exceeds 50 ms by 1.93 and 40 ms by 11.93; the serial bandwidth requirements are 4.76/10.05 GB/s. The N25 live device 94.36 MB/t and 11.94 tok/s are separate observations, not an ATLAS measurement. Relative to 35 MB/t ATLAS misses by 2.17, 21.18 and 55.47 MB/t on the three long cases. Reaching 25 MB/t needs a further 10 on each; even 25 MB/t is not 25 tok/s serially.

Binary search of the monotone **protected** oracle, full-pair format, on 128K (1,023 plans):

| Objective | Min K with best K seeds | Min K with best min(3757,K) seeds | Extra raw MiB, latter |
|---|---:|---:|---:|
| <=35 MB/t | 5475 | 5955 | 1868 |
| <=25 MB/t | 6171 | 7191 | 5808 |
| <=33.098 MB/t (serial 20) | 5591 | 6149 | 2486 |
| <=15.678 MB/t (serial 25) | 6981 | impossible | - |

With S capped, even infinite retention costs `(10440-3757)*B/1023=21.83` MB/t in first touches. These minimum capacities are necessary under their assumptions, not sufficient for any tested causal controller.

### Delivery and tier allocation

The GPU protected minimum H2D for the same initial GPU subsets is 127.99/179.44/188.71 MB/t. ATLAS H2D is 254.80/339.57/368.08, D2H 49.91/67.74/71.72. These counts include promotions and SSD arrivals, not non-expert traffic. N11R's GPU policy gives nearly the same H2D as N25 here. Keep the fast loan path rather than sacrificing unique occupancy for persistent duplicates (N10-D). A future two-price governor should compare the expected cost of losing **all** copies (`SSD + upload`) to losing only the GPU copy (`upload`), subtracting the cost of a needed demotion and protecting concurrent readers. Reassign host slots by the global SSD price, then compare GPU admissions on incremental upload saving. Permanent promotion is not justified by SSD popularity alone. This extension is not included in the measured controller.

**Causal deadline probe.** Reserve one extra host landing slot, reducing K to 5368. For h=3 layers including wrap or h=28 (same layer next token), condition on current block and first ordered ID. Store the last completed target top ten for that source. Try the first currently nonresident target, one pending prediction at a time, discarded at its deadline if wrong. Charge every submission including at end of trace. Never populate the cache on a prediction. An exact later demand can consume that landing; all demand decisions are unchanged. Simulate a single nonpreemptive device, 2.089 ms per pair (1.60 GB/s), 31/28 ms per layer, 0.30 ms same-layer slack per nonempty demand batch. After demand service enqueue prediction; if an earlier transfer is still busy, demand waits. A three-layer lead has nominal 3.32 ms, enough for one otherwise unqueued pair; one layer is too short. No future token's routes are known. This is a deterministic stress model of deadlines, not measured CUDA overlap or a guarantee of on-time completion under device jitter.

| 1023 steps | h=3 useful/issued | Extra MB/t | Delta ms/t | h=28 useful/issued | Extra MB/t | Delta ms/t |
|---|---:|---:|---:|---:|---:|---:|
| 64K analysis | 59/414 | 1.16 | +.146 | 11/211 | .65 | +.086 |
| 64K code | 577/2026 | 4.73 | -.009 | 88/613 | 1.72 | +.135 |
| 128K analysis | 658/3306 | 8.65 | +.997 | 68/763 | 2.27 | +.412 |

N10-C's richer h=3 predictor was 94.5% on time on a different held suite, yet overall throughput did not improve. On-time fraction is not coverage of misses. Here the 128K h=3 queue blocked 2,294 demand batches. Do not ship. Preserve N23B demand priority. Admit future work only with calibrated success probability q, slack, and positive `q*hidden_time - (1-q)*waste_cost - contention`, counting all wrong reads against the byte target. Overlap can change exposure, not the miss-ratio curve.

## What can break the traffic bound?

1. **More unique residency.** The most direct lever is more memory outside this hardware budget. Under the current cap, look for reclaimable duplicate/idle storage first. Eliminating even all ten temporary loans cannot fill a deficit of 586 pairs to the 35 MB/t oracle with capped seeds. Do not transfer a dense GiB from GPU to host and count the freed slots twice. At larger hardware budgets the 8,192-slot point is a concrete *causal* test target for this trace; the 6,149 number is not.
2. **Exact compression.** With GPU and ten landing slots raw, ideal host capacity is `1685 + floor((11776/3.1875-10)*4.25/b)` at b bits/weight. N10-D Pulsar's 4.0192 BPW gives K=5581; N04's sampled 3.82 gives K=5784 before metadata. At 128K those host-only counterfactuals give ATLAS 83.03/77.38, best-S MIN10 39.21/36.67. If disk bytes also scaled uniformly, with no alignment, escapes, metadata or decoding penalty, ATLAS would still need 78.52/69.55, best-S MIN10 37.08/32.96 and fixed-profile MIN10 39.89/35.60. These are **optimistic sizing exercises**, not working codecs. At fixed K=5369 even best-S needs <=3.54 BPW on SSD alone to reach 35; with raw disk the host needs <=3.67 BPW for K=5955. A marginal entropy estimate is not a universal joint-coding bound.
3. **Cold-only representation.** In the second half the mean number of host entries idle at least 64 layer clocks is 1733/1048/1089. Full-run H2D demand from such host entries is 48.00/49.54/42.73 MB/t. This is a measured replay age proxy, not an implemented layout. At 128K, compressing 1089 entries at 3.82 instead of 4.25 saves about 110 raw slots; decoding 42.73 MB/t at N04's 70.88 MB/s per worker would cost about 121 ms/t even across five perfectly scaling workers. N10-D's fast 28.06 GB/s GPU decoder would take about 1.52 ms/t but at 4.0192 BPW and before interference, alignment or recompression. The choice is not both ratios and both speeds at once.
4. **Lossless computational forms and finer storage.** N11 found zero aligned record matches in over seven million trials; reference-plus-XOR with full literal corrections is no saving. A basis must include exact residuals, preserve negative zero and the original accumulation order, and reconstruct bytes or pass an exact computational proof. No such cheaper form was established. N11's 86% individual squared-ReLU zeros translated to 5.11% entirely zero 32-wide groups, about 2.56% of selected pair bytes before layout costs. This is **not** the conditional fraction on SSD misses. An exact down-only omission requires knowing the up result, proving identical zero/sign and exceptional-value semantics, and gathering applicable blocks with valid addressing. At best-S fixed K, 16.6% of the whole pair or 33.3% of down bytes would have to disappear to hit 35. Even a perfect exact down-only skip cannot remove the 61.3% required at 90.47 MB/t. Measure miss-conditioned block masks and physical read amplification before building an alternate format. No new quantization or dropped experts.

The next engineering decision is whether to fund a larger unique tier or faster storage, not to retune a context threshold. Keep N25 untouched until a reduced controller is cheaper than its saved stalls on independent sessions, the hardware budget is credible and exact router, logit and device-byte validation is justified. No evidence here establishes sustained 20+ across diverse long workloads or predicts future context lengths.

## Reproduction and checks

Use the original private `~/bench/{n10b,n11,n24,n25}` archive, the N11R `fit.bin` whose SHA256 is checked by the driver, NumPy, and the existing ccache-enabled `build-nemo` for `libggml-base`. No model, CUDA or network required. Scratch paths only; no route files, fitted parameters, prompts or weights are published. Counts are per trajectory, not an estimate of population variance.

```sh
umask 077
D=$(mktemp -d)
S=scripts/nemochonk
cpu() { systemd-run --user --quiet --scope -p MemoryMax=14G env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$S" "$@"; }
for tool in n24-replay n26-atlas; do
    cpu ccache g++ -std=c++17 -O3 -Wall -Wextra -Werror -Isrc -Iggml/include "$S/$tool.cpp" -Lbuild-nemo/bin -Wl,-rpath,"$PWD/build-nemo/bin" -lggml-base -o "$D/$tool"
done
cpu "$D/n26-atlas" --self-test
for suite in archive seeds holdout shuffle delivery synthetic curves; do
    cpu python "$S/n26_atlas.py" "$D/n26-atlas" --suite "$suite" > "$D/$suite.jsonl"
done
cpu python "$S/n26_locality.py" > "$D/locality.jsonl"
```

Recompute the independent ordered reference with `n08_replay.optimal(x,5369,[])` and `optimal(x,5369,set(x))` for `x=(case.x+np.arange(28)[None,:,None]*512).ravel().tolist()` on the principal cases. `curves` changes metadata capacity only. For the two main tables group short `n24/A/*` by K and synthetic rows by axis/level, averaging equal lengths. `cuts` holds pairs of minimum K (optimal full, optimal capped), for 35, 25, 33.098 and 15.678 respectively; 14337 means no solution. `usage` is in tournament order. `delivery` returns issued, useful, blocked batches, baseline and modeled ms/t for each horizon. The `seeds` suite varies only eligibility count. `--match` filters names. Per-layer arrays follow MCT1 MoE ordinal order.

The optional N10-C checks use its existing environment and CPU only:

```sh
cpu env CUDA_VISIBLE_DEVICES='' "$HOME/Universal-UV/.venv/bin/python" - <<'PY'
import torch
from n26_atlas import Path, np, L, E, measured, profile, load_nct1_sessions
from n10c_p0_learned import fit_next_use_regressor, sim_pred_dist_cache
torch.manual_seed(26)
torch.set_num_threads(1)
root = Path.home() / 'bench'
p = root / 'n10b/data/full19.nct1'
m = fit_next_use_regressor([s for s in load_nct1_sessions(p, p.with_suffix('.manifest.json')) if s['split'] == 'train'])
order = np.argsort(-profile(root).ravel(), kind='stable')
for case in measured(root):
    if len(case.x) == 1023:
        x = (case.x + np.arange(L)[None, :, None] * E).ravel()
        req = [(order[:case.seeds][::-1], x, None, None)]
        for mode in ('bin_p', 'lrb'):
            print(case.name, mode, sim_pred_dist_cache(req, case.capacity, m, mode=mode, bonus_scale=16, half_life=32)['ssd_mb_tok'])
PY
```

Validation: checked 287 aggregate rows across the seven replay suites, including the 160 capacity points and 66 synthetic fixtures. Replacing the 128K suffix after step 127 did not change first-127 demand. The worker rejected truncated and out-of-range test inputs. All 36 legacy N24 output rows (three epoch modes, two host sizes, five cold plus warm) identical after sharing the planner. The worker self-test separates bypass and mandatory staging and checks delayed feedback on a cohort switch. An independent local dynamic program over nine always-active keys and one of four variable keys matched protected MIN in 1,000 randomized 15-step fixtures with 10-13 slots and varying initial sets. Review caught an overwritten feature snapshot; the final runs use separate pending and label-window snapshots. All suites were rerun, without retuning. The holdout was seen in this correction cycle, not a second independent validation. No measured speed, numerical parity or distribution-independent improvement is claimed for the prototype.

Quota log: startup and +15 min JSONL checks found only the stale `2026-12-26T10:11:33.370Z` record, not current quota. A separate interactive `/status` at `2026-12-27 17:12 UTC` reported 41% five-hour and 87% weekly remaining at that time.
