# Phase II.4B native batched verification

The figures here describe the initial implementation. The [Phase II.4B.2 rebuild](REBUILD-II4B2.md) records the current kernel dispatch, parity audits and performance.

The branch starts at `e5e3a3fc6`. The target and sidecar weights, all 48 target
layer visits, and the draft's eight-row attention block follow the
[Phase II.4A implementation and tensor ledger](../dspark-native/REPORT.md).

The GPU verifier is available through `INK2_DSPARK_VERIFY=batched` with
`bel-server --spec-type draft-dspark`. Sequential verification remains
the default. The batched measurements fell below the 60 committed tok/s
goal and the batched greedy path diverged from sequential verification on
some prompts.

## Target state and sampling

A round starts with the token already chosen by the target at position
`p`. The verifier evaluates the anchor and up to seven proposed successors
through the normal residual and attention-residual stack, splitting target
visits across the prelude, all three core passes, and the coda. Each core
pass starts from the prelude's residual state and uses the previous pass's
messages, with an independent K/V and convolution history at each visit.
The grouped-query attention reuses the one-token decode reduction, with a
causal key range and the same distance-dependent relative bias and sink
for each query row. The batch kernels use the target's original KV format,
including the decode path's rotation and dequantization.

Row `r` supplies target logits for position `p+r+1`. A proposal matching
the row's target token extends the accepted prefix. A mismatch emits the
target's correction, and the row following a fully accepted proposal block
supplies the bonus token when the request has room. The sampled correction
or bonus is carried as the next anchor. Prompts near the context limit
fall back to ordinary one-token steps as needed.

Global target K/V is written into the unused suffix of its existing
independent VMM ranges. The sliding rings retain eight extra cells, and
the convolution rings already retain 16 cells for their four taps. This
keeps the previous readable window and convolution inputs intact while
writing up to eight tentative positions. Rejection advances the logical
frontier by only the evaluated prefix and lets the next round overwrite
the rest. The expert pool is a cache of immutable weights and can retain
already fetched weights. Only committed routes update the frequency history
used for eviction. Proposal-layer draft K/V remains in scratch and only
committed target features are projected into the draft cache. One logit
row is saved for a cached session's frontier. Rollback copies zero target
or draft KV bytes.

The native GPU path uses greedy target selection. A top-two gap under 0.10
in the batched soft-capped logits triggers a one-position decode and ends
the current verification round at that position. The margin is a heuristic
for numerical sensitivity. Positive-temperature requests use the
sequential target and its original RNG and filtering, one target draw per
emitted token. Select the Phase II.4A reference for all requests with
`INK2_DSPARK_VERIFY=sequential`.

## Expert working set and oracle

The decode graph and the lazily captured verifier graph share the model and
`E.slot_of`, the allocator, the packed expert pools and the pinned
outer-expert sources. The verifier has a compact fixed-width work area and
shares only the row-wise model math with prefill. It uses one grouping
tile per exact expert ID and reads packed weights once per tile across
the assigned positions. The outer-visit planner deduplicates transfers and
holds the complete visit's active slots through both expert projections.
The resident gate/up launches overlap with the existing split fetch
stream. Dependent kernels wait on the part-A and full-transfer events.
Core visits use their permanent prefix of 1,536 expert slots. Before and
after KV growth, the GPU batch path checks that the core and each
format's visit-wide reserve fit and that every outer layer has a registered
source. The existing one-token path handles expert-pool fallback. One graph serves the
configured row count. The tail runs eagerly, and the verifier switches
to eager launches if the driver runs out of memory during graph creation.

The CPU conveyor predicts specific next-token and current-token phases from
a single causal history and a matching residency snapshot. A batched visit
groups rows that can still be rejected and advances the cache on a
different schedule. The native batched server process leaves the
conveyor disabled. Ordinary decode and the explicit sequential reference
retain their oracle path.

## Memory ledger

The target and draft K/V layouts are separate. The only new persistent
KV storage is eight rows per target sliding visit. At 40 sliding visits
and 2,112 bytes per i8r K/V pair this is 675,840 device bytes. Session
parking still uses the existing manager, which serializes the committed
global rows, the live sliding window and convolution history.
The existing draft ledger accounts for 635,859,520 device bytes of
factorized weights or 737,900,584 bytes of folded weights and constants.

| Verification allocation | Size |
| --- | --- |
| FP32 token embedding, hidden, output, prelude hidden, projected K and V, attention output and post-convolution attention, residual | Nine `rows * 2304 * 4` buffers |
| FP32 residual stacks and recurrence messages | `rows * 2304 * (8+3+4+4) * 4` bytes |
| FP32 Q, attention and feature scratch | `rows * (4*2304 + 2*1024 + 3072) * 4` bytes |
| Shared region for logits, attention projection plus relative bias, and MoE intermediates | `rows * 200058 * 4` bytes, the largest of the three uses |
| Saved logical frontier logits | 800,232 bytes |
| Split GQA values, max and denominator | `rows * 24 * max(16, ceil(context/256)) * (128+2) * 4` bytes |
| Captured target features | `rows * 18,432` bytes |
| Route IDs for committed frequency updates | `48 * rows * 8 * 4` bytes |
| Grouped dispatch, router and greedy scratch | `rows * (4*8 + 128 + 8 + 2) * 4 + (1+2*128)*4` bytes |
| Device visit counters and batch-resident marks | `48 * 4 * 8 + 128` bytes |
| Pinned embeddings and audit logit capacity | `rows * (2304+200058) * 4` bytes |
| Optional sequential audit device capture | 36,704 bytes |
| Optional audit pageable data | `rows * 200058 * 4` bytes for the transaction check and `48 * rows * 8 * 4` bytes for ordered routes, allocated in succession |
| Verifier graph headroom | 96 MiB reserved from the shared phase budget in batched mode |
| Rollback buffer, independent expert pool, extra expert pinning | 0 bytes |

The measured server used the existing 8,383 MiB pinned source arena for
the evictable outer experts. The verifier shares it with one-token decode.
The longest request mapped 71,303,168 bytes of the existing draft global
KV and kept 8,388,608 bytes of draft sliding KV.

Peak device memory is sampled through NVML and includes the resident expert
pool and CUDA overhead. Peak process RAM is Linux `VmHWM`. Resident expert
displacement is calculated from the NVFP4 and MXFP8 slot sizes
(4,478,976 and 8,211,456 bytes respectively). Host commit time includes
the decision, logical rewind and enqueue work. Rollback launches zero
kernels and transfers zero bytes. Discarded-row compute and fetch are
included in the measured verification time. The CUPTI frequency-kernel
timing is reported separately. `h2d` counts captured and eager batched visits.
`h2d_total` includes one-token retries and fallbacks.

At the 16,896 position budget, the verifier holds `803,924 +
1,959,952 * rows` device bytes and `809,448 * rows` pinned host bytes.
The steady-state workspaces measured from the allocations are listed
below. The folded tables add 102,041,064 bytes of weights and constants
before workspace or KV.

| Proposals | Verifier device bytes | Verifier pinned bytes | Factorized draft workspace bytes | Folded draft workspace bytes |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4,722,828 | 1,618,896 | 8,773,896 | 9,574,128 |
| 2 | 6,682,780 | 2,428,344 | 8,776,968 | 10,377,432 |
| 3 | 8,642,732 | 3,237,792 | 8,780,040 | 11,180,736 |
| 4 | 10,602,684 | 4,047,240 | 8,783,112 | 11,984,040 |
| 7 | 16,482,540 | 6,475,584 | 8,792,328 | 14,393,952 |

The ordinary oracle run retained 1,866 NVFP4 plus 162 MXFP8 expert slots after
the fifth short prompt. The sequential folded run used 1,771 plus 115,
and the batched folded width-seven run used 1,748 plus 101. This is
773.9 MiB displaced by the sequential sidecar and 207.9 MiB more by the
batched configuration, including the graph reserve and changes in phase
refill. At 16K the same three runs ended with 1,838+147, 1,739+97, and
1,715+84. The batched factorized width-seven run ended with 1,762+107
after the fifth short prompt and 1,727+91 at 16K. Folding displaced
106.8 and 106.1 MiB of additional slots in those paired batched runs.
Each run retained the 1,536 core slots in decode.

## Performance

All results here are from `bel-server` on the RTX 3060 at the same
16,896 capacity with five CPU workers, original model weights, and i8r
target KV. The build used CUDA 13.3.73 and driver 610.43.02. Short results
are the median of five 128-token responses using the server decode clock.
Match counts compare the complete token streams with ordinary oracle
decode. Peak memory covers all requests within each benchmark process.

| Mode | Short committed tok/s | Exact short matches | 16K tok/s | Exact 16K match | Peak VRAM / RAM (MiB) |
| --- | ---: | ---: | ---: | --- | ---: |
| Ordinary + oracle | 50.20 | 5/5 | 43.78 | reference | 11,863 / 13,481 |
| Sequential folded 7 + oracle | 39.71 | 5/5 | 35.89 | yes | 11,861 / 13,098 |
| Batched factorized 1 | 35.04 | 2/5 |  |  | 11,785 / 13,158 |
| Batched factorized 2 | 32.72 | 2/5 |  |  | 11,809 / 13,170 |
| Batched factorized 3 | 28.77 | 2/5 |  |  | 11,779 / 13,406 |
| Batched factorized 4 | 24.54 | 2/5 |  |  | 11,779 / 13,036 |
| Batched factorized 7 | 17.52 | 2/5 | 27.74 | yes | 11,777 / 12,891 |
| Batched folded 1 | 34.32 | 2/5 |  |  | 11,777 / 13,142 |
| Batched folded 2 | 33.06 | 2/5 |  |  | 11,789 / 13,075 |
| Batched folded 3 | 29.90 | 2/5 |  |  | 11,875 / 13,075 |
| Batched folded 4 | 25.64 | 2/5 |  |  | 11,777 / 13,914 |
| Batched folded 7 | 19.10 | 2/5 | 29.26 | yes | 11,779 / 13,069 |

The following counters combine the five short responses. Committed tokens
per round exclude the prompt's initial target draw and one-token tails.
Reuse is assignments divided by unique experts. Total H2D includes retries
and one-token tails.

| Mode | Draft / verify (ms/round) | Committed / round | Unique / visit | Reuse | Resident assignments | H2D (MB/token) | Host commit (us/round) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Batched factorized 1 | 5.72 / 43.26 | 1.70 | 12.51 | 1.28 | 260,989/286,464 | 202.6 | 21.1 |
| Batched factorized 2 | 8.27 / 55.05 | 2.09 | 16.11 | 1.48 | 315,179/347,136 | 235.3 | 21.2 |
| Batched factorized 3 | 10.83 / 66.23 | 2.29 | 19.19 | 1.65 | 381,556/420,480 | 270.0 | 21.6 |
| Batched factorized 4 | 13.37 / 77.90 | 2.45 | 21.99 | 1.80 | 445,227/491,520 | 304.4 | 24.4 |
| Batched factorized 7 | 21.03 / 111.22 | 2.56 | 28.68 | 2.17 | 666,015/740,736 | 429.7 | 22.3 |
| Batched folded 1 | 6.01 / 43.78 | 1.70 | 12.50 | 1.28 | 259,801/286,464 | 212.3 | 20.6 |
| Batched folded 2 | 6.35 / 56.03 | 2.09 | 16.11 | 1.48 | 313,669/347,136 | 246.1 | 21.3 |
| Batched folded 3 | 6.65 / 67.63 | 2.29 | 19.19 | 1.65 | 379,548/420,480 | 283.7 | 21.7 |
| Batched folded 4 | 7.08 / 80.22 | 2.45 | 22.00 | 1.80 | 442,941/491,520 | 319.5 | 23.2 |
| Batched folded 7 | 9.42 / 113.81 | 2.57 | 28.77 | 2.16 | 658,870/737,664 | 451.7 | 23.0 |

The checked denominator counts proposals that reached the acceptance test.
A rejection, output limit or near-tie retry can end the round before a
later proposal is checked.

| Mode | Accepted prefix histogram from 0 through N | Accepted / checked by position |
| --- | --- | --- |
| Batched factorized 1 | 109, 264 | 264/373 |
| Batched factorized 2 | 94, 77, 132 | 209/303, 132/204 |
| Batched factorized 3 | 89, 74, 47, 66 | 187/276, 113/182, 66/109 |
| Batched factorized 4 | 84, 67, 45, 24, 39 | 175/259, 108/171, 63/103, 39/62 |
| Batched factorized 7 | 83, 68, 41, 21, 13, 11, 2, 9 | 165/248, 97/160, 56/93, 35/56, 22/35, 11/22, 9/11 |
| Batched folded 1 | 109, 264 | 264/373 |
| Batched folded 2 | 94, 77, 132 | 209/303, 132/204 |
| Batched folded 3 | 89, 74, 47, 66 | 187/276, 113/182, 66/109 |
| Batched folded 4 | 84, 67, 45, 24, 39 | 175/259, 108/171, 63/103, 39/62 |
| Batched folded 7 | 83, 67, 41, 21, 13, 10, 2, 10 | 164/247, 97/160, 56/93, 35/56, 22/35, 12/22, 10/12 |

At 16K, both width-seven modes committed 4.54 tokens per round. Folded
used 10.43 ms for drafting and 144.48 ms for verification per round.
Factorized used 22.02 ms and 141.41 ms respectively. Folded transferred
367.9 MB per emitted token and factorized transferred 352.5 MB. Host
commit enqueue took 22.5 us and 22.0 us respectively. Both discarded
93 evaluated target rows. Their accepted prefix counts were
`4,5,4,1,4,1,0,9` and their accepted/checked counts by position were
`24/28,19/24,15/19,14/15,10/13,9/10,9/9`.

Ordinary decode averaged 138.0 MB transferred per emitted token across
the five short prompts and 215.7 MB at 16K, including both demand and
oracle transfers. The short median of 50.20 tok/s compares with the
Phase II.4A ledger's 50.31 tok/s archived baseline. Folded width seven
discarded 1,287 target rows, had 25 single-token near-tie retries, and
transferred 451.7 MB per emitted
short-workload token. At the measured 23 GB/s, that requires 19.6 ms of
PCIe service per token and caps throughput near 51 tok/s even with
perfect overlap.

On the width-three grouped trace, a prelude visit chose 24.27 unique
experts per round for 32 assignments, with 18.52 resident assignments and
52.85 MB fetched. The first core visit chose 18.55 experts for the same
32 assignments, all resident. The first MXFP8 visit chose 18.45 unique
experts for 32 assignments, with 21.25 resident and 61.79 MB fetched.
All 36 recurrent visits transferred zero expert bytes. Each request's
`INK2_VERIFY_VISITS` record contains totals for all 48 visits in
`unique/assignments/resident/H2D bytes` order.

## Correctness


The actual 16,384-token prompt and 512-token audit compared 696 full
vocabulary rows from 87 width-seven rounds. It found zero top-token
disagreements within the sequentially replayed rounds, an overall
soft-capped logit RMSE of 0.104713 and a largest difference of 3.927762.
The request reached the 16,896-token limit. The first round's seven
suffix perturbations preserved all retained logits bitwise, and replaying
the original inputs reproduced all eight original rows bitwise. Real
draft proposals in this audit were rejected at every position, including
seven zero-acceptance rounds. The audit emitted 43 corrections and 44 bonus
tokens after full acceptance.

The five short and three held-out audits compared 3,087 more full rows.
They found 12 top-token disagreements, an RMSE of 0.080114 and a largest
difference of 3.922769. The smallest sequential top-two gap on a
disagreeing row was 0.000429. One disagreement had a sequential gap of
0.118776. The audit records sequential gaps for comparison. The runtime
retry uses the gap in the batched logits.
All 56 short suffix perturbations kept the retained rows bit-identical,
and all eight full original blocks replayed bitwise.

| Verification row | Short rows | Short top-token disagreements | Short RMSE | 16K rows | 16K top-token disagreements | 16K RMSE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 397 | 0 | 0.009699 | 87 | 0 | 0.046722 |
| 1 | 397 | 0 | 0.034206 | 87 | 0 | 0.071632 |
| 2 | 390 | 1 | 0.045425 | 87 | 0 | 0.063852 |
| 3 | 386 | 1 | 0.067081 | 87 | 0 | 0.102860 |
| 4 | 383 | 0 | 0.082259 | 87 | 0 | 0.065291 |
| 5 | 380 | 2 | 0.111002 | 87 | 0 | 0.102813 |
| 6 | 378 | 4 | 0.111625 | 87 | 0 | 0.115773 |
| 7 | 376 | 4 | 0.112820 | 87 | 0 | 0.193674 |

Ordered router IDs matched on all 696 audited rows through visit 5.
They differed on one row at visit 6, 34 at visit 23 and 85 at visit 41.
The grouped NVFP4 kernel accumulates eight-weight words, while the
ordinary SM86 NVFP4 kernel accumulates 16-weight scale blocks with
different lane and reduction groupings. The gate-down matrix products
also group sums differently. A small change before the top-eight router
can change the selected experts, and i8r KV rounding introduces another
discrete change. The full-request greedy mismatches and increasing
per-row error warrant keeping the sequential path as the default. The
near-tie retry starts from the current committed state, including
numerical differences accumulated in earlier batched rounds.

Both cached follow-ups reused 123 of 136 prompt positions, including
95 generated tokens from the initial request. The remaining 13 tokens
were fed through the existing session continuation path. The batched
follow-up completed with the same 128 MiB pinned session allocation
used after its first request. The initial responses differed between
modes, so this checks resumption on each mode's own generated history.

At temperature 0.8 and seed 42, explicit sequential mode and the
batched server's sampling fallback emitted the same 128 tokens and
reported the same acceptance counts at all seven proposal positions.
The fallback used the sequential sampler for every target draw.

The held-out width-seven folded test matched one of three full greedy
responses. Prefix hashes locate the first difference at generated token
63 for meeting intervals and token 91 for UTF-8 parsing. The replicated
task-queue response matched all 128 tokens. Median held-out throughput was
40.32 tok/s sequential and 23.02 tok/s batched.

## CUPTI breakdown

All widths and both Markov modes used the same 96-token rate-limiter
request for CUPTI, with an oracle-enabled ordinary reference. Target
and fetch columns are per captured target round. Draft columns are per
draft block. Feature capture includes tentative rows, and projection
uses committed target positions. Host timings and timings for the five
untraced requests are in the performance table.

| Mode | Graph rounds | Target compute (ms) | Expert fetch (ms) | Exposed fetch (ms) | Draft transformer / attention / vocabulary / Markov (ms) | Capture / projection (us/token) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 95 | 18.92 | 5.28 | 0.96 |  |  |
| Factorized 1 | 54 | 33.65 | 13.65 | 6.65 | 2.93 / 0.07 / 2.53 / 0.03 | 2.26 / 81.40 |
| Factorized 2 | 44 | 41.37 | 19.44 | 10.00 | 2.93 / 0.07 / 5.07 / 0.05 | 1.94 / 69.86 |
| Factorized 3 | 40 | 49.70 | 25.81 | 13.91 | 2.94 / 0.07 / 7.59 / 0.07 | 1.85 / 63.36 |
| Factorized 4 | 37 | 57.86 | 31.58 | 17.79 | 2.94 / 0.07 / 10.12 / 0.09 | 1.74 / 60.58 |
| Factorized 7 | 36 | 76.80 | 48.18 | 34.28 | 2.93 / 0.07 / 17.72 / 0.15 | 1.77 / 59.25 |
| Folded 1 | 54 | 33.96 | 14.04 | 6.90 | 2.95 / 0.07 / 2.53 / 0.31 | 2.28 / 81.81 |
| Folded 2 | 44 | 42.11 | 20.73 | 10.70 | 2.95 / 0.07 / 2.54 / 0.62 | 1.97 / 70.02 |
| Folded 3 | 40 | 49.82 | 26.31 | 14.32 | 2.95 / 0.07 / 2.56 / 0.93 | 1.85 / 63.40 |
| Folded 4 | 37 | 59.25 | 33.59 | 19.13 | 2.93 / 0.07 / 2.69 / 1.23 | 1.74 / 60.48 |
| Folded 7 | 35 | 77.39 | 51.35 | 37.23 | 2.94 / 0.07 / 4.12 / 2.15 | 1.73 / 58.19 |

These comparisons use width three, folded Markov, and the same
96-token rate-limiter request. The expert stage uses the named kernel
family on the same batched model path. GPU intervals are averaged over
captured verifier rounds.

| Expert kernel | Committed tok/s | Graph / eager rounds | Expert compute (ms) | Compute union (ms) | Expert fetch union (ms) | Exposed fetch (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grouped packed | 31.02 | 40 / 0 | 32.02 | 49.82 | 26.31 | 14.32 |
| Packed one-token GEMV per row | 27.57 | 40 / 1 | 22.21 | 39.76 | 26.35 | 26.35 |
| Prefill FP32 tiled GEMM | 11.67 | 39 / 0 | 152.08 | 169.86 | 26.64 | 26.64 |

The grouped path covered 11.98 ms of expert fetch with compute per round.
The per-row GEMV used less device compute, and the grouped path finished
the request faster. The grouped and prefill variants emitted the same
96 tokens. The per-row GEMV reproduced the sequential verifier's complete
96-token stream for the same prompt. These end-to-end comparisons permit
each kernel variant's actual routes and acceptance.

On the 96-token rate-limiter response, the grouped width-three verifier
ran 40 captured rounds. It spent 49.82 ms per round on the union of
compute intervals, including 32.02 ms in expert kernels, 11.04 ms in
dense projections, 2.68 ms in vocabulary projection, 1.11 ms in
routing and cache planning, 0.58 ms in split attention, and 2.45 ms in
other kernels. GPU expert fetches occupied 26.31 ms per round, with
14.32 ms exposed outside compute. The committed-route update took
1.78 us per round on the GPU and host commit enqueue took 42.6 us.
The measured compute alone is 20.98 ms per committed token in that
trace, even with all expert transfers hidden.
The compiled four-rows-per-warp grouped expert kernels use 128 registers
per thread for NVFP4 and 121 for MXFP8. At 256 threads per block those
register counts limit residency to two blocks per SM.

The same trace spent 2.95 ms per draft block in the draft transformer
outside attention, 0.074 ms in draft KV attention, 2.56 ms on its
vocabulary projection, and 0.93 ms on its Markov head. Decode capture
and committed-feature projection took 1.85 and 63.40 us per target
position, respectively. Capture includes tentative batch rows.

For the 256-token folded width-seven trace at 16K, 47 rounds ran under
the graph and one ran eagerly. The run reached 34.09 committed tok/s and
5.31 committed tokens per round. The graph averaged 85.59 ms of compute,
72.00 ms of expert transfer, and 59.90 ms of exposed transfer. Its compute
breakdown was 49.46 ms for the experts, 17.22 ms for dense projections,
9.46 ms for attention, 4.84 ms for the vocabulary projection, 1.85 ms
for routing and planning, and 2.82 ms for the remaining kernels. The
committed-route update took 2.41 us per round. Draft GPU times were
2.93 ms in the transformer outside attention, 1.04 ms in draft attention,
4.11 ms for the vocabulary, and 2.15 ms in the Markov head. Decode capture
and committed-feature projection took 0.76 and 36.92 us per target
position, respectively.

## Reproduce

Build for SM86 and set the variables to local checkpoint and oracle files.
The source-review fixture uses exactly 16,384 tokenizer IDs assembled from
the repository's Jinja implementation and a code review question. The
short and held-out tasks are coherent programming and systems questions.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_BUILD_INKLING2_ENGINE=ON
cmake --build build --target llama-server -j 5

export INK2_ORACLE=1 INK2_ORACLE_TAU=0.22
export INK2_ORACLE_CODA="$ORACLE_DIR/best_coda_tap01_i8.bin"
export INK2_ORACLE_PRE="$ORACLE_DIR/best_pre_tap6_i8.bin"
B=tools/inkling2/benchmarks/dspark-native
P=tools/inkling2/benchmarks/dspark-batched-verification
OUT=build/dspark-verification-results
mkdir -p "$OUT"

run() {
  name=$1
  shift
  python3 "$B/bench.py" --model "$MODEL" --draft "$DRAFT" --out "$OUT/$name" "$@"
}

run ordinary --workload all --tokens 128
INK2_DSPARK_VERIFY=sequential run sequential7 --width 7 --markov folded --workload all --tokens 128
export INK2_DSPARK_VERIFY=batched
for markov in folded factorized; do
  for width in 1 2 3 4 7; do
    workload=short
    if [ "$width" = 7 ]; then workload=all; fi
    run "$markov-$width" --width "$width" --markov "$markov" --workload "$workload" --tokens 128
  done
done

INK2_DSPARK_VERIFY=sequential run fresh-seq --width 7 --markov folded \
  --workload fresh --tokens 128 --prefix-hashes
run fresh-batch --width 7 --markov folded --workload fresh --tokens 128 --prefix-hashes
INK2_VERIFY_AUDIT=1 INK2_VERIFY_CHECK_TRANSACTION=1 run audit-short --width 7 --markov folded --workload audit --tokens 128
INK2_VERIFY_AUDIT=1 INK2_VERIFY_CHECK_TRANSACTION=1 run audit-16k --width 7 --markov folded --workload long --tokens 512

for mode in sequential batched; do
  INK2_DSPARK_VERIFY="$mode" run "session-$mode" --width 7 --markov folded \
    --workload one --tokens 96 --cache --cache-ram 1024 --repeat 2 --follow-up
  INK2_DSPARK_VERIFY="$mode" run "sampled-$mode" --width 7 --markov folded \
    --workload one --tokens 128 --temperature 0.8
done
```

Audit replays the same anchor and proposed inputs through the sequential
kernels under the same request and committed prefix. It compares all
200,058 logits at each evaluated position, records RMSE, maximum error,
greedy disagreements and per-visit differences in ordered router IDs, and
uses the replayed features for that diagnostic run. The transaction
check changes the suffix after each possible retained-prefix length,
compares the retained rows bitwise, and reruns the original inputs.
Both diagnostics change timing and residency. Performance measurements
use runs with the audit disabled.

```sh
CUDA=/opt/cuda
c++ -std=c++17 -O2 -fPIC -shared -I"$CUDA/include" "$B/cupti.cpp" \
  -L"$CUDA/lib64" -Wl,-rpath,"$CUDA/lib64" -lcupti -o "$OUT/libtrace.so"

for kernel in grouped gemv prefill; do
  INK2_VERIFY_EXPERT_KERNEL="$kernel" run "trace-$kernel" --width 3 --markov folded \
    --workload one --tokens 96 --trace "$OUT/libtrace.so"
  python3 "$P/profile.py" "$OUT/trace-$kernel"
done
run trace-16k --width 7 --markov folded --workload long --tokens 256 --trace "$OUT/libtrace.so"
python3 "$P/profile.py" "$OUT/trace-16k"
python3 "$B/profile.py" "$OUT/trace-grouped/cupti.tsv" "$OUT/trace-grouped/summary.json"
python3 "$B/profile.py" "$OUT/trace-16k/cupti.tsv" "$OUT/trace-16k/summary.json"

for markov in folded factorized; do
  for width in 1 2 3 4 7; do
    name="trace-$markov-$width"
    if [ "$markov-$width" = folded-3 ]; then name=trace-grouped
    else
      run "$name" --width "$width" --markov "$markov" \
        --workload one --tokens 96 --trace "$OUT/libtrace.so"
    fi
    python3 "$P/profile.py" "$OUT/$name"
    python3 "$B/profile.py" "$OUT/$name/cupti.tsv" "$OUT/$name/summary.json"
  done
done
run trace-ordinary --workload one --tokens 96 --trace "$OUT/libtrace.so"
python3 "$P/profile.py" "$OUT/trace-ordinary"
```

`gemv` runs the one-token packed expert projections on each row.
`prefill` runs the existing FP32 tiled expert GEMM on the same
batched inputs and decode pool. The CUPTI analyzer measures exposed transfer by
subtracting the compute-active union from the joint compute-and-transfer union.
Its per-round breakdown covers captured verifier rounds, with eager tail
rounds counted separately. The [draft profiler](../dspark-native/profile.py)
breaks down the drafting stages from the same traces.
