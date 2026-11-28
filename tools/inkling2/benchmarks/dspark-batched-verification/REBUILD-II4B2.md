# Phase II.4B.2 native verification kernels

This change starts at `bae53d688`. All end-to-end runs used `bel-server` on an RTX 3060 12 GiB, with SM86, CUDA 13.3.73, driver 610.43.02, five CPU workers, i8r target KV and 16,896 positions of context capacity. The checkpoint, original routing, three recurrent passes and phase-aware expert pools follow the [original report](REPORT.md). The [Phase II.4B.1 diagnostic](DIAGNOSTIC-II4B1.md) gives the pre-rebuild traces, multiplicity distributions and TOGGLE=9 reference.

## Exact target arithmetic

The batched NVFP4 kernels use the decode `uint2` 16-column words, in-register E4M3 scales, and the same chained FP32 products and shuffle order. Up uses 16 lanes per output pair and fuses `swiglu1`. Down uses eight lanes per output group. MXFP8 uses the native decode four-column word and 32-lane reduction. Each active input has a separate accumulator. The recurrent gate-down dispatch uses the 256-thread block reduction in decode order. The target vocabulary stays in FP32 accumulation over BF16 weights and selects from soft-capped logits using the decode tie order. Widths above four target rows use two output rows per warp with the same lane accumulation and reduction. Native and repeated decode GEMV skip the heuristic near-tie retry. The previous grouped and prefill diagnostic modes retain their retry.

TOGGLE=9 compared 2,038 rows on five prompts. The server's repeated-GEMV reference reproduced bitwise parity across all eight short and held-out prompts, covering 3,027 rows of 200,058 logits and 145,296 ordered router visits. The native implementation reproduced the same audit exactly. The 512-token 16K audit matched all 696 full vocabulary rows and 33,408 visits exactly, including a run with the Tensor Core draft head forced on. There were 63 successful suffix checks across the short and 16K native requests. Audits compare every float bit as well as top token and RMSE. The transaction audit tests each possible retained prefix by perturbing its suffix and replaying the original block. The target model and sampling fallback are the same ones used by ordinary decode.

## Dispatch and memory

The expert planner forms a 64-bit assignment mask per routed expert and uses the mask population count as its multiplicity. It builds compact resident and miss job lists and records each result's index for the original top-eight weighted sum. A singleton runs the decode-form product. Two- and three-row kernels unpack each word once for their assigned rows. Larger groups split into balanced tiles with at most three rows by default. Up writes the down activations directly and down writes the grouped outputs directly. Resident up and down run before the part-A wait. Missed up requires part A and missed down waits for the complete transfer. The existing active-slot mask, pool eligibility checks and next-visit synchronization still protect resident and transferred slots. The outer cache planner also builds expert jobs, removing a separate launch per outer visit in the final implementation.

The added device storage is `48 * (5+8-4) * 8` bytes of per-visit counters, plus `2 * target_rows * 8 * 3 + 8` bytes of job descriptors and counts. At width seven this is 3,848 bytes. No weight allocations are added to the verifier. The optional draft cuBLAS path uses the existing BF16 vocabulary weights, writes to a vocabulary stride padded by six logits, and reuses draft gate/up scratch for BF16 conversion. It adds an explicit 1 MiB cuBLAS workspace, plus `24 * proposal_width` bytes for the padded output. The library can change slot counts through its own residency. At 16K in the first paired run, GEMV and cuBLAS used 1,717+83 and 1,717+82 slots, respectively. All 1,536 core experts remained resident during measured decode.

## Compiled resources

The driver occupancy API reports the maximum resident warps for the production kernels compiled for SM86. These percentages are occupancy limits from allocation, and actual active-warp percentages can be lower during graph execution. Each product kernel uses a 128-thread block and zero shared memory.

| Max rows per CTA job | NVFP4 up regs / occupancy | NVFP4 down regs / occupancy | MXFP8 up regs / occupancy | MXFP8 down regs / occupancy |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 60 / 66.7% | 61 / 66.7% | 35 / 100% | 35 / 100% |
| 2 | 71 / 58.3% | 78 / 50% | 45 / 83.3% | 40 / 100% |
| 3 | 80 / 50% | 80 / 50% | 54 / 75% | 48 / 83.3% |
| 4 | 80 / 50% | 80 / 50% | 60 / 66.7% | 56 / 75% |

Two-row variants had zero per-thread local allocation. NVFP4 three-row down used 40 local bytes per thread. The four-row NVFP4 up and down variants used 104 and 144 local bytes. The older grouped products used 121 to 128 registers and had 33% theoretical occupancy. The CUDA compiler allocates registers for the largest case in each launch, including launches that execute an individual singleton job.

## Independent ablations

Short CUPTI runs use the same 96-token rate-limiter request as the diagnostic. All entries below emitted the same tokens. Metrics are per captured target graph round, except committed tokens, draft time and logical weight reads, which include all batch rounds. Logical reads count one full packed expert payload per dispatched job, so they express reuse within the algorithm. Actual DRAM transactions can differ with caching, instruction traffic and spills. The route and visit counters are from the real request. They can be joined on visit and workload with the original [per-visit counters](REPORT.md#performance).

| Width | Variant | Committed / round | Compute union (ms) | Exposed PCIe (ms) | Expert compute (ms) | Draft (ms) | Packed reads (GB) | Committed tok/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Repeated decode GEMV reference | 1.74 | 26.13 | 13.98 | 11.14 | 6.05 | 3.679 | 36.18 |
| 1 | Native two-row jobs, overlap, separate planner | 1.74 | 29.11 | 7.06 | 14.25 | 6.03 | 2.858 | 39.72 |
| 3 | Repeated decode GEMV reference | 2.38 | 39.90 | 26.47 | 22.24 | 6.78 | 7.311 | 31.64 |
| 3 | Native three-row jobs, serial fetch | 2.38 | 33.87 | 26.55 | 16.55 | 6.73 | 4.735 | 34.67 |
| 3 | Native three-row jobs, part-A wait before hit down | 2.38 | 44.52 | 14.61 | 26.92 | 6.79 | 4.735 | 35.30 |
| 3 | Native three-row jobs, part-A wait after hit down | 2.38 | 45.14 | 14.67 | 27.56 | 6.73 | 4.735 | 34.95 |
| 3 | Native one-row jobs, overlap | 2.38 | 46.59 | 14.45 | 29.01 | 6.75 | 7.311 | 34.35 |
| 3 | Native two-row jobs, overlap | 2.38 | 44.42 | 14.27 | 26.88 | 6.75 | 5.210 | 35.54 |
| 3 | Native four-row jobs, overlap | 2.38 | 46.96 | 14.27 | 29.33 | 6.78 | 4.407 | 34.23 |
| 1 | Fused outer planner, final dispatch | 1.74 | 33.39 | 2.89 | 18.75 | 6.04 | 2.858 | 39.55 |
| 3 | Fused outer planner, final dispatch | 2.38 | 53.42 | 5.71 | 36.29 | 6.71 | 5.210 | 35.30 |

In the Phase II.4B `visits.tsv`, aggregate assignments per distinct expert were 1.280 at short width one, 1.654 at short width three, and 2.051 at 16K width seven. Exact multiplicity bins require live requests. In the rebuilt width-three trace, 57.9% of core experts and 66.9% of outer NVFP4 experts were singletons. The 16K width-seven trace counted 51.6% core singletons and 57.8% outer NVFP4 singletons, with both populations including every multiplicity up to eight. The width-seven path read 8.372 GB per round versus 14.485 GB for repeated GEMV and a 7.228 GB single-load lower bound. At width three the separate-planner two-row variant was faster than wider tiles despite issuing more weight reads. This result and the register counts favor two-row jobs at two through four target rows. Three-row jobs serve wider batches, giving more reuse on the larger tail of the measured distribution. The four-row and one-row job limits remain available for comparison.

Overlap reduced the exposed fetch intervals and made the compute intervals longer. Moving the barrier alone between the two overlapped schedules had no material gain on this short request. The final order follows decode and keeps both resident projections eligible during both transfers. A fixed smaller strided grid and the alternate two-output NVFP4 down geometry were also tested. Their width-three runs reached 34.50 and 35.03 tok/s, respectively, versus 34.95 for the matching three-row branch and standard launch. Combining them yielded 32.65. The final grid keeps one CTA per output section and job with compact hit/miss lists. CUDA Graphs retain upper-bound launch dimensions, which leaves a tail of empty CTAs. The fused outer planner cut exposed PCIe from 14.27 to 5.71 ms at width three while increasing compute time from 44.42 to 53.42 ms. Wall throughput stayed within 1%.

At 16K width seven, the 256-token comparison holds the fused planner, draft GEMV and transfer order constant. All runs committed 5.31 tokens per round.

| Maximum rows per job | Packed reads (GB/round) | Expert compute (ms) | Compute union (ms) | Exposed PCIe (ms) | Committed tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 14.485 | 53.66 | 88.53 | 51.85 | 35.28 |
| 2 | 9.698 | 49.60 | 84.46 | 52.86 | 35.99 |
| 3 | 8.372 | 49.65 | 84.46 | 52.47 | 36.08 |
| 4 | 7.790 | 57.71 | 92.54 | 47.58 | 35.32 |

Three-row tiling saved 42.2% of logical packed reads versus one-row jobs and used fewer local bytes than four-row tiling. The four-row variant reduced reads further but increased expert compute by 8.06 ms per captured round.

With all other settings held fixed, reducing fetch CTAs per expert traded overlap for less contention with the target. On the 96-token width-three request, the two-CTA run exposed more PCIe than the eight-CTA run and finished 4.4% faster.

| Fetch CTAs per expert | Compute union (ms) | Raw fetch (ms) | Exposed PCIe (ms) | Committed tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 41.09 | 26.64 | 15.13 | 36.86 |
| 4 | 50.78 | 26.36 | 5.82 | 36.67 |
| 8 | 53.42 | 27.22 | 5.71 | 35.30 |

Two CTAs raised the five-workload width-three median from 34.41 to 35.59 tok/s, while reducing the width-one median from 39.94 to 38.85 tok/s. The default uses two CTAs only for four target rows. At 16K width seven the two-CTA run reached 36.62 versus 36.31 tok/s with the narrow GEMV draft used for that comparison, but increased compute union from 84.17 to 111.75 ms. The wider verifier keeps eight CTAs by default. Ordinary decode retains its existing setting.

## Draft vocabulary

Folded Markov supplies all draft rows to one unembedding call. The BF16 cuBLAS variant uses the target matrix directly, converts only the temporary input activation to BF16, and accumulates in FP32. The vocabulary profile counts conversion plus projection kernels and separates them from the rest of draft time. Widths 4 and 7 report medians of two paired runs under the same kernel setup. Width 7 uses the 16K request. The smaller widths use the short rate-limiter request.

| Width | Vocab ms GEMV / TC | Draft ms GEMV / TC | tok/s GEMV / TC | Accepted/offered | Target hash match |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 2.53 / 2.52 | 6.03 / 6.48 | 39.72 / 39.14 | 40/54 | yes |
| 3 | 2.55 / 2.56 | 6.73 / 7.10 | 34.95 / 35.00 | 56/120 | yes |
| 4 | 2.69 / 2.57 | 7.17 / 7.45 | 31.35 / 31.59 | 58/150 | yes |
| 5 | 2.99 / 2.57 | 8.91 / 7.92 | 25.78 / 27.03 | 58/187 | yes |
| 6 | 3.56 / 2.58 | 8.63 / 8.05 | 23.56 / 24.27 | 58/224 | yes |
| 7 | 4.11 / 2.58 | 10.53 / 9.36 | 36.17 / 36.38 | 208/331 | yes |

At width one cuBLAS selects its own GEMV and adds setup and boundary overhead. GEMV also has the shorter full draft at width three. Tensor Core improves short response throughput at widths four through six. At 16K width seven, Tensor Core takes 1.53 ms less for the vocabulary, with an end-to-end change of 0.21 tok/s over the original GEMV. Narrowing the draft GEMV to two vocabulary outputs per warp ran at 4.13 ms, so the default folded draft dispatch uses GEMV at widths one through three and cuBLAS at four through seven when batched verification is enabled. The target still uses decode-compatible FP32 accumulation regardless of the draft setting. The factorized Markov path retains its sequential vocabulary projections.

## End-to-end comparison

The short tests use the same five 128-token prompts as Phase II.4B. The 16K native trace runs 256 generated tokens and the exactness test runs 512. The archived 16K throughput in the short performance table uses a 128-token response. Differences in acceptance across those output lengths change the sustained rate.

| Mode | Five-short median (tok/s) | Actual 16K (tok/s) |
| --- | ---: | ---: |
| Phase II.4B earlier grouped, folded width 1 | 34.32 | |
| Phase II.4B earlier grouped, folded width 3 | 29.90 | |
| Phase II.4B earlier grouped, folded width 7 | | 34.09 (256 tokens) |
| Rebuilt native, folded width 1 | 39.94 | |
| Rebuilt native, folded width 3 | 35.51 | |
| Rebuilt native, folded width 7 with GEMV | | 36.08 (256 tokens) |
| Rebuilt native, folded width 7 with default Tensor Core dispatch | | 36.49 (256 tokens) |
| Sequential DSpark with oracle | | 36.97 (256 tokens) |
| Ordinary decode with CPU oracle | 50.24 | 42.89 (256 tokens) |

Both rebuilt widths reproduced all five ordinary-decode token streams. Width one committed 1.71 tokens per round and fetched 203.4 MB per emitted token. Width three committed 2.33 and fetched 271.2 MB per token. The untraced short width-one and width-three server peaks were 11,873 and 11,855 MiB of VRAM, and 12,884 and 14,106 MiB of process RSS.

At 16K the final width-seven run matched the sequential token hash of the complete 256-token response. It accepted 208 proposals out of 331 offered, committing 5.31 tokens per round, and fetched 304.1 MB per emitted token. Target compute occupied 83.90 ms per captured round, of which 49.14 ms was expert compute and 4.58 ms was target vocabulary. Expert fetch occupied 71.63 ms, with 52.38 ms exposed. Draft wall time was 9.46 ms per round. The target and draft optimizations improve this workload over the earlier grouped path, while the exposed transfer and target compute still leave it behind ordinary decode.

Ordinary oracle-enabled decode remains faster than batched short decode. Sequential remains the default.
On the matched 256-token 16K response, ordinary decode averaged 20.73 ms GPU compute and 1.91 ms exposed PCIe per target step. It reproduced the same output as the rebuilt verifier. Its 128-token rerun reached 43.72 tok/s.

## Reproduce

Set `MODEL`, `DRAFT` and `ORACLE_DIR` to the target, sidecar and validated oracle directory. Run from the repository root.

```sh
cmake --build build --target llama-server -j 5
B=tools/inkling2/benchmarks/dspark-native
P=tools/inkling2/benchmarks/dspark-batched-verification
OUT=build/dspark-ii4b2-results
CUDA=/opt/cuda
mkdir -p "$OUT"
c++ -std=c++17 -O2 -fPIC -shared -I"$CUDA/include" "$B/cupti.cpp" \
  -L"$CUDA/lib64" -Wl,-rpath,"$CUDA/lib64" -lcupti -o "$OUT/libtrace.so"
export INK2_ORACLE=1 INK2_ORACLE_TAU=0.22
export INK2_ORACLE_CODA="$ORACLE_DIR/best_coda_tap01_i8.bin"
export INK2_ORACLE_PRE="$ORACLE_DIR/best_pre_tap6_i8.bin"
export INK2_DSPARK_VERIFY=batched

run() {
  name=$1
  shift
  python3 "$B/bench.py" --model "$MODEL" --draft "$DRAFT" --out "$OUT/$name" "$@"
}

run ordinary --workload all --tokens 128
run oracle-16k --workload long --tokens 256 --trace "$OUT/libtrace.so"
run exact-short --check-exact-audit --width 7 --markov folded --workload audit --tokens 128
run exact-16k --check-exact-audit --width 7 --markov folded --workload long --tokens 512
INK2_DSPARK_DRAFT_VOCAB=tensor run tensor-audit-16k --check-exact-audit \
  --width 7 --markov folded --workload long --tokens 512

for width in 1 3; do
  run "short-$width" --width "$width" --markov folded --workload short --tokens 128
  run "trace-$width" --width "$width" --markov folded --workload one --tokens 96 --trace "$OUT/libtrace.so"
done
run trace-16k --width 7 --markov folded --workload long --tokens 256 --trace "$OUT/libtrace.so"

for kernel in gemv native; do
  INK2_VERIFY_EXPERT_KERNEL="$kernel" run "$kernel" --width 3 --markov folded --workload one --tokens 96 --trace "$OUT/libtrace.so"
done
for order in serial early overlap; do
  INK2_VERIFY_TILE_ROWS=3 INK2_VERIFY_FETCH_ORDER="$order" run "$order" \
    --width 3 --markov folded --workload one --tokens 96 --trace "$OUT/libtrace.so"
done
for blocks in 2 4 8; do
  INK2_FETCH_BLOCKS="$blocks" run "fetch-$blocks" --width 3 --markov folded \
    --workload one --tokens 96 --trace "$OUT/libtrace.so"
done
for rows in 1 2 3 4; do
  INK2_VERIFY_TILE_ROWS="$rows" run "tile-$rows" --width 3 --markov folded --workload one --tokens 96 --trace "$OUT/libtrace.so"
  INK2_VERIFY_TILE_ROWS="$rows" INK2_DSPARK_DRAFT_VOCAB=gemv run "tile-$rows-16k" \
    --width 7 --markov folded --workload long --tokens 256 --trace "$OUT/libtrace.so"
done
for vocab in gemv tensor; do
  for width in 1 3 4 5 6 7; do
    workload=one
    tokens=96
    if [ "$width" = 7 ]; then workload=long; tokens=256; fi
    INK2_DSPARK_DRAFT_VOCAB="$vocab" run "vocab-$vocab-$width" --width "$width" --markov folded \
      --workload "$workload" --tokens "$tokens" --trace "$OUT/libtrace.so"
  done
done
python3 "$P/profile.py" "$OUT/trace-16k"
python3 "$B/profile.py" "$OUT/trace-16k/cupti.tsv" "$OUT/trace-16k/summary.json"
"$CUDA/bin/cuobjdump" --dump-resource-usage build/bin/libllama-server-impl.so
```
