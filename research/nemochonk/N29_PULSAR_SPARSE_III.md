# N29 - Pulsar Sparse III: effective residency and native sparse delivery

Base: `20a2d0f3f` on Betelgeuse `main`. RTX 3060 SM86, one compute owner, 14 GiB systemd memory cap, one server slot. Existing NNS1, N27A, N24 and N25 fixtures only. Decimal MB for traffic, binary MiB for allocation. No new model or SSD sidecar.

## Decision

Keep N25 B_slow as default. `BEL_NEMO_N29=1` is an opt-in research pager. It stores more **complete** pairs with the same expert pools and preserves the N25 reduction on the short suite, but misses the 25 tok/s gate. The 128K experiment failed parity; its seed path was removed. The delivered runtime rejects layer-major prefill. There is **no validated long-context SSD win**. The gain is real but modest: +144 short and +132 populated-context host pairs, not thousands. The five-case cold result is **21.32 vs 23.13 tok/s**. No speed claim based on sparse kernel timings.

Two corrections to the premise:

- K15 already selects columns. Hardware RX for ten mapped down projections was 2.73-3.47 MB here, versus 18.62 MB for dense DMA. N28's SSD fill and raw layout conversion still require the full weights. Neither PCIe counter bytes nor weight bytes equal the explicit memcpy count.
- N28 mode 2 mostly *relocates* projections. It does not keep all GPU experts duplicated on the host as the header comment suggests, nor does it create thousands of extra complete experts. The fast up implementation in N28 is not the N25 logit reference.

## P0 - Physical inventory

Trace `src/llama-moe-cache.cpp` (bank allocation, N28 dispatch, pager borrow/restore), `src/llama-nemo-pager.h` (arena, landing, reserve, start, finish), `src/llama-nemo-n28.h` (init, adoption, demote/promote, install) and `ggml/src/ggml-cuda/n28-sparse.cuh`. These are the weight allocations and the supporting allocations that can affect residency, not estimates from hit percentages.

- One native projection = 98,304 blocks of 17 bytes = 1,671,168 B, including 98,304 E8M0 bytes. One pair = 3,342,336 B = 3.1875 MiB. Both column and raw N28 representations take exactly this space. One contiguous NNS1 record per miss, 14,336 records, 47,915,728,896 B plus the 4096-byte header. The file backs every pair and counts zero towards RAM residency.
- GPU: `5376 MiB` request. Two `g.banks` with 1,686 physical projections each (5,374.125 MiB total); 1,685 usable per bank (5,370.9375 MiB across both). The extra bank entry is outside the usable view. No CPU-share slots. Slot maps, fill maps, events, IDs, model trunk, Q8_1 scratch, CUDA graphs/context and KV are not weights available to the pager. The layer-major prefill slab and GPU seed tail borrow the banks, not additional decode capacity.
- Host: one anonymous registered arena. Mapping it creates a GPU alias, not a second allocation. Ten full landing slots = 33,423,360 B (31.875 MiB); split2 splits the read, not the slot. No double buffer, PF reserve, GPU prefetch pool or separate shadow allocation in these runs. At 12,800 MiB this leaves 4,005 native pairs + 2,293,760 B slack. At 11,776 MiB it leaves 3,684 + 1,441,792 B. Swaps exchange landing pointers, not capacity. The prefill ring/stream workspace borrows this space. BasinKV RAM (32 MiB short, 1,056 MiB at 128K), file mappings, host model pages, pinned routing/slot maps, io_uring queues, allocator and driver space are not expert caches. Scratch versions of a record during DMA are never counted.
- N25: promoted RAM entries release their source. Loans keep the complete pair in RAM and a transient complete duplicate on GPU until recycled. If `L` GPU keys also have host backing, full occupancy is `G + H - L`, not `G + H`. Empty, staging and promoted-away entries do not count. No permanent projection splits.
- N28 mode 1: same paired ownership, or bypass with both projections mapped and the source pinned for that plan. `d_tmp_col` is a **separate** 1,671,168 B allocation. The two bank-tail addresses computed at init are not a second reservation for this mode. Raw/column flags track format, not a second retained copy. Device and pinned host descriptors are 10 x 32 B each. Conversion occupies temporary VRAM, then overwrites the raw down slot. Multi-token work needs restoration.
- N28 mode 2: two **inside-bank** projections reserved for `d_tmp_raw` and `d_tmp_col`, leaving 3,368. `G_DN` is a subset of `G_UP`. Adoption skips GPU duplicates and spills displaced down halves. Promotion moves ownership, and demotion of an up with a GPU down first relocates the down. Eviction releases both RAM halves of a fully host-resident key. The old pager directory after adoption is not another cache. Host `h_ptr` subdivides the 4,005 pairs into 8,010 physical halves. One-time adoption spill, conversion staging, and copies in flight are not enduring duplicates. Same descriptor allocation as mode 1.
- N28 CPU metadata: 20,480-key tier/format, slot, sequence, hit/generation and mode-1 hit arrays (31 bytes/key of array payload), physical GPU/host key and host-kind vectors, free lists, adoption bitmap and GPU snapshot, mode-1 format vectors in manager and pager, 10 host pins, plus ordinary LRU, directory, reuse and scheduler state. No retained weight payload here. GPU per-CTA shared storage, registers, Q8_1 and output tensors are transient, not expert slots. The standalone N28 benchmarks are separate processes, not additive server allocations.

Full-pool upper bounds at 12,800 MiB. Columns headed split count only matched opposite halves of the **same** key. There are no unmatched halves in this ideal inventory. Actual directories can be less full; N28 did not log exact time-series occupancy.

| Mode | GPU full | GPU up only | Host full | Host down only | Complete cross-tier | Unique upper bound |
|---|---:|---:|---:|---:|---:|---:|
| N25 / N28 mode 1 | 1685 | 0 | 4005 | 0 | 0 | 5690 minus loans |
| N28 mode 2 ff=0 | 0 | 3368 | 2321 | 3368 | 3368 | 5689 |
| ff=.25 | 421 | 2526 | 2742 | 2526 | 2526 | 5689 |
| ff=.50 | 842 | 1684 | 3163 | 1684 | 1684 | 5689 |
| ff=.60 | 1010 | 1348 | 3331 | 1348 | 1348 | 5689 |
| ff=.75 | 1263 | 842 | 3584 | 842 | 842 | 5689 |
| N29 | 1685 minus P | P with partial down | 4149 | 0 | 0 | 5834 minus L |

For mode 2 let `D = min(1683, floor(1684 * ff))`, `S = 3368 - 2D`. Then `D + S + (2H - S)/2 = 1684 + H`, including only complete pairs. At 11,776 MiB this is 5,368 vs N25's 5,369. N29 `P` is the number of current mapped loans without full GPU down weights; `L >= P` includes native SSD loans too. `P` incomplete GPU entries add **zero** complete pairs. `G - P + H - (L - P) = G + H - L`. Protection of backing slots is necessary for correctness. On any miss without a complete backing the server still reads the native pair.

## P1-P3 - Implemented path

`ggml/include/ggml-cuda-n29.h`, `ggml/src/ggml-cuda/n29.cuh` and `src/llama-nemo-n29.h` define one reversible host representation. No changes to NNS1, GGUF, router, Q8_1 quantizer, expert math or sampling.

1. Up: store all 1,572,864 code bytes, one minimum exponent byte and two 24-bit delta planes per row of 24 blocks. Maximum within-row span across this bank was 3. Size 1,601,536 B. Down: transpose all nibbles into 4,096 columns of 384 B. Each block column has 24 groups of 32 rows. Store 3,072 minima plus 49,152 bytes of four-bit differences. Maximum group span was 12. Size 1,625,088 B. The differences are exact integers, not requantisation. Range violations trap instead of clipping; this is a model-specific opt-in path, not a general MXFP4 compressor. Run the full roundtrip before using a different file.
2. Total 3,226,624 B/pair, saving 115,712 B. At fixed arena sizes: 4,149 (+144, 1,086,464 B slack) and 3,816 (+132, 1,810,432 B slack). The GPU still uses native slots. Additional CUDA scratch is one packed pair (3,226,624 B; the rejected seed prototype also used one raw scratch pair), plus 1,685 device pointers (13,480 B). The final host descriptor table is 8 B per host slot (33,192 or 30,528 B pinned), plus CPU backing indices, pin flags and pending SSD loan metadata. No full extra cache, mask readback or GPU-weight sidecar.
3. Reuse N25 planning. A promotion frees the host slot after scheduling a full unpack. On a borrowed host hit, DMA only packed up, keep host backing pinned against eviction, and bind a down pointer by **physical GPU slot**. This avoids returning the borrowed up to RAM. CUDA graphs read the live device table. GPU IDs and the native quantized input select columns directly; no explicit compacted CPU list, activation round trip or host barrier. Each warp requests one 128-byte stripe of an active column. A shared-memory transpose flushes groups of four 17-byte blocks as adjacent words, into the existing loan slot. First prototype with strided byte stores took 1,282 us/ten; grouped stores took 163 us on the code mask.
4. Every exponent is restored. Only code fields multiplied by an integer Q8_1 zero can be omitted in the transient compute image. Native integer products and scale operations, including zero products, remain in the canonical kernel and original reduction order. Rebuild on each loan use; do not promote a partial image or write it back. Clear descriptors on recycling, restore full down before a multi-token prompt. This is not a byte-identical **partial scratch** claim: all **stored** codes and scales are preserved. A fused K15 consumer would avoid the scratch write but is not substituted for the native MMVQ reduction. Dense GPU hits and ordinary promotions do not pay mapped PCIe reads.
5. Use N23-B submit-first split2, 256 KiB segmented `O_DIRECT` demand scheduling and original per-transfer completion. No mode-2 monolithic wait. SSD loans get raw native GPU weights; pack a backing from VRAM after both parts arrive rather than swapping a raw landing into a short packed slot. Victims are converted on GPU before one D2H. Keep packed host weights through repeated loans. There is no extra raw host-to-device down pass for conversion, but packing promotions' victims, saving SSD loans instead of pointer exchange, full unpack and the extra mapped launch still cost time. The implementation has **not** hidden all of N28's conversion cost. The shipped option requires `BEL_NEMO_LAYER_PREFILL=0`; the normal N25 path is unchanged.

### Physical PCIe checks

`n29_delivery.cu` uses NVML `NVML_FI_DEV_PCIE_COUNT_RX_BYTES` / `TX_BYTES` (197/198), GPU perspective, unsigned wrap subtraction, 140 layers per reading after warm-up, ten resident mapped experts. Under 4 GiB per counter interval. These are link counter deltas including transaction overhead and any background traffic, **not** cudaMemcpy payload totals or a bus analyser. Fresh first 28 N27A records per file, Q8_1 nonzero masks applied to fixture experts; not the N28 averages across other mask selections. Times isolated, not complete decode. K15 includes consumption; N29 here stops after reconstruction. No live full-server PCIe byte claim.

| Path | Active per 40960 | Logical B/layer incl. scales | RX B/layer | TX B/layer | us/layer |
|---|---:|---:|---:|---:|---:|
| Native dense pinned DMA | all | 16711680 | 18621786 | 2040257 | 723.05 |
| K15 code | 5360.2 | 3041349 | 3465357 | 386171 | 153.09 |
| N29 code | 5360.2 | 2580549 | 3011614 | 456586 | 162.96 |
| K15 128K | 3796.4 | 2440869 | 2732200 | 304536 | 121.17 |
| N29 128K | 3796.4 | 1980069 | 2351986 | 383314 | 144.86 |

N29 saves 13-14% RX vs K15, not 80% **additional**. RX amplification vs logical payload is 1.17-1.19x, vs K15's 1.12-1.14x. TX rises. The physical reduction is mostly fewer scale bytes, not a newly discovered code mask. For small numbers of simultaneous loans, launch cost and limited parallelism also matter.

## P4 - Can partial storage substitute for complete pairs?

The following uses **all** valid visits in each local N27A file, per `(layer, expert)`. `w` is that key's previous visits, not adjacent tokens. Form the union of nonzero native Q8_1 columns in those visits, then test the next actual visit. No future columns are used. All scales are retained. `missing` is the mean number of new columns; `fallback` is the fraction requiring any other backing. Counts for large `w` condition on increasingly hot keys.

| Capture | w | Eligible visits | Union % | Missing | Fallback % | Optimistic partial slots | Down-only refill MB/t |
|---|---:|---:|---:|---:|---:|---:|---:|
| code | 1 | 65563 | 16.63 | 351.7 | 100 | 9928 | 429.67 |
| code | 4 | 53865 | 35.87 | 155.7 | 100 | 8573 | 353.01 |
| code | 8 | 44104 | 47.72 | 85.5 | 100 | 7909 | 289.04 |
| code | 32 | 21305 | 70.02 | 17.7 | 99.63 | 6902 | 139.11 |
| code | 64 | 11534 | 78.37 | 7.2 | 95.56 | 6588 | 72.23 |
| reasoning | 4 | 56272 | 33.88 | 129.7 | 99.996 | 8696 | 368.77 |
| prose | 4 | 45799 | 33.04 | 148.6 | 99.998 | 8749 | 347.89 |
| structured | 4 | 52906 | 34.63 | 152.7 | 100 | 8649 | 346.72 |
| 64K | 4 | 50738 | 36.83 | 159.8 | 100 | 8034 | 332.52 |
| 64K | 64 | 4108 | 85.50 | 5.6 | 89.97 | 5983 | 24.22 |
| 128K | 1 | 63888 | 14.82 | 320.1 | 100 | 9508 | 418.70 |
| 128K | 4 | 48176 | 32.67 | 149.1 | 100 | 8277 | 315.73 |
| 128K | 8 | 35325 | 44.22 | 85.5 | 100 | 7637 | 231.51 |
| 128K | 32 | 9356 | 66.16 | 20.0 | 99.78 | 6659 | 61.18 |
| 128K | 64 | 2666 | 74.75 | 8.8 | 97.19 | 6341 | 16.98 |

Partial slots = floor of usable expert pool bytes divided by `1601536 + 52224 + 512 + 384 * mean_union_columns`. This grants perfect pooled packing of both tiers, a 512 B presence bitmap, no history, index or allocator costs. These are **not resident pairs**. The refill column charges one contiguous 1,671,168 B down read per failed eligible visit divided by all capture steps, with no charge for initial visits, warmup, evictions or missing up. It applies to this rolling policy, not an oracle lower bound. At 128K, `w=4` apparently fits 8,277 partial slots yet solves zero of 48,176 next accesses unaided. Even that subset would need 181 ms/t of serial reads at 1.742 GB/s. Keeping entire down blocks or pre-admitting more columns increases the union footprint. Keeping all omitted data in RAM enables selective PCIe, not extra combined residency. N27's 4 KiB read amplification and N28's hot-column comparison argue against an SSD gather or another duplicate GPU hot set.

For 8,192 complete pairs the usable short/long pools are 19,020,185,600 / 17,946,443,776 B, or **2.952 / 2.786 bits per weight including scales**. Even free scales leave just 6,046 / 5,705 pairs with verbatim 4-bit codes. The above partial model must stay below 42.44% / 34.11% of down columns. With actual native GPU slots and the N29 host codec, 8,192 complete pairs need another 7.08 / 8.08 GiB. N27 sampled nibble entropy of 3.882 bits is evidence against simple code compression, not a proof against every possible correlated codec. An omitted arbitrary native nibble cannot be inferred from its previous zero multipliers: two banks differing there produce the same prior zeros and can disagree on the next nonzero use. Exact delivery needs a lossless encoding or another backing. This rules out treating a current mask as free permanent storage, not all possible lossless compression.

### Matched trace replay (not live SSD measurements)

`n29_residency.py --worker` runs only N26's causal `n25` mode. Same N11R fit, B_slow, N24 prompt plans, N25 long seed counts and N26 seed proxy on both sides. Change only host capacity; no new oracle. Actual seed identities are not in MCT1. Replay does not model the additional protection of a mapped loan or conversion latency. Occupancy is the second-half mean union of GPU and host directories, not a sum including loans.

| Trace | Mean unique N25 -> packed | Pair fills N25 -> packed | MB/t N25 -> packed |
|---|---:|---:|---:|
| code | 5683.1 -> 5827.0 | 3554 -> 3450 | 23.25 -> 22.57 |
| reasoning | 5683.2 -> 5827.2 | 3420 -> 3272 | 22.37 -> 21.40 |
| prose | 5683.4 -> 5827.2 | 3752 -> 3598 | 24.54 -> 23.53 |
| structured | 5684.1 -> 5828.0 | 4291 -> 4057 | 28.07 -> 26.54 |
| transition | 5683.1 -> 5827.0 | 3379 -> 3254 | 22.10 -> 21.28 |
| 64K analysis | 5363.4 -> 5495.2 | 11796 -> 11291 | 38.54 -> 36.89 |
| 64K code | 5364.5 -> 5496.4 | 18791 -> 17497 | 61.39 -> 57.17 |
| 128K analysis | 5364.9 -> 5496.8 | 28373 -> 27011 | 92.70 -> 88.25 |

## P5 - Live results and acceptance

Full-bank device byte comparison: **14,336/14,336 pairs**, 47,915,728,896 bytes, zero differences after pack and complete unpack. Separate instrumented `code` run, 160 greedy outputs: `cmp` matched 866,181,120 bytes of per-expert up and down floats (159 decode steps x 28 x 10 x 4,864 floats), 167,772,160 bytes of logits (160 x 262,144 floats), and the entire MCT1. SHA-256 prefixes: expert bytes `691e3925e38a`, logits `d223274de4bf`, generated IDs/text `8c529bd83ee2`. Capture runs use `n29-parity.cpp` and are not speed runs. No claim of full logit capture for the entire 512/1024 suites.

Frozen five cold starts plus a warm second request, 512 outputs, 511 inter-token intervals each. Reference is archived `n25/p4/B_slow`; not simultaneous A/B, so SSD state, swap and clocks are confounders. `decode_mb` is device sector deltas between streamed outputs, not requested bytes. Pooled rate = total intervals / elapsed time. All six token/text SHA-256 digests and **every ordered route record** matched. Only `d.split` and `split_sum` in the MCT1 header differed from the archive. The two-request trace matched across 1,626,688 payload bytes. These cold results precede the final pinned pointer table, bounds guards and live occupancy instrumentation.

| Case | N25 tok/s | N29 tok/s | N29 after128 | N25 MB/t | N29 MB/t |
|---|---:|---:|---:|---:|---:|
| code | 23.35 | 21.12 | 25.31 | 23.91 | 24.35 |
| reasoning | 23.88 | 21.79 | 26.09 | 22.77 | 22.39 |
| prose | 22.69 | 21.02 | 24.42 | 25.03 | 24.31 |
| structured | 22.00 | 20.55 | 22.15 | 28.79 | 27.58 |
| transition | 23.85 | 22.18 | 25.28 | 22.42 | 22.48 |
| **cold pooled** | **23.13** | **21.32** | **24.57** | **24.58** | **24.22** |
| warm | 25.48 | 23.44 | 24.41 | 16.72 | 16.10 |

Zero-sector intervals: 29.14 ms (362) vs 30.85 ms (355). Cold elapsed: 43.23 vs 46.92 ms/t, not 40. At 1.742 GB/s the measured sector reduction buys only ~0.21 ms/t if exposed. Whole `code` server pager demand fell 28,476.70 -> 28,129.10 MB including prompt even though that run's decode sector count went up. The candidate made 25,898 mapped installs, 4,980 full host promotions, 11,715 packs including 3,182 SSD loans, and ended with four partial GPU slots. Saving the down transfer does not pay back all work on the critical path. A next experiment would need to eliminate full native staging and repeated conversion costs without changing the reduction, not just raise down kernel throughput.

A separate pinned-table and occupancy-instrumented 512-token `code` retest matched the N25 digest `f4a08242db6c` and all 806,624 route payload bytes. Result: 21.70 tok/s, 25.81 after128, 23.70 MB/t. Across 14,308 decode layer plans, including early vacancies, the live mean was **5,809.185 unique complete pairs**. Even this all-plan mean exceeds N25's full-pool ceiling of 5,690. Mean GPU-host duplicates were 4.823 keys, including 4.442 partial GPU loans. The `n29[teardown]` physical slot counts are capacities; `n29[residency]` is sampled after loan recycling, not a count of independent copies in flight.

### Rejected 128K integration

One `128k_an_1024` run, N25 P3 settings, `PF_RING=12`, direct GPU seeds and 11,776 MiB host. The experimental transition promoted native seeds first and compacted host seeds in increasing address order. Final seeds were 1,685 GPU and 2,072 host as in N25, leaving 1,744 free packed host slots. The two transitions took 948 and 933 ms vs 174 and 178 ms. Decode averaged 5,471.02 distinct pairs across 28,644 layer plans (4.65 duplicate keys, 3.64 partial slots per plan including startup). Mean across all plans is not the replay's second-half metric.

**FAIL**: initial two-token trace matched but the first single-token decode plan differed at zero-based MoE index 8; 279,276 route entries differed over the run. Generated SHA prefix `bebbdb95a6fd` vs `bc95b1109c`. The attempted 12.07 tok/s, 75.15 MB/t, 75,212.59 MB of expert reads **cannot** be compared as a win over 11.94 tok/s, 94.36 MB/t, 96,543.38 MB: these are different workloads. The archive alone cannot isolate the first corrupt value or establish whether model/build drift, prefill, seed reuse, or delivery caused divergence. Do not enable the rejected integration. The only long-traffic estimates on identical routes above are CPU replay. No further long campaign was run.

## Reproduction

Use an idle SM86 GPU and private output directories. All commands below assume the existing local fixtures, `build-nemo` with `GGML_CCACHE=ON` and all C, C++ and CUDA compiler launchers set to `ccache`. Do not distribute the captures.

```sh
umask 077
D=$HOME/bench/n29-repro
mkdir -p "$D"
run() { systemd-run --user --scope --quiet -p MemoryMax=14G "$@"; }
run cmake --build build-nemo --target llama-server -j 4
run ccache nvcc -O3 -arch=sm_86 -Iggml/include -Iggml/src/ggml-cuda scripts/nemochonk/n29_delivery.cu -l:libnvidia-ml.so.1 -o "$D/probe"
run "$D/probe" ~/bench/n10c/nemochonk_experts.nss --all
run "$D/probe" ~/bench/n10c/nemochonk_experts.nss ~/bench/n27/act/{code,128k}.n27a
run ccache g++ -std=c++17 -O3 -Isrc -Iggml/include scripts/nemochonk/n26-atlas.cpp -Lbuild-nemo/bin -Wl,-rpath,"$PWD/build-nemo/bin" -lggml-base -o "$D/atlas"
run python scripts/nemochonk/n29_residency.py
run python scripts/nemochonk/n29_residency.py --worker "$D/atlas"
flags=(--host 12800 --env REUSE_EPOCH=1 --env REUSE_SLOW_PWR=1.5 --env REUSE_SLOW_HL=128 --env LAYER_PREFILL=0)
run python scripts/nemochonk/n24_bench.py "$D/cold" "${flags[@]}" --env N29=1
run python scripts/nemochonk/n29_check.py ~/bench/n25/p4/B_slow "$D/cold" code reasoning prose structured transition warm
run ccache g++ -fPIC -shared -O2 -Iinclude -Iggml/include scripts/nemochonk/n29-parity.cpp -ldl -o "$D/par.so"
for i in 0 1; do
    run env PYTHONPATH=scripts/nemochonk LD_PRELOAD="$D/par.so" N29_EXPERTS="$D/p$i.experts" N29_LOGITS="$D/p$i.logits" python -c 'import n24_bench as b; b.GEN=160; b.main()' "$D/p$i" "${flags[@]}" --env N29=$i --cases code
done
run python scripts/nemochonk/n29_check.py --capture "$D/p0" "$D/p1" code
```
