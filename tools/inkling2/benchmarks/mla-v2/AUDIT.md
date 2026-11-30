# MLA V2 on RTX 3060

The historical 262K mixed run retrieved 5/5 at 25.6 committed tok/s. That run used the standalone engine and left neither a checkpoint nor a CUPTI trace. This audit uses bel-server for populated short-context runs. The full-depth GPU probes below use synthetic tensors and CUDA event timing. No populated 262K or 1M prefill was launched.

## External MLA implementation

Audited the local [Qwen MLA repository at 5e5ad4a](https://github.com/sootaugur/qwen-mla-vllm/tree/5e5ad4a).

| Area | What the repository runs |
| --- | --- |
| Dispatch | `qwen_mla/mla_impl.py` registers `QwenMLATritonImpl`. Its default FlashInfer decode dispatch goes through `fi_decode.py` for eligible causal single-token rows. Eligibility also checks layout, scale, alignment, workspace and graph plan. Other cases fall back to the local Triton fork. |
| FlashInfer decode | `fi_decode.py` uses FlashInfer's FA2 `BatchMLAPagedAttentionWrapper`. `fi_mla.py` overlays `kernels/qwen_mla.cuh` and `kernels/qwen_scheduler.cuh` onto version-pinned FlashInfer. The scheduler plans ragged split-KV work, stages plans into pinned host slots, and preserves CUDA Graph buffer addresses. The patched cooperative kernel uses staged `cp.async`, `ldmatrix`, FP16/BF16 Tensor Core products with FP32 accumulation, online maximum/normalizer/output triples, and LSE-weighted partial merging. It splits score work across warp groups on some shapes. |
| Triton decode | `ops/mla_decode_attention.py` is a local fork of upstream vLLM's Triton path, derived from SGLang/LightLLM. The normal path tiles query heads, shares latent reads within a tile, uses `tl.dot`, and reduces page-aligned splits with an LSE merge. The two-pass path stores FP32 scores and processes PV in output-rank slices. It is selected for rank at least 1536 on small-shared-memory devices with aligned pages, or for multi-query verification rows. The wrapper caps split scratch and can process it in rounds. |
| Cache and absorption | A page row stores the shared latent, packed partial-RoPE keys, and per-token, per-head RMS scales with optional padding. FP8 cache uses a layer scale and supports separate compact RMS formats. The query absorbs the linear key up-projection and normalization gain. The kernel still divides by each cached key/head RMS before softmax. Value up-projection runs after latent weighting. |
| Prefill | The integration delegates MHA prefill to vLLM's MLA common path and selected prefill backend. It supplies custom gathering for its wider page rows and chunks, dequantizes the affected cache slices, and reconstructs transient K/V tiles for those backends. `prefill_align.py` handles a TensorRT-LLM layout requirement. The integration bounds the chunked workspace independently of decode scratch. FlashMLA is not on the audited decode dispatch path. |

SM86 can use coalesced packed loads, aligned `cp.async`, FP16/BF16 or TF32 Tensor Cores, split-KV, and online softmax merging. It needs conversion from packed FP8 to a supported operand type. Hopper TMA, WGMMA, and Hopper-specific FlashMLA paths do not apply. Inkling keeps its FP32 absorbed logits with original-position relative bias in the score-reuse path. With centred keys, the common key-mean term shifts the sink logit when the real logits omit that mean. Value means are multiplied by the normalized non-sink probability mass. Each recurrent visit retains its own cache and sparse index.

Qwen MLA and the relevant patched FlashInfer and vLLM/Triton sources carry Apache-2.0 licenses and their upstream notices. The Betelgeuse CUDA experiments implement the design independently. No external source or runtime dependency was incorporated.

## Sparse decode

At 262,144 allocated positions, shortlist size is 65 including the first block, with up to 33 retained blocks and a 1,024-position recent window. Each timing measures one global visit after query absorption. Each stage was timed independently and totals were measured over the complete GPU graph. Coarse includes query packing, Tensor Core block-mean scoring and radix shortlisting. Rerank uses exact latent logits with absolute-position relative bias. Gather includes selected and recent attention, softmax and weighted latent accumulation. Merge includes sink normalization and output reconstruction. CUDA events do not provide register pressure, occupancy, executed Tensor Core utilization or physical memory-traffic counters.

| Rank and format | Baseline (us) | Exact-score reuse (us) | Reuse + shared rerank (us) |
| --- | ---: | ---: | ---: |
| 256 FP8 | 399 | 370 | 396 |
| 256 INT4 | 349 | 319 | 356 |
| 384 FP8 | 717 | 641 | 662 |
| 384 INT4 | 537 | 494 | 536 |
| 512 FP8 | 853 | 787 | 823 |
| 512 INT4 | 719 | 662 | 714 |

At rank 512 FP8, baseline selection was 503 us, including 219 us coarse and 262 us rerank. Gather took 319 us and merge/reconstruction 31 us. Exact-score reuse adds 0.756 MiB of FP32 score scratch reused across all ordered visits. It reduced gather to 248 us, with about 3 us more selector time. The recent window still computes its own exact scores. The grouped rerank also reused packed reads across up to three heads and avoided weighted accumulation on rejected finalists. Its selector took 543 us, including 304 us rerank, so it would add 36 us over exact-score reuse alone. Both options matched baseline outputs exactly across the six positions and six rank/format combinations in the probe. The synthetic 1M rank-512 FP8 scan-shortlist stress case measured 2,112 / 2,042 / 2,078 us for the three variants.

The archived 262K run did not record candidate IDs. The new recorder saves per-head shortlist and selected positions for up to 128 committed decode positions. The synthetic probe replays those exact lists with synthetic latent values. In the 8K bel-server trace, the 195 shortlist entries across three heads collapsed to 78–87 unique blocks on average across the six visits. The 99 final entries collapsed to 46–53. Replaying the last position at each visit reduced rerank from 172–194 us with score reuse alone to 126–151 us with shared reads. The real lists had enough overlap for grouping to help at 8K. Full-depth candidate overlap and live performance are still unmeasured.

At full shortlist size, the old-token rerank reads about 50.3 MiB of packed codes and scales per visit when counted separately for each head. One pass through the maximum selected blocks and a 1,024-token window counts another 37.9 MiB. The rank-512 coarse scan visits up to 16 MiB of summaries per head tile across two head tiles. These are logical volumes calculated from layouts and candidate budgets. GPU caches can serve some requests.

At the 250 us goal, the current coarse stage leaves only 30 us for rerank, gather and merge at rank 512. The largest attention opportunities are a smaller hierarchical index scan and a tiled exact attention path over selected candidates plus the contiguous recent window. Use a common tile schedule with per-head masks to preserve candidate sets, keep exact logits for finalists, and validate any FP16/BF16 score rounding against per-head candidate mass. Stage and merge work by KV split with FP32 maxima and normalizers. Another per-block union around scalar reduction is a poor next test given the measured results.

## Slot isolation and quality

The test uses 4,032 prompt positions, 64 emitted tokens and a budget of eight selected older blocks plus the anchor per head. The same prompt, weights, chunk size and six mixed visits were used when testing slots 23 and 47. Dense/sparse pairs restored the same checkpoint and changed only sparse decode for the test visit.

| Configuration | Retrieval |
| --- | ---: |
| Native dense | 5/5 |
| Six sparse latent, slots 23 and 47 native dense | 5/5 |
| Slot 47 rank-512 FP8 latent dense | 5/5 |
| Slot 47 rank-512 FP8 latent sparse | 5/5 |
| Slot 23 rank-512 FP8 latent dense | 0/5 |
| Slot 23 rank-512 FP8 latent sparse | 0/5 |
| Slot 23 rank-512 BF16 latent dense, same basis | 2/5 |
| Slot 23 rank-1024 BF16 latent dense | 5/5 |
| Slots 23 and 47 rank-512 FP8 latent dense | 0/5 |
| All eight rank-512 FP8 sparse | 3/5 |
| All eight rank-384 FP8 sparse | 0/5 |
| All eight rank-512 INT4 sparse | 0/5 |
| Rank-1024 BF16 slot 23 + seven rank-512 FP8, converted visits dense | 5/5 |
| Rank-1024 BF16 slot 23 + seven rank-512 FP8, all eight sparse | 5/5 |

Slot 23 fails before sparse selection is enabled on that visit. The pair isolates the dense approximation/cache path from its sparse selector. Raising only slot 23 storage from FP8 to BF16 recovered two hits. Cache precision matters and the dense rank-512 path still fails three values in BF16. The remaining loss can include projection error or interactions with the other compressed visits. Keep mixed as the full-depth quality configuration. Seven visits at mask `7f` is the strongest short-context conversion candidate. The eight-visit configuration needs a separate fix for slot 23 and fresh quality checks before long-context capture. The archived 512-token test covariance gives slot 23 V reconstruction NRMSE of 65.4% at rank 512 before quantization, versus 41.8% at slot 47. The independent-query score RMSE is 0.489 versus 0.378. Raising slot 23 alone to rank 1024 lowers those offline values to 36.9% and 0.356. The corresponding BF16 dense run recovered all five retrieval values with slot 47 still native. The all-eight heterogeneous configuration also scored 5/5 with slots 23 and 47 decoding dense and again with all eight decoding sparse from the same checkpoint. It is the short-context quality reference for full MLA. General long-document quality remains unverified. These are moment-based reconstruction errors, separate from per-token retrieval and attention-mass recall. See `runs/mla-v2/basis-audit.json`.

In a 64-step teacher-forced bel-server replay of the mixed checkpoint, exact-score reuse and shared rerank matched the baseline logits bit for bit. Mixed versus native on the same native token sequence had KL 0.123, mean logit RMSE 2.48 and 63/64 top-1 agreement.

## Prefill

The archived mixed prefill took 38.6 minutes for 262,016 prompt tokens, about 113 tok/s. The current path normalizes and centres the joint K/V block, encodes it via a batched FP32 GEMM and writes packed rows. It absorbs queries in a separate batched kernel. By default, sparse indexing only adds completed 64-position blocks, including one that spans a chunk boundary. Prefill itself stays causal dense. There is no repeat index sweep during normal prefill.

The dense path packs absorbed query groups, walks 1,024-position historical tiles for each of eight groups, unpacks each tile and runs masked Tensor Core Q*C and P*C with FP32 accumulation, materialized score/probability scratch, online carry and reconstruction. It rereads history every prompt chunk. At full 2,048-token chunks, the historical-tile schedule approaches 16,512 tile visits per query group per global layer visit at 262K. Sharing a single unpacked tile across the groups removes seven of eight tile conversions, preserves the order of each head's accumulator and reuses dead packed-query storage for output partials. The number of Q*C/P*C tiles stays quadratic. In single bel-server runs, 4K prompt time was 6.800 s baseline and 6.839 s shared, and 8K prompt time was 12.622 s baseline and 12.756 s shared. Both 8K runs retrieved 5/5. The shared-prefill output matched all 64 baseline teacher-forced decode logits bit for bit at 4K with the same 2,048-token chunk size. No prefill speedup is established. The prompt also freezes expert residency for each prefill phase and streams nonresident expert weights. Growing KV can shrink those pools, and `pf_unmap` returns mapped workspace bytes for decode. Short runs do not measure the long run's per-stage prefill share or PCIe contention.

## 262,144-position memory ledger

MiB, all eight global visits unless noted. Payload includes per-group FP16 scales for packed formats. Global decode scratch includes the relevant splits, and optional exact-score reuse adds 0.756 MiB. Listed prefill workspace is for a 2,048-position chunk. The small per-group normalization buffer stays resident after `pf_unmap` at 0.07 MiB baseline or 0.56 MiB shared. Most prefill workspace is released and reused by the expert pools. Values exclude common model, local KV, and expert state. The detailed slot-by-slot ledger with all format combinations is saved under `runs/mla-v2/ledger.json`.

| Layout | FP8/INT8 payload | INT4 payload | BF16 payload | FP32 payload | Projection | Index | Decode scratch | Prefill workspace base / shared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank 256 | 528 | 288 | 1024 | 2048 | 32.06 | 64 | 1.01 | 175.45 / 169.94 |
| Rank 384 | 792 | 432 | 1536 | 3072 | 48.06 | 96 | 1.21 | 230.95 / 222.44 |
| Rank 512 | 1056 | 576 | 2048 | 4096 | 64.06 | 128 | 1.42 | 286.45 / 274.94 |
| Mixed rank 512 FP8 with two native K8/V4 | 1608 | | | | 48.05 | 96 | 60.67 | 286.45 / 274.94 |

Each native visit holds 408 MiB, so converting slot 47 to rank-512 FP8 saves 276 MiB of payload. Seven rank-512 FP8 visits plus slot 23 at rank-1024 BF16 would hold 1,436 MiB of payload. Slot 23 would use 512 MiB by itself, which limits the residency benefit of using that configuration. Converting both would free about 563 MiB of modeled resident decode memory after basis, index and scratch. The allocator's existing `pools_fill` already takes spare VRAM above the margin. In the archived mixed run the configured 1536 NVFP4 loop-core slots left only 79 NVFP4 and 76 MXFP8 slots for the other routed experts. The 256 MB/token misses comprised 5,231 NVFP4 and 1,143 MXFP8 reads over 128 positions. Predictive reads came in addition.

A fixed-route, demand-only replay over the last 512 tokens of five archived workloads estimates 276–320 MB/token for baseline placement. With all eight rank-512 FP8 visits, the modeled spare memory adds 131 NVFP4 slots at the existing MXFP8 count, giving 195–250 MB/token. A simulated 183 NVFP4 / 91 MXFP8 outer split gives 192–245 MB/token. All-rank-384 FP8 with 221 NVFP4 / 110 MXFP8 outer slots gives 160–209 MB/token. These are routing replays with the loop core fixed and no prediction. They do not forecast live demand traffic on the retrieval prompt.

## Runtime budget and manual capture

39.06 ms/token is the historical mixed latency. The 45–50 tok/s target needs 20.0–22.2 ms/token. Holding everything else fixed, assigning the newly measured 66 us improvement to each of the six sparse visits gives about 25.9 tok/s. Replacing two isolated 1.68 ms native visits with rank-512 FP8 sparse visits and applying reuse to all eight would model approximately 27 tok/s before any expert-transfer benefit or quality loss. Using the older 9.30 ms isolated aggregate as the starting point instead gives about 28 tok/s. These are serialized sensitivity estimates. The older run has no CUPTI trace. Exact long-context exposed copy time, critical-path attribution and committed throughput still require the user's populated capture. The main recovery work is improving slot 23 under a tighter byte budget, a smaller shortlist plus tiled exact attention, and expert residency/transfer overlap.

Run from the persistent bundle when the GPU is available. The first command is the only one that prefills a 262K prompt. The second and third commands restore the same mixed state.

```sh
cd ~/fluxaeros-data/betelgeuse-v0.8-mla
scripts/server_262k.sh capture
scripts/server_262k.sh replay --cupti --sort-shortlist --reuse-logits
scripts/server_262k.sh replay --sort-shortlist --reuse-logits
python3 scripts/analyze_decode.py runs/server-262k-capture-*/decode.cupti.tsv runs/server-262k-replay-*/decode.cupti.tsv --out runs/mla-v2/decode-262k.json
```

Match the prompt, model, basis, rank, cache format, latent-visit mask and chunk size. Restore rebuilds the sparse index from the populated cache. Decode selector and exact-logit reuse can then change without prefill. Moving slot 47 or 23 to latent changes cache bytes and subsequently computed recurrent states, so those configurations require their own populated checkpoint. Keep capture and replay pool settings annotated because allocation and initial residency can affect exposed timings.

For the short checks and synthetic sweep, use separate output directories. Candidate tracing adds 18.5 MiB of VRAM, so run it separately from the throughput and CUPTI pair.

```sh
scripts/screen_mla_v2.sh runs/short-screen
scripts/check_mla_v2_kernels.sh runs/short-screen runs/short-parity
scripts/probe_mla_v2.sh runs/synthetic-sweep
scripts/probe_mla_v2.sh runs/trace-probe runs/short-parity/candidates/candidates.i32
```
