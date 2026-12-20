# G02-D: eight-code windows and grouped tensor-core prefill

Based on G02-C (`c3ba0288a`). The experimental single-GPU runner is still in `scripts/glimmer/g02c`. This branch does not change server defaults or the GGUF. It does not meet the requested 25-30 decode or 1500-2000 prefill rates.

## End to end

RTX 3060 SM86, one sequence, 4096 context allocation, Q4_0 KV, flash attention. The same runner and prompt as G02-C: warm up on 64 tokens and three decode calls, clear KV, time 2048 uncached tokens and then real single-token greedy `llama_decode` calls including CPU argmax and synchronization. No draft, prefix reuse or speculative path. Loading, tokenization and HTTP are outside these timings. See [e2e.txt](e2e.txt).

| Mode | Physical batch | Decode steps | Prefill tok/s | Decode tok/s | Free MiB after run |
|---|---:|---:|---:|---:|---:|
| [G02-C](../g02c/e2e.txt) | 512 | 32 | 487.011 | 13.093 | 32.94 |
| G02-D | 512 | 32 | 794.099 | 15.813 | 32.94 |
| G02-D repeat | 512 | 128 | 792.813 | 15.820 | 32.94 |
| G02-D reserved 128 MiB | 128 | 32 | 487.517 | 15.814 | 44.94 |
| G02-D with G02-C activation arithmetic | 512 | 32 | 491.710 | 15.720 | 32.94 |

The 32-step matched comparison improves ordinary decode 20.8% and prefill 63.1%. These are individual observations. The prefill gain depends on changing the grouping of the eight-bit activations, not the checkpoint weights. Use `G02D_G32=1` to preserve the old activation path.

## Decode

Keep the G02-C byte representation, four independent streams, one warp per 32-row tile and the original FP32 reduction order. Move both decoded bytes into the top half of the lookup entry. The low 16 bits can hold a bit position for the whole tile (maximum 45056 bits). Accumulate entries without extracting the length after every pair. Funnel shifts read only five count bits. Three input words form a window over four adjacent pairs (at most 44 bits); reverse the assembled windows rather than each input word. Use 16-byte `cp.async` transfers aligned down into the same tile header, zero-fill the final transaction, and load the lookup table before waiting for the payload. Oversize tiles bypass the shared staging area. This keeps the payload, table and decoded values in the same CTA. Splitting a group between two warps required a second synchronization and changed the reduction order; the early two-warp trial measured 14.225 decode tok/s and was rejected.

[Kernel results](kernels.txt) use actual GGUF slices, median CUDA events and deterministic activations. Gate GEMV including group reduction took 289.18 us: 205.73 GB/s stored bytes, 236.98 GB/s equivalent original FQ4 bytes, versus 194.37 equivalent in G02-C. Down reached 237.32 equivalent, output 243.74. These are payload/time rates, not profiler DRAM counters. The whole 15.813 tok/s loop reads the equivalent of 189.48 GB/s stored or 216.14 GB/s native. Even 25 tok/s requires 299.57 GB/s stored and 341.71 GB/s native equivalent before non-weight costs. The dependent lookups still prevent this. A next experiment should remove lookups per symbol, not add another global reconstruction pass.

## Prefill and controls

One warp packs each 256-element activation group into signed bytes with an FP32 scale and an exact integer sum stored in FP32. The data is transposed by group, 64-value sub-block, token and lane. For each group, accumulate the full integer dot and apply `weight_scale * activation_scale * (dot + fractional_offset * sum_q)` once, retaining both original FP16 fields. This removes seven of eight per-32-value corrections and conversions. Decode still uses the G02-C Q8_1 path.

The alternate SM86 native INT4 kernel decomposes every signed activation byte as unsigned low nibble plus 16 times signed high nibble. It performs two m16n8k64 MMAs and recombines integer results without dropping activation bits. The normal kernel expands W4 lanes in registers and uses m16n8k32 INT8. On the gate shape:

- Native U4/S4 register-only issue control: 230.00 TOPS. Dense constant-input INT8 cuBLAS control: 100.99 TOPS. Neither includes FQ4 semantics or conversion.
- At B512, G02-C grouped arithmetic 32.97 TOPS, new INT8 58.63 TOPS, dual-plane INT4 51.96 useful TOPS. These exclude panel preparation and activation packing. Both exact integer paths produced identical outputs for the benchmark inputs. The INT4 issue rate does not remove the cost of two products, separate accumulators and corrections. At B16 INT4 won on gate (243.71 vs 285.70 us); the runner uses INT8 for prompt throughput.
- The non-head projections alone require about 75.5/100.7 TOPS at 1500/2000 tok/s. The measurements rule out those rates for this execution path, not all possible designs. The best remaining prefill opportunity is greater panel reuse across warps and fewer activation and accumulator loads.

### Is decoupling faster?

The benchmark compares two bounded 2048-row buffers with CUDA readiness and reuse events. Gate decode was 667.23 us staged serially and 642.94 us overlapped, versus 289.18 us fused. Writing and rereading a 68.53 MB panel adds 137.06 MB per projection before cache effects. At B512, resident compressed reconstruction and GEMM took 2819.97 us serially versus 3106.46 us overlapped. Pinned, already reordered native FQ4 panels streamed at B512 took 3179.30 us including GEMM, even excluding offline packing. Raw H2D alone measured 23.43 GB/s. Two staging panels cost 13.41 MiB on gate or 40.22 MiB on down; the benchmark also holds the entire pinned test matrix. These are isolated pipeline experiments, not full-model runs. The inference path uses one bounded panel and no per-token matrix transfers.

## Correctness and memory

- [Full audit](audit.txt): GPU encode, unpack and byte comparison passed for 14,361,904,128 bytes, including embedding, scales and offsets. The 418 per-tensor records matched [G02-C](../g02c/audit.txt) exactly. The original G01 GGUF is the byte reference.
- B19 includes a zero column, distinct activations and non-tile-aligned tails; sampled CPU double reference NMSE was at most 2.59e-14 across the four non-head test shapes. The benchmark checks every INT4 result against INT8 at B16/128/512 and verifies serial/overlapped panels.
- [Forced logits](teacher.txt): after a 17-token prefix, compare all 202048 logits at each of eight identical forced continuations with G02-C. Serial logits were identical. Fast batched prefill matched 7/8 top tokens with mean KL 0.02162 and max absolute delta 2.808486. This is an activation arithmetic change, not evidence of equivalent model quality. The G32 control matched both complete teacher files byte for byte.
- The [G02-C memory ledger](../g02c/REPORT.md) still applies. Matrices use 11982802688 bytes including indexes, metadata and padding (3.616282 BPW); with non-FQ4 tensors and tables, 11433.057 MiB. Fixed 11432 MiB matrix arena including slack. Single 20.11 MiB scratch and 10.97 MiB activation allocation at 512; the new layout uses 264 of the previous 288 bytes per group. The independent staging buffers are benchmark-only. The fixed-reserve run leaves 172.94 MiB including its dummy allocation. Replacing current KV with the projected SWA, hot slab and GPU index still leaves a roughly 60 MiB deficit before draft weights or other workspaces. No 1M or 512K populated-context result is implied. Host placement of the index or more weight savings and a separate draft placement strategy remain necessary.

## Reproduce

Use the existing G01 SM86 ccache build. From the repository root:

```bash
export OUT=/tmp/g02d
bash scripts/glimmer/g02c/build.sh bench run
m=~/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf
$OUT/run "$m" audit
$OUT/run "$m" packed 512 2048 32 "$OUT/full.bin"
$OUT/run "$m" packed 512 2048 128
G02_RESERVE_128=1 $OUT/run "$m" packed 128 2048 32
G02D_G32=1 $OUT/run "$m" packed 512 2048 32 "$OUT/g32.bin"
python scripts/glimmer/g02c/compare.py "$OUT/g32.bin" "$OUT/full.bin"
$OUT/bench "$m" 1474937024 6656 19968
```

The comparison script's historical `G01` label denotes the first file, here the G02-C-compatible G32 run. For a direct checkpoint comparison, generate the first file with `packed 512 2048 32` on `c3ba0288a`. GGUF offsets are conversion-specific. No test requires a remote model or service.
