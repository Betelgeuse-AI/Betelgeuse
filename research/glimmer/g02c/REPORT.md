# Glimmer G02-C: resident paired prefix codes on SM86

Local research runner, based on e537397ef. No GGUF rewrite, no server default change. This is a working single-device llama_decode experiment, not a release or a server mode. The performance and long-context objectives remain unmet.

## End-to-end measurements

RTX 3060, one sequence, ctx 4096, Q4_0 K/V, flash attention, 6 CPU threads. Each run warmed up on 64 prompt tokens and 3 decode calls, cleared KV, processed 2048 prompt tokens in one logical batch and did 32 single-token greedy iterations. Wall times include synchronization; decode includes full vocabulary readback and CPU argmax. No reused prefix, draft, speculative path, model startup, tokenizer time or HTTP. These are individual measurements, not confidence intervals. See [e2e.txt](e2e.txt).

| Mode | Physical batch | Prefill tok/s | Decode tok/s | Free MiB after decode |
|---|---:|---:|---:|---:|
| G01 native, ngl 44 | 512 | 422.727 | 7.033 | 296.94 |
| G02-C, all projections on GPU | 512 | 487.011 | 13.093 | 32.94 |
| G02-C, additional 128 MiB reserved | 128 | 324.321 | 13.164 | 44.94 |

The matched improvement is 1.86x decode, 1.15x prefill. G01's historical 7.33 and 374 were not a matched pair. The reserve trial changes both the batch and free memory. It is not a populated long-context result.

## Physical representation and execution

- Keep original GGUF weights CPU mapped, including the 661.31 MiB input embedding. Upload at most 2048 rows at a time during loading. Pack on GPU, concatenate the payloads and rebase each chunk's tile offsets into one index per matrix. The host mapping remains file-backed and reclaimable. No projection weight copies from the host per decode. The opt-in process-local dispatch in `build_lora_mm` uses the existing graph-safe CUDA custom node mechanism; ordinary tensors have no such registration. The runner owns all descriptors and scratch for one model/context and one execution stream.
- Rotate each nibble by `round_even(fp16_offset + 7.5)` modulo 16. This is a permutation, not a new zero point. Encode adjacent pairs with a fixed canonical 5-11 bit code ranked by the centered distribution. One 2048-entry decode table yields both byte lanes and a bit count. Undo the rotation before the dot. Preserve half bit patterns: a warp can store each as a 12-bit unsigned delta from 4608 and 48128 respectively only if all 32 lanes fit. Otherwise store both verbatim. No FP16 product substitutes for either field.
- A tile is 32 rows at one K group. Each lane owns 256 codes in four independent 64-code streams. Each pair of streams grows from opposite ends of a segment; no midpoint is stored. Segment lengths round up to two bits and fit a byte after subtracting 320 bits and dividing by two. A warp scan recovers starts. A 32-bit tile pointer includes the metadata format flag. Payload is word padded; matrices are 128-byte aligned. No ANS states.
- Batch one: stage the payload in shared memory (global fallback above 1024 words/warp), broadcast Q8_1 activations, unpack into registers and use DP4A. A second kernel reduces one FP32 partial per group. No decoded weight matrix. Batch >1: reconstruct a reusable, nibble-interleaved panel in GPU scratch once, then use `mma.sync.m16n8k32` with signed byte operands and FP32 scaling. The same MMQ consumes native code values, not reconstructed FP16 weights. This path uses G01 decode's Q8_1 activation arithmetic for all batches, unlike the old FP16 prefill fallback. No further weight quantization. It is not bit-identical floating-point inference. The panel path is not a fully fused compressed GEMM.
- [2606.15789](https://arxiv.org/abs/2606.15789), section V, motivates independent tiles and shared staging. Its producer/consumer overlap argument depends on batch reuse. At batch one we replaced serial rANS frequency updates and conditional refills with pair lookups. The first two-stream row-major gate kernel measured 121.24 GB/s equivalent; transposing group order measured 148.06; smaller headers and bounded shared staging reached 174.78. The compact two-stream image reached 3.586889 BPW but only 9.19 tok/s with chunk launches. Four streams plus a single matrix-wide index traded 93 MiB for higher execution throughput. These are development observations, not isolated contributions.

## Validation and ceilings

[Audit](audit.txt): all 418 FQ4 tensors, including embeddings, passed GPU unpack and CPU memcmp over 14,361,904,128 bytes including both FP16 fields. This checks the codec against G01 GGUF, not a fresh HF conversion. [Teacher test](teacher.txt): 17-token prefix serial or batched, eight identical forced continuations, 202048 logits per position. G01 vs packed top-1 agreed 8/8 in each mode; mean KL 0.04113 serial and 0.01443 batched, maximum absolute logit delta 4.253 serial. This short check cannot establish quality equivalence. Greedy continuations can diverge. [Kernels](kernels.txt) use actual GGUF slices, deterministic activations and CUDA events. GEMV includes reduction, excludes activation conversion. Its independent CPU reference uses the same Q8_1 values. MMQ checks alternating opposite-sign inputs against GEMV. A limited compute-sanitizer memcheck smoke run on the first four launches of blk.0.attn_k reported no errors.

- Gate: 352.58 us fused, 168.74 physical / 194.37 equivalent GB/s vs 52.61 equivalent G01 rANS v2 and 332.1 native G01. Down: 190.13 equivalent vs 349.27 native. Output: 204.89 equivalent. Below the 80-90% milestone. Physical rates are stored bytes/time, not DRAM counter readings. Gate reconstruction to the panel took 406.53 us vs 1516.54 us to raw row-major for verification. Pinned H2D 23.51 GB/s; moving the raw gate alone took 2915 us.
- Gate MMQ: 372.8 us at B16, 4316 us at B512, plus panel preparation. Optimizing the 32-column warp tile gave about 32 TOPS at B512; 64 columns dropped to about 18. A plain dense cuBLAS INT8 control (constant inputs, no metadata, no group scales) achieved 99.94 TOPS. The 25.164B non-head weights require about 75.5/100.7 TOPS at 1500/2000 tok/s before attention. The control is not a measured inference speed or a universal upper bound. Per-32 activation scaling, MMA accumulator conversion, panel creation and repeated panel reads remain material costs.
- At 25/30 decode tok/s this image needs 299.6/359.5 GB/s compressed, or 341.7/410.1 GB/s equivalent, just for the projections. At the measured 13.093 the whole loop delivers 156.9 GB/s compressed. Even 90% of 356 GB/s equivalent would miss 25. This rules out the target for this implementation, not all possible codecs or hardware schedules.

## Memory ledger and long-context constraints

- 417 matrices excluding embedding: 26,508,558,336 codes. 13,668,475,392 native bytes -> 11,982,802,688 bytes (11427.69 MiB, 3.616282 BPW), including all indexes, lengths, metadata and padding. One 11432 MiB arena, 4.31 MiB slack. Add 5,617,664 bytes for non-FQ4 tensors and 9216 bytes for device tables. Shared memory 24 KiB per decode CTA. No persistent decoded copy.
- Temporary load buffers: 20.11 MiB raw, 27.75 MiB worst-case pack, four-byte cursor. Audit adds a 20.11 MiB check buffer and same-size host copy instead of the arena. Inference shares 20.11 MiB for panel or partials plus 10.97 MiB Q8_1 at 512. Measured device usage 132.19 MiB before packing, 11600.19 ready, 11844.19 after context creation and 11876.19 after decode out of 11909.13 usable. This includes CUDA/library overhead, 177.02 MiB GPU graph workspace, 58.52 MiB KV, 4.07 MiB rotation and runtime growth. Host graph workspace 60.03 MiB. These are snapshots, not high-water attribution.
- The arena never shrinks. For future integration the 128-token trial leaves 172.94 MiB including the dummy reservation. Replacing 58.52 MiB of current KV with G01's projected 78 MiB SWA + 96 MiB hot slab + 117 MiB index still falls short by about 60 MiB before extra scratch. The index would need host placement or further savings. Budget host backing of 3536 MiB INT4 or 6812 MiB INT8 plus embedding, OS and draft. The approximately 1.45 GiB draft cannot co-reside; it would need a separate host-backed schedule. The hard 4096 context in this benchmark prevents growing masks or KV from evicting weights. No BasinKV integration or 512K/1M retention measurement; the complete future memory requirement is unsolved.

## Reproduce from repository root

Use the SM86 `build-glimmer` configuration from G01 REPORT.md with ccache, then:

```bash
cmake --build build-glimmer --target llama-server -j5
bash scripts/glimmer/g02c/build.sh bench run
m=~/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf
/tmp/g02c/run "$m" audit
/tmp/g02c/bench "$m" 1474937024 6656 19968
/tmp/g02c/run "$m" reference 512 2048 32 /tmp/g02c/reference.bin
/tmp/g02c/run "$m" packed 512 2048 32 /tmp/g02c/packed.bin
python scripts/glimmer/g02c/compare.py /tmp/g02c/{reference,packed}.bin
G02_RESERVE_128=1 /tmp/g02c/run "$m" packed 128 2048 32
```

The benchmark takes the GGUF byte offset, K and N for this conversion only. The runner is checkpoint-specific and requires an otherwise idle SM86 GPU. Use 128 or 256 if 512 cannot allocate. No weights, logit dumps or build products are part of this commit.
