# Astra G03: compressed Muse Glimmer research runner

Base `research/glimmer-g02-e` at `1bef07eab`, clean before branching. Local `research/glimmer-g03` only. Single sequence, greedy text, SM86; not a server release. See `scripts/glimmer/g03/`. No new weight quantization. The best short-context choice tested here was GPU DFlash2 with a host-backed subset of the **target**. Do not infer general 50+ tok/s from the code case.

## Emitted results

RTX 3060, six CPU threads, shared embedding and head, 128-token synthetic prefix, 64 emitted tokens per task. Same placement and prompt for all columns, including the reference with draft weights allocated but no drafting. Warmup 64+3. [final.txt](final.txt) includes times, counts and exact-match results. Times exclude load and tokenization; decode includes logit transfer, CPU greedy selection, feature injection, rollback and the final anchor evaluation. No stochastic sampler. `da` calibrated in-process using preceding runs, not an independently trained policy.

| Task | Base tok/s | d6 | d15 | da | da commits/round | da rounds | da draft / verify ms total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Code | 6.989 | 26.018 | 55.145 | 56.294 | 16.000 | 4 | 191 / 933 |
| Math | 6.960 | 20.793 | 28.478 | 28.469 | 8.000 | 8 | 366 / 1869 |
| Factual | 6.997 | 24.653 | 32.458 | 32.659 | 9.143 | 7 | 325 / 1623 |

Each speculative column matched 192/192 reference tokens. Aggregate by total time: d15 **35.69**, da **35.92** tok/s (192 tokens / 5.345 s, 19 rounds, 173 accepted, 10.105 committed/round). Adaptive verified 247 total target rows for 192 emitted; it selected width 6 just once on QA, otherwise 15. No meaningful adaptive advantage established. The code task starts with a highly predictable Python binary search. These are small probes, not sustained serving results. GPU draft placement severely slows ordinary decode due to PCIe traffic. Original G02-E controls from [e2e.txt](../g02e/e2e.txt): MT11/256 17.186 decode, MT12/512 848.349 uncached prefill, **different configurations**, with 42.94/18.94 MiB free respectively. Not requalified under the G03 margin.

### Exploratory sweeps

Earlier serial-K implementation, width order 1/2/4/6/8/10/12/15. SoloSpec 256 pp + 24 code tokens, DFlash2 128 pp + 20 code tokens. Compare like rows only. `dN` runs N+1 draft rows; `da` drafts 15 then selects a prefix. Fixed-depth verification uses all rows even at the output limit. All sweep generations matched their local target reference. Raw measurement lines include acceptance histograms (accepted:rounds), widths, offered tokens, target rows and synchronized times. Efficiency = emitted/rows; one-pass rows include joint proposals, where zero separate draft time means fused, not free. One-pass starts with mask placeholders. Last partial round is counted as emitted, not as uncapped acceptance.

| Path | tok/s by depth | Peak GPU MiB | Min free | RSS HWM MiB |
|---|---|---:|---:|---:|
| [Solo one](sweep.txt) | 6.68 7.73 8.71 7.97 8.35 9.51 11.01 8.36 | 12001 | 287 | 13742 |
| [Solo two](sweep.txt) | 3.21 4.44 4.87 4.74 5.18 5.06 4.99 4.88 | same process | 287 | 13742 |
| [CPU](ds0.txt) | 4.90 6.98 10.16 11.58 10.08 13.21 11.97 10.49 | 11727 | 561 | 3580 |
| [Two layers GPU](ds2.txt) | see log, peak 17.71 at 10 | 12105 | 183 | 2061 |
| [GPU](ds6.txt) | 6.42 8.82 15.55 20.55 18.19 26.81 26.74 26.22 | 11925 | 363 | 4828 |

Solo adaptive chose ordinary for all 24 tokens (16.656 tok/s). Training width 12; 15 is extrapolation. DFlash2 d10 draft+injection totals for two rounds: CPU 919 ms, mixed 524 ms, GPU 107 ms. CPU avoids extra GPU placement but the original 1.75 GB file alone costs about 91 ms to stream once at 19.27 GB/s before shared head, activation, and computation costs. [domains.txt](domains.txt) has longer serial-K d10 tests; [split.txt](split.txt) is a 48-token code probe, not a separate quality benchmark.

## Populated context

One synthetic key `724913` inserted at 25% in repeated records, queried at the end. Full uncached prefill per run, logical last KV position asserted, not capacity tests. These tiny single-needle probes cannot establish recall over a distribution. The draft only injects the final 2048 target features during prefill. A first attempt exhausted the draft's layer-free base slot ledger at 2304; the fixed version explicitly evicts expired draft positions. The 39 native SWA layers now use window plus microbatch (rounded), not full context.

| Populated | Mode | pp/s | base tok/s | emitted tok/s | commits | key / target match |
|---|---|---:|---:|---:|---:|---|
| 4096 | [native Q4 + Solo o12](key4096.txt) | 823 | 15.71 | 5.03 | 1.78 | hit, 16/16 |
| 16384 | [native Q4 + Solo o12](key16384.txt) | 715 | 13.24 | 5.12 | 1.78 | hit, 16/16, only 81 MiB free: disqualified |
| 32768 | [native Q4](native32.txt) | 612 | 10.97 | - | - | hit |
| 4096 | [Basin WHT4 + d10](b4new.txt) | 754 | 6.51 | 18.73 | 8.00 | hit, 16/16 |
| 16384 | [Basin INT8 + d10](b16new.txt) | 761 | 6.52 | 13.54 | 5.33 | hit, 16/16 |
| 32768 | [Basin WHT4 + d10](b32768.txt) | 760 | - | 6.80 | 2.67 | hit, no same-cache reference |

The 32K continuation diverged from the separate native Q4 result after the key. Do not enable sparse attention by default. Basin uses FP16 hot KV rather than native rotated Q4, quantized cold storage, sparse selection and chunk-level lookahead. No claim of equivalence to dense target logits. At 16K the INT8 rate was 72% of the 4K WHT4 rate, not a controlled same-precision retention comparison. No 128K/256K/512K/1M G03 result. No 1M allocation claim.

## Implementation and peak budget

- Reused `be41e92d7` (Qwen cost EMA, switching cost, expected prefix survival, ordinary fallback), `c80871c65` (`LLAMA_PROCESS_TYPE_VERIFY`), `eaff1fe4f` (four shared-workspace graph slots), `89e898832` and `common/speculative.cpp` (injection and top-16 lattice). No borrowed Qwen latency priors. Solo uses observed prefix survival; DFlash uses top-16 conditional confidence products and measured eligible widths. Partial `llama_memory_seq_rm` and committed-only draft injection. Never accept a token without a target argmax match.
- Adapted [SoloSpec PR 35316](https://github.com/ggml-org/llama.cpp/pull/35316) by n-belokopytov, head `d5a26bea7efc78ab10322dfdfbdaf41ad223eedf`, not the server changes. Physical unique positions, logical draft positions, separate SWA/global visibility, draft-only LoRA. The local 235297504-byte GGUF has 416 F16 tensors, 208 Q/K/V/O pairs, rank 64 alpha 128, mask 201818. See [layout.txt](layout.txt).
- Target config: MuseGlimmerForConditionalGeneration, 52 text layers, width 6656, GQA 32:2 x 128. Reuses G01 FQ4 GGUF and G02-E MT12 with original codes, half scales and offsets. G02-E's prior full audit is not a new G03 audit. G01 native MMVQ and larger-batch FP16 fallback differ from G02-E G32 GEMV and G256 ZipGEMM. Using G256 for verification would change activation rounding. G03 uses G32 and natural ordered partial reduction for 2..47 rows, including split-K; larger prefill keeps ZipGEMM. This addresses a mismatch source, not proof of G01 logit parity or stochastic equivalence. See [prior forced comparisons](../g02e/teacher128.txt).
- Assistant config actually `DFlash2DraftModel`, five noncausal SWA layers, 32:8, block 16, taps 2/14/26/38/50 (layer inputs), NeoX, conv 2/16, selector 256/16. [Conversion](convert.txt) checked all packed/scale/offset bytes and BF16 values after GGUF readback. No further draft weight quantization. Standard ggml FQ4 kernels including activation packing, FP16 draft KV; not claiming exact vendor BF16 activation arithmetic. No separate draft embeddings or head. CPU mode uses mapped head and host features; GPU uses compressed head and device features.
- Budget before placement: 11909 MiB usable, reserve at least 128 MiB device and 2560 MiB available host; reject under-margin results. MT12 payload 11439.94 MiB + 5.36 norms cannot simply add 224.25 Solo or 1669.97 DFlash. Spill selected Q then O then distributed FFN down matrices, keeping them compressed and pinned. A single event-fenced DMA slot overlaps next transfer with independent GPU work. CUDA graphs disabled; cached ggml graphs share workspace. On-demand mmap and page release avoid initial MAP_POPULATE spike in later runs. Early Solo logs include that spike. Count mapped pages, pinned allocations and OS page cache as real RAM; RSS and available RAM are overlapping indicators, not additive.
- Final GPU run: 8949.8 MiB arena (8853.74 used), 2586.2 MiB pinned, 57.71 MiB DMA slot, ~20 MiB panel, 0.61 MiB metadata, 28.64 MiB split scratch, 2.74 MiB activations, 16.25 MiB taps, 45 MiB draft KV, ~60/57 MiB draft/target graph compute plus native KV and transient CUDA workspaces. Whole-device sampled peak 11935 MiB (353 free), RSS HWM 4852 MiB, min available RAM 9018 MiB. Do not add these component estimates to measured peaks. NVML sampled every 25 ms may miss transients. Each text log contains unmodified measurement lines, not verbose loader traces; full local captures remain in `/tmp/g03`.
- `~/basinkv` b57cbb9, linked locally, not vendored. 13 NoPE layers use SphereIndex INT4, B=16, 8192 hot tokens (104 MiB FP16), verify staging in the graph and 3.66 MiB deferred commit buffer. Only the accepted prefix enters the pool and query lookahead. No native global KV tensors, but native logical slot metadata remains. The 132-spill profile pins 2813 MiB and reserves 8729.8 MiB arena. [64K](b65536.txt) WHT4 d10 actually populated 65536 tokens, 758.625 pp/s, 13.121 emitted, 5.333 commits, passkey hit, no paired reference. GPU peak 12011 MiB, RSS 5371 MiB. No SoloSpec with Basin (incompatible provisional masks). Next: matched dense FP16 controls, randomized needles, boundary logits, longer runs, then scale logical metadata and cold tier. Current harness caps pp at 131072.

## Reproduction from repo root

Use existing ccache-enabled build-glimmer Release CUDA SM86, one GPU job at a time. `G03_SERIAL_K=1` selects original verifier for sweeps. Earlier runs also used full SWA allocation before the slot fix. Logs give commands after `args:` (temporary executable aliases all refer to the runner). `G03_BASIN=4` or `8` explicitly opts into experimental sparse semantics; absent means native Q4.

```bash
cmake --build build-glimmer --target llama -j6
s=scripts/glimmer/g03
bash "$s/build.sh"
ccache c++ -std=c++17 -O2 -Isrc -Iinclude -Iggml/include -Iggml/src "$s/test-layout.cpp" -o /tmp/g03/layout
/tmp/g03/layout
m=$HOME/Models/Muse-Glimmer-1.5-30B
d=/tmp/g03/draft.gguf
python3 -B "$s/convert_dflash.py" "$m-INT4" "$m-INT4-assistant" "$d"
run() { flock /tmp/g03/gpu.lock python3 "$s/measure.py" /tmp/g03/run "$m-FQ4-G256.gguf" "$@"; }
run - 2048 32 qa base 24 512
run "$m-SoloSpec-F16.gguf" 256 24 code base,o4,o12,adaptive,t4 36 256
run "$d" 128 64 code,math,qa base,d6,d15,da 128 128 6
for pair in '36 0' '104 2' '128 6'; do
    set -- $pair
    G03_SERIAL_K=1 run "$d" 128 20 code base,d1,d2,d4,d6,d8,d10,d12,d15 "$1" 128 "$2"
done
G03_BASIN=4 run "$d" 4096 32 key base,d15 132 512 6
G03_SERIAL_K=1 G03_BASIN=8 run "$d" 16384 16 key base,d10 132 512 6
G03_SERIAL_K=1 G03_BASIN=4 run "$d" 65536 16 key d10 132 512 6
```

## Final retests

- [Ordinary](ordinary.txt): 2048 uncached tokens at 830.984 tok/s and 32 decode at 15.944 tok/s with 287 MiB free.
- [Solo split-K](solofinal.txt): base 16.36, o4 13.79, o12 10.70, adaptive 15.05, t4 8.04 tok/s; all 24/24, 277 MiB free.
- [Combined split-K](combo.txt): 4096 populated, WHT4 + d15, 740.116 pp/s and 20.370 emitted tok/s vs 6.515 paired base. Correct key, 20/20 to EOT, 6.67 commits/round. Sampled GPU peak 12035 MiB, free 253 MiB, RSS HWM 2662 MiB. Do not extrapolate these results to 1M.
