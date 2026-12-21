# Glimmer packed server and CLI

This is an opt-in, single-slot Linux CUDA SM86 path. The original [RC1](glimmer-rc1.md) describes the old generic executor. `BEL_GLIMMER` selects the packed engine in the server context used by both products. Leaving it unset preserves the generic executor. No separate process or research binary is needed.

## Build and run

Use a clean [BasinKV](https://github.com/zellige-ai/basinkv) checkout at `b57cbb9e32d259c71356d2ab4ae47db08f2a8854`. CMake checks the three integration source hashes and builds the CUDA source directly. BasinKV is Apache-2.0; include its LICENSE with redistributed binaries (CMake installs `share/licenses/betelgeuse/LICENSE.BasinKV`). No weights are included.

```bash
cd ~/Betelgeuse
cmake -S . -B build-glimmer-rc1 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_CCACHE=ON \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DBEL_GLIMMER_BASINKV="$HOME/basinkv"
cmake --build build-glimmer-rc1 -j4 --target llama-server llama-cli
```

Keep the binaries with their build-tree libraries. Both use `libllama-server-impl.so`, `libllama-common.so.1`, `libmtmd.so.1`, `libllama.so.1`, `libggml{,-base,-cpu,-cuda}.so.1`. The CLI also needs `libllama-cli-impl.so`. The test machine uses the NVIDIA driver, CUDA 13 runtime, cuBLAS and cuBLASLt, OpenSSL 3, liburing, OpenMP and system compression and C/C++ libraries. Use `ldd` on each executable to check the local paths.

Bash setup and alternatives (one process at a time):

```bash
B="$HOME/Betelgeuse/build-glimmer-rc1/bin"
M="$HOME/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf"
D="$HOME/.cache/glimmer-g05"
S="$HOME/Models/Muse-Glimmer-1.5-30B-SoloSpec-F16.gguf"
serve() { "$B/bel-server" -m "$M" -c "$1" --parallel 1 --host 127.0.0.1 --port 18080 -a Muse-Glimmer-1.5-30B --temp 0; }

# Short, DFlash-2 only. 128-token prefill batches, native Q4_0 KV.
BEL_GLIMMER=da2 BEL_GLIMMER_DRAFT="$D/43224.gguf" serve 4096
# Balanced, INT8 BasinKV and 512-token prefill batches.
BEL_GLIMMER=da2 BEL_GLIMMER_DRAFT="$D/mix.gguf" serve 262144
# Full, INT8 BasinKV and 256-token prefill batches. Includes 8192 positions beyond 1M.
BEL_GLIMMER=da2 BEL_GLIMMER_DRAFT="$D/43224.gguf" serve 1056768
# Alternate controller and WHT4 cold tier.
BEL_GLIMMER=da BEL_GLIMMER_DRAFT="$D/mix.gguf" BEL_GLIMMER_BASIN=4 serve 131072
# SoloSpec only, one-pass depth four, short context only.
BEL_GLIMMER=solo BEL_GLIMMER_SOLO="$S" serve 4096
# No speculation or draft allocation.
BEL_GLIMMER=base serve 4096
# CLI, after stopping the server.
BEL_GLIMMER=da2 BEL_GLIMMER_DRAFT="$D/43224.gguf" "$B/bel-cli" -m "$M" -c 4096 --temp 0 --single-turn --simple-io -n 32 -p 'Implement binary search in Python.'
```

The server binds loopback without authentication. Use `http://127.0.0.1:18080/v1`, model `Muse-Glimmer-1.5-30B`. Give reasoning sufficient output budget; `reasoning_effort: low` shortens simple answers.

```bash
curl -sS http://127.0.0.1:18080/health
curl -sS http://127.0.0.1:18080/v1/models
curl -sS -N http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Muse-Glimmer-1.5-30B","messages":[{"role":"user","content":"Say hello in one short sentence."}],"reasoning_effort":"low","temperature":0,"max_tokens":384,"stream":true}'
python3 scripts/glimmer/validate_server.py --tokens 64
# On a long-context server only:
python3 scripts/glimmer/validate_server.py --long --tokens 128
```

## Execution and limits

- The target is the validated 14,381,453,504-byte FQ4_G256 GGUF. The original token embedding remains mapped. The same MT12 codec used in G06 losslessly packs the other 417 projections. No target requantization. The [G05 audit](../research/glimmer/g05/REPORT.md) checked the weight bytes, not bitwise equivalence of floating-point execution.
- Use the specified mixed-precision drafts, not the original FQ4 assistant. The engine refuses other file sizes and FQ4 draft projections to avoid the large cuBLAS dequantization allocation. Do not also pass generic speculative flags. The profile owns layer placement, KV formats, batches and graph workspace. Use trusted local weights and leave research environment overrides unset.
- DMA4 and BasinKV use the existing non-capturable custom-op dispatch markers. There is no process-wide CUDA graph disable. Grouped prefill, compressed GEMV and ZipVerify reuse the G02E-G06 kernel headers. `da2` selects 7 or 15 proposals via cumulative confidence; `da` measures verification costs. Each accepted token must match the target sampler. Failed suffixes are removed from target KV before committed rows update BasinKV and the assistant.
- One active sequence. Requests beyond capacity are rejected or capped to remaining space, not shifted. Cancellation is polled between prefill chunks and verification rounds. A single in-memory prompt checkpoint can be restored for matching or extending prompts; unrelated prefixes reset all tiers. Exact repeats needing a fresh host sample are recomputed. This is not a general multi-prefix or disk KV cache.
- Native KV through 4096 positions. Above 4096, 13 global layers use async BasinKV (INT8 by default, WHT4 with `BEL_GLIMMER_BASIN=4`). SoloSpec uses provisional noncausal rows and cannot use this tier. Budget checks are conservative startup checks, not an OOM recovery system. No multimodal, embeddings, arbitrary LoRA, logprobs, user grammars or JSON schema mode. Tool-call grammar uses the common target sampler.

## Local HTTP measurements, 2026-12-21

RTX 3060 SM86, i5-12400, 16 GiB. Single local runs, not a distribution. `/completion` with G06 synthetic tokenized prompts, greedy, one warmup, 128 uncached input tokens per task. The API reports `(predicted_n - 1) / predicted_seconds`. Emitted rates below count all generated tokens as G06 does. Aggregates divide summed counts by summed times. These are not chat-agent rates.

| Mode | Code API tok/s | Three-domain API tok/s | Three-domain emitted tok/s | Commit/round | Proposal ms/round | Verify ms/round | Peak RSS / NVML used MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary, 64 | 16.55 | 16.53 | 16.79 | 1.00 | 0 | 59.55 | 1125 / 11629 |
| DFlash da2, 64 | 134.66 | 106.28 | 107.96 | 9.60 | 10.52 | 77.34 | 3286 / 11745 |
| DFlash da2, 128 | 139.46 | 118.19 | 119.12 | 10.67 | 10.58 | 77.94 | 3286 / 11745 |
| SoloSpec, 64 | 33.77 | 37.01 | 37.60 | 3.20 | fused | 83.70 | 1156 / 11409 |
| Switching trial, 64 | 118.53 | 58.99 | 59.93 | 5.82 | 5.47 | 88.98 | 3678 / 11559 |
| Combined trial, 64 | 117.18 | 83.07 | 84.39 | 8.73 | 10.79 | 89.62 | 3680 / 11559 |

- The 128-output DFlash requests took 1.135, 1.453 and 1.311 seconds end to end for code/math/QA, or 98.49 emitted tok/s including prompt processing and HTTP. Free-form prose at the same length measured 23.99 API tok/s. Round timings exclude draft feature injection from proposal and include target sampling on GPU in verification. SoloSpec proposal work is inside verification. The combined and switching trials used the 43224 draft plus the F16 adapter with 156 spills, 9625 MiB arena and host selection. When DFlash chose its short width, both trials used four verification candidates and nine additional mask rows (14 rows including the anchor). Switching reused the SoloSpec proposal for up to two rounds. Combined replaced the first low-confidence disagreement and suffix using the previous joint output, then verified the single resulting prefix. Seven replacements on prose, none on the three short structured tasks. Neither trial beat DFlash alone, so neither is shipped.
- At 32,768 populated tokens, 262144 capacity with `mix` reached 900.71 pp/s, retrieved 724913 and repeated the answer with all 32768 prompt tokens cached. Full capacity with `43224` reached 757.31 pp/s on a fresh 32768-token coding request, 149.05 API decode tok/s (64 tokens, 16 commits/round) and 152.83 on repeat. Cold HTTP wall time 43.703 s, cached 0.436 s. 6917.62 MiB pinned KV, 229.59 MiB GPU KV, 1827.38 MiB pinned weights, 47.49 MiB staging. Peak RSS 10370 MiB, minimum MemAvailable 4252 MiB, 11663 MiB NVML used and 247 MiB free. NVML excludes driver-reserved memory; 12288 minus free is 12041 MiB. Measurements sampled approximately every 250 ms. No 1M server population claim: the [original G06 report](../research/glimmer/g06/REPORT.md) remains the full-population evidence.
- Greedy code/math/QA matched ordinary 192/192 at 64 outputs. The 128-token prose run reproduced the G06 mismatch at zero-based index 86 (4089 vs 21853). Switching the batch-one projection kernel to ZipVerify throughout, including final prefill projections, moved the first mismatch to index 39, not a fix; removed. This ablation does not isolate attention, activation quantization or accumulation order. Use `base` for ordinary decoding; do not assume universal speculative equivalence.
- Verified health, model listing, SSE, non-streaming reasoning and content, tool calls, sampled-to-greedy transitions, disconnect cancellation and next request, a repeated prompt crossing 2048, prefix extension, and capping a 4090-token prompt to six output tokens at 4096. A 4096-token prompt returned HTTP 400. Server components passed 64 tests, 281 assertions. No Windows or full cross-architecture model sweep.
