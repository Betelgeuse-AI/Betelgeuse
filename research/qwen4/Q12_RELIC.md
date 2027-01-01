# Q12: Strata Relic comparison status

No local six-way result or speedup claim. The Betelgeuse results below are local RTX 3060 / i5-12400 / single-channel DDR4 / UD-IQ3_S. Stock ordinary and draft, Relic ordinary and draft are **not measured**. Published 160.8 pooled, 134.6 excluding copies, 99.5/91.7/78.4 at 128/256/512K and 1404 pp/s at 512K are external GSQ-RCO IQ3_XXS figures, Ryzen 3600 / 24 GB DDR4 / SATA, not interchangeable.

## Local results

Greedy, seed 42, eight independent prompts per thinking setting, 256 generated tokens each, cache disabled, no suffix/copy mechanism. Prompt task types in the table; no private prompts shipped. Each cell is committed tok/s followed by accepted/offered where applicable. On and off use `chat_template_kwargs.enable_thinking`. Pooled is total tokens divided by sum of predicted_n / reported predicted_per_second, median and linearly interpolated p10 are over requests. `seq` is MXFP4 sequential adaptive; `batch` is experimental MXFP4 adaptive; `uni` is a separate Universal Stage 1 trial, not our local draft. Configurations include different cache budgets: ordinary with idle on-demand vision 1408 MiB, draft text-only 2048 MiB. Build activity during part of Universal may affect its timings.

| Thinking | Work | Ordinary | Seq | Batch | Uni |
|---|---|---:|---:|---:|---:|
| off | Rust | 57.22 | 55.32 140/254 | 76.51 169/298 | 72.95 165/326 |
| off | C++ | 58.39 | 56.80 153/258 | 76.32 163/321 | 79.18 174/385 |
| off | Python | 58.07 | 57.20 166/259 | 99.68 195/351 | 96.73 192/340 |
| off | Math | 58.04 | 54.77 180/252 | 103.10 195/261 | 101.07 197/297 |
| off | Reason | 55.43 | 52.41 146/258 | 83.18 173/264 | 66.48 171/300 |
| off | Prose | 58.96 | 55.13 101/259 | 59.85 100/300 | 52.80 95/307 |
| off | Agent | 55.82 | 54.69 146/257 | 72.67 157/272 | 51.82 145/348 |
| off | JSON | 57.22 | 55.33 136/259 | 69.47 150/302 | 59.36 164/353 |
| on | Rust | 56.02 | 55.33 149/257 | 69.72 155/308 | 64.49 148/292 |
| on | C++ | 57.78 | 56.02 138/258 | 72.01 152/331 | 70.32 153/299 |
| on | Python | 56.83 | 55.83 142/257 | 80.37 166/288 | 70.06 158/321 |
| on | Math | 59.86 | 59.58 200/242 | 134.24 208/276 | 130.37 209/275 |
| on | Reason | 56.11 | 54.79 141/260 | 77.09 166/310 | 77.99 169/271 |
| on | Prose | 57.96 | 56.03 135/253 | 68.65 124/202 | 70.04 136/272 |
| on | Agent | 56.16 | 54.90 126/259 | 68.07 136/258 | 67.42 134/313 |
| on | JSON | 57.14 | 55.87 145/256 | 80.00 162/272 | 66.20 145/314 |

| Mode | Pooled | Median | p10 | Off | On | Acceptance | Exact outputs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 57.29 | 57.22 | 55.92 | 57.37 | 57.21 | - | reference |
| Sequential adaptive | 55.59 | 55.33 | 54.73 | 55.17 | 56.01 | 2344/4098 | 16/16 |
| Batched MXFP4 | 77.80 | 76.41 | 68.36 | 77.83 | 77.78 | 2571/4614 | 0/16 |
| Batched Universal | 70.98 | 70.05 | 56.08 | 68.56 | 73.59 | 2555/5013 | 1/16 |

Fixed-width 3/5/7 batched on the three coding prompts: 76.40/81.78/77.80 pooled vs 82.90 adaptive. All diverged. Fixed sequential width 5: 57.29, 3/3 exact. MXFP4 Rust pilot: 256 tokens in 98 adaptive rounds (2.61 tokens/round), draft estimate 2.81 ms, remaining estimate 34.43 ms vs 16.3 ms total required for 160. These are scheduler estimates, not kernel timings. No isolated verification, injection, H2D, sampling, rollback or TTFT profile; no ZipVerify port. Shared target embeddings and projection are already used. The historical 118.72 was Strata, not Betelgeuse: c24f763e9, R1 GSQ-RCO Rust 96 cap, 63/103, block-input, spec 6, confidence 0.35, suffix 0, all 248320 vocabulary entries. MXFP4 was dequantized then quantized again into Q4_0. Not a lossless comparison.

[Incremental measurements, placement and limitations](Q12.md). Reproduce the append sweep against a fresh idle production server: `python scripts/qwen4/bench_incremental.py --port 8080`. Restart between `--prefill-min-tokens 4096` and `1024`. The document corpus follows the checkout; Q12 measured docs before guide edits. For matched draft testing use the alternate launch in docs/models.md with no projector, change `--spec-verify sequential` to `batched` only for research. Do not use batched output as an exact target result.

## Relic source and compatibility

Stock checkout `~/Strata` clean at `7db50583baa0cb355bcb156cd51651260c771546`, original `engine/build-q4/strata --help` verified. Isolated [Relic](https://github.com/KyokoTanaami/strata-relic) revision `a385be3f0c9de2306bb51ef228f0e62beeadc5a0`, upstream v0.2.47 `03bfd7fa6b43cb5cde8f060b01ffb526eda0d7b3`. Applied `patches/custom-strata-vs-v0.2.47.patch` (38 files, +2799/-326, SHA256 `47ec28a9411e582dcae866e92b1997d11ee4b9787018be7ac14d9e812bf5aab9`) to an archive of just that commit. No checkout replacement, external commit or push. Linux omits MSVC and Windows DXGI settings. Run in a new scratch directory under the 14G/zero-swap scope:

```bash
base=03bfd7fa6b43cb5cde8f060b01ffb526eda0d7b3
git -C ~/Strata fetch --no-tags --depth=1 origin "$base"
mkdir relic-src
git -C ~/Strata archive "$base" | tar x -C relic-src
curl -fsSL https://raw.githubusercontent.com/KyokoTanaami/strata-relic/a385be3f0c9de2306bb51ef228f0e62beeadc5a0/patches/custom-strata-vs-v0.2.47.patch -o relic.patch
(cd relic-src && git apply --check --whitespace=error ../relic.patch && git apply --whitespace=error ../relic.patch)
cmake -S relic-src/engine -B rb -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_CCACHE=ON -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=ON -DSTRATA_Q4S=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_WERROR=OFF
cmake --build rb --target strata --parallel 5
```

Build status: isolated SM86 build attempted. A compatible target `--pack` was not found. The existing native command uses a trunk GGUF, pack, expert profile and separate PLE GGUF. Strata's CUDA DFlash2 kernels in `engine/src/kernels/cuda/dflash2.cu` use tiled Q8_0/Q4_0 blocks with int8 activations, not the local GGUF's MXFP4 matrices. Shared taps 19/23/27/31/35 (GGUF block inputs +1), rank 256 and top-16 are compatible; changing E2M1 values with E8M0 scales to affine integer blocks with FP16 scales cannot be presumed lossless. No replacement weights were used for Strata.

The [Universal model](https://huggingface.co/KyokoTanaami/Universal-Qwen4-35B-A3B-DFlash2) uses strict shortlist training and Q4_0 fake quantization, not a ready MXFP4 GGUF. Verified the 790326352-byte Stage 1 safetensors against its published checksum and mapped all 81 tensors into a temporary 244084416-byte Q4_0 GGUF with Q8_0 fc, F32 norms/base and shared vocabulary. No target conversion. The Relic patch changes AVX2 IQ3_S unpack, graph-aware width scheduling, cache headroom, PLE and prompt delivery. Those source differences do not establish which engine is faster on this mixed-quant target. No external source imported.

## Forced original MXFP4 admission

Stock probe, inside the guarded exclusive runner (model directory `d=$HOME/Models/UD-IQ3_S`):

```bash
~/Strata/engine/build-q4/strata --native "$d"/*00001-of* --native-dense-gguf "$d"/*00001-of* --ple-gguf "$d"/*00002-of* --draft dflash2 --draft-fallback none --draft-model "$d"/*DFlash2* --spec 6 --draft-tap block-input --max-context 4096 --prefill 4096 --tokens 123,456,782
```

Stock measured a 15.7 GB/s PCIe probe, then rejected the default pack before reaching draft admission: `pack/full has no native_experts.txt`. The isolated Relic build reached 166/175 before the first time limit. Independently compiled the exact file-open and header check from patched `engine/src/core/dflash2.cpp:420-424` using ccache and passed the original local GGUF. Result: `is not a DF2P v1 pack`. Actual first 12 bytes: `47 47 55 46 03 00 00 00 51 00 00 00` (GGUF v3, 81 tensors). This is a loader-only result, not Relic inference. No header spoofing, alternate draft or MTP fallback.
