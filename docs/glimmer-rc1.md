# Betelgeuse Glimmer RC1 - Muse Glimmer 1.5 30B in bel-server

> Historical RC1 baseline. See [the packed Glimmer server guide](glimmer-server.md) for the current opt-in CUDA backend.

Status: release candidate for local user testing. Branch `release/glimmer-rc1`
(= `research/glimmer-g06` @ `19ff68f4e` + this doc), merged to local `main`.
Validated 2026-12-21 on RTX 3060 12 GiB (SM86), i5-12400, 16 GiB RAM.
No remote push, no tag, no model weights in this release.

## What works in production (bel-server / bel-cli)

- Native `FQ4_G256` (ggml type 44, 4.125 bpw) target loading and ordinary
  (non-speculative) generation on CUDA SM86 and CPU.
- OpenAI-compatible API: `/v1/chat/completions` (streaming + non-streaming),
  `/health`, KV cache reuse across requests.
- SoloSpec API `llama_decode_solospec` (experimental, not wired to server).
- Existing DFlash2 speculative plumbing exists in `common/speculative.cpp`,
  but see Blockers: it crashes with the Glimmer draft on this build.

Measured production-server ordinary decode (this RC, RTX 3060 12 GiB):
5.7 tok/s generation, ~53 tok/s prompt at `-ngl 40 -c 4096 --parallel 1`;
bel-cli measured 8.0 tok/s at `-ngl 45 -c 4096`. These are production numbers.
Research-harness numbers (MT12 + ZipVerify + DMA4, standalone `run.cu`, not
server): 106-117 tok/s 3-domain aggregate short-context, 720-763 pp/s at
populated 1M with INT8 BasinKV. Do not quote 150+ tok/s as server throughput.

## Launch presets (all flags verified against the built binary)

Common: model `~/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf`.
Server binds 127.0.0.1:18080, model id `Muse-Glimmer-1.5-30B`.

A. Maximum short-context performance (validated: 5.7 tok/s server peak profile):

```bash
~/Betelgeuse/dist-glimmer-rc1/bin/bel-server \
  -m ~/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf \
  -ngl 40 -c 4096 -b 512 -ub 256 --parallel 1 \
  --host 127.0.0.1 --port 18080 -a Muse-Glimmer-1.5-30B
```

B. Balanced 256K coding-agent context (validated: loads, serves, 11.0 GiB):

```bash
~/Betelgeuse/dist-glimmer-rc1/bin/bel-server \
  -m ~/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf \
  -ngl 36 -c 262144 -ctk q8_0 -ctv q8_0 -b 512 -ub 256 --parallel 1 \
  --host 127.0.0.1 --port 18080 -a Muse-Glimmer-1.5-30B
```

C. Full 1,048,576-token context: BLOCKED on 12 GiB without BasinKV/MT12
(see Blockers). The equivalent research profile (INT8 BasinKV, MT12 arena,
43224 draft, DMA4) is validated in `research/glimmer/g06/REPORT.md`.
Candidate command once BasinKV lands (do not expect it to fit today):

```bash
# -c must exceed populated prompt + generation headroom, e.g. 1056768
~/Betelgeuse/dist-glimmer-rc1/bin/bel-server \
  -m ~/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf \
  -ngl 36 -c 1056768 -ctk q8_0 -ctv q8_0 -b 512 -ub 256 --parallel 1 \
  --host 127.0.0.1 --port 18080 -a Muse-Glimmer-1.5-30B
```

Disable speculation: omit `--spec-type` entirely (default). There is no
server flag to toggle BasinKV in RC1 (not integrated, see Blockers).

## API smoke test

```bash
curl -N http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Muse-Glimmer-1.5-30B","messages":[{"role":"user","content":"Say hello in one short sentence."}],"max_tokens":64,"temperature":0,"stream":true}'
```

Base URL for coding agents: `http://127.0.0.1:18080/v1`, model id
`Muse-Glimmer-1.5-30B`. Note: this model emits long `reasoning_content`
before `content`; give agents a generous `max_tokens` budget.

## Build (Linux CUDA SM86, from clean checkout)

```bash
cmake -B build-glimmer-rc1 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_CCACHE=ON \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
cmake --build build-glimmer-rc1 -j --target llama-server llama-cli llama-bench
# -> build-glimmer-rc1/bin/{bel-server,bel-cli,llama-bench} (CMake target
#    names remain llama-server etc.; product binaries are bel-*)
```

Requires: CMake >= 3.21, Ninja (optional), GCC 13+, CUDA toolkit (validated
13.3), ccache (recommended). CPU-only build: drop `-DGGML_CUDA=ON`
(FQ4_G256 has CPU AVX2 kernels; slow compute-buffer fallback for batch > 8
on CUDA is cuBLAS FP16, see Blockers).

## Model preparation (no weights in release)

Target (bit-exact FQ4_G256, zero requantization of codes/scales/offsets):

```bash
python3 scripts/glimmer/convert_glimmer_fq4_g256.py \
  ~/Models/Muse-Glimmer-1.5-30B-INT4 \
  ~/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf
```

DFlash draft (research harness and future server spec):

```bash
python3 scripts/glimmer/g03/convert_dflash.py \
  ~/Models/Muse-Glimmer-1.5-30B-INT4 \
  ~/Models/Muse-Glimmer-1.5-30B-INT4-assistant \
  ~/.cache/glimmer-g05/draft.gguf
# mixed-precision draft variants (validated): see research/glimmer/g05/REPORT.md
# quantize with scripts/glimmer/g04/quant_draft.cpp -> e.g. 43224.gguf, mix.gguf
```

## Blockers (ranked, evidence in research/glimmer/g04-g06 REPORT.md)

1. DFlash2 server speculation crashes: `common_speculative_impl_draft_dflash2::draft()`
   -> `ggml_cuda_mul_mat_cublas` -> `cuMemCreate` OOM (ggml-cuda.cu:735) with
   `43224.gguf`, reproduced at `-ngl 20/28/34/40`, draft GPU and CPU.
   Root cause class: FQ4_G256 has no MMQ kernel; batched matmul falls back to
   cuBLAS FP16 dequantization with multi-GB workspace. Fix = native FQ4 MMQ /
   ZipVerify GEMM in ggml-cuda (research `scripts/glimmer/g06/run.cu` has it).
2. MT12 lossless compression + ZipVerify + DMA4 arena exist only in the
   standalone research harness. Production graph code checks for the arena
   dispatch (`0x47303243`) but nothing in `src/` packs it. Without it the
   13.7 GiB target cannot fully reside on a 12 GiB GPU (hence `-ngl 36-45`).
3. BasinKV (INT8/WHT4, async) is not vendored into the build. `~/basinkv`
   @ `b57cbb9` (Apache-2.0) builds standalone (`oasiskv_ggml` static lib);
   research wiring lives in `scripts/glimmer/g06/basin.cuh` (single-sequence
   stage/commit lifecycle). Server needs truncate/rollback/state hooks
   before it can be enabled safely. Mandatory for preset C on 12 GiB.
4. Batch=1 vs batch>1 FP drift breaks exact speculative equivalence
   (G06: 0.654 logit shift on prose, filler mismatches at 32K-524K).
   Speculation must stay opt-in even after Blocker 1 is fixed.
5. Prefill throughput: production ~53 tok/s prompt (preset A); research
   harness MT12 grouped prefill: 720-1037 pp/s. 1500 pp/s target unmet.
6. CUDA graphs: production uses standard ggml paths (graph-safe kernels);
   the research DMA4/BasinKV callbacks are not graph-safe and the harness
   requires `GGML_CUDA_DISABLE_GRAPHS=1`. No global graph disable was added.

## Windows

Not validated. No Windows binary produced. Known Linux assumptions to audit:
none identified in the FQ4/MT12 ggml diff (portable C++/CUDA); BasinKV core
supports CUDA/HIP only. Treat Windows as untested until a real MSVC build
and run complete.

## Benchmark reproduction

Research (validated, G06): `bash scripts/glimmer/g06/build.sh` then see
`research/glimmer/g06/REPORT.md` Reproduce section. Production server:
use Presets A/B above and read `timings` in the API response.
