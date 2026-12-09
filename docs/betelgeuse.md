# Betelgeuse build and release guide

This document covers the validated v0.8.0 native Inkling 2 Mini path and the v0.9.0 release build.
It is a fork-specific supplement to the upstream [build instructions](build.md).

## Requirements

Validated release build:

- Linux x86-64
- CMake 3.24 or newer
- C++20 compiler (GCC 16.1.1 used for the release build)
- CUDA 13.3 / NVIDIA driver 610.43.02 used for the Linux native release build; CUDA 12.4 is
  compile-tested for the Windows GGUF build only
- NVIDIA RTX 3060 12 GB, compute capability SM86
- 16 GB system memory
- ccache (optional, recommended)
- Original Inkling 2 Mini safetensors checkpoint directory; no model weights are bundled

The binary archive is built for SM86 only. Rebuild from source for other GPUs or distributions.
System CUDA/driver and liburing are not bundled.

## Configure and build

```sh
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_INKLING2_ENGINE=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache

cmake --build build --target bel-server bel-cli llama-ink2 -j
```

Targets:

- `bel-server` - unified HTTP server with the embedded Inkling engine.
- `bel-cli` - CLI that starts `llama_server()` in a local thread for safetensors checkpoints.
- `llama-ink2` - `bel-inkling2` standalone fixed-token benchmark/reference runtime.

`LLAMA_BUILD_INKLING2_ENGINE=ON` requires `GGML_CUDA=ON`. Set it to `OFF` for an upstream-only
llama.cpp build.

## Running

```sh
build/bin/bel-server -m <checkpoint-dir> -c 16896 -t 5 \
  --host 127.0.0.1 --port 8080 --no-webui

build/bin/bel-cli -m <checkpoint-dir> -c 1536 -t 5 \
  -p "Hello, my name is" -n 8 --no-display-prompt -st
```

The server automatically selects the embedded engine for a checkpoint directory containing the
Inkling safetensors shards. Direct mode allows one active request. It supports temperature, top-k,
top-p, min-p, repetition/frequency/presence penalties, `ignore_eos`, `cache_prompt`, streaming and
K8/V4 KV (`-ctk q8_0 -ctv q4_0`). Native DSpark is available with `--spec-type draft-dspark`.
With DSpark enabled, set `repeat_penalty=1`, `frequency_penalty=0` and `presence_penalty=0`; exact
target verification rejects requests that use these penalties.
Direct mode supports text chat, streaming and structured function/tool calls through the checkpoint's
chat template. The server parses recognized tool-call output into OpenAI `tool_calls` objects. The
native sampler does not enforce the generated tool-argument grammar, so malformed model output can
still produce an unusable call. User GBNF/JSON-schema constraints, logit bias and logprobs remain
unsupported.

### Dashboard, monitor and speculative mode

The server publishes live data at `/betelgeuse/telemetry` and embeds the dashboard at
`/betelgeuse`. Run `build/bin/bel-monitor` in a second terminal. Both
read the same telemetry response. The dashboard and monitor can save the next startup's speculative
method; they do not change a running server.

Native Inkling `ngram-mod` is optional and disabled by default. It uses no draft model weights and
checks every proposal against the exact target. Enable it at server startup with the common
`--spec-ngram-mod 1` option. Do not combine it with DSpark or another speculative method. The
candidate's 4K correctness check does not establish long-context acceptance or speed.

## Engine environment

The server forces a tuned profile for ordinary requests to keep unrelated experiment settings out:
`STRATA_NUMA_POOL=0`, `INK2_CPU_ACT=int8`, `INK2_CPU_OPT=29`, `INK2_OFF_MARGIN_MIB=64`,
`INK2_PIN_HOST_MIB=512` and `INK2_GPU_FETCH=1`. It also clears stale DSpark variables and selects a
route profile next to the checkpoint (`inkling2-routes-best512.freq` for a 16K prompt plus 512
output, `inkling2-routes-256k-decode.freq` otherwise).

Set `INK2_ALLOW_TUNING_OVERRIDE` (any value) to allow the tuned variables to be overridden from the
environment and activate experimental MLA/CISA profiles. DSpark variables are retained only when
the request explicitly selects native DSpark. In particular:

- Without the override, `INK2_GPU_FETCH=0` and `INK2_PIN_HOST_MIB=N` are ignored.
- With `INK2_ALLOW_TUNING_OVERRIDE=1 INK2_GPU_FETCH=0`, the engine uses the CPU expert path and the
  bounded prefill host pin pool. The pool size can be changed with `INK2_PIN_HOST_MIB`.

The first request with GPU fetch enabled prepares a pinned host arena for evictable outer experts.
This takes about 11 seconds on the reference system and happens once per process. The prefill host
pin pool is a separate allocation and is not released by the GPU-fetch arena release path.

## User CLI

`bin/betelgeuse` is a standard-library Python 3 script with no pip dependencies. It wraps the
existing `bel-cli` and `bel-server` binaries rather than adding a second runtime.

| Command | Action |
| --- | --- |
| `betelgeuse pull inkling-2-mini` | Download and verify the checkpoint and oracle; resumes partial files |
| `betelgeuse list` | Show installed models and oracle status |
| `betelgeuse info inkling-2-mini` | Show source, sizes, hashes and hardware compatibility |
| `betelgeuse doctor` | Report OS, GPU, driver, VRAM, RAM, CPU features and blockers |
| `betelgeuse run inkling-2-mini` | Interactive terminal chat through `bel-cli` |
| `betelgeuse serve inkling-2-mini` | OpenAI-compatible API and web UI through `bel-server` |
| `betelgeuse update` | Re-run the installer to move to the latest release |

The CLI derives context and thread counts from detected VRAM, RAM and physical CPU cores. With
12 GB VRAM and 16 GB RAM it selects the validated 16,896-token context and five engine threads.
Larger VRAM tiers select 32K, 64K or 128K as best-effort settings; only 16K is release-validated.
It enables the oracle only when AVX-VNNI, the I2O2 files and matching hashes are present, and falls
back to ordinary native decode otherwise. Use `--no-oracle`, `--context N`, `--threads N`,
`--path DIR`, `--host`, `--port`, `--no-webui`, `--prompt`, `--one-shot` and `--set KEY=VALUE` to
override the derived settings. Advanced `--set` keys include `INK2_PIN_HOST_MIB`,
`INK2_GPU_FETCH`, `INK2_MX_POOL_FRACTION` and `INK2_OFF_MARGIN_MIB`; setting any of them enables
`INK2_ALLOW_TUNING_OVERRIDE` automatically.

An existing checkpoint is reused when it is given with `--path`, set with `BETELGEUSE_MODEL`, or
found in `~/.local/share/betelgeuse/models/inkling-2-mini`, `~/Models/Inkling-2-Mini` or the current
directory. Downloads use `.part` files with HTTP Range resume and SHA-256 verification.

## CPU routing oracle

The v0.8.0 release line includes the CPU AVX-VNNI routing oracle from `feat/learned-routing-oracle`.
It is disabled by default and enabled with `INK2_ORACLE=1`. It changes expert residency only;
routing, weights, sampling and generated tokens are unchanged. The deployed INT8 pair is published at
`https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle`.

Download and enable it without rebuilding:

```sh
hf download Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle \
  best_coda_tap01_i8.bin best_pre_tap6_i8.bin --local-dir ./inkling2-oracle

INK2_ORACLE=1 \
INK2_ORACLE_CODA="$PWD/inkling2-oracle/best_coda_tap01_i8.bin" \
INK2_ORACLE_PRE="$PWD/inkling2-oracle/best_pre_tap6_i8.bin" \
build/bin/bel-server -m <checkpoint-dir> -c 16896 -t 5 \
  --host 127.0.0.1 --port 8080 --no-webui \
  --cache-type-k q8_0 --cache-type-v q4_0 -fa on
```

`INK2_ORACLE_CODA` and `INK2_ORACLE_PRE` replace the compiled-in defaults at runtime, so oracle
weights can be swapped without recompilation. The loader validates the I2O2 header and shape.
`INK2_ORACLE_TAU` sets the common threshold (default `0.22`); `INK2_ORACLE_TAU_PRE`,
`INK2_ORACLE_TAU_CNV` and `INK2_ORACLE_TAU_MX` set each threshold separately. See
`tools/inkling2/benchmarks/learned-routing-oracle/README.md`.

Native DSpark drafting, low-bit drafting and the batched predictive conveyor are included in the
local development integration, but are not part of the published v0.8.0 release. See the profiles
below and `docs/research-handover.md` for the release branch boundary.

## Local v0.8 development profiles

These commands use a local source build and the original checkpoint. They do not change the
published v0.8.0 binaries. All optional features are off unless their profile is selected.

Build the SM86 server and CLI:

```sh
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_INKLING2_ENGINE=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --target bel-server bel-cli llama-ink2 -j 6
```

Set the checkpoint and oracle locations once:

```sh
MODEL="$HOME/Models/Inkling-2-Mini"
ORACLE="$HOME/fluxaeros-data/phase2_oracle_data"
SERVER="$PWD/build/bin/bel-server"
```

Native decode without the oracle:

```sh
"$SERVER" -m "$MODEL" -c 16896 -t 5 --host 127.0.0.1 --port 8080 \
  -ctk q8_0 -ctv q4_0
```

Native decode with the CPU oracle:

```sh
INK2_ORACLE=1 \
INK2_ORACLE_MODE=both \
INK2_ORACLE_CODA="$ORACLE/best_coda_tap01_i8.bin" \
INK2_ORACLE_PRE="$ORACLE/best_pre_tap6emb_i8.bin" \
"$SERVER" -m "$MODEL" -c 16896 -t 5 --host 127.0.0.1 --port 8080 \
  -ctk q8_0 -ctv q4_0
```

Low-bit DSpark with batched verification and the oracle:

```sh
export INK2_DSPARK_VERIFY=batched
export INK2_DRAFT_DTYPE=w4a8 INK2_DRAFT_KV=int4 INK2_DRAFT_W1=host_bf16
export INK2_DSPARK_MARKOV=folded
export INK2_ORACLE=1 INK2_ORACLE_MODE=both
export INK2_ORACLE_CODA="$ORACLE/best_coda_tap01_i8.bin"
export INK2_ORACLE_PRE="$ORACLE/best_pre_tap6emb_i8.bin"
"$SERVER" -m "$MODEL" -c 16896 -t 5 --spec-type draft-dspark \
  --spec-draft-model "$MODEL/mtp.safetensors" --spec-draft-n-max 3 \
  --host 127.0.0.1 --port 8080 -ctk q8_0 -ctv q4_0
```

Optional ngram-mod speculative decoding uses target tokens already present in the prompt and needs
no draft checkpoint. This is startup-only; select it with `--spec-type ngram-mod`, then restart the
server to change methods. Direct Inkling uses up to seven proposals because its verifier block is
eight rows. Dense MLA with ngram-mod is supported; sparse CISA with ngram-mod remains disabled
because rejected proposals can invalidate chunk summaries. The long-context combination has not
been validated yet.

```sh
"$SERVER" -m "$MODEL" -c 16896 -t 5 --spec-type ngram-mod \
  --host 127.0.0.1 --port 8080 -ctk q8_0 -ctv q4_0
```

The server telemetry separates end-to-end generation speed from the decode-loop comparison. The
reported comparison uses speculative-loop timings and ordinary single-step probes from direct
Inkling requests, and excludes request setup and prefill. The 16 MiB ngram table is reset at each
request to prevent reuse across prompts.

Mixed MLA/CISA uses the validated rank-512 FP8 projection and six sparse latent visits. It is a
manual long-context profile; do not use it with DSpark. The previously validated 262K retrieval
result was 5/5 at 25.6 tok/s, below the throughput target.

```sh
export INK2_ALLOW_TUNING_OVERRIDE=1
export INK2_KV_LATENT="$HOME/fluxaeros-data/betelgeuse-v0.8-mla/assets/latent/lat2_r512.bin"
export INK2_LATENT_FMT=fp8 INK2_LATENT_DECODE=tiled INK2_LATENT_MASK=3f
export INK2_CISA=4 INK2_CISA_TOPK=32 INK2_CISA_WIN=1024 INK2_CISA_MASK=3f
export INK2_CISA_SORT_SHORTLIST=1 INK2_CISA_REUSE_LOGITS=1
export INK2_ORACLE=1 INK2_ORACLE_MODE=both
export INK2_ORACLE_CODA="$ORACLE/best_coda_tap01_i8.bin"
export INK2_ORACLE_PRE="$ORACLE/best_pre_tap6emb_i8.bin"
"$SERVER" -m "$MODEL" -c 262144 -t 5 --host 127.0.0.1 --port 8080 \
  -ctk q8_0 -ctv q4_0
```

For a short MLA checkpoint check, use `-c 4096` and set `INK2_SERVER_ATTENTION_AUDIT=1` plus
exactly one of `INK2_SERVER_SAVE_PROMPT_STATE=/path/to/state.ink2` or
`INK2_SERVER_LOAD_PROMPT_STATE=/path/to/state.ink2`. A restore must use the same projection basis,
rank, latent format, sparse layout and recurrent-state configuration as the capture. The save path
must not already exist.

### Compatibility and limitations

| Profile | Oracle | DSpark | MLA/CISA | Image input |
| --- | --- | --- | --- | --- |
| Native text | Optional | Off | Off | Unsupported by direct server |
| ngram-mod | Optional | Mutually exclusive | Dense MLA supported; CISA rejected | Unsupported |
| Low-bit DSpark | Optional; batched mode tested | On | Rejected by engine | Unsupported |
| Mixed MLA/CISA | Optional | Rejected by engine | On | Unsupported |
| CPU image projector | - | - | - | Not implemented |

The direct Inkling server does not accept `--mmproj` or OpenAI image content. Its existing custom
vision code runs the encoder on CUDA, while the required native server request bridge and CPU-only
vision execution are absent. No `CPU-resident multimodal` launch command is available in this build.
Audio and multiple simultaneous requests per process are also unsupported in direct mode. Image
prefilled sessions must not be combined with DSpark until target-feature handoff is validated.

## Release validation

Fresh release measurements with real prompts through `bel-server`, oracle enabled:

- Five short workloads, 512 generated tokens: median 48.42 tok/s, mean 48.59 tok/s, peak 49.99 tok/s.
- Coherent 16K source review, 128 generated tokens: 47.05 tok/s decode.
- Uncached 16K prefill: 949.4 tok/s cold, 1,244.8 tok/s warm. Both rows had `cache_n = 0`.
- Server ready 36.4 s after process start; first request including arena preparation 33.2 s.
- Peak process RSS 13,086.7 MiB; peak GPU memory 11,832 MiB.
- Oracle enabled and disabled produced identical SHA-256 output hashes on all six matched prompts.

Compatibility smoke checks from v0.7.0 were repeated on the release binaries: cold, repeated,
streaming and warm-continuation requests complete, GPU-fetch defaults remain in force without an
override, and KV growth with graph recapture completes. Full details, including the oracle-disabled
control, are in `tools/inkling2/benchmarks/v0.8.0-release-validation/RESULTS.md`.

## v0.9.0 release package layout

The Linux CUDA 13 archive contains the following files:

```
bin/              # bel-server, bel-cli, bel-monitor, bel-bench, bel-inkling2
                  # optional betelgeuse helper and required CUDA/Linux shared libraries
lib/              # relocatable CUDA runtime, cuBLAS and native Betelgeuse libraries
README.md
LICENSE
LICENSE.Strata
CONTRIBUTING-Inkling.md
THIRD_PARTY_LICENSES
build-info.json
```

The Linux archive uses `$ORIGIN/../lib` runtime search paths. Windows CUDA archives place required
runtime DLLs beside the executables in `bin/`, as required by Windows DLL loading. Windows packages
are GGUF-only; native Inkling and the routing Oracle are not enabled there. Both operating systems
require an NVIDIA display driver. Model and routing-oracle weights are never included. Installers
leave model and configuration data outside the application directory.

The Linux CUDA 13.3 package is runtime-validated on RTX 3060 SM86. Windows CUDA 12 and 13 builds use
native MSVC/NVCC and pass compile/archive startup checks in CI; those runners do not provide a GPU
for runtime validation.

```sh
./bin/bel-cli --help
./bin/bel-server --help
./bin/bel-monitor --help
```

Verify release assets with `sha256sum -c SHA256SUMS.txt`. `latest.json` and
`install-manifest.txt` use schema version 1. Only artifacts present in the manifest are installer
choices.

## Qwen4 512K profile (release candidate)

The Qwen4 host-store path (RAM-first historical KV, optional NVMe overflow,
NVFP4 or Q4_0 row format, adaptive DFlash2) has a final 524,288-token
launch profile, memory ledger and manual qualification commands in
[betelgeuse-512k.md](betelgeuse-512k.md). Populated 512K is not qualified
until the manual benchmark there passes; do not publish release artifacts
for it before then.

## Integration provenance

The release line retains the validated native-lowbit work (packed FP16 tensor-core prefill,
fused/BF16 expert GEMM paths and Ampere low-bit GEMV kernels) and CPU routing oracle from v0.8.0.
Betelgeuse v0.9.0 also includes optional ngram-mod and experimental MLA/CISA. DSpark, quantised
target-weight experiments and unfinished research profiles remain opt-in or excluded as described
in [the research handover](research-handover.md).
