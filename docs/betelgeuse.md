# Betelgeuse build and release guide

This document covers the native Inkling 2 Mini path in Betelgeuse v0.8.0. It is a fork-specific
supplement to the upstream [build instructions](build.md).

## Requirements

Validated release build:

- Linux x86-64
- CMake 3.24 or newer
- C++20 compiler (GCC 16.1.1 used for the release build)
- CUDA 13.3 / NVIDIA driver 610.43.02 used for the release build; CUDA 12 is expected to work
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
  -DGGML_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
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
Inkling safetensors shards. Direct mode allows one active text request. Greedy sampling, support for
`ignore_eos`, `cache_prompt`, streaming and K8/V4 KV (`-ctk q8_0 -ctv q4_0`) are enabled. Grammar,
logit bias and speculative decoding are not supported in direct mode.

## Engine environment

The server forces a tuned profile to keep unrelated experiment settings out of ordinary requests:
`STRATA_NUMA_POOL=0`, `INK2_CPU_ACT=int8`, `INK2_CPU_OPT=29`, `INK2_OFF_MARGIN_MIB=64`,
`INK2_PIN_HOST_MIB=512` and `INK2_GPU_FETCH=1`. It also clears stale DSpark variables and selects a
route profile next to the checkpoint (`inkling2-routes-best512.freq` for a 16K prompt plus 512
output, `inkling2-routes-256k-decode.freq` otherwise).

Set `INK2_ALLOW_TUNING_OVERRIDE` (any value) to allow these variables to be overridden from the
environment. In particular:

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

Native DSpark drafting, low-bit drafting and the batched predictive conveyor are validated only on
their experimental branches and are not compiled into this release line. See
`docs/research-handover.md` for branch names, reports and reasons for exclusion.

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

## Package layout

The Linux binary archive uses the same structure as the previous release:

```
betelgeuse-v0.8.0-linux-x86_64-sm86/
  LICENSE
  README.txt
  AUTHORS
  run
  bin/            # betelgeuse CLI, bel-server, bel-cli, bel-inkling2 and shared libraries
  install.sh      # one-command user installer
  docs/           # this guide, install notes, Windows installer and research handover
  licenses/       # upstream, Strata and CUDA notices
  validation/     # fresh release benchmark results
  SHA256SUMS
```

Run binaries through the launcher so the bundled libraries are used:

```sh
./run bel-cli --help
./run bel-server --help
./run bel-inkling2 --help
```

Verify the archive with `sha256sum -c SHA256SUMS`.

## Integration provenance

The release branch `betelgeuse-v6.1` is based on `b65771836` (`feat/learned-routing-oracle`), a
descendant of the verified native consolidation tip `db1f05d1b` from `feat/v61-cupti-opt`. The
validated native-lowbit work (packed FP16 tensor-core prefill, fused/bf16 expert GEMM paths, Ampere
low-bit GEMV kernels) is already present in that tip. The v0.8.0 release adds the CPU routing oracle
only. Experimental activation and target-weight quantisation, DSpark speculative decoding, MLA/CISA,
the heterogeneous verification probe and other unfinished research remain on their own branches and
are excluded from the release line; see `docs/research-handover.md`.
