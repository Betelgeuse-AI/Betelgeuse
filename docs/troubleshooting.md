# Troubleshooting

## Server starts in "router mode" with 0 models

Symptom:

```
starting server in router mode. models will be automatically loaded on-demand
Available models (0): no models found on the system
```

Cause: the `-m` argument was empty (typically unset `$SHARD`-style shell variables).
Set real paths (or use `betelgeuse run <model>` which resolves them for you) and restart.

## `mixed KV cache types` / NVFP4 errors

- `-ctk nvfp4` requires `-ctv nvfp4` (and vice versa). The public NVFP4 KV format is
  host-backed; the indexer stays Q4_0 internally.
- `QSA host K/V needs N bytes, over the M MiB history budget`: raise `--kv-host-mib`
  (512K needs 3072; 1M needs 6144) or omit it with `-ctk/-ctv nvfp4` for auto-sizing.
- GPU-resident KV (`-ctk q4_0` without host store) does not fit 512K/1M on 12 GiB —
  use `-ctk nvfp4 -ctv nvfp4` for long context.

## Out of memory during init or first request

- Reduce `--moe-cache-mib` first (it is the largest discretionary VRAM consumer).
- `betelgeuse launch` auto-allocates the expert cache from detected VRAM; or use
  `betelgeuse run` (legacy profile auto-sizes the cache).
- At 1M capacity only cache 1024 MiB fits, and it swaps heavily on 16 GB machines —
  run headless (no desktop session) for clean measurements.

## GSQ-RCO generation degenerates above 32K (BasinKV LONG)

Known issue under investigation (UD-IQ4_XS target and the legacy path are coherent at
the same sizes). Use UD-IQ4_XS for >32K BasinKV generation until fixed. The authentic
GSQ PLE shard (shard 2) is also still pending upstream; local runs borrow the UD PLE
shard via `--ple`.

## Driver / compute-capability errors from the installer

The verified prebuilt archive targets SM86 with driver 580+. Other GPUs: build from
source (see [building from source](build.md)) or use the generic GGUF backend builds.

## `Illegal instruction` (SIGILL) at startup

The prebuilt binaries are built with an AVX2 baseline, so they need a CPU with AVX2
(Intel Haswell or newer, AMD Excavator or newer). On older CPUs the engine crashes
with SIGILL before loading a model. `betelgeuse doctor` reports `CPU AVX2: False`,
and `run`, `serve` and `launch` stop before starting the engine. Build from source
without the AVX2 baseline flags or use a newer CPU.

## Deprecated environment variables

`BEL_QSA_*`, `BEL_PREFILL_*`, `BEL_EXPERIMENTAL_DFLASH2_BATCH`,
`BEL_CUDA_GRAPH_MIN_FREE_MIB`, `BEL_CANONICAL_ARITHMETIC` and `GSQ_PHASE_UBATCH`
still work via one-time resolution with a deprecation warning. Prefer the CLI forms
shown in `--help` (sections: context and kv cache / prefill optimisation /
speculative decoding / advanced options). Explicit CLI values always win.
