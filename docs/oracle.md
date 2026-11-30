# CPU routing oracle

The native Inkling oracle predicts which nonresident experts to fetch before the target reaches
them. It does not choose experts or change target weights, logits, sampling or output tokens. It is
off by default. It needs the published I2O2 INT8 predictor pair and an x86-64 CPU with AVX-VNNI for
the optimized path.

## Enable and configure

Download the replaceable predictor files and set their paths when starting the server:

```sh
hf download Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle \
  best_coda_tap01_i8.bin best_pre_tap6_i8.bin --local-dir ./inkling2-oracle

INK2_ORACLE=1 \
INK2_ORACLE_CODA="$PWD/inkling2-oracle/best_coda_tap01_i8.bin" \
INK2_ORACLE_PRE="$PWD/inkling2-oracle/best_pre_tap6_i8.bin" \
build/bin/bel-server -m /path/to/Inkling-2-Mini -c 16896 -t 5 \
  --host 127.0.0.1 --port 8080 --no-webui \
  --cache-type-k q8_0 --cache-type-v q4_0 -fa on
```

The CLI uses the same environment variables:

```sh
INK2_ORACLE=1 \
INK2_ORACLE_CODA="$PWD/inkling2-oracle/best_coda_tap01_i8.bin" \
INK2_ORACLE_PRE="$PWD/inkling2-oracle/best_pre_tap6_i8.bin" \
build/bin/bel-cli -m /path/to/Inkling-2-Mini -c 1536 -t 5 \
  -p "Write a small LRU cache." -n 128 --no-display-prompt
```

The deployed pair is 8.94 MiB. It is loaded from disk at startup, so replacement does not require a
rebuild. Set `INK2_ORACLE_MODE=coda` or `pre` to restrict prediction to one path; leaving it unset
uses both. If files are unavailable or invalid, the engine logs that the oracle is disabled and
continues with ordinary decoding.

### Tuning variables

These are advanced overrides. The server ignores experimental engine variables unless
`INK2_ALLOW_TUNING_OVERRIDE=1` is set.

| Variable | Purpose and default |
| --- | --- |
| `INK2_ORACLE_CODA`, `INK2_ORACLE_PRE` | Replace coda and pre predictor paths. The compiled fallback paths are machine-local; set these explicitly on other systems. |
| `INK2_ORACLE_MODE` | `coda` or `pre` disables the other predictor; unset leaves both enabled. |
| `INK2_ORACLE_TAU` | Set the common pre/coda thresholds; each defaults to 0.22. |
| `INK2_ORACLE_TAU_PRE`, `INK2_ORACLE_TAU_PRE2` | Set first-stage and optional second-stage pre thresholds; defaults are 0.22 and 0.50. |
| `INK2_ORACLE_TAU_CNV`, `INK2_ORACLE_TAU_MX` | Set NVFP4 and MXFP8 coda thresholds; both default to 0.22. |
| `INK2_ORACLE_PIN_MX_TAU` | MXFP8 host-pinning threshold; default 0.0. |
| `INK2_ORACLE_EVICT_W` | Eviction bonus weight; default 2.0. |
| `INK2_ORACLE_CODA_TAP` | Coda second tap index; defaults to 1, or is inferred from a `tap03` filename. |
| `INK2_ORACLE_THREADS` | Oracle worker count; default 5. |
| `INK2_ORACLE_PRE2` | Enable the optional second pre stage; default off. |
| `INK2_ORACLE_MAX_PRE_MB`, `INK2_ORACLE_MAX_PRE2_MB` | Cap first and second-stage prefetch bytes. Defaults are 10 and 8 NVFP4 expert sizes. |
| `INK2_ORACLE_MAX_CODA_MB`, `INK2_ORACLE_MAX_CODA_MX_MB` | Cap total and MXFP8 coda prefetch bytes. Defaults are 128 MiB and no separate MXFP8 cap. |
| `INK2_ORACLE_MAX_PRE_L`, `INK2_ORACLE_MAX_CNV_L`, `INK2_ORACLE_MAX_CMX_L` | Per-layer candidate caps for pre, NVFP4 coda and MXFP8 coda; each defaults to 8. |
| `INK2_ORACLE_PRE_SLICE` | Number of output rows in the pre-scoring slice; default 8192. |
| `INK2_ORACLE_FETCH_BLOCKS` | CUDA fetch kernel block count; default 4, clamped by the kernel to 1-16. Batched verification uses 2 unless overridden. |
| `INK2_ORACLE_DUMP_DIR` | Developer diagnostics output path. Do not enable for normal serving. |

Some byte caps are changed by batched DSpark verification. Leave them at defaults unless a matching
benchmark report gives a reason to tune them.

## Memory, performance and compatibility

The 8.94 MiB predictor pair is separate from the expert cache. The oracle may add prefetch buffers
and host worker activity; the available expert pool still depends on VRAM, pinned host memory and
engine phase. The release benchmark measured a 48.42 tok/s median over five 512-token prompts with
the oracle. The v0.9.0 spot check measured 49.11 tok/s on one matching 512-token rate-limiter prompt.
These figures are workload-specific. See the full v0.8.0 report below.

The oracle can be enabled with MLA and with native DSpark configurations that have been validated.
It remains a residency predictor, not a second speculative decoder. Do not infer compatibility for
unvalidated combinations from this distinction.

## Reproduce the published benchmark

This script starts oracle-on and oracle-off `bel-server` instances, measures the full five-prompt
512-token set and the 16K source-review request, and checks output hashes. It performs the 16K
prefill and should only be run when that workload is acceptable.

```sh
hf download Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle \
  best_coda_tap01_i8.bin best_pre_tap6_i8.bin --local-dir ./inkling2-oracle

python3 tools/inkling2/benchmarks/v0.8.0-release-validation/run_bench.py \
  --server build/bin/bel-server \
  --model /path/to/Inkling-2-Mini \
  --oracle-dir ./inkling2-oracle \
  --out runs/oracle-release-reproduction
```

The run records results under the selected output directory. The published measurements and exact
hardware settings are in
[`v0.8.0-release-validation/RESULTS.md`](../tools/inkling2/benchmarks/v0.8.0-release-validation/RESULTS.md).
