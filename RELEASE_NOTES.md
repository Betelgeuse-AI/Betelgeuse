# Betelgeuse v0.8.0

### Native Inkling 2 Mini inference with an opt-in CPU routing oracle.

This is the final release of the validated implementation. Research development is paused. No
CUDA kernel, model arithmetic or expert-routing change was made for this release.

Built and validated on an NVIDIA RTX 3060 12 GB (SM86), Intel Core i5-12400 and 16 GB single-channel
DDR4 running Linux x86-64 with CUDA 13.3 and driver 610.43.02.

## Install and run

```sh
curl -fsSL https://github.com/Betelgeuse-AI/Betelgeuse/releases/latest/download/install.sh -o install.sh && sh install.sh
betelgeuse pull inkling-2-mini
betelgeuse run inkling-2-mini
```

`betelgeuse serve inkling-2-mini` starts `bel-server` with the OpenAI-compatible API and web UI.
`betelgeuse doctor` reports hardware compatibility, model detection and oracle status. The installer
uses a prebuilt Linux x86-64 SM86 archive by default, verifies its SHA-256, installs into the user's
data directory without root, and offers `--source` for other GPUs. Windows uses
[`scripts/install.ps1`](scripts/install.ps1) for a source build; no unvalidated Windows or macOS
binaries are published.

## Performance

All figures are freshly measured with the release binaries and real prompts through `bel-server`.
No archived prefill or decode result is combined with them. Full raw measurements, including exact
output hashes, are in
[validation/RESULTS.md](tools/inkling2/benchmarks/v0.8.0-release-validation/RESULTS.md).

| Workload, 512 generated tokens | Oracle enabled | Oracle disabled |
| --- | ---: | ---: |
| LRU cache with TTL | 48.30 tok/s | 43.35 tok/s |
| Directed cycle detection | 47.82 tok/s | 43.99 tok/s |
| Race-condition reasoning | 49.99 tok/s | 46.25 tok/s |
| Token-bucket rate limiter | 48.42 tok/s | 43.76 tok/s |
| Serializability reasoning | 48.43 tok/s | 44.14 tok/s |
| **Median** | **48.42 tok/s** | 43.99 tok/s |
| Mean | 48.59 tok/s | 44.50 tok/s |
| Peak | **49.99 tok/s** | 46.25 tok/s |
| Coherent 16K source review, 128 generated | 47.05 tok/s | 44.70 tok/s |

| Startup and uncached prefill | Oracle enabled | Oracle disabled |
| --- | ---: | ---: |
| Server ready (process start to healthy) | 36.4 s | 39.6 s |
| Cold uncached 16K prefill | 949.4 tok/s | 833.6 tok/s |
| Warm uncached 16K prefill | 1,244.8 tok/s | 1,246.9 tok/s |
| Cold first request, including one-time arena preparation | 33.2 s | 32.9 s |
| Peak process RSS | 13,086.7 MiB | 13,137.2 MiB |
| Peak GPU memory | 11,832 MiB | 11,832 MiB |

Warm uncached prefill reprocesses the complete prompt; `cache_n` was zero in both cases. All six
matched prompts produced identical SHA-256 output hashes with the oracle enabled and disabled. The
oracle changes expert residency only.

## What's new since v0.7.0

- Opt-in CPU AVX-VNNI routing oracle. Two 8.94 MiB INT8 predictors prefetch nonresident experts in
  otherwise idle PCIe windows. Routing, weights, sampling and KV precision are unchanged.
- Published I2O2 oracle weights at
  [Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle).
  Files are loaded at runtime through `INK2_ORACLE_CODA` and `INK2_ORACLE_PRE`, so they can be
  replaced without recompiling.
- A user-facing `betelgeuse` CLI for install, pull, list, info, doctor, run, serve and update, with
  automatic hardware detection, model download and integrity checks, resumable transfers, context
  sizing and graceful fallback when the oracle is unavailable.
- A checksum-verified installer that requires no root access and supports a source-build fallback.

## Not included

Native DSpark drafting, low-bit drafting and the batched predictive conveyor remain validated
experiments on their own branches and are not compiled into this release line. Heterogeneous expert
verification did not justify its added cache ownership. MLA/CISA, activation and target-weight
quantisation, and other unfinished research are excluded. See
[docs/research-handover.md](docs/research-handover.md) for branch names, reports and the remaining
research directions. No optimisation work was performed after the release was validated.

## Current limitations

- First request can take about 33 seconds because the GPU-fetch arena is prepared once per process.
- Only Linux x86-64 CUDA SM86 binaries are published. Other GPUs need a source rebuild; native
  Inkling execution is not validated on Windows or macOS.
- The oracle requires AVX-VNNI and the verified I2O2 pair. Without them the CLI falls back to
  ordinary native decode.
- The oracle is trained for this checkpoint's router and layer layout. It is not portable to other
  models.
- Release validation covers 16K prompts. Historical 32K to 262K runs were development builds and
  are not release guarantees.
- Output can still differ across execution and KV-cache precisions. The oracle itself does not
  change output tokens.

## Licensing and attribution

Betelgeuse is an independent fork, not an upstream llama.cpp release. It retains the llama.cpp
[MIT licence](LICENSE) and [AUTHORS](AUTHORS), the Strata-derived engine notice
[`LICENSE.Strata`](tools/inkling2/LICENSE.Strata) and provenance in
[`CONTRIBUTING.md`](tools/inkling2/CONTRIBUTING.md), and the CUDA notice in the binary archive.
The original Inkling 2 Mini checkpoint is Apache-2.0 from Thinking Machines Lab. The routing oracle
is a derived Apache-2.0 artifact with its own attribution and licence in the Hugging Face repository.
No model weights, private prompts, routing traces or credentials are bundled.

Repository: https://github.com/Betelgeuse-AI/Betelgeuse
