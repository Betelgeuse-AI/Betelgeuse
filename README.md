<h1 align="center">Betelgeuse <sub><i>Alpha-Orionis</i></sub></h1>

![Betelgeuse: a deep-red block star with an amber core](assets/betelgeuse.svg)

> Native inference for Inkling 2 Mini and GGUF models, designed for consumer hardware.

Betelgeuse is a C++ inference engine based on llama.cpp. Its native Inkling engine runs the original
mixed NVFP4, MXFP8 and BF16 checkpoint without GGUF conversion or additional target-weight
quantisation. The engine preserves model routing and evaluates all routed experts.

## Install and start

### Linux

The v0.9.0 Linux archive targets x86-64 NVIDIA SM86. Install it for the current user:

```sh
curl -fsSL https://github.com/Betelgeuse-AI/Betelgeuse/releases/download/v0.9.0/install.sh -o install.sh
sh install.sh
export PATH="$HOME/.local/opt/betelgeuse/bin:$PATH"
```

Download Inkling 2 Mini and start a chat:

```sh
betelgeuse pull inkling-2-mini
betelgeuse run inkling-2-mini
```

`betelgeuse pull` also fetches the acceleration stack automatically (routing oracle,
MLA latent projection, low-bit DSpark drafter). The Hugging Face repositories are:

- Target checkpoint: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- Routing oracle: [Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle)
- MLA latent projection: [Betelgeuse-AI/Inkling-2-Mini-MLA](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-MLA)
- Low-bit DSpark drafter: [Betelgeuse-AI/Inkling-2-Mini-DSpark](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-DSpark)

To start the OpenAI-compatible server and embedded dashboard:

```sh
betelgeuse serve inkling-2-mini
```

The server listens on `http://127.0.0.1:8080`; the dashboard is at `http://127.0.0.1:8080/betelgeuse`.
For direct use, the binaries are `bel-server` and `bel-cli`.

### Windows

The v0.9.0 Windows CUDA packages are standard GGUF builds. Native Inkling safetensors execution is
not included in the Windows build. Install from PowerShell without administrator rights:

```powershell
Invoke-WebRequest https://github.com/Betelgeuse-AI/Betelgeuse/releases/download/v0.9.0/install.ps1 `
  -OutFile "$env:TEMP\betelgeuse-install.ps1"
powershell -ExecutionPolicy Bypass -File "$env:TEMP\betelgeuse-install.ps1"
```

The installer selects a compatible CUDA package automatically, or choose CUDA 12/13 with
`--backend cuda12` or `--backend cuda13`. The packages include required CUDA runtime DLLs; an NVIDIA
display driver is still required. See [installation](docs/installation.md) for overrides and
checksums.

For a GGUF model already on disk, start the packaged server from PowerShell:

```powershell
& "$env:LOCALAPPDATA\Programs\Betelgeuse\bin\bel-server.exe" `
  -m C:\Models\model.gguf -c 8192 --host 127.0.0.1 --port 8080
```

## Supported models and hardware

| Build | Model formats | Validation |
| --- | --- | --- |
| Linux x86-64, CUDA 13, SM86 | Native Inkling safetensors and GGUF | Native Inkling validated on RTX 3060 12 GB; GGUF build included |
| Windows x86-64, CUDA 12/13 | GGUF | Native MSVC/NVCC compile and package checks; runtime GPU validation depends on user hardware |

The primary native Inkling target is an NVIDIA Ampere SM86 GPU, 16 GB system RAM, and an AVX2 CPU.
The CPU routing oracle has the best performance with AVX-VNNI. Windows support in this release is
for GGUF; the native Inkling engine and Oracle are Linux-only. Other model/backend combinations
must be checked independently. Do not assume an upstream llama.cpp model is supported just because
it can be loaded by a GGUF build.

## Performance

The v0.8.0 figures below are the complete validated release measurements. Hardware: Linux x86-64,
RTX 3060 12 GB, Intel Core i5-12400 and 16 GB single-channel DDR4. Decode was greedy and
non-speculative.

### v0.8.0 historical results

| Workload | Oracle enabled | Oracle disabled |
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

| Prompt/startup measurement | Oracle enabled | Oracle disabled |
| --- | ---: | ---: |
| Server ready | 36.4 s | 39.6 s |
| Cold uncached 16K prefill | 949.4 tok/s | 833.6 tok/s |
| Cold first request, including arena setup | 33.2 s | 32.9 s |
| Warm uncached 16K prefill | 1,244.8 tok/s | 1,246.9 tok/s |
| Peak process RSS | 13,086.7 MiB | 13,137.2 MiB |
| Peak GPU memory | 11,832 MiB | 11,832 MiB |

Full v0.8.0 results and output hashes are in the
[validation report](tools/inkling2/benchmarks/v0.8.0-release-validation/RESULTS.md).

### v0.9.0 spot check

| Configuration | Generation speed |
| --- | ---: |
| v0.8.0 Oracle | 48.42 tok/s |
| v0.9.0 Oracle | 49.11 tok/s |

Hardware: RTX 3060 12 GB. Build: Release, CUDA 13.3, SM86, FlashAttention, CUDA graphs and native
CPU tuning. The v0.9.0 result is one 512-token rate-limiter task. The complete benchmark suite and
16K test have not been rerun, so this spot check is not a full performance regression analysis.

## GUI and terminal monitor

Start `bel-server` and open `/betelgeuse` on the same host. The `bel-monitor` program connects to a
running server and displays live telemetry without loading another model:

```sh
bel-monitor
```

On a default Windows install:

```powershell
& "$env:LOCALAPPDATA\Programs\Betelgeuse\bin\bel-monitor.exe"
```

### Interface preview

<p align="center"><img src="assets/betelgeuse-dashboard-preview.png" alt="Betelgeuse web dashboard with decode, prefill, GPU, VRAM, host RAM and PCIe telemetry" width="1100"></p>

<p align="center"><img src="assets/betelgeuse-monitor-preview.png" alt="Betelgeuse terminal monitor with decode, prefill, GPU, VRAM, host RAM and PCIe telemetry" width="1100"></p>

<sub>These previews use illustrative demo telemetry from the supplied interface references. Their sample values are not benchmark results.</sub>

The monitor finds Betelgeuse servers started by the current user. Use `--url URL` only to select a
remote or otherwise undiscovered endpoint.

See [GUI and TUI](docs/gui-tui.md) for remote connections, API keys and controls.

## Documentation

- [Installation and model downloads](docs/installation.md)
- [MLA and sparse latent attention](docs/mla.md)
- [ngram-mod speculative decoding](docs/ngram-mod.md)
- [Oracle configuration and benchmarks](docs/oracle.md)
- [Dashboard and terminal monitor](docs/gui-tui.md)
- [Full engine guide and environment settings](docs/betelgeuse.md)

## Limitations

- MLA/CISA is experimental. The documented 262K profile uses six latent visits and two native
  attention visits; its historical retrieval result was 5/5 at 25.6 tok/s. It does not meet the
  45-50 tok/s goal. Other ranks, bases and sparse modes are not interchangeable with its cache.
- Native Inkling is validated on Linux CUDA SM86. Windows packages in this release support GGUF;
  native Inkling, Oracle and its safetensors checkpoint path are not enabled there.
- Oracle and ngram-mod are optional startup choices. Speculative methods cannot be combined.
- Direct Inkling server mode does not support tool-call or structured-output sampling requests.
- Image input and a CPU-resident image projector are not included.
- The old DeepSeek-V4.1-Flash and Alpha-Orionis-XS model bundles are deprecated and unvalidated.
- The complete v0.9.0 performance suite and 16K test have not been rerun.

## Release and compatibility notes

Betelgeuse v0.9.0 adds native ngram-mod, live telemetry, the embedded dashboard, `bel-monitor`,
Hugging Face repository/revision resolution fixes, and CUDA 12/13 Windows GGUF packages where
release CI passes. See [release notes](RELEASE_NOTES-0.9.0.md) and the detailed documentation above.

v0.7-era DeepSeek-V4.1-Flash (1017) and Alpha-Orionis-XS model integrations are deprecated. Their
bundles, flags and memory settings are not supported by v0.9.0. The llama.cpp C API and standard GGUF
path remain available; compatibility of individual community GGUF models is not guaranteed.

## License

Betelgeuse and llama.cpp are distributed under the MIT License. See [LICENSE](LICENSE),
[AUTHORS](AUTHORS), and the third-party notices included with each release archive. The native
Inkling components retain the provenance and notices in `tools/inkling2/LICENSE.Strata` and
`tools/inkling2/CONTRIBUTING.md`.

## Star history

[![Star history chart](https://api.star-history.com/svg?repos=Betelgeuse-AI/Betelgeuse&type=Date)](https://star-history.com/#Betelgeuse-AI/Betelgeuse&Date)
