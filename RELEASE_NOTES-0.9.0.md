# Betelgeuse v0.9.0

Betelgeuse v0.9.0 consolidates the native Inkling runtime, Hugging Face download fixes, optional
speculative decoding, and live server monitoring. Linux CUDA 13.3 on SM86 remains the performance
reference. Windows CUDA archives are native MSVC/NVCC builds for GGUF; native Inkling safetensors
support is not included in those packages.

## Highlights

- Fixes #10: correct Hugging Face resource metadata, nested repository paths, revision pinning,
  checkpoint discovery, authentication and resumable downloads.
- Add native Inkling and GGUF `ngram-mod` speculative decoding with exact target verification. It is
  disabled by default and cannot run at the same time as another speculative method.
- Embed the Betelgeuse dashboard and shared live telemetry API in `bel-server`; add `bel-monitor`
  for an existing server.
- Enable native Inkling structured function/tool calls through the checkpoint chat template and
  OpenAI-compatible response parser.
- Include experimental native Inkling MLA and sparse latent attention controls. Use only the
  documented basis/rank/cache profile; other configurations remain experimental.
- Add CUDA 12 and CUDA 13 Windows x86-64 GGUF packages, built with native MSVC and NVCC. The packages
  include required redistributable runtime DLLs. These CI builds are compile-tested; GitHub-hosted
  runners do not provide supported GPU hardware for runtime validation.
- Provide Linux and Windows checksum-verifying installers, generated release manifests, platform
  update feeds and SHA-256 checksums.
- Keep the Linux CUDA 13.3 Release profile: SM86, FlashAttention, CUDA graphs and native CPU tuning.

## Performance validation

The full v0.8.0 results remain the last complete benchmark suite. On an RTX 3060 12 GB, a matched
512-token rate-limiter task measured 49.11 tok/s on the v0.9.0 Oracle profile versus 48.42 tok/s on
v0.8.0. This is one spot check only. The complete benchmark suite and 16K test were not rerun, so
this result is not a full regression analysis. See the [README](README.md#performance) and
[Oracle guide](docs/oracle.md) for context.

## Compatibility and limits

- Native Inkling safetensors and the CPU routing Oracle are runtime-validated on Linux CUDA SM86.
- Windows release binaries support GGUF and are compile-tested. Their runtime performance has not
  been measured on a Windows GPU. Native Inkling and Oracle are not enabled in those packages.
- The v0.8.0 262K mixed MLA profile remains a six-latent/two-native fallback at 25.6 tok/s. This is
  experimental and below the 45-50 tok/s goal. Other rank, precision, basis and sparse choices are
  not validated for long-context use.
- Native ngram-mod has a fixed 16 MiB cache. Long-context quality and speed have not been
  established. It is not compatible with sparse CISA or simultaneous DSpark, MTP, DFlash or another
  speculative method. Oracle is a separate expert-prefetch feature; combined performance has not
  been measured.
- DeepSeek-V4.1-Flash and Alpha-Orionis-XS configurations from earlier releases are deprecated and
  not revalidated.
- Image input/projector support is not included. Native Inkling tool arguments are not constrained
  by the sampler grammar; user JSON schema and GBNF constraints remain unsupported.
- No model weights are included in the release archives.

## Documentation

- [Installation](docs/installation.md)
- [MLA and sparse attention](docs/mla.md)
- [ngram-mod](docs/ngram-mod.md)
- [Oracle](docs/oracle.md)
- [GUI and TUI](docs/gui-tui.md)

## Acceleration stack on Hugging Face

The complete acceleration stack is downloadable without training or converting:

- Target checkpoint: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- Routing oracle: [Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle)
- MLA latent projection (262K rank-512 FP8): [Betelgeuse-AI/Inkling-2-Mini-MLA](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-MLA)
- Low-bit DSpark drafter: [Betelgeuse-AI/Inkling-2-Mini-DSpark](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-DSpark)

`betelgeuse pull` downloads and caches all of the above automatically. DSpark low-bit
INT8/INT4/W4A8 drafting is a runtime setting (`INK2_DRAFT_*`) applied to the single BF16
`mtp.safetensors`; it is not a separate weight file.
