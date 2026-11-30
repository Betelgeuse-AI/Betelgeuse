# Betelgeuse v0.9.0 (draft candidate)

This release candidate is not public. The v0.8.0 validated Linux SM86 profile remains the
performance reference until the final release review.

## Changes

- Fixes #10: resolve Hugging Face repositories to pinned snapshot commits, support nested files and
  revisions, discover sharded checkpoints, and pass optional authentication to model downloads.
- Add the embedded Betelgeuse dashboard and `bel-monitor`, both backed by the same live telemetry
  endpoint. Speculative method selection is saved for the next server launch and requires restart.
- Add optional `ngram-mod` to the native Inkling server and standard GGUF speculative decoding.
  Native Inkling proposals use exact target verification. It is disabled by default and cannot be
  combined with another speculative method.
- Add modular Linux CUDA 13 build, test, package and draft-release workflows. The Linux archive
  targets x86-64 SM86 and includes required redistributable CUDA runtime libraries, notices,
  installer scripts, manifests and checksums. The host NVIDIA driver is still required.
- Add checksum-verifying Linux and Windows installers. An installer does not need Python or a
  compiler; the optional `betelgeuse` helper uses Python 3 when invoked.

## Validation

- CUDA 13.3 Release build completed on Linux x86-64 with `GGML_CUDA_ARCHITECTURES=86`,
  `CMAKE_CUDA_ARCHITECTURES=86`, CUDA FlashAttention and CUDA graph support enabled.
- Focused parser and native ngram tests pass. Hugging Face CLI tests cover public and authenticated
  pulls, nested resources, pinned revisions and sharded checkpoint discovery.
- A short 4K bel-server ngram-mod + dense MLA test produced the same greedy output as ordinary
  decoding. This does not establish long-context ngram-mod behavior.
- The release-profile build also completed a short ordinary Chat Completions smoke through
  bel-server on the RTX 3060. A 47-token completion measured 48.78 tok/s after the one-time phase
  transition. This single request is a smoke check, not a replacement for the v0.8.0 workload set.
- A matched v0.8.0 rate-limiter prompt generated 512 tokens through the CUDA 13 candidate at
  49.11 tok/s with the CPU oracle enabled, compared with 48.42 tok/s in the v0.8.0 result. This is
  one spot check; the complete five-workload suite and 16K test were not rerun.
- v0.8.0 performance figures in the README are historical measurements. The candidate keeps the
  same release optimization flags and does not change inference kernels, but a full performance
  revalidation has not been run for v0.9.0.

## Support status and limitations

- Runtime validated: Linux x86-64, NVIDIA SM86, CUDA 13.3, driver 610.43.02.
- Compile tested on this host: native Inkling, GGUF server and CLI, monitor, and benchmark binary.
- Windows CUDA is not yet a supported release target. A native MSVC/NVCC build probe is provided;
  the shared MoE runtime still depends on Linux `io_uring` and POSIX file APIs. No Windows archive is
  generated unless a full native build succeeds and is separately validated.
- CPU-only, Metal, HIP, Vulkan and SYCL product archives are not included in this candidate.
- Native Inkling image input and the CPU-resident image projector are not implemented. Direct
  Inkling mode rejects tool-call/structured-output requests whose sampling controls it cannot
  enforce.
- The native ngram-mod 16 MiB cache resets for each request. Long-context quality and speed have not
  been established. Sparse CISA and DSpark are not enabled alongside it.
- No model weights are bundled. No populated 262K or 1M prefill was run for this release work.

## Manual artifact checks

The release package uses the schema-versioned `latest.json`, `install-manifest.txt`, backend feed,
and `SHA256SUMS.txt`. Installer selection is limited to archives present in that manifest; it does
not claim compatibility based on a successful compile alone.
