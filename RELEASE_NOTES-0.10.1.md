# Betelgeuse v0.10.1

v0.10.1 ships the qualified ordinary Qwen4 route-pipeline profile: unified VMM expert addressing with permanent-plus-dynamic expert banks, elastic NVFP4 history with direct-to-host migration, and improved SM86 CUDA kernels. Ordinary (non-speculative) decode measures about 72 tok/s on the reference RTX 3060 12 GB system, independently reproduced on six genuine Pi coding tasks.

## Highlights

- **Ordinary profile**: `scripts/qwen4/route-pipeline.sh ordinary` assembles the full measured configuration (VMM banks, 1000 permanent + 327 dynamic slots per ten-layer group, pinned backing, direct NVFP4 history, backend sampling, memory governor) behind one launch command.
- **Unified VMM expert addressing**: permanent and dynamic experts share one logical slot space per projection, removing the split-bank graph penalty while keeping elastic resize.
- **Elastic NVFP4 history**: direct GPU history grows by VMM mapping and migrates to host-backed storage past 32K cells, with authoritative cell-validity tracking.
- **SM86 kernels**: short IQ4_XS/Q4_K expert rows folded in single warps, half-warp Q6_K projections, fused HC post, compact decode slot submission with empty-fill bypass, paired NVFP4 unpack, and AVX2 sampling-candidate stores. All eight experts still contribute; no speculation, predictive routing, forced expert IDs or expert skipping is involved in the ordinary figures below.
- **Independent qualification**: six headless Pi coding tasks (Python implementation/debugging, Rust compilation and correction, C++ implementation, JavaScript changes, multi-file refactoring, JSONL tooling) all passed project tests and independent gold checks on the exact release code.

## Performance (reference system: RTX 3060 12 GB, Intel i5-12400, 16 GB DDR4)

Weighted ordinary decode by populated context, without speculative decoding:

| Populated context | Weighted ordinary decode |
|---|---:|
| Genuine Pi workloads (6 tasks) | 71.97 tok/s |
| 4K | 72.14 tok/s |
| 8K | 68.91 tok/s |
| 16K | 64.16 tok/s |
| 32K direct | 57.49 tok/s |
| 64K host-backed | 38.85 tok/s |
| 128K host-backed | 31.26 tok/s |

Median/p10 32-token windows on the Pi workloads: 72.00 / 69.65 tok/s. Decode above 32K populated uses host-backed history and slows as indexer scoring and DMA gather grow with history; 262K/512K populated qualification has not been run.

## Known limitations

- **Recurrent replay defect (open)**: after attention suffix removal plus recurrent-state restoration, replayed continuations can diverge from fresh evaluation (reproducer: max logit difference 6.29, different top-1). The divergence is masked by diagnostic eval callbacks and depends on graph shape/liveness; it is not fixed in this release. Prefix-cache truncation/restoration sequences may therefore produce wrong continuations. Do not treat this build as fully correctness-qualified for long-running agent sessions that rely on partial truncate-and-restore.
- Direct-to-host migration parity and bank shrink/restore fixtures from the research line are included as tests, but the migration suite was not re-run after the final kernel changes.
- Windows packages are GGUF-only; the native Inkling engine remains Linux-only. Tier-2 architectures are compile-only.
- Tier-1 (8 GiB conditional) expert backing retains about 70% of pinned decode throughput on agentic workloads.

## Upgrading

Installers preserve models/config. Pin with `--version 0.10.1`:
`curl -fsSL https://github.com/Betelgeuse-AI/Betelgeuse/releases/download/v0.10.1/install.sh -o install.sh && sh install.sh`
