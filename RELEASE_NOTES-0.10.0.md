# Betelgeuse v0.10.0 | Beyond Inkling

Betelgeuse grows from an Inkling-only engine into a model-agnostic local inference engine: Qwen4 GGUF support with validated long-context BasinKV/NVFP4 execution, a production CLI (`betelgeuse models|pull|run|serve|launch`), a redesigned README and model catalogue, and a generalised release workflow. The validated SM86 inference paths are unchanged.

## Highlights

- **Qwen4-35B-A3B support** (GGUF): UD-IQ4_XS recommended; GSQ-RCO also runs.
- **BasinKV 512K**: host-backed NVFP4 KV (E2M1/E4M3) with Q4_0 indexer; 512K capacity validated at RTX 3060 12 GB (populated generation validated to 64K on the UD target).
- **Prefill recovery**: phase-aware streaming with `--prefill-min-tokens 4096 --prefill-ubatch 4096` reaches 2033 tok/s warm at 8K populated under 512K allocation (legacy: 2325 tok/s at 16K).
- **Sagittarius-A**: our Qwen4 DFlash2 draft checkpoint (MXFP4 GGUF) published at https://huggingface.co/Betelgeuse-AI/sagittarius-a — batched coding up to 195.3 tok/s vs 63.3 ordinary.
- **Production CLI**: typed configuration replacing BEL_* env defaults (`-ctk/-ctv nvfp4`, `--kv-host-mib`, `--kv-hot-mib`, `--kv-placement`, `--prefill-min-tokens`, `--prefill-ubatch`, `--spec-verify`, `--cuda-graph-min-free-mib`); legacy env vars still work with deprecation warnings (CLI > env > default). `--help` is sectioned; startup prints a `bel config:` summary.
- **Model-agnostic launcher**: `betelgeuse models|pull|run|serve|launch` with a central registry, VRAM auto-allocation, and `-dev` raw bel-server passthrough. Inkling sidecars (oracle/MLA/DSpark) download only for Inkling.
- **README redesign**: brand lockups (light/dark), localized READMEs (中文, 日本語, Deutsch, Français, Español, Português, Polski), model catalogue (`docs/models.md`), hardware and benchmarks docs.

## Breaking / behaviour changes

- **CLI configuration**: production options moved from `BEL_*`/`GSQ_*` env vars to typed CLI flags (table above and in `bel-server --help`). Env vars remain supported with deprecation warnings; explicit CLI values always win.
- **DFlash2 draft KV default**: BF16 when `-ctkd/-ctvd` are not set explicitly (previously F16 default in the generic draft path).
- **Qwen4 BasinKV launches**: `-ctk nvfp4 -ctv nvfp4` is the public form (host budget auto-sized when `--kv-host-mib` is unset). Mixed K/V cache types are now rejected explicitly instead of failing obscurely. The legacy env combination (`-ctk q4_0` + `BEL_QSA_KV_FORMAT=nvfp4`) still works.
- **Prefill**: prompts below `--prefill-min-tokens` (default 512) do not enter phase streaming. The previously documented `BEL_PREFILL_MIN_TOKENS=32768` profile remains available via `--prefill-min-tokens 32768` (LONG-only behaviour).
- **IQ3_S dispatch**: few-row MMQ is blocked at ncols 2–6 (correctness guard; UP tensor corruption found vs CPU reference). Shipped threshold behaviour for ncols=1 and ≥7 is unchanged in the validated profiles.

## Compatibility matrix

| Target | Status |
| --- | --- |
| Linux x86-64 CUDA 13 SM86 (Tier 1) | Runtime-validated (RTX 3060) |
| Windows x86-64 CUDA 12 SM86 (Tier 1) | Compile/package/smoke-validated in CI (stub driver; no GPU inference claim) |
| Windows x86-64 CUDA 13 SM86 (Tier 1) | Compile/package/smoke-validated in CI |
| Linux SM75/SM80/SM89/SM90/SM100/SM120 (Tier 2) | Compile-only CI jobs; not published in this release, not runtime-validated |
| macOS / Vulkan / SYCL / CPU | Generic GGUF path via upstream backends; Betelgeuse accelerations NVIDIA-validated only |

## Performance (reference system: RTX 3060 12 GB, i5-12400, 16 GB DDR4)

| Workload | Result |
| --- | --- |
| Qwen4 prefill @16K (legacy) | 2325 tok/s |
| Qwen4 prefill @8K (BasinKV 512K, warm) | 2033 tok/s |
| Qwen4 ordinary decode | 69.1 tok/s |
| Qwen4 batched DFlash2 coding | 195.3 tok/s peak (~190 sustained) |
| Qwen4 BasinKV decode @8K populated | 128.9 tok/s (clean run) |
| Inkling 2 Mini native (oracle) | 48.4 tok/s median (v0.8.0 suite) |

## Merged pull requests

- #8 inkling2: support the standalone CUDA engine on Windows — @Dhruvgera
- #9 inkling2: add a local Chat Completions API with tool calling — @Dhruvgera
- #15 Feat/betelgeuse v0.9.0 — @zyxciss
- #16 Fix publish GitHub Actions job — @zyxciss
- #17 ink2_oracle: AVX-512 VNNI dispatch — @voznyiarsen (integrated with attribution)
- #18 inkling2: allow INK2_NATIVE_GEMM on sm_70+ — @mstrent (integrated)
- #19 inkling2: CPU expert workers inside process affinity — @mstrent (integrated)
- #20 inkling2: --cache-ram for conversation cache without DSpark — @mstrent (integrated)
- #21 inkling2: vision cuBLAS handle before expert pools — @mstrent (integrated)
- #22 server: image input for the direct Inkling 2 engine — @mstrent (integrated)
- #23 inkling2: AVX2 int8 GEMV oracle without AVX-VNNI — @mstrent (integrated)
- #24 server/ui: dashboard recency + web UI link — @mstrent (integrated)
- #25 inkling2: release cached VMM chunks before graph instantiation — @mstrent (integrated)

Thank you to @Dhruvgera, @mstrent and @voznyiarsen for their contributions, and to the llama.cpp maintainers and upstreams noted below.

> Note on v0.9.0: the v0.9.0 GitHub release was reversed (deleted) after manual workflow re-runs exposed a publish-stage bug (the release was deleted before creation, which then failed on a missing token), so its assets are no longer downloadable. v0.10.0 supersedes it; the v0.9.0 tag remains in history for reference.

## Limitations

- 512K/1M are allocation capacities; populated long-context generation is validated to 64K (UD target). GSQ-RCO generation above 32K on the BasinKV LONG path currently degenerates — under investigation; the authentic GSQ PLE shard (shard 2) is also still pending upstream (UD PLE shard used locally).
- 1M BasinKV works only at expert cache 1024 MiB with a 6144 MiB host budget and swaps heavily on 16 GB machines.
- Batched DFlash2 verification (`--spec-verify batched`) is experimental and not bitwise-identical to sequential verification on every prompt.
- Windows packages are GGUF-only; the native Inkling engine remains Linux-only. Tier-2 architectures are compile-only in this release.

## Upgrading

Installers preserve models/config. Pin with `--version 0.10.0`:
`curl -fsSL https://github.com/Betelgeuse-AI/Betelgeuse/releases/download/v0.10.0/install.sh -o install.sh && sh install.sh`
