# Betelgeuse v0.10.1

v0.10.1 ships the qualified ordinary Qwen4 route-pipeline profile and the production Muse-Glimmer-1.5-30B packed CUDA SM86 backend (`FQ4_G256` / `MT12` / `ZipVerify` / `BasinKV` / DFlash-2 / SoloSpec) with first-class CLI flags, true reasoning disabling, Hugging Face GGUF packaging, and the redesigned `bel-monitor`.

## Highlights

### Muse-Glimmer-1.5-30B (packed CUDA SM86)

- **Bit-exact model release**: [Betelgeuse-AI/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF](https://huggingface.co/Betelgeuse-AI/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF) bundles the exact `FQ4_G256` target (zero target requantisation; verified SHA256 match between Modal conversion and local validated weights), DFlash-2 drafts (`mix`, `32223`, `43224`), SoloSpec F16 fallback adapter, Apache-2.0 `LICENSE`, Meta `USAGE_POLICY.md`, `NOTICE.SoloSpec`, and `SHA256SUMS`.
- **Production CLI interface** (`bel-server` and `bel-cli`): `--glimmer-mode base|da2|agent|solo` (plus `da` alternate controller), `--glimmer-draft PATH`, `--glimmer-solo PATH`, `--glimmer-basin 4|8`, `--glimmer-ngram` / `--no-glimmer-ngram`, and `--glimmer-trace` / `--no-glimmer-trace`. Explicit CLI flags override legacy `BEL_GLIMMER*` environment variables, validate incompatible combinations at startup, and handle paths containing spaces verbatim.
- **Recommended daily agentic profile**: `--glimmer-mode agent --glimmer-draft .../Muse-Glimmer-DFlash-mix.gguf` at `-c 262144` (INT8 BasinKV, split prefill/decode workspace, live continuation reuse).
- **True reasoning disabling**: `--reasoning off` (or per-request `"reasoning_effort": "none"` / `"chat_template_kwargs": {"enable_thinking": false}`) disables reasoning generation itself rather than hiding `reasoning_content`: rewrites `Reasoning strength` to `0.`, prefills `<|start|>assistant to=user<|message|>` on non-tool turns (2 tokens for `"17 + 25?"`, `reasoning_content: null`, 0 reasoning rounds), and removes `to=self` from tool/schema grammars.
- **Redesigned `bel-monitor`**: compact Betelgeuse obsidian/crimson/amber dashboard with live phase badge, uptime, context occupancy and BasinKV tier, 4x2 metric grid with sparklines (decode, prefill, VRAM headroom, host RAM, acceptance, commit/round, proposal/verify latency, cache reuse), hardware bars, lock-free polling during long prefills, resize handling, and optional non-blocking GitHub PR/issue tab (`gh`).
- **Stable release versioning**: `LLAMA_BUILD_IS_DEV` defaults to `OFF`; `bel-server`, `bel-cli`, and `bel-monitor` report `0.10.1` (not `-dev`).

### Qwen4-35B-A3B ordinary route-pipeline profile

- **Ordinary profile**: `scripts/qwen4/route-pipeline.sh ordinary` assembles the full measured configuration (VMM banks, 1000 permanent + 327 dynamic slots per ten-layer group, pinned backing, direct NVFP4 history, backend sampling, memory governor) behind one launch command.
- **Unified VMM expert addressing**: permanent and dynamic experts share one logical slot space per projection, removing the split-bank graph penalty while keeping elastic resize.
- **Elastic NVFP4 history**: direct GPU history grows by VMM mapping and migrates to host-backed storage past 32K cells, with authoritative cell-validity tracking.
- **SM86 kernels**: short IQ4_XS/Q4_K expert rows folded in single warps, half-warp Q6_K projections, fused HC post, compact decode slot submission with empty-fill bypass, paired NVFP4 unpack, and AVX2 sampling-candidate stores. All eight experts still contribute; no speculation, predictive routing, forced expert IDs or expert skipping is involved in the ordinary figures below.
- **Independent qualification**: six headless Pi coding tasks (Python implementation/debugging, Rust compilation and correction, C++ implementation, JavaScript changes, multi-file refactoring, JSONL tooling) all passed project tests and independent gold checks on the exact release code.

## Performance (reference system: RTX 3060 12 GB, Intel i5-12400, 16 GB DDR4)

### Muse-Glimmer-1.5-30B long-context validation (`FQ4_G256` / `MT12`)

Measured over live HTTP on `bel-server`. Populated counts below reflect actual filled tokens, not configured capacity alone.

| Populated tokens | Profile / capacity | Cold prefill (pp/s) | Repeat decode (tok/s) | Passkeys | Repeat cache | NVML used / free min | Peak RSS / avail min |
| ---: | --- | ---: | ---: | --- | --- | ---: | ---: |
| 32,768 | `agent` + `mix` (`-c 262144`) | 894.06 | 49.19 | 3/3 (15/50/85%) | Exact (`32,768`) | 11,731 / 179 MiB | 4,598.8 / 9,169.1 MiB |
| 131,072 | `agent` + `mix` (`-c 262144`) | 890.67 | 63.03 | 3/3 (15/50/85%) | Exact (`131,072`) | 11,731 / 179 MiB | 4,676.1 / 9,122.3 MiB |
| 261,120 | `agent` + `mix` (`-c 262144`) | 883.67 | 62.03 | see note | Exact (`261,120`) + cont. | 11,731 / 179 MiB | 4,676.1 / 9,122.3 MiB |
| 524,306 | `da2` + `mix` (`-c 1056768`) | 874.66 | 40.55 | 2/2 (12.5/37.5%) | Exact (`524,306`) | 11,599 / 311 MiB | 9,569.6 / 4,197.8 MiB |
| 1,048,576 | `da2` + `mix` (`-c 1056768`) | 858.47 (ext.) | 49.74 | 3/3 (12.5/37.5/85%) | Exact (`1,048,576`) | 11,599 / 311 MiB | 9,569.6 / 4,050.3 MiB |

Notes:
- At 1,048,576 populated tokens (extending the cached 524,306-token prefix by `+524,270` tokens in 611.69 s), all three passkeys (`724913`, `381642`, `905274`) were retrieved accurately with exact cached repeat (`328.22 ms`), `311 MiB` NVML free min, and `4,050.3 MiB` host RAM available min.
- Clean shutdown recovered GPU memory to `15 MiB` used / `11,895 MiB` free on every run.
- At 261,120 tokens, cold prefill (`295.50 s`), exact cached repeat (`66.28 ms`), and continuation reuse (`164.68 ms`) passed; the harness's second uncached 261K branch query hit its 300 s client timeout.
- Batch=1 vs batch>1 numerical drift disclosure remains in effect (`docs/glimmer-server.md`): do not assume universal speculative equivalence; use `--glimmer-mode base` for ordinary decoding.
- Peak predictable-code throughput (up to 158.69 tok/s cached) is distinct from real agentic throughput (approx. 60.17 tok/s weighted small Pi replay with agent mix; approx. 51.50 tok/s reasoning with agent mix; approx. 57.85 tok/s reasoning with agent 32223).
- Windows x86-64 CUDA 12.4 and 13.5 packages ship in this release (ordinary GGUF inference). The packed Muse Glimmer engine is Linux/SM86-only (its build requires Linux) and is not included in the Windows build; Windows GPU runtime validation is pending owner hardware testing (CI runners have no supported GPU).

### Qwen4-35B-A3B weighted ordinary decode (no speculation)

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

## Contributor credits

Merged pull requests included in this release:

- @thewittyrobin - #50 FWHT null-tensor guards; #51 MUL_MAT_ID ne2==1 shortcut fix (3D LoRA decode corruption); #53 probabilistic MTP rejection sampling on qwen4exp.
- @onceamore - #30 QSA host stream sync before staging-buffer reuse; #46 skip prompt checkpoints when sequence state I/O is unsupported; #47 direct greedy sampler for pure-greedy configs.
- @zyxciss - #36 elastic GPU NVFP4 history and 512K memory architecture; #15/#16 Betelgeuse v0.9.0 line and AI-attribution policy.
- @Finn1510 - #28 installation documentation update for v0.10.0.
- @Dhruvgera - #8 standalone Inkling2 engine on Windows; #9 Inkling2 local Chat Completions API with tool calling.

Upstream and third-party credit: llama.cpp / ggml-org and the ggml contributors (core engine and CUDA backend lineage); BasinKV by zellige-ai (pinned b57cbb9e32d259c71356d2ab4ae47db08f2a8854, Apache-2.0, bundled LICENSE.BasinKV); DFlash-2 and SoloSpec sources as cited in `tools/server/glimmer/` and the model repository notices; Strata/baptisterajaut for the native Inkling engine provenance (`tools/inkling2/LICENSE.Strata`).

## Known limitations

- **Recurrent replay defect (open)**: after attention suffix removal plus recurrent-state restoration, replayed continuations can diverge from fresh evaluation (reproducer: max logit difference 6.29, different top-1). The divergence is masked by diagnostic eval callbacks and depends on graph shape/liveness; it is not fixed in this release. Prefix-cache truncation/restoration sequences may therefore produce wrong continuations. Do not treat this build as fully correctness-qualified for long-running agent sessions that rely on partial truncate-and-restore.
- Direct-to-host migration parity and bank shrink/restore fixtures from the research line are included as tests, but the migration suite was not re-run after the final kernel changes.
- Windows packages are GGUF-only; the native Inkling engine remains Linux-only. Tier-2 architectures are compile-only.
- Tier-1 (8 GiB conditional) expert backing retains about 70% of pinned decode throughput on agentic workloads.

## Upgrading

Installers preserve models/config. Pin with `--version 0.10.1`:
`curl -fsSL https://github.com/Betelgeuse-AI/Betelgeuse/releases/download/v0.10.1/install.sh -o install.sh && sh install.sh`
