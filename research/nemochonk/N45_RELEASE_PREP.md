# N45 release handoff - NemoChonk Nano 95B-A7B

Base `76d19071a98ac349e29638f2a155942627a23293`. Linux SM86, RTX 3060 12 GiB, i5-12400, 16 GiB single-channel DDR4, Foxin NVMe. The release agent owns tagging and publication. This file is not a general release approval.

## Reproduction

- [Build and quantisation commands](../../docs/guides/nemochonk.md) and [ordinary and optional DFlash2 launches](../../README.md#models). For the clean build use a fresh checkout and the matching Glimmer BasinKV dependency at `b57cbb9`. Do not build from the unrelated dirty tree. Validation used a clean source snapshot and reused 76 unchanged SM86 CUDA template objects from `build-nemo` after comparing compiler commands (normalised roots and product version). Ccache enabled. No scratch binaries belong in a release.
- Work area `~/bench/n45-astra` outside git: `alloc`, `recipe`, `base.rules`, `map.gguf`, checksums, conversion, validation and watchdog logs. Do not distribute. The canonical source and DFlash2 safetensors were preserved. The cancelled transfer was not used in any tensor. No native Continuum or expert checkpoint was modified. Both GPU locks and `MemoryMax=14G MemorySwapMax=0` applied. Quota monitoring is independent of Helium. A timed-out quota read stopped the first assembly; manual recheck succeeded before reassembly.
- Local calibration: one 1,024-token chunk from archived structured-output generations, not the original GSQ teacher dataset. For the local commands use `CALIB=$HOME/bench/n45-astra/teacher.txt`. No private calibration material is in git. The pre-fix collector produced a `prefill_stage.` prefix. We removed it from the 56 full-size expert entries without remapping IDs, kept sums and counts and omitted derived statistics. Local `map.gguf` SHA-256 `b8ce958e2137dd7f945316b1c64dcfbbb7c80b35a33323006f4e056102038a3e`. Rebuilt `llama-imatrix` now strips that prefix directly; eight slice expert tensors had the expected canonical names and 5,120 observations each at 512 tokens. The original 56 tensors had 10,240 each; 266-486 of 512 experts observed per layer (mean 367). Unseen experts receive unit weights. The 16 missing indexer entries retain the assigned BF16/F32 types.

## What the allocation does and does not reproduce

[Model card and allocation](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/e91443894077fb5c48c426c242fe05e277bf9137) describe model-generated calibration and the released MXFP4 teacher. [GSQ paper](https://arxiv.org/abs/2604.18556) and [implementation](https://github.com/IST-DASLab/GSQ/tree/03fc16484c369e3127225615d5e03e8d3a6043e3) describe calibration-based initialisation, annealed Gumbel-Softmax assignment and scale learning, then hard projection. [RCO paper](https://arxiv.org/abs/2605.00649) and [implementation](https://github.com/IST-DASLab/RCO/tree/9a1e09c07d468109cbe60a1b87d5036034a79d10) optimise choices over a candidate database under a global cost constraint. The public generic recipes are not a Nano-specific IQ training run. No published importance matrix, fitted candidate database, exact teacher samples or Nano-specific training configuration was found with the allocation. We reused the final RCO choices, not the optimiser or GSQ learned codes. Numerical or task equivalence to the authors' checkpoint is unknown.

The supplied IQ2_XXS allocation selects 273 projections (56 routed, 56 shared, 160 recurrent and the independent IQ3_S head). It preserves BF16 embeddings, F32 routers and the stated attention, latent, norm and dense exceptions. Across 1,048 tensors: F32 598, BF16 97, Q8_0 80, IQ1_M 12, IQ1_S 4, IQ2_XXS 30, IQ2_XS 28, IQ2_S 23, IQ3_S 108 and IQ3_XXS 68. The IQ2_S edition is a different 34,051,706,464-byte file. The authors' IQ2_XXS is 28,141,301,344 bytes, SHA-256 `b989bc6f1353aae89e4678e8c46031fb3d699c4a245674e8d875a4c1f46b7906` per remote metadata only.

The two-pass local conversion preserved fixed tensors and used stock chunked `llama-quantize --allow-requantize` for non-IQ2-routed conversions. The separate offline SM86 encoder handled 18 IQ2_XXS, 18 IQ2_XS and 7 IQ2_S routed tensors using existing 256-weight ggml blocks (66/74/82 bytes), signs and codebooks. No custom inference format. Mean per-expert activation-weighted relative RMSE against MXFP4 for experts 0, 127, 293 and 511, first 128 rows each: `blk.3.up` XXS 0.29875 CPU vs 0.28567 CUDA; `blk.10.down` XS 0.13310 vs 0.10730 with the 5% floor; `blk.12.up` S 0.23887 vs 0.22915. These are small reconstruction probes, not downstream quality scores. The small and repetitive calibration set is a quality limitation.

## Checksums in ~/Models

- `NemoChonk-Nano-95B-A7B.gguf` 58,024,733,856 bytes: `69025ff102c017183f6b3627eff73fc70a0d262df9856b28efe99f96dc13f5ee` (existing local sidecar, not rehashed).
- `NemoChonk-Nano-95B-A7B-DFlash2/model.safetensors`: `7c0a4ac72bc969c3dcef2f78ad68e23997580f71423c361c5f7cb50af8c071e1`.
- `NemoChonk-Nano-95B-A7B-DFlash2-Q4_K.gguf`: `4a9347331f4d6190d27869808402d6353c535103faec10c7e599483ed1d6106b`. Q4_K matrices, Q8_0 selector codebooks; 559.38 MiB tensor payload. This is not N39's differently sized Q4_K draft. No draft in ordinary runs.

- `NemoChonk-Nano-95B-A7B-RCO-IQ2_XXS-local.gguf` 28,141,301,088 bytes: `b336b0b4dec969e1bcb53b7b3891fe3ce6c04d2b5093ef03f67e0a591a2f9136`. The full file passed 1,048/1,048 type, shape and byte-size checks. BPW 2.24704 without embeddings, 2.36339 overall. Sampled reconstruction cosine (up to 16 rows per changed tensor) versus native: IQ1_M .66127, IQ1_S .77235, IQ2_XXS .93321, IQ2_XS .94894, IQ2_S .96642, IQ3_XXS .98133, IQ3_S .99021, Q8_0 .99999. In particular IQ1 errors are substantial. Do not infer GSQ-level accuracy or downstream task performance from the file size or these probes.

## Integration and N44 closure

- Validated engine `e9be2e1d7` includes `23dd6a375` (native runahead), `787ffb9e4` (N39 multi-token BasinKV CUDA dispatch needed by quantised prefill) and `47ab37b82` (imatrix). The clean binary initially rejected eight-token `nemo_basinkv_mqa_zc` graphs. Only the matching multi-token registration lines were taken from the shared N39/N09 CUDA file. N09 INT8 and Glimmer edits remain uncommitted.
- Authoritative top ten unchanged. A separate victim pool per existing layout uses actual up/down strides, aligned raw GGUF reads, packed H2D, D2H eviction and single-pass decode. Upstream IQ matmul and indexed kernels run the dense trunk, shared and routed projections and head. No full-matrix FP16 expansion on invocation. Native sidecars, NB35-specific grouped kernels, speculative runahead and CPU placement are not used for IQ. CUDA graph capture is not guaranteed. Do not enable native layer-major prefill. Keep the small microbatch: a singleton layout may not have room for a wide expert union.
- Eight-layer slice from actual CPU-encoded rows: all-GPU vs 896 MiB GPU cache + 2,048 MiB host, 96 predicted outputs; 95 streamed token IDs matched exactly (digest prefix `1fbda89c06de936e`); 1,379 host hits and 3,346 O_DIRECT reads. Slice rates are excluded.
- N44 owner-supplied structured baseline 15.76 vs 16.72 tok/s at margin 0.10, matching digest, 4,692 submissions, 463 ready, 3,283 inflight and 945 wasted. N45 matched 96/96 streamed IDs (`af209d117606a799`), 2,723 submissions, 552 ready, 1,770 inflight, 400 wasted, one unaccounted at teardown. Test used N43 NB35, neutral fit, 6,144 MiB host and 5,376 MiB GPU, concurrent conversion; not a speed comparison. `BEL_NEMO_RA=1 BEL_NEMO_RA_MARGIN=0.10` is opt-in only. Isolated CPU expert parity around 1e-6 did not fix live divergence. Keep CPU offload off. `~/bench/n45-astra/n44-cpu-and-probes.patch` is a local WIP against `23dd6a375` (checked with `git apply --check`); not part of production.

## Ordinary generation

Final tested engine plus conversion tooling: `a770a07e3e5f08568ae2477630c1fea883cc93ef`. The handoff documentation is a separate commit. Use `git rev-parse origin/main` after fetching to identify the final documentation tip. `best` used the README 10,240 MiB host and 8,960 MiB GPU cache, 4,096 capacity, ubatch 16. The local harness `~/bench/n45-astra/live.py` used the four `scripts/nemochonk/n24_bench.py` short prompts in the order below, high reasoning, temperature zero, seed 42, ignore EOS, no prompt reuse, ordinary SSE, 160 IDs per request. Only structured 1 is an empty-expert-cache cold start. Repeat does not mean restored prompt. Decode = 159 / (last - first); late = 80 / (last - token 80); p10 = inclusive rolling 16-interval rate; wall = 160 / HTTP duration including prefill. NVMe device-wide sectors during decode only. PP uses actual server prompt count and time. Digest prefixes cover the streamed IDs. No use of future routing, resident-only throughput or speculative tokens.

| Request | Prompt | Decode | Late | p10 | Wall | SSD MB/token | PP/s | ID digest |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| structured 1 | 68 | 30.57 | 32.11 | 26.43 | 14.42 | 27.47 | 11.56 | 85d1a8ade327de2c |
| structured 2 | 68 | 52.57 | 52.47 | 51.65 | 36.45 | 0.60 | 50.08 | 85d1a8ade327de2c |
| code 1 | 53 | 42.34 | 48.27 | 36.70 | 29.36 | 9.11 | 31.34 | b0ee36730c521fb3 |
| code 2 | 53 | 54.06 | 56.30 | 51.18 | 39.97 | 0.35 | 50.03 | b0ee36730c521fb3 |
| reasoning 1 | 106 | 42.96 | 42.70 | 40.62 | 23.27 | 7.40 | 33.41 | ae7aadb46a3f4e18 |
| reasoning 2 | 106 | 52.43 | 53.02 | 51.35 | 31.19 | 0.42 | 50.62 | ae7aadb46a3f4e18 |
| prose 1 | 59 | 46.96 | 46.33 | 44.42 | 31.78 | 4.05 | 35.84 | 9f41b5d6e6838be4 |
| prose 2 | 59 | 53.56 | 53.57 | 52.11 | 38.71 | 0.37 | 50.79 | 9f41b5d6e6838be4 |

Peak cgroup memory 11,417 MiB (includes file cache), sampled total VRAM 11,441 MiB, zero scope swap. Allow extra headroom on a busy machine. The 50 tok/s milestone is workload- and cache-dependent, not a cold or general guarantee. Short prefill missed the target. These are short output checks, not a quality certification.

The separate profiled 9,216/7,424 MiB host/GPU, ubatch 8 run (`ordinary`) measured structured 29.76 then 48.63 tok/s, code 40.61, reasoning 39.55 and prose 42.11. Peak 11,905 MiB cgroup and 9,901 MiB VRAM. Across **all** 1,151 single-token graph steps including prompt evaluation the profile recorded 85.57% GPU hits, 10.10% host hits, 65.42 MB H2D and 19.94 MB aligned direct reads per step (logical packed payload and I/O, not a PCIe bus analyser). 41,903 victim saves. Most selections hit but there was still real SSD demand. This run is not the higher-budget table above.

## DFlash2 and context gates

After ordinary generation, `draft` used the exact diagnostic configuration in README. Structured 160 greedy tokens, 29.41 tok/s streamed, 31.75 late, 13.53 tok/s wall including prompt, 36.73 physical SSD MB/token. 88 of 268 proposed tokens accepted over 67 width-four rounds (1.31 accepted/active verification, plus three width-zero fallbacks). Controller timing `draft_ms=5.26 rem_ms=72.07`; remainder is not an isolated verifier kernel measurement. ID digest `1871a72d1b3178a0` differs from ordinary `85d1a8ade327de2c` at zero-based token 142. **Do not enable or advertise speculative correctness.** No stochastic parity test. No new Q3_K/Q2_K draft, ZipVerify or adaptive speed claim.

4K capacity only. No populated 4K/32K/128K measurements, no long prefill or Continuum restore claim. Preserve native checkpoints and never cross-restore. Validate a new identity-matched checkpoint, GDP, sparse attention, Lightning Indexer, BasinKV and greedy parity before expanding support. External Strata results are not Betelgeuse measurements.

## Release agent checklist

- Fetch `origin/main`, use a clean snapshot and check for changes after this handoff. Do not package local experimental edits. Build the normal Linux x86-64 SM86 products, including `bel-cli`, `bel-server` and `bel-inkling2`, with ccache and the pinned dependency. N45 tested the server and conversion tools, not all packaged products.
- Verify local target SHA and architecture, launch one slot with the ordinary README profile, monitor headroom and compare the structured digest. Leave draft and CPU offload disabled. Do not present the official checkpoint as independently tested. Require separate quality and long-context sign-off.
- Preserve LICENSE, AUTHORS, Strata and Inkling notices. Include dependency notices and release checksums. Exclude weights, calibration, prompts, logs, traces, scratch builds and credentials. No release was tagged or published here.
- Defer broad root moves: versioned release notes are consumed by CI and Linux/Windows packaging, the converter imports depend on root-relative paths, and the roadmap has unrelated edits. Migrate consumers with compatibility wrappers in a separate tested change. No destructive cleanup performed.
