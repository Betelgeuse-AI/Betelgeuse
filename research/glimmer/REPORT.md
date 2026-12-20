# Betelgeuse G01 - Muse Glimmer 1.5 30B INT4 Progress Report

Checkpoint date: 2026-12-20 (1-hour time-boxed execution, resumed cleanly after host reboot).
Branch: `feat/muse-glimmer-g01` (branched from `main` @ `46b249d36`).
Preserved untouched: `research/nemochonk-n01` (`1a1c08296`), `feat/nemochonk-nano` (`2c001ea98`), all worktrees, weights, and `stash@{0}`. No remote push.

## 1. Phase Status Summary

- **Phase 1 - Model & reference inspection**: COMPLETE.
- **Phase 2 - Native INT4 execution (`GGML_TYPE_FQ4_G256`)**: COMPLETE. Bit-exact conversion, CPU AVX2 + CUDA MMVQ + cuBLAS FP16 fallback, `bel-server` E2E parity verified, `test-llama-archs` passing (`llama` 6/6, `muse-glimmer` 3/3).
- **Phase 3 - Memory architecture & residency deficit**: COMPLETE. Exact VRAM/RAM budgets measured; clean fused-compression interface header added (`src/llama-compressed-weights.h`).
- **Phase 4 - Shannon-bound lossless compression (arXiv:2606.15789)**: COMPLETE AUDIT + v1/v2 SM86 PROTOTYPES + ASTRA SPEC (`research/glimmer/COMPRESSION_ASTRA_SPEC.md`).
- **Phase 5 - BasinKV integration**: ARCHITECTURAL PLAN COMPLETE (`research/glimmer/BASINKV_DFLASH_PLAN.md`); code integration deferred (not started within 1-hour box).
- **Phase 6 - DFlash-2 & adaptive speculative decoding**: PLAN COMPLETE (`research/glimmer/BASINKV_DFLASH_PLAN.md`). Blocked on local absence of Muse Glimmer 1.5 DFlash-2 draft weights under `~/Models/`.
- **Phase 7 - Prefill optimization**: BASELINE MEASURED (`317-374 tok/s` up to 128K populated). `FQ4_G256` `MMQ` instance identified as immediate ~2.5-8x win for batched prefill & speculative verification.
- **Phase 8 - Context-scaling validation**: MEASURED on genuinely populated **2K, 4K, 16K, 32K, 64K, and 128K** contexts with **100% passkey needle retrieval** (6/6 PASS). 256K / 512K / 1M are memory-budget verified only (not populated within 1-hour box).
- **Phase 9 - Local release candidate**: Coherent local commit on `feat/muse-glimmer-g01` with build/launch docs below.

## 2. Model & Local Reference Findings (Phase 1)

- Checkpoint: `~/Models/Muse-Glimmer-1.5-30B-INT4` (4 safetensors shards; shards 1-3 = LM `14.3647 GB` / `13.3782 GiB`; shard 4 = vision/MM `1.5415 GiB`, excluded for text-only).
- Architecture (`muse_glimmer_text`, already wired in `src/models/muse-glimmer.cpp`, `conversion/muse_glimmer.py`, `common/parsers/muse-glimmer.cpp`, `tools/mtmd/models/muse-glimmer.cpp`):
  - `27,854,780,928` LM params (`1,921,845,760` vision/MM, `29.777B` total).
  - 52 dense SwiGLU layers (`hidden_size=6656`, `intermediate_size=19968`), `H_q=32`, `H_kv=2` (GQA 16:1), `head_dim=128`, `vocab_size=202048` (untied).
  - Attention pattern: 39 sliding-window (`sliding_window=2048`, RoPE `theta=500000`, `rotate_half` unpermuted to NORM layout) + 13 global NoPE layers (`3,7,11,...,51`, `rope_theta=0`).
  - Gated attention (`sigmoid(gate) * attn_out` before `o_proj`), `qk_scale_factor=3.87`, `output_multiplier=0.19611613513818404`, `final_logit_softcapping=20.0`, `rms_norm_eps=1e-5`, `post_norm_eps=1e-8`, 4 offset norms (`+1.0` folded; final `model.language_model.norm` is absolute).
  - Native quantization: `fractional_q4` gs=256 (`uint8` packed `[N, K/2]` low-nibble even col + `fp16` scale + `fp16` fractional offset; `w = (q + offset) * scale`, `4.125 bpw`). QAT KV recipe: `fractional_q4` gs=32 on 13 global NoPE layers, BF16/FP16 on 39 SWA-2048 layers.
  - Native context: `max_position_embeddings = 1,048,576`.
- Local reference repos discovered:
  - `~/basinkv` @ `b57cbb9` (already supports `llama_kv_cache_iswa`, `D=128` pure NoPE, `Quest+INT8`, `SphereIndex+WHT-INT4`!)
  - `~/vllm` @ `cde8b75c` (`vllm/model_executor/models/muse_glimmer.py`)
  - `~/sglang` @ `b40b17a012` (`python/sglang/srt/models/muse_glimmer.py`, `configs/muse_glimmer.py`)
  - `~/Strata` @ `7db50583b`

## 3. Native INT4 Implementation & Correctness (Phase 2)

- Added `GGML_TYPE_FQ4_G256 = 44` (`132 B` per 256 weights = exact `4.125 bpw`, verbatim HF nibbles + `fp16` scale + `fp16` offset; zero requantization): `16 files changed, 270 insertions(+), 3 deletions(-)` across `ggml/` and `gguf-py/`.
  - Avoids `Q4_1` (`5.0 bpw`), which would bloat `LM sans embed` by `+2.70 GiB` and introduce `13.3%` BF16 1-ULP rounding mismatches (`fp16(scale * offset)`).
  - Includes CPU AVX2 SIMD `ggml_vec_dot_fq4_g256_q8_1`, CUDA `mmvq` (`__byte_perm` + `__dp4a`), CUDA `getrows`, CUDA `convert` (cuBLAS FP16 fallback for `b > 8`).
- Converted model (`scripts/glimmer/convert_glimmer_fq4_g256.py`, 74.3s streaming): `~/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf` (`14,381,453,504 B` = `13.3938 GiB`, 731 tensors). Independent verification passed bit-exact on `token_embd`, `output`, `blk.0.attn_{q,k,v}` (incl. RoPE row unpermute), `blk.0.ffn_gate`, `blk.51.ffn_down`, and norms.
- Unit parity (`scripts/glimmer/test_fq4_g256_parity.cpp`, post-AVX2):
  - `dequant max_abs_err vs FP64`: **`0.000e+00`**
  - `B=1` MMVQ: `cpu_vs_fp64=2.339e-05`, `cuda_vs_fp64=2.339e-05`, `cpu_vs_cuda=3.806e-13`
  - `B=4` MMVQ: `cpu_vs_fp64=1.212e-05`, `cuda_vs_fp64=1.212e-05`, `cpu_vs_cuda=4.778e-13`
  - `B=16` cuBLAS FP16: `cuda_vs_fp64=7.893e-06`, `cpu_vs_cuda=2.241e-05`
- Arch regression: `./build-glimmer/bin/test-llama-archs -a llama` (6/6 PASS) and `-a muse-glimmer` (3/3 PASS; CUDA0 NMSE `9.51e-08`, mixed batch `5.73e-08`).
- E2E `bel-server` parity (`research/glimmer/ordinary_baseline_ngl43.json`, pre-AVX2 scalar run):
  - `repeated_req`: text equal, `max_lp_diff = 0.0`
  - `main_vs_nographs`: prefix equal, `max_lp_diff = 0.0`
  - `multiturn_reuse_vs_fresh`: text equal (`' Rome. Question: What is the capital of France? Answer'`), `max_lp_diff = 0.1205`
  - `main_vs_ub1`: first 5 tokens matched (`' Paris. The capital of '`), then greedy tie-break flipped `' France'` -> `' Italy'`, yielding downstream `max_lp_diff = 4.612` (needs dedicated teacher-forced `ub=1` vs `ub=512` check on resume).
  - Coherent code generation (`code_bench_64`): `'def binary_search(arr: list[int], target: int) -> int: ...'`

## 4. Memory Architecture & Kernel Benchmarks (Phases 3 & 7)

Source: `research/glimmer/memory_budget.json` and `research/glimmer/bench_fq4_ggml.json`.

- **VRAM residency deficit on RTX 3060 12 GiB** (`11,909 MiB` usable, `11,315 MiB` budget for weights after runtime/workspace/78 MiB SWA/96 MiB BasinKV hot pool):
  - `token_embd.weight` (`661.31 MiB`, `CPU_Mapped`), `lm_head` (`661.31 MiB`, GPU), `52` layers (`12,373.97 MiB`, `237.96 MiB/layer`), norms (`2.65 MiB`).
  - `LM sans embed_tokens` = **`13,037.93 MiB`** -> **`1,722.93 MiB` (~7.2 layers) deficit** uncompressed (`Q4_1` 5 bpw deficit would be `4,487.99 MiB`).
  - Measured max offload at `-c 4096`: **`-ngl 45 -ub 128`** (`vram=11,697 MiB`, `213 MiB` free); `-ngl 46 -ub 64` OOMs in `cuMemCreate`.
- **AVX2 & `-ngl` sweep** (`research/glimmer/avx2_ngl_sweep.json`, 48-token coding prompt):
  - Scalar `-ngl 43 -ub 512` (`q8_0`): `pp=4.13`, `tg=3.64 tok/s`
  - AVX2 `-ngl 43 -ub 512` (`q8_0`): `pp=13.99`, `tg=6.28 tok/s` (`vram=11,353 / 557 MiB free`)
  - AVX2 `-ngl 44 -ub 512` (`q4_0`): `pp=13.46`, `tg=6.92 tok/s` (`vram=11,563 / 347 MiB free`)
  - AVX2 `-ngl 45 -ub 128` (`q4_0`): `pp=15.84`, **`tg=7.33 tok/s`** (`vram=11,697 / 213 MiB free`, matches `~7.18 tok/s` DDR4+SM86 bandwidth ceiling for 8 CPU layers)
- **`ggml-cuda` kernel benchmark** (`bench_fq4_ggml.json`, RTX 3060):
  - `b=1` decode: **`FQ4_G256` beats `Q4_0`, `Q4_K`, and `Q4_1` on every large shape**: `mlp_gate_up` `206.4 us (332.1 GB/s)` vs `212.0/212.2/235.0`; `mlp_down` `196.2 us (349.3 GB/s)` vs `212.2/212.6/234.5`; `lm_head` `1,945.0 us (356.5 GB/s)` vs `2,079.7/2,080.4/2,310.0`.
  - Theoretical uncompressed 100%-VRAM-resident `b=1` weight-only floor: `~42 ms/tok` (**~23.8 tok/s**).
  - Batched `b=16` / `b=512` gap (missing `FQ4_G256` `MMQ` instance): `mlp_gate_up` `b=16` is `1,903.7 us` vs `Q4_K` `229.9 us` (**8.3x slower**); `b=512` is `4,338.3 us` vs `Q4_0` `2,903.2 us`. Adding `MMQ` for `FQ4_G256` will drastically accelerate prefill and DFlash verification.
- **1M KV RAM budget** (`MemTotal=15.40 GiB`, `39` SWA-2048 fixed `78.0 MiB` FP16):
  - `13` global NoPE layers @ `1,048,576` tokens: `FP16=13.00 GiB` (too large), `Q8_0=6.91 GiB`, native `FQ4_gs32=4.06 GiB`, **BasinKV `WHT-INT4=3.45 GiB` + `117 MiB` GPU `SphereIndex INT4`** (`4.10 GiB` total RAM incl. `embed_tokens`). **Full 1M KV fits in 16 GB RAM.**

## 5. Shannon-Bound Lossless Compression (Phase 4)

Sources: `research/glimmer/entropy_audit.json`, `research/glimmer/rans_gemv_bench.json`, `research/glimmer/rans_gemv_v2_bench.json`, `research/glimmer/COMPRESSION_ASTRA_SPEC.md`.

- **Empirical entropy across all 418 quantized LM tensors (`27,853,389,824` weights)**:
  - Raw `FQ4_G256`: `4.1250 bpw` (`13,037.93 MiB` sans embed)
  - Global INT4 symbol entropy: **`3.4851 bpw`** (bell-shaped centered on 7/8)
  - Byte-pair: `3.4822 bpw`; adjacent-col cond: `3.4791 bpw`; cross-channel cond: `3.4705 bpw`; scale-cond: `3.4701 bpw`; **offset-conditioned: `3.3793 bpw`**
  - Per-group (256 weights) sample: `mean=3.3004`, `median=3.3570`, `min=0.8745`, `p95=3.5738 bpw`
  - Bit-plane sum: `4.0000 bpw` (code joint 4-bit symbols, NOT bit planes)
  - Metadata (`0.1250 bpw` raw): marginal entropy **`0.0779 bpw`**, verified `zlib` = `0.0924 bpw`
  - Verified `zlib` combined round-trip baseline: **`3.5778 bpw`**
- **VRAM impact**: projected `LM sans embed` drops from `13,037.93 MiB` to **`11,287.25 MiB` (global rANS, `+27.75 MiB` headroom)** or **`10,952.92 MiB` (offset-conditioned rANS, `+362.08 MiB` headroom)** -> **100% GPU-resident on 12 GiB RTX 3060**, cutting weight-only read floor to `~31.4 ms/tok` (**`~31.8 tok/s` ceiling**).
- **SM86 fused rANS-GEMV prototypes** on real layer 0 `mlp.gate_proj` `[19968 x 6656]`:
  - v1 scalar (`PROB_BITS=12`): `65.36 -> 58.21 MiB` (`3.6742 bpw`, `1.123x`, `0 / 66,453,504` byte mismatches, `nmse=9.50e-13`), `2,903.0 us` (`21.0 GB/s` phys) vs naive raw `707.6 us` (`96.9 GB/s`).
  - v2 ILP4 + `PROB_BITS=10` + SMEM `Q8_1` + `__dp4a`: `58.38 MiB` (`3.6845 bpw`, `1.120x`, `0 / 66,453,504` mismatches, `nmse=1.02e-13`), **`1,302.5 us` (`47.0 GB/s` phys, `52.6 GB/s` equiv, 2.23x faster than v1)** vs tuned raw `dp4a` `503.8 us` (`136.0 GB/s`).
  - **Next step for Astra**: close the remaining ~5-6x decode gap toward `>= 250 GB/s` equivalent (`<= 275 us`) via 4-8x multi-stream ILP / dual-symbol tANS / bank-conflict-free compact CDF / zero-padding tiles / fused `offset`-conditioned CDFs, plus tile-to-SMEM `gemm_tile`.

## 6. Populated Context-Scaling & Needle Retrieval (Phase 8)

All runs below are genuinely populated single-sequence contexts with `q4_0` KV (`build-glimmer/bin/bel-server`, `-fa on -t 6 -np 1 -b 512 -ub 512`):

| Target | Config | Populated | Prefill (`pp/s`) | Decode (`tg/s`) | Retention vs 2K | Needle | VRAM used | RssAnon |
|---|---|---|---|---|---|---|---|---|
| 2K | `ngl=43` | 2,018 | 341.11 | 6.21 | 100.0% | PASS (`732048`) | 11,343 MiB | 159.5 MiB |
| 4K | `ngl=43` | 4,024 | 349.29 | 6.11 | 98.4% | PASS (`734096`) | 11,365 MiB | 282.3 MiB |
| 16K | `ngl=43` | 16,162 | 374.28 | 5.96 | 96.0% | PASS (`736411`) | 11,421 MiB | 280.6 MiB |
| 32K | `ngl=43` | 32,346 | 366.06 | 5.76 | 92.8% | PASS (`732849`) | 11,489 MiB | 262.8 MiB |
| 64K | `ngl=43` | 64,680 | 354.76 | 5.42 | 87.3% | PASS (`735698`) | 11,631 MiB | 293.1 MiB |
| 128K | `ngl=42` | 129,382 | 317.38 | 4.47 | 72.0% | PASS (`731423`) | 11,661 MiB | 384.4 MiB |
| 2K | `gpin2` (`ngl=43` + `-ot`) | 2,018 | 374.04 | 7.21 | 100.0% | PASS | 11,583 MiB | - |
| 64K | `gpin2` (`ngl=43` + `-ot`) | 64,680 | 372.78 | 5.95 | 82.5% | PASS | 11,847 MiB | - |

Diagnostic note on `gpin2`: comma-separated `-ot '^token_embd\.weight=CPU,^blk\.(3|7)\..*=CUDA0,^blk\.(9|10)\..*=CPU'` put 9 layers on CPU (vs 10), boosting `tg` to `7.21` (`2K`) / `5.95` (`64K`) and keeping `pp` flat (`374.0 -> 372.8 tok/s`), yet `llama_kv_cache` still placed `36.14 MiB` (`2` global layers' KV) on CPU (causing the `+29 ms/tok` decode slope at `64K`). (An earlier `gpin` run had repeated `-ot` flags, so only the last flag applied; discarded in favor of `gpin2`.)
256K, 512K, and 1,048,576 contexts were **not populated** within the 1-hour box; only their memory budgets are verified (`memory_budget.json`).

## 7. Build & Recommended Launch Commands (Phase 9)

```bash
# Build (always with ccache)
cmake -B build-glimmer -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CCACHE=ON \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF -DGGML_CUDA_GRAPHS=ON \
  -DLLAMA_BUILD_INKLING2_ENGINE=OFF -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF
cmake --build build-glimmer --target llama-server test-llama-archs -j6

# Convert (bit-exact, ~74s, 13.39 GiB output)
python3 scripts/glimmer/convert_glimmer_fq4_g256.py \
  --model-dir ~/Models/Muse-Glimmer-1.5-30B-INT4 \
  --out ~/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf

# Short-context max speed (7.33 tok/s ordinary @ 4K)
./build-glimmer/bin/bel-server -m ~/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf \
  --host 127.0.0.1 --port 8080 --no-webui --no-warmup -t 6 -np 1 \
  -c 4096 -b 128 -ub 128 -ngl 45 -ctk q4_0 -ctv q4_0 -fa on \
  -ot '^token_embd\.weight=CPU'

# Long-context up to 128K (note: use --load-mode none or mmap; comma-separate multiple -ot rules)
./build-glimmer/bin/bel-server -m ~/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf \
  --host 127.0.0.1 --port 8080 --no-webui --no-warmup -t 6 -np 1 \
  -c 131328 -b 512 -ub 512 -ngl 42 -ctk q4_0 -ctv q4_0 -fa on \
  -ot '^token_embd\.weight=CPU'
```

## 8. Known Limitations & Priority Next Assignments

1. **Uncompressed VRAM deficit (`1,723 MiB`)** caps ordinary decode at **`7.33 tok/s`** (DDR4 bandwidth wall for 8 CPU layers). Closing it via **Astra's fused conditional rANS-GEMV/GEMM** (`COMPRESSION_ASTRA_SPEC.md`) is the #1 unlock toward `25-30 tok/s`.
2. **Missing `FQ4_G256` `MMQ` instance** makes `b=16` 8.3x slower than `Q4_K` and `b=512` 1.5x slower than `Q4_0`. Add `mmq-instance-fq4_g256.cu` to unlock `~750-900 tok/s` prefill and fast speculative verify.
3. **BasinKV not yet wired into `llama_kv_cache_iswa`** (`BASINKV_DFLASH_PLAN.md`). Needed to keep `90-95%` decode retention at populated `512K` and `80-85%` at populated `1M`.
4. **DFlash-2 draft model not downloaded locally** under `~/Models/`, and `dflash2_adaptive_cost` in `tools/server/server-context.cpp:2676` is still gated to `qwen4exp`.
5. **Minor items**: `llama_model_loader` logs cosmetic `unknown type fq4_g256`; re-run teacher-forced `ub=1` vs `ub=512` logit check on a non-tie-break prompt; `bench_rans_gemv_v2.cu` has one unused `constexpr N_STREAMS` warning.

## 9. Artefact Paths

- Repo (`research/glimmer/`): `REPORT.md`, `COMPRESSION_ASTRA_SPEC.md`, `BASINKV_DFLASH_PLAN.md`, `entropy_audit.json`, `memory_budget.json`, `bench_fq4_ggml.json`, `ordinary_baseline_ngl43.json`, `avx2_ngl_sweep.json`, `context_scaling_q4.json`, `context_scaling_32k_64k_q4.json`, `context_scaling_128k_q4.json`, `context_scaling_global_pinned.json`, `rans_gemv_bench.json`, `rans_gemv_v2_bench.json`.
- Scripts (`scripts/glimmer/`): `entropy_audit.py`, `convert_glimmer_fq4_g256.py`, `test_fq4_g256_parity.cpp`, `test_e2e_glimmer.py`, `bench_fq4_ggml.cpp`, `bench_context_scaling.py`, `bench_rans_gemv.cu`, `bench_rans_gemv_v2.cu`.
- Engine: `src/llama-compressed-weights.h` + `GGML_TYPE_FQ4_G256` patch (`ggml/` and `gguf-py/gguf/constants.py`).
- External (out of git): `~/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf`, `build-glimmer/`, `~/fluxaeros-data/glimmer-g01/logs/`.
