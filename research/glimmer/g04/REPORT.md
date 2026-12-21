# G04: ZipVerify, Quantized DFlash2 Draft, DMA Ring, and BasinKV Scaling

Base: `research/glimmer-g03` at `96a67d094`. Branch: `research/glimmer-g04` (local only, no remote push). Preserves all earlier Glimmer and NemoChonk branches, worktrees, and weights. Target weights remain bit-exact MT12 (original FQ4_G256 codes, FP16 scales, FP16 offsets; zero target requantization).

## Headline Results (RTX 3060 12 GiB SM86)

Best measured configuration (`draft_mix_q2k.gguf`: `fc` + `attn_*` `Q4_0`, `conv_proj` + `selector_*` `Q4_0`, `ffn_*` `Q2_K`, `draft_kv=q4_0`, `spill=104` / 0 `ffn_down` spilled, `arena=10240 MiB`, `dma_slots=4`, fused `ZipVerify`, `G04_WARM_DF=1`):

| Domain (pp=128, tg=64) | G03 `da` tok/s | G04 `base` | G04 `d6` | G04 `d10` | G04 `d15` | G04 `da` | G04 `da2` | G04 exact vs `base` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Code | 56.294 | 14.296 | 61.100 | 94.064 | 108.256 | **108.832** | 108.553 | 64/64 (all) |
| Math | 28.469 | 14.356 | 47.205 | 51.167 | 60.757 | 62.031 | **63.215** | 64/64 (all) |
| Factual QA | 32.659 | 14.445 | 51.389 | 62.116 | 77.730 | **78.566** | 78.028 | 64/64 (all) |
| 3-domain agg (192 tok) | 35.92 | 14.37 | 52.62 | 64.83 | 77.80 | 78.87 | **79.27** | 192/192 |
| Prose (free-form, extra) | - | 14.279 | **21.299** | 18.912 | 17.178 | 19.267 | 19.226 | 41/64 (see note) |

Notes:
- **2.21x** aggregate speedup over G03 (`35.92 -> 79.27 tok/s`), **1.93x** on coding (`56.29 -> 108.83 tok/s`), **2.22x** on math (`28.47 -> 63.22 tok/s`), **2.41x** on factual QA (`32.66 -> 78.57 tok/s`), and **2.06x** on paired target-only `base` with draft resident (`6.98 -> 14.37 tok/s`).
- Memory (`domains_mix.txt`): `arena_mib=10240.000`, `packed_device_mib=10225.828` (`14.172 MiB` slack), `pinned_mib=1214.111`, `stage_mib=47.319` (`dma_slots=4`), `sampled_gpu_peak_mib=12107.12`, `free_min_mib=180.88`, `rss_hwm_mib=2724.07` (down from `4852.37 MiB` in G03), `anon_peak_mib=557.21`, `available_min_mib=7234.02`.
- On `prose`, all five speculative modes (`d6, d10, d15, da, da2`) produced identical text and diverged from `base` at token 41 due to a near-tie logit flip between `batch=1` (`gemv_mt` `__dp4a`) and `batch>1` (`mma_s8`) FP accumulation order. (See `domains_mix.txt`; `ZipVerify` matches G03 `verify_mm` to `maxd <= 1.9e-6`.)
- `da` (Qwen4 `be41e92d7` cost/survival EMA) and `da2` (margin truncation targeting `ZipVerify` `COLS=8` vs `COLS=16`) both beat fixed `d15` on all 4 domains (`prose` +12.2% over `d15`, `math` `da2` +4.0% over `d15`).

## Key Architectural Changes and Root Causes Found

1. **Eliminated 442 MiB hidden draft FP16 dequantization scratch + accelerated draft 4.35x**:
   - Inspecting `/tmp/g03/draft.gguf` (`1669.97 MiB`: `1256.84 MiB` `FQ4_G256`, `411.81 MiB` `BF16`, `1.33 MiB` `F32`) revealed `ggml-cuda` has no `MMQ` kernel for `FQ4_G256`, so `batch > 8` (`d15` / `inject`) dequantized `FQ4_G256` to `FP16` (`fc.weight` alone is `33280x6656`, `~422.5 MiB` in FP16 -> `+442 MiB` VRAM jump in G03 `d6`/`d15` runs).
   - `scripts/glimmer/g04/quant_draft.cpp` repacks/quantizes the draft to native SM86 `MMQ` + `get_rows` types (target weights untouched, exact target verification enforced):
     - `draft_q40_q80.gguf`: `1592.72 MiB` (`-77.26 MiB` weights, `-519 MiB` net incl. FP16 pool)
     - `draft_q40_q40.gguf`: `1490.58 MiB` (`-179.40 MiB` weights, `-621 MiB` net)
     - `draft_q3k_q40.gguf`: `1166.85 MiB` (`-503.13 MiB` weights, `-945 MiB` net)
     - `draft_mix_q2k.gguf`: `1044.97 MiB` (`-625.00 MiB` weights, `-1067 MiB` net; keeps `fc` + `attn_*` at `Q4_0`, `ffn_*` at `Q2_K`, `conv_proj`/`selector_*` at `Q4_0`)
     - `draft_q2k_q40.gguf`: `919.29 MiB` (`-750.69 MiB` weights, `-1193 MiB` net)
   - Steady `draft_ms/round` fell from `~46.4 ms` (G03) to **`10.7-13.2 ms/round`** (`prop_ms ~ 9.8-12.2 ms`, `inj_ms ~ 0.7-1.0 ms`). Note `G04_WARM_DF=1` separates one-time first-call allocation (~130 ms) from steady rounds.

2. **Fused `ZipVerify` kernel (`scripts/glimmer/g04/zip_verify.cuh`)**:
   - G03 unpacked `MT12` to global `w_data` (`14.3 GB` write + `14.3 GB` read) plus `ws.parts` (`28.64 MiB`).
   - `ZipVerify` decodes `MT12` into warp-private SMEM, transposes each subblock in `s_q[WARPS][32]` (1 KiB/warp), shares `meta` via `s_mo[WARPS][32]`, and feeds `mma.sync.m16n8k32.s8` directly with exact G32 activation scaling and natural ascending `K`-group reduction. Aliases split-K scratch (`<= 4.88 MiB`) onto `ws.panel`, freeing `ws.parts` (`-28.64 MiB`).
   - Full-clock microbench (`zipverify_v1.txt`, `zipverify_v3.txt`):
     - `blk.0.attn_q.weight` (`B=16`): `198.9 us` -> `111.5 us` (`w4s4`, `1.79x`, `maxd=1.5e-7`)
     - `blk.0.ffn_gate.weight` (`B=16`): `972.9 us` -> `460.7 us` (`w4s4`, `2.11x`, `maxd=1.5e-7`; `v1 w4s1`: `403.2 us`, `2.28x`)
     - `blk.0.ffn_down.weight` (`B=16`): `853.2 us` -> `408.2 us` (`w4s4`, `2.09x`, `maxd=9.5e-7`)
     - `output.weight` 32K slice (`B=16`): `1509.5 us` -> `643.4 us` (`w4s2`, `2.35x`, `maxd=1.9e-6`)
   - Negative result (`test_zipverify2.cu`): adding `__launch_bounds__(WARPS*32, 2)` forced 168 -> 123 regs with 64 B local stack spill and dropped `ffn_gate` to `706.2 us` (`84.3 GB/s`). Reverted in v3; SM86 100 KiB SMEM carveout boost keeps 3 blocks/SM (`w4s1`, `w4s4`) with zero spills.
   - Note: `zip_verify.cuh` was updated at 14:06 IST to route `rows <= 19968` to `w4s4` (instead of `w2s4`/`w2s2` used during `domains_mix.txt`), fixing an expected ~5 ms/round dispatch overhead. **Two server restarts prevented running the final `w4s4` end-to-end re-benchmark before the 60-minute deadline;** all numbers in the tables above were measured with the `v3` dispatch (`w2s4`/`w2s2`/`w4s1`).

3. **4-slot DMA prefetch ring (`scripts/glimmer/g04/verify.cuh`)**:
   - Eliminating `~1.1-1.2 GiB` of draft + pool VRAM reduced target spill from `128` (`2586.2 MiB`, 24 `ffn_down`) to `104` (`1214.1 MiB`, 0 `ffn_down`, `11.83 MiB` max tensor).
   - A 4-slot `11.83 MiB` ring (`47.32 MiB`, still smaller than G03's single `57.71 MiB` slot) keeps H2D continuously busy across `FFN(L)` layers.
   - Measured `dma4_mix_sweep.txt` (`Q2_K` `spill=104`): `DMA2` `verify_ms ~ 108.8 ms/rd` -> `DMA4` `verify_ms ~ 101.8 ms/rd`; dropping `spill` further to `96` (`1121.3 MiB`) only changed `verify_ms` to `100.7 ms/rd` (`1.1 ms`), proving `DMA4` hides nearly all PCIe H2D at `spill=104`.

4. **Draft quantization sweep (`ab_zv_q3k.txt`, `draft_sweep.txt`, `dma4_mix_sweep.txt`)**:
   - `draft.gguf` (`FQ4`, `spill=128`, `ZipVerify` only): code `59.791`, math `33.589`, qa `39.656`, verify `~194.5 ms/rd`, free `380.94 MiB`.
   - `draft_q40_q40` (`spill=118`, `DMA1`): code `75.979` (`16.00` commits), math `43.672` (`8.00`), qa `51.471` (`9.14`), free `462.94 MiB` (zero acceptance loss vs `FQ4` across 19/19 rounds).
   - `draft_q3k_q40` (`spill=107`, `DMA1`): code `74.596` (`12.80`), math `49.638` (`7.11`), qa `63.866` (`9.14`), free `182.94 MiB`.
   - `draft_q2k_q40` (`spill=104`, `DMA4`, `WARM_DF=1`): code `89.958` (`10.67`), math `61.170` (`7.11`), qa `78.257` (`9.14`), agg `74.55 tok/s`, free `276.94 MiB`.
   - `draft_mix_q2k` (`spill=104`, `DMA4`, `WARM_DF=1`): code `107.675` (`12.80`), math `60.486` (`7.11`), qa `77.420` (`9.14`), agg `77.45 tok/s` (`79.27` with `da2`), free `150.94 MiB` (`180.88 MiB` with `G04_ARENA_MIB=10240`).

## Populated Context and BasinKV Diagnosis (`basin_4k_to_32k.txt`)

- **Root cause of G03 `32K` divergence (`6.80 tok/s`)**: Inspected `/tmp/g03/b32768.log` verbatim. The needle `724913.` was retrieved accurately; `WHT4` perturbed a close post-period logit tie from `<|eom|>` (repeating chat-template text) to `\n\nWe need to reason about suspicious content...`, reducing speculative acceptance while `verify_ms/round` stayed flat (`318-321 ms/round` in G03).
- **Matched G04 BasinKV results** (`draft_q2k_q40`, `draft_kv=q4_0`, `spill=109`, `dma_slots=1`, `ZipVerify`, `223-225 MiB` free VRAM):

| Context | Host KV | Mode | pp/s | `base` tok/s | `d15`/`da2` tok/s | commits/rd | `verify_ms/rd` | `basin_ms/rd` | Key & Exact vs `base` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 4096 | WHT4 | `d15` / `da2` | 778.3 | 9.305 | 31.308 / **34.357** | 5.00 | 143.2 / 129.8 | 0.91 | hit, 20/20 |
| 16384 | WHT4 | `d15` | 776.4 | 10.442 | **28.237** | 4.00 | 126.1 | 1.14 | hit, 20/20 |
| 32768 | WHT4 | `d15` | 771.3 | 10.381 | **22.328** | 3.20 | 127.9 | 1.24 | hit (`724913.\n\nWe need...`), 32/32 |
| 32768 | INT8 | `d15` | 769.3 | 10.346 | **35.048** | 5.00 | 126.6 | 1.32 | hit (matches `native32` text!), 20/20 |

- **`32K INT8`** eliminated the `WHT4` tie flip, matched `native32` continuation verbatim, hit **35.048 tok/s** (**5.15x** G03 `b32768`), and showed **flat O(1) scaling** (`verify_ms/rd`: `126.1 -> 126.6 -> 127.9 ms/rd`, `basin_ms/rd`: `0.91 -> 1.32 ms/rd`, `16K -> 32K`).
- `64K INT8` and `128K INT8` runs were started at 14:06 IST (`task-1093`) but interrupted by server restart before completing; `256K`, `512K`, and `1M` were **not tested** in G04.

## Round Timing Breakdown (`draft_mix_q2k`, `spill=104`, `DMA4`, `d15`)

Per round (averaged across `code, math, qa`, 21 rounds total):
- Target `verify_ms`: **`102.5 ms/rd`** (GPU `ZipVerify` + norms/RoPE/attention + overlapped `DMA4`)
- Draft `prop_ms`: **`12.1 ms/rd`**
- Draft `inj_ms`: **`1.0 ms/rd`**
- Host `pick_ms` (logit argmax): **`1.8 ms/rd`**
- `rb_ms` + `basin_ms`: **`< 0.01 ms/rd`** (short context; `0.9-1.3 ms/rd` with BasinKV)
- Total: **`~117.4 ms/rd`** (vs `~281 ms/rd` in G03).

## Ranked Remaining Blockers & Next Assignment for Astra

1. **`ZipVerify` kernel throughput (`~102.5 ms/rd`, 87% of round time)**: Currently `~130-156 GB/s` effective on `MT12` (`~32 ms` DRAM floor for `11.44 GB`). First validate the committed `w4s4` dispatch edit (`zip_verify.cuh`), then attack Huffman LUT decode / `cp.async` double-buffering across `K`-groups `g` and `MT12` `ALL-417` PMF + `hdr_c=41` compression. Target: `65-75 ms/rd` -> **`115-130 tok/s` agg, `160+ tok/s` code**.
2. **Draft `Q2_K` vs `Q4_0` acceptance gap on code (`12.8` vs `16.0` commits/rd)**: Try per-layer mixed draft (`Q4_0` on layer 0/4 + `Q2_K` on middle) or `Q3_K` with `fc`/`attn` `Q4_0` once `MT12` `ALL-417` PMF frees `~80-120 MiB`.
3. **BasinKV `64K`/`128K`/`256K`/`512K`/`1M` populated validation**: Re-run interrupted `64K INT8` + `128K INT8`, add `256K WHT4` / `512K WHT4` / `1M WHT4` (`3.33 GiB` host KV at `1M` fits in 16 GiB RAM), check `INT8` vs `WHT4` multi-needle recall, and remove/overlap `pool.sync_background()` (`1.3 ms/rd`). Also note `G04` `spill=109` left `223 MiB` free (`108` or `104` with `MT12` compression enables `DMA4` at long context too).
4. **Prefill (`zip_s8_gemm`, unchanged from G02-E/G03)**: `S8f_128x128_4x2_NOEPI` hits `95.55 TOPS` vs `69.95 TOPS` with full FQ4 scale+offset epilogue (`128 -> 156+` regs, `occ 2 -> 1`). Keep `sum[64]` in SMEM or use two M-subpasses to stay `<= 128` regs (`occ=2`).
5. **Host argmax (`pick_ms`, `1.8 ms/rd`) and `prose` FP tie-break**: Move greedy argmax onto GPU (`~0.1 ms/rd`), and verify `G04_USE_ZV=0` `prose` reproduces `41/64`.
6. **Ordinary decode (`22-24 tok/s` target)**: Untested on `w4s4` due to server restarts; G03 baseline remains `15.944 tok/s` (`287 MiB` free) and G02-E `MT11` `17.186 tok/s` (`42.94 MiB` free).

## Reproduction

```bash
s=scripts/glimmer/g04
bash "$s/build.sh"
ccache c++ -O3 -std=c++17 -Iggml/include -Iggml/src -Iinclude -Lbuild-glimmer/bin \
    -Xlinker -rpath -Xlinker "$PWD/build-glimmer/bin" "$s/quant_draft.cpp" \
    -o /tmp/g04/quant_draft -lggml -lggml-base -lggml-cpu
python3 -B scripts/glimmer/g03/convert_dflash.py "$HOME/Models/Muse-Glimmer-1.5-30B-INT4" \
    "$HOME/Models/Muse-Glimmer-1.5-30B-INT4-assistant" /tmp/g03/draft.gguf
/tmp/g04/quant_draft /tmp/g03/draft.gguf /tmp/g04/draft_mix_q2k.gguf q4_0 q4_0 q4_0 q2_k
/tmp/g04/quant_draft /tmp/g03/draft.gguf /tmp/g04/draft_q2k_q40.gguf q2_k q4_0 q4_0
M=$HOME/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf
# Best short-context speculative (mix_q2k, DMA4, ZipVerify):
G04_WARM_DF=1 G04_ARENA_MIB=10240 G04_DRAFT_KV=q4_0 G04_DMA_SLOTS=4 G04_ADAPT_THRESH=0.25 \
    python3 scripts/glimmer/g03/measure.py /tmp/g04/run "$M" /tmp/g04/draft_mix_q2k.gguf \
    128 64 code,math,qa,prose base,d6,d10,d15,da,da2 104 128 6
# Matched BasinKV 32K INT8:
G04_WARM_DF=1 G04_DRAFT_KV=q4_0 G03_BASIN=8 \
    python3 scripts/glimmer/g03/measure.py /tmp/g04/run "$M" /tmp/g04/draft_q2k_q40.gguf \
    32768 32 key base,d15 109 512 6
```

Raw logs under `research/glimmer/g04/`: `zipverify_v1.txt`, `zipverify_v3.txt`, `ab_zv_q3k.txt`, `draft_sweep.txt`, `dma4_mix_sweep.txt`, `domains_mix.txt`, `basin_4k_to_32k.txt`.
