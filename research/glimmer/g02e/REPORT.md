# G02-E: sign-separated magnitude triples and SM86 ZipGEMM prefill

Based on G02-D (`abde2a24e`). Standalone experimental runner in `scripts/glimmer/g02e/`. Does not modify server defaults, GGUF files, or `scripts/glimmer/g02c/`. Preserves bit-exact original FQ4_G256 codes, FP16 scales, and FP16 fractional offsets. No speculative decoding, no additional weight quantization.

## End-to-end measurements

RTX 3060 12 GiB (SM86, 11,909 MiB usable VRAM), single sequence, ctx 4096, Q4_0 K/V, flash attention, 6 CPU threads. Same prompt and warmup protocol as G02-C/D (64-token warmup + 3 decode steps, KV clear, 2048 uncached prompt tokens, 32 or 128 greedy `llama_decode` calls with sync and CPU argmax). Model startup, tokenization, and HTTP are excluded. See [e2e.txt](e2e.txt).

| Mode | Codec | Resident MiB | BPW | Ubatch | Decode steps | Prefill tok/s | Decode tok/s | Free MiB post-decode |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| G01 native (`ngl 44`) | FQ4 | - | 4.125 | 512 | 32 | 422.727 | 7.033 | 296.94 |
| G02-C | pairs11 | 11,433.06 | 3.616282 | 512 | 32 | 487.011 | 13.093 | 32.94 |
| G02-D | pairs11 | 11,433.06 | 3.616282 | 512 | 128 | 792.813 | 15.820 | 32.94 |
| G02-D `G02_RESERVE_128=1` | pairs11 | 11,433.06 | 3.616282 | 128 | 32 | 487.517 | 15.814 | 44.94 |
| G02-E `MT12 w4` | MT12 | 11,445.31 | 3.620158 | 512 | 32 | 846.258 | 14.922 | 18.94 |
| G02-E `MT12 w4` | MT12 | 11,445.31 | 3.620158 | 256 | 32 | 646.314 | 14.740 | 112.94 |
| G02-E `MT12 w8` | MT12 | 11,445.31 | 3.620158 | 512 | 128 | **848.349** | 16.730 | 18.94 |
| G02-E `MT12 w8` `G02_RESERVE_128=1` | MT12 | 11,445.31 | 3.620158 | 128 | 32 | 453.594 | 16.627 | 30.94 |
| G02-E `MT11 w4` | MT11 | 11,511.76 | 3.641187 | 256 | 32 | 652.255 | 16.823 | 42.94 |
| G02-E `MT11 w8` | MT11 | 11,511.76 | 3.641187 | 256 | 128 | 650.815 | **17.186** | 42.94 |

Matched gains over G02-D:
- Ordinary decode: `15.820 -> 17.186 tok/s` (`+8.6%` with `MT11 w8`, `+5.8%` with `MT12 w8` at `ubatch=512`). Over G02-C: `+31.3%`. Over G01: `+144.4%`.
- Uncached prefill: `792.813 -> 848.349 tok/s` (`+7.0%` with `MT12 w8` + `zip_s8_gemm` at `ubatch=512`). Over G02-C: `+74.2%`. Over G01: `+100.7%`.
- Note: the `25-30 tok/s` decode and `1,500-2,000+ pp/s` prefill targets remain unmet on this branch.

## Research references evaluated on SM86 INT4

We implemented and benchmarked prototypes inspired by all four G02-E references on actual `blk.0.ffn_gate.weight` (`19968 x 6656`, `68,530,176 B` raw). See [kernels.txt](kernels.txt).

1. **ZipServ (`2603.17435` - TCA-TBE and ZipGEMM)**:
   - Adapted TCA-TBE to Glimmer's rotated `FQ4_G256` magnitudes (`m = qr >= 8 ? qr - 8 : 7 - qr` in `0..7`): fixed 3.0 bpw planes (`sign`, `b0`, `b1` where `base = min(m, 3)`) plus compact unary tail (`r1..r4`, 0.4207 bpw on `blk.0.ffn_gate`, zero LUT, zero SMEM).
   - Measured result (full-clock [kernels.txt](kernels.txt)): even branchless SWAR `pdep32` took `804.64 us` (`74.62 GB/s` phys) and hybrid `pdep1 + sparse loop` took `814.82 us`. Even the lossy `base3`-only ceiling (dropping all tail bits, `nmse=0.212`, `3.125 bpw`) ran in `232.74 us` vs `207.71 us` for uncompressed nibble `panel_dot` (`329.93 GB/s`).
   - Root cause: RTX 3060 SM86 provides `64` INT32 ops/SM/clock (`~3.22` T-INT32/s). At `356 GB/s` compressed (`~800` Gweights/s), total INT32 budget is `~4.0` ops/weight. Unpacking 3 bit-planes plus 4 `pdep32` stages exceeds that budget drastically.
   - ZipGEMM's core tensor-core insight (coalesced `cp.async` double-buffering + `ldmatrix.x4` + register reuse) transferred directly to prefill (`zip_s8_gemm`, below).

2. **Cloudflare Unweight (`unweight-2026.pdf`)**:
   - Separated the incompressible 1.000 bpw `sign` field from the skewed magnitude distribution (`H(m) = 2.3925` on `blk.0.ffn_gate`, `pm = [0.3174, 0.2653, 0.1878, 0.1147, 0.0617, 0.0300, 0.0142, 0.0090]`).
   - Also tested zero-LUT 8-stream unary CLZ (`00,01,10,110,1110,11110,111110,111111`, `3.4207` payload bpw); measured `924.67 us` (`74.11 GB/s` eq) due to serial bit-position updates and ALU cost.
   - Supports projection-specific `TBITS` (`MT10`/`MT11`/`MT12`) to trade VRAM headroom vs LUT size and occupancy.

3. **FLUTE (`2024.findings-emnlp.724`)**:
   - Restructured weights offline in two places: (a) pre-interleaved `sign` bits at `{0,8,16,24}` so applying sign + center xor costs `1` shift + `1` mask + `1` add + `1` xor instead of 7 shifts per 4 weights; (b) nibble-aligned `uint16_t` decode LUT (`[3:0]=len, [7:4]=m0, [11:8]=m1, [15:12]=m2`) saving `2x` SMEM per table and removing bit-extraction shifts.
   - For prefill, `decode_mt<2>` emits the nibble-interleaved `uint4` `s8` tensor-core panel directly (zero extra reorder pass).

4. **`2606.15789` (tile-aligned entropy reconstruction)**:
   - Retained 4-stream independent shared-memory `cp.async` staging per tile. Direct L1 global reads without shared staging were `3.1-4.2x` slower (`1,258.21 us` vs `299.71 us` for `mpair`; `968.48 us` vs `290.05 us` for `pairs`) due to uncoalesced divergent word offsets across lanes.

## Decode architecture (`MT11` / `MT12`)

Each tile owns 32 rows x 1 K group (256 weights/row). Per row: 255 weights encode as 85 magnitude triples across 4 opposite-growing streams (streams 0,1,2 hold 21 triples; stream 3 holds 21 + 1 bridge triple `(m[63], m[127], m[191])`), and weight 255 is packed as 3 bits/lane in the 3-word tail (`hdr_c=43`, `hdr_f=67`, 12.94 MB smaller than a 44-word padded header). Signs are stored in 256 words/tile, offline byte-interleaved.

Why `MT` beats G02-D `pairs11` (`cuobjdump` confirmed G02-D `decode` executed 1,264 instructions / 256 weights including 134 `LDS`, 282 `IMAD`, 242 `LOP3`, 196 `SHF`):
- `85` triple `LDS` lookups per 256 weights vs `128` pair `LDS` lookups (`33.6%` fewer serial `LDS` ops).
- Smaller `uint16_t` LUT (`2 KiB` for `MT10`, `4 KiB` for `MT11`, `8 KiB` for `MT12`) vs `8 KiB` `uint32_t` in G02-D.
- Running `warps=8` (where `tiles % 8 == 0`, all 52 layer tensors; `warps=4` fallback on `output.weight`) raised active warps/SM from `16` to `24` (`MT12 w4 14.922 -> w8 16.730 tok/s`, `+12.1%` end-to-end).
- `MT10` (`2 KiB` LUT, `24w/SM`) hit `249.82 us` (`246.18 GB/s` phys, `274.31 GB/s` eq, `+15.6%` faster than G02-D `288.77 us` at matched full clock, `83.0%` of native FQ4 `207.42 us` ceiling), while `MT11 w8` hit `262.14 us` (`230.15 GB/s` phys, `261.42 GB/s` eq, `+10.2%`) and `MT12 w8` hit `266.82 us` (`224.86 GB/s` phys, `256.84 GB/s` eq, `+8.2%`). At `~3.69 bpw` estimated, `MT10` exceeds the 12 GiB VRAM budget without further header/entropy savings.
- `m_quad` (`13-bit` `16 KiB` `u16` LUT, `64 LDS`/group) regressed to `309.86 us` (`w8`) / `356.45 us` (`w4`) because `16 KiB` LUT + `scratch` dropped occupancy to `12-16` warps/SM. Note `12-bit` `m_quad` (`4096` symbols in `2^12` slots) collapses to fixed 12 bits (`4.00 bpw`).

## Prefill architecture (`zip_s8_gemm`)

`cuobjdump` on G02-D `grouped` revealed `0` bytes SMEM, `165` regs (`12w/SM` on `split=1`), and `36 LDG + 114 IMAD + 64 FFMA + 32 FMUL` per `32 IMMA`.

`zip_s8_gemm` (`scripts/glimmer/g02e/zip_s8.cuh`) uses:
- Double-buffered `cp.async.cg.shared.global` 16B staging with XOR bank-conflict swizzle.
- `ldmatrix.sync.aligned.m8n8.x4.shared.b16` for both `W` and `B`.
- Pointer-increment addressing (eliminating 64-bit `IMAD` inside the K loop).
- `m16n8k32.row.col.s32.s8.s8.s32` at `64x128` (`2x4` warps, `128` regs, `2` CTAs/SM = `16w/SM`, `0` spills) for `batch >= 128`, `64x64` (`2x2` warps) for `batch < 128`.
- Direct `decode_mt<2>` panel emission (zero extra reorder pass).

Key prefill ablation results on `blk.0.ffn_gate` (`B=512`, full clock matching G02-D `kernels.txt`, see [kernels.txt](kernels.txt)):
- `cuBLAS dense_s8` control (no group scales/offsets): `1,349.63 us` (`100.84 TOPS`, matching G02-D `100.99 TOPS`).
- G02-D `group_mm<false>`: `2,328.64 us` (`58.44 TOPS`, matching G02-D `58.63 TOPS`).
- `S8f_128x128_4x2_NOEPI` (no per-group scale/offset): `1,424.38 us` (`95.55 TOPS`, `94.8%` of NVIDIA cuBLAS `dense_s8`, `1.63x` G02-D).
- `S8f_128x64_4x2_st2` (full exact scale + offset): `1,945.50 us` (`69.95 TOPS`, `1.20x` G02-D).
- `S8f_64x128_2x4_st2` (full exact scale + offset, works for `rows % 64 == 0` including `output.weight`): `1,945.60 us` (`69.95 TOPS`, `1.20x` G02-D).
- Factored rank-1 offset correction (`sum_g (d_w * o_w) * (d_x * sum_q)`):
  - Fused at kernel end (`F1`): `+297 us` (lost to register pressure + second pass).
  - Separate kernel (`F2`): `+729 us` (dominated by `40 MB` FP32 `y` read+write).
  - Inline `T1+T2` at `128` regs (`S8f`): only `+47 us` over `T1`-only (`1,903 us`).
- Dual-plane native INT4 (`m16n8k64` `u4.s4` + `u4.u4`): because each `s8` activation splits into two `u4` MMAs, the `230 TOPS` raw `IMMA` ceiling yields `115 TOPS` useful ceiling (only `14%` above `101 TOPS` `s8.s8`). With `ldmatrix.x4` + double-buffered SMEM, `U4f_64x128_2x4_st2` reached `56.73 TOPS` (`nmse=2.68e-12` vs G02-D, `0.97x` G02-D) and lost to `S8f` (`69.95 TOPS`) due to `2x` `B` SMEM traffic, `2x` `LDSM`, and `2x` accumulator registers (`216-244` regs -> `1` CTA/SM).
- Prefetching `m0/m1/a0/a1` across `sb=0..3` (`prefill_lab5.cu`) pushed `128x64_4x2` from `128` regs (`occ=2`, `69.8 TOPS`) to `163` regs (`occ=1`, `31.9 TOPS`) - rejected.

## Workspace sensitivity (`128 MiB` reserve)

The G02-D drop from `794.10` to `487.52 tok/s` under `G02_RESERVE_128=1` was **not** a hidden allocator threshold. Inspecting `g02d/e2e.txt` shows that the reserve run explicitly passed `ubatch=128` instead of `512` to shrink llama.cpp's `sched_reserve` CUDA compute buffer from `177.02` to `44.26 MiB` (`132.76 MiB` saved). At `ubatch=128`, `pp=2048` executes `16` panel unpack passes per matrix instead of `4` (`4x` more unpack overhead + smaller col-tiles).
On G02-E:
- `MT12 w8` at `ubatch=512` leaves `18.94 MiB` free (`11,445.31 MiB` resident vs `11,433.06 MiB` G02-D).
- `MT12 w8` at `ubatch=256` leaves `112.94 MiB` free (`646.3 tok/s`).
- `MT12 w8` with `G02_RESERVE_128=1` at `ubatch=128` leaves `30.94 MiB` free (`453.6 tok/s`, decode `16.627 tok/s`).

## Correctness closure

- **Full 418-tensor bit-exact codec audit** ([audit.txt](audit.txt)): both `MT11` and `MT12` passed GPU encode -> unpack -> CPU `memcmp` across all `14,361,904,128` bytes (including `token_embd.weight`, scales, and fractional offsets) with `0` mismatches.
- **MT11 vs MT12 logit identity**: identical bit-for-bit (`max_abs=0.000000`, `mean_kl=0`).
- **8-token forced comparison vs G01 reference** ([teacher.txt](teacher.txt)): `MT12 w8` serial matched G01 `ref.bin` `8/8` top-1 with `mean_kl=0.01293`, `max_abs=1.534` (vs G02-C/D's `mean_kl=0.04113`, `max_abs=4.253` because `MT` sums `sb` in natural `0..7` order).
- **128-token multi-domain (`QA`, `CODE`, `PROSE`, `MATH`) forced comparison** ([teacher128.txt](teacher128.txt)):
  - `G01_ref` vs `G02D_g32`: `top1=120/128`, `b_in_top5a=127/128`, `nmse=0.00209`, `mean_kl=0.01250`, `max_abs=6.998`, `max_top1_lp_diff=0.588` (`CODE 32/32`, `MATH 32/32`, `PROSE 30/32`, `QA 26/32`).
  - `G01_ref` vs `G02E_g256`: `top1=122/128`, `b_in_top5a=127/128`, `nmse=0.00197`, `mean_kl=0.01735`, `max_abs=4.768`, `max_top1_lp_diff=0.450` (`CODE 32/32`, `MATH 32/32`, `PROSE 31/32`, `QA 27/32`).
  - `G02D_g32` vs `G02E_g256`: `top1=121/128`, `b_in_top5a=128/128`, `nmse=0.00221`, `mean_kl=0.01461`, `max_abs=6.343`, `max_top1_lp_diff=0.706`.
  - G02-D's `7/8` top-1 observation reflects low-confidence tokens (`QA mean_p1=0.562`, `PROSE mean_p1=0.537`) where `g256` actually agrees with `G01_ref` slightly more often (`122/128` vs `120/128`) and with lower `nmse` and `max_abs`. The original `g32` arithmetic path (`scripts/glimmer/g02c/run.cu` with `G02D_G32=1`) remains untouched and preserved.
- Note: `ZipGEMM` kernels passed `nmse=2.68e-12` (s8) and `nmse=0` (u4) against G02-D `group_mm`.

## Astra handoff: remaining bottlenecks and strongest hypotheses

Targets remaining: `17.19 -> 25-30 tok/s` ordinary decode, `848 -> 1,500-2,000+ pp/s` prefill, plus `~350+ MiB` extra VRAM headroom for BasinKV GPU indexing and future DFlash scheduling.

1. **Decode (`17.19 -> 25-30 tok/s`)**:
   - Hard DRAM ceiling for `26.51B` non-embedding weights: at `3.62 bpw` (`12.00 GB`) and RTX 3060 effective `356 GB/s`, pure weight read time is `33.7 ms/tok` (`29.7 tok/s` before ~`5 ms` non-weight overhead -> `~25.8 tok/s` realistic max).
   - Current gap: `MT11 w8` delivers `~220 GB/s` physical (`~250 GB/s` eq) end-to-end vs `330-356 GB/s` native ceiling.
   - Strongest remaining hypotheses:
     - **Global all-417-layer calibrated `MT10`/`MT11` + tighter `hdr_c = 41` header**: `GLIMMER_PM` was measured on `blk.0.ffn_gate` (`H(m)=2.393`), whereas the full model is slightly flatter (`+0.03 bpw` overhead). Calibrating the canonical table across all 417 layers and packing `s0_e(7b) + s1_e(7b) + m255(3b)` into `41` words instead of `43` saves `~60-100 MB`, allowing `MT11 w8` (and potentially hybrid `MT10` on sharp layers!) to fit comfortably inside `ubatch=512` with `100+ MiB` free.
     - **Reduce `MT` `scratch` below `768` words + `warps=8` -> `32 warps/SM`**: `MT11` at `scr_words=672` + `4 KiB` LUT fits `4` CTAs/SM (`32` warps/SM) inside `100 KiB`, hiding the remaining `LDS` latency.
     - **Byte-aligned / SIMD-friendly `2`-step entropy or `offset`-conditioned tables**: `entropy_audit.json` showed `~0.08 bpw` headroom in `scale`/`offset` conditioning and `0.05 bpw` in metadata (`meta_ent=0.077` vs `0.125` raw) - freeing `~400-500 MiB` is **essential** for BasinKV `SphereIndex` (`117 MiB`) and raises the DRAM ceiling toward `27-28 tok/s`.
     - **Do NOT retry**: `TCA-TBE` `pdep32` bitplanes (`804.64 us`), `CLZ` unary (`924.67 us`), no-scratch direct global variable-offset reads (`892.93-1,258.21 us`), or `m_quad` 13-bit 16 KiB LUT (`309.86-356.45 us`).

2. **Prefill (`848 -> 1,500-2,000+ pp/s`)**:
   - At `2048` tokens, non-head projections total `103.07 TOPS-s`. With `ubatch=512`, `zip_s8_gemm` hits `70 TOPS` (`~1,470 ms` projections + `~350 ms` `unpack_mt_s8panel` + `~590 ms` attn/norms/quant/other = `2,414 ms`).
   - Hard ceiling for `s8.s8` (`cuBLAS dense_s8 = 87.7-101 TOPS`): `1,020-1,175 ms` for projections alone -> **`~1,250-1,350 tok/s` max** if `unpack` is amortized at `ubatch=1024/2048` and `S8f_128x128_4x2` hits `90+ TOPS`.
   - Strongest remaining hypotheses:
     - **Achieve `S8f_128x128_4x2` `95.55 TOPS` WITH exact `FQ4` semantics**: currently adding `sum[64]` FP32 registers pushed `128x128_4x2` from `128` regs (`occ=2`, `95.55 TOPS`) to `156-164` regs (`occ=1`, `61.73 TOPS`). Compute the `128x128` tile in **two `64x128` M-passes or split `K` / accumulate `sum` in `SMEM` once per group** to keep `occ=2` at `90+ TOPS`.
     - **Fuse `unpack_mt_s8panel` amortization (`ubatch=1024/2048`)** or **stream compressed tiles directly into `zip_s8_gemm` SMEM** (eliminating `panel_w` writes+reads, saving `20 MiB` VRAM and `~300 ms`).
     - **True `1,500-2,000+ pp/s` requires avoiding `2x` `m16n8k64` MMAs** - dual-plane `s8 = u4 + 16*s4` caps `230 TOPS` hardware `IMMA` at `115 TOPS` useful (only `14%` above `101 TOPS` `s8.s8`). Exceeding `~1,350-1,450 tok/s` on SM86 requires either eliminating prefill `unpack` + attention overhead down to `<200 ms` total and hitting `>95%` of `115 TOPS` dual-plane `u4`, or verifying whether an alternative exact activation decomposition saves MMA work.

3. **1M context & BasinKV / DFlash**:
   - `MT12 w8` still leaves only `18.94 MiB` free at `ubatch=512` (or `112.94 MiB` at `ubatch=256`). Fitting BasinKV's `78 MiB` SWA + `96 MiB` hot slab + `117 MiB` `SphereIndex` requires either ~`300 MiB` additional lossless compression savings (e.g., metadata entropy coding + multi-layer calibrated tables + dropping `panel` scratch via fused `ZipGEMM`), or placing `SphereIndex` / staging on host (`ubatch=128/256`). The `1.45 GiB` DFlash draft remains host-backed / separate-schedule.

## Reproduce

```bash
export OUT=/tmp/g02e
mkdir -p "$OUT"
bash scripts/glimmer/g02e/build.sh decode_lab decode_lab2 decode_v3 decode_mt_v2 prefill_lab3
m=~/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf
for tb in 11 12; do
    ccache nvcc -std=c++17 -O3 -arch=sm_86 -DG02E_TBITS=$tb -DG02E_WARPS=8 \
        -Iggml/include -Iggml/src -Iinclude -Lbuild-glimmer/bin \
        -Xlinker -rpath -Xlinker "$PWD/build-glimmer/bin" \
        scripts/glimmer/g02e/run.cu -o "$OUT/run_mt${tb}_w8" \
        -lllama -lggml -lggml-base -lggml-cuda -lggml-cpu -lcublas
done
$OUT/run_mt11_w8 "$m" audit
$OUT/run_mt12_w8 "$m" audit
G02E_CAP_MIB=11445 $OUT/run_mt12_w8 "$m" packed 512 2048 128 "$OUT/mt12w8.bin" "$OUT/mt12_128.bin"
G02E_CAP_MIB=11515 $OUT/run_mt11_w8 "$m" packed 256 2048 128
G02E_CAP_MIB=11445 G02_RESERVE_128=1 $OUT/run_mt12_w8 "$m" packed 128 2048 32
python3 scripts/glimmer/g02e/compare128.py "$OUT/ref_128.bin" "$OUT/mt12_128.bin" 128
```
