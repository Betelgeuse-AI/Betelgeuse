# Astra Research Package: Shannon-Bound Lossless Weight Compression for Muse Glimmer INT4

Reference: "Approaching Shannon Bound with Lossless LLM Weight Compression", https://arxiv.org/abs/2606.15789

## Why This Unlocks 12 GiB RTX 3060 Inference

- Muse Glimmer 1.5 30B INT4 LM weights (sans `token_embd.weight`, which stays `CPU_Mapped`) are `13,037.93 MiB` (`4.1250 bpw`, `26,508,558,336` weights in `FQ4_G256` format: `128 B` verbatim nibbles + `2 B` fp16 scale + `2 B` fp16 offset per `256` weights).
- RTX 3060 usable VRAM (`11,909 MiB`) minus runtime (`~200 MiB`), compute workspace (`~220 MiB`), fixed 39 SWA-2048 FP16 KV (`78 MiB`), and BasinKV hot slab (`96 MiB`) leaves **`11,315 MiB` for weights** - a **`1,722.93 MiB` (~7.2 layers) residency deficit** in uncompressed `FQ4_G256`.
- Empirical entropy audit (`research/glimmer/entropy_audit.json`, all 418 LM quantized tensors, `27.85B` weights):
  - Raw `FQ4_G256`: `4.1250 bpw`
  - Global INT4 symbol entropy: **`3.4851 bpw`** (bell-shaped histogram peaking at codes 7/8 with `4.07B` each vs `0.17B` at 0/15)
  - Byte-pair (2-nibble) entropy: `3.4822 bpw`
  - Adjacent-col conditional: `3.4791 bpw`
  - Cross-channel (row) conditional: `3.4705 bpw`
  - Scale-conditioned: `3.4701 bpw`
  - **Offset-conditioned**: **`3.3793 bpw`** (-0.106 bpw below global marginal)
  - **Per-group (256 weights) sample** (`20,994` groups): `mean = 3.3004 bpw`, `median = 3.3570 bpw`, `min = 0.8745 bpw`, `p95 = 3.5738 bpw`
  - Bit-plane entropy sum: **`4.0000 bpw`** (individual bits are ~50/50 - code joint 4-bit symbols, NOT bit planes)
  - Metadata (`scale` + `offset` fp16, `0.1250 bpw` raw): marginal entropy **`0.0779 bpw`** (`scale_hi=2.2487 b`, `offset_hi=1.7002 b`), round-trip verified `zlib` = `0.0924 bpw`
  - Round-trip verified `zlib` combined baseline: `3.5778 bpw` (`3.4854` packed + `0.0924` meta)
- Projected LM sans `embed_tokens` size (including `0.008 bpw` tile index overhead):
  - Global symbol rANS (`3.571 bpw`): **`11,287.25 MiB` (+27.75 MiB VRAM headroom)**
  - Offset-conditioned rANS (`3.465 bpw`): **`10,952.92 MiB` (+362.08 MiB VRAM headroom)**
  - Per-group conditional (~`3.386 bpw` est): **`~10,702 MiB` (+613 MiB VRAM headroom)**
- Bandwidth ceiling at `366 GB/s`: reading `11.50 GB` (`10.7 GiB`) instead of `13.67 GB` lowers weight-only read floor from `37.4 ms/tok` (`26.7 tok/s`) to **`31.4 ms/tok` (`31.8 tok/s`)** - making 25-30 tok/s ordinary decode physically compatible with 12 GiB SM86 once decode speed approaches memory bandwidth.

## Current Prototype & Measured Bottleneck

- Code: `scripts/glimmer/bench_rans_gemv.cu` (v1 scalar, measured) and `scripts/glimmer/bench_rans_gemv_v2.cu` (v2 ILP4 + PROB_BITS=10 + SMEM Q8_1 + `__dp4a`, staged).
- Interface: `src/llama-compressed-weights.h` (`bel_compressed_weight_desc`, `bel_fused_compressed_matmul`).
- Measured v1 results on layer 0 `mlp.gate_proj` `[19968 x 6656]` (`research/glimmer/rans_gemv_bench.json`):
  - Size: `65.36 MiB` (`4.1250 bpw`) -> `58.21 MiB` (`3.6742 bpw`, `1.123x`, raw stream `3.4672 bpw`, warp tail pad `2.19%`).
  - Bit-exact GPU round-trip: **`0 / 66,453,504` byte mismatches**.
  - GEMV parity: `max_abs = 7.749e-07`, `nmse = 9.502e-13`.
  - Latency: v1 scalar rANS `2,903.0 us` (`21.0 GB/s` phys, `23.6 GB/s` equiv) vs naive raw `707.6 us` (`96.9 GB/s` phys).

## Exact Astra N02 Assignment

1. Benchmark `bench_rans_gemv_v2.cu` (`ilp4_prob10_smem_dp4a`) vs tuned `kernel_fq4_dp4a_gemv` on `[19968 x 6656]`.
2. Close the gap toward `>= 250-300 GB/s` equivalent on SM86:
   - Increase per-thread ILP (4-8 independent rANS streams) or switch to tANS/rANS dual-symbol decoding aligned with warp-cooperative shared-memory tiles (per arXiv:2606.15789).
   - Eliminate 16 KB/4 KB SMEM LUT bank conflicts (try bank-replicated LUT, 16-entry compact `cumfreq` arithmetic decode in registers, or `__ldg` constant cache when probabilities are fixed per tensor).
   - Eliminate `2.19%` warp tail padding via length-sorted row tiles or fixed-output-count K-tiles with shared byte-stream pointers.
   - Fuse `offset`-conditioned CDF selection (`weight_offset` bucket per 256-weight group -> `-0.106 bpw`, saving another `~334 MiB` VRAM!) and compress `scale`/`offset` high bytes separately (0.047 bpw saved).
3. Add batched tile-decompress-to-SMEM GEMM (`gemm_tile`) for prefill and DFlash verification (zero global decompressed tensor materialization).
4. Wire `bel_fused_compressed_matmul` into `ggml-cuda` behind an opt-in tensor format / GGUF sidecar once fused GEMV hits `>= 220 GB/s` equivalent (`<= 300 us` on `[19968 x 6656]`) and preserves bit-exact round-trip (`0` byte mismatches across all 418 LM tensors).

## Non-Negotiables

- Zero lossy changes to original `fractional_q4` codes, `fp16` scales, or `fp16` fractional offsets.
- Independently decodable tiles; no full-tensor decompressed materialization in VRAM or RAM.
- Verify `0` byte mismatches across all quantized tensors before integrating into inference.
