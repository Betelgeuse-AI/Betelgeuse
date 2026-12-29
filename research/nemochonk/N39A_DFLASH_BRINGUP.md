# N39-A: NemoChonk DFlash2 Drafter Bring-Up and Quantisation

Base: `fb2952be6`, local `main`, RTX 3060 12 GiB SM86, i5-12400, 15 GiB RAM, `MemoryMax=14G`, `MemorySwapMax=0`.

## A1. Model Inspection (`~/Models/NemoChonk-Nano-95B-A7B-DFlash2`)

Verified directly from `config.json` and `model.safetensors` header (note: actual BF16 payload is ~1.84 GB, roughly double the initial 0.9-1.0 GB estimate):

| Property | Value |
|---|---|
| Architecture | `DFlash2DraftModel` (Qwen3-like 5-layer non-causal block-diffusion) |
| Parameters / Tensors / Size | `921,720,064` params / `81` tensors / `1,843,440,128` bytes (`1758.04 MiB` BF16) |
| File size (`model.safetensors`) | `1,843,449,008` bytes |
| Hidden / Intermediate / Heads / KV Heads / Head Dim | `3072` / `12288` (`SiLU` gated MLP) / `24` / `8` / `128` |
| Layers / Attention Types | `5`: 4x `sliding_attention` (`window=4096`) + 1x `full_attention` (`no_rope_layers=[4]`) |
| RoPE | `rope_theta=10000.0`, `max_position_embeddings=1048576`, `rope_pattern=[T,T,T,T,F]` |
| Causal | `is_causal=false` |
| Trained Block Size / Mask Token | `block_size=16`, `mask_token_id=999` |
| Dynamic Conv | `conv_kernel_size=4`, `conv_group_size=16` (`192` groups, proj `3072 -> 1536`) |
| CandidateSelector | `selector_rank=256`, `selector_top_k=32` |
| Target Layer IDs / Tap Mode | `[0, 10, 19, 29, 39]` / `"block_readout"` -> GGUF `target_layers=[1, 11, 20, 30, 40]` |
| Vocab / Shared Tensors | `262144` / untied; no `token_embd` or `lm_head` stored in drafter (reuses target's) |

Weight breakdown (BF16):
- `layers.0..4`: 5 x `295.81 MB` = `1479.05 MB` (`mlp.{gate,up,down}` 75.50 MB each, `q/o` 18.87 MB, `k/v` 6.29 MB, `{attention,mlp}_conv.kernel_projection` 9.44 MB)
- `candidate_selector.predecessor_codebook`: `[262144, 256]` = `134.22 MB`
- `candidate_selector.successor_codebook`: `[262144, 256]` = `134.22 MB`
- `candidate_selector.hidden_projection.weight`: `[256, 3072]` = `1.57 MB`
- `fc.weight`: `[3072, 15360]` = `94.37 MB`
- Norms and conv base kernels: `< 0.6 MB` total

Target compatibility (`~/Models/NemoChonk-Nano-95B-A7B.gguf`):
- `n_layer=40`, `n_embd=3072`, `n_vocab=262144`, `bos=1`, `eos=2`, `pad=11`, `hyper_connection.count=3`.
- Target `token_embd.weight` and `output.weight` are BF16 `[3072, 262144]` (`1610.61 MB` each).

## A2. Conversion and `block_readout` Verification

- Converter: `scripts/nemochonk/convert_dflash2.py` reads tokenizer metadata directly from the target GGUF, writes `arch=dflash` with `rope_pattern=[T,T,T,T,F]`, `sliding_window=4096`, `sliding_window_pattern=[T,T,T,T,F]`, `causal=false`, `target_layers=[1,11,20,30,40]`, 1D norms and 3D conv base kernels as F32, 2D matrices as BF16. Zero duplicated target embeddings or head.
- Output: `~/bench/n39/draft_bf16.gguf` (`1,863,193,472` bytes, `81` tensors, byte-exact round-trip verified with `mismatches=0`).
- Target feature extraction added in `src/models/nemochonk.cpp` behind `cparams.embeddings_layer_inp[il]` with `BEL_NEMO_TAP_MODE` for ablation.
- Reused existing `src/models/dflash.cpp` + `src/models/dflash2.cpp` (dynamic grouped convs, sliding-window iSWA, `no_rope_layers`, fused `mul_mat -> top_k -> get_rows` selector lattice, zero-copy `ctx_other` sharing).
- Standalone validation driver: `~/bench/n39/tap_probe.cpp` (`token_embd.weight` and `ffn_*_exps` on CPU, `BEL_NEMO_TAP_CACHE_MIB=512`, `NB35=1`, `MXFP4_FAST=0`, `BASINKV=0`, `block_size=16`, selector-only fused path `bd.logits=0`).

### `tap_mode` Ablation (`prose`, `n_gen=32`, 27 trials, BF16 drafter)

| Mode | Definition | `mean_commit_sel` | `sel_hits[0..4]` (/27) | `top32_hits[0..4]` (/27) |
|---|---|---:|---|---|
| **0 (default)** | `read(next.hc_attn_read, next.attn_norm)` (final: `hc_head_read, output_norm`) | **3.000** | **22, 18, 11, 9, 4** | **27, 26, 26, 24, 23** |
| 1 | unnormalized `next.hc_attn_read @ streams` | 2.815 | 22, 18, 9, 5, 2 | 26, 26, 24, 23, 20 |
| 2 | unnormalized `hc_head_read @ streams` | 2.296 | 19, 16, 7, 2, 3 | 26, 25, 23, 19, 16 |
| 3 | `read(hc_head_read, output_norm)` for all 5 | 2.556 | 20, 15, 9, 6, 3 | 27, 26, 24, 20, 21 |
| 4 | `mean(streams)` | 2.444 | 20, 15, 8, 3, 3 | 26, 26, 24, 22, 18 |
| 5 | unit `rms_norm(next.hc_attn_read @ streams)` | 3.000 | 21, 16, 12, 9, 7 | 27, 26, 25, 23, 24 |

Additional `tap_mode=0` checks:
- `prose`, `n_gen=48` (43 trials): `mean_commit_sel=3.093`, `sel_hits[0..4]=36/29/17/16/7`, `top32_hits[0..4]=43/42/42/39/37`, `draft_ms=10.70`, `inj_ms=0.57`.
- `code` (Fibonacci prompt), `n_gen=24` (19 trials): `mean_commit_sel=10.84`, `sel_hits[0..4]=19/19/18/17/16`. (Note: earlier `raw_hits=0` in the first code probe was due to `dflash2.cpp`'s fused selector path skipping raw `t_logits` host writeback, not a prediction error.)

Target norm inspection confirmed `blk.{1,11,20,30}.attn_norm` and `output_norm` vary substantially (means `0.53..1.92`, max `1.66..6.53`, min down to `-0.79`), distinguishing mode 0 from unit RMS mode 5. Mode 0 is set as default and will be double-checked against mode 5 over longer multi-domain runs in N39-B.

## A3. Initial Drafter Quantisation (`scripts/nemochonk/quant_draft.cpp`)

All variants preserve 1D norms and 3D conv base kernels in F32. Quantised variants keep `fc.weight`, `conv_proj.weight`, `selector_hidden.weight`, and `selector_{predecessor,successor}.weight` at `Q8_0` while quantising attention (`q,k,v,o`) and MLP (`gate,up,down`).

Matched `prose`, `tap_mode=0`, `n_gen=32` (27 trials, `CUDA0` target buffer `8086.37 MiB`):

| Drafter | File Size | `CUDA0` Buffer | Delta vs BF16 | `mean_commit_sel` | `sel_hits[0..4]` (/27) | `draft_ms` | `inj_ms` |
|---|---:|---:|---:|---:|---|---:|---:|
| `draft_bf16.gguf` | 1.8 GB | 1758.58 MiB | 0 MiB | 3.000 | 22, 18, 11, 9, 4 | 10.75 ms | 0.57 ms |
| `draft_q8_0.gguf` | 954 MB | 934.76 MiB | -823.8 MiB | 3.000 | 22, 18, 11, 9, 4 | 9.21 ms | 0.38 ms |
| `draft_q4_k.gguf` | 624 MB | 604.76 MiB | -1153.8 MiB | 2.963 | 22, 18, 10, 9, 5 | **7.90 ms** | **0.33 ms** |
| `draft_q4_0.gguf` | 624 MB | 604.76 MiB | -1153.8 MiB | **3.000** | 22, 18, 11, 8, 4 | 8.42 ms | **0.33 ms** |

Notes:
- `draft_q4_k` and `draft_q4_0` free `1153.8 MiB` of VRAM relative to BF16 (~360 extra GPU expert slots) while cutting draft pass latency by 22-27% and inject latency by 42%.
- Rough timing floor on RTX 3060 (360 GB/s): reading target BF16 `output.weight` (1.61 GB) accounts for ~4.5 ms of `draft_ms`, leaving only ~3.4 ms for all 5 DFlash2 layers, dynamic convs, and candidate selector.
- Further quantisation (`Q3_K`, `Q2_K`, mixed FFN/selector, and target `BF16WIN` `output.weight` sharing) will be evaluated end-to-end in N39-B/C alongside real expert residency displacement and committed tok/s.
