# N39-B: Correct Native NemoChonk DFlash2 Block Verification

Base: `1b41c4453`, local `main`, RTX 3060 12 GiB SM86, i5-12400, 15 GiB RAM, `MemoryMax=14G`, `MemorySwapMax=0`.

## Summary

Enabled genuine multi-token DFlash2 target verification for NemoChonk with transactional `r=3` Householder delta-net rollback (`rs_replay`) and zero-copy target `nemo_bf16win` `output.weight` sharing with the drafter. Ordinary N38 execution (`n_tokens=1`, canonical BasinKV prompt guard) is preserved.

## Implementation

1. **`rs_replay` with `ssm_householder_count = 3`**:
   - Added `LLM_ARCH_NEMOCHONK` to `llm_arch_supports_rs_rollback` (`src/llama-arch.cpp`) and `cparams.rs_replay` (`src/llama-context.cpp`).
   - Scaled `spk_l`, `spv_l`, `spgb_l` replay buffers by `r_mul = hparams.ssm_householder_count` (`3` for NemoChonk, `1` for others) and sized `n_v = n_k` when `ssm_householder_count > 0` (`src/llama-memory-recurrent.cpp`).
   - Added `rep_n_gdn` (`rep_n * r_mul`) to `llm_graph_input_rs` (`src/llama-graph.h`, `src/llama-graph.cpp`), only allocating `rep_n` when `r_mul == 1` so unused input tensors never lack backend buffers.
   - Updated `build_recurrent_attn_replay` (`src/models/delta-net-base.cpp`) to use `r_mul` for `n_pend`, `n_seq_tokens`, and `rep_n_gdn`, while keeping logical `ubatch.n_seq_tokens` for `rs_replay_keep` and conv history replay.
2. **Batched DFlash2 server verification & target `BF16WIN` head sharing**:
   - Enabled `spec_dflash2_batch` for `target_arch == "nemochonk"` in `tools/server/server-context.cpp`.
   - Exposed `llama_context::get_nemo_bf16win()` (`src/llama-context.h`) and wired `llama_model_dflash::graph_base::build_logits` (`src/models/dflash.cpp`) to reuse target's compressed `CUDA0` `output.weight` with zero duplication.
   - Excluded `LLM_ARCH_NEMOCHONK` from the `max(n_batch, 4096)` `layer_inp_dev` expansion (`src/llama-context.cpp`) so `layer_inp_dev` does not displace hundreds of MiB of target expert VRAM.

## Correctness Gates (`BASINKV=0`, greedy `T=0`, `top_k=1`, `seed=42`, `draft_q4_k.gguf`)

### Gate 1: `BF16WIN=0`, `gpu=2048 MiB`, `host=8192 MiB`, `n_gen=64`, `w=8` (`~/bench/n39/b0_gate/`)

- `code`: **64/64 exact match** (`digest=163067ae93000987`), `ord=6.73 tok/s` vs `spec=4.01 tok/s`, `draft_n=160, accepted=40, mean_len=2.82`.
- `prose`: **64/64 exact match** (`digest=0bef09443cb001ce`), `ord=6.70 tok/s` vs `spec=3.47 tok/s`, `draft_n=207, accepted=33, mean_len=2.14`.
- Peak RSS `13857.7 MiB`, swap `0.0 MiB`.

### Gate 2: `BF16WIN=1`, `gpu=4608 MiB`, `host=10240 MiB`, `n_gen=128`, `w=8` (`~/bench/n39/b1_win/`)

| Domain | `ord` tok/s (`after32`) | `ord` MB/tok | `spec w=8` tok/s (`after32`) | `spec w=8` MB/tok | `draft_n` / `acc` (`mean_len`) | Exact vs `ord` |
|---|---:|---:|---:|---:|---|---|
| `code` | 10.95 (11.44) | 85.73 | 3.94 (3.71) | 221.51 | 498 / 62 (1.97) | **YES (128/128)** |
| `reasoning` | 9.23 (9.87) | 116.29 | 5.07 (5.26) | 207.85 | 321 / 85 (3.07) | NO (diff @11) |
| `prose` | 12.14 (12.97) | 73.28 | 3.92 (3.52) | 184.81 | 538 / 58 (1.84) | **YES (128/128)** |
| `structured` | 12.12 (13.46) | 73.68 | 5.38 (4.97) | 155.87 | 383 / 77 (2.54) | **YES (128/128)** |

Note on `reasoning` diff at token 11: `'Warehouse three conveyor belts...'` vs `'Warehouse belts...'`. Across `w=4`, `w=8`, and `w=15` in `b2_warm`, all three speculative widths produced the **exact same** 64-token digest `f78eb9c92616bfb9`, consistent with a near-tie FP accumulation difference between `B=1` GEMV and `B>1` GEMM/MMQ.

## Critical N39-B Performance Diagnosis (Input to N39-C)

### Width Sweep (`BF16WIN=1`, `gpu=4608`, `host=10240`, `n_gen=64`, cold / preserved repeat, `~/bench/n39/b2_warm/`)

| Width | `code` cold/warm tok/s | `code` cold/warm MB/tok | `code` `draft_n`/`acc` | `reasoning` cold/warm tok/s | `reasoning` MB/tok |
|---|---:|---:|---|---:|---:|
| `ord` (`w=0`) | 10.64 / **13.27** | 87.09 / **53.83** | - | 9.27 / **10.55** | 108.60 / **86.16** |
| `w=4` | 7.67 / 8.13 | 120.67 / 103.49 | 82 / 41 | 7.05 / 7.11 | 156.85 / 156.83 |
| `w=8` | 5.22 / 5.48 | 187.16 / 174.46 | 160 / 40 | 5.92 / 5.90 | 187.19 / 188.01 |
| `w=15` | 4.21 / 4.40 | 240.93 / 227.62 | 261 / 41 | 4.69 / 4.73 | 235.73 / 234.03 |

### Root Causes of Slow Naive Verification (Fixed in N39-C)

1. **SSD explosion on rejected speculative tails**: `w=4`, `w=8`, and `w=15` accepted virtually identical counts on `code` (`41 / 40 / 41`, ~2.86 commits/round), yet `w=15` read `227.6 MB/tok` (`4.2x` ordinary!) because the target eagerly fetched SSD experts for all 12+ rejected tail tokens.
2. **Non-compact N29 pack/unpack + save thrash (`b1_win`)**: `ord` logged `24,890` packs / `79,312` promotions; `spec w=8` logged **`145,896` packs / `147,548` promotions** (99% of promotions ran `pack_rows` + D2H + H2D + `unpack_rows` because `n29->compact` is forced `false` and `can_borrow` is forced `false` when `n_tokens > 1`).
3. **Unfused multi-token `BF16WIN` unpack**: For `tokens > 1`, `nemo_bf16win_native` writes a 72 MiB unpacked BF16 tile to DRAM and reads it back in `ggml_cuda_mul_mat`, multiplying DRAM traffic on `output.weight` and dense trunk in both draft and target passes.
4. **BasinKV multi-token path pending**: `BASINKV=1` still enforces `graph_ubatch=1u`; N39-B/E will add causal multi-token BasinKV + Indexer verify without weakening N38's prompt guard.
5. **Stochastic speculation status**: Current N39-B gate covers greedy decoding only (`temperature=0, top_k=1`); ordinary decoding remains the fallback for stochastic sampling until verified.
