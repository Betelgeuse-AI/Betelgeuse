# N39-E: Causal Multi-Token BasinKV, Indexer Infinity & Continuum Speculative Audit

Base: `f3e5154d8` (N39-D), local `main`, RTX 3060 12 GiB SM86, `MemoryMax=14G`, `MemorySwapMax=0`, `draft_q4_k.gguf`.

## Summary

N39-E implements genuine causal multi-token verification (`2 <= B <= 16`) for BasinKV (`zc` and `sub_zc_mt` with union sub-page pinning and deduplicated SSD batch loading) and Lightning Indexer Infinity (`idx_inf_stage1_mt_kernel` scanning 6-bit keys once per `QT=4` query tile), while keeping N38's `graph_ubatch=1u` prompt guard intact. Short-context Gate 1 (`BASINKV=1`, `4K`) passed **256/256 exact greedy parity**, and adaptive `e1_4k_bkv_adapt` beat ordinary `BASINKV=1` on `structured` (`10.275` vs `10.253 tok/s`, `after32: 12.311` vs `10.828 tok/s`).

Long-context speculative runs on existing Continuum checkpoints hit an exact, documented `recurrent_v1` schema incompatibility (`rs_replay` enabled vs checkpoints saved without replay buffers), plus the previously audited absence of DFlash2 target hidden features in Continuum v1 manifests. No long-context prefill was repeated, and all existing checkpoints and manifests were preserved untouched.

## Implementation

1. **Narrow N38 prompt-guard bypass** (`src/llama-context.cpp`):
   - `graph_ubatch` switches from `1u` to `cparams.n_ubatch` strictly when `verify && nemo_basinkv && cparams.causal_attn && 2 <= n_tokens_all <= 16 && (is_zc_enabled() || is_sub_zc_enabled())`.
2. **Causal multi-token `build_mqa` fix** (`src/models/nemochonk.cpp`):
   - Fixed the N38-class guard `if (hyb_ctx && hyb_ctx->has_dummy_attn() && !(nemo_basinkv && (n_tokens == 1 || bkv_mt_ok)))` (initial Gate 1 run without this fix bypassed attention on `n_tokens >= 2` and diverged at `code@5` / `structured@4`).
   - Wired `n_tokens <= 16` into `nemo_idx_inf_topk`, `nemo_basinkv_mqa_zc`, and `nemo_basinkv_mqa_sub_zc_mt`.
   - Passed `llama_basinkv::get_sub_zc_mt_cbs()` pointer to stay within `GGML_MAX_OP_PARAMS` (`64 B`, `8` int32 params after `GGML_INTERNAL_OP_PARAMS=8`).
3. **Multi-token `sub_zc_mt` & `zc`** (`src/llama-basinkv.{h,cpp}`, `ggml/src/ggml-cuda/internal-ops.cu`, `ggml/src/ggml-cuda/ggml-cuda.cu`):
   - `decode_append_gather_sub_zc_mt_cb` supports `kv4k`, `kv1k`, and 4 KiB sub-pages with union pinning and one coalesced `load_sub_slots_batch` across all `B` verify tokens; returns `-2` for clean per-token fallback if pool capacity is exceeded.
   - `nemo_basinkv_mqa_zc_forward` appends `0..B-1` in order, then executes Split-K causal MQA for each query `t`.
   - Added `nemo_basinkv_mqa_sub_zc_mt` and `nemo_idx_inf_topk` to the CUDA graph exclusion list (`ggml/src/ggml-cuda/ggml-cuda.cu`, fixing `operation not permitted when stream is capturing` observed on `e2_128k_ord`).
4. **Tiled Indexer Infinity verify** (`ggml/src/ggml-cuda/idx-infinity.cu`):
   - Added `idx_inf_stage1_mt_kernel<USE_SUBSET_CS, QT=4>` (`8.6 KiB` shared memory, `32 MiB` VRAM for `d_lb1/d_ub1` at 1M) to scan 6-bit keys once per tile of up to 4 queries, preserving exact Stage 2/3 verification per query.
5. **`n_keep_tail` guard for `n_ubatch=1`** (`src/llama-memory-hybrid-idx.cpp`, `src/llama-memory-recurrent.cpp`):
   - Passes `keep_tail = 0` when `n_ubatch <= n_rs_seq + 1` so `BASINKV=1` prompt prefill (`graph_ubatch=1`) does not trip `GGML_ASSERT(n_ubatch > n_keep_tail)` when `rs_replay` is enabled.

## Gate 1: `4K` `BASINKV=1` Exactness & Speed (`gpu=4608, host=8192, bkv_ram=256, ZC=1, n_gen=64`)

| Config | `code` tok/s (a32) | `code` acc/gen | `code` exact | `structured` tok/s (a32) | `structured` acc/gen | `structured` exact | `peak_rss` MiB |
|---|---:|---|---:|---:|---|---:|---:|
| `e1_4k_bkv_ord` (`w=0`) | **9.910** (10.338) | - | ref (`163067ae93000987`) | 10.253 (10.828) | - | ref (`a0bd6cb5ce3eeeb0`) | 9,626.1 |
| `e1_4k_bkv_w4` (`w=4`) | 8.196 (8.933) | 40/84 | **YES (64/64)** | 9.410 (9.451) | 44/69 | **YES (64/64)** | 9,588.0 |
| `e1_4k_bkv_adapt` (`cap=8, reuse=0`) | 9.170 (9.565) | 28/33 (84.8%) | **YES (64/64)** | **10.275 (12.311)** | 39/45 (86.7%) | **YES (64/64)** | 9,751.0 |

Swap remained `0.0 MiB` across all three runs.

## Continuum Checkpoint & Draft-Memory Audit

Inspected all 8 Continuum v1 manifests under `/home/zyxciss/.cache/betelgeuse/continuum/manifests/` (`nemo_{4k,16k,32k,64k,128k,256k,512k,1m}_analysis_v1`, incl. canonical 128K `529d1a192cba7120eb027df9c521715a2b83aa100508ee2125be0e8d14478e13` and 1M `d6ebe270dae1f42264c2e69d83062e23f2925a956ae9c8bd63f6041e83b3d152`, `1,047,552` tokens):
- Every manifest contains only `tokens_i32`, `kv_cells_meta_v1`, `basinkv_meta_v1`, `basinkv_chunk_v1`, `recurrent_v1` (`56,820,500 B`), `kv_cache_v1` (`idx_kv`), `f32_vector` (`logits`), and optional `sampler_state_v1`. **None contain DFlash2 target hidden features.**
- From `~/Models/NemoChonk-Nano-95B-A7B-DFlash2/config.json`: 4 layers are `sliding_attention` (`sliding_window=4096`, `64 MiB` F16 total) and layer 4 is `full_attention` (`no_rope_layers=[4]`, `8` KV heads x `128` dim x `2` x `2 B` = **`4 KiB/tok`** -> `512 MiB` F16 / `128 MiB` Q4_0 at 128K, `4.0 GiB` F16 / `1.0 GiB` Q4_0 at 1M).
- Raw 5-layer target taps (`5 * 3072 * 2 B = 30 KiB/tok`) would require `3.84 GiB` at 128K and `30.72 GiB` at 1M (exceeding free disk `34 GiB`). Storing projected `ctx_dft` KV directly (`64 MiB` SWA tail + `1.0 GiB` Q4_0 layer 4 at 1M) is `30x` smaller.

### Continuum `128K` Baseline & Exact Blocker (`~/bench/n39/e2_128k_*/`)

- `e2_128k_ord` (`nemo_128k_analysis_v1`, `gpu=4096, host=7168, bkv_ram=256, kv4k_128k.bin, idx_inf s2_bits=8`, `n_gen=64`):
  - **PASS**: `restore=1,025.4 ms`, `ttft=38.3 ms`, `overall=4.645 tok/s`, `after32=6.645 tok/s`, `p10_16=3.874 tok/s`, `nvme=253.95 MB/tok`, `vram=10,131 MiB`, `peak_rss=10,543.5 MiB`, `swap=0`, `digest=84074b3180a794a2`.
- `e2_128k_w4` (`draft_q4_k`, `n_max=4`, `draft_kv=q4_0`):
  - **BLOCKED at `/continuum/restore`**:
    ```
    state_read_data: mismatched layer count (0 instead of 40)
    ggml-backend.cpp:766: GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds") failed
    ```
  - Root cause: `nemo_{128k,256k,512k,1m}_analysis_v1` were saved under ordinary decode (`rs_replay=false`, `n_rs_seq=0`, `recurrent_v1` = `56.8 MiB`). Loading `bel-server` with `dflash2` sets `rs_replay=true` (`r_mul=3` adds `spk_l/spv_l/spgb_l` tensors to `llama_memory_recurrent`), so the raw `recurrent_v1` blob layout does not match.

## Status & Continuation Plan

- Completed: causal MT BasinKV (`zc`, `sub_zc_mt`), tiled `QT=4` Indexer Infinity verify, `nemo_idx_inf_topk` CUDA graph guard, `n_keep_tail` fix, Gate 1 **256/256 exact**, Continuum manifest & draft-KV memory audit, `128K` ordinary baseline (`e2_128k_ord`).
- Pending (paused at 12% 5-hr quota for clean wrap-up):
  1. Teach `llama_memory_recurrent::state_read_data` (or Continuum `recurrent_v1` import) to detect `n_rs_seq == 0` blobs and zero-initialize replay buffers when `rs_replay=true`, unblocking `/continuum/restore` for ALL existing v1 checkpoints without re-prefill.
  2. Run `n39e_continuum.py` across `32K, 64K, 128K, 256K, 512K, 1M` (`ord` vs `w=2/4` vs `adaptive`, testing `sub_zc_mt` and `idx_inf_stage1_mt_kernel` live).
  3. Add separately versioned, content-addressed `dflash2_kv_v1` artifact to Continuum if one-time feature reconstruction is performed, and measure cold-draft vs restored-draft acceptance delta.
  4. Validate stochastic sampling rejection semantics (currently greedy speculation only; ordinary decode remains the canonical fallback).
  5. Repeat near-1M retrieval check once (1) and (2) complete.
