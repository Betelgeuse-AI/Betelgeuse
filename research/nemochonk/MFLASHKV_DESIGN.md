# NemoChonk BasinKV, MFlashKV, and LLaMAhead Architecture Design

Status: design handoff for a focused follow-up Astra session (no large-scale KV predictor training or extensive KV-cache implementation during the N13 native decode sprint).

## 1. Exact NemoChonk KV, Indexer, and Recurrent State

Verified directly from `~/Models/NemoChonk-Nano-95B-A7B.gguf`, `src/models/nemochonk.cpp`, and `build-nemo/bin/bel-server` startup logs at `-c 4096`.

### Layer topology (40 blocks total)
- **8 MQA sparse-attention layers**: `[3, 7, 12, 17, 22, 27, 32, 36]` (spaced by 4-5 layers).
- **32 Gated DeltaNet recurrent layers**: all remaining layers.
- **28 MoE layers**: `[3..5, 7..10, 12..15, 17..20, 22..25, 27..30, 32..34, 36..37]`.
- **12 dense FFN layers**: `[0, 1, 2, 6, 11, 16, 21, 26, 31, 35, 38, 39]`.
- **Native max context**: `1,048,576` tokens (1M).

### Exact per-token and constant state bytes (F16 KV/indexer, native path)
- **Attention KV (`n_attn=8, n_head=16, n_head_kv=1, d_k=256, d_v=256, F16`)**:
  - Per attention layer: `K = 256 * 2 = 512 B/tok`, `V = 256 * 2 = 512 B/tok` -> **`1,024 B/tok/layer`**.
  - All 8 attention layers: **`8,192 B/tok` (8.0 KiB/tok)**.
  - Exact 4 KiB NVMe page alignment: **4 tokens per page per layer** (single K+V page read).
  - Verified at `-c 4096`: `CUDA0 KV buffer size = 32.00 MiB`.
- **Lightning indexer cache (`idx_h=4` query heads, `1` key head stored, `idx_d=128, top_k=2048, F16`)**:
  - Per attention layer: `1 * 128 * 2 = 256 B/tok/layer`.
  - All 8 attention layers: **`2,048 B/tok` (2.0 KiB/tok)**.
  - Exact 4 KiB page holds **16 indexer keys per layer**.
  - Verified at `-c 4096`: `CUDA0 KV buffer size = 8.00 MiB`.
- **Recurrent state (`32` Gated DeltaNet layers, `ssm_n_group=24, d_state=128, d_inner=1536, d_conv=4, householder=3`)**:
  - **Context-independent**: **`54.19 MiB`** total (`CUDA0 RS buffer size = 54.19 MiB`).
- **Context-independent model/expert buffers** (for unified budget accounting):
  - `CUDA0` dense non-packed weights: `226.37 MiB`.
  - `CUDA0` `nemo_bf16win` packed weights (313 matrices, bit-exact): `5,590.5 MiB`.
  - `CUDA0` compute buffer: `12.26 MiB`.
  - `CUDA0` MoE expert pool: `5,501.63 MiB` (`1,725` slots).
  - `CUDA_Host` output buffer: `1.00 MiB`.
  - Free VRAM margin at `-c 4096`: `~212-222 MiB` (cannot absorb KV growth without eating the expert pool!).

### Exact memory scaling (allocated, native F16, zero extra quantization)

| Context | Attention KV (8L) | Indexer Keys (8L) | Recurrent State (32L) | Total State | % of 12 GiB VRAM |
|---:|---:|---:|---:|---:|---:|
| 4K (4,096) | 32.00 MiB | 8.00 MiB | 54.19 MiB | 94.19 MiB (0.09 GiB) | 0.8% |
| 16K (16,384) | 128.00 MiB | 32.00 MiB | 54.19 MiB | 214.19 MiB (0.21 GiB) | 1.8% |
| 32K (32,768) | 256.00 MiB | 64.00 MiB | 54.19 MiB | 374.19 MiB (0.37 GiB) | 3.1% |
| 64K (65,536) | 512.00 MiB | 128.00 MiB | 54.19 MiB | 694.19 MiB (0.68 GiB) | 5.8% |
| 128K (131,072) | 1,024.00 MiB | 256.00 MiB | 54.19 MiB | 1,334.19 MiB (1.30 GiB) | 11.1% |
| 256K (262,144) | 2,048.00 MiB | 512.00 MiB | 54.19 MiB | 2,614.19 MiB (2.55 GiB) | 21.8% |
| 512K (524,288) | 4,096.00 MiB | 1,024.00 MiB | 54.19 MiB | 5,174.19 MiB (5.05 GiB) | 43.1% |
| 1M (1,048,576) | 8,192.00 MiB | 2,048.00 MiB | 54.19 MiB | 10,294.19 MiB (10.05 GiB) | 85.8% |

Note: At 1M context, **unpaged attention KV + indexer alone consumes 10.00 GiB**, which would collapse the entire `5.50 GiB` GPU expert pool and overflow the `14G` `MemoryMax` host budget. Notice however the difference between *allocated* context and *active sparse payload*:
- `indexer_top_k = 2,048` means every attention layer attends to **at most 2,048 historical tokens** per decode step.
- Total active KV payload across all 8 layers is **`2,048 * 8,192 B = 16.00 MiB` (`16.78 MB`)** - **independent of context length** once `n_kv > 2,048`.

### Sparse attention selection semantics (`src/models/nemochonk.cpp:321-352`)
1. `build_indexer_mask` projects `x -> k` (`1 x 128`), applies LayerNorm (`indexer_k_norm`), appends `k` to `cache->get_k(il)`.
2. When `cache->get_n_kv() <= 2048`, full causal attention is used (returns `nullptr` mask).
3. Otherwise, `ggml_lightning_indexer(q [128, 4, tokens, streams], keys [128, 1, n_kv, streams], weights [4, tokens, 1, streams], mask)` scores **every individual historical token** (NO k-pool block grouping, unlike `qwen4exp` QSA!).
4. `ggml_top_k(scores, 2048)` selects the exact top-2048 tokens; `build_top_k_mask` masks all others to `-inf`.
5. **Can we fetch only selected historical KV payloads while preserving exact indexer semantics?**
   - **YES for K/V payloads**: exact `top_k` produces the exact set of 2,048 token IDs per layer before `build_attn` reads K and V. Fetching only missing K/V pages (exact 4-token / 4 KiB pages) produces **bit-exact** attention outputs.
   - **Caveat for the indexer itself**: because NemoChonk scores every individual token (no pooling) and `ggml_lightning_indexer` runs across all `0..n_kv-1` keys, exact native indexing requires scanning all `n_kv` indexer keys (`2.0 GiB` at 1M context!). On RTX 3060 (360 GB/s), scanning `2.0 GiB` of F16 indexer keys takes `~5.7 ms/tok` - **and** storing `2.0 GiB` in VRAM would steal `~640` GPU expert slots! Therefore at 256K-1M, either:
     - Keep indexer keys in **bounded pinned host RAM** (at 1M: `2.0 GiB` host -> steals ~640 host expert slots, wait: scanning over PCIe at 23 GB/s takes `87 ms/tok` - too slow!) OR
     - **GPU-resident SSD-free compressed exact/lossless indexer?**, OR **tiered indexer** where recent + basin-pinned indexer keys stay on GPU (`128-256 MiB` = 64K-128K tokens exact on GPU!), and older cold indexer pages are scored via exact asynchronous CPU/SSD block scan or exact lossless exponent-window packing (at 1M, even 10.5 bpw BF16/F16 saves ~35% -> ~1.3 GiB, still large).
     - **Key architectural takeaway for Astra**: KV payload offloading is **immediately exact and cheap** (16 MiB active, `< 1-2 MB/tok` incremental misses with a 64-128 MiB GPU KV hot pool!). The **real 512K-1M bottleneck** in NemoChonk is the **`2.0 GiB` unpooled exact indexer scan**, NOT the `8.0 GiB` KV payloads!

### Compatibility with existing `llama_memory_hybrid_idx` and historical BasinKV
- `src/llama-memory-hybrid-idx.h` already implements `host_attn` (`qsa_host::store`) and `compact_store` (bounded GPU raw ring + host mirror), **currently gated to `LLM_ARCH_QWEN4EXP` (`kpool=4`, `Q4_0`)**.
- NemoChonk differs in two ways: (1) unpooled exact per-token F16 indexer (`kpool=1`, `F16`, `top_k=2048`), (2) `n_attn=8` MQA layers (`K+V = 1,024 B/tok/layer`, exactly 4 tokens per 4 KiB page).
- Historical BasinKV concepts (bounded GPU hot window + host staging + SSD-backed cold pages + strict separation from the MoE expert pool) map directly onto NemoChonk K/V storage, provided the indexer tiering question above is resolved without approximate attention or extra quantization.

## 2. MiniMax MFlashKV (`arXiv:2612.09588`, `github.com/MiniMax-AI/MFlashKV`) Analysis

### Mechanisms worth adapting to local NVMe + SM86
1. **Page-aligned 4 KiB KV storage**: matches NemoChonk **exactly** (`4 tokens * 1,024 B/tok/layer = 4,096 B` per K+V page -> 1 SQE `O_DIRECT` read per missing page, matching our validated NNS1 pattern).
2. **Shared GPU KV residency pool (`PureLRU` concept)**: instead of pre-allocating `max_ctx * 8 KiB` per layer, allocate a **fixed bounded pool** (e.g. `128-256 MiB`, holding `16K-32K` layer-token pairs across the 8 attention layers - strictly decoupled from the `5.50 GiB` MoE expert pool!).
3. **Prefill-driven decode cache warming**: retain the final prefill step's top-2048 selected pages in the GPU KV pool so the first decode token suffers near-zero cold KV misses.
4. **Cache planning and deadline scheduling**: unify KV page misses and MoE expert misses inside a single `io_uring` scheduler with per-layer deadlines (attention layers `[3, 7, 12, 17, 22, 27, 32, 36]` have known exact execution order relative to the 28 MoE layers!).
5. **Asynchronous SSD delivery + bounded host staging**: reuse `llama_nemo_pager`'s pinned `O_DIRECT` `io_uring` staging ring with separate tag bits (`KV_TAG` vs `PF_TAG` vs demand expert tag).

### Assumptions incompatible with our hardware (do NOT port verbatim)
1. **Retrained 2-layer lookahead indexer inside the base model**: we do NOT retrain NemoChonk weights. Our frozen model only produces exact `top_k=2048` at layer `il`. Substitute **LLaMAhead** (below) as a prefetch-only oracle with exact corrective reads on misses.
2. **GPU-driven RoCEv2 / DOCA GPUNetIO / mlx5 / UDMA direct-to-remote-SSD transport**: RTX 3060 consumer SM86 on Linux with a single local Foxin NVMe (`btrfs`) lacks GDS/GPUNetIO/RDMA. Use host-mediated `io_uring` `O_DIRECT` (already proven at `2.234 GB/s`, 1 SQE/page) with pinned DMA staging (`23.4 GB/s` H2D).
3. **Host-DRAM-free design**: on a single 15 GiB host + 12 GiB GPU box, a **strictly bounded** host KV cache (e.g. `256-512 MiB` carved from the shared unified budget) absorbs short reuse bursts between GPU eviction and NVMe reads.
4. **Compressed-index HBM assumption**: MiniMax trains a compressed index jointly with the model. Any NemoChonk index compression must remain lossless/exact (no quality drift).

## 3. LLaMAhead - Frozen-Model KV Selection Prediction

Design analogue of N10-R (frozen-router residual oracle), adapted for NemoChonk's 8 sparse-attention layers (`[3, 7, 12, 17, 22, 27, 32, 36]`):

- **Authoritative semantics**: The original NemoChonk `ggml_lightning_indexer` + `ggml_top_k(2048)` remains **100% authoritative**. LLaMAhead predictions ONLY trigger speculative SSD prefetch and residency hints. Any unpredicted token selected by the true indexer triggers an exact corrective `O_DIRECT` read. Zero quality drift.
- **Frozen-indexer residual architecture**:
  - Input: causal hidden state `h_{src}` from an earlier layer (`horizon = 1, 2, 3, or 4` layers ahead of target attention layer `tgt`).
  - Adapter: lightweight residual MLP or low-rank adapter (`scale_only` or `scale_lr`, rank `r=32..64`, FP16/F32) mapping `h_{src} -> h_hat_{tgt}` (matching N10-R's proven design).
  - Readout: pass `h_hat_{tgt}` through the **frozen** native `indexer_q_norm`, `indexer_attn_q_b`, and `indexer_proj` of layer `tgt`, then score against the historical indexer keys to produce prefetch candidate page IDs.
  - Because attention layers are separated by 4-5 layers, **`h=4` uses the immediately preceding attention layer's output (or `h=1..3` uses intermediate recurrent layers!)** - giving **1.5 to 4.0 ms** of lead time per layer to hide 4 KiB NVMe page reads (`~2-10 us` each at QD32!).
- **Required training traces (DO NOT collect now; postponed until after 20+ tok/s milestone)**:
  - Long populated-context sessions (16K, 64K, 128K+) covering code, reasoning, prose, and multi-turn tool use.
  - Saved per attention layer `il in {3, 7, 12, 17, 22, 27, 32, 36}`:
    - Hidden states at `il - h` (`h in {1, 2, 3, 4}`).
    - Ground-truth `indexer_top_k` (`2,048` exact token IDs) and optionally top-K scores for soft distillation loss.
- **Evaluation metrics**:
  - Page recall@2048 / recall@2560 (measured at 4-token page granularity, not token granularity!).
  - Prefetch precision (fraction of prefetched pages actually selected by true `top_k`).
  - On-time rate (fraction of predicted misses completed before `build_attn` executes).
  - Corrective physical SSD reads per decode token (**target: `< 5 MB/tok`**, ideally `< 1-2 MB/tok` once GPU hot pool captures temporal locality across adjacent tokens).
  - End-to-end mixed expert+KV `tok/s` at progressively populated contexts (4K -> 16K -> 32K -> 64K -> 128K -> 256K -> 512K -> 1M).

## 4. Prefill and Decode Architecture Summary

### Prefill
- Layer-major KV production and consumption for chunks (`-b 32 -ub 32` or larger).
- Batched asynchronous writes of completed 4-token (4 KiB) pages to the SSD-backed context file via `io_uring` (separate write queue, never blocking compute).
- Deduplicate selected historical 4 KiB pages across all query positions in a prefill ubatch before issuing reads.
- Append-prefill restores only the `54.19 MiB` recurrent state + indexer tail + warm pages; historical KV pages stay on SSD until selected.
- Seed the GPU KV hot pool from the final prefill step's top-2048 selections.

### Decode
- Single unified `io_uring` scheduler and bounded memory budget across both MoE experts (`3,342,336 B`/pair) and KV pages (`4,096 B`/page).
- Strict VRAM partition: expert pool reservation is protected and must NOT shrink silently as context grows.
- Priority ordering: (1) demand MoE experts & corrective KV pages (critical path), (2) deadline-ordered LLaMAhead KV prefetches, (3) N10-R MoE expert prefetches (gated when demand I/O saturates).
- Mixed I/O benchmark requirements: report expert SSD MB/tok, KV SSD MB/tok, read amplification, write traffic, page hit rate, exposed wait ms/tok, and steady-state VRAM/host RSS at each populated context length. Never claim 1M support from allocation-only tests.

## 5. Open Questions for Future Astra Session
1. Exact unpooled `2.0 GiB` indexer scan strategy at 512K-1M context (exact lossless packing + bounded GPU slab vs exact two-stage block-bound pruning that mathematically guarantees zero dropped top-2048 tokens).
2. Optimal VRAM split between GPU expert pool (`5.50 GiB` today) and GPU KV hot pool (`64-192 MiB`) given the measured SSD cost ratio (`1` expert miss = `816` KV pages!).
3. Exact unified `io_uring` SQE budget / priority arbitration between `3.34 MB` expert reads and `4 KiB` KV page reads on the Foxin NVMe (avoiding head-of-line blocking).
