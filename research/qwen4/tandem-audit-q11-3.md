# Q11.3: recurrent replay fix qualification and Tandem.cpp v0.7.0 audit

## 1. Recurrent replay fix (3adc4e2a5) — qualified and integrated

Patch: `ggml/src/ggml-cuda/gated_delta_net.cu`, `ggml_cuda_op_gated_delta_net_fused_cache`.
When a multi-token GDN op writes state in place (`dst->src[5]->data == cache.data`),
has snapshot slots K=1 and no replay inputs (`in_dst[0] == nullptr`), the fix runs
the unfused impl (state to the dst tail scratch) and copies the single resulting
state slot back with one D2D `cudaMemcpyAsync` on the compute stream.

Source audit:
- Scratch capacity: the unfused impl writes state at `dst + S_v*H*n_tokens*n_seqs`
  with slot stride `S_v*S_v*H*n_seqs` (`gated_delta_net.cu` impl), i.e. the dst
  tensor the graph builder sized for the fused op already contains the state slot.
- Copy size: `(S_v*S_v*H*n_seqs) * sizeof(float)` = exactly one state slot for all
  seqs, matching the unfused graph's following CPY scatter for K=1 and the cache
  tensor layout `[S_v, S_v, H, n_seqs]` (slot stride from the fusion matcher,
  `fusion.cu` `ggml_cuda_try_gdn_cache_fusion`).
- Stream ordering: impl kernels and the copy are both enqueued on `ctx.stream()`;
  under CUDA graph capture the copy is a graph node ordered after the kernels.
  Lifetime is safe: dst lives until graph completion, as with the unfused CPY.
- Partial overlap: cache/state views are slice-aligned multiples of the slot
  stride, so exact pointer equality is the only overlap case for equal-size
  slices; disjoint slices cannot alias. Residual scope limits, deliberately not
  changed by the fix: K>1 snapshot slots and the rs_replay pending-inputs path
  (`in_dst[0] != nullptr`) still take the fused in-place path. No evidence of
  overlap there (multi-slot rotation is designed for it; replay writes pending
  rows separately), but neither is covered by the reproducer below.
- Fusion on/off: the fix path uses the unfused impl, so its arithmetic is the
  reference unfused arithmetic plus one copy. Cross-mode parity is NOT complete:
  fused multi-token, unfused multi-token and per-token executions still produce
  different logits from each other in the reproducer (pre-existing on both
  builds, unfused pp vs tg included). See Residual blocker.

Measured (isolated builds, lock held, no-callback reproducer `bisect-snap`):
- Pre-fix: trunc_replay_vs_fresh max_abs=6.294667 (top1 37013 vs 36903), snap-only match.
- Fix, two consecutive runs: max_abs=0.000000 both modes (top1 334).
- Ruled out during qualification: launch blocking, compact IDs off, overlap off,
  HC-post off, short-MMVQ off, synchronize at seq_rm entry (all unchanged).

Existing tests on the integrated tree: test-decode-bank-shrink PASS (top1 match
after shrink+restore), test-qsa-migration-parity PASS (worst_max_abs=0.0 all
pairs), test-qsa-selector PASS (8680 rows, 0 mismatched), test-moe-cache-floor
PASS. Production server check: sequence B→A→B slot reuse matches on first token
(server clears slot and reprocesses on partial truncate here, so this exercises
consistency, not the restore path itself).

Permanent regression coverage: `tests/test-recurrent-replay.cpp` registered in
`tests/CMakeLists.txt` (SKIP_RETURN_CODE 77 without a model). It fails on the
pre-fix build (exit 1, max_abs 6.294667) and passes on the integrated build.
Note the trigger requires its registered-but-inactive eval callback (graph
liveness); with a null callback the same sequence does not diverge pre-fix.

Residual blocker for Gimmy (separate from this fix): execution-mode divergence
of GDN results (chunked unfused top1 12589 vs chunked fused-fixed 334 vs
per-token 220 on the reproducer; unfused pp vs tg also disagree). One of these
paths miscomputes recurrent state; CPU reference execution is the first step
to identify which. This does not block the aliasing fix, which strictly removes
a demonstrated corruption class, but full correctness closure needs it.

Integration: cherry-picked onto local main as `183fa27af`, regression test as
`5baaa983f`; main fast-forwarded to `5baaa983f`. Fix branch preserved.

## 2. Tandem.cpp identification

Source: https://github.com/ewhacc/tandem.cpp, cloned to a separate research
directory (not merged). v0.7.0 = `e3c76c5b21c74beb215fbae27c4e229fa22587e4`
(2026-12-14), a full fork on llama.cpp `0a069810e` (2026-12-05) plus tandem
commits `a5ff14552..e3c76c5b2` (and patch-era history joined at `4220f7f53`).
Diff vs base: 80 files, +22821/-1934, dominated by a rewritten
`src/llama-moe-cache.cpp` (+9555 lines). Licence: MIT (ggml authors +
ewhacc tandem changes), compatible with Betelgeuse; attribution required for
any ported code. No Blackwell-only intrinsics found in ggml-cuda at v0.7.0
(no sm_90/sm_100/tcgen05/wgmma/TMA hits); kernels are generic warp CUDA.

Reported numbers context: the 266 tok/s headline is MTP on a 16 GB card with
64 GB RAM (different hardware/config from ours); the 85 tok/s low-memory result
is also MTP. Ordinary (non-MTP) tandem numbers on comparable hardware are not
directly published for RTX 3060.

## 3. Ordinary-decode audit (mechanism vs Betelgeuse equivalent)

Frequency eviction: Tandem `LLAMA_MOE_VRAM_FREQ` decayed use-counts with
`freq_victim` (`llama-moe-cache.cpp:410-510`, v0.7 commit) for hybrid CPU-share
decode, plus a transient pool (`LLAMA_MOE_VRAM_FREQ_TRANSIENT`): experts the
frequency test rejects are uploaded into pool slots for that call only instead
of evicting residents. Betelgeuse: ClassLRU with decayed CRF classes
(`src/llama-moe-cache-lru.h`, half-life 128 tokens) already provides
frequency-aware eviction for the dynamic banks. Missing equivalent: the
transient bypass (every miss currently inserts and evicts).
Verdict: eviction equivalent; transient admission is a candidate (C4).

Exclusive host/GPU residency + arena: Tandem store mode gives every expert
exactly one home (VRAM slot xor RAM arena slot, O_DIRECT reads into arena cold
end) when experts exceed RAM (`llama-moe-cache.h:102-118`, commit `b99ba1aa2`).
Betelgeuse: pinned cold backing now sole-resident after mapped-page reclaim
(main commit from Q11.2 lineage); Tier-1 uses buffered pread into a staging
buffer then H2D (two hops, page-cache churn). Verdict: arena direct fills are
a Tier-1-only candidate (C5); under full pin we already match exclusivity.

Async migration / flex lending: Tandem flex lending releases VRAM bank pages
to prompt compute buffers during prefill (VMM, same-address remap;
`llama-moe-cache.h:102`). Betelgeuse governor bank shrink does the same job
(dynamic 327->94 slots under pressure, tested). Equivalent.

Packed routing readbacks + packed uploads: backend procs
`ggml_backend_get_tensors_packed` / `set_tensors_packed`
(`ggml-cuda.cu:3631,3856`, commit `8fba59224`): many small copies batched into
one kernel via a pinned staging slot. Used for routing readbacks
(`LLAMA_MOE_RB_PACK`, default on) and host input uploads. Betelgeuse: per-layer
slot-map uploads and router readbacks through the copy callback (doorbell/pull
paths exist for managed mode but ordinary DMA mode syncs per layer). Candidate C2.

Quantised activation reuse: Tandem goes beyond Betelgeuse's `BEL_MMQ_Q8_CACHE`
(input-side caching) with producer-side fusion: `ggml_cuda_norm_mul_q8_fuse`
and `ggml_cuda_gated_norm_fuse` (sigmoid gate into q8_1 cache) in v0.7.0
(`ggml-cuda.cu`, envs `GGML_CUDA_NORM_MUL_Q8_FUSE`, `GGML_CUDA_GATED_NORM_FUSE`,
`GGML_CUDA_Q8_CACHE`). Written bits claim-identical to quantize_q8_1 arithmetic.
Candidate C1 (combined).

Fused kernels (v0.7.0): `gdn_gates_fused` (ADD→SOFTPLUS→MUL + SIGMOID beta in
one kernel) and `gdn_conv_cat_fused` in `hc-fused.cu`; concat.cu changes.
Betelgeuse has HC post fusion (`d083dae5c`) but not the GDN gates/conv fusions.
Candidate C3.

Host input batching: tandem packs graph inputs via set_tensors_packed (above);
automatic 4096/8192-token prompt batches in context code. Betelgeuse: fixed
2048 batch in profiles + auto prefill ubatch probe (main). Prompt batching is
a prefill concern; decode impact is via C2 only.

Shape-keyed CUDA graphs: `GGML_CUDA_GRAPH_KEY_STRUCT` compares what captured
kernels use rather than tensor structs, reducing rebuilds across allocator
churn (`ggml-cuda.cu` graph cache). Betelgeuse ggml graph cache keys on graph
hash; observed reallocs are few in direct mode (1-2) but grow in host-backed
long prefill (67 at 128K). Candidate C6, long-context mainly.

CPU/GPU partitioning: Tandem auto CPU-share tuner with remembered setting and
an A/B gate (`a92ffbd90`, hybrid mode in moe-cache). Betelgeuse fixed-layout
requires cpu_share=0; governor resizes banks instead. Not applicable to the
ordinary all-GPU profile; revisit only for memory-forced profiles.

Layer-streamed prefill: Tandem streams prefill layer-by-layer (each expert
read once per prompt) and pre-reads the next layer during the current one
(v0.4.0/v0.5.3). Betelgeuse has prefill-phase streaming infrastructure but it
is dormant for Qwen4 (causal-attn gate). Prefill-only benefit; our 128K cold
prefill already runs 1192 tok/s, but streamed prefill would cut the 186 GiB
of prefill fills. Candidate for the 262K/512K work, not decode.

Reduced synchronisation: packed transfers (C2), flex/gate fixes
(`LLAMA_MOE_GATE_START`, v0.7.0 changelog: ~1-in-4 slow runs eliminated).
Our CUPTI profile shows ~1.6 ms/step of sync+dispatch+gaps; C2/C3 attack part.

## 4. MTP improvements (separate, for Q11.7 — not implemented here)

- New Qwen MTP head support (upstream base already carries eh_proj matmul
  `a105b1924` and normalization `0a069810e`); Tandem v0.7.0 adds smaller draft
  head footprint (loader changes `llama-model-loader.cpp`), freeing VRAM for
  the expert cache (+3% claimed).
- PLE draft prefetch (`LLAMA_PLE_PREFETCH_DRAFT`, `common/speculative.cpp`
  `ple_window`): hash-embedding rows for draft tokens are read in by a helper
  thread during drafting so verify's CPU gather hits memory.
- Deferred catch-up (`LLAMA_MTP_DEFER`, speculative.cpp:1966): catch-up decode
  waits for the next draft round instead of stalling verification.
- Rejection handling: GDN replay-by-default (one recurrent state + replayed
  inputs instead of rollback snapshots, patch-era `d684d4de1`) and the
  rejected-draft prompt fix (`b308161ae`) — directly relevant to our
  recurrent-restore work; the replay mechanism exists in Betelgeuse
  (`rs_replay` pending rows) but is not the default.
- Expert unions during verification: no dedicated union mechanism found; the
  verify ubatch's slot fills naturally union target+draft experts.
  `LLAMA_MOE_DRAFT_CUT=auto` reduces draft count when cache share is low.

## 5. Bottleneck mapping for this host

Current ordinary decode: 33-45 MiB/token of expert fills (measured
ubatch<=8 stats at 4K-128K populated), activation quantization ~0.66 ms/step
(Astra CUPTI), sync+dispatch+gaps ~1.6 ms/step (CUPTI, instrumented),
grammar/host sampler ~0.26 ms/token. Tandem techniques map as: C1 → activation
quantization passes; C2 → sync/dispatch gaps; C3 → launch overhead in GDN
elementwise chains; C4 → fill churn (eviction of useful dynamic residents by
one-shot misses); C5 → Tier-1 fill path (currently ~70% retention on agentic
work, vs Tandem's arena+freq+transient combination under memory pressure).

## 6. Ranked candidates for Gimmy

Estimates are per-token savings at ~14 ms/token, not additive (shared
launch/sync bottlenecks overlap). Realistic combined recovery: 0.5-1.0 ms,
i.e. roughly 75-78 tok/s. The remaining gap to 85 tok/s (2.3 ms) needs
fill-traffic reduction beyond these (larger effective residency), which
Tandem does not magically provide either.

| # | Candidate | Est. saving | Effort | SM86 | Main risk |
| --- | --- | ---: | --- | --- | --- |
| C1 | Producer-side Q8 fusion (norm_mul_q8 + gated_norm into q8 cache) | 0.2-0.5 ms | M | yes | bit-exactness vs quantize_q8_1; fusion-matcher guards |
| C2 | Packed small transfers (slot maps + routing readback) | 0.2-0.4 ms | M | yes | stream ordering in captured graphs |
| C3 | GDN gates + conv/cat fusions | 0.1-0.3 ms | S-M | yes | matcher overlap guards (cf. Q11.2 aliasing lesson) |
| C4 | Transient admission pool for dynamic banks | 0-0.3 ms (more on Tier-1) | M | yes | slot-map/graph complexity |
| C5 | Tier-1 arena O_DIRECT direct-to-slot fills | Tier-1 only | M-L | yes | indexing/layout coupling |
| C6 | Shape/content-keyed graph reuse | prefill/long-ctx | L | yes | stale graph reuse correctness |

Validation per candidate: backend-ops parity vs unfused reference, the
recurrent-replay regression test, matched replay fixture (193 hashes class),
then Pi ordinary run (decode windows + correctness) and CUPTI sync/quant times.
