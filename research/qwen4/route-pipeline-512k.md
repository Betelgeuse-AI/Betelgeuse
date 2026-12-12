# Route-pipeline 512K production memory integration

Base: `8a30c7e0e` (qualification). Astra architecture unchanged: 1000 permanent
slots per ten-layer bank retained, native layout/rotations on, host-backed NVFP4
history, direct GPU history off, ubatch 256 in the long profile.

## 1. Mapped expert residency eliminated

Audit of every consumer of the mapped expert tensors after `init_layout` packing
(`src/llama-moe-cache.cpp`): slot fills read pinned backing via `host_index`
(`src/llama-moe-cache.cpp:1626` in the merged tree); the device-pull path maps the
same backing. One exception existed: `restore_snapshot` re-uploaded experts
straight from the mapping. It now reads cold experts from pinned backing and skips
permanent experts (already placed by the new instance's `init_layout`), so no
decode, prefill, pull or restore path reads the mapping after packing. The CPU-miss
path cannot run under a fixed layout (constructor requires cpu_share 0).

After packing, `init_layout` synchronizes the device backends and releases the
mapped expert pages with page-aligned `madvise(MADV_DONTNEED)` per expert tensor
(16640.47 MiB of ranges). The mapping stays valid; file-backed pages refault if ever
read again. `BEL_EXPERT_LAYOUT_RECLAIM=0` disables it for A/B measurement. No
system-wide cache dropping is involved.

Measured same-binary A/B at 32768 cells (after first token):

| | reclaim off | reclaim on |
| --- | ---: | ---: |
| shard1 file RSS | 957892 kB | 0 kB |
| Process PSS | 12437819 kB | 11479915 kB |
| RssFile | 1185168 kB | 227252 kB |
| Pinned shmem (backing, unchanged) | 10478332 kB | 10478332 kB |
| MemAvailable | 2544732 kB | 2584116 kB |

Deterministic saving at steady state: about 0.96 GiB of PSS immediately after
startup (the resident portion at that instant; the kernel otherwise evicts file
pages gradually and they refault/compete during later allocations). Pinned backing
(10140 MiB virtual) is untouched.

## 2. 512K allocation-only qualification

Without further changes, a 524288-cell `astra-long` startup crashed: the QSA store's
whole-layer buffers (`ensure_layer_buffers`, 2 x 288 MiB at 512K) plus the reserve
growth push demand past device memory (gdb: repeated caught throws in
`ensure_layer_buffers` during reserve, then an uncaught CUDA OOM in compute).
A new opt-in gate, `BEL_QSA_NO_LAYER_BUFS=1`, skips those buffers and uses the
existing DMA staging gather path. Default behaviour is unchanged everywhere else.

Measured at 524288 cells, allocation only (no populated 512K ingestion):

| GPU MiB | Managed 32K (direct) | 512K astra-long (gate on) |
| --- | ---: | ---: |
| Model buffer | 2015.6 | 2015.6 |
| Expert banks (8500 / 8200 setting) | 8495.5 | 8196.5 |
| Indexer KV (1440 B/tok) | 45.0 | 720.0 |
| Recurrent + rotations | 68.2 | 68.2 |
| Compute reserve (ub2048 / ub256) | 535.6 | 355.3 |
| QSA store GPU (hot+work) | 180.0 hot | 79.8 (hot16) + 149.8 work |
| Measured used / free | 11585 / 325 peak | 11697 / 213 (193 after 8K-token prompt) |

The 512K startup completes and survives an 8192-token prompt prefill, but the
193-225 MiB free margin is below the roughly 300 MiB this codebase normally keeps.
Section 5 lists the remaining device-memory work. Host side at allocation-only is
already the wall on this 16 GiB host: pinned cold backing 10140 MiB (virtual;
resident portion varies), host history 2880 MiB touched by the store's lazy
allocation at first token, metadata 55.28 MiB, pinned staging 137.65 MiB.
MemAvailable stayed at 0.24-0.92 GiB across samples with hundreds of MiB of swap
traffic during startup and the 8K prompt, and process RSS collapsed under pressure
(pinned backing pages leave residency on this host). A populated 512K run here
will thrash without the NVMe history tier or more RAM; see commands below.

Store allocation figures (from server log at 512K): history 2880.00 MiB,
metadata 55.28 MiB, pinned 137.65 MiB, GPU-hot 63.99 MiB at hot=64 (16 in profile),
GPU-work 149.78 MiB, DMA mode.

## 3. Long-context compatibility (host-backed path)

One genuine Pi run on the production long-context configuration at 32768 cells
(host-backed history, no direct, layout + rotations on, gate on, banks 8200,
ubatch 256, hot 16, total cap 6000): all three tasks passed with real edits,
3186 generated tokens, all stops `eos`.

| Metric | qual2 (direct, ub2048) | host-backed (gate, ub256) |
| --- | --- | ---: |
| Decode windows median / p10 | 61.93 / 60.83 tok/s | 54.15 / 48.78 tok/s |
| Server decode weighted | 62.14 | 53.43 tok/s |
| Effective request throughput | 49.69 | 38.31 tok/s |
| All evaluated prefill | 781.5 tok/s | 443.3 tok/s |
| GPU peak | 11585 MiB | 10747 MiB |
| Correctness | pass | pass |

Decode cost of the DMA staging gather at one row per token is about 13%; prefill
cost is mostly ubatch 256. Permanent residency across prefills, QSA selected-cell
retrieval, recurrent state and suffix reuse are exercised by this run (20 requests,
cache reuse on 17). Numerical parity on the patched binary: matched callback
fixture `verify-qual3` PASS bit-exact (prefill + 6/6 decode logits, 3816/3816
tensors, reclaim active); QSA NVFP4 CUDA test exact. Graph replay is covered by
the fixture's graph-replay checks and the Pi run.

## 4. Manual stepwise commands (user-run, populated contexts)

Check headless `MemAvailable` (prefer at least 3.5 GiB) and swap before each step.
Use a fresh server per stage; stop it before the next. The client requires exact
evaluated prompt counts and rejects truncation.

```bash
cd ~/fluxaeros-data/qwen4-route-pipeline
scripts/qwen4/route-pipeline.sh astra-long
python3 scripts/qwen4/qualify-populated.py "$CORPUS" --tokens 131072 --question "$QUESTION"
# stop server, then repeat with --tokens 262144, finally 524288
```

For 512K populated on this 16 GiB host, use the NVMe history tier (correct, slow
decode per Q3.4) or a host with more RAM:

```bash
BEL_QSA_NVME_PATH="$HOME/fluxaeros-data/qwen4-nvme-512k" BEL_QSA_NVME_MIB=4096 \
  scripts/qwen4/route-pipeline.sh astra-long
```

## 5. Remaining blockers (for Gimmy)

1. Device margin at 512K is 193-225 MiB measured. Freeing the indexer KV
   (720 MiB at 512K, allocated in `src/llama-memory-hybrid-idx.cpp:74` as a device
   `llama_kv_cache`) is the remaining lever that preserves the 1000-permanent
   architecture. Exact-selection constraint: no approximate retrieval, no format
   change. Viable shape is block-tiled scoring over host-resident indexer keys
   with an exact top-k merge (reuse the Q3.2 compact selector research); simply
   placing the cache on the CPU backend would move `LIGHTNING_INDEXER` scoring to
   the CPU and is not acceptable, and copying 720 MiB per token is not acceptable.
2. Host RAM at populated 512K: pinned cold backing (10140 MiB virtual) plus
   2880 MiB touched history plus metadata/staging exceeds comfortable headless
   RAM here. Deliverables: lazy (untouched) history allocation instead of the
   zero-filled assign in `ensure_history` (`tools/qsa-host/qsa-host-store.cu:719`),
   so physical use grows with populated tokens only; NVMe tier already exists.
3. `restore_snapshot` backing path and the reclaim are covered only by the
   parity fixture and Pi runs; the prefill-phase borrow path that calls restore is
   dormant for this hybrid model (no phase entries in managed logs).

Session generated-token accounting: Pi 3186 + probes/fixtures about 30, within 8000.
No populated 512K ingestion was performed. `main`, archived research and
`canonical-31.patch` (not present in this worktree) are untouched.
