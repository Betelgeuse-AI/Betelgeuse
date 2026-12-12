# Route-pipeline qualification and 512K integration

Base: `research/qwen4-route-pipeline` at `10ee84b8d` (code: `c43454104` on `05730d29e`).
All runs used the managed serving configuration unless stated: expert layout
(`BEL_EXPERT_LAYOUT`), rotations callback (`BEL_QSA_ROTATIONS=1`), direct NVFP4
history (`BEL_QSA_DIRECT=1`, short contexts only), 8500 MiB expert banks, overlap on.
No 512K context was populated. Stable `main` and `canonical-31.patch` are untouched.

## 1. Failed Pi runs at 8K, 16K and 32K: exact cause

Retained sessions: `route-lab/pi-context/{8k,16k,32k}/runs/*` (`astra-pi-*` jsonlog
tasks, cap 1000 total / 512 per request, plus `managed-{8k,16k}` telemetry tasks,
cap 2800). Every run: Pi exit 0, not timed out, Pi stderr empty, zero source files
changed, project tests fail on the untouched starter code. Every proxy request
completed HTTP 200; server telemetry shows `truncated=false` throughout. Early
turns all stop `eos` and their tool calls were executed by Pi (message counts and
prompt sizes grow turn by turn), so tool-call generation, parsing and the OpenAI
API path worked. The model never reached an edit/write tool call. The binding
constraint differs per run:

| Run | Final request | Final prompt | Budget left | Binding cause |
| --- | --- | ---: | ---: | --- |
| 8K astra (jsonlog) | Pi asks 1, proxy cap 1, gen 1, `limit` | 7578 | 594 | Pi context clamp (below) |
| 16K astra (jsonlog) | Pi asks 1024, proxy cap 512, gen 512, `limit` | 6969 | 43 | Per-request cap 512 truncates the response |
| 32K astra (jsonlog) | Pi asks 1024, proxy cap 8, gen 8, `limit` | 19989 | 0 | Total cap 1000 exhausted (previous request already capped to 363) |
| 8K managed (telemetry) | Pi asks 1, proxy cap 1, gen 1, `limit` | 6337 | 2594 | Pi context clamp |
| 16K managed (telemetry) | Pi asks 1, proxy cap 1, gen 1, `limit` | 15090 | 2453 | Pi context clamp |

Pi mechanics (installed `pi` 0.x, `pi-ai/dist/api/simple-options.js`):
`clampMaxTokensToContext` sets `max_tokens = min(model.maxTokens,
max(1, contextWindow - estimatedTokens - 4096))`. With an 8192 window the usable
estimate budget is 4096 tokens; with 16384 it is 12288. The pi-context tasks tell
the model to read the full telemetry corpus under `data/`, and single tool results
add 3114-4389 prompt tokens in one turn, pushing the estimate past the clamp, so
Pi itself requests 1 token. The server is never the limiter in those turns.

Termination: a `limit` (finish `length`) message with no completed tool call ends
the Pi turn/agent loop normally (exit 0). Pi's recoverable-length compact-and-retry
cannot fire: default compaction keeps 20000 recent tokens, larger than these whole
sessions, so preparation returns nothing and no retry or compaction request is sent.
Sessions and raw bodies were not retained (sandbox deletes them), so the reasoning
share of a truncated final turn cannot be split from content tokens after the fact.
Completed turns totalled 52-355 tokens including any reasoning (`--thinking xhigh`);
successful runs below contain 650 and 1009-token responses, i.e. edit-sized turns
the 512 per-request cap and the 1000 total cap cannot admit. This is a harness
budget/context-configuration failure, not model-quality degradation: the same
binary and serving configuration completes all three original tasks in section 3.

## 2. Binary provenance and numerical correctness

Rebuilt binary (`route-lab/build/bin/bel-server`, sha256
`96c6a77c9125ba4662c59996acd4eae9ceabaca94dbdc14e47d48df00d5add8e`,
`libllama.so` `d4b3db8e...`, `libllama-server-impl.so` `dba0b903...`) reports
`0.9.0-dev (build 1339, commit 10ee84b8d)`. `05730d29e..10ee84b8d` contains real
compiled-code changes: `c43454104` (12 files, +530/-23: `src/llama-moe-cache.cpp`,
`src/models/qwen4exp.cpp`, `src/moe-pull.cu`, `tools/qsa-host/*`, hybrid memory)
plus `10ee84b8d` (docs and scripts only, no compiled source). The version string
tracks HEAD at build time, so the rebuild is genuinely different compiled code from
the `05730d29e` binary, with the `10ee84b8d` label carried by a docs-only commit.
Build provenance checks out: the build tree's `CMakeCache` source directory is this
worktree, the tree was clean, and the rebuild log recompiled exactly
`llama-context.cpp`, `llama-moe-cache.cpp`, `llama-memory-hybrid.cpp` and relinked.

Fixtures rerun on the exact rebuilt libraries, tolerances unchanged (exact-bytes
contract):

- QSA NVFP4 CUDA test (`route-lab/compile`): `quantize cuda==cpu==ref` exact. Pass.
- Matched callback gate (`cb-cache-compare verify-qual2`, serving callback config
  `ROT=1 DIRECT=1`, layout sha256 `595f6bde...`, cache 8500, overlap 0 for the
  matched unsplit comparison): prefill logits exact, 6/6 decode logit vectors exact
  (`max_abs 0.0`), 3816/3816 tensors exact including routing and QSA quant tensors;
  `check_full_logits.py` PASS. QSA state serialization remains unsupported, as before.

## 3. Successful real-workload qualification (one run)

`qual2` on the rebuilt binary, managed serving profile, 32768 context, total cap
6000, per-request cap 2048 (defaults of the original harness). All three genuine
Pi tasks passed project and independent gold checks with real edits
(`jobctl/config.py`, `jobctl/__main__.py`, `src/lib.rs`, `logfilter/filter.py`).

| Metric | qual2 |
| --- | --- |
| Requests / generated tokens | 20 / 3299 (all `eos`, none truncated, 0 rejected) |
| Decode windows (32 tok) median / p10 / min | 61.93 / 60.83 / 59.13 tok/s (93 windows) |
| Server decode (weighted) | 62.14 tok/s |
| Effective request throughput (generated / summed arrival-to-complete) | 49.69 tok/s |
| TTFT (true proxy median / first-SSE median) | 524.5 / 409.7 ms |
| Incremental prefill (cache-hit requests) | 3798 tok at 561.1 tok/s |
| All evaluated prefill | 10323 tok at 781.5 tok/s |
| Largest populated context (prompt+output, allocated 32768) | 4831 tok |
| Pi wall time per task (config / rust / jsonlog) | 22.9 / 26.5 / 19.4 s |
| GPU peak / min free; server RSS peak; swap | 11585 / 325 MiB; 12774 MiB; 0 MiB |

Failed runs are retained unchanged under `pi-context/`; nothing was rerun except
this one qualification. Locally generated tokens this session: 3299 (Pi) + 12
teacher-forced fixture steps = 3311, within the 8000 budget.

## 4. Memory ledger for the new architecture

Expert geometry (GGUF metadata): 40 trunk layers (0-39) x 256 experts, top-8;
one expert = gate IQ4_XS 557056 B + up IQ4_XS 557056 B + down Q4_K 589824 B
= 1703936 B (1.625 MiB). Layer 40 (type-13 experts) is not in the cache groups and
its tensors are ignored/unused in this profile. The 8500 MiB setting is not the old
1024/2048 MiB cache parameter. The old profile kept 15 whole layers GPU-resident
(15 x 416 = 6240 MiB outside the cache setting) and contested 25 layers in a
2048 MiB cache. The new setting is the entire bank budget, split equally over four
ten-layer groups by host bytes: at 8500 it resolves to 8495.50 MiB actual,
1306 slots/group = 1000 permanent (100 experts/layer x 10, 6500.0 MiB total) +
306 dynamic (1989.0 MiB total) + scale/padding. Permanent experts are filled once
from the layout file (`src/llama-moe-cache.cpp:1205` `hot = 100`); cold experts
(156/layer) are packed once into 10140.0 MiB of pinned host backing
(`src/llama-moe-cache.cpp:1235`), and slot fills read from that backing
(`src/llama-moe-cache.cpp:1626`). The code refuses fixed-layout banks below
1256 slots/group (`src/llama-moe-cache.cpp:996`).

GPU ledger, adapted astra-long profile (host-backed history, banks at 8200 MiB
setting = 8196.50 MiB / 1260 slots/group, ubatch 256; measured at 32768 in a launch
check, only the indexer term scales with context):

| GPU MiB | 32K | 128K | 256K | 512K |
| --- | ---: | ---: | ---: | ---: |
| Model buffer (non-expert weights) | 2015.6 | 2015.6 | 2015.6 | 2015.6 |
| Expert banks (permanent 6500 + dynamic ~1640 + pad) | 8196.5 | 8196.5 | 8196.5 | 8196.5 |
| Recurrent state + rotations + output | 68.2 | 68.2 | 68.2 | 68.2 |
| Compute buffer (ub256 measured) | 113.9 | 113.9 | 113.9 | 113.9 |
| Indexer KV device (1440 B/tok) | 45.0 | 180.0 | 360.0 | 720.0 |
| CUDA context, hot staging, fragmentation (residual) | 275.0 | 275.0 | 275.0 | 275.0 |
| **Total (capacity 11910)** | **10714** | **10849** | **11029** | **11389** |
| Free margin | 1196 | 1061 | 881 | 521 |

Switching from direct GPU NVFP4 history to host-backed history is mandatory above
32768 cells (code gate `src/llama-memory-hybrid.cpp:162`; direct needs
5760 B/tok on device = 2880 MiB at 512K, which with 8500 banks would total about
15062 MiB and not fit). Host-backed releases that 2880 MiB of device history in
exchange for a 64 MiB hot staging budget. Keeping ubatch 2048 instead of 256 would
raise the compute buffer from 113.9 to 535.6 MiB and cut the 512K margin to about
98 MiB; do not do that at 512K. Resizing banks below the 8200 setting buys almost
nothing (the 1256-slot floor is already reached; 1260 vs 1256 slots is 26 MiB).

Host ledger (non-evictable unless noted):

| Host MiB | 32K | 128K | 256K | 512K |
| --- | ---: | ---: | ---: | ---: |
| Pinned cold-expert backing (fixed) | 10140 | 10140 | 10140 | 10140 |
| CPU model buffer | 333 | 333 | 333 | 333 |
| Host KV history payload (5760 B/tok) | 180 | 720 | 1440 | 2880 |
| History metadata (Q3.4 formula) | 3.4 | 13.8 | 27.6 | 55.1 |
| Pinned DMA staging (prior estimate, re-measure) | - | - | - | 137.7 |
| **Non-evictable subtotal** | **10656** | **11207** | **11941** | **13546** |

Plus evictable mapped duplicates: expert tensors 16640 MiB and PLE shard
20752 MiB stay file-backed page cache after the packing pass. At 512K populated,
non-evictable host use plus process overhead leaves roughly zero headroom on this
16 GiB host (measured MemAvailable minimum was 1694 MiB in qual2, before any
host-history growth). This, not GPU memory, is the tightest 512K constraint.
Existing levers, in order: drop the mapped expert pages after packing (safe:
permanent experts are GPU-resident and fills read pinned backing), or the existing
NVMe overflow tier (`research/qwen4/q3.4-nvme-backing.md`; correct but decode falls
to about 2-5 tok/s), or the archived selective cold-expert SSD backing (still
unimplemented per Q3.4). Compact indexer storage on host would save 720 MiB of
GPU at 512K but is not required to fit.

## 5. Changes made here and handoff for Gimmy

Implemented and verified here:

- `scripts/qwen4/route-pipeline.sh`: new `astra-long` profile (layout + rotations
  on, direct off, 8200 MiB banks, host 3072 / hot 64 MiB, ubatch 256, 524288 cells).
  Equivalent flags launched at 32768 cells under the lock: banks 8196.50 MiB,
  1260 slots/group, compute 113.86 MiB, GPU 10715 MiB used, clean shutdown.
  Existing `managed|pull|reference|long|long-test` profiles unchanged.
- This report (`research/qwen4/route-pipeline-qualification.md`).

Handoff (in order):

1. Host duplicate backing: after `init_layout` packing, release the mapped expert
   pages (e.g. `madvise(MADV_DONTNEED)` over the expert tensor ranges, or unmap
   after packing). Fills read pinned backing (`src/llama-moe-cache.cpp:1626`),
   permanent experts are already on device (`src/llama-moe-cache.cpp:1248`).
   Verify: launch at 32K, compare RSS/MemAvailable and a short decode before/after.
2. First allocation-only launch of `astra-long` at 524288 cells (no population):
   record indexer, staging and metadata allocations against section 4 estimates,
   and scheduler reserve at ubatch 256. Then populate stepwise 128K -> 256K -> 512K
   with `scripts/qwen4/qualify-populated.py`, checking `MemAvailable` and swap
   before each ingestion (prefer at least 3.5 GiB available, per existing notes).
3. Only if the measured 512K margin is below about 300 MiB: move indexer KV to the
   host store (saves 720 MiB device) in preference to reducing the 100-per-layer
   permanent set (`src/llama-moe-cache.cpp:1205`, floor at `:996`), which would
   need fresh calibration and paired Pi runs.
4. Keep direct NVFP4 off above 32768 cells and keep ubatch 256 for long contexts.
   NVMe history overflow is an emergency fallback only, not a decode path.

512K integration follow-up (mapped-page reclaim, layer-buffer gate, allocation-only
524288 startup measurements and host-backed Pi run) is recorded in
`route-pipeline-512k.md`.
