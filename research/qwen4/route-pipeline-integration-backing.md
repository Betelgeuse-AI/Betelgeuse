# Integration: backing recovery onto governor/split-bank base

Base `704222f7c` (`research/qwen4-route-pipeline`, untouched) + backing-recovery commits
`30255eefa 8c0378815 ec560aa88 01156977f 6eb08406f` cherry-picked in order onto local
branch `research/qwen4-integration-backing` (worktree
`~/fluxaeros-data/qwen4-integration-backing`). No push, no PR #36 / remote / tag / main updates.

Integration commits: `939423286` (timing), `9989ae8bb` (Tier-1 segmentation),
`544a04809` (pread fills), `7b6fb0009` (pread shard fix), `b58d01ad0` (Tier-1 default static).
One conflict total: staging-fill hunk where split-bank changed bank selection/`target_slot`
and the timing commit added segments — composable, resolved by keeping both.
No substantive architecture conflicts were found: `target_slot` (dyn-relative under split)
and `dyn_banks` selection were already correct in the auto-merged Tier-1/staging paths
(audited in `upload_cold_expert`/`restore_snapshot`).

Build/provenance: fresh Ninja+ccache build in
`route-lab/integration-backing-7042-20261213/build` from this worktree.
`bel-server` sha256 `8aec783e...e273`, `libllama.so.0.9.0` `eb64ebce...640b36`,
`libllama-server-impl.so` `3e341b23...1819`; `--version` = build 1355, commit `b58d01ad0`.

## Correctness tests (all pass)

- `test-moe-cache-floor`: all invariants passed.
- `test-qsa-selector`: 8680 rows checked, 0 mismatched.
- `test-qsa-nvfp4` (standalone nvcc build): quantize cuda==cpu==ref exact.
- `test-qsa-host-store` (standalone; needs `./build` dir in cwd for its NVMe temp file):
  DMA/UVA round-trips, ownership seq_rm/seq_cp, eviction, selector, NVMe O_DIRECT,
  resident round-trip, lazy-history RSS delta 2.06 MiB on a 72 MiB history geometry.

## Callback parity with split-bank + 7600 MiB

Previous final parity (`verify-qual3`) used CACHE=8500 on pre-split code: reference legacy
2048 MiB unsplit, candidate unsplit fixed-layout. It did **not** exercise split-bank
(split-bank code did not exist yet; a CACHE=2048 run would have been legacy-only anyway,
since split requires fixed layout + direct/governor request).

Rerun on the integrated binary (`cb-cache-compare`, rebuilt against this build;
`CACHE=7600 LAYOUT=fit ROT=1 DIRECT=1 BEL_EXPERT_SPLIT_BANK=1 BEL_MOE_CACHE_OVERLAP=0`,
fixture = archived Pi prefix/continuation, 2225 prompt tokens, 6 teacher steps):
candidate log confirms `1000 permanent, 165 dynamic slots (split)`, bank 7598.54 MiB.
`check_full_logits.py`: **PASS — exact prefill/decode logits and routing**
(prefill logits max_abs 0.0, same teacher sequence). Blob-level: 3497/3823 byte-exact;
the only non-exact blobs are `ffn_moe_gate-*`/`ffn_moe_up-*` intermediates (77/240 each),
while merged outputs (`ffn_moe_out`, logits, topk, weights) are 240/240 exact — the
split two-branch graph captures gate/up per branch, so those intermediates are not
comparable tensors; outputs are. QSA state serialization remains unsupported (as before).

## Governor validation (262144 logical max, short populated prompts)

Governor lines from server logs (full logs in
`route-lab/integration-backing-7042-20261213/<scenario>/`):

- **G1 growth+shrink** (bank 8200, reserve 900 MiB, prompt 66374 tok, gen 64):
  init 8192 cells (headroom 178.9 MiB) -> kv-grow 16384 (4.9) -> tight 17408 (0.9) ->
  **bank-shrink+kv-grow** dyn 257->193 slots (reclaimed 416 MiB) -> 24576 -> 32768 ->
  ... -> 73728+ cells. Prefill 387 tok/s, decode windows ~26.6 tok/s (file-backed tier1).
  Graph re-reserve followed shrink (sched 305.9 -> 389.8 MiB). Physical GPU history
  grew with population: kv_gpu 61 -> 421 MiB over the prompt.
- **G2 migration** (bank 7600, reserve 11000 MiB forcing overflow): step 2
  `host-overflow`, dyn 165->156 (floor) during overflow prep, kv_gpu 61 -> 165.8 MiB
  host-hot. Prompt 15146 tok + gen 128 completed host-backed at 17.9 tok/s.
  Suffix request (shared ~6000-token prefix, divergent suffix, cache_prompt=true):
  `cache_n=0` in all runs (server reprocessed) — suffix-reuse at the API level was
  not evidenced; cell-reuse semantics are covered at unit level (host-store
  seq_rm/seq_cp/resident tests above) and functionally by coherent completion.
- **Decode-only shrink then prefill**: not exercised (shrink in G1 was prefill-floor;
  the decode-floor path in `ensure_for_batch` priority 2 was not triggered).
- **Prefill after shrink**: G1 continued prefill after dyn 257->193 shrink with no
  abort (floor 156 respected; `get_slot_map` cold-cap guard at dyn_slots).

### Direct-to-host migration audit (`transition_direct_to_host`, qsa-host-store.cu:2434)

- Copies `min(populated_hint, mapped)` cells in 8192-cell chunks; per 16-row block,
  all-zero blocks are skipped (host zero pages + `cell_state` stays 0), other blocks
  memcpy'd whole with **every row in the block marked valid** (`cell_state=1`, hash set).
- Zero-valued *written* rows are safe: NVFP4 zero activations still carry nonzero scale
  bytes (min scale 2^-9), so a written block can never be all-zero bytes; skipped blocks
  are exactly unwritten or memset-invalidated ones, matching invalid semantics.
- **Semantic gap**: partially-valid blocks (invalidated/unwritten tail rows inside a
  partly-valid block) are marked fully valid with zero payloads + zero-row hashes.
  Selector visibility still comes from seq_pos maps, and reuse overwrites cells with a
  different hash, so no wrong-attention path was observed; but ownership/validity
  reconstruction is payload-derived, not authoritative. A populated-cells bitmap from
  the memory layer would be the correct source — recommended fix for Gimmy, not
  improvised here (would touch governor/store ownership design).
- **Numerical parity across migration: not proven at token level.** Migrated run (G2)
  diverges from direct control (G2c) at generated char ~33; pure host-backed (G2h)
  matches direct control on the first 200 chars. But two identical direct runs
  (G3 vs G3c, no migration) also diverge at char 44 with different sched sizes
  (284.5 vs 305.9 MiB) — near-tie nondeterminism across graph configs. Logit-level
  parity across migration needs a teacher-forced fixture with forced overflow;
  recommended as follow-up test. Migration is functionally correct (coherent,
  task-completing outputs in G2 A/B) but bit-parity is unproven.

### Constrained-reserve overflow

G2 is exactly that: reserve 11000 MiB at 262144 ctx -> overflow to host at first
growth beyond 8192 cells, dyn shrunk to floor 156 first, hot budget clamped to
16 MiB floor formula. Bounded populated context (15146 tok) — safe and clean.

## Matched backing comparison (warm4g protocol, 512 tok, same session)

| Config | Median / p10 tok/s | Read phase | Storage reads (req window) | Major faults/fill |
|---|---|---|---|---|
| file + memcpy | 7.61 / 5.46 | 346 MiB/s | 12977 MiB | 259.5 |
| file + pread | **28.69 / 25.71** | **1903 MiB/s** | 6438 MiB | 0.0 |
| pinned control | 59.84 / 58.66 | n/a (DMA only) | 186 MiB | n/a |

H2D traffic identical 21206 MiB all three; staging waits ~0; exposed wait <=2.3 ms total.
Pinned startup drops MemAvailable to 2028 MiB (10140 MiB backing resident) vs file/pread
min ~12202 MiB. Storage reads are measured from `/sys/block/nvme0n1/stat` deltas over the
request window (not inferred from faults). Cold-pages numbers from the previous session
(B-file-cold 17.1 memcpy) were not reperformed here; pread cold behaviour is covered by
G1/G2 governor runs (minor_faults ~0 with pread, read phase ~1.9 GiB/s in G1 prefill).

## Pi on the best integrated configuration

Fresh label `intback7600` (route-lab/pi harness): bank 7600 split, direct VMM,
governor on, Tier-1 400 MiB protected (static default), pread fills, ctx 32768.
**All 3 tasks passed** (correctness + Pi exit), 3029 generated tokens,
decode windows **median 37.01 / p10 33.53 tok/s** (88 windows), weighted 36.84 tok/s,
evaluated prefill 259.9 tok/s (10205 tok), GPU peak 10509 MiB / free min 1401 MiB,
MemAvailable min 11602 MiB, RSS HWM 4864 MiB. Controls for scale: pinned host-backed
54.19/48.78 (memqual, bc4795 binary), pinned direct 61.93/60.83 (qual2). The remaining
gap is expert-fill reads (Tier-1 covers only ~5% of bank misses at 400 MiB), not KV.

Token budget this session: parity 12 + backing 1536 + governor 1088 + Pi 3029 = **5665 / 8000**.

## Offline: conditional-miss ranking for static pinned backing

Method (`integration-backing-7042-20261213/analyze-pinned.py`, existing fit.qtr trace;
per-group LRU bank sim as CRF approximation): rank cold experts by **bank-miss count
conditional on dyn capacity**, not total frequency. Coverage of the miss stream:

| dyn slots | misses/tok (no pin) | @1 GiB | @2 GiB | @4 GiB | @6 GiB | @8 GiB | freq-ranked @4 GiB |
|---|---|---|---|---|---|---|---|
| 260 | 28.0 | .221 | .392 | .659 | .850 | .969 | .584 |
| 168 | 35.8 | .229 | .404 | .674 | .862 | .973 | .612 |
| 156 | 37.0 | .230 | .406 | .676 | .864 | .973 | .615 |
| 64 | 50.3 | .236 | .415 | .691 | .876 | .978 | .647 |
| 8 | 70.1 | .236 | .423 | .707 | .889 | .982 | .680 |

(File bytes/token without pin = misses/tok x 1.625 MiB, e.g. dyn156: 60.1 MiB/tok
trace-average, prefill-dominated; decode-only miss rates are lower — see sim notes.)
Conditional ranking beats frequency ranking by ~6pp at 4 GiB. Residual file traffic
at dyn156: 4 GiB -> 19.5 MiB/tok trace-avg (~1050 MiB/s at 54 tok/s, within measured
pread 1903 MiB/s); 6 GiB -> 8.2 MiB/tok (~440 MiB/s, comfortable); 8 GiB -> 1.6 MiB/tok.
RAM at full population (pinned + history + raw indexer + overhead ~449+meta):
512K ctx: 4 GiB -> ~7.8 GiB non-evictable (7.9 GiB headroom), 6 GiB -> ~9.9 GiB
(5.9 GiB headroom), 8 GiB -> ~11.9 GiB (3.8 GiB headroom — tight with page cache).
262K numbers are 1.65 GiB lower. **Evidence supports** a static protected set in the
4-6 GiB range ranked by conditional misses (not frequency) with the remainder on
pread; no new policy was implemented (per instructions). Tier-1 seed order today is
layout-rank (frequency) — switching seed order to conditional-miss rank is the
cheapest follow-up, expected +6pp coverage at 4 GiB.

## Corrected manual commands (populated 262K / 512K — not run autonomously)

Actual shards (verified): `$HOME/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
and `...-00002-of-00002.gguf` (both `35B-A3B` components; `route-pipeline.sh` builds
these correctly from its prefix). Note: `route-pipeline.sh astra-long` currently
*unsets* `BEL_QSA_DIRECT` and hardcodes bank 8200/host-backed — it cannot express the
governor/direct profiles below without a profile edit (not made here). Use the
direct binary form (same flags as the qualified harness launches):

```sh
cd ~/fluxaeros-data/qwen4-integration-backing
export BEL_SERVER=$HOME/fluxaeros-data/route-lab/integration-backing-7042-20261213/build/bin/bel-server
# 262K direct-VMM governor run (bank 7600, Tier-1 400 MiB protected, pread fills):
BEL_EXPERT_LAYOUT=$HOME/fluxaeros-data/route-lab/fit BEL_QSA_ROTATIONS=1 BEL_QSA_NO_LAYER_BUFS=1 \
BEL_QSA_DIRECT=1 BEL_MEM_GOVERNOR=1 BEL_EXPERT_SPLIT_BANK=1 \
BEL_EXPERT_BACKING=tier1 BEL_EXPERT_BACKING_PIN_MIB=400 \
BEL_EXPERT_FILE_PREAD=1 BEL_EXPERT_GGUF_PATH=$HOME/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
$BEL_SERVER -m $HOME/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple $HOME/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --host 127.0.0.1 --port 8080 -c 262144 -b 256 -ub 256 -np 1 -ngl 99 -fa on \
  -ctk nvfp4 -ctv nvfp4 --kv-host-mib 3072 --kv-hot-mib 16 -t 6 \
  --load-mode none --lazy-mode on --cache-ram 0 --no-warmup --fit off --n-cpu-moe 25 \
  --prefill-min-tokens 32768 -kvu \
  -ot 'blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU' \
  --moe-cache-mib 7600 --moe-cache-cpu-share 0
# then, in a second terminal:
python3 scripts/qwen4/qualify-populated.py "$CORPUS" --tokens 262144 --question "$QUESTION"
# 512K: same command with -c 524288 (governor will overflow history to host-backed
# with a GPU hot subset once VMM growth exhausts headroom; bank must be 7600 or
# smaller for direct admission at 262K, host-backed at 512K is the automatic path).
python3 scripts/qwen4/qualify-populated.py "$CORPUS" --tokens 524288 --question "$QUESTION"
```

Check headless MemAvailable (>=3.5 GiB) and swap before each populated step; stop the
server between stages.

## Remaining blockers

1. Migration validity reconstruction is payload-derived (partial-block over-marking);
   replace with authoritative populated bitmap before relying on migration at scale.
2. Logit-level parity across migration unproven (token divergence is dominated by
   near-tie nondeterminism, demonstrated by identical-direct-run divergence);
   needs a teacher-forced fixture with forced overflow.
3. Decode-only bank shrink (dyn floor 8 path) unexercised; prefill-after-shrink only
   exercised at prefill floor 156.
4. Suffix-reuse via server API showed cache_n=0 (no KV reuse evidenced); cell-reuse
   semantics rest on unit tests.
5. File-backed decode still ~35% below pinned control (37.0 vs 54.2 Pi median):
   residual fill reads dominate. Conditional-miss-ranked static pinning at 4-6 GiB
   is the evidence-backed next step (offline only so far).
6. `route-pipeline.sh` astra-long profile is stale vs governor (comment claims direct
   capped at 32K; envs for governor/backing/pread not wired) — profile update is
   Gimmy's call, not made here.
