# Betelgeuse Qwen4 512K release profile

For UD-IQ3_S use the [Q12 production command](models.md#ud-iq3_s-daily-profile-q12-linux-rtx-3060-12-gib) and [populated qualification](../research/qwen4/Q12.md). The IQ4_XS and GSQ profiles below are historical.

Final populated-context target: **524,288 tokens** (reduced from 1,048,576).
This profile is **not yet qualified at 512K populated context**. Qualification
up to 256K context allocation and 16K populated serving was measured on the
release-candidate branch (see `research/qwen4/q3.5-512k-release.md`). The full
populated 128K/256K/512K benchmark is a manual step for the user.

Target hardware: RTX 3060 12 GiB (SM86), Intel i5-12400, ~15.4 GiB usable
DDR4, NVMe. Headless system memory use is ~489 MiB.

## Launch profiles

Two host-store profiles exist. The graph picks FAST vs LONG automatically
from the allocated context cell count (`get_n_kv() <= 32768` is FAST):

- **FAST** (short/medium contexts): dense 512-query tiles, physical-cell
  columns, GPU bitmap selector, phase-aware prefill (ubatch 512 -> 2048).
  This restores the Q3.3 execution shapes (measured 1726 tok/s prefill /
  31.3 tok/s decode at 16K, selector D2H 0.666 MiB). Do not export
  `BEL_PREFILL_MIN_TOKENS` for FAST.
- **LONG** (up to 524,288): compact 16-query tiles with context-independent
  workspace, fixed ubatch via `BEL_PREFILL_MIN_TOKENS=32768`, smaller hot
  and expert caches. Prefill is slower per tile by design; decode keeps
  RAM-first history. Do not use ubatch 512 in LONG mode: the graph reserve
  OOMed at 1107.58 MiB in the Q3.4 configuration.

Common variables:

```sh
M="$HOME/Models/Qwen4-35B-A3B-GGUF"
SHARD="$M/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE="$M/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DRAFT="$HOME/Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
```

### FAST profile (contexts up to 32768 allocated cells)

```sh
build/bin/bel-server -m "$SHARD" --ple "$PLE" \
  --host 127.0.0.1 --port 8080 \
  -c 16384 -b 512 -ub 512 -np 1 -ngl 99 -fa on -ctk nvfp4 -ctv nvfp4 --kv-host-mib 256 -t 6 \
  --load-mode none --lazy-mode on --cache-ram 0 --no-warmup --fit off \
  --n-cpu-moe 25 \
  -ot 'blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU' \
  --moe-cache-mib 2800 --moe-cache-cpu-share 0
```

Notes: leave `--kv-hot-mib` unset (default 96 MiB) so a 16K history is
fully GPU-resident; set 16 only to reproduce the offloaded decode number
(~18 tok/s at 16K, as in Q3.3). CUDA graphs stay enabled. The store write
batch bound covers the phase-aware 2048 ubatch (minimum 2048 rows).
Measured under the original Q2.2C configuration (expert cache 3072 MiB,
cpu-share 0.25, warm protocol): legacy 2303 tok/s prefill at 16K,
FAST Q4_0/NVFP4 host 1854/1851 tok/s. The remaining gap is exposed
selector synchronization in the host callback path; see
`research/qwen4/q3.8-prefill-recovery.md`.

LONG tiles use adaptive width (32..256 queries by populated length,
union cap bounded at 131328 cells): incremental prefill at 64K
populated measured 615 tok/s at fixed width 32 and 1199 tok/s
adaptive. Phase ubatch can be raised with `--prefill-ubatch 4096`
or `--prefill-ubatch 8192` (probe-gated by VRAM after the expert-cache handoff;
measured +13.5% at 64K for 8192).

For NVFP4 LONG prefill, layer-streamed execution now loads each QSA
layer's history once per chunk into double-buffered GPU layer
buffers, appends fresh rows on-GPU, attends via indexed rows, and
writes back only new rows (no per-tile host admission). Measured at
64K populated: 1529 tok/s overall, 1507 tok/s incremental segment,
greedy continuation token-identical to the compact path. Disable
with `BEL_QSA_LAYER_STREAM=0`. The indexer uses tensor-core scoring
for >=256-row batches (selection agreement 82-88% exact rows,
Jaccard 0.9993+ vs the FP32 reference), with verified threshold
top-k selection and fused-merge fallback (exact over the FP16-derived
scores; `BEL_QSA_THRESH_TOPK=0` disables). At 512K capacity the
inverted-residency LONG-B variant is RAM-infeasible with the current
quant (see `research/qwen4/q3.14-final-qualification.md`); use the
classic profile there. Sustained 2000 tok/s to
512K remains above the demonstrated SM86 ceiling (~1500-1700 tok/s
incremental with all components); see
`research/qwen4/q3.10-layer-streamed-prefill.md`,
`q3.11-prefill-feasibility.md`, and `q3.12-layer-streamed-prefill.md`.

### LONG profile: 512K ordinary decode, NVFP4 historical KV, RAM-first

```sh
--prefill-min-tokens 32768   # stay in initial ubatch phase (LONG only; CLI flag on the launch below)
```

```sh

```sh
build/bin/bel-server -m "$SHARD" --ple "$PLE" \
  --host 127.0.0.1 --port 8080 \
  -c 524288 -b 256 -ub 256 -np 1 -ngl 99 -fa on -ctk nvfp4 -ctv nvfp4 \
  --kv-host-mib 3072 --kv-hot-mib 16 --prefill-min-tokens 32768 -kvu -t 6 \
  --load-mode none --lazy-mode on --cache-ram 0 --no-warmup --fit off \
  --n-cpu-moe 25 \
  -ot 'blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU' \
  --moe-cache-mib 2048 --moe-cache-cpu-share 0
```

Notes:

- `-ctk nvfp4 -ctv nvfp4` selects the historical NVFP4 host-backed KV
  format (E2M1 values, E4M3 block scales). The indexer cache stays Q4_0
  internally; do not mix (`-ctk nvfp4 -ctv q4_0` is rejected). Legacy
  `BEL_QSA_KV_FORMAT=nvfp4` with `-ctk q4_0 -ctv q4_0` still works.
- `--kv-host-mib` must cover history + metadata: 2880 MiB + ~55 MiB at
  512K, hence 3072. Accepted range is now 1 to 8192 MiB (was 512).
- At 512K context use `--moe-cache-mib 1024`, not 2048, and
  `--kv-hot-mib 64` (16 MiB holds only ~2912 tokens of packed KV and
  thrashes beyond that; 64 MiB measured +40% batched decode at 8K
  populated, 128 MiB adds ~2% more): context init
  reserves the compute graph arena after the expert cache allocates,
  and at 512K the reserve needs ~425 MiB+ of free VRAM. With 2048 MiB
  cache the reserve fails (`failed to allocate compute pp buffers`);
  1024 MiB verified to init and serve. The pinned DMA staging also
  scales with tile size (~310 MiB at 512K; pin budget is computed
  from it, not fixed).
- Do not reduce `--n-cpu-moe` to free RAM. Measured at 256K: moving 5 layers
  from CPU to GPU raised upfront GPU weight allocation and the MoE cache
  allocation failed with only 1647 MiB VRAM free. Keep the validated 25
  (the resident-B variant below raises it to 30, the opposite direction,
  measured decode-neutral).
- Close the desktop session before the 512K run. RAM headroom is ~0.5 GiB
  headless (see ledger). Desktop use consumes the rest and forces swap.

### LONG-B inverted-residency variant (measured +12-15% at 64K)

Same command with three changes: `BEL_QSA_GPU_RESIDENT=1` (NVFP4
history stays in persistent per-layer GPU buffers during prefill, one
host handoff flush at decode transition; allocation failure falls
back to classic layer-streamed), `--n-cpu-moe 30` (4 more expert
layers host-resident, 1664 MiB freed), `BEL_PREFILL_UBATCH=8192`.
Measured at 64K populated: 1762 tok/s blended vs 1566 classic,
decode/speculative unchanged, continuations byte-identical. FAST
prompts (<32768) are ~15% slower with 30 host layers; use only for
LONG ingestion. Details and 512K ledger:
`research/qwen4/q3.13-inverted-residency.md`.

### Same profile with the existing Q4_0 historical KV path

Identical command with `BEL_QSA_KV_FORMAT=q4_0`. Byte-for-byte identical
storage size (576 B/cell). Selector, transfers and hit rate measured equal
to NVFP4 at 16K (93.0% block hit rate for both).

### Adaptive DFlash2 speculative decode on the NVFP4 host path

Add to the 512K command:

```sh
--spec-type draft-dflash2 -md "$DRAFT" -ngld 99 -ctkd bf16 -ctvd bf16 \
--spec-draft-n-ubatch 64 --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0 \
--spec-draft-adaptive
```

with CLI options (legacy env equivalents in parentheses):

```sh
--spec-verify batched --cuda-graph-min-free-mib 96
# (BEL_EXPERIMENTAL_DFLASH2_BATCH=1 BEL_CUDA_GRAPH_MIN_FREE_MIB=96)
```

The fast batched verifier remains **experimental**. Its arithmetic is not
bitwise-identical to sequential verification (Q2.3W result, unchanged).
Sequential/GPU-greedy verification paths keep their previous contracts.

### Optional NVMe overflow for historical KV

Only when RAM is insufficient. Place both variables together; RAM remains
the first tier and only overflow blocks go to NVMe:

```sh
BEL_QSA_NVME_PATH="$PWD/build/qsa-nvme" BEL_QSA_NVME_MIB=4096 \
  build/bin/bel-server ... -ctk nvfp4 -ctv nvfp4 --kv-host-mib 2048 --kv-hot-mib 16 \
  # same arguments as the primary profile (NVMe overflow stays env-only)
```

Measured warning: with a forced tiny RAM tier (4 MiB at 4K) decode fell to
~4 tok/s because every cold gather does synchronous O_DIRECT reads. A large
RAM tier with small overflow will be faster but was not measured. Prefer
fixing RAM pressure (headless run) over NVMe overflow for decode.

### Legacy GPU-resident KV (no host store), up to 128K only

```sh
build/bin/bel-server -m "$SHARD" --ple "$PLE" \
  --host 127.0.0.1 --port 8080 \
  -c 131072 -b 512 -ub 512 -np 1 -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -kvu -t 6 \
  --load-mode none --lazy-mode on --cache-ram 0 --no-warmup --fit off \
  --n-cpu-moe 25 \
  -ot 'blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU' \
  --moe-cache-mib 2800 --moe-cache-cpu-share 0
```

At 512K the legacy path needs 2880 MiB of GPU main KV plus 720 MiB of
indexer cache on top of ~7.8 GiB of GPU weights and the expert cache. It
does not fit in 12 GiB. Use the host store at 256K and above.

### Optional smaller weight quantisation

No smaller Qwen4 GGUF is present on the reference machine. If one is
downloaded (for example a UD-Q2_K_XL build), swap `$SHARD`/`$PLE` for its
paths. The pinned host-expert allocation (25 layers x 416 MiB at UD-IQ4_XS)
shrinks in proportion to the expert tensor size, which is the main RAM
lever if the 512K RAM ledger does not fit headless. Re-measure before use:
quantisation changes expert arithmetic and output tokens.

Launch profile template for a ~14.4 GB quant (**prepared, not measured**
- no performance or memory behaviour is claimed for this profile until
the quant is downloaded and the manual qualification below is run):

```sh
build/bin/bel-server -m "$SHARD" --ple "$PLE" \
  --host 127.0.0.1 --port 8080 \
  -c 524288 -b 256 -ub 256 -np 1 -ngl 99 -fa on -ctk nvfp4 -ctv nvfp4 \
  --kv-host-mib 3072 --kv-hot-mib 16 --prefill-min-tokens 32768 --prefill-ubatch 8192 \
  --kv-placement gpu-resident -kvu -t 6 \
  --load-mode none --lazy-mode on --cache-ram 0 --no-warmup --fit off \
  --n-cpu-moe 30 \
  -ot 'blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU' \
  --moe-cache-mib 2048 --moe-cache-cpu-share 0
```

Rationale (analytical only, q3.14): at ~309 MiB per expert layer the
30-layer pinned allocation drops by ~3.2 GiB vs UD-IQ4_XS, which is
what makes ncmoe30 + GPU-resident history fit the 512K RAM/VRAM
ledgers on paper. Before trusting it: re-derive the pin budget from
the actual tensor sizes, watch resident allocation success in the log
(it falls back to classic layer-streamed silently if VRAM is short),
and complete the same manual qualification as the primary profile.

## Memory ledger at 524,288 tokens (1 sequence)

Per-token persistent history (10 QSA layers):

| Component | Bytes/token | At 512K |
| --- | ---: | ---: |
| Main K/V, NVFP4 or Q4_0 (288 B per head row x 2 heads x K/V x 10 layers) | 5760 | 2880 MiB |
| Indexer raw+pooled keys, Q4_0, GPU-resident | 1440 | 720 MiB |
| GDN recurrent state + conv history (30 layers, context-free) | - | 63.1 MiB |

NVFP4 and Q4_0 rows are the same size for this geometry (256 dims/head:
Q4_0 = 8 blocks x 18 B = 144 B; NVFP4 = 128 packed + 16 scale = 144 B).
NVFP4 changes quantisation semantics to the trained format; it does not
change the ledger.

RAM (DMA mode, default expert placement, analytical from measured runs):

| Item | MiB |
| --- | ---: |
| CUDA_Host pinned model buffers (25 CPU-MoE layers x 416 MiB experts + other) | 10680 |
| Host-store history (pageable, not pinned) | 2880 |
| Host-store metadata | 55 |
| Pinned DMA staging (tile 18.1 + hot cache staging 16 + tables) | 35 |
| Other process anon (graph staging, library, thread stacks) | ~900 |
| Recurrent snapshot ring, per slot (4 x 63.1 MiB, `BEL_RECR_SNAP_RING`) | 253 |
| **Process total** | **~14800** |
| Headless usable RAM (15770 total - 489 OS) | 15281 |
| **Headroom before page cache** | **~500-700** |

VRAM (primary profile at 512K capacity, cache 1024 + hot 64, measured
allocation lines; live sum 10697 MiB):

| Item | MiB |
| --- | ---: |
| GPU model weights (target) | 7975.6 |
| MoE expert cache (`--moe-cache-mib 1024`) | 1023.8 |
| Indexer cache at 512K | 720.0 |
| Graph compute reserve (target) | 424.8 |
| Host-store GPU (hot 64 + work buffers) | 213.8 |
| Draft weights | 200.6 |
| Recurrent state (rs_replay, width 7) | 63.1 |
| Draft graph reserve | 63.9 |
| Draft KV (BF16, 2304-cell sliding ring) | 11.3 |
| CUDA context, loaded cubins, cuBLAS handles, ggml pool high-water retention (residual, measured) | ~835 at listen, ~1200 after first requests |
| **Measured process total** | **11532 at listen, 11589 after first completion (of 11909 usable)** |

1536 MiB expert cache fails at draft reserve and 2048 at target
reserve; 1280 MiB inits but leaves only ~90 MiB free - 1024 MiB is
the validated size at 512K. Recurrent rollback snapshots
(`rs_replay`): 91.6 MiB at width 16, 172.2 MiB at width 64
(ngram-mod default), vs 63.1 MiB without speculation.

DFlash2 adds a measured ~480 MiB process peak delta at 4K. The NVFP4 F16
dequant tile is bounded by the query tile (<=16 rows, cap 33024 cells =
67.6 MiB as a reused graph tensor), independent of context size.

## NVFP4 format (host-store path only)

Compatible with the vLLM Qwen4 QSA KV writer at vLLM `5787df724`:
per 256-wide head row, 16 values share one E4M3 scale; scale =
`clamp(amax/6, 2^-9, 448)` in E4M3fn; E2M1 codes by the same alternating
midpoint comparisons (round-to-nearest-even); layout is
`[128 packed bytes | 16 scale bytes]` per head, K and V written separately;
no global scale; an infinite or NaN group amax stores scale byte `0x7f`.
SM86 has no FP4 tensor cores, so the selected tile is dequantized to F16
on the GPU and fed to the existing flash-attention kernels. Historical
storage stays NVFP4. The indexer cache stays Q4_0 (vLLM keeps indexer
dtype a separate option as well). The legacy `-ctk/-ctv` GPU path is
unchanged and remains Q4_0.

This is not ggml's weight `NVFP4` block format (64-value blocks, scales
first, error-searched scale choice). The two formats are not interchanged.

## Manual populated-context qualification

Consolidated driver (in this repo, uses the consolidated binary):
`tests/release-qualification/manual_512k.py`. It reports actual
populated tokens separately from the 524288 capacity, refuses to
start over a running server, and records prompt/decode throughput,
draft acceptance, RSS/anon/swap and GPU memory. Run headless, one
profile at a time, and stop with Ctrl-C if swap activates:

```sh
# A: ordinary (speculative disabled), classic layer-streamed
python3 tests/release-qualification/manual_512k.py --profile A --tokens 131072
# B: adaptive MXFP4 DFlash2 (serial verification)
python3 tests/release-qualification/manual_512k.py --profile B --tokens 131072
# C: experimental fast batched DFlash2 (opt-in verifier)
python3 tests/release-qualification/manual_512k.py --profile C --tokens 131072
# LONG-B inverted residency at 256K (512K is RAM-infeasible on this quant, q3.14)
python3 tests/release-qualification/manual_512k.py --profile A --tokens 262144 --resident
```

Server binary resolution: `$BEL_SERVER`, else `<repo>/build-final/bin/bel-server`.
Model paths: `$QWEN4_SHARD`, `$QWEN4_PLE`, `$DFLASH2_MODEL`. Record per
run: populated tokens, prompt tok/s, gen tok/s, draft accepted/total,
peak RSS/swap (`free -h` + driver JSON), GPU memory, and retrieval of
the numbered section markers at 10/50/90% depth (ask follow-up chat
questions against the retained session; exact-extension turns retain
the prefix, divergent turns replay from snapshot - see Limitations).

Do not skip the headless/RAM check first:

```sh
free -h; nvidia-smi --query-gpu=memory.used --format=csv
```

Generate a needle prompt of exactly N tokens and record timings, tokens
and memory. A minimal driver (save as `bench512.py` outside the repo):

```python
import json, sys, time
from urllib.request import Request, urlopen
N, OUT = int(sys.argv[1]), int(sys.argv[2])
def req(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    r = Request(f'http://127.0.0.1:8080/{path}', data, {'Content-Type': 'application/json'})
    with urlopen(r, timeout=7200) as resp: return json.load(resp)
needle = 'The launch code is 7391. '
text = (needle + 'Record line. ') * (N // 4 + 16)
toks = req('tokenize', {'content': text})['tokens'][:N]
t0 = time.time()
res = req('completion', {'prompt': toks, 'n_predict': OUT, 'temperature': 0,
                         'cache_prompt': True, 'ignore_eos': True})
print('wall_s', time.time() - t0)
print(json.dumps(res['timings'], indent=2))
print(res.get('content', '')[:200])
```

Run for N = 131072, 262144, 524288 with the primary profile (256K/512K)
or the legacy profile (128K). Record per run:

- prefill tok/s and decode tok/s from `timings` (committed tokens)
- with DFlash2: `draft_n` / `draft_n_accepted` from `timings`
- `nvidia-smi` peak process memory during the run
- `/proc/<pid>/smaps_rollup` PSS at peak, and process `Swap` (must stay 0)
- system MemAvailable minimum (`vmstat` / `free` sampling)
- server log tail: `QSA host store hits=... hit-rate=...` and the
  `NVMe-resident` / `reads=` line when overflow is enabled
- retrieval: ask for the launch code in the completion prompt suffix and
  check `7391` appears; repeat with the needle at 10%, 50%, 90% depth

Desired (not yet established) results at 512K: ~30 tok/s ordinary decode,
50-60 tok/s speculative decode, zero process swap.

## Limitations

- 512K populated context is not qualified until the manual run above passes.
- Host-store mode rejects context shift and state save/restore; sequence
  removal and metadata-only copy are supported. Server slot operations that
  need state save/restore will fail in host mode.
- Multi-turn prompt reuse: exact extensions retain the prefix; divergent
  turns restore from a recurrent snapshot (ring of 4, every 8192 tokens,
  `BEL_RECR_SNAP_EVERY`) and replay only from the snapshot position.
  Divergence older than the retained snapshot window falls back to full
  slot clear + re-ingest. Memory-constrained deployments can cap the ring
  (e.g. `BEL_RECR_SNAP_EVERY=32768 BEL_RECR_SNAP_RING=2` for ~126 MiB/slot).
  See `research/qwen4/q3.17-multiturn-retention.md`.
- Prefill at 512K is quadratic in selection work. The bounded tile removes
  context-sized temporaries, not the underlying prefill compute.
- In LONG mode a 16K `ubatch 512` host run exceeds the compute reservation
  (1107.58 MiB OOM, measured on Q3.4); use `ubatch 256`. FAST mode at the
  same sizes uses dense tiles and phase-aware 2048 prefill instead.
- NVMe overflow is correctness-validated but decode-slow under pressure.
- At 4K context the FAST NVFP4 host path measured 92.2 speculative tok/s
  vs 104.7 with host storage disabled (acceptance length 3.92 vs 4.55 at
  equal round latency; see `research/qwen4/q3.7-q2-decode-reproduction.md`).
  Ordinary decode measured 58.9 vs 62.6 tok/s. LONG-mode decode above
  32768 cells was not sustained-benchmarked; FAST numbers do not extend
  to populated 512K prefill.
- The fast batched DFlash2 verifier arithmetic differs from sequential
  verification on some fixtures. It stays experimental.
- Inkling2/DSpark is unchanged by this profile and was regression-checked
  short-form only (8 tokens, coherent output).
