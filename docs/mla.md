# MLA and sparse latent attention

Betelgeuse's MLA path is an experimental native Inkling feature. It applies to the model's eight
global-attention visits. The 40 local-attention visits, recurrent passes, native expert weights and
routing stay unchanged. The latent basis is model-specific and is not included in the release.

## Configuration

`INK2_KV_LATENT` points to an `INK2LAT2` basis file. The file contains eight independent ranks and
FP32 projection data. Each rank must be a multiple of 64 from 64 through 1024. Ranks are stored in
the basis file, so one file can use different ranks for different visits.

| Variable | Values | Default | Effect |
| --- | --- | --- | --- |
| `INK2_KV_LATENT` | Path | Disabled | Loads and enables latent attention. |
| `INK2_LATENT_FMT` | `f32`, `bf16`, `fp8`, `i8`, `i4` | `f32` | Storage format for all visits. `fp8` is E4M3. |
| `INK2_LATENT_FORMATS` | Eight comma-separated formats above | Unset | Overrides the format separately for each ordered global visit. |
| `INK2_LATENT_MASK` | Hex bit mask, `00` to `ff` | `ff` | Enables latent storage for selected visits. Bit 0 is the first visit in `FULL_SLOTS` order. |
| `INK2_LATENT_DECODE` | `legacy`, `tiled` | `legacy` | Selects the latent decode kernel. |
| `INK2_LATENT_SHARE_PREFILL` | `0`, `1` | `0` | Shares latent unpack work between prefill query groups. This is experimental. |
| `INK2_LATENT_DIRECT` | `1` | `1` | Only direct latent attention is implemented. Setting it to `0` exits with an error. |

The format list order follows the latent basis visit order, whose native slots are 5, 11, 17, 29,
35, 41, 47 and 23. `INK2_LATENT_MASK=3f` enables the first six visits and leaves slots 47 and 23
on native attention.

Sparse selection uses `INK2_CISA`:

| Value | Mode |
| --- | --- |
| `0` | Dense attention. |
| `1` | Per-head indexed selection. |
| `2` | Include every historical chunk; no top-K selection. |
| `3` | Exact attention-mass selection. |
| `4` | Hierarchical block selection. |

Other CISA settings are `INK2_CISA_MASK` (hex visit mask, default `ff`), `INK2_CISA_TOPK` (1 to
64, default 32), `INK2_CISA_WIN` (recent window in tokens, rounded to 64 and limited to 262144;
default 1024), and `INK2_CISA_MODE` (`per_head`, `qshare`, or `gqa_max`; default `per_head`). The
boolean settings are `INK2_CISA_PREFILL`, `INK2_CISA_SORT_SHORTLIST`, `INK2_CISA_FUSED`,
`INK2_CISA_REUSE_LOGITS`, and `INK2_CISA_GROUP_RERANK`. Fused mode requires hierarchical selection,
latent visits and a window no larger than 4096. Exact-logit reuse requires hierarchical latent
attention and cannot be combined with fused mode. Grouped rerank requires exact-logit reuse. Exact
and hierarchical selection require dense prefill.

Experimental environment overrides are ignored by the server unless
`INK2_ALLOW_TUNING_OVERRIDE=1` is set. The 262144-position engine limit is not a claim that a given
basis or sparse selector has been validated at that length.

## Projected memory

The table is the modeled 262144-token footprint for all eight global visits. Payload, projection,
index, decode scratch and prefill workspace are separate components. These numbers are projections
from the checked-in MLA V2 memory ledger, not measured process or VRAM readings. They exclude the
model weights, local KV, expert pools and recurrent state.

| Rank per visit | FP8/INT8 payload MiB | INT4 payload MiB | BF16 payload MiB | FP32 payload MiB | Projection MiB | Index MiB | Decode scratch MiB | Prefill workspace MiB, base/shared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 528 | 288 | 1024 | 2048 | 32.06 | 64 | 1.01 | 175.45 / 169.94 |
| 384 | 792 | 432 | 1536 | 3072 | 48.06 | 96 | 1.21 | 230.95 / 222.44 |
| 512 | 1056 | 576 | 2048 | 4096 | 64.06 | 128 | 1.42 | 286.45 / 274.94 |

Cache payload scales with context length. For a mixed rank/format file, per-visit payload follows
the basis rank and selected format. FP8/INT8 includes per-group FP16 scales; INT4 uses packed
nibbles and per-group scales. For example, the validated six-visit rank-512 FP8 layout plus two
native K8/V4 visits has a projected 1608 MiB global payload. Its modeled projection, index and
decode scratch are 48.05, 96 and 60.67 MiB. These are not measured 262K memory readings.

## Validated quality and limits

The 262K mixed profile uses rank-512 FP8 for the first six visits with hierarchical sparse
selection, while slots 47 and 23 remain native dense. It retrieved 5/5 items at 25.6 committed
tok/s in the historical long-context run. That throughput is below the 45-50 tok/s target.

Short-context tests isolated slot 47 rank-512 FP8 dense and sparse at 5/5. Slot 23 rank-512 FP8
scored 0/5; rank-512 BF16 scored 2/5; rank-1024 BF16 scored 5/5. All-eight rank-512 FP8 sparse
scored 3/5, all-eight rank-384 FP8 scored 0/5, and all-eight rank-512 INT4 scored 0/5. A
heterogeneous configuration with slot 23 at rank-1024 BF16 and the other seven at rank-512 FP8
scored 5/5 in short retrieval tests with dense and sparse decode. General long-document quality and
262K throughput for that eight-visit configuration are not established.

For a populated 262K run on a memory-constrained GPU, the six-visit mixed configuration is the
validated fallback. Do not switch the two remaining visits, alter the basis, rank or cache format,
or use a new sparse configuration with an existing session checkpoint. Those changes need a new
prefill and quality validation. INT4 and the lower-rank all-eight configurations save projected
memory but failed the recorded retrieval tests.

## Commands

Use the same calibrated basis that was used to populate the cache. Replace the paths below with the
actual local model and basis locations.

Validated mixed server profile:

```sh
MODEL=/path/to/Inkling-2-Mini
LATENT=/path/to/lat2_r512.bin
export INK2_ALLOW_TUNING_OVERRIDE=1
export INK2_KV_LATENT="$LATENT"
export INK2_LATENT_FMT=fp8 INK2_LATENT_DECODE=tiled INK2_LATENT_MASK=3f
export INK2_CISA=4 INK2_CISA_TOPK=32 INK2_CISA_WIN=1024 INK2_CISA_MASK=3f
export INK2_CISA_SORT_SHORTLIST=1 INK2_CISA_REUSE_LOGITS=1
build/bin/bel-server -m "$MODEL" -c 262144 -t 5 \
  --host 127.0.0.1 --port 8080 -ctk q8_0 -ctv q4_0
```

For a short dense-latent CLI check, leave CISA disabled:

```sh
MODEL=/path/to/Inkling-2-Mini
LATENT=/path/to/lat2_r512.bin
INK2_ALLOW_TUNING_OVERRIDE=1 INK2_KV_LATENT="$LATENT" \
INK2_LATENT_FMT=fp8 INK2_LATENT_DECODE=tiled INK2_LATENT_MASK=3f \
  build/bin/bel-cli -m "$MODEL" -c 4096 -t 5 \
  -p "Summarize the cache eviction policy." -n 64 --no-display-prompt
```

The long-context command requires a fresh, fully populated prompt before decode. The archived
38.6-minute prefill belongs to the prior mixed run; the release does not promise that prefill rate
or long-context throughput for other bases.
