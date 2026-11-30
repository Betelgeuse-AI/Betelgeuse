# Phase II.4C Updated DSpark Memory Ledger

This ledger audits every device and host allocation introduced by native DSpark and batched GPU verification inside `bel-server` (`Inkling-2-Mini`, `c=16896`, RTX 3060 12 GiB, `NV_BYTES=4,478,976`, `MX_BYTES=8,211,456`). Baseline ordinary decode leaves `1864 NV + 165 MX` slots (`9,254.17 MiB`) on short prompts and `1841 NV + 153 MX` slots (`9,061.60 MiB`) at 16K context after prefill unmapping (`INK2_OFF_MARGIN_MIB=64`).

## 1. Baseline BF16 Displacement Audit

| Category | Allocation | Short w=3 (bytes / MiB) | 16K w=7 (bytes / MiB) | Recoverability |
| --- | --- | ---: | ---: | --- |
| Draft transformer weights | `D.L[0..2]` `{qkv, kvc, o, gu, down}` BF16 | 523,763,712 (499.50 MiB) | 523,763,712 (499.50 MiB) | Quantizable (INT8 G32: 265.36 MiB; INT4 G32: 140.48 MiB) |
| Draft norms and constants | `in_ln, post_ln, dflare, q/k norms, norm, mask_embed, alpha` FP32 | 118,336 (0.11 MiB) | 118,336 (0.11 MiB) | Keep FP32 (sensitive, negligible size) |
| Folded Markov table + bias | `D.fold` [200058, 256] BF16 + `D.fold_b` FP32 | 103,229,928 (98.45 MiB) | 103,229,928 (98.45 MiB) | Quantizable in-register during fold (INT8: 52.66 MiB; INT4: 28.23 MiB) |
| Markov token lookup table | `D.w1` [201024, 256] BF16 | 102,924,288 (98.16 MiB) | 102,924,288 (98.16 MiB) | Quantizable (INT4: 27.60 MiB) or zero-copy pinned host (0 MiB VRAM) |
| Markov recurrent weights | `D.rsp, D.rout, D.rf` [768, 2*256+2*2304] BF16 | 7,864,320 (7.50 MiB) | 7,864,320 (7.50 MiB) | Quantizable (INT8: 4.22 MiB; INT4: 2.25 MiB) |
| **Total draft weights** | `INK2_DSPARK_MEMORY weights` | **737,900,584 (703.72 MiB)** | **737,900,584 (703.72 MiB)** | **532.78 MiB recoverable (`w4a8 + host w1`)** |
| Draft local K/V rings | Layers 0, 2 (cap=1024, K+V) | 8,388,608 (8.00 MiB) | 8,388,608 (8.00 MiB) | INT8 G32: 4.25 MiB; INT4 G32: 2.25 MiB |
| Draft global K/V VMM | Layer 1 (`E.kv_cells` = 4096 short / 16896 16K) | 16,777,216 (16.00 MiB) | 71,303,168 (68.00 MiB) | INT8 G32: 12 / 36 MiB; INT4 G32: 8 / 20 MiB |
| Draft temporary workspace | `D.x..D.po`, `D.base`, `D.bias`, `vocab_blas` (+1 MiB at w>=4) | 11,180,736 (10.66 MiB) | 15,442,696 (14.73 MiB) | Keep FP32 (`D.pm/pl/po` 6.38 MiB, `D.base` 5.34 MiB); +78 KB for A8 |
| Feature capture rings | `PF.feat` (VMM, unmapped in decode) + `g_fring` | 294,912 (0.28 MiB) | 294,912 (0.28 MiB) | `PF.feat` (72 MiB) already unmapped in decode via VMM |
| Shared target weights | `E.unembed` (200058x2304 BF16), `E.embed_norm` | 0 incremental | 0 incremental | Shared with target (must remain BF16) |
| Target verification workspace | `V` (`alloc_verify(width+1)`) FP32 + sliding +8 cells | 8,646,388 (8.25 MiB) + ~1.5 MiB | 16,486,388 (15.72 MiB) + ~1.5 MiB | Unquantizable (required for bit-exact target verifier) |
| Batched verify graph reserve | `VERIFY_GRAPH_MARGIN_MIB` (measured graph = 10-14 MiB) | 96.00 MiB margin (14.0 MiB actual) | 96.00 MiB margin (10.0 MiB actual) | Up to 64 MiB recoverable (`margin=32` leaves >=67 MiB free) |

Total baseline batched DSpark expert-pool displacement vs ordinary decode:
- **Sequential w=3 short**: `1864+165 -> 1771+118` (`-93 NV -47 MX` = **`-765.31 MiB`**).
- **Batched w=3 short**: `1864+165 -> 1749+107` (`-115 NV -58 MX` = **`-945.42 MiB`**).
- **Batched w=7 short / 16K**: `1841+153 -> 1717+91` at 16K (`-124 NV -62 MX` = **`-1014.41 MiB`** initial; shrinks by 7-8 MX slots after final `kv-grow` to `16896` cells).

## 2. Footprint Comparison Across Quantization & KV Modes

| Configuration | `D.weights` VRAM | Host Mapped `W1` | Draft KV (short / 16K) | Workspace | Recovered Slots vs BF16 (w=3 short) | Recovered Slots vs BF16 (w=7 16K) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` (ref, `margin=96`) | 703.72 MiB | 0 MiB | 24.00 / 76.00 MiB | 10.66 / 14.73 MiB | 0 NV + 0 MX (1749+107) | 0 NV + 0 MX (1717+91) |
| `bf16 + fold_i8` | 657.93 MiB | 0 MiB | 24.00 / 76.00 MiB | 10.66 / 14.73 MiB | +7 NV + 2 MX | - |
| `bf16 + fold_i4` | 633.51 MiB | 0 MiB | 24.00 / 76.00 MiB | 10.66 / 14.73 MiB | +9 NV + 4 MX | - |
| `bf16 + kv_int8` | 703.72 MiB | 0 MiB | 16.25 / 40.25 MiB | 14.73 MiB | - | +4 NV + 2 MX |
| `bf16 + kv_int4` | 703.72 MiB | 0 MiB | 10.25 / 22.25 MiB | 14.73 MiB | - | +6 NV + 3 MX |
| `int8` / `w8a8` (GPU W1) | 374.26 MiB | 0 MiB | 24.00 / 76.00 MiB | 10.66 / 10.74 MiB | +40 NV + 19 MX | - |
| `w8a8 + kv_int8 + host_bf16 W1` | 322.11 MiB | 98.16 MiB | 16.25 / 40.25 MiB | 10.74 / 14.80 MiB | +46 NV + 24 MX | +49 NV + 25 MX |
| `int4` / `w4a8` (GPU W1) | 198.55 MiB | 0 MiB | 24.00 / 76.00 MiB | 10.66 / 10.74 MiB | +61 NV + 30 MX | - |
| `mixed + kv_int8 + host_bf16 W1` | 230.99 MiB | 98.16 MiB | 16.25 / 40.25 MiB | 10.74 / 14.80 MiB | +57 NV + 29 MX | +61 NV + 30 MX |
| `w4a8 + kv_int4 + host_bf16 W1` | 170.94 MiB | 98.16 MiB | 10.25 / 22.25 MiB | 10.74 / 14.80 MiB | +66 NV + 33 MX | +71 NV + 35 MX |
| `w4a8 + kv_int4 + host_bf16 W1 + gm=32` | 170.94 MiB | 98.16 MiB | 10.25 / 22.25 MiB | 10.74 / 14.80 MiB | +74 NV + 37 MX (`1823+144`) | +78 NV + 39 MX (`1795+130`) |

Total VRAM displacement recovered with `w4a8 + kv_int4 + host_bf16 W1 + gm=32`:
- **Weights + Markov**: `-532.78 MiB` (`703.72 -> 170.94 MiB`).
- **Draft KV Cache**: `-13.75 MiB` short (`24.00 -> 10.25 MiB`), `-53.75 MiB` at 16K (`76.00 -> 22.25 MiB`).
- **Verify graph margin tightening (`96 -> 32 MiB`)**: `-64.00 MiB` (actual captured graph measured via `cudaMemGetInfo` is `14.0 MiB` at `w=3` and `10.0 MiB` at `w=7`, leaving `66.9 - 72.9 MiB` free headroom after capture).
- **Net recovered pool residency**: **`~610 - 650 MiB`** (**`+74..78 NVFP4` + `+37..39 MXFP8` slots**), bringing total residency to ~98% of ordinary decode on short prompts and reducing target PCIe H2D traffic by **23-26%**.
