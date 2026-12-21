# G05: execution squeeze on RTX 3060 12 GiB

Local `research/glimmer-g05`, based on `research/glimmer-g04` at `6295284f0`. All changes are to the standalone research harness and evidence. No model weights, release changes or remote push.

**106.53 emitted tok/s** on the original three-domain benchmark (`da2`), up from 84.76 on the remeasured G04 commit and 79.27 in its earlier report. Including the much less predictable prose case gives **60.74 tok/s**. Uncached prefill reached 1,028.11 tok/s with the active GPU draft in the final rebuild (1,037.34 during tuning) and 1,003.09 tok/s at populated 128K. The aggregate goal passed; 1,500 pp/s, 140 coding tok/s, 75 ms three-domain verification and 22 ordinary tok/s did not. No 1M prefill.

## Matched generation

One timed sequence per task and mode after warmup. Same pp=128, tg=64, ubatch=128 and greedy target, draft fully resident even in base. `43224` draft (1,261.83 MiB), Q4_0 draft KV, gate spill 121, DMA4, arena 10,040 MiB (10,022.59 packed), 1,414.64 MiB pinned, 47.34 MiB staging. Sampled 12,123.06 MiB VRAM peak, 164.94 MiB free, RSS HWM 3,242.37 MiB, available RAM minimum 11,801.81 MiB. Aggregate = total emitted / total generation wall time, not mean rates. No per-domain mode selection.

| Task | base | d15 | da | da2 | da2 commits/round |
|---|---:|---:|---:|---:|---:|
| Code | 14.944 | 135.648 | 136.029 | 135.863 | 12.800 |
| Math | 14.934 | 84.096 | 85.021 | 91.539 | 8.000 |
| Factual QA | 14.959 | 97.031 | 101.326 | 101.260 | 9.143 |
| Three domains | 14.946 | 101.457 | 103.511 | 106.533 | 9.600 |
| Prose | 14.792 | 22.510 | 26.555 | 26.530 | 2.133 |
| All four | 14.907 | 54.058 | 60.024 | 60.741 | 5.120 |

All three speculative modes matched the respective base sequences 64/64 in all four cases. Three-domain da2 accepted 172/252 proposals over 20 rounds vs 172/300 for d15. Mean da2 ms/round: **78.318 verify**, 10.786 proposal, 1.000 injection, 0.004 host pick, 0.003 rollback, 90.113 total. Fixed d15 took 82.813 verify and 94.621 total. Verification includes the other target operations, overlapped DMA and backend sampling. The final larger draft placement sacrifices ordinary speed vs the remeasured 16.40 G04 ordinary control, despite exceeding the previously published 14.37.

### Extended check: same prompts, 128 emitted tokens

| Task | base tok/s | da2 tok/s | rounds | positions matching base | common prefix |
|---|---:|---:|---:|---:|---:|
| Code | 14.897 | 138.246 | 10 | 128/128 | 128 |
| Math | 14.985 | 103.420 | 14 | 128/128 | 128 |
| Factual QA | 14.963 | 116.000 | 12 | 128/128 | 128 |
| Prose | 14.828 | 24.408 | 64 | 87/128 | 86 |

The three-domain aggregate was 117.539 tok/s (384/384, 348 accepted out of 468 offered, mean verify 78.926 ms, total 90.750 ms). Including prose it was 60.156 tok/s. The first prose mismatch is token 87, base ID 4089 vs da2 ID 21853. This is a later divergence than the G03 control. Exact speculative equivalence is not established. This extends generation length, not prompt diversity or task quality evaluation. Peak sampled VRAM was 12,123.12 MiB, free minimum 164.88 MiB. Raw logs: `matched.txt`.

## Uncached prefill

**Final independent rebuild** (`reproduce.sh prefill`, `prefill-final.txt`): d15 measured 738.86, 888.83, 961.99, 985.11, **1,028.11** and 1,025.15 pp/s at ubatch 256 through 2,048 in the table order below. Base measured 746.37, 899.82, 973.93, 1,001.80, 1,043.09 and 1,039.18. At 512, this is +13.2% over the matched G04 d15 control. All six d15 checks matched the three-token base continuations and passed both memory guards. The peak d15 profile used 11,799 MiB VRAM and 4,335 MiB RSS. Six separate synthetic panel comparisons with the G04 kernel (including 65, 129, 255 and 513 token tails, all three K dimensions) had zero unequal FP32 outputs.

The sweep used 3,072 actual input tokens, synthetic `code`, tg=3, host INT8 BasinKV, `mix` on GPU, Q4_0 draft KV and one DMA slot. Each mode clears both relevant caches before timing, after warming kernels and allocation. `base` keeps the draft resident; `d15` also injects the last 2,048 prompt features into the draft. Timing includes target attention, stage/commit, and synchronization but not model load, packing or tokenization. The 2,048 case has a 1,024 tail. These are the prefill-stage results (`p1`, before the all-projection codebook and verification updates), not a synthetic GEMM extrapolation.

| ubatch | spill / arena MiB | base pp/s | d15 pp/s | sampled VRAM / free MiB | RSS HWM MiB |
|---:|---:|---:|---:|---:|---:|
| 256 | 112 / 9820 | 754.67 | 746.45 | 11861 / 427 | 3414 |
| 512 | 112 / 9820 | 906.12 | 900.66 | 12015 / 273 | 3440 |
| 768 | 115 / 9610 | 980.59 | 969.14 | 11959 / 329 | 3642 |
| 1024 | 119 / 9390 | 1012.27 | 996.49 | 11891 / 397 | 3896 |
| 1536 | 126 / 8990 | 1050.89 | 1037.34 | 11799 / 489 | 4354 |
| 2048 | 133 / 8580 | 1044.04 | 1032.30 | 11697 / 591 | 4812 |

The G04 controls at identical placement gave 599.90 and 785.38 d15 pp/s at 256 and 512 respectively. At 512 that is a 14.7% gain without extra memory. The initial short-profile 104/10240 run at 512 failed compute-buffer allocation and does not qualify. Larger ubatches pay for runtime buffers with more pinned projections and thus cost decode speed. Short-domain and long-context results are separate profiles, not simultaneous maxima.

- `zip_s8_gemm`: four stages of `cp.async`, three groups in flight, one CTA barrier per step. Issue empty groups while draining. Stage FP32 activation scale and scaled sum in two alternating shared banks and fetch weight metadata earlier. Change activation load mapping to contiguous halves. Main tile is 128x64, 4x2 warps; 64x64 handles rows not divisible by 128. G256 prefill retains the FMA expression and accumulation order. Use up to 6,144 output rows at K=6656 in the existing panel instead of always 2,048; K=19968 still uses 2,048. This amortizes unpack across tokens, not across separate calls.
- `prefill-lab.txt`: records start with rows, K/256 and batch. Variant labels are BM,BN,M-warps,N-warps,stages[,stats: direct=0/shared=1/vector=2]. On 19968x6656x512 the retained tile reached 76.95 TOPS with the correction epilogue, 124 registers, 33,792 shared bytes, two CTAs/SM, no spill and zero unequal outputs vs the old kernel. The 2048x19968x512 case gave 76.81 vs 63.24 TOPS. Rejected local-memory variants. No 95-TOPS no-correction timing counts as useful work.
- The projections alone (excluding the head) require roughly 50.3 GOP/token. Even 76.95 TOPS sustained would imply about 1,530 tok/s *before* unpack, attention and orchestration. The 1,500-2,000 objective is unmet. There is still a global panel round-trip. A fused larger-M compressed prefill kernel, two explicit M subpasses and new native INT4 arithmetic were not validated. G02-E's exact two-pass INT4 results did not justify switching. No change to the prefill activation precision.

## Verification and residency

- First measured the actual G04 `6295284f0` w4s4 dispatch (`baseline.txt`): 94.458 ms/round d15, 83.668 tok/s d15, 84.757 da2, 16.399 base across code/math/QA. Its da2 rates were 116.661/67.144/83.821. All three speculative modes matched base on all four 64-token cases, including prose. The published 79.27 was an earlier dispatch. Do not attribute the entire difference from 79.27 to G05.
- The verifier copies a 16 KiB expanded dictionary into shared memory once per CTA. Each record is the code length and three byte magnitudes; three byte permutations recover twelve magnitudes. Cache the K directory in lane registers for splits of at most 32 groups and look ahead one header. Stage the first 384 words while reading sizes, then only the required tail. Host dispatch checks minimum code length and maximum tile size at pack time (5 bits, max 665 words, plus up to 3 alignment words vs 768 available); otherwise use the reference path. Load G32 activations directly, exchange scale/offset by warp shuffle and transpose the warp-private tile via `ldmatrix.x4`. Only the dictionary requires CTA synchronization. No forced occupancy cap. `resources.txt` contains compiler counts. The small projections still use four splits and the large head uses one.
- `zip-lab.txt`: z0 is G04, z1 expanded LUT with shared activations, z2/z3 compact with padded/reordered activation staging, z4 register-direct, z7 adds early payload staging, directory caching and matrix loads, z10 increases scratch, z12/z15/z17 use ping-pong staging and z16 uses header lookahead. The second buffer cost occupancy and did not win. Isolated split winners varied; changing the reduction tree can change generation. The retained dispatch prioritizes validated end-to-end behavior. CUDA graph capture is still disabled because the host-driven ring and BasinKV callbacks are not graph safe. The optional backend greedy sampler consumes the final post-softcap logits via llama's existing sampler chain. Its GPU cost is included in verification, not free; `pick_ms` measures token retrieval only.
- Wide LUT GEMV in the `v4` ablation reduced ordinary decode to ~13.3 tok/s and was reverted along with the wide panel unpack. The compact 16-bit table remains on both paths. The all-417 magnitude histogram (`codec.txt`) reduced packed+pinned size from 11,439.94 to 11,437.23 MiB, or 3.620158 to 3.619299 bpw. No target requantization. The compact header remains 43 words. Even two saved words per tile would save at most 24.7 MiB across these projections; no validated 41-word codec was found.
- `G05_GATE_SPILL=1` spreads spills above 104 across attention gates instead of FFN-down; the DMA order is Q, gate, output. This retains the four-slot ring without four 58 MiB slots. For long contexts leave it off and use one slot for the larger spill. Draft figures refer to all five FFN layers in order, where 2=Q2_K, 3=Q3_K, 4=Q4_0. FC, attention, convolution projection and selector codebooks remain Q4_0. Screening `draft.txt` includes `mix` (22222), 32223, 42224, 42222, 32222, 22223 and 22224. In 43224 the first and final FFNs are Q4_0 and the second is Q3_K. 43224 at da2 screened at 107.84 tok/s with 5/8/7 rounds; 32223 took 5/10/7 with da2 despite 5/8/7 with d15. Restoring only the endpoints at Q4_0 did not recover 16 commits on code. Screening used different placement and sampling settings as recorded, so it measures whole profiles, not isolated layer sensitivities.

## Correctness

`G04_USE_ZV=0` selects G03 unpack + `verify_mm` + ordered finish. On the same mixed draft, pp=128 and tg=64, it reproduced the prose failure both on the starting commit and with the new prefill. The earlier 41/64 was a count of matching positions, **not** the prefix. The common prefix is 39 tokens. At zero-based index 39 the base top token is 341 (16.85350, runner-up 330 at 16.77934); G03 picks 24 (16.84685, then 341 at 16.47435). That changes `pages and` to `pages,`. The measured ZipVerify ablation picks 341 (16.93106, then 24 at 16.85247) in both widths. See `ablation.txt` v3-ref and v4-mix. This is not a new ZipVerify-only divergence. It does not prove a single near-tie rounding error: batched attention, quantized KV, intermediate activation quantization and FP reduction order can all affect the prefix state. No universal speculative equivalence claim.

The final lossless audit byte-compared 14,361,904,128 bytes over 418 FQ4 tensors, including the embedding tensor, with no failure. The dispatched verifier (not merely a different tuning variant) was checked against G03 on layer 0 Q, gate and down plus a 32,768-row head slice at B=6,8,11,16. All 16 comparisons were finite and the largest absolute difference was 9.5e-7. The audit covers the packed weight codes, FP16 scales and fractional offsets; floating-point batched output is **not** byte-identical to the reference. See `codec.txt`.

## Populated context and the 1M budget

Both runs used the retained executable, `mix` draft, `da2`, GPU sampling, INT8 cold KV, sphere4 index, hot=8192, 13 full layers, DMA1. Each was one uncached prompt with one needle at 25% and a request for up to 32 generated tokens. Both produced the same 20-token continuation ending at EOT, with 724913 twice. No matched long-context base, multi-needle or quality claim. Different spill counts mean this is not a controlled latency scaling comparison.

| pp | ubatch / spill / arena MiB | pp/s (seconds) | emitted/s | verify / Basin commit ms per round | VRAM peak / free MiB | RSS HWM / min MemAvailable MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 65536 | 1024 / 116 / 9560 | 975.58 (67.18) | 29.93 | 117.83 / 1.50 | 12067 / 221 | 4042 / 10471 |
| 131072 | 1536 / 122 / 9220 | 1003.09 (130.67) | 26.88 | 132.49 / 2.21 | 12053 / 235 | 4894 / 9478 |

INT8 cold storage costs 13 layers x 2 heads x K/V x (128 bytes + 4-byte scale) = 6,864 bytes/token, or 6,864 MiB at 1,048,576 tokens before padding. With the 128K placement's 2,243 MiB pinned weights, expect ~9,107 MiB pinned just for these two components. Increment from 128K is about 6,006 MiB: extrapolating the measured minimum MemAvailable gives ~3,472 MiB left, only ~912 MiB beyond the 2.5 GiB guard before any other growth. RSS alone is not an adequate pinned-memory budget. For 16-token blocks the sphere data alone (64+4+4 bytes per KV head and block) grows by ~102 MiB; CPU-to-GPU maps and working buffers also grow. That could consume the 128K profile's VRAM safety margin. Use a smaller arena with additional spill, check allocation and sampling first, and budget prompt plus generation positions separately. INT8 looks plausible on host but the full system is unproven. WHT4 would reduce the cold tier to 3,536 MiB with different numerics. No 1M allocation or prefill was attempted; the research runner still caps pp at 262,144.

## Reproduce

Local RTX 3060 SM86. Requires `build-glimmer/bin` with the fork's CUDA libraries, the matching Glimmer files under `~/Models`, `~/basinkv` and `ccache`. Use a fresh OUT, disk-backed WEIGHTS and exclusive GPU access. No weights are in the checkpoint. Each command starts a new process. See `reproduce.sh` for all environment variables. The build uses the G04 harness, not a separate architecture or a release binary.

```bash
export OUT=/tmp/g05-repro WEIGHTS=$HOME/.cache/glimmer-g05
r=research/glimmer/g05/reproduce.sh
bash "$r" build
bash "$r" convert
bash "$r" audit
bash "$r" matched
bash "$r" extended
bash "$r" prose
bash "$r" prefill
bash "$r" 64k
bash "$r" 128k
```

For the matched starting control use the G04 runner from `6295284f0` with the `mix` file, `G04_WARM_DF=1 G04_ARENA_MIB=10240 G04_DRAFT_KV=q4_0 G04_DMA_SLOTS=4 G04_ADAPT_THRESH=0.25`, arguments `128 64 code,math,qa,prose base,d15,da,da2 104 128 6`. For the G03 control set `G04_USE_ZV=0` with `128 64 prose base,d15 104 128 6`. Logs preserve raw timing, command, correctness and memory lines, excluding verbose model-loader output and generated prose. Historical lab variants and negative trials are measurements, not switches in the retained implementation. NVML and process status sampled every 25 ms; short transient peaks may be missed. The `measure.py` guards are 128 MiB free VRAM and 2.5 GiB available system RAM.
