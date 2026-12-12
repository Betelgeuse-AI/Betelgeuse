# Qwen4 ordinary decode on the 3060

Local research from 05730d29e. Use the managed profile. All options are opt-in.
Original GGUF IQ4_XS gate/up and Q4_K down remain byte copies. All eight selected experts contribute on the GPU. No draft, CPU dot product, routing prediction or quantization change is involved.

## Reproduce on this host

```bash
cd ~/fluxaeros-data/qwen4-route-pipeline
source ~/fluxaeros-data/route-lab/env
"$L/run" "$L/compile"
scripts/qwen4/route-pipeline.sh managed
```

Stop the server before another run. The launcher takes the existing lock, checks the GPU and serves on loopback 8080. Other profiles are reference and pull. The existing build uses ccache and SM86. The local lab holds the private data and runnable tools.

```bash
# Fresh isolated Pi projects. Each command owns the lock. Use new labels.
"$L/pi-run" ref2 --cache-mib 2048
"$L/pi-opt" managed2
# Matched callback gate on a real archived coding prefix
"$L/run" env BEL_MOE_CACHE_OVERLAP=0 ROT=1 DIRECT=1 LAYOUT="$L/fit" CACHE=8500 "$L/compare" verify2
python3 "$L/parity/check_full_logits.py" "$L/verify2.json"
# Rebuild the placement from local calibration
python3 scripts/qwen4/place_experts.py "$L/fit.qtr" "$L/fit2"
cmp "$L/fit" "$L/fit2"
```

Calibration used a different archived incident-window Pi request (010, 6016 prompt tokens and a 64-token cap). Q4T1 active rows count once in prefill and eight times in decode. Layout SHA256 is 595f6bde5a870364aefc2b3adbdbf940a8f9f553b70ca45e36a3f504451e00cf. Do not distribute raw traces or prompts.

## Fresh Pi results

One series per condition on the same build, reference first. Unprofiled with lightweight server telemetry, proxy timing and memory samples. The reference used 25 whole host expert layers, 2048 MiB cache, 64 MiB hot and dynamic prefill. Managed used 8500 MiB for the entire bank including previously GPU-resident experts, 180 MiB direct NVFP4 and fixed 2048 batch/ubatch. These are combined system results. Generation windows are all complete 32-token windows including the first.

| Metric | Reference | Managed |
|---|---:|---:|
| Generated tokens / requests / windows |3725 / 19 / 106|4029 / 20 / 116|
| Window median / p10 / minimum tok/s |52.97 / 50.88 / 40.63|61.71 / 60.34 / 58.80|
| Server generation tok/s |52.23|61.80|
| Output tokens per summed arrival-to-completion second |42.31|50.74|
| Proxy median TTFT ms |501|469|
| Incremental prompt tokens / tok/s |4526 / 586|4605 / 620|
| All evaluated prompt tok/s |677|789|
| Python config / Rust range / JSONL task seconds |36.00 / 27.94 / 27.28|25.11 / 24.45 / 32.16|
| Total Pi seconds excluding server startup |91.21|81.71|
| Peak GPU used / minimum free MiB |10997 / 913|11585 / 325|
| Server peak RSS / swap MiB |12189 / 812|12472 / 0|
| Minimum host available MiB |1539|1856|
| Largest prompt plus output at 32768 allocated |5758|5306|

All three projects passed tests and independent checks in both runs. The original reference summary failed to handle a null failure field and the verifier counted expected exit 2 as an error. Saved projects were rechecked under the corrected verifier. See $L/pi/runs/{reference/cache2048,managed/cache8500}/verification-recheck.json and $L/results. The two runs took different tool paths. The JSONL task slowed down. Swap, sampling and request length confound attribution. Prior 1024 and 2048 results were 47.18/42.65 and 52.86/44.65. This small sample cannot establish a universal p10.

## What changed

A token depends on input/PLE, recurrent or indexed attention, routing, eight gate/up projections, activation, down and weighted reduction per layer, then output logits and sampling. Routing depends on the current hidden state. The previous layout spent 6240 MiB on every expert of 15 layers while 25 contested a cache. Phase changes also disturbed residency after tool calls. The new layout maps the GGUF lazily, keeps 100 calibrated experts per layer permanently on device and pins only the remaining 10140 MiB. Four ten-layer banks each have 306 movable slots at this budget. They survive prefill. The CPU manages frequency-aware eviction and overlaps DMA with hit work. The GPU-only alternative instead reads mapped host memory on its compute stream with FIFO eviction. It cut the decode graph from 142 splits to two versus 82 for managed, yet lost on two archived requests (59.65/59.45 against 61.63/62.61). Fewer splits alone do not maximize throughput.

The native CPU placement of three FWHT operations per attention layer forced 30 small host trips. Device placement uses the same butterfly order. Direct packed history uses existing hot space, physical-cell append, exact selection bitmap and NVFP4 unpack with CUDA graph replay. It is limited to one sequence and up to 32768 cells. Recurrent and attention semantics stay native.

On 4.06 GiB of real expert data, AVX2 reads at 1/2/4/6 threads reached 22.01/22.93/23.27/23.33 GB/s. Across 940 routed layer accesses, one 1.625 MiB expert cost DMA 73.35 us vs GPU pull 77.84 us. Eight reached 23.20 vs 22.89 GB/s. Mixed miss counts reached 23.31 vs 20.41. See $L/component.log and $L/bench. The latter replays recorded routed IDs with simulated miss counts. Extra CPU readers saturate quickly. On two archived requests, small-batch misses fell from 14987 to 7047 including small prefill tails. In the separate historical CPU-share CUPTI sample, 95 forwards included 582.51 ms H2D union, 1260 ms kernel union and 977 ms summed matmul/GEMV. Overlap prevents adding these times. See $L/profile/profile_summary.md. This does not individually classify every kernel as arithmetic or bandwidth limited.

## Correctness

The rebuilt NVFP4 CUDA test passed reference bytes, cell removal and graph replay. With matched unsplit projections, all 3816 tensor observations and prefill plus six decode logit vectors matched. Without callbacks, all 97 full 248320-element logit SHA256s matched native on the 2225-token prefix plus 96 real forced inputs (cmp $L/stock.hash $L/managed.hash). The helper used equal 512-token chunks. A top-k-only observer changes native decode hashes, so never compare across instrumentation modes. QSA state serialization is unavailable. This does not prove bit parity for divergent Pi histories or long contexts.

## Manual capacity only

Long mode uses the archived partial layer 25 profile, 256 ubatch, 1024 expert, 64 hot and 3072 host MiB. At 524288 cells, 10 x 576 bytes per token needs 2880 MiB history, about 55.28 MiB metadata and 137.65 MiB separate pinned staging. Indexer K adds 720 MiB device. Measured short-run RAM headroom cannot certify this. Check headless loaded MemAvailable before lazy history allocation (prefer at least 3.5 GiB), VmSwap and swap traffic. The long-test profile reserves another 256 cells for output. It adds 1.41 MiB raw history. Neither profile was run. Use a fresh server per stage and check answers independently.

```bash
scripts/qwen4/route-pipeline.sh long-test
# In a second terminal in this worktree with real local text and a known question
python3 scripts/qwen4/qualify-populated.py "$CORPUS" --tokens 524288 --question "$QUESTION"
```

Start with 131072 and 262144 before final qualification. The client requires exact independently evaluated prompt counts and rejects truncation. The long launcher only allocates the original 524288 cells.

## Agent handoff

1. Repeat paired Pi runs in reversed order with independent calibration and no swap. Keep the same numerical gates.
2. Profile managed MMVQ, vocabulary projection, recurrent kernels and transfer overlap separately on the two saved paths. Try device frequency-aware eviction with concurrent miss copies before replacing the CPU scheduler.
3. For long history, re-budget the bank against indexer and tile workspaces and measure headless RAM before ingestion. Do not apply the short direct profile at 512K.

Post-qualification follow-up (Pi failure causes, rebuilt-binary parity, qual2 run,
512K memory ledger and the `astra-long` profile) is recorded in
`route-pipeline-qualification.md`.

## Transfer sensitivity

The $L/ceiling helper timed decode through full logits on forced inputs. A diagnostic permutation put the union of the first 32 observed top-k sets in permanent slots. Across that entire window, including setup, stock achieved 42.26, managed 59.58, future-informed managed 60.65 and future-informed GPU pull 63.74 forwards/s. The latter median step was equivalent to 65.69/s. All three variants matched all 97 native logit hashes with callbacks off. The observer affects arithmetic, so this is a favorable-placement experiment without a verified zero-miss count. It is neither an attainable online policy nor a hardware ceiling. Across all 96 steps managed reached 62.03 vs stock 48.29. Further substantial gains need faster execution of the resident work as well. The standalone all-output helper exhausted VRAM at ubatch 2048; the Pi server uses a smaller output reservation.

The total sampled local budget used was 9786 tokens (2032 diagnostic and 7754 live). Forced inputs are archived tokens. No 512K ingestion. The initial server build fetched the existing prebuilt UI asset. The last rebuild after Pi changed logging, memory accounting and a missing-cache guard.
