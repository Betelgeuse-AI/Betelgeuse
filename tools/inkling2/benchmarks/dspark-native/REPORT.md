# Phase II.4A native DSpark

The branch starts at `b657718360c936fd99b4c443547dbd123d5286da`. Its
[oracle integration results](../learned-routing-oracle/README.md) record a
50.31 tok/s median on five coherent greedy workloads. The Phase II.4A target
is that native Inkling 2 Mini engine in `bel-server` with the original model
weights and routing, all three recurrent passes, and the CPU AVX-VNNI oracle.
The test machine has an RTX 3060 12 GiB (SM86, 28 SMs), i5-12400, and 16 GiB
single-channel DDR4. The preceding oracle study measured about 23 GB/s host
expert transfers. The validation build used CUDA 13.3.73 and driver 610.43.02.

## Checkpoint and numerical contract

The local sidecar is 635,801,416 bytes with SHA-256
`fe7eefe52aff44f17af89ff9fd995f9e3973d997203a465e9b81d9f185618f6f`.
It contains an 8-byte length field, a 5,664-byte JSON header
(`__metadata__.format = "pt"`), and 635,795,744 bytes of BF16 tensor data.
The official sidecar has SHA-256
`7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`.
The headers match byte for byte. Comparing each payload range finds different
bytes in all 54 tensors. [Official sidecar metadata](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/mtp.safetensors)

The local draft directory contains the sidecar and download bookkeeping.
Its architecture comes from the target's adjacent `config.json` under
`mtp_config`, with the sidecar's tensor names, BF16 shapes, lengths, and
offsets checked before allocating draft weights. An adjacent draft
`config.json` is also checked when supplied. The dimensions are hidden
2,304, SwiGLU intermediate 9,216, 24 query heads, 8 K/V heads, head size 128,
and rank 256. Layers 0 and 2 are local with a 1,024-token context window.
Layer 1 is global. RMS epsilon is `1e-6`, Neox RoPE theta is `1e6`, and
the trained block has eight rows. The config declares 1,048,576 maximum
positions and disables query and attention output biases. The deployed target has 200,058 real
vocabulary rows and 201,024 padded rows in the matrices. The file carries
no confidence tensors, embedding, or vocabulary projection. The full
inventory, including every tensor's byte length and offset, is in
[tensors.tsv](tensors.tsv).

| Operation | Semantics |
| --- | --- |
| Target taps | At each token's position, capture the residual stream entering zero-based visits 5, 23 and 41. These are physical layers 5, 11 on the second core pass, and 17 on the third core pass. Tap 48 is the final attention-residual aggregation with the target output RMSNorm, immediately before the target vocabulary projection. |
| DFlare fusion | Softmax each row of the learned `fuse_weight[4,4]` over taps. Rows 0–2 each form a weighted sum of the four same-position states and apply their own weighted RMSNorm. The fourth row uses the Markov RMSNorm. |
| Context K/V | At target position `j`, project the fused features through the layer's `k_proj_ctx` and `v_proj_ctx`. Apply `k_norm_ctx` and Neox RoPE at `j` to K. V is the direct projection. Cache the BF16 results separately from the target's K/V. |
| Block attention | For an anchor at position `p`, layer 1 sees committed positions `[0,p)`. Layers 0 and 2 see `[max(0,p-1024),p)`. All query rows see all eight block rows `[p,p+8)` bidirectionally. Block Q and K get their separate norms and absolute RoPE. Block K/V uses the draft hidden rows and the layer's block K/V weights. The three layers use pre-attention RMSNorm, attention output projection plus residual, then RMSNorm, SwiGLU and a residual. |
| Anchor and positions | The target has evaluated through position `p-1` and sampled the anchor token at `p`. Draft row 0 uses that token's target embedding and target embedding norm. Rows 1–7 use the same learned mask vector, at absolute positions `p+1` through `p+7`. Proposal `i` is read from draft row `i` to fill `p+i`. The final draft RMSNorm precedes both projections from each output row. Width limits the output head and recurrence while preserving the eight-row attention block. |
| Markov recurrence | DFlare's fourth fuse row uses features of `p-1`. For each block, start state at zero and use the anchor as the first previous token. For row `i`, apply `rnn_proj` plus bias to `[state, W1[previous token], draft output i, fused p-1]`. Split the result into 256-element gate, candidate and output segments. Update `state = sigmoid(gate) * state + (1 - sigmoid(gate)) * tanh(candidate)`. Project `tanh(output)` through `hidden_out` plus bias for the logit correction. The selected proposal conditions the next row. |
| Vocabulary | The target's BF16 unembedding matrix is used directly. Multiply by the normalised draft hidden row for base logits. The folded path adds the Markov correction in vocabulary space and applies the target's `30 * tanh(logits / 30)` soft cap. Mask padded rows, and suppress EOS for requests that ignore EOS. |

The upstream llama.cpp graph and converter give the Inkling-specific layer
taps, window, sharing and fill-in layout. The vLLM implementation gives the
BF16 operation boundaries, cache update, recurrent gating and folded
vocabulary head. Native CUDA uses the existing Bel BF16-weight GEMV
primitives with FP32 accumulation, BF16 rounding at draft boundaries and
on recurrent nonlinearities, and separately projected BF16 K/V. The
target's own activations and decode arithmetic keep their existing precision.
[llama.cpp Inkling DSpark](https://github.com/ggml-org/llama.cpp/pull/32218) ·
[llama.cpp DFlash/DSpark graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/dflash.cpp) ·
[vLLM Inkling integration](https://github.com/vllm-project/vllm/pull/69028) ·
[vLLM Inkling DSpark](https://github.com/vllm-project/vllm/blob/main/vllm/models/inkling2/nvidia/dspark.py) ·
[vLLM BF16 kernels](https://github.com/vllm-project/vllm/blob/main/vllm/models/inkling2/nvidia/ops/dspark.py)

For the Markov comparison, let `U` be the LM head, `h` the draft row,
and `W z + b` the hidden correction. The default factorized path projects
`U(h + W z + b)` using the shared head once per proposal. The folded path
precomputes `U W` and `U b` and computes a parallel `U h` followed by the
small-rank vocabulary-space updates. The formulas agree before rounding.
BF16 rounding and FP32 reduction order can change the proposals. Native
folding accumulates in FP32. vLLM derives the folded weights in FP64.

Sequential verification uses the original target sampler at every position.
A matching proposal continues its chain. A mismatch ends the chain, and the
token selected by the target becomes the next anchor. Cache writes are
therefore committed state only. Proposal block K and V stay in the QKV
workspace. The native route works for greedy and positive-temperature target
requests. Proposals are greedy in both cases, and target sampling uses its
original seed and selection logic.

## Allocation ledger

All numbers below are logical allocation bytes unless marked as sampled or
page rounded. The tensor file inventory lists the storage for each source
tensor. Norms and biases are widened to FP32 on upload. Q/K/V, context K/V
and gate/up weights are stacked without padding. The three column groups of
`rnn_proj.weight` use separate views of the same total number of elements.

| Allocation | Factorized bytes | Folded bytes |
| --- | ---: | ---: |
| Total resident draft weights and constants | 635,859,520 | 737,900,584 |
| Of which Markov token lookup `W1` | 102,924,288 | 102,924,288 |
| Of which split recurrent weights and FP32 recurrent bias | 7,867,392 | 7,867,392 |
| Of which Markov `hidden_out` weight and FP32 bias | 1,188,864 | 0 |
| Of which vocabulary correction matrix and bias | 0 | 103,229,928 |
| Temporary FP32 weights used to build the folded table | 0 | 2,368,512 |
| Target embedding, embedding norm, LM head | 0 incremental | 0 incremental |
| Two BF16 local K/V rings, four planes of 1,024 rows | 8,388,608 | 8,388,608 |
| Two BF16 global VMM ranges | 4,096 per cell | 4,096 per cell |
| Prompt feature capture, phase-mapped | 18,432 per chunk token | 18,432 per chunk token |
| Decode feature capture (one row) | 18,432 | 18,432 |
| Residual, activation, QKV and MLP scratch | 1,269,760 | 1,269,760 |
| Draft logit scratch | 800,232 | 800,232 x (width + 1) |
| Markov scratch | 10,240 + 3,072 x width | 10,240 + 3,072 x width |
| Split attention partials, context limit 16,896 | 6,689,280 | 6,689,280 |
| Argmax scratch and proposal IDs | 1,312 | 1,312 |
| Total draft compute workspace at width 7 | 8,792,328 | 14,393,952 |
| Native draft pinned transfer buffers | 0 | 0 |

The target shares its 926,318,592-byte host BF16 embedding table, 9,216-byte
device embedding norm, and 926,318,592-byte BF16 device LM head. The file
loader uses transient pageable host buffers. The largest weight-stack
construction can momentarily hold two 42,467,328-byte slabs and their
84,934,656-byte concatenation while growing the vector. The sidecar file
mapping is read-only and unpinned.

At 16,896 context, global K/V reserves 71,303,168 bytes of virtual space
and maps 16,777,216 bytes initially. It grows via the same VMM budget as
target K/V but has independent K and V ranges. It maps 67,108,864 bytes at
16,384 populated cells and 71,303,168 bytes at the final page. Local K/V
has a fixed modulo ring. Future INT8 and K8/V4 formats can add independent
K/V row strides and scale planes to the draft cache descriptor, its VMM
plane registration, the K/V read/write kernels and session row registration.
Position and layer ownership stay the same.

A 4,096-token prompt chunk can use up to 75,497,472 bytes of capture scratch.
The prompt VMM releases this scratch with its other workspace before decode.
Context mix/projection scratch aliases draft norm and QKV workspace. The
attention output aliases the subsequent MLP gate/up buffer. Each token's four
features feed context projection before the next prefill chunk or decode
step. The latest 3,072 bytes of projected Markov context follow the session,
with 8,388,608 additional local K/V bytes per full tail snapshot and 4,096
additional global K/V bytes per parked token. Session host buffers use the
existing budget and round to 32 MiB units. Set `--cache-ram N` explicitly to
enable parked session checkpoints for the native path. The live cache also
supports append-only reuse without allocating a parked session.

The existing pinned allocations on the measured route include
8,790,736,896 bytes for the phase-aware outer-expert fetch arena,
134,219,776 bytes for prompt staging and its two pointer tables,
671,744 bytes for the single CPU expert doorbell, 20,744 bytes for mapped
oracle I/O, and 9,228 bytes for target embedding/position/argmax staging.
The server still sets the prefill expert pin budget to 512 MiB. The
native path incurs no legacy batched-verifier host logit buffer. Device
totals sampled with NVML also include allocator page rounding, CUDA runtime
and CUDA graph overhead. An NVFP4 slot is 4,478,976 bytes and an MXFP8 slot
is 8,211,456 bytes.

## Greedy correctness and throughput

For the five short prompts in the harness, the pre-change server ran at
49.41 tok/s median with the CPU oracle enabled. The rebuilt server with
DSpark disabled ran at 49.58 tok/s and reproduced all five token hashes.
The 50.31 tok/s archived oracle median used the workload set in the
baseline integration report. The short sweep below used 512 generated
tokens per prompt and the same oracle settings in both the target-only
and drafting runs. A separate ordinary-decode run with the oracle and
DSpark disabled gave a 44.06 tok/s median over 256 output tokens per prompt.

| Configuration | Median tok/s | Wall ms/draft block | Exact target outputs | Accepted/offered | Peak VRAM MiB | Final short decode slots NV + MX | Displaced MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DSpark disabled | 49.58 | - | target | - | 11,909 | 1866 + 162 | - |
| Factorized 1 | 36.82 | 5.75 | 5/5 | 1912/2555 | 11,909 | 1790 + 118 | 669.2 |
| Factorized 2 | 37.13 | 8.30 | 5/5 | 1822/2962 | 11,909 | 1790 + 118 | 669.2 |
| Factorized 3 | 37.87 | 10.85 | 5/5 | 1753/3553 | 11,909 | 1790 + 118 | 669.2 |
| Factorized 4 | 37.01 | 13.40 | 5/5 | 1704/4200 | 11,909 | 1790 + 118 | 669.2 |
| Factorized 7 | 34.06 | 21.05 | 5/5 | 1667/6559 | 11,909 | 1790 + 118 | 669.2 |
| Folded 7 | 39.44 | 9.46 | 5/5 | 1668/6552 | 11,909 | 1771 + 115 | 773.9 |

Displaced bytes are the final request's slot differences from the
target-only run. Slot counts vary during the phase transitions. All 1,536
core experts fit again during decode. The 4K prompt workspace temporarily
displaces core experts on the 16K prefill, as it does when DSpark is disabled.
The two pools refill at the prefill-to-decode transition. At width 7 the
folded path spends an extra 102.7 MiB on resident weights and logits
scratch and cuts mean wall time per draft block from 21.05 to 9.46 ms for
the short workloads. The sequential verifier still runs one target step
per generated token after the first, so it remains slower than ordinary
decode even with the faster head.

Short workload acceptance by position, pooled over the five prompts.
Each entry is `accepted / offered` percent followed by
`accepted / reached` percent, where a position is reached only after the
preceding positions match.

| Configuration | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Factorized 1 | 74.8/74.8 | - | - | - | - | - | - |
| Factorized 2 | 72.6/72.6 | 50.4/69.6 | - | - | - | - | - |
| Factorized 3 | 68.1/68.1 | 47.6/70.0 | 32.2/67.7 | - | - | - | - |
| Factorized 4 | 68.3/68.3 | 45.0/66.1 | 29.8/66.3 | 18.9/63.3 | - | - | - |
| Factorized 7 | 65.6/65.6 | 42.0/64.2 | 27.4/65.5 | 17.0/61.6 | 11.8/69.6 | 7.9/67.3 | 5.5/68.9 |
| Folded 7 | 65.5/65.5 | 42.0/64.1 | 27.6/65.9 | 17.1/61.8 | 11.9/69.8 | 7.9/66.7 | 5.5/68.9 |

The source review used 16,384 input tokens and 512 generated tokens. Both
width-7 variants returned exactly the target-only output, with SHA-256
`d305131f05e1023617a0291d642fc3bcb683916204e8e9209f65cbaea5977516`
over the JSON token array. Both accepted 465/644 proposals. The accepted
counts by position were 84, 78, 73, 70, 58, 53 and 49 out of 92 offers each.
The per-position reach counts were 92, 84, 78, 73, 70, 58 and 53.

| 16K configuration | Prefill tok/s | Decode tok/s | Wall ms/draft block | Final decode slots NV + MX | Lowest prefill slots NV + MX |
| --- | ---: | ---: | ---: | ---: | ---: |
| DSpark disabled | 1237.37 | 42.82 | - | 1838 + 147 | 1452 + 64 |
| Factorized 7 | 1097.98 | 35.04 | 22.00 | 1753 + 103 | 1269 + 64 |
| Folded 7 | 1060.25 | 37.23 | 10.42 | 1739 + 97 | 1245 + 64 |

Across the 16K runs, peak sampled VRAM was 11,909 MiB. The factorized
and folded modes displaced 707.6 and 814.4 MiB of resident decode experts,
respectively, relative to the target-only run.

The correctness check compares emitted target tokens. External draft-logit
bitwise parity remains unverified. The local implementation uses BF16
boundaries with FP32 accumulation.

A 64-token check at temperature 0.8, seed 42, reproduced the
target-only token hash with the seven-proposal factorized mode.
With `--cache-ram 1024`, a repeated request restored all 28 prompt
tokens from a 128 MiB pinned session checkpoint. The target output hash
and all per-position draft counts matched the first request.

## CUPTI drafting breakdown

On the 16K source-review prompt, a separate 64-output-token trace for
each width-7 variant captured 17 draft blocks. The kernel time per block
excludes host overhead and the sequential target verifier.

| Width 7 at 16K | Draft transformer excluding attention (ms) | Draft KV attention (ms) | Vocabulary projection (ms) | Sequential Markov head and selection (ms) |
| --- | ---: | ---: | ---: | ---: |
| Factorized | 2.942 | 1.049 | 17.716 | 0.151 |
| Folded | 2.958 | 1.061 | 4.137 | 2.154 |

| Width 7 at 16K | Prefill capture (µs/token) | Prefill projection (µs/token) | Decode capture (µs/token) | Decode projection (µs/token) |
| --- | ---: | ---: | ---: | ---: |
| Factorized | 0.167 | 27.280 | 3.802 | 134.090 |
| Folded | 0.167 | 27.203 | 3.568 | 134.139 |

Projection time includes DFlare mixing, context K/V write, and the
Markov context projection. The factorized mode rereads the shared LM
head for every proposal after adding the hidden correction. The folded
mode projects the seven base rows together and spends extra Markov
kernel time on the small-rank vocabulary additions.

The short traces used the 28-token rate-limiter prompt and 64 output
tokens per width. The fixed eight-row backbone costs about 2.95 ms per
block before attention. The factorized head adds about 2.53 ms of
vocabulary projection for each proposal.

| Width | Blocks | Transformer (ms/block) | KV attention (ms/block) | Vocabulary (ms/block) | Markov (ms/block) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 63 | 2.951 | 0.071 | 2.531 | 0.031 |
| 2 | 38 | 2.941 | 0.070 | 5.062 | 0.050 |
| 3 | 32 | 2.945 | 0.070 | 7.593 | 0.069 |
| 4 | 29 | 2.956 | 0.070 | 10.124 | 0.089 |
| 7 | 29 | 2.952 | 0.070 | 17.717 | 0.152 |

| Width | Prefill capture (µs/token) | Prefill projection (µs/token) | Decode capture (µs/token) | Decode projection (µs/token) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.277 | 29.423 | 3.566 | 134.414 |
| 2 | 0.290 | 31.470 | 3.521 | 133.613 |
| 3 | 0.274 | 29.263 | 3.537 | 133.599 |
| 4 | 0.286 | 31.485 | 3.538 | 133.879 |
| 7 | 0.301 | 31.504 | 3.613 | 133.898 |

## Reproduce

Build the existing server target for SM86. Set `MODEL`, `DRAFT` and
`ORACLE_DIR` to the respective local artifacts. This run uses the CPU
oracle models identified by the baseline integration report.

An ordinary server launch with drafting is
`build/bin/bel-server -m "$MODEL" -md "$DRAFT" --spec-type draft-dspark --spec-draft-n-max 7 -c 16896 -t 5`.
`-md` can take either the draft file or its directory. If omitted, the server
uses the target directory's bundled sidecar. Set `INK2_DSPARK_MARKOV=folded`
to use the precomputed correction.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_BUILD_INKLING2_ENGINE=ON
cmake --build build --target llama-server -j 5

export INK2_ORACLE=1 INK2_ORACLE_TAU=0.22
export INK2_ORACLE_CODA="$ORACLE_DIR/best_coda_tap01_i8.bin"
export INK2_ORACLE_PRE="$ORACLE_DIR/best_pre_tap6_i8.bin"
B=tools/inkling2/benchmarks/dspark-native
OUT=/tmp/bel-dspark-results

python3 "$B/bench.py" --model "$MODEL" --out "$OUT/off" --workload all --tokens 512
INK2_ORACLE=0 python3 "$B/bench.py" --model "$MODEL" --out "$OUT/ordinary" --tokens 256
for width in 1 2 3 4 7; do
  python3 "$B/bench.py" --model "$MODEL" --draft "$DRAFT" --width "$width" \
    --out "$OUT/factor-$width" --tokens 512 --workload short
done

python3 "$B/bench.py" --model "$MODEL" --out "$OUT/sampled-off" \
  --workload one --tokens 64 --temperature 0.8
python3 "$B/bench.py" --model "$MODEL" --draft "$DRAFT" --out "$OUT/sampled-draft" \
  --width 7 --workload one --tokens 64 --temperature 0.8
python3 "$B/bench.py" --model "$MODEL" --draft "$DRAFT" --out "$OUT/session" \
  --width 7 --workload one --tokens 64 --cache --cache-ram 1024 --repeat 2
for markov in factorized folded; do
  python3 "$B/bench.py" --model "$MODEL" --draft "$DRAFT" --width 7 --markov "$markov" \
    --out "$OUT/$markov-7" --tokens 512 --workload all
done
```

The harness runs only `bel-server`, submits the five short tasks and a
16,384-token source-review request, and records output token hashes and
timings. The long prompt uses the repository's actual Jinja C++ source and
a focused code review question. GPU samples run every 50 ms. Stderr records
width, device bytes, expert slot counts and per-position
`accepted / checked / offered` counters. Draft width 7 continues to run
seven head steps even when the last remaining reply tokens require fewer
offers.

```sh
CUDA=/opt/cuda
c++ -std=c++17 -O2 -fPIC -shared -I"$CUDA/include" "$B/cupti.cpp" \
  -L"$CUDA/lib64" -Wl,-rpath,"$CUDA/lib64" -lcupti -o "$OUT/libtrace.so"

for markov in factorized folded; do
  profile="$OUT/trace-$markov"
  python3 "$B/bench.py" --model "$MODEL" --draft "$DRAFT" --width 7 --markov "$markov" \
    --out "$profile" --trace "$OUT/libtrace.so" --tokens 64 --workload long
  python3 "$B/profile.py" "$profile/cupti.tsv" "$profile/summary.json"
done

for width in 1 2 3 4 7; do
  profile="$OUT/trace-short-$width"
  python3 "$B/bench.py" --model "$MODEL" --draft "$DRAFT" --width "$width" \
    --out "$profile" --trace "$OUT/libtrace.so" --tokens 64 --workload one
  python3 "$B/profile.py" "$profile/cupti.tsv" "$profile/summary.json"
done
```

CUPTI data reports kernel-active time by stage. Wall-clock generation speed
and GPU memory comparisons use the untraced server runs.
