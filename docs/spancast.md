# SpanCast research probe (SM86)

[Haoyang Su and Weiran Huang, Native Draft Architectures for Speculative Decoding in the Coding Era](https://arxiv.org/abs/2612.05048), 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This is an independent implementation of their algorithm with a bounded prefix, local scheduling and a different target verifier. The article licence does not license third-party code or weights. Neither the [inference repository at 84366c7](https://github.com/Hoyant-Su/Spancast/tree/84366c70db9dd08a7c6af09653a95df76e4e7226) nor the [model card and files at 594b238](https://huggingface.co/Hoyant-Su/Spancast/tree/594b2384062d3b47302e898e43d94a70e529abb6) supplied a separate licence in the inspected trees. No upstream implementation, model or tokenizer is bundled. Check permissions before using or redistributing those artifacts.

The probe targets that revision's `model.safetensors` (394344032 bytes, 98,581,980 F32 parameters, 176 tensors) and `drafter_tokenizer.json` (32,768 byte BPE entries). Do not use `step_72000.pt`, DFlash2 weights, arbitrary target IDs or a target embedding table. The learned prefix encoder consumes text, not target hidden states. Zero-shot compatibility therefore requires a byte bridge, not matching target layers. Token boundaries and trained acceptance on this particular quant are unverified.

The [standalone CUDA program](../scripts/nemochonk/n48/spancast.cu) uses six 768-wide prefix blocks, 96 and 64 groups of 32, cross-group coupling, a state bridge, phase-shifted null-key attention, a tied output embedding plus copy pointer and two alternating decoder cells. Four parallel mask waves are followed by causal path calibration and two levels of masked suffix completion. Scratch is capped at 128 MiB in addition to 376 MiB of parameters, CUDA/cuBLAS and the target. The last 256 draft tokens are recomputed, not an unbounded KV cache. No draft quantisation or MTP. The runtime copies draft distributions to the CPU for branch selection; this is not a production latency path.

`auto` prices potential prefixes against recent target routes, residency, predicted incremental storage/copy/displacement, acceptance, measured draft and verification time and device-wide read pressure. It prefers shared expert sets among similar choices and cools down on a negative estimate. Predictions do not feed target routing. The verifier visits a tree lazily: verify one path with shared mixed-IQ projections, sample only target logits, roll back uncommitted rows, and retain matching sibling suffixes. This is **not** a single CUDA pass over all siblings. `diagnostic` forces a path when the cost model declines; `ordinary` disables proposals. The target-only sampler is greedy at zero, otherwise categorical at the requested temperature with seed 42. No draft-probability rejection ratio across incompatible tokenizers.

## Commands (Fish)

First use [the N48 build and functions](guides/nemochonk.md#n48-sm86-execution-fish). Stop the server. Set `SC` to an authorized local snapshot and use a short, non-sensitive text file. The probe prints token IDs. Keep output private.

```fish
set SC $HOME/Models/Spancast
n48scope ccache nvcc -std=c++17 -arch=sm_86 -O3 -Isrc -Iinclude -Iggml/include -Ivendor scripts/nemochonk/n48/spancast.cu \
    -L$B/bin -Xlinker -rpath -Xlinker $B/bin -lllama -lggml -lggml-base -lggml-cpu -lcublas -o $B/bin/spancast-probe
set probe $B/bin/spancast-probe $SC/model.safetensors $SC/drafter_tokenizer.json
printf 'def subtract(x, y): return x - y\n' | n48gpu $probe
for mode in ordinary diagnostic auto
    printf 'def add(x, y): return x + y\n' | n48gpu env $nano $wide BEL_NEMO_ROUTE_HISTORY=1 BEL_NEMO_VICTIM_MIB=6144 $probe $Q $mode 24 0
end
```

The target probe uses 8192 MiB GPU expert storage, one slot and at most 4096 positions. Its outputs validate neither training quality nor commercial permissions. The pretrained transfer was incomplete. Only a deterministic full-shape random fixture, the actual byte tokenizer and the actual local target were exercised; see [N48](../research/nemochonk/N48.md). Do not enable this by default.

For an execution regression without trained weights, use the exact header (first 16112 bytes of the authorized file, or the full file), tokenizer and target. This Python test needs NumPy; the C++ program does not. It acquires both locks itself. It creates synthetic tensors in a temporary directory and compares ordinary, forced and adaptive continuations at two temperatures.

```fish
n48scope python3 scripts/nemochonk/n48/check_spancast.py --binary $B/bin/spancast-probe --header $SC/model.safetensors --tokenizer $SC/drafter_tokenizer.json --target $Q
```
