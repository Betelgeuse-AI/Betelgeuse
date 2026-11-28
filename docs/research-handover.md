# Betelgeuse research handover

This document records work that is deliberately **not** part of v0.8.0. The
release line is frozen at the validated ordinary decode plus CPU routing
oracle implementation. All experimental branches and reports remain in the
repository so work can resume later. No item below is implemented in the
release binaries.

## Branch and report inventory

| Topic | Branch / tip | Report |
| --- | --- | --- |
| CPU routing oracle (included in v0.8.0) | `betelgeuse-v6.1` / `b65771836` | `tools/inkling2/benchmarks/learned-routing-oracle/README.md` |
| Native DSpark drafting | `feat/dspark-native` / `e5e3a3fc6` | `tools/inkling2/benchmarks/dspark-native/REPORT.md` |
| Batched DSpark verification | `feat/dspark-batched-verification` / `9fc546160` | `tools/inkling2/benchmarks/dspark-batched-verification/` |
| Low-bit drafting and compressed DraftKV | `feat/dspark-lowbit` / `5a774bfbd` | `tools/inkling2/benchmarks/dspark-lowbit/REPORT.md` |
| Batched predictive conveyor | `feat/dspark-predictive-conveyor` / `8944c5909` | `tools/inkling2/benchmarks/dspark-predictive-conveyor/REPORT.md` |
| Heterogeneous CPU/GPU expert verification | `feat/dspark-heterogeneous-verification` / `8aa226f46` | `tools/inkling2/benchmarks/dspark-heterogeneous-verification/REPORT.md` |
| Hardware ceiling audit | `feat/dspark-heterogeneous-verification` / `8aa226f46` | `tools/inkling2/benchmarks/hardware-ceiling/AUDIT.md` |
| MLA latent attention | `feat/inkling-latent-attention` / `e4564cc92` | branch commit messages and experimental notes |
| CISA sparse retrieval | stash `wip cisa on feat/inkling-latent-attention` | stash and branch notes |
| Activation / target-weight quantisation probes | `feat/ampere-native-lowbit` / `fe21452bc` | branch commit messages |
| Intel integrated GPU expert execution | `feat/intel-igpu-experts` / `6f2759869` | branch commit messages |

The two commits after `8944c5909` on the heterogeneous branch are reports and
probes only; they add no engine code. The reports record that the proposed
heterogeneous verification did not justify another cache owner, and that the
70 tok/s native target is unproven on this hardware.

## Remaining directions

### Million-token oracle training and distillation

The published predictors use 250,823 training decode tokens from 697 prompts
and a sealed test of 8,176 tokens from 16 prompts. Scaling toward one million
tokens should test whether byte-weighted precision at high recall continues to
improve, and whether teacher distillation from exact routes reduces the need
for hard-negative ranking. Keep the sealed split untouched and report both
Top-8 recall and byte-weighted precision at fixed exposed-PCIe deadlines.
Do not assume offline accuracy gains transfer to decode throughput: the
conveyor is bounded by exposed PCIe and by the lead time of each tap.

### Speculative expert-union oracle

The current oracle predicts expert sets for target rows only. A speculative
union oracle would predict from prefix and draft features including tentative
rows. It must avoid fetching rejected suffixes: predict only from features
available at the decision point, price bytes and deadlines, and verify the
union against exact committed routes. Replay on captured 41-round routes
before any live change. The hardware audit records substantial wasted
predictive traffic even with the current oracle.

### Adaptive speculation

The audit shows width zero is often best: at short width seven,
`rate_limiter` committed 2.05 tokens in 88.21 ms, while width one was much
cheaper. Width selection should estimate cumulative prefix acceptance,
resident assignment mix, context length and target round cost, then compare
expected committed tokens per millisecond against ordinary decode. The
measured high-acceptance `source_review` trajectory is not representative of
every workload. Any adaptive policy needs an exact reject path that restores
causal target work before committing tokens.

### MLA attention acceleration

The latent attention branch reported about 3.06x global KV compression at
128K using a rank-512 FP8 latent representation (1.59 GiB to 0.52 GiB). It is
excluded from v0.8.0 because retrieval quality is unresolved. Resume by
separating compression from retrieval validation, then measure end-to-end
long-context accuracy before claiming a speedup. Preserve the native attention
path as the correctness reference.

### CISA retrieval correctness

Chunk-indexed sparse attention remains experimental. The blocking issue is
retrieval correctness, not throughput. Any future work must define a
reproducible needle/retrieval suite, compare against full attention at the
same positions and KV precision, and document failure modes. Do not merge
partial CISA into the release line.

### Long-context validation

The v0.7.0 and v0.8.0 release figures cover 16K prompts. Historical 32K, 64K,
128K and 262K development runs exist in `docs/OPTIMISATION-MASTER.md` and are not
release measurements. Validation at longer contexts should use coherent
prompts only, measure uncached prefill separately from decode, and track pool
shrink, graph recapture and KV-growth behaviour. The archived synthetic
word-salad prompt is invalid and must not be reused.

### Optional compressed dense execution

The hardware ceiling audit makes a separate compressed ordinary profile the
first engineering candidate, not a default change. It estimates roughly
56 tok/s from measured W8 matrix timings, or 59-63 tok/s with cache and
overhead gains; 70 tok/s needs a combined compressed projection and compact
vocabulary head plus about 2 ms further savings. Build a separately selectable
profile, keep the native reference for accuracy and speed comparisons, and
validate logits, route changes, sampling and quality before calling it
interchangeable. Experimental activation quantisation and target-weight
quantisation from `feat/ampere-native-lowbit` remain out of scope for the
default runtime.

## Policy note

v0.8.0 keeps DSpark, low-bit drafting and the predictive conveyor on their
experimental branches. They are validated there but are not compiled into the
release line. `AGENTS.md` prohibits merging speculative decoding and
unfinished research into the release line; this handover preserves that rule.
The CPU routing oracle is not speculative decoding, is opt-in, and is included
because it does not change model outputs.
