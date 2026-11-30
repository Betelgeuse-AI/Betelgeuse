# Phase II.4E DDR-aware heterogeneous expert verification

Base commit `8944c5909`. Measurements used Inkling-2-Mini on an RTX 3060 12 GiB (SM86, CUDA 13.3) and an Intel i5-12400 with six physical cores, 18 MiB L3 and single-channel DDR4.

Keep the GPU verifier. The CPU prototype reproduced the GPU expert output on both packed formats with GPU SwiGLU, but reserving CPU capacity for the oracle made single-miss CPU placement slower and mixed demand gains inconclusive at width seven. A few smaller visits benefited from using all five expert worker cores when PCIe traffic was light. No CPU outputs entered the server's target computation. No `INK2_VERIFY_HETERO` setting was added.

## Numerical feasibility

The probe uses the production checkpoint reader, the native CPU expert workers, the CUDA decode references (`k_gemv_nvfp4_u2` and `k_gemv_mxfp8_sel`) and the batched verifier kernel. It tests 32 experts from physical layer 0 (NVFP4) and layer 20 (MXFP8), each with a seeded FP32 input vector. It compares individual FP32 bit patterns. The probe runs outside `bel-server` and its results apply to the sampled expert outputs.

| Path | NVFP4 differing outputs / 73,728 | NVFP4 max abs error | MXFP8 differing outputs / 73,728 | MXFP8 max abs error |
| --- | ---: | ---: | ---: | ---: |
| Native CPU FP32 | 67,518 | 1.31e-6 | 67,052 | 9.54e-7 |
| Native CPU INT8 activations | 73,728 | 2.74e-2 | FP32 only | |
| Exact CPU products + CPU libm SwiGLU | 56,255 | 4.77e-7 | 57,546 | 4.77e-7 |
| Exact CPU products + GPU SwiGLU | **0** | **0** | **0** | **0** |
| Batched GPU verifier vs. GPU decode | 0 | 0 | 0 | 0 |

The native FP32 kernels place terms in different lanes and sum in a different order. NVFP4 INT8 additionally quantises the MoE input and the SwiGLU output. The AVX2 prototype keeps the packed weights and FP32 activations. It follows each CUDA lane's dot-product sequence, including the rounded second product followed by a fused first product, and the exact block-scale FMA and XOR shuffle reduction. NVFP4 uses 16 lanes for gate/up, eight for down and applies each expert factor after the lane sum. MXFP8 uses 32 lanes and applies its block exponent during accumulation. The raw gate/up product matched all 73,728 elements per format. CPU libm SwiGLU still changed 16,774 of 36,864 NVFP4 intermediate values and 16,930 of 36,864 MXFP8 intermediate values. The original CUDA SwiGLU matched every intermediate value.

The prototype transfers 31.5 KiB per singleton across four operations. Input (9 KiB) and SwiGLU output (4.5 KiB) go to the host. Gate/up output (9 KiB) and final output (9 KiB) go to the GPU. The probe keeps weights in one packed pinned host arena and uses separate device slots for resident and fetched experts. The server's existing decode arena contained 8,383 MiB of packed outer experts.

## Scheduling and contention

These are medians over 40 measured visits after four warmup visits in the standalone probe. The GPU runs grouped U2 resident work, with eight, 16 and 18 NVFP4 or 22 MXFP8 resident experts for widths 1, 3 and 7, respectively. Resident multiplicity ranges from one to three. The demand bursts contain four, eight and 12 singleton misses, respectively. In the mixed demand schedule one CPU expert replaces exactly one GPU fetch and expert job. The alternating schedule finishes the remaining demand copies before admitting the CPU expert. The table records the wall time until both paths finish. A second pass of the two-worker width-seven NVFP4 demand comparison changed from a 52 us slowdown to a 31 us gain. The single-miss and alternating cases lost in both runs with two workers.

| Format | Width | Expert workers | Resident + 1 GPU miss (us) | Resident + 1 CPU miss (us) | All demand on GPU (us) | One CPU, concurrent (us) | One CPU, alternating (us) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVFP4 | 1 | 5 | 226.7 | 225.4 | 850.8 | 828.0 | 868.3 |
| NVFP4 | 3 | 5 | 291.6 | 250.7 | 1,619.3 | 1,619.5 | 1,647.6 |
| NVFP4 | 7 | 5 | 389.6 | 351.8 | 2,477.6 | 2,454.1 | 2,456.3 |
| MXFP8 | 1 | 5 | 388.9 | 384.0 | 1,465.9 | 1,501.4 | 1,503.9 |
| MXFP8 | 3 | 5 | 461.6 | 388.3 | 3,155.4 | 3,149.9 | 3,159.9 |
| MXFP8 | 7 | 5 | 608.2 | 534.1 | 4,683.2 | 4,704.3 | 4,821.4 |
| NVFP4 | 1 | 2 | 226.5 | 375.8 | 823.6 | 832.5 | 1,023.1 |
| NVFP4 | 3 | 2 | 293.3 | 376.0 | 1,630.5 | 1,653.4 | 1,846.2 |
| NVFP4 | 7 | 2 | 391.1 | 459.6 | 2,517.8 | 2,486.6 | 2,659.9 |
| MXFP8 | 1 | 2 | 384.7 | 711.7 | 1,482.0 | 1,505.0 | 1,855.2 |
| MXFP8 | 3 | 2 | 462.5 | 711.3 | 3,157.1 | 3,153.8 | 3,478.9 |
| MXFP8 | 7 | 2 | 607.7 | 767.8 | 4,699.5 | 4,750.6 | 5,242.2 |

When work was allowed to overlap, the resident GPU completion event was still pending at CPU product entry in 40/40 samples per case. Alternating after the demand copies at width 7 left no resident overlap. Isolated width-seven activation and SwiGLU time was 24-27 us with two workers. It rose to 84-107 us alongside resident work. During concurrent width-seven demand, the host's elapsed time in those transfers and GPU SwiGLU was 353 us for NVFP4 and 2,642 us for MXFP8 with two workers. Those times include CUDA queue waits. The CPU products also slowed from 349 to 523 us (NVFP4) and 676 to 1,029 us (MXFP8).

The independent predictive burst copied four experts using the production predictive kernel. At width 7 with two expert workers, NVFP4 predictive fetch rose from 785 to 973 us with same-window CPU execution, and MXFP8 rose from 1,413 to 1,781 us. Effective throughput fell from 22.8 to 18.4 GB/s for NVFP4 and from 23.2 to 18.4 GB/s for MXFP8. The alternating window restored the fetch duration but increased the time to complete both jobs from 978 to 1,197 us for NVFP4 and from 1,785 to 2,163 us for MXFP8. Avoiding DDR overlap alone leaves the CPU work exposed. The maintained benchmark covers the CPU singleton both with and without that scheduling restriction.

### Worker coordination and eligibility

The five-worker expert probe reserves physical core 0 for the caller and uses the five worker cores. The two-worker probe pins expert work to the last two physical cores, leaving three worker cores available for the AVX-VNNI oracle. The probe measures that expert budget in isolation. The production oracle's coordinator and synchronous helpers already occupy the five worker cores during a request. Starting two full worker pools would oversubscribe the host. A shared pool would have to give pending predictor sequences priority at expert row-tile boundaries. Making a predictor wait for an entire expert can add several hundred microseconds before plan evaluation or PCIe transfer starts. Deferring experts until the predictor queue and fetch stream reach a safe window also loses overlap, as in the alternating results.

In a placement check, exact routes and current residency come first. Recurrent-core experts and resident outer experts stay on the GPU. Reused missing weights go through grouped execution so their fetch serves multiple assignments. A missing singleton is only a candidate if the existing pinned arena has its packed parts, expert workers are free, and the measured completion estimate with CPU work beats the GPU completion estimate. That estimate must include both SwiGLU dependencies, competing fetches and the next oracle deadline, as well as GPU residency lost by omitting a demand fill. The existing active-slot and predictive-generation protection remains in the GPU planner. An optimistic 31 us saving at every one of the 12 outer visits would save 0.37 ms from a roughly 112 ms verification round. The measured gains did not justify another cache owner or activation handoff in the target runtime.

## Server results

All end-to-end results use `bel-server` with the same automatic VRAM budget, reserve 0 MiB, one slot, context capacity 16,896, five engine threads and i8r target KV. The conveyor used the original oracle weight files, the folded Markov head, W4A8 draft weights, INT4 DraftKV and host BF16 W1. Short results are medians over 11 prompts with 128 generated tokens each, and long results use exactly 16,384 prompt tokens and 256 generated tokens per request. The conveyor consumes part of the fixed budget for the draft and verifier. At the `source_review` prefill-to-decode transition the measured pools were 1,841 NVFP4 + 153 MXFP8 experts for ordinary decode and 1,788 + 126 for the conveyor.

| Workload | Ordinary + oracle (tok/s) | GPU conveyor (tok/s) | Width | Conveyor committed tokens per round |
| --- | ---: | ---: | ---: | ---: |
| 11 short prompts | 47.48 | 48.23 | 1 | 1.67 |
| 11 short prompts | 47.48 | 44.31 | 3 | 2.24 |
| `source_review` | 40.87 | 49.60 | 7 | 6.22 |
| `doc_synthesis` | 43.05 | 37.30 | 7 | 4.13 |
| `code_audit` | 44.89 | 44.39 | 7 | 4.72 |

All three 16K requests reproduced their Phase II.4D token hashes. The archived `doc_synthesis` input uses the optimization ledger and Betelgeuse notes from `5a774bfbd` and was measured in separate processes.

The 49.60 tok/s `source_review` result is for GPU-only verification. It had 41 rounds instead of 48 in the archived 46.94 tok/s run, with matching output token hashes. This changes the work per emitted token and cannot be credited to CPU experts. The CPU comparison stops at expert and schedule diagnostics, so there are no `bel-server` throughput rows for CPU singleton execution or DDR-aware CPU placement.

The table below uses demand fetch counts from `INK2_VERIFY_VISITS` and multiplicity from `INK2_VERIFY_EXPERTS`. A missing expert is counted once per visit and verification round. An assignment is one token's use of that expert. The logs give total singleton counts for resident and missing experts combined, so the table bounds missing singletons. For a visit with `F` distinct misses, `U` distinct routed experts, `S` singleton experts and `A` missing assignments, the lower bound is `max(0, F - (U - S), 2*F - A)` and the upper bound is `min(F, S)`.

| Workload | Missing NVFP4 experts / assignments | Missing MXFP8 experts / assignments | Missing singleton bound, NVFP4 / MXFP8 | Oracle misses coda / issued | Oracle misses prelude / issued |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short w1, 841 rounds | 18,369 / 19,298 | 3,984 / 4,222 | 17,440-18,369 / 3,746-3,984 | 5 / 841 | 37 / 830 |
| Short w3, 626 rounds | 31,392 / 36,955 | 5,206 / 5,873 | 25,829-31,392 / 4,539-5,206 | 1 / 626 | 12 / 615 |
| `source_review` w7, 41 rounds | 5,670 / 7,910 | 2,117 / 2,909 | 3,430-5,647 / 1,325-2,117 | 2 / 41 | 10 / 40 |
| `doc_synthesis` w7, 62 rounds | 8,264 / 11,539 | 2,083 / 2,771 | 4,989-8,233 / 1,395-2,083 | 0 / 62 | 3 / 61 |
| `code_audit` w7, 54 rounds | 5,889 / 7,654 | 1,885 / 2,432 | 4,124-5,889 / 1,338-1,885 | 1 / 54 | 6 / 53 |

Zero CPU experts were used in these requests. The recurrent core had zero misses in the verifier visits. The profiled `source_review` run used 1,787 NVFP4 + 125 MXFP8 slots and produced 6.22 committed tokens per round. In 29 sampled CUDA rounds the compute union was 86.14 ms/round, the fetch kernels took 70.84 ms/round in total, and 25.29 ms/round of fetch was exposed. The profiled run recorded zero misses over 41 coda and 40 prelude deadlines. On the same `source_review` prompt, a GPU-only run with three oracle workers reached 52.28 tok/s with 6.22 committed tokens per round. It missed 0/41 coda and 3/40 prelude deadlines. This checks the smaller oracle budget with idle expert cores. The five-worker GPU-only runs ranged from 0 to 2 coda misses and 0 to 10 prelude misses, so the results do not establish a throughput gain from reducing oracle workers. Ordinary decode logged 95/1,397 coda and 1,282/1,397 prelude misses across the short requests. It issues deadlines per token, while the conveyor issues them per round.

## Correctness

The ordinary and GPU-conveyor token hashes matched for all 11 short prompts at both widths and for all three 16K prompts. In the verifier audit, the GPU batch matched sequential target logits bit-for-bit and matched expert routes across all 48 visits. The audit suppresses speculative prelude prediction during the reference checks.

| Audit | Target logit rows | Rows with bit mismatches | Route differences | Prefixes checked | Rewind failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| `rate_limiter` w1 | 116 | 0 | 0 | 1 | 0 |
| `rate_limiter` w3 | 180 | 0 | 0 | 3 | 0 |
| `source_review` w7 | 328 | 0 | 0 | 7 | 0 |
| `doc_synthesis` w7 | 493 | 0 | 0 | 7 | 0 |
| `code_audit` w7 | 423 | 0 | 0 | 7 | 0 |

In the cached continuation check, the width-three verifier held 128 MiB of pinned session state. Both ordinary and speculative requests reused 123 cached prefix tokens and evaluated the same 13 new prompt tokens. The next 96 generated tokens had identical hashes.

## Reproduction

Set `MODEL` to the native checkpoint directory and `ORACLE_DIR` to the Phase II.4D oracle files. Run from the repository root. Build and run the CPU/GPU diagnostic while no other process is using the GPU. It uses the i5-12400's Linux CPU numbering (first SMT thread of each core at 0, 2, 4, 6, 8 and 10).

```sh
cmake --build build --target bel-server -j 4
B=tools/inkling2/benchmarks/dspark-heterogeneous-verification
OUT=build/dspark-ii4e
CUDA=/opt/cuda
mkdir -p "$OUT"
"$CUDA/bin/nvcc" -O3 -std=c++20 -arch=sm_86 --default-stream=per-thread \
  -Xcompiler=-mavx2,-mfma,-mf16c "$B/probe.cu" \
  build/tools/inkling2/libink2-engine.a -lcublas -o "$OUT/probe"
for workers in 5 2; do
  "$OUT/probe" "$MODEL/model-00001-of-00001.safetensors" "$workers"
done
```

Use the Phase II.4D driver for server measurements. `doc_synthesis` reads repository sources when building its input, so preserve their revision for paired measurements. The trace and the correctness checks are separate runs from the throughput comparison.

```sh
PROMPTS="$OUT/fixed-source"
mkdir -p "$PROMPTS"
git archive 8944c5909 -- common/jinja docs/betelgeuse.md \
  tools/inkling2/benchmarks/dspark-{native,lowbit,batched-verification,predictive-conveyor} \
  tools/inkling2/ink2_oracle.{hpp,cpp} tools/inkling2/ink2_{draft_lowbit,session}.cuh \
  | tar -x -C "$PROMPTS"
git show 5a774bfbd:OPTIMISATION-MASTER.md >"$PROMPTS/OPTIMISATION-MASTER.md"
E="$PROMPTS/tools/inkling2/benchmarks/dspark-predictive-conveyor/eval.py"
N="$PROMPTS/tools/inkling2/benchmarks/dspark-native/bench.py"
export INK2_DSPARK_VERIFY=batched INK2_DRAFT_DTYPE=w4a8 INK2_DRAFT_KV=int4
export INK2_DRAFT_W1=host_bf16 INK2_DSPARK_MARKOV=folded
export INK2_ORACLE=1 INK2_ORACLE_MODE=both
export INK2_ORACLE_CODA="$ORACLE_DIR/best_coda_tap01_i8.bin"
export INK2_ORACLE_PRE="$ORACLE_DIR/best_pre_tap6emb_i8.bin"

run() {
  name=$1
  shift
  python3 "$E" --model "$MODEL" --draft "$MODEL/mtp.safetensors" --out "$OUT/$name" "$@"
}

for width in 0 1 3; do
  run "short-w$width" --width "$width" --workload all_short --tokens 128
done
for width in 0 7; do
  run "long-w$width" --width "$width" --workload long3 --tokens 256
done

git show 5a774bfbd:docs/betelgeuse.md >"$PROMPTS/docs/betelgeuse.md"
for width in 0 7; do
  run "archived-doc-w$width" --width "$width" --workload long_doc --tokens 256
done
run audit-archived-doc --width 7 --workload long_doc --tokens 256 --check-exact-audit
git show 8944c5909:docs/betelgeuse.md >"$PROMPTS/docs/betelgeuse.md"

c++ -std=c++17 -O2 -fPIC -shared -I"$CUDA/include" \
  tools/inkling2/benchmarks/dspark-native/cupti.cpp \
  -L"$CUDA/lib64" -Wl,-rpath,"$CUDA/lib64" -lcupti -o "$OUT/libtrace.so"
run source-traced --width 7 --workload long --tokens 256 --trace "$OUT/libtrace.so"
INK2_ORACLE_THREADS=3 run source-three-oracle-workers --width 7 --workload long --tokens 256

for width in 1 3; do
  run "audit-short-w$width" --width "$width" --workload one --tokens 96 --check-exact-audit
done
run audit-long --width 7 --workload long3 --tokens 256 --check-exact-audit

for width in 0 3; do
  python3 "$N" --model "$MODEL" --draft "$MODEL/mtp.safetensors" \
    --markov folded --width "$width" --workload one --tokens 96 --cache \
    --follow-up --repeat 2 --cache-ram 1024 --out "$OUT/session-w$width"
done
```
