# Benchmarks

Historical tables retain their original provenance. Current Qwen4 numbers are from
`research/qwen4/q3.21`–`q3.25` on the reference system (RTX 3060 12 GB, i5-12400,
16 GB single-channel DDR4, Linux x86-64 CUDA 13.3 SM86).

## Qwen4-35B-A3B (current)

| Workload | Result | Config |
| --- | ---: | --- |
| Prefill @16K (legacy) | 2325 tok/s | cache 4096 MiB, phase ubatch 4096 |
| Prefill @8K (BasinKV 512K, warm) | 2033 tok/s | `--prefill-min-tokens 4096 --prefill-ubatch 4096` |
| Ordinary decode (GSQ target) | 69.1 tok/s | legacy cache 4096, code prompt 128 tok |
| Batched DFlash2 coding | 195.3 tok/s peak (~190 sustained) | legacy cache 4096 |
| Adaptive DFlash2 prose | 149.1 tok/s peak | legacy cache 4096 |
| BasinKV 512K decode @8K populated | 128.9 tok/s (clean) | cache 2560 MiB, hot 64 MiB |

Historical UD-IQ4_XS peaks for comparison: prefill 2312 tok/s (Q2.2C),
ordinary 63.34 tok/s, adaptive 104.70 tok/s, batched coding 151.48 tok/s.
Configured 512K/1M capacity is an allocation ceiling, not validated populated length;
populated-generation validation extends to 64K (UD) — see `research/qwen4/q3.24`.

## Inkling 2 Mini v0.8.0 (validated release measurements)

Hardware: Linux x86-64, RTX 3060 12 GB, Intel Core i5-12400, 16 GB single-channel DDR4.
Decode greedy and non-speculative. Source:
[validation report](../tools/inkling2/benchmarks/v0.8.0-release-validation/RESULTS.md).

| Workload | Oracle enabled | Oracle disabled |
| --- | ---: | ---: |
| LRU cache with TTL | 48.30 tok/s | 43.35 tok/s |
| Directed cycle detection | 47.82 tok/s | 43.99 tok/s |
| Race-condition reasoning | 49.99 tok/s | 46.25 tok/s |
| Token-bucket rate limiter | 48.42 tok/s | 43.76 tok/s |
| Serializability reasoning | 48.43 tok/s | 44.14 tok/s |
| **Median** | **48.42 tok/s** | 43.99 tok/s |
| Mean | 48.59 tok/s | 44.50 tok/s |
| Peak | **49.99 tok/s** | 46.25 tok/s |
| Coherent 16K source review, 128 generated | 47.05 tok/s | 44.70 tok/s |

| Prompt/startup measurement | Oracle enabled | Oracle disabled |
| --- | ---: | ---: |
| Server ready | 36.4 s | 39.6 s |
| Cold uncached 16K prefill | 949.4 tok/s | 833.6 tok/s |
| Cold first request, including arena setup | 33.2 s | 32.9 s |
| Warm uncached 16K prefill | 1,244.8 tok/s | 1,246.9 tok/s |
| Peak process RSS | 13,086.7 MiB | 13,137.2 MiB |
| Peak GPU memory | 11,832 MiB | 11,832 MiB |

## Inkling 2 Mini v0.9.0 spot check

| Configuration | Generation speed |
| --- | ---: |
| v0.8.0 Oracle | 48.42 tok/s |
| v0.9.0 Oracle | 49.11 tok/s |

Hardware: RTX 3060 12 GB. Build: Release, CUDA 13.3, SM86, FlashAttention, CUDA graphs,
native CPU tuning. One 512-token rate-limiter task; the complete suite and 16K test were
not rerun, so this is not a full regression analysis.
