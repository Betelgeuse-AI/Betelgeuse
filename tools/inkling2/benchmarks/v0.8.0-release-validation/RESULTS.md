# Betelgeuse v0.8.0 fresh release validation

All figures below were measured with the packaged release binaries on the validation
host using real prompts through `bel-server`. No archived prefill or decode figure is
combined with these measurements. `cache_n = 0` in both 16K rows: the warm row is a full
uncached reprocess in the same process, not a KV cache hit.

## Test configuration

- Hardware: RTX 3060 12 GB SM86, i5-12400, 16 GB single-channel DDR4, Linux x86-64
- Server: `-c 16896 -t 5 --cache-type-k q8_0 --cache-type-v q4_0 -fa on --no-webui`
- Decoding: greedy, `temperature=0`, `ignore_eos=true`, `cache_prompt=true`
- Oracle: `INK2_ORACLE=1` with the published I2O2 INT8 pair; control: `INK2_ORACLE=0`
- Prompts: coherent programming/reasoning tasks and the 16,338-token source review prompt

## Decode

| Workload | Oracle enabled | Oracle disabled |
| --- | ---: | ---: |
| LRU cache with TTL | 48.30 tok/s | 43.35 tok/s |
| Directed cycle detection | 47.82 tok/s | 43.99 tok/s |
| Race-condition reasoning | 49.99 tok/s | 46.25 tok/s |
| Token-bucket rate limiter | 48.42 tok/s | 43.76 tok/s |
| Serializability reasoning | 48.43 tok/s | 44.14 tok/s |
| 16K source review (128 generated) | 47.05 tok/s | 44.70 tok/s |

- Oracle enabled short-workload median: **48.42 tok/s**, peak **49.99 tok/s**
- Oracle disabled short-workload median: 43.99 tok/s, peak 46.25 tok/s

## Uncached 16K prefill and startup

| Measurement | Oracle enabled | Oracle disabled |
| --- | ---: | ---: |
| Server ready (process start to healthy) | 36.4 s | 39.6 s |
| Cold uncached 16K prefill | 949.4 tok/s | 833.6 tok/s |
| Cold first-request wall time (includes one-time arena preparation) | 33.2 s | 32.9 s |
| Warm uncached 16K prefill | 1244.8 tok/s | 1246.9 tok/s |
| Warm request wall time | 16.2 s | 16.2 s |
| 16K cache tokens, cold / warm | 0 / 0 | 0 / 0 |

## Memory

| Measurement | Oracle enabled | Oracle disabled |
| --- | ---: | ---: |
| Peak process RSS (MiB) | 13086.7 | 13137.2 |
| Peak process HWM (MiB) | 13122.1 | 13164.4 |
| Peak GPU memory (MiB) | 11832 | 11832 |

## Numerical correctness

Greedy output hashes are compared between oracle enabled and disabled for the same prompts.

| Prompt | Enabled SHA-256 | Disabled SHA-256 | Result |
| --- | --- | --- | --- |
| source review (cold 16K) | `31b841d2f0665b65d30df962e60dba0a1e51736abbad2713a1607511ca2b4a0d` | `31b841d2f0665b65d30df962e60dba0a1e51736abbad2713a1607511ca2b4a0d` | identical |
| LRU cache with TTL | `a7dfb50b2ca3388e6c39c8f39ee4d2dbc80c7b25cda4b8d06cf59facc4158419` | `a7dfb50b2ca3388e6c39c8f39ee4d2dbc80c7b25cda4b8d06cf59facc4158419` | identical |
| Directed cycle detection | `fe9af92fadfe3fb5edcca541d70ac4b9914b405df59335f3f03b777f83cf0d51` | `fe9af92fadfe3fb5edcca541d70ac4b9914b405df59335f3f03b777f83cf0d51` | identical |
| Race-condition reasoning | `0e6e3aea41ade7be2437427caa077dc27ac18856717f68bee6e2c3da9b5c6f26` | `0e6e3aea41ade7be2437427caa077dc27ac18856717f68bee6e2c3da9b5c6f26` | identical |
| Token-bucket rate limiter | `111e76219b8f769f33b9ab45ab30825dfe2e8789fa3dc3bea5bc1dee191b4850` | `111e76219b8f769f33b9ab45ab30825dfe2e8789fa3dc3bea5bc1dee191b4850` | identical |
| Serializability reasoning | `171b602eec4f359825267988120fd933d235bde3f590e6291573f7b3e90e3dfd` | `171b602eec4f359825267988120fd933d235bde3f590e6291573f7b3e90e3dfd` | identical |

The oracle changes only expert residency. Exact logit parity across all 200,058 vocabulary
positions and 27/27 identical greedy completions were also recorded during oracle validation
in `tools/inkling2/benchmarks/learned-routing-oracle/README.md`.

