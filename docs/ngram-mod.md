# ngram-mod speculative decoding

Betelgeuse supports ngram-mod in the native Inkling engine and in the common GGUF inference path.
It uses recent token sequences as draft proposals, then verifies each proposal with the target
model. It adds no draft-model weights and is disabled unless selected at startup.

## Configuration and memory

Select one speculative method with `--spec-type ngram-mod`. Configure it with:

| Argument | Meaning | Common default | Native Inkling limit |
| --- | --- | ---: | ---: |
| `--spec-ngram-mod-n-match N` | Number of prior tokens in a lookup key | 24 | 1 to 256 |
| `--spec-ngram-mod-n-min N` | Minimum draft length to use | 48 | 0 to selected maximum |
| `--spec-ngram-mod-n-max N` | Maximum proposed tokens | 64 | 1 to 7 |

The common GGUF backend has a fixed 4,194,304-entry table of 32-bit token IDs (16 MiB). The native
Inkling backend has the same table size and resets it for each request. This cache uses host memory;
ordinary KV storage and temporary draft/verification buffers remain additional costs.

The native engine internally defaults to lookup 24, minimum 1 and maximum 7. The server maps the
common defaults 24/48/64 to these native block-compatible settings. Specify them explicitly in
commands to avoid relying on that mapping. The common backend accepts n-match 1-1024 and n-min/n-max
0-1024, but useful limits depend on available prompt history and decode settings.

## Commands

Native Inkling server:

```sh
build/bin/bel-server -m /path/to/Inkling-2-Mini -c 16384 -t 5 \
  --host 127.0.0.1 --port 8080 \
  --spec-type ngram-mod \
  --spec-ngram-mod-n-match 24 \
  --spec-ngram-mod-n-min 1 \
  --spec-ngram-mod-n-max 7
```

Native Inkling CLI:

```sh
build/bin/bel-cli -m /path/to/Inkling-2-Mini -c 8192 -t 5 \
  -p "Explain this function and suggest a test." -n 128 \
  --spec-type ngram-mod \
  --spec-ngram-mod-n-match 24 \
  --spec-ngram-mod-n-min 1 \
  --spec-ngram-mod-n-max 7
```

GGUF server:

```sh
build/bin/bel-server -m /path/to/model.gguf -c 8192 \
  --host 127.0.0.1 --port 8080 \
  --spec-type ngram-mod \
  --spec-ngram-mod-n-match 24 \
  --spec-ngram-mod-n-min 48 \
  --spec-ngram-mod-n-max 64
```

GGUF CLI uses the same `--spec-type` and `--spec-ngram-mod-*` options. Windows CUDA release builds
include this common GGUF path. Native Inkling ngram-mod is available only in the Linux native engine
package.

## Compatibility and telemetry

Only one speculative type can be active. Do not combine ngram-mod with DSpark, MTP, DFlash, another
ngram implementation or another speculative method. Native Inkling ngram-mod can run with dense
latent attention; a short 4K dense-MLA correctness check is recorded in the release notes. It is
rejected with sparse CISA. Ngram lookup is independent of the target KV data type and can use
supported quantized KV formats such as the release's Q8 K / Q4 V configuration. No 262K ngram-mod
speed or quality result is published.

The CPU routing Oracle is a separate expert-prefetch feature, not a speculative decoding method.
Although it can be selected independently, a combined Oracle + ngram-mod performance result is not
published.

Repeated code, templates, structured text and conversations that reuse phrases are good candidates
for exact matches. Novel prose may produce few proposals. The cache is a proposal source, not a
quality or speed guarantee.

The telemetry endpoint and dashboard expose draft/accepted counts, acceptance rate, cache bytes and
the active method when the backend reports them. The speculative-versus-ordinary speed comparison
is based on decode-loop probes and excludes request and prefill overhead; it is not an end-to-end
speedup measurement. See [GUI and TUI](gui-tui.md).
