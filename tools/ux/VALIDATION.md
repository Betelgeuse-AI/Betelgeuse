# Betelgeuse installer and CLI validation

All checks were run locally with the release binaries before publication. Test artefacts live under
`build-v0.8.0/ux-validation/` and are not part of the release archive.

## Automated tests

```sh
python3 -m unittest discover -s tools/ux/tests -v
```

Three tests pass:

- resume: a partially downloaded `.part` file is completed over HTTP Range and the final file
  matches its SHA-256;
- config: a 12 GB GPU with 6 physical cores selects a 16,896-token context and five threads, a
  24 GB GPU selects 65,536 tokens, and an 8 GB RAM machine falls back to 8,192 tokens;
- command mapping: `betelgeuse run` passes `-m`, `-c`, `-t`, `-fa on`, `-ctk q8_0`, `-ctv q4_0`,
  prompt and `-st` arguments to `bel-cli` and sets `INK2_ORACLE=0` with `--no-oracle`.

## Clean-directory installer

A fake release archive was served from localhost and installed with:

```sh
XDG_DATA_HOME=<tmp>/home/.local/share XDG_BIN_HOME=<tmp>/home/.local/bin \
BETELGEUSE_ARCHIVE_URL=http://127.0.0.1:18099/betelgeuse-v0.8.0-linux-x86_64-sm86.tar.gz \
BETELGEUSE_CHECKSUM_URL=http://127.0.0.1:18099/betelgeuse-v0.8.0-linux-x86_64-sm86.tar.gz.sha256 \
sh scripts/install.sh --prebuilt
```

The installer detected Linux x86-64, an RTX 3060 at SM 8.6, driver 610.43.02, 12,288 MiB VRAM,
15 GiB RAM and AVX2, downloaded the archive, verified `SHA256SUMS`, installed into a versioned user
directory without root, and created `~/.local/bin/betelgeuse`. `betelgeuse doctor` in that directory
reported `Result: ready` with the existing checkpoint passed via `--path`.

## Missing oracle and insufficient memory

With an empty oracle directory, `betelgeuse list` reported `routing oracle not ready` and `doctor`
reported `oracle: oracle files not installed; using ordinary native decode`. With the verified pair
copied into the XDG data home, `betelgeuse serve` reported `Oracle: enabled (I2O2 INT8 pair
verified)`. The context-selection unit test covers the low-RAM fallback.

## Launcher mapping

`betelgeuse serve inkling-2-mini --port 18101 --context 4096 --threads 3` was run against a stub
`bel-server` that answers `/health`. The CLI printed model, context, threads, oracle status, Web UI
and OpenAI API URLs, detected readiness, and stopped the process on Ctrl-C. A health probe returned
HTTP 200 while it ran.

## Generation profile

A single `betelgeuse run inkling-2-mini --one-shot --max-tokens 512` run with the verified oracle and
the race-condition prompt reported **48.1 tok/s**, consistent with the approximately 50 tok/s
release profile. This is a CLI smoke measurement, not a replacement for the matched `bel-server`
benchmark in `tools/inkling2/benchmarks/v0.8.0-release-validation/RESULTS.md`.
