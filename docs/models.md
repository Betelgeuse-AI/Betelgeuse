# Supported models

Betelgeuse is model-agnostic at the CLI (`betelgeuse run|serve <alias|path|hf-repository>`)
but validated end-to-end only for the three model families below. Other GGUF models load
through the standard llama.cpp path without Betelgeuse acceleration guarantees.

## NemoChonk Nano 95B-A7B

<img src="https://cdn-avatars.huggingface.co/v1/production/uploads/634c17653d11eaedd88b314d/9OgyfKstSZtbmsmuG8MbU.png" width="48" alt="NemoChonk">

`nemochonk` selects the local 28.14 GB RCO IQ2_XXS GGUF in `~/Models`. Use `betelgeuse launch` option 6 or `betelgeuse run nemochonk --nemo-profile short`. The separate MXFP4 GGUF uses `native`. Official GSQ equivalence is unverified. [Linux setup, local GGUF, SSD profiles and measurements](guides/nemochonk.md).

## Muse-Glimmer-1.5-30B (GGUF, FQ4_G256 / MT12)

| Artifact | Source | Size | Status |
| --- | --- | --- | --- |
| Target (`FQ4-G256`, bit-exact INT4) | [Betelgeuse-AI/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF](https://huggingface.co/Betelgeuse-AI/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF) | 14.38 GB (13.39 GiB) | Validated (Linux CUDA SM86) |
| DFlash-2 `mix` draft (recommended agentic) | `drafts/Muse-Glimmer-DFlash-mix.gguf` | 1.11 GB | Validated (`agent` / `da2`) |
| DFlash-2 `32223` draft (edge Q3_K) | `drafts/Muse-Glimmer-DFlash-32223.gguf` | 1.19 GB | Validated (`agent`) |
| DFlash-2 `43224` draft (short / 1M) | `drafts/Muse-Glimmer-DFlash-43224.gguf` | 1.34 GB | Validated (`da2` 4K..1,056,768) |
| SoloSpec F16 adapter (fallback) | `drafts/Muse-Glimmer-SoloSpec-F16.gguf` | 235 MB | Validated (`solo`) |

All upstream inputs are Apache-2.0 (`meta-models/Muse-Glimmer-1.5-30B-INT4`,
`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`, and
`oneiron-dev/Muse-Glimmer-1.5-30B-SoloSpec-GGUF`). The FQ4-G256 target preserves the exact
original packed INT4 codes, FP16 scales, and FP16 fractional offsets with no target requantization.

Recommended daily agentic launch (`agent` + `mix`, 256K capacity):

```sh
bel-server -m ~/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf \
  -c 262144 --parallel 1 --host 127.0.0.1 --port 18080 -a Muse-Glimmer-1.5-30B --temp 0 \
  --glimmer-mode agent --glimmer-draft ~/Models/drafts/Muse-Glimmer-DFlash-mix.gguf
```

Disable reasoning completely (prefills `to=user<|message|>` when no tools are active, and bans
`to=self` via grammar when tools are active): add `--reasoning off` to `bel-server` / `bel-cli`, or
send `"reasoning_effort": "none"` per request. See [the Glimmer server guide](glimmer-server.md)
for hardware requirements, Pi setup, benchmark methodology, and limitations.

## Qwen4-35B-A3B (GGUF)

| Variant | Source | Size | Status |
| --- | --- | --- | --- |
| UD-IQ4_XS (recommended) | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-IQ4_XS/`) | 20.5 GB + 11.5 GB shards | Validated (legacy + BasinKV) |
| GSQ-RCO IQ3_XXS | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 15.5 GB shard 1 (+ shard 2) | Runs; shard 2 (PLE table) pending upstream — UD PLE shard is used locally, see limitations |
| Sagittarius-A draft (DFlash2, MXFP4) | [Betelgeuse-AI/sagittarius-a](https://huggingface.co/Betelgeuse-AI/sagittarius-a) | 212 MB | Validated draft for the above targets |

Validated hardware: RTX 3060 12 GiB, i5-12400, 16 GB single-channel DDR4.
Validated configurations:

- Legacy (fastest short-context): `-c 4096`, expert cache 4096 MiB, phase ubatch 4096.
  Prefill 2325 tok/s @16K; ordinary decode 69.1 tok/s; batched DFlash2 coding 195.3 tok/s peak.
- BasinKV 512K capacity: `-c 524288`, `-ctk nvfp4 -ctv nvfp4`, `--kv-host-mib 3072`,
  `--kv-hot-mib 64`, expert cache 2560 MiB. Prefill 2033 tok/s @8K populated (warm, phase ubatch 4096);
  decode 128.9 tok/s clean run @8K. See [betelgeuse-512k.md](betelgeuse-512k.md) for the full launch.
- GPU-resident Q4_0 KV at 512K/1M does **not** fit a 12 GiB card with these weights (measured OOM);
  use host-backed BasinKV at 256K and above.

Known limitation: GSQ-RCO target generation degenerates above 32K populated tokens on the
BasinKV LONG path (legacy path and UD target are coherent at the same sizes). Under investigation;
do not rely on GSQ LONG generation until fixed. Speculative decoding is not claimed bitwise-identical
to ordinary greedy in batched-verifier mode.

```sh
betelgeuse pull qwen4-35b-a3b        # UD-IQ4_XS + Sagittarius-A draft
betelgeuse run qwen4-35b-a3b
betelgeuse serve qwen4-35b-a3b
betelgeuse -dev -m <model.gguf> ...  # raw bel-server passthrough
```

### UD-IQ3_S daily profile (Q12, Linux RTX 3060 12 GiB)

This is a single-user host-backed profile. The server detects the IQ3_S Qwen4 split and sibling Engram. It selects NVFP4 history, a Q4_0 pooled index, 25 host expert layers and complete streaming. The new placement defaults require explicit `--kv-placement host`; existing manual expert overrides and other models retain their paths. Use a current SM86 build, not an older release. Run from the repository root, with an idle GPU and the benchmark lock directories already created.

```fish
set -l dir "$HOME/Models/UD-IQ3_S"
systemd-run --user --scope -p MemoryMax=14G -p MemorySwapMax=0 \
    flock -n "$HOME/bench/n41-gpu.lock" flock -n /tmp/betelgeuse-gpu.lock \
    build-nemo/bin/bel-server \
    -m "$dir/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf" \
    -c 524288 --kv-placement host \
    --mmproj "$dir/mmproj-F16.gguf" --mmproj-on-demand \
    --host 127.0.0.1 --port 8080
```

512K is capacity, not a qualified 512K session. The populated test reached 256K; retrieval failed starting at 64K. Keep critical work within the tested 32K retrieval range. No 1M recommendation. Remove both projector options for text-only use. `--prefill-min-tokens 1024` and `--prefill-ubatch 4096` are the profile defaults. `--kv-host-mib`, `--kv-hot-mib`, `--moe-cache-mib` remain explicit budget controls. No SSD expert pager.

Use Pi's OpenAI completions provider with base URL `http://127.0.0.1:8080/v1` and the ID returned by `/v1/models`. Send the same unmodified history with `cache_prompt: true`. Chat accepts `stream: true` and `chat_template_kwargs: {"enable_thinking":true}` or `false`. For text-only slot 0, POST `{"id_slot":0,"name":"pi-session","save_experts":false}` to `/continuum/save`, then POST `{"id_slot":0,"name":"pi-session"}` to `/continuum/restore` before resending the history after restart. These operations are explicit. Treat persisted tokens as private. Image embeddings are cached in process, not serialized. Do not use forced direct-to-host migration or batched verification for correctness-sensitive work.

Ordinary generation won the exact comparison. For an optional exact greedy draft test, append `--spec-type draft-dflash2 -md "$dir/Qwen4-35B-A3B-DFlash2-MXFP4.gguf" -ngld 99 --spec-verify sequential --spec-draft-n-ubatch 64 --spec-draft-n-min 1 --spec-draft-n-max 7 --spec-draft-adaptive`. Set `speculative.n_max` to 0 on a request to bypass drafting. Sequential non-greedy requests use ordinary sampling. See [Q12 measurements](../research/qwen4/Q12.md).

## Inkling 2 Mini (native safetensors)

| Component | Source |
| --- | --- |
| Target checkpoint | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0) |
| Routing oracle | [Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle) |
| MLA latent projection | [Betelgeuse-AI/Inkling-2-Mini-MLA](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-MLA) |
| Low-bit DSpark drafter | [Betelgeuse-AI/Inkling-2-Mini-DSpark](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-DSpark) |

Native execution (`bel-inkling2` / `bel-cli` safetensors path) on Linux x86-64 CUDA SM86.
Release-validated context: 16896 (see [benchmarks](benchmarks.md)); MLA/CISA 262K profile is
experimental. `betelgeuse pull inkling-2-mini` fetches the target plus oracle/MLA/DSpark
sidecars (skippable with `--no-oracle`/`--no-latent`/`--no-dspark`). These sidecars are
Inkling-specific and are never downloaded for Qwen4 or generic GGUF models.

```sh
betelgeuse pull inkling-2-mini
betelgeuse run inkling-2-mini
betelgeuse serve inkling-2-mini
```

## Generic GGUF and Hugging Face repositories

```sh
betelgeuse run <local-model.gguf>
betelgeuse serve <org/hf-repository>   # downloads GGUF files first (skips mmproj)
betelgeuse run <org/hf-repository>
```

Standard llama.cpp GGUF loading applies; Betelgeuse acceleration features (BasinKV, DFlash2
drafts, phase-aware prefill) activate only where the architecture and options match.
Unsupported models fail at load with the underlying engine's error.
