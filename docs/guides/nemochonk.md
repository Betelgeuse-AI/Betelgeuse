# NemoChonk Nano 95B-A7B on SM86

The reference edition is `NemoChonk-Nano-95B-A7B.gguf` (MXFP4 routed experts, BF16 trunk). The performance target is the [ISTA-DASLab GSQ-RCO IQ2_XXS allocation](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/e91443894077fb5c48c426c242fe05e277bf9137/tensor-allocation). The locally encoded edition is **RCO-IQ2_XXS-local**, not the authors' GSQ checkpoint. This is a text-only procedure. Obtain the native checkpoint separately under the applicable Mistral license. Do not package weights or calibration data with the binaries.

## v0.10.2 Linux quick start

Use Linux x86-64 with an SM86 GPU, NVIDIA driver 580+, local NVMe and Python 3.10+ for the optional launcher. The reference system has an RTX 3060 12 GB, i5-12400 and 16 GB single-channel DDR4. This version has no Windows or macOS package. Check the [release page](https://github.com/Betelgeuse-AI/Betelgeuse/releases) for publication before installing. Older packages lack the new flags. Once published, download `install.sh` from v0.10.2 and run `sh install.sh --version 0.10.2`. Add `$HOME/.local/opt/betelgeuse/bin` to PATH. No weights are included.

**Choose the right file.** [Official IQ2_XXS repository and download](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/main): follow the model card and download all required GGUF parts. Official GSQ-RCO execution is not certified here. Do not rename that file as the local reproduction. For the measured 28.14 GB model, follow the allocation download and calibration procedure below with your licensed native GGUF. The local SHA-256 is `b336b0b4dec969e1bcb53b7b3891fe3ce6c04d2b5093ef03f67e0a591a2f9136`. Matching tensor formats do not establish numerical equivalence.

Put `NemoChonk-Nano-95B-A7B-RCO-IQ2_XXS-local.gguf` in `~/Models` for the `nemochonk` alias. `betelgeuse models` lists it; choose 6 in `betelgeuse launch` for chat or API. Other local filenames can be passed instead of the alias with `--nemo-profile auto`. Run only one command at a time:

```sh
betelgeuse run nemochonk --nemo-profile short
betelgeuse serve nemochonk --nemo-profile long --context 16384 --port 8080
bel-server -m ~/Models/NemoChonk-Nano-95B-A7B-RCO-IQ2_XXS-local.gguf -c 131072 --nemo-profile auto --host 127.0.0.1 --port 8080
bel-server -m ~/Models/NemoChonk-Nano-95B-A7B.gguf -c 4096 --nemo-profile native --port 8080
```

The third command passed a startup and short API test, **not** a 128K fill. The native MXFP4 command is a reference smoke test, not the 55 tok/s configuration. No launch script, draft weights or environment flags are needed. Tests ran in an exclusive 14 GiB, zero-swap systemd scope. The CLI does not impose a system-wide memory or GPU lock. Keep the service local.

| Profile | Default behavior |
|---|---|
| `auto` | Read local GGUF metadata. Use RAM through 8192 positions, SSD above. Mixed prompts use 128 rows, 64 beyond 32K. |
| `short` | Mixed weights, RAM, 4096 positions by default, at most 8192. Use 16 rows to favor decode. |
| `long` | Mixed weights, SSD enabled, 131072 positions by default. Set `-c` to the capacity actually needed. |
| `native` | Original MXFP4 experts, up to 3072 MiB GPU cache and 16 rows. Not a converter. |

One slot, F16 KV, early authoritative routing and the existing BasinKV store. Mixed prefill above 16 rows processes expert unions; decode keeps its ordinary cache path. No speculative decoder is selected. The allocator reserves space for the trunk and workspace before assigning up to 8960 MiB GPU and 10240 MiB available host memory to mixed experts. `--moe-cache-mib`, `--nemo-host-mib`, `--nemo-kv-mib`, `--nemo-index-mib`, `--nemo-ssd-dir` and `-ub` override those choices. The launcher uses `--context` instead of `-c`. SSD runs allocate up to 512 MiB of KV RAM at 8 KiB per position, independent of the 96 MiB first-stage index cap. Mapped F16 exact selection through 32K gives way to bounds with exact refinement above it. Do not shrink KV to 24 MiB at 4K: N48 measured 10.09 tok/s there.

If startup fails, close other GPU clients, lower expert budgets or reduce context. Use local NVMe with free space and permissions for private scratch directories (default `~/.cache/betelgeuse/nemo-*`). After a crash remove only abandoned scratch directories. Avoid inherited research `BEL_*` variables. A slow first request is expected: empty caches fault routed experts from disk. CPU expert placement, DFlash2 and SpanCast are not release accelerators.

### OpenAI API and Pi

Send a POST to `http://127.0.0.1:8080/v1/chat/completions` with JSON `{"model":"nemochonk","messages":[{"role":"user","content":"Hi"}],"max_tokens":128,"stream":true}`. For Pi add a provider in `~/.pi/agent/models.json` (merge, do not replace other providers):

```json
{"providers":{"betelgeuse":{"baseUrl":"http://127.0.0.1:8080/v1","api":"openai-completions","apiKey":"local","models":[{"id":"nemochonk","name":"NemoChonk Nano 95B-A7B","contextWindow":16384,"maxTokens":1024}]}}}
```

Match `contextWindow` to your server. Pick `betelgeuse/nemochonk` in Pi. For short code-only replies the demo used `--reasoning-budget 0`, `reasoning_effort: low` and a 1600-token request ceiling. Pi 1.11.0 otherwise requested only one output token in our isolated 4K setup. See the [capture and renderer](../../media/releases/v0.10.2/README.md).

### Populated Continuum results

N48 engine, same local SHA, 8960/10240 MiB expert banks, 128 rows. One incremental session through 16K, then checksummed continuation to 32K. KV pools were 128 and 256 MiB respectively, leaving SSD backing enabled without forcing every active row off RAM. Mapped F16 exact index, 96 MiB first-stage cap. Each rung saves the populated prefix, extends it by a newline, generates 64 greedy IDs and checks them again after restore. Hits count archive codes present, not full answer quality. Percentages compare to this run's cold 4K baseline. A warm extension can outpace a cold fill.

| Populated | Incremental pp/s | Decode tok/s | Rolling 16 p10 | Hits | Replay | Peak RAM / VRAM MiB | NVMe prefill R/W MB | NVMe query R/W MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 117.03 (100%) | 44.82 (100%) | 42.07 | 3/3 | 64/64 | 12671 / 11551 | 22357 / 17 | 156 / 0.04 |
| 8192 | 135.23 (116%) | 33.54 (75%) | 32.11 | 0/3 | 64/64 | 12671 / 11551 | 4747 / 139 | 742 / 9 |
| 16384 | 124.54 (106%) | 35.84 (80%) | 34.62 | 1/3 | 64/64 | 12671 / 11551 | 8465 / 37 | 127 / 0 |
| 32768 | 95.22 (81%) | 38.28 (85%) | 39.10 | 3/3 | 64/64 | 13114 / 11573 | 51182 / 318 | 205 / 0 |

RAM is cumulative cgroup high-water including file cache, VRAM sampled device-wide, zero swap. Physical disk counters include other processes and exclude the separate checkpoint save/restore steps. Replay parity does not imply reliable retrieval. 64K and 128K are outstanding. See [N48](../../research/nemochonk/N48.md) for the separate 4K SSD and RAM tests.

## Research and reproduction appendix

The remaining historical commands are for reproducing development results, not normal launch instructions. Use the production profiles above for daily use.

## Build

Use Linux x86-64, NVIDIA SM86, CUDA, Ninja, ccache, liburing and Python with the repository's `gguf-py` dependencies. The server also needs the existing Glimmer BasinKV integration (tested checkout `b57cbb9` at `$HOME/basinkv`). Use the production packaging workflow for separate Inkling binaries. Run from the repository root in Bash. Serialize GPU work with the existing locks. The memory limit is a ceiling, not a reservation.

```bash
set -euo pipefail
scope() { systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 "$@"; }
run() { scope flock -w 600 "$HOME/bench/n41-gpu.lock" flock -w 600 /tmp/betelgeuse-gpu.lock bash -ec 'test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"; exec "$@"' run "$@"; }
mkdir -p "$HOME/bench"
B=$PWD/build-n45
scope cmake -S . -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DGGML_CCACHE=ON -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_INKLING2_ENGINE=OFF \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_CONNECT=OFF -DBEL_GLIMMER_BASINKV="$HOME/basinkv"
scope cmake --build "$B" -j 4 --target llama-server llama-imatrix llama-quantize
export LD_LIBRARY_PATH="$B/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## Local quantisation

Use a fresh scratch directory on NVMe. Allow 110 GB free in addition to the 58.02 GB native model for the two-pass route, calibration, optional draft and output. The single CPU route needs about 32 GB free without the draft. Do not put either model in the repository. Only the small allocation file is downloaded here. Use representative **local** native-teacher text at `CALIB` and keep it private. The example processes one 1,024-token chunk; use more diverse samples and more chunks for serious calibration. The supplied allocation has no activation statistics, GSQ assignment logits, fitted scales or original teacher corpus.

```bash
N=$HOME/Models/NemoChonk-Nano-95B-A7B
Q=$N-RCO-IQ2_XXS-local.gguf
S=scripts/nemochonk
D=$(mktemp -d "$HOME/bench/n45.XXXXXX")
A=$D/alloc
CALIB=$HOME/bench/teacher.txt
test -s "$CALIB" && test -f "$N.gguf"
test ! -e "$Q" && test ! -e "$Q.part"
curl -fLsS 'https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/e91443894077fb5c48c426c242fe05e277bf9137/tensor-allocation/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.rco-allocation.txt' -o "$A"
echo "63eb4092718b31767094969dc65627cc7b3120b948b78567038db3c4345eac6c  $A" | sha256sum -c -
scope python3 "$S/rco_allocation.py" "$N.gguf" "$A" --rules "$D/recipe"
run "$B/bin/llama-imatrix" -m "$N.gguf" -f "$CALIB" -o "$D/map.gguf" --chunks 1 -c 1024 -b 1024 -ub 512 -ngl 99 --cpu-moe -t 8 --process-output --no-ppl
quant() { scope env CUDA_VISIBLE_DEVICES= "$B/bin/llama-quantize" --allow-requantize --pure --tensor-type-file "$1" --max-buffer-size 512 --imatrix "$D/map.gguf" "$N.gguf" "$2" IQ2_XXS 12; }
```

Choose **one** route. Do not change `IQ2_XXS` to `IQ2_S`. `--pure` prevents automatic precision heuristics from overriding unspecified defaults. The anchored rules, not the final file-type argument, select the per-tensor formats. Always check the actual output.

**Two-pass N45 route.** Preserve the 43 routed IQ2 tensors as MXFP4 in the CPU intermediate. The other 1,005 tensors use ggml's encoders or a direct copy. Independently encode those 43 tensors from the original using the SM86 offline helper. It uses ggml IQ codebooks, parity-constrained signs, a 16-neighbour search, group-scale trials and weighted least-squares refits. It adds 5% of each expert's mean importance to the down-projection weights. Unseen experts get uniform importance. This is not Gumbel-Softmax training. Use a fresh stage for each source, calibration and allocation. Never launch the intermediate as a final model.

```bash
sed -E '/exps.*=IQ2_/s/=IQ2_[A-Z]+$/=MXFP4/' "$D/recipe" > "$D/base.rules"
quant "$D/base.rules" "$D/base.gguf"
scope ccache nvcc -arch=sm_86 -O3 --shared -Xcompiler=-fPIC -Iggml/src "$S/rco-iq2.cu" -o "$D/iq2.so"
run python3 "$S/rco_iq2.py" "$N.gguf" "$A" "$D/iq2" --imatrix "$D/map.gguf" --library "$D/iq2.so"
scope python3 "$S/rco_iq2.py" "$D/base.gguf" "$A" "$D/iq2" --output "$Q"
```

**CPU-only alternative.** This is slower and has different fitted values. It does not require the offline CUDA helper.

```bash
quant "$D/recipe" "$Q.part"
mv -n "$Q.part" "$Q"
```

**Verify either result.** Expect 1,048 matches, 28,122,049,084 tensor bytes, 24,196,939,776 routed bytes and 2.24704 bpw excluding `token_embd.weight` (2.36339 including it). Header sizes can differ. Sampled row errors are not a task-quality or perplexity measurement.

```bash
scope python3 "$S/rco_allocation.py" "$N.gguf" "$A" --check "$Q"
scope sha256sum "$Q"
```

## Optional local DFlash2 draft

Use the existing `NemoChonk-Nano-95B-A7B-DFlash2` safetensors directory. The draft shares the target tokenizer, embedding and output head. This variant uses Q4_K projections and Q8_0 selector codebooks; the converter preserves the F32 norms and convolution bases. This is an experiment, not a default.

```bash
T=$N-DFlash2-Q4_K.gguf
test ! -e "$T" && test ! -e "$T.part"
scope python3 "$S/convert_dflash2.py" "$N.gguf" "$N-DFlash2" "$D/draft-bf16.gguf"
scope ccache c++ -std=c++17 -O3 -Iggml/include "$S/quant_draft.cpp" -L"$B/bin" -lggml -lggml-cpu -lggml-base -o "$D/quant_draft"
scope "$D/quant_draft" "$D/draft-bf16.gguf" "$T.part" q4_k q4_k q4_k q4_k q8_0 q4_k
mv -n "$T.part" "$T"
```

## N46 research: IQ2 Continuum (Fish)

The historical N46 baseline used a clean build, Python 3.11+ and requests. For new runs use the N48 instructions below. Keep the ordinary launch unchanged. To test bounded prompt batching separately, add `BEL_NEMO_BKV_PROMPT_MT=1` to its environment and keep `-ub 16`. This is not a speculative mode.

From the repository root, with an idle GPU and the local N45 model:

```fish
mkdir -p $HOME/bench
set -l B $PWD/build-n45/bin
set -l L $PWD/scripts/nemochonk/n46/continuum_iq2_ladder.py
set -l O $HOME/bench/iq2-continuum
systemd-run --user --scope -p MemoryMax=14G -p MemorySwapMax=0 env LD_LIBRARY_PATH=$B python3 $L --binary $B/bel-server --out $O --gen 64 --until 4096
```

Repeat the command to resume. After verifying the small rung, change `--until 4096` to `--until 16384` or eventually `--until 1047552`. The driver takes both GPU locks internally. Do not wrap it in another flock. Allow space for pinned checkpoints, index and KV scratch; keep the directory private. The script hashes the full GGUF on each launch and never uses the native store. The server checks state compatibility and restore checksums. Only parity-checked rows advance `results.json`; incomplete unique saves are not selected on restart. Review `results.csv`, `results.json` and `server.log` together. See [N46 limits](../../research/nemochonk/N46.md) before running. No long rung is certified.

## N48 SM86 execution (Fish)

Use a clean checkout. The existing Linux RTX 3060 profile needs 12 GiB VRAM, 16 GiB system RAM, NVMe and one slot. Close GPU clients first. The model is the local RCO allocation, not an official GSQ checkpoint. The ordinary and DFlash2 commands below do not enable prompt batching. All benchmarks are for this machine and quant only. See [N48](../../research/nemochonk/N48.md) and the separate [SpanCast research probe](../spancast.md).

```fish
cd ~/Betelgeuse
set B $PWD/build-n48
set N $HOME/Models/NemoChonk-Nano-95B-A7B
set Q "$N-RCO-IQ2_XXS-local.gguf"
set D "$N-DFlash2-Q4_K.gguf"
mkdir -p $HOME/bench
function n48scope
    systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 $argv
end
function n48gpu
    n48scope flock -n $HOME/bench/n41-gpu.lock flock -n /tmp/betelgeuse-gpu.lock $argv
end
n48scope cmake -S . -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DGGML_CCACHE=ON -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_INKLING2_ENGINE=OFF \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_CONNECT=OFF -DBEL_GLIMMER_BASINKV=$HOME/basinkv
n48scope cmake --build $B -j 4 --target llama-server
set nano BEL_NEMO_EARLY_ROUTE=1 BEL_NEMO_STABLE_INDEXER=1 BEL_NEMO_LAYER_PREFILL=0 BEL_NEMO_BASINKV=1 BEL_PHASE_PREFILL=0 BEL_PREFILL_MIN_TOKENS=2097152
set serve $B/bin/bel-server -m $Q -ngl 99 --cpu-moe -c 4096 -b 512 -ctk f16 -ctv f16 -np 1 -t 6 --no-webui --no-warmup --ctx-checkpoints 0 --host 127.0.0.1 --port 18437
n48gpu env $nano BEL_NEMO_VICTIM_MIB=10240 $serve --moe-cache-mib 8960 -ub 16
```

Stop each server before starting another. For wider prompts keep both gates on. Only the mixed single-slot causal pager gets large graphs. Use 128 first: wider graphs can improve prompt processing but increase cold decode traffic. A 24 MiB KV budget deliberately forces overflow; the N48 driver with 5120 capacity and 4096 populated ran 44.37 tok/s with 36 MiB and SSD enabled. A 64 MiB budget allows the whole small context to fit in RAM. Use fresh scratch paths. The sparse indexer defaults to 6-bit bounds with exact refinement; `BEL_NEMO_IDX_S2_BITS=16 BEL_NEMO_IDX_GPU_EXACT=1` selects the tested short-context mapped F16 path. Do not scale that footprint to 1M.

```fish
set K (mktemp -d $HOME/bench/n48-kv.XXXXXXXX)
set wide BEL_NEMO_BKV_PROMPT_MT=1 BEL_NEMO_IQ2_SCALABLE_PREFILL=1
set ssd BEL_NEMO_BASINKV_RAM_MIB=24 BEL_NEMO_BASINKV_SSD=$K/kv BEL_NEMO_IDX_INFINITY=1 BEL_NEMO_IDX_SSD=$K/idx
n48gpu env $nano $wide $ssd BEL_NEMO_VICTIM_MIB=10240 $serve --moe-cache-mib 8960 -ub 128
```

DFlash2 diagnostic only (the adaptive controller frequently chooses zero width):

```fish
n48gpu env $nano BEL_NEMO_VICTIM_MIB=9216 BEL_DFLASH2_ADAPTIVE=1 BEL_DFLASH2_REUSE_DRAFT=0 \
    $serve --moe-cache-mib 7424 -ub 8 --model-draft $D -ngld 99 --spec-type draft-dflash2 --spec-verify batched \
    --spec-draft-n-min 1 --spec-draft-n-max 4 -ctkd f16 -ctvd f16
```

### Quantised Continuum handoff

Start in a new output directory. Python 3.11+ with `requests` is needed for the driver only. It acquires both locks itself, verifies the target SHA-256, rejects changed prompt digests, and requests checksummed restore with no expert import. Retain the output path to resume. Never use native state. Each rung must pass retrieval and exact continuation checks before advancing. The 4K diagnostic below uses its own output path; it is not the start of the long ladder.

```fish
set L $PWD/scripts/nemochonk/n46/continuum_iq2_ladder.py
set O $HOME/bench/continuum-n48-iq2
n48scope python3 $L --binary $B/bin/bel-server --out $HOME/bench/n48-exact4k --gpu 8960 --host 10240 --until 4096 --gen 64 --ubatch 128 --kv-mib 36 --exact-4k
set rung 4096
set rows 128
n48scope python3 $L --binary $B/bin/bel-server --out $O --gpu 8192 --host 8192 --gen 64 --until $rung --ubatch $rows --kv-mib 64 --idx-mib 96
```

Free agent: change `rung` manually to 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1047552 in order. The driver reserves another 1024 positions. Begin with `rows` 128 through 32K, 64 through 128K and 16 beyond for mask/workspace headroom. These are starting points, not validated populated profiles. Check `prompt_n`, `cache_n`, three hits, parity, `memory.peak`, swap, VRAM and disk space after each rung. The 64 MiB budget can be RAM-only at small sizes; confirm actual mode from the log. Do not count a restore or a prefix cache hit as prompt processing.
