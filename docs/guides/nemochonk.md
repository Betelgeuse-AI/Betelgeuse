# NemoChonk Nano 95B-A7B on SM86

The reference edition is `NemoChonk-Nano-95B-A7B.gguf` (MXFP4 routed experts, BF16 trunk). The performance target is the [ISTA-DASLab GSQ-RCO IQ2_XXS allocation](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/e91443894077fb5c48c426c242fe05e277bf9137/tensor-allocation). The locally encoded edition is **RCO-IQ2_XXS-local**, not the authors' GSQ checkpoint. This is a text-only procedure. Obtain the native checkpoint separately under the applicable Mistral license. Do not package weights or calibration data with the binaries.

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

Use a clean N46 build from the build section above, Python 3.11+ and requests. Keep the ordinary launch unchanged. To test bounded prompt batching separately, add `BEL_NEMO_BKV_PROMPT_MT=1` to its environment and keep `-ub 16`. This is not a speculative mode.

From the repository root, with an idle GPU and the local N45 model:

```fish
mkdir -p $HOME/bench
set -l B $PWD/build-n45/bin
set -l L $PWD/scripts/nemochonk/n46/continuum_iq2_ladder.py
set -l O $HOME/bench/iq2-continuum
systemd-run --user --scope -p MemoryMax=14G -p MemorySwapMax=0 env LD_LIBRARY_PATH=$B python3 $L --binary $B/bel-server --out $O --gen 64 --until 4096
```

Repeat the command to resume. After verifying the small rung, change `--until 4096` to `--until 16384` or eventually `--until 1047552`. The driver takes both GPU locks internally. Do not wrap it in another flock. Allow space for pinned checkpoints, index and KV scratch; keep the directory private. The script hashes the full GGUF on each launch and never uses the native store. The server checks state compatibility and restore checksums. Only parity-checked rows advance `results.json`; incomplete unique saves are not selected on restart. Review `results.csv`, `results.json` and `server.log` together. See [N46 limits](../../research/nemochonk/N46.md) before running. No long rung is certified.

## N47 experimental scalable IQ2 prefill (not validated beyond ub=32 warm)

`BEL_NEMO_IQ2_SCALABLE_PREFILL=1` (paired with `BEL_NEMO_BKV_PROMPT_MT=1`) opts into dynamically sized BasinKV/indexer scratch up to 512 rows and capacity-aware chunked expert-union lookup for `mixed_pager`. Default is `0` (ordinary 53 tok/s path unchanged). Validation stopped at quota finalisation after `ub=32` matched warm (not cold) and `ub=64` hit a CUDA illegal memory access at `ggml-cuda.cu:2549`. Do not enable by default; see [N47 status and findings](../../research/nemochonk/N47.md).

Harness:

```bash
systemd-run --user --scope -p MemoryMax=14G -p MemorySwapMax=0 \
    python3 scripts/nemochonk/n47/validate_iq2_prefill.py \
    --binary build-nemo/bin/bel-server --out /tmp/n47-val \
    --mode parity --prompt-len 128 --ubs 32,64,128 --gen 16
```
