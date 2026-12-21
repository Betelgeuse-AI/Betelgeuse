#!/bin/bash
# Run from the repository root. Use a disk-backed work directory for the GGUFs.
set -eu
out=${OUT:-/tmp/g05}
weights=${WEIGHTS:-$HOME/.cache/glimmer-g05}
target=${TARGET:-$HOME/Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf}
s=scripts/glimmer/g04
mkdir -p "$out" "$weights"

build() {
    OUT="$out" bash "$s/build.sh"
    local flags=(-std=c++17 -O3 -Iggml/include -Iggml/src -Iinclude -Lbuild-glimmer/bin -Xlinker -rpath -Xlinker "$PWD/build-glimmer/bin")
    ccache c++ "${flags[@]}" "$s/quant_draft.cpp" -o "$out/quant" -lggml -lggml-base -lggml-cpu
    local cuda=(-arch=sm_86 -DG02E_TBITS=12 -DG02E_WARPS=8 -Xptxas=-v)
    local libs=(-lllama -lggml -lggml-base -lggml-cuda -lggml-cpu -lcublas)
    ccache nvcc "${flags[@]}" "${cuda[@]}" scripts/glimmer/g02e/run.cu -o "$out/audit" "${libs[@]}"
    ccache nvcc "${flags[@]}" "${cuda[@]}" "$s/test_zipverify3.cu" -o "$out/ztest" "${libs[@]}"
}

measure() {
    local draft=$1 cap=$2
    shift 2
    G04_ARENA_MIB=$cap python3 scripts/glimmer/g03/measure.py "$out/run" "$target" "$weights/$draft.gguf" "$@" 6
}

export G04_WARM_DF=1 G04_DRAFT_KV=q4_0 G04_ADAPT_THRESH=0.25 G04_DMA_SLOTS=4
unset G03_BASIN G03_SERIAL_K G04_USE_ZV G04_ZV_SPLIT G05_GATE_SPILL G05_GPU_PICK G05_TRACE_MARGIN
case ${1:-help} in
    build) build ;;
    convert)
        python3 -B scripts/glimmer/g03/convert_dflash.py "$HOME/Models/Muse-Glimmer-1.5-30B-INT4" "$HOME/Models/Muse-Glimmer-1.5-30B-INT4-assistant" "$weights/draft.gguf"
        "$out/quant" "$weights/draft.gguf" "$weights/mix.gguf" q4_0 q4_0 q4_0 q2_k
        "$out/quant" "$weights/draft.gguf" "$weights/43224.gguf" q4_0 q4_0 q4_0 q4_0 q3_k q2_k q2_k q4_0 ;;
    audit) "$out/audit" "$target" audit; "$out/ztest" "$target" ;;
    matched) G05_GPU_PICK=1 G05_GATE_SPILL=1 measure 43224 10040 128 64 code,math,qa,prose base,d15,da,da2 121 128 ;;
    extended) G05_GPU_PICK=1 G05_GATE_SPILL=1 measure 43224 10040 128 128 code,math,qa,prose base,da2 121 128 ;;
    prose)
        G05_TRACE_MARGIN=1 G04_USE_ZV=0 measure mix 10240 128 64 prose base,d15 104 128
        G05_TRACE_MARGIN=1 measure mix 10240 128 64 prose base,d15,da2 104 128 ;;
    prefill)
        export G03_BASIN=8 G04_DMA_SLOTS=1
        for config in 256:112:9820 512:112:9820 768:115:9610 1024:119:9390 1536:126:8990 2048:133:8580; do
            IFS=: read -r ubatch spill cap <<<"$config"
            measure mix "$cap" 3072 3 code base,d15 "$spill" "$ubatch"
        done ;;
    64k) G03_BASIN=8 G04_DMA_SLOTS=1 G05_GPU_PICK=1 measure mix 9560 65536 32 key da2 116 1024 ;;
    128k) G03_BASIN=8 G04_DMA_SLOTS=1 G05_GPU_PICK=1 measure mix 9220 131072 32 key da2 122 1536 ;;
    *) echo 'usage: bash reproduce.sh build|convert|audit|matched|extended|prose|prefill|64k|128k' >&2; exit 1 ;;
esac
