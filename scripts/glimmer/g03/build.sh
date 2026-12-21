#!/bin/bash
set -eu
out=${OUT:-/tmp/g03}
mkdir -p "$out"
basin=${BASINKV:-$HOME/basinkv}/integrations/llamacpp
ccache nvcc -O3 -std=c++17 -arch=sm_86 -c "$basin/oasiskv_ggml_cuda.cu" -o "$out/basin.o"
ccache nvcc -I"$basin" "$out/basin.o" -std=c++17 -O3 -arch=sm_86 -DG02E_TBITS=12 -DG02E_WARPS=8 \
    -Iggml/include -Iggml/src -Iinclude -Lbuild-glimmer/bin \
    -Xlinker -rpath -Xlinker "$PWD/build-glimmer/bin" scripts/glimmer/g03/run.cu -o "$out/run" \
    -lllama -lggml -lggml-base -lggml-cuda -lggml-cpu -lcublas
