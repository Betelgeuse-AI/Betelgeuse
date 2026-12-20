#!/bin/bash
set -eu
out=${OUT:-/tmp/g02e}
mkdir -p "$out"
for target in "${@:-decode_lab}"; do
    ccache nvcc -std=c++17 -O3 -arch=sm_86 -Xptxas=-v -Iggml/include -Iggml/src -Iinclude -Lbuild-glimmer/bin \
        -Xlinker -rpath -Xlinker "$PWD/build-glimmer/bin" "scripts/glimmer/g02e/$target.cu" -o "$out/$target" \
        -lllama -lggml -lggml-base -lggml-cuda -lggml-cpu -lcublas
done
