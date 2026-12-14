#!/usr/bin/env bash
# Local single-GPU research profiles. No prompt is sent on startup.
set -euo pipefail
umask 077
data=${BEL_DATA:-"$HOME/fluxaeros-data"}
lab="$data/route-lab"
model=${BEL_MODEL_PREFIX:-"$HOME/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS"}
server=${BEL_SERVER:-"$lab/build/bin/bel-server"}
lock="$data/qwen4-execution-reset/locks/benchmark.lock"
layout=${BEL_EXPERT_LAYOUT:-"$lab/fit"}
unset BEL_EXPERT_LAYOUT BEL_QSA_DIRECT BEL_QSA_ROTATIONS BEL_EXPERT_PULL BEL_QWEN4_ORACLE BEL_QWEN4_TRACE BEL_QSA_NO_LAYER_BUFS
opts=(-c 32768 --kv-host-mib 512 -ot 'per_layer_token_embd.weight=CPU')
case "${1:-}" in
    managed|pull|ordinary)
        [[ -r "$layout" && $(stat -c %s "$layout") == 10240 ]] || { echo "Missing or invalid layout $layout" >&2; exit 1; }
        export BEL_EXPERT_LAYOUT="$layout" BEL_QSA_DIRECT=1 BEL_QSA_ROTATIONS=1
        if [[ $1 == pull ]]; then export BEL_EXPERT_PULL=1; fi
        opts+=(-b 2048 -ub 2048 --kv-hot-mib 180)
        if [[ $1 == ordinary ]]; then
            server=${BEL_SERVER:-"$lab/elastic-fixes-build/bin/bel-server"}
            export BEL_EXPERT_HOT_PER_LAYER=100 BEL_EXPERT_BACKING=pin BEL_EXPERT_SPLIT_BANK=1 BEL_EXPERT_VMM=1
            export BEL_MEM_GOVERNOR=1 BEL_EXPERT_SHORT_MMVQ=3 BEL_EXPERT_COMPACT_IDS=1
            export BEL_CUDA_HC_UP=1 BEL_CUDA_HC_POST=1 BEL_EXEC_AVX2_CANDIDATES=1
            opts+=(--moe-cache-mib 8640 --cuda-graph-min-free-mib 96 --backend-sampling)
        else
            opts+=(--moe-cache-mib 8500)
        fi
        ;;
    reference)
        opts+=(-b 512 -ub 512 --kv-hot-mib 64 --moe-cache-mib 2048)
        ;;
    long|long-test)
        size=524288
        if [[ $1 == long-test ]]; then size=524544; fi
        opts=(-c "$size" -b 256 -ub 256 --kv-host-mib 3072 --kv-hot-mib 64 --moe-cache-mib 1024
              --prefill-min-tokens 32768 -kvu -ot 'blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU')
        ;;
    astra-long)
        # Route-pipeline banks on host-backed history. Direct NVFP4 is limited to
        # 32768 cells, so it stays off here; the 8200 MiB bank setting resolves to
        # 1260 slots per ten-layer bank (1000 permanent + 260 dynamic). The
        # whole-layer QSA buffers (2 x 288 MiB at 512K) do not fit next to the
        # banks, so the DMA staging path is used instead.
        [[ -r "$layout" && $(stat -c %s "$layout") == 10240 ]] || { echo "Missing or invalid layout $layout" >&2; exit 1; }
        export BEL_EXPERT_LAYOUT="$layout" BEL_QSA_ROTATIONS=1 BEL_QSA_NO_LAYER_BUFS=1
        opts=(-c 524288 -b 256 -ub 256 --kv-host-mib 3072 --kv-hot-mib 16 --moe-cache-mib 8200
              --prefill-min-tokens 32768 -kvu -ot 'blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU')
        ;;
    *) echo "Usage: $0 ordinary|managed|pull|reference|long|long-test|astra-long" >&2; exit 2 ;;
esac
exec 9>"$lock"
flock -n 9 || { echo 'Benchmark lock busy' >&2; exit 1; }
active=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z "$active" ]] || { echo 'GPU in use' >&2; exit 1; }
export BEL_EXEC_TELEMETRY_JSONL=${BEL_EXEC_TELEMETRY_JSONL:-"$lab/$1-$(date +%s)-$$.jsonl"}
exec "$server" -m "$model-00001-of-00002.gguf" --ple "$model-00002-of-00002.gguf" \
    --host 127.0.0.1 --port "${BEL_PORT:-8080}" -np 1 -ngl 99 -fa on -ctk nvfp4 -ctv nvfp4 -t 6 \
    --load-mode none --lazy-mode on --cache-ram 0 --no-warmup --fit off --n-cpu-moe 25 \
    --moe-cache-cpu-share 0 "${opts[@]}"
