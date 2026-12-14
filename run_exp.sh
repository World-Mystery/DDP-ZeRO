#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

usage() {
    cat <<'HELP'
Usage: bash run_exp.sh [--cpu]
GPU by default: single, DDP and ZeRO-1, three repeats each.
Overrides: PYTHON RESULTS_ROOT GPUS REPEATS BATCH_SIZE WARMUP STEPS
           VOCAB_SIZE SEQ_LEN D_MODEL N_HEADS N_LAYERS
           SEED LR WEIGHT_DECAY BUCKET_MB CPU_THREADS CUDA_VISIBLE_DEVICES
HELP
}

if [[ ${1:-} == --help ]]; then
    usage
    exit 0
fi
device=cuda
if [[ ${1:-} == --cpu ]]; then
    device=cpu
    shift
fi
if [[ $# -ne 0 ]]; then
    usage >&2
    exit 2
fi

python_bin=${PYTHON:-python}
gpus=${GPUS:-2}
if [[ $device == cpu ]]; then
    gpus=2
    if [[ $(uname -s) == Darwin ]]; then
        export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo0}
    fi
    repeats=${REPEATS:-1}
    vocab_size=${VOCAB_SIZE:-128}
    seq_len=${SEQ_LEN:-16}
    d_model=${D_MODEL:-32}
    n_heads=${N_HEADS:-4}
    n_layers=${N_LAYERS:-2}
    batch=${BATCH_SIZE:-4}
    warmup=${WARMUP:-3}
    steps=${STEPS:-8}
else
    repeats=${REPEATS:-3}
    vocab_size=${VOCAB_SIZE:-2048}
    seq_len=${SEQ_LEN:-128}
    d_model=${D_MODEL:-512}
    n_heads=${N_HEADS:-8}
    n_layers=${N_LAYERS:-12}
    batch=${BATCH_SIZE:-16}
    warmup=${WARMUP:-20}
    steps=${STEPS:-100}
fi
if [[ ! $gpus =~ ^[1-9][0-9]*$ || $gpus -lt 2 || ! $repeats =~ ^[1-9][0-9]*$ ]]; then
    echo 'GPUS must be >= 2 and REPEATS must be >= 1 (decimal integers).' >&2
    exit 2
fi

"$python_bin" - "$device" "$gpus" <<'PY'
import sys
import torch
import torch.distributed as dist

if sys.argv[1] == "cuda":
    if torch.version.cuda is None or not dist.is_nccl_available() or torch.cuda.device_count() < int(sys.argv[2]):
        sys.exit("A CUDA-enabled PyTorch with NCCL and enough visible CUDA GPUs is required.")
elif not dist.is_gloo_available():
    sys.exit("This PyTorch build has no Gloo backend.")
PY

results_root=${RESULTS_ROOT:-results/runs}
mkdir -p "$results_root"
suite=$(mktemp -d "$results_root/${device}-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
mkdir "$suite/raw"
echo "Suite: $suite"
if [[ $device == cuda ]] && command -v nvidia-smi >/dev/null; then
    {
        echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
        nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv || true
        nvidia-smi topo -m || true
    } > "$suite/gpu-environment.txt" 2>&1
fi

common=(--device "$device" --batch-size "$batch" --vocab-size "$vocab_size" --seq-len "$seq_len"
        --d-model "$d_model" --n-heads "$n_heads" --n-layers "$n_layers"
        --warmup "$warmup" --steps "$steps" --seed "${SEED:-2026}"
        --lr "${LR:-0.001}" --weight-decay "${WEIGHT_DECAY:-0.01}"
        --bucket-mb "${BUCKET_MB:-25}" --cpu-threads "${CPU_THREADS:-1}")

for strategy in single ddp zero1; do
    for ((repeat=1; repeat<=repeats; repeat++)); do
        launch=("$python_bin")
        if [[ $strategy != single ]]; then
            launch+=(-m torch.distributed.run --nnodes=1 --nproc-per-node="$gpus"
                 --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 --local-addr=127.0.0.1)
        fi
        name="$strategy-$repeat"
        if ! "${launch[@]}" train.py "${common[@]}" --strategy "$strategy" \
                --repeat "$repeat" --out "$suite/raw/$name" 2>&1 | tee "$suite/raw/$name.log"; then
            if grep -Eqi 'out of memory|OutOfMemoryError' "$suite/raw/$name.log"; then
                echo '显存不足。请统一减小 BATCH_SIZE、SEQ_LEN、D_MODEL 或 N_LAYERS 后重新运行全部策略。' >&2
            fi
            echo "Run failed: $name. Logs and any completed repeats: $suite" >&2
            exit 1
        fi
    done
done
"$python_bin" plot.py "$suite"
