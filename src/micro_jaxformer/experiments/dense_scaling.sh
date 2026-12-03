#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

TRAIN_TOKENS="${1:-500000000}"

for model in dense_small dense_medium dense_large; do
    python -m micro_jaxformer.experiments.run \
        --model "$model" \
        --train-tokens "$TRAIN_TOKENS" \
        --batch-size 16 \
        --seq-len 1024 \
        --eval-every 500 \
        --eval-batches 16 \
        --log-every 100 \
        --lr 1e-3 \
        --experiment "dense_scaling_${TRAIN_TOKENS}"
done