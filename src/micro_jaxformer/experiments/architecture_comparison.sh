#!/usr/bin/env bash
set -euo pipefail

# Run from repository root.
cd "$(dirname "$0")/../.."

for model in dense_medium moe_16e moe_16e_aux_free; do
    python -m micro_jaxformer.experiments.run \
        --model "$model" \
        --train-tokens 100000000 \
        --batch-size 16 \
        --seq-len 1024 \
        --eval-every 100 \
        --eval-batches 16 \
        --log-every 20 \
        --lr 1e-3 \
        --seed 42 \
        --data-seed 42 \
        --experiment architecture_comparison_100m
done