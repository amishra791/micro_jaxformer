#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

MODELS=(
    dense_xsmall
    dense_small
    dense_small_medium
    dense_medium
    dense_large
)

TOKEN_BUDGETS=(
    62500000
    125000000
    250000000
    500000000
    1000000000
)

EXPERIMENT="chinchilla_dense_v1"
SEED=42

for tokens in "${TOKEN_BUDGETS[@]}"; do
    for model in "${MODELS[@]}"; do

        run_name="${model}_${tokens}_seed${SEED}"

        python -m micro_jaxformer.experiments.run \
            --model "$model" \
            --train-tokens "$tokens" \
            --data-dir tinystories \
            --sampling single_epoch \
            --batch-size 16 \
            --seq-len 1024 \
            --dp -1 \
            --fsdp 1 \
            --tp 1 \
            --ep 1 \
            --lr 1e-3 \
            --warmup-frac 0.02 \
            --decay-frac 0.10 \
            --eval-every 1000 \
            --eval-batches 32 \
            --log-every 100 \
            --seed "$SEED" \
            --data-seed 42 \
            --experiment "$EXPERIMENT" \
            --run-name "$run_name"

    done
done