from dataclasses import replace
from pathlib import Path

from micro_jaxformer.config import (
    DataConfig,
    OptimConfig,
    TrainConfig,
    MeshConfig,
)
from micro_jaxformer.train.utils import train
from micro_jaxformer.experiments.configs import DENSE_SMALL

_DATA_DIR = Path(__file__).parent

MOE_AUX = replace(
    DENSE_SMALL,
    n_experts=8,
    top_k=2,
    d_expert=384,
    n_dense_prefix_layers=1,
    n_shared_experts=0,
    dispatch_mode="dropless",
    gate_score_fn="softmax",
    norm_topk_prob=True,
    balance_mode="aux_loss",
    aux_loss_coeff=1e-2,
    z_loss_coeff=0.0,
)

MOE_AUX_FREE = replace(
    MOE_AUX,
    balance_mode="aux_loss_free",
    aux_loss_coeff=0.0,
    bias_update_rate=1e-3,
)

SMOKE_CONFIGS = {
    "dense": DENSE_SMALL,
    "moe_aux": MOE_AUX,
    "moe_aux_free": MOE_AUX_FREE,
}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=SMOKE_CONFIGS,
        required=True,
    )
    args = parser.parse_args()

    model_config = SMOKE_CONFIGS[args.model]

    data_config = DataConfig(
        data_dir="fineweb-edu",
        tokenizer_name="gpt2",
        batch_size=16,
        seq_len=256,
        seed=42,
    )

    optim_config = OptimConfig(
        lr=1e-3,
        beta1=0.9,
        beta2=0.95,
        weight_decay=0.1,
        grad_clip_norm=1.0,
        schedule="wsd",
        warmup_steps=10,
        decay_steps=20,
        min_lr=1e-4,
    )

    train_config = TrainConfig(
        max_steps=100,
        log_every=5,
        eval_every=20,
        num_eval_batches=4,
        seed=42,
        generate_samples=False,
    )

    mesh_config = MeshConfig(
        dp=1,
        fsdp=2,
        tp=2,
        ep=1,
        fold_ep_into_data=True,
    )

    train(
        model_config,
        optim_config,
        data_config,
        train_config,
        mesh_config,
        run_dir=_DATA_DIR / Path("results/smoke") / args.model,
    )