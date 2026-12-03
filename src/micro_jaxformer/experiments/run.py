
import argparse
from pathlib import Path
from dataclasses import replace

from micro_jaxformer.config import (
    DataConfig,
    OptimConfig,
    TrainConfig,
    MeshConfig,
)
from micro_jaxformer.model.transformer import get_param_count
from micro_jaxformer.experiments.configs import MODEL_CONFIGS
from micro_jaxformer.train.utils import train


_DATA_DIR = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser()

    # Model
    parser.add_argument(
        "--model",
        choices=MODEL_CONFIGS,
        required=True,
    )

    # Training budget and batch configuration
    parser.add_argument("--train-tokens", type=int, default=100_000_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=1024)

    # Evaluation and logging
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=20)

    # Optimization
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup-frac", type=float, default=0.02)
    parser.add_argument("--decay-frac", type=float, default=0.10)
    parser.add_argument("--bias-update-rate", type=float, default=None)

    # Reproducibility
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="fineweb-edu")

    # Parallelism
    parser.add_argument("--dp", type=int, default=1)
    parser.add_argument("--fsdp", type=int, default=2)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--ep", type=int, default=1)

    parser.add_argument(
        "--fold-ep-into-data",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    # Output
    parser.add_argument("--experiment", type=str, required=True)
    parser.add_argument("--run-name", type=str, default=None)

    args = parser.parse_args()

    # --------------------------------------------------
    # Model configuration
    # --------------------------------------------------

    model_config = MODEL_CONFIGS[args.model]

    if args.bias_update_rate is not None:
        assert model_config.balance_mode == "aux_loss_free"
        assert args.bias_update_rate > 0

        model_config = replace(
            model_config,
            bias_update_rate=args.bias_update_rate,
        )

    # --------------------------------------------------
    # Data configuration
    # --------------------------------------------------

    data_config = DataConfig(
        data_dir=args.data_dir,
        tokenizer_name="gpt2",
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        seed=args.data_seed,
    )

    tokens_per_step = (
        data_config.batch_size * data_config.seq_len
    )

    max_steps = args.train_tokens // tokens_per_step

    assert max_steps > 0
    assert args.eval_every > 0
    assert args.eval_batches > 0
    assert args.log_every > 0

    # --------------------------------------------------
    # Optimizer configuration
    # --------------------------------------------------

    assert args.lr > 0
    assert 0 <= args.warmup_frac < 1
    assert 0 <= args.decay_frac < 1

    warmup_steps = int(args.warmup_frac * max_steps)
    decay_steps = int(args.decay_frac * max_steps)

    assert warmup_steps + decay_steps <= max_steps

    optim_config = OptimConfig(
        lr=args.lr,
        beta1=0.9,
        beta2=0.95,
        weight_decay=0.1,
        grad_clip_norm=1.0,
        schedule="wsd",
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        min_lr=args.lr * 0.1,
    )

    # --------------------------------------------------
    # Training configuration
    # --------------------------------------------------

    train_config = TrainConfig(
        max_steps=max_steps,
        log_every=args.log_every,
        eval_every=args.eval_every,
        num_eval_batches=args.eval_batches,
        seed=args.seed,
        generate_samples=False,
    )

    # --------------------------------------------------
    # Mesh configuration
    # --------------------------------------------------

    mesh_config = MeshConfig(
        dp=args.dp,
        fsdp=args.fsdp,
        tp=args.tp,
        ep=args.ep,
        fold_ep_into_data=args.fold_ep_into_data,
    )

    # --------------------------------------------------
    # Results directory
    # --------------------------------------------------

    run_name = args.run_name or args.model

    run_dir = (
        _DATA_DIR
        / "results"
        / args.experiment
        / run_name
    )

    # --------------------------------------------------
    # Experiment summary
    # --------------------------------------------------

    total_params = get_param_count(model_config)

    active_params = get_param_count(
        model_config,
        active_only=True,
    )

    active_non_embedding_params = get_param_count(
        model_config,
        active_only=True,
        include_embeddings=False,
    )

    print("=" * 60)
    print(f"Experiment:           {args.experiment}")
    print(f"Model:                {args.model}")
    print(f"Total params:         {total_params:,}")
    print(f"Active params:        {active_params:,}")
    print(f"Active NE params:     {active_non_embedding_params:,}")
    print(f"Batch size:           {data_config.batch_size}")
    print(f"Sequence length:      {data_config.seq_len}")
    print(f"Tokens per step:      {tokens_per_step:,}")
    print(f"Training steps:       {max_steps:,}")
    print(f"Training tokens:      {max_steps * tokens_per_step:,}")
    print(f"Validation tokens:    {args.eval_batches * tokens_per_step:,}")
    print(f"Evaluate every:       {args.eval_every} steps")
    print(f"Warmup steps:         {warmup_steps:,}")
    print(f"Decay steps:          {decay_steps:,}")
    print(f"Peak LR:              {args.lr}")
    print(f"Mesh:                 {mesh_config}")
    print(f"Run directory:        {run_dir}")
    print("=" * 60, flush=True)

    train(
        model_config,
        optim_config,
        data_config,
        train_config,
        mesh_config,
        run_dir=run_dir,
    )


if __name__ == "__main__":
    main()
