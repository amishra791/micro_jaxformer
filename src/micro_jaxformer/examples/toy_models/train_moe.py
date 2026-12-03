from micro_jaxformer.config import ModelConfig, OptimConfig, DataConfig, TrainConfig, MeshConfig
from micro_jaxformer.train.utils import train

import jax.numpy as jnp

import tiktoken

            
if __name__ == '__main__':

    data_config = DataConfig(
        data_dir="tinystories"
    )

    enc = tiktoken.get_encoding(data_config.tokenizer_name)
    vocab_size = enc.max_token_value + 1
    vocab_size = vocab_size if vocab_size % 2 == 0 else vocab_size + 1

    mesh_config = MeshConfig(dp=1, fsdp=2, tp=2, ep=1, fold_ep_into_data=True)

    model_config = ModelConfig(
        d_model=256,
        d_ff=768,
        n_kv_heads=4,
        n_heads=8, 
        head_dim=32,
        vocab_size=vocab_size,
        n_layers=6,
        n_experts=16,
        top_k=2,
        d_expert=384,
        n_dense_prefix_layers=1,
        gate_score_fn="softmax",
        norm_topk_prob=True,
        capacity_factor=8.0,
        dispatch_mode="padded",
        dtype=jnp.float32
    )
    optim_config = OptimConfig(
        lr=1e-3,
        warmup_steps=200,
        decay_steps=800,
        schedule="wsd"
    )
    train_config = TrainConfig(
        log_every=100,
        eval_every=200,
        max_steps=1000,
        generate_samples=True
    )

    train(model_config, optim_config, data_config, train_config, mesh_config)


    