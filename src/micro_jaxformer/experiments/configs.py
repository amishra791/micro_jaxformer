from dataclasses import replace

import jax.numpy as jnp
import tiktoken

from micro_jaxformer.config import ModelConfig
from micro_jaxformer.model.transformer import get_param_count

# Vocab

TOKENIZER_NAME = "gpt2"

enc = tiktoken.get_encoding(TOKENIZER_NAME)

# Pad vocabulary to a multiple of 128.
vocab_size = enc.max_token_value + 1
VOCAB_SIZE = ((vocab_size + 127) // 128) * 128

# Dense models

DENSE_SMALL = ModelConfig(
    d_model=256,
    d_ff=768,
    n_heads=4,
    n_kv_heads=2,
    head_dim=64,
    n_layers=6,
    vocab_size=VOCAB_SIZE,

    mlp_activation="swiglu",
    norm_style="pre",
    qk_norm=True,
    qk_norm_style="per_head",
    rope_theta=1e5,
    tie_word_embeddings=True,

    dtype=jnp.bfloat16,
    param_dtype=jnp.float32,
)

DENSE_XSMALL = replace(
    DENSE_SMALL,
    d_model=128,
    d_ff=384,
    n_heads=2,
    n_kv_heads=1,
    n_layers=4,
)

DENSE_SMALL_MEDIUM = replace(
    DENSE_SMALL,
    d_model=384,
    d_ff=1152,
    n_heads=6,
    n_kv_heads=3,
    n_layers=8,
)

DENSE_MEDIUM = replace(
    DENSE_SMALL,
    d_model=512,
    d_ff=1536,
    n_heads=8,
    n_kv_heads=4,
    n_layers=8,
)

DENSE_LARGE = replace(
    DENSE_MEDIUM,
    d_model=768,
    d_ff=2304,
    n_heads=12,
    n_kv_heads=6,
    n_layers=12,
)


# MoE models

MOE_16E = replace(
    DENSE_MEDIUM,

    n_experts=16,
    top_k=2,
    d_expert=768,
    n_shared_experts=0,
    n_dense_prefix_layers=1,

    gate_score_fn="softmax",
    norm_topk_prob=True,
    dispatch_mode="dropless",

    balance_mode="aux_loss",
    aux_loss_coeff=1e-2,
    z_loss_coeff=0.0,
)

MOE_4E = replace(
    MOE_16E,
    n_experts=4,
)

MOE_8E = replace(
    MOE_16E,
    n_experts=8,
)

MOE_32E = replace(
    MOE_16E,
    n_experts=32,
)


# Aux Free version of MOE_16E

MOE_16E_AUX_FREE = replace(
    MOE_16E,
    balance_mode="aux_loss_free",
    aux_loss_coeff=0.0,
    bias_update_rate=1e-3,
)


MODEL_CONFIGS = {
    "dense_xsmall": DENSE_XSMALL,
    "dense_small": DENSE_SMALL,
    "dense_small_medium": DENSE_SMALL_MEDIUM,
    "dense_medium": DENSE_MEDIUM,
    "dense_large": DENSE_LARGE,

    "moe_4e": MOE_4E,
    "moe_8e": MOE_8E,
    "moe_16e": MOE_16E,
    "moe_32e": MOE_32E,

    "moe_16e_aux_free": MOE_16E_AUX_FREE,
}


if __name__ == "__main__":
    header = (
        f"{'Model':<22}"
        f"{'Total':>12}"
        f"{'Non-Emb':>12}"
        f"{'Active':>12}"
        f"{'Active NE':>12}"
    )

    print(header)
    print("-" * len(header))

    for name, cfg in MODEL_CONFIGS.items():
        total = get_param_count(cfg)

        non_embedding = get_param_count(
            cfg,
            include_embeddings=False,
        )

        active = get_param_count(
            cfg,
            active_only=True,
        )

        active_non_embedding = get_param_count(
            cfg,
            include_embeddings=False,
            active_only=True,
        )

        print(
            f"{name:<22}"
            f"{total / 1e6:>11.2f}M"
            f"{non_embedding / 1e6:>11.2f}M"
            f"{active / 1e6:>11.2f}M"
            f"{active_non_embedding / 1e6:>11.2f}M"
        )