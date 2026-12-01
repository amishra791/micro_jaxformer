from micro_jaxformer.config import ModelConfig
from micro_jaxformer.model.transformer import Transformer, get_param_count, get_rms_norm_count, get_attention_count, get_mlp_count, get_block_count

import jax.random as jr
import jax.numpy as jnp
import jax.tree as jt

from flax import nnx

import pytest


@pytest.mark.parametrize("mlp_activation", ['swiglu', 'relu2'])
@pytest.mark.parametrize("norm_style", ['pre', 'peri'])
@pytest.mark.parametrize("tie_word_embeddings", [True, False])
def test_expected_param_count_matches_trainable_params(mlp_activation: str, norm_style: str, tie_word_embeddings: bool):
    config = ModelConfig(
            d_model=512,
            d_ff=2048,
            n_kv_heads=2,
            n_heads=8, 
            head_dim=128,
            mlp_activation=mlp_activation,
            vocab_size=4096,
            n_layers=1,
            norm_style=norm_style,
            tie_word_embeddings=tie_word_embeddings,
        )

    rngs = nnx.Rngs(0)
    xfrmr = Transformer(config, rngs=rngs)

    params_state = nnx.to_flat_state(nnx.filter_state(nnx.state(xfrmr), nnx.Param))
    computed_param_count = get_param_count(config)
    expected_param_count = sum(leaf.size for leaf in params_state.leaves)

    assert computed_param_count == expected_param_count, f"Computed Param Count {computed_param_count} did not match expected from calc: {expected_param_count}"

def test_causal_prefix_invariance():
    config = ModelConfig(
            d_model=512,
            d_ff=2048,
            n_kv_heads=2,
            n_heads=8, 
            head_dim=128,
            vocab_size=4096,
            n_layers=1,
        )

    rngs = nnx.Rngs(0)
    xfrmr = Transformer(config, rngs=rngs)

    t = 4
    x1 = jr.randint(jr.PRNGKey(0), shape=(4, 8), minval=0, maxval=4096)
    noise = jr.randint(jr.PRNGKey(1), shape=(4, 3), minval=0, maxval=4096)
    x2 = x1.at[:, t+1:].set(noise)

    y1 = xfrmr(x1)
    y2 = xfrmr(x2)

    assert y1.shape == (4, 8, 4096)
    assert jnp.allclose(y1[:, :t+1, :], y2[:, :t+1, :]), jnp.max(jnp.abs(y1[:, :t+1, :] - y2[:, :t+1, :]))
    assert not jnp.allclose(y1[:, t+1:, :], y2[:, t+1:, :]), jnp.min(jnp.abs(y1[:, t+1:, :] - y2[:, t+1:, :]))
