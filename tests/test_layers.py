from micro_jaxformer.config import ModelConfig
from micro_jaxformer.model.norms_pos import compute_rope_cos_sin
from micro_jaxformer.model.attention import CausalSelfAttention

import jax.random as jr
import jax.numpy as jnp

from flax import nnx

import re
import pytest


def test_import_smoke():
    assert ModelConfig is not None

def test_model_config_invalid_mlp_activation():

    expected = "unsupported not one of the supported values: ['swiglu', 'relu2']"

    with pytest.raises(ValueError, match=re.escape(expected)):
        config = ModelConfig(
            d_model=512,
            d_ff=2048,
            n_kv_heads=2,
            n_heads=8, 
            head_dim=128,
            mlp_activation="unsupported",
            vocab_size=1024,
            n_layers=2
        )

def test_model_config_invalid_nkv_heads():

    expected = "8 needs to be divisible by 3"

    with pytest.raises(ValueError, match=re.escape(expected)):
        config = ModelConfig(
            d_model=512,
            d_ff=2048,
            n_kv_heads=3,
            n_heads=8, 
            head_dim=128,
            mlp_activation="swiglu",
            vocab_size=1024,
            n_layers=2
        )


def test_causal_prefix_invariance():
    config = ModelConfig(
            d_model=512,
            d_ff=2048,
            n_kv_heads=2,
            n_heads=8, 
            head_dim=128,
            mlp_activation="swiglu",
            vocab_size=1024,
            n_layers=2
        )

    cos, sin = compute_rope_cos_sin(8, 128)


    rngs = nnx.Rngs(0)
    attn = CausalSelfAttention(config, rngs=rngs)

    t = 4
    x1 = jr.normal(jr.PRNGKey(0), shape=(4, 8, 512), dtype=jnp.float32)
    noise = jr.normal(jr.PRNGKey(1), shape=(4, 3, 512), dtype=jnp.float32)
    x2 = x1.at[:, t+1:, :].set(noise * 100)

    y1 = attn(x1, cos, sin)
    y2 = attn(x2, cos, sin)


    assert y1.shape == (4, 8, 512)
    assert jnp.allclose(y1[:, :t+1, :], y2[:, :t+1, :]), jnp.max(jnp.abs(y1[:, :t+1, :] - y2[:, :t+1, :]))
    assert not jnp.allclose(y1[:, t+1:, :], y2[:, t+1:, :]), jnp.min(jnp.abs(y1[:, t+1:, :] - y2[:, t+1:, :]))

    