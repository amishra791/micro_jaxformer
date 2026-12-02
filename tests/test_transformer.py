from micro_jaxformer.config import ModelConfig
from micro_jaxformer.model.transformer import Transformer, get_param_count, get_rms_norm_count, get_attention_count, get_mlp_count, get_block_count

import jax.random as jr
import jax.numpy as jnp
import jax.tree as jt

from flax import nnx

import pytest
from dataclasses import replace


def _build_abstract_model(cfg):
    return nnx.eval_shape(lambda: Transformer(cfg, rngs=nnx.Rngs(0)))

def _count_actual_params(module):
    params = nnx.state(module, nnx.Param)
    return sum(leaf.size for leaf in jt.leaves(params))


class TestParameterCount:

    @pytest.fixture
    def base_cfg(self):
        return ModelConfig(
            d_model=64,
            d_ff=128,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            vocab_size=256,
            n_layers=3,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            mlp_activation="swiglu",
            norm_style="pre",
            qk_norm=True,
            qk_norm_style="per_head",
            tie_word_embeddings=False,
        )

    @pytest.mark.parametrize("mlp_activation", ["swiglu", "relu2"])
    @pytest.mark.parametrize("norm_style", ["pre", "peri"])
    @pytest.mark.parametrize("qk_norm_style", ["per_head", "full"])
    @pytest.mark.parametrize("qk_norm", [True, False])
    @pytest.mark.parametrize("tie_word_embeddings", [True, False])
    def test_dense_param_count(
        self,
        base_cfg,
        mlp_activation,
        norm_style,
        qk_norm_style,
        qk_norm,
        tie_word_embeddings,
    ):
        cfg = replace(
            base_cfg,
            mlp_activation=mlp_activation,
            norm_style=norm_style,
            qk_norm_style=qk_norm_style,
            qk_norm=qk_norm,
            tie_word_embeddings=tie_word_embeddings,
        )

        model = _build_abstract_model(cfg)
        expected = _count_actual_params(model)
        assert get_param_count(cfg) == expected

    @pytest.mark.parametrize("mlp_activation", ["swiglu", "relu2"])
    @pytest.mark.parametrize("norm_style", ["pre", "peri"])
    @pytest.mark.parametrize("n_dense_prefix_layers", [0, 1, 3])
    @pytest.mark.parametrize("n_shared_experts", [0, 2])
    @pytest.mark.parametrize("balance_mode", ["aux_loss", "aux_loss_free"])
    def test_moe_param_count(
        self,
        base_cfg,
        mlp_activation,
        norm_style,
        n_dense_prefix_layers,
        n_shared_experts,
        balance_mode,
    ):
        cfg = replace(
            base_cfg,
            mlp_activation=mlp_activation,
            norm_style=norm_style,
            n_experts=8,
            d_expert=64,
            top_k=2,
            n_dense_prefix_layers=n_dense_prefix_layers,
            n_shared_experts=n_shared_experts,
            balance_mode=balance_mode,
        )

        model = _build_abstract_model(cfg)
        expected = _count_actual_params(model)
        assert get_param_count(cfg) == expected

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
