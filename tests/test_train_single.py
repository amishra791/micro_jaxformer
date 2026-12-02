from micro_jaxformer.config import ModelConfig, OptimConfig
from micro_jaxformer.model.transformer import Transformer
from micro_jaxformer.optim.factory import build_optimizer, build_lr_schedule
from micro_jaxformer.eval.intrinsic import cross_entropy_loss
from micro_jaxformer.train.utils import generate

from flax import nnx

import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree as jt

import pytest

def test_ce_loss_dtype_fp32():
    logits = jnp.zeros((2, 8, 128))
    targets = jr.randint(jr.key(0), (2, 8), minval=0, maxval=128, dtype=jnp.int32)
    loss = cross_entropy_loss(logits, targets)
    assert loss.dtype == jnp.float32

def test_zero_logits_loss_logV():
    logits = jnp.zeros((2, 8, 128))
    targets = jr.randint(jr.key(0), (2, 8), minval=0, maxval=128, dtype=jnp.int32)
    loss = cross_entropy_loss(logits, targets)
    assert loss == jnp.log(128), jnp.abs(loss - jnp.log(128))

def test_generate_outputs_correct_shape():

    model_config = ModelConfig(
            d_model=64,
            d_ff=128,
            n_kv_heads=2,
            n_heads=4, 
            head_dim=16,
            vocab_size=64,
            n_layers=1,
            tie_word_embeddings=False,
        )
    rngs = nnx.Rngs(0)
    model = Transformer(model_config, rngs=rngs)

    prompt_tokens = jnp.array((
        [1, 2],
        [10, 11],
    ))
    sample_rng = jr.key(1)
    out = generate(
        model, 
        prompt_tokens, 
        max_new_tokens=8,
        rng=sample_rng
    )

    b, s0 = prompt_tokens.shape
    assert out.shape == (b, s0 + 8), out.shape

def test_generate_zero_temperature_deterministic():

    model_config = ModelConfig(
            d_model=64,
            d_ff=128,
            n_kv_heads=2,
            n_heads=4, 
            head_dim=16,
            vocab_size=64,
            n_layers=1,
            tie_word_embeddings=False,
        )
    rngs = nnx.Rngs(0)
    model = Transformer(model_config, rngs=rngs)

    prompt_tokens = jnp.array((
        [1, 2],
        [10, 11],
    ))
    sample_rng_1 = jr.key(1)
    out_1 = generate(
        model, 
        prompt_tokens, 
        max_new_tokens=8,
        rng=sample_rng_1,
        temperature=0.0,
    )
    sample_rng_2 = jr.key(2)
    out_2 = generate(
        model, 
        prompt_tokens, 
        max_new_tokens=8,
        rng=sample_rng_2,
        temperature=0.0,
    )

    assert jnp.allclose(out_1, out_2), jnp.max(jnp.abs(out_1 - out_2))

def test_generate_temp1_top1_deterministic():

    model_config = ModelConfig(
            d_model=64,
            d_ff=128,
            n_kv_heads=2,
            n_heads=4, 
            head_dim=16,
            vocab_size=64,
            n_layers=1,
            tie_word_embeddings=False,
        )
    rngs = nnx.Rngs(0)
    model = Transformer(model_config, rngs=rngs)

    prompt_tokens = jnp.array((
        [1, 2],
        [10, 11],
    ))
    sample_rng_1 = jr.key(1)
    out_deterministic = generate(
        model, 
        prompt_tokens, 
        max_new_tokens=8,
        rng=sample_rng_1,
        temperature=0.0,
    )
    sample_rng_2 = jr.key(2)
    out_temp1_top1 = generate(
        model, 
        prompt_tokens, 
        max_new_tokens=8,
        rng=sample_rng_2,
        temperature=1.0,
        top_k=1
    )

    assert jnp.allclose(out_deterministic, out_temp1_top1), jnp.max(jnp.abs(out_deterministic - out_temp1_top1))

@pytest.mark.parametrize("t, expected_lr", [
    (0, 0),
    (20, 3e-3),
    (100, 3e-4)
])
def test_wsd_schedule(t, expected_lr):

    optim_config = OptimConfig(
        lr=3e-3,
        schedule="wsd",
        warmup_steps=20,
        decay_steps=80,
        min_lr=3e-4
    )
    max_steps = 100

    lr_schedule = build_lr_schedule(optim_config, max_steps)

    actual_lr = lr_schedule(t)
    assert actual_lr == expected_lr, f"expected lr: {expected_lr}, actual lr: {actual_lr}"


def test_1d_rmsnorm_gets_zero_weight_decay():
    model_config = ModelConfig(
                d_model=64,
                d_ff=128,
                n_kv_heads=2,
                n_heads=4, 
                head_dim=16,
                vocab_size=64,
                n_layers=1,
                tie_word_embeddings=False,
            )
    rngs = nnx.Rngs(0)
    model = Transformer(model_config, rngs=rngs)

    lr, wd = 1e-2, 0.1
    opt = build_optimizer(
        model,
        OptimConfig(
            lr=lr, weight_decay=wd, schedule="wsd", grad_clip_norm=None
        ),
        max_steps=100
    )

    before = jt.map(jnp.copy, nnx.state(model, nnx.Param))
    zero_grads = jt.map(jnp.zeros_like, nnx.state(model, nnx.Param))

    opt.update(model, zero_grads)
    after = nnx.state(model, nnx.Param)


    def check_param_leaves(path, old: jax.Array, new: jax.Array):
        if old.ndim == 1:
            assert jnp.allclose(old, new), f"1D params decayed at {path}"
        else:
            assert jnp.allclose(new, (1 - lr * wd) * old, rtol=1e-6), f"2d mismatch at {path}"

    assert jt.structure(before) == jt.structure(after) and len(jt.leaves(before)) > 0
    jt.map_with_path(check_param_leaves, before, after)
