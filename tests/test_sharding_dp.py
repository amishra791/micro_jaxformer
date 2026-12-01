from micro_jaxformer.config import MeshConfig, ModelConfig, OptimConfig
from micro_jaxformer.parallelism.sharding import build_mesh, shard_batch, batch_sharding, replicate_state, replicated_sharding, measure_state_memory
from micro_jaxformer.data.loader import Batch
from micro_jaxformer.optim.factory import build_optimizer
from micro_jaxformer.model.transformer import Transformer
from micro_jaxformer.train import loss_fn, train_step

import jax
import jax.numpy as jnp
import jax.tree as jt

from flax import nnx

import numpy as np

import re
import pytest


def test_smoke():
    # all unit tests in file assume that device count is 8
    # pass in JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=8"
    assert jax.device_count() == 8

@pytest.mark.parametrize("dp", [
    (0),
    (-2),
])
def test_mesh_config_invalid_dp(dp):
    expected = f"Invalid dp config: {dp}"
    with pytest.raises(ValueError, match=re.escape(expected)):
        _ = MeshConfig(dp=dp)

def test_build_mesh_all_devices():
    cfg = MeshConfig(dp=-1)

    mesh = build_mesh(cfg)
    assert mesh.shape == {'dp': jax.device_count()}

def test_build_mesh_dp_greater_than_devices():
    cfg = MeshConfig(dp=10)

    expected = f"Config dp: 10 can't be greater than the number of devices: 8"
    with pytest.raises(ValueError, match=re.escape(expected)):
        _ = build_mesh(cfg)

def test_shard_batch_invalid_dp():
    cfg = MeshConfig(dp=3)
    mesh = build_mesh(cfg, jax.devices())
    batch = Batch(tokens=jnp.ones((4, 32)), targets=jnp.ones((4, 32)))

    expected = f"batch size 4 should be divisible by 3"
    with pytest.raises(ValueError, match=re.escape(expected)):
        shard_batch(batch, mesh)

def test_shard_batch():
    cfg = MeshConfig(dp=8)
    mesh = build_mesh(cfg, jax.devices())
    batch = Batch(tokens=jnp.ones((16, 32)), targets=jnp.ones((16, 32)))

    sharded_batch = shard_batch(batch, mesh)
    assert len(sharded_batch.tokens.addressable_shards) == 8
    assert sharded_batch.tokens.sharding.is_equivalent_to(batch_sharding(mesh), sharded_batch.tokens.ndim)
    assert len(sharded_batch.targets.addressable_shards) == 8
    assert sharded_batch.targets.sharding.is_equivalent_to(batch_sharding(mesh), sharded_batch.targets.ndim)


def test_replicate_state():
    cfg = MeshConfig(dp=8)
    mesh = build_mesh(cfg, jax.devices())

    model_config = ModelConfig(
        d_model=64,
        d_ff=128,
        n_kv_heads=4,
        n_heads=8, 
        head_dim=16,
        vocab_size=4096,
        n_layers=2,
    )
    rngs = nnx.Rngs(0)
    model = Transformer(model_config, rngs=rngs)

    optim_config = OptimConfig(
        lr=1e-3,
        warmup_steps=100,
        decay_steps=200,
        schedule="wsd"
    )
    optimizer = build_optimizer(model, optim_config, max_steps=100)

    replicate_state(model, mesh)
    replicate_state(optimizer, mesh)

    assert len(jt.leaves(nnx.state(model))) > 0
    for leaf in jt.leaves(nnx.state(model)):
        assert len(leaf.addressable_shards) == 8
        assert leaf.sharding.is_equivalent_to(replicated_sharding(mesh), leaf.ndim)

    assert len(jt.leaves(nnx.state(optimizer))) > 0
    for leaf in jt.leaves(nnx.state(optimizer)):
        assert len(leaf.addressable_shards) == 8
        assert leaf.sharding.is_equivalent_to(replicated_sharding(mesh), leaf.ndim)



def test_measure_state_memory_single_device():
    cfg = MeshConfig(dp=1)
    mesh = build_mesh(cfg, jax.devices())

    model_config = ModelConfig(
        d_model=64,
        d_ff=128,
        n_kv_heads=4,
        n_heads=8, 
        head_dim=16,
        vocab_size=4096,
        n_layers=2,
    )
    rngs = nnx.Rngs(0)
    model = Transformer(model_config, rngs=rngs)

    optim_config = OptimConfig(
        lr=1e-3,
        warmup_steps=100,
        decay_steps=200,
        schedule="wsd"
    )
    optimizer = build_optimizer(model, optim_config, max_steps=100)
    replicate_state(model, mesh)
    replicate_state(optimizer, mesh)

    memory_report = measure_state_memory(model, optimizer)

    assert memory_report.per_device_bytes == memory_report.logical_unique_bytes == memory_report.cluster_total_bytes
    assert memory_report.redundant_bytes == 0
    assert memory_report.waste_fraction == 0

def test_measure_state_memory_multiple_devices():
    cfg = MeshConfig(dp=8)
    mesh = build_mesh(cfg, jax.devices())

    model_config = ModelConfig(
        d_model=64,
        d_ff=128,
        n_kv_heads=4,
        n_heads=8, 
        head_dim=16,
        vocab_size=4096,
        n_layers=2,
    )
    rngs = nnx.Rngs(0)
    model = Transformer(model_config, rngs=rngs)

    optim_config = OptimConfig(
        lr=1e-3,
        warmup_steps=100,
        decay_steps=200,
        schedule="wsd"
    )
    optimizer = build_optimizer(model, optim_config, max_steps=100)
    replicate_state(model, mesh)
    replicate_state(optimizer, mesh)

    memory_report = measure_state_memory(model, optimizer)

    assert memory_report.per_device_bytes == memory_report.logical_unique_bytes
    assert memory_report.logical_unique_bytes * 8 == memory_report.cluster_total_bytes
    assert memory_report.waste_fraction == pytest.approx(7.0 / 8)


def test_single_multiple_device_parity():
    single_device_mesh = build_mesh(MeshConfig(dp=1), jax.devices())
    multiple_device_mesh = build_mesh(MeshConfig(dp=8), jax.devices())

    model_config = ModelConfig(
        d_model=64,
        d_ff=128,
        n_kv_heads=4,
        n_heads=8, 
        head_dim=16,
        vocab_size=4096,
        n_layers=2,
        dtype=jnp.float32,
        param_dtype=jnp.float32
    )
    rngs = nnx.Rngs(0)
    single_device_model = Transformer(model_config, rngs=rngs)
    multiple_device_model = Transformer(model_config, rngs=rngs)

    cloned_state = jt.map(
        lambda x: jnp.array(x, copy=True) if isinstance(x, jax.Array) else x, 
        nnx.state(single_device_model)
    )
    nnx.update(multiple_device_model, cloned_state)

    optim_config = OptimConfig(
        lr=1e-3,
        warmup_steps=100,
        decay_steps=200,
        schedule="wsd"
    )
    single_device_optimizer = build_optimizer(single_device_model, optim_config, max_steps=100)
    multiple_device_optimizer = build_optimizer(multiple_device_model, optim_config, max_steps=100)

    replicate_state(single_device_model, single_device_mesh)
    replicate_state(single_device_optimizer, single_device_mesh)
    replicate_state(multiple_device_model, multiple_device_mesh)
    replicate_state(multiple_device_optimizer, multiple_device_mesh)

    batch = Batch(tokens=jnp.ones((16, 32), dtype=jnp.int32), targets=jnp.ones((16, 32), dtype=jnp.int32))

    single_device_loss, single_device_grads = nnx.jit(nnx.value_and_grad(loss_fn))(single_device_model, batch)
    multiple_device_loss, multiple_device_grads = nnx.jit(nnx.value_and_grad(loss_fn))(multiple_device_model, batch)

    # check grads
    for (path, single_leaf), (_, multiple_leaf) in zip(
        jt.leaves_with_path(single_device_grads),
        jt.leaves_with_path(multiple_device_grads),
    ):
        if isinstance(single_leaf, jax.Array):
             np.testing.assert_allclose(
                np.asarray(single_leaf), 
                np.asarray(multiple_leaf), 
                err_msg=f"Grad discrepancy at {path}"
            )

    # run 3 train_steps and check model/optimizer parity
    for i in range(3):
        single_train_loss = train_step(single_device_model, single_device_optimizer, batch)
        multiple_train_loss = train_step(multiple_device_model, multiple_device_optimizer, batch)

        np.testing.assert_allclose(
            np.asarray(single_train_loss), 
            np.asarray(multiple_train_loss), 
            err_msg=f"Losses differ at step {i}"
        )

    for (path, single_leaf), (_, multiple_leaf) in zip(
        jt.leaves_with_path(single_device_model),
        jt.leaves_with_path(multiple_device_model),
    ):
        if isinstance(single_leaf, jax.Array):
            np.testing.assert_allclose(
                np.asarray(single_leaf), 
                np.asarray(multiple_leaf), 
                err_msg=f"Model discrepancy at {path}"
            )

    for (path, single_leaf), (_, multiple_leaf) in zip(
        jt.leaves_with_path(single_device_optimizer),
        jt.leaves_with_path(multiple_device_optimizer),
    ):
        if isinstance(single_leaf, jax.Array):
            np.testing.assert_allclose(
                np.asarray(single_leaf), 
                np.asarray(multiple_leaf), 
                err_msg=f"Optimizer discrepancy at {path}"
            )

    