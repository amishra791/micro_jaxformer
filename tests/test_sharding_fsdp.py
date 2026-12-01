from micro_jaxformer.config import MeshConfig, ModelConfig, OptimConfig, DataConfig
from micro_jaxformer.parallelism.sharding import build_mesh, ShardingRules, init_sharded, measure_state_memory
from micro_jaxformer.model.transformer import Transformer
from micro_jaxformer.optim.factory import build_optimizer
from micro_jaxformer.train import loss_fn, train_step
from micro_jaxformer.data.loader import Batch

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding, AxisType
import jax.tree as jt

from flax import nnx
import numpy as np

import pytest
import re
import tiktoken


def _build_sharded_state(
        model_config: ModelConfig, 
        optim_config: OptimConfig, 
        mesh_config: MeshConfig, 
        data_config: DataConfig = DataConfig(data_dir="tinystories")
    ):
    mesh = build_mesh(mesh_config)
    sharding_rules = ShardingRules(mesh=mesh)

    enc = tiktoken.get_encoding(data_config.tokenizer_name)
    vocab_size = enc.max_token_value + 1

    def _init_model_and_optimizer():
        rngs = nnx.Rngs(0)
        model = Transformer(model_config, rngs=rngs, sharding_rules=sharding_rules)
        optimizer = build_optimizer(model, optim_config, max_steps=1000)

        return model, optimizer

    sharded_model, sharded_optimizer = init_sharded(_init_model_and_optimizer, mesh)

    return sharded_model, sharded_optimizer, mesh


def test_smoke():
    # all unit tests in file assume that device count is 16
    # pass in JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=16"
    assert jax.device_count() == 16


class TestFSDPModelInit:

    def test_linear_fsdp_init(self):
        mesh_config = MeshConfig(dp=2, fsdp=4)
        mesh = build_mesh(mesh_config)
        sharding_rules = ShardingRules(mesh=mesh)

        def _init_linear():
            return nnx.Linear(
                64, 128, use_bias=False, rngs=nnx.Rngs(0), 
                kernel_init=sharding_rules.weight(nnx.initializers.lecun_normal(), ("embed", "mlp"))
            )

        sharded_linear = init_sharded(_init_linear, mesh)
        assert sharded_linear.kernel.value.sharding.is_equivalent_to(NamedSharding(mesh, P("fsdp", None)), ndim=2)
        assert sharded_linear.kernel.value.addressable_data(0).shape == (64 // 4, 128)


    @pytest.mark.parametrize("tie_word_embeddings", [True, False])
    @pytest.mark.parametrize("mlp_activation", ["swiglu", "relu2"])
    def test_model_fsdp_init(self, tie_word_embeddings, mlp_activation):
        mesh_config = MeshConfig(dp=2, fsdp=4)
        data_config = DataConfig(
            data_dir="tinystories"
        )
        enc = tiktoken.get_encoding(data_config.tokenizer_name)
        vocab_size = enc.max_token_value + 1
        model_config = ModelConfig(
            d_model=256,
            d_ff=768,
            n_kv_heads=4,
            n_heads=8, 
            head_dim=32,
            vocab_size=vocab_size,
            n_layers=6,
            tie_word_embeddings=tie_word_embeddings,
            mlp_activation=mlp_activation
        )
        optim_config = OptimConfig(
            lr=1e-3,
            warmup_steps=100,
            decay_steps=200,
            schedule="wsd"
        )

        sharded_model, sharded_optimizer, mesh =_build_sharded_state(model_config, optim_config, mesh_config)

        assert sharded_model.tok_emb.embedding[...].sharding.is_equivalent_to(NamedSharding(mesh, P(None, "fsdp")), ndim=2)
        assert sharded_model.blk_layers[0].attn.wq.kernel[...].sharding.is_equivalent_to(NamedSharding(mesh, P("fsdp", None)), ndim=2)
        assert sharded_model.blk_layers[0].attn.wk.kernel[...].sharding.is_equivalent_to(NamedSharding(mesh, P("fsdp", None)), ndim=2)
        assert sharded_model.blk_layers[0].attn.wv.kernel[...].sharding.is_equivalent_to(NamedSharding(mesh, P("fsdp", None)), ndim=2)
        assert sharded_model.blk_layers[0].attn.wo.kernel[...].sharding.is_equivalent_to(NamedSharding(mesh, P(None, "fsdp")), ndim=2)
        if mlp_activation == 'swiglu':
            assert sharded_model.blk_layers[0].mlp.gate.kernel[...].sharding.is_equivalent_to(NamedSharding(mesh, P("fsdp", None)), ndim=2)
        assert sharded_model.blk_layers[0].mlp.up.kernel[...].sharding.is_equivalent_to(NamedSharding(mesh, P("fsdp", None)), ndim=2)
        assert sharded_model.blk_layers[0].mlp.down.kernel[...].sharding.is_equivalent_to(NamedSharding(mesh, P(None, "fsdp")), ndim=2)
        if not tie_word_embeddings:
            assert sharded_model.lm_head.kernel[...].sharding.is_equivalent_to(NamedSharding(mesh, P("fsdp", None)), ndim=2)
        

        assert len(jt.leaves(sharded_model)) > 0
        for leaf in jt.leaves(sharded_model):
            if leaf.ndim == 1:
                assert leaf.sharding.is_equivalent_to(NamedSharding(mesh, P()), ndim=leaf.ndim)
                assert leaf.addressable_data(0).shape == leaf.shape
            elif leaf.ndim == 2:
                assert leaf.addressable_data(0).size == leaf.size / 4

        assert len(jt.leaves(sharded_optimizer)) > 0
        for leaf in jt.leaves(sharded_optimizer):
            if leaf.ndim <= 1:
                assert leaf.sharding.is_equivalent_to(NamedSharding(mesh, P()), ndim=leaf.ndim)
                assert leaf.addressable_data(0).shape == leaf.shape
            elif leaf.ndim == 2:
                assert leaf.addressable_data(0).size == leaf.size / 4

class TestFSDPMemoryReport:

    def test_memory_report(self):

        data_config = DataConfig(
            data_dir="tinystories"
        )
    
        enc = tiktoken.get_encoding(data_config.tokenizer_name)
        vocab_size = enc.max_token_value + 1

        model_config = ModelConfig(
            d_model=256,
            d_ff=768,
            n_kv_heads=4,
            n_heads=8, 
            head_dim=32,
            vocab_size=vocab_size,
            n_layers=6,
        )
        optim_config = OptimConfig(
            lr=1e-3,
            warmup_steps=100,
            decay_steps=200,
            schedule="wsd"
        )

        reports = dict()
        for name, mesh_config in [
            ('dp', MeshConfig(dp=8, fsdp=1)),
            ('hybrid', MeshConfig(dp=2, fsdp=4)),
            ('fsdp', MeshConfig(dp=1, fsdp=8)),
        ]:
            sharded_model, sharded_optimizer, mesh =_build_sharded_state(model_config, optim_config, mesh_config)
            memory_report = measure_state_memory(sharded_model, sharded_optimizer)
            reports[name] = memory_report

        
        assert reports['dp'].logical_unique_bytes == reports['hybrid'].logical_unique_bytes == reports['fsdp'].logical_unique_bytes


class TestFSDPParity:

    def test_parity(self):
        data_config = DataConfig(
            data_dir="tinystories"
        )
    
        enc = tiktoken.get_encoding(data_config.tokenizer_name)
        vocab_size = enc.max_token_value + 1

        model_config = ModelConfig(
            d_model=256,
            d_ff=768,
            n_kv_heads=4,
            n_heads=8, 
            head_dim=32,
            vocab_size=vocab_size,
            n_layers=6,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
        )
        optim_config = OptimConfig(
            lr=1e-3,
            warmup_steps=100,
            decay_steps=200,
            schedule="wsd"
        )

        mesh_cfg_1 = MeshConfig(dp=1, fsdp=1)
        mesh_cfg_fsdp = MeshConfig(dp=2, fsdp=4)

        model_1, optimizer_1, mesh_1 =_build_sharded_state(model_config, optim_config, mesh_cfg_1)
        model_fsdp, optimizer_fsdp, mesh_fsdp =_build_sharded_state(model_config, optim_config, mesh_cfg_fsdp)

        # copy over model_1 weights to model_fsdp
        model_1_leaves = jt.leaves(nnx.state(model_1))
        model_fsdp_named_shardings, model_fsdp_named_shardings_treedef = jt.flatten(
            nnx.get_named_sharding(nnx.state(model_fsdp), mesh_fsdp)
        )
        sharded_leaves = [
            jax.device_put(np.asarray(a), ns) for a, ns in zip(model_1_leaves, model_fsdp_named_shardings, strict=True)
        ]
        nnx.update(model_fsdp, jt.unflatten(model_fsdp_named_shardings_treedef, sharded_leaves))

        batch = Batch(tokens=jnp.ones((16, 32), dtype=jnp.int32), targets=jnp.ones((16, 32), dtype=jnp.int32))
        loss_1, grads_1 = nnx.jit(nnx.value_and_grad(loss_fn))(model_1, batch)
        loss_fsdp, grads_fsdp = nnx.jit(nnx.value_and_grad(loss_fn))(model_fsdp, batch)

        # check grads
        assert len(jt.leaves_with_path(grads_1)) > 0
        for (path, grad_1), (_, grad_fsdp) in zip(
            jt.leaves_with_path(grads_1),
            jt.leaves_with_path(grads_fsdp),
            strict=True
        ):
            assert isinstance(grad_1, jax.Array)
            np.testing.assert_allclose(
                np.asarray(grad_1), np.asarray(grad_fsdp),
                rtol=1e-5, atol=1e-5,
                err_msg=f"Grad discrepancy at {path}"
            )

        # run 3 train_steps and check model/optimizer parity
        for i in range(3):
            loss_1 = train_step(model_1, optimizer_1, batch)
            loss_fsdp = train_step(model_fsdp, optimizer_fsdp, batch)
    
            np.testing.assert_allclose(
                np.asarray(loss_1), 
                np.asarray(loss_fsdp), 
                rtol=1e-5, atol=1e-5,
                err_msg=f"Losses differ at step {i}"
            )

        for (path, leaf_1), (_, leaf_fsdp) in zip(
            jt.leaves_with_path(model_1),
            jt.leaves_with_path(model_fsdp),
        ):
            np.testing.assert_allclose(
                np.asarray(leaf_1), 
                np.asarray(leaf_fsdp),
                rtol=1e-5, atol=1e-5,
                err_msg=f"Model discrepancy at {path}"
            )
                
    
        for (path, leaf_1), (_, leaf_fsdp) in zip(
            jt.leaves_with_path(optimizer_1),
            jt.leaves_with_path(optimizer_fsdp),
        ):
            np.testing.assert_allclose(
                np.asarray(leaf_1), 
                np.asarray(leaf_fsdp), 
                rtol=1e-5, atol=1e-5,
                err_msg=f"Optimizer discrepancy at {path}"
            )
