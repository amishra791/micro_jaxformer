from micro_jaxformer.config import ModelConfig, OptimConfig, MeshConfig, DataConfig
from micro_jaxformer.model.moe import TopKRouter, MoELayer, BlockAux, compute_load_balancing_loss, compute_router_z_loss
from micro_jaxformer.model.mlp import DenseMLP
from micro_jaxformer.parallelism.expert_dispatch import padded_token_choice_ffn, dropless_token_choice_ffn
from micro_jaxformer.parallelism.sharding import ShardingRules, build_mesh, init_sharded
from micro_jaxformer.optim.factory import build_optimizer
from micro_jaxformer.model.transformer import Transformer
from micro_jaxformer.train_moe import train_step, generate
from micro_jaxformer.eval.intrinsic import loss_fn_with_aux
from micro_jaxformer.data.loader import Batch
from micro_jaxformer.eval.intrinsic import compute_moe_telemetry

import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree as jt
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding

from flax import nnx
import numpy as np

import pytest
import tiktoken
import re
from dataclasses import dataclass, replace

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
    # all unit tests in file assume that device count is 16, to test 4D parallelism
    # pass in JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=16"
    assert jax.device_count() == 16

class TestMoEModelConfig:

    def test_default_use_dense(self):
        model_config = ModelConfig(
            d_model=256,
            d_ff=768,
            n_kv_heads=4,
            n_heads=8, 
            head_dim=32,
            vocab_size=4096,
            n_layers=6,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
        )
        assert model_config.n_experts == 0

    def test_n_experts_ep_not_devisible(self):
        n_experts = 5
        model_config = ModelConfig(
            d_model=256,
            d_ff=768,
            n_kv_heads=4,
            n_heads=8, 
            head_dim=32,
            vocab_size=4096,
            n_layers=6,
            n_experts=n_experts,
            d_expert=768,
            top_k=2, 
            n_dense_prefix_layers=3,
            capacity_factor=1.0,
            param_dtype=jnp.float32, 
            dtype=jnp.float32
        )
        mesh_config = MeshConfig(dp=1, fsdp=1, tp=1, ep=2)
        mesh = build_mesh(mesh_config)
        sharding_rules = ShardingRules(mesh=mesh)
        assert sharding_rules.mesh is not None
        assert sharding_rules.axis_size("ep") == 2


        expected = f"Number of experts: 5 needs to be divisible by the EP axis size: 2"
        with jax.set_mesh(mesh):
            with pytest.raises(ValueError, match=re.escape(expected)):
                rngs = nnx.Rngs(0)
                _ = MoELayer(model_config, rngs=rngs, sharding_rules=sharding_rules)


class TestTopKRouter:

    def test_router_fp32_outputs(self):
        model_config = ModelConfig(
            d_model=256,
            d_ff=768,
            n_kv_heads=4,
            n_heads=8, 
            head_dim=32,
            vocab_size=4096,
            n_layers=6,
            dtype=jnp.bfloat16,
            param_dtype=jnp.float32,
            n_experts=8,
            top_k=2
        )
        x = jr.normal(jr.key(0), (4, 16, 256), dtype=jnp.bfloat16)

        router = TopKRouter(model_config, rngs=nnx.Rngs(0))
        top_k_weights, _, _, _ = router(x)

        assert top_k_weights.dtype == jnp.float32

    @pytest.mark.parametrize("gate_score_fn", ["sigmoid", "softmax"])
    def test_norm_topk(self, gate_score_fn):
        model_config = ModelConfig(
            d_model=256,
            d_ff=768,
            n_kv_heads=4,
            n_heads=8, 
            head_dim=32,
            vocab_size=4096,
            n_layers=6,
            dtype=jnp.bfloat16,
            param_dtype=jnp.float32,
            n_experts=8,
            top_k=2,
            gate_score_fn=gate_score_fn,
            norm_topk_prob=True
        )
        x = jr.normal(jr.key(0), (4, 16, 256), dtype=jnp.bfloat16)

        router = TopKRouter(model_config, rngs=nnx.Rngs(0))
        top_k_weights, _, _, _ = router(x)

        assert jnp.allclose(jnp.sum(top_k_weights, axis=-1), 1.0)

class TestMoELoss:

    def test_compute_load_balancing_loss_uniform_returns_one(self):
        B = 2
        S = 16
        E = 8
        K = 2
        probs = jnp.full((B, S, E), 1.0/E, dtype=jnp.float32)
        expert_counts = jnp.full((E,), B * S * K // E, dtype=jnp.float32)
        load_balancing_loss = compute_load_balancing_loss(probs, expert_counts)
        assert jnp.allclose(load_balancing_loss, 1.0)

    def test_compute_load_balancing_loss_one_expert_returns_E(self):
        B = 2
        S = 16
        E = 8
        K = 2

        probs = jnp.zeros((B, S, E), dtype=jnp.float32)
        probs = probs.at[:, :, 0].set(1.0)
        expert_counts = jnp.zeros((E,), dtype=jnp.float32)
        expert_counts = expert_counts.at[0].set(B * S * K)
        load_balancing_loss = compute_load_balancing_loss(probs, expert_counts)
        assert jnp.allclose(load_balancing_loss, E)

    def test_z_loss_zero_logits(self):
        B = 2
        S = 16
        E = 8

        logits = jnp.zeros((B, S, E), dtype=jnp.float32)
        z_loss = compute_router_z_loss(logits)
        assert jnp.allclose(z_loss, jnp.square(jnp.log(E)))

        logits_shift_10 = 10 + logits
        z_loss_shift_10 = compute_router_z_loss(logits_shift_10)
        assert jnp.allclose(z_loss_shift_10, jnp.square(10 + jnp.log(E)))

    def test_moe_telemetry_uniform_experts(self):
        B = 2
        S = 16
        E = 8
        K = 2

        aux = BlockAux(
            expert_counts=jnp.full((1, E), B * S * K // E, dtype=jnp.float32),
            dropped_frac=jnp.zeros((1,)),
            aux_loss=jnp.zeros((1,)),
            z_loss=jnp.zeros((1,))
        )
        moe_telemetry = compute_moe_telemetry(aux, 0)

        assert jnp.allclose(moe_telemetry.load_entropy, 1.0)
        assert jnp.allclose(moe_telemetry.max_vio, 0.0)

    def test_moe_telemetry_one_expert(self):
        B = 2
        S = 16
        E = 8
        K = 2

        expert_counts = jnp.zeros((E,), dtype=jnp.float32)
        expert_counts = expert_counts.at[0].set(B * S * K).reshape(1, E)
        aux = BlockAux(
            expert_counts=expert_counts,
            dropped_frac=jnp.zeros((1,)),
            aux_loss=jnp.zeros((1,)),
            z_loss=jnp.zeros((1,))
        )
        moe_telemetry = compute_moe_telemetry(aux, 0)

        assert jnp.allclose(moe_telemetry.load_entropy, 0.0)
        assert jnp.allclose(moe_telemetry.max_vio, E - 1)

class TestMoELayer:

    @pytest.mark.parametrize("gate_score_fn", ["sigmoid", "softmax"])
    @pytest.mark.parametrize("mlp_activation", ["swiglu", "relu2"])
    def test_dense_mlp_equivalence(self, gate_score_fn, mlp_activation):
        model_config = ModelConfig(
            d_model=256,
            d_ff=768,
            n_kv_heads=4,
            n_heads=8, 
            head_dim=32,
            vocab_size=4096,
            n_layers=6,
            dtype=jnp.float32,
            param_dtype=jnp.float32,
            n_experts=1,
            top_k=1,
            d_expert=768,
            norm_topk_prob=True,
            n_shared_experts=0,
            capacity_factor=1.0,
            gate_score_fn=gate_score_fn,
            mlp_activation=mlp_activation
        )
        mlp_rngs = nnx.Rngs(0)
        mlp = DenseMLP(model_config, rngs=mlp_rngs)
        moe_rngs = nnx.Rngs(0)
        moe = MoELayer(model_config, rngs=moe_rngs)

        moe.w_up[...] = mlp.up.kernel[...][None, ...]
        moe.w_down[...] = mlp.down.kernel[...][None, ...]
        if model_config.mlp_activation == "swiglu":
            moe.w_gate[...] = mlp.gate.kernel[...][None, ...]

        x = jr.normal(jr.key(0), (4, 16, 256), dtype=jnp.float32)

        mlp_out = mlp(x)
        moe_out, aux = moe(x)

        np.testing.assert_allclose(
            mlp_out,
            moe_out,
            rtol=1e-6,
            atol=1e-6,
        )

    @pytest.mark.parametrize("mlp_activation", ["swiglu", "relu2"])
    def test_capacity_overflow_padded(self, mlp_activation):
        top_k_indices = jnp.zeros((2, 8, 1), dtype=jnp.int32)
        top_k_weights = jnp.ones((2, 8, 1), dtype=jnp.float32)

        x = jr.normal(jr.key(0), (2, 8, 256), dtype=jnp.float32)
        w_up = jr.normal(jr.key(1), (4, 256, 256), dtype=jnp.float32)
        if mlp_activation == "swiglu":
            w_gate = jr.normal(jr.key(2), (4, 256, 256), dtype=jnp.float32)
        else:
            w_gate = None
        w_down = jr.normal(jr.key(3), (4, 256, 256), dtype=jnp.float32)

        out, expert_counts, dropped_frac = padded_token_choice_ffn(
            x, top_k_indices, top_k_weights,
            w_up=w_up, w_down=w_down, w_gate=w_gate,
            mlp_activation=mlp_activation,
            n_experts=4,
            capacity_factor=0.5,
            sharding_rules=ShardingRules(None)
        )

        assert jnp.allclose(expert_counts, jnp.array([16, 0, 0, 0]))
        assert jnp.allclose(dropped_frac, jnp.array(14.0 / 16))
        assert jnp.allclose(out[:, 1:, :], 0.0)

    @pytest.mark.parametrize("mlp_activation", ["swiglu", "relu2"])
    def test_dropless_extreme_imbalance(self, mlp_activation):
        top_k_indices = jnp.zeros((2, 8, 1), dtype=jnp.int32)
        top_k_weights = jnp.ones((2, 8, 1), dtype=jnp.float32)

        x = jr.normal(jr.key(0), (2, 8, 256), dtype=jnp.float32)
        w_up = jr.normal(jr.key(1), (4, 256, 256), dtype=jnp.float32)
        if mlp_activation == "swiglu":
            w_gate = jr.normal(jr.key(2), (4, 256, 256), dtype=jnp.float32)
        else:
            w_gate = None
        w_down = jr.normal(jr.key(3), (4, 256, 256), dtype=jnp.float32)

        out, expert_counts, dropped_frac = dropless_token_choice_ffn(
            x, top_k_indices, top_k_weights,
            w_up=w_up, w_down=w_down, w_gate=w_gate,
            mlp_activation=mlp_activation,
            n_experts=4,
            sharding_rules=ShardingRules(None)
        )

        assert jnp.allclose(expert_counts, jnp.array([16, 0, 0, 0]))
        assert jnp.allclose(dropped_frac, jnp.array(0.0))
        assert jnp.all(jnp.linalg.norm(out, axis=-1) > 0)

class TestMoE:

    def test_causality(self):
        config = ModelConfig(
            d_model=512,
            d_ff=2048,
            n_kv_heads=2,
            n_heads=8, 
            head_dim=128,
            vocab_size=4096,
            n_layers=2,
            n_experts=8,
            d_expert=2048,
            top_k=2, 
            capacity_factor=0.5,
            param_dtype=jnp.float32, 
            dtype=jnp.float32
        )
        
        rngs = nnx.Rngs(0)
        xfrmr = Transformer(config, rngs=rngs)
    
        t = 4
        x1 = jr.randint(jr.PRNGKey(0), shape=(2, 16), minval=0, maxval=4096)
        noise = jr.randint(jr.PRNGKey(1), shape=(2, 11), minval=0, maxval=4096)
        x2 = x1.at[:, t+1:].set(noise)
    
        y1, aux1 = xfrmr(x1, return_aux=True)
        y2, aux2 = xfrmr(x2, return_aux=True)

        assert jnp.all(aux1.dropped_frac > 0.0)
        np.testing.assert_allclose(
            y1[:, :t+1, :],
            y2[:, :t+1, :],
            rtol=1e-6,
            atol=1e-6,
        )
        assert not np.allclose(
            y1[:, t+1:, :],
            y2[:, t+1:, :],
            rtol=1e-6,
            atol=1e-6,
        )

    def test_dense_prefix_layers(self):
        config = ModelConfig(
            d_model=512,
            d_ff=2048,
            n_kv_heads=2,
            n_heads=8, 
            head_dim=128,
            vocab_size=4096,
            n_layers=8,
            n_experts=8,
            d_expert=2048,
            top_k=2, 
            n_dense_prefix_layers=3,
            capacity_factor=0.5,
            param_dtype=jnp.float32, 
            dtype=jnp.float32
        )
        
        rngs = nnx.Rngs(0)
        xfrmr = Transformer(config, rngs=rngs)

        x = jr.randint(jr.PRNGKey(0), shape=(2, 16), minval=0, maxval=4096)
        y, aux = xfrmr(x, return_aux=True)

        assert aux.expert_counts.shape == (8, 8)
        assert aux.dropped_frac.shape == (8,)

        # dense prefix layers should not set aux
        assert jnp.all(aux.expert_counts[:3] == 0.0)
        assert jnp.all(aux.dropped_frac[:3] == 0.0)

    @pytest.mark.parametrize("balance_mode", ["aux_loss", "aux_loss_free"])
    @pytest.mark.parametrize("capacity_factor", [1.25, 0.5])
    def test_sharded_moe_parity_single_device(self, capacity_factor, balance_mode):
        data_config = DataConfig(
            data_dir="tinystories"
        )
    
        enc = tiktoken.get_encoding(data_config.tokenizer_name)
        vocab_size = enc.max_token_value + 1
        vocab_size = vocab_size if vocab_size % 2 == 0 else vocab_size + 1

        model_config = ModelConfig(
            d_model=256,
            d_ff=768,
            n_kv_heads=4,
            n_heads=8, 
            head_dim=32,
            vocab_size=vocab_size,
            n_layers=6,
            n_experts=8,
            d_expert=768,
            top_k=2, 
            n_dense_prefix_layers=3,
            capacity_factor=capacity_factor,
            balance_mode=balance_mode,
            param_dtype=jnp.float32, 
            dtype=jnp.float32
        )
        optim_config = OptimConfig(
            lr=1e-3,
            warmup_steps=100,
            decay_steps=200,
            schedule="wsd"
        )

        mesh_cfg_1 = MeshConfig(dp=1, fsdp=1, tp=1)
        mesh_cfg_tp = MeshConfig(dp=2, fsdp=2, tp=2, ep=2)

        model_1, optimizer_1, mesh_1 =_build_sharded_state(model_config, optim_config, mesh_cfg_1)
        model_tp, optimizer_tp, mesh_tp = _build_sharded_state(model_config, optim_config, mesh_cfg_tp)

        assert model_tp.blk_layers[3].mlp.w_up[...].sharding.is_equivalent_to(NamedSharding(mesh_tp, P("ep", "fsdp", "tp")), ndim=3)
        assert model_tp.blk_layers[3].mlp.w_up[...].addressable_data(0).shape == (8 // 2, 256 // 2, 768 // 2)
        assert model_tp.blk_layers[3].mlp.w_down[...].sharding.is_equivalent_to(NamedSharding(mesh_tp, P("ep", "tp", "fsdp")), ndim=3)
        assert model_tp.blk_layers[3].mlp.w_down[...].addressable_data(0).shape == (8 // 2, 768 // 2, 256 // 2)

        pure_weights = jt.map(
            lambda x: jax.device_put(jax.device_get(x), jax.devices()[0]),
            nnx.state(model_tp, nnx.Param).to_pure_dict()
        )
        nnx.update(model_1, pure_weights)

        batch = Batch(tokens=jnp.ones((16, 32), dtype=jnp.int32), targets=jnp.ones((16, 32), dtype=jnp.int32))
        (total_loss_1, (ce_loss_1, aux_1)), grads_1 = nnx.jit(nnx.value_and_grad(loss_fn_with_aux, has_aux=True))(model_1, batch)
        (total_loss_tp, (ce_loss_tp, aux_tp)), grads_tp = nnx.jit(nnx.value_and_grad(loss_fn_with_aux, has_aux=True))(model_tp, batch)

        np.testing.assert_allclose(
            total_loss_1, total_loss_tp, 
            rtol=1e-5, atol=1e-5,
        )

        for (path_1, grad_1), (_, grad_tp) in zip(
            jt.leaves_with_path(grads_1),
            jt.leaves_with_path(grads_tp)
        ):
            assert isinstance(grad_1, jax.Array)
            np.testing.assert_allclose(
                np.asarray(grad_1), np.asarray(grad_tp),
                rtol=1e-5, atol=1e-5,
                err_msg=f"Grad discrepancy at {path_1}"
            )

        if balance_mode == "aux_loss_free":
            assert len(model_1.blk_layers) == len(model_tp.blk_layers)
            for block_1, block_tp in zip(model_1.blk_layers[3:], model_tp.blk_layers[3:], strict=True):
                assert block_1.mlp.router.bias[...].sharding.is_equivalent_to(NamedSharding(mesh_1, P()), ndim=1)
                assert block_tp.mlp.router.bias[...].sharding.is_equivalent_to(NamedSharding(mesh_tp, P()), ndim=1)
                assert jnp.allclose(
                    jax.device_get(block_1.mlp.router.bias[...]), 
                    jax.device_get(block_tp.mlp.router.bias[...]), 
                    rtol=1e-6, atol=1e-6
                )

    @pytest.mark.parametrize("balance_mode", ["aux_loss", "aux_loss_free"])
    def test_dropless_moe_parity_padded_single_device(self, balance_mode):
        data_config = DataConfig(
            data_dir="tinystories"
        )
    
        enc = tiktoken.get_encoding(data_config.tokenizer_name)
        vocab_size = enc.max_token_value + 1
        vocab_size = vocab_size if vocab_size % 2 == 0 else vocab_size + 1

        model_config = ModelConfig(
            d_model=256,
            d_ff=768,
            n_kv_heads=4,
            n_heads=8, 
            head_dim=32,
            vocab_size=vocab_size,
            n_layers=6,
            n_experts=8,
            d_expert=768,
            top_k=2, 
            n_dense_prefix_layers=3,
            capacity_factor=8.0,
            balance_mode=balance_mode,
            dispatch_mode="padded",
            param_dtype=jnp.float32, 
            dtype=jnp.float32
        )
        optim_config = OptimConfig(
            lr=1e-3,
            warmup_steps=100,
            decay_steps=200,
            schedule="wsd"
        )

        mesh_cfg_1 = MeshConfig(dp=2, fsdp=2, tp=2, ep=2)
        mesh_cfg_tp = MeshConfig(dp=2, fsdp=2, tp=2, ep=2)

        model_1, optimizer_1, mesh_1 =_build_sharded_state(model_config, optim_config, mesh_cfg_1)
        model_tp, optimizer_tp, mesh_tp = _build_sharded_state(replace(model_config, dispatch_mode="dropless"), optim_config, mesh_cfg_tp)

        pure_weights = nnx.state(model_tp, nnx.Param).to_pure_dict()
        nnx.update(model_1, pure_weights)

        batch = Batch(tokens=jnp.ones((16, 32), dtype=jnp.int32), targets=jnp.ones((16, 32), dtype=jnp.int32))
        (total_loss_1, (ce_loss_1, aux_1)), grads_1 = nnx.jit(nnx.value_and_grad(loss_fn_with_aux, has_aux=True))(model_1, batch)
        (total_loss_tp, (ce_loss_tp, aux_tp)), grads_tp = nnx.jit(nnx.value_and_grad(loss_fn_with_aux, has_aux=True))(model_tp, batch)

        assert jnp.allclose(aux_1.dropped_frac, 0.0)

        np.testing.assert_allclose(
            total_loss_1, total_loss_tp, 
            rtol=1e-5, atol=1e-5,
        )

        for (path_1, grad_1), (_, grad_tp) in zip(
            jt.leaves_with_path(grads_1),
            jt.leaves_with_path(grads_tp)
        ):
            assert isinstance(grad_1, jax.Array)
            np.testing.assert_allclose(
                np.asarray(grad_1), np.asarray(grad_tp),
                rtol=1e-5, atol=1e-5,
                err_msg=f"Grad discrepancy at {path_1}"
            )

        if balance_mode == "aux_loss_free":
            assert len(model_1.blk_layers) == len(model_tp.blk_layers)
            for block_1, block_tp in zip(model_1.blk_layers[3:], model_tp.blk_layers[3:], strict=True):
                assert block_1.mlp.router.bias[...].sharding.is_equivalent_to(NamedSharding(mesh_1, P()), ndim=1)
                assert block_tp.mlp.router.bias[...].sharding.is_equivalent_to(NamedSharding(mesh_tp, P()), ndim=1)
                assert jnp.allclose(
                    jax.device_get(block_1.mlp.router.bias[...]), 
                    jax.device_get(block_tp.mlp.router.bias[...]), 
                    rtol=1e-6, atol=1e-6
                )

    def test_dropless_4d_generate_b1(self):
        mesh_config = MeshConfig(dp=2, fsdp=2, ep=2, tp=2, fold_ep_into_data=True)
        model_config = ModelConfig(
            d_model=256,
            d_ff=768,
            n_kv_heads=4,
            n_heads=8, 
            head_dim=32,
            vocab_size=4096,
            n_layers=6,
            n_experts=8,
            d_expert=768,
            top_k=2, 
            n_dense_prefix_layers=3,
            dispatch_mode="dropless",
            param_dtype=jnp.float32, 
            dtype=jnp.float32
        )
        optim_config = OptimConfig(
            lr=1e-3,
            warmup_steps=100,
            decay_steps=200,
            schedule="wsd"
        )
        model, optimizer, mesh =_build_sharded_state(model_config, optim_config, mesh_config)

        prompt = jnp.array([[1, 2, 3, 4]], dtype=jnp.int32)  # B = 1 (< dp*fsdp*ep = 4!)
        # Match your exact generate() arg names in src/micro_jaxformer/train.py:
        out_tokens = generate(model, prompt, max_new_tokens=3, rng=jr.key(0))

        assert out_tokens.shape == (1, 7)
        assert jnp.issubdtype(out_tokens.dtype, jnp.integer)
        assert jnp.all((out_tokens >= 0) & (out_tokens < 4096))
