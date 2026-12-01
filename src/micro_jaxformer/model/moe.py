from micro_jaxformer.config import ModelConfig
from micro_jaxformer.parallelism.sharding import ShardingRules
from micro_jaxformer.parallelism.expert_dispatch import padded_token_choice_ffn, dropless_token_choice_ffn
from micro_jaxformer.model.mlp import DenseMLP

import jax
import jax.numpy as jnp

from flax import nnx

from typing import NamedTuple, Self
from dataclasses import dataclass
import dataclasses


def compute_load_balancing_loss(probs: jax.Array, expert_counts: jax.Array) -> jax.Array:
    b, s, e = probs.shape
    probs = probs.astype(jnp.float32)
    expert_counts = expert_counts.astype(jnp.float32)

    f = jax.lax.stop_gradient(expert_counts / jnp.maximum(jnp.sum(expert_counts), 1.0))
    p = jnp.sum(probs, axis=(0, 1)) / (b * s)
    return e * jnp.dot(f, p)


def compute_router_z_loss(logits: jax.Array) -> jax.Array:
    logits = logits.astype(jnp.float32)
    return jnp.mean(jnp.square(jax.scipy.special.logsumexp(logits, axis=-1)))


class BlockAux(NamedTuple):
    expert_counts: jax.Array
    dropped_frac: jax.Array
    aux_loss: jax.Array
    z_loss: jax.Array

    @classmethod
    def empty_block_aux(cls, n_experts: int) -> Self:
        return cls(
            expert_counts=jnp.zeros((n_experts,), dtype=jnp.float32), 
            dropped_frac=jnp.array(0.0, dtype=jnp.float32),
            aux_loss=jnp.array(0.0, dtype=jnp.float32),
            z_loss=jnp.array(0.0, dtype=jnp.float32)
        )


class RouterBias(nnx.Variable):
    pass


class TopKRouter(nnx.Module):

    def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs, sharding_rules: ShardingRules | None = None):
        self.sharding_rules = sharding_rules or ShardingRules(None)
        self.cfg = cfg
        self.gate = nnx.Linear(
            cfg.d_model, cfg.n_experts, use_bias=False, 
            dtype=jnp.float32, # run in fp32 due to router sensitivity
            param_dtype=cfg.param_dtype, 
            rngs=rngs,
            kernel_init=self.sharding_rules.weight(nnx.initializers.lecun_normal(), ("embed", None))
        )
        if self.cfg.balance_mode == "aux_loss_free":
            self.bias = RouterBias(jnp.zeros((self.cfg.n_experts,), dtype=jnp.float32))
        else:
            self.bias = None

    def __call__(self, x: jax.Array) -> jax.Array:
        x_fp32 = x.astype(jnp.float32)
        logits = self.gate(x_fp32)
        router_z_loss = compute_router_z_loss(logits)
        if self.cfg.gate_score_fn == "sigmoid":
            scores = jax.nn.sigmoid(logits)
            probs = scores / jnp.maximum(jnp.sum(scores, axis=-1, keepdims=True), 1.0)
        else:
            scores = jax.nn.softmax(logits, axis=-1)
            probs = scores

        if self.bias is not None:
            selection_scores = scores + jax.lax.stop_gradient(self.bias[...])
            _, top_k_indices = jax.lax.top_k(selection_scores, k=self.cfg.top_k)
            top_k_weights = jnp.take_along_axis(scores, top_k_indices, axis=-1)
        else:
            top_k_weights, top_k_indices = jax.lax.top_k(scores, k=self.cfg.top_k)
        if self.cfg.norm_topk_prob:
            top_k_weights = top_k_weights / jnp.maximum(jnp.sum(top_k_weights, axis=-1, keepdims=True), 1e-10)

        return top_k_weights, top_k_indices, probs, router_z_loss

class MoELayer(nnx.Module):

    def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs, sharding_rules: ShardingRules | None = None):
        self.sharding_rules = sharding_rules or ShardingRules(None)
        self.cfg = cfg

        if self.cfg.n_experts % self.sharding_rules.axis_size("ep") != 0:
            raise ValueError(f"Number of experts: {self.cfg.n_experts} needs to be divisible by the EP axis size: {self.sharding_rules.axis_size("ep")}")

        self.router = TopKRouter(cfg, rngs=rngs, sharding_rules=self.sharding_rules)

        init_fn_up = self.sharding_rules.weight(jax.nn.initializers.normal(stddev=0.02), ("experts", "embed", "mlp"))
        self.w_up = nnx.Param(init_fn_up(rngs.params(), (cfg.n_experts, cfg.d_model, cfg.d_expert), cfg.param_dtype))
        if cfg.mlp_activation == "swiglu":
            self.w_gate = nnx.Param(init_fn_up(rngs.params(), (cfg.n_experts, cfg.d_model, cfg.d_expert), cfg.param_dtype))
        else:
            self.w_gate = None

        init_fn_down = self.sharding_rules.weight(jax.nn.initializers.normal(stddev=0.02), ("experts", "mlp", "embed"))
        self.w_down = nnx.Param(init_fn_down(rngs.params(), (cfg.n_experts, cfg.d_expert, cfg.d_model), cfg.param_dtype))

        if cfg.n_shared_experts > 0:
            self.shared_mlp = DenseMLP(
                dataclasses.replace(cfg, d_ff=cfg.n_shared_experts * cfg.d_expert), rngs=rngs, sharding_rules=sharding_rules
            )
        else:
            self.shared_mlp = None


    def __call__(self, x) -> tuple[jax.Array, BlockAux]:
        top_k_weights, top_k_indices, probs, router_z_loss = self.router(x)

        if self.cfg.dispatch_mode == "padded":
            out, expert_counts, dropped_frac = padded_token_choice_ffn(
                x, top_k_indices, top_k_weights,
                w_up=self.w_up, w_down=self.w_down, w_gate=self.w_gate,
                mlp_activation=self.cfg.mlp_activation,
                n_experts=self.cfg.n_experts,
                capacity_factor=self.cfg.capacity_factor,
                sharding_rules=self.sharding_rules
            )
        else:
            out, expert_counts, dropped_frac = dropless_token_choice_ffn(
                x, top_k_indices, top_k_weights,
                w_up=self.w_up, w_down=self.w_down, w_gate=self.w_gate,
                mlp_activation=self.cfg.mlp_activation,
                n_experts=self.cfg.n_experts,
                sharding_rules=self.sharding_rules
            )

        aux_loss = compute_load_balancing_loss(probs, expert_counts)

        if self.shared_mlp is not None:
            out = out + self.shared_mlp(x)

        return out, BlockAux(
            expert_counts=expert_counts,
            dropped_frac=dropped_frac,
            aux_loss=aux_loss,
            z_loss=router_z_loss
        )


def update_router_biases(model, stacked_aux: BlockAux):
    for layer_idx, block in enumerate(model.blk_layers):
        if block.use_moe and block.mlp.router.bias is not None:
            c = stacked_aux.expert_counts[layer_idx]
            c_mean = jnp.mean(c)
            gamma = model.cfg.bias_update_rate
            block.mlp.router.bias[...] = block.mlp.router.bias[...] + gamma * jnp.sign(c_mean - c)