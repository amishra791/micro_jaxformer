from flax import nnx
from micro_jaxformer.config import ModelConfig
from micro_jaxformer.model.attention import CausalSelfAttention
from micro_jaxformer.model.norms_pos import RMSNorm, compute_rope_cos_sin
from micro_jaxformer.model.mlp import DenseMLP
from micro_jaxformer.parallelism.sharding import ShardingRules
from micro_jaxformer.model.moe import MoELayer, BlockAux

import jax
import jax.tree as jt
import jax.numpy as jnp

class Block(nnx.Module):

    def __init__(self, 
        cfg: ModelConfig, *, rngs: nnx.Rngs, sharding_rules: ShardingRules | None = None,
        use_moe: bool = False
    ):
        self.sharding_rules = sharding_rules or ShardingRules(None)
        self.cfg = cfg 
        
        self.attn = CausalSelfAttention(cfg, rngs=rngs, sharding_rules=self.sharding_rules)
        if use_moe:
            self.mlp = MoELayer(cfg, rngs=rngs, sharding_rules=self.sharding_rules)
        else:
            self.mlp = DenseMLP(cfg, rngs=rngs, sharding_rules=self.sharding_rules)
        self.use_moe = use_moe
        self.n_experts = cfg.n_experts

        if cfg.norm_style == 'pre':
            self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
            self.mlp_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        elif cfg.norm_style == 'peri':
            self.pre_attn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
            self.post_attn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
            self.pre_mlp_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
            self.post_mlp_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        else:
            raise ValueError(f"unsupported norm style: {cfg.norm_style}")

    def _run_mlp(self, h: jax.Array) -> tuple[jax.Array, BlockAux]:
        if self.use_moe:
            return self.mlp(h)
        else:
            default_aux = BlockAux.empty_block_aux(self.cfg.n_experts)
            return self.mlp(h), default_aux

    def __call__(self, x: jax.Array, cos: jax.Array, sin: jax.Array) -> tuple[jax.Array, BlockAux]:
        
        if self.cfg.norm_style == 'pre':
            h = x + self.attn(self.attn_norm(x), cos, sin)
            mlp_out, aux = self._run_mlp(self.mlp_norm(h))
            out = h + mlp_out
        elif self.cfg.norm_style == 'peri': 
            attn_out = self.attn(self.pre_attn_norm(x), cos, sin)
            h = x + self.post_attn_norm(attn_out)
            mlp_out, aux = self._run_mlp(self.pre_mlp_norm(h))
            out = h + self.post_mlp_norm(mlp_out)
        else:
            raise ValueError(f"unsupported norm style: {self.cfg.norm_style}")

        return self.sharding_rules.constrain(out, ("batch", "seq_tp", None)), aux


class Transformer(nnx.Module):

    def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs, sharding_rules: ShardingRules | None = None):
        self.sharding_rules = sharding_rules or ShardingRules(None)
        self.cfg = cfg

        self.tok_emb = nnx.Embed(
            cfg.vocab_size, cfg.d_model, rngs=rngs, dtype=cfg.dtype, param_dtype=cfg.param_dtype,
            embedding_init=self.sharding_rules.weight(nnx.initializers.variance_scaling(1.0, "fan_in", "normal", out_axis=0), ("vocab", "embed"))
        )
        blk_layer_list = []
        for i in range(self.cfg.n_layers):
            use_moe = self.cfg.n_experts > 0 and i >= self.cfg.n_dense_prefix_layers
            blk = Block(cfg, rngs=rngs, sharding_rules=self.sharding_rules, use_moe=use_moe)
            blk_layer_list.append(blk)
        self.blk_layers = nnx.List(blk_layer_list)
        self.lm_head_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        if not cfg.tie_word_embeddings:
            self.lm_head = nnx.Linear(
                cfg.d_model, cfg.vocab_size, use_bias=False, rngs=rngs, dtype=cfg.dtype, param_dtype=cfg.param_dtype,
                kernel_init=self.sharding_rules.weight(nnx.initializers.lecun_normal(), ("embed", "vocab"))
            )


    def __call__(self, x: jax.Array, return_aux: bool = False) -> jax.Array:
        b, s = x.shape
        cos, sin = compute_rope_cos_sin(s, self.cfg.head_dim, self.cfg.rope_theta)
        
        tok_embeddings = self.tok_emb(x)
        tok_embeddings = self.sharding_rules.constrain(tok_embeddings, ("batch", "seq_tp", None))

        out = tok_embeddings
        layer_auxes = [] 
        for blk in self.blk_layers:
            out, aux = blk(out, cos, sin)
            layer_auxes.append(aux)

        out = self.lm_head_norm(out)
        out = self.sharding_rules.constrain(out, ("batch", None, None))
        if self.cfg.tie_word_embeddings:
            out = self.tok_emb.attend(out)
        else:
            out = self.lm_head(out)

        if return_aux:
            stacked_auxes = jt.map(lambda *xs: jnp.stack(xs, axis=0), *layer_auxes)
            return self.sharding_rules.constrain(out, ("batch", None, "vocab")), stacked_auxes
        else:
            return self.sharding_rules.constrain(out, ("batch", None, "vocab"))


def get_rms_norm_count(dim: int):
        return dim

def get_attention_count(cfg):
    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    if cfg.qk_norm:
        if cfg.qk_norm_style == "full":
            norm_count = q_dim + kv_dim
        elif cfg.qk_norm_style == "per_head":
            norm_count = 2 * cfg.head_dim
        else:
            raise ValueError(f"Unsupported norm style: {cfg.qk_norm_style}")
    else:
        norm_count = 0
    linear_count = 2 * cfg.d_model * q_dim + 2 * cfg.d_model * kv_dim
    return norm_count + linear_count

def get_mlp_count(cfg, *, intermediate_dim: int | None = None):
    d_ff = intermediate_dim if intermediate_dim is not None else cfg.d_ff

    if cfg.mlp_activation == 'swiglu':
        linear_multiplier = 3
    elif cfg.mlp_activation == 'relu2':
        linear_multiplier = 2
    else:
        raise ValueError(f"unsupported mlp activation: {cfg.mlp_activation}")

    return linear_multiplier * (cfg.d_model * d_ff)

def get_moe_count(cfg, *, active_only: bool = False):
    assert cfg.n_experts > 0 
    assert cfg.d_expert is not None

    router_count = cfg.d_model * cfg.n_experts
    n_routed = cfg.top_k if active_only else cfg.n_experts
    expert_count = get_mlp_count(cfg, intermediate_dim=cfg.d_expert)
    routed_count = n_routed * expert_count
    shared_count = get_mlp_count(cfg, intermediate_dim=cfg.n_shared_experts * cfg.d_expert)

    return router_count + routed_count + shared_count


def get_block_count(cfg, *, use_moe: bool = False, active_only: bool = False):
    if cfg.norm_style == 'pre':
        norm_multiplier = 2
    elif cfg.norm_style == 'peri':
        norm_multiplier = 4
    else:
        raise ValueError(f"unsupported norm style: {cfg.norm_style}")

    norm_count = norm_multiplier * get_rms_norm_count(cfg.d_model)
    attn_count = get_attention_count(cfg)
    mlp_count = get_moe_count(cfg, active_only=active_only) if use_moe else get_mlp_count(cfg)

    return norm_count + attn_count + mlp_count

def get_param_count(cfg: ModelConfig, *, include_embeddings: bool = True, active_only: bool = False) -> int:

    if cfg.n_experts > 0:
        n_dense = cfg.n_dense_prefix_layers
        n_moe = cfg.n_layers - n_dense
    else:
        n_dense = cfg.n_layers
        n_moe = 0
    
    tok_embedding_count = cfg.vocab_size * cfg.d_model if include_embeddings else 0

    block_count = 0
    if n_dense > 0:
        block_count += n_dense * get_block_count(cfg, use_moe=False, active_only=active_only)
    if n_moe > 0:
        block_count += n_moe * get_block_count(cfg, use_moe=True, active_only=active_only)
    
    lm_head_norm_count = get_rms_norm_count(cfg.d_model)
    if include_embeddings and not cfg.tie_word_embeddings:
        lm_head_count = cfg.d_model * cfg.vocab_size
    else:
        lm_head_count = 0

    return tok_embedding_count + block_count + lm_head_norm_count + lm_head_count