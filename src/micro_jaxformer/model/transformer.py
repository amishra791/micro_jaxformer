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
            cfg.vocab_size, cfg.d_model, rngs=rngs,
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
                cfg.d_model, cfg.vocab_size, use_bias=False, rngs=rngs,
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
    norm_count = 2 * get_rms_norm_count(cfg.head_dim) if cfg.qk_norm else 0
    linear_count = 2 * cfg.d_model * cfg.n_heads * cfg.head_dim + 2 * cfg.d_model * cfg.n_kv_heads * cfg.head_dim
    return norm_count + linear_count

def get_mlp_count(cfg):
    if cfg.mlp_activation == 'swiglu':
        linear_up_multiplier = 2
    elif cfg.mlp_activation == 'relu2':
        linear_up_multiplier = 1
    else:
        raise ValueError(f"unsupported mlp activation: {cfg.mlp_activation}")

    return (linear_up_multiplier + 1) * (cfg.d_model * cfg.d_ff)

def get_block_count(cfg):
    if cfg.norm_style == 'pre':
        norm_multiplier = 2
    elif cfg.norm_style == 'peri':
        norm_multiplier = 4
    else:
        raise ValueError(f"unsupported norm style: {cfg.norm_style}")

    norm_count = norm_multiplier * get_rms_norm_count(cfg.d_model)
    attn_count = get_attention_count(cfg)
    mlp_count = get_mlp_count(cfg)

    return norm_count + attn_count + mlp_count

def get_param_count(cfg: ModelConfig, include_embeddings: bool = True) -> int:
    tok_embedding_count = cfg.vocab_size * cfg.d_model if include_embeddings else 0
    block_count = get_block_count(cfg)
    lm_head_norm_count = get_rms_norm_count(cfg.d_model)
    lm_head_count = 0 if cfg.tie_word_embeddings else cfg.d_model * cfg.vocab_size

    return tok_embedding_count + cfg.n_layers * block_count + lm_head_norm_count + lm_head_count