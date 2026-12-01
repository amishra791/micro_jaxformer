from flax import nnx
import jax
import jax.numpy as jnp

from micro_jaxformer.config import ModelConfig
from micro_jaxformer.model.norms_pos import RMSNorm, apply_rope
from micro_jaxformer.parallelism.sharding import ShardingRules


class CausalSelfAttention(nnx.Module):

    def __init__(
        self,
        cfg: ModelConfig,
        *,
        rngs: nnx.Rngs,
        sharding_rules: ShardingRules | None = None,
    ):
        self.sharding_rules = sharding_rules or ShardingRules(None)
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.qk_norm = cfg.qk_norm

        if (
            self.sharding_rules.mesh is not None
            and self.n_heads % self.sharding_rules.mesh.shape["tp"] != 0
        ):
            tp = self.sharding_rules.mesh.shape["tp"]
            raise ValueError(
                f"Number of query attn heads ({self.n_heads}) must be divisible by tp ({tp})"
            )

        self._shard_kv = (
            self.sharding_rules.mesh is not None
            and self.n_kv_heads % self.sharding_rules.mesh.shape["tp"] == 0
        )

        if cfg.qk_norm:
            if cfg.qk_norm_style == "full":
                self.q_norm = RMSNorm(
                    self.n_heads * self.head_dim,
                    eps=cfg.rms_norm_eps,
                    param_dtype=cfg.param_dtype,
                )
                self.k_norm = RMSNorm(
                    self.n_kv_heads * self.head_dim,
                    eps=cfg.rms_norm_eps,
                    param_dtype=cfg.param_dtype,
                )
            elif cfg.qk_norm_style == "per_head":
                self.q_norm = RMSNorm(
                    self.head_dim,
                    eps=cfg.rms_norm_eps,
                    param_dtype=cfg.param_dtype,
                )
                self.k_norm = RMSNorm(
                    self.head_dim,
                    eps=cfg.rms_norm_eps,
                    param_dtype=cfg.param_dtype,
                )
            else:
                raise ValueError(f"Unsupported qk_norm_style: {cfg.qk_norm_style}")

        kv_weight_axes = ("embed", "kv_heads") if self._shard_kv else ("embed", None)

        self.wq = nnx.Linear(
            cfg.d_model,
            self.n_heads * self.head_dim,
            use_bias=False,
            dtype=cfg.dtype,
            param_dtype=cfg.param_dtype,
            rngs=rngs,
            kernel_init=self.sharding_rules.weight(
                nnx.initializers.lecun_normal(), ("embed", "heads")
            ),
        )
        self.wk = nnx.Linear(
            cfg.d_model,
            self.n_kv_heads * self.head_dim,
            use_bias=False,
            dtype=cfg.dtype,
            param_dtype=cfg.param_dtype,
            rngs=rngs,
            kernel_init=self.sharding_rules.weight(
                nnx.initializers.lecun_normal(), kv_weight_axes
            ),
        )
        self.wv = nnx.Linear(
            cfg.d_model,
            self.n_kv_heads * self.head_dim,
            use_bias=False,
            dtype=cfg.dtype,
            param_dtype=cfg.param_dtype,
            rngs=rngs,
            kernel_init=self.sharding_rules.weight(
                nnx.initializers.lecun_normal(), kv_weight_axes
            ),
        )
        self.wo = nnx.Linear(
            self.n_heads * self.head_dim,
            cfg.d_model,
            use_bias=False,
            dtype=cfg.dtype,
            param_dtype=cfg.param_dtype,
            rngs=rngs,
            kernel_init=self.sharding_rules.weight(
                nnx.initializers.lecun_normal(), ("heads", "embed")
            ),
        )

    def __call__(self, x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
        x = self.sharding_rules.constrain(x, ("batch", None, None))
        b, s, _ = x.shape

        kv_3d_axes = ("batch", None, "kv_heads") if self._shard_kv else ("batch", None, None)
        kv_4d_axes = (
            ("batch", None, "kv_heads", None) if self._shard_kv else ("batch", None, None, None)
        )

        q_proj = self.sharding_rules.constrain(self.wq(x), ("batch", None, "heads"))
        k_proj = self.sharding_rules.constrain(self.wk(x), kv_3d_axes)
        v_proj = self.sharding_rules.constrain(
            self.wv(x).reshape(b, s, self.n_kv_heads, self.head_dim), kv_4d_axes
        )

        if self.qk_norm and self.cfg.qk_norm_style == "full":
            q_proj = self.q_norm(q_proj)
            k_proj = self.k_norm(k_proj)

        q_proj = q_proj.reshape(
            b, s, self.n_kv_heads, self.n_heads // self.n_kv_heads, self.head_dim
        )
        k_proj = self.sharding_rules.constrain(
            k_proj.reshape(b, s, self.n_kv_heads, self.head_dim), kv_4d_axes
        )

        if self.qk_norm and self.cfg.qk_norm_style == "per_head":
            q_proj = self.q_norm(q_proj)
            k_proj = self.k_norm(k_proj)

        q_rope = apply_rope(q_proj, cos, sin)
        k_rope = apply_rope(k_proj, cos, sin)

        scores = jnp.einsum("bnhgd,bmhd->bhgnm", q_rope, k_rope) / jnp.sqrt(self.head_dim)
        causal_mask = jnp.tril(jnp.ones((s, s), dtype=jnp.bool_))
        scores = jnp.where(causal_mask, scores, -jnp.inf)
        attn_scores = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(v_proj.dtype)

        attn_out = jnp.einsum("bhgnm,bmhd->bnhgd", attn_scores, v_proj).reshape(
            b, s, self.n_heads * self.head_dim
        )
        out = self.wo(attn_out)
        return self.sharding_rules.constrain(out, ("batch", "seq_tp", None))