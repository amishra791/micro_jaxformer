from flax import nnx
from micro_jaxformer.config import ModelConfig
from micro_jaxformer.parallelism.sharding import ShardingRules
import jax
import jax.numpy as jnp

class DenseMLP(nnx.Module):

    def __init__(self, cfg: ModelConfig, *, rngs: nnx.Rngs, sharding_rules: ShardingRules | None = None):
        self.sharding_rules = sharding_rules or ShardingRules(None)

        self.cfg = cfg

        if cfg.mlp_activation == 'swiglu':
            self.gate = nnx.Linear(
                cfg.d_model, cfg.d_ff, use_bias=False, dtype=cfg.dtype, param_dtype=cfg.param_dtype, rngs=rngs,
                kernel_init=self.sharding_rules.weight(nnx.initializers.lecun_normal(), ("embed", "mlp"))
            )
            self.up = nnx.Linear(
                cfg.d_model, cfg.d_ff, use_bias=False, dtype=cfg.dtype, param_dtype=cfg.param_dtype, rngs=rngs,
                kernel_init=self.sharding_rules.weight(nnx.initializers.lecun_normal(), ("embed", "mlp"))
            )
            self.down = nnx.Linear(
                cfg.d_ff, cfg.d_model, use_bias=False, dtype=cfg.dtype, param_dtype=cfg.param_dtype, rngs=rngs,
                kernel_init=self.sharding_rules.weight(nnx.initializers.lecun_normal(), ("mlp", "embed"))
            )
        elif cfg.mlp_activation == 'relu2':
            self.up = nnx.Linear(
                cfg.d_model, cfg.d_ff, use_bias=False, dtype=cfg.dtype, param_dtype=cfg.param_dtype, rngs=rngs,
                kernel_init=self.sharding_rules.weight(nnx.initializers.lecun_normal(), ("embed", "mlp"))
            )
            self.down = nnx.Linear(
                cfg.d_ff, cfg.d_model, use_bias=False, dtype=cfg.dtype, param_dtype=cfg.param_dtype, rngs=rngs,
                kernel_init=self.sharding_rules.weight(nnx.initializers.lecun_normal(), ("mlp", "embed"))
            )
        else:
            raise ValueError(f"unsupported mlp activation: {cfg.mlp_activation}")

    def __call__(self, x: jax.Array) -> jax.Array:
        if self.cfg.mlp_activation not in ['swiglu', 'relu2']:
            raise ValueError(f"unsupported mlp activation: {self.cfg.mlp_activation}")

        x = self.sharding_rules.constrain(x, ("batch", None, None))
        
        if self.cfg.mlp_activation == 'swiglu':
            h = nnx.silu(self.gate(x)) * self.up(x)
            h = self.sharding_rules.constrain(h, ("batch", None, "mlp"))
        elif self.cfg.mlp_activation == 'relu2':
            h = jnp.square(nnx.relu(self.up(x)))
            h = self.sharding_rules.constrain(h, ("batch", None, "mlp"))
        
        out = self.down(h)
        return self.sharding_rules.constrain(out, ("batch", "seq_tp", None))
            