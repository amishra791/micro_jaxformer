from flax import nnx
import jax.numpy as jnp
import jax

class RMSNorm(nnx.Module):

    def __init__(self, dim: int, eps: float = 1e-8, param_dtype=jnp.float32):
        self.eps = eps
        self.scale = nnx.Param((jnp.ones((dim,), dtype=param_dtype)))


    def __call__(self, x: jax.Array) -> jax.Array:
        x_sq = x.astype(jnp.float32) ** 2
        rms_norm = x * jax.lax.rsqrt(jnp.mean(x_sq, axis=-1, keepdims=True) + self.eps)
        scaled_norm_f32 = rms_norm * self.scale[...]

        return scaled_norm_f32.astype(x.dtype)


def compute_rope_cos_sin(seq_len: int, head_dim: int, theta: float = 1e5) -> tuple[jax.Array, jax.Array]:
    
    assert head_dim > 0 and head_dim % 2 == 0, head_dim

    omegas = theta ** (-2.0 / head_dim * jnp.arange(head_dim // 2, dtype=jnp.float32))
    positions = jnp.arange(seq_len, dtype=jnp.float32)

    phi = positions[:, None] * omegas[None, :]

    return jnp.cos(phi), jnp.sin(phi)


def apply_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """
    x: (B, L, ..., D)
    cos/sin: (L, D // 2)
    """

    brodcasted_shape = (1, cos.shape[0]) + (1,) * (x.ndim - 3) + (cos.shape[-1],)

    cos = cos.reshape(brodcasted_shape)
    sin = sin.reshape(brodcasted_shape)

    x1, x2 = jnp.split(x, 2, axis=-1)
    x1 = x1.astype(jnp.float32)
    x2 = x2.astype(jnp.float32)

    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin

    return jnp.concat([y1, y2], axis=-1).astype(x.dtype)
