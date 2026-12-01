import micro_jaxformer.model.norms_pos as norms_pos
from micro_jaxformer.model.norms_pos import RMSNorm, compute_rope_cos_sin, apply_rope

import jax.random as jr
import jax.numpy as jnp

def test_import_smoke():
    assert norms_pos is not None


def test_rms_of_rms_out_is_one():
    
    x = jr.normal(jr.PRNGKey(0), shape=(4, 16, 256), dtype=jnp.float32)
    rms_norm = RMSNorm(x.shape[-1])
    y = rms_norm(x)
    rms_of_y = jnp.sqrt(jnp.mean(y ** 2, axis=-1))

    assert jnp.allclose(rms_of_y, 1, atol=1e-5), rms_of_y

def test_rms_scale_invariance():

    x = jr.normal(jr.PRNGKey(0), shape=(4, 16, 256), dtype=jnp.float32)
    scaled_x = 5 * x
    rms_norm = RMSNorm(x.shape[-1])
    y = rms_norm(x)
    y_scaled = rms_norm(scaled_x)

    assert jnp.allclose(y, y_scaled, atol=1e-5), jnp.max(jnp.abs(y - y_scaled))

def test_rms_mixed_precision():

    x = 300 * jnp.ones((4, 16, 256), dtype=jnp.bfloat16)
    rms_norm = RMSNorm(x.shape[-1])
    y = rms_norm(x)

    assert jnp.all(jnp.isfinite(y))
    assert y.dtype == jnp.bfloat16, y.dtype
    assert rms_norm.scale[...].dtype == jnp.float32, rms_norm.scale[...].dtype

def test_rope_identity_at_position_zero():
    
    seq_len = 1024
    n_heads = 8
    head_dim = 512

    cos, sin = compute_rope_cos_sin(seq_len, head_dim)
    x = jr.normal(jr.PRNGKey(0), shape=(4, seq_len, n_heads, head_dim), dtype=jnp.float32)
    y = apply_rope(x, cos, sin)

    assert jnp.allclose(x[:, 0], y[:, 0]), jnp.max(jnp.abs(x[:, 0] - y[:, 0]))

def test_rope_preserves_norms():
    
    seq_len = 1024
    n_heads = 8
    head_dim = 512

    cos, sin = compute_rope_cos_sin(seq_len, head_dim)
    x = jr.normal(jr.PRNGKey(0), shape=(4, seq_len, n_heads, head_dim), dtype=jnp.float32)
    y = apply_rope(x, cos, sin)

    x_norms = jnp.linalg.norm(x, axis=-1)
    y_norms = jnp.linalg.norm(y, axis=-1)

    assert jnp.allclose(x_norms, y_norms), jnp.max(jnp.abs(x_norms - y_norms))

def test_rope_is_shift_invariant():
    m = 12
    n = 5
    shift = 13

    seq_len = 1024
    n_heads = 8
    head_dim = 512

    cos, sin = compute_rope_cos_sin(seq_len, head_dim)
    q = jr.normal(jr.PRNGKey(0), shape=(4, 1, n_heads, head_dim), dtype=jnp.float32)
    k = jr.normal(jr.PRNGKey(0), shape=(4, 1, n_heads, head_dim), dtype=jnp.float32)

    def rotate_at(x, pos):
        return apply_rope(
            x,
            cos[pos:pos + 1],
            sin[pos:pos + 1],
        )

    q_rope = rotate_at(q, m)
    k_rope = rotate_at(q, n)
    q_rope_shift = rotate_at(q, m + shift)
    k_rope_shift = rotate_at(k, n + shift)

    print(q_rope.shape, k_rope.shape, q_rope_shift.shape, k_rope_shift.shape)

    rope_dot_mn = jnp.einsum("blhd,blhd->blh", q_rope, k_rope)
    rope_dot_mn_shift = jnp.einsum("blhd,blhd->blh", q_rope_shift, k_rope_shift)

    assert jnp.allclose(rope_dot_mn, rope_dot_mn_shift), jnp.max(jnp.abs(rope_dot_mn - rope_dot_mn_shift))
