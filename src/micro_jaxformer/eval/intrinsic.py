from micro_jaxformer.data.loader import Batch
from micro_jaxformer.model.moe import BlockAux

from flax import nnx
import jax
import jax.numpy as jnp
import jax.tree as jt
import optax

from typing import Iterable, NamedTuple

def _nats_to_bpb(loss_nats: float | jax.Array, bytes_per_token: float) -> float:
    return loss_nats / (jnp.log(2) * bytes_per_token)

def cross_entropy_loss(logits: jax.Array, targets: jax.Array) -> jax.Array:
    logits_f32 = logits.astype(jnp.float32)
    losses = optax.softmax_cross_entropy_with_integer_labels(logits_f32, targets)
    return jnp.mean(losses)

def loss_fn(model, batch, return_aux: bool = False) -> jax.Array:
    if return_aux:
        logits, aux = model(batch.tokens, return_aux=return_aux)
        ce_loss = cross_entropy_loss(logits, batch.targets)
    else:
        logits = model(batch.tokens, return_aux=return_aux)
        ce_loss = cross_entropy_loss(logits, batch.targets)
        aux = None

    cfg = model.cfg
    n_moe = (cfg.n_layers - cfg.n_dense_prefix_layers) if cfg.n_experts > 0 else 0
    if n_moe > 0 and cfg.balance_mode == "aux_loss":
        assert aux is not None
        total_loss = ce_loss + cfg.aux_loss_coeff * jnp.mean(aux.aux_loss[cfg.n_dense_prefix_layers:]) + cfg.z_loss_coeff * jnp.mean(aux.z_loss[cfg.n_dense_prefix_layers:])
    else:
        total_loss = ce_loss

    if aux is None:
        return total_loss
    else: 
        return total_loss, aux

def loss_fn_with_aux(model, batch) -> jax.Array:
    logits, aux = model(batch.tokens, return_aux=True)
    ce_loss = cross_entropy_loss(logits, batch.targets)

    cfg = model.cfg
    n_moe = (cfg.n_layers - cfg.n_dense_prefix_layers) if cfg.n_experts > 0 else 0
    if n_moe > 0 and cfg.balance_mode == "aux_loss":
        assert aux is not None
        total_loss = ce_loss + cfg.aux_loss_coeff * jnp.mean(aux.aux_loss[cfg.n_dense_prefix_layers:]) + cfg.z_loss_coeff * jnp.mean(aux.z_loss[cfg.n_dense_prefix_layers:])
    else:
        total_loss = ce_loss

    return total_loss, (ce_loss, aux)


def loss_fn(model, batch) -> jax.Array:
    logits = model(batch.tokens, return_aux=False)
    ce_loss = cross_entropy_loss(logits, batch.targets)
    return ce_loss


@nnx.jit
def eval_step(model, batch: Batch) -> jax.Array:
    return loss_fn(model, batch)

def evaluate_bpb(model, val_loader: Iterable[Batch], num_eval_batches: int, bytes_per_token: float) -> dict[str, float]:
    out = dict()
    total_loss = 0.0
    for _ in range(num_eval_batches):
        batch = next(val_loader)
        loss = eval_step(model, batch)
        total_loss += loss

    out['val_loss'] = total_loss / num_eval_batches
    out['val_bpb'] = _nats_to_bpb(out['val_loss'], bytes_per_token)

    return out

class MoETelemetry(NamedTuple):
    # (L_moe,)
    load_entropy: jax.Array
    max_vio: jax.Array
    dropped_frac: jax.Array
    aux_loss: jax.Array
    z_loss: jax.Array


def compute_moe_telemetry(aux: BlockAux, n_dense_prefix_layers: int = 0) -> MoETelemetry:

    aux_moe = jt.map(lambda x: x[n_dense_prefix_layers:], aux)

    expert_counts = aux_moe.expert_counts
    L_moe, e = expert_counts.shape
    if e == 1:
        load_entropy = jnp.full((L_moe,), 1.0, dtype=jnp.float32)
    else:
        p = expert_counts / jnp.maximum(jnp.sum(expert_counts, axis=-1, keepdims=True), 1.0)
        entropy = -jnp.sum(jax.scipy.special.xlogy(p, p), axis=-1)
        load_entropy = entropy / jnp.log(e)

    c_mean = jnp.mean(expert_counts, axis=-1)
    max_vio = (jnp.max(expert_counts, axis=-1) - c_mean) / jnp.maximum(c_mean, 1e-12)


    return MoETelemetry(
        load_entropy=load_entropy,
        max_vio=max_vio, 
        dropped_frac=aux_moe.dropped_frac,
        aux_loss=aux_moe.aux_loss,
        z_loss=aux_moe.z_loss,
    )
