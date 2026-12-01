from flax import nnx
import optax
import jax.tree as jt

from micro_jaxformer.config import OptimConfig

def _weight_decay_mask(params):
    return jt.map(
        lambda x: x.ndim >= 2,
        params,
        is_leaf=lambda x: isinstance(x, nnx.Param)
    )

def build_lr_schedule(cfg: OptimConfig, max_steps: int | None):
    if cfg.schedule == 'constant':
        return optax.schedules.constant_schedule(cfg.lr)
    elif cfg.schedule == 'cosine':
        assert max_steps is not None
        return optax.schedules.warmup_cosine_decay_schedule(
            0.0,
            cfg.lr,
            cfg.warmup_steps,
            cfg.decay_steps
        )
    elif cfg.schedule == 'wsd':
        assert max_steps is not None
        W, T, D = cfg.warmup_steps, max_steps, cfg.decay_steps

        warmup_stage = optax.linear_schedule(
            init_value=0.0,
            end_value=cfg.lr,
            transition_steps=W,
        )

        constant_stage = optax.schedules.constant_schedule(cfg.lr)

        cooldown_stage = optax.linear_schedule(
            init_value=cfg.lr,
            end_value=cfg.min_lr,
            transition_steps=D,
        )

        return optax.join_schedules([warmup_stage, constant_stage, cooldown_stage], boundaries=[W, T - D])

    else: 
        raise ValueError(f"Learning rate schedule: {cfg.schedule} is not supported")


def build_optimizer(model, cfg: OptimConfig, *, max_steps: int | None = None) -> nnx.Optimizer:

    lr_schedule = build_lr_schedule(cfg, max_steps)

    transforms = []
    if cfg.grad_clip_norm is not None:
        transforms.append(optax.clip_by_global_norm(cfg.grad_clip_norm))

    transforms.append(
        optax.adamw(
            learning_rate=lr_schedule,
            b1=cfg.beta1, b2=cfg.beta2, eps=cfg.eps,
            weight_decay=cfg.weight_decay,
            mask=_weight_decay_mask
        )
    )

    tx = optax.chain(*transforms)
    return nnx.Optimizer(model, tx, wrt=nnx.Param)
