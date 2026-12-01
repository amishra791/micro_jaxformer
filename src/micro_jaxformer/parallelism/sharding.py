from micro_jaxformer.config import MeshConfig
from micro_jaxformer.data.loader import Batch

import jax
import jax.tree as jt
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding, AxisType
import jax.numpy as jnp

import numpy as np

from flax import nnx

from typing import Sequence, Any
from dataclasses import dataclass
from functools import reduce


@dataclass(frozen=True)
class StateMemoryReport: 
    param_bytes: int
    optim_bytes: int
    per_device_bytes: int
    cluster_total_bytes: int
    logical_unique_bytes: int
    redundant_bytes: int
    waste_fraction: int


def measure_state_memory(model, optimizer):

    per_device_bytes = 0
    cluster_total_bytes = 0

    param_bytes = 0
    model_state = nnx.state(model)
    for leaf in jt.leaves(model_state):
        param_bytes += leaf.nbytes
        per_device_bytes += leaf.addressable_shards[0].data.nbytes
        cluster_total_bytes += sum(shard.data.nbytes for shard in leaf.addressable_shards)


    optim_bytes = 0
    optim_state = nnx.state(optimizer)
    for leaf in jt.leaves(optim_state):
        optim_bytes += leaf.size * leaf.dtype.itemsize
        per_device_bytes += leaf.addressable_shards[0].data.nbytes
        cluster_total_bytes += sum(shard.data.nbytes for shard in leaf.addressable_shards)
    
    logical_unique_bytes = param_bytes + optim_bytes
    redundant_bytes = cluster_total_bytes - logical_unique_bytes
    waste_fraction = redundant_bytes / cluster_total_bytes

    return StateMemoryReport(
         param_bytes=param_bytes,
         optim_bytes=optim_bytes,
         per_device_bytes=per_device_bytes,
         cluster_total_bytes=cluster_total_bytes,
         logical_unique_bytes=logical_unique_bytes,
         redundant_bytes=redundant_bytes,
         waste_fraction=waste_fraction
    )


_LOGICAL_TO_PHYSICAL_AXIS_RULES = {
    "batch": ("dp", "fsdp"),
    "embed": ("fsdp",),
    "vocab": ("tp",),
    "heads": ("tp",),
    "kv_heads": ("tp",),
    "mlp": ("tp",),
    "seq_tp": ("tp",),
    "data": ("dp", "fsdp"),
    "experts": ("ep",),
    None: ()
}

@dataclass(frozen=True)
class ShardingRules:
    mesh: Mesh | None = None
    fold_ep_into_data: bool = True

    def _physical_axes(self, axis: str) -> tuple[str, ...]:
        if axis == "batch":
            return ("dp", "fsdp", "ep") if self.fold_ep_into_data else ("dp", "fsdp")

        return _LOGICAL_TO_PHYSICAL_AXIS_RULES[axis]

    def resolve_pspec(self, logical_axes: tuple[str | None, ...], shape: tuple[int, ...], strict: bool = True) -> P:

        if len(logical_axes) != len(shape):
            raise ValueError(f"Dim of logical axes: {logical_axes} should be same as shape {shape}")

        if self.mesh is None:
            return P()

        is_tpu = self.mesh.devices.flat[0].platform == "tpu"

        partitions = []
        used_physical_axes = set()
        for logical_axis, dim in zip(logical_axes, shape):
            if logical_axis not in _LOGICAL_TO_PHYSICAL_AXIS_RULES:
                raise ValueError(f"Logcial axis {logical_axis} is not supported")

            physical_axes = self._physical_axes(logical_axis)
            
            if len(physical_axes) > 0:
                num_physical_devices = reduce(
                    lambda t, s: t * s,
                    [self.mesh.shape[physical_axis] for physical_axis in physical_axes],
                    1
                )
                if dim % num_physical_devices != 0:
                    if strict:
                        raise ValueError(f"Dim {dim} needs to be divisible by the number of devices assigned: {num_physical_devices}")
                    else:
                        physical_axes = ()
                elif (
                    not strict
                    and is_tpu
                    and logical_axis == "seq_tp"
                    and num_physical_devices > 1
                    and dim % (8 * num_physical_devices) != 0
                ):
                    physical_axes = ()

                for physical_axis in physical_axes:
                    if physical_axis in used_physical_axes:
                        raise ValueError(f"Duplicate physical axis assigned: {physical_axis}")
                    used_physical_axes.add(physical_axis)

            active_axes = [a for a in physical_axes if self.mesh.shape[a] > 1]
            if len(active_axes) == 0:
                partitions.append(None)
            elif len(active_axes) == 1:
                partitions.append(active_axes[0])
            else:
                partitions.append(active_axes)

        return P(*partitions)

    def weight(self, init_fn, logical_axes):
        if self.mesh is None:
            return init_fn

        def wrapped_init(key, shape, dtype=jnp.float32, out_sharding=None):
            pspec = self.resolve_pspec(logical_axes, shape, strict=True)
            return nnx.with_partitioning(init_fn, pspec, mesh=self.mesh)(key, shape, dtype)

        return wrapped_init

    def constrain(self, x, logical_axes):
        if self.mesh is None:
            return x

        pspec = self.resolve_pspec(logical_axes, shape=x.shape, strict=False)
        return jax.lax.with_sharding_constraint(x, NamedSharding(self.mesh, pspec))

    def axis_size(self, axis: str) -> int:
        if self.mesh is None:
            return 1
        return self.mesh.shape[axis]


def replicated_sharding(mesh: Mesh) -> NamedSharding: 
    return NamedSharding(mesh, P())

def batch_sharding(mesh: Mesh, *, fold_ep_into_data: bool = True) -> NamedSharding: 
    if fold_ep_into_data:
        return NamedSharding(mesh, P(('dp', 'fsdp', 'ep'), None))
    
    return NamedSharding(mesh, P(('dp', 'fsdp'), None))

def build_mesh(cfg: MeshConfig, devices: Sequence[jax.Device] | None = None) -> Mesh: # pyright: ignore[reportInvalidTypeForm]
    devs = np.array(jax.devices()) if devices is None else np.array(devices)

    if cfg.dp == -1:
        if len(devs) % (cfg.fsdp * cfg.tp * cfg.ep) != 0:
            raise ValueError(f"{len(devs)} needs to be divisible by {cfg.fsdp * cfg.tp * cfg.ep} if dp is set to -1")
        fsdp = cfg.fsdp
        tp = cfg.tp
        ep = cfg.ep
        dp = len(devs) // (cfg.fsdp * cfg.tp * cfg.ep)
    elif cfg.fsdp == -1: 
        if len(devs) % (cfg.dp * cfg.tp * cfg.ep) != 0:
            raise ValueError(f"{len(devs)} needs to be divisible by {cfg.dp * cfg.tp * cfg.ep} if fsdp is set to -1")
        dp = cfg.dp
        tp = cfg.tp
        ep = cfg.ep
        fsdp = len(devs) // (cfg.dp * cfg.tp * cfg.ep)
    elif cfg.ep == -1: 
        if len(devs) % (cfg.dp * cfg.fsdp * cfg.tp) != 0:
            raise ValueError(f"{len(devs)} needs to be divisible by {cfg.dp * cfg.fsdp * cfg.tp} if ep is set to -1")
        dp = cfg.dp
        tp = cfg.tp
        fsdp = cfg.fsdp
        ep = len(devs) // (cfg.dp * cfg.fsdp * cfg.tp)
    elif cfg.tp == -1: 
        if len(devs) % (cfg.dp * cfg.fsdp * cfg.ep) != 0:
            raise ValueError(f"{len(devs)} needs to be divisible by {cfg.dp * cfg.fsdp * cfg.ep} if tp is set to -1")
        dp = cfg.dp
        fsdp = cfg.fsdp
        ep = cfg.ep
        tp = len(devs) // (cfg.dp * cfg.fsdp * cfg.ep)
    else:
        dp = cfg.dp
        fsdp = cfg.fsdp
        tp = cfg.tp
        ep = cfg.ep

    if dp * fsdp * tp * ep > len(devs):
        raise ValueError(f"Config devices: {dp * fsdp * tp * ep} can't be greater than the number of devices: {len(devs)}")

    if dp * fsdp * tp * ep == len(devs):
        return jax.make_mesh(
            axis_shapes=(dp,fsdp,ep,tp),
            axis_names=('dp','fsdp','ep','tp'),
            axis_types=(AxisType.Auto,) * 4, 
            devices=devs
        )
    else:
        return Mesh(
            devices=devs[:(dp * fsdp * ep * tp)].reshape(dp, fsdp, ep, tp), 
            axis_names=('dp', 'fsdp', 'ep', 'tp'), 
            axis_types=(AxisType.Auto,) * 4
        )

def replicate_state(obj: Any, mesh: Mesh):
     state = nnx.state(obj)
     replicated_state = jt.map(lambda t: jax.device_put(t, replicated_sharding(mesh)), state)
     nnx.update(obj, replicated_state)

def shard_batch(batch: Batch, mesh: Mesh, *, fold_ep_into_data: bool = True) -> Batch:
    dp = mesh.shape["dp"]
    fsdp = mesh.shape["fsdp"]
    ep = mesh.shape["ep"] if fold_ep_into_data else 1
    batch_size = batch.tokens.shape[0]
    if batch_size % (dp * fsdp * ep) != 0:
        raise ValueError(f"batch size {batch_size} should be divisible by {dp * fsdp * ep}")

    return jax.device_put(batch, batch_sharding(mesh, fold_ep_into_data=fold_ep_into_data))

def init_sharded(init_fn, mesh: Mesh):
    @nnx.jit
    def _init():
        result = init_fn()
        objs = result if isinstance(result, tuple) else (result,)
        for obj in objs:
            state = nnx.state(obj)
            sharded_state = jax.lax.with_sharding_constraint(
                state, nnx.get_named_sharding(state, mesh)
            )
            nnx.update(obj, sharded_state)
        return result

    with jax.set_mesh(mesh):
        return _init()
    