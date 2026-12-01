from micro_jaxformer.config import MeshConfig
from micro_jaxformer.parallelism.sharding import build_mesh, ShardingRules

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding, AxisType

import pytest
import re

def test_smoke():
    # all unit tests in file assume that device count is 16
    # pass in JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=16"
    assert jax.device_count() == 16


class TestShardingRules:

    def test_sharding_none(self):
        rules = ShardingRules(None)
        x = jnp.ones((64, 256))
        pspec = rules.resolve_pspec(("embed", "mlp"), x.shape)
        assert pspec == P()

    @pytest.mark.parametrize("logical_axes, shape, expected_pspec", [
        (("embed", "mlp"), (64, 256), P("fsdp", "tp")),
        (("mlp", "embed"), (256, 64), P("tp", "fsdp")),
        (("vocab", "embed"), (128, 64), P("tp", "fsdp")),
        (("embed", "heads"), (64, 64), P("fsdp", "tp")),
        (("embed", "kv_heads"), (64, 64), P("fsdp", "tp")),
        (("embed", None), (64, 64), P("fsdp", None)),
        (("batch", None, None), (16, 32, 64), P(("dp", "fsdp"), None, None)),
        (("batch", "seq_tp", None), (16, 32, 64), P(("dp", "fsdp"), "tp", None)),
        (("batch", None, "heads", None), (8, 16, 4, 8), P(("dp", "fsdp"), None, "tp", None)),
        (("batch", None, "mlp"), (16, 32, 64), P(("dp", "fsdp"), None, "tp")),
        (("batch", None, "vocab"), (16, 32, 64), P(("dp", "fsdp"), None, "tp")),
    ])
    def test_sharding(self, logical_axes, shape, expected_pspec):
        cfg = MeshConfig(dp=2, fsdp=4)
        mesh = build_mesh(cfg)
        rules = ShardingRules(mesh=mesh)

        actual_pspec = rules.resolve_pspec(logical_axes, shape)
        assert NamedSharding(mesh, actual_pspec).is_equivalent_to(NamedSharding(mesh, expected_pspec), ndim=len(shape))

    @pytest.mark.parametrize("logical_axes, shape, offending_num_physical_devices", [
        (("embed", "mlp"), (19, 256), 4),
        (("batch", None, None), (31, 32, 64), 8),
    ])
    def test_sharding_invalid_device_divisibility(self, logical_axes, shape, offending_num_physical_devices):
        cfg = MeshConfig(dp=2, fsdp=4)
        mesh = build_mesh(cfg)
        rules = ShardingRules(mesh=mesh)

        expected_error = f"Dim {shape[0]} needs to be divisible by the number of devices assigned: {offending_num_physical_devices}"

        with pytest.raises(ValueError, match=re.escape(expected_error)):
            _ = rules.resolve_pspec(logical_axes, shape)

    @pytest.mark.parametrize("logical_axes, shape, duplicate_physical_axes", [
            (("embed", "embed"), (16, 256), "fsdp"),
            (("batch", None, "embed"), (8, 32, 64), "fsdp"),
            (("batch", "seq_tp", "mlp"), (8, 32, 64), "tp"),
            (("batch", "seq_tp", "heads", None), (8, 16, 4, 8), "tp"),
        ])
    def test_sharding_duplicate_physical_devices(self, logical_axes, shape, duplicate_physical_axes):
        cfg = MeshConfig(dp=2, fsdp=2, tp=2)
        mesh = build_mesh(cfg)
        rules = ShardingRules(mesh=mesh)

        expected_error = f"Duplicate physical axis assigned: {duplicate_physical_axes}"

        with pytest.raises(ValueError, match=re.escape(expected_error)):
            _ = rules.resolve_pspec(logical_axes, shape)


    @pytest.mark.parametrize("mesh_config, logical_axes, shape, expected_pspec", [
        (MeshConfig(dp=2, fsdp=2, tp=2), ("batch", "seq_tp", None), (8, 32, 64), P(("dp", "fsdp"), "tp", None)),
        (MeshConfig(dp=4, fsdp=1, tp=2), ("batch", "seq_tp", None), (8, 32, 64), P("dp", "tp", None)),
        (MeshConfig(dp=1, fsdp=4, tp=2), ("batch", "seq_tp", None), (8, 32, 64), P("fsdp", "tp", None)),
        (MeshConfig(dp=1, fsdp=1, tp=4), ("batch", "seq_tp", None), (8, 32, 64), P(None, "tp", None)),
    ])
    def test_sharding_size_1_axis_collapse(self, mesh_config, logical_axes, shape, expected_pspec):
        mesh = build_mesh(mesh_config)
        rules = ShardingRules(mesh=mesh)

        actual_pspec = rules.resolve_pspec(logical_axes, shape)
        assert NamedSharding(mesh, actual_pspec).is_equivalent_to(NamedSharding(mesh, expected_pspec), ndim=len(shape))


    @pytest.mark.parametrize("dp, fsdp, tp", [
        (2, 4, 1),
        (1, 4, 2),
    ])
    def test_constrain(self, dp, fsdp, tp):
        mesh_config = MeshConfig(dp=dp, fsdp=fsdp, tp=tp)
        mesh = build_mesh(mesh_config)
        sharding_rules = ShardingRules(mesh=mesh)

        y = jax.jit(
            lambda: sharding_rules.constrain(jnp.zeros((16, 32, 128)), ("batch", None, None))
        )()

        assert y.sharding.is_equivalent_to(
            NamedSharding(mesh, P(("dp", "fsdp"), None, None)), ndim=3
        )
        assert y.addressable_data(0).shape == (16 // (dp * fsdp), 32, 128)