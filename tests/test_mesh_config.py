from micro_jaxformer.config import MeshConfig
from micro_jaxformer.parallelism.sharding import build_mesh

import jax
from jax.sharding import Mesh, PartitionSpec as P

import pytest
import re

def test_smoke():
    # all unit tests in file assume that device count is 16
    # pass in JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=16"
    assert jax.device_count() == 16

class TestMeshConfig:

    @pytest.mark.parametrize("dp, fsdp, tp, all_device_axis_1, all_device_axis_2", [
        (1, -1, -1, "fsdp", "tp"),
        (-1, 1, -1, "dp", "tp"),
        (-1, -1, 1, "dp", "fsdp"),
        (-1, -1, -1, "dp", "fsdp"),
    ])
    def test_invalid_config_multiple_axes_all_devices(self, dp, fsdp, tp, all_device_axis_1, all_device_axis_2):
        expected = f"Both {all_device_axis_1} and {all_device_axis_2} can't be -1 (all devices)."
        with pytest.raises(ValueError, match=re.escape(expected)):
            _ = MeshConfig(dp=dp, fsdp=fsdp, tp=tp)


    @pytest.mark.parametrize("dp, fsdp, tp, all_device_axis_name, num_remaining_devices", [
        (-1, 3, 1, "dp", 3),
        (3, -1, 1, "fsdp", 3),
        (2, 3, -1, "tp", 6)
    ])
    def test_build_mesh_all_devices_divisibility_error(self, dp, fsdp, tp, all_device_axis_name, num_remaining_devices):
        expected = f"16 needs to be divisible by {num_remaining_devices} if {all_device_axis_name} is set to -1"
        with pytest.raises(ValueError, match=re.escape(expected)):
            cfg = MeshConfig(dp=dp, fsdp=fsdp, tp=tp)
            _ = build_mesh(cfg)

    @pytest.mark.parametrize("dp, fsdp, tp, expected_shape", [
        (2, -1, 1, {'dp': 2, 'fsdp': 8, 'tp': 1, 'ep': 1}),
        (2, -1, 2, {'dp': 2, 'fsdp': 4, 'tp': 2, 'ep': 1}),
        (4, -1, 2, {'dp': 4, 'fsdp': 2, 'tp': 2, 'ep': 1}),
    ])
    def test_build_mesh_all_devices(self, dp, fsdp, tp, expected_shape):
        cfg = MeshConfig(dp=dp, fsdp=fsdp, tp=tp)
        mesh = build_mesh(cfg)

        assert mesh.shape == expected_shape

    def test_build_mesh_subset_devices(self):
        cfg = MeshConfig(dp=2, fsdp=3)
        mesh = build_mesh(cfg)

        assert mesh.shape == {'dp': 2, 'fsdp': 3, 'tp': 1, 'ep': 1}

    def test_build_mesh_dp_greater_than_devices(self):
        cfg = MeshConfig(dp=20)

        expected = f"Config devices: 20 can't be greater than the number of devices: 16"
        with pytest.raises(ValueError, match=re.escape(expected)):
            _ = build_mesh(cfg)

    @pytest.mark.parametrize("dp", [
        (0),
        (-2),
    ])
    def test_mesh_config_invalid_dp(self, dp):
        expected = f"Invalid dp config: {dp}"
        with pytest.raises(ValueError, match=re.escape(expected)):
            _ = MeshConfig(dp=dp)