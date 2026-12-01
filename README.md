WIP ....


### Running tests

Run all tests: `python -m pytest -v`
Run all tests in a file: `python -m pytest -v tests/test_transformer.py`
Run tests with 8 device cpu: `JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=8" python -m pytest -v tests/test_sharding_dp.py`