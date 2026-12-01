# Micro JAXFormer

A compact research-oriented transformer implementation exploring composable distributed training, explicit expert dispatch, and pretrained checkpoint interoperability on TPUs.

The long-term goal of this repo is to be a pretrainig codebase for xxxM/xB parameter class of LLMs.

#### Current Status



### Installation
Install dependencies: `pip install -e ".[dev,hf,eval,data]"`

## Development Notes

### Running tests

Run all tests: `python -m pytest -v`
Run all tests in a file: `python -m pytest -v tests/test_transformer.py`

Some tests, specifically the ones constructing sharded models with 2D/3D/4D parallelism mock the number of devices. 
For example to run a test with a 8 device cpu: `JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=16" python -m pytest -v tests/test_sharding_dp.py`