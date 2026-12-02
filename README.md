# Micro JAXFormer

A compact research-oriented transformer implementation exploring composable distributed training, explicit expert dispatch, and pretrained checkpoint interoperability on TPUs.

The long-term goal of this repo is to be a pretrainig codebase for xxxM/xB parameter class of LLMs.

### Example Scripts

Loading Qwen3 1.7B Base sharded across a v4-8 device: 

`python src/micro_jaxformer/examples/load_qwen3_dense.py`

Evaluating Qwen3 0.6B Base on HellaSwag and ArcEasy: 

`python src/micro_jaxformer/examples/eval_qwen3_dense.py`

Evaluating OLMoE-1B-7B on HellaSwag and ArcEasy: 

`python src/micro_jaxformer/examples/olmoe_eval/eval_olmoe.py`


| Model | Benchmark | Accuracy | Normalized Accuracy |
|---|---|---:|---:|
| Qwen3-0.6B-Base | ARC-Easy | 65.4% | 58.0% |
| Qwen3-0.6B-Base | HellaSwag | 41.0% | 53.7% |
| OLMoE-1B-7B-0125 | ARC-Easy | 76.9% | 76.8% |
| OLMoE-1B-7B-0125 | HellaSwag | 58.5% | 78.2% |


### Installation
Install dependencies: `pip install -e ".[dev,hf,eval,data]"`

## Development Notes

### Running tests

Run all tests: `python -m pytest -v`
Run all tests in a file: `python -m pytest -v tests/test_transformer.py`

Some tests, specifically the ones constructing sharded models with 2D/3D/4D parallelism mock the number of devices. 
For example to run a test with a 8 device cpu: `JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=16" python -m pytest -v tests/test_sharding_dp.py`