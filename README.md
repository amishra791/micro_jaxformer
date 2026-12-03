# Micro JAXFormer

A compact research-oriented transformer implementation exploring composable distributed training, explicit expert dispatch, and pretrained checkpoint interoperability on TPUs.

The long-term goal of this repo is to be a pretrainig codebase for xxxM/xB parameter class of LLMs.


## Loading and Evaluating Hugging Face Models

Micro-Jaxformer supports loading pretrained Hugging Face checkpoints
into its native JAX/Flax implementation, with configurable model sharding
and downstream evaluation through the
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

### Loading Pretrained Models

Load Qwen3-1.7B-Base with sharded weights on a TPU v4-8:

```bash
python src/micro_jaxformer/examples/load_qwen3_dense.py
```

### Downstream Evaluation

Evaluate pretrained dense and MoE models on HellaSwag and ARC-Easy.

**Qwen3-0.6B-Base**

```bash
python src/micro_jaxformer/examples/eval_qwen3_dense.py
```

**OLMoE-1B-7B**

```bash
python src/micro_jaxformer/examples/olmoe_eval/eval_olmoe.py
```

### Evaluation Results

| Model | Architecture | HellaSwag (acc_norm) | ARC-Easy (acc_norm) |
|:---|:---|---:|---:|
| Qwen3-0.6B-Base | Dense | 53.7% | 58.0% |
| OLMoE-1B-7B-0125 | MoE | 78.2% | 76.8% |

Qwen3 results use a 50-example evaluation limit per benchmark.
OLMoE results use the full benchmark datasets.



## Pretraining Experiments

Models are trained from scratch on FineWeb-Edu using a GPT-2
tokenizer and a Llama-style transformer architecture with RoPE,
GQA, RMSNorm, QK normalization, SwiGLU, and tied embeddings.

**Training Setup**

- Hardware: TPU v4-8
- Parallelism: FSDP=2, TP=2
- Precision: BF16 compute, FP32 parameters
- Global batch size: 16
- Sequence length: 1024
- Optimizer: AdamW (β1=0.9, β2=0.95)
- LR schedule: Warmup-Stable-Decay (2% warmup, 10% decay)
- Peak learning rate: 1e-3

### Dense Scaling

Three dense transformers are trained on 500M tokens each using
identical optimization and data configurations.

| Model | Layers | Width | Total Params | Non-Emb. Params | Val. CE ↓ | Throughput ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Dense-S | 6 | 256 | 17.60M | 4.72M | 4.0860 | 515K tok/s |
| Dense-M | 8 | 512 | 50.93M | 25.18M | 3.7628 | 198K tok/s |
| Dense-L | 12 | 768 | 123.59M | 84.96M | 3.5908 | 83K tok/s |

<p align="center">
  <img src="src/micro_jaxformer/experiments/plots/dense_scaling_500000000/train_ce_loss.png" width="49%" alt="Dense scaling training loss">
  <img src="src/micro_jaxformer/experiments/plots/dense_scaling_500000000/val_loss.png" width="49%" alt="Dense scaling validation loss">
</p>

Increasing model capacity consistently improves validation loss
at a fixed token budget. All three models exhibit substantial
loss reductions during the final learning rate decay phase.

### Dense vs. Mixture-of-Experts

Dense and MoE transformers are compared at approximately matched
activated parameter counts over 100M training tokens.

Both MoE variants use:

- 8 transformer layers with a model dimension of 512
- 1 dense prefix layer and 7 MoE layers
- 16 routed experts per MoE layer
- Dropless top-2 routing
- Expert intermediate dimension of 768
- Softmax gating with normalized top-k weights

| Model | Total Params | Active Params | Active Non-Emb. | Val. CE ↓ | Throughput ↑ |
|---|---:|---:|---:|---:|---:|
| Dense | 50.93M | 50.93M | 25.18M | 4.1227 | 209K tok/s |
| MoE (aux loss) | 166.59M | 50.99M | 25.23M | 4.0835 | 144K tok/s |
| MoE (aux-free) | 166.59M | 50.99M | 25.23M | 4.0813 | 143K tok/s |

<p align="center">
  <img src="src/micro_jaxformer/experiments/plots/architecture_comparison_100m/val_loss.png" width="75%" alt="Dense vs MoE validation loss">
</p>

MoE increases total parameter capacity by 3.27x at approximately
matched activated parameter counts, achieving lower validation
loss at the cost of reduced training throughput.

### Auxiliary-Loss-Free Expert Balancing

We compare auxiliary-loss-based load balancing against
auxiliary-loss-free routing using dynamic expert bias updates.

<p align="center">
  <img src="src/micro_jaxformer/experiments/plots/architecture_comparison_100m/load_entropy.png" width="49%" alt="Normalized expert load entropy">
  <img src="src/micro_jaxformer/experiments/plots/architecture_comparison_100m/max_load_violation.png" width="49%" alt="Maximum expert load violation">
</p>

Auxiliary-loss-free routing exhibits greater initial load
imbalance but achieves substantially more uniform expert
utilization later in training, without an explicit
load-balancing term in the optimization objective.

| Routing Metric | Aux Loss | Aux-Free |
|---|---:|---:|
| Mean normalized load entropy ↑ | 0.9796 | **0.9972** |
| Worst-layer max load violation ↓ | 2.0083 | **0.4508** |
| Dropped assignments | 0% | 0% |

Routing metrics are averaged over the final 20 logged training
batches. Auxiliary-loss-free routing reduces worst-layer load
violation by **77.6%** while achieving comparable validation loss.

<p align="center">
  <img src="src/micro_jaxformer/experiments/plots/architecture_comparison_100m/moe_16e_expert_load.png" width="49%" alt="Auxiliary loss expert utilization">
  <img src="src/micro_jaxformer/experiments/plots/architecture_comparison_100m/moe_16e_aux_free_expert_load.png" width="49%" alt="Auxiliary-loss-free expert utilization">
</p>

All experiment configurations, launch scripts, raw metrics, and
visualizations are available in the
[experiments directory](src/micro_jaxformer/experiments).


## Installation
Install dependencies: `pip install -e ".[dev,hf,eval,data]"`

## Development Notes

### Running tests

Run all tests: `python -m pytest -v`
Run all tests in a file: `python -m pytest -v tests/test_transformer.py`

Some tests, specifically the ones constructing sharded models with 2D/3D/4D parallelism mock the number of devices. 
For example to run a test with a 8 device cpu: `JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=16" python -m pytest -v tests/test_sharding_dp.py`