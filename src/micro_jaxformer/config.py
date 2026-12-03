from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp

@dataclass(frozen=True, kw_only=True)
class ModelConfig: 

    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    mlp_activation: Literal["swiglu",  "relu2"] = "swiglu"
    qk_norm: bool = True
    qk_norm_style: Literal["per_head", "full"] = "full"
    rms_norm_eps: float = 1e-6
    vocab_size: int
    n_layers: int
    norm_style: Literal["pre", "peri"] = "pre"
    rope_theta: float = 1e5
    tie_word_embeddings: bool = False

    # compute/activation dtype
    dtype: jnp.dtype = jnp.bfloat16

    # master weight dtype
    param_dtype: jnp.dtype = jnp.float32

    # MoE configs
    n_experts: int = 0
    top_k: int = 2
    d_expert: int | None = None
    n_shared_experts: int = 0
    # if set > 0, first L_dense layers use DenseMLP instead of MoE
    n_dense_prefix_layers: int = 0
    gate_score_fn: Literal["softmax", "sigmoid"] = "softmax"
    norm_topk_prob: bool = True
    capacity_factor: float = 1.25
    balance_mode: Literal["none", "aux_loss", "aux_loss_free"] = "aux_loss"
    aux_loss_coeff: float =1e-2
    z_loss_coeff: float = 1e-3
    bias_update_rate: float = 1e-3
    dispatch_mode: Literal["padded", "dropless"] = "padded"



    def __post_init__(self):
        if self.mlp_activation not in ['swiglu', 'relu2']:
            raise ValueError(f"{self.mlp_activation} not one of the supported values: {['swiglu', 'relu2']}")
        if self.n_heads < self.n_kv_heads or self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"{self.n_heads} needs to be divisible by {self.n_kv_heads}")

        if self.n_experts > 0:
            if not (1 <= self.top_k <= self.n_experts):
                raise ValueError(f"active routed experts: {self.top_k} should be >= 1 and <= {self.n_experts}")

            if not (0 <= self.n_dense_prefix_layers <= self.n_layers):
                raise ValueError(f"number of dense prefix layers: {self.n_dense_prefix_layers} should be >= 0 and <= {self.n_layers}")
        
@dataclass(frozen=True)
class OptimConfig:
    lr: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.0
    beta2: float = 0.95 
    eps: float = 1e-8

    schedule: Literal["constant", "cosine", "wsd"] = "constant"
    warmup_steps: int = 0
    decay_steps: int = 0
    min_lr: float = 0.0
    grad_clip_norm: float | None = 1.0

@dataclass(frozen=True)
class DataConfig:
    # if a directory is not passed, use synthetic data
    data_dir: str | None = None
    tokenizer_name: str = "gpt2"
    seq_len: int = 256
    batch_size: int = 32
    seed: int = 42

    def __post_init__(self):
        if self.seq_len < 1: 
            raise ValueError(f"{self.seq_len} needs to be >= 1")
        if self.batch_size < 1: 
            raise ValueError(f"{self.batch_size} needs to be >= 1")
        if self.tokenizer_name == '':
            raise ValueError(f"{self.tokenizer_name} can't be an empty string")


@dataclass(frozen=True)
class TrainConfig: 
    max_steps: int = 1000
    eval_every: int = 100
    num_eval_batches: int = 20
    log_every: int = 40
    seed: int = 42
    generate_samples: bool = False


@dataclass(frozen=True)
class MeshConfig: 
    # if set to -1, use all devices
    dp: int = 1
    fsdp: int = 1
    tp: int = 1
    ep: int = 1
    fold_ep_into_data: bool = True

    def __post_init__(self):
        all_devices_axis_name = None
        for axis_name, axis in zip(["dp", "fsdp", "ep", "tp"], [self.dp, self.fsdp, self.ep, self.tp]):
            if axis == -1:
                if all_devices_axis_name is not None:
                    raise ValueError(f"Both {all_devices_axis_name} and {axis_name} can't be -1 (all devices).")
                else:
                    all_devices_axis_name = axis_name

            elif not axis >= 1:
                raise ValueError(f"Invalid {axis_name} config: {axis}")
