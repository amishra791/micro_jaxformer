from micro_jaxformer.config import ModelConfig
from micro_jaxformer.model.transformer import Transformer
from micro_jaxformer.parallelism.sharding import ShardingRules

import jax
import jax.numpy as jnp
import jax.tree as jt
from jax.sharding import Mesh, NamedSharding

from flax import nnx

import numpy as np
import torch

from typing import Mapping, Any
from pathlib import Path
import json
from safetensors import safe_open
import ml_dtypes

class _DictTensorSource:

    def __init__(self, state_dict: Mapping[str, Any]):
        self._state_dict = state_dict

    def keys(self):
        return set(self._state_dict.keys())

    def get(self, key):
        val = self._state_dict[key]
        if isinstance(val, np.ndarray):
            return val
        val = val.detach().cpu().contiguous()
        if val.dtype == torch.bfloat16:
            return val.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        return val.numpy()


class _SafeTensorDirSource:

    def __init__(self, model_dir: str | Path):
        self._model_dir = model_dir if isinstance(model_dir, Path) else Path(model_dir)
        safetensor_idx_file = self._model_dir / "model.safetensors.index.json"
        if safetensor_idx_file.exists():
            weight_map = json.loads(safetensor_idx_file.read_text(encoding="utf-8"))["weight_map"]
            self._key_to_file = {k: self._model_dir / fname for k, fname in weight_map.items()}
        else:
            safetensor_file = self._model_dir / "model.safetensors"
            assert safetensor_file.exists()
            with safe_open(safetensor_file, framework="np") as f:
                self._key_to_file = {k: safetensor_file for k in f.keys()}

    def keys(self):
        return set(self._key_to_file.keys())

    def get(self, key):
        file = self._key_to_file[key]
        with safe_open(file, framework="np") as f:
            return f.get_tensor(key)

def _load_qwen3_dense(cfg, *, dtype=jnp.bfloat16, param_dtype=jnp.float32) -> ModelConfig:

    if "rope_parameters" in cfg.keys():
        rope_theta = float(cfg["rope_parameters"]["rope_theta"])
    else:
        rope_theta = float(cfg["rope_theta"])

    return ModelConfig(
        d_model=cfg["hidden_size"],
        n_heads=cfg["num_attention_heads"],
        n_kv_heads=cfg["num_key_value_heads"],
        head_dim=cfg["head_dim"],
        d_ff=cfg["intermediate_size"],
        mlp_activation="swiglu",
        qk_norm=True,
        qk_norm_style="per_head",
        rms_norm_eps=float(cfg["rms_norm_eps"]),
        vocab_size=cfg["vocab_size"],
        n_layers=cfg["num_hidden_layers"],
        norm_style="pre",
        rope_theta=rope_theta,
        tie_word_embeddings=cfg["tie_word_embeddings"],
        dtype=dtype,
        param_dtype=param_dtype
    )

def _load_olmoe(
    cfg,
    *,
    dtype=jnp.bfloat16,
    param_dtype=jnp.float32,
    dispatch_mode="dropless",
) -> ModelConfig:

    if "rope_parameters" in cfg:
        rope_theta = float(cfg["rope_parameters"]["rope_theta"])
    else:
        rope_theta = float(cfg["rope_theta"])

    return ModelConfig(
        d_model=cfg["hidden_size"],
        n_heads=cfg["num_attention_heads"],
        n_kv_heads=cfg["num_key_value_heads"],
        head_dim=(
            cfg["hidden_size"] // cfg["num_attention_heads"]
        ),
        d_ff=cfg["intermediate_size"],
        mlp_activation="swiglu",
        qk_norm=True,
        qk_norm_style="full",
        rms_norm_eps=float(cfg["rms_norm_eps"]),
        vocab_size=cfg["vocab_size"],
        n_layers=cfg["num_hidden_layers"],
        norm_style="pre",
        rope_theta=rope_theta,
        tie_word_embeddings=cfg["tie_word_embeddings"],

        # MoE configuration
        n_experts=cfg["num_experts"],
        top_k=cfg["num_experts_per_tok"],
        d_expert=cfg["intermediate_size"],
        n_shared_experts=0,
        n_dense_prefix_layers=0,
        gate_score_fn="softmax",
        norm_topk_prob=cfg["norm_topk_prob"],
        balance_mode="none",
        aux_loss_coeff=cfg["router_aux_loss_coef"],
        z_loss_coeff=0.0,
        dispatch_mode=dispatch_mode,

        dtype=dtype,
        param_dtype=param_dtype,
    )


def model_config_from_hf(hf_config, *, dtype=jnp.bfloat16, param_dtype=jnp.float32, dispatch_mode="dropless") -> ModelConfig:

    if isinstance(hf_config, Mapping):
        hf_config = dict(hf_config)
    elif hasattr(hf_config, "to_dict"):
        hf_config = hf_config.to_dict()
    else:
        raise TypeError(f"hf_config has an incompatible type: {type(hf_config)}")

    if "model_type" not in hf_config:
        raise ValueError(f"Error loading model_type from config")
    elif hf_config["model_type"] == "qwen3":
        return _load_qwen3_dense(hf_config, dtype=dtype, param_dtype=param_dtype)
    elif hf_config["model_type"] == "olmoe":
            return _load_olmoe(hf_config, dtype=dtype, param_dtype=param_dtype, dispatch_mode=dispatch_mode)
    else:
        raise NotImplementedError(f"Unsupported model type: {hf_config["model_type"]}")


def _resolve_sharding(param: nnx.Param, mesh: Mesh) -> NamedSharding:
    return nnx.get_named_sharding(param, mesh).value


def _load_qwen3_dense_from_source(model: Transformer, assign):
    
    assign(model.tok_emb.embedding, "model.embed_tokens.weight")
    for i, blk in enumerate(model.blk_layers):
        assign(blk.attn.wq.kernel, f"model.layers.{i}.self_attn.q_proj.weight", transpose=True)
        assign(blk.attn.wk.kernel, f"model.layers.{i}.self_attn.k_proj.weight", transpose=True)
        assign(blk.attn.wv.kernel, f"model.layers.{i}.self_attn.v_proj.weight", transpose=True)
        assign(blk.attn.wo.kernel, f"model.layers.{i}.self_attn.o_proj.weight", transpose=True)

        assign(blk.attn.q_norm.scale, f"model.layers.{i}.self_attn.q_norm.weight")
        assign(blk.attn.k_norm.scale, f"model.layers.{i}.self_attn.k_norm.weight")

        assign(blk.mlp.gate.kernel, f"model.layers.{i}.mlp.gate_proj.weight", transpose=True)
        assign(blk.mlp.up.kernel, f"model.layers.{i}.mlp.up_proj.weight", transpose=True)
        assign(blk.mlp.down.kernel, f"model.layers.{i}.mlp.down_proj.weight", transpose=True)

        assign(blk.attn_norm.scale, f"model.layers.{i}.input_layernorm.weight")
        assign(blk.mlp_norm.scale, f"model.layers.{i}.post_attention_layernorm.weight")

    assign(model.lm_head_norm.scale, "model.norm.weight")
    if not model.cfg.tie_word_embeddings:
        assign(model.lm_head.kernel, "lm_head.weight", transpose=True)

def _load_olmoe_from_source(model: Transformer, assign, assign_stacked):
    
    assign(model.tok_emb.embedding, "model.embed_tokens.weight")
    for i, blk in enumerate(model.blk_layers):
        assign(blk.attn.wq.kernel, f"model.layers.{i}.self_attn.q_proj.weight", transpose=True)
        assign(blk.attn.wk.kernel, f"model.layers.{i}.self_attn.k_proj.weight", transpose=True)
        assign(blk.attn.wv.kernel, f"model.layers.{i}.self_attn.v_proj.weight", transpose=True)
        assign(blk.attn.wo.kernel, f"model.layers.{i}.self_attn.o_proj.weight", transpose=True)

        assign(blk.attn.q_norm.scale, f"model.layers.{i}.self_attn.q_norm.weight")
        assign(blk.attn.k_norm.scale, f"model.layers.{i}.self_attn.k_norm.weight")

        assign(blk.mlp.router.gate.kernel, f"model.layers.{i}.mlp.gate.weight", transpose=True)

        # Expert projections
        expert_projections = [
            (blk.mlp.w_gate, "gate_proj"),
            (blk.mlp.w_up, "up_proj"),
            (blk.mlp.w_down, "down_proj"),
        ]
        for param, projection in expert_projections:
            keys = [
                f"model.layers.{i}.mlp.experts.{e}.{projection}.weight"
                for e in range(model.cfg.n_experts)
            ]
            assign_stacked(param, keys, transpose=True)

        assign(blk.attn_norm.scale, f"model.layers.{i}.input_layernorm.weight")
        assign(blk.mlp_norm.scale, f"model.layers.{i}.post_attention_layernorm.weight")

    assign(model.lm_head_norm.scale, "model.norm.weight")
    if not model.cfg.tie_word_embeddings:
        assign(model.lm_head.kernel, "lm_head.weight", transpose=True)


def _load_from_source(cfg: ModelConfig, source: _DictTensorSource | _SafeTensorDirSource, *, hf_config, mesh=None, fold_ep_into_data=True):
    if isinstance(hf_config, Mapping):
        hf_config = dict(hf_config)
    elif hasattr(hf_config, "to_dict"):
        hf_config = hf_config.to_dict()
    else:
        raise TypeError(f"hf_config has an incompatible type: {type(hf_config)}")
    
    if "model_type" not in hf_config:
        raise ValueError(f"Error loading model_type from config")
    
    assigned_params = set()
    consumed_keys = set()

    def _assign_array(param: nnx.Param, arr: np.ndarray):
        arr = np.ascontiguousarray(arr, dtype=param.dtype)
        if arr.shape != param.shape:
            raise ValueError(f"Shape mismatch: {arr.shape} vs {param.shape}")
        if id(param) in assigned_params:
            raise RuntimeError(f"Param {id(param)} has already been assigned")

        if mesh is None:
            param[...] = jnp.asarray(arr, dtype=param.dtype)
        else:
            sharding = _resolve_sharding(param, mesh)
            param[...] = jax.make_array_from_callback(arr.shape, sharding, lambda idx: arr[idx])
        assigned_params.add(id(param))

    def _assign(param: nnx.Param, key: str, *, transpose: bool = False):
        arr = source.get(key)
        arr = arr.T if transpose else arr
        _assign_array(param, arr)
        consumed_keys.add(key)

    def _assign_stacked(param: nnx.Param, keys: list[str], *, transpose: bool = False):
        if len(keys) != param.shape[0]:
            raise ValueError(f"Expected {param.shape[0]} tensors but got {len(keys)}")

        arr = np.empty(param.shape, dtype=param.dtype)
        for i, key in enumerate(keys):
            weight = source.get(key)
            weight = weight.T if transpose else weight
            if weight.shape != arr[i].shape:
                raise ValueError(f"Shape mismatch: {weight.shape} vs {arr[i].shape}")

            arr[i] = weight

        _assign_array(param, arr)
        consumed_keys.update(keys)

    if mesh is None:
        model = nnx.eval_shape(lambda: Transformer(cfg, rngs=nnx.Rngs(0)))
    else:
        with jax.set_mesh(mesh):
            sharding_rules = ShardingRules(mesh, fold_ep_into_data=fold_ep_into_data)
            model = nnx.eval_shape(lambda: Transformer(cfg, rngs=nnx.Rngs(0), sharding_rules=sharding_rules))

    if hf_config["model_type"] == "qwen3":
        _load_qwen3_dense_from_source(model, _assign)
    elif hf_config["model_type"] == "olmoe":
        _load_olmoe_from_source(model, _assign, _assign_stacked)
    else:
        raise NotImplementedError(f"Unsupported model type: {hf_config["model_type"]}")

    assert len(assigned_params) == len(jt.leaves(nnx.state(model, nnx.Param)))
    print(f"Leftover keys: {source.keys() - consumed_keys}")

    return model


# def _load_from_source(cfg: ModelConfig, source: _DictTensorSource | _SafeTensorDirSource, *, mesh=None, fold_ep_into_data=True):

#     assigned_params = set()
#     consumed_keys = set()
#     def _assign(param: nnx.Param, key: str, *, transpose: bool = False):
#         print(f"Processing key: {key}")
#         arr = source.get(key)
#         arr = arr.T if transpose else arr
#         arr = np.ascontiguousarray(arr, dtype=param.dtype)
#         assert arr.shape == param.shape
#         if mesh is None:
#             param[...] = jnp.asarray(arr, dtype=param.dtype)
#         else:
#             sharding = _resolve_sharding(param, mesh)
#             param[...] = jax.make_array_from_callback(arr.shape, sharding, lambda idx: arr[idx])
#         assigned_params.add(id(param))
#         consumed_keys.add(key)

#     if mesh is None:
#         model = Transformer(cfg, rngs=nnx.Rngs(0))
#     else:
#         with jax.set_mesh(mesh):
#             sharding_rules = ShardingRules(mesh, fold_ep_into_data=fold_ep_into_data)
#             model = nnx.eval_shape(lambda: Transformer(cfg, rngs=nnx.Rngs(0), sharding_rules=sharding_rules))

#     _assign(model.tok_emb.embedding, "model.embed_tokens.weight")
#     for i, blk in enumerate(model.blk_layers):
#         _assign(blk.attn.wq.kernel, f"model.layers.{i}.self_attn.q_proj.weight", transpose=True)
#         _assign(blk.attn.wk.kernel, f"model.layers.{i}.self_attn.k_proj.weight", transpose=True)
#         _assign(blk.attn.wv.kernel, f"model.layers.{i}.self_attn.v_proj.weight", transpose=True)
#         _assign(blk.attn.wo.kernel, f"model.layers.{i}.self_attn.o_proj.weight", transpose=True)

#         _assign(blk.attn.q_norm.scale, f"model.layers.{i}.self_attn.q_norm.weight")
#         _assign(blk.attn.k_norm.scale, f"model.layers.{i}.self_attn.k_norm.weight")

#         _assign(blk.mlp.gate.kernel, f"model.layers.{i}.mlp.gate_proj.weight", transpose=True)
#         _assign(blk.mlp.up.kernel, f"model.layers.{i}.mlp.up_proj.weight", transpose=True)
#         _assign(blk.mlp.down.kernel, f"model.layers.{i}.mlp.down_proj.weight", transpose=True)

#         _assign(blk.attn_norm.scale, f"model.layers.{i}.input_layernorm.weight")
#         _assign(blk.mlp_norm.scale, f"model.layers.{i}.post_attention_layernorm.weight")

#     _assign(model.lm_head_norm.scale, "model.norm.weight")
#     if not cfg.tie_word_embeddings:
#         _assign(model.lm_head.kernel, "lm_head.weight", transpose=True)

#     assert len(assigned_params) == len(jt.leaves(nnx.state(model, nnx.Param)))
#     print(f"Leftover keys: {source.keys() - consumed_keys}")

#     return model


def load_from_hf_state_dict(
    hf_config, state_dict,
    *, 
    dtype=jnp.bfloat16, param_dtype=jnp.float32,
    mesh=None, fold_ep_into_data=True
) -> tuple[Transformer, ModelConfig]:

    cfg = model_config_from_hf(hf_config, dtype=dtype, param_dtype=param_dtype)
    source = _DictTensorSource(state_dict)
    model = _load_from_source(cfg, source, hf_config=hf_config, mesh=mesh, fold_ep_into_data=fold_ep_into_data)

    return model, cfg

def load_from_hf_dir(
    model_dir: str | Path,
    *,
    dtype=jnp.bfloat16, param_dtype=jnp.float32,
    mesh=None, fold_ep_into_data=True
) -> tuple[Transformer, ModelConfig]:
    model_dir = model_dir if isinstance(model_dir, Path) else Path(model_dir)
    config_file = model_dir / "config.json"
    hf_cfg = json.loads(config_file.read_text(encoding="utf-8"))
    cfg = model_config_from_hf(hf_cfg, dtype=dtype, param_dtype=param_dtype)
    source = _SafeTensorDirSource(model_dir=model_dir)
    return _load_from_source(cfg, source, hf_config=hf_cfg, mesh=mesh, fold_ep_into_data=fold_ep_into_data), cfg


def load_from_hf_hub(
    repo_id: str,
    *,
    revision: str | None = None, 
    cache_dir: str | Path | None = None,
    dtype=jnp.bfloat16, param_dtype=jnp.float32,
    mesh=None, fold_ep_into_data=True
) -> tuple[Transformer, ModelConfig]:
    from huggingface_hub import snapshot_download
    local_dir = snapshot_download(
        repo_id, revision=revision, cache_dir=cache_dir,
        allow_patterns=["config.json", "*.safetensors", "*.safetensors.index.json"]
    )
    return load_from_hf_dir(local_dir, dtype=dtype, param_dtype=param_dtype, mesh=mesh, fold_ep_into_data=fold_ep_into_data)
    


if __name__ == '__main__':
    from transformers import OlmoeConfig, OlmoeForCausalLM
    hf_config = OlmoeConfig(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=256,
        hidden_act="silu",
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        norm_topk_prob=False,
        tie_word_embeddings=False,
        attention_bias=False,
    )

    hf_model = OlmoeForCausalLM(hf_config)
    hf_model.eval()

    for key, value in hf_model.state_dict().items():
        if "layers.0.mlp" in key:
            print(key, value.shape)