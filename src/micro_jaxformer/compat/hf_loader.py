from micro_jaxformer.config import ModelConfig, MeshConfig
from micro_jaxformer.model.transformer import Transformer
from micro_jaxformer.parallelism.sharding import ShardingRules, build_mesh, replicated_sharding
from micro_jaxformer.train_moe import generate

import jax
import jax.numpy as jnp
import jax.tree as jt
import jax.random as jr
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from flax import nnx

import numpy as np
import torch

from typing import Mapping, Any
from transformers import Qwen3Config, Qwen3ForCausalLM
from pathlib import Path
import json
from safetensors import safe_open
import ml_dtypes
from transformers import AutoTokenizer, AutoModelForCausalLM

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

def _load_qwen_3(cfg, *, dtype=jnp.bfloat16, param_dtype=jnp.float32) -> ModelConfig:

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
        return _load_qwen_3(hf_config, dtype=dtype, param_dtype=param_dtype)
    else:
        raise NotImplementedError(f"Unsupported model type: {hf_config["model_type"]}")


def _resolve_sharding(param: nnx.Param, mesh: Mesh) -> NamedSharding:
    return nnx.get_named_sharding(param, mesh).value

def _load_from_source(cfg: ModelConfig, source: _DictTensorSource | _SafeTensorDirSource, *, mesh=None, fold_ep_into_data=True):

    assigned_params = set()
    consumed_keys = set()
    def _assign(param: nnx.Param, key: str, *, transpose: bool = False):
        print(f"Processing key: {key}")
        arr = source.get(key)
        arr = arr.T if transpose else arr
        arr = np.ascontiguousarray(arr, dtype=param.dtype)
        assert arr.shape == param.shape
        if mesh is None:
            param[...] = jnp.asarray(arr, dtype=param.dtype)
        else:
            sharding = _resolve_sharding(param, mesh)
            param[...] = jax.make_array_from_callback(arr.shape, sharding, lambda idx: arr[idx])
        assigned_params.add(id(param))
        consumed_keys.add(key)

    if mesh is None:
        model = Transformer(cfg, rngs=nnx.Rngs(0))
    else:
        with jax.set_mesh(mesh):
            sharding_rules = ShardingRules(mesh, fold_ep_into_data=fold_ep_into_data)
            model = nnx.eval_shape(lambda: Transformer(cfg, rngs=nnx.Rngs(0), sharding_rules=sharding_rules))

    _assign(model.tok_emb.embedding, "model.embed_tokens.weight")
    for i, blk in enumerate(model.blk_layers):
        _assign(blk.attn.wq.kernel, f"model.layers.{i}.self_attn.q_proj.weight", transpose=True)
        _assign(blk.attn.wk.kernel, f"model.layers.{i}.self_attn.k_proj.weight", transpose=True)
        _assign(blk.attn.wv.kernel, f"model.layers.{i}.self_attn.v_proj.weight", transpose=True)
        _assign(blk.attn.wo.kernel, f"model.layers.{i}.self_attn.o_proj.weight", transpose=True)

        _assign(blk.attn.q_norm.scale, f"model.layers.{i}.self_attn.q_norm.weight")
        _assign(blk.attn.k_norm.scale, f"model.layers.{i}.self_attn.k_norm.weight")

        _assign(blk.mlp.gate.kernel, f"model.layers.{i}.mlp.gate_proj.weight", transpose=True)
        _assign(blk.mlp.up.kernel, f"model.layers.{i}.mlp.up_proj.weight", transpose=True)
        _assign(blk.mlp.down.kernel, f"model.layers.{i}.mlp.down_proj.weight", transpose=True)

        _assign(blk.attn_norm.scale, f"model.layers.{i}.input_layernorm.weight")
        _assign(blk.mlp_norm.scale, f"model.layers.{i}.post_attention_layernorm.weight")

    _assign(model.lm_head_norm.scale, "model.norm.weight")
    if not cfg.tie_word_embeddings:
        _assign(model.lm_head.kernel, "lm_head.weight", transpose=True)

    assert len(assigned_params) == len(jt.leaves(nnx.state(model, nnx.Param)))
    print(f"Leftover keys: {source.keys() - consumed_keys}")

    return model


def load_from_hf_state_dict(
    hf_config, state_dict,
    *, 
    dtype=jnp.bfloat16, param_dtype=jnp.float32,
    mesh=None, fold_ep_into_data=True
) -> tuple[Transformer, ModelConfig]:

    cfg = model_config_from_hf(hf_config, dtype=dtype, param_dtype=param_dtype)
    source = _DictTensorSource(state_dict)
    model = _load_from_source(cfg, source, mesh=mesh, fold_ep_into_data=fold_ep_into_data)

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
    return _load_from_source(cfg, source, mesh=mesh, fold_ep_into_data=fold_ep_into_data), cfg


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
    # repo_id = "Qwen/Qwen3-0.6B-Base"
    repo_id = "Qwen/Qwen3-1.7B-Base"
    mesh_config = MeshConfig(dp=1, fsdp=2, tp=2, ep=1, fold_ep_into_data=True)
    mesh = build_mesh(mesh_config)

    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    prompt = "The capital of France is"
    tokens_np = tokenizer(prompt, return_tensors="np")["input_ids"].astype(np.int64)

    hf_model = AutoModelForCausalLM.from_pretrained(
        repo_id, dtype=torch.float32
    ).eval()
    hf_model.set_attn_implementation("eager")

    with torch.no_grad():
        hf_logits = hf_model(torch.from_numpy(tokens_np)).logits.numpy()

    with jax.set_mesh(mesh):
        jax_model, model_config = load_from_hf_hub(
            repo_id, 
            dtype=jnp.float32, param_dtype=jnp.float32,
            mesh=mesh, fold_ep_into_data=mesh_config.fold_ep_into_data
        )
        tokens_jax = jax.device_put(
            jnp.asarray(tokens_np, dtype=jnp.int32),
            replicated_sharding(mesh)
        )
        with jax.default_matmul_precision("highest"):
            jax_logits = np.asarray(jax_model(tokens_jax))        

    max_diff = float(np.max(np.abs(jax_logits - hf_logits)))
    print(f"Max Diff: {max_diff}")

    hf_next = tokenizer.decode([int(np.argmax(hf_logits[0, -1]))])
    jax_next = tokenizer.decode([int(np.argmax(jax_logits[0, -1]))])
    print(f"next token hf: {hf_next}", f"next token jax: {jax_next}")

    rng = jr.key(1)
    out_ids = generate(jax_model, tokens_jax, max_new_tokens=32, temperature=0.0, rng=rng)
    print("Generated: ", tokenizer.decode(np.asarray(out_ids[0])))

    

    
