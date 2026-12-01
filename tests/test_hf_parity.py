from micro_jaxformer.compat.hf_loader import load_from_hf_state_dict
from micro_jaxformer.config import MeshConfig
from micro_jaxformer.parallelism.sharding import build_mesh

from transformers import Qwen3Config, Qwen3ForCausalLM

import jax
import jax.numpy as jnp

import numpy as np
import torch

class TestQwen3Dense:

    def test_toy_config(self):
        hf_config = Qwen3Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=16,
            tie_word_embeddings=False,
            rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0}
        )
        hf_config._attn_implementation = "eager"
        hf_model = Qwen3ForCausalLM(hf_config).to(torch.float32).eval()
    
        rng = np.random.default_rng()
        tokens_np = rng.integers(0, hf_config.vocab_size, size=(2, 16), dtype=np.int64)
    
        with torch.no_grad():
            hf_logits = hf_model(torch.from_numpy(tokens_np)).logits.numpy()
    
        jax_model = load_from_hf_state_dict(hf_config, hf_model.state_dict(), dtype=jnp.float32, param_dtype=jnp.float32)
    
        with jax.default_matmul_precision("highest"):
            jax_logits = np.asarray(jax_model(jnp.asarray(tokens_np, dtype=jnp.int32)))
    
        max_diff = float(np.max(np.abs(jax_logits - hf_logits)))
        assert max_diff < 1e-4

    def test_toy_config_sharded_model_is_sharded(self):
        hf_config = Qwen3Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=16,
            tie_word_embeddings=False,
            rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0}
        )
        hf_config._attn_implementation = "eager"
        hf_model = Qwen3ForCausalLM(hf_config).to(torch.float32).eval()
    
        rng = np.random.default_rng()
        tokens_np = rng.integers(0, hf_config.vocab_size, size=(2, 16), dtype=np.int64)
    
        with torch.no_grad():
            hf_logits = hf_model(torch.from_numpy(tokens_np)).logits.numpy()
    
        # jax_model = load_from_hf_state_dict(hf_config, hf_model.state_dict(), dtype=jnp.float32, param_dtype=jnp.float32)
        mesh_config = MeshConfig(dp=1, fsdp=2, tp=2, ep=1, fold_ep_into_data=True)
        mesh = build_mesh(mesh_config)
    
        with jax.set_mesh(mesh):
            jax_model, _ = load_from_hf_state_dict(
                hf_config, hf_model.state_dict(), 
                dtype=jnp.float32, param_dtype=jnp.float32,
                mesh=mesh, fold_ep_into_data=mesh_config.fold_ep_into_data
            )
    
            assert jax_model.tok_emb.embedding[...].addressable_data(0).shape == (256 // 2, 64 // 2)
    

    def test_toy_config_sharded_model_parity_hf_model(self):
        hf_config = Qwen3Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=16,
            tie_word_embeddings=False,
            rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0}
        )
        hf_config._attn_implementation = "eager"
        hf_model = Qwen3ForCausalLM(hf_config).to(torch.float32).eval()
    
        rng = np.random.default_rng()
        tokens_np = rng.integers(0, hf_config.vocab_size, size=(2, 16), dtype=np.int64)
    
        with torch.no_grad():
            hf_logits = hf_model(torch.from_numpy(tokens_np)).logits.numpy()

        mesh_config = MeshConfig(dp=1, fsdp=2, tp=2, ep=1, fold_ep_into_data=True)
        mesh = build_mesh(mesh_config)
    
        with jax.set_mesh(mesh):
            jax_model, _ = load_from_hf_state_dict(
                hf_config, hf_model.state_dict(), 
                dtype=jnp.float32, param_dtype=jnp.float32,
                mesh=mesh, fold_ep_into_data=mesh_config.fold_ep_into_data
            )
    
            with jax.default_matmul_precision("highest"):
                jax_logits = np.asarray(jax_model(jnp.asarray(tokens_np, dtype=jnp.int32)))
    
        max_diff = float(np.max(np.abs(jax_logits - hf_logits)))
        assert max_diff < 1e-4