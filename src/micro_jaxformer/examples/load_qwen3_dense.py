from micro_jaxformer.config import MeshConfig
from micro_jaxformer.parallelism.sharding import build_mesh, replicated_sharding
from micro_jaxformer.train_moe import generate
from micro_jaxformer.compat.hf_loader import load_from_hf_hub

import jax
import jax.numpy as jnp
import jax.random as jr

import numpy as np
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM

if __name__ == '__main__':
    repo_id = "Qwen/Qwen3-1.7B-Base"
    mesh_config = MeshConfig(dp=1, fsdp=2, tp=2, ep=1, fold_ep_into_data=True)
    mesh = build_mesh(mesh_config)

    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    prompt = "Once upon a time, there was a"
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
    out_ids = generate(jax_model, tokens_jax, max_new_tokens=32, temperature=0.3, rng=rng)
    print("Generated: ", tokenizer.decode(np.asarray(out_ids[0])))