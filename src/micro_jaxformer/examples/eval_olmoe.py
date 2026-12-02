from micro_jaxformer.config import MeshConfig
from micro_jaxformer.compat.hf_loader import load_from_hf_dir
from micro_jaxformer.parallelism.sharding import build_mesh
from micro_jaxformer.eval.lm_eval_adapter import MicroJaxformerLM

import jax
import jax.numpy as jnp

from lm_eval import simple_evaluate
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path


if __name__ == '__main__':
    model_dir = Path.home() / "models/OLMoE-1B-7B-0125"
    mesh_config = MeshConfig(dp=1, fsdp=2, tp=2, ep=1, fold_ep_into_data=True)
    mesh = build_mesh(mesh_config)

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    with jax.set_mesh(mesh):
        jax_model, model_config = load_from_hf_dir(
            model_dir,
            dtype=jnp.float32, param_dtype=jnp.float32,
            mesh=mesh, fold_ep_into_data=mesh_config.fold_ep_into_data
        )
        adapter = MicroJaxformerLM(
            jax_model,
            tokenizer,
            max_length=2048,
            batch_size=8,
            mesh=mesh,
            fold_ep_into_data=mesh_config.fold_ep_into_data,
        )

        results = simple_evaluate(
            model=adapter,
            tasks=["arc_easy", "hellaswag"],
            num_fewshot=0,
            limit=None,
            log_samples=True,
        )

        for task, metrics in results["results"].items():
            print(f" {task}: acc={metrics.get('acc,none'):.3f}   acc_norm={metrics.get('acc_norm,none'):.3f}")