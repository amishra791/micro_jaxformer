from micro_jaxformer.model.transformer import Transformer
from micro_jaxformer.config import MeshConfig
from micro_jaxformer.parallelism.sharding import batch_sharding
from micro_jaxformer.compat.hf_loader import load_from_hf_hub
from micro_jaxformer.parallelism.sharding import ShardingRules, build_mesh

import jax
from jax.sharding import Mesh
import jax.numpy as jnp
import jax.nn as nn

from flax import nnx
import numpy as np

from lm_eval.api.model import TemplateLM
from lm_eval.api.instance import Instance
from lm_eval import simple_evaluate

from transformers import AutoTokenizer, AutoModelForCausalLM



@nnx.jit
def _score_batch(model, input_ids, target_ids):
    logits = model(input_ids)
    log_probs = nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    tok_lp = jnp.take_along_axis(log_probs, target_ids[..., None], axis=-1)[..., 0]
    is_greedy = jnp.argmax(logits, axis=-1) == target_ids
    return tok_lp, is_greedy

class MicroJaxformerLM(TemplateLM):

    def __init__(
        self, model: Transformer, tokenizer, 
        *,
        max_length: int = 2048,
        batch_size: int = 8,
        seq_buckets: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048),
        mesh: Mesh | None = None,
        fold_ep_into_data: bool = True,
        max_gen_toks: int = 256
    ):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.seq_buckets = seq_buckets
        self.mesh = mesh
        self.batch_size = batch_size
        self.fold_ep_into_data = fold_ep_into_data
        self.pad_token_id = self.tokenizer.pad_token_id


    def _loglikelihood_tokens(
        self, requests: list[tuple[tuple[str, str], list[int], list[int]]], **kwargs
    ) -> list[tuple[float, bool]]:

        if not requests:
            return []

        results = [() for _ in range(len(requests))]

        processed = []

        for i, request in enumerate(requests):
            _, context_enc, continuation_enc = request
            full_enc = context_enc + continuation_enc
            if len(full_enc) > self.max_length + 1:
                full_enc = full_enc[-(self.max_length + 1):]

            input, target = full_enc[:-1], full_enc[1:]
            input_len = len(input)
            continuation_len = min(len(continuation_enc), input_len)
            start = input_len - continuation_len
            end = input_len

            processed.append((i, input, target, start, end))

        processed.sort(key=lambda item: item[4])

        for i in range(0, len(processed), self.batch_size):
            chunk = processed[i : i + self.batch_size]
            s_bucket = next(b for b in self.seq_buckets if b >= chunk[-1][4])
            input_arr = np.full((self.batch_size, s_bucket), self.pad_token_id, dtype=np.int32)
            target_arr = np.full((self.batch_size, s_bucket), self.pad_token_id, dtype=np.int32)

            for r, (_, input, target, _, end) in enumerate(chunk):
                input_arr[r, :end] = input
                target_arr[r, :end] = target

            if self.mesh is not None:
                input_arr = jax.device_put(jnp.asarray(input_arr), batch_sharding(self.mesh, fold_ep_into_data=self.fold_ep_into_data))
                target_arr = jax.device_put(jnp.asarray(target_arr), batch_sharding(self.mesh, fold_ep_into_data=self.fold_ep_into_data))
            else:
                input_arr = jnp.asarray(input_arr)
                target_arr = jnp.asarray(target_arr)

            tok_lp, is_greedy_tok = _score_batch(self.model, input_arr, target_arr)

            for r in range(len(chunk)):
                item = chunk[r]
                start, end = item[3], item[4]
                lp = float(tok_lp[r, start:end].sum())
                greedy = bool(is_greedy_tok[r, start:end].all())

                original_idx = item[0]
                results[original_idx] = (lp, greedy)

        return results

    @property
    def eot_token_id(self) -> int:
        return self.tokenizer.eot_token_id

    def tok_encode(
        self, string: str, add_special_tokens: bool | None = None, **kwargs
    ) -> list[int]:
        """Tokenize a string and return a list of token IDs.

        Must handle strings that already contain the BOS token when
        ``add_special_tokens`` is None. Otherwise, uses the flag as given.
        """
        return self.tokenizer.encode(string, add_special_tokens=bool(add_special_tokens))

    def loglikelihood_rolling(
        self, requests, disable_tqdm: bool = False
    ) -> list[float]:
        raise NotImplementedError()

    def generate_until(self, requests, disable_tqdm: bool = False) -> list[str]:
        raise NotImplementedError()


if __name__ == '__main__':

    repo_id = "Qwen/Qwen3-0.6B-Base"
    mesh_config = MeshConfig(dp=1, fsdp=2, tp=2, ep=1, fold_ep_into_data=True)
    mesh = build_mesh(mesh_config)

    tokenizer = AutoTokenizer.from_pretrained(repo_id)

    with jax.set_mesh(mesh):
        jax_model, model_config = load_from_hf_hub(
            repo_id, 
            dtype=jnp.float32, param_dtype=jnp.float32,
            mesh=mesh, fold_ep_into_data=mesh_config.fold_ep_into_data
        )
        adapter = MicroJaxformerLM(
            jax_model,
            tokenizer,
            max_length=2048,
            batch_size=8,
            mesh=mesh
        )

        results = simple_evaluate(
            model=adapter,
            tasks=["arc_easy", "hellaswag"],
            num_fewshot=0,
            limit=50
        )

        for task, metrics in results["results"].items():
            print(f" {task}: acc={metrics.get('acc,none'):.3f}   acc_norm={metrics.get('acc_norm,none'):.3f}")
