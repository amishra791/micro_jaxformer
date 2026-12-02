from micro_jaxformer.model.transformer import Transformer
from micro_jaxformer.parallelism.sharding import batch_sharding

import jax
from jax.sharding import Mesh
import jax.numpy as jnp
import jax.nn as nn

from flax import nnx
import numpy as np

from lm_eval.api.model import TemplateLM
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm.auto import tqdm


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

        for i in tqdm(
            range(0, len(processed), self.batch_size),
            desc="Scoring batches",
            unit="batch",
            disable=kwargs.get("disable_tqdm", False),
        ):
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
