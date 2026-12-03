from micro_jaxformer.config import DataConfig

import json
from pathlib import Path
import tiktoken

import numpy as np

import jax
import jax.numpy as jnp

from typing import NamedTuple, Iterator


_DATA_DIR = Path(__file__).parent

class Batch(NamedTuple):
    tokens: jax.Array
    targets: jax.Array

def load_meta_file(cfg: DataConfig):
    meta_path = _DATA_DIR / cfg.data_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    return meta

def build_dataloader(cfg: DataConfig, split: str, *, vocab_size: int = 50257) -> Iterator[Batch]:
    
    assert cfg.data_dir is not None

    meta = load_meta_file(cfg)

    split_path = _DATA_DIR / cfg.data_dir / f"{split}.bin"
    tokens_fp = np.memmap(split_path, dtype=np.dtype(meta['dtype']), mode="r")

    N = len(tokens_fp)
    S = cfg.seq_len
    B = cfg.batch_size

    assert N >= S + 1, f"Number of tokens {N} needs to be greater than the context length {S} for training"

    np_rng = np.random.default_rng(cfg.seed)

    while True:
        start_idx = np_rng.integers(0, N - S, size=B)
        batched_idx_slices = start_idx[:, None] + np.arange(S + 1)[None, :]
        batched_tokens = tokens_fp[batched_idx_slices].astype(np.int32)

        yield Batch(tokens=jnp.asarray(batched_tokens[:, :-1]), targets=np.asarray(batched_tokens[:, 1:]))


if __name__ == '__main__':

    dataset_name = "fineweb-edu"
    data_dir = Path(__file__).parent / dataset_name
    data_config = DataConfig(
        data_dir=data_dir
    )

    dataloader = build_dataloader(data_config, 'train')
    batch = next(dataloader)
    print(batch.tokens.shape, batch.targets.shape)

    enc = tiktoken.get_encoding("gpt2")
    print(enc.decode_batch(batch.tokens.tolist()))
