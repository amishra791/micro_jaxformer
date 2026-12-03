from typing import Mapping

from datasets import load_dataset
from pathlib import Path
import json
import tiktoken
import itertools
from tqdm.auto import tqdm

import numpy as np


def tokenize_documents(
    dataset_iter,
    out_bin_path: Path,
    num_tokens: int,
    tokenizer_name: str = "gpt2",
    chunk_examples: int = 10000
) -> dict:

    enc = tiktoken.get_encoding(tokenizer_name)
    encoding_dtype = np.uint16 if enc.n_vocab <= 65536 else np.uint32
    eot = np.asarray([enc.eot_token], dtype=encoding_dtype)
    
    total_utf8_bytes = 0
    processed_tokens = 0
    total_examples = 0
    with (
        out_bin_path.open("wb") as f,
        tqdm(
            total=num_tokens,
            desc=out_bin_path.name,
            unit="tok",
            unit_scale=True,
        ) as pbar,
    ):
        for chunk in itertools.batched(dataset_iter, chunk_examples):
            chunk_encoding = enc.encode_ordinary_batch(chunk)

            for example, tokens in zip(chunk, chunk_encoding, strict=True):
                encoding = np.concatenate([
                    np.asarray(tokens, dtype=encoding_dtype),
                    eot,
                ])

                encoding.tofile(f)

                processed_tokens += encoding.size
                total_examples += 1
                total_utf8_bytes += len(example.encode("utf-8"))

                pbar.update(encoding.size)

                if processed_tokens >= num_tokens:
                    break

            if processed_tokens >= num_tokens:
                break

    return {
        'file': out_bin_path.name,
        'num_examples': total_examples,
        'total_tokens': processed_tokens,
        'total_utf8_bytes': total_utf8_bytes,
        'dtype': np.dtype(encoding_dtype).str
    }


def prepare_dataset(
        dataset_iter,
        splits: Mapping[str, float], 
        out_dir: Path,
        tokenizer_name: str = "gpt2",
        num_tokens: int = 1_000_000_000,
    ) -> dict:

    out_dir.mkdir(parents=True, exist_ok=True)

    out_meta = {'file': out_dir.name, 'num_examples': 0, 'total_tokens': 0, 'total_utf8_bytes': 0, 'split_stats': dict()}
    for split, fraction_total in splits.items():
        num_split_tokens = int(num_tokens * fraction_total)
        split_meta = tokenize_documents(dataset_iter, out_dir / f"{split}.bin", num_split_tokens, tokenizer_name)
        out_meta['num_examples'] += split_meta['num_examples']
        out_meta['total_tokens'] += split_meta['total_tokens']
        out_meta['total_utf8_bytes'] += split_meta['total_utf8_bytes']
        out_meta['split_stats'][split] = split_meta
        if 'dtype' not in out_meta:
            out_meta['dtype'] = split_meta['dtype']
        assert out_meta['dtype'] == split_meta['dtype'], f"{out_meta['dtype']} should match {split_meta['dtype']}"


    meta_path = out_dir / "meta.json"
    meta_path.write_text(json.dumps(out_meta, indent=4), encoding="utf-8")
     
    return out_meta


if __name__ == '__main__':

    parent_data_dir = Path(__file__).resolve().parent
    out_dir = parent_data_dir / "fineweb-edu"

    tokenizer_name = "gpt2"

    dataset = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    dataset_iter = (example["text"] for example in dataset)
    
    for example in dataset:
        print(example.keys())
        break

    splits = {
        'train': 0.995,
        'validation': 0.005 
    }

    prepare_dataset(dataset_iter, splits, out_dir, tokenizer_name, num_tokens = 1_000_000_000)

