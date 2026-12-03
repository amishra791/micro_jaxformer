import tiktoken

from typing import Iterable, Mapping
from pathlib import Path
import itertools
import json
import argparse

import numpy as np

from datasets import load_dataset, get_dataset_split_names

def tokenize_documents(
    docs: Iterable[str],
    out_bin_path: Path,
    tokenizer_name: str = "gpt2",
    chunk_docs: int = 10000
) -> dict:

    enc = tiktoken.get_encoding(tokenizer_name)
    chunked_docs = itertools.batched(docs, chunk_docs)
    encoding_dtype = np.uint16 if enc.n_vocab <= 65536 else np.uint32

    eot = np.asarray([enc.eot_token], dtype=encoding_dtype)
    
    total_utf8_bytes = 0
    total_tokens = 0
    total_docs = 0
    with out_bin_path.open("wb") as f:
        for chunk in chunked_docs:
            total_docs += len(chunk)
            total_utf8_bytes += sum(len(doc.encode("utf-8")) for doc in chunk)
            chunk_encoding = enc.encode_batch(chunk)
            flattened_encoding = np.concatenate([
                np.concatenate([
                    np.asarray(tokens, dtype=encoding_dtype),
                    eot,
                ])
                for tokens in chunk_encoding
            ])
            total_tokens += flattened_encoding.shape[0]
            flattened_encoding.tofile(f)

    return {
        'file': out_bin_path.name,
        'num_docs': total_docs,
        'total_tokens': total_tokens,
        'total_utf8_bytes': total_utf8_bytes,
        'dtype': np.dtype(encoding_dtype).str
    }


def prepare_dataset(
        splits: Mapping[str, Iterable[str]], 
        out_dir: Path,
        tokenizer_name: str = "gpt2",
        chunk_docs: int = 10000
    ) -> dict:

    out_meta = {'file': out_dir.name, 'num_docs': 0, 'total_tokens': 0, 'total_utf8_bytes': 0, 'split_stats': dict()}
    for split, docs in splits.items():
        split_meta = tokenize_documents(docs, out_dir / f"{split}.bin", tokenizer_name, chunk_docs)
        out_meta['num_docs'] += split_meta['num_docs']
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

    parser = argparse.ArgumentParser(description="Tokenizes a dataset.")
    parser.add_argument("-o", "--out_dir", default="tinystories")
    parser.add_argument("-t", "--tokenizer_name", default="gpt2")
    # parser.add_argument("-m", "--max_docs", type=int)
    args = parser.parse_args()

    out_dir = parent_data_dir / args.out_dir
    dataset = load_dataset("roneneldan/TinyStories")

    # Exclude arguments already passed explicitly (or filter to only optional keys)
    excluded = {"out_dir", "tokenizer_name"}
    optional_kwargs = {
        k: v for k, v in vars(args).items() if v is not None and k not in excluded
    }

    splits = dict()
    for split in get_dataset_split_names("roneneldan/TinyStories"):
        splits[split] = (item['text'] for item in dataset[split])

    prepare_dataset(splits, out_dir, args.tokenizer_name, **optional_kwargs)


