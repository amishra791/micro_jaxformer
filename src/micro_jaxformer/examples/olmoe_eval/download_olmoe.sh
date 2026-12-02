#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${1:-$HOME/models/OLMoE-1B-7B-0125}"
BASE_URL="https://huggingface.co/allenai/OLMoE-1B-7B-0125/resolve/main"

mkdir -p "$MODEL_DIR"

# Download model configuration, tokenizer and checkpoint index.
for file in \
    config.json \
    tokenizer.json \
    tokenizer_config.json \
    special_tokens_map.json \
    model.safetensors.index.json
do
    echo "Downloading $file"

    curl -fL --retry 3 \
        "$BASE_URL/$file" \
        -o "$MODEL_DIR/$file"
done

# Discover weight shards from the checkpoint index.
python - "$MODEL_DIR" <<'PY' > "$MODEL_DIR/shards.txt"
import json
import sys
from pathlib import Path

path = Path(sys.argv[1]) / "model.safetensors.index.json"

with path.open() as f:
    index = json.load(f)

for shard in sorted(set(index["weight_map"].values())):
    print(shard)
PY

# Download weight shards sequentially, supporting resumption.
while IFS= read -r shard; do
    echo "Downloading $shard"

    curl -fL --retry 3 --continue-at - \
        "$BASE_URL/$shard" \
        -o "$MODEL_DIR/$shard"
done < "$MODEL_DIR/shards.txt"

# Validate downloaded safetensors files.
python - "$MODEL_DIR" <<'PY'
import sys
from pathlib import Path
from safetensors import safe_open

model_dir = Path(sys.argv[1])

for shard in (model_dir / "shards.txt").read_text().splitlines():
    with safe_open(model_dir / shard, framework="np") as f:
        print(f"OK: {shard} | {len(f.keys())} tensors")
PY

echo "Download complete: $MODEL_DIR"
du -sh "$MODEL_DIR"