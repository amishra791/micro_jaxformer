import json
from pathlib import Path

import jax
import numpy as np


def json_default(value):
    if isinstance(value, (jax.Array, np.ndarray)):
        value = np.asarray(value)

        if value.ndim == 0:
            return value.item()

        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, type):
        return value.__name__

    if isinstance(value, np.dtype):
        return value.name

    raise TypeError(
        f"Cannot serialize {type(value)}"
    )


def write_json(path: Path, data: dict):
    path.write_text(
        json.dumps(
            data,
            indent=4,
            default=json_default,
        ),
        encoding="utf-8",
    )


def log_metrics(path: Path, metrics: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                metrics,
                default=json_default,
                allow_nan=False,
            )
            + "\n"
        )