"""Fit E + A/N^alpha + B/D^beta to final dense validation losses.

N is total parameters in millions, D is training tokens in millions.
Minimize sum(huber_delta(log(predicted CE) - log(observed CE))).
Paths are relative to this file unless absolute.
"""
import argparse
import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

_DATA_DIR = Path(__file__).resolve().parent
EXPERIMENT = "chinchilla_dense_v1"



def load_endpoints(folder):
    rows, datasets, names = [], set(), []
    for run in sorted(folder.iterdir()):
        if not run.is_dir():
            continue
        cfg = json.loads((run / "config.json").read_text())
        data = cfg["data"]
        datasets.add((data["data_dir"], data["tokenizer_name"], data["seq_len"]))
        if cfg["model"]["n_experts"]:
            raise ValueError(f"Expected a dense model in {run}")
        step = cfg["training"]["max_steps"]
        with (run / "val_metrics.jsonl").open() as f:
            records = (json.loads(line) for line in f if line.strip())
            final = [r for r in records if r["step"] == step]
        if len(final) != 1:
            raise ValueError(f"Expected exactly one validation at step {step} in {run}")
        row = final[0]
        if row["tokens_seen"] != step * data["batch_size"] * data["seq_len"]:
            raise ValueError(f"Inconsistent token count in {run}")
        names.append(run.name)
        rows.append((cfg["params"]["total"] / 1e6, row["tokens_seen"] / 1e6,
                     row["val_loss"]))
    if len(datasets) != 1 or len(rows) < 6:
        raise ValueError("Need at least six runs with one dataset, tokenizer and context.")
    points = np.asarray(rows, dtype=float)
    n, d, _ = points.T
    if not np.isfinite(points).all() or np.any(points <= 0):
        raise ValueError("Expected finite positive parameters, tokens and CE.")
    if min(len(np.unique(n)), len(np.unique(d))) < 3:
        raise ValueError("Need at least three sizes and three token budgets.")
    return points.T, datasets.pop()[0], names


@dataclass(frozen=True)
class Law:
    E: float
    A: float
    B: float
    alpha: float
    beta: float

    def loss(self, n, d):
        return self.E + self.A * n**(-self.alpha) + self.B * d**(-self.beta)

def fit(n, d, y, delta):
    # Optimize in log space. Center each power law to improve conditioning.
    def unpack(q):
        e, a, b, alpha, beta = np.exp(q)
        return Law(e, a * 30**alpha, b * 250**beta, alpha, beta)

    def residual(q):
        return np.log(unpack(q).loss(n, d)) - np.log(y)

    candidates = []
    for alpha, beta in product((0.1, 0.35, 0.7), repeat=2):
        result = least_squares(
            residual, np.log([2, 1, 0.5, alpha, beta]),
            loss="huber", f_scale=delta, bounds=([-15]*5, [3, 3, 3, 1.1, 1.1]),
            ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=2000,
        )
        if result.success:
            candidates.append(result)
    if not candidates:
        raise RuntimeError("All nine fits failed to converge.")
    best = min(candidates, key=lambda r: r.cost)
    if best.active_mask.any():
        print("Warning: parameter on fit boundary. Inspect the fitted coefficients.")
    return unpack(best.x), float(best.cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results") / EXPERIMENT)
    parser.add_argument("--output-dir", type=Path, default=Path("plots") / EXPERIMENT)
    parser.add_argument("--delta", type=float, default=0.001, help="Huber threshold in log CE")
    args = parser.parse_args()
    if not np.isfinite(args.delta) or args.delta <= 0:
        parser.error("--delta must be finite and positive")
    (n, d, y), dataset, names = load_endpoints(_DATA_DIR / args.results_dir)
    law, cost = fit(n, d, y, args.delta)
    pred = law.loss(n, d)
    error = y - pred
    report = dict(
        dataset=dataset, units="N = total parameters in millions, D = tokens in millions",
        coefficients=asdict(law), delta=args.delta, log_huber_sum=cost,
        rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(abs(error))),
    )
    print(json.dumps(report, indent=2))
    report["runs"] = [
        dict(run=name, N=size, D=tokens, observed=obs, predicted=est, residual=obs-est)
        for name, size, tokens, obs, est in zip(names, n, d, y, pred)
    ]
    output = _DATA_DIR / args.output_dir / "fit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Saved {len(names)} runs to {output}")


if __name__ == "__main__":
    main()
