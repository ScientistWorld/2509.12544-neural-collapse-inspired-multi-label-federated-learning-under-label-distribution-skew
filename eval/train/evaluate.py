from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


DEFAULT_SPLIT_SEED = 250912544


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    y_pred = (y_score >= 0.5).astype(np.int32)
    return {
        "macro_auc": float(100.0 * roc_auc_score(y_true, y_score, average="macro")),
        "micro_auc": float(100.0 * roc_auc_score(y_true, y_score, average="micro")),
        "macro_f1": float(100.0 * f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(100.0 * f1_score(y_true, y_pred, average="micro", zero_division=0)),
    }


def split_indices(num_examples: int, seed: int) -> np.ndarray:
    if num_examples < 2:
        raise ValueError("At least two examples are required for the train/test evaluation split.")
    rng = np.random.default_rng(seed)
    order = rng.permutation(num_examples)
    return np.sort(order[: num_examples // 2])


def evaluate_artifact(path: Path, seed: int) -> tuple[str, str, dict[str, float]]:
    data = np.load(path, allow_pickle=False)
    y_true = np.asarray(data["y_true"])
    y_score = np.asarray(data["y_score"])
    if y_true.shape != y_score.shape:
        raise ValueError(f"{path} has mismatched y_true/y_score shapes: {y_true.shape} vs {y_score.shape}")
    indices = split_indices(y_true.shape[0], seed)
    experiment = str(data["experiment"].item())
    method = str(data["method"].item())
    return experiment, method, compute_metrics(y_true[indices], y_score[indices])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the visible train slice of saved prediction artifacts.")
    parser.add_argument("artifacts", nargs="+", help="One or more .npz files written by a method run.")
    parser.add_argument("--output", default="scoring/scores_train.json")
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scores: dict[str, dict[str, object]] = {"experiments": {}}
    seen: set[tuple[str, str]] = set()

    for artifact in args.artifacts:
        experiment, method, metrics = evaluate_artifact(Path(artifact), args.split_seed)
        key = (experiment, method)
        if key in seen:
            raise ValueError(f"Duplicate artifact for experiment={experiment!r}, method={method!r}")
        seen.add(key)
        scores["experiments"].setdefault(experiment, {"results": {}})
        scores["experiments"][experiment]["results"][method] = metrics

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True))
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
