from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


DEFAULT_SPLIT_SEED = 250912544


def _validate_arrays(path: Path, y_true: np.ndarray, y_score: np.ndarray) -> None:
    if y_true.shape != y_score.shape:
        raise ValueError(f"{path} has mismatched y_true/y_score shapes: {y_true.shape} vs {y_score.shape}")
    if y_true.ndim != 2:
        raise ValueError(f"{path} must contain 2D y_true/y_score arrays, got shape {y_true.shape}")
    if not np.isfinite(y_score).all():
        raise ValueError(f"{path} contains non-finite prediction scores")


def _class_auc_values(y_true: np.ndarray, y_score: np.ndarray) -> np.ndarray:
    values = []
    for class_idx in range(y_true.shape[1]):
        labels = y_true[:, class_idx]
        if np.unique(labels).size < 2:
            continue
        values.append(roc_auc_score(labels, y_score[:, class_idx]))
    if not values:
        raise ValueError("No class has both positive and negative examples in this evaluation slice.")
    return np.asarray(values, dtype=np.float64)


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    y_pred = (y_score >= 0.5).astype(np.int32)
    class_auc = _class_auc_values(y_true, y_score)
    label_cardinality_true = y_true.sum(axis=1)
    label_cardinality_pred = y_pred.sum(axis=1)
    return {
        "macro_auc": float(100.0 * class_auc.mean()),
        "micro_auc": float(100.0 * roc_auc_score(y_true, y_score, average="micro")),
        "min_class_auc": float(100.0 * class_auc.min()),
        "macro_f1": float(100.0 * f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(100.0 * f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "label_cardinality_mae": float(np.abs(label_cardinality_pred - label_cardinality_true).mean()),
        "prevalence_l1": float(100.0 * np.abs(y_score.mean(axis=0) - y_true.mean(axis=0)).mean()),
        "brier_score": float(100.0 * np.square(y_score - y_true).mean()),
    }


def split_indices(y_true: np.ndarray, seed: int) -> np.ndarray:
    num_examples = y_true.shape[0]
    if num_examples < 2:
        raise ValueError("At least two examples are required for the train/test evaluation split.")
    rng = np.random.default_rng(seed)
    target = num_examples // 2
    selected: list[int] = []
    singletons: list[int] = []

    signatures: dict[tuple[int, ...], list[int]] = {}
    for idx, row in enumerate(y_true.astype(np.int8)):
        signatures.setdefault(tuple(int(value) for value in row), []).append(idx)

    for bucket in signatures.values():
        shuffled = np.asarray(bucket, dtype=np.int64)
        rng.shuffle(shuffled)
        if len(shuffled) == 1:
            singletons.append(int(shuffled[0]))
            continue
        selected.extend(int(idx) for idx in shuffled[: len(shuffled) // 2])

    remaining = max(0, target - len(selected))
    if remaining:
        singleton_order = np.asarray(singletons, dtype=np.int64)
        rng.shuffle(singleton_order)
        selected.extend(int(idx) for idx in singleton_order[:remaining])

    if not selected:
        selected = [int(rng.integers(0, num_examples))]
    return np.sort(np.asarray(selected, dtype=np.int64))


def evaluate_artifact(path: Path, seed: int) -> tuple[str, str, dict[str, float]]:
    data = np.load(path, allow_pickle=False)
    y_true = np.asarray(data["y_true"])
    y_score = np.asarray(data["y_score"])
    _validate_arrays(path, y_true, y_score)
    indices = split_indices(y_true, seed)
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
    scores: dict[str, object] = {"_slice": "train", "experiments": {}}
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
