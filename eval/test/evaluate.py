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
    selected: set[int] = set()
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
        selected.update(int(idx) for idx in shuffled[: len(shuffled) // 2])

    remaining = max(0, target - len(selected))
    if remaining:
        singleton_order = np.asarray(singletons, dtype=np.int64)
        rng.shuffle(singleton_order)
        selected.update(int(idx) for idx in singleton_order[:remaining])

    if not selected:
        selected.add(int(rng.integers(0, num_examples)))
    complement = np.asarray([idx for idx in range(num_examples) if idx not in selected], dtype=np.int64)
    return np.sort(complement)


def artifact_key(path: Path) -> tuple[str, str]:
    data = np.load(path, allow_pickle=False)
    return str(data["experiment"].item()), str(data["method"].item())


def load_expected_pairs(path: Path) -> set[tuple[str, str]] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    expected: set[tuple[str, str]] = set()
    for experiment, experiment_payload in payload.get("experiments", {}).items():
        for method in experiment_payload.get("results", {}):
            expected.add((experiment, method))
    return expected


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
    parser = argparse.ArgumentParser(description="Evaluate the held-out test slice of saved prediction artifacts.")
    parser.add_argument("artifacts", nargs="+", help="One or more .npz files written by a method run.")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact_map: dict[tuple[str, str], Path] = {}
    for artifact in args.artifacts:
        path = Path(artifact)
        key = artifact_key(path)
        if key in artifact_map:
            raise ValueError(f"Duplicate artifact for experiment={key[0]!r}, method={key[1]!r}")
        artifact_map[key] = path

    scored_pairs = set(artifact_map)
    expected_pairs = load_expected_pairs(Path(args.train_scores))
    if not scored_pairs:
        raise ValueError("No experiment/method entries were found to evaluate.")

    if expected_pairs:
        missing = sorted(expected_pairs - scored_pairs)
    else:
        missing = []
    if missing:
        missing_text = ", ".join(f"{experiment}/{method}" for experiment, method in missing)
        raise FileNotFoundError(f"Missing prediction artifacts for train-scored entries: {missing_text}")

    scores: dict[str, object] = {"_slice": "test", "experiments": {}}
    for experiment, method in sorted(scored_pairs):
        found_experiment, found_method, metrics = evaluate_artifact(artifact_map[(experiment, method)], args.split_seed)
        scores["experiments"].setdefault(found_experiment, {"results": {}})
        scores["experiments"][found_experiment]["results"][found_method] = metrics

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True))
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
