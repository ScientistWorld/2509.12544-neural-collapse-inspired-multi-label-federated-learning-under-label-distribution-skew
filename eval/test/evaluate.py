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
    return np.sort(order[num_examples // 2 :])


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
    if y_true.shape != y_score.shape:
        raise ValueError(f"{path} has mismatched y_true/y_score shapes: {y_true.shape} vs {y_score.shape}")
    indices = split_indices(y_true.shape[0], seed)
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

    expected_pairs = load_expected_pairs(Path(args.train_scores))
    if expected_pairs is None:
        expected_pairs = set(artifact_map)
    if not expected_pairs:
        raise ValueError("No experiment/method entries were found to evaluate.")

    missing = sorted(expected_pairs - set(artifact_map))
    if missing:
        missing_text = ", ".join(f"{experiment}/{method}" for experiment, method in missing)
        raise FileNotFoundError(f"Missing prediction artifacts for train-scored entries: {missing_text}")

    scores: dict[str, dict[str, object]] = {"experiments": {}}
    for experiment, method in sorted(expected_pairs):
        found_experiment, found_method, metrics = evaluate_artifact(artifact_map[(experiment, method)], args.split_seed)
        scores["experiments"].setdefault(found_experiment, {"results": {}})
        scores["experiments"][found_experiment]["results"][found_method] = metrics

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True))
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
