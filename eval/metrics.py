from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def _class_auc_values(y_true: np.ndarray, y_score: np.ndarray) -> np.ndarray:
    values = []
    for class_idx in range(y_true.shape[1]):
        labels = y_true[:, class_idx]
        if np.unique(labels).size < 2:
            continue
        values.append(roc_auc_score(labels, y_score[:, class_idx]))
    if not values:
        raise ValueError("No class has both positive and negative examples.")
    return np.asarray(values, dtype=np.float64)


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    y_pred = (y_score >= 0.5).astype(np.int32)
    class_auc = _class_auc_values(y_true, y_score)
    label_cardinality_true = y_true.sum(axis=1)
    label_cardinality_pred = y_pred.sum(axis=1)
    metrics: dict[str, float] = {}
    metrics["macro_auc"] = float(100.0 * class_auc.mean())
    metrics["micro_auc"] = float(100.0 * roc_auc_score(y_true, y_score, average="micro"))
    metrics["min_class_auc"] = float(100.0 * class_auc.min())
    metrics["macro_f1"] = float(100.0 * f1_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["micro_f1"] = float(100.0 * f1_score(y_true, y_pred, average="micro", zero_division=0))
    metrics["label_cardinality_mae"] = float(np.abs(label_cardinality_pred - label_cardinality_true).mean())
    metrics["prevalence_l1"] = float(100.0 * np.abs(y_score.mean(axis=0) - y_true.mean(axis=0)).mean())
    metrics["brier_score"] = float(100.0 * np.square(y_score - y_true).mean())
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved multi-label prediction artifacts.")
    parser.add_argument("artifacts", nargs="+", help="One or more .npz files written by method/train.py")
    parser.add_argument("--output", default="scoring/scores.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scores = {"experiments": {}}
    for artifact in args.artifacts:
        path = Path(artifact)
        data = np.load(path, allow_pickle=False)
        experiment = str(data["experiment"].item())
        method = str(data["method"].item())
        metrics = compute_metrics(data["y_true"], data["y_score"])
        scores["experiments"].setdefault(experiment, {"results": {}})
        scores["experiments"][experiment]["results"][method] = metrics
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True))
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
