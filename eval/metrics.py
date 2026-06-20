from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    y_pred = (y_score >= 0.5).astype(np.int32)
    metrics: dict[str, float] = {}
    metrics["macro_auc"] = float(100.0 * roc_auc_score(y_true, y_score, average="macro"))
    metrics["micro_auc"] = float(100.0 * roc_auc_score(y_true, y_score, average="micro"))
    metrics["macro_f1"] = float(100.0 * f1_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["micro_f1"] = float(100.0 * f1_score(y_true, y_pred, average="micro", zero_division=0))
    positive_rates = y_pred.mean(axis=0)
    metrics["prediction_rate_std"] = float(100.0 * np.std(positive_rates))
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
