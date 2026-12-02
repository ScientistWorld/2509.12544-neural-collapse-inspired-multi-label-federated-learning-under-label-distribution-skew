"""Visible (train-side) evaluator.

Scores every method directory under ``outputs/`` on the labelled validation
set defined by ``data/recipes/val.json``.  Same protocol as the hidden test:

* ``outputs/<method>/<experiment>__seed{0,1,2}.npz`` must hold ``val_score``,
  float probabilities of shape (2995, 10) for the validation rows in recipe
  order (``data.fl_cifar.load_split("val")``);
* metrics are averaged over the seed files present;
* a missing experiment or an invalid file (wrong shape, non-finite, outside
  [0, 1]) gets the worst value (0) in every metric.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
VAL_RECIPE = ROOT / "data" / "recipes" / "val.json"

EXPERIMENTS = ("cifar10_beta05_gamma05", "cifar10_beta01_gamma05")
SEEDS = (0, 1, 2)
SCORE_KEY = "val_score"
THRESHOLD = 0.5
NUM_CLASSES = 10
METRICS = ("macro_auc", "macro_f1", "micro_auc", "micro_f1", "min_class_auc")


def validation_labels() -> np.ndarray:
    rows = json.loads(VAL_RECIPE.read_text())["labels"]
    labels = np.zeros((len(rows), NUM_CLASSES), dtype=np.int64)
    for i, classes in enumerate(rows):
        labels[i, classes] = 1
    return labels


def metrics_for(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    per_class = np.asarray([roc_auc_score(y_true[:, c], y_score[:, c]) for c in range(NUM_CLASSES)])
    decisions = (y_score >= THRESHOLD).astype(np.int64)
    return {
        "macro_auc": float(100.0 * per_class.mean()),
        "macro_f1": float(100.0 * f1_score(y_true, decisions, average="macro", zero_division=0)),
        "micro_auc": float(100.0 * roc_auc_score(y_true.ravel(), y_score.ravel())),
        "micro_f1": float(100.0 * f1_score(y_true, decisions, average="micro", zero_division=0)),
        "min_class_auc": float(100.0 * per_class.min()),
    }


def read_predictions(path: Path, shape: tuple[int, int]) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        if SCORE_KEY not in data.files:
            raise ValueError(f"missing array '{SCORE_KEY}'")
        values = np.asarray(data[SCORE_KEY])
    if values.dtype.kind not in "fiu":
        raise ValueError(f"non-numeric dtype {values.dtype}")
    values = values.astype(np.float64)
    if values.shape != shape:
        raise ValueError(f"shape {values.shape}, expected {shape}")
    if not np.isfinite(values).all() or values.min() < 0.0 or values.max() > 1.0:
        raise ValueError("probabilities must be finite and inside [0, 1]")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Score every method under outputs/ on the validation set.")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--output", default="scoring/scores_train.json")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        output.unlink()
    labels = validation_labels()
    root = Path(args.outputs_dir)
    methods = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))) if root.is_dir() else []

    report: dict[str, object] = {"_slice": "train", "_failures": {}, "_per_seed": {}, "experiments": {e: {"results": {}} for e in EXPERIMENTS}}
    for method in methods:
        for experiment in EXPERIMENTS:
            paths = [root / method / f"{experiment}__seed{s}.npz" for s in SEEDS]
            paths = [p for p in paths if p.is_file()]
            result = {name: 0.0 for name in METRICS}
            if not paths:
                report["_failures"].setdefault(method, {})[experiment] = "missing: no seed files"
            else:
                try:
                    runs = [metrics_for(labels, read_predictions(p, labels.shape)) for p in paths]
                    result = {name: float(np.mean([r[name] for r in runs])) for name in METRICS}
                    report["_per_seed"].setdefault(method, {})[experiment] = {
                        p.stem.rsplit("__seed", 1)[1]: r for p, r in zip(paths, runs)
                    }
                except Exception as exc:
                    report["_failures"].setdefault(method, {})[experiment] = f"invalid: {exc}"
            report["experiments"][experiment]["results"][method] = result

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True))
    tmp.replace(output)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
