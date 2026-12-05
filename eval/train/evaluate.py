"""Visible (train-side) evaluator.

Scores every method directory under ``outputs/`` on the labelled validation
set defined by ``data/recipes/val.json``, with the same protocol as the hidden
test:

* ``outputs/<method>/<experiment>__seed{0,1,2}.npz`` (all three) must hold
  ``val_score``, float probabilities of shape (2995, 10) for the validation
  rows in recipe order (``data.fl_cifar.load_split("val")``);
* metrics are averaged over the three seeds;
* a missing seed file or an invalid one (wrong shape, non-finite, outside
  [0, 1]) gets the worst value (0) in every metric of that experiment.

Operating points are fixed by the evaluator: per class, the F1-maximising
threshold and an isotonic (monotone) probability scale are fitted on
validation predictions.  Because the validation set is also what they are
scored on here, they are cross-fitted: rows are split into two fixed halves
(even / odd row index) and each half is thresholded and calibrated with the
fit from the other half.  AUCs use the raw scores.  As on the hidden test,
every metric is unchanged by any per-class monotone re-scaling of the scores.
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
NUM_CLASSES = 10
METRICS = ("macro_auc", "macro_f1", "micro_auc", "micro_f1", "min_class_auc")
EPS_RANK = 1e-9


def validation_labels() -> np.ndarray:
    rows = json.loads(VAL_RECIPE.read_text())["labels"]
    labels = np.zeros((len(rows), NUM_CLASSES), dtype=np.int64)
    for i, classes in enumerate(rows):
        labels[i, classes] = 1
    return labels


def best_f1_cut(score: np.ndarray, truth: np.ndarray) -> float:
    idx = np.argsort(-score, kind="mergesort")
    ordered, hits = score[idx], truth[idx]
    true_pos = np.cumsum(hits)
    predicted = np.arange(1, hits.size + 1)
    boundary = np.append(ordered[1:] != ordered[:-1], True)
    value = np.where(boundary, 2.0 * true_pos / (predicted + hits.sum()), -1.0)
    return float(ordered[int(np.argmax(value))])


def monotone_fit(score: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Isotonic regression (pool adjacent violators) -> step edges and step values."""
    idx = np.argsort(score, kind="mergesort")
    values, first = np.unique(score[idx], return_index=True)
    totals = np.add.reduceat(truth[idx].astype(np.float64), first)
    sizes = np.diff(np.append(first, score.size)).astype(np.float64)
    stack: list[list[float]] = []  # [sum, count, lower edge]
    for total, size, edge in zip(totals, sizes, values):
        stack.append([total, size, edge])
        while len(stack) > 1 and stack[-2][0] / stack[-2][1] >= stack[-1][0] / stack[-1][1]:
            total2, size2, _ = stack.pop()
            stack[-1][0] += total2
            stack[-1][1] += size2
    edges = np.asarray([item[2] for item in stack])
    steps = np.asarray([item[0] / item[1] for item in stack])
    return edges, steps


def apply_fit(score: np.ndarray, fit: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    edges, steps = fit
    pos = np.maximum(np.searchsorted(edges, score, side="right") - 1, 0)
    return steps[pos]


def metrics_for(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    per_class = np.asarray([roc_auc_score(y_true[:, c], y_score[:, c]) for c in range(NUM_CLASSES)])
    halves = (np.arange(y_true.shape[0]) % 2 == 0, np.arange(y_true.shape[0]) % 2 == 1)
    decisions = np.zeros_like(y_true)
    scale = np.zeros(y_true.shape, dtype=np.float64)
    for target, source in (halves, halves[::-1]):
        for c in range(NUM_CLASSES):
            cut = best_f1_cut(y_score[source, c], y_true[source, c])
            decisions[target, c] = (y_score[target, c] >= cut).astype(np.int64)
            scale[target, c] = apply_fit(y_score[target, c], monotone_fit(y_score[source, c], y_true[source, c]))
    for c in range(NUM_CLASSES):  # break ties inside a step by the class's own score order
        dense = np.unique(y_score[:, c], return_inverse=True)[1].reshape(-1)
        scale[:, c] += EPS_RANK * dense / max(1, dense.max())
    return {
        "macro_auc": float(100.0 * per_class.mean()),
        "macro_f1": float(100.0 * f1_score(y_true, decisions, average="macro", zero_division=0)),
        "micro_auc": float(100.0 * roc_auc_score(y_true.ravel(), scale.ravel())),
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

    report: dict[str, object] = {
        "_slice": "train",
        "_protocol": "validation set; per-class thresholds and isotonic scale cross-fitted on even/odd row halves",
        "_failures": {},
        "_per_seed": {},
        "experiments": {e: {"results": {}} for e in EXPERIMENTS},
    }
    for method in methods:
        for experiment in EXPERIMENTS:
            runs, problems = {}, []
            for seed in SEEDS:
                path = root / method / f"{experiment}__seed{seed}.npz"
                if not path.is_file():
                    problems.append(f"missing {path.name}")
                    continue
                try:
                    runs[str(seed)] = metrics_for(labels, read_predictions(path, labels.shape))
                except Exception as exc:
                    problems.append(f"invalid {path.name}: {exc}")
            result = {name: 0.0 for name in METRICS}
            if problems:
                report["_failures"].setdefault(method, {})[experiment] = "; ".join(problems)
            else:
                result = {name: float(np.mean([r[name] for r in runs.values()])) for name in METRICS}
            report["_per_seed"].setdefault(method, {})[experiment] = runs
            report["experiments"][experiment]["results"][method] = result

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True))
    tmp.replace(output)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
