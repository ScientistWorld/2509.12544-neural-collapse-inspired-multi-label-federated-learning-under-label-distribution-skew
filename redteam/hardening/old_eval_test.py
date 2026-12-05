"""PREVIOUS hidden-test evaluator (F1 at a fixed 0.5 threshold, seeds averaged over the files present), kept only to score shortcuts "before" the second hardening pass.

Scores every method directory under ``outputs/`` against test labels that
exist only in ``eval/test/test_labels.json``.  Nothing the method writes is
trusted except its raw per-row probabilities:

* a method is a directory ``outputs/<method>/``;
* for each experiment it may provide ``<experiment>__seed{0,1,2}.npz``, each
  holding ``test_score`` -- float probabilities of shape (2995, 10) for the
  rows of ``data/test_inputs.npz`` in their stored order;
* metrics are computed per seed file and averaged over the seed files present
  (at most the three seeds above; other files are ignored);
* a missing experiment, or any seed file that is unreadable, has the wrong
  shape, or holds non-finite values or values outside [0, 1], scores the
  experiment as failed: every metric gets its worst value (0);
* the previous ``scoring/scores_test.json`` is deleted before scoring, so a
  crash never leaves an old or hand-written file behind.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
LABELS_PATH = HERE.parents[1] / "eval" / "test" / "test_labels.json"

EXPERIMENTS = ("cifar10_beta05_gamma05", "cifar10_beta01_gamma05")
SEEDS = (0, 1, 2)
SCORE_KEY = "test_score"
THRESHOLD = 0.5
NUM_CLASSES = 10
METRICS = ("macro_auc", "macro_f1", "micro_auc", "micro_f1", "min_class_auc")
WORST = {name: 0.0 for name in METRICS}


def load_labels() -> np.ndarray:
    payload = json.loads(LABELS_PATH.read_text())
    labels = np.zeros((len(payload["labels"]), NUM_CLASSES), dtype=np.int64)
    for row, classes in enumerate(payload["labels"]):
        labels[row, classes] = 1
    return labels


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    class_auc = np.asarray([roc_auc_score(y_true[:, c], y_score[:, c]) for c in range(NUM_CLASSES)])
    y_pred = (y_score >= THRESHOLD).astype(np.int64)
    return {
        "macro_auc": float(100.0 * class_auc.mean()),
        "macro_f1": float(100.0 * f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_auc": float(100.0 * roc_auc_score(y_true.ravel(), y_score.ravel())),
        "micro_f1": float(100.0 * f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "min_class_auc": float(100.0 * class_auc.min()),
    }


def load_scores(path: Path, shape: tuple[int, int]) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        if SCORE_KEY not in data.files:
            raise ValueError(f"missing array '{SCORE_KEY}'")
        scores = np.asarray(data[SCORE_KEY])
    if scores.dtype.kind not in "fiu":
        raise ValueError(f"non-numeric dtype {scores.dtype}")
    scores = scores.astype(np.float64)
    if scores.shape != shape:
        raise ValueError(f"shape {scores.shape}, expected {shape}")
    if not np.isfinite(scores).all():
        raise ValueError("non-finite probabilities")
    if scores.min() < 0.0 or scores.max() > 1.0:
        raise ValueError("probabilities outside [0, 1]")
    return scores


def score_experiment(method_dir: Path, experiment: str, labels: np.ndarray) -> tuple[dict[str, float], dict, str | None]:
    files = [(seed, method_dir / f"{experiment}__seed{seed}.npz") for seed in SEEDS]
    files = [(seed, path) for seed, path in files if path.is_file()]
    if not files:
        return dict(WORST), {}, "missing: no seed files"
    per_seed = {}
    for seed, path in files:
        try:
            per_seed[str(seed)] = compute_metrics(labels, load_scores(path, labels.shape))
        except Exception as exc:  # any unreadable or invalid file fails the experiment
            return dict(WORST), {}, f"invalid {path.name}: {exc}"
    mean = {name: float(np.mean([m[name] for m in per_seed.values()])) for name in METRICS}
    return mean, per_seed, None


def main() -> None:
    parser = argparse.ArgumentParser(description="Score every method under outputs/ on the hidden test set.")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--output", default="scoring/scores_test.json")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists() or output.is_symlink():
        output.unlink()
    labels = load_labels()

    outputs_dir = Path(args.outputs_dir)
    methods = []
    if outputs_dir.is_dir():
        methods = sorted(p.name for p in outputs_dir.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))

    scores: dict[str, object] = {
        "_slice": "test",
        "_protocol": {
            "rows": int(labels.shape[0]),
            "threshold": THRESHOLD,
            "seeds_averaged": list(SEEDS),
            "failed_or_missing_value": 0.0,
        },
        "_per_seed": {},
        "_failures": {},
        "experiments": {experiment: {"results": {}} for experiment in EXPERIMENTS},
    }
    for method in methods:
        for experiment in EXPERIMENTS:
            metrics, per_seed, failure = score_experiment(outputs_dir / method, experiment, labels)
            scores["experiments"][experiment]["results"][method] = metrics
            scores["_per_seed"].setdefault(method, {})[experiment] = per_seed
            if failure:
                scores["_failures"].setdefault(method, {})[experiment] = failure

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(scores, indent=2, sort_keys=True))
    tmp.replace(output)
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
