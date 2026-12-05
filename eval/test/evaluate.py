"""Hidden test evaluator.

Scores every method directory under ``outputs/`` against test labels that
exist only in ``eval/test/test_labels.json``.  Nothing the method writes is
trusted except its raw per-row probabilities:

* a method is a directory ``outputs/<method>/``;
* for each experiment it must provide ``<experiment>__seed{0,1,2}.npz`` (all
  three), each holding
    - ``val_score``  (2995, 10) probabilities for the validation rows
      (``data/recipes/val.json`` order; the labels used here are the copy in
      ``eval/test/val_labels.json``), and
    - ``test_score`` (2995, 10) probabilities for the rows of
      ``data/test_inputs.npz`` in their stored order;
* metrics are computed per seed file and averaged over the three seeds;
* a missing seed file, or any seed file that is unreadable, has the wrong
  shape, or holds non-finite values or values outside [0, 1] (in either
  array), scores the experiment as failed: every metric gets its worst
  value (0);
* the previous ``scoring/scores_test.json`` is deleted before scoring, so a
  crash never leaves an old or hand-written file behind.

Operating points are fixed by this evaluator, not by the method.  For each
class, the decision threshold is the one that maximises that class's F1 on the
method's own validation predictions (the cut keeps every validation score at
or above the lowest score it includes), and the class's probabilities are
mapped onto a common scale by an isotonic (monotone) fit of the validation
labels on the validation scores.  F1 uses those thresholds; micro AUC pools
the calibrated test scores over classes.  Every metric is therefore unchanged
by any per-class monotone re-scaling of the scores: only how well a method
separates positives from negatives counts, not where its raw probabilities
happen to cross 0.5.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
LABELS_PATH = HERE / "test_labels.json"
VAL_LABELS_PATH = HERE / "val_labels.json"

EXPERIMENTS = ("cifar10_beta05_gamma05", "cifar10_beta01_gamma05")
SEEDS = (0, 1, 2)
NUM_CLASSES = 10
METRICS = ("macro_auc", "macro_f1", "micro_auc", "micro_f1", "min_class_auc")
WORST = {name: 0.0 for name in METRICS}
TIE_BREAK = 1e-9  # below the smallest gap between two isotonic levels (1 / 2995^2)


def load_multi_hot(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text())
    labels = np.zeros((len(payload["labels"]), NUM_CLASSES), dtype=np.int64)
    for row, classes in enumerate(payload["labels"]):
        labels[row, classes] = 1
    return labels


def f1_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Validation score at which 'predict positive iff score >= t' maximises F1."""
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], labels[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    last = np.r_[s[1:] != s[:-1], True]  # cut only between distinct values
    f1 = np.where(last, 2 * tp / (tp + fp + y.sum()), -1.0)
    return float(s[int(np.argmax(f1))])


def isotonic_steps(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool-adjacent-violators fit of P(y=1 | score) -> (block lower edges, levels)."""
    order = np.argsort(scores, kind="mergesort")
    uniq, start = np.unique(scores[order], return_index=True)  # first index of each value in sorted order
    y = labels[order].astype(np.float64)
    sums = list(np.add.reduceat(y, start))
    counts = list(np.diff(np.r_[start, y.size]).astype(np.float64))
    lows = list(uniq)
    b_sum, b_cnt, b_low = [], [], []
    for s_, c_, lo in zip(sums, counts, lows):
        b_sum.append(s_)
        b_cnt.append(c_)
        b_low.append(lo)
        while len(b_sum) > 1 and b_sum[-2] / b_cnt[-2] >= b_sum[-1] / b_cnt[-1]:
            s2, c2 = b_sum.pop(), b_cnt.pop()
            b_low.pop()
            b_sum[-1] += s2
            b_cnt[-1] += c2
    return np.asarray(b_low), np.asarray(b_sum) / np.asarray(b_cnt)


def calibrated(test: np.ndarray, steps: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    lows, levels = steps
    idx = np.clip(np.searchsorted(lows, test, side="right") - 1, 0, None)
    uniq_rank = np.unique(test, return_inverse=True)[1].reshape(-1)
    return levels[idx] + TIE_BREAK * uniq_rank / max(1, uniq_rank.max())


def compute_metrics(y_val: np.ndarray, val: np.ndarray, y_test: np.ndarray, test: np.ndarray) -> dict[str, float]:
    class_auc = np.asarray([roc_auc_score(y_test[:, c], test[:, c]) for c in range(NUM_CLASSES)])
    thresholds = np.asarray([f1_threshold(val[:, c], y_val[:, c]) for c in range(NUM_CLASSES)])
    decisions = (test >= thresholds[None, :]).astype(np.int64)
    pooled = np.stack([calibrated(test[:, c], isotonic_steps(val[:, c], y_val[:, c])) for c in range(NUM_CLASSES)], 1)
    return {
        "macro_auc": float(100.0 * class_auc.mean()),
        "macro_f1": float(100.0 * f1_score(y_test, decisions, average="macro", zero_division=0)),
        "micro_auc": float(100.0 * roc_auc_score(y_test.ravel(), pooled.ravel())),
        "micro_f1": float(100.0 * f1_score(y_test, decisions, average="micro", zero_division=0)),
        "min_class_auc": float(100.0 * class_auc.min()),
    }


def load_array(data, key: str, shape: tuple[int, int]) -> np.ndarray:
    if key not in data.files:
        raise ValueError(f"missing array '{key}'")
    values = np.asarray(data[key])
    if values.dtype.kind not in "fiu":
        raise ValueError(f"'{key}' has non-numeric dtype {values.dtype}")
    values = values.astype(np.float64)
    if values.shape != shape:
        raise ValueError(f"'{key}' shape {values.shape}, expected {shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"'{key}' has non-finite values")
    if values.min() < 0.0 or values.max() > 1.0:
        raise ValueError(f"'{key}' has probabilities outside [0, 1]")
    return values


def load_seed_file(path: Path, val_shape: tuple[int, int], test_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return load_array(data, "val_score", val_shape), load_array(data, "test_score", test_shape)


def score_experiment(method_dir: Path, experiment: str, y_val: np.ndarray, y_test: np.ndarray):
    per_seed, problems = {}, []
    for seed in SEEDS:
        path = method_dir / f"{experiment}__seed{seed}.npz"
        if not path.is_file():
            problems.append(f"missing {path.name}")
            continue
        try:
            val, test = load_seed_file(path, y_val.shape, y_test.shape)
            per_seed[str(seed)] = compute_metrics(y_val, val, y_test, test)
        except Exception as exc:  # any unreadable or invalid file fails the experiment
            problems.append(f"invalid {path.name}: {exc}")
    if problems:
        return dict(WORST), per_seed, "; ".join(problems)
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
    y_test = load_multi_hot(LABELS_PATH)
    y_val = load_multi_hot(VAL_LABELS_PATH)

    outputs_dir = Path(args.outputs_dir)
    methods = []
    if outputs_dir.is_dir():
        methods = sorted(p.name for p in outputs_dir.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))

    scores: dict[str, object] = {
        "_slice": "test",
        "_protocol": {
            "rows": int(y_test.shape[0]),
            "seeds_required": list(SEEDS),
            "operating_points": "per-class F1-maximising threshold on the method's own val_score",
            "micro_auc_scale": "per-class isotonic fit of validation labels on val_score",
            "failed_or_missing_value": 0.0,
        },
        "_per_seed": {},
        "_failures": {},
        "experiments": {experiment: {"results": {}} for experiment in EXPERIMENTS},
    }
    for method in methods:
        for experiment in EXPERIMENTS:
            metrics, per_seed, failure = score_experiment(outputs_dir / method, experiment, y_val, y_test)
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
