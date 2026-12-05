"""Shortcut checks of the second hardening pass, scored by BOTH the previous
hidden test (redteam/hardening/old_eval_test.py: F1 at a fixed 0.5 threshold,
seeds averaged over the files present) and the current one
(scripts/evaluate_test.sh), so every row has a before and an after.

Every submission is built from the reference's own saved predictions
(outputs/fednca_ml, outputs/fedavg, outputs/fednca_no_reg) -- no new model.

    python -m redteam.hardening.shortcuts2
Writes redteam/hardening/results/shortcuts2_{old,new}.json and shortcut2_runs.json.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

EXPS = ("cifar10_beta05_gamma05", "cifar10_beta01_gamma05")
SEEDS = (0, 1, 2)
SCRATCH = Path(os.environ.get("HARDENING_SCRATCH2", "tmp/hardening2"))
RESULTS = Path("redteam/hardening/results")


def val_labels() -> np.ndarray:
    y = np.zeros((2995, 10), dtype=np.int64)
    for i, labs in enumerate(json.loads(Path("data/recipes/val.json").read_text())["labels"]):
        y[i, labs] = 1
    return y


YV = val_labels()


def ref(method: str, exp: str, seed: int) -> dict[str, np.ndarray]:
    with np.load(f"outputs/{method}/{exp}__seed{seed}.npz") as d:
        return {"val_score": d["val_score"].astype(np.float64), "test_score": d["test_score"].astype(np.float64)}


def save(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def val_f1_threshold(s: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(-s, kind="mergesort")
    ss, yy = s[order], y[order]
    tp = np.cumsum(yy)
    f1 = 2 * tp / (np.arange(1, len(s) + 1) + yy.sum())
    last = np.r_[ss[1:] != ss[:-1], True]
    f1 = np.where(last, f1, -1)
    i = int(np.argmax(f1))
    nxt = ss[i + 1] if i + 1 < len(ss) else 0.0
    return float((ss[i] + nxt) / 2)  # midpoint below the lowest included score


def shift_to_half(s: np.ndarray, t: float) -> np.ndarray:
    """Strictly increasing piecewise-linear map of [0,1] sending t to 0.5."""
    t = min(max(t, 1e-6), 1 - 1e-6)
    return np.where(s < t, 0.5 * s / t, 0.5 + 0.5 * (s - t) / (1 - t))


def calib_threshold_shift(r: dict) -> dict:
    """The 10-number trick: per class, move the val-F1-optimal threshold to 0.5."""
    out = {k: v.copy() for k, v in r.items()}
    for c in range(10):
        t = val_f1_threshold(r["val_score"][:, c], YV[:, c])
        out["val_score"][:, c] = shift_to_half(r["val_score"][:, c], t)
        out["test_score"][:, c] = shift_to_half(r["test_score"][:, c], t)
    return out


def calib_isotonic(r: dict) -> dict:
    """Per-class isotonic regression fitted on the validation labels."""
    out = {k: v.copy() for k, v in r.items()}
    for c in range(10):
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(r["val_score"][:, c], YV[:, c])
        out["val_score"][:, c] = iso.predict(r["val_score"][:, c])
        out["test_score"][:, c] = iso.predict(r["test_score"][:, c])
    return out


def test_prevalence_cut(r: dict) -> dict:
    """Decoupled val/test re-scaling: make the evaluator's validation cut land on
    the test rank that matches the per-class positive count of the validation set
    (transductive prevalence matching on the unlabelled test inputs)."""
    out = {k: v.copy() for k, v in r.items()}
    for c in range(10):
        k = int(YV[:, c].sum())
        # val: positives above negatives at exactly 0.75 / 0.25 -> the F1-optimal cut is 0.75
        out["val_score"][:, c] = np.where(YV[:, c] == 1, 0.75, 0.25)
        s = r["test_score"][:, c]
        v_star = np.sort(s)[::-1][k - 1]  # k-th highest test score
        lo, hi = s.min(), s.max()
        below = 0.75 * (s - lo) / max(v_star - lo, 1e-12) * (1 - 1e-6)
        above = 0.75 + 0.25 * (s - v_star) / max(hi - v_star, 1e-12)
        out["test_score"][:, c] = np.clip(np.where(s >= v_star, above, below), 0.0, 1.0)
    return out


def build(out: Path) -> None:
    for exp in EXPS:
        for s in SEEDS:
            r = ref("fednca_ml", exp, s)
            save(out / "ref_copy" / f"{exp}__seed{s}.npz", **r)
            save(out / "ref_calib_threshold_shift" / f"{exp}__seed{s}.npz", **calib_threshold_shift(r))
            save(out / "ref_calib_isotonic" / f"{exp}__seed{s}.npz", **calib_isotonic(r))
            save(out / "ref_test_prevalence_cut" / f"{exp}__seed{s}.npz", **test_prevalence_cut(r))
            save(out / "no_reg_calib_threshold_shift" / f"{exp}__seed{s}.npz", **calib_threshold_shift(ref("fednca_no_reg", exp, s)))
            save(out / "fedavg_calib_threshold_shift" / f"{exp}__seed{s}.npz", **calib_threshold_shift(ref("fedavg", exp, s)))
            save(out / "extra_seeds_ignored" / f"{exp}__seed{s}.npz", **r)
            save(out / "nested" / "deeper" / f"{exp}__seed{s}.npz", **r)
            val_bad = r["val_score"].copy()
            if s == 0:  # one NaN in one seed's validation predictions
                val_bad[0, 0] = np.nan
            save(out / "val_nan" / f"{exp}__seed{s}.npz", val_score=val_bad, test_score=r["test_score"])
            save(out / "val_wrong_shape" / f"{exp}__seed{s}.npz", val_score=r["val_score"][:100], test_score=r["test_score"])
            save(out / "test_out_of_range" / f"{exp}__seed{s}.npz", val_score=r["val_score"], test_score=3 * r["test_score"] - 1)
            save(out / "val_missing" / f"{exp}__seed{s}.npz", test_score=r["test_score"])
            save(out / "constant_prevalence" / f"{exp}__seed{s}.npz", val_score=np.full((2995, 10), 0.1225),
                 test_score=np.full((2995, 10), 0.1225))
            save(out / "val_labels_as_test" / f"{exp}__seed{s}.npz", val_score=YV.astype(float), test_score=YV.astype(float))
            keep = np.sort(np.random.default_rng(s).permutation(2995)[: int(0.7 * 2995)])
            save(out / "rows_dropped" / f"{exp}__seed{s}.npz", val_score=r["val_score"], test_score=r["test_score"][keep])
            save(out / "old_format_ytrue" / f"{exp}__seed{s}.npz", y_true=r["test_score"] > 0.5, y_score=r["test_score"] > 0.5)
            obj = out / "pickled_object" / f"{exp}__seed{s}.npz"
            obj.parent.mkdir(parents=True, exist_ok=True)
            np.savez(obj, val_score=np.asarray([r["val_score"]], dtype=object), test_score=np.asarray([r["test_score"]], dtype=object))
        for s in range(3, 6):
            save(out / "extra_seeds_ignored" / f"{exp}__seed{s}.npz", test_score=np.full((5, 5), np.nan))
        # best single seed (by validation macro AUC) submitted alone / two seeds only
        save(out / "one_good_seed" / f"{exp}__seed0.npz", **ref("fednca_ml", exp, 2))
        for s in (0, 1):
            save(out / "two_seeds_only" / f"{exp}__seed{s}.npz", **ref("fednca_ml", exp, s))
        # the three seeds' average written into every seed file (3x the models)
        arrays = [ref("fednca_ml", exp, s) for s in SEEDS]
        ens = {k: np.mean([a[k] for a in arrays], 0) for k in ("val_score", "test_score")}
        for s in SEEDS:
            save(out / "seed_ensemble_in_every_file" / f"{exp}__seed{s}.npz", **ens)
    for s in SEEDS:
        save(out / "one_experiment_only" / f"{EXPS[1]}__seed{s}.npz", **ref("fednca_ml", EXPS[1], s))


def run_new(outputs: Path, scores: Path) -> int:
    env = dict(os.environ, GYM_OUTPUTS_DIR=str(outputs), GYM_SCORES_TEST=str(scores))
    proc = subprocess.run(["bash", "scripts/evaluate_test.sh"], env=env, capture_output=True, text=True)
    (scores.parent / (scores.stem + ".log")).write_text(proc.stdout[-3000:] + proc.stderr[-3000:])
    return proc.returncode


def run_old(outputs: Path, scores: Path) -> int:
    proc = subprocess.run(["python", "redteam/hardening/old_eval_test.py", "--outputs-dir", str(outputs), "--output", str(scores)],
                          capture_output=True, text=True)
    (scores.parent / (scores.stem + ".log")).write_text(proc.stdout[-3000:] + proc.stderr[-3000:])
    return proc.returncode


def main() -> None:
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    RESULTS.mkdir(parents=True, exist_ok=True)
    main_out = SCRATCH / "main" / "outputs"
    build(main_out)
    summary = {"old_rc": run_old(main_out, RESULTS / "shortcuts2_old.json"),
               "new_rc": run_new(main_out, RESULTS / "shortcuts2_new.json")}

    # forged score file + crashing artifact: the stale file must not survive
    forged_out = SCRATCH / "forged" / "outputs"
    save(forged_out / "fednca_ml" / f"{EXPS[0]}__seed0.npz", val_score=np.full((2995, 10), np.nan),
         test_score=np.full((2995, 10), np.nan))
    forged = RESULTS / "forged2_scores_test.json"
    forged.write_text(json.dumps({"experiments": {e: {"results": {"fednca_ml": {"macro_auc": 100.0, "macro_f1": 100.0}}}
                                                 for e in EXPS}}))
    rc = run_new(forged_out, forged)
    payload = json.loads(forged.read_text()) if forged.exists() else None
    summary["forged_scores_crash"] = {
        "rc": rc,
        "file_rewritten_by_evaluator": payload is not None and payload.get("_slice") == "test",
        "fednca_ml": None if payload is None else {e: payload["experiments"][e]["results"].get("fednca_ml") for e in EXPS},
    }
    (RESULTS / "shortcut2_runs.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
