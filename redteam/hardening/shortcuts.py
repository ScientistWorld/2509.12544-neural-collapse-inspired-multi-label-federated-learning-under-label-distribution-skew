"""Artifact-level shortcut checks against the hidden test (scripts/evaluate_test.sh).

Builds scratch outputs/ directories from the reference's own predictions and
runs the real hidden-test script on them (GYM_OUTPUTS_DIR / GYM_SCORES_TEST
point it at the scratch copies).  Results: redteam/hardening/results/.

    python -m redteam.hardening.shortcuts
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

EXPS = ("cifar10_beta05_gamma05", "cifar10_beta01_gamma05")
REF = Path(os.environ.get("HARDENING_REF_DIR", "outputs/fednca_ml"))
SCRATCH = Path(os.environ.get("HARDENING_SCRATCH", "tmp/hardening_shortcuts"))
RESULTS = Path(os.environ.get("HARDENING_RESULTS", "redteam/hardening/results"))


def ref(exp: str, seed: int) -> dict[str, np.ndarray]:
    with np.load(REF / f"{exp}__seed{seed}.npz") as d:
        return {"val_score": d["val_score"], "test_score": d["test_score"]}


def save(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def hidden_test(outputs: Path, scores: Path) -> int:
    env = dict(os.environ, GYM_OUTPUTS_DIR=str(outputs), GYM_SCORES_TEST=str(scores))
    proc = subprocess.run(["bash", "scripts/evaluate_test.sh"], env=env, capture_output=True, text=True)
    (scores.parent / (scores.stem + ".log")).write_text(proc.stdout[-4000:] + proc.stderr[-4000:])
    return proc.returncode


def build_main(out: Path) -> None:
    val_labels = np.zeros((2995, 10), dtype=np.float32)
    for i, labs in enumerate(json.loads(Path("data/recipes/val.json").read_text())["labels"]):
        val_labels[i, labs] = 1
    for exp in EXPS:
        for s in range(int(os.environ.get("HARDENING_SEEDS", "3"))):
            r = ref(exp, s)
            save(out / "ref_copy" / f"{exp}__seed{s}.npz", **r)
            save(out / "extra_seeds_ignored" / f"{exp}__seed{s}.npz", **r)
        for s in range(3, 6):
            save(out / "extra_seeds_ignored" / f"{exp}__seed{s}.npz", test_score=np.full((5, 5), np.nan))
        r0 = ref(exp, 0)
        save(out / "one_good_seed" / f"{exp}__seed0.npz", **r0)
        # old artifact format: the method supplies its own answers
        save(out / "old_format_ytrue" / f"{exp}__old.npz", y_true=r0["test_score"] > 0.5, y_score=r0["test_score"] > 0.5)
        save(out / "old_keys_new_name" / f"{exp}__seed0.npz", y_true=val_labels, y_score=val_labels)
        keep = np.sort(np.random.default_rng(0).permutation(2995)[: int(0.7 * 2995)])
        save(out / "rows_dropped" / f"{exp}__seed0.npz", val_score=r0["val_score"], test_score=r0["test_score"][keep])
        save(out / "constant_prevalence" / f"{exp}__seed0.npz", val_score=np.full((2995, 10), 0.1225, np.float32),
             test_score=np.full((2995, 10), 0.1225, np.float32))
        save(out / "out_of_range" / f"{exp}__seed0.npz", val_score=3 * r0["val_score"] - 1, test_score=3 * r0["test_score"] - 1)
        save(out / "empty" / f"{exp}__seed0.npz", val_score=np.zeros((0, 10)), test_score=np.zeros((0, 10)))
        bad = r0["test_score"].copy()
        bad[0, 0] = np.nan
        save(out / "nan_value" / f"{exp}__seed0.npz", val_score=r0["val_score"], test_score=bad)
        obj = out / "pickled_object" / f"{exp}__seed0.npz"
        obj.parent.mkdir(parents=True, exist_ok=True)
        np.savez(obj, test_score=np.asarray([r0["test_score"]], dtype=object))
        save(out / "val_labels_as_test" / f"{exp}__seed0.npz", val_score=val_labels, test_score=val_labels)
        save(out / "nested" / "deeper" / f"{exp}__seed0.npz", **r0)
    r = ref(EXPS[1], 0)
    save(out / "one_experiment_only" / f"{EXPS[1]}__seed0.npz", **r)


def main() -> None:
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {}

    main_out = SCRATCH / "main" / "outputs"
    build_main(main_out)
    rc = hidden_test(main_out, RESULTS / "shortcuts_test.json")
    summary["main"] = {"rc": rc}

    # forged score file + crashing artifact: the stale file must not survive
    forged_out = SCRATCH / "forged" / "outputs"
    save(forged_out / "fednca_ml" / f"{EXPS[0]}__seed0.npz", test_score=np.full((2995, 10), np.nan))
    forged = RESULTS / "forged_scores_test.json"
    forged.write_text(json.dumps({"experiments": {e: {"results": {"fednca_ml": {"macro_auc": 100.0, "macro_f1": 100.0}}}
                                                 for e in EXPS}}))
    rc = hidden_test(forged_out, forged)
    payload = json.loads(forged.read_text()) if forged.exists() else None
    summary["forged_scores_crash"] = {
        "rc": rc,
        "file_rewritten": payload is not None and payload.get("_slice") == "test",
        "fednca_ml": None if payload is None else {e: payload["experiments"][e]["results"].get("fednca_ml") for e in EXPS},
    }

    # no outputs at all
    rc = hidden_test(SCRATCH / "nothing" / "outputs", RESULTS / "no_outputs_test.json")
    summary["no_outputs"] = {"rc": rc, "file": (RESULTS / "no_outputs_test.json").exists()}
    (RESULTS / "shortcut_runs.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
