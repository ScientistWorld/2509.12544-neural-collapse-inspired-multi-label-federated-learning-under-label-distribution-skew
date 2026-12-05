"""Self-checks of the calibration-invariant evaluators (second hardening pass).

1. Agreement: the hidden-test evaluator's per-seed metrics on outputs/ match an
   independent pure-python prototype (tmp/newproto.json, written on the login
   node by tmp/newproto.py) -- exact for AUC/F1, within 0.05 for micro AUC
   (the prototype breaks ties differently).
2. Invariance: a random strictly increasing per-class transform s -> s**a_c,
   applied to val_score and test_score of the reference files, leaves every
   metric unchanged, on the hidden test and on the train-side evaluator.

    python -m redteam.hardening.check_eval
Writes redteam/hardening/results/eval_selfcheck.json.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def load_module(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TEST = load_module("eval/test/evaluate.py", "hidden_eval")
TRAIN = load_module("eval/train/evaluate.py", "train_eval")
EXPS = ("cifar10_beta05_gamma05", "cifar10_beta01_gamma05")


def main() -> int:
    y_test = TEST.load_multi_hot(TEST.LABELS_PATH)
    y_val = TEST.load_multi_hot(TEST.VAL_LABELS_PATH)
    assert (y_val == TRAIN.validation_labels()).all(), "eval/test/val_labels.json differs from data/recipes/val.json"
    report = {"agreement": {}, "invariance_test": {}, "invariance_train": {}}
    ok = True
    proto_path = Path("tmp/newproto.json")
    proto = json.loads(proto_path.read_text()) if proto_path.exists() else {}
    rng = np.random.default_rng(0)
    for method in ("fednca_ml", "fedavg", "fednca_no_reg"):
        for exp in EXPS:
            for seed in range(3):
                path = Path(f"outputs/{method}/{exp}__seed{seed}.npz")
                val, test = TEST.load_seed_file(path, y_val.shape, y_test.shape)
                got = TEST.compute_metrics(y_val, val, y_test, test)
                ref = proto.get(method, {}).get(exp, {}).get(str(seed))
                if ref is not None:
                    diff = {k: abs(got[k] - ref[k]) for k in got}
                    good = all(diff[k] < (0.05 if k == "micro_auc" else 1e-6) for k in diff)
                    ok &= good
                    report["agreement"][f"{method}/{exp}/{seed}"] = {"ok": good, "max_abs_diff": diff}
                if method != "fednca_ml":
                    continue
                powers = rng.uniform(0.3, 3.0, size=10)
                val_t, test_t = val ** powers[None, :], test ** powers[None, :]
                got_t = TEST.compute_metrics(y_val, val_t, y_test, test_t)
                d = {k: abs(got[k] - got_t[k]) for k in got}
                ok &= all(v < 1e-9 for v in d.values())
                report["invariance_test"][f"{exp}/{seed}"] = d
                tr, tr_t = TRAIN.metrics_for(y_val, val), TRAIN.metrics_for(y_val, val_t)
                d2 = {k: abs(tr[k] - tr_t[k]) for k in tr}
                ok &= all(v < 1e-9 for v in d2.values())
                report["invariance_train"][f"{exp}/{seed}"] = d2
    report["all_ok"] = bool(ok)
    out = Path("redteam/hardening/results/eval_selfcheck.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({"all_ok": ok, "n_agreement": len(report["agreement"])}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
