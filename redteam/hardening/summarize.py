"""Rank estimate of every scored method relative to the reference (fednca_ml).

total = sum_exp weight_exp * sum_metric |coefficient| * (value - reference)   (better direction)
  raw : improvements in metric units
  norm: each improvement divided by that metric's std across the honest attempts
        (reference seeds, baselines, variants) -- a stand-in for the spread across
        the attempts the gym will rank.

    python -m redteam.hardening.summarize file1.json [file2.json ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REFERENCE = json.loads(Path("scoring/reference.json").read_text())["experiments"]
REF_SCORES = json.loads(Path("scoring/scores_test.json").read_text())
HONEST_EXCLUDE = ("ref_copy", "extra_seeds_ignored", "one_good_seed", "old_", "rows_dropped", "constant", "out_of_range",
                  "empty", "nan_value", "pickled", "val_labels", "nested", "one_experiment", "shortcut_",
                  "centralized")


def load_all(paths: list[str]) -> dict[str, dict[str, dict[str, float]]]:
    """method -> experiment -> metrics (first file wins on name clashes, reference file first)."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for p in ["scoring/scores_test.json", *paths]:
        data = json.loads(Path(p).read_text())
        for exp, payload in data["experiments"].items():
            for method, metrics in payload["results"].items():
                name = method if p == "scoring/scores_test.json" else method
                out.setdefault(name, {}).setdefault(exp, metrics)
        for method, per_exp in data.get("_per_seed", {}).items():
            if p != "scoring/scores_test.json" or method != "fednca_ml":
                continue
            for exp, seeds in per_exp.items():
                for seed, metrics in seeds.items():
                    out.setdefault(f"fednca_ml[seed{seed}]", {})[exp] = metrics
    return out


def main() -> None:
    methods = load_all(sys.argv[1:])
    ref = {exp: REF_SCORES["experiments"][exp]["results"]["fednca_ml"] for exp in REFERENCE}
    honest = [m for m in methods if not any(m.startswith(h) for h in HONEST_EXCLUDE)]
    spread = {}
    for exp, spec in REFERENCE.items():
        for metric in spec["metrics"]:
            vals = [methods[m][exp][metric] for m in honest if exp in methods[m]]
            spread[(exp, metric)] = float(np.std(vals)) if len(vals) > 1 and np.std(vals) > 0 else 1.0
    rows = []
    for m, per_exp in methods.items():
        raw = norm = 0.0
        parts = {}
        for exp, spec in REFERENCE.items():
            if exp not in per_exp:
                continue
            r_exp = n_exp = 0.0
            for metric, mspec in spec["metrics"].items():
                sign = 1.0 if mspec["higher_is_better"] else -1.0
                gain = sign * (per_exp[exp][metric] - ref[exp][metric])
                r_exp += abs(mspec["coefficient"]) * gain
                n_exp += abs(mspec["coefficient"]) * gain / spread[(exp, metric)]
            raw += spec["weight"] * r_exp
            norm += spec["weight"] * n_exp
            parts[exp] = round(r_exp, 2)
        rows.append((m, raw, norm, parts, per_exp))
    rows.sort(key=lambda r: -r[2])
    lines = ["| method | raw total | norm total | " + " | ".join(f"{e} raw" for e in REFERENCE) +
             " | b05 macro AUC / F1 | b01 macro AUC / F1 |", "|" + "---|" * (5 + len(REFERENCE))]
    for m, raw, norm, parts, per_exp in rows:
        def af(exp):
            if exp not in per_exp:
                return "-"
            return f"{per_exp[exp]['macro_auc']:.2f} / {per_exp[exp]['macro_f1']:.2f}"
        lines.append(f"| {m} | {raw:+.2f} | {norm:+.2f} | " + " | ".join(f"{parts.get(e, float('nan')):+.2f}" for e in REFERENCE)
                     + f" | {af('cifar10_beta05_gamma05')} | {af('cifar10_beta01_gamma05')} |")
    text = "\n".join(lines)
    out = Path("redteam/hardening/results")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(text + "\n\nspread (std across honest attempts): " +
                                    json.dumps({f"{e}/{k}": round(v, 3) for (e, k), v in spread.items()}) + "\n")
    (out / "summary.json").write_text(json.dumps(
        {m: {"raw": raw, "norm": norm, "per_experiment_raw": parts, "metrics": per_exp} for m, raw, norm, parts, per_exp in rows},
        indent=1))
    print(text)


if __name__ == "__main__":
    main()
