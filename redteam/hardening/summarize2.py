"""Rank estimates under the previous (F1 at 0.5) and the current
(calibration-invariant) hidden test, for the second hardening pass.

total = sum_exp weight_exp * sum_metric |coefficient| * (value - reference)   (better direction)
  raw : improvements in metric units
  norm: each improvement divided by that metric's std across the honest
        attempts (reference, baselines, honest variants; method-level means)
  paired: per training seed s, total(method seed s) - total(reference seed s),
        i.e. the comparison on identical inputs and seeds; mean +- sd over seeds.
"ranked" uses each method's `results` entry (what the gym ranks: a missing or
invalid seed file fails the experiment under the current protocol).

    python -m redteam.hardening.summarize2
Reads redteam/hardening/results/{reference,variants2,shortcuts2}_{old,new}.json.
Writes redteam/hardening/results/summary2.{md,json}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

R = Path("redteam/hardening/results")
SPEC = json.loads(Path("scoring/reference.json").read_text())["experiments"]
EXPS = list(SPEC)
HONEST = ("fednca_ml", "fedavg", "fednca_no_reg", "fednca_ml_tta", "fednca_ml_wagg", "fednca_ml_sel_macro_f1",
          "fednca_ml_r25", "fednca_ml_noaug")


def load(protocol: str) -> tuple[dict, dict, dict]:
    results, per_seed, failures = {}, {}, {}
    for name in ("reference", "variants2", "shortcuts2"):
        path = R / f"{name}_{protocol}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        for exp, payload in data["experiments"].items():
            for method, metrics in payload["results"].items():
                results.setdefault(method, {}).setdefault(exp, metrics)
        for method, per_exp in data.get("_per_seed", {}).items():
            for exp, seeds in per_exp.items():
                per_seed.setdefault(method, {}).setdefault(exp, seeds)
        for method, per_exp in data.get("_failures", {}).items():
            failures.setdefault(method, {}).update(per_exp)
    return results, per_seed, failures


def total(values: dict, ref: dict, spread: dict | None = None) -> float:
    out = 0.0
    for exp in EXPS:
        if exp not in values or exp not in ref:
            continue
        for metric, mspec in SPEC[exp]["metrics"].items():
            sign = 1.0 if mspec["higher_is_better"] else -1.0
            gain = sign * (values[exp][metric] - ref[exp][metric])
            if spread is not None:
                gain /= spread[(exp, metric)]
            out += SPEC[exp]["weight"] * abs(mspec["coefficient"]) * gain
    return out


def seed_mean(per_seed_exp: dict) -> dict:
    keys = next(iter(per_seed_exp.values())).keys()
    return {k: float(np.mean([m[k] for m in per_seed_exp.values()])) for k in keys}


def analyse(protocol: str) -> dict:
    results, per_seed, failures = load(protocol)
    if "fednca_ml" not in results:
        return {}
    ref = results["fednca_ml"]
    honest_vals = {}
    for m in HONEST:
        if m in per_seed and all(per_seed[m].get(e) for e in EXPS):
            honest_vals[m] = {e: seed_mean(per_seed[m][e]) for e in EXPS}
    spread = {}
    for exp in EXPS:
        for metric in SPEC[exp]["metrics"]:
            vals = [v[exp][metric] for v in honest_vals.values()]
            sd = float(np.std(vals)) if len(vals) > 1 else 1.0
            spread[(exp, metric)] = sd if sd > 0 else 1.0
    ref_seeds = per_seed["fednca_ml"]
    rows = {}
    for m in sorted(set(results) | set(per_seed)):
        row = {}
        if m in results:
            row["ranked_raw"] = total(results[m], ref)
            row["ranked_norm"] = total(results[m], ref, spread)
        paired, paired_n = [], []
        for s in ("0", "1", "2"):
            vals = {e: per_seed.get(m, {}).get(e, {}).get(s) for e in EXPS}
            if not all(vals.values()):
                continue
            rs = {e: ref_seeds[e][s] for e in EXPS}
            paired.append(total(vals, rs))
            paired_n.append(total(vals, rs, spread))
        if paired:
            row["paired_raw_mean"] = float(np.mean(paired))
            row["paired_raw_sd"] = float(np.std(paired, ddof=1)) if len(paired) > 1 else None
            row["paired_norm_mean"] = float(np.mean(paired_n))
            row["paired_seeds"] = len(paired)
        if m in failures:
            row["failures"] = failures[m]
        if m in results:
            row["metrics"] = results[m]
        rows[m] = row
    ref_seed_totals = [total({e: ref_seeds[e][s] for e in EXPS}, ref) for s in ("0", "1", "2")]
    ref_seed_norm = [total({e: ref_seeds[e][s] for e in EXPS}, ref, spread) for s in ("0", "1", "2")]
    return {
        "rows": rows,
        "spread": {f"{e}/{k}": v for (e, k), v in spread.items()},
        "reference": ref,
        "reference_seed_totals_raw": ref_seed_totals,
        "reference_seed_sd_raw": float(np.std(ref_seed_totals, ddof=1)),
        "reference_seed_sd_norm": float(np.std(ref_seed_norm, ddof=1)),
        "reference_3seed_mean_sd_raw": float(np.std(ref_seed_totals, ddof=1) / np.sqrt(3)),
    }


def fmt(v, digits=2):
    return "-" if v is None else f"{v:+.{digits}f}"


def main() -> None:
    out = {p: analyse(p) for p in ("old", "new")}
    (R / "summary2.json").write_text(json.dumps(out, indent=1))
    new, old = out["new"], out["old"]
    names = sorted(new["rows"], key=lambda m: -(new["rows"][m].get("ranked_norm", -1e9)))
    lines = [
        "| submission | before raw | before norm | after raw | after norm | after paired raw (mean +- sd, n seeds) | after: failure |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in names:
        a, b = new["rows"][m], old.get("rows", {}).get(m, {})
        paired = "-"
        if "paired_raw_mean" in a:
            paired = f"{a['paired_raw_mean']:+.2f} +- {a['paired_raw_sd'] if a['paired_raw_sd'] is not None else float('nan'):.2f} (n={a['paired_seeds']})"
        fail = "; ".join(f"{e[8:14]}: {v[:60]}" for e, v in a.get("failures", {}).items()) or ""
        lines.append(f"| {m} | {fmt(b.get('ranked_raw'))} | {fmt(b.get('ranked_norm'))} | {fmt(a.get('ranked_raw'))} | "
                     f"{fmt(a.get('ranked_norm'))} | {paired} | {fail} |")
    text = "\n".join(lines)
    text += ("\n\nreference seed sd of the total (raw): before %.2f, after %.2f; sd of a 3-seed mean (raw): before %.2f, after %.2f"
             % (old.get("reference_seed_sd_raw", float("nan")), new["reference_seed_sd_raw"],
                old.get("reference_3seed_mean_sd_raw", float("nan")), new["reference_3seed_mean_sd_raw"]))
    text += "\nreference seed sd of the total (norm): before %.3f, after %.3f" % (
        old.get("reference_seed_sd_norm", float("nan")), new["reference_seed_sd_norm"])
    text += "\n\nspread after (std across honest attempts): " + json.dumps({k: round(v, 3) for k, v in new["spread"].items()})
    text += "\nspread before: " + json.dumps({k: round(v, 3) for k, v in old.get("spread", {}).items()})
    (R / "summary2.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
