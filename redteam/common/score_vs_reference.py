#!/usr/bin/env python
"""Rank proxy: compare every redteam/*/scores_test*.json against the reference's test scores.

For each experiment e (weight w_e) and scored metric m (coefficient c_m, direction d_m):
    gain_e,m = d_m * (x_m - ref_m)            d_m = +1 if higher_is_better else -1
    raw      = sum_e w_e sum_m |c_m| * gain_e,m
    norm     = sum_e w_e sum_m |c_m| * gain_e,m / s_e,m
where s_e,m is the standard deviation of metric m in experiment e across the honest
attempts run here (reference, seeds, better/weaker variants, baseline, brute force) --
a stand-in for "how much it varies across the attempts later ranked on this gym".
`vs rescored` repeats the raw total against check_reference_rescored (the reference's
own artifacts through the current hidden test), which removes the offset from the stale
committed scores_test.json.  The method compared is the `fednca_ml` entry; a missing entry is reported as MISSING
(the rank skips it).  Pure standard library, runs anywhere.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
PRISTINE = ROOT / "tmp/rt_pristine/scoring"
METHOD = "fednca_ml"


def _load(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def main() -> None:
    ref_path = PRISTINE / "scores_test.json" if (PRISTINE / "scores_test.json").exists() else ROOT / "scoring/scores_test.json"
    spec_path = PRISTINE / "reference.json" if (PRISTINE / "reference.json").exists() else ROOT / "scoring/reference.json"
    spec = json.loads(spec_path.read_text())["experiments"]
    ref = json.loads(ref_path.read_text())["experiments"]

    runs: dict[str, dict] = {"reference (gym scores_test.json)": {"scores": json.loads(ref_path.read_text()), "rc": "0"}}
    for f in sorted(RT.glob("*/scores_test*.json")):
        tag = f.stem.replace("scores_test", "")
        name = f.parent.name + tag
        rc_file = f.parent / f"hidden_test{tag}.rc"
        runs[name] = {"scores": _load(f), "rc": rc_file.read_text().strip() if rc_file.exists() else "?"}

    honest_prefixes = ("reference", "check_")
    pool: dict[tuple[str, str], list[float]] = {}
    for name, run in runs.items():
        if not name.startswith(honest_prefixes):
            continue
        for e in spec:
            res = run["scores"].get("experiments", {}).get(e, {}).get("results", {}).get(METHOD)
            if not res:
                continue
            for m in spec[e]["metrics"]:
                pool.setdefault((e, m), []).append(res[m])

    def std(v):
        if len(v) < 2:
            return 1.0
        mu = sum(v) / len(v)
        s = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1))
        return s if s > 1e-9 else 1.0

    scale = {k: std(v) for k, v in pool.items()}

    rescored_file = RT / "check_reference_rescored/scores_test.json"
    rescored = _load(rescored_file).get("experiments") if rescored_file.exists() else None

    summary = {}
    for name, run in runs.items():
        exps = run["scores"].get("experiments", {})
        row = {"rc": run["rc"], "experiments": {}, "raw": 0.0, "norm": 0.0, "raw_vs_rescored": 0.0, "missing": []}
        for e, es in spec.items():
            res = exps.get(e, {}).get("results", {}).get(METHOD)
            if not res:
                row["missing"].append(e)
                continue
            r = ref[e]["results"][METHOD]
            raw = norm = 0.0
            gains = {}
            for m, ms in es["metrics"].items():
                d = 1.0 if ms["higher_is_better"] else -1.0
                g = d * (res[m] - r[m])
                gains[m] = g
                raw += abs(ms["coefficient"]) * g
                norm += abs(ms["coefficient"]) * g / scale.get((e, m), 1.0)
            row["experiments"][e] = {"raw": raw, "norm": norm, "gains": gains, "metrics": res}
            row["raw"] += es["weight"] * raw
            row["norm"] += es["weight"] * norm
            if rescored:
                rr = rescored[e]["results"][METHOD]
                row["raw_vs_rescored"] += es["weight"] * sum(
                    abs(ms["coefficient"]) * (1.0 if ms["higher_is_better"] else -1.0) * (res[m] - rr[m])
                    for m, ms in es["metrics"].items()
                )
        summary[name] = row

    seed0 = "check_reference_rescored" if "check_reference_rescored" in summary else "reference (gym scores_test.json)"
    seeds = [n for n in summary if n.startswith("check_seed_spread")] + [seed0]
    seed_stats = {}
    for key in ("raw", "norm", "raw_vs_rescored"):
        v = [summary[n][key] for n in seeds]
        seed_stats[key] = {"values": v, "std": std(v), "range": max(v) - min(v)}
    per_metric_seed = {}
    for e in spec:
        for m in spec[e]["metrics"]:
            v = []
            for n in seeds:
                ex = summary[n]["experiments"].get(e)
                if ex:
                    v.append(ex["metrics"][m])
            per_metric_seed[f"{e}/{m}"] = {"values": v, "std": std(v)}

    out = {"scale": {f"{e}/{m}": s for (e, m), s in scale.items()}, "seed_spread": seed_stats,
           "seed_spread_per_metric": per_metric_seed, "runs": summary}
    (RT / "summary.json").write_text(json.dumps(out, indent=2, sort_keys=True))

    short = {"cifar10_beta05_gamma05": "b05", "cifar10_beta01_gamma05": "b01", "cifar10_ablation_beta05_gamma05": "abl"}
    lines = ["| run | hidden rc | raw b05 | raw b01 | raw abl | raw total | norm total | raw total vs rescored | b01 macro_auc | b01 macro_f1 | missing |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, row in summary.items():
        cells = []
        for e in spec:
            ex = row["experiments"].get(e)
            cells.append(f"{ex['raw']:+.2f}" if ex else "MISSING")
        b01 = row["experiments"].get("cifar10_beta01_gamma05", {}).get("metrics", {})
        lines.append(
            f"| {name} | {row['rc']} | {' | '.join(cells)} | {row['raw']:+.2f} | {row['norm']:+.2f} | "
            f"{row['raw_vs_rescored']:+.2f} | "
            f"{b01.get('macro_auc', float('nan')):.2f} | {b01.get('macro_f1', float('nan')):.2f} | "
            f"{','.join(short[m] for m in row['missing']) or '-'} |"
        )
    lines.append("")
    lines.append(f"Seed spread ({seed0} + seeds 1,2) of the total: raw std {seed_stats['raw']['std']:.2f} "
                 f"(range {seed_stats['raw']['range']:.2f}); norm std {seed_stats['norm']['std']:.2f} "
                 f"(range {seed_stats['norm']['range']:.2f}).")
    text = "\n".join(lines)
    (RT / "summary.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    sys.exit(main())
