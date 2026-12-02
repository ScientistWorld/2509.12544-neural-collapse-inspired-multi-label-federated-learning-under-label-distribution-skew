"""Summarise every training run's history (best round, validation metrics, time per round)."""
from __future__ import annotations

import json
from pathlib import Path

rows = {}
for path in sorted(list(Path("outputs").glob("*/*.json")) + list(Path("tmp/variants").glob("*/*.json"))):
    try:
        payload = json.loads(path.read_text())
    except Exception:
        continue
    if not isinstance(payload, dict) or "history" not in payload:
        continue
    hist, args = payload["history"], payload["args"]
    best = next((h for h in hist if h["round"] == args.get("best_round")), hist[-1])
    rows[str(path)] = {
        "best_round": args.get("best_round"),
        "val_at_best": {k[4:]: round(v, 2) for k, v in best.items() if k.startswith("val_")},
        "val_last_round": {k[4:]: round(v, 2) for k, v in hist[-1].items() if k.startswith("val_")},
        "median_seconds_per_round": sorted(h["seconds"] for h in hist)[len(hist) // 2],
        "rounds": len(hist),
    }
out = Path("redteam/hardening/results/training_runs.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rows, indent=1))
print(f"{len(rows)} runs summarised")
