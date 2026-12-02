#!/bin/bash
# Reproduce the gym's reference end to end (inside the container, no internet):
#   1. render the canonical training / validation composites (cached under data/downloads/fl_cache);
#   2. train FedNCA-ML, FedAvg (both experiments) and the no-regulariser ablation
#      (beta=0.5) for seeds 0, 1, 2 -- 15 runs, one per visible GPU at a time;
#   3. score them: scoring/scores.json and scores_train.json (validation set),
#      scoring/scores_test.json (hidden test).
# Data must already be downloaded (scripts/download.sh).
set -euo pipefail
cd /home/user
python -m data.fl_cifar
python scripts/run_queue.py scripts/reference_jobs.txt
bash scripts/evaluate.sh > /dev/null
bash scripts/evaluate_train.sh > /dev/null
bash scripts/evaluate_test.sh > /dev/null
python - <<'PY'
import json
for name in ("scores_train", "scores_test"):
    d = json.load(open(f"scoring/{name}.json"))
    for exp, e in d["experiments"].items():
        for m, r in e["results"].items():
            print(name, exp, m, {k: round(v, 2) for k, v in r.items()})
PY
