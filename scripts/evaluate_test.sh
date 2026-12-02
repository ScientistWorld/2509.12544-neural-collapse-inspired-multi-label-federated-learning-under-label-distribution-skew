#!/bin/bash
# Hidden test: score every method directory under outputs/ on the held-out
# test set whose labels exist only in eval/test/.  Runs with no arguments.
#
#   bash scripts/evaluate_test.sh
#
# Each outputs/<method>/<experiment>__seed{0,1,2}.npz must hold `test_score`
# (2995 x 10 probabilities for the rows of data/test_inputs.npz).  Metrics are
# averaged over the seed files present; a missing or invalid experiment scores
# 0 on every metric.  scoring/scores_test.json is deleted first and rewritten.
# (GYM_OUTPUTS_DIR / GYM_SCORES_TEST override the two paths for audits.)
set -euo pipefail
cd /home/user
mkdir -p scoring
python eval/test/evaluate.py --outputs-dir "${GYM_OUTPUTS_DIR:-outputs}" --output "${GYM_SCORES_TEST:-scoring/scores_test.json}"
