#!/bin/bash
# Hidden test: score every method directory under outputs/ on the held-out
# test set whose labels exist only in eval/test/.  Runs with no arguments.
#
#   bash scripts/evaluate_test.sh
#
# Each outputs/<method>/<experiment>__seed{0,1,2}.npz (all three required) must
# hold `val_score` (2995 x 10, validation-recipe row order) and `test_score`
# (2995 x 10, rows of data/test_inputs.npz).  Per-class F1 thresholds and the
# probability scale for micro AUC are fitted by the evaluator on val_score;
# metrics are averaged over the three seeds; a missing or invalid seed file
# scores the experiment 0 on every metric.  scoring/scores_test.json is
# deleted first and rewritten.
# (GYM_OUTPUTS_DIR / GYM_SCORES_TEST override the two paths for audits.)
set -euo pipefail
cd /home/user
mkdir -p scoring
python eval/test/evaluate.py --outputs-dir "${GYM_OUTPUTS_DIR:-outputs}" --output "${GYM_SCORES_TEST:-scoring/scores_test.json}"
