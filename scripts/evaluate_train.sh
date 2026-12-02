#!/bin/bash
# Visible evaluation: score every method directory under outputs/ on the
# labelled validation set (data/recipes/val.json).  Runs with no arguments.
#
#   bash scripts/evaluate_train.sh
#
# Each outputs/<method>/<experiment>__seed{0,1,2}.npz must hold `val_score`
# (2995 x 10 probabilities in validation-recipe row order).  Same protocol as
# the hidden test: metrics averaged over seed files, missing/invalid -> 0.
# (GYM_OUTPUTS_DIR / GYM_SCORES_TRAIN override the two paths for audits.)
set -euo pipefail
cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --outputs-dir "${GYM_OUTPUTS_DIR:-outputs}" --output "${GYM_SCORES_TRAIN:-scoring/scores_train.json}"
