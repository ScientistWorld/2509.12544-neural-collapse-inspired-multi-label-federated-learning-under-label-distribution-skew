#!/bin/bash
# Standard visible evaluation: writes scoring/scores.json from the validation
# predictions (`val_score`) of every method directory under outputs/.
# Uses only eval/ code; see scripts/evaluate_train.sh for the same numbers in
# scoring/scores_train.json and scripts/evaluate_test.sh for the hidden test.
#
#   bash scripts/evaluate.sh
set -euo pipefail
cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --outputs-dir "${GYM_OUTPUTS_DIR:-outputs}" --output scoring/scores.json
