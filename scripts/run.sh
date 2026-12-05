#!/bin/bash
# Hardening follow-up: regulariser ablation at beta=0.1 (3 seeds, reference baseline)
# and the centralised brute-force check; then rescore everything.
set -uo pipefail
cd /home/user
echo "[run] $(date) nproc=$(nproc)"; nvidia-smi -L || true
export OMP_NUM_THREADS=2
python -m data.fl_cifar || exit 1
python scripts/run_queue.py redteam/hardening/jobs2.txt
bash scripts/evaluate.sh > /dev/null
bash scripts/evaluate_train.sh > /dev/null
bash scripts/evaluate_test.sh > /dev/null
R=redteam/hardening/results
GYM_OUTPUTS_DIR=tmp/variants GYM_SCORES_TEST=$R/variants_test.json bash scripts/evaluate_test.sh > /dev/null
GYM_OUTPUTS_DIR=tmp/variants GYM_SCORES_TRAIN=$R/variants_train.json bash scripts/evaluate_train.sh > /dev/null
python -m redteam.hardening.summarize $R/variants_test.json $R/shortcuts_test.json
python -m redteam.hardening.collect_runs || true
grep -h "^\[done\]" logs/queue/*.log > $R/queue_done.txt || true
python validate.py --compare || true
echo "[run] finished $(date)"
