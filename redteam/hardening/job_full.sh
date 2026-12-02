#!/bin/bash
# Hardening job: rebuild the hidden-test inputs, retrain the reference (3 seeds)
# with the restored paper-scale setup, train the variants and the decomposition
# shortcut, then score everything through the hidden test.
set -uo pipefail
cd /home/user
echo "[run] $(date) nproc=$(nproc)"; nvidia-smi -L || true
export OMP_NUM_THREADS=2
[ -f data/test_inputs.npz ] || python -m eval.test.build_test_set --compose || exit 1
python -m data.fl_cifar || exit 1
python scripts/run_queue.py redteam/hardening/jobs.txt
bash scripts/evaluate.sh > /dev/null
bash scripts/evaluate_train.sh > /dev/null
bash scripts/evaluate_test.sh > /dev/null
bash redteam/hardening/run_checks.sh
python -m redteam.hardening.collect_runs || true
grep -h "^\[done\]" logs/queue/*.log > redteam/hardening/results/queue_done.txt || true
python validate.py --compare || true
echo "[run] finished $(date)"
