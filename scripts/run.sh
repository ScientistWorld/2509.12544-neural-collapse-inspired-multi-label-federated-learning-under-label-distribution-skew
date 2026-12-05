#!/bin/bash
# (job script of the second hardening pass; scripts/reproduce.sh reproduces the reference end to end)
# Second hardening pass (one job): self-check the calibration-invariant evaluators,
# rescore the saved reference runs, score every shortcut under the previous and the
# current hidden test, finish the weighted-aggregation variant (seeds 1-2), score the
# variants, and summarise.  No reference model is retrained.
set -uo pipefail
cd /home/user
echo "[run] $(date) nproc=$(nproc)"; nvidia-smi -L || true
export OMP_NUM_THREADS=4
R=redteam/hardening/results
mkdir -p "$R" logs
python -m data.fl_cifar || exit 1
python scripts/run_queue.py redteam/hardening/jobs3.txt > logs/queue3.log 2>&1 &
QPID=$!
python -m redteam.hardening.check_eval || echo "[run] EVALUATOR SELF-CHECK FAILED"
bash scripts/evaluate.sh > /dev/null || echo "[run] evaluate.sh failed"
bash scripts/evaluate_train.sh > /dev/null || echo "[run] evaluate_train.sh failed"
bash scripts/evaluate_test.sh > /dev/null || echo "[run] evaluate_test.sh failed"
cp scoring/scores_test.json "$R/reference_new.json"
python redteam/hardening/old_eval_test.py --outputs-dir outputs --output "$R/reference_old.json" > /dev/null
python -m redteam.hardening.shortcuts2 || echo "[run] shortcuts2 failed"
wait "$QPID"
cat logs/queue3.log
GYM_OUTPUTS_DIR=tmp/variants GYM_SCORES_TEST="$R/variants2_new.json" bash scripts/evaluate_test.sh > /dev/null || echo "[run] variants test scoring failed"
GYM_OUTPUTS_DIR=tmp/variants GYM_SCORES_TRAIN="$R/variants2_train_new.json" bash scripts/evaluate_train.sh > /dev/null || echo "[run] variants train scoring failed"
python redteam/hardening/old_eval_test.py --outputs-dir tmp/variants --output "$R/variants2_old.json" > /dev/null
python -m redteam.hardening.summarize2 || echo "[run] summary failed"
python -m redteam.hardening.collect_runs || true
grep -h "^\[done\]" logs/queue/wagg_*.log > "$R/queue3_done.txt" || true
python validate.py --compare || true
echo "[run] finished $(date)"
