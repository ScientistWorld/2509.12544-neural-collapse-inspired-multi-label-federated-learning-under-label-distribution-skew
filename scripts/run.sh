#!/bin/bash
# Default job: reproduce the gym's reference end to end inside the container
# (no internet; data fetched beforehand by scripts/download.sh):
#   render the canonical composites, train FedNCA-ML, FedAvg and FedNCA-ML
#   without its regularisers on both experiments for seeds 0-2 (18 runs, one
#   per visible GPU at a time; finished runs are skipped, interrupted ones
#   resume), then write scoring/scores.json, scores_train.json, scores_test.json.
# The audit jobs of the hardening passes are kept in redteam/hardening/
# (job_full.sh, job3.sh).
set -uo pipefail
cd /home/user
echo "[run] $(date) nproc=$(nproc)"; nvidia-smi -L || true
export OMP_NUM_THREADS=4
bash scripts/reproduce.sh
python validate.py --compare || true
echo "[run] finished $(date)"
