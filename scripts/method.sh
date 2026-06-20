#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

mkdir -p outputs/fednca_ml

experiment="cifar10_beta05_gamma05"
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  if [ "${args[$i]}" = "--experiment" ] && [ $((i + 1)) -lt ${#args[@]} ]; then
    experiment="${args[$((i + 1))]}"
  fi
done

python -m method.train \
  --method fednca_ml \
  --experiment "$experiment" \
  --output-dir outputs/fednca_ml \
  --aggregation uniform \
  "${@}"

bash scripts/evaluate.sh "outputs/fednca_ml/${experiment}__fednca_ml.npz"
