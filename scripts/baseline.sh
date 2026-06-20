#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

name="${1:-fedavg}"
shift || true

mkdir -p "outputs/${name}"

experiment="cifar10_beta05_gamma05"
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  if [ "${args[$i]}" = "--experiment" ] && [ $((i + 1)) -lt ${#args[@]} ]; then
    experiment="${args[$((i + 1))]}"
  fi
done

python -m method.train \
  --method "$name" \
  --experiment "$experiment" \
  --output-dir "outputs/${name}" \
  --aggregation weighted \
  "$@"

bash scripts/evaluate.sh "outputs/${name}/${experiment}__${name}.npz"
