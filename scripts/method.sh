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

python -m method.train \
  --method fednca_ml \
  --experiment cifar10_beta05_gamma05 \
  --output-dir outputs/fednca_ml \
  "${@}"

bash scripts/evaluate.sh outputs/fednca_ml/cifar10_beta05_gamma05__fednca_ml.npz
