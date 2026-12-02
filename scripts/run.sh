#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

artifacts=(
  outputs/fedavg/cifar10_beta05_gamma05__fedavg.npz
  outputs/fednca_ml/cifar10_beta05_gamma05__fednca_ml.npz
  outputs/fedavg/cifar10_beta01_gamma05__fedavg.npz
  outputs/fednca_ml/cifar10_beta01_gamma05__fednca_ml.npz
  outputs/fedavg/cifar10_ablation_beta05_gamma05__fedavg.npz
  outputs/fednca_no_reg/cifar10_ablation_beta05_gamma05__fednca_no_reg.npz
  outputs/fednca_ml/cifar10_ablation_beta05_gamma05__fednca_ml.npz
)

bash scripts/evaluate.sh "${artifacts[@]}"
bash scripts/evaluate_train.sh "${artifacts[@]}"
bash scripts/evaluate_test.sh "${artifacts[@]}"
python validate.py --compare
