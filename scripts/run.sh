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

mkdir -p outputs/fedavg outputs/fednca_no_reg outputs/fednca_ml

python -m method.train \
  --method fedavg \
  --experiment cifar10_ablation_beta05_gamma05 \
  --output-dir outputs/fedavg \
  --beta 0.5 \
  --gamma 0.5 \
  --rounds 100 \
  --pairs-per-combo 60 \
  --singles-per-class 150 \
  --test-pairs-per-combo 20 \
  --batch-size 32 \
  --embed-dim 64 \
  --selection-metric macro_auc \
  --aggregation weighted

python -m method.train \
  --method fednca_no_reg \
  --experiment cifar10_ablation_beta05_gamma05 \
  --output-dir outputs/fednca_no_reg \
  --beta 0.5 \
  --gamma 0.5 \
  --rounds 100 \
  --pairs-per-combo 60 \
  --singles-per-class 150 \
  --test-pairs-per-combo 20 \
  --batch-size 32 \
  --embed-dim 64 \
  --selection-metric macro_auc \
  --aggregation uniform

python -m method.train \
  --method fednca_ml \
  --experiment cifar10_ablation_beta05_gamma05 \
  --output-dir outputs/fednca_ml \
  --beta 0.5 \
  --gamma 0.5 \
  --rounds 100 \
  --pairs-per-combo 60 \
  --singles-per-class 150 \
  --test-pairs-per-combo 20 \
  --batch-size 32 \
  --embed-dim 64 \
  --selection-metric macro_auc \
  --aggregation uniform

bash scripts/evaluate.sh \
  outputs/fedavg/cifar10_beta01_gamma05__fedavg.npz \
  outputs/fednca_ml/cifar10_beta01_gamma05__fednca_ml.npz \
  outputs/fedavg/cifar10_ablation_beta05_gamma05__fedavg.npz \
  outputs/fednca_no_reg/cifar10_ablation_beta05_gamma05__fednca_no_reg.npz \
  outputs/fednca_ml/cifar10_ablation_beta05_gamma05__fednca_ml.npz
python validate.py --compare
