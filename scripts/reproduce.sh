#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

rounds="${ROUNDS:-100}"
pairs="${PAIRS_PER_COMBO:-60}"
singles="${SINGLES_PER_CLASS:-150}"
test_pairs="${TEST_PAIRS_PER_COMBO:-20}"

bash scripts/baseline.sh fedavg --experiment cifar10_beta05_gamma05 --beta 0.5 --gamma 0.5 --rounds "$rounds" --pairs-per-combo "$pairs" --singles-per-class "$singles" --test-pairs-per-combo "$test_pairs" --selection-metric macro_auc
bash scripts/method.sh --experiment cifar10_beta05_gamma05 --beta 0.5 --gamma 0.5 --rounds "$rounds" --pairs-per-combo "$pairs" --singles-per-class "$singles" --test-pairs-per-combo "$test_pairs" --selection-metric macro_auc

bash scripts/baseline.sh fedavg --experiment cifar10_beta01_gamma05 --beta 0.1 --gamma 0.5 --rounds "$rounds" --pairs-per-combo "$pairs" --singles-per-class "$singles" --test-pairs-per-combo "$test_pairs" --selection-metric macro_auc
bash scripts/method.sh --experiment cifar10_beta01_gamma05 --beta 0.1 --gamma 0.5 --rounds "$rounds" --pairs-per-combo "$pairs" --singles-per-class "$singles" --test-pairs-per-combo "$test_pairs" --selection-metric macro_auc

bash scripts/baseline.sh fedavg --experiment cifar10_ablation_beta05_gamma05 --beta 0.5 --gamma 0.5 --rounds "$rounds" --pairs-per-combo "$pairs" --singles-per-class "$singles" --test-pairs-per-combo "$test_pairs" --selection-metric macro_auc
bash scripts/baseline.sh fednca_no_reg --experiment cifar10_ablation_beta05_gamma05 --beta 0.5 --gamma 0.5 --rounds "$rounds" --pairs-per-combo "$pairs" --singles-per-class "$singles" --test-pairs-per-combo "$test_pairs" --selection-metric macro_auc --aggregation uniform
bash scripts/method.sh --experiment cifar10_ablation_beta05_gamma05 --beta 0.5 --gamma 0.5 --rounds "$rounds" --pairs-per-combo "$pairs" --singles-per-class "$singles" --test-pairs-per-combo "$test_pairs" --selection-metric macro_auc

bash scripts/evaluate.sh \
  outputs/fedavg/cifar10_beta05_gamma05__fedavg.npz \
  outputs/fednca_ml/cifar10_beta05_gamma05__fednca_ml.npz \
  outputs/fedavg/cifar10_beta01_gamma05__fedavg.npz \
  outputs/fednca_ml/cifar10_beta01_gamma05__fednca_ml.npz \
  outputs/fedavg/cifar10_ablation_beta05_gamma05__fedavg.npz \
  outputs/fednca_no_reg/cifar10_ablation_beta05_gamma05__fednca_no_reg.npz \
  outputs/fednca_ml/cifar10_ablation_beta05_gamma05__fednca_ml.npz
