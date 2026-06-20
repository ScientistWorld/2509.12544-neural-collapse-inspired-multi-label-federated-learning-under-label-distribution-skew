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

bash scripts/baseline.sh fedavg --rounds "${ROUNDS:-8}" --pairs-per-combo "${PAIRS_PER_COMBO:-80}" --singles-per-class "${SINGLES_PER_CLASS:-250}"
bash scripts/method.sh --rounds "${ROUNDS:-8}" --pairs-per-combo "${PAIRS_PER_COMBO:-80}" --singles-per-class "${SINGLES_PER_CLASS:-250}"
bash scripts/evaluate.sh outputs/fedavg/cifar10_beta05_gamma05__fedavg.npz outputs/fednca_ml/cifar10_beta05_gamma05__fednca_ml.npz
