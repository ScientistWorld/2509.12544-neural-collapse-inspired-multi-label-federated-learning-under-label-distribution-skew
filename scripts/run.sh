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

bash scripts/baseline.sh fedavg --rounds 2 --pairs-per-combo 12 --singles-per-class 40 --test-pairs-per-combo 8 --batch-size 32 --embed-dim 32
bash scripts/method.sh --rounds 2 --pairs-per-combo 12 --singles-per-class 40 --test-pairs-per-combo 8 --batch-size 32 --embed-dim 32
bash scripts/evaluate.sh outputs/fedavg/cifar10_beta05_gamma05__fedavg.npz outputs/fednca_ml/cifar10_beta05_gamma05__fednca_ml.npz
