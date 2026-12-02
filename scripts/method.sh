#!/bin/bash
# Train the paper's method (FedNCA-ML) on one experiment and seed.
#
#   bash scripts/method.sh --experiment cifar10_beta01_gamma05 --seed 0
#
# Writes outputs/fednca_ml/<experiment>__seed<k>.npz (val_score, test_score).
# All benchmark data (client datasets, validation and test inputs) are fixed by
# data/; see method/train.py for the training options.
set -euo pipefail
cd /home/user
python -m method.train --method fednca_ml "$@"
