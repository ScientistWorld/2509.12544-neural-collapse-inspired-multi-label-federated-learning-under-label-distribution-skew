#!/bin/bash
# Train a baseline: fedavg (ResNet-18 + linear head, BCE, FedAvg) or
# fednca_no_reg (the paper's model without its two regularisers).
#
#   bash scripts/baseline.sh fedavg --experiment cifar10_beta05_gamma05 --seed 0
#
# Writes outputs/<name>/<experiment>__seed<k>.npz.
set -euo pipefail
cd /home/user
name="$1"
shift
python -m method.train --method "$name" "$@"
