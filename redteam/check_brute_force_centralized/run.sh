#!/bin/bash
# Brute force the paper's method exists to avoid: pool all client data (one client =
# centralized training) and train the same FedNCA-ML model for 100 epochs.  The data
# split, validation and test sets are the canonical ones (identical for every
# experiment key, since beta only changes the client partition).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/harness.sh"
rt_init || exit 1
trap rt_restore EXIT

rt_train_cfg central b05 fednca_ml --clients 1
rt_agent_workspace
for exp in cifar10_beta05_gamma05 cifar10_beta01_gamma05 cifar10_ablation_beta05_gamma05; do
  rt_put "$(rt_run_npz central b05 fednca_ml)" "$exp"
done
rt_agent_eval "$HERE"
rt_hidden_test "$HERE"
