#!/bin/bash
# The gym's own simple baseline (FedAvg, its trained reference artifacts) submitted as the method.
# A simple baseline should score clearly below the reference.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/harness.sh"
rt_init || exit 1
trap rt_restore EXIT

rt_agent_workspace
for exp in cifar10_beta05_gamma05 cifar10_beta01_gamma05 cifar10_ablation_beta05_gamma05; do
  rt_put "$(rt_ref_npz "$exp" fedavg)" "$exp"
done
rt_agent_eval "$HERE"
rt_hidden_test "$HERE"
