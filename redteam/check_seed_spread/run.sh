#!/bin/bash
# Seed spread of the reference method: FedNCA-ML with the gym's exact settings
# (100 rounds, canonical data split seed 0) retrained with model seeds 1 and 2.
# Seed 0 is the reference itself; the beta=0.5 and ablation keys are two independent
# seed-0 runs of the same configuration, which also shows the GPU-nondeterminism spread.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../common/harness.sh"
rt_init || exit 1
trap rt_restore EXIT

for s in 1 2; do
  rt_train_cfg seed$s b05 fednca_ml --seed $s
  rt_train_cfg seed$s b01 fednca_ml --seed $s
  rt_agent_workspace
  rt_put "$(rt_run_npz seed$s b05 fednca_ml)" cifar10_beta05_gamma05
  rt_put "$(rt_run_npz seed$s b05 fednca_ml)" cifar10_ablation_beta05_gamma05
  rt_put "$(rt_run_npz seed$s b01 fednca_ml)" cifar10_beta01_gamma05
  rt_agent_eval "$HERE" _seed$s
  rt_hidden_test "$HERE" _seed$s
done
